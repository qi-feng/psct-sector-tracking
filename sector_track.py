#!/usr/bin/env python
"""
sector_track.py -- what RA/Dec to track so a source stays in a chosen part of
the pSCT camera (default: sector 7) for a whole run, including field rotation.

    python sector_track.py                      open the window
    python sector_track.py Mrk421 30            open the window for Mrk421, 30 min run starting now
    python sector_track.py Mrk421 30 --print    print the Goal RA/Dec instead (no window)
    python sector_track.py "11 04 27 +38 12 32" 28 -t "2026-04-21 04:15" --png track.png
    python sector_track.py Mrk421 30 -r "4,7" --print     keep it in sectors 4 and 7
    python sector_track.py Mrk421 30 --stay-inside --print   keep the whole track deep inside instead

--png and --csv also run without the window.

The source can be a name or coordinates in degrees or sexagesimal.  Names are
looked up in sources.csv, then a local cache, then SIMBAD (CDS), the SIMBAD
mirror at Harvard and NED, moving on automatically when a service is down.  The pSCT is alt/az mounted, so while it tracks a fixed RA/Dec a
source offset from the pointing moves along an arc on the camera.  By default
the pointing puts the middle of that arc (halfway along it from start to end)
on the centroid of the chosen modules; --stay-inside instead keeps the whole arc
as deep inside them as possible (largest distance from their edge).  The region
can be any set of sectors and/or modules (-r "7", -r "4,7", -r "7, 4-12").  --start-anchor centres it at the
start instead (what the old sector7_tracking.py did); --check "RA Dec" shows
where the source goes for a given pointing, e.g. a Goal RA/Dec from the run log.

Camera geometry and the sky->camera projection follow star_detection_pSCT
(psct_config.txt, make_grid_camera, get_visible_stars); site is FLWO.
hyg_v42.csv and sources.csv are picked up automatically if they sit next to
this script or in the current folder.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import warnings
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, Angle, EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers
from astropy.utils.data import conf as data_conf
from scipy.optimize import least_squares

# Earth-orientation data: don't let astropy download the IERS-A table (3.5 MB,
# re-fetched whenever its predictions are >30 days old).  Here it only provides
# UT1-UTC, which is always < 0.9 s (13" on the sky, < 0.4 mm on the camera;
# 0.002 mm in practice with the bundled tables), so astropy's bundled tables suffice.
iers.conf.auto_download = False
data_conf.remote_timeout = 5
iers.conf.iers_degraded_accuracy = "warn"   # times past the table: use its edge values
try:
    iers.earth_orientation_table.set(iers.IERS_B.open())   # bundled with astropy, no network
except Exception:   # very old astropy without earth_orientation_table: keep its default
    pass
warnings.filterwarnings("ignore", module=r"astropy\.(utils\.iers|coordinates|time)")
warnings.filterwarnings("ignore", message=".*(IERS|ERFA|dubious year).*")

HERE = Path(__file__).resolve().parent
PREFS = Path.home() / ".sector_track.json"
NAME_CACHE = Path.home() / ".sector_track_names.json"

# ----------------------------------------------------------------------------
# Telescope / camera configuration (defaults = star_detection_pSCT/psct_config.txt, FLWO)
# ----------------------------------------------------------------------------
DEFAULT_CFG = {
    "fov_deg": 8.0,
    "module_pitch": 54.00,
    "module_width": 52.05,
    "pixel_size": 6.50625,
    "lat": 31.67472222,
    "lon": -110.9527778,
    "elevation": 1268.0,
}

# Modules that are populated in each sector (from psct_starfinder_pointing.py)
FPMS_EXIST = {
    "0": [8, 9, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24],
    "2": [5, 6, 10, 11, 12, 15, 16, 17, 18, 20, 21, 22, 23],
    "3": list(range(25)),
    "5": list(range(25)),
    "6": [1, 2, 3, 4, 6, 7, 8, 9, 12, 13, 14, 18, 19],
    "8": [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 15, 16],
    "1": list(range(25)),
    "4": list(range(25)),
    "7": list(range(25)),
}

ARIZONA_UTC_OFFSET = -7  # hours, MST all year
ELEV_MIN_DEG = 20.0      # pointing below this elevation raises the low-elevation alert

# Used when no sources.csv is found
FALLBACK_SOURCES = [{"name": "Mrk421", "ra": 166.11380833, "dec": 38.208833}]


def find_file(name, given=None):
    """explicit path, else next to the script, else current folder"""
    if given:
        return given
    for d in (HERE, Path.cwd()):
        if (d / name).is_file():
            return str(d / name)
    return None


def load_config(path):
    cfg = dict(DEFAULT_CFG)
    if path:
        with open(path) as f:
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    try:
                        cfg[k.strip()] = float(v)
                    except ValueError:
                        cfg[k.strip()] = v.strip()
    return cfg


def load_sources(path):
    out = []
    if path:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                out.append({"name": row["name"], "ra": float(row["ra"]), "dec": float(row["dec"])})
    names = {s["name"].lower() for s in out}
    return out + [s for s in FALLBACK_SOURCES if s["name"].lower() not in names]


def load_hyg(path, mag_limit=6.0):
    """HYG csv -> (names, ra_deg, dec_deg, mag). RA in HYG is in hours."""
    names, ra, dec, mag = [], [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                m = float(row["mag"])
            except (ValueError, KeyError):
                continue
            if m > mag_limit or (row.get("proper") or "").strip() == "Sol":
                continue
            hd = (row.get("hd") or "").strip()
            names.append((row.get("proper") or "").strip() or " ".join((row.get("bf") or "").split())
                         or (f"HD {hd}" if hd else f"HIP {row.get('hip')}"))
            ra.append(float(row["ra"]) * 15.0)
            dec.append(float(row["dec"]))
            mag.append(m)
    return np.array(names), np.array(ra), np.array(dec), np.array(mag)


# ----------------------------------------------------------------------------
# Camera geometry (reproduces make_grid_camera / CameraDisplay layout, in mm)
# Frame: the CameraDisplay "Horizontal/Vertical [mm]" frame, sector 7 at top.
# ----------------------------------------------------------------------------
class Camera:
    def __init__(self, cfg):
        self.w = float(cfg["module_width"])
        self.p = float(cfg["module_pitch"])
        self.pix = float(cfg["pixel_size"])
        self.space = (self.w / 8 - self.pix) / 2
        self.fov = float(cfg["fov_deg"])
        # plate scale used by get_visible_stars(): FoV maps onto 14*pitch + width
        self.mm_per_deg = (14 * self.p + self.w) / self.fov

        px, py = [], []
        self.modules, self.module_ids, self.sectors = [], [], {}
        for s in range(9):
            x0, y0 = (s * 40) % 120, 80 - 40 * (s // 3)
            # sector box: plot column l in [x0, x0+40), plot row k in [80-y0, 120-y0)
            self.sectors[s] = self._box(x0, x0 + 39, 80 - y0, 119 - y0)
            for m in FPMS_EXIST[str(s)]:
                ax0, ay0 = x0 + (m * 8) % 40, y0 + 8 * (4 - m // 5)
                self.modules.append(self._box(ax0, ax0 + 7, 112 - ay0, 119 - ay0))
                self.module_ids.append((s, m))
                for i in range(8):
                    for j in range(8):
                        px.append(self.L(ax0 + i - 60) + self.space)
                        py.append(self.L(119 - (ay0 + j) - 60) + self.space)
        self.pix_x, self.pix_y = np.array(px), np.array(py)
        self._regions = {}

    def module_at(self, x, y):
        """(sector, module) whose cell (module + half the gap around it) contains (x, y), or None"""
        g = (self.p - self.w) / 2
        for mid, (x0, y0, x1, y1) in zip(self.module_ids, self.modules):
            if x0 - g <= x <= x1 + g and y0 - g <= y <= y1 + g:
                return mid
        return None

    def region(self, ids):
        key = tuple(sorted(ids))
        if key not in self._regions:
            self._regions[key] = Region(self, key)
        return self._regions[key]

    def L(self, pix):  # pixel_to_length() from the repo
        return pix * self.w / 8 + (self.p - self.w) * (((pix // 4) + 1) // 2)

    def _box(self, l0, l1, k0, k1):
        x0, y0 = self.L(l0 - 60) + self.space, self.L(k0 - 60) + self.space
        x1, y1 = self.L(l1 - 60) + self.space + self.pix, self.L(k1 - 60) + self.space + self.pix
        return (x0, y0, x1, y1)

    def on_pixel(self, x, y):
        x, y = np.atleast_1d(x), np.atleast_1d(y)
        dx = x[:, None] - self.pix_x[None, :]
        dy = y[:, None] - self.pix_y[None, :]
        return np.any((dx >= 0) & (dx <= self.pix) & (dy >= 0) & (dy <= self.pix), axis=1)


class Region:
    """A set of modules. depth(x, y) = distance [mm] to the region's edge, positive inside.
    Gaps between selected modules count as inside."""
    GRID_MM = 2.0

    def __init__(self, cam, ids):
        from scipy.interpolate import RegularGridInterpolator
        from scipy.ndimage import distance_transform_edt

        self.ids = ids
        g = np.arange(-440.0, 440.0 + 1e-9, self.GRID_MM)
        X, Y = np.meshgrid(g, g)
        mask = np.zeros(X.shape, bool)
        half_gap = (cam.p - cam.w) / 2
        boxes = dict(zip(cam.module_ids, cam.modules))
        for mid in ids:
            x0, y0, x1, y1 = boxes[mid]
            mask |= (X >= x0 - half_gap) & (X <= x1 + half_gap) & (Y >= y0 - half_gap) & (Y <= y1 + half_gap)
        depth = np.where(mask, distance_transform_edt(mask), -distance_transform_edt(~mask)) * self.GRID_MM
        self._interp = RegularGridInterpolator((g, g), depth, bounds_error=False, fill_value=None)
        self.max_depth = float(depth.max())
        deep = depth >= self.max_depth - 2 * self.GRID_MM
        cx, cy = X[mask].mean(), Y[mask].mean()
        k = np.argmin(np.where(deep, np.hypot(X - cx, Y - cy), np.inf))
        self.aim = (float(X.flat[k]), float(Y.flat[k]))   # the aim for "centred at start"
        # area centroid of the active modules (all modules are the same size -> mean of centres)
        c = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in (boxes[mid] for mid in ids)])
        self.centroid = (float(c[:, 0].mean()), float(c[:, 1].mean()))
        self.label = region_label(cam, ids)

    def depth(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        return self._interp(np.stack([y.ravel(), x.ravel()], axis=-1)).reshape(x.shape)

    def contains(self, x, y):
        return self.depth(x, y) >= 0


def sector_modules(s):
    return [(s, m) for m in FPMS_EXIST[str(s)]]


def parse_region(text):
    """'7' -> sector 7;  '4,7' -> sectors 4 and 7;  '7, 4-12' -> sector 7 plus module 12 of sector 4;
    '4-0..11' -> modules 0 to 11 of sector 4"""
    ids = set()
    for tok in re.split(r"[,\s]+", str(text).strip()):
        if not tok:
            continue
        m = re.fullmatch(r"(\d)(?:-(\d{1,2})(?:\.\.(\d{1,2}))?)?", tok)
        if not m or m[1] not in FPMS_EXIST:
            raise ValueError(f"region: can't read '{tok}' (use e.g. 7  or  4,7  or  7-12  or  7-0..9)")
        s = int(m[1])
        if m[2] is None:
            ids.update(sector_modules(s))
            continue
        wanted = range(int(m[2]), int(m[3] or m[2]) + 1)
        missing = [k for k in wanted if k not in FPMS_EXIST[m[1]]]
        if missing and m[3] is None:
            raise ValueError(f"region: module {tok} doesn't exist")
        ids.update((s, k) for k in wanted if k in FPMS_EXIST[m[1]])
    if not ids:
        raise ValueError("region is empty: select at least one module")
    return ids


def region_spec(ids):
    """compact text for a module set: whole sectors as '7', single modules as '4-12'"""
    ids, out = set(ids), []
    for s in range(9):
        mods = sector_modules(s)
        if all(mid in ids for mid in mods):
            out.append(str(s))
        else:   # runs of consecutive existing modules as 's-a..b'
            run = []
            for _, m in mods + [(s, None)]:
                if m is not None and (s, m) in ids:
                    run.append(m)
                    continue
                if run:
                    out.append(f"{s}-{run[0]}" if len(run) == 1 else f"{s}-{run[0]}..{run[-1]}")
                run = []
    return ", ".join(out)


def region_label(cam, ids):
    spec = region_spec(ids)
    if all(re.fullmatch(r"\d", t) for t in spec.split(", ")):
        return ("sector " if "," not in spec else "sectors ") + spec.replace(", ", "+")
    return f"{len(ids)} modules"


# ----------------------------------------------------------------------------
# Astrometry
# ----------------------------------------------------------------------------
def radec_to_vec(ra_deg, dec_deg):
    ra, dec = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)


def vec_to_radec(v):
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.rad2deg(np.arctan2(v[..., 1], v[..., 0])) % 360, np.rad2deg(np.arcsin(v[..., 2]))


def altaz_vec(alt_deg, az_deg):
    """(North, East, Up) unit vector."""
    a, z = np.deg2rad(alt_deg), np.deg2rad(az_deg)
    return np.stack([np.cos(a) * np.cos(z), np.cos(a) * np.sin(z), np.sin(a)], axis=-1)


def vec_to_altaz(v):
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.rad2deg(np.arcsin(v[..., 2])), np.rad2deg(np.arctan2(v[..., 1], v[..., 0])) % 360


def icrs_to_altaz_matrices(times, location):
    """3x3 matrix per time mapping ICRS unit vectors -> (N, E, Up) unit vectors.
    Full astropy precision (precession, nutation, aberration); no refraction."""
    basis = SkyCoord(ra=[0, 90, 0] * u.deg, dec=[0, 0, 90] * u.deg, frame="icrs")
    aa = basis[None, :].transform_to(AltAz(obstime=times[:, None], location=location))
    cols = altaz_vec(aa.alt.deg, aa.az.deg)  # (N, 3 basis, 3 comp)
    return np.transpose(cols, (0, 2, 1))


def gnomonic(p, s):
    """Tangent-plane offset (xi toward +Az, eta toward zenith) in degrees of
    source s about pointing p (both NEU vectors). Same as get_visible_stars()."""
    alt0 = np.arcsin(np.clip(p[..., 2], -1, 1))
    az0 = np.arctan2(p[..., 1], p[..., 0])
    e_az = np.stack([-np.sin(az0), np.cos(az0), np.zeros_like(az0)], axis=-1)
    e_alt = np.stack([-np.sin(alt0) * np.cos(az0), -np.sin(alt0) * np.sin(az0), np.cos(alt0)], axis=-1)
    d = np.sum(s * p, axis=-1)
    return np.rad2deg(np.sum(s * e_az, axis=-1) / d), np.rad2deg(np.sum(s * e_alt, axis=-1) / d)


def fmt_ra(deg):
    return Angle(deg, u.deg).to_string(unit=u.hourangle, sep=" ", precision=3, pad=True)


def fmt_dec(deg):
    return Angle(deg, u.deg).to_string(unit=u.deg, sep=" ", precision=3, alwayssign=True, pad=True)


def parse_time(text):
    text = str(text).strip()
    if text.lower() in ("", "now"):
        return Time.now()
    return Time(text.replace("T", " "), scale="utc")


_COORD_CHARS = re.compile(r"[\d\s:+\-.,hmsd°'\"]+")


def parse_coords(text):
    """'166.11 38.21', '11 04 27.3 +38 12 32', '11:04:27 38:12:32' -> (ra, dec) deg, or None"""
    text = text.strip().replace(",", " ")
    if not text or not any(c.isdigit() for c in text) or not _COORD_CHARS.fullmatch(text):
        return None
    tok = text.split()
    try:
        if len(tok) == 2 and all(re.fullmatch(r"[+\-]?\d+(\.\d*)?", t) for t in tok):
            return float(tok[0]), float(tok[1])
        c = SkyCoord(text, unit=(u.hourangle, u.deg))
        return c.ra.deg, c.dec.deg
    except Exception:
        return None


def number(text, what):
    try:
        return float(str(text).strip() or "nan")
    except ValueError:
        raise ValueError(f"{what} must be a number") from None


# ---------------------------------------------------------------------------
# Name lookup: SIMBAD (CDS) -> SIMBAD mirror (Harvard) -> NED, with a disk cache
# ---------------------------------------------------------------------------
LOOKUP_TIMEOUT_S = 5
DOWN_RETRY_S = 600   # after a service times out, skip it for this long


def _http(url, data=None):
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "sector_track.py (pSCT)"})
    with urllib.request.urlopen(req, timeout=LOOKUP_TIMEOUT_S) as r:
        return r.read().decode("utf-8", "replace")


def _simbad(base):
    def lookup(name):
        txt = _http(f"{base}/simbad/sim-id?" + urllib.parse.urlencode({"Ident": name, "output.format": "ASCII"}))
        m = re.search(r"Coordinates\(ICRS[^)]*\):\s*(\d+ \d+ [\d.]+)\s+([+-]\d+ \d+ [\d.]+)", txt)
        if not m:
            return None  # answered, but doesn't know the name
        c = SkyCoord(m[1], m[2], unit=(u.hourangle, u.deg))
        return c.ra.deg, c.dec.deg
    return lookup


def _ned(name):
    data = urllib.parse.urlencode({"json": json.dumps({"name": {"v": name}})}).encode()
    pos = json.loads(_http("https://ned.ipac.caltech.edu/srs/ObjectLookup", data)).get("Preferred", {}).get("Position")
    return (pos["RA"], pos["Dec"]) if pos else None


RESOLVERS = [
    ("SIMBAD", _simbad("https://simbad.cds.unistra.fr")),
    ("SIMBAD mirror (Harvard)", _simbad("https://simbad.cfa.harvard.edu")),
    ("NED", _ned),
]
_down_since = {}   # service -> time it last failed to answer


def _load_name_cache():
    try:
        return json.loads(NAME_CACHE.read_text())
    except Exception:
        return {}


_name_cache = _load_name_cache()   # key -> [ra, dec, service]


def lookup_name(text):
    """name -> (ra, dec, service). Tries each service in turn; skips ones that recently timed out."""
    key = text.lower().replace(" ", "")
    if key in _name_cache:
        ra, dec, service = _name_cache[key]
        return ra, dec, service
    unreachable, unknown = [], []
    for service, lookup in RESOLVERS:
        if time.time() - _down_since.get(service, -1e9) < DOWN_RETRY_S:
            unreachable.append(service)
            continue
        try:
            found = lookup(text)
        except Exception:
            _down_since[service] = time.time()
            unreachable.append(service)
            continue
        if found is None:
            unknown.append(service)
            continue
        _name_cache[key] = [found[0], found[1], service]
        try:
            NAME_CACHE.write_text(json.dumps(_name_cache, indent=1))
        except Exception:
            pass
        return found[0], found[1], service
    if unknown:
        raise ValueError(f"'{text}' not found in {', '.join(unknown)}"
                         + (f" ({', '.join(unreachable)} unreachable)" if unreachable else ""))
    raise ValueError(f"could not look up '{text}': no name service reachable. Type coordinates instead.")


def lookup_note(text):
    """'via <service>' for a name that was looked up online, else ''"""
    hit = _name_cache.get(text.strip().lower().replace(" ", ""))
    return f"found via {hit[2]}" if hit else ""


def resolve_source(text, presets):
    """text -> (label, ra, dec). Coordinates, then sources.csv presets, then the name services."""
    text = text.strip()
    c = parse_coords(text)
    if c is not None:
        return f"RA {c[0]:.3f} Dec {c[1]:+.3f}", c[0], c[1]
    key = text.lower().replace(" ", "")
    for s in presets:
        if s["name"].lower().replace(" ", "") == key:
            return s["name"], s["ra"], s["dec"]
    ra, dec, _ = lookup_name(text)
    return text, ra, dec


# ----------------------------------------------------------------------------
# The planner
# ----------------------------------------------------------------------------
class Plan:
    """All results of one calculation."""


def track_middle(cx, cy):
    """Point halfway along the track (by arc length), i.e. the middle of the arc between the
    start and end positions.  It lies on the track."""
    seg = np.hypot(np.diff(cx), np.diff(cy))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] == 0:
        return float(cx[0]), float(cy[0])
    half = s[-1] / 2
    return float(np.interp(half, s, cx)), float(np.interp(half, s, cy))


def plan_track(cfg, cam, src_ra, src_dec, t_start, duration_min, step_min=0.5,
               region=None, anchor="centroid", parity=+1, check_radec=None):
    """
    region: Region to keep the source in (default sector 7)
    anchor: "optimal" (keep the whole track inside the active modules: maximise the smallest
                       distance to their edge over the run),
            "centroid" (the middle of the track -- halfway along the arc from start to end --
                        on the centroid of the active modules) -- the default,
            "start" (source on the region's deepest point at the start),
            "check" (use check_radec as the tracked position)
    parity = +1: camera-x increases toward +Az (front / raw-data view, sector 7 at top)
    parity = -1: mirrored left-right
    In both cases sources *below* the pointing land at the *top* of the camera.
    """
    loc = EarthLocation(lat=cfg["lat"] * u.deg, lon=cfg["lon"] * u.deg, height=cfg["elevation"] * u.m)
    n = max(2, int(round(duration_min / step_min)) + 1)
    minutes = np.linspace(0.0, duration_min, n)
    times = t_start + minutes * u.min
    M = icrs_to_altaz_matrices(times, loc)
    s = np.einsum("nij,j->ni", M, radec_to_vec(src_ra, src_dec))
    mmpd = cam.mm_per_deg
    region = region or cam.region(sector_modules(7))
    tx, ty = region.aim
    xi_a, eta_a = parity * tx / mmpd, -ty / mmpd

    def camera_track(p_icrs):
        p = np.einsum("nij,j->ni", M, p_icrs)
        p /= np.linalg.norm(p, axis=-1, keepdims=True)
        xi, eta = gnomonic(p, s)
        return (parity * xi * mmpd, -eta * mmpd), p

    def anchor_at(i, target=None):
        """pointing such that the source is exactly on target (default: the aim point) at sample i"""
        alt_s, az_s = vec_to_altaz(s[i])
        xi_t, eta_t = (parity * target[0] / mmpd, -target[1] / mmpd) if target else (xi_a, eta_a)

        def res(x):
            return np.array(gnomonic(altaz_vec(x[0], x[1]), s[i])) - [xi_t, eta_t]

        x0 = [alt_s - eta_t, az_s - xi_t / max(np.cos(np.deg2rad(alt_s)), 0.05)]
        sol = least_squares(res, x0, xtol=1e-14, ftol=1e-14)
        return np.linalg.solve(M[i], altaz_vec(*sol.x))

    if anchor == "check":
        p_icrs = radec_to_vec(*check_radec)
    elif anchor == "start":
        p_icrs = anchor_at(0)
    elif anchor == "centroid":
        gx, gy = tx, ty = region.centroid

        def res_c(x):   # middle of the track = halfway along the arc from start to end
            (cx, cy), _ = camera_track(radec_to_vec(*x))
            mx, my = track_middle(cx, cy)
            return np.array([mx - gx, my - gy])

        p0 = vec_to_radec(anchor_at(n // 2, (gx, gy)))
        sol = least_squares(res_c, p0, x_scale=[1e-2, 1e-2], xtol=1e-12, ftol=1e-12)
        p_icrs = radec_to_vec(*sol.x)
    elif anchor == "optimal":
        # 1) least squares about the aim point: a good start
        def res_aim(x):
            (cx, cy), _ = camera_track(radec_to_vec(*x))
            return np.concatenate([cx - tx, cy - ty]) / np.sqrt(n)

        p0 = least_squares(res_aim, vec_to_radec(anchor_at(n // 2)), x_scale=[1e-2, 1e-2]).x

        # 2) push every point of the track as deep into the region as possible
        def res_depth(x):
            (cx, cy), _ = camera_track(radec_to_vec(*x))
            return (region.max_depth - region.depth(cx, cy)) / np.sqrt(n)

        sol = least_squares(res_depth, p0, x_scale=[1e-2, 1e-2], diff_step=1e-6)

        # 3) maximise the *smallest* margin over the run, so no part of the track leaves the
        #    active modules if that can be avoided (least squares alone may trade one end for the rest)
        def neg_min_margin(x):
            (cx, cy), _ = camera_track(radec_to_vec(*x))
            d = region.depth(cx, cy)
            return -(d.min() + 1e-3 * d.mean())     # tiny mean term breaks ties smoothly

        from scipy.optimize import minimize
        best = sol.x
        dra = 0.05 / max(np.cos(np.deg2rad(sol.x[1])), 0.05)
        for step in (1.0, 0.3):   # two restarts with a shrinking simplex
            simplex = [best, best + [dra * step, 0], best + [0, 0.05 * step]]
            mm = minimize(neg_min_margin, best, method="Nelder-Mead",
                          options=dict(initial_simplex=simplex, xatol=1e-6, fatol=1e-4, maxiter=600))
            if mm.fun < neg_min_margin(best):
                best = mm.x

        # 4) if the track can't fit, keep it inside for as much of the run as possible instead
        if neg_min_margin(best) > 0:
            def score(x):   # (fraction of the run inside, smallest margin): bigger is better
                (cx, cy), _ = camera_track(radec_to_vec(*x))
                d = region.depth(cx, cy)
                return (d >= 0).mean(), d.min()

            def soft_inside(x):
                (cx, cy), _ = camera_track(radec_to_vec(*x))
                return -np.mean(1 / (1 + np.exp(-region.depth(cx, cy) / 4.0)))

            cands = [best, sol.x]
            for x0 in (sol.x, best):
                for step in (1.0, 0.3):
                    simplex = [x0, x0 + [dra * step, 0], x0 + [0, 0.05 * step]]
                    cands.append(minimize(soft_inside, x0, method="Nelder-Mead",
                                          options=dict(initial_simplex=simplex, xatol=1e-6, fatol=1e-6,
                                                       maxiter=600)).x)
            best = max(cands, key=score)

            # polish: same time inside, then the largest smallest-margin
            def lexi(x):
                f, dmin = score(x)
                return -(f * 1e4 + dmin)

            for step in (0.3, 0.1):
                simplex = [best, best + [dra * step, 0], best + [0, 0.05 * step]]
                mm = minimize(lexi, best, method="Nelder-Mead",
                              options=dict(initial_simplex=simplex, xatol=1e-6, fatol=1e-3, maxiter=400))
                if mm.fun < lexi(best):
                    best = mm.x
        p_icrs = radec_to_vec(*best)
    else:
        raise ValueError(anchor)

    (cx, cy), p = camera_track(p_icrs)
    P = Plan()
    P.minutes, P.times, P.cx, P.cy = minutes, times, cx, cy
    P.target = (tx, ty)
    P.region = region
    P.margin = region.depth(cx, cy)          # mm to the region edge, negative = outside
    P.anchor, P.parity = anchor, parity
    P.ra, P.dec = vec_to_radec(p_icrs)
    P.src_ra, P.src_dec = src_ra, src_dec
    P.p_alt, P.p_az = vec_to_altaz(p)
    P.s_alt, P.s_az = vec_to_altaz(s)
    P.dist = np.hypot(cx - tx, cy - ty)
    P.sep_deg = SkyCoord(P.ra * u.deg, P.dec * u.deg).separation(SkyCoord(src_ra * u.deg, src_dec * u.deg)).deg
    # field-rotation angle of the source about the optical axis, as seen on the camera
    P.theta = np.rad2deg(np.unwrap(np.arctan2(cy, cx)))
    P.rot = P.theta - P.theta[0]
    P.rate = np.gradient(P.theta, minutes)
    P.M = M
    return P


def elevation_alert(P):
    """Prominent warning text if the pointing goes below ELEV_MIN_DEG (or the source sets), else ''."""
    low = P.p_alt < ELEV_MIN_DEG
    if P.s_alt.min() < 0:
        i = int(np.argmax(P.s_alt < 0))
        return f"SOURCE BELOW THE HORIZON from +{P.minutes[i]:.0f} min ({P.times[i].strftime('%H:%M')} UTC)"
    if not low.any():
        return ""
    if low.all():
        return f"LOW ELEVATION: pointing is below {ELEV_MIN_DEG:.0f}° for the whole run (min {P.p_alt.min():.1f}°)"
    i = int(np.argmax(low)) if not low[0] else int(np.argmax(~low))
    when = "drops below" if not low[0] else "is below"
    tail = f"from +{P.minutes[i]:.0f} min ({P.times[i].strftime('%H:%M')} UTC)" if not low[0] \
        else f"until +{P.minutes[i]:.0f} min ({P.times[i].strftime('%H:%M')} UTC)"
    return f"LOW ELEVATION: pointing {when} {ELEV_MIN_DEG:.0f}° {tail}, min {P.p_alt.min():.1f}°"


def out_intervals(P):
    """[(i0, i1), ...] index ranges (inclusive) where the source is outside the active modules"""
    out = np.concatenate([[False], P.margin < 0, [False]])
    edges = np.flatnonzero(np.diff(out.astype(int)))
    return [(a, b - 1) for a, b in zip(edges[::2], edges[1::2])]


def region_alert(P):
    """Prominent warning text if the track leaves the active modules at any time in the run, else ''."""
    iv = out_intervals(P)
    if not iv:
        return ""
    hm = lambda i: P.times[i].strftime("%H:%M")
    step = P.minutes[1] - P.minutes[0] if len(P.minutes) > 1 else 0
    total = sum(P.minutes[b] - P.minutes[a] + step for a, b in iv)
    span = lambda a, b: (f"+{P.minutes[a]:.0f} min ({hm(a)} UTC)" if round(P.minutes[a]) == round(P.minutes[b])
                         else f"+{P.minutes[a]:.0f}…+{P.minutes[b]:.0f} min ({hm(a)}–{hm(b)} UTC)")
    spans = ", ".join(span(a, b) for a, b in iv[:3])
    more = f" and {len(iv) - 3} more" if len(iv) > 3 else ""
    return (f"OUT OF ACTIVE MODULES for {min(total, P.minutes[-1]):.0f} of {P.minutes[-1]:.0f} min: "
            f"{spans}{more}; worst {-P.margin.min():.0f} mm outside")


def assess(cam, P):
    """-> (level 'ok'|'warn'|'bad', headline, detail line)"""
    inside = (P.margin >= 0).mean()
    onpix = cam.on_pixel(P.cx, P.cy).mean()
    level = "ok" if inside == 1.0 else "bad"    # any time outside the active modules is an error
    headline = f"{100 * inside:.0f}% of the run in {P.region.label}"
    detail = (f"rotation {P.rot[-1]:+.0f}° · closest to edge {P.margin.min():+.0f} mm · "
              f"elev {P.p_alt.min():.0f}–{P.p_alt.max():.0f}°")
    notes = []
    if elevation_alert(P):
        level = "bad"
    if onpix < 0.95:
        notes.append(f"{100 * (1 - onpix):.0f}% on gaps/missing modules")
    if notes:
        detail += "\n⚠ " + "; ".join(notes)
    return level, headline, detail


def summary_text(cam, P, src_name=""):
    inside = P.margin >= 0
    onpix = cam.on_pixel(P.cx, P.cy)
    t0, t1 = P.times[0], P.times[-1]
    lt = lambda t: (t + ARIZONA_UTC_OFFSET * u.hour).strftime("%H:%M")
    lines = [
        f"Source   {src_name}  RA {P.src_ra:.5f}  Dec {P.src_dec:+.5f}",
        f"Run      {t0.strftime('%Y-%m-%d %H:%M:%S')} -> {t1.strftime('%H:%M:%S')} UTC "
        f"({lt(t0)}-{lt(t1)} MST), {P.minutes[-1]:.1f} min",
        f"Region   {P.region.label} [{region_spec(P.region.ids)}], pointing = {P.anchor}",
        f"         deepest point ({P.target[0]:.0f}, {P.target[1]:.0f}) mm, {P.region.max_depth:.0f} mm from the edge",
        f"Goal     RA {fmt_ra(P.ra)}  Dec {fmt_dec(P.dec)}  ({P.ra:.5f}, {P.dec:+.5f} deg)",
        f"         {P.sep_deg:.3f} deg from the source",
        f"Pointing Alt/Az start {P.p_alt[0]:5.1f}/{P.p_az[0]:5.1f}  end {P.p_alt[-1]:5.1f}/{P.p_az[-1]:5.1f} deg",
        f"Source   Alt/Az start {P.s_alt[0]:5.1f}/{P.s_az[0]:5.1f}  end {P.s_alt[-1]:5.1f}/{P.s_az[-1]:5.1f} deg",
        f"Rotation total {P.rot[-1]:+.2f} deg, rate {P.rate.min():+.3f} .. {P.rate.max():+.3f} deg/min",
        f"Margin   to region edge: min {P.margin.min():+.0f} mm, mean {P.margin.mean():+.0f} mm (negative = outside)",
        f"In region {100 * inside.mean():.0f}% of the run, on a live pixel {100 * onpix.mean():.0f}%",
    ]
    for alert in (region_alert(P), elevation_alert(P)):
        if alert:
            lines.append("!! " + alert)
    return "\n".join(lines)


def run_log_row(P, src_name):
    """one row in the column order of pSCT_Run_Log (run number / threshold left blank)"""
    t0 = P.times[0].to_datetime()
    hms = lambda d: d.strftime("%I:%M:%S %p").lstrip("0")
    dec = fmt_dec(P.dec).lstrip("+")
    return ",".join([f"{t0.month}/{t0.day}/{t0:%y}", "", f"{P.minutes[-1]:.0f}", "", src_name,
                     hms(t0), hms(t0), fmt_ra(P.ra), dec, f"sector_track {P.anchor} [{region_spec(P.region.ids)}]"])


def write_csv(path, P):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_utc", "minutes", "cam_x_mm", "cam_y_mm", "margin_mm", "rotation_deg",
                    "rot_rate_deg_per_min", "point_alt", "point_az", "src_alt", "src_az", "goal_ra", "goal_dec"])
        for i in range(len(P.minutes)):
            w.writerow([P.times[i].isot, f"{P.minutes[i]:.3f}", f"{P.cx[i]:.2f}", f"{P.cy[i]:.2f}",
                        f"{P.margin[i]:.2f}", f"{P.rot[i]:.4f}", f"{P.rate[i]:.4f}", f"{P.p_alt[i]:.4f}",
                        f"{P.p_az[i]:.4f}", f"{P.s_alt[i]:.4f}", f"{P.s_az[i]:.4f}",
                        f"{P.ra:.6f}", f"{P.dec:.6f}"])


# ----------------------------------------------------------------------------
# Plotting (shared by the window and --png)
# ----------------------------------------------------------------------------
def color_modules(mods, cam, ids):
    """selected modules filled amber, the rest outlined grey"""
    sel = np.array([mid in ids for mid in cam.module_ids])
    mods.set_facecolors(np.where(sel[:, None], [0.95, 0.79, 0.30, 0.30], [0, 0, 0, 0]))
    mods.set_edgecolors(np.where(sel[:, None], [0.83, 0.63, 0.09, 1.0], [0.60, 0.63, 0.65, 1.0]))
    mods.set_linewidths(np.where(sel, 0.9, 0.4))


def draw_camera(ax, cam, region):
    import matplotlib.patches as mpatches
    from matplotlib.collections import PatchCollection

    pix = [mpatches.Rectangle((x, y), cam.pix, cam.pix) for x, y in zip(cam.pix_x, cam.pix_y)]
    ax.add_collection(PatchCollection(pix, facecolor="#9aa3ad", edgecolor="none", alpha=0.22, zorder=1))
    mods = PatchCollection([mpatches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1]) for b in cam.modules],
                           zorder=3)
    ax.add_collection(mods)
    color_modules(mods, cam, region.ids)
    used = {s for s, _ in region.ids}
    for s, b in cam.sectors.items():
        ax.add_patch(mpatches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                        edgecolor="#6b7280", lw=0.8, zorder=3))
        ax.text(b[0] + 6, b[3] - 6, f"S{s}", va="top", ha="left", fontsize=8,
                color="#b8860b" if s in used else "#6b7280", zorder=4, clip_on=True)
    return mods


VIEW_MAX_HALF = 430.0   # zoomed all the way out: the whole camera (+ a little margin), in mm


def clamp_view(cam, xlim, ylim):
    """Square view limits, no smaller than one sector and no larger than the whole camera,
    kept on the camera.  -> (xlim, ylim)"""
    b = cam.sectors[4]
    smin = max(b[2] - b[0], b[3] - b[1]) / 2 + 12      # one sector plus a thin border
    half = max(xlim[1] - xlim[0], ylim[1] - ylim[0]) / 2
    half = float(np.clip(half, smin, VIEW_MAX_HALF))
    lim = VIEW_MAX_HALF - half
    mx = float(np.clip((xlim[0] + xlim[1]) / 2, -lim, lim))
    my = float(np.clip((ylim[0] + ylim[1]) / 2, -lim, lim))
    return (mx - half, mx + half), (my - half, my + half)


def make_figure(fig, cam, P, src_name="", stars=None, t_index=0, zoom=True, details=False):
    """(Re)draw everything on fig. Returns dict of artists for fast time updates."""
    fig.clear()
    if details:
        gs = fig.add_gridspec(3, 2, width_ratios=[1.6, 1], hspace=0.5, wspace=0.3,
                              left=0.07, right=0.93, top=0.92, bottom=0.08)
        ax = fig.add_subplot(gs[:, 0])
        side = [fig.add_subplot(gs[i, 1]) for i in range(3)]
    else:
        ax = fig.add_axes([0.08, 0.07, 0.88, 0.85])
        side = []

    mods = draw_camera(ax, cam, P.region)
    tx, ty = P.target
    ax.plot(0, 0, marker="+", color="#374151", ms=10, mew=1.2, zorder=5)
    if P.anchor == "start":   # the point the source is put on at the start
        ax.plot(tx, ty, marker="x", color="#d4a017", ms=10, mew=2, zorder=5)
    if P.anchor == "centroid":   # module centroid (target) and the middle of the track (should coincide)
        gx, gy = P.region.centroid
        mx, my = track_middle(P.cx, P.cy)
        ax.plot(gx, gy, marker="P", color="#b8860b", ms=11, mec="white", mew=0.8, zorder=9,
                label="centroid of active modules", ls="none")
        ax.plot(mx, my, marker="o", mfc="none", mec="#1d4ed8", ms=13, mew=1.5,
                zorder=9, label="middle of the track (halfway along the arc)", ls="none")
    r = np.hypot(P.cx[0], P.cy[0])  # field rotation moves the source along this circle
    ph = np.linspace(0, 2 * np.pi, 400)
    ax.plot(r * np.cos(ph), r * np.sin(ph), ls=":", color="#9ca3af", lw=0.8, zorder=4)

    ax.plot(P.cx, P.cy, "-", color="#1d4ed8", lw=2.2, alpha=0.85, zorder=6, solid_capstyle="round")
    out = P.margin < 0
    if out.any():   # parts of the run outside the active modules: thick red with white dashes
        ox_, oy_ = np.where(out, P.cx, np.nan), np.where(out, P.cy, np.nan)
        ax.plot(ox_, oy_, "-", color="#dc2626", lw=6, zorder=7.4, solid_capstyle="round",
                label="outside active modules")
        ax.plot(ox_, oy_, "--", color="white", lw=1.5, zorder=7.45)
    low = P.p_alt < ELEV_MIN_DEG
    if low.any():   # part of the run below the elevation limit: draw it red
        ax.plot(np.where(low, P.cx, np.nan), np.where(low, P.cy, np.nan), "-", color="#7f1d1d", lw=3,
                zorder=7.5, solid_capstyle="round", label=f"below {ELEV_MIN_DEG:.0f}° elevation")
    if out.any() or low.any() or P.anchor == "centroid":
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.plot(P.cx[0], P.cy[0], "o", mfc="white", mec="#1d4ed8", ms=8, mew=2, zorder=8)
    ax.plot(P.cx[-1], P.cy[-1], "s", mfc="#1d4ed8", mec="#1d4ed8", ms=7, zorder=8)
    tick = 5 if P.minutes[-1] > 12 else 1
    last = (P.cx[0], P.cy[0])
    for m in np.arange(tick, P.minutes[-1] - 0.5 * tick + 1e-6, tick):
        i = int(np.argmin(np.abs(P.minutes - m)))
        ax.plot(P.cx[i], P.cy[i], "o", color="#1d4ed8", ms=3.5, zorder=7)
        if np.hypot(P.cx[i] - last[0], P.cy[i] - last[1]) >= 18:   # skip labels that would overlap
            ax.annotate(f"{m:.0f}′", (P.cx[i], P.cy[i]), xytext=(4, 5), textcoords="offset points",
                        fontsize=7.5, color="#1e3a8a", zorder=9)
            last = (P.cx[i], P.cy[i])
    ax.annotate("start", (P.cx[0], P.cy[0]), xytext=(-6, -12), textcoords="offset points",
                fontsize=7.5, color="#1e3a8a", ha="right", zorder=9)
    ax.annotate("end", (P.cx[-1], P.cy[-1]), xytext=(6, -12), textcoords="offset points",
                fontsize=7.5, color="#1e3a8a", zorder=9)

    star_art = ax.scatter([], [], marker="*", s=[], color="#ffd23f", edgecolor="#5c4300", lw=0.7,
                          alpha=0.95, zorder=6.5)
    now_marker, = ax.plot([], [], "o", color="#dc2626", ms=9, zorder=10)

    # orientation arrows (axes-fraction coords so they stay visible when zoomed)
    ox, oy, L = 0.04, 0.95, 0.07
    kw = dict(xycoords="axes fraction", textcoords="axes fraction",
              arrowprops=dict(arrowstyle="->", color="#6b7280", lw=1.2), zorder=11)
    ax.annotate("", (ox, oy - L), (ox, oy), **kw)
    ax.text(ox + 0.01, oy - L, "Zenith", color="#6b7280", fontsize=7.5, va="top", transform=ax.transAxes)
    x_from, x_to = (ox, ox + L) if P.parity > 0 else (ox + L, ox)
    ax.annotate("", (x_to, oy), (x_from, oy), **kw)
    ax.text(ox + L + 0.01, oy, "+Az" if P.parity > 0 else "−Az", color="#6b7280", fontsize=7.5,
            va="center", transform=ax.transAxes)

    alerts = [a for a in (region_alert(P), elevation_alert(P)) if a]
    if alerts:
        import textwrap
        msg = "\n".join(textwrap.fill("⚠ " + a, 70) for a in alerts)
        ax.text(0.5, 0.02, msg, transform=ax.transAxes, ha="center", va="bottom", fontsize=10,
                weight="bold", color="white", zorder=12,
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#dc2626", edgecolor="none"))
    if region_alert(P):   # red frame round the plot: impossible to miss
        for sp in ax.spines.values():
            sp.set_color("#dc2626")
            sp.set_linewidth(4)

    ax.set_aspect("equal")
    if zoom:
        boxes = [b for mid, b in zip(cam.module_ids, cam.modules) if mid in P.region.ids]
        pad = 50
        xs = np.concatenate([[min(b[0] for b in boxes) - pad, max(b[2] for b in boxes) + pad], P.cx])
        ys = np.concatenate([[min(b[1] for b in boxes) - pad, max(b[3] for b in boxes) + pad], P.cy])
        xl, yl = clamp_view(cam, (xs.min(), xs.max()), (ys.min(), ys.max()))
        ax.set_xlim(xl)
        ax.set_ylim(yl)
    else:
        ax.set_xlim(-VIEW_MAX_HALF, VIEW_MAX_HALF)
        ax.set_ylim(-VIEW_MAX_HALF, VIEW_MAX_HALF)
    ax.set_xlabel("Horizontal [mm]", fontsize=8, color="#6b7280")
    ax.set_ylabel("Vertical [mm]", fontsize=8, color="#6b7280")
    ax.tick_params(labelsize=7, colors="#6b7280")
    if not region_alert(P):
        for sp in ax.spines.values():
            sp.set_color("#d1d5db")
    extra = "" if P.anchor == "optimal" else f", {P.anchor}"
    extra += "" if P.parity > 0 else ", mirrored"
    ax.set_title(f"{src_name}   RA {fmt_ra(P.ra)}  Dec {fmt_dec(P.dec)}\n"
                 f"{P.times[0].strftime('%Y-%m-%d %H:%M')} UTC, {P.minutes[-1]:.0f} min{extra}",
                 fontsize=9, color="#374151")

    vlines = []
    if side:
        a1, a2, a3 = side
        a1.plot(P.minutes, P.rot, color="#1d4ed8")
        a1.set_ylabel("rotation [deg]", fontsize=8)
        a2.plot(P.minutes, P.rate, color="#7c3aed")
        a2.set_ylabel("rate [deg/min]", fontsize=8)
        a3.plot(P.minutes, P.margin, color="#d4a017")
        a3.axhline(0, color="#b8860b", lw=0.8, ls="--")
        a3.set_ylabel("margin to edge [mm]", fontsize=8, color="#b8860b")
        a3.set_xlabel("minutes from start", fontsize=8)
        a3b = a3.twinx()
        a3b.plot(P.minutes, P.p_alt, color="#15803d", lw=1)
        a3b.axhspan(min(P.p_alt.min(), ELEV_MIN_DEG) - 5, ELEV_MIN_DEG, color="#dc2626", alpha=0.12, lw=0)
        a3b.set_ylabel("elevation [deg]", fontsize=8, color="#15803d")
        a3b.tick_params(labelsize=7)
        for a in side:
            a.grid(alpha=0.3)
            a.tick_params(labelsize=7)
            vlines.append(a.axvline(np.nan, color="#dc2626", lw=1))

    arts = dict(ax=ax, stars=star_art, star_txt=[], now=now_marker, vlines=vlines, modules=mods)
    update_time_marker(fig, arts, cam, P, stars, t_index)
    return arts


def update_time_marker(fig, arts, cam, P, stars, i):
    i = int(np.clip(i, 0, len(P.minutes) - 1))
    arts["now"].set_data([P.cx[i]], [P.cy[i]])
    for v in arts["vlines"]:
        v.set_xdata([P.minutes[i], P.minutes[i]])
    for t in arts["star_txt"]:
        t.remove()
    arts["star_txt"].clear()
    if stars is not None:
        names, svec, mag = stars
        p = np.einsum("ij,j->i", P.M[i], radec_to_vec(P.ra, P.dec))
        sv = np.einsum("ij,nj->ni", P.M[i], svec)
        near = (sv @ p) > np.cos(np.deg2rad(cam.fov / 2 * 1.45))
        xi, eta = gnomonic(p[None, :], sv[near])
        x, y = P.parity * xi * cam.mm_per_deg, -eta * cam.mm_per_deg
        arts["stars"].set_offsets(np.c_[x, y] if len(x) else np.empty((0, 2)))
        arts["stars"].set_sizes(np.clip(260 * 10 ** (-0.2 * (mag[near] - 4.0)), 35, 320))
        for xx, yy, nm, mm in zip(x, y, names[near], mag[near]):
            if mm <= 7.5 and abs(xx) < 420 and abs(yy) < 420:
                arts["star_txt"].append(arts["ax"].text(xx + 6, yy + 6, f"{nm} ({mm:.1f})", fontsize=7,
                                                        color="#8a6d00", zorder=9, clip_on=True))
    else:
        arts["stars"].set_offsets(np.empty((0, 2)))
    fig.canvas.draw_idle()


# ----------------------------------------------------------------------------
# Window
# ----------------------------------------------------------------------------
def load_prefs():
    try:
        return json.loads(PREFS.read_text())
    except Exception:
        return {}


def save_prefs(d):
    try:
        PREFS.write_text(json.dumps(d, indent=1))
    except Exception:
        pass


def run_gui(args, cfg, cam):
    import queue
    import threading
    import tkinter as tk
    import tkinter.font as tkfont
    from tkinter import filedialog, ttk

    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.figure import Figure

    presets = load_sources(args.sources)
    prefs = load_prefs()
    root = tk.Tk()
    root.title("pSCT sector tracking")
    root.geometry("1280x820")
    root.minsize(980, 640)

    fams = set(tkfont.families())
    mono = next((f for f in ("Menlo", "SF Mono", "DejaVu Sans Mono", "Consolas") if f in fams), "Courier")
    f_big = tkfont.Font(family=mono, size=19, weight="bold")
    f_small = tkfont.nametofont("TkDefaultFont").copy()
    f_small.configure(size=max(9, f_small.cget("size") - 1))
    f_head = tkfont.nametofont("TkDefaultFont").copy()
    f_head.configure(weight="bold")
    GREY = "#6b7280"
    LEVEL_COLOR = {"ok": "#15803d", "warn": "#b45309", "bad": "#b91c1c", "busy": GREY}

    def pref(key, default):
        return prefs.get(key, default)

    # ---- state ----
    V = dict(
        source=tk.StringVar(value=args.source or pref("source", presets[0]["name"])),
        start=tk.StringVar(value=args.start if args.start != "now" else "now"),
        dur=tk.StringVar(value=f"{args.duration:g}" if args.duration else pref("dur", "30")),
        region=tk.StringVar(value=args.region or pref("region", str(pref("sector", 7)))),
        anchor=tk.StringVar(value="check" if args.check else "start" if args.start_anchor else
                            "optimal" if args.stay_inside else "centroid"),
        check=tk.StringVar(value=args.check or ""),
        mirror=tk.BooleanVar(value=args.mirror or pref("mirror", False)),
        details=tk.BooleanVar(value=pref("details", False)),
        full=tk.BooleanVar(value=pref("full", False)),
        stars=tk.BooleanVar(value=pref("stars", True)),
        maglim=tk.StringVar(value=pref("maglim", "8.2") if pref("maglim", "8.2") != "5.5" else "8.2"),
        step=tk.StringVar(value=f"{args.step:g}" if args.step else pref("step", "0.5")),
    )
    S = dict(P=None, arts=None, name="", catalog=None, gen=0, after=None, more=pref("more", False),
             view=None, drag=None)   # view: limits the user zoomed/panned to, kept across redraws
    results = queue.Queue()

    # ---- layout ----
    left = ttk.Frame(root, padding=(16, 14, 12, 14))
    left.pack(side=tk.LEFT, fill=tk.Y)
    right = ttk.Frame(root, padding=(0, 8, 8, 8))
    right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    def row_label(parent, text, r):
        ttk.Label(parent, text=text, foreground=GREY).grid(row=r, column=0, sticky="w", pady=3, padx=(0, 8))

    form = ttk.Frame(left)
    form.pack(fill=tk.X)
    form.columnconfigure(1, weight=1)

    row_label(form, "Source", 0)
    e_src = ttk.Entry(form, textvariable=V["source"], width=24)
    e_src.grid(row=0, column=1, columnspan=3, sticky="we")
    src_hint = ttk.Label(form, text="name or RA Dec · Enter to look up", foreground=GREY, font=f_small)
    src_hint.grid(row=1, column=1, columnspan=3, sticky="w")

    row_label(form, "Start (UTC)", 2)
    e_start = ttk.Entry(form, textvariable=V["start"], width=19)
    e_start.grid(row=2, column=1, sticky="we")

    def nudge(mins):
        t = parse_time(V["start"].get()) + mins * u.min
        V["start"].set(t.strftime("%Y-%m-%d %H:%M"))

    ttk.Button(form, text="−10", width=3, command=lambda: nudge(-10)).grid(row=2, column=2, padx=(4, 0))
    ttk.Button(form, text="+10", width=3, command=lambda: nudge(10)).grid(row=2, column=3, padx=(2, 0))
    lbl_local = ttk.Label(form, text="", foreground=GREY, font=f_small)
    lbl_local.grid(row=3, column=1, columnspan=3, sticky="w")

    row_label(form, "Duration (min)", 4)
    ttk.Entry(form, textvariable=V["dur"], width=6).grid(row=4, column=1, sticky="w")
    ttk.Label(form, text="the period checked for leaving the active modules", foreground=GREY,
              font=f_small).grid(row=5, column=1, columnspan=3, sticky="w")

    row_label(form, "Optimise", 6)
    of = ttk.Frame(form)
    of.grid(row=6, column=1, columnspan=3, sticky="w", pady=(3, 0))
    for val, txt_ in (("centroid", "Middle of track on module centroid"), ("optimal", "Stay in active modules")):
        ttk.Radiobutton(of, text=txt_, value=val, variable=V["anchor"]).pack(anchor="w")
    ttk.Label(form, text="click modules on the camera to make them active", foreground=GREY,
              font=f_small).grid(row=7, column=1, columnspan=3, sticky="w")

    # result card
    card = ttk.Frame(left, padding=(0, 18, 0, 6))
    card.pack(fill=tk.X)
    lbl_card = ttk.Label(card, text="TRACK", foreground=GREY, font=f_small)
    lbl_card.grid(row=0, column=0, sticky="w")
    lbl_ra = ttk.Label(card, text="RA   —", font=f_big)
    lbl_ra.grid(row=1, column=0, sticky="w")
    lbl_dec = ttk.Label(card, text="Dec  —", font=f_big)
    lbl_dec.grid(row=2, column=0, sticky="w")
    btn_copy = ttk.Button(card, text="Copy", width=6, command=lambda: copy_goal())
    btn_copy.grid(row=1, column=1, rowspan=2, padx=(10, 0))

    status = ttk.Frame(left, padding=(0, 6, 0, 0))
    status.pack(fill=tk.X)
    lbl_dot = tk.Label(status, text="●", fg=GREY, font=f_head)
    lbl_dot.grid(row=0, column=0, sticky="nw")
    lbl_head = ttk.Label(status, text="", font=f_head)
    lbl_head.grid(row=0, column=1, sticky="w")
    lbl_detail = ttk.Label(status, text="", foreground=GREY, font=f_small, wraplength=300, justify="left")
    lbl_detail.grid(row=1, column=1, sticky="w")

    # "More" drawer
    btn_more = ttk.Button(left, text="", style="Toolbutton", command=lambda: toggle_more())
    btn_more.pack(anchor="w", pady=(18, 4))
    more = ttk.Frame(left)

    m = ttk.Frame(more)
    m.pack(fill=tk.X)
    m.columnconfigure(1, weight=1)
    row_label(m, "Region", 0)
    sf = ttk.Frame(m)
    sf.grid(row=0, column=1, sticky="we", pady=(3, 6))
    sf_top = ttk.Frame(sf)
    sf_top.pack(anchor="w")
    ttk.Entry(sf_top, textvariable=V["region"], width=18).pack(side=tk.LEFT)
    ttk.Button(sf_top, text="Reset", width=6,
               command=lambda: V["region"].set(str(pref("sector", 7)))).pack(side=tk.LEFT, padx=(6, 0))
    ttk.Label(sf, text="or click modules on the camera · 7   4,7   7, 4-12   4-0..9", foreground=GREY,
              font=f_small).pack(anchor="w")

    row_label(m, "Pointing", 1)
    pf = ttk.Frame(m)
    pf.grid(row=1, column=1, sticky="w")
    for val, txt in (("start", "Centred at start"), ("check", "Check:")):
        ttk.Radiobutton(pf, text=txt, value=val, variable=V["anchor"]).pack(side=tk.LEFT, padx=(0, 6))
    e_check = ttk.Entry(m, textvariable=V["check"], width=30)
    e_check.grid(row=2, column=1, sticky="we")
    ttk.Label(m, text="Goal RA Dec to check, e.g. from the run log", foreground=GREY,
              font=f_small).grid(row=3, column=1, sticky="w")

    row_label(m, "Show", 4)
    shf = ttk.Frame(m)
    shf.grid(row=4, column=1, sticky="w")
    ttk.Checkbutton(shf, text="Graphs", variable=V["details"]).pack(side=tk.LEFT, padx=(0, 6))
    ttk.Checkbutton(shf, text="Whole camera", variable=V["full"]).pack(side=tk.LEFT, padx=(0, 6))
    ttk.Checkbutton(shf, text="Mirror L/R", variable=V["mirror"]).pack(side=tk.LEFT)
    shf2 = ttk.Frame(m)
    shf2.grid(row=5, column=1, sticky="w")
    have_cat = bool(args.catalog)
    ttk.Checkbutton(shf2, text="Stars to mag", variable=V["stars"],
                    state="normal" if have_cat else "disabled").pack(side=tk.LEFT)
    ttk.Entry(shf2, textvariable=V["maglim"], width=4).pack(side=tk.LEFT, padx=(2, 10))
    ttk.Label(shf2, text="step", foreground=GREY).pack(side=tk.LEFT)
    ttk.Entry(shf2, textvariable=V["step"], width=4).pack(side=tk.LEFT, padx=2)
    ttk.Label(shf2, text="min", foreground=GREY).pack(side=tk.LEFT)
    if not have_cat:
        ttk.Label(m, text="put hyg_v42.csv next to this script for stars", foreground=GREY,
                  font=f_small).grid(row=6, column=1, sticky="w")

    ef = ttk.Frame(more, padding=(0, 10, 0, 6))
    ef.pack(fill=tk.X)
    ttk.Button(ef, text="Save PNG", command=lambda: save_png()).pack(side=tk.LEFT, padx=(0, 4))
    ttk.Button(ef, text="Save CSV", command=lambda: save_csv()).pack(side=tk.LEFT, padx=4)
    ttk.Button(ef, text="Copy run-log row", command=lambda: copy_logrow()).pack(side=tk.LEFT, padx=4)

    txt = tk.Text(more, height=11, width=58, font=(mono, 9), wrap="none", relief="flat",
                  background=root.cget("background"), borderwidth=0)
    txt.pack(fill=tk.BOTH, expand=True)

    # warning banner: leaving the active modules / low elevation (hidden unless needed)
    f_banner = tkfont.nametofont("TkDefaultFont").copy()
    f_banner.configure(size=f_banner.cget("size") + 5, weight="bold")
    banner = tk.Label(right, text="", bg="#dc2626", fg="white", font=f_banner, anchor="w", justify="left",
                      padx=14, pady=12, wraplength=900)

    # plot area
    fig = Figure(figsize=(9, 7.4))
    canvas = FigureCanvasTkAgg(fig, master=right)
    class Toolbar(NavigationToolbar2Tk):
        toolitems = [t for t in NavigationToolbar2Tk.toolitems if t[0] in ("Home", "Save")]

        def home(self, *a):   # back to the automatic view
            S["view"] = None
            redraw()

    toolbar = Toolbar(canvas, right, pack_toolbar=False)
    toolbar.update()
    toolbar.pack(side=tk.BOTTOM, fill=tk.X)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    tbar = ttk.Frame(right, padding=(8, 4, 8, 0))
    tbar.pack(fill=tk.X)
    slider = ttk.Scale(tbar, from_=0, to=1, orient=tk.HORIZONTAL, command=lambda v_: on_slide())
    slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
    lbl_time = ttk.Label(tbar, text="", foreground=GREY, width=38, anchor="e")
    lbl_time.pack(side=tk.RIGHT)
    lbl_nav = ttk.Label(right, text="", foreground=GREY, font=f_small, padding=(8, 0))
    lbl_nav.pack(side=tk.BOTTOM, anchor="w")

    # ---- behaviour ----
    def toggle_more():
        S["more"] = not S["more"]
        btn_more.config(text=("▾ Less" if S["more"] else "▸ More"))
        if S["more"]:
            more.pack(fill=tk.BOTH, expand=True)
        else:
            more.pack_forget()

    S["more"] = not S["more"]
    toggle_more()

    def get_stars():
        if not (V["stars"].get() and args.catalog):
            return None
        if S["catalog"] is None:
            names, ra, dec, mag = load_hyg(args.catalog, mag_limit=9.0)
            S["catalog"] = (names, radec_to_vec(ra, dec), mag)
        names, vec, mag = S["catalog"]
        try:
            k = mag <= float(V["maglim"].get())
        except ValueError:
            k = mag <= 8.2
        return names[k], vec[k], mag[k]

    def t_index():
        P = S["P"]
        return 0 if P is None else int(round(float(slider.get()))) if len(P.minutes) > 1 else 0

    def redraw():
        P = S["P"]
        if P is None:
            return
        zoom = not V["full"].get()
        S["arts"] = make_figure(fig, cam, P, S["name"], stars=get_stars(),
                                t_index=t_index(), zoom=zoom, details=V["details"].get())
        if S["view"]:
            xl, yl = clamp_view(cam, *S["view"])
            S["arts"]["ax"].set_xlim(xl)
            S["arts"]["ax"].set_ylim(yl)
        lbl_nav.config(text="click a module to make it active / inactive  ·  scroll = zoom (one sector … "
                            "whole camera)  ·  drag = pan  ·  double-click = reset view")
        canvas.draw_idle()

    def on_slide():
        P = S["P"]
        if P is None or S["arts"] is None:
            return
        i = min(t_index(), len(P.minutes) - 1)
        update_time_marker(fig, S["arts"], cam, P, get_stars(), i)
        lbl_time.config(text=f"+{P.minutes[i]:.0f} min · {P.times[i].strftime('%H:%M')} UTC · "
                             f"rot {P.rot[i]:+.0f}° · {P.margin[i]:+.0f} mm to edge")

    def main_ax(ev):
        ax = (S["arts"] or {}).get("ax")
        return ax if ax is not None and ev.inaxes is ax and ev.xdata is not None else None

    def remember_view(ax):
        S["view"] = (tuple(ax.get_xlim()), tuple(ax.get_ylim()))

    def toggle_module(x, y):
        mid = cam.module_at(x, y)
        if mid is None:
            return
        try:
            ids = set(parse_region(V["region"].get()))
        except ValueError:
            ids = set()
        ids ^= {mid}
        if not ids:
            return
        color_modules(S["arts"]["modules"], cam, ids)   # instant feedback; re-optimises right after
        canvas.draw_idle()
        S["last_toggle"] = (x, y, time.monotonic())
        V["region"].set(region_spec(ids))

    def on_press(ev):
        ax = main_ax(ev)
        if ax is None or ax.get_navigate_mode() or ev.button != 1:
            return
        now, prev = time.monotonic(), S.get("last_press")
        S["last_press"] = (ev.x, ev.y, now)
        double = ev.dblclick or (prev is not None and now - prev[2] < 0.45
                                 and np.hypot(ev.x - prev[0], ev.y - prev[1]) < 6)
        if double:
            S["last_press"] = None
            last = S.pop("last_toggle", None)
            if last and time.monotonic() - last[2] < 0.8:
                toggle_module(last[0], last[1])        # undo the first click of the double-click
                S.pop("last_toggle", None)
            S["view"], S["drag"] = None, None
            redraw()
            return
        S["drag"] = dict(x=ev.x, y=ev.y, xlim=ax.get_xlim(), ylim=ax.get_ylim(),
                         inv=ax.transData.inverted(), moved=False, data=(ev.xdata, ev.ydata))

    def on_motion(ev):
        d = S["drag"]
        if d is None:
            return
        if not d["moved"] and np.hypot(ev.x - d["x"], ev.y - d["y"]) < 5:
            return
        d["moved"] = True
        x0, y0 = d["inv"].transform((d["x"], d["y"]))
        x1, y1 = d["inv"].transform((ev.x, ev.y))
        ax = S["arts"]["ax"]
        xl, yl = clamp_view(cam, (d["xlim"][0] - (x1 - x0), d["xlim"][1] - (x1 - x0)),
                            (d["ylim"][0] - (y1 - y0), d["ylim"][1] - (y1 - y0)))
        ax.set_xlim(xl)
        ax.set_ylim(yl)
        canvas.draw_idle()

    def on_release(ev):
        ax = (S["arts"] or {}).get("ax")
        if ax is not None and ax.get_navigate_mode():   # toolbar pan/zoom finished
            remember_view(ax)
            return
        d, S["drag"] = S["drag"], None
        if d is None or S["P"] is None:
            return
        if d["moved"]:
            remember_view(ax)
        else:
            toggle_module(*d["data"])

    def on_scroll(ev):
        ax = main_ax(ev)
        if ax is None:
            return
        f = 0.8 if ev.button == "up" else 1.25
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        xl, yl = clamp_view(cam, (ev.xdata + (x0 - ev.xdata) * f, ev.xdata + (x1 - ev.xdata) * f),
                            (ev.ydata + (y0 - ev.ydata) * f, ev.ydata + (y1 - ev.ydata) * f))
        ax.set_xlim(xl)
        ax.set_ylim(yl)
        remember_view(ax)
        canvas.draw_idle()

    canvas.mpl_connect("button_press_event", on_press)
    canvas.mpl_connect("motion_notify_event", on_motion)
    canvas.mpl_connect("button_release_event", on_release)
    canvas.mpl_connect("scroll_event", on_scroll)

    def set_status(level, head, detail=""):
        lbl_dot.config(fg=LEVEL_COLOR[level])
        lbl_head.config(text=head)
        lbl_detail.config(text=detail)

    def snapshot():
        return {k: (var.get()) for k, var in V.items()}

    def schedule(delay=500):
        if S["after"]:
            root.after_cancel(S["after"])
        S["after"] = root.after(delay, start_compute)

    def start_compute():
        S["after"] = None
        S["gen"] += 1
        gen, snap = S["gen"], snapshot()
        set_status("busy", "working…", lbl_detail.cget("text"))

        def work():
            try:
                name, ra, dec = resolve_source(snap["source"], presets)
                try:
                    t0 = parse_time(snap["start"])
                except Exception:
                    raise ValueError("start time: use 2026-04-21 04:15 or now") from None
                region = cam.region(parse_region(snap["region"]))
                check = None
                if snap["anchor"] == "check":
                    check = parse_coords(snap["check"])
                    if check is None:
                        raise ValueError("enter the Goal RA Dec to check (More ▸ Pointing)")
                dur = number(snap["dur"], "duration")
                if not 0 < dur <= 600:
                    raise ValueError("duration must be between 0 and 600 min")
                P = plan_track(cfg, cam, ra, dec, t0, dur, max(number(snap["step"] or 0.5, "step"), 0.05), region,
                               snap["anchor"], -1 if snap["mirror"] else 1, check)
                results.put((gen, P, name, None))
            except Exception as e:
                results.put((gen, None, None, str(e) or type(e).__name__))

        threading.Thread(target=work, daemon=True).start()

    def poll():
        try:
            while True:
                gen, P, name, err = results.get_nowait()
                if gen != S["gen"]:
                    continue  # a newer request is on its way
                if err:
                    set_status("bad", "Can't compute", err)
                    continue
                S["P"], S["name"] = P, name
                src_hint.config(text=lookup_note(V["source"].get()) or "name or RA Dec · Enter to look up")
                lbl_card.config(text={"optimal": "TRACK  (stay in active modules)",
                                      "centroid": "TRACK  (middle on module centroid)",
                                      "start": "TRACK  (centred at start)",
                                      "check": "CHECKING THIS POINTING"}[P.anchor])
                lbl_ra.config(text=f"RA   {fmt_ra(P.ra)}")
                lbl_dec.config(text=f"Dec {fmt_dec(P.dec)}")
                set_status(*assess(cam, P))
                alerts = [a for a in (region_alert(P), elevation_alert(P)) if a]
                if alerts:
                    banner.config(text="\n".join("⚠  " + a for a in alerts))
                    banner.pack(side=tk.TOP, fill=tk.X, before=canvas.get_tk_widget())
                else:
                    banner.pack_forget()
                slider.config(to=len(P.minutes) - 1)
                if t_index() > len(P.minutes) - 1:
                    slider.set(len(P.minutes) - 1)
                txt.delete("1.0", tk.END)
                txt.insert(tk.END, summary_text(cam, P, name))
                redraw()
                on_slide()
        except queue.Empty:
            pass
        root.after(60, poll)

    def update_local(*_):
        s = V["start"].get().strip()
        try:
            t = parse_time(s)
            lbl_local.config(text=("now · " if s.lower() in ("", "now") else "")
                             + (t + ARIZONA_UTC_OFFSET * u.hour).strftime("%a %d %b %H:%M MST"))
        except Exception:
            lbl_local.config(text="format: 2026-04-21 04:15  or  now")

    def source_typed(*_):
        # look up names only on Enter / leaving the box; coordinates and presets update live
        s = V["source"].get().strip()
        key = s.lower().replace(" ", "")
        if parse_coords(s) or any(p["name"].lower().replace(" ", "") == key for p in presets):
            schedule()

    for k in ("start", "dur", "region", "anchor", "check", "mirror", "step"):
        V[k].trace_add("write", lambda *_: schedule())
    def view_mode_changed(*_):
        S["view"] = None
        redraw()

    V["details"].trace_add("write", lambda *_: redraw())
    V["full"].trace_add("write", view_mode_changed)
    for k in ("stars", "maglim"):
        V[k].trace_add("write", lambda *_: on_slide())
    V["start"].trace_add("write", update_local)
    V["source"].trace_add("write", source_typed)
    e_src.bind("<Return>", lambda e: schedule(0))
    e_src.bind("<FocusOut>", lambda e: schedule(0))
    root.bind("<Return>", lambda e: schedule(0))

    def copy_text(s, btn=None):
        root.clipboard_clear()
        root.clipboard_append(s)
        if btn is not None:
            old = btn.cget("text")
            btn.config(text="✓")
            root.after(900, lambda: btn.config(text=old))

    def copy_goal():
        if S["P"] is not None:
            copy_text(f"{fmt_ra(S['P'].ra)} {fmt_dec(S['P'].dec)}", btn_copy)

    def copy_logrow():
        if S["P"] is not None:
            copy_text(run_log_row(S["P"], S["name"]))

    def save_png():
        if S["P"] is None:
            return
        f = filedialog.asksaveasfilename(defaultextension=".png", initialfile=f"{S['name']}_track.png")
        if f:
            fig.savefig(f, dpi=200)

    def save_csv():
        if S["P"] is None:
            return
        f = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=f"{S['name']}_track.csv")
        if f:
            write_csv(f, S["P"])

    def on_close():
        snap = snapshot()
        for k in ("start", "check", "anchor"):  # always open at "now", middle-on-centroid mode
            snap.pop(k, None)
        snap["more"] = S["more"]
        save_prefs(snap)
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    update_local()
    poll()
    root.after(50, lambda: schedule(0))
    root.mainloop()


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Goal RA/Dec that keeps a source in part of the pSCT camera during a run.",
        epilog="With no source the window opens. Site: FLWO. See the top of this file for details.")
    ap.add_argument("source", nargs="?", help="name (Mrk421) or coordinates ('166.11 38.21', '11 04 27 +38 12 32')")
    ap.add_argument("duration", nargs="?", type=float, help="run length in minutes (default 30)")
    ap.add_argument("-t", "--start", default="now", help="start time UTC, e.g. '2026-04-21 04:15' (default now)")
    ap.add_argument("--print", dest="print_only", action="store_true",
                    help="print the result in the terminal instead of opening the window")
    ap.add_argument("--gui", action="store_true", help=argparse.SUPPRESS)   # old flag: the window is the default
    ap.add_argument("--png", help="save the plot to this file")
    adv = ap.add_argument_group("more")
    adv.add_argument("-r", "-s", "--region", "--sector", dest="region", default=None,
                     help="sectors and/or modules to stay in: '7' (default), '4,7', '7, 4-12', '4-0..9'")
    adv.add_argument("--stay-inside", action="store_true",
                     help="instead of the default (middle of the track on the module centroid), keep the "
                          "whole track as deep inside the active modules as possible")
    adv.add_argument("--centroid", action="store_true", help=argparse.SUPPRESS)   # now the default
    adv.add_argument("--start-anchor", action="store_true", help="centre the source at the start (old script)")
    adv.add_argument("--check", metavar="'RA DEC'", help="show the track for this tracked position instead")
    adv.add_argument("--mirror", action="store_true", help="mirror the camera left-right")
    adv.add_argument("--csv", help="write the track to this CSV")
    adv.add_argument("--step", type=float, default=None, help="time step [min] (default 0.5)")
    adv.add_argument("--config", help="psct_config.txt (FLWO values built in)")
    adv.add_argument("--catalog", help="HYG star catalog (default: hyg_v42.csv if found)")
    adv.add_argument("--sources", help="name,ra,dec csv for quick names (default: sources.csv if found)")
    args = ap.parse_args()

    args.catalog = find_file("hyg_v42.csv", args.catalog)
    args.sources = find_file("sources.csv", args.sources)
    cfg = load_config(args.config)
    cam = Camera(cfg)

    batch = args.print_only or args.png or args.csv
    if args.source is None or not batch:
        run_gui(args, cfg, cam)
        return

    try:
        name, ra, dec = resolve_source(args.source, load_sources(args.sources))
        check = None
        if args.check:
            check = parse_coords(args.check)
            if check is None:
                sys.exit(f"can't read --check '{args.check}'")
    except ValueError as e:
        sys.exit(str(e))
    try:
        region = cam.region(parse_region(args.region or "7"))
    except ValueError as e:
        sys.exit(str(e))
    anchor = "check" if args.check else "start" if args.start_anchor else "optimal" if args.stay_inside else "centroid"
    P = plan_track(cfg, cam, ra, dec, parse_time(args.start), args.duration or 30.0, args.step or 0.5,
                   region, anchor, -1 if args.mirror else 1, check)
    level, head, detail = assess(cam, P)
    mark = {"ok": "OK  ", "warn": "WARN", "bad": "BAD "}[level]
    for alert in (region_alert(P), elevation_alert(P)):
        if alert:
            bar = "!" * (len(alert) + 8)
            print(f"\n  {bar}\n  !!  {alert}  !!\n  {bar}")
    print(f"\n  Track  RA {fmt_ra(P.ra)}   Dec {fmt_dec(P.dec)}\n")
    if lookup_note(args.source):
        print(f"  ({name} {lookup_note(args.source)})\n")
    print(f"  {mark} {head}")
    print("       " + detail.replace("\n", "\n       ") + "\n")
    print("  " + summary_text(cam, P, name).replace("\n", "\n  ") + "\n")
    if args.csv:
        write_csv(args.csv, P)
    if args.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        stars = None
        if args.catalog:
            names, sra, sdec, mag = load_hyg(args.catalog, 8.2)
            stars = (names, radec_to_vec(sra, sdec), mag)
        fig = plt.figure(figsize=(8.5, 8))
        make_figure(fig, cam, P, name, stars=stars, t_index=len(P.minutes) // 2)
        fig.savefig(args.png, dpi=150)
        print(f"  plot saved to {args.png}")


if __name__ == "__main__":
    main()
