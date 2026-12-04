#!/usr/bin/env python
"""
sector_tracking_gui.py -- pick the RA/Dec to track so a source lands in a given
pSCT camera sector (default: sector 7) and show the full field-rotation track
of the source across the camera for an observation of a given duration.

The pSCT is alt/az mounted: while tracking a fixed (RA, Dec) the sky rotates
about the optical axis at a variable rate (the parallactic-angle rate).  A
source that is offset from the tracked position therefore moves along an arc
on the camera.  This tool computes that arc exactly (alt/az gnomonic
projection, same convention as get_visible_stars() in star_detection_pSCT) and
lets you choose where the pointing is anchored:

  start      source centred on the sector at the start of the run
             (what the old sector7_tracking.py does)
  middle     source centred on the sector at the middle of the run
  optimal    least-squares: the pointing that keeps the source closest to the
             sector centre over the whole run (recommended)
  manual     you give the tracked RA/Dec (e.g. "Goal RA/Dec" from the run log)
             and the tool shows where the source went

Camera geometry (module pitch/width, pixel size, FoV, which modules exist) is
taken from star_detection_pSCT (psct_config.txt, make_grid_camera, fpms_exist).

Usage:
    python sector_tracking_gui.py                       # GUI
    python sector_tracking_gui.py Mrk421 -d 30          # GUI, pre-filled
    python sector_tracking_gui.py Mrk421 -d 30 --nogui  # print only
    python sector_tracking_gui.py --ra 166.1138 --dec 38.2088 --start "2026-04-21 04:15" -d 28 --nogui

Options: --config psct_config.txt  --catalog hyg_v42.csv  --sources sources.csv
"""
from __future__ import annotations

import argparse
import csv
import sys

import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, Angle, EarthLocation, SkyCoord
from astropy.time import Time
from scipy.optimize import least_squares

# ----------------------------------------------------------------------------
# Telescope / camera configuration (defaults = star_detection_pSCT/psct_config.txt)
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

# Mrk421 is the usual target; used to pre-fill the GUI when nothing else is given
FALLBACK_SOURCES = [{"name": "Mrk421", "ra": 166.11380833, "dec": 38.208833}]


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
    if not path:
        return list(FALLBACK_SOURCES)
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out.append({"name": row["name"], "ra": float(row["ra"]), "dec": float(row["dec"])})
    return out or list(FALLBACK_SOURCES)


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
            names.append((row.get("proper") or "").strip() or (row.get("bf") or "").strip()
                         or f"HIP {row.get('hip')}")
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
        self.modules, self.sectors = [], {}
        for s in range(9):
            x0, y0 = (s * 40) % 120, 80 - 40 * (s // 3)
            # sector box: plot column l in [x0, x0+40), plot row k in [80-y0, 120-y0)
            self.sectors[s] = self._box(x0, x0 + 39, 80 - y0, 119 - y0)
            for m in FPMS_EXIST[str(s)]:
                ax0, ay0 = x0 + (m * 8) % 40, y0 + 8 * (4 - m // 5)
                self.modules.append(self._box(ax0, ax0 + 7, 112 - ay0, 119 - ay0))
                for i in range(8):
                    for j in range(8):
                        px.append(self.L(ax0 + i - 60) + self.space)
                        py.append(self.L(119 - (ay0 + j) - 60) + self.space)
        self.pix_x, self.pix_y = np.array(px), np.array(py)

    def L(self, pix):  # pixel_to_length() from the repo
        return pix * self.w / 8 + (self.p - self.w) * (((pix // 4) + 1) // 2)

    def _box(self, l0, l1, k0, k1):
        x0, y0 = self.L(l0 - 60) + self.space, self.L(k0 - 60) + self.space
        x1, y1 = self.L(l1 - 60) + self.space + self.pix, self.L(k1 - 60) + self.space + self.pix
        return (x0, y0, x1, y1)

    def sector_center(self, s):
        x0, y0, x1, y1 = self.sectors[s]
        return 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    def in_box(self, x, y, box):
        x0, y0, x1, y1 = box
        return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)

    def on_pixel(self, x, y):
        x, y = np.atleast_1d(x), np.atleast_1d(y)
        dx = x[:, None] - self.pix_x[None, :]
        dy = y[:, None] - self.pix_y[None, :]
        return np.any((dx >= 0) & (dx <= self.pix) & (dy >= 0) & (dy <= self.pix), axis=1)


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


def parse_ra(text):
    text = str(text).strip()
    if any(c in text for c in " :hm"):
        return Angle(text, unit=u.hourangle).deg
    return float(text)


def parse_dec(text):
    text = str(text).strip()
    if any(c in text for c in " :dm'"):
        return Angle(text, unit=u.deg).deg
    return float(text)


def parse_time(text):
    text = str(text).strip()
    if text.lower() in ("", "now"):
        return Time.now()
    return Time(text.replace("T", " "), scale="utc")


# ----------------------------------------------------------------------------
# The planner
# ----------------------------------------------------------------------------
class Plan:
    """All results of one calculation."""


def plan_track(cfg, cam, src_ra, src_dec, t_start, duration_min, step_min=0.5,
               target_xy=(0.0, 270.0), anchor="optimal", parity=+1,
               manual_radec=None):
    """
    parity = +1: camera-x increases toward +Az (camera seen from the front /
                 raw-data orientation used by the repo, sector 7 at top)
    parity = -1: mirrored (camera seen from behind, looking at the sky)
    In both cases the image is inverted vertically: sources *below* the
    pointing in elevation land at the *top* of the camera (sector 7).
    """
    loc = EarthLocation(lat=cfg["lat"] * u.deg, lon=cfg["lon"] * u.deg, height=cfg["elevation"] * u.m)
    n = max(2, int(round(duration_min / step_min)) + 1)
    minutes = np.linspace(0.0, duration_min, n)
    times = t_start + minutes * u.min
    M = icrs_to_altaz_matrices(times, loc)
    s_icrs = radec_to_vec(src_ra, src_dec)
    s = np.einsum("nij,j->ni", M, s_icrs)
    mmpd = cam.mm_per_deg
    tx, ty = target_xy
    xi_t, eta_t = parity * tx / mmpd, -ty / mmpd

    def to_cam(xi, eta):
        return parity * xi * mmpd, -eta * mmpd

    def camera_track(p_icrs):
        p = np.einsum("nij,j->ni", M, p_icrs)
        p /= np.linalg.norm(p, axis=-1, keepdims=True)
        return to_cam(*gnomonic(p, s)), p

    def anchor_at(i):
        """pointing such that the source is exactly on target at sample i"""
        alt_s, az_s = vec_to_altaz(s[i])

        def res(x):
            return np.array(gnomonic(altaz_vec(x[0], x[1]), s[i])) - [xi_t, eta_t]

        x0 = [alt_s - eta_t, az_s - xi_t / max(np.cos(np.deg2rad(alt_s)), 0.05)]
        sol = least_squares(res, x0, xtol=1e-14, ftol=1e-14)
        p_neu = altaz_vec(*sol.x)
        return np.linalg.solve(M[i], p_neu)

    if anchor == "manual":
        p_icrs = radec_to_vec(*manual_radec)
    elif anchor == "start":
        p_icrs = anchor_at(0)
    elif anchor == "middle":
        p_icrs = anchor_at(n // 2)
    elif anchor == "end":
        p_icrs = anchor_at(n - 1)
    elif anchor == "optimal":
        p0 = vec_to_radec(anchor_at(n // 2))

        def res(x):
            (cx, cy), _ = camera_track(radec_to_vec(*x))
            return np.concatenate([cx - tx, cy - ty]) / np.sqrt(n)

        sol = least_squares(res, p0, x_scale=[1e-2, 1e-2], xtol=1e-12, ftol=1e-12)
        p_icrs = radec_to_vec(*sol.x)
    else:
        raise ValueError(anchor)

    (cx, cy), p = camera_track(p_icrs)
    P = Plan()
    P.minutes, P.times, P.cx, P.cy = minutes, times, cx, cy
    P.target = (tx, ty)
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
    P.rate = np.gradient(P.theta, minutes) if n > 2 else np.full(n, (P.theta[-1] - P.theta[0]) / max(duration_min, 1e-9))
    # analytic field-rotation rate at the pointing, deg/min (sidereal rate * cos(lat) cos(Az)/cos(Alt))
    P.rate_analytic = (360.0 / 1436.068) * np.cos(np.deg2rad(cfg["lat"])) * np.cos(np.deg2rad(P.p_az)) \
        / np.cos(np.deg2rad(P.p_alt))
    P.M = M
    return P


def in_sector_info(cam, P, sector):
    inside = cam.in_box(P.cx, P.cy, cam.sectors[sector])
    onpix = cam.on_pixel(P.cx, P.cy)
    return inside, onpix


def summary_text(cam, P, sector, src_name=""):
    inside, onpix = in_sector_info(cam, P, sector)
    t0, t1 = P.times[0], P.times[-1]
    lt = lambda t: (t + ARIZONA_UTC_OFFSET * u.hour).strftime("%H:%M")
    rms = np.sqrt(np.mean(P.dist ** 2))
    lines = [
        f"Source  {src_name}  RA {P.src_ra:.5f}  Dec {P.src_dec:+.5f}",
        f"Run     {t0.strftime('%Y-%m-%d %H:%M:%S')} -> {t1.strftime('%H:%M:%S')} UTC "
        f"({lt(t0)}-{lt(t1)} MST), {P.minutes[-1]:.1f} min",
        f"Target  sector {sector}, camera ({P.target[0]:.1f}, {P.target[1]:.1f}) mm,  anchor = {P.anchor}",
        "",
        "TRACK THIS:",
        f"  Goal RA  = {fmt_ra(P.ra)}   ({P.ra:.5f} deg)",
        f"  Goal Dec = {fmt_dec(P.dec)}   ({P.dec:+.5f} deg)",
        f"  separation from source {P.sep_deg:.3f} deg",
        "",
        f"Pointing Alt/Az  start {P.p_alt[0]:5.1f}/{P.p_az[0]:5.1f}   end {P.p_alt[-1]:5.1f}/{P.p_az[-1]:5.1f} deg",
        f"Source   Alt/Az  start {P.s_alt[0]:5.1f}/{P.s_az[0]:5.1f}   end {P.s_alt[-1]:5.1f}/{P.s_az[-1]:5.1f} deg",
        f"Field rotation   total {P.rot[-1]:+.2f} deg, rate {P.rate.min():+.3f} .. {P.rate.max():+.3f} deg/min",
        f"Arc length on camera   {np.sum(np.hypot(np.diff(P.cx), np.diff(P.cy))):.1f} mm",
        f"Offset from target     max {P.dist.max():.1f} mm, rms {rms:.1f} mm "
        f"({P.dist.max() / cam.mm_per_deg:.3f} deg max)",
        f"Inside sector {sector}: {100 * inside.mean():.0f}% of the run;  on a live pixel: {100 * onpix.mean():.0f}%",
    ]
    if P.p_alt.min() < 20:
        lines.append(f"WARNING: pointing elevation goes down to {P.p_alt.min():.1f} deg")
    if np.abs(P.rate).max() > 1.0:
        lines.append("WARNING: fast field rotation (near transit at high elevation)")
    return "\n".join(lines)


def write_csv(path, P):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_utc", "minutes", "cam_x_mm", "cam_y_mm", "offset_mm", "rotation_deg",
                    "rot_rate_deg_per_min", "point_alt", "point_az", "src_alt", "src_az", "goal_ra", "goal_dec"])
        for i in range(len(P.minutes)):
            w.writerow([P.times[i].isot, f"{P.minutes[i]:.3f}", f"{P.cx[i]:.2f}", f"{P.cy[i]:.2f}",
                        f"{P.dist[i]:.2f}", f"{P.rot[i]:.4f}", f"{P.rate[i]:.4f}", f"{P.p_alt[i]:.4f}",
                        f"{P.p_az[i]:.4f}", f"{P.s_alt[i]:.4f}", f"{P.s_az[i]:.4f}",
                        f"{P.ra:.6f}", f"{P.dec:.6f}"])


# ----------------------------------------------------------------------------
# Plotting (shared by GUI and --save)
# ----------------------------------------------------------------------------
def draw_camera(ax, cam, target_sector):
    import matplotlib.patches as mpatches
    from matplotlib.collections import PatchCollection

    pix = [mpatches.Rectangle((x, y), cam.pix, cam.pix) for x, y in zip(cam.pix_x, cam.pix_y)]
    ax.add_collection(PatchCollection(pix, facecolor="#9aa3ad", edgecolor="none", alpha=0.25, zorder=1))
    mods = [mpatches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1]) for b in cam.modules]
    ax.add_collection(PatchCollection(mods, facecolor="none", edgecolor="#7d8590", lw=0.5, zorder=2))
    for s, b in cam.sectors.items():
        hi = s == target_sector
        ax.add_patch(mpatches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=hi,
                                        facecolor="#f2c94c22" if hi else "none",
                                        edgecolor="#d4a017" if hi else "#444c56",
                                        lw=1.8 if hi else 1.0, zorder=3))
        ax.text(b[0] + 6, b[3] - 6, f"S{s}", va="top", ha="left", fontsize=8,
                color="#b8860b" if hi else "#555", zorder=4)


def make_figure(fig, cam, P, sector, src_name="", stars=None, t_index=None, zoom=True):
    """(Re)draw everything on fig. Returns dict of artists for fast updates."""
    import matplotlib.pyplot as plt

    fig.clear()
    gs = fig.add_gridspec(3, 2, width_ratios=[1.5, 1], hspace=0.45, wspace=0.28,
                          left=0.06, right=0.94, top=0.93, bottom=0.08)
    ax = fig.add_subplot(gs[:, 0])
    a1, a2, a3 = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[2, 1])

    draw_camera(ax, cam, sector)
    tx, ty = P.target
    ax.plot(0, 0, marker="+", color="k", ms=12, mew=1.5, zorder=5)
    ax.plot(tx, ty, marker="x", color="#d4a017", ms=12, mew=2, zorder=5)
    # circle of constant separation (field rotation moves the source along this)
    r = np.hypot(P.cx[0], P.cy[0])
    ph = np.linspace(0, 2 * np.pi, 400)
    ax.plot(r * np.cos(ph), r * np.sin(ph), ls=":", color="#888", lw=0.8, zorder=4)

    ax.plot(P.cx, P.cy, "-", color="#555", lw=1, zorder=6)
    sc = ax.scatter(P.cx, P.cy, c=P.minutes, cmap="viridis", s=18, zorder=7, edgecolor="none")
    ax.plot(P.cx[0], P.cy[0], "o", mfc="none", mec="#2e7d32", ms=11, mew=2, zorder=8)
    ax.plot(P.cx[-1], P.cy[-1], "s", mfc="none", mec="#c62828", ms=10, mew=2, zorder=8)
    tick = 5 if P.minutes[-1] > 12 else 1
    for m in np.arange(0, P.minutes[-1] + 1e-6, tick):
        i = int(np.argmin(np.abs(P.minutes - m)))
        ax.annotate(f"{m:.0f}′", (P.cx[i], P.cy[i]), xytext=(5, 5), textcoords="offset points",
                    fontsize=7, color="#333", zorder=9)
    cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.01)
    cb.set_label("minutes from start")

    star_art = ax.scatter([], [], marker="*", s=[], color="#e0a800", edgecolor="k", lw=0.3, zorder=6)
    star_txt = []
    now_marker, = ax.plot([], [], "o", color="#e53935", ms=9, zorder=10)

    # orientation arrows (axes-fraction coords so they stay visible when zoomed)
    ox, oy, L = 0.05, 0.95, 0.08
    kw = dict(xycoords="axes fraction", textcoords="axes fraction",
              arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.5), zorder=11)
    ax.annotate("", (ox, oy - L), (ox, oy), **kw)
    ax.text(ox + 0.01, oy - L, "Zenith", color="#1565c0", fontsize=8, va="top", transform=ax.transAxes)
    x_from, x_to = (ox, ox + L) if P.parity > 0 else (ox + L, ox)
    ax.annotate("", (x_to, oy), (x_from, oy), **kw)
    ax.text(ox + L + 0.01, oy, "+Az" if P.parity > 0 else "−Az", color="#1565c0", fontsize=8,
            va="center", transform=ax.transAxes)

    ax.set_aspect("equal")
    if zoom:
        b = cam.sectors[sector]
        pad = 60
        xs = np.concatenate([[b[0] - pad, b[2] + pad], P.cx])
        ys = np.concatenate([[b[1] - pad, b[3] + pad], P.cy])
        span = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + 10
        mx, my = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
        ax.set_xlim(mx - span, mx + span)
        ax.set_ylim(my - span, my + span)
    else:
        ax.set_xlim(-420, 420)
        ax.set_ylim(-420, 420)
    ax.set_xlabel("Horizontal [mm]")
    ax.set_ylabel("Vertical [mm]")
    view = "front / raw-data view" if P.parity > 0 else "mirrored (from behind)"
    ax.set_title(f"{src_name}  track RA {fmt_ra(P.ra)}  Dec {fmt_dec(P.dec)}\n"
                 f"{P.times[0].strftime('%Y-%m-%d %H:%M')} UTC +{P.minutes[-1]:.0f} min, "
                 f"anchor={P.anchor}, {view}", fontsize=9)

    a1.plot(P.minutes, P.rot, color="#1565c0")
    a1.set_ylabel("field rotation [deg]")
    a1.grid(alpha=0.3)
    a2.plot(P.minutes, P.rate, color="#6a1b9a", label="on camera")
    a2.plot(P.minutes, P.rate_analytic * np.sign(np.mean(P.rate) * np.mean(P.rate_analytic) or 1),
            ls="--", color="#aaa", lw=1, label="analytic (pointing)")
    a2.set_ylabel("rate [deg/min]")
    a2.legend(fontsize=7, loc="best")
    a2.grid(alpha=0.3)
    a3.plot(P.minutes, P.dist, color="#d4a017", label="offset from target [mm]")
    a3.set_ylabel("offset [mm]")
    a3.set_xlabel("minutes from start")
    a3.grid(alpha=0.3)
    a3b = a3.twinx()
    a3b.plot(P.minutes, P.p_alt, color="#2e7d32", lw=1)
    a3b.set_ylabel("pointing Alt [deg]", color="#2e7d32")
    vlines = [a.axvline(np.nan, color="#e53935", lw=1) for a in (a1, a2, a3)]

    arts = dict(ax=ax, stars=star_art, star_txt=star_txt, now=now_marker, vlines=vlines)
    update_time_marker(fig, arts, cam, P, stars, t_index if t_index is not None else 0)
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
        arts["stars"].set_sizes(np.clip(18 * 10 ** (-0.4 * (mag[near] - 4.0)), 4, 250))
        for xx, yy, nm, mm in zip(x, y, names[near], mag[near]):
            if mm < 5.0 and abs(xx) < 420 and abs(yy) < 420:
                arts["star_txt"].append(arts["ax"].text(xx + 6, yy + 6, f"{nm} ({mm:.1f})", fontsize=7,
                                                        color="#8a6d00", zorder=9, clip_on=True))
    fig.canvas.draw_idle()


# ----------------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------------
def run_gui(args, cfg, cam):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.figure import Figure

    sources = load_sources(args.sources)
    root = tk.Tk()
    root.title("pSCT sector tracking planner")
    root.geometry("1500x900")

    ctl = ttk.Frame(root, padding=8)
    ctl.pack(side=tk.LEFT, fill=tk.Y)
    right = ttk.Frame(root)
    right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    v = {k: tk.StringVar() for k in ("name", "ra", "dec", "start", "dur", "step", "dx", "dy",
                                     "mra", "mdec", "maglim", "local")}
    v["anchor"] = tk.StringVar(value="optimal")
    v["sector"] = tk.StringVar(value=str(args.sector))
    v["parity"] = tk.IntVar(value=-1 if args.mirror else 1)
    v["zoom"] = tk.BooleanVar(value=True)
    v["stars"] = tk.BooleanVar(value=bool(args.catalog))

    first = sources[0]
    v["name"].set(args.source or first["name"])
    v["ra"].set(f"{args.ra if args.ra is not None else first['ra']:.6f}")
    v["dec"].set(f"{args.dec if args.dec is not None else first['dec']:.6f}")
    v["start"].set(parse_time(args.start).strftime("%Y-%m-%d %H:%M:%S"))
    v["dur"].set(str(args.duration))
    v["step"].set(str(args.step))
    v["dx"].set(str(args.dx))
    v["dy"].set(str(args.dy))
    v["maglim"].set("5.5")
    if args.anchor:
        v["anchor"].set(args.anchor)
    if args.goal_ra is not None:
        v["mra"].set(args.goal_ra)
        v["mdec"].set(args.goal_dec or "")

    row = [0]

    def section(title):
        ttk.Label(ctl, text=title, font=("TkDefaultFont", 10, "bold")).grid(
            row=row[0], column=0, columnspan=3, sticky="w", pady=(10, 2))
        row[0] += 1

    def field(label, var, width=22, extra=None):
        ttk.Label(ctl, text=label).grid(row=row[0], column=0, sticky="w")
        ttk.Entry(ctl, textvariable=var, width=width).grid(row=row[0], column=1, sticky="we")
        if extra:
            extra.grid(row=row[0], column=2, sticky="w", padx=2)
        row[0] += 1

    section("Source")
    preset = ttk.Combobox(ctl, values=[s["name"] for s in sources], width=10, state="readonly")

    def on_preset(_=None):
        s = next(s for s in sources if s["name"] == preset.get())
        v["name"].set(s["name"]); v["ra"].set(f"{s['ra']:.6f}"); v["dec"].set(f"{s['dec']:.6f}")

    preset.bind("<<ComboboxSelected>>", on_preset)

    def resolve():
        try:
            c = SkyCoord.from_name(v["name"].get())
            v["ra"].set(f"{c.ra.deg:.6f}"); v["dec"].set(f"{c.dec.deg:.6f}")
        except Exception as e:
            messagebox.showerror("Name resolve failed", f"{e}\n\nEnter RA/Dec by hand.")

    field("Name", v["name"], extra=ttk.Button(ctl, text="Resolve", command=resolve))
    ttk.Label(ctl, text="Preset").grid(row=row[0], column=0, sticky="w")
    preset.grid(row=row[0], column=1, sticky="w"); row[0] += 1
    field("RA (deg or h m s)", v["ra"])
    field("Dec (deg or d m s)", v["dec"])

    section("Observation (UTC)")

    def set_now():
        v["start"].set(Time.now().strftime("%Y-%m-%d %H:%M:%S"))
        compute()

    field("Start UTC", v["start"], extra=ttk.Button(ctl, text="Now", command=set_now, width=5))
    ttk.Label(ctl, textvariable=v["local"], foreground="#666").grid(row=row[0], column=1, sticky="w")
    row[0] += 1
    field("Duration [min]", v["dur"])
    field("Step [min]", v["step"])

    section("Camera target")
    ttk.Label(ctl, text="Sector").grid(row=row[0], column=0, sticky="w")
    ttk.Combobox(ctl, textvariable=v["sector"], values=[str(i) for i in range(9)], width=4,
                 state="readonly").grid(row=row[0], column=1, sticky="w")
    row[0] += 1
    field("Extra dx [mm]", v["dx"])
    field("Extra dy [mm]", v["dy"])
    ttk.Label(ctl, text=f"plate scale {cam.mm_per_deg:.2f} mm/deg", foreground="#666").grid(
        row=row[0], column=1, sticky="w"); row[0] += 1

    section("Pointing anchor")
    for val, txt in (("optimal", "Optimal over whole run (least squares)"),
                     ("middle", "Centred at middle of run"),
                     ("start", "Centred at start (old script)"),
                     ("manual", "Manual goal RA/Dec below")):
        ttk.Radiobutton(ctl, text=txt, value=val, variable=v["anchor"], command=lambda: compute()).grid(
            row=row[0], column=0, columnspan=3, sticky="w"); row[0] += 1
    field("Goal RA", v["mra"])
    field("Goal Dec", v["mdec"])

    section("Display")
    ttk.Radiobutton(ctl, text="Front / raw-data view (repo default)", value=1, variable=v["parity"],
                    command=lambda: compute()).grid(row=row[0], column=0, columnspan=3, sticky="w"); row[0] += 1
    ttk.Radiobutton(ctl, text="Mirrored left-right", value=-1, variable=v["parity"],
                    command=lambda: compute()).grid(row=row[0], column=0, columnspan=3, sticky="w"); row[0] += 1
    ttk.Checkbutton(ctl, text="Zoom to target sector", variable=v["zoom"], command=lambda: redraw()).grid(
        row=row[0], column=0, columnspan=2, sticky="w"); row[0] += 1
    st_frame = ttk.Frame(ctl)
    ttk.Checkbutton(st_frame, text="Show stars, mag <", variable=v["stars"], command=lambda: redraw()).pack(side=tk.LEFT)
    ttk.Entry(st_frame, textvariable=v["maglim"], width=5).pack(side=tk.LEFT)
    st_frame.grid(row=row[0], column=0, columnspan=3, sticky="w"); row[0] += 1

    btns = ttk.Frame(ctl)
    btns.grid(row=row[0], column=0, columnspan=3, pady=10, sticky="we"); row[0] += 1
    ttk.Button(btns, text="Compute", command=lambda: compute()).pack(side=tk.LEFT, padx=2)
    ttk.Button(btns, text="Use as manual", command=lambda: use_manual()).pack(side=tk.LEFT, padx=2)
    ttk.Button(btns, text="Save PNG", command=lambda: save_png()).pack(side=tk.LEFT, padx=2)
    ttk.Button(btns, text="Export CSV", command=lambda: save_csv()).pack(side=tk.LEFT, padx=2)

    ttk.Label(ctl, text="Time in run").grid(row=row[0], column=0, sticky="w")
    slider = tk.Scale(ctl, from_=0, to=1, orient=tk.HORIZONTAL, resolution=1, showvalue=False,
                      command=lambda val: on_slide(int(val)))
    slider.grid(row=row[0], column=1, columnspan=2, sticky="we"); row[0] += 1
    slider_lbl = ttk.Label(ctl, text="", foreground="#666")
    slider_lbl.grid(row=row[0], column=1, columnspan=2, sticky="w"); row[0] += 1

    out = tk.Text(ctl, width=62, height=20, font=("Courier", 9), wrap="none")
    out.grid(row=row[0], column=0, columnspan=3, sticky="nswe"); row[0] += 1
    ctl.rowconfigure(row[0] - 1, weight=1)

    fig = Figure(figsize=(11, 8))
    canvas = FigureCanvasTkAgg(fig, master=right)
    NavigationToolbar2Tk(canvas, right).update()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    state = {"P": None, "arts": None, "stars": None, "starmag": None, "catalog": None}

    def get_stars():
        if not v["stars"].get() or not args.catalog:
            return None
        try:
            ml = float(v["maglim"].get())
        except ValueError:
            ml = 5.5
        if state["catalog"] is None:
            names, ra, dec, mag = load_hyg(args.catalog, mag_limit=7.0)
            state["catalog"] = (names, radec_to_vec(ra, dec), mag)
        names, vec, mag = state["catalog"]
        k = mag <= ml
        return names[k], vec[k], mag[k]

    def redraw():
        P = state["P"]
        if P is None:
            return
        state["arts"] = make_figure(fig, cam, P, int(v["sector"].get()), v["name"].get(),
                                    stars=get_stars(), t_index=slider.get(), zoom=v["zoom"].get())
        canvas.draw_idle()

    def on_slide(i):
        P = state["P"]
        if P is None or state["arts"] is None:
            return
        i = min(i, len(P.minutes) - 1)
        update_time_marker(fig, state["arts"], cam, P, get_stars(), i)
        slider_lbl.config(text=f"+{P.minutes[i]:.1f} min  {P.times[i].strftime('%H:%M:%S')} UTC  "
                               f"rot {P.rot[i]:+.2f}°  off {P.dist[i]:.0f} mm")

    def compute():
        try:
            sector = int(v["sector"].get())
            sx, sy = cam.sector_center(sector)
            target = (sx + float(v["dx"].get() or 0), sy + float(v["dy"].get() or 0))
            t0 = parse_time(v["start"].get())
            v["local"].set((t0 + ARIZONA_UTC_OFFSET * u.hour).strftime("= %Y-%m-%d %H:%M MST"))
            manual = None
            if v["anchor"].get() == "manual":
                manual = (parse_ra(v["mra"].get()), parse_dec(v["mdec"].get()))
            P = plan_track(cfg, cam, parse_ra(v["ra"].get()), parse_dec(v["dec"].get()), t0,
                           float(v["dur"].get()), float(v["step"].get()), target,
                           v["anchor"].get(), int(v["parity"].get()), manual)
        except Exception as e:
            messagebox.showerror("Error", f"{type(e).__name__}: {e}")
            return
        state["P"] = P
        slider.config(to=len(P.minutes) - 1)
        out.delete("1.0", tk.END)
        out.insert(tk.END, summary_text(cam, P, sector, v["name"].get()))
        redraw()
        on_slide(slider.get())

    def use_manual():
        if state["P"] is not None:
            v["mra"].set(fmt_ra(state["P"].ra)); v["mdec"].set(fmt_dec(state["P"].dec))

    def save_png():
        f = filedialog.asksaveasfilename(defaultextension=".png", initialfile=f"{v['name'].get()}_track.png")
        if f:
            fig.savefig(f, dpi=200)

    def save_csv():
        if state["P"] is None:
            return
        f = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=f"{v['name'].get()}_track.csv")
        if f:
            write_csv(f, state["P"])

    root.bind("<Return>", lambda e: compute())
    root.after(100, compute)
    root.mainloop()


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", help="source name (resolved with SIMBAD/Sesame) e.g. Mrk421")
    ap.add_argument("--ra", type=parse_ra, help="source RA (deg or 'hh mm ss')")
    ap.add_argument("--dec", type=parse_dec, help="source Dec (deg or 'dd mm ss')")
    ap.add_argument("-t", "--start", default="now", help="start time UTC, e.g. '2026-04-21 04:15' (default now)")
    ap.add_argument("-d", "--duration", type=float, default=30.0, help="run duration [min] (default 30)")
    ap.add_argument("--step", type=float, default=0.5, help="time step [min] (default 0.5)")
    ap.add_argument("-s", "--sector", type=int, default=7, help="target sector 0-8 (default 7)")
    ap.add_argument("--dx", type=float, default=0.0, help="extra horizontal offset of target from sector centre [mm]")
    ap.add_argument("--dy", type=float, default=0.0, help="extra vertical offset of target from sector centre [mm]")
    ap.add_argument("-a", "--anchor", choices=["optimal", "middle", "start", "end", "manual"], default=None)
    ap.add_argument("--goal-ra", help="tracked RA for --anchor manual")
    ap.add_argument("--goal-dec", help="tracked Dec for --anchor manual")
    ap.add_argument("--mirror", action="store_true", help="mirror camera left-right")
    ap.add_argument("--config", help="psct_config.txt (defaults built in)")
    ap.add_argument("--catalog", help="HYG csv (hyg_v42.csv) to overlay bright stars")
    ap.add_argument("--sources", help="sources.csv (name,ra,dec,mag) for the preset menu")
    ap.add_argument("--nogui", action="store_true", help="print result only")
    ap.add_argument("--save", help="with --nogui: save plot to this PNG")
    ap.add_argument("--csv", help="with --nogui: write track to this CSV")
    args = ap.parse_args()

    if args.anchor is None:
        args.anchor = "manual" if args.goal_ra else "optimal"
    if args.source and (args.ra is None or args.dec is None):
        try:
            c = SkyCoord.from_name(args.source)
            args.ra, args.dec = c.ra.deg, c.dec.deg
        except Exception as e:
            known = {s["name"].lower(): s for s in load_sources(args.sources)}
            if args.source.lower() in known:
                args.ra, args.dec = known[args.source.lower()]["ra"], known[args.source.lower()]["dec"]
            else:
                sys.exit(f"Could not resolve '{args.source}' ({e}); give --ra/--dec")

    cfg = load_config(args.config)
    cam = Camera(cfg)

    if not args.nogui:
        run_gui(args, cfg, cam)
        return

    if args.ra is None:
        s = load_sources(args.sources)[0]
        args.source, args.ra, args.dec = s["name"], s["ra"], s["dec"]
    sx, sy = cam.sector_center(args.sector)
    manual = (parse_ra(args.goal_ra), parse_dec(args.goal_dec)) if args.anchor == "manual" else None
    P = plan_track(cfg, cam, args.ra, args.dec, parse_time(args.start), args.duration, args.step,
                   (sx + args.dx, sy + args.dy), args.anchor, -1 if args.mirror else 1, manual)
    print(summary_text(cam, P, args.sector, args.source or ""))
    if args.csv:
        write_csv(args.csv, P)
    if args.save:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        stars = None
        if args.catalog:
            names, ra, dec, mag = load_hyg(args.catalog, 5.5)
            stars = (names, radec_to_vec(ra, dec), mag)
        fig = plt.figure(figsize=(14, 8.5))
        make_figure(fig, cam, P, args.sector, args.source or "", stars=stars, t_index=len(P.minutes) // 2)
        fig.savefig(args.save, dpi=150)


if __name__ == "__main__":
    main()
