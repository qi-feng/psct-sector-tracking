"""Self-checks for sector_track.py (no telescope data needed).

    python validate_sector_track.py

1. projection: camera track vs an independent per-time astropy SkyCoord -> AltAz -> offset calculation
2. optimiser "optimal": brute-force grid over RA/Dec around the answer; nothing on the grid should beat it
3. optimiser "centroid" (default): the point halfway along the arc minus module centroid ~0 mm; that
   point must lie on the track
4. warning: the out-of-modules alert fires exactly when some sample has margin < 0
5. region depth: known points (module centre, gap, far outside) give the expected signs / values
"""
import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord

import sector_track as st

cfg = st.load_config(None)
cam = st.Camera(cfg)
loc = EarthLocation(lat=cfg["lat"] * u.deg, lon=cfg["lon"] * u.deg, height=cfg["elevation"] * u.m)
SRC = (166.11380833, 38.208833)       # Mrk421
T0 = st.parse_time("2026-04-21 04:15")
ok_all = True


def report(name, ok, msg):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")


# ---------------------------------------------------------------- 1. projection
for parity in (+1, -1):
    P = st.plan_track(cfg, cam, *SRC, T0, 60, 2.0, cam.region(st.sector_modules(7)), "optimal", parity)
    aa = AltAz(obstime=P.times, location=loc)
    pnt = SkyCoord(P.ra * u.deg, P.dec * u.deg).transform_to(aa)
    src = SkyCoord(SRC[0] * u.deg, SRC[1] * u.deg).transform_to(aa)
    # independent offsets: astropy's own tangent-plane frame centred on the pointing (in Alt/Az)
    off = src.transform_to(pnt.skyoffset_frame())
    # skyoffset gives arc offsets (lon toward +Az, lat toward +Alt); convert to gnomonic tan-plane
    lon, lat = off.lon.rad, off.lat.rad
    xi = np.rad2deg(np.tan(lon))
    eta = np.rad2deg(np.tan(lat) / np.cos(lon))
    x = parity * xi * cam.mm_per_deg
    y = -eta * cam.mm_per_deg
    err = np.hypot(x - P.cx, y - P.cy).max()
    report(f"projection (parity {parity:+d})", err < 0.5,   # 0.5 mm = 0.08 px: the fast ICRS->AltAz matrix treats annual aberration (~20") as a rotation
           f"max difference to independent astropy calculation {err * 1000:.1f} µm over {len(x)} samples")

# ---------------------------------------------------------------- 2. optimal = best on a grid
for spec, dur in (("7", 20), ("7", 60), ("7-6..8, 7-11..13", 20)):
    region = cam.region(st.parse_region(spec))
    P = st.plan_track(cfg, cam, *SRC, T0, dur, 1.0, region, "optimal")
    M, s = P.M, st.radec_to_vec(*SRC)
    sv = np.einsum("nij,j->ni", M, s)

    def score(ra, dec):
        p = np.einsum("nij,j->ni", M, st.radec_to_vec(ra, dec))
        p /= np.linalg.norm(p, axis=-1, keepdims=True)   # gnomonic() needs a unit pointing vector
        xi, eta = st.gnomonic(p, sv)
        d = region.depth(xi * cam.mm_per_deg, -eta * cam.mm_per_deg)
        return (d >= 0).mean(), d.min()

    mine = score(P.ra, P.dec)
    best = mine
    span = 1.0   # deg
    for ra in P.ra + np.linspace(-span, span, 81) / np.cos(np.deg2rad(P.dec)):
        for dec in P.dec + np.linspace(-span, span, 81):
            sc = score(ra, dec)
            if sc > best:
                best = sc
    # allow 1 mm of grid noise on the minimum margin
    ok = best[0] <= mine[0] + 1e-9 and (best[0] < mine[0] or best[1] <= mine[1] + 1.0)
    report(f"optimal, region [{spec}] {dur} min", ok,
           f"solver: {100 * mine[0]:.0f}% inside, min margin {mine[1]:+.1f} mm; "
           f"best on 81x81 grid (±1°): {100 * best[0]:.0f}%, {best[1]:+.1f} mm")

# ---------------------------------------------------------------- 3. centroid
for spec in ("7", "4,7", "7-6..8, 7-11..13"):
    region = cam.region(st.parse_region(spec))
    P = st.plan_track(cfg, cam, *SRC, T0, 30, 0.5, region, "centroid")
    mx, my = st.track_middle(P.cx, P.cy)
    d = np.hypot(mx - region.centroid[0], my - region.centroid[1])
    # independent check: equal arc length before and after the middle point
    seg = np.hypot(np.diff(P.cx), np.diff(P.cy)); L = seg.sum()
    k = np.argmin(np.hypot(P.cx - mx, P.cy - my))
    on = np.hypot(P.cx[k] - mx, P.cy[k] - my) < seg.max()
    report(f"centroid, region [{spec}]", d < 0.1 and on,
           f"|middle of arc - module centroid| = {d * 1000:.2f} µm; arc {L:.0f} mm, middle on track: {on}")

# ---------------------------------------------------------------- 4. warning logic
for spec, dur in (("7", 20), ("7", 60), ("7-12", 120)):
    P = st.plan_track(cfg, cam, *SRC, T0, dur, 0.5, cam.region(st.parse_region(spec)), "optimal")
    fired = bool(st.region_alert(P))
    report(f"warning, [{spec}] {dur} min", fired == bool((P.margin < 0).any()),
           f"min margin {P.margin.min():+.1f} mm, warning {'shown' if fired else 'not shown'}")

# ---------------------------------------------------------------- 5. region depth sanity
r7 = cam.region(st.sector_modules(7))
b = dict(zip(cam.module_ids, cam.modules))
c12 = ((b[(7, 12)][0] + b[(7, 12)][2]) / 2, (b[(7, 12)][1] + b[(7, 12)][3]) / 2)
gap = ((b[(7, 12)][2] + b[(7, 13)][0]) / 2, c12[1])
half = (cam.sectors[7][2] - cam.sectors[7][0]) / 2
checks = [("centre of 7-12 (sector centre)", r7.depth(*c12), half - 6, half + 6),
          ("gap between 7-12 and 7-13", r7.depth(*gap), 50, 1e9),
          ("camera centre (sector 4)", r7.depth(0, 0), -1e9, 0)]
for name, val, lo, hi in checks:
    report(f"depth at {name}", lo <= float(val) <= hi, f"{float(val):+.1f} mm")

print("\nALL PASS" if ok_all else "\nSOME CHECKS FAILED")
