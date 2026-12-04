# pSCT sector tracking

Pick the RA/Dec to track so a source stays on chosen modules of the pSCT camera
for a whole run, including field rotation of the alt/az mount.

**Stay in active modules** (default): Mrk421, 30 min, sector 7. The whole track stays
at least 100 mm inside the active modules.

![Stay in active modules](docs/gui_optimal.png)

**Track centre on module centroid**: same run; the centre of the track (blue circle) sits on
the centroid of the active modules (gold cross).

![Track centre on module centroid](docs/gui_centroid.png)

**Alert**: started 50 min earlier, the field rotates 82° in 30 min and the track can't fit in
sector 7. The banner, the red dashed segments and the red frame show when the source is
outside the active modules.

![Out-of-modules alert](docs/gui_alert.png)

## Run

```bash
python sector_track.py                                # open the window
python sector_track.py Mrk421 30                      # window, pre-filled: Mrk421, 30 min from now
python sector_track.py Mrk421 30 -t "2026-04-21 04:15" -r "4,7" --centroid   # window, with options
python sector_track.py Mrk421 30 --print              # no window: print the Goal RA/Dec
python sector_track.py Mrk421 30 --png track.png      # no window: save the plot
python sector_track.py Mrk421 25 -t "2026-04-19 05:03" --check "11 12 59.862 +36 08 15.223" --print
```

The window is the default; `--print`, `--png` or `--csv` run without it.

Needs `numpy scipy astropy matplotlib` (tkinter for the window). Site: FLWO.

## In the window

- **Click modules** on the camera to make them active / inactive.
- **Optimise**
  - *Stay in active modules*: maximises the smallest distance from the track to the
    edge of the active modules over the run (if the track cannot fit, maximises the time inside).
  - *Track centre on module centroid*: the time-averaged track position sits on the
    centroid of the active modules.
- **Warning**: a red banner, red track segments and a red frame if the source leaves the
  active modules at any time between Start and Start + Duration.
- **Zoom** with the scroll wheel between one sector and the whole camera; drag to pan;
  double-click to reset.
- **More ▸** Centred-at-start or Check (show the track for a given Goal RA/Dec, e.g.
  from the run log), Mirror L/R, stars to a magnitude limit, graphs, PNG / CSV export.

Orientation: lower elevation at the top (sector 7). The default view has +Az to the
right (front view of the camera face); *Mirror L/R* gives +Az to the left, as in the
star-frame movies in `pointing_star_overlay.ipynb` (view from behind the camera).

## Stars

Download the HYG catalog (`hyg_v42.csv`, ~34 MB) from
<https://github.com/astronexus/HYG-Database> and put it next to `sector_track.py`.

## Checks

```bash
python validate_sector_track.py
```

Compares the projection with an independent astropy calculation, checks both
optimisers against a brute-force grid / the centroid, and checks the warning logic.

## Known limitation

The plate scale is 101 mm/deg (FoV 8.0° over 14 module pitches + 1 module width, as in
`star_detection_pSCT`). Star overlays on run data prefer ~94 mm/deg (0.0692°/pixel);
set `fov_deg` to 8.594 in `DEFAULT_CFG` to use that.

`sector_tracking_gui.py` is the earlier version, kept for reference.

## Acknowledgements

Developed with the help of Claude (Anthropic) via Claude Code: the GUI, the
optimisers, the out-of-module warning and the validation script were written
together with Claude.
