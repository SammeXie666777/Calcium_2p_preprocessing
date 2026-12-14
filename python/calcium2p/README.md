# calcium2p: 2p preprocessing in Python

This package replaces `registration\batch_2p_Calcium.m` and chains it to cell identification. You run it with `python\batch_2p_pipeline.py`, or double-click `run_batch_2p.bat`.

For each date folder it:

1. Finds the recordings: sessions, references (`ddd_000`) and z stacks.
2. Splits and bins the behavior file into movies (`<behav>_ttlIn2_movie#.mat`). This is a port of `split_and_bin_grid_behav_files` and `check_TTL_spacing`.
3. Matches the movies to the `.sbx` segments by frame count.
4. Motion-corrects with suite2p, rigid or nonrigid (`cfg.s2p['nonrigid']`). It reads the `.sbx` once and writes:
   - `ConcatenatedMovie_MC.tif` (uint16)
   - `suite2p\plane0\data.bin` (int16), which `run_suite2p_on_MC` reuses
   - `ConcatenatedMovie_MC_shifts.mat` (-v7.3), with the same fields as `sbx_motion_correct`
   - `mc_diagnostics\`: the figures of MATLAB's `mc_diag_method.session` (see "Motion-correction figures")
5. Writes `output_behaviorConcat.mat` (`concatenatedBehavior`).
6. Corrects the reference (red), cropped to its session's output rectangle. It then registers the reference to the session with a rigid fit on mutual information. This step writes:
   - `ref_field_MC_registeration.tif`
   - `all_registeration_imgs.mat`
   - `merged_channel.tif`
   - `09_reference_registration.png`
7. Writes `file_locations.mat` and `matchedBeh_Tif_info.mat`.
8. Optionally runs `run_suite2p_on_MC.py` on the date's sessions, then axial-motion detection and / or correction (`axial_detect`, `axial_correct`; sessions with a usable z stack only, see `axial\README.md`), then `celltype`.

## Behavior outputs are identical to MATLAB's

`tests/test_parity.py` re-splits every behavior file and rebuilds every concatenation. It compares variables, class, size and values bit for bit:

```
python -m tests.test_parity "G:\Alice_2p\Alice_2p_Preprocess\*\*" --legacy-count
```

The existing MATLAB outputs were made by `split_and_bin` from before its 11/9/26 edit. That version stored the virmen `*_count` fields as a 1 x n row with 0 in empty bins. After the edit, the field is an n x 1 column with NaN in empty bins.

The port follows the current MATLAB source by default. Set `split_args={"legacy_virmen_count": True}` to reproduce the old files.

## Motion-correction figures

With `diagnostics=True`, `<session>\mc_diagnostics\` gets the same figures as MATLAB's `mc_diag_method.session`. They are made from statistics kept during the correction, so nothing is read twice.

| File | Shows |
|---|---|
| `00_mc_summary.png` | one-page overview (Python only) |
| `01_timecourses.png` | mean F, rigid and nonrigid shifts, correlation peak, frame-to-template correlation, PC1 |
| `02_PC1_corrected.png` | PC1 top / bottom means and the suite2p registration offsets per PC |
| `03_PC1_raw_segments.png` | PC1 of each raw segment |
| `04_mean_image_raw_vs_corrected.png` | mean images and their difference |
| `05_zoom_raw_vs_corrected.png` | zoomed patches |
| `06_bidi_scan_phase.png` | even / odd line offset |
| `07_early_vs_late.png` | first vs last sixth of the movie, sharpness and correlation per time bin |
| `07b_first_vs_second_half.png` | first vs second half of the movie, with an overlay (Python only) |
| `08_kymographs.png` | line profiles over time |
| `mc_diagnostics_summary.txt`, `mc_diagnostics.mat` | the numbers |

A session that was corrected before these figures existed gets them the next time the batch runs, without redoing the correction. For a single movie:

```
from calcium2p.mc_diag import session_from_files
session_from_files(r"...\ConcatenatedMovie_MC.tif", r"...\mc_diagnostics")
```

## One recording id, several formats or fields

All segments of a recording id are matched to its behavior file together. Segments that cannot share a movie then become separate sessions, each with its own folder, movie and `output_behaviorConcat.mat`:

| Segments differ in | Split? | Session name |
|---|---|---|
| nothing | no | `<session>` |
| frame size, frame rate or zoom | always | `<session>_160x796_100Hz` |
| stage position (more than `position_tol_um`, 5 um, in xy or z) | if `split_positions=True`; otherwise the log warns | `<session>_160x796_100Hz_seg004` |

- Positions, zoom and frame rate come from the `.sbx` info file. A value that is missing there never causes a split.
- `<session>\session_info.json` records the format, stage position and segments.
- suite2p and the axial step use each session's own frame rate, unless `suite2p_overrides["FS"]` is set. Rates within 2% of the default keep the default.
- A red reference with another frame size or zoom is not used for the sessions it does not fit.
- `celltype` still uses the single frame rate of its `config.yaml`; the log warns when a session differs.

The MATLAB batch does not split.

## What differs from MATLAB (by design)

- **Motion correction is suite2p's.** Rigid shifts are integer phase-correlation shifts; nonrigid adds sub-pixel block shifts. The output rectangle is estimated beforehand, from the rigid shifts of `crop_sample` frames spread over the recording. Edge pixels are replicated, as in `applyShifts`.
- **`bad` is flagged only.** Frames are flagged with the `sbx_motion_correct` rules but not re-shifted. suite2p's own flag is saved as `badS2p`.
- **No behavior copy.** The behavior file is not copied to the output folder unless `copy_behavior=True`. The movies are written there either way.
- **No reference tif by default.** The reference tif is only written with `write_ref_tif=True`; its mean image is in `ref_field_MC*_shifts.mat`.
- **Settings are fingerprinted.** Each motion correction keeps a `<movie>_manifest.json`. It is redone when its settings or `.sbx` files change, unless `redo_if_settings_changed=False`.
- **Z stacks are not ported yet.** The stacks are still kept out of the sessions.
- **Work overlaps.** Behavior, matching and raw projections for the next date run in a background thread during the current motion correction. Inside one motion correction, reading, registration (GPU when available) and writing also overlap.

The log goes to `batch_2p_log_<yymmdd>.txt` in `out_dir`, and step timings to `batch_2p_timing_<yymmdd>.csv`.
