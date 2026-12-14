# axial: axial (z) motion of 2-D sessions that have a z stack

Runs **after** motion correction and suite2p. Suite2p's source extraction is not changed, and none of its files are overwritten. A session without a z stack, or whose stack fails the gate, is skipped.

There are two independent streams. Use either, both, or neither:

| Stream | What it does | Needs |
|---|---|---|
| `detect` | depth of the imaging plane over time | registered movie + green z stack |
| `correct` | F / Fneu rescaled to a common depth, plus dF/F | a depth trace (from this run or an earlier one) + suite2p ROIs |

With neither, only the z-stack check runs.

The method follows Baruchin et al. 2026 ("suite2p-in-depth", z-stack correction). It is written from the paper's methods; none of their code is used.

## Run

From `Calcium_2p_preprocessing\python`, with the suite2p environment:

```powershell
python -m axial.run_axial "G:\...\m_443\261205" --detect
```

```powershell
python -m axial.run_axial "G:\...\m_443\261205" --detect --correct
```

```powershell
python -m axial.run_axial "G:\...\m_443\261205" --check-only
```

- A folder can be a session or any folder above sessions.
- Without a flag, the choices in `run_axial.py`'s USER INPUT section are used.
- Up-to-date outputs are kept unless `--overwrite` is given. Outputs made from an older motion correction are not reused.
- In the Python batch (`batch_2p_pipeline.py`) the switches are `axial_detect` and `axial_correct`.

## Files

| Module | Role |
|---|---|
| `session_io.py` | **adapter**: one view of a session whatever made its motion correction (MATLAB `sbx_motion_correct`, `calcium2p`, suite2p's own registration, or a bare registered tif) |
| `zstack_io.py` | reads the stack, puts it on the session grid, quality gate, red-depth check |
| `detect.py` | depth trace |
| `correct.py` | ROI depth profiles, reliable range, correction, dF/F |
| `plots.py` | diagnostic figures |
| `settings.py` | every setting, with its default and meaning |
| `run_axial.py` | command line and user input |

## Outputs

`<session>\axial\`:

- `zstack_check.json`: gate result and reasons, and the red-depth decision (which red image to use for structural ID, and why).
- `red_stack_at_green_depth.tif`: red stack at the functional plane's depth.
- `ztrace.npy`, `ztrace_rel.npy`: depth per frame (um), absolute in the stack and relative to the reference depth. `zcorr.npy`, `zblocks.npz`: the raw estimates.
- `zprofiles.npz`, `axial_factor.npy`: per-ROI profiles and correction factors (correct stream).
- `detect_info.json`, `correct_info.json`: summary numbers and settings. `axial_log.txt`.
- Figures `00` to `04`: stack on session, correlation heatmap, depth trace, profiles, correction summary.

`<session>\suite2p\plane0\` (correct stream):

- `F_axialcorrected.npy`, `Fneu_axialcorrected.npy`, `dff_axialcorrected.npy`: ROIs x frames, NaN where the correction is not reliable.
- `dff.npy`: the same dF/F recipe on the original traces, for comparison.
- `Fall_axial.mat`: the same arrays for MATLAB.

## The z-stack gate

Both streams need all of these:

- the green stack could be placed on the session grid;
- the green stack moved in z;
- the session's depth match has a clear peak;
- the session is not at the stack's first or last plane, with at least 2 planes on either side.

## Matching the stack to the session

`zstack_io.py` registers the session mean to every green plane and the red reference to every red plane, searching up to 150 px. MATLAB's own match is used only when it finds the same depth (within 1 plane). Otherwise the log says so and this registration is used. `zstack_check.json` records both.

MATLAB used to search 20 px, which was too little for some sessions and gave a wrong depth. It now searches `cfg.zstack.matchMaxShift` (100 px). Sessions processed before that change need `z_stack_align_mc` rerun for their own `z_stack\` files to be right.

## The red-depth check

The depth of the functional movie (green) and of the red reference recording are found separately. They differ when the red reference was recorded at another plane, or when its registration is off. ROIs come from the green movie, so the red image that describes them is the red at the **green** depth:

| Result | Red image for structural ID |
|---|---|
| no stack | red reference, as before |
| depths agree | red reference: same plane, many frames averaged |
| no clear depth for one of them | red reference, flagged `depth_unverified` |
| differ, but the reference matches the stack at the green depth at least 90% as well as at its best plane | red reference (`mismatch_weak`) |
| differ clearly, red stack readable at the green depth | red stack at the green depth (`mismatch`) |
| differ, and the red stack cannot be read at the green depth (not aligned to the green one, or it ends before that depth) | red reference, flagged `mismatch_unresolved`: labels less certain |

The result is a recommendation in `zstack_check.json`. suite2p and celltype do not read it yet.

## Reading the figures

- `01`: a sharp white ridge means confident depth; a broad or jumping one means ambiguous depth.
- `03`: green (session, F by estimated depth) should follow black (stack profile). Where they differ, do not trust that ROI's correction.
- `04`: profile correlation near 1, few ROIs with many NaN.

## Limits

- **Stack spacing.** With 5 um planes the depth comes from interpolation between planes; 1-2 um steps would be better.
- **Green only.** Depth is measured on GCaMP, so strong synchronous activity can look like motion. Averaging 8 frames per estimate reduces this.
- **Gain assumption.** Depth is assumed to scale a cell's brightness without changing its profile's shape.
