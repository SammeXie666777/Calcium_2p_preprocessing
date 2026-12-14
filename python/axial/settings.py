"""Settings of the axial package (one dataclass; run_axial.py fills it from its USER INPUT section)."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class AxialSettings:
    # ---- what to run (the z-stack check always runs; both streams need a stack that passes it)
    detect: bool = True             # estimate the depth of the imaging plane over time (ztrace)
    correct: bool = False           # rescale F / Fneu to the reference depth (needs a ztrace and ROIs)
    overwrite: bool = False         # redo outputs that exist and are up to date

    # ---- z-stack gate (is this session's stack good enough to use?)
    min_peak_margin: float = 0.10   # session mean vs green stack: best plane corr - median of the others
    min_planes_each_side: int = 2   # stack planes needed above and below the session depth
    stack_step_um: float = 5.0      # z step, only when the stack itself does not say

    # ---- red depth check (red reference vs green session depth)
    depth_tol_planes: float | None = None  # None = the tolerance stored with the stack (MATLAB depthTolPlanes)
    red_ref_corr_ratio: float = 0.90       # a mismatch is acted on only if the red reference matches the
                                           # red stack at the green depth worse than this x its best match

    # ---- placing the stack on the session grid
    placement: str = "auto"         # "auto": MATLAB's zstack_<color>_session.tif when its match agrees
                                    # with the wide-search registration done here, else that
                                    # registration; "matlab" / "register": always one of them
    place_max_shift: int = 150      # px searched by that registration

    # ---- detection
    bin_frames: int = 8             # frames averaged per depth estimate (~0.25 s at 31 Hz)
    min_good_frames: int = 4        # fewer good (not bad) frames in a block -> no estimate
    bandpass_px: tuple = (1.0, 10.0)  # difference of Gaussians (sigma px): cell-sized detail only
    edge_px: int = 20               # border left out of the correlation (filter edge effects)
    min_block_margin: float = 0.02  # best - median corr of a block below this -> no estimate
    chunk_frames: int = 512         # frames read at once

    # ---- correction
    dz_um: float = 1.0              # profiles are interpolated to this z step
    min_profile_frac: float = 0.5   # profile below this fraction of its reference value -> unreliable
    peak_distance_um: float = 7.0   # scipy.signal.find_peaks settings of the paper (in um; the paper's
    peak_width_um: float = 2.0      # values are in 1-um stack slices)
    peak_wlen_um: float = 31.0
    peak_rel_height: float = 0.5
    neuropil_factor: str = "roi"    # "roi": Fneu divided by the ROI's factor (as the paper); "own":
                                    # by the factor of the neuropil mask's own profile
    stack_dark_level: float = 0.0   # subtracted from the stack before the profiles (PMT offset)
    movie_dark_level: float = 0.0   # subtracted from F / Fneu before the correction

    # ---- dF/F (same recipe as celltype.features.compute_dff, NaN-aware)
    fs: float = 31.25
    neuropil_coef: float = 0.7
    baseline_window_s: float = 60.0
    baseline_percentile: float = 8.0

    plots: bool = True

    def as_dict(self):
        return asdict(self)
