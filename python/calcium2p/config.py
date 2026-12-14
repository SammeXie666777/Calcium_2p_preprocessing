"""Settings of the batch (the `cfg` struct of batch_2p_Calcium.m, plus the suite2p and output switches)."""
from __future__ import annotations

from dataclasses import dataclass, field


def _default_s2p():
    """overrides of suite2p.default_settings()["registration"] (suite2p 1.1)"""
    return dict(
        nonrigid=True,            # False = rigid only
        block_size=(128, 128),    # nonrigid block size (px)
        maxregshiftNR=5,          # max nonrigid shift per block (px, on top of the rigid shift)
        subpixel=10,              # nonrigid sub-pixel resolution (1/10 px)
        snr_thresh=1.2,           # blocks below this SNR take their neighbours' shift
        maxregshift=0.1,          # max rigid shift, fraction of the smaller frame side
        smooth_sigma=1.15,        # spatial smoothing of the phase correlation (px)
        spatial_taper=3.45,
        smooth_sigma_time=0,
        nimg_init=300,            # frames for the reference image
        batch_size=500,           # frames per registration batch
        norm_frames=True,
        th_badframes=1.0,
    )


def _default_zstack():
    return dict(enable=True, order=("green", "red"), maxFrames=10000, framesPerPlane=30, stepUm=None,
                dropFrames=2, nIter=3, outlierMAD=3, maxShift=20, bidi=True, registerOnGreen=True,
                maxPlaneOffset=3, matchHalfWidth=1, depthTolPlanes=1)


@dataclass
class BatchConfig:
    # ---- folders
    root_dir: str = r"Y:\2p_animals"
    out_dir: str = r"G:\Alice_2p\Alice_2p_Preprocess"   # '' = outputs beside the raw data
    mouse_list: list = field(default_factory=list)
    date_list: list = field(default_factory=list)
    exclude_list: list = field(default_factory=list)    # relative to root_dir: 'mouse3' or 'mouse1\\260930'

    # ---- steps
    export_tifs: bool = False          # per-channel raw tifs of every .sbx (inspection only, slow)
    split_behavior: bool = True
    motion_correct: bool = True
    behavior_concat: bool = True
    reference: bool = True             # red reference, after the sessions
    register_ref: bool = True
    zstack: bool = False               # z stack correction: not ported yet (the stacks are still kept out
                                       # of the sessions when zstack_cfg['enable'])
    diagnostics: bool = True           # segment projections, MC figures, reference registration figure
    overwrite: bool = False            # True = redo steps whose outputs exist
    redo_if_settings_changed: bool = True   # redo a motion correction made with other settings (manifest)

    # ---- recordings: names end in ddd_ddd; position rid_position (1 or 2) is the recording id
    rid_position: int = 1
    refid: str = "ddd_000"             # the reference .sbx ('d' = any digit)
    ref_channel: int = 2               # PMT channel of the reference (2 = red)
    func_channel: int = 1              # PMT channel of the functional movie (1 = green)
    behav_tag: list = field(default_factory=list)
    recording_tag: list = field(default_factory=list)
    zstack_cfg: dict = field(default_factory=_default_zstack)

    # ---- behavior split & bin (split_and_bin_grid_behav_files)
    ttl_field: str = "ttlIn2"
    split_args: dict = field(default_factory=dict)      # e.g. {"virmenStartTTL": 3}; {"legacy_virmen_count":
                                       # True} = virmen *_count fields as split_and_bin before its 11/9/26 edit
    max_frame_mismatch: int = 5

    # ---- segments of one recording id that cannot share a movie become separate sessions, named
    #      <session>_<rows>x<cols>_<rate>Hz (frame size, frame rate or zoom differ: always split)
    split_positions: bool = False      # True: also split where the stage moved (several fields in one rid);
                                       # names get _seg<###>. False: only a warning
    position_tol_um: float = 5.0       # stage moves up to this (xy, and z) count as the same field
    copy_behavior: bool = False        # True: copy the raw behavior file to the output folder (as MATLAB)

    # ---- motion correction (suite2p registration)
    s2p: dict = field(default_factory=_default_s2p)
    device: str = "auto"               # 'auto' (GPU if torch sees one), 'cuda' or 'cpu'
    bidi_shift: object = "auto"        # 0 = off, 'auto', or a lag in px (sbx_motion_correct 'bidiShift')
    bidi_nframes: int = 200
    bidi_max_lag: int = 8
    bidi_bands: int = 4
    crop: tuple = (1, 80, float("inf"), float("inf"))   # raw-frame crop [row1 col1 row2 col2]
    crop_prctile: float = 0.5          # output rectangle covers rigid shifts between these percentiles
    crop_sample: int = 3000            # frames whose rigid shift sets the output rectangle (before the pass)
    match_ref_crop: bool = True        # reference cropped to its session's output rectangle
    out_crop: tuple = ()               # fixed output rectangle for every run (raw-frame px), () = per run
    drop_first_frame: bool = True
    reject_outliers: bool = True       # 'bad' flags as sbx_motion_correct (moving-median jumps, weak peaks)
    outlier_window: int = 15
    outlier_nmad: float = 6
    outlier_min_jump: float = 3
    min_peak_ratio: float = 0.3

    # ---- outputs
    write_mc_tif: bool = True          # ConcatenatedMovie_MC.tif (run_suite2p_on_MC / celltype need it)
    write_s2p_bin: bool = True         # <session>\suite2p\plane0\data.bin, written in the same pass
    write_ref_tif: bool = False        # the reference movie; its mean image is in the _shifts.mat anyway

    # ---- cell ID after each date folder
    run_suite2p: bool = False          # run_suite2p_on_MC.py on every session of the date
    suite2p_overrides: dict = field(default_factory=dict)   # module constants of run_suite2p_on_MC, e.g. {"FS": 31.25}
    run_celltype: bool = False         # celltype.batch_celltype predict on those sessions
    celltype_config: str = ""          # celltype config.yaml

    # ---- axial (z) motion, only for sessions with a usable z stack (python/axial, after suite2p);
    #      two independent switches: either, both or neither
    axial_detect: bool = False         # depth of the imaging plane over time (<session>\\axial\\ztrace.npy)
    axial_correct: bool = False        # F / Fneu corrected for it + dff_axialcorrected (needs suite2p ROIs)
    axial_settings: dict = field(default_factory=dict)   # fields of axial.settings.AxialSettings to override

    def check(self):
        if self.rid_position not in (1, 2):
            raise ValueError("rid_position must be 1 or 2")
        if (self.run_suite2p or self.run_celltype) and not self.write_mc_tif:
            raise ValueError("run_suite2p / run_celltype find the sessions by ConcatenatedMovie_MC.tif: "
                             "set write_mc_tif=True")
        if self.run_celltype and not self.celltype_config:
            raise ValueError("run_celltype needs celltype_config (path of celltype config.yaml)")
        if self.out_crop and len(self.out_crop) != 4:
            raise ValueError("out_crop must be [row1 col1 row2 col2] or ()")
        return self
