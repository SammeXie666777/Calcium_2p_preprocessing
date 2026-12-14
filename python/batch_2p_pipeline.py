"""2p preprocessing batch, all in Python (replaces registration\\batch_2p_Calcium.m + run_pipeline.ps1).

    split & bin behavior -> match to .sbx segments -> suite2p motion correction (rigid / nonrigid)
    -> output_behaviorConcat.mat -> reference (red) correction + registration -> file_locations.mat
    -> (optional) run_suite2p_on_MC cell detection -> (optional) celltype prediction

Edit the settings below, then run (from this folder, with the suite2p environment):

    python batch_2p_pipeline.py

Outputs have the same names and layout as the MATLAB batch. Behavior outputs (split movies, concatenation,
matching) are identical to MATLAB's; the motion correction is suite2p's (rigid integer + optional nonrigid
block shifts), written in the same files (ConcatenatedMovie_MC.tif, ConcatenatedMovie_MC_shifts.mat -v7.3)
plus suite2p\\plane0\\data.bin for run_suite2p_on_MC.
"""
from calcium2p.config import BatchConfig
from calcium2p.workflows.batch import run_batch

CFG = BatchConfig(
    # ---- folders
    root_dir=r"Y:\2p_animals",
    out_dir=r"G:\Alice_2p\Alice_2p_Preprocess",      # "" = outputs beside the raw data
    mouse_list=["m_443"],
    date_list=["261203"],                           # [] = every folder with .sbx files
    exclude_list=[],

    # ---- recordings
    rid_position=1,
    refid="ddd_000",
    ref_channel=2,
    func_channel=1,
    ttl_field="ttlIn2",
    split_args={},                 # e.g. {"virmenStartTTL": 3, "legacy_virmen_count": True}
    max_frame_mismatch=5,
    split_positions=False,         # True: segments of one rid where the stage moved (> position_tol_um = 5)
                                   # are separate sessions; other frame size / rate / zoom always are
    copy_behavior=True,           # True: copy the raw behavior .mat into the output folder (as MATLAB)

    # ---- motion correction
    device="auto",                 # GPU if torch sees one, else CPU
    bidi_shift="auto",             # 0 = off, "auto", or a lag in px
    crop=(1, 80, float("inf"), float("inf")),
    out_crop=(),                   # () = valid region of every run; or a fixed [r1 c1 r2 c2] (raw px)
    diagnostics=True,
    overwrite=False,

    # ---- outputs
    write_mc_tif=True,             # needed by run_suite2p_on_MC / celltype
    write_s2p_bin=True,            # suite2p\plane0\data.bin, so suite2p skips the tif conversion
    write_ref_tif=False,           # the reference's mean image is kept in its _shifts.mat

    # ---- cell identification after each date
    run_suite2p=False,
    suite2p_overrides={},          # module settings of run_suite2p_on_MC, e.g. {"FS": 31.25, "TAU": 0.7}
    axial_detect=False,            # depth over time from the z stack (sessions with a usable stack)
    axial_correct=False,           # F / Fneu / dF/F corrected for it (needs suite2p ROIs)
    axial_settings={},             # e.g. {"bin_frames": 8}; see axial/settings.py
    run_celltype=False,
    celltype_config=r"",           # e.g. r"...\python\celltype\config.yaml"
)
CFG.s2p.update(
    nonrigid=True,                 # False = rigid only
    block_size=(128, 128),
    maxregshiftNR=5,
)

if __name__ == "__main__":
    run_batch(CFG)
