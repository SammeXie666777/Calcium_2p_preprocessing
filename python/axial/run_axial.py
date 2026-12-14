"""
run_axial.py: axial (z) motion of 2-D sessions that have a z stack: detection and / or correction.

Two independent streams, chosen in USER INPUT or on the command line (either, both or neither):
    detect    depth of the imaging plane over time (ztrace), from the movie and the green stack
    correct   F / Fneu rescaled to the reference depth, + dF/F (needs a ztrace: from this run's
              detection, or from an earlier one made from the same movie)
Neither = only the z-stack check (gate + red-depth decision, axial\\zstack_check.json).

A session without a z stack, or whose stack fails the gate, is skipped (reason in the log);
suite2p's outputs are never changed, new files are written next to them.

USAGE (from Calcium_2p_preprocessing\\python, with the suite2p environment)
    python -m axial.run_axial <folder> [<folder> ...] [--detect] [--correct] [--check-only]
                              [--overwrite] [--plane-dir suite2p\\plane0]
    A folder is a session (holds ConcatenatedMovie_MC.tif or suite2p\\plane0) or a folder above
    sessions (date / animal). Without --detect / --correct / --check-only the USER INPUT
    choices are used.

OUTPUTS: <session>\\axial\\ (see detect.py, correct.py, plots.py, zstack_io.py) and, with the
correction, <plane0>\\F_axialcorrected.npy, Fneu_axialcorrected.npy, dff_axialcorrected.npy,
dff.npy, Fall_axial.mat.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime

if __package__ in (None, ""):                         # run as a script: make the package importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "axial"

import numpy as np

from axial.settings import AxialSettings
from axial.session_io import MC_TIF, open_session
from axial.zstack_io import OUT_DIR, RED_REF, check_stack, load_zstack
from axial.detect import detect_depth, load_depth
from axial.correct import correct_session
from axial import plots

# =============================================================================
# USER INPUT
# =============================================================================
SESSIONS = [r"G:\Alice_2p\Alice_2p_Preprocess\m_443"]   # sessions or folders above them
DETECT_AXIAL_MOTION = True        # depth over time (needs a z stack)
CORRECT_AXIAL_MOTION = False      # rescale F / Fneu, dF/F (needs a ztrace and suite2p ROIs)
PLANE_DIR = r"suite2p\plane0"     # suite2p plane folder, relative to the session
SEARCH_DEPTH = 3
SETTINGS = AxialSettings(
    fs=31.25,                     # frame rate of the movie (dF/F baselines, figures)
    bin_frames=8,                 # frames per depth estimate
    neuropil_factor="roi",        # "roi" (paper) | "own"
    placement="auto",             # "auto" | "matlab" | "register"
    overwrite=False,
)


# =============================================================================
class _Tee:
    """write to a log file and pass the message on (to print, or the batch log)"""

    def __init__(self, path, log=print):
        self.f = open(path, "a", encoding="utf-8")
        self.log = log

    def __call__(self, *a):
        msg = " ".join(str(x) for x in a)
        self.log(msg)
        self.f.write(msg + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def find_sessions(folders, depth=SEARCH_DEPTH, plane_dir=PLANE_DIR):
    """session folders at or below each folder (a session holds the movie or a suite2p plane)"""
    is_sess = lambda d: os.path.isfile(os.path.join(d, MC_TIF)) or os.path.isfile(
        os.path.join(d, plane_dir, "ops.npy"))
    out = []
    for f in folders:
        f = os.path.abspath(f)
        if is_sess(f):
            out.append(f)
            continue
        base = f.rstrip(os.sep).count(os.sep)
        for root, dirs, _ in os.walk(f):
            if is_sess(root):
                out.append(root)
                dirs[:] = []
            elif root.count(os.sep) - base >= depth:
                dirs[:] = []
            else:
                dirs[:] = [d for d in sorted(dirs) if d.lower() not in ("suite2p", "z_stack", OUT_DIR,
                                                                         "mc_diagnostics", "raw_tifs")]
    return sorted(set(out))


def run_session(sess_dir, s, plane_dir=PLANE_DIR, log=print):
    """z-stack check + the chosen streams for one session. Returns a status string."""
    pdir = os.path.join(sess_dir, plane_dir)
    sess = open_session(sess_dir, plane_dir=pdir if os.path.isdir(pdir) else None)
    out_dir = os.path.join(sess_dir, OUT_DIR)
    os.makedirs(out_dir, exist_ok=True)
    log(f"  {sess.describe()}")
    for n in sess.notes:
        log(f"  o {n}")

    info = load_zstack(sess_dir, s.stack_step_um)
    sess.stack_key = "" if info is None else str(int(info.mtime))
    check = check_stack(sess, info, s, out_dir, log)
    g, r = check["gate"], check["red"]
    log(f"  z stack: {'OK' if g['ok'] else 'not usable'}"
        + ("" if g["ok"] else " (" + "; ".join(g["reasons"]) + ")"))
    if "green_depth_um" in g:
        log(f"    green depth plane {g['green_plane'] + 1:.1f} of {g['n_planes']} ({g['green_depth_um']:.1f} um), "
            f"corr {g['peak_corr']:.2f}, margin {g['peak_margin']:.2f}; placement: {g.get('green_placement')}")
    log(f"  red structural image: {r.get('source')} ({r.get('flag')})"
        + (f", red - green depth {r['diff_planes']:+.1f} planes" if r.get("diff_planes") is not None else ""))
    if s.plots and info is not None:
        try:
            import tifffile
            rr = os.path.join(sess_dir, RED_REF)
            red_ref = tifffile.imread(rr).astype(np.float32) if os.path.isfile(rr) else None
            rag = os.path.join(out_dir, "red_stack_at_green_depth.tif")
            red_at = tifffile.imread(rag).astype(np.float32) if os.path.isfile(rag) else None
            plots.stack_vs_session(sess, check, out_dir, red_ref, red_at)
        except Exception as e:
            log(f"  ! stack figure failed: {type(e).__name__}: {e}")

    if not (s.detect or s.correct):
        return "checked"
    if not g["ok"]:
        return "skipped: " + ("no z stack" if info is None else "stack not usable")
    gvol = check["green_volume"]
    z_um = np.asarray(g["z_um"], float)
    title = os.path.relpath(sess_dir, os.path.dirname(os.path.dirname(os.path.dirname(sess_dir))))
    status = []

    # ---- stream 1: detection
    ztrace = z_ref = None
    if s.detect:
        old, why = load_depth(out_dir, sess.key)
        if old is not None and not s.overwrite:
            log("  depth: existing ztrace.npy is up to date (overwrite=True to redo)")
            ztrace, z_ref = old, why["z_ref_um"]
            status.append("detect: existing")
        else:
            res = detect_depth(sess, gvol, z_um, s, out_dir, log)
            ztrace, z_ref = res["ztrace"], res["z_ref"]
            if s.plots:
                try:
                    plots.depth_figures(res, s.fs, out_dir, title)
                except Exception as e:
                    log(f"  ! depth figures failed: {type(e).__name__}: {e}")
            mz = g.get("green_depth_um")
            if mz is not None and np.isfinite(z_ref):
                log(f"    reference depth {z_ref:.1f} um vs depth of the session mean image {mz:.1f} um")
            status.append("detect: done")

    # ---- stream 2: correction
    if s.correct:
        if ztrace is None:
            ztrace, why = load_depth(out_dir, sess.key)
            if ztrace is None:
                log(f"  ! correction skipped: {why}")
                return "; ".join(status + [f"correct: skipped ({why})"])
            z_ref = why["z_ref_um"]
        if sess.plane_dir is None or not os.path.isfile(os.path.join(sess.plane_dir, "stat.npy")):
            log("  ! correction skipped: no suite2p ROIs (stat.npy)")
            return "; ".join(status + ["correct: skipped (no suite2p)"])
        ci = os.path.join(out_dir, "correct_info.json")
        done = os.path.join(sess.plane_dir, "F_axialcorrected.npy")
        if os.path.isfile(ci) and os.path.isfile(done) and not s.overwrite:
            with open(ci) as f:
                fp = json.load(f).get("fingerprint")
            newer = os.path.getmtime(ci) >= os.path.getmtime(os.path.join(out_dir, "ztrace.npy")) and \
                os.path.getmtime(ci) >= os.path.getmtime(os.path.join(sess.plane_dir, "F.npy"))
            if fp == sess.key and newer:
                log("  correction: existing outputs are up to date (overwrite=True to redo)")
                return "; ".join(status + ["correct: existing"])
        if not np.isfinite(z_ref):
            log("  ! correction skipped: no reference depth (every block unresolved)")
            return "; ".join(status + ["correct: skipped (no depth)"])
        cres = correct_session(sess, gvol, z_um, np.asarray(ztrace, float), float(z_ref), s, out_dir, log)
        if s.plots:
            try:
                plots.correction_figures(cres, ztrace, z_ref, out_dir, title)
            except Exception as e:
                log(f"  ! correction figures failed: {type(e).__name__}: {e}")
        status.append("correct: done")
    sess.movie.close()
    return "; ".join(status)


def run_sessions(sessions, s, plane_dir=PLANE_DIR, log=print):
    """[(session, status)]; each session also logs to <session>\\axial\\axial_log.txt"""
    out = []
    for i, sd in enumerate(sessions, 1):
        os.makedirs(os.path.join(sd, OUT_DIR), exist_ok=True)
        tee = _Tee(os.path.join(sd, OUT_DIR, "axial_log.txt"), log)
        tee(f"\n=== [{i}/{len(sessions)}] axial: {sd}  ({datetime.now():%Y-%m-%d %H:%M:%S}; "
             f"detect={s.detect}, correct={s.correct})")
        t0 = time.time()
        try:
            st = run_session(sd, s, plane_dir, tee)
        except Exception as e:
            tee(f"  ! FAILED: {type(e).__name__}: {e}")
            tee(traceback.format_exc())
            st = f"FAILED: {e}"
        tee(f"  -> {st} ({time.time() - t0:.0f} s)")
        tee.close()
        out.append((sd, st))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--detect", action="store_true", help="estimate the depth over time")
    ap.add_argument("--correct", action="store_true", help="correct F / Fneu and compute dF/F")
    ap.add_argument("--check-only", action="store_true", help="only the z-stack check")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--plane-dir", default=PLANE_DIR)
    a = ap.parse_args(argv)
    s = SETTINGS
    if a.check_only:
        s.detect = s.correct = False
    elif a.detect or a.correct:
        s.detect, s.correct = a.detect, a.correct
    else:
        s.detect, s.correct = DETECT_AXIAL_MOTION, CORRECT_AXIAL_MOTION
    s.overwrite = s.overwrite or a.overwrite
    sessions = find_sessions(a.folders or SESSIONS, plane_dir=a.plane_dir)
    print(f"{len(sessions)} session(s); detect={s.detect}, correct={s.correct}")
    res = run_sessions(sessions, s, a.plane_dir)
    print("\n==================== SUMMARY ====================")
    for sd, st in res:
        print(f"{sd}\n    {st}")


if __name__ == "__main__":
    main()
