"""Cell identification after the motion correction of a date folder:
run_suite2p_on_MC.py (imported; its module constants overridden by cfg.suite2p_overrides) on every session,
then celltype (python -m celltype.batch_celltype predict) on the same sessions.

The motion correction already wrote suite2p\\plane0\\data.bin (int16 = uint16 // 2, what suite2p would make
from the tif); run_suite2p_on_MC reuses it when REUSE_BINARY is on and FAST_DISK is empty (its defaults).
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys

PY_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _module():
    if PY_DIR not in sys.path:
        sys.path.insert(0, PY_DIR)
    return importlib.import_module("run_suite2p_on_MC")


def session_fs(session, default):
    """frame rate of a session's movie (session_info.json, from the .sbx header); default if it is unknown
    or within 2% of the default, so sessions at the usual rate keep exactly the usual setting"""
    try:
        with open(os.path.join(session, "session_info.json"), encoding="utf-8") as f:
            fps = json.load(f).get("fps")
    except (OSError, ValueError):
        fps = None
    return default if not fps or abs(fps - default) <= 0.02 * default else float(fps)


def run_suite2p(sessions, cfg, log=print):
    """[(session, 'ok' / 'FAILED: ...')]. Frame rate: suite2p_overrides["FS"] if given (every session), else
    each session's own."""
    m = _module()
    fs_default, fs_fixed = m.FS, "FS" in (cfg.suite2p_overrides or {})
    for k, v in (cfg.suite2p_overrides or {}).items():
        if not hasattr(m, k):
            raise AttributeError(f"run_suite2p_on_MC has no setting {k}")
        setattr(m, k, v)
    if getattr(m, "FAST_DISK", None):
        log("  ! run_suite2p_on_MC.FAST_DISK is set: the data.bin written by the motion correction is not reused")
    out = []
    for i, s in enumerate(sessions, 1):
        try:
            if not fs_fixed:
                m.FS = session_fs(s, fs_default)
                if m.FS != fs_default:
                    log(f"  o {os.path.basename(s)}: frame rate {m.FS:g} Hz")
            m.run_session(s, m.make_settings(), label=f"[{i}/{len(sessions)}] ")
            out.append((s, "ok"))
        except Exception as e:
            log(f"  ! suite2p FAILED {s}: {type(e).__name__}: {e}")
            out.append((s, f"FAILED: {e}"))
    if not fs_fixed:
        m.FS = fs_default
    return out


def run_axial(sessions, cfg, log=print):
    """axial.run_axial on every session: [(session, status)]. Sessions without a usable z stack
    are skipped there; suite2p's own outputs are not changed."""
    if PY_DIR not in sys.path:
        sys.path.insert(0, PY_DIR)
    from axial.run_axial import run_sessions
    from axial.settings import AxialSettings
    out = []
    for p in sessions:
        fs = (cfg.suite2p_overrides or {}).get("FS") or session_fs(p, 31.25)
        s = AxialSettings(detect=cfg.axial_detect, correct=cfg.axial_correct,
                          **{"fs": fs, "overwrite": cfg.overwrite, **(cfg.axial_settings or {})})
        out += run_sessions([p], s, log=log)
    return out


def run_celltype(sessions, cfg, log=print):
    odd = [os.path.basename(s) for s in sessions if session_fs(s, 31.25) != 31.25]
    if odd:
        log(f"  ! celltype uses one frame rate (config.yaml) for all sessions, but these differ from 31.25 Hz: "
            f"{', '.join(odd)}")
    cmd = [sys.executable, "-u", "-m", "celltype.batch_celltype", "predict", "--config", cfg.celltype_config,
           "--sessions", *sessions]
    log(f"  celltype: {' '.join(cmd[3:6])} ... ({len(sessions)} session(s))")
    p = subprocess.Popen(cmd, cwd=PY_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    for line in p.stdout:
        log("    " + line.rstrip())
    rc = p.wait()
    return "ok" if rc == 0 else f"FAILED: celltype exit code {rc}"
