"""Bidirectional scan phase (even / odd line offset): resolveBidi of sbx_motion_correct.m.

Estimated on the raw frames, always recorded; applied (when frames are read, before the template, the shifts
and the output) if bidi_shift is 'auto' (and the estimate is reliable) or a number. Applied shifts =
[-lag/2, +lag/2] for the odd / even raw rows, Lanczos-3 along the row (io.sbx.bidi_shift_rows).
"""
from __future__ import annotations

import numpy as np

from ..io.sbx import bidi_offset


def resolve_bidi(files, channel, rc, first, cfg, log=print):
    """(bidi record dict, [shiftOdd, shiftEven])"""
    b = cfg.bidi_shift
    if isinstance(b, str):
        if b.lower() != "auto":
            raise ValueError("'bidi_shift' must be 0, a number (px) or 'auto'.")
        mode = "auto"
    elif isinstance(b, (int, float)) and np.isfinite(b):
        mode = "manual" if b != 0 else "off"
    else:
        raise ValueError("'bidi_shift' must be 0, a number (px) or 'auto'.")
    kw = dict(channel=channel, crop=rc, first=first, nFrames=cfg.bidi_nframes, maxLag=cfg.bidi_max_lag,
              bands=cfg.bidi_bands)
    B = bidi_offset(files, shifts=(0, 0), **kw)
    B["mode"] = mode
    lag = 0.0
    if mode == "auto":
        if B["reliable"]:
            lag = B["lag"]
        else:
            log(f"Warning: bidi_shift auto: estimate not reliable (lag {B['lag']:.2f} px, peak corr "
                f"{float(np.max(B['cc'])):.2f}); not applied.")
    elif mode == "manual":
        lag = float(b)
    shifts = [-lag / 2, lag / 2]
    B["applied"] = np.array([shifts], float)
    B["lagAfter"] = float("nan")
    B["lagBandsAfter"] = np.full(np.shape(B["lagBands"]), np.nan)
    B["ccAfter"] = np.zeros((0, 0))
    if lag != 0:
        A = bidi_offset(files, shifts=shifts, **kw)
        B["lagAfter"] = A["lag"]
        B["lagBandsAfter"] = A["lagBands"]
        B["ccAfter"] = A["cc"]
    B["convention"] = ("lag > 0: features of odd raw rows lie lag columns right of the same features in even rows. "
                       "applied = [shiftOdd shiftEven] px, out(:,c) = in(:,c-shift) (+ = right) = [-lag/2 +lag/2].")
    bands = np.round(np.ravel(B["lagBands"]), 2).tolist()
    log(f"Bidirectional scan offset (even vs odd rows): {B['lag']:+.2f} px (per-frame median {B['lagMedian']:+.2f}, "
        f"MAD {B['lagMAD']:.2f}; bands {bands}){'' if B['reliable'] else '  [NOT RELIABLE]'}")
    if lag != 0:
        log(f"  applied {lag:+.2f} px (odd rows {shifts[0]:+.2f}, even rows {shifts[1]:+.2f}); residual after "
            f"correction {B['lagAfter']:+.2f} px (bands {np.round(np.ravel(B['lagBandsAfter']), 2).tolist()})")
    else:
        log(f"  not applied (bidi_shift = {'0' if mode == 'off' else 'auto, unreliable'})")
    return B, shifts


def bidi_summary(B):
    """the 'bidi' entry of file_locs (readBidi of batch_2p_Calcium.m)"""
    if B is None:
        return None
    sc = lambda v: float(np.ravel(np.asarray(v, float))[0])
    ap = np.ravel(np.asarray(B["applied"], float))
    mode = B["mode"] if isinstance(B["mode"], str) else str(np.ravel(B["mode"])[0])
    return dict(mode=mode, lag=sc(B["lag"]), appliedLag=float(ap[1] - ap[0]), lagAfter=sc(B["lagAfter"]),
                lagBands=np.asarray(B["lagBands"], float).reshape(1, -1), reliable=bool(sc(B["reliable"])))
