"""
zstack_io.py: the z stack of a session (made by z_stack_align_mc.m), its quality gate, and the
red-depth check.

INPUT (MATLAB, <session>\\z_stack\\)
    zstack_info.mat               'zstack': per stack (colour, channel, planes, z of each plane,
                                  did z move, alignment to the other stack), and the session
                                  match: green depth (session mean vs green stack), red depth
                                  (ref_field_MC_registeration.tif vs red stack), their comparison
    zstack_<color>_session.tif    each stack on the session grid (0 = no data)
    zstack_<color>.tif            each stack on its own grid (used when placing by registration)

load_zstack(sess_dir)            -> StackInfo or None
match_stacks(sess, info, s)      -> depth of the session in the green stack and of the red reference
                                    in the red stack, and both stacks on the session grid
check_stack(sess, info, s)       -> the gate (is the stack usable for axial motion?) and the
                                    red-depth decision; written to axial\\zstack_check.json

MATCHING: BOTH COLOURS ARE MATCHED AGAIN HERE
    The session mean is registered to every green plane and the red reference to every red plane,
    over a wide search (place_max_shift) that does not need to know which raw pixels the movie
    covers. MATLAB's own match is a cross-check: it searches a smaller range, and a stack recorded
    further away than that gives a confident-looking but wrong depth. placement = "auto" uses
    MATLAB's zstack_<color>_session.tif when the two agree, and this registration when they do not,
    when MATLAB's match is missing, or when it is older than the motion correction.

RED-DEPTH CHECK
    The green depth (where the functional movie sits in the stack) and the red depth (where the
    red reference recording sits in the red stack) are found separately. If they differ, the
    red reference may have been recorded at another plane than the functional movie (the two
    are separate acquisitions; focus can drift between them), or its registration to the
    session may be off. ROIs come from the functional (green) movie, so the red image that
    describes them is the red at the GREEN depth.

    Decision (red_image in zstack_check.json):
      no stack / no usable match        -> the red reference, as before
      depths agree (within tolerance)   -> the red reference: same plane, many frames averaged
      depths differ, red stack can be read at the green depth (the two stacks were aligned, or
      one stack saved both colours):
          the red reference still matches the red stack at the green depth almost as well as
          at its best plane (>= red_ref_corr_ratio x best; with 5-um planes neighbouring planes
          look alike)                   -> the red reference (flag: mismatch_weak)
          otherwise                     -> the red stack at the green depth (one plane,
                                           interpolated between the two nearest stack planes):
                                           axial\\red_stack_at_green_depth.tif
      depths differ, red stack cannot be read at the green depth (stacks not aligned)
                                        -> the red reference, flagged mismatch_unresolved:
                                           red labels of this session are less certain
    One interpolated plane rather than zstack_red_matched.tif (mean of 3 planes = 15 um): a slab
    that thick mixes in cells above and below the functional plane.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .imgproc import bandpass, corr_masked, parabola_peak, phase_shift, shift_image

ZDIR = "z_stack"
INFO = "zstack_info.mat"
RED_REF = "ref_field_MC_registeration.tif"
OUT_DIR = "axial"


# =============================================================================
# reading zstack_info.mat
# =============================================================================
@dataclass
class StackInfo:
    zdir: str
    mtime: float
    stacks: list                        # per stack: dict (see _stack)
    green: Optional[dict] = None        # green session match (0-based planes)
    red: Optional[dict] = None          # red reference match
    comparison: list = field(default_factory=list)
    depth_tol_planes: float = 1.0
    session_rect: Optional[list] = None

    def stack_of(self, color):
        for k, s in enumerate(self.stacks):
            if s["color"] == color:
                return k
        return None


def _f(x):
    return float(np.ravel(x)[0]) if np.size(x) else float("nan")


def _stack(s, step_um):
    z = np.asarray(s.zRel_um, float).ravel()
    if not np.isfinite(z).any():
        z = np.arange(int(s.nPlanes)) * step_um
    tb = s.toBase
    to_base = None
    if hasattr(tb, "_fieldnames"):
        to_base = {"plane_offset": _f(tb.planeOffset), "shift": np.ravel(tb.shift).astype(float),
                   "mean_corr": _f(tb.meanCorr)}
    return {"color": str(s.color), "channel": int(_f(s.outChannel)), "n_planes": int(_f(s.nPlanes)),
            "z_um": z, "z_moved": bool(_f(s.zMoved)), "to_base": to_base, "sbx": str(s.sbx)}


def _match(m):
    if m is None or not hasattr(m, "_fieldnames"):
        return None
    return {"stack": int(_f(m.stack)) - 1, "best_plane": int(_f(m.bestPlane)) - 1,
            "best_sub": _f(m.bestPlaneSubpixel) - 1, "depth_um": _f(m.depth_um),
            "corr": np.asarray(m.corrByPlane, float).ravel(), "at_end": bool(_f(m.atStackEnd)),
            "shift": np.ravel(m.shift).astype(float), "against": str(m.against)}


def load_zstack(sess_dir, step_um=5.0):
    """StackInfo of <sess_dir>\\z_stack\\zstack_info.mat, or None if there is no stack."""
    import scipy.io as sio
    zdir = os.path.join(sess_dir, ZDIR)
    p = os.path.join(zdir, INFO)
    if not os.path.isfile(p):
        return None
    z = sio.loadmat(p, squeeze_me=True, struct_as_record=False)["zstack"]
    info = StackInfo(zdir, os.path.getmtime(p), [_stack(s, step_um) for s in np.atleast_1d(z.stacks)])
    m = z.match
    if hasattr(m, "_fieldnames"):
        g = [x for x in np.atleast_1d(m.green) if hasattr(x, "_fieldnames")]
        r = [x for x in np.atleast_1d(m.red) if hasattr(x, "_fieldnames")]
        info.green = _match(g[0]) if g else None
        info.red = _match(r[0]) if r else None
        info.comparison = [{"green_stack": str(c.greenStack), "red_stack": str(c.redStack),
                            "diff_planes": _f(c.diffPlanes), "diff_um": _f(c.diff_um),
                            "agree": bool(_f(c.agree))}
                           for c in np.atleast_1d(m.comparison) if hasattr(c, "_fieldnames")]
        info.depth_tol_planes = _f(m.depthTolPlanes)
        info.session_rect = np.ravel(m.sessionRect).astype(float).tolist()
    return info


# =============================================================================
# the stack on the session grid
# =============================================================================
def _read_stack_tif(path):
    import tifffile
    v = tifffile.imread(path).astype(np.float32)
    if v.ndim == 2:
        v = v[None]
    v[v == 0] = np.nan                                    # MATLAB writes uncovered pixels as 0
    return v


def place_by_registration(vol, fixed, max_shift, sigmas=(1.0, 10.0)):
    """Put a stack (P x Hs x Ws, its own grid) on the grid of `fixed` (H x W, e.g. the session mean
    image) without knowing which raw pixels the session covers: both are padded to a common
    canvas, every plane is registered to `fixed` (phase correlation of band-passed images), the
    best-correlating plane is the depth, and its shift is applied to every plane (the planes are
    already aligned to each other). Returns (volume P x H x W, shift, corr per plane)."""
    P = vol.shape[0]
    H, W = fixed.shape
    Hc, Wc = max(H, vol.shape[1]), max(W, vol.shape[2])
    pad = lambda a: np.pad(a, ((0, Hc - a.shape[0]), (0, Wc - a.shape[1])), constant_values=np.nan)
    fb = bandpass(np.nan_to_num(pad(fixed), nan=float(np.nanmean(fixed))), sigmas)
    fmask = np.isfinite(pad(fixed))
    shifts = np.zeros((P, 2))
    corr = np.full(P, np.nan)
    for p in range(P):
        pl = pad(vol[p])
        pb = bandpass(np.nan_to_num(pl, nan=float(np.nanmean(pl))), sigmas)
        shifts[p] = phase_shift(fb, pb, max_shift)
        moved = shift_image(np.where(np.isfinite(pl), pb, np.nan), shifts[p])
        m = fmask & np.isfinite(moved)
        m[:20, :] = m[-20:, :] = False
        m[:, :20] = m[:, -20:] = False
        corr[p] = corr_masked(fb, moved, m) if m.sum() > 1000 else np.nan
    best = int(np.nanargmax(corr))
    out = np.stack([shift_image(pad(vol[p]), shifts[best])[:H, :W] for p in range(P)])
    return out, shifts[best], corr


def _sub(corr):
    """(best plane, sub-plane position, at the first / last plane) of a correlation-by-plane curve"""
    b = int(np.nanargmax(corr))
    d = parabola_peak(corr[b - 1], corr[b], corr[b + 1]) if 0 < b < len(corr) - 1 else 0.0
    return b, b + d, b in (0, len(corr) - 1)


def _apply_shift(vol, sh, shape):
    """every plane of a stack (own grid) moved by sh and cut to the session grid"""
    H, W = shape
    pad = lambda a: np.pad(a, ((0, max(H, a.shape[0]) - a.shape[0]), (0, max(W, a.shape[1]) - a.shape[1])),
                           constant_values=np.nan)
    return np.stack([shift_image(pad(pl), sh)[:H, :W] for pl in vol])


def stacks_share_grid(info):
    """True if one stack was aligned to the other by z_stack_align_mc (same xy grid, known plane offset)"""
    gi, ri = info.stack_of("green"), info.stack_of("red")
    if gi is None or ri is None:
        return False
    return gi == ri or (info.stacks[gi]["to_base"] is None) != (info.stacks[ri]["to_base"] is None)


def match_stacks(sess, info, s, log=print):
    """Depth match of both colours and the stacks on the session grid:
        green, red     {"best_plane", "best_sub" (0-based), "corr", "at_end", "shift", "at_limit"} or None
        green_volume, red_volume   P x Ly x Lx (NaN = no data) or None
        green_how, red_how         where each volume came from
        matlab                     MATLAB's green match, and whether it agrees
    """
    import tifffile
    out = {"green": None, "red": None, "green_volume": None, "red_volume": None,
           "green_how": "no green stack", "red_how": "no red stack", "matlab": {}}
    raw = {}
    for c in ("green", "red"):
        f = os.path.join(info.zdir, f"zstack_{c}.tif")
        if info.stack_of(c) is not None and os.path.isfile(f):
            raw[c] = _read_stack_tif(f)

    def match(vol, fixed):
        v, sh, corr = place_by_registration(vol, fixed, s.place_max_shift, s.bandpass_px)
        b, sub, end = _sub(corr)
        return v, {"best_plane": b, "best_sub": sub, "corr": corr, "at_end": end, "shift": sh,
                   "at_limit": bool(np.max(np.abs(sh)) >= s.place_max_shift - 1)}

    reg = {}
    if "green" in raw:
        reg["green"], out["green"] = match(raw["green"], sess.mean_img)
    ref = os.path.join(sess.sess_dir, RED_REF)
    if "red" in raw and os.path.isfile(ref):
        fixed = tifffile.imread(ref).astype(np.float32)
        if fixed.shape == sess.shape:
            fixed[fixed == 0] = np.nan
            reg["red"], out["red"] = match(raw["red"], fixed)

    # MATLAB's placement: usable if it is of this motion correction and finds the same depth
    ml, g = info.green, out["green"]
    use_matlab = ml is not None and s.placement != "register"
    if ml is not None:
        stale = bool(sess.shifts_path and os.path.isfile(sess.shifts_path)
                     and os.path.getmtime(sess.shifts_path) > info.mtime)
        out["matlab"] = {"green_plane": ml["best_sub"], "peak_corr": float(np.nanmax(ml["corr"])), "stale": stale}
        agree = not stale and (g is None or abs(ml["best_sub"] - g["best_sub"]) <= 1)
        out["matlab"]["agree"] = agree
        if not agree and s.placement == "auto":
            use_matlab = False
            why = "older than the motion correction" if stale else (
                f"plane {ml['best_sub'] + 1:.1f}, corr {np.nanmax(ml['corr']):.2f}; wide search: plane "
                f"{g['best_sub'] + 1:.1f}, corr {np.nanmax(g['corr']):.2f}")
            log(f"  ! MATLAB's z-stack match is not used ({why}): the files in z_stack\\ made from it "
                f"(*_session.tif, *_matched.tif, merged) may show the wrong depth; look at 00_stack_vs_session.png "
                f"and rerun z_stack_align_mc if this registration is the better one")
    if g is None and ml is not None and use_matlab:
        out["green"] = {k: ml[k] for k in ("best_plane", "best_sub", "corr", "at_end", "shift")}

    for c in ("green", "red"):
        f = os.path.join(info.zdir, f"zstack_{c}_session.tif")
        if use_matlab and os.path.isfile(f):
            v = _read_stack_tif(f)
            if v.shape[1:] == sess.shape:
                out[c + "_volume"], out[c + "_how"] = v, f"MATLAB (zstack_{c}_session.tif)"
                continue
        if s.placement == "matlab" or c not in raw:
            out[c + "_how"] = f"no zstack_{c}_session.tif on the movie's grid" if c in raw else f"no {c} stack"
        elif c == "red" and out["green"] is not None and "green" in reg and stacks_share_grid(info) \
                and raw["red"].shape[1:] == raw["green"].shape[1:]:
            out["red_volume"] = _apply_shift(raw["red"], out["green"]["shift"], sess.shape)
            out["red_how"] = "registration, with the green stack's shift (stacks aligned to each other)"
        elif c in reg:
            sh = out[c]["shift"]
            out[c + "_volume"] = reg[c]
            out[c + "_how"] = f"registration to the {'session mean' if c == 'green' else 'red reference'}, " \
                              f"shift [{sh[0]:+.1f} {sh[1]:+.1f}] px"
        else:
            out[c + "_how"] = f"{c} stack could not be placed"
    return out


# =============================================================================
# gate + red-depth check
# =============================================================================
def map_green_to_red(info, plane):
    """plane (0-based, sub-plane) of the green stack -> the same depth in the red stack's planes,
    or None when the stacks were not aligned. toBase.planeOffset: plane p of a stack ~ plane
    p + offset of the base (red) stack."""
    gi, ri = info.stack_of("green"), info.stack_of("red")
    if gi is None or ri is None:
        return None
    if gi == ri:
        return plane
    tg, tr = info.stacks[gi]["to_base"], info.stacks[ri]["to_base"]
    if tg is not None and tr is None:          # red is the base
        return plane + tg["plane_offset"]
    if tr is not None and tg is None:          # green is the base
        return plane - tr["plane_offset"]
    return None


def _interp_plane(vol, p):
    """the volume at sub-plane p (linear between the two nearest planes)"""
    p = float(np.clip(p, 0, vol.shape[0] - 1))
    i0 = int(np.floor(p))
    i1 = min(i0 + 1, vol.shape[0] - 1)
    w = p - i0
    return ((1 - w) * vol[i0] + w * vol[i1]).astype(np.float32)


def _interp_corr(corr, p):
    return float(np.interp(p, np.arange(len(corr)), corr)) if 0 <= p <= len(corr) - 1 else np.nan


def check_stack(sess, info, s, out_dir=None, log=print):
    """Gate for axial motion and red-depth decision. Returns a dict (also written as JSON):
        gate   {"ok", "reasons", ...}       stack usable for axial motion detection / correction
        red    {"image", "source", "flag", ...}   red image to use for structural (red) ID
        green_volume / red_volume            the stacks on the session grid (not in the JSON)
    """
    out_dir = out_dir or os.path.join(sess.sess_dir, OUT_DIR)
    res = {"session": sess.sess_dir, "fingerprint": sess.fingerprint, "source": sess.source,
           "gate": {"ok": False, "reasons": []}, "red": {}}
    ref_path = os.path.join(sess.sess_dir, RED_REF)
    have_ref = os.path.isfile(ref_path)
    res["red"] = {"image": ref_path if have_ref else None, "source": "reference" if have_ref else "none",
                  "flag": "no_stack"}
    if info is None:
        res["gate"]["reasons"].append("no z stack (z_stack\\zstack_info.mat)")
        _write(res, out_dir)
        return res
    reasons = res["gate"]["reasons"]
    gi = info.stack_of("green")

    m = match_stacks(sess, info, s, log)
    g, gvol, rvol, ghow = m["green"], m["green_volume"], m["red_volume"], m["green_how"]
    res["gate"].update(green_placement=ghow, red_placement=m["red_how"], matlab=m["matlab"])
    res["green_volume"], res["red_volume"] = gvol, rvol
    if gi is None or gvol is None:
        reasons.append(f"no green stack on the session grid ({ghow})")
    elif g is None:
        reasons.append("no green depth match")
    else:
        st = info.stacks[gi]
        corr = np.asarray(g["corr"], float)
        others = np.delete(corr, g["best_plane"])
        margin = float(corr[g["best_plane"]] - np.nanmedian(others))
        z = st["z_um"]
        depth = float(np.interp(g["best_sub"], np.arange(len(z)), z))
        res["gate"].update(green_plane=g["best_sub"], green_depth_um=depth, peak_corr=float(corr[g["best_plane"]]),
                           peak_margin=margin, n_planes=st["n_planes"],
                           planes_above=g["best_plane"], planes_below=st["n_planes"] - 1 - g["best_plane"],
                           z_um=z.tolist())
        if not st["z_moved"]:
            reasons.append("the green stack may not have moved in z")
        if margin < s.min_peak_margin:
            reasons.append(f"weak depth match (best - median corr {margin:.2f} < {s.min_peak_margin})")
        if g.get("at_limit"):
            reasons.append(f"stack further than place_max_shift ({s.place_max_shift} px) from the session")
        if g["at_end"]:
            reasons.append("session depth at the first / last stack plane")
        if min(g["best_plane"], st["n_planes"] - 1 - g["best_plane"]) < s.min_planes_each_side:
            reasons.append(f"fewer than {s.min_planes_each_side} stack planes above or below the session")
        if gvol.shape[1:] != sess.shape:
            reasons.append(f"stack grid {gvol.shape[1:]} != movie {sess.shape}")
    res["gate"]["ok"] = not reasons
    res["red"] = _red_decision(sess, info, s, g, m["red"], rvol, have_ref, ref_path, out_dir, log)
    _write(res, out_dir)
    return res


def _red_decision(sess, info, s, g, rm, rvol, have_ref, ref_path, out_dir, log):
    tol = info.depth_tol_planes if s.depth_tol_planes is None else s.depth_tol_planes
    d = {"image": ref_path if have_ref else None, "source": "reference" if have_ref else "none",
         "tolerance_planes": tol}
    ri = info.stack_of("red")
    red_plane = map_green_to_red(info, g["best_sub"]) if g is not None else None
    d["red_plane_at_green_depth"] = red_plane
    at_green = None
    if red_plane is not None and rvol is not None and 0 <= red_plane <= rvol.shape[0] - 1:
        at_green = _interp_plane(rvol, red_plane)
        os.makedirs(out_dir, exist_ok=True)
        _write_tif(os.path.join(out_dir, "red_stack_at_green_depth.tif"), at_green)
    if ri is None:
        d["flag"] = "no_red_stack"
        return d
    if not have_ref:
        if at_green is not None:
            d.update(image=os.path.join(out_dir, "red_stack_at_green_depth.tif"),
                     source="stack_at_green_depth", flag="no_reference")
        else:
            d["flag"] = "no_reference_and_red_not_at_green_depth"
        return d
    if g is None or rm is None:
        d["flag"] = "depth_unverified"
        return d
    # red depth - green depth, in red-stack planes when the stacks were aligned, else from the z of
    # each stack (assumes both stacks started at the same z)
    zg, zr = info.stacks[info.stack_of("green")]["z_um"], info.stacks[ri]["z_um"]
    step = float(np.median(np.abs(np.diff(zr)))) if len(zr) > 1 else s.stack_step_um
    at = lambda z, q: float(np.interp(q, np.arange(len(z)), z))
    dP = rm["best_sub"] - red_plane if red_plane is not None else \
        (at(zr, rm["best_sub"]) - at(zg, g["best_sub"])) / step
    others = np.delete(rm["corr"], rm["best_plane"])
    red_margin = float(np.nanmax(rm["corr"]) - np.nanmedian(others))
    d.update(diff_planes=dP, diff_um=dP * step, red_plane=rm["best_sub"], red_peak_corr=float(np.nanmax(rm["corr"])),
             red_peak_margin=red_margin)
    if red_margin < s.min_peak_margin or rm.get("at_limit"):
        d["flag"] = "depth_unverified"                    # no clear red depth: nothing to conclude
        log(f"  ! red reference: no clear depth in the red stack (best - median corr {red_margin:.2f})")
    elif abs(dP) <= tol:
        d["flag"] = "depths_agree"
    elif at_green is None:
        d["flag"] = "mismatch_unresolved"
        why = "stacks not aligned to each other" if red_plane is None else (
            f"it would be plane {red_plane + 1:.1f} of {info.stacks[ri]['n_planes']}" if rvol is not None
            else "red stack not on the session grid")
        d["why"] = why
        log(f"  ! red reference {dP:+.1f} planes from the green depth, and the red stack cannot be read at "
            f"the green depth ({why}): red labels of this session are less certain")
    else:
        rc = rm["corr"]
        ratio = _interp_corr(rc, red_plane) / float(np.nanmax(rc))
        d["red_ref_corr_ratio"] = ratio
        if ratio >= s.red_ref_corr_ratio:
            d["flag"] = "mismatch_weak"
            log(f"  o red reference {dP:+.1f} planes from the green depth, but it matches the red stack at the "
                f"green depth {ratio:.2f} x as well as at its best plane: reference kept")
        else:
            d.update(image=os.path.join(out_dir, "red_stack_at_green_depth.tif"),
                     source="stack_at_green_depth", flag="mismatch")
            log(f"  ! red reference {dP:+.1f} planes ({dP * step:+.1f} um) from the green depth, and it matches "
                f"the red stack at the green depth only {ratio:.2f} x as well as at its best plane: "
                f"red structural image = red stack at the green depth (axial\\red_stack_at_green_depth.tif)")
    return d


# =============================================================================
# output
# =============================================================================
def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items() if not k.endswith("_volume")}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def _write(res, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "zstack_check.json"), "w") as f:
        json.dump(_jsonable(res), f, indent=2)


def _write_tif(path, img):
    import tifffile
    a = np.nan_to_num(np.asarray(img, np.float32), nan=0.0)
    tifffile.imwrite(path, np.clip(a, 0, 65535).astype(np.uint16))
