"""
correct.py: rescale each ROI's fluorescence to the reference depth (method of Baruchin et al. 2026,
suite2p-in-depth, "ROI-specific axial fluorescence profiles and correction").

    1  profiles     each ROI's mask (suite2p stat: ypix, xpix, lam weights) applied to every plane
                    of the green stack on the session grid -> brightness vs depth, P_i(z); the same
                    for its neuropil mask (the masks suite2p extraction uses). Interpolated to dz_um.
    2  reliable     the part of P_i around the reference depth that can be trusted:
                    - peaks of P_i / P_i(z_ref) (scipy.signal.find_peaks, the paper's settings in um);
                      the region is bounded by the lowest points between neighbouring peaks (or
                      between a peak and the stack end) on either side of z_ref
                    - and P_i(z) / P_i(z_ref) >= min_profile_frac (0.5)
                    outside it the 2-D mask may be on another structure, or the cell too dim
    3  factor       c_i(t) = P_i(z(t)) / P_i(z_ref); NaN where z(t) is unknown or unreliable
    4  correct      F_i(t) / c_i(t) and Fneu_i(t) / c_i(t) (neuropil gets the ROI's factor, as in
                    the paper; neuropil_factor = "own" uses its own profile instead)
    5  dF/F         celltype's recipe (Fc = F - 0.7 Fneu, 8th-percentile 60-s rolling baselines,
                    denominator floored at 10% of the raw baseline), NaN-aware, for the corrected and
                    for the original traces, so the two can be compared directly

ASSUMPTION (the paper's): depth acts as a gain on a ROI's brightness (activity scales the profile but
does not change its shape). Checked per ROI by profile_corr: the stack profile against the profile
measured in the session itself (F binned by estimated depth).

OUTPUTS
    <plane0>\\F_axialcorrected.npy, Fneu_axialcorrected.npy, dff_axialcorrected.npy (ROIs x frames)
    <plane0>\\dff.npy                    same dF/F recipe on the original F / Fneu
    <plane0>\\Fall_axial.mat             all of the above + ztrace + zprofiles, for MATLAB
    <session>\\axial\\zprofiles.npz      profiles (ROI and neuropil), z grid, reliable masks
    <session>\\axial\\axial_factor.npy   c_i(t), ROIs x frames (float16)
    <session>\\axial\\correct_info.json  per-ROI summary (NaN fraction, profile_corr, 5th / 95th
                                          percentile of corrected / original F) and settings
"""
from __future__ import annotations

import json
import os
import time

import numpy as np


# =============================================================================
# masks and profiles
# =============================================================================
def roi_masks(stat, Ly, Lx, ops=None):
    """(cells, neuropil): per ROI (flat pixel index, weights) and the flat index of its neuropil
    mask, built with suite2p's own functions and the extraction's settings when available."""
    ops = ops or {}
    ex = ops.get("extraction", ops) if isinstance(ops.get("extraction", None), dict) else ops
    inner = int(ex.get("inner_neuropil_radius", 2))
    min_pix = int(ex.get("min_neuropil_pixels", 350))
    cells = []
    for st in stat:
        idx = (np.asarray(st["ypix"]) * Lx + np.asarray(st["xpix"])).astype(np.int64)
        lam = np.asarray(st.get("lam", np.ones(idx.size)), np.float32)
        cells.append((idx, lam / max(lam.sum(), 1e-9)))
    try:
        from suite2p.extraction import masks as s2m
        if any("radius" not in st for st in stat):          # stat made outside suite2p detection
            stat = [dict(st, radius=st.get("radius", np.sqrt(len(st["ypix"]) / np.pi))) for st in stat]
        cell_pix = s2m.create_cell_pix(stat, Ly=Ly, Lx=Lx)
        neu = s2m.create_neuropil_masks(ypixs=[s["ypix"] for s in stat], xpixs=[s["xpix"] for s in stat],
                                        cell_pix=cell_pix, inner_neuropil_radius=inner,
                                        min_neuropil_pixels=min_pix)
        neu = [np.asarray(n, np.int64) for n in neu]
    except Exception as e:                                 # suite2p not importable: no neuropil profiles
        print(f"  ! neuropil masks not built ({type(e).__name__}: {e}); neuropil uses the ROI factor")
        neu = [np.zeros(0, np.int64) for _ in stat]
    return cells, neu


def profiles(vol, cells, neu, dark=0.0, min_cover=0.8):
    """ROI and neuropil brightness per plane: (n_roi x P, n_roi x P). A plane where less than
    min_cover of the mask's weight has stack data gives NaN."""
    P = vol.shape[0]
    flat = vol.reshape(P, -1) - dark
    roi = np.full((len(cells), P), np.nan, np.float32)
    npl = np.full((len(cells), P), np.nan, np.float32)
    for i, (idx, w) in enumerate(cells):
        v = flat[:, idx]
        ok = np.isfinite(v)
        cov = (ok * w).sum(axis=1)
        val = np.where(ok, v, 0) @ w / np.maximum(cov, 1e-9)
        roi[i] = np.where(cov >= min_cover, val, np.nan)
        if neu[i].size:
            vn = flat[:, neu[i]]
            okn = np.isfinite(vn)
            cn = okn.mean(axis=1)
            npl[i] = np.where(cn >= min_cover, np.nansum(vn, axis=1) / np.maximum(okn.sum(axis=1), 1), np.nan)
    return roi, npl


def to_grid(prof, z_um, dz):
    """profiles (n x P, at z_um) -> (n x Z on a regular grid of step dz, the grid)"""
    grid = np.arange(z_um[0], z_um[-1] + dz / 2, dz)
    out = np.full((prof.shape[0], grid.size), np.nan, np.float32)
    for i, p in enumerate(prof):
        f = np.isfinite(p)
        if f.sum() >= 2:
            g = np.interp(grid, z_um[f], p[f])
            g[(grid < z_um[f].min()) | (grid > z_um[f].max())] = np.nan
            out[i] = g
    return out, grid


def reliable_region(norm, i_ref, s, dz):
    """bool mask over the grid: the part of one normalised profile (value 1 at i_ref) that the
    correction may use (see the module docstring, step 2)"""
    from scipy.signal import find_peaks
    Z = norm.size
    ok = np.isfinite(norm)
    if not ok[i_ref]:
        return np.zeros(Z, bool)
    y = np.where(ok, norm, np.nanmin(norm[ok]))
    peaks, _ = find_peaks(y, distance=max(1, int(round(s.peak_distance_um / dz))),
                          width=max(1, s.peak_width_um / dz), wlen=max(3, int(round(s.peak_wlen_um / dz))),
                          rel_height=s.peak_rel_height)
    lo, hi = 0, Z - 1
    if peaks.size:
        edges = np.concatenate([[0], peaks, [Z - 1]])
        valleys = [a + int(np.argmin(y[a:b + 1])) for a, b in zip(edges[:-1], edges[1:])]
        below = [v for v in valleys if v < i_ref]
        above = [v for v in valleys if v > i_ref]
        lo = max(below) if below else 0
        hi = min(above) if above else Z - 1
    m = np.zeros(Z, bool)
    m[lo:hi + 1] = True
    return m & ok & (y >= s.min_profile_frac)


def factors(prof_grid, grid, rel_mask, z_ref, ztrace):
    """c_i(t) = P_i(z(t)) / P_i(z_ref), NaN where z(t) is unknown or outside the reliable region:
    n_roi x frames (float32)"""
    Z = grid.size
    dz = grid[1] - grid[0] if Z > 1 else 1.0
    pos = (np.asarray(ztrace, float) - grid[0]) / dz
    fin = np.isfinite(pos) & (pos >= 0) & (pos <= Z - 1)
    i0 = np.clip(np.floor(np.nan_to_num(pos)).astype(int), 0, Z - 1)
    i1 = np.clip(i0 + 1, 0, Z - 1)
    w = (np.nan_to_num(pos) - i0).astype(np.float32)
    r = int(np.clip(round((z_ref - grid[0]) / dz), 0, Z - 1))
    ref = prof_grid[:, r:r + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (prof_grid[:, i0] * (1 - w) + prof_grid[:, i1] * w) / ref
    near = np.where(w < 0.5, i0, i1)
    out[:, ~fin] = np.nan
    out[~rel_mask[:, near]] = np.nan
    return out.astype(np.float32)


# =============================================================================
# dF/F (celltype recipe, NaN-aware)
# =============================================================================
def rolling_baseline(X, fs, window_s, pct):
    """rolling percentile per row on 1-s bins (NaN ignored), interpolated back to frames"""
    import pandas as pd
    n, T = X.shape
    b = max(1, int(round(fs)))
    nb = T // b
    if nb < 3:
        return np.repeat(np.nanpercentile(X, pct, axis=1)[:, None], T, axis=1).astype(np.float32)
    with np.errstate(invalid="ignore"), _quiet():
        binned = np.nanmean(X[:, :nb * b].reshape(n, nb, b), axis=2)
    size = max(1, min(nb, int(round(window_s))))
    base = pd.DataFrame(binned.T).rolling(size, center=True, min_periods=1).quantile(pct / 100).to_numpy().T
    centres = np.arange(nb) * b + (b - 1) / 2
    t = np.arange(T)
    out = np.empty((n, T), np.float32)
    for i in range(n):
        f = np.isfinite(base[i])
        out[i] = np.interp(t, centres[f], base[i, f]) if f.any() else np.nan
    return out


class _quiet:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a):
        self._w.__exit__(*a)


def dff(F, Fneu, s):
    """celltype.features.compute_dff with NaN-aware baselines"""
    Fc = F - s.neuropil_coef * Fneu
    F0c = rolling_baseline(Fc, s.fs, s.baseline_window_s, s.baseline_percentile)
    F0 = rolling_baseline(F, s.fs, s.baseline_window_s, s.baseline_percentile)
    denom = np.maximum(F0c, 0.1 * np.abs(F0) + 1e-6)
    return ((Fc - F0c) / denom).astype(np.float32)


# =============================================================================
# checks
# =============================================================================
def session_profile_corr(F, ztrace, prof_grid, grid, z_ref, bin_um=None):
    """per ROI: correlation between its stack profile and its profile in the session itself
    (median F in depth bins of the estimated depth, both normalised at z_ref). NaN when the
    session covers fewer than 3 depth bins. The paper reports a median of 0.81."""
    dz = grid[1] - grid[0] if grid.size > 1 else 1.0
    bin_um = bin_um or dz
    z = np.asarray(ztrace, float)
    fin = np.isfinite(z)
    if fin.sum() < 100:
        return np.full(F.shape[0], np.nan)
    edges = np.arange(np.floor(np.nanmin(z[fin])), np.ceil(np.nanmax(z[fin])) + bin_um, bin_um)
    k = np.digitize(z, edges) - 1
    bins = [b for b in range(len(edges) - 1) if np.sum((k == b) & fin) >= 50]
    if len(bins) < 3:
        return np.full(F.shape[0], np.nan)
    centres = np.array([(edges[b] + edges[b + 1]) / 2 for b in bins])
    med = np.stack([np.nanmedian(F[:, (k == b) & fin], axis=1) for b in bins], axis=1)
    sp = np.stack([np.interp(centres, grid, p) for p in prof_grid])
    out = np.full(F.shape[0], np.nan)
    for i in range(F.shape[0]):
        a, b = med[i], sp[i]
        f = np.isfinite(a) & np.isfinite(b)
        if f.sum() >= 3 and np.std(a[f]) > 0 and np.std(b[f]) > 0:
            out[i] = np.corrcoef(a[f], b[f])[0, 1]
    return out


# =============================================================================
# the stream
# =============================================================================
def correct_session(sess, gvol, z_um, ztrace, z_ref, s, out_dir, log=print):
    """Axial correction of one session's suite2p traces. Returns a dict of results."""
    t0 = time.time()
    pd_ = sess.plane_dir
    stat = np.load(os.path.join(pd_, "stat.npy"), allow_pickle=True)
    F = np.load(os.path.join(pd_, "F.npy")).astype(np.float32)
    Fneu = np.load(os.path.join(pd_, "Fneu.npy")).astype(np.float32)
    ops = {}
    for name in ("settings.npy", "ops.npy"):
        p = os.path.join(pd_, name)
        if os.path.isfile(p):
            ops = np.load(p, allow_pickle=True).item()
            break
    Ly, Lx = sess.shape
    if F.shape[1] != sess.n_frames:
        raise ValueError(f"F has {F.shape[1]} frames, the movie {sess.n_frames}")
    if ztrace.size != sess.n_frames:
        raise ValueError(f"ztrace has {ztrace.size} frames, the movie {sess.n_frames}")
    z_um = np.asarray(z_um, float)

    cells, neu = roi_masks(stat, Ly, Lx, ops)
    roi_p, neu_p = profiles(gvol, cells, neu, s.stack_dark_level)
    roi_g, grid = to_grid(roi_p, z_um, s.dz_um)
    neu_g, _ = to_grid(neu_p, z_um, s.dz_um)
    dz = grid[1] - grid[0] if grid.size > 1 else s.dz_um
    i_ref = int(np.clip(round((z_ref - grid[0]) / dz), 0, grid.size - 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = roi_g / roi_g[:, i_ref:i_ref + 1]
    rel = np.stack([reliable_region(n, i_ref, s, dz) for n in norm])
    c = factors(roi_g, grid, rel, z_ref, ztrace)
    if s.neuropil_factor == "own":
        neu_rel = np.isfinite(neu_g) & (neu_g > 0)
        cn = factors(neu_g, grid, neu_rel, z_ref, ztrace)
    else:
        cn = c

    F0, N0 = F - s.movie_dark_level, Fneu - s.movie_dark_level
    with np.errstate(invalid="ignore", divide="ignore"):
        Fz = (F0 / c + s.movie_dark_level).astype(np.float32)
        Nz = (N0 / cn + s.movie_dark_level).astype(np.float32)
        ratio = Fz / F
    dff_orig = dff(F, Fneu, s)
    dff_z = dff(Fz, Nz, s)

    pcorr = session_profile_corr(F, ztrace, roi_g, grid, z_ref)
    nan_frac = np.mean(~np.isfinite(c), axis=1)
    with _quiet():
        p05 = np.nanpercentile(ratio, 5, axis=1)
        p95 = np.nanpercentile(ratio, 95, axis=1)

    # outputs
    np.save(os.path.join(pd_, "F_axialcorrected.npy"), Fz)
    np.save(os.path.join(pd_, "Fneu_axialcorrected.npy"), Nz)
    np.save(os.path.join(pd_, "dff_axialcorrected.npy"), dff_z)
    np.save(os.path.join(pd_, "dff.npy"), dff_orig)
    np.save(os.path.join(out_dir, "axial_factor.npy"), c.astype(np.float16))
    np.savez(os.path.join(out_dir, "zprofiles.npz"), roi=roi_p, neuropil=neu_p, z_um=z_um,
             roi_grid=roi_g, neuropil_grid=neu_g, grid_um=grid, reliable=rel, z_ref=z_ref,
             profile_corr=pcorr, nan_frac=nan_frac, ratio_p05=p05, ratio_p95=p95)
    try:
        from scipy.io import savemat
        savemat(os.path.join(pd_, "Fall_axial.mat"), {
            "F_axialcorrected": Fz, "Fneu_axialcorrected": Nz, "dff_axialcorrected": dff_z, "dff": dff_orig,
            "ztrace": ztrace.astype(np.float32), "z_ref": z_ref, "zprofiles": roi_p, "z_um": z_um,
            "profile_corr": pcorr, "nan_frac": nan_frac}, do_compression=True)
    except Exception as e:
        log(f"  ! Fall_axial.mat not written: {e}")

    cells_ok = np.isfinite(p05)
    summary = {
        "n_rois": int(F.shape[0]), "z_ref_um": float(z_ref), "fingerprint": sess.key,
        "rois_with_nan_frac": int(np.sum(nan_frac > 0)), "rois_nan_over_10pct": int(np.sum(nan_frac > 0.1)),
        "median_nan_frac": float(np.median(nan_frac)),
        "median_ratio_p05": float(np.nanmedian(p05)) if cells_ok.any() else None,
        "median_ratio_p95": float(np.nanmedian(p95)) if cells_ok.any() else None,
        "rois_down_20pct": int(np.sum(p05 < 0.8)), "rois_up_20pct": int(np.sum(p95 > 1.2)),
        "median_profile_corr": float(np.nanmedian(pcorr)) if np.isfinite(pcorr).any() else None,
        "neuropil_factor": s.neuropil_factor, "seconds": round(time.time() - t0, 1),
        "settings": s.as_dict()}
    with open(os.path.join(out_dir, "correct_info.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    log(f"  correction: {summary['n_rois']} ROIs; {summary['rois_with_nan_frac']} with time points left out "
        f"({summary['rois_nan_over_10pct']} over 10%); corrected / original F: median 5th pct "
        f"{summary['median_ratio_p05']}, 95th pct {summary['median_ratio_p95']}; "
        f"{summary['rois_down_20pct']} ROIs down > 20%, {summary['rois_up_20pct']} up > 20% for 5% of the time; "
        f"stack vs session profile corr median {summary['median_profile_corr']}  ({summary['seconds']} s)")
    return {"F": F, "Fz": Fz, "factor": c, "roi_grid": roi_g, "grid": grid, "reliable": rel,
            "profile_corr": pcorr, "nan_frac": nan_frac, "ratio_p05": p05, "ratio_p95": p95,
            "dff": dff_orig, "dff_z": dff_z, "summary": summary}
