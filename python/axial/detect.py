"""
detect.py: depth of the imaging plane over time, from the registered movie and the green z stack
(method of Baruchin et al. 2026, suite2p-in-depth, "estimation of imaging depth").

    1  blocks      bin_frames consecutive frames are averaged (bad frames left out): single frames
                   are too noisy, and averaging over ~0.25 s also dampens single calcium events
    2  band-pass   blocks and stack planes are filtered the same way (difference of Gaussians,
                   1 and 10 px): what is compared is the pattern of cell-sized structures, not
                   overall brightness (which changes with activity and with depth)
    3  correlate   every block against every stack plane (Pearson correlation over the pixels that
                   hold data in the movie and in every plane, edges left out). The movie is already
                   registered and the stack already on the session grid, so no shift is searched.
    4  depth       best plane, refined by a parabola through it and its two neighbours; z of that
                   sub-plane position (um). Unresolved (NaN): best plane is the first or last one
                   (the plane may lie outside the stack), or the best correlation is not clearly
                   above the others (best - median < min_block_margin)
    5  per frame   linear between neighbouring block centres; NaN inside unresolved blocks
    reference depth z_ref = median over the session

OUTPUTS (<session>\\axial\\)
    ztrace.npy        (frames,) depth in um, stack coordinates (z of the stack's first plane = 0)
    ztrace_rel.npy    (frames,) depth relative to z_ref (positive = toward later stack planes; whether
                      that is deeper depends on the direction the stack was recorded in)
    zcorr.npy         (planes, blocks) correlation of every block with every plane
    zblocks.npz       block start / end frames, block depth, block margin
    detect_info.json  z_ref, plane z, settings, summary numbers, fingerprint of the movie
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from .imgproc import bandpass_kernel, parabola_peak


def _normalize_rows(X, mask_idx):
    """rows of X (n x pixels, already restricted to mask) -> zero mean, unit norm"""
    X = X - X.mean(axis=1, keepdims=True)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1
    return X / n


def detect_depth(sess, gvol, z_um, s, out_dir, log=print):
    """Depth trace of the session. gvol: green stack on the session grid (P x Ly x Lx, NaN = no
    data); z_um: z of each plane. Returns a dict with the arrays and summary numbers."""
    t0 = time.time()
    P, Ly, Lx = gvol.shape
    z_um = np.asarray(z_um, float)

    # pixels compared: data in the movie and in every plane, and away from the edges (the
    # Fourier band-pass is circular there); computed inside the bounding box of the valid area
    valid = sess.valid & np.isfinite(gvol).all(axis=0)
    ys, xs = np.where(valid)
    if ys.size < 5000:
        raise ValueError("fewer than 5000 pixels covered by both the movie and the stack")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    box = (slice(y0, y1), slice(x0, x1))
    m = valid[box].copy()
    e = int(s.edge_px)
    m[:e, :] = m[-e:, :] = False
    m[:, :e] = m[:, -e:] = False
    idx = np.flatnonzero(m.ravel())
    h, w = m.shape
    K = bandpass_kernel((h, w), s.bandpass_px)

    def filt(a):                              # (n, h, w) -> (n, pixels in mask), NaN filled first
        a = np.where(np.isfinite(a), a, np.nanmean(a, axis=(-2, -1), keepdims=True))
        b = np.fft.irfft2(np.fft.rfft2(a) * K, s=(h, w)).astype(np.float32)
        return b.reshape(b.shape[0], -1)[:, idx]

    S = _normalize_rows(filt(gvol[(slice(None),) + box]), idx)            # P x pixels

    # blocks of frames
    T = sess.n_frames
    B = int(s.bin_frames)
    starts = np.arange(0, T, B)
    nb = len(starts)
    corr = np.full((P, nb), np.nan, np.float32)
    good = ~sess.bad_frames
    nread = max(B, (int(s.chunk_frames) // B) * B)
    log(f"  depth detection: {T} frames in {nb} blocks of {B}, {idx.size} pixels, {P} planes")
    for c0 in range(0, T, nread):
        c1 = min(T, c0 + nread)
        mov = sess.movie.read(c0, c1)[(slice(None),) + box]
        blocks, which = [], []
        for b0 in range(c0, c1, B):
            b1 = min(c1, b0 + B)
            g = good[b0:b1]
            if g.sum() < min(s.min_good_frames, b1 - b0):
                continue
            blocks.append(mov[b0 - c0:b1 - c0][g].mean(axis=0))
            which.append(b0 // B)
        if blocks:
            X = _normalize_rows(filt(np.stack(blocks)), idx)                 # n x pixels
            corr[:, which] = (S @ X.T).astype(np.float32)
        if (c0 // nread) % 20 == 0:
            log(f"    frames {c0}-{c1} of {T} ({time.time() - t0:.0f} s)")

    # depth per block
    best = np.full(nb, -1)
    ok = np.isfinite(corr).all(axis=0)
    best[ok] = np.argmax(corr[:, ok], axis=0)
    sub = np.full(nb, np.nan)
    margin = np.full(nb, np.nan)
    for j in np.flatnonzero(ok):
        c = corr[:, j]
        b = best[j]
        margin[j] = c[b] - np.median(np.delete(c, b))
        if 0 < b < P - 1 and margin[j] >= s.min_block_margin:
            sub[j] = b + parabola_peak(c[b - 1], c[b], c[b + 1])
    zb = np.interp(sub, np.arange(P), z_um)
    zb[~np.isfinite(sub)] = np.nan

    # per frame: linear between block centres, NaN inside unresolved blocks
    centres = starts + (np.minimum(starts + B, T) - starts - 1) / 2.0
    fin = np.isfinite(zb)
    frame_block = np.minimum(np.arange(T) // B, nb - 1)
    ztrace = np.full(T, np.nan)
    if fin.sum() >= 2:
        ztrace = np.interp(np.arange(T), centres[fin], zb[fin])
    ztrace[~fin[frame_block]] = np.nan
    z_ref = float(np.nanmedian(zb)) if fin.any() else np.nan

    res = {"ztrace": ztrace.astype(np.float32), "ztrace_rel": (ztrace - z_ref).astype(np.float32),
           "zcorr": corr, "block_start": starts, "block_end": np.minimum(starts + B, T),
           "block_depth": zb.astype(np.float32), "block_margin": margin.astype(np.float32),
           "z_um": z_um, "z_ref": z_ref}
    rel = ztrace - z_ref
    q = np.nanpercentile(rel, [5, 50, 95]) if np.isfinite(rel).any() else [np.nan] * 3
    info = {"z_ref_um": z_ref, "z_ref_plane": float(np.interp(z_ref, z_um, np.arange(P))) if np.isfinite(z_ref) else None,
            "z_um": z_um.tolist(), "n_blocks": int(nb), "bin_frames": B,
            "unresolved_frac": float(np.mean(~np.isfinite(ztrace))),
            "at_stack_end_frac": float(np.mean(ok & ((best == 0) | (best == P - 1)))),
            "depth_p05_p50_p95_um": [float(v) for v in q], "depth_range_um": float(q[2] - q[0]),
            "median_margin": float(np.nanmedian(margin)), "pixels": int(idx.size),
            "fingerprint": sess.key, "settings": s.as_dict(), "seconds": round(time.time() - t0, 1)}
    res["info"] = info
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "ztrace.npy"), res["ztrace"])
    np.save(os.path.join(out_dir, "ztrace_rel.npy"), res["ztrace_rel"])
    np.save(os.path.join(out_dir, "zcorr.npy"), corr)
    np.savez(os.path.join(out_dir, "zblocks.npz"), start=starts, end=res["block_end"],
             depth_um=res["block_depth"], margin=res["block_margin"], z_um=z_um)
    with open(os.path.join(out_dir, "detect_info.json"), "w") as f:
        json.dump(info, f, indent=2, default=float)
    log(f"  depth: reference {z_ref:.1f} um (plane {info['z_ref_plane']}), 5-95% range "
        f"{info['depth_range_um']:.1f} um, unresolved {100 * info['unresolved_frac']:.1f}% of frames, "
        f"at a stack end {100 * info['at_stack_end_frac']:.1f}% of blocks ({info['seconds']} s)")
    return res


def load_depth(out_dir, fingerprint=None):
    """(ztrace, info) saved by detect_depth, or (None, reason) if missing or made from another movie"""
    p = os.path.join(out_dir, "ztrace.npy")
    j = os.path.join(out_dir, "detect_info.json")
    if not (os.path.isfile(p) and os.path.isfile(j)):
        return None, "no ztrace.npy (run the detection first)"
    with open(j) as f:
        info = json.load(f)
    if fingerprint and info.get("fingerprint") != fingerprint:
        return None, "ztrace.npy was made from another version of the movie or z stack (run the detection again)"
    return np.load(p), info
