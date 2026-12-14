"""Diagnostic figures (ports of mc_diag_method.segments / referenceFigure / shift, plus a motion-correction
summary drawn from statistics collected during the registration pass, so no second read of the movie).

segments(sbx_files, out_png, ...)          <session>_segment_projections.png + .mat (S, meanImg, maxImg)
mc_figure(out, D, diag_dir, name)          mc_diagnostics/00_mc_summary.png + mc_metrics.mat (one-page overview;
                                           the MATLAB figures 01-08 are in mc_diag.py)
reference_figure(ref_tif, mc_path, png)    mc_diagnostics/09_reference_registration.png
"""
from __future__ import annotations

import os

import numpy as np

from .io.mat import save_mat
from .utils import prctile1


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def phase_shift(ref, img):
    """mc_diag_method.shift: (dy, dx, peak), img(y, x) ~ ref(y - dy, x - dx); Hann taper, parabolic sub-pixel"""
    ref = np.nan_to_num(np.asarray(ref, float))
    img = np.nan_to_num(np.asarray(img, float))
    h, w = ref.shape
    tap = np.outer(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(h) / max(h - 1, 1)),
                   0.5 - 0.5 * np.cos(2 * np.pi * np.arange(w) / max(w - 1, 1)))
    a = (ref - ref.mean()) * tap
    b = (img - img.mean()) * tap
    R = np.fft.fft2(b) * np.conj(np.fft.fft2(a))
    R /= np.maximum(np.abs(R), np.finfo(float).eps)
    cc = np.fft.fftshift(np.real(np.fft.ifft2(R)))
    i = int(np.argmax(cc))
    py, px = divmod(i, w)
    peak = float(cc[py, px])
    dy = py - h // 2
    dx = px - w // 2
    if 0 < py < h - 1:
        d = cc[py - 1, px] - 2 * cc[py, px] + cc[py + 1, px]
        if d < 0:
            dy += 0.5 * (cc[py - 1, px] - cc[py + 1, px]) / d
    if 0 < px < w - 1:
        d = cc[py, px - 1] - 2 * cc[py, px] + cc[py, px + 1]
        if d < 0:
            dx += 0.5 * (cc[py, px - 1] - cc[py, px + 1]) / d
    return float(dy), float(dx), peak


def _r01(x, lim):
    return np.clip((np.asarray(x, float) - lim[0]) / max(lim[1] - lim[0], np.finfo(float).eps), 0, 1)


def segments(sbx_files, out_png, channel=1, crop=(1, 80, np.inf, np.inf), nSample=1500, first=1, title=""):
    """mean / max projection of every raw segment and its shift vs segment 1"""
    from .io.sbx import projections
    P = [projections(f, channel=channel, crop=crop, nSample=nSample, first=first) for f in sbx_files]
    n = len(P)
    shiftVs1 = np.zeros((n, 2))
    peak = np.zeros((n, 1))
    for i in range(1, n):
        shiftVs1[i, 0], shiftVs1[i, 1], peak[i, 0] = phase_shift(P[0]["mean"], P[i]["mean"])
    mlim = prctile1(np.concatenate([p["mean"].ravel() for p in P]).astype(float), [1, 99.7])
    xlim = prctile1(np.concatenate([p["max"].ravel() for p in P]).astype(float), [1, 99.7])
    plt = _plt()
    fig, ax = plt.subplots(3, n, figsize=(min(5 * n + 1.5, 24), 10), squeeze=False)
    m1 = _r01(P[0]["mean"], mlim)
    rows = ["mean projection", "max projection (sampled frames)", "overlay: segment 1 (magenta) + this (green)"]
    for i, p in enumerate(P):
        ax[0, i].imshow(p["mean"], cmap="gray", vmin=mlim[0], vmax=mlim[1])
        sh = "reference segment" if i == 0 else f"shift vs seg 1: dy {shiftVs1[i, 0]:+.2f}, dx {shiftVs1[i, 1]:+.2f} px"
        ax[0, i].set_title(f"{p['name']}\n{p['nFramesDisk']} frames on disk, {p['nSampled']} sampled\n{sh}", fontsize=9)
        ax[1, i].imshow(p["max"].astype(float), cmap="gray", vmin=xlim[0], vmax=xlim[1])
        if i == 0:
            ax[2, i].imshow(m1, cmap="gray")
            ax[2, i].set_title("(segment 1 alone)", fontsize=9)
        else:
            mk = _r01(p["mean"], mlim)
            ax[2, i].imshow(np.stack([m1, mk, m1], -1))
    for r in range(3):
        for a in ax[r]:
            a.axis("off")
        ax[r, 0].text(-0.05, 0.5, rows[r], transform=ax[r, 0].transAxes, rotation=90, ha="right", va="center")
    title = title or os.path.basename(os.path.dirname(sbx_files[0]))
    fig.suptitle(f"Raw segments to be concatenated: {title}  (channel {channel}, before motion correction)",
                 fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    S = dict(names=[p["name"] for p in P], nFramesDisk=np.array([[p["nFramesDisk"] for p in P]], float),
             nSampled=np.array([[p["nSampled"] for p in P]], float), shiftVs1=shiftVs1, peak=peak)
    save_mat(os.path.splitext(out_png)[0] + ".mat",
             dict(S=S, meanImg=[p["mean"] for p in P], maxImg=[p["max"] for p in P]))
    return S


def mc_figure(out, D, diag_dir, name, log=print):
    """summary of one motion correction: shifts, peak correlation, frame-to-template correlation and mean F
    (raw vs corrected), mean / max images, time-binned mean images (raw vs corrected) and their drift"""
    plt = _plt()
    os.makedirs(diag_dir, exist_ok=True)
    dy, dx = np.ravel(out["dy"]), np.ravel(out["dx"])
    cm, bad = np.ravel(out["cmax"]), np.ravel(out["bad"]).astype(bool)
    N = dy.size
    t = np.arange(1, N + 1)
    seg = out["frameIndex"][:, 0]
    bounds = np.flatnonzero(np.diff(seg)) + 1.5
    fig = plt.figure(figsize=(16, 13))
    gs = fig.add_gridspec(5, 4)
    a = fig.add_subplot(gs[0, :])
    a.plot(t, dy, lw=0.6, label="dy")
    a.plot(t, dx, lw=0.6, label="dx")
    a.set_ylabel("rigid shift (px)")
    a.legend(loc="upper right")
    a2 = fig.add_subplot(gs[1, :], sharex=a)
    a2.plot(t, cm, lw=0.5, color="k")
    a2.plot(t[bad], cm[bad], "r.", ms=3, label=f"flagged ({bad.sum()})")
    a2.set_ylabel("phase-corr peak")
    a2.legend(loc="upper right")
    a3 = fig.add_subplot(gs[2, :], sharex=a)
    a3.plot(t, D["corr_raw"], lw=0.5, color="0.6", label=f"raw (median {np.median(D['corr_raw']):.3f})")
    a3.plot(t, D["corr_cor"], lw=0.5, color="C2", label=f"corrected (median {np.median(D['corr_cor']):.3f})")
    a3.set_ylabel("corr with template")
    a3.legend(loc="lower right")
    a3.set_xlabel("frame")
    for ax_ in (a, a2, a3):
        for b in bounds:
            ax_.axvline(b, color="m", lw=0.8, ls="--")
    lim = prctile1(np.ravel(out["meanImg"]), [1, 99.7])
    for k, (img, ttl) in enumerate([(out["meanImg"], "mean image (corrected)"),
                                    (np.asarray(out["maxImg"], float), "max image (corrected)")]):
        ax_ = fig.add_subplot(gs[3:, k])
        l = lim if k == 0 else prctile1(np.ravel(img), [1, 99.7])
        ax_.imshow(img, cmap="gray", vmin=l[0], vmax=l[1])
        ax_.set_title(ttl)
        ax_.axis("off")
    # drift of the time-binned means relative to the first bin (raw vs corrected)
    drift = {}
    for key in ("raw", "cor"):
        B = D["bin_" + key]
        drift[key] = np.array([phase_shift(B[0], B[i])[:2] for i in range(B.shape[0])])
    ax_ = fig.add_subplot(gs[3, 2:])
    for key, c in (("raw", "0.6"), ("cor", "C2")):
        ax_.plot(np.hypot(*drift[key].T), "o-", color=c, label="raw" if key == "raw" else "corrected")
    ax_.set_ylabel("drift of binned mean vs bin 1 (px)")
    ax_.set_xlabel("time bin (10 per recording)")
    ax_.legend()
    ax_ = fig.add_subplot(gs[4, 2:])
    ax_.plot(t, D["meanF_raw"], lw=0.5, color="0.6", label="raw")
    ax_.plot(t, D["meanF_cor"], lw=0.5, color="C2", label="corrected")
    ax_.set_ylabel("mean F")
    ax_.legend(loc="upper right")
    nr = out.get("nonrigid")
    ttl = (f"{name}: {N} frames, {'nonrigid' if nr else 'rigid'} (suite2p), output "
           f"{int(out['crop']['outSize'][0, 0])} x {int(out['crop']['outSize'][0, 1])} px, "
           f"rectangle {np.ravel(out['crop']['out']).astype(int).tolist()}")
    fig.suptitle(ttl, fontweight="bold")
    fig.tight_layout()
    png = os.path.join(diag_dir, "00_mc_summary.png")
    fig.savefig(png, dpi=110)
    plt.close(fig)
    save_mat(os.path.join(diag_dir, "mc_metrics.mat"), dict(
        corrRaw=np.asarray(D["corr_raw"]).reshape(-1, 1), corrCorrected=np.asarray(D["corr_cor"]).reshape(-1, 1),
        meanFRaw=np.asarray(D["meanF_raw"]).reshape(-1, 1), meanFCorrected=np.asarray(D["meanF_cor"]).reshape(-1, 1),
        binMeanRaw=np.moveaxis(D["bin_raw"], 0, -1), binMeanCorrected=np.moveaxis(D["bin_cor"], 0, -1),
        driftRaw=drift["raw"], driftCorrected=drift["cor"]))
    log(f"  diagnostics -> {png}")


def reference_figure(ref_tif, mc_path, out_png, name):
    """mc_diag_method.referenceFigure"""
    from scipy import ndimage
    from .io.mat import load_mat
    from .reference import crop_out
    plt = _plt()
    sess_dir = os.path.dirname(mc_path)
    R = load_mat(os.path.join(sess_dir, "all_registeration_imgs.mat"))
    green = np.asarray(R["avg_mcvid"], float)
    red = np.asarray(R["registered"], float)
    lim = lambda x: np.interp([1, 99.7], np.linspace(0, 100, x.size), np.sort(x.ravel()))
    g, r = _r01(green, lim(green)), _r01(red, lim(red))

    def ed(x):
        x = ndimage.gaussian_filter(x, 1)
        return np.hypot(ndimage.sobel(x, 0), ndimage.sobel(x, 1))
    dy, dx, pk = phase_shift(ed(g), ed(r))
    ov = (red > 0) & (green > 0)
    ncc = float(np.corrcoef(g[ov], r[ov])[0, 1]) if ov.sum() > 2 else float("nan")
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    tile = ((yy // 64) + (xx // 64)) % 2 == 0
    cb = g * tile + r * ~tile
    refCrop, sessCrop = crop_out(ref_tif), crop_out(mc_path)
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    ax = ax.ravel()
    ax[0].imshow(g, cmap="gray")
    ax[0].set_title("session mean image (functional channel)\nmotion-corrected movie")
    ax[1].imshow(r, cmap="gray")
    ax[1].set_title("reference (structural channel), registered\nrigid, into the session frame")
    ax[2].imshow(np.stack([r, g, np.zeros_like(g)], -1))
    ax[2].set_title("overlay: session = green, reference = red\nyellow = aligned; single colour = mismatch")
    ax[3].imshow(cb, cmap="gray")
    ax[3].set_title("checkerboard (64 px tiles): session / reference\nstructures should continue across tile borders")
    ax[4].imshow(np.asarray(R["avg_refvid"], float), cmap="gray")
    ax[4].set_title("reference mean image BEFORE registration\nnative crop of its own motion correction")
    same = "   -> same raw pixels" if refCrop == sessCrop else "   -> different pixels (offset used as start)"
    txt = [f"residual shift (edge phase correlation): dy {dy:+.2f}, dx {dx:+.2f} px",
           f"   correlation peak {pk:.2f} (low = unreliable)",
           f"intensity correlation in the overlap (NCC): {ncc:.2f}", "",
           f"reference crop.out [r1 c1 r2 c2]: {[int(v) for v in refCrop]}",
           f"session   crop.out [r1 c1 r2 c2]: {[int(v) for v in sessCrop]}", same, "",
           f"session image {green.shape[0]} x {green.shape[1]} px; reference "
           f"{np.shape(R['avg_refvid'])[0]} x {np.shape(R['avg_refvid'])[1]} px"]
    ax[5].text(0, 1, "\n".join(txt), va="top", fontsize=11, family="monospace")
    for a in ax:
        a.axis("off")
    fig.suptitle(f"{name} - registration of the reference to the session (rigid)", fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
