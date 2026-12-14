"""Motion-correction diagnostics: the figures, metrics and summary of mc_diag_method.session (MATLAB).

session(data, out_dir, name)                     from statistics collected during the motion correction
session_from_files(mc_tif, out_dir, sbx_files)   from a finished ConcatenatedMovie_MC.tif and its raw .sbx

Figures (PNG, in out_dir), same names and content as MATLAB:
  01_timecourses                  mean F, rigid dy/dx, nonrigid residual, correlation peak, frame-to-template
                                  correlation (raw vs corrected), PC1
  02_PC1_corrected                PC1 top / bottom means, their difference, PC offsets (suite2p metric)
  03_PC1_raw_segments             the same PC1 maps for every raw segment
  04_mean_image_raw_vs_corrected  mean images and their difference
  05_zoom_raw_vs_corrected        zoomed patches (brightest, most structured)
  06_bidi_scan_phase              even/odd scan-line offset: estimate, applied, residual
  07_early_vs_late                first vs last time bin, raw and corrected
  07b_first_vs_second_half        first vs second half of the movie, raw and corrected (not in MATLAB)
  08_kymographs                   line profiles over time, raw and corrected
plus mc_diagnostics_summary.txt and mc_diagnostics.mat (D, M, Seg, el, binCorr).

Movies are (frames, rows, cols) here; in the .mat the images are rows x cols (x n), as MATLAB's.
Differences from MATLAB: 'structure contrast' is added next to the sharpness; a frame that dominates a PC by
itself is left out of the PCA; only PC1's maps are kept in M.
"""
from __future__ import annotations

import os
import re

import numpy as np
from scipy import ndimage

from .diagnostics import _plt, phase_shift
from .io.mat import save_mat
from .utils import mround, prctile1

C_RAW = (0.85, 0.33, 0.10)
N_TOP = 300


# ------------------------------------------------------------------------------------------- numerics
def sharpness(img):
    """mean gradient magnitude of the mean-normalised image (compare images of the same pixels only)"""
    img = np.asarray(img, float)
    gy, gx = np.gradient(img / img.mean())
    return float(np.mean(np.hypot(gx, gy)))


def contrast(img):
    """brightness of dendrite-sized structure: 99th - 50th percentile of the image filtered to 1.5-15 px. Unlike
    sharpness it hardly counts pixel noise, which motion correction averages out (lower sharpness, better image)"""
    img = np.asarray(img, float)
    g = ndimage.gaussian_filter(img, 1.5) - ndimage.gaussian_filter(img, 15)
    e = 8 if min(img.shape) > 40 else 0
    g = g[e:g.shape[0] - e, e:g.shape[1] - e]
    return float(np.percentile(g, 99) - np.percentile(g, 50))


def _corr2(a, b):
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / d) if d > 0 else float("nan")


def _clip_pct(x):
    v = np.sort(x, axis=None)
    n = v.size
    lo, hi = (v[max(1, int(mround(q * n))) - 1] for q in (0.01, 0.99))
    return np.clip(x, lo, hi)


def _freqs(ly, lx):
    return np.fft.fftfreq(ly)[:, None], np.fft.fftfreq(lx)[None]


def _phasecorr_shift(ref, img, max_shift, sig):
    """phasecorr_shift: whitened phase correlation, Gaussian smoothed, peak within +-max_shift, sub-pixel"""
    ly, lx = ref.shape
    sl = 2 * sig
    edge = lambda n: 1 / (1 + np.exp(-(((n - 1) / 2 - np.abs(np.arange(n) - (n - 1) / 2)) - 2 * sl) / sl))
    tap = np.outer(edge(ly), edge(lx))
    ref, img = _clip_pct(ref), _clip_pct(img)
    Fr = np.fft.fft2((ref - ref.mean()) * tap)
    Fi = np.fft.fft2((img - img.mean()) * tap)
    Fr /= np.abs(Fr) + 1e-5
    Fi /= np.abs(Fi) + 1e-5
    ky, kx = _freqs(ly, lx)
    cc = np.fft.fftshift(np.real(np.fft.ifft2(Fr * np.conj(Fi) * np.exp(-2 * np.pi ** 2 * sig ** 2 * (ky ** 2 + kx ** 2)))))
    cy, cx = ly // 2, lx // 2
    m = max(1, min(int(max_shift), cy - 1, cx - 1))
    win = cc[cy - m:cy + m + 1, cx - m:cx + m + 1]
    iy, ix = np.unravel_index(int(np.argmax(win)), win.shape)

    def sub(v, i):
        if i < 1 or i > v.size - 2:
            return 0.0
        den = v[i - 1] - 2 * v[i] + v[i + 1]
        return float(np.clip(0.5 * (v[i - 1] - v[i + 1]) / den, -0.5, 0.5)) if den != 0 else 0.0
    return iy - m + sub(win[:, ix], iy), ix - m + sub(win[iy], ix)


def _nonrigid_shifts(ref, img, bs, max_nr, sig):
    ly, lx = ref.shape
    by, bx = min(bs[0], ly), min(bs[1], lx)
    ys = mround(np.linspace(0, ly - by, max(1, int(np.ceil(1.5 * ly / by))))).astype(int)
    xs = mround(np.linspace(0, lx - bx, max(1, int(np.ceil(1.5 * lx / bx))))).astype(int)
    return np.array([_phasecorr_shift(ref[y:y + by, x:x + bx], img[y:y + by, x:x + bx], max_nr, sig)
                     for y in ys for x in xs])


def pc_metric(X, n_pc=10, n_top=N_TOP, block=(128, 128), sig=1.15, max_frac=0.1, max_nr=5):
    """suite2p registration metric on frames X (n, h, w): PCA; for each PC the mean of the n_top frames with the
    largest / smallest projection, and the offset between the two. regDX: [rigid, mean NR, max NR,
    mean(rigid + NR)] per PC (px). A frame that makes up more than a quarter of a PC by itself (e.g. the first one,
    while the shutter opens) is left out; 'keep' = the frames used."""
    nf, ly, lx = X.shape
    n_pc = min(n_pc, nf - 1)
    n_top = min(n_top, nf // 2)
    Xp = X.reshape(nf, -1)
    G = np.zeros((nf, nf))
    step = max(1, int(1e8 // (8 * nf)))
    for a in range(0, Xp.shape[1], step):
        B = Xp[:, a:a + step].astype(np.float64)
        B -= B.mean(0)
        G += B @ B.T
    G = (G + G.T) / 2
    keep = np.arange(nf)
    rounds = max(1, nf // 50)
    for i in range(rounds + 1):                                # the last round only redoes the PCA
        g = G[np.ix_(keep, keep)]
        g = g - g.mean(0) - g.mean(1)[:, None] + g.mean()      # PCA of the kept frames only
        L, U = np.linalg.eigh(g)
        o = np.argsort(L)[::-1][:n_pc]
        lone = np.unique(np.argmax(U[:, o] ** 2, 0)[np.max(U[:, o] ** 2, 0) > 0.25])
        if i == rounds or not lone.size or keep.size - lone.size < max(2 * n_pc, 20):
            break
        keep = np.delete(keep, lone)
    X = X if keep.size == nf else X[keep]
    n_top = min(n_top, keep.size // 2)
    tPC = U[:, o] * np.sqrt(np.maximum(L[o], 0))
    regDX = np.zeros((n_pc, 4))
    top1 = bot1 = None
    ky, kx = _freqs(ly, lx)
    for k in range(n_pc):
        order = np.argsort(tPC[:, k], kind="stable")
        bot = X[np.sort(order[:n_top])].mean(0, dtype=np.float64)
        top = X[np.sort(order[-n_top:])].mean(0, dtype=np.float64)
        if k == 0:
            top1, bot1 = top, bot
        dy, dx = _phasecorr_shift(top, bot, mround(max_frac * min(ly, lx)), sig)
        img = np.real(np.fft.ifft2(np.fft.fft2(bot) * np.exp(-2j * np.pi * (ky * dy + kx * dx))))
        nr = _nonrigid_shifts(top, img, block, max_nr, sig)
        ln = np.hypot(nr[:, 0], nr[:, 1])
        regDX[k] = [np.hypot(dy, dx), ln.mean(), ln.max(), np.hypot(nr[:, 0] + dy, nr[:, 1] + dx).mean()]
    return dict(regDX=regDX, tPC=tPC, topMean=top1, botMean=bot1, nTop=n_top, keep=keep)


def pick_kymo_lines(mimg, h=2, sig=10):
    """row and column (0-based) whose band crosses the most structure of the high-pass filtered mean image"""
    blur = lambda x: ndimage.gaussian_filter(x, sig, mode="constant", truncate=3)
    hp = mimg - blur(mimg) / blur(np.ones(mimg.shape))
    ly, lx = mimg.shape
    m = min(h + int(np.ceil(sig)), ly // 4, lx // 4)
    band = np.ones(2 * h + 1) / (2 * h + 1)
    rs = np.convolve(hp[:, m:lx - m].var(1, ddof=1), band, "same")
    cs = np.convolve(hp[m:ly - m].var(0, ddof=1), band, "same")
    rs[:m] = rs[ly - m:] = -np.inf
    cs[:m] = cs[lx - m:] = -np.inf
    return int(np.clip(np.argmax(rs), h, ly - 1 - h)), int(np.clip(np.argmax(cs), h, lx - 1 - h))


def _kymo(X, row, col, h, nbin):
    n = X.shape[0]
    nb = n // nbin
    if nb < 1:
        nbin, nb = n, 1
    H = X[:, row - h:row + h + 1].mean(1, dtype=np.float64).T
    V = X[:, :, col - h:col + h + 1].mean(2, dtype=np.float64).T
    f = lambda P: P[:, :nb * nbin].reshape(P.shape[0], nb, nbin).mean(2)
    return f(H), f(V), (np.arange(nb) + 0.5) * nbin - 0.5        # centres: 0-based sample positions


def _movmean(x, k):
    """MATLAB movmean(x, k), window shrinking at the ends"""
    x = np.asarray(x, float)
    b, a = (k // 2, k // 2 - 1) if k % 2 == 0 else ((k - 1) // 2, (k - 1) // 2)
    c = np.r_[0, np.cumsum(x)]
    i = np.arange(x.size)
    lo, hi = np.maximum(i - b, 0), np.minimum(i + a + 1, x.size)
    return (c[hi] - c[lo]) / (hi - lo)


def _early_late(a, z):
    """change from image a to image z: how far it looks like a gain change or like a shift"""
    a, z = np.asarray(a, float), np.asarray(z, float)
    gy, gx = np.gradient(0.5 * (a + z))
    h, w = a.shape
    c = np.s_[int(mround(h * 0.1)) - 1:int(mround(h * 0.9)), int(mround(w * 0.1)) - 1:int(mround(w * 0.9))]
    d = z - a
    dy, dx, _ = phase_shift(a, z)
    return dict(first=a, last=z, diff=d, dy=dy, dx=dx, corrGain=_corr2(d[c], 0.5 * (a[c] + z[c])),
                corrShift=max(abs(_corr2(d[c], gx[c])), abs(_corr2(d[c], gy[c]))))


# ------------------------------------------------------------------------------------------- collector
class Collector:
    """what session() needs, gathered batch by batch while the movie is being corrected"""

    def __init__(self, N, h, w, ref, n_sample=1000, n_bins=6):
        """ref: registration template on the output pixels (h, w)"""
        self.N, self.n_bins = N, n_bins
        self.sample = np.unique(mround(np.linspace(1, N, min(n_sample, N)))).astype(np.int64) - 1
        ns = self.sample.size
        self.X = dict(raw=np.zeros((ns, h, w), np.uint16), cor=np.zeros((ns, h, w), np.uint16))
        self.meanF = dict(raw=np.zeros(N), cor=np.zeros(N))
        self.corr = dict(raw=np.zeros(N), cor=np.zeros(N))
        self.sum = dict(raw=np.zeros((n_bins, h, w)), cor=np.zeros((n_bins, h, w)))
        self.bin_of = np.minimum((np.arange(1, N + 1) * n_bins + N - 1) // N, n_bins) - 1      # ceil(gi/N*nBins)
        r = np.asarray(ref, np.float32) - np.float32(np.mean(ref))
        self.ref = (r / np.linalg.norm(r)).ravel()

    def add(self, a, raw, cor):
        """uint16 frames a .. a + n - 1 on the output pixels, before and after motion correction"""
        n = raw.shape[0]
        g = np.arange(a, a + n)
        sel = np.flatnonzero(np.isin(self.sample, g))
        for k, Y in (("raw", raw), ("cor", cor)):
            F = Y.reshape(n, -1).astype(np.float32)
            m = F.mean(1, dtype=np.float64)
            self.meanF[k][g] = m
            F -= m[:, None].astype(np.float32)
            self.corr[k][g] = (F @ self.ref) / np.maximum(np.linalg.norm(F, axis=1), 1e-12)
            for b in np.unique(self.bin_of[g]):
                self.sum[k][b] += Y[self.bin_of[g] == b].sum(0, dtype=np.float64)
            self.X[k][sel] = Y[self.sample[sel] - a]

    def data(self, shifts, seg_names, raw_note="raw = scan-phase corrected, no motion correction"):
        cnt = np.maximum(np.bincount(self.bin_of, minlength=self.n_bins), 1)[:, None, None]
        idx = np.arange(1, self.N + 1)
        return dict(rawSample=self.X["raw"], corSample=self.X["cor"], sampleIdx=self.sample + 1,
                    meanF=self.meanF, frameCorr=self.corr, streamIdx=idx, corrRef="template",
                    binImg={k: (v / cnt).astype(np.float32) for k, v in self.sum.items()},
                    shifts=shifts, segNames=seg_names, rawNote=raw_note)


# ------------------------------------------------------------------------------------------- shifts record
def _vec(v):
    return np.zeros(0) if v is None else np.ravel(np.asarray(v, float))


def _bidi_dict(b):
    if b is None or (isinstance(b, np.ndarray) and not b.dtype.names):
        return None
    if isinstance(b, np.ndarray):
        r = b.ravel()[0]
        b = {k: r[k] for k in b.dtype.names}
    s = lambda k, d=np.nan: float(_vec(b.get(k))[0]) if _vec(b.get(k)).size else d
    mode = b.get("mode", "")
    out = {k: s(k) for k in ("lag", "lagMedian", "lagMAD", "lagAfter", "peakCorr", "reliable", "nFrames")}
    out.update({k: _vec(b.get(k)) for k in ("lags", "cc", "ccAfter", "lagBands", "lagBandsAfter", "applied")})
    out.update(mode=mode if isinstance(mode, str) else str(np.ravel(mode)[0]),
               bandCols=np.asarray(b["bandCols"], float).reshape(-1, 2))
    return out


# ------------------------------------------------------------------------------------------- figures
def _show(a, fig, img, lim=None, cmap="gray", label=None, title="", fs=9):
    img = np.asarray(img, float)
    if lim is None:
        m = max(float(np.nanmax(np.abs(img))), 1e-12)
        lim = (-m, m)
    im = a.imshow(img, cmap=cmap, vmin=lim[0], vmax=lim[1], interpolation="nearest")
    a.axis("off")
    a.set_title(title, fontsize=fs)
    if label:
        fig.colorbar(im, ax=a, label=label, shrink=0.8)


def _lim(*imgs):
    l = prctile1(np.concatenate([np.ravel(i) for i in imgs]), [1, 99.7])
    return (l[0] - 1, l[1] + 1) if l[0] == l[1] else tuple(l)


def _img_size(h, w, ncol, width, extra, rows=1, lo=1.6):
    """figure height for rows of ncol images h x w in a figure of this width"""
    return rows * max(lo, width / ncol * h / w + extra)


def session(d, out_dir, name="session", n_pc=10, seg_n_pc=5, zoom=120, smooth=50, log=print):
    """Draw the figures and write the summary and the .mat. d = Collector.data(...): rawSample / corSample
    (ns, h, w), sampleIdx (1-based), meanF / frameCorr {raw, cor} at frames streamIdx, binImg {raw, cor}
    (nBins, h, w), shifts (the _shifts.mat dict), segNames, corrRef, rawNote."""
    plt = _plt()
    os.makedirs(out_dir, exist_ok=True)
    log(f"  diagnostic figures: {name} ({len(d['sampleIdx'])} sampled frames)")
    S = d["shifts"]
    dy, dx, cmax = _vec(S["dy"]), _vec(S["dx"]), _vec(S.get("cmax"))
    bad = _vec(S.get("bad")).astype(bool)
    N = dy.size
    t = np.arange(1, N + 1)
    fi = np.asarray(S["frameIndex"], float)
    breaks = np.flatnonzero(np.diff(fi[:, 0]) != 0) + 2                   # first frame (1-based) of later segments
    out_rect = _vec(S["crop"]["out"]) if isinstance(S["crop"], dict) else _vec(S["crop"]["out"].ravel()[0])
    sIdx = np.asarray(d["sampleIdx"], np.int64)
    strm = np.asarray(d["streamIdx"])
    Xr, Xc = d["rawSample"], d["corSample"]
    mean_raw, mean_cor = Xr.mean(0, dtype=np.float64), Xc.mean(0, dtype=np.float64)
    h, w = mean_cor.shape
    nBins = d["binImg"]["cor"].shape[0]
    ref_name, raw_note = d["corrRef"], d["rawNote"]

    # ---- PC metric: corrected movie, and each raw segment
    M = pc_metric(Xc, n_pc)
    pIdx = sIdx[M["keep"]]
    if pIdx.size < sIdx.size:
        log(f"    {sIdx.size - pIdx.size} odd frame(s) left out of the PCA: {np.setdiff1d(sIdx, pIdx)[:10].tolist()}")
    names = list(d["segNames"])
    Seg = []
    first = int(fi[0, 1]) if N else 1
    for i, nm in enumerate(names, 1):
        sel = np.flatnonzero(fi[sIdx - 1, 0] == i)
        T = int((fi[:, 0] == i).sum())
        if sel.size < 4:
            Seg.append(dict(name=nm, T=T, frameIdx=np.zeros(0), pc1=np.zeros(0), topMean=np.zeros((h, w)),
                            botMean=np.zeros((h, w)), regDX=np.full((1, 4), np.nan)))
            continue
        P = pc_metric(Xr[sel], seg_n_pc)
        Seg.append(dict(name=nm, T=T, frameIdx=fi[sIdx[sel][P["keep"]] - 1, 1] - first + 1, pc1=P["tPC"][:, 0],
                        topMean=P["topMean"], botMean=P["botMean"], regDX=P["regDX"]))

    # ---- kymographs, on the sampled frames
    hb, kbin = 2, 5
    kr, kc = pick_kymo_lines(mean_cor, hb)
    K = dict(row=kr + 1, col=kc + 1, width=2 * hb + 1, bin=kbin, binFrames=int(mround(kbin * N / sIdx.size)))
    K["H"], K["V"], tk = _kymo(Xc, kr, kc, hb, kbin)
    K["Hraw"], K["Vraw"], _ = _kymo(Xr, kr, kc, hb, kbin)
    K["t"] = K["tRaw"] = np.interp(tk, np.arange(sIdx.size), sIdx)

    # ---- derived numbers
    b1 = max(1, int(mround(strm.size / nBins)))
    F0 = {k: float(np.mean(d["meanF"][k][:b1])) for k in ("raw", "cor")}
    fend = {k: float(np.mean(d["meanF"][k][-b1:])) for k in ("raw", "cor")}
    shp = dict(raw=sharpness(mean_raw), cor=sharpness(mean_cor))
    # over the whole movie (time bins), not only the samples
    ctr_ = {k: contrast(np.asarray(d["binImg"][k], float).mean(0)) for k in ("raw", "cor")}
    fc = {}
    for k in ("raw", "cor"):
        v = d["frameCorr"][k]
        v = v[~np.isnan(v)]
        fc[k] = (float(np.median(v)), float(prctile1(v, 1)))
    nr = None
    nrS = S.get("nonrigid")
    if nrS is not None and not (isinstance(nrS, np.ndarray) and not nrS.dtype.names):
        g = (lambda k: np.asarray(nrS[k], float)) if isinstance(nrS, dict) else (lambda k: np.asarray(nrS[k].ravel()[0], float))
        ln = np.hypot(g("dy"), g("dx"))
        nr = (ln.mean(1), ln.max(1))
    el, hv = {}, {}
    for k in ("cor", "raw"):
        B = np.asarray(d["binImg"][k], float)
        el[k] = _early_late(B[0], B[-1])
        el[k]["sharpPerBin"] = np.array([sharpness(b) for b in B])
        hv[k] = _early_late(B[:nBins // 2].mean(0), B[(nBins + 1) // 2:].mean(0))
    Bc = d["binImg"]["cor"]
    binCorr = np.array([[_corr2(Bc[a], Bc[b]) for b in range(nBins)] for a in range(nBins)])
    frac_bad = 100 * bad.mean() if bad.size else 0.0
    sd = lambda x: float(np.std(x, ddof=1)) if np.size(x) > 1 else 0.0

    def seg_lines(a):
        for b in breaks:
            a.axvline(b - 0.5, ls="--", color="0.5", lw=1)

    def save(fig, fn):
        fig.savefig(os.path.join(out_dir, fn), dpi=130)
        plt.close(fig)

    def new(width, height, *a, **kw):
        return plt.subplots(*a, figsize=(width, height), squeeze=False, layout="constrained", **kw)

    # ---- 01 time courses
    fig, ax = new(12, 14, 6, 1, sharex=True)
    ax = ax[:, 0]
    for k, c0, c1, lb in (("raw", (1, .8, .65), C_RAW, "raw (smoothed)"), ("cor", "0.7", "k", "corrected (smoothed)")):
        ax[0].plot(strm, d["meanF"][k] / F0[k], color=c0, lw=0.5, zorder=1)
        ax[0].plot(strm, _movmean(d["meanF"][k] / F0[k], smooth), color=c1, lw=1.3, label=lb, zorder=2)
    ax[0].set(ylabel="mean F / first time bin", title="Mean fluorescence per frame (dashed lines = segment boundaries)")
    ax[1].plot(t, dy, "b", lw=0.6, label="dy (rows)")
    ax[1].plot(t, dx, "r", lw=0.6, label="dx (columns)")
    ax[1].set(ylabel="rigid shift (px)",
              title=f"Rigid shift applied by motion correction  (SD: dy {sd(dy):.2f}, dx {sd(dx):.2f} px)")
    if nr:
        ax[2].plot(t, nr[0], "k", lw=0.6, label="mean over blocks", zorder=2)
        ax[2].plot(t, nr[1], color="0.75", lw=0.6, label="max over blocks", zorder=1)
    else:
        ax[2].text(0.5, 0.5, "non-rigid correction off", transform=ax[2].transAxes, ha="center")
    ax[2].set(ylabel="residual block shift (px)",
              title="Non-rigid residual shift after the rigid step (per frame, over blocks)")
    if cmax.size:
        ax[3].plot(t, cmax, "k", lw=0.6)
        if bad.any():
            ax[3].plot(t[bad], cmax[bad], "r.", ms=3)
    ax[3].set(ylabel="correlation peak",
              title=f"Correlation peak of the rigid fit (red = outlier frames, {frac_bad:.2f} %)")
    ax[4].plot(strm, d["frameCorr"]["raw"], color=C_RAW, lw=0.5, label=f"raw (median {fc['raw'][0]:.3f})")
    ax[4].plot(strm, d["frameCorr"]["cor"], color="k", lw=0.5, label=f"corrected (median {fc['cor'][0]:.3f})")
    ax[4].set(ylabel=f"corr. with {ref_name}",
              title=f"Frame-to-{ref_name} correlation (dips = residual motion, z-change or blur)")
    ax[5].plot(pIdx, M["tPC"][:, 0], "k", lw=0.7)
    ax[5].set(ylabel="PC1 projection (a.u.)", xlabel="frame of the concatenated movie",
              title="PC1 time course of the corrected movie (slow ramp / steps = drift or state change)", xlim=(1, N))
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        seg_lines(a)
        if a.get_legend_handles_labels()[0]:
            a.legend(loc="upper right", frameon=False, ncols=2)
    fig.suptitle(f"{name} - motion-correction time courses", fontweight="bold")
    save(fig, "01_timecourses.png")

    # ---- 02 PC1 of the corrected movie
    fig = plt.figure(figsize=(16, _img_size(h, w, 3, 16, 1.0) + 4), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[_img_size(h, w, 3, 16, 1.0), 3.6])
    top, bot, nT = M["topMean"], M["botMean"], M["nTop"]
    lim = _lim(top, bot)
    _show(fig.add_subplot(gs[0, 0]), fig, top, lim, label="mean F (a.u.)",
          title=f"PC1 top frames: mean of the {nT} frames\nwith the highest PC1 projection")
    _show(fig.add_subplot(gs[0, 1]), fig, bot, lim, label="mean F (a.u.)",
          title=f"PC1 bottom frames: mean of the {nT} frames\nwith the lowest PC1 projection")
    _show(fig.add_subplot(gs[0, 2]), fig, top - bot, None, "bwr", "ΔF (a.u.)",
          "top - bottom\nedge dipoles = motion; blobs = activity / z")
    a = fig.add_subplot(gs[1, 0])
    pcs = np.arange(1, len(M["regDX"]) + 1)
    for j, lb in enumerate(("rigid", "mean NR", "max NR", "mean(rigid+NR)")):
        a.plot(pcs, M["regDX"][:, j], ".-", ms=9, label=lb)
    a.axhline(0.5, color="k", ls="--", lw=1, label="0.5 px criterion")
    a.legend(frameon=False, fontsize=8)
    a.set(xlabel="PC #", ylabel="offset between top and bottom means (px)")
    a.set_title(f"Registration offsets (suite2p metric)\nmax over PCs of mean(rigid+NR) = {M['regDX'][:, 3].max():.2f} px",
                fontsize=9)
    a = fig.add_subplot(gs[1, 1:])
    a.plot(pIdx, M["tPC"][:, 0], "k", lw=0.8)
    seg_lines(a)
    a.set(xlabel="frame of the concatenated movie", ylabel="PC1 projection (a.u.)", xlim=(1, N))
    a.set_title("PC1 time course (sampled frames)", fontsize=9)
    fig.suptitle(f"{name} - PC1 of the motion-corrected movie", fontweight="bold")
    save(fig, "02_PC1_corrected.png")

    # ---- 03 PC1 of every raw segment
    ns = len(Seg)
    fig, ax = new(18, _img_size(h, w, 4, 18, 1.0, ns, 2.4) + 0.4, ns, 4)
    for r, s in zip(ax, Seg):
        lim = _lim(s["topMean"], s["botMean"])
        _show(r[0], fig, s["topMean"], lim, title=f"{s['name']}\nPC1 top frames mean (raw)")
        _show(r[1], fig, s["botMean"], lim, title=f"{s['T']} frames\nPC1 bottom frames mean (raw)")
        _show(r[2], fig, s["topMean"] - s["botMean"], None, "bwr", "ΔF (a.u.)",
              f"top - bottom, rigid offset {s['regDX'][0, 0]:.2f} px\nraw: no motion correction")
        r[3].plot(s["frameIdx"], s["pc1"], "k", lw=0.7)
        r[3].set(xlabel="frame within the segment", ylabel="PC1 projection (a.u.)", xlim=(1, max(s["T"], 2)))
        r[3].set_title("PC1 time course (raw)", fontsize=9)
    fig.suptitle(f"{name} - PC1 of each raw segment (from the .sbx)", fontweight="bold")
    save(fig, "03_PC1_raw_segments.png")

    # ---- 04 mean image
    fig, ax = new(18, _img_size(h, w, 3, 18, 1.2) + 0.4, 1, 3)
    lim = _lim(mean_raw, mean_cor)
    _show(ax[0, 0], fig, mean_raw, lim, label="mean F (a.u.)",
          title=f"RAW mean image ({raw_note})\nsharpness {shp['raw']:.4f} (normalised gradient, counts noise too)\n"
                f"structure contrast {ctr_['raw']:.0f}")
    _show(ax[0, 1], fig, mean_cor, lim, label="mean F (a.u.)",
          title=f"CORRECTED mean image\nsharpness {shp['cor']:.4f} (x{shp['cor'] / shp['raw']:.2f} of raw)\n"
                f"structure contrast {ctr_['cor']:.0f} (x{ctr_['cor'] / ctr_['raw']:.2f} of raw)")
    _show(ax[0, 2], fig, mean_cor - mean_raw, None, "bwr", "ΔF (a.u.)",
          "corrected - raw\nwhere motion correction moved signal")
    fig.suptitle(f"{name} - mean image before and after motion correction (same pixels)", fontweight="bold")
    save(fig, "04_mean_image_raw_vs_corrected.png")

    # ---- 05 zoomed patches
    G = lambda x: ndimage.gaussian_filter(x, 15, mode="nearest", truncate=2)
    sm = G(mean_cor)
    gy, gx = np.gradient(mean_cor / mean_cor.mean())
    en = G(np.hypot(gx, gy)) * (sm > np.median(sm))
    zs = min(zoom, h, w)
    fig, ax = new(12, 12, 2, 2)
    for r, src, pn in zip(ax, (sm, en), ("brightest region", "most structured region (strongest edges)")):
        y, x = np.unravel_index(int(np.argmax(src)), src.shape)
        r0 = int(np.clip(mround(y + 1 - zs / 2), 1, h - zs + 1)) - 1
        c0 = int(np.clip(mround(x + 1 - zs / 2), 1, w - zs + 1)) - 1
        A, B = (m[r0:r0 + zs, c0:c0 + zs] for m in (mean_raw, mean_cor))
        lim = _lim(A, B)
        R, C = int(out_rect[0]) + r0, int(out_rect[1]) + c0
        _show(r[0], fig, A, lim, title=f"RAW, {pn}\nraw-frame rows {R}-{R + zs - 1}, cols {C}-{C + zs - 1}; "
                                       f"sharpness {sharpness(A):.4f}")
        _show(r[1], fig, B, lim, title=f"CORRECTED, {pn}\nsame pixels; sharpness {sharpness(B):.4f} "
                                       f"(x{sharpness(B) / sharpness(A):.2f})")
    fig.suptitle(f"{name} - zoomed mean image\n(zig-zag edges = scan-line offset; smear = residual motion; {raw_note})",
                 fontweight="bold")
    save(fig, "05_zoom_raw_vs_corrected.png")

    # ---- 06 scan phase
    B = _bidi_dict(S.get("bidi"))
    if B:
        fig, ax = new(18, 5.2, 1, 3)
        a = ax[0, 0]
        a.plot(B["lags"], B["cc"], "o-", color=C_RAW, label=f"before correction (peak at {B['lag']:+.2f} px)")
        if B["ccAfter"].size:
            a.plot(B["lags"], B["ccAfter"], "s-", color="k", label=f"after correction (peak at {B['lagAfter']:+.2f} px)")
        a.axvline(0, color="k", ls=":", lw=1)
        a.legend(frameon=False, loc="lower center")
        a.set(xlabel="lag of odd rows relative to even rows (px)", ylabel="row-pair correlation",
              title="Even/odd scan-line correlation vs lag")
        a = ax[0, 1]
        ctr = B["bandCols"].mean(1)
        bw = 0.35 * (np.min(np.diff(ctr)) if ctr.size > 1 else 100)
        a.bar(ctr - bw / 2, B["lagBands"], bw, color=C_RAW, label="before")
        if np.isfinite(B["lagBandsAfter"]).any():
            a.bar(ctr + bw / 2, B["lagBandsAfter"], bw, color="0.2", label="after correction")
        a.axhline(0, color="k", lw=0.8)
        a.legend(frameon=False)
        a.set(xlabel="column of the raw frame (band centre, px)", ylabel="even/odd offset (px)",
              title="Offset per column band (differences = a single shift under-corrects)")
        ax[0, 2].axis("off")
        ap = B["applied"]
        ax[0, 2].text(0, 1, "\n".join([
            f"mode: {B['mode']}", f"estimate (before): {B['lag']:+.2f} px",
            f"   [per-frame median {B['lagMedian']:+.2f}, MAD {B['lagMAD']:.2f}, n = {B['nFrames']:.0f} frames]",
            f"applied: odd rows {ap[0]:+.2f} px, even rows {ap[1]:+.2f} px",
            f"residual (after): {B['lagAfter']:+.2f} px",
            f"peak correlation {B['peakCorr']:.2f}, reliable = {int(B['reliable'])}", "",
            "lag > 0: features of odd raw rows lie right of the",
            "same features in even rows; applied shift = [-lag/2, +lag/2]."]), va="top", fontsize=11)
        fig.suptitle(f"{name} - bidirectional scan-phase offset", fontweight="bold")
        save(fig, "06_bidi_scan_phase.png")

    # ---- 07 early vs late, 07b first vs second half
    fmt = lambda E: (f"shift dy {E['dy']:+.2f} dx {E['dx']:+.2f} px\ncorr(diff, mean) {E['corrGain']:+.2f}; "
                     f"corr(diff, gradient) {E['corrShift']:.2f}")
    nb = int(mround(N / nBins))
    fig, ax = new(21, _img_size(h, w, 4, 21, 1.1, 2, 3.0) + 0.5, 2, 4)
    lim = _lim(*(el[k][q] for k in ("raw", "cor") for q in ("first", "last")))
    for r, k, u in zip(ax, ("raw", "cor"), ("RAW", "CORRECTED")):
        E = el[k]
        _show(r[0], fig, E["first"], lim, title=f"{u}: first time bin\nframes 1-{nb}")
        _show(r[1], fig, E["last"], lim, title=f"{u}: last time bin\nframes {N - nb + 1}-{N}")
        _show(r[2], fig, E["diff"], None, "bwr", "ΔF (a.u.)", f"{u}: last - first\n{fmt(E)}")
    bins = np.arange(1, nBins + 1)
    ax[0, 3].plot(bins, el["raw"]["sharpPerBin"], "o-", color=C_RAW, label="raw")
    ax[0, 3].plot(bins, el["cor"]["sharpPerBin"], "o-", color="k", label="corrected")
    ax[0, 3].legend(frameon=False)
    ax[0, 3].set(xlabel="time bin", ylabel="sharpness (norm. gradient)")
    ax[0, 3].set_title("Mean-image sharpness per time bin", fontsize=9)
    im = ax[1, 3].imshow(binCorr, vmin=min(np.nanmin(binCorr), 1 - 1e-6), vmax=1, extent=(.5, nBins + .5, nBins + .5, .5))
    fig.colorbar(im, ax=ax[1, 3])
    ax[1, 3].set(xlabel="time bin", ylabel="time bin")
    ax[1, 3].set_title("Corrected: bin-to-bin image correlation", fontsize=9)
    fig.suptitle(f"{name} - first vs last time bin (corr(diff, mean) high = gain; corr(diff, gradient) high = shift)",
                 fontweight="bold")
    save(fig, "07_early_vs_late.png")

    fig, ax = new(21, _img_size(h, w, 4, 21, 1.1, 2, 2.2) + 0.5, 2, 4)
    lim = _lim(*(hv[k][q] for k in ("raw", "cor") for q in ("first", "last")))
    r01 = lambda x: np.clip((x - lim[0]) / (lim[1] - lim[0]), 0, 1)
    for r, k, u in zip(ax, ("raw", "cor"), ("RAW", "CORRECTED")):
        E = hv[k]
        _show(r[0], fig, E["first"], lim, title=f"{u}: first half\nsharpness {sharpness(E['first']):.4f}")
        _show(r[1], fig, E["last"], lim, title=f"{u}: second half\nsharpness {sharpness(E['last']):.4f}")
        _show(r[2], fig, E["diff"], None, "bwr", "ΔF (a.u.)", f"{u}: second - first\n{fmt(E)}")
        a1, a2 = r01(E["first"]), r01(E["last"])
        r[3].imshow(np.stack([a1, a2, a1], -1), interpolation="nearest")
        r[3].axis("off")
        r[3].set_title(f"{u}: first (magenta) + second half (green)\nwhite = same place; image correlation "
                       f"{_corr2(E['first'], E['last']):.3f}", fontsize=9)
    fig.suptitle(f"{name} - first vs second half of the movie", fontweight="bold")
    save(fig, "07b_first_vs_second_half.png")

    # ---- 08 kymographs
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(17, 11), layout="constrained")
    gs = fig.add_gridspec(4, 4)
    a = fig.add_subplot(gs[:, 0])
    _show(a, fig, mean_cor, _lim(mean_cor), title="mean image\ncyan = horizontal line, magenta = vertical line")
    a.add_patch(Rectangle((-.5, kr - hb - .5), w, 2 * hb + 1, fc="c", ec="c", alpha=0.35))
    a.add_patch(Rectangle((kc - hb - .5, -.5), 2 * hb + 1, h, fc="m", ec="m", alpha=0.35))
    for i, (P, ttl, yl) in enumerate(((K["Hraw"], "RAW, horizontal line (cyan)", "x (px)"),
                                      (K["H"], "CORRECTED, horizontal line (cyan)", "x (px)"),
                                      (K["Vraw"], "RAW, vertical line (magenta)", "y (px)"),
                                      (K["V"], "CORRECTED, vertical line (magenta)", "y (px)"))):
        a = fig.add_subplot(gs[i, 1:])
        l = prctile1(P, [1, 99])
        a.imshow(P, cmap="gray", aspect="auto", vmin=l[0], vmax=l[1], interpolation="nearest",
                 extent=(K["t"][0], K["t"][-1], P.shape[0] + .5, .5))
        a.set_ylabel(yl)
        a.set_title(f"{ttl}  ({K['width']} px band, {K['bin']} sampled frames per bin = {K['binFrames']} movie frames)",
                    fontsize=9)
        seg_lines(a)
        if i == 3:
            a.set_xlabel("frame of the concatenated movie")
    fig.suptitle(f"{name} - kymographs (straight stripes = stable; bending = motion; fading = z)", fontweight="bold")
    save(fig, "08_kymographs.png")

    # ---- summary
    L = [f"Motion-correction diagnostics: {name}",
         f"  {N} frames, {len(names)} segment(s); output pixels {h} x {w} (raw-frame rect "
         f"{out_rect.astype(int).tolist()})", "", "Rigid shifts per segment (mean +- SD, px):"]
    for i, s in enumerate(Seg, 1):
        g = fi[:, 0] == i
        L.append(f"  {s['name']:<28} {s['T']:6d} frames  dy {dy[g].mean():+6.2f} +- {sd(dy[g]):.2f}   "
                 f"dx {dx[g].mean():+6.2f} +- {sd(dx[g]):.2f}   raw PC1 rigid offset {s['regDX'][0, 0]:.2f} px")
    E, Hf = el["cor"], hv["cor"]
    L += ["", f"Rigid shift SD: dy {sd(dy):.2f} px, dx {sd(dx):.2f} px; outlier frames {frac_bad:.2f} %",
          f"PC registration offset, max over PCs of mean(rigid+NR): {M['regDX'][:, 3].max():.3f} px (criterion 0.5)",
          f"Frame-to-{ref_name} correlation: raw median {fc['raw'][0]:.3f} (1st pct {fc['raw'][1]:.3f}); corrected "
          f"median {fc['cor'][0]:.3f} (1st pct {fc['cor'][1]:.3f})",
          f"Raw definition: {raw_note}",
          f"Mean F, last / first time bin: raw {fend['raw'] / F0['raw']:.3f}, corrected {fend['cor'] / F0['cor']:.3f}",
          f"Mean-image sharpness: raw {shp['raw']:.4f}, corrected {shp['cor']:.4f} (x{shp['cor'] / shp['raw']:.2f})",
          f"Structure contrast (1.5-15 px, whole movie): raw {ctr_['raw']:.1f}, corrected {ctr_['cor']:.1f} "
          f"(x{ctr_['cor'] / ctr_['raw']:.2f})",
          "First vs last bin (corrected): " + fmt(E).replace("\n", "; "),
          "First vs second half (corrected): " + fmt(Hf).replace("\n", "; ")
          + f"; image correlation {_corr2(Hf['first'], Hf['last']):.3f}"]
    if B:
        L.append(f"Scan phase (even/odd rows): estimate {B['lag']:+.2f} px, applied [{B['applied'][0]:+.2f} "
                 f"{B['applied'][1]:+.2f}], residual {B['lagAfter']:+.2f} px (mode {B['mode']})")
    else:
        L.append("Scan phase: no record in the _shifts.mat")
    with open(os.path.join(out_dir, "mc_diagnostics_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    log("\n".join("  " + x for x in L))

    col = lambda x: np.asarray(x, float).reshape(-1, 1)
    last = lambda x: np.moveaxis(np.asarray(x, np.float32), 0, -1)
    strip = lambda e: {k: v for k, v in e.items() if k not in ("first", "last", "diff")}
    D = dict(name=name, nFrames=N, segments=names, regDXmax=float(M["regDX"][:, 3].max()), dySD=sd(dy), dxSD=sd(dx),
             frameCorrRaw=np.array([fc["raw"]]), frameCorrCorrected=np.array([fc["cor"]]), sharpnessRaw=shp["raw"],
             sharpnessCorrected=shp["cor"], contrastRaw=ctr_["raw"], contrastCorrected=ctr_["cor"], earlyLate=strip(E), halves=strip(Hf))
    Mo = dict(regDX=M["regDX"], tPC=M["tPC"], topMean=top, botMean=bot, frameIdx=col(pIdx), meanImg=mean_cor,
              meanImgRaw=mean_raw, frameCorr=col(d["frameCorr"]["cor"]), frameCorrRaw=col(d["frameCorr"]["raw"]),
              streamIdx=col(strm), meanF=col(d["meanF"]["cor"]), meanFRaw=col(d["meanF"]["raw"]),
              binImg=last(d["binImg"]["cor"]), binImgRaw=last(d["binImg"]["raw"]), kymo=K, movSize=np.array([[h, w, N]], float))
    save_mat(os.path.join(out_dir, "mc_diagnostics.mat"), dict(
        D=D, M=Mo, Seg=[dict(s, frameIdx=col(s["frameIdx"]), pc1=col(s["pc1"])) for s in Seg],
        el={k: dict(v) for k, v in el.items()}, binCorr=binCorr))
    log(f"  diagnostics -> {out_dir}")
    return D


# ------------------------------------------------------------------------------------------- from files
def _frames(path):
    """read(idx) -> uint16 frames of a tif, strided / memory-mapped where the file allows it"""
    import tifffile
    tif = tifffile.TiffFile(path)
    p0 = tif.pages[0]
    try:
        mm = tifffile.memmap(path, mode="r")
        if mm.ndim == 3:
            tif.close()
            return mm.shape[0], lambda idx: np.asarray(mm[idx]), lambda: None
    except (ValueError, MemoryError):
        pass
    n = len(tif.pages)
    return n, lambda idx: np.stack([tif.pages[int(i)].asarray() for i in idx]).reshape(-1, *p0.shape), tif.close


def session_from_files(mc_tif, out_dir, sbx_files=None, name=None, n_sample=1000, n_bins=6, log=print, **kw):
    """Figures of a finished motion correction: reads the corrected tif and the raw .sbx (same pixels, with the
    scan-phase shift that was applied). sbx_files None = the files recorded in the _shifts.mat."""
    from .motion.s2p import Source
    from .reference import read_shifts
    S = read_shifts(mc_tif, ["dy", "dx", "cmax", "bad", "nonrigid", "frameIndex", "crop", "bidi", "files",
                             "outRows", "outCols", "refImg", "params"])
    if not S:
        raise FileNotFoundError(f"no _shifts.mat next to {mc_tif}")
    files = list(sbx_files or [str(f) for f in S["files"]])
    crop = S["crop"] if isinstance(S["crop"], dict) else {k: S["crop"][k].ravel()[0] for k in S["crop"].dtype.names}
    fi = np.asarray(S["frameIndex"], float)
    P = S.get("params") or {}
    ch = int(_vec(P["channel"])[0]) if isinstance(P, dict) and "channel" in P else 1
    b = _bidi_dict(S.get("bidi"))
    src = Source(files, ch, _vec(crop["raw"]).astype(int).tolist(), bool(fi[0, 1]),
                 tuple(b["applied"]) if b else (0, 0))
    n, read, close = _frames(mc_tif)
    try:
        N = fi.shape[0]
        if n != N or src.N != N:
            raise ValueError(f"frame numbers differ: tif {n}, _shifts.mat {N}, .sbx {src.N}")
        r, c = _vec(S["outRows"]).astype(int) - 1, _vec(S["outCols"]).astype(int) - 1
        rs, cs = slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1)
        ref = np.asarray(S["refImg"], float)
        if ref.shape != (src.H, src.W):
            raise ValueError("the template in the _shifts.mat does not cover the cropped frame")
        col = Collector(N, r.size, c.size, ref[rs, cs], n_sample, n_bins)
        for a in range(0, N, 250):
            g = np.arange(a, min(a + 250, N))
            raw = src.to_frames(src.read_raw(g), "cpu").numpy()[:, rs, cs].astype(np.uint16)
            col.add(a, raw, read(g))
    finally:
        src.close()
        close()
    seg = [re.sub(r"(?i).*[\\/]|\.sbx$", "", f) for f in files]
    return session(col.data(S, seg), out_dir, name or os.path.basename(os.path.dirname(os.path.abspath(mc_tif))),
                   log=log, **kw)
