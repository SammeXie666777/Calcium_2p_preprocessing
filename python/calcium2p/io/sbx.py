"""Scanbox .sbx recordings (port of the reading parts of sbx_method.m).

info(path)            frame geometry, channel layout, frame count (sbx_method.info)
SbxFile(path)         memory-mapped reader: read(frames0, channel, rows, cols) -> uint16 (n, h, w), values
                      inverted as sbxread does (65535 - disk value)
read(...)             sbx_method.read: frames of one channel, raw crop, optional scan-phase (bidi) shift
bidi_shift_rows       the Lanczos-3 column shift of sbx_method's shiftCols (numpy or torch)
projections(...)      mean / max over evenly spaced frames (sbx_method.projections)
bidi_offset(...)      even/odd scan-line offset (sbx_method.bidiOffset)
to_tif(...)           one uint16 BigTIFF per channel (sbx_method.toTif)

Conventions as in MATLAB: crop = [row1 col1 row2 col2], 1-based, inclusive, Inf = frame edge; frame numbers
on disk are 0-based. Arrays are (frames, rows, cols).
"""
from __future__ import annotations

import os

import numpy as np
import scipy.io as sio

from ..utils import mround


# ------------------------------------------------------------------------------------------- info
class SbxInfo(dict):
    __getattr__ = dict.__getitem__


def _base(fname):
    fname = str(fname)
    return fname[:-4] if fname.lower().endswith(".sbx") else fname


def _field(rec, name, default=None):
    if rec.dtype.names and name in rec.dtype.names:
        return rec[name]
    return default


def _zoom_and_position(inf):
    """(magnification, (x, y, z)) of the info struct's config; NaN where not saved"""
    nan = float("nan")

    def get(s, *names):
        for n in names:
            s = _field(s, n) if s is not None else None
            if s is None or not np.size(s):
                return None
            if getattr(s, "dtype", None) is not None and s.dtype.names:
                s = np.ravel(s)[0]
        return s

    def one(v):
        try:
            return float(np.ravel(v)[0]) if v is not None and np.size(v) else nan
        except (TypeError, ValueError):
            return nan

    return one(get(inf, "config", "magnification")), tuple(one(get(inf, "config", "knobby", "pos", a)) for a in "xyz")


def info(fname, warn=None):
    """sbx_method.info: path, rows, cols, nchan, chs (PMT channels in disk order), frameBytes, nFramesDisk,
    and (beyond the MATLAB fields) fps (Hz, resfreq / recordsPerBuffer), zoom (config.magnification, an index into
    the Scanbox list), pos (stage x, y, z in um, config.knobby.pos); NaN where not saved"""
    base = _base(fname)
    if not os.path.isfile(base + ".sbx"):
        raise FileNotFoundError(f"Cannot find {base}.sbx")
    if not os.path.isfile(base + ".mat"):
        raise FileNotFoundError(f"Cannot find Scanbox info file {base}.mat")
    S = sio.loadmat(base + ".mat", variable_names=["info"], squeeze_me=False, struct_as_record=True,
                    mat_dtype=True)
    inf = S["info"][0, 0]
    num = lambda v: np.asarray(v, float).ravel()
    sz = num(_field(inf, "sz")) if _field(inf, "sz") is not None else np.array([512.0, 796.0])
    scanmode = num(_field(inf, "scanmode"))[0] if _field(inf, "scanmode") is not None else 1.0
    rows = int(num(inf["recordsPerBuffer"])[0])
    if scanmode == 0:
        rows *= 2
    cols = int(sz[1])
    if int(sz[0]) != rows and warn:
        warn(f"{base}: info.sz(1)={int(sz[0])} but recordsPerBuffer gives {rows} rows; using {rows}.")
    chan = _field(inf, "chan")
    if chan is not None and np.size(chan):
        ch = chan[0, 0]
        nchan = int(num(ch["nchan"])[0])
        save = _field(ch, "save")
        chs = [int(i) + 1 for i in np.flatnonzero(num(save))] if save is not None else list(range(1, nchan + 1))
    else:
        c = int(num(inf["channels"])[0])
        if c == 1:
            nchan, chs = 2, [1, 2]
        elif c == 2:
            nchan, chs = 1, [1]
        elif c == 3:
            nchan, chs = 1, [2]
        else:
            raise ValueError(f"{base}: unknown info.channels = {c}")
    if len(chs) != nchan:
        raise ValueError(f"{base}: channel list {chs} does not match nchan = {nchan}")
    resfreq = num(_field(inf, "resfreq")) if _field(inf, "resfreq") is not None else np.zeros(0)
    fps = float(resfreq[0] / num(inf["recordsPerBuffer"])[0]) if resfreq.size else float("nan")
    zoom, pos = _zoom_and_position(inf)
    frame_bytes = rows * cols * nchan * 2
    n = os.path.getsize(base + ".sbx") // frame_bytes
    return SbxInfo(path=base + ".sbx", rows=rows, cols=cols, nchan=nchan, chs=chs, frameBytes=frame_bytes,
                   nFramesDisk=int(n), fps=fps, zoom=zoom, pos=pos)


def clip_crop(crop, inf):
    """[row1 col1 row2 col2] clipped to the frame (rc in sbx_motion_correct)"""
    c = [float(v) for v in crop]
    return [int(max(c[0], 1)), int(max(c[1], 1)), int(min(c[2], inf.rows)), int(min(c[3], inf.cols))]


# ------------------------------------------------------------------------------------------- reading
class SbxFile:
    """memory-mapped .sbx; read() returns inverted uint16 frames (n, h, w) of one channel"""

    def __init__(self, path, inf=None):
        self.info = inf or info(path)
        i = self.info
        self.mm = np.memmap(i.path, dtype=np.uint16, mode="r",
                            shape=(i.nFramesDisk, i.rows, i.cols, i.nchan))

    def read(self, frames0, channel, rows=None, cols=None):
        """frames0: 0-based frame numbers (any order); rows / cols: (first, last) 1-based inclusive"""
        i = self.info
        if channel not in i.chs:
            raise ValueError(f"{i.path}: channel {channel} not recorded (channels: {i.chs})")
        ci = i.chs.index(channel)
        r0, r1 = rows or (1, i.rows)
        c0, c1 = cols or (1, i.cols)
        f = np.asarray(frames0, np.int64).ravel()
        if f.size and (f.min() < 0 or f.max() >= i.nFramesDisk):
            raise IndexError(f"{i.path}: frame numbers must be integers in [0, {i.nFramesDisk - 1}].")
        out = np.empty((f.size, r1 - r0 + 1, c1 - c0 + 1), np.uint16)
        if not f.size:
            return out
        order = np.argsort(f, kind="stable")
        fs = f[order]
        brk = np.flatnonzero(np.diff(fs) != 1) + 1
        runs = np.split(np.arange(fs.size), brk)
        for run in runs:
            a, b = fs[run[0]], fs[run[-1]] + 1
            blk = np.asarray(self.mm[a:b, r0 - 1:r1, c0 - 1:c1, ci])
            out[order[run]] = 65535 - blk
        return out

    def close(self):
        mm = getattr(self, "mm", None)
        if mm is not None and getattr(mm, "_mmap", None) is not None:
            mm._mmap.close()
        self.mm = None


def lanczos3(d):
    d = np.asarray(d, float)
    w = np.zeros(d.shape)
    m = (np.abs(d) < 3) & (d != 0)
    dm = d[m]
    w[m] = 3 * np.sin(np.pi * dm) * np.sin(np.pi * dm / 3) / (np.pi ** 2 * dm ** 2)
    w[d == 0] = 1
    return w


def _taps(s):
    k = int(np.floor(s))
    f = s - k
    j = np.arange(-2, 4)
    w = lanczos3(j - f)
    return k, j, w / w.sum()


def shift_cols_np(Y, s):
    """shiftCols: content of every row moved by s columns (+ = right), Lanczos-3, edges replicated.
    Y float32 (..., cols)."""
    if s == 0:
        return Y
    n = Y.shape[-1]
    k, j, w = _taps(s)
    cols = np.arange(n)
    Z = np.zeros_like(Y)
    for t in range(j.size):
        if w[t] == 0:
            continue
        Z += np.float32(w[t]) * Y[..., np.clip(cols - k - j[t], 0, n - 1)]
    return Z


def bidi_shift_rows(Y, shifts, first_row):
    """apply [shiftOdd shiftEven] to the raw-frame odd / even rows of Y (float32, (n, h, w)); first_row =
    raw-frame row number (1-based) of Y[:, 0]"""
    Y = np.array(Y, np.float32, copy=True)
    odd0 = 0 if first_row % 2 == 1 else 1                      # index of the first odd raw row in Y
    Y[:, odd0::2] = shift_cols_np(Y[:, odd0::2], float(shifts[0]))
    Y[:, 1 - odd0::2] = shift_cols_np(Y[:, 1 - odd0::2], float(shifts[1]))
    return Y


def bidi_shift_rows_torch(Y, shifts, first_row):
    """torch version (same math, float32), Y a float32 tensor (n, h, w) on any device"""
    import torch
    odd0 = 0 if first_row % 2 == 1 else 1
    out = Y.clone()
    n = Y.shape[-1]
    for par, s in ((odd0, float(shifts[0])), (1 - odd0, float(shifts[1]))):
        if s == 0:
            continue
        k, j, w = _taps(s)
        cols = torch.arange(n, device=Y.device)
        src = Y[:, par::2]
        acc = torch.zeros_like(src)
        for t in range(j.size):
            if w[t] == 0:
                continue
            acc += float(np.float32(w[t])) * src[..., torch.clamp(cols - k - int(j[t]), 0, n - 1)]
        out[:, par::2] = acc
    return out


def to_uint16(z):
    """MATLAB uint16(x): round half away from zero, saturate"""
    return np.clip(np.floor(np.asarray(z, np.float64) + 0.5), 0, 65535).astype(np.uint16)


def read(sbx, frames0, channel=1, crop=(1, 80, np.inf, np.inf), bidi=(0, 0), inf=None, f=None):
    """sbx_method.read: uint16 (n, h, w) of one channel, crop applied, bidi shift (Lanczos) before the crop"""
    inf = inf or info(sbx)
    rc = clip_crop(crop, inf)
    own = f is None
    f = f or SbxFile(inf.path, inf)
    try:
        if any(b != 0 for b in bidi):
            c1 = max(rc[1] - 3, 1)
            c2 = min(rc[3] + 3, inf.cols)
            z = f.read(frames0, channel, (rc[0], rc[2]), (c1, c2)).astype(np.float32)
            z = bidi_shift_rows(z, bidi, rc[0])
            return to_uint16(z[:, :, rc[1] - c1:rc[3] - c1 + 1])
        return f.read(frames0, channel, (rc[0], rc[2]), (rc[1], rc[3]))
    finally:
        if own:
            f.close()


# ------------------------------------------------------------------------------------------- projections / bidi
def projections(sbx, channel=1, crop=(1, 80, np.inf, np.inf), nSample=1500, first=1):
    """sbx_method.projections: mean (single) and max (uint16) over evenly spaced frames"""
    inf = info(sbx)
    avail = np.arange(first, inf.nFramesDisk)
    idx = np.unique(mround(np.linspace(avail[0], avail[-1], min(nSample, avail.size)))).astype(np.int64)
    f = SbxFile(inf.path, inf)
    try:
        s = None
        mx = None
        for k in range(0, idx.size, 200):
            Y = read(inf.path, idx[k:k + 200], channel, crop, inf=inf, f=f)
            s = Y.sum(0, dtype=np.float64) if s is None else s + Y.sum(0, dtype=np.float64)
            m = Y.max(0)
            mx = m if mx is None else np.maximum(mx, m)
    finally:
        f.close()
    return dict(mean=(s / idx.size).astype(np.float32), max=mx, nSampled=int(idx.size),
                nFramesDisk=inf.nFramesDisk, name=os.path.splitext(os.path.basename(inf.path))[0])


def _lag_corr(a, b, lags):
    c = np.zeros(len(lags))
    for i, l in enumerate(lags):
        if l >= 0:
            x, y = a[:, l:], b[:, :a.shape[1] - l]
        else:
            x, y = a[:, :a.shape[1] + l], b[:, -l:]
        d = np.sqrt(np.sum(x * x) * np.sum(y * y))
        if d > 0:
            c[i] = np.sum(x * y) / d
    return c


def _peak_lag(cc, lags):
    im = int(np.argmax(cc))
    pk = float(cc[im])
    lag = float(lags[im])
    at_edge = im == 0 or im == len(lags) - 1
    if not at_edge:
        den = cc[im - 1] - 2 * cc[im] + cc[im + 1]
        if den < 0:
            lag += 0.5 * (cc[im - 1] - cc[im + 1]) / den
    return lag, pk, at_edge


def bidi_offset(files, channel=1, crop=(1, 80, np.inf, np.inf), first=1, nFrames=200, maxLag=8, bands=4,
                shifts=(0, 0)):
    """sbx_method.bidiOffset: even/odd scan-line offset of concatenated .sbx files (dict, as the MATLAB struct)"""
    files = [files] if isinstance(files, str) else list(files)
    infs = [info(p) for p in files]
    rc = clip_crop(crop, infs[0])
    cum = np.r_[0, np.cumsum([max(i.nFramesDisk - first, 0) for i in infs])]
    N = int(cum[-1])
    idx = np.unique(mround(np.linspace(1, N, min(nFrames, N)))).astype(np.int64)
    Y = np.zeros((idx.size, rc[2] - rc[0] + 1, rc[3] - rc[1] + 1), np.float32)
    for fi, inf in enumerate(infs):
        sel = np.flatnonzero((idx > cum[fi]) & (idx <= cum[fi + 1]))
        if sel.size:
            Y[sel] = read(inf.path, first + idx[sel] - cum[fi] - 1, channel, rc, shifts, inf=inf)
    n, H, W = Y.shape
    absRow = rc[0] - 1 + np.arange(1, H + 1)
    iA = np.flatnonzero(absRow % 2 == 1)
    iA = iA[iA < H - 1]
    iB = iA + 1
    lags = np.arange(-maxLag, maxLag + 1)
    edges = mround(np.linspace(0, W, bands + 1)).astype(int)
    if np.min(np.diff(edges)) <= 2 * maxLag:
        raise ValueError("bands too large: column bands narrower than 2*maxLag px.")
    ccF = np.zeros((lags.size, bands + 1, n))
    for f in range(n):
        A = Y[f][iA].astype(np.float64)
        Bm = Y[f][iB].astype(np.float64)
        for b in range(bands + 1):
            sl = slice(0, W) if b == 0 else slice(edges[b - 1], edges[b])
            a = A[:, sl]
            bb = Bm[:, sl]
            ccF[:, b, f] = _lag_corr(a - a.mean(1, keepdims=True), bb - bb.mean(1, keepdims=True), lags)
    cc = ccF.mean(2)
    lag, pk, at_edge = _peak_lag(cc[:, 0], lags)
    lagBands = np.array([_peak_lag(cc[:, b + 1], lags)[0] for b in range(bands)])
    lagF = np.array([_peak_lag(ccF[:, 0, f], lags)[0] for f in range(n)])
    med = float(np.median(lagF)) if n else float("nan")
    return dict(mode="", lag=lag, applied=np.array([[0.0, 0.0]]), lagMedian=med,
                lagMAD=float(np.median(np.abs(lagF - med))) if n else float("nan"),
                lagBands=lagBands.reshape(1, -1),
                bandCols=np.c_[edges[:-1] + 1, edges[1:]].astype(float) + rc[1] - 1,
                lags=lags.reshape(1, -1).astype(float), cc=cc[:, 0].reshape(-1, 1), peakCorr=pk,
                atSearchLimit=bool(at_edge), reliable=bool((not at_edge) and pk > 0.1), channel=float(channel),
                nFrames=float(n), rows=np.array([[rc[0], rc[2]]], float))


# ------------------------------------------------------------------------------------------- tif export
def to_tif(sbx, channels=None, crop=(1, 80, np.inf, np.inf), outDir=None, chunkSize=500, overwrite=False,
           log=print):
    """sbx_method.toTif: <name>_ch<k>.tif (uint16 BigTIFF) per channel + <name>_tifinfo.mat"""
    import tifffile
    from .mat import save_mat
    inf = info(sbx)
    chans = list(channels or inf.chs)
    rc = clip_crop(crop, inf)
    d, n = os.path.split(_base(sbx))
    if outDir:
        d = outDir
        os.makedirs(d, exist_ok=True)
    outs = [os.path.join(d, f"{n}_ch{c}.tif") for c in chans]
    todo = [overwrite or not os.path.isfile(o) for o in outs]
    if not any(todo):
        log(f"sbx2tif: {n} already converted, skipping")
        return outs
    f = SbxFile(inf.path, inf)
    try:
        for c, o, t in zip(chans, outs, todo):
            if not t:
                continue
            with tifffile.TiffWriter(o + ".partial", bigtiff=True) as tw:
                for a in range(0, inf.nFramesDisk, chunkSize):
                    Y = f.read(np.arange(a, min(a + chunkSize, inf.nFramesDisk)), c, (rc[0], rc[2]), (rc[1], rc[3]))
                    for fr in Y:
                        tw.write(fr, photometric="minisblack", contiguous=True)
            os.replace(o + ".partial", o)
            log(f"sbx2tif {n}: channel {c} -> {o}")
    finally:
        f.close()
    h, w = rc[2] - rc[0] + 1, rc[3] - rc[1] + 1
    save_mat(os.path.join(d, f"{n}_tifinfo.mat"), {
        "crop": {"rawSize": np.array([[inf.rows, inf.cols]], float), "raw": np.array([rc], float),
                 "outSize": np.array([[h, w]], float)},
        "frames": np.array([[1, inf.nFramesDisk]], float), "outFiles": outs})
    return outs
