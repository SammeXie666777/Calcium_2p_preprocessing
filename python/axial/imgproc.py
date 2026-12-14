"""Image helpers shared by the package: band-pass, phase-correlation shift, correlation, sub-pixel peak.
The same recipes as z_stack_align_mc.m (MATLAB), so depths computed here and there are comparable."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def fill_nan(img):
    """NaN -> mean of the finite pixels (for filtering; the mask keeps them out of correlations)"""
    a = np.array(img, np.float32, copy=True)
    bad = ~np.isfinite(a)
    if bad.any():
        a[bad] = np.nanmean(a) if (~bad).any() else 0.0
    return a


def bandpass_kernel(shape, sigmas):
    """Fourier transfer function (rfft2 layout) of G(sigma_lo) - G(sigma_hi): keeps cell-sized
    detail, removes pixel noise and slow brightness gradients (vignetting, neuropil haze)."""
    lo, hi = sigmas
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    f2 = fy ** 2 + fx ** 2
    g = lambda s: np.exp(-2 * np.pi ** 2 * s ** 2 * f2)
    return (g(lo) - g(hi)).astype(np.float32)


def bandpass(img, sigmas=(1.0, 10.0), kernel=None):
    """band-passed copy of a 2-D image, or of every image of a stack (..., H, W); circular at the
    edges, so leave a border of ~2 x sigma_hi out of anything computed from it"""
    a = np.asarray(img, np.float32)
    k = bandpass_kernel(a.shape[-2:], sigmas) if kernel is None else kernel
    return np.fft.irfft2(np.fft.rfft2(a) * k, s=a.shape[-2:]).astype(np.float32)


def corr_masked(a, b, mask):
    """Pearson correlation of two images over mask"""
    x = a[mask].astype(np.float64)
    y = b[mask].astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else np.nan


def parabola_peak(ym, y0, yp):
    """offset (-0.5 .. 0.5) of the maximum of a parabola through (-1, ym), (0, y0), (1, yp)"""
    d = ym - 2 * y0 + yp
    if not np.isfinite(d) or d >= 0:
        return 0.0
    return float(np.clip(0.5 * (ym - yp) / d, -0.5, 0.5))


def _taper(n, frac=0.08):
    """raised cosine over the outer frac of n samples"""
    w = np.ones(n, np.float32)
    m = max(1, int(round(frac * n)))
    r = 0.5 - 0.5 * np.cos(np.pi * (np.arange(m) + 0.5) / m)
    w[:m], w[-m:] = r, r[::-1]
    return w


def phase_shift(fixed, moving, max_shift, smooth=1.15):
    """(dy, dx) that moves `moving` onto `fixed` (both 2-D, same size): whitened, Gaussian-smoothed
    phase correlation (as suite2p and z_stack_align_mc), peak within +-max_shift, parabolic
    sub-pixel. Apply with ndimage.shift(moving, (dy, dx))."""
    H, W = fixed.shape
    w = _taper(H)[:, None] * _taper(W)[None, :]
    f = (fill_nan(fixed) - np.nanmean(fixed)) * w
    m = (fill_nan(moving) - np.nanmean(moving)) * w
    C = np.fft.fft2(f) * np.conj(np.fft.fft2(m))
    C /= np.abs(C) + 1e-6
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    C *= np.exp(-2 * np.pi ** 2 * smooth ** 2 * (fy ** 2 + fx ** 2))
    c = np.real(np.fft.ifft2(C))
    c = np.fft.fftshift(c)
    cy, cx = H // 2, W // 2
    ms = int(max_shift)
    y0, y1 = max(1, cy - ms), min(H - 1, cy + ms + 1)
    x0, x1 = max(1, cx - ms), min(W - 1, cx + ms + 1)
    sub = c[y0:y1, x0:x1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    py, px = iy + y0, ix + x0
    dy = py - cy + parabola_peak(c[py - 1, px], c[py, px], c[py + 1, px])
    dx = px - cx + parabola_peak(c[py, px - 1], c[py, px], c[py, px + 1])
    return float(dy), float(dx)


def shift_image(img, shift, cval=np.nan):
    """img moved by shift = (dy, dx), bilinear; uncovered pixels = cval. NaN pixels stay NaN
    (and spread to the pixels whose interpolation touches them)."""
    a = np.asarray(img, np.float32)
    ok = np.isfinite(a)
    out = ndimage.shift(np.where(ok, a, 0), shift, order=1, mode="constant", cval=0.0)
    cov = ndimage.shift(ok.astype(np.float32), shift, order=1, mode="constant", cval=0.0)
    out[cov < 0.999] = cval
    return out.astype(np.float32)
