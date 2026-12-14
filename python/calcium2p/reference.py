"""Reference (structural channel) to session registration: sbx_method.registerReference / cropOut.

register_reference(ref_tif, mc_path, regref_path)
    rigid registration (rotation + translation) of the reference mean image to the session mean image,
    multimodal metric (Mattes mutual information, 50 bins, as imregconfig('multimodal')), coarse-to-fine,
    starting from the offset between the two output rectangles. Writes, as MATLAB:
      regref_path                                 registered reference (uint16 tif)
      ConcatenatedMovie_MC_avg_registered.tif     session mean image
      ConcatenatedMovie_MC_max_registered.tif     session max image
      all_registeration_imgs.mat                  registered, avg_mcvid, avg_refvid, max_mcvid
      merged_channel.tif                          imfuse falsecolor (red = reference, green = session)
    The reference tif itself is not needed: the mean image is read from its _shifts.mat.
The optimiser differs from imregister (one-plus-one evolutionary), so the registered image can differ by a
fraction of a pixel; the outputs (names, classes, sizes) are the same.
"""
from __future__ import annotations

import os

import numpy as np
from scipy import ndimage, optimize

from .io.mat import is_hdf5, load_h5, load_mat, save_mat
from .utils import shifts_file


# ------------------------------------------------------------------------------------------- shifts files
def read_shifts(tif_path, names):
    """variables of <tif>_shifts.mat (v7.3 written by calcium2p or MATLAB, or v5); {} if missing"""
    p = shifts_file(tif_path)
    if not os.path.isfile(p):
        return {}
    if is_hdf5(p):
        return dict(load_h5(p, names))
    return dict(load_mat(p, names))


def _get(s, key):
    if isinstance(s, dict):
        return s.get(key)
    if isinstance(s, np.ndarray) and s.dtype.names and key in s.dtype.names:
        return s.ravel()[0][key]
    return None


def crop_out(tif_path):
    """sbx_method.cropOut: [row1 col1 row2 col2] output rectangle (raw px), [] if unknown"""
    try:
        c = read_shifts(tif_path, ["crop"]).get("crop")
    except Exception:
        return []
    o = _get(c, "out") if c is not None else None
    return [] if o is None else [float(v) for v in np.ravel(o)]


# ------------------------------------------------------------------------------------------- registration
def _norm01(x):
    lo, hi = np.min(x), np.max(x)
    return (x - lo) / max(hi - lo, np.finfo(float).eps)


def _mattes_mi(a, b, valid, bins=50):
    a, b = a[valid], b[valid]
    if a.size < 100:
        return 0.0
    ia = np.clip((a * (bins - 1)).astype(int), 0, bins - 1)
    ib = np.clip((b * (bins - 1)).astype(int), 0, bins - 1)
    j = np.bincount(ia * bins + ib, minlength=bins * bins).reshape(bins, bins).astype(float)
    j = ndimage.gaussian_filter(j, 0.8)                                  # Parzen-like smoothing
    j /= j.sum()
    pa, pb = j.sum(1, keepdims=True), j.sum(0, keepdims=True)
    nz = j > 0
    return float(np.sum(j[nz] * np.log(j[nz] / (pa @ pb)[nz])))


def _matrix(theta, t, c_fixed, c_moving):
    """moving coordinate of fixed pixel p: R(-theta) (p - c_fixed - t) + c_moving"""
    ct, st = np.cos(theta), np.sin(theta)
    M = np.array([[ct, st], [-st, ct]])
    off = c_moving - M @ (c_fixed + t)
    return M, off


def _warp(moving, theta, t, shape, cval):
    c_f = (np.array(shape) - 1) / 2                     # rotation about the fixed-image centre
    M, off = _matrix(theta, np.asarray(t, float), c_f, c_f)
    return ndimage.affine_transform(moving, M, off, output_shape=shape, order=1, cval=cval)


def register_rigid_mi(fixed, moving, init=(0.0, 0.0), levels=(4, 2, 1)):
    """(registered moving on the fixed grid, (theta rad, dy, dx)): reference pixel q sits at fixed pixel
    R(theta) q + t (about the centre); init = (dy, dx) start"""
    F0, M0 = _norm01(np.asarray(fixed, float)), _norm01(np.asarray(moving, float))
    p = np.array([0.0, float(init[0]), float(init[1])])
    for lv in levels:
        F = ndimage.zoom(ndimage.gaussian_filter(F0, lv / 2), 1 / lv, order=1) if lv > 1 else F0
        M = ndimage.zoom(ndimage.gaussian_filter(M0, lv / 2), 1 / lv, order=1) if lv > 1 else M0

        def cost(q):
            w = _warp(M, q[0], q[1:] / lv, F.shape, np.nan)
            v = ~np.isnan(w)
            return -_mattes_mi(F, np.nan_to_num(w), v)

        r = optimize.minimize(cost, p, method="Powell",
                              options=dict(xtol=1e-3, ftol=1e-6, maxiter=4000,
                                           direc=np.diag([0.02, 2.0 * lv, 2.0 * lv])))
        if r.fun <= cost(p):
            p = r.x
    reg = _warp(np.asarray(moving, float), p[0], p[1:], np.shape(fixed), 0.0)
    return reg, p


def to_uint16(x):
    return np.clip(np.floor(np.asarray(x, float) + 0.5), 0, 65535).astype(np.uint16)


def write_tif16(path, img):
    import tifffile
    tifffile.imwrite(path, to_uint16(img), photometric="minisblack")


def imfuse_falsecolor(a, b):
    """imfuse(A, B, 'falsecolor', 'Scaling', 'joint', 'ColorChannels', [2 1 0]): R = B, G = A, uint8"""
    lo = min(np.min(a), np.min(b))
    hi = max(np.max(a), np.max(b))
    s = lambda x: (np.asarray(x, float) - lo) / max(hi - lo, np.finfo(float).eps)
    rgb = np.stack([s(b), s(a), np.zeros(np.shape(a))], -1)
    return np.clip(np.floor(rgb * 255 + 0.5), 0, 255).astype(np.uint8)


def register_reference(ref_tif, mc_path, regref_path, log=print):
    if not ref_tif:
        log("  ! no reference for this session; skipping registration")
        return False
    if not os.path.isfile(shifts_file(ref_tif)) or not os.path.isfile(shifts_file(mc_path)):
        log("  ! reference or session motion correction missing; skipping registration")
        return False
    import tifffile
    sess_dir = os.path.dirname(mc_path)
    R = read_shifts(ref_tif, ["meanImg"])
    S = read_shifts(mc_path, ["meanImg", "maxImg"])
    avgRef = np.asarray(R["meanImg"], float)
    avgMc = np.asarray(S["meanImg"], float)
    maxMc = np.asarray(S["maxImg"], float)
    refOut, sessOut = crop_out(ref_tif), crop_out(mc_path)
    init = (0.0, 0.0)
    if len(refOut) == 4 and len(sessOut) == 4:
        d = (refOut[0] - sessOut[0], refOut[1] - sessOut[1])
        init = d                       # reference pixel (r, c) is session pixel (r + dy, c + dx)
        if refOut == sessOut:
            log(f"  reference and session cover the same pixels ({avgMc.shape[0]} x {avgMc.shape[1]})")
        else:
            log(f"  reference is offset by [dy dx] = [{d[0]:.0f} {d[1]:.0f}] px from the session")
    else:
        log("  ! no crop info in the shifts files: registering from image content only")
    registered, p = register_rigid_mi(avgMc, avgRef, init)
    log(f"  rigid registration: rotation {np.degrees(p[0]):+.3f} deg, translation [dy dx] = [{p[1]:+.2f} {p[2]:+.2f}] px")
    write_tif16(regref_path, registered)
    write_tif16(os.path.join(sess_dir, "ConcatenatedMovie_MC_avg_registered.tif"), avgMc)
    write_tif16(os.path.join(sess_dir, "ConcatenatedMovie_MC_max_registered.tif"), maxMc)
    save_mat(os.path.join(sess_dir, "all_registeration_imgs.mat"),
             dict(registered=registered, avg_mcvid=avgMc, avg_refvid=avgRef, max_mcvid=maxMc))
    tifffile.imwrite(os.path.join(sess_dir, "merged_channel.tif"), imfuse_falsecolor(avgMc, registered),
                     photometric="rgb")
    return True
