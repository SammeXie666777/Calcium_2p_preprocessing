"""Small helpers: MATLAB-identical numerics, the batch log, path helpers of batch_2p_Calcium.m."""
from __future__ import annotations

import os
from datetime import datetime

import numpy as np


# ------------------------------------------------------------------------------------------- MATLAB numerics
def mround(x):
    """MATLAB round (half away from zero); NaN stays NaN."""
    x = np.asarray(x, float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def msum(x):
    """MATLAB sum of a double vector: four interleaved accumulators (element k -> mod(k-1, 4)), each added
    in order, combined in order (matches MATLAB bit for bit on the behavior bins)."""
    x = np.asarray(x, float).ravel()
    p = [float(np.cumsum(x[j::4])[-1]) if x[j::4].size else 0.0 for j in range(4)]
    return ((p[0] + p[1]) + p[2]) + p[3]


def mmean(x):
    """MATLAB mean of a vector (NaN if empty)."""
    x = np.asarray(x, float).ravel()
    return float(msum(x) / x.size) if x.size else float("nan")


def mmode(x):
    """MATLAB mode of a vector: most frequent value, the smallest on ties, NaNs ignored; NaN if empty."""
    x = np.asarray(x, float).ravel()
    x = x[~np.isnan(x)]
    if not x.size:
        return float("nan")
    u, c = np.unique(x, return_counts=True)
    return float(u[np.argmax(c)])


def prctile_base(x, q):
    """prctileBase of sbx_motion_correct.m: interp1(linspace(0,100,n), sort(x), q)."""
    x = np.sort(np.asarray(x, float).ravel())
    if x.size == 1:
        return float(x[0])
    return float(np.interp(q, np.linspace(0, 100, x.size), x))


def prctile1(x, q):
    """prctile1 of mc_diag_method (same interpolation, NaNs removed)."""
    x = np.sort(np.asarray(x, float).ravel())
    x = x[~np.isnan(x)]
    if not x.size:
        return np.full(np.shape(q), np.nan)
    if x.size == 1:
        return np.full(np.shape(q), x[0])
    return np.interp(q, np.linspace(0, 100, x.size), x)


# ------------------------------------------------------------------------------------------- log
class Log:
    """print + append to the log file (MATLAB diary)."""

    def __init__(self, path=None):
        self.path = path
        self.fh = None
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            self.fh = open(path, "a", encoding="utf-8")

    def __call__(self, msg=""):
        for line in str(msg).split("\n"):
            print(line, flush=True)
            if self.fh:
                self.fh.write(line + "\n")
                self.fh.flush()

    def close(self):
        if self.fh:
            self.fh.close()
            self.fh = None


def now_str():
    """datestr(now)"""
    return datetime.now().strftime("%d-%b-%Y %H:%M:%S")


# ------------------------------------------------------------------------------------------- paths
def name_of(p):
    """file name without folder or extension (nameOf)"""
    if isinstance(p, (list, tuple)):
        return [name_of(x) for x in p]
    return os.path.splitext(os.path.basename(str(p)))[0]


def _norm(p):
    return str(p).replace("/", "\\").rstrip("\\").lower()


def same_path(a, b):
    """same folder, ignoring case, '/' vs '\\' and a trailing separator (samePath)"""
    return _norm(a) == _norm(b)


def shifts_file(tif_path):
    d, n = os.path.split(tif_path)
    return os.path.join(d, os.path.splitext(n)[0] + "_shifts.mat")
