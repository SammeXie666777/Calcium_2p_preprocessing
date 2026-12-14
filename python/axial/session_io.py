"""
session_io.py: one view of a motion-corrected session, whatever program made it.

Everything in this package (the z-stack check, axial motion detection and correction) reads a
session only through `open_session`. It returns a `Session`, which holds the few things that
are needed downstream and nothing that depends on how the motion correction was done:

    movie        the registered movie, read in blocks of frames (float32, frames x Ly x Lx)
    mean_img     its mean image (Ly x Lx)
    bad_frames   frames the motion correction flagged as unreliable (bool, one per frame)
    valid        pixels that hold data in every frame (bool, Ly x Lx; False = padding)
    raw_rect     [row1 col1 row2 col2], 1-based raw-frame pixels the movie covers, or None
                 when the source does not record it (needed only to place a z stack by its
                 raw pixels; the stack can also be placed by image registration instead)
    plane_dir    the suite2p plane folder with the ROIs (stat.npy, F.npy, Fneu.npy), or None
    fingerprint  short hash of the movie (frame count, size, mean image): outputs made from
                 an older motion correction can be recognised as stale

SUPPORTED SOURCES (detected in this order; `source=` forces one)
    "sbx_motion_correct"  MATLAB batch_2p_Calcium.m / sbx_motion_correct:
                          ConcatenatedMovie_MC.tif + ConcatenatedMovie_MC_shifts.mat
    "calcium2p"           Python batch_2p_pipeline.py (suite2p registration): the same two
                          files (its _shifts.mat says params.method = 'suite2p') and usually
                          suite2p\\plane0\\data.bin
    "suite2p"             suite2p's own registration: suite2p\\plane0\\ops.npy (meanImg,
                          yrange / xrange, badframes) + data.bin; no raw rectangle
    "tif"                 any registered movie as a tif, nothing else known: the mean image is
                          computed from frames spread over the movie, no bad frames, no raw
                          rectangle

TO ADD A SOURCE: write a function `_from_<name>(sess_dir, plane_dir, movie_path)` that returns
a Session (copy `_from_suite2p` as the shortest example), add it to `_ADAPTERS`, and add a test
for it in `_detect_source`. Nothing else in the package needs to change.

READING THE MOVIE
    The suite2p binary (plane0\\data.bin, int16) is preferred when its size matches the movie:
    it is memory-mapped and fast. Otherwise the tif is memory-mapped (uncompressed tifs, as
    MATLAB and calcium2p write them) or, failing that, read page by page.
    Values: data.bin holds uint16 values halved (suite2p and calcium2p convert uint16 to int16
    that way); `Movie.scale` = 2 undoes it, so every reader returns about the tif's values. Only
    correlations and ratios are computed from the movie here, so the scale does not matter.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

MC_TIF = "ConcatenatedMovie_MC.tif"
SHIFTS_MAT = "ConcatenatedMovie_MC_shifts.mat"
DEFAULT_PLANE = os.path.join("suite2p", "plane0")


# =============================================================================
# movie readers
# =============================================================================
class Movie:
    """Registered movie, read in blocks: movie.read(i0, i1) -> float32 (i1 - i0, Ly, Lx)."""

    def __init__(self, path, n_frames, Ly, Lx, kind, scale=1.0):
        self.path, self.n_frames, self.Ly, self.Lx = path, int(n_frames), int(Ly), int(Lx)
        self.kind = kind            # "bin" | "tif-memmap" | "tif-pages"
        self.scale = float(scale)   # multiply the stored values by this (data.bin: 2)
        self._mm = None             # memory map, opened on first use
        self._tif = None
        self._strided = None        # (first data offset, bytes between frames, dtype) for tif-strided

    def _open(self):
        if self._mm is not None or self._tif is not None:
            return
        if self.kind == "bin":
            self._mm = np.memmap(self.path, dtype=np.int16, mode="r",
                                 shape=(self.n_frames, self.Ly, self.Lx))
        elif self.kind == "tif-memmap":
            import tifffile
            self._mm = tifffile.memmap(self.path, mode="r")
            if self._mm.ndim == 2:
                self._mm = self._mm[None]
        elif self.kind == "tif-strided":
            off, stride, dt = self._strided
            raw = np.memmap(self.path, dtype=np.uint8, mode="r")
            self._mm = np.lib.stride_tricks.as_strided(
                raw[off:].view(np.uint8), shape=(self.n_frames, self.Ly, self.Lx * dt.itemsize),
                strides=(stride, self.Lx * dt.itemsize, 1), writeable=False)
            self._mm = _ByteFrames(self._mm, dt, self.Lx)
        else:
            import tifffile
            self._tif = tifffile.TiffFile(self.path)

    def read(self, i0, i1):
        """frames i0 .. i1-1 as float32, in the tif's units"""
        self._open()
        i0, i1 = max(0, int(i0)), min(self.n_frames, int(i1))
        if self._mm is not None:
            a = np.asarray(self._mm[i0:i1], np.float32)
        else:
            a = np.stack([self._tif.pages[i].asarray() for i in range(i0, i1)]).astype(np.float32)
        if self.scale != 1.0:
            a *= self.scale
        return a

    def close(self):
        if self._tif is not None:
            self._tif.close()
        self._mm, self._tif = None, None


class _ByteFrames:
    """frames of a tif-strided movie: a strided byte view, turned into pixel values on slicing"""

    def __init__(self, view, dtype, Lx):
        self.view, self.dtype, self.Lx = view, dtype, Lx

    def __getitem__(self, sl):
        b = np.ascontiguousarray(self.view[sl])            # (k, Ly, Lx * itemsize) bytes
        return b.view(self.dtype).reshape(b.shape[0], b.shape[1], self.Lx)


def _strided_layout(tif, path):
    """(frames, (first data offset, bytes between frames, dtype)) if every page of the tif is one
    uncompressed strip at a constant distance from the previous one, else (None, None). Found from
    the first three pages and the file size, and confirmed on the last page's header (its data offset
    must be where the layout puts it and it must be the last page), so the headers of 40,000 pages
    need not be read."""
    import struct
    try:
        pg = [tif.pages[i] for i in range(3)]
    except IndexError:
        return None, None
    p0 = pg[0]
    if any(q.compression != 1 or len(q.dataoffsets) != 1 or q.shape != p0.shape for q in pg) \
            or p0.dtype is None or p0.samplesperpixel != 1:
        return None, None
    data = [q.dataoffsets[0] for q in pg]
    ifd = [q.offset for q in pg]
    stride = data[2] - data[1]
    if stride <= 0 or ifd[2] - ifd[1] != stride:
        return None, None
    # the first page may be laid out differently from the rest: count from page 1
    if data[1] - data[0] != stride:
        return None, None
    nbytes = p0.shape[0] * p0.shape[1] * np.dtype(p0.dtype).itemsize
    size = os.path.getsize(path)
    n = (size - max(data[0] + nbytes, ifd[0])) // stride + 1
    bo = tif.byteorder
    cnt, tag, nxt = ("Q", 20, "Q") if tif.is_bigtiff else ("H", 12, "I")
    with open(path, "rb") as f:
        for k in (n, n - 1, n + 1):                      # the last page ends close to the file's end
            at = ifd[0] + (k - 1) * stride
            if k < 3 or at >= size:
                continue
            f.seek(at)
            head = f.read(struct.calcsize(bo + cnt))
            if len(head) < struct.calcsize(bo + cnt):
                continue
            m = struct.unpack(bo + cnt, head)[0]
            if not 5 <= m <= 100:
                continue
            tags = f.read(m * tag + struct.calcsize(bo + nxt))
            if len(tags) < m * tag + struct.calcsize(bo + nxt):
                continue
            last = struct.unpack(bo + nxt, tags[m * tag:])[0] == 0
            off = None                                    # StripOffsets (273) of that page
            for j in range(m):
                t = tags[j * tag:(j + 1) * tag]
                code, typ = struct.unpack(bo + "HH", t[:4])
                if code == 273:
                    v = t[12:20] if tif.is_bigtiff else t[8:12]
                    off = struct.unpack(bo + {3: "H", 4: "I", 16: "Q"}[typ], v[:{3: 2, 4: 4, 16: 8}[typ]])[0]
            if last and off == data[0] + (k - 1) * stride:
                return int(k), (data[0], stride, np.dtype(p0.dtype).newbyteorder(bo))
    return None, None


def _tif_movie(path):
    """Movie of a tif, read the fastest way it allows:
      tif-strided  every frame uncompressed and at a constant distance from the previous one, with
                   each page's header in between (MATLAB's and calcium2p's movies): a strided view
                   of the memory-mapped file; only a few page headers are read
      tif-memmap   one image series stored back to back (ImageJ, tifffile): tifffile.memmap
      tif-pages    anything else: page by page through tifffile (slow for long movies)"""
    import tifffile
    with tifffile.TiffFile(path) as tif:
        p0 = tif.pages[0]
        Ly, Lx = p0.shape[:2]
        n, strided = _strided_layout(tif, path)
        if strided is None:
            ser = tif.series                              # walks every page header
            if len(ser) == 1 and len(ser[0].shape) in (2, 3) and ser[0].dataoffset is not None:
                n = ser[0].shape[0] if len(ser[0].shape) == 3 else 1
                return Movie(path, n, *ser[0].shape[-2:], "tif-memmap")
            return Movie(path, len(tif.pages), Ly, Lx, "tif-pages")
    mv = Movie(path, n, Ly, Lx, "tif-strided")
    mv._strided = strided
    return mv


def _bin_movie(bin_path, n_frames, Ly, Lx):
    """Movie of a suite2p data.bin (int16, frames x Ly x Lx) if its size matches, else None."""
    if not bin_path or not os.path.isfile(bin_path):
        return None
    if os.path.getsize(bin_path) != int(n_frames) * int(Ly) * int(Lx) * 2:
        return None
    return Movie(bin_path, n_frames, Ly, Lx, "bin", scale=2.0)


# =============================================================================
# the session
# =============================================================================
@dataclass
class Session:
    sess_dir: str
    source: str
    movie: Movie
    mean_img: np.ndarray
    bad_frames: np.ndarray
    valid: np.ndarray
    raw_rect: Optional[list] = None
    plane_dir: Optional[str] = None
    movie_path: Optional[str] = None
    shifts_path: Optional[str] = None
    ref_img: Optional[np.ndarray] = None       # the registration template, when known
    notes: list = field(default_factory=list)  # what the adapter had to guess or leave out
    stack_key: str = ""                        # version of the z stack in use (set by run_axial)

    @property
    def n_frames(self):
        return self.movie.n_frames

    @property
    def shape(self):
        return self.movie.Ly, self.movie.Lx

    @property
    def fingerprint(self):
        """frame count, size and a coarse copy of the mean image, hashed"""
        m = np.nan_to_num(np.asarray(self.mean_img, np.float32))
        coarse = np.round(m[::8, ::8] / (np.nanmax(np.abs(m)) + 1e-9) * 1000).astype(np.int32)
        h = hashlib.sha1()
        h.update(np.array([self.n_frames, *self.shape], np.int64).tobytes())
        h.update(coarse.tobytes())
        return h.hexdigest()[:16]

    @property
    def key(self):
        """movie + z-stack version: saved depth traces and corrections are reused only if it matches"""
        return f"{self.fingerprint}-{self.stack_key}"

    def describe(self):
        r = "unknown" if self.raw_rect is None else str([int(v) for v in self.raw_rect])
        return (f"source {self.source}; movie {os.path.basename(self.movie.path)} ({self.movie.kind}), "
                f"{self.n_frames} frames, {self.shape[0]} x {self.shape[1]} px; raw rectangle {r}; "
                f"bad frames {int(self.bad_frames.sum())}")


def open_session(sess_dir, plane_dir=None, movie_path=None, source="auto"):
    """The Session of a session folder.

    sess_dir    folder of the session (holds ConcatenatedMovie_MC.tif and / or suite2p\\)
    plane_dir   suite2p plane folder with the ROIs; None = <sess_dir>\\suite2p\\plane0 if it exists
    movie_path  registered movie tif; None = <sess_dir>\\ConcatenatedMovie_MC.tif
    source      "auto" or one of the names in _ADAPTERS
    """
    sess_dir = os.path.abspath(sess_dir)
    if plane_dir is None:
        cand = os.path.join(sess_dir, DEFAULT_PLANE)
        plane_dir = cand if os.path.isdir(cand) else None
    movie_path = movie_path or os.path.join(sess_dir, MC_TIF)
    if source == "auto":
        source = _detect_source(sess_dir, plane_dir, movie_path)
    if source not in _ADAPTERS:
        raise ValueError(f"unknown source {source!r}; one of {sorted(_ADAPTERS)}")
    return _ADAPTERS[source](sess_dir, plane_dir, movie_path)


def _detect_source(sess_dir, plane_dir, movie_path):
    shifts = _shifts_path(movie_path)
    if os.path.isfile(movie_path) and os.path.isfile(shifts):
        method = _shifts_param(shifts, "method")
        return "calcium2p" if method == "suite2p" else "sbx_motion_correct"
    if plane_dir and os.path.isfile(os.path.join(plane_dir, "ops.npy")):
        ops = _load_dict(os.path.join(plane_dir, "ops.npy"))
        if "yoff" in ops or "refImg" in ops or os.path.isfile(os.path.join(plane_dir, "data.bin")):
            return "suite2p"
    if os.path.isfile(movie_path):
        return "tif"
    raise FileNotFoundError(f"{sess_dir}: no registered movie ({os.path.basename(movie_path)}) "
                            f"and no suite2p registration (plane0\\ops.npy)")


# =============================================================================
# adapters, one per source
# =============================================================================
def _from_mc_tif(sess_dir, plane_dir, movie_path, source):
    """ConcatenatedMovie_MC.tif + _shifts.mat (MATLAB sbx_motion_correct or calcium2p): the
    _shifts.mat has meanImg, refImg, bad (one per frame) and crop.out (raw rectangle)."""
    from calcium2p.reference import crop_out, read_shifts
    shifts = _shifts_path(movie_path)
    S = read_shifts(movie_path, ["meanImg", "refImg", "bad"])
    tif = _tif_movie(movie_path)
    movie = _bin_movie(_bin_path(plane_dir), tif.n_frames, tif.Ly, tif.Lx) or tif
    notes = []
    mean_img = _as_image(S.get("meanImg"), (movie.Ly, movie.Lx))
    if mean_img is None:
        mean_img = _sample_mean(movie)
        notes.append("meanImg missing from the _shifts.mat: computed from the movie")
    ref_img = _as_image(S.get("refImg"), (movie.Ly, movie.Lx))
    bad = _as_flags(S.get("bad"), movie.n_frames, notes, "bad")
    rect = crop_out(movie_path)
    rect = rect if len(rect) == 4 else None
    if rect is None:
        notes.append("no crop.out in the _shifts.mat: raw rectangle unknown")
    return Session(sess_dir, source, movie, mean_img, bad, _valid_from(mean_img, None), rect,
                   plane_dir, movie_path, shifts, ref_img, notes)


def _from_sbx_motion_correct(sess_dir, plane_dir, movie_path):
    return _from_mc_tif(sess_dir, plane_dir, movie_path, "sbx_motion_correct")


def _from_calcium2p(sess_dir, plane_dir, movie_path):
    return _from_mc_tif(sess_dir, plane_dir, movie_path, "calcium2p")


def _from_suite2p(sess_dir, plane_dir, movie_path):
    """suite2p's own registration: plane0\\ops.npy + data.bin. suite2p keeps the full input
    frame, so the raw rectangle is whatever the input was: unknown here."""
    ops = _load_dict(os.path.join(plane_dir, "ops.npy"))
    Ly, Lx = int(ops["Ly"]), int(ops["Lx"])
    n = int(ops.get("nframes") or ops.get("n_frames") or
            os.path.getsize(_bin_path(plane_dir)) // (Ly * Lx * 2))
    movie = _bin_movie(_bin_path(plane_dir), n, Ly, Lx)
    if movie is None:
        raise FileNotFoundError(f"{plane_dir}: data.bin missing or not {n} x {Ly} x {Lx}")
    mean_img = _as_image(ops.get("meanImg"), (Ly, Lx))
    if mean_img is None:
        mean_img = _sample_mean(movie)
    bad = _as_flags(ops.get("badframes"), n, [], "badframes")
    yr, xr = ops.get("yrange"), ops.get("xrange")
    return Session(sess_dir, "suite2p", movie, mean_img, bad, _valid_from(mean_img, (yr, xr)), None,
                   plane_dir, None, None, _as_image(ops.get("refImg"), (Ly, Lx)),
                   ["suite2p registration: raw rectangle unknown (stack placed by registration)"])


def _from_tif(sess_dir, plane_dir, movie_path):
    """A registered tif and nothing else (CaImAn, NoRMCorre, ...)."""
    tif = _tif_movie(movie_path)
    movie = _bin_movie(_bin_path(plane_dir), tif.n_frames, tif.Ly, tif.Lx) or tif
    mean_img = _sample_mean(movie)
    return Session(sess_dir, "tif", movie, mean_img, np.zeros(movie.n_frames, bool),
                   _valid_from(mean_img, None), None, plane_dir, movie_path, None, None,
                   ["registered tif only: mean image computed, no bad frames, raw rectangle unknown"])


_ADAPTERS = {
    "sbx_motion_correct": _from_sbx_motion_correct,
    "calcium2p": _from_calcium2p,
    "suite2p": _from_suite2p,
    "tif": _from_tif,
}


# =============================================================================
# helpers
# =============================================================================
def _shifts_path(movie_path):
    d, n = os.path.split(movie_path)
    return os.path.join(d, os.path.splitext(n)[0] + "_shifts.mat")


def _bin_path(plane_dir):
    return os.path.join(plane_dir, "data.bin") if plane_dir else None


def _load_dict(path):
    return np.load(path, allow_pickle=True).item()


def _shifts_param(shifts, name):
    """params.<name> of a _shifts.mat as text ('' if absent)"""
    try:
        from calcium2p.io.mat import is_hdf5, load_h5, load_mat
        if is_hdf5(shifts):
            p = load_h5(shifts, ["params"]).get("params", {})
            v = p.get(name, "") if isinstance(p, dict) else ""
        else:
            p = load_mat(shifts, ["params"]).get("params")
            v = p[name].ravel()[0] if p is not None and name in (p.dtype.names or ()) else ""
        return str(np.ravel(v)[0]) if isinstance(v, np.ndarray) and v.size else str(v)
    except Exception:
        return ""


def _as_image(x, shape):
    """2-D float32 image of the given shape, or None (missing, or transposed and fixable)"""
    if x is None:
        return None
    a = np.asarray(x, np.float32).squeeze()
    if a.shape == tuple(shape):
        return a
    if a.T.shape == tuple(shape):
        return np.ascontiguousarray(a.T)
    return None


def _as_flags(x, n, notes, name):
    """bool vector of n flags; all False (with a note) if missing or the wrong length"""
    if x is None:
        return np.zeros(n, bool)
    a = np.asarray(x).astype(bool).ravel()
    if a.size != n:
        notes.append(f"{name}: {a.size} flags for {n} frames, not used")
        return np.zeros(n, bool)
    return a


def _valid_from(mean_img, ranges):
    """pixels with data: not NaN, not in the zero rows / columns a crop or shift leaves at the
    border, and inside suite2p's yrange / xrange when given"""
    m = np.asarray(mean_img, np.float32)
    v = np.isfinite(m)
    zero = ~v | (m == 0)
    rows, cols = zero.all(axis=1), zero.all(axis=0)
    v[rows, :] = False
    v[:, cols] = False
    if ranges and ranges[0] is not None and ranges[1] is not None:
        try:
            (y0, y1), (x0, x1) = (np.ravel(ranges[0])[:2], np.ravel(ranges[1])[:2])
            box = np.zeros_like(v)
            box[int(y0):int(y1), int(x0):int(x1)] = True
            if box.mean() > 0.2:
                v &= box
        except (TypeError, ValueError):
            pass
    return v


def _sample_mean(movie, n_samples=200, chunk=10):
    """mean of n_samples x chunk frames spread over the movie"""
    starts = np.linspace(0, max(0, movie.n_frames - chunk), n_samples).astype(int)
    acc = np.zeros((movie.Ly, movie.Lx), np.float64)
    k = 0
    for s in np.unique(starts):
        a = movie.read(s, s + chunk)
        acc += a.sum(axis=0)
        k += a.shape[0]
    return (acc / max(k, 1)).astype(np.float32)
