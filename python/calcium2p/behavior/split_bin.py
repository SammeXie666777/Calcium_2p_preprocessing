"""Port of split_and_bin_grid_behav_files.m and check_TTL_spacing.m (DataProcessing), same outputs.

split_and_bin(behav_path, ...) splits a raw behavior file into movies (bouts of imaging TTLs) and bins every
numeric field to the imaging frames; one <behav>_<ttlIn field>_movie<m>.mat per movie, with the same
variables, classes, sizes, order and values as the MATLAB function writes. The steps follow the MATLAB code
line by line (comments name the MATLAB lines); the per-frame loops are done per bin with numpy, which gives
the same numbers.

Differences, on purpose:
  * the movie-boundary figure is <...>_movieBoundaries.png (MATLAB: .fig, which Python cannot write);
  * MATLAB tables (virmenInfo.trials) are written as a struct of columns (io.mcos);
  * out_dir: the movies may be written to another folder than the behavior file (MATLAB writes beside it;
    batch_2p_Calcium.m copied the behavior file to the output folder for that). Default: beside it.
"""
from __future__ import annotations

import os
import warnings
from collections import OrderedDict

import numpy as np

from ..io.mat import load_mat, save_mat
from ..utils import mmean, mmode, mround


class MatlabError(RuntimeError):
    """an error MATLAB would raise at this point of the original code"""


# ------------------------------------------------------------------------------------------- MATLAB semantics
def isnumeric(x):
    a = x if isinstance(x, np.ndarray) else np.asarray(x)
    return a.dtype.names is None and a.dtype.kind in "iufc"


def islogical(x):
    return isinstance(x, np.ndarray) and x.dtype == bool


def mnumel(x):
    """MATLAB numel (char: number of characters; table: height * width)"""
    if hasattr(x, "table_numel"):
        return int(x.table_numel)
    a = np.asarray(x)
    if a.dtype.kind == "U":
        return int(a.size * (a.dtype.itemsize // 4)) if a.size else 0
    return int(a.size)


def vec(x):
    """x(:) as a 1-D array (column-major)"""
    return np.asarray(x).ravel(order="F")


def find_pattern(x, a, b):
    """strfind(x', [a b]): 1-based positions i with x(i) == a and x(i+1) == b"""
    x = vec(x)
    return np.flatnonzero((x[:-1] == a) & (x[1:] == b)) + 1


def diff_eq1(x):
    """find(diff(x) == 1) + 1, 1-based"""
    x = vec(x).astype(float) if vec(x).dtype == bool else vec(x)
    return np.flatnonzero(np.diff(x) == 1) + 2


def isbin(x):
    """sum(double(logical(x)) - x) == 0 (as MATLAB: NaN cannot be converted to logical; integer classes
    saturate)"""
    x = vec(x)
    if x.dtype.kind == "f":
        if np.isnan(x).any():
            raise MatlabError("NaN's cannot be converted to logicals.")
        d = (x != 0).astype(np.float64) - x.astype(np.float64)
        return float(np.cumsum(d)[-1] if d.size else 0.0) == 0
    if x.dtype.kind in "iu":
        info = np.iinfo(x.dtype)
        d = np.clip((x != 0).astype(np.int64) - x.astype(np.int64), info.min, info.max)
        return int(d.sum()) == 0
    if x.dtype == bool:
        return True
    raise MatlabError(f"cannot test {x.dtype} for binary")


def _lane_sums(vals, seg, rank, nseg):
    """msum of every segment: vals with their segment id and 0-based rank inside the segment"""
    out = np.zeros(nseg)
    if not vals.size:
        return out
    width = int(rank.max()) + 1
    width += (-width) % 4
    M = np.zeros((nseg, width))
    M[seg, rank] = vals
    p = []
    for j in range(4):
        acc = np.zeros(nseg)
        for c in range(j, width, 4):
            acc = acc + M[:, c]
        p.append(acc)
    return ((p[0] + p[1]) + p[2]) + p[3]


def _seg_reduce(x, starts, ends, how):
    """per segment [starts[i], ends[i]) of x (0-based, contiguous and increasing, all non-empty):
    'max' = nanmax, 'sum' = nansum, 'mean' = nanmean; sums as MATLAB adds them (msum)"""
    if not len(starts):
        return np.zeros(0)
    starts = np.asarray(starts, np.int64)
    xs = x[starts[0]:ends[-1]]
    st = starts - starts[0]
    if how == "max":
        if xs.dtype.kind == "f":
            return np.fmax.reduceat(xs, st)
        return np.maximum.reduceat(xs, st)
    lens = np.diff(np.r_[st, xs.size])
    seg = np.repeat(np.arange(st.size), lens)
    if xs.dtype.kind in "iu" and how == "sum":           # integer classes: exact (native) sum
        return np.add.reduceat(xs.astype(np.int64), st)
    valid = ~np.isnan(xs) if xs.dtype.kind == "f" else np.ones(xs.size, bool)
    vs, sg = xs[valid].astype(np.float64), seg[valid]
    cnt = np.bincount(sg, minlength=st.size)
    first = np.r_[0, np.cumsum(cnt)[:-1]]
    rank = np.arange(vs.size) - first[sg]
    s = _lane_sums(vs, sg, rank, st.size)
    if how == "sum":
        return s
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / cnt


def _per_seg(x, starts, ends, how):
    """as _seg_reduce, for segments that may be empty or not contiguous: returns (values, nonempty)"""
    starts = np.asarray(starts, np.int64)
    ends = np.asarray(ends, np.int64)
    ok = ends > starts
    out = np.full(starts.size, np.nan)
    if not ok.any():
        return out, ok
    s, e = starts[ok], ends[ok]
    if np.all(s[1:] == e[:-1]):                       # contiguous: one reduceat
        out[ok] = _seg_reduce(x[s[0]:], s - s[0], e - s[0], how)
    else:
        for i in np.flatnonzero(ok):
            out[i] = _seg_reduce(x[starts[i]:], np.array([0]), np.array([ends[i] - starts[i]]), how)[0]
    return out, ok


class _Col:
    """a growable column (MATLAB A(t) = v on an n x 1 array grows it as a column)"""

    def __init__(self, n=0, fill=np.nan, dtype=np.float64):
        self.a = np.full(int(n), fill, dtype=dtype)

    def put(self, idx, vals):
        idx = np.asarray(idx, np.int64)
        if idx.size:
            need = int(idx.max()) + 1
            if need > self.a.size:
                grow = np.zeros(need - self.a.size, self.a.dtype)
                self.a = np.concatenate([self.a, grow])
            self.a[idx] = np.asarray(vals).astype(self.a.dtype, copy=False)

    def mat(self):
        return self.a.reshape(-1, 1)


class _Row(_Col):
    """A(t) = v on a field that does not exist yet: a 1 x t row, zeros where nothing was assigned"""

    def __init__(self):
        super().__init__(0)

    def mat(self):
        return self.a.reshape(1, -1)


# ------------------------------------------------------------------------------------------- check_TTL_spacing
def check_ttl_spacing(behav, ttl_channels=("ttlIn1", "ttlIn2"), raw_sampling_rate=2000):
    """check_TTL_spacing.m: {channel: True / False / NaN}. behav: dict of arrays (a file path is loaded)."""
    if isinstance(behav, str):
        behav = load_mat(behav)
    out = OrderedDict()
    for ch in ttl_channels:
        x = vec(behav[ch]).astype(float)
        ts = vec(behav["timestamp"]).astype(float)
        nn = np.sum(~np.isnan(x))
        if nn == np.nansum(x):                                         # split/bin
            sp = np.diff(ts)
        elif mround(1 / mmode(np.diff(ts))) == raw_sampling_rate:      # raw
            on = find_pattern(x, 0, 1) + 1
            sp = np.diff(ts[on - 1])
        else:
            sp = np.zeros(0)
        if sp.size == 0:
            out[ch] = float("nan")
        else:
            sr = mround(1 / mmode(sp))
            ideal = 1 / sr
            margin = 1 / raw_sampling_rate
            with np.errstate(invalid="ignore"):
                out[ch] = bool(np.sum((sp > ideal + margin) | (sp < ideal - margin)) > 0)
    return out


# ------------------------------------------------------------------------------------------- split_and_bin
def split_and_bin(behav_path, centering="middle", splitThresh=250, virmenStartTTL=3, noNeural=0,
                  noNeural_Hz=50, ttlInField=("ttlIn1", "ttlIn2"), save_movie=1, ttlPerFrame=1,
                  out_dir=None, log=print, figure=True, behav=None, legacy_virmen_count=False):
    """[output, retry, alloutput] = split_and_bin_grid_behav_files(behavFilepath, ...)

    out_dir: folder for the movie files (default: beside behav_path). behav: the loaded file (load_mat), if
    the caller has it already. legacy_virmen_count: virmen '_count' fields as before the 11/9/26 edit (a 1 x n
    row, 0 in empty bins, absent if no bin had data) instead of an nFrames x 1 column (NaN in empty bins).
    Returns (output of the last movie, retry list, alloutput dict)."""
    # ---- load data & setup
    if not behav_path.endswith(".mat"):
        behav_path = behav_path + ".mat"
    stem = os.path.splitext(os.path.basename(behav_path))[0]
    out_dir = out_dir or os.path.dirname(behav_path)
    out_base = os.path.join(out_dir, stem)
    if behav is None:
        behav = load_mat(behav_path, log=log)
    behav = OrderedDict(behav)
    if str(centering)[:3] == "beginning"[:3]:
        centered = 0
    elif str(centering)[:3] == "middle"[:3]:
        centered = 1
    else:
        log("  NOTE: The variable 'centering' was not set to either")
        log("   'middle' or 'beginning'. This script will default ")
        log("   to 'middle'. Type \"help split_and_bin_grid_behav_files\"")
        log("   for more info.")
        centered = 1
    alloutput = OrderedDict()
    output = OrderedDict()
    if noNeural == 0:
        if "ttlIn_Scanbox" in behav and "ttlIn2" not in behav:
            behav["ttlIn2"] = behav["ttlIn_Scanbox"]
        if "ttlIn_Hamamatsu" in behav and "ttlIn1" not in behav:
            behav["ttlIn1"] = behav["ttlIn_Hamamatsu"]
    ttlInField = [ttlInField] if isinstance(ttlInField, str) else list(ttlInField)
    requested = list(ttlInField)
    tiSum = np.zeros(len(ttlInField))
    for i, f in enumerate(ttlInField):
        if f in behav and (isnumeric(behav[f]) or islogical(behav[f])):
            tiSum[i] = np.nansum(vec(behav[f]).astype(float))
    mx = tiSum.max() if tiSum.size else 0.0
    ttlInField = [f for f, s in zip(ttlInField, tiSum) if not (s <= 0 or s < mx / 100)]
    retry = [0] * len(ttlInField)

    # ---- parse apart movies
    if noNeural == 0:
        potential = ttlInField
        keep = [f in behav and np.sum(vec(behav[f]).astype(float)) > 0 for f in potential]
        if not any(keep):
            log("  NOTE: Sorry, there seems to be no TTL input.")
            log(f"   (looked for: {', '.join(requested)}; none has a signal) - file skipped.")
            return output, retry, alloutput
        which = [i for i, k in enumerate(keep) if k]
    else:
        potential = ["ttlIn000"]
        which = [0]
        t = np.zeros(np.shape(behav["ttlOut"]))
        tv = t.reshape(-1, order="F")
        step = int(mround(2000 / noNeural_Hz))
        tv[np.arange(2000, tv.size - 2000 + 1, step) - 1] = 1          # 2000:step:end-2000
        behav["ttlIn000"] = tv.reshape(t.shape, order="F")

    ts_all = vec(behav["timestamp"]).astype(float)
    for ti in range(len(which)):
        name = potential[which[ti]]
        ttlField = vec(behav[name]).astype(float) if vec(behav[name]).dtype == bool else vec(behav[name])
        nT = ttlField.size

        # ---- split into movies
        if np.sum(ttlField == 0) > np.sum(ttlField == 1):
            ttlInOn = find_pattern(ttlField, 0, 1) + 1
        else:
            ttlInOn = find_pattern(ttlField, 1, 0) + 1
        if not ttlInOn.size:
            raise MatlabError("Index exceeds the number of array elements. Index must not exceed 0.")
        ttlSpaces = np.concatenate([[1], np.diff(ttlInOn)])
        fs = mmean(np.diff(ts_all))
        gaps = np.flatnonzero(ttlSpaces > (splitThresh / 1000 / fs))          # 0-based into ttlInOn
        if gaps.size:
            movieStarts = np.concatenate([[ttlInOn[0]], ttlInOn[gaps]])
            movieEnds = np.concatenate([ttlInOn[gaps - 1], [ttlInOn[-1]]])
        else:
            movieStarts = ttlInOn[:1]
            movieEnds = ttlInOn[-1:]
        ignore = (movieEnds - movieStarts) == 0
        movieEnds = movieEnds[~ignore]
        movieStarts = movieStarts[~ignore]

        if noNeural == 0 and save_movie == 1 and figure:
            _boundary_figure(ttlField, movieStarts, movieEnds, f"{out_base}_{name}_movieBoundaries.png", log)

        nM = movieStarts.size
        buf = 100
        starti = np.maximum(movieStarts - buf, 1)
        endi = np.minimum(movieEnds + buf, nT)
        movieLengths = np.zeros(nM, np.int64)
        for m in range(nM):
            temp = ttlField[starti[m] - 1:endi[m]].astype(float)
            cnt = int(np.sum(np.diff(temp) == 1))
            movieLengths[m] = len(range(0, cnt, ttlPerFrame))

        # ---- output setup
        structfields = list(behav.keys())
        infoFields = [f for f in structfields if not isnumeric(behav[f])]
        dataFields = [f for f in structfields if isnumeric(behav[f])]
        has_virmen = "virmen" in behav
        if has_virmen:
            infoFields = [f for f in infoFields if f[:6] != "virmen"]
            vir = behav["virmen"]
            vrec = vir.ravel(order="F")[0]
            vfields = list(vir.dtype.names)
            counts = [mnumel(vrec[f]) for f in vfields]
            vcount = max(counts)
            virmenInfoFields = [f for f, c in zip(vfields, counts) if c < vcount]
            virmenDataFields = [f for f, c in zip(vfields, counts) if c == vcount]

        # ---- fill in output and save
        for m in range(nM):
            L = int(movieLengths[m])
            output = OrderedDict()
            for f in infoFields:
                output[f] = behav[f]
            for f in dataFields:
                output[f] = _Col(L)
            ttlIn = ttlField[starti[m] - 1:endi[m]].astype(float)
            frameOn = np.flatnonzero(np.diff(ttlIn) == 1) + 2                 # 1-based within the window
            frameOn = frameOn[::ttlPerFrame]
            avBin = mround(mmean(np.diff(frameOn)))
            fo = frameOn.astype(float)
            if centered == 1:
                bb = np.concatenate([fo, [fo[-1] + avBin]])
            else:
                md = mround((fo[:-1] + fo[1:]) / 2)
                bb = np.concatenate([[fo[0] - mround(avBin / 2)], md, [fo[-1] + mround(avBin / 2)]])
            with np.errstate(invalid="ignore"):
                bb = bb[bb <= ttlIn.size]
            bb = np.unique(bb)
            if bb.size and bb[0] < 1:
                raise MatlabError("Index in position 1 is invalid. Array indices must be positive integers.")
            bb = bb.astype(np.int64)
            nb = bb.size - 1

            dataNoTs = [f for f in dataFields if "timestamp" not in f]
            this_ts = ts_all[starti[m] - 1:endi[m]]
            if nb > 0:
                output["timestamp"].put(np.arange(nb), this_ts[bb[:-1] - 1])
            starts = bb[:-1] - 1                                                # 0-based within the window
            ends = bb[1:] - 1
            for f in dataNoTs:
                full = vec(behav[f])
                if full.size < endi[m]:
                    raise MatlabError(f"Index exceeds the number of array elements ({f}).")
                x = full[starti[m] - 1:endi[m]]
                b = isbin(x)
                if nb <= 0:
                    continue
                if b:
                    output[f].put(np.arange(nb), _seg_reduce(x, starts, ends, "max"))
                    cnt = _seg_reduce(x, starts, ends, "sum")
                    ck = f + "_count"
                    if ck not in output:
                        output[ck] = _Col(0, 0, np.float64 if x.dtype.kind == "f" else x.dtype)
                    elif not isinstance(output[ck], _Col):
                        raise MatlabError(f"cannot assign to {ck}")
                    output[ck].put(np.arange(nb), cnt)
                else:
                    output[f].put(np.arange(nb), _seg_reduce(x, starts, ends, "mean"))

            # check for suspicious TTL spacing
            chk = check_ttl_spacing({name: output[name].a, "timestamp": output["timestamp"].a},
                                    ttl_channels=(name,))
            if chk[name] is True:
                output["check_ttl_spacing"] = np.array([[True]])
                log("  ALERT: you may need to double check the timing of")
                log(f"   the TTLs in {name}. See:")
                log("    - check_TTL_spacing.m")
                log("    - handle_erroneous_TTLs.m")
                log("   This has also been noted in the output field")
                log("   check_ttl_spacing, which has been set to TRUE.")
            else:
                output["check_ttl_spacing"] = np.array([[False]])

            # virmen data
            if has_virmen:
                on = diff_eq1(behav["ttlOut"])
                if virmenStartTTL > on.size:
                    raise MatlabError(f"Index exceeds the number of array elements. Index must not exceed "
                                      f"{on.size}. (virmenStartTTL = {virmenStartTTL})")
                behavTTLoffset = ts_all[on[virmenStartTTL - 1] - 1]
                vphase = vec(vrec["phase"]).astype(float)
                von = diff_eq1(vphase == 1)
                vts_all = vec(vrec["timestamp"]).astype(float)
                if not von.size:
                    raise MatlabError("Index exceeds the number of array elements (virmen phase 1).")
                virmenTTLoffset = vts_all[von[0] - 1]

                vinfo = np.empty((1, 1), dtype=[(f, object) for f in virmenInfoFields])
                for f in virmenInfoFields:
                    vinfo[0, 0][f] = vrec[f]
                output["virmenInfo"] = vinfo
                for f in virmenDataFields:
                    output["virmen_" + f] = _Col(L)
                timestamps = ts_all[starti[m] - 1:endi[m]] - behavTTLoffset
                ttlTs = timestamps[frameOn - 1]
                avT = mmean(np.diff(ttlTs))
                if centered == 1:
                    tbb = np.concatenate([ttlTs, [ttlTs[-1] + avT]])
                else:
                    tmd = (ttlTs[:-1] + ttlTs[1:]) / 2
                    tbb = np.concatenate([[ttlTs[0] - avT / 2], tmd, [ttlTs[-1] + mround(avT / 2)]])
                rel = vts_all - virmenTTLoffset
                with np.errstate(invalid="ignore"):
                    a = np.flatnonzero(rel >= ts_all[starti[m] - 1] - behavTTLoffset)
                    z = np.flatnonzero(rel <= ts_all[endi[m] - 1] - behavTTLoffset)
                if not a.size or not z.size:
                    raise MatlabError("virmen_starti / virmen_endi empty: no virmen data in this movie")
                v0, v1 = int(a[0]) + 1, int(z[-1]) + 1                         # 1-based, inclusive
                vts = vts_all[v0 - 1:v1] - virmenTTLoffset
                vbb = _first_geq(vts, tbb)                                     # 1-based
                nF = frameOn.size
                s_ = vbb[:nF] - 1
                e_ = vbb[1:nF + 1] - 1
                for f in virmenDataFields:
                    whole = vec(vrec[f])
                    thisF = whole[v0 - 1:v1]
                    b = isbin(whole)
                    if b and not legacy_virmen_count:
                        output["virmen_" + f + "_count"] = _Col(L)
                    if b:
                        mx_, ok = _per_seg(thisF, s_, e_, "max")
                        sm_, _ = _per_seg(thisF, s_, e_, "sum")
                        idx = np.flatnonzero(ok)
                        output["virmen_" + f].put(idx, mx_[ok])
                        if legacy_virmen_count and idx.size and "virmen_" + f + "_count" not in output:
                            output["virmen_" + f + "_count"] = _Row()
                        if "virmen_" + f + "_count" in output:
                            output["virmen_" + f + "_count"].put(idx, sm_[ok])
                    else:
                        mn_, ok = _per_seg(thisF, s_, e_, "mean")
                        output["virmen_" + f].put(np.flatnonzero(ok), mn_[ok])

                # compare the reward signal with virmen phase 3
                if "reward" not in output or "virmen_phase" not in output:
                    raise MatlabError("Unrecognized field name \"reward\" / \"virmen_phase\".")
                tsv = output["timestamp"].a
                rwd = output["reward"].a
                with np.errstate(invalid="ignore"):
                    rew = np.concatenate([[0.0], np.diff((rwd > 0).astype(float))]) == 1
                    ph3 = (np.ceil(output["virmen_phase"].a) == 3).astype(float)
                ph3 = np.concatenate([[0.0], np.diff(ph3)]) == 1
                if rew.size > tsv.size or ph3.size > tsv.size:
                    raise MatlabError("The logical indices contain a true value outside of the array bounds.")
                rt = tsv[np.flatnonzero(rew)]
                vt = tsv[np.flatnonzero(ph3)]
                if vt.size < rt.size:
                    dt = np.abs(vt[:, None] - rt[None, :])
                else:
                    dt = np.abs(rt[:, None] - vt[None, :])
                if dt.size:
                    with np.errstate(invalid="ignore"), warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        dt_mean = float(np.mean(np.nanmin(dt, axis=1)))
                    if dt_mean > 0.1:
                        retry[ti] = 1
                        log("  *** ALERT: output saved, but misalignment likely.")
                        log("   Check the alignment, and if needed, try changing")
                        log("   'virmenStartTTL' and run again.")
                        log("   Suggestion: first try increasing it by 1.")

            final = OrderedDict((k, v.mat() if isinstance(v, _Col) else v) for k, v in output.items())
            output = final
            if save_movie == 1:
                save_mat(f"{out_base}_{name}_movie{m + 1}.mat", final)
            else:
                alloutput[f"{name}_movie{m + 1}"] = final
    return output, retry, alloutput


def _first_geq(v, bounds):
    """for every bound b: first (1-based) index with v >= b, else numel(v)"""
    n = v.size
    out = np.full(bounds.size, n, np.int64)
    if n and not np.isnan(v).any() and np.all(np.diff(v) >= 0):
        i = np.searchsorted(v, bounds, side="left")
        with np.errstate(invalid="ignore"):
            ok = (i < n) & ~np.isnan(bounds)
        out[ok] = i[ok] + 1
        return out
    for k, b in enumerate(bounds):
        with np.errstate(invalid="ignore"):
            hit = np.flatnonzero(v >= b)
        if hit.size:
            out[k] = hit[0] + 1
    return out


def _boundary_figure(ttl, starts, ends, path, log):
    """the 'movie boundaries' figure (MATLAB saves it as .fig; here a .png)"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(14, 4))
        x = np.arange(1, ttl.size + 1)
        step = max(1, ttl.size // 400000)                    # keeps every bout visible, file small
        if step > 1:                                         # max per block: no TTL bout is lost
            n = (ttl.size // step) * step
            y = ttl[:n].reshape(-1, step).max(1)
            ax.plot(x[:n:step], y, lw=0.5)
        else:
            ax.plot(x, ttl, lw=0.5)
        for s, e in zip(starts, ends):
            ax.plot([e, e], [0, 1], "r", lw=2)
            ax.plot([s, s], [0, 1], "g", lw=2)
        ax.set_title("movie boundaries")
        fig.tight_layout()
        fig.savefig(path, dpi=100)
        plt.close(fig)
    except Exception as e:                                   # a figure never stops the split
        log(f"  ! movie boundary figure failed: {e}")
