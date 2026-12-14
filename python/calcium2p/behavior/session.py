"""Organise a day of recordings and align the behavior to the movie (ports of sbx_method.m):

find_recordings(date_dir, cfg)   sbx_method.findRecordings: sessions (rid, name, segments, behavior file,
                                 reference), references, z stacks
split_movies(behav_file, field)  sbx_method.splitMovies: <behav>_<field>_movie#.mat, by number
match_movies(n_beh, n_sbx)       sbx_method.matchMovies: order-keeping pairing, minimal |frame difference|
group_segments(infos, ...)        segments that can share one movie (frame size, rate, zoom, stage position)
concat_behavior(movies, n_used, match)  sbx_method.concatBehavior -> the concatenatedBehavior struct
"""
from __future__ import annotations

import os
import re

import numpy as np

from ..io import sbx as sbxio
from ..io.mat import load_mat
from .split_bin import isnumeric, mnumel


# ------------------------------------------------------------------------------------------- listing
def _dir(folder, ext):
    """dir(fullfile(folder, '*<ext>')) names, in the order Windows (NTFS) lists them"""
    try:
        names = [n for n in os.listdir(folder) if n.lower().endswith(ext) and os.path.isfile(os.path.join(folder, n))]
    except FileNotFoundError:
        return []
    return sorted(names, key=lambda s: s.upper())


def list_matching(folder, ext, regex):
    """files matching '*<ext>' whose names match regex (searched, not anchored); tokens = groups"""
    names, toks, other = [], [], []
    for n in _dir(folder, ext):
        m = re.search(regex, n)
        if m:
            names.append(n)
            toks.append(list(m.groups()))
        else:
            other.append(n)
    return names, toks, other


def has_key(names, keys):
    """contains(names, keys, 'IgnoreCase', true); all True if keys is empty"""
    keys = [keys] if isinstance(keys, str) else list(keys or [])
    if not keys:
        return [True] * len(names)
    return [any(k.lower() in n.lower() for k in keys) for n in names]


# ------------------------------------------------------------------------------------------- findRecordings
def find_recordings(date_dir, cfg, log=print):
    rid_pos = cfg.rid_position
    seg_pos = 3 - rid_pos
    ref_re = "^" + cfg.refid.replace("d", r"\d") + "$"

    all_sbx, tok, other = list_matching(date_dir, ".sbx", r"(\d{3})_(\d{3})\.sbx$")
    if other:
        log(f"  ! ignoring .sbx files not ending in ddd_ddd: {', '.join(other)}")
    keep = has_key(all_sbx, cfg.recording_tag)
    if not all(keep):
        log(f"  ! ignoring .sbx files without keyword {'/'.join(cfg.recording_tag)}: "
            f"{', '.join(n for n, k in zip(all_sbx, keep) if not k)}")
    names = [n for n, k in zip(all_sbx, keep) if k]
    tok = [t for t, k in zip(tok, keep) if k]
    has_mat = [os.path.isfile(os.path.join(date_dir, n[:-4] + ".mat")) for n in names]
    if not all(has_mat):
        log(f"Warning: Ignoring .sbx without accompanying .mat in {date_dir}: "
            f"{', '.join(n for n, h in zip(names, has_mat) if not h)}")
        names = [n for n, h in zip(names, has_mat) if h]
        tok = [t for t, h in zip(tok, has_mat) if h]
    if not names:
        raise RuntimeError(f"No .sbx files ending in ddd_ddd (with keyword {'/'.join(cfg.recording_tag)}) in {date_dir}")
    order = sorted(range(len(names)), key=lambda i: (int(tok[i][rid_pos - 1]), int(tok[i][seg_pos - 1])))
    tok = [tok[i] for i in order]
    rids = [t[rid_pos - 1] for t in tok]
    bases = [os.path.join(date_dir, names[i][:-4]) for i in order]
    is_ref = [re.search(ref_re, f"{t[0]}_{t[1]}") is not None for t in tok]

    is_stack = [False] * len(rids)
    zstacks = []
    zc = cfg.zstack_cfg or {}
    if zc.get("enable"):
        is_stack, zstacks = _find_zstacks(bases, rids, is_ref, cfg, log)

    # behavior files: <anything>_<rid>_<yyyy.mm.dd>_<HH.MM.SS>.mat (not an .sbx info .mat)
    mnames, btok, _ = list_matching(date_dir, ".mat", r"_(\d{3})_(\d{4}\.\d{2}\.\d{2})_\d{2}\.\d{2}\.\d{2}\.mat$")
    sbx_stems = {n[:-4] for n in all_sbx}
    is_beh = [k and n[:-4] not in sbx_stems for n, k in zip(mnames, has_key(mnames, cfg.behav_tag))]
    mnames = [n for n, b in zip(mnames, is_beh) if b]
    btok = [t for t, b in zip(btok, is_beh) if b]

    # references, one per rid; ref_field_MC.tif, or _rec<rid> if several
    ref_rids, ref = [], []
    for b, r, isr in zip(bases, rids, is_ref):
        if isr and r not in ref_rids:
            ref_rids.append(r)
            ref.append(b)
    if sum(is_ref) > len(ref):
        log("  ! several reference files share a rid; using the first of each")
    ref_tif = ["ref_field_MC.tif"] * len(ref)
    if len(ref) > 1:
        ref_tif = [f"ref_field_MC_rec{r}.tif" for r in ref_rids]

    sessions = []
    sess_rids = sorted({r for r, isr, st in zip(rids, is_ref, is_stack) if not isr and not st})
    if not sess_rids:
        log("  ! only reference recording(s) in this folder, no session to process")
    for rid in sess_rids:
        cand = [i for i, t in enumerate(btok) if t[0] == rid]
        if len(cand) > 1:
            lens = [len(mnames[i]) for i in cand]
            pick = cand[int(np.argmin(lens))]
            log(f"  ! rid {rid}: behavior files {', '.join(mnames[i] for i in cand)}; using {mnames[pick]}")
            cand = [pick]
        if not cand:
            log(f"  ! rid {rid}: no behavior .mat with this rid (keyword {'/'.join(cfg.behav_tag)}), skipping")
            continue
        mname = mnames[cand[0]]
        segs = mname.split("_")
        stem = "_".join(segs[:segs.index(rid)])
        rt, rs = "", ""
        k = ref_rids.index(rid) if rid in ref_rids else None
        if k is None and len(ref_rids) == 1:
            k = 0
            log(f"  o rid {rid}: no own reference; using the only one (rid {ref_rids[0]})")
        elif k is None and ref_rids:
            k = int(np.argmin([abs(int(r) - int(rid)) for r in ref_rids]))
            log(f"  ! rid {rid}: no own reference; using the nearest (rid {ref_rids[k]})")
        if k is not None:
            rt, rs = ref_tif[k], ref[k]
        sessions.append(dict(rid=rid, name=f"{stem}_rec{rid}",
                             sbx=[b for b, r, isr, st in zip(bases, rids, is_ref, is_stack)
                                  if r == rid and not isr and not st],
                             behavFile=os.path.join(date_dir, mname), refTif=rt, refSbx=rs))
    for z in zstacks:
        s = next((s for s in sessions if s["rid"] == z["rid"]), None)
        z["dir"] = s["name"] if s else f"zstack_rec{z['rid']}"
    log(f"  found {len(sessions)} session(s), {len(ref)} reference file(s), {len(zstacks)} z stack(s)")
    return dict(ref=ref, refTif=ref_tif, sessions=sessions, zstacks=zstacks)


def _find_zstacks(bases, rids, is_ref, cfg, log):
    """the last two non-reference segments of every rid are its red and green z stacks (findZstacks)"""
    z = cfg.zstack_cfg
    is_stack = [False] * len(rids)
    zs = []
    chan = {"red": cfg.ref_channel, "green": cfg.func_channel}
    for rid in sorted(set(rids)):
        idx = [i for i, (r, isr) in enumerate(zip(rids, is_ref)) if r == rid and not isr]
        if len(idx) < 2:
            log(f"  ! rid {rid}: fewer than 2 non-reference segments, no z stack")
            continue
        idx = idx[-2:]
        infs = [sbxio.info(bases[i]) for i in idx]
        nm = [os.path.basename(bases[i]) for i in idx]
        nfr = [i.nFramesDisk for i in infs]
        if any(n > z["maxFrames"] for n in nfr):
            log(f"  ! rid {rid}: last two segments ({', '.join(nm)}) have {nfr} frames (> zstack.maxFrames = "
                f"{z['maxFrames']}); kept as session segments, no z stack")
            continue
        has_red = [chan["red"] in i.chs for i in infs]
        if has_red[0] != has_red[1]:
            color = ["red" if h else "green" for h in has_red]
        else:
            color = list(z["order"])
        for i in idx:
            is_stack[i] = True
        for k in range(2):
            ch = chan[color[k]]
            if ch not in infs[k].chs:
                log(f"  ! {nm[k]}: taken as the {color[k]} z stack but channel {ch} was not saved "
                    f"(channels {infs[k].chs}); skipped")
                continue
            zs.append(dict(rid=rid, sbx=bases[idx[k]], color=color[k], channel=ch, dir=""))
            log(f"  o rid {rid}: {nm[k]} = {color[k]} z stack (channel {ch}, {nfr[k]} frames)")
    return is_stack, zs


# ------------------------------------------------------------------------------------------- movies
def split_movies(behav_file, ttl_field):
    """<behav>_<ttl_field>_movie<#>.mat beside behav_file, sorted by number"""
    fd, fb = os.path.split(behav_file)
    fb = os.path.splitext(fb)[0]
    stem = f"{fb}_{ttl_field}_movie"
    rx = "^" + re.escape(stem) + r"(\d+)\.mat$"
    hits = []
    for n in _dir(fd, ".mat"):
        m = re.match(rx, n)
        if m:
            hits.append((int(m.group(1)), n))
    hits.sort(key=lambda t: t[0])
    return [os.path.join(fd, n) for _, n in hits]


def match_movies(n_beh, n_sbx):
    """[iM, iS] (0-based): movie iM[k] <-> segment iS[k]; order kept, all of the shorter list paired,
    total |frame difference| minimal (dynamic programming, as sbx_method.matchMovies)"""
    n_beh = list(map(float, n_beh))
    n_sbx = list(map(float, n_sbx))
    swap = len(n_beh) > len(n_sbx)
    a, b = (n_sbx, n_beh) if swap else (n_beh, n_sbx)
    K, L = len(a), len(b)
    D = np.full((K + 1, L + 1), np.inf)
    D[0, :] = 0
    for i in range(1, K + 1):
        for j in range(i, L + 1):
            D[i, j] = min(D[i, j - 1], D[i - 1, j - 1] + abs(a[i - 1] - b[j - 1]))
    ib = [0] * K
    i, j = K, L
    while i > 0:
        if j > i and D[i, j] == D[i, j - 1]:
            j -= 1
        else:
            ib[i - 1] = j
            i -= 1
            j -= 1
    if swap:
        return [x - 1 for x in ib], list(range(K))
    return list(range(K)), [x - 1 for x in ib]


# ------------------------------------------------------------------------------------------- formats
def _close(a, b, tol):
    """|a - b| <= tol; unknown (NaN) values never separate two segments"""
    d = abs(a - b)
    return not d > tol


def same_format(a, b):
    """frame size, frame rate (2%) and zoom agree: the two recordings can be joined pixel by pixel"""
    return (a.rows == b.rows and a.cols == b.cols and _close(a.fps, b.fps, 0.02 * max(a.fps, b.fps))
            and _close(a.zoom, b.zoom, 0))


def same_field(a, b, tol_um):
    """stage positions within tol_um of each other, in xy and in z"""
    return _close(np.hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]), 0, tol_um) and _close(a.pos[2], b.pos[2], tol_um)


def group_segments(infos, split_positions=False, tol_um=5.0):
    """lists of segment numbers (0-based, in recording order) that can share one movie. Every segment is
    compared with the first one of each group, so a slow drift cannot chain two fields together."""
    groups = []
    for k, i in enumerate(infos):
        for g in groups:
            f = infos[g[0]]
            if same_format(i, f) and (not split_positions or same_field(i, f, tol_um)):
                g.append(k)
                break
        else:
            groups.append([k])
    return groups


def group_names(name, infos, groups, seg_labels, split_positions=False):
    """session name per group: unchanged if there is one group, else + _<rows>x<cols>_<rate>Hz, + _zoom<n>
    where only the zoom differs, + _seg<labels> where the stage position separates them"""
    if len(groups) == 1:
        return [name]
    first = [infos[g[0]] for g in groups]
    base = [f"{name}_{i.rows}x{i.cols}" + (f"_{i.fps:.0f}Hz" if np.isfinite(i.fps) else "") for i in first]
    out = [b + (f"_zoom{i.zoom:g}" if any(c == b and not _close(j.zoom, i.zoom, 0) for c, j in zip(base, first)) else "")
           for b, i in zip(base, first)]
    if split_positions or len(set(out)) < len(out):
        out = [o + "_seg" + "+".join(seg_labels[k] for k in g) for o, g in zip(out, groups)]
    return out


# ------------------------------------------------------------------------------------------- concatBehavior
def _isvector(v):
    a = np.asarray(v)
    return a.ndim == 2 and (a.shape[0] == 1 or a.shape[1] == 1)


def concat_behavior(movies, n_used, match):
    """concatenatedBehavior: per-frame fields of the split movies (first frame dropped, trimmed / padded with
    the last value to n_used), stacked; other fields from the first movie; segment, frameInSbx, segmentInfo
    (= match + check_ttl_spacing), ignoreTrialActual. match: struct array (numpy structured, 1 x nSeg)."""
    n_used = [int(n) for n in np.ravel(n_used)]
    nSeg = len(movies)
    segs = [load_mat(m) for m in movies]

    def per_frame(B, f):
        v = B[f]
        return ((isinstance(v, np.ndarray) and (isnumeric(v) or v.dtype == bool)) and _isvector(v)
                and mnumel(v) == mnumel(B["timestamp"]))

    pf = [[f for f in B if per_frame(B, f)] for B in segs]
    allPF = []
    for p in pf:
        for f in p:
            if f not in allPF:
                allPF.append(f)
    fields = {}
    excl = set(allPF) | {"check_ttl_spacing"}
    for f in segs[0]:
        if f not in excl and f not in fields:
            fields[f] = segs[0][f]
    for f in allPF:
        parts = []
        for s in range(nSeg):
            v = np.zeros(0)
            if f in pf[s]:
                v = np.asarray(segs[s][f]).ravel(order="F")[1:].astype(np.float64)
            if v.size == 0:
                parts.append(np.full(n_used[s], np.nan))
            else:
                parts.append(v[np.minimum(np.arange(n_used[s]), v.size - 1)])
        fields[f] = np.concatenate(parts).reshape(-1, 1)
    fields["segment"] = np.repeat(np.arange(1, nSeg + 1, dtype=float), n_used).reshape(-1, 1)
    fields["frameInSbx"] = np.concatenate([np.arange(1, n + 1, dtype=float) for n in n_used]).reshape(-1, 1)

    # segmentInfo = match with check_ttl_spacing ([] where the movie has none)
    names = list(match.dtype.names)
    if "check_ttl_spacing" not in names:
        names.append("check_ttl_spacing")
    si = np.empty(match.shape, dtype=[(n, object) for n in names])
    for k, idx in enumerate(_findex(match.shape)):
        for n in match.dtype.names:
            si[idx][n] = match[idx][n]
        B = segs[k]
        si[idx]["check_ttl_spacing"] = B["check_ttl_spacing"] if "check_ttl_spacing" in B else np.zeros((0, 0))
    fields["segmentInfo"] = si
    if "virmen_trial" in fields:
        vt = fields["virmen_trial"].ravel()
        sg = fields["segment"].ravel()
        ign = []
        for s in range(1, nSeg + 1):
            v = vt[(sg == s) & ~np.isnan(vt)]
            if v.size:
                ign += [v[0], v[-1]]
        fields["ignoreTrialActual"] = np.unique(ign).reshape(1, -1) if ign else np.zeros((0, 0))
    st = np.empty((1, 1), dtype=[(k, object) for k in fields])
    for k, v in fields.items():
        st[0, 0][k] = v
    return st


def _findex(shape):
    return [tuple(int(i) for i in np.unravel_index(k, shape, order="F")) for k in range(int(np.prod(shape)))]
