"""The 2p batch: Python port of batch_2p_Calcium.m, chained to cell identification.

Per date folder (as MATLAB):
  1. find recordings (sessions = rid with segments, references ddd_000, z stacks)
  2. per session: split & bin behavior -> match movies to .sbx segments -> segments of another frame size,
     rate or zoom (or stage position, cfg.split_positions) become sessions of their own -> segment projections ->
     motion correction (suite2p; ConcatenatedMovie_MC.tif + suite2p\\plane0\\data.bin + _shifts.mat) ->
     output_behaviorConcat.mat
  3. references (red), cropped to their session's output rectangle; reference -> session registration
  4. file_locations.mat, matchedBeh_Tif_info.mat
  5. optional: run_suite2p_on_MC + celltype on the date's sessions
Steps 1-2 up to the motion correction (behavior, matching, projections: CPU / disk) of the NEXT date run in a
background thread while the current date is motion-corrected; their messages are printed when that date
starts. Outputs that exist are skipped unless cfg.overwrite (motion corrections also when their settings
fingerprint changed, see manifest.py). A failure is reported and the batch goes on with the next item.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
import shutil
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np

from .. import manifest
from ..behavior.session import (concat_behavior, find_recordings, group_names, group_segments, match_movies,
                                same_field, same_format, split_movies)
from ..behavior.split_bin import split_and_bin
from ..io import sbx as sbxio
from ..io.mat import cell, load_mat, save_mat, struct_array
from ..motion.bidi import bidi_summary
from ..reference import crop_out, read_shifts, register_reference
from ..utils import Log, name_of, now_str, same_path, shifts_file

MC_TIF = "ConcatenatedMovie_MC.tif"
SESSION_INFO = "session_info.json"          # frame rate, size, zoom, stage position and segments of the movie


class Buffer:
    """log that keeps the lines (background preparation), replayed later"""

    def __init__(self):
        self.lines = []

    def __call__(self, msg=""):
        self.lines.extend(str(msg).split("\n"))


class Timer:
    def __init__(self):
        self.rows = []

    def add(self, date, item, step, sec):
        self.rows.append((date, item, step, round(sec, 1)))

    def write(self, path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["date", "item", "step", "seconds"])
            w.writerows(self.rows)


def should_run(enabled, done, cfg, label, log):
    """shouldRun: on and (overwrite or not done); done = bool or list of files that must all exist"""
    if isinstance(done, (list, tuple)):
        done = all(os.path.isfile(p) for p in done)
    run = enabled and (cfg.overwrite or not done)
    if run:
        log(f"  o {label}")
    elif enabled:
        log(f"  o {label}: already done, skipping")
    return run


def attempt(fn, log):
    """('ok', result) or ('FAILED: msg', None)"""
    try:
        return "ok", fn()
    except Exception as e:
        log(f"  ! ERROR: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        return f"FAILED: {e}", None


def out_dir_for(date_dir, cfg):
    """outDirFor: cfg.out_dir + the path below cfg.root_dir; the raw folder if out_dir is empty"""
    if not cfg.out_dir:
        return date_dir
    root = str(cfg.root_dir).rstrip("\\/")
    if same_path(date_dir, root):
        rel = ""
    elif date_dir.lower().replace("/", "\\").startswith(root.lower().replace("/", "\\") + "\\"):
        rel = date_dir[len(root) + 1:]
    else:
        raise ValueError(f"{date_dir} is not below root_dir {cfg.root_dir}: cannot place it under out_dir.")
    out = os.path.join(cfg.out_dir, rel)
    return date_dir if same_path(out, date_dir) else out


def find_date_dirs(cfg, log):
    if cfg.mouse_list and cfg.date_list:
        dirs = [os.path.join(cfg.root_dir, m, d) for d in cfg.date_list for m in cfg.mouse_list]
        miss = [d for d in dirs if not os.path.isdir(d)]
        if miss:
            log(f"! date folder(s) not found, skipping: {', '.join(miss)}")
        dirs = [d for d in dirs if os.path.isdir(d)]
    else:
        roots = [os.path.join(cfg.root_dir, m) for m in cfg.mouse_list] if cfg.mouse_list else [cfg.root_dir]
        dirs = []
        for r in roots:
            hit = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(r, "**", "*.sbx"), recursive=True)})
            log(f"{r}: {len(hit)} folder(s) with .sbx files")
            dirs += [h for h in hit if h not in dirs]
        if cfg.date_list:
            dirs = [d for d in dirs if os.path.basename(d) in cfg.date_list]
    if cfg.exclude_list and dirs:
        root = str(cfg.root_dir).rstrip("\\/").lower()
        rel = [d.lower()[len(root):].lstrip("\\/") if d.lower().startswith(root) else d.lower() for d in dirs]
        ex = [e.lower().strip("\\/") for e in cfg.exclude_list]
        isx = [any(r == e or r.startswith(e + "\\") or r.startswith(e + "/") for e in ex) for r in rel]
        if any(isx):
            log(f"Excluded {sum(isx)} folder(s): {', '.join(d for d, x in zip(dirs, isx) if x)}")
        dirs = [d for d, x in zip(dirs, isx) if not x]
    if not dirs:
        log(f"Warning: No folders with .sbx files found under {cfg.root_dir}.")
    return dirs


# ------------------------------------------------------------------------------------------- preparation
def prepare_date(date_dir, cfg):
    """behavior, matching and raw projections of every session of a date (no GPU); log is buffered"""
    log = Buffer()
    t = {}
    P = dict(date_dir=date_dir, log=log, sessions=[], status="ok", timing=t)
    st, recs = attempt(lambda: find_recordings(date_dir, cfg, log), log)
    if st == "ok":
        st, out = attempt(lambda: out_dir_for(date_dir, cfg), log)
    if st != "ok":
        P["status"] = st
        return P
    P["recs"], P["out"] = recs, out
    os.makedirs(out, exist_ok=True)
    if cfg.export_tifs:
        allsbx = recs["ref"] + [s for ss in recs["sessions"] for s in ss["sbx"]] + [z["sbx"] for z in recs["zstacks"]]
        for s in allsbx:
            st, _ = attempt(lambda: sbxio.to_tif(s, crop=cfg.crop, outDir=os.path.join(out, "raw_tifs"),
                                                 overwrite=cfg.overwrite, log=log), log)
            if st != "ok":
                P["sessions"].append(dict(name=f"tif {name_of(s)}", status=st, prep_only=True))
    for sess in recs["sessions"]:
        log(f"\n--- session {sess['name']} (rid {sess['rid']}, {len(sess['sbx'])} segment(s)) ---")
        t0 = time.time()
        st, rr = attempt(lambda: prepare_session(out, sess, cfg, log), log)
        rr = rr or [dict(sess=sess)]
        for k, r in enumerate(rr):                       # several if the segments were split
            r.update(name=r["sess"]["name"], status=st, prep_sec=time.time() - t0 if k == 0 else 0)
            P["sessions"].append(r)
    # the sessions as split: the references take their output rectangle from these
    P["recs"] = dict(recs, sessions=[r["sess"] for r in P["sessions"] if not r.get("prep_only")])
    return P


def prepare_session(out, sess, cfg, log):
    """split & bin the behavior, match it to the segments (all segments of the rid together: they share one
    behavior file), then one record per group of segments that can share a movie (split_session)"""
    sess = dict(sess)
    behav = sess["behavFile"]
    if not same_path(os.path.dirname(behav), out):
        local = os.path.join(out, os.path.basename(behav))
        if cfg.copy_behavior:
            if not os.path.isfile(local) or os.path.getsize(local) != os.path.getsize(behav):
                log(f"  o copying behavior file to {out}")
                shutil.copyfile(behav, local)
            behav = local
    movie_key = os.path.join(out, os.path.basename(behav))       # the movies are written to the output folder
    nSeg = len(sess["sbx"])

    movies = split_movies(movie_key, cfg.ttl_field)
    if should_run(cfg.split_behavior, len(movies) == nSeg, cfg, "split & bin behavior", log):
        _, retry, _ = split_and_bin(behav, out_dir=out, log=log, **cfg.split_args)
        if any(np.ravel(retry)):
            log("  ! split_and_bin flagged a likely virmen misalignment; check 'virmenStartTTL' in split_args")
        movies = split_movies(movie_key, cfg.ttl_field)

    nSbx = [sbxio.info(f).nFramesDisk for f in sess["sbx"]]
    nBeh = [int(np.size(load_mat(m, ["timestamp"])["timestamp"])) for m in movies]
    log("  segment  sbx frames  behavior frames")
    for k in range(max(nSeg, len(movies))):
        log(f"  {k + 1:7d}  {nSbx[k] if k < nSeg else '-':>10}  {nBeh[k] if k < len(movies) else '-':>15}")
    if len(movies) != nSeg:
        log(f"Warning: {len(movies)} behavior movie(s) (TTL bouts) but {nSeg} sbx segment(s); matching existing movies...")
        iM, iS = match_movies(nBeh, nSbx)
        for a, b in zip(iM, iS):
            log(f"    movie{a + 1} ({nBeh[a]} fr) -> {name_of(sess['sbx'][b])} ({nSbx[b]} fr)")
        if nSeg > len(iS):
            log(f"  ! sbx without behavior, left out: "
                f"{', '.join(name_of(sess['sbx'][k]) for k in range(nSeg) if k not in iS)}")
        if len(movies) > len(iM):
            log(f"  ! behavior movies without sbx, ignored: "
                f"{', '.join(name_of(movies[k]) for k in range(len(movies)) if k not in iM)}")
        movies = [movies[k] for k in iM]
        nBeh = [nBeh[k] for k in iM]
        sess["sbx"] = [sess["sbx"][k] for k in iS]
        nSbx = [nSbx[k] for k in iS]
    frameDiff = [b - s for b, s in zip(nBeh, nSbx)]
    big = [k + 1 for k, d in enumerate(frameDiff) if abs(d) > cfg.max_frame_mismatch]
    if big:
        raise ValueError(f"Behavior and sbx frame counts differ by more than {cfg.max_frame_mismatch} in "
                         f"segment(s) {big}.")
    return [session_record(out, s, behav, [movies[k] for k in g], [nSbx[k] for k in g], [nBeh[k] for k in g], cfg, log)
            for s, g in split_session(sess, cfg, log)]


def split_session(sess, cfg, log):
    """[(session, segment numbers)]: the session itself, or one per frame size / rate / zoom (and stage
    position with cfg.split_positions). A reference of another format is dropped from the parts it cannot fit."""
    infos = [sbxio.info(f) for f in sess["sbx"]]
    groups = group_segments(infos, cfg.split_positions, cfg.position_tol_um)
    labels = []
    for f in sess["sbx"]:
        m = re.search(r"(\d{3})_(\d{3})$", name_of(f))
        labels.append(m.group(3 - cfg.rid_position) if m else name_of(f))
    if not cfg.split_positions:
        for g in groups:
            moved = [labels[k] for k in g if not same_field(infos[k], infos[g[0]], cfg.position_tol_um)]
            if moved:
                log(f"  ! the stage moved more than {cfg.position_tol_um:g} um between segment {labels[g[0]]} and "
                    f"{', '.join(moved)}: if these are different fields, set split_positions=True")
    names = group_names(sess["name"], infos, groups, labels, cfg.split_positions)
    parts = []
    if len(groups) > 1:
        log(f"  o segments differ in frame size, frame rate{', zoom or stage position' if cfg.split_positions else ' or zoom'}"
            f": split into {len(groups)} sessions")
    for g, n in zip(groups, names):
        i = infos[g[0]]
        s = dict(sess, name=n, sbx=[sess["sbx"][k] for k in g], fps=i.fps,
                 format=dict(fps=i.fps, rows=i.rows, cols=i.cols, zoom=i.zoom, stage_um=list(i.pos)))
        if len(groups) > 1:
            log(f"    {n}: segment(s) {', '.join(labels[k] for k in g)} ({i.rows} x {i.cols}, {i.fps:.2f} Hz, "
                f"channels {i.chs}, stage [{' '.join(f'{v:.0f}' for v in i.pos)}] um)")
            if s["refSbx"] and not same_format_size(sbxio.info(s["refSbx"]), i):
                log(f"      ! the reference {name_of(s['refSbx'])} has another frame size or zoom: not used here")
                s.update(refTif="", refSbx="")
        parts.append((s, g))
    return parts


def same_format_size(a, b):
    """frame size and zoom agree (a reference may have another frame rate)"""
    return same_format(sbxio.SbxInfo(a, fps=b.fps), b)


def session_record(out, sess, behav, movies, nSbx, nBeh, cfg, log):
    """folder, matching table and segment projections of one session"""
    sess_dir = os.path.join(out, sess["name"])
    os.makedirs(sess_dir, exist_ok=True)
    with open(os.path.join(sess_dir, SESSION_INFO), "w", encoding="utf-8") as f:
        fmt = {k: None if isinstance(v, float) and v != v else v for k, v in sess["format"].items()}
        fmt["stage_um"] = [None if v != v else v for v in fmt["stage_um"]]
        json.dump(dict(fmt, segments=[name_of(x) for x in sess["sbx"]]), f, indent=1)
    frameDiff = [b - s for b, s in zip(nBeh, nSbx)]
    sbxNames = [name_of(f) + ".sbx" for f in sess["sbx"]]
    match = struct_array([dict(sbx=s, behavMovie=name_of(m), nFramesSbx=float(a), nFramesBehav=float(b),
                               frameDiff=float(d)) for s, m, a, b, d in zip(sbxNames, movies, nSbx, nBeh, frameDiff)])
    matchRows = [[f + ".sbx", m, float(a), float(b)] for f, m, a, b in zip(sess["sbx"], movies, nSbx, nBeh)]

    seg_png = os.path.join(out, sess["name"] + "_segment_projections.png")
    if should_run(cfg.diagnostics, [seg_png], cfg, "segment projections", log):
        try:
            from ..diagnostics import segments
            segments(sess["sbx"], seg_png, channel=cfg.func_channel, crop=cfg.crop, title=sess["name"])
        except Exception as e:
            log(f"Warning: Segment projections failed: {e}")
    return dict(sess=sess, behav=behav, movies=movies, match=match, matchRows=matchRows, nSbx=nSbx,
                sbxNames=sbxNames, sess_dir=sess_dir)


# ------------------------------------------------------------------------------------------- per session
def mc_session(out, R, cfg, log, timer, date):
    """motion correction + behavior concatenation; returns the file_locs record"""
    from ..motion.s2p import motion_correct
    sess, sess_dir = R["sess"], R["sess_dir"]
    mc_path = os.path.join(sess_dir, MC_TIF)
    cat_path = os.path.join(sess_dir, "output_behaviorConcat.mat")
    bin_path = os.path.join(sess_dir, "suite2p", "plane0", "data.bin") if cfg.write_s2p_bin else None
    oc = list(cfg.out_crop) if cfg.out_crop else None
    stt = manifest.mc_settings(cfg, sess["sbx"], cfg.func_channel, oc)
    outs = [shifts_file(mc_path)] + ([mc_path] if cfg.write_mc_tif else [])
    done = all(os.path.isfile(p) for p in outs)
    if done and cfg.redo_if_settings_changed and manifest.changed(mc_path, stt):
        log(f"  o motion correction settings changed since the last run ({', '.join(manifest.diff(mc_path, stt))}): redoing")
        done = False
    if should_run(cfg.motion_correct, done, cfg, "motion correction", log):
        t0 = time.time()
        motion_correct(sess["sbx"], mc_path, cfg.func_channel, cfg, out_crop=oc, write_tif=cfg.write_mc_tif,
                       bin_path=bin_path, diag_dir=os.path.join(sess_dir, "mc_diagnostics") if cfg.diagnostics else None,
                       name=sess["name"], log=log)
        manifest.write(mc_path, stt, dict(created=now_str()))
        timer.add(date, sess["name"], "motion correction", time.time() - t0)
    elif cfg.diagnostics and os.path.isfile(mc_path) and os.path.isfile(shifts_file(mc_path)) \
            and not os.path.isfile(os.path.join(sess_dir, "mc_diagnostics", "mc_diagnostics.mat")):
        log("  o figures of the existing motion correction:")
        try:
            from ..mc_diag import session_from_files
            session_from_files(mc_path, os.path.join(sess_dir, "mc_diagnostics"), sess["sbx"], sess["name"], log=log)
        except Exception as e:
            log(f"Warning: Diagnostic figures failed: {e}")
    bidi = None
    if os.path.isfile(shifts_file(mc_path)):
        try:
            b = read_shifts(mc_path, ["bidi"]).get("bidi")
            if b is not None and len(b):
                bidi = bidi_summary(_as_dict(b))
        except Exception as e:
            log(f"  ! could not read the scan-phase record: {e}")
    if bidi is not None:
        log(f"  o scan-phase offset {bidi['lag']:+.2f} px, applied {bidi['appliedLag']:+.2f} px, residual "
            f"{bidi['lagAfter']:+.2f} px")

    nUsed = [n - 1 for n in R["nSbx"]]
    if should_run(cfg.behavior_concat, [cat_path], cfg, "concatenate behavior", log):
        if os.path.isfile(shifts_file(mc_path)):
            nMovie = np.shape(read_shifts(mc_path, ["frameIndex"])["frameIndex"])[0]
            if nMovie != sum(nUsed):
                raise ValueError(f"Motion-corrected movie has {nMovie} frames but the sbx segments give {sum(nUsed)}.")
        cb = concat_behavior(R["movies"], nUsed, R["match"])
        save_mat(cat_path, {"concatenatedBehavior": cb})
    return dict(rec_dname=sess["name"], ref_fname=sess["refTif"], behav_fname=name_of(R["behav"]) + ".mat",
                rec_fnames=R["sbxNames"], snb_behavs=[name_of(m) + ".mat" for m in R["movies"]],
                mc_path=os.path.join(sess["name"], MC_TIF), catbehav_path=os.path.join(sess["name"], "output_behaviorConcat.mat"),
                regref_path="", mc_shifts_path=os.path.join(sess["name"], "ConcatenatedMovie_MC_shifts.mat"),
                rid=sess["rid"], bidi=bidi, match=R["match"])


def _as_dict(b):
    if isinstance(b, dict):
        return b
    rec = b.ravel()[0]
    return {k: (str(np.ravel(rec[k])[0]) if np.asarray(rec[k]).dtype.kind == "U" else np.asarray(rec[k]))
            for k in b.dtype.names}


def session_crop(out, recs, ref_tif, log):
    c = None
    for s in recs["sessions"]:
        if s["refTif"] != ref_tif:
            continue
        r = crop_out(os.path.join(out, s["name"], MC_TIF))
        if not r:
            continue
        c = r if c is None else [max(c[0], r[0]), max(c[1], r[1]), min(c[2], r[2]), min(c[3], r[3])]
    if c is not None and (c[2] < c[0] or c[3] < c[1]):
        log(f"Warning: Sessions sharing {ref_tif} have no common output rectangle.")
        c = None
    return c


def process_reference(out, recs, cfg, log, timer, date):
    from ..motion.s2p import motion_correct
    if not recs["ref"]:
        log(f"  ! no reference recording (refid {cfg.refid})")
        return
    for sbx, rt in zip(recs["ref"], recs["refTif"]):
        ref_out = os.path.join(out, rt)
        target = list(cfg.out_crop) if cfg.out_crop else None
        from_session = False
        if target is None and cfg.match_ref_crop:
            target = session_crop(out, recs, rt, log)
            from_session = target is not None
            if target is None:
                log(f"  ! no session output rectangle for {rt}; reference keeps its own crop")
        done = os.path.isfile(shifts_file(ref_out)) and (os.path.isfile(ref_out) or not cfg.write_ref_tif)
        if done and target is not None:
            done = crop_out(ref_out) == [float(v) for v in target]
        stt = manifest.mc_settings(cfg, [sbx], cfg.ref_channel, target)
        if done and cfg.redo_if_settings_changed and manifest.changed(ref_out, stt):
            done = False
        if not should_run(True, done, cfg, f"reference motion correction {name_of(sbx)}", log):
            continue
        if target is not None:
            log(f"  o output rectangle {[int(v) for v in target]}")
        t0 = time.time()
        kw = dict(write_tif=cfg.write_ref_tif, bin_path=None, log=log, write_movie=cfg.write_ref_tif)
        try:
            motion_correct([sbx], ref_out, cfg.ref_channel, cfg, out_crop=target, **kw)
        except Exception as e:
            if not from_session:
                raise
            log(f"Warning: Reference with the session crop failed ({e}); using its own crop.")
            stt = manifest.mc_settings(cfg, [sbx], cfg.ref_channel, None)
            motion_correct([sbx], ref_out, cfg.ref_channel, cfg, out_crop=None, **kw)
        manifest.write(ref_out, stt, dict(created=now_str()))
        timer.add(date, rt, "reference motion correction", time.time() - t0)


def register_session(out, sess, cfg, log):
    from ..diagnostics import reference_figure
    sess_dir = os.path.join(out, sess["name"])
    mc_path = os.path.join(sess_dir, MC_TIF)
    regref = os.path.join(sess_dir, "ref_field_MC_registeration.tif")
    ref_tif = os.path.join(out, sess["refTif"]) if sess["refTif"] else ""
    log(f"  session {sess['name']}:")
    if should_run(cfg.register_ref, [regref], cfg, "register reference", log):
        register_reference(ref_tif, mc_path, regref, log)
    png = os.path.join(sess_dir, "mc_diagnostics", "09_reference_registration.png")
    if (cfg.diagnostics and ref_tif and os.path.isfile(os.path.join(sess_dir, "all_registeration_imgs.mat"))
            and (cfg.overwrite or not os.path.isfile(png))):
        try:
            reference_figure(ref_tif, mc_path, png, sess["name"])
        except Exception as e:
            log(f"Warning: Reference registration figure failed: {e}")


# ------------------------------------------------------------------------------------------- main
def run_batch(cfg, log_path=None):
    cfg.check()
    stamp = datetime.now().strftime("%y%m%d")
    log_dir = cfg.out_dir or cfg.root_dir
    log = Log(log_path or os.path.join(log_dir, f"batch_2p_log_{stamp}.txt"))
    timer = Timer()
    log(f"batch_2p (Python) started {now_str()}\nroot_dir: {cfg.root_dir}")
    log(f"out_dir:  {cfg.out_dir}" if cfg.out_dir else "out_dir:  (none) outputs beside the raw data")
    dates = find_date_dirs(cfg, log)
    summary = []
    pool = ThreadPoolExecutor(max_workers=1)
    nxt = pool.submit(prepare_date, dates[0], cfg) if dates else None
    try:
        for d, date_dir in enumerate(dates):
            P = nxt.result()
            nxt = pool.submit(prepare_date, dates[d + 1], cfg) if d + 1 < len(dates) else None
            parent, date = os.path.split(date_dir.rstrip("\\/"))
            label = parent[len(str(cfg.root_dir).rstrip("\\/")):].lstrip("\\/") or os.path.basename(parent)
            log(f"\n===================={label}: {date} ====================")
            for line in P["log"].lines:
                log(line)
            if P["status"] != "ok":
                summary.append((label, date, "-", P["status"]))
                continue
            out, recs = P["out"], P["recs"]
            if not same_path(out, date_dir):
                log(f"output folder: {out}")
            rows, file_locs, match_rows, ok_sess = [], [], [], []
            for R in P["sessions"]:
                timer.add(date, R["name"], "behavior + projections (background)", R.get("prep_sec", 0))
                if R.get("prep_only"):
                    rows.append([R["name"], R["status"]])
                    continue
                if R["status"] != "ok":
                    rows.append([R["name"], R["status"]])
                    continue
                log(f"\n--- session {R['name']}: motion correction & behavior ---")
                st, fl = attempt(lambda: mc_session(out, R, cfg, log, timer, date), log)
                rows.append([R["name"], st])
                if st == "ok":
                    file_locs.append(fl)
                    match_rows += R["matchRows"]
                    ok_sess.append((R, len(rows) - 1))
            if cfg.reference:
                log("\n--- reference ---")
                st, _ = attempt(lambda: process_reference(out, recs, cfg, log, timer, date), log)
                if st != "ok":
                    rows.append(["reference", st])
            for R, i in ok_sess:
                t0 = time.time()
                st, _ = attempt(lambda: register_session(out, R["sess"], cfg, log), log)
                timer.add(date, R["name"], "reference registration", time.time() - t0)
                if st != "ok":
                    rows[i][1] = "registration " + st
            for fl in file_locs:
                p = os.path.join(out, fl["rec_dname"], "ref_field_MC_registeration.tif")
                if os.path.isfile(p):
                    fl["regref_path"] = p
            if file_locs:
                save_mat(os.path.join(out, "file_locations.mat"), {"file_locs": struct_array(file_locs)})
                flat = [r[j] for j in range(4) for r in match_rows]             # column-major
                save_mat(os.path.join(out, "matchedBeh_Tif_info.mat"),
                         {"matchedBeh_Tif": cell(flat, (len(match_rows), 4))})
            if cfg.zstack and recs["zstacks"]:
                log("\n--- z stacks ---\n  ! z stack correction is not ported to Python yet; skipped")
                rows.append(["z stacks", "skipped (not ported)"])
            sess_dirs = [os.path.join(out, R["name"]) for R, _ in ok_sess
                         if os.path.isfile(os.path.join(out, R["name"], MC_TIF))]
            if cfg.run_suite2p and sess_dirs:
                from .cellid import run_suite2p
                log(f"\n--- suite2p cell detection ({len(sess_dirs)} session(s)) ---")
                t0 = time.time()
                for s, st in run_suite2p(sess_dirs, cfg, log):
                    if st != "ok":
                        rows.append([f"suite2p {os.path.basename(s)}", st])
                timer.add(date, "-", "suite2p", time.time() - t0)
            if (cfg.axial_detect or cfg.axial_correct) and sess_dirs:
                from .cellid import run_axial
                log(f"\n--- axial motion ({len(sess_dirs)} session(s); detect={cfg.axial_detect}, "
                    f"correct={cfg.axial_correct}) ---")
                t0 = time.time()
                for s, st in run_axial(sess_dirs, cfg, log):
                    rows.append([f"axial {os.path.basename(s)}", st])
                timer.add(date, "-", "axial motion", time.time() - t0)
            if cfg.run_celltype and sess_dirs:
                from .cellid import run_celltype
                log(f"\n--- celltype ({len(sess_dirs)} session(s)) ---")
                t0 = time.time()
                st = run_celltype(sess_dirs, cfg, log)
                if st != "ok":
                    rows.append(["celltype", st])
                timer.add(date, "-", "celltype", time.time() - t0)
            summary += [(label, date, r[0], r[1]) for r in rows]
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    log("\n==================== SUMMARY ====================")
    for s in summary:
        log(f"{s[0]:<10} {s[1]:<8} {s[2]:<22} {s[3]}")
    tpath = os.path.splitext(log.path)[0].replace("batch_2p_log", "batch_2p_timing") + ".csv" if log.path else None
    if tpath:
        timer.write(tpath)
        log(f"timing: {tpath}")
    log(f"batch_2p (Python) finished {now_str()}")
    log.close()
    return summary
