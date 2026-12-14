"""Motion correction of Scanbox recordings with suite2p's registration (rigid, optionally nonrigid), in ONE read
of the .sbx. Takes the place of sbx_motion_correct.m; same inputs (segments registered together and written as
one movie, first frame of each dropped, raw crop, scan-phase correction) and the same _shifts.mat fields.

Steps (suite2p 1.1 functions, as suite2p.registration.register_frames uses them):
  1. scan phase      resolve_bidi: estimated on 200 raw frames, applied while reading (Lanczos-3 per row)
  2. template        compute_reference on nimg_init frames spread over all segments
  3. output crop     rigid shifts of crop_sample frames spread over the recording -> the rectangle valid for the
                     shifts between the crop_prctile percentiles (validRange of sbx_motion_correct); or out_crop
  4. one pass        per batch: compute_shifts (rigid: whitened phase correlation, integer px within maxregshift;
                     nonrigid: per block, sub-pixel), apply (rigid: edge pixels replicated, no wrap-around;
                     nonrigid: block shifts interpolated over the frame, bilinear), crop, write
                     ConcatenatedMovie_MC.tif (uint16) and suite2p's data.bin (int16 = uint16 // 2, exactly what
                     suite2p makes from the tif) in the same pass; mean / max / diagnostics accumulated
  5. _shifts.mat     -v7.3, fields of sbx_motion_correct (dy dx dyRaw dxRaw cmax bad nonrigid refImg meanImg
                     maxImg outRows outCols crop frameIndex bidi files outfile params timeElapsed)
Shift convention as MATLAB: corrected(y, x) = raw(y + dy, x + dx).
Reader, registration (torch, GPU if available) and writer run in three threads that overlap.
"""
from __future__ import annotations

import os
import queue
import threading
import time

import numpy as np

from ..io import sbx as sbxio
from ..io.mat import save_h5
from ..utils import mround, prctile_base
from .bidi import resolve_bidi


# ------------------------------------------------------------------------------------------- helpers
def pick_device(spec="auto"):
    import torch
    if spec in ("", "auto", None):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def s2p_settings(over):
    import suite2p
    s = dict(suite2p.default_settings()["registration"])
    s.update(over or {})
    s["block_size"] = tuple(int(b) for b in s["block_size"])
    s["do_bidiphase"] = False                  # scan phase is corrected while reading (sub-pixel)
    s["bidiphase"] = 0
    s["two_step_registration"] = False
    s["align_by_chan2"] = False
    return s


def valid_range(d, length, pct, margin):
    """validRange of sbx_motion_correct: 1-based output rows valid for shifts between the pct and 100-pct
    percentiles (corrected(r) = raw(r + d)), minus margin on both sides"""
    lo = 1 + max(0, int(np.ceil(-prctile_base(d, pct)))) + margin
    hi = length - max(0, int(np.ceil(prctile_base(d, 100 - pct)))) - margin
    return np.arange(lo, hi + 1)


def movmedian(x, k):
    """MATLAB movmedian(x, k): centred window, shrinking at the ends"""
    x = np.asarray(x, float)
    n = x.size
    b = k // 2 if k % 2 == 0 else (k - 1) // 2
    a = k // 2 - 1 if k % 2 == 0 else (k - 1) // 2
    out = np.empty(n)
    for i in range(n):
        out[i] = np.median(x[max(0, i - b):min(n, i + a + 1)])
    return out


class Source:
    """the concatenated segments (first frame of each dropped), one channel, crop + scan-phase applied"""

    def __init__(self, files, channel, crop, drop_first, bidi_shifts=(0, 0), max_frames=None):
        self.files = [f if f.lower().endswith(".sbx") else f + ".sbx" for f in files]
        self.infos = [sbxio.info(f) for f in self.files]
        i0 = self.infos[0]
        if any(i.rows != i0.rows or i.cols != i0.cols for i in self.infos):
            raise ValueError("Frame size differs between the .sbx files.")
        for i in self.infos:
            if channel not in i.chs:
                raise ValueError(f"{i.path}: channel {channel} not recorded (channels: {i.chs})")
        self.channel = channel
        self.first = 1 if drop_first else 0
        self.n_use = [max(i.nFramesDisk - self.first, 0) for i in self.infos]
        if max_frames:                                   # testing: only the first max_frames movie frames
            left = int(max_frames)
            for k, n in enumerate(self.n_use):
                self.n_use[k] = min(n, left)
                left -= self.n_use[k]
        self.cum = np.r_[0, np.cumsum(self.n_use)].astype(np.int64)
        self.N = int(self.cum[-1])
        self.rc = sbxio.clip_crop(crop, i0)
        self.H = self.rc[2] - self.rc[0] + 1
        self.W = self.rc[3] - self.rc[1] + 1
        self.bidi = [float(b) for b in bidi_shifts]
        self.fh = [sbxio.SbxFile(i.path, i) for i in self.infos]

    def frame_index(self):
        """[file # (1-based), 0-based frame # in that .sbx] per movie frame"""
        fi = np.repeat(np.arange(1, len(self.files) + 1), self.n_use)
        fr = np.concatenate([np.arange(n) + self.first for n in self.n_use]) if self.N else np.zeros(0)
        return np.c_[fi, fr].astype(float)

    def read_raw(self, gidx):
        """uint16 (n, H, W') of global frames gidx (0-based), columns with a 3 px margin if bidi is applied"""
        gidx = np.asarray(gidx, np.int64)
        c1, c2 = self.cols_read()
        out = np.empty((gidx.size, self.H, c2 - c1 + 1), np.uint16)
        f = np.searchsorted(self.cum, gidx, side="right") - 1
        for k in np.unique(f):
            sel = np.flatnonzero(f == k)
            out[sel] = self.fh[k].read(self.first + gidx[sel] - self.cum[k], self.channel,
                                       (self.rc[0], self.rc[2]), (c1, c2))
        return out

    def cols_read(self):
        if any(self.bidi):
            return max(self.rc[1] - 3, 1), min(self.rc[3] + 3, self.infos[0].cols)
        return self.rc[1], self.rc[3]

    def to_frames(self, raw, device):
        """raw uint16 -> float32 tensor (n, H, W) on device: scan phase applied, cropped, rounded as uint16"""
        import torch
        t = torch.from_numpy(raw.astype(np.float32)).to(device)
        if any(self.bidi):
            c1, _ = self.cols_read()
            t = sbxio.bidi_shift_rows_torch(t, self.bidi, self.rc[0])
            t = t[:, :, self.rc[1] - c1:self.rc[3] - c1 + 1]
            t = torch.clamp(torch.floor(t + 0.5), 0, 65535)
        return t.contiguous()

    def close(self):
        for f in self.fh:
            f.close()


def rigid_apply(fr, dy, dx):
    """corrected(y, x) = fr(y + dy, x + dx), integer shifts, edge pixels replicated (no wrap-around)"""
    import torch
    n, H, W = fr.shape
    dev = fr.device
    r = torch.clamp(torch.arange(H, device=dev)[None, :] + dy[:, None], 0, H - 1)
    c = torch.clamp(torch.arange(W, device=dev)[None, :] + dx[:, None], 0, W - 1)
    b = torch.arange(n, device=dev)[:, None, None]
    return fr[b, r[:, :, None], c[:, None, :]]


def nonrigid_apply(fr, blocks, ymax1, xmax1):
    """suite2p nonrigid.transform_data without its int16 cast: block shifts interpolated (bilinear) over the
    frame, sampled with grid_sample (border = edge pixels replicated)"""
    import torch
    import torch.nn.functional as F
    nblocks = blocks[2]
    yblock, xblock = blocks[0], blocks[1]
    n, Ly, Lx = fr.shape
    dev = fr.device
    ymax1 = ymax1.reshape(-1, *nblocks).float()
    xmax1 = xmax1.reshape(-1, *nblocks).float()
    mshy, mshx = torch.meshgrid(torch.arange(Ly, dtype=torch.float, device=dev),
                                torch.arange(Lx, dtype=torch.float, device=dev), indexing="ij")
    yb = np.array(yblock[::nblocks[1]]).mean(axis=1).astype("int")
    xb = np.array(xblock[:nblocks[1]]).mean(axis=1).astype("int")
    Lyc, Lxc = int(yb.max() - yb.min()), int(xb.max() - xb.min())
    yxup = F.interpolate(torch.stack((ymax1, xmax1), dim=1), size=(max(Lyc, 1), max(Lxc, 1)),
                         mode="bilinear", align_corners=True)
    yxup = F.pad(yxup, (int(xb.min()), Lx - int(xb.min()) - max(Lxc, 1),
                        int(yb.min()), Ly - int(yb.min()) - max(Lyc, 1)), mode="replicate")
    yxup[:, 0] += mshy
    yxup[:, 1] += mshx
    yxup /= torch.tensor([Ly - 1, Lx - 1], device=dev, dtype=torch.float).unsqueeze(-1).unsqueeze(-1)
    yxup = yxup * 2 - 1
    grid = yxup.permute(0, 2, 3, 1)[:, :, :, [1, 0]]
    out = F.grid_sample(fr.unsqueeze(1), grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out[:, 0]


# ------------------------------------------------------------------------------------------- main
def motion_correct(sbx_files, outfile, channel, cfg, out_crop=None, write_tif=True, bin_path=None,
                   diag_dir=None, name=None, log=print, write_movie=True, max_frames=None):
    """Register the segments sbx_files together (channel), write outfile (+ bin_path) and <outfile>_shifts.mat.
    out_crop: [row1 col1 row2 col2] output rectangle in raw-frame px (None = valid region of this run).
    write_movie False: no tif, no binary (shifts, mean / max images only; the reference). Returns the dict saved
    in the _shifts.mat."""
    import torch
    import suite2p
    from suite2p.registration import register as s2preg, rigid as s2prigid

    t0 = time.time()
    st = s2p_settings(cfg.s2p)
    dev = pick_device(cfg.device)
    src0 = Source(sbx_files, channel, cfg.crop, cfg.drop_first_frame, max_frames=max_frames)
    try:
        if src0.N < 2:
            raise ValueError("Fewer than 2 frames to register.")
        bidi, shifts = resolve_bidi(src0.files, channel, src0.rc, src0.first, cfg, log)
    finally:
        src0.close()
    src = Source(sbx_files, channel, cfg.crop, cfg.drop_first_frame, shifts, max_frames)
    try:
        return _run(src, outfile, cfg, st, dev, bidi, out_crop, write_tif and write_movie,
                    bin_path if write_movie else None, diag_dir, name, log, t0, torch, suite2p, s2preg, s2prigid)
    finally:
        src.close()


def _run(src, outfile, cfg, st, dev, bidi, out_crop, write_tif, bin_path, diag_dir, name, log, t0,
         torch, suite2p, s2preg, s2prigid):
    N, H, W = src.N, src.H, src.W
    bs = int(st["batch_size"])
    nonrigid = bool(st["nonrigid"])
    lcorr = int(min(np.round(st["maxregshift"] * min(H, W)), min(H, W) // 2))
    log(f"motion correction (suite2p {suite2p.version}, {'nonrigid' if nonrigid else 'rigid'}): {len(src.files)} "
        f"file(s), {N} frames, {H}x{W} px, maxShift {lcorr} px, device {dev.type}, batch {bs}")

    # ---- template (suite2p compute_reference) on frames spread over all segments
    tt = time.time()
    samp = np.unique(mround(np.linspace(1, N, min(int(st["nimg_init"]), N)))).astype(np.int64) - 1
    ref_frames = (src.to_frames(src.read_raw(samp), dev).cpu().numpy() // 2).astype(np.int16)
    refImg = s2preg.compute_reference(ref_frames, settings=st, device=dev)
    refAndMasks = s2preg.compute_filters_and_norm(
        refImg, norm_frames=st["norm_frames"], spatial_smooth=st["smooth_sigma"],
        spatial_taper=st["spatial_taper"], block_size=st["block_size"] if nonrigid else None,
        subpixel=st["subpixel"], device=dev)
    blocks = refAndMasks[6]
    log(f"  template from {samp.size} frames: {time.time() - tt:.1f} s")

    # ---- output rectangle from the rigid shifts of frames spread over the recording
    margin = int(st["maxregshiftNR"]) + 1 if nonrigid else 0
    if out_crop is not None and len(out_crop):
        oc = [int(v) for v in out_crop]
        if oc[2] < oc[0] or oc[3] < oc[1]:
            raise ValueError("out_crop must be [row1 col1 row2 col2] in raw-frame pixels.")
        outRows = np.arange(oc[0], oc[2] + 1) - (src.rc[0] - 1)
        outCols = np.arange(oc[1], oc[3] + 1) - (src.rc[1] - 1)
        if outRows[0] < 1 or outCols[0] < 1 or outRows[-1] > H or outCols[-1] > W:
            raise ValueError(f"out_crop {oc} is outside the cropped frame (raw rows {src.rc[0]}-{src.rc[2]}, "
                             f"cols {src.rc[1]}-{src.rc[3]} after 'crop').")
        crop_from = "forced (out_crop)"
    else:
        tt = time.time()
        cs = np.unique(mround(np.linspace(1, N, min(int(cfg.crop_sample), N)))).astype(np.int64) - 1
        dys, dxs = [], []
        for a in range(0, cs.size, bs):
            fr = torch.from_numpy((src.to_frames(src.read_raw(cs[a:a + bs]), dev).cpu().numpy() // 2)
                                  .astype(np.int16)).to(dev)
            mm, mo, cf = refAndMasks[:3]
            rmin, rmax = refAndMasks[7], refAndMasks[8]
            fr = torch.clip(fr, rmin, rmax) if rmin > -np.inf else fr
            y, x, _ = s2prigid.phasecorr(fr, cf, mm, mo, st["maxregshift"], st["smooth_sigma_time"])[:3]
            dys.append(y.cpu().numpy())
            dxs.append(x.cpu().numpy())
        dys, dxs = np.concatenate(dys), np.concatenate(dxs)
        outRows = valid_range(dys, H, cfg.crop_prctile, margin)
        outCols = valid_range(dxs, W, cfg.crop_prctile, margin)
        crop_from = f"rigid shifts of {cs.size} frames"
        log(f"  output rectangle from the {crop_from}: {time.time() - tt:.1f} s")
    if not outRows.size or not outCols.size:
        raise ValueError("Shifts are larger than the frame: no valid output region.")
    r0, r1, c0, c1 = int(outRows[0]) - 1, int(outRows[-1]), int(outCols[0]) - 1, int(outCols[-1])
    h, w = r1 - r0, c1 - c0
    rc = src.rc
    crop_info = dict(rawSize=np.array([[src.infos[0].rows, src.infos[0].cols]], float),
                     raw=np.array([rc], float),
                     out=np.array([[rc[0] - 1 + outRows[0], rc[1] - 1 + outCols[0],
                                    rc[0] - 1 + outRows[-1], rc[1] - 1 + outCols[-1]]], float),
                     outSize=np.array([[h, w]], float))
    log(f"  output {h} x {w} px, raw-frame rectangle {np.ravel(crop_info['out']).astype(int).tolist()}")

    # ---- diagnostics collectors (on the device)
    nb_t = 10
    bin_of = np.minimum((np.arange(N) * nb_t) // N, nb_t - 1)
    ref_c = torch.from_numpy(refImg.astype(np.float32) * 2)[r0:r1, c0:c1].to(dev)
    ref_c = ref_c - ref_c.mean()
    ref_n = torch.linalg.norm(ref_c)
    D = dict(meanF_raw=np.zeros(N), meanF_cor=np.zeros(N), corr_raw=np.zeros(N), corr_cor=np.zeros(N),
             bin_raw=torch.zeros((nb_t, h, w), dtype=torch.float64, device=dev),
             bin_cor=torch.zeros((nb_t, h, w), dtype=torch.float64, device=dev), bin_n=np.bincount(bin_of, minlength=nb_t))
    dgn = None
    if diag_dir:
        try:
            from ..mc_diag import Collector
            dgn = Collector(N, h, w, refImg[r0:r1, c0:c1])
        except MemoryError:
            log("Warning: not enough memory for the diagnostic samples; only 00_mc_summary.png is drawn.")
    sum_img = torch.zeros((h, w), dtype=torch.float64, device=dev)
    max_img = torch.zeros((h, w), dtype=torch.float32, device=dev)
    yoff = np.zeros(N)
    xoff = np.zeros(N)
    cmax = np.zeros(N)
    nr = {}

    # ---- the pass: reader thread -> registration (here) -> writer thread
    q_in, q_out = queue.Queue(maxsize=3), queue.Queue(maxsize=3)
    stop = threading.Event()
    err = {}
    tm = dict(read=0.0, register=0.0, write=0.0)

    def put(q, item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    def reader():
        try:
            for a in range(0, N, bs):
                t = time.time()
                raw = src.read_raw(np.arange(a, min(a + bs, N)))
                tm["read"] += time.time() - t
                if not put(q_in, (a, raw)):
                    return
            put(q_in, None)
        except BaseException as e:
            err["read"] = e
            put(q_in, None)

    tif_part = outfile + ".partial" if write_tif else None
    bin_part = bin_path + ".partial" if bin_path else None

    def frames_out():
        while True:
            try:
                item = q_out.get(timeout=0.5)
            except queue.Empty:
                if stop.is_set():
                    return
                continue
            if item is None:
                return
            yield item

    def writer():
        try:
            import tifffile
            tw = tifffile.TiffWriter(tif_part, bigtiff=True) if tif_part else None
            fb = open(bin_part, "wb") if bin_part else None
            try:
                for Z in frames_out():
                    t = time.time()
                    if tw is not None:
                        for fr in Z:
                            tw.write(fr, photometric="minisblack", contiguous=True)
                    if fb is not None:
                        fb.write((Z // 2).astype(np.int16).tobytes())
                    tm["write"] += time.time() - t
            finally:
                if tw is not None:
                    tw.close()
                if fb is not None:
                    fb.close()
        except BaseException as e:
            err["write"] = e
            stop.set()

    for p in (tif_part, bin_part):
        if p:
            os.makedirs(os.path.dirname(p), exist_ok=True)
    rt = threading.Thread(target=reader, daemon=True)
    wt = threading.Thread(target=writer, daemon=True)
    rt.start()
    wt.start()
    tprint = time.time()
    try:
        while True:
            item = q_in.get()
            if item is None:
                break
            a, raw = item
            b = a + raw.shape[0]
            t = time.time()
            fr = src.to_frames(raw, dev)                                      # float32, uint16 values
            fr16 = torch.floor(fr / 2).to(torch.int16)
            ymax, xmax, cm, ymax1, xmax1, cmax1 = s2preg.compute_shifts(
                refAndMasks, fr16, maxregshift=st["maxregshift"], smooth_sigma_time=st["smooth_sigma_time"],
                snr_thresh=st["snr_thresh"], maxregshiftNR=st["maxregshiftNR"], nZ=1)[:6]
            Z = rigid_apply(fr, ymax.to(dev), xmax.to(dev))
            if ymax1 is not None:
                Z = nonrigid_apply(Z, blocks, ymax1.to(dev), xmax1.to(dev))
            Z = torch.clamp(torch.floor(Z[:, r0:r1, c0:c1] + 0.5), 0, 65535)
            yoff[a:b], xoff[a:b], cmax[a:b] = ymax.cpu().numpy(), xmax.cpu().numpy(), cm.cpu().numpy()
            if ymax1 is not None:
                if not nr:
                    nbk = ymax1.shape[1]
                    nr.update(y=np.zeros((N, nbk), np.float32), x=np.zeros((N, nbk), np.float32),
                              c=np.zeros((N, nbk), np.float32))
                nr["y"][a:b], nr["x"][a:b] = ymax1.cpu().numpy(), xmax1.cpu().numpy()
                nr["c"][a:b] = cmax1.cpu().numpy()
            # statistics: sums / max, per-frame mean F and correlation with the template (raw vs corrected)
            sum_img += Z.sum(0, dtype=torch.float64)
            max_img = torch.maximum(max_img, Z.max(0).values)
            Rr = fr[:, r0:r1, c0:c1]
            for key, X in (("raw", Rr), ("cor", Z)):
                m = X.mean((1, 2))
                Xc = X - m[:, None, None]
                D["meanF_" + key][a:b] = m.cpu().numpy()
                D["corr_" + key][a:b] = ((Xc * ref_c).sum((1, 2)) / (ref_n * torch.linalg.norm(Xc.reshape(len(X), -1), dim=1))).cpu().numpy()
                bi = torch.from_numpy(bin_of[a:b]).to(dev)
                D["bin_" + key].index_add_(0, bi, X.to(torch.float64))
            Zc = Z.to(torch.int32).cpu().numpy().astype(np.uint16)
            if dgn is not None:
                dgn.add(a, Rr.to(torch.int32).cpu().numpy().astype(np.uint16), Zc)
            tm["register"] += time.time() - t
            if (tif_part or bin_part) and not put(q_out, Zc):
                break
            if time.time() - tprint > 30:
                log(f"  registered {b} / {N} frames ({time.time() - t0:.0f} s)")
                tprint = time.time()
        if "read" in err:
            raise err["read"]
        put(q_out, None)
        wt.join()
        if "write" in err:
            raise err["write"]
        if tif_part:
            os.replace(tif_part, outfile)
        if bin_part:
            os.replace(bin_part, bin_path)
            for side in ("db.npy", "settings.npy"):                 # describe an older binary: recreated
                p = os.path.join(os.path.dirname(bin_path), side)
                if os.path.isfile(p):
                    os.remove(p)
    except BaseException:
        stop.set()
        rt.join(timeout=10)
        wt.join(timeout=10)
        for p in (tif_part, bin_part):
            if p and os.path.isfile(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        raise
    t_reg = time.time() - t0
    log(f"  pass done: reading {tm['read']:.0f} s, registration {tm['register']:.0f} s, writing {tm['write']:.0f} s "
        f"(overlapped; {t_reg:.0f} s in all, {1e3 * t_reg / N:.1f} ms/frame)")

    # ---- flags and outputs
    dy, dx = yoff.astype(float), xoff.astype(float)
    bad = np.zeros(N, bool)
    if cfg.reject_outliers:
        dyM, dxM = movmedian(dy, cfg.outlier_window), movmedian(dx, cfg.outlier_window)
        res = np.hypot(dy - dyM, dx - dxM)
        bad = (res > max(cfg.outlier_nmad * 1.4826 * np.median(res), cfg.outlier_min_jump)) | \
              (cmax < cfg.min_peak_ratio * np.median(cmax))
        log(f"  {bad.sum()}/{N} frames flagged as outliers ({100 * bad.mean():.2f}%) (flagged only: suite2p's "
            f"shifts are applied as estimated)")
    full_rows = valid_range(dy, H, 0, margin)
    full_cols = valid_range(dx, W, 0, margin)
    if full_rows.size and full_cols.size and (outRows[0] < full_rows[0] or outRows[-1] > full_rows[-1]
                                              or outCols[0] < full_cols[0] or outCols[-1] > full_cols[-1]):
        frac = np.mean((dy > H - outRows[-1]) | (-dy > outRows[0] - 1) | (dx > W - outCols[-1]) | (-dx > outCols[0] - 1))
        log(f"  note: {100 * frac:.2f}% of frames moved beyond the output rectangle; their edge pixels are replicated")
    if lcorr > 0 and np.mean((np.abs(dx) >= lcorr) | (np.abs(dy) >= lcorr)) > 0.01:
        log(f"Warning: {100 * np.mean((np.abs(dx) >= lcorr) | (np.abs(dy) >= lcorr)):.1f}% of frames sit at the max "
            f"shift ({lcorr} px); consider a larger maxregshift.")
    meanImg = (sum_img / N).cpu().numpy()
    maxImg = max_img.cpu().numpy().astype(np.uint16)

    nonrigid_out = None
    if nr:
        ny, nx = blocks[2]
        order = np.array([iy * nx + ix for ix in range(nx) for iy in range(ny)])   # MATLAB: column-major
        yb = np.array([b_ for b_ in blocks[0]])[order]
        xb = np.array([b_ for b_ in blocks[1]])[order]
        nonrigid_out = dict(
            dy=nr["y"][:, order].astype(np.float32), dx=nr["x"][:, order].astype(np.float32),
            cmax=nr["c"][:, order].astype(np.float32),
            gridSize=np.array([[ny, nx]], float),
            centersY=((yb[:, 0] + yb[:, 1] - 1) / 2 + 1).reshape(1, -1).astype(float),
            centersX=((xb[:, 0] + xb[:, 1] - 1) / 2 + 1).reshape(1, -1).astype(float),
            blockRows=np.c_[yb[:, 0] + 1, yb[:, 1]].astype(float), blockCols=np.c_[xb[:, 0] + 1, xb[:, 1]].astype(float),
            blockSize=np.array([list(blocks[3])], float), maxShift=float(st["maxregshiftNR"]),
            convention="block j at grid position (mod(j-1,ny)+1, floor((j-1)/ny)+1); shifts in px after the "
                       "rigid shift; centres / rows / cols in cropped-frame px (1-based)")
    try:
        badS2p = s2preg.compute_crop(xoff=dx, yoff=dy, corrXY=cmax, th_badframes=st["th_badframes"],
                                     badframes=np.zeros(N, bool), maxregshift=st["maxregshift"], Ly=H, Lx=W)[0]
    except Exception:
        badS2p = np.zeros(N, bool)
    params = dict(method="suite2p", suite2p_version=str(suite2p.version), device=str(dev),
                  channel=float(src.channel), crop=np.array([src.rc], float),
                  dropFirstFrame=bool(src.first), cropPrctile=float(cfg.crop_prctile), cropFrom=crop_from,
                  maxShiftPx=float(lcorr), bidiShiftUsed=float(src.bidi[1] - src.bidi[0]),
                  outCrop=np.array([list(out_crop)], float) if out_crop is not None and len(out_crop) else None,
                  registration={k: (np.array([list(v)], float) if isinstance(v, (tuple, list)) else
                                    (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v))
                                for k, v in st.items() if isinstance(v, (int, float, bool, str, tuple, list))},
                  shiftConvention="corrected(y,x) = raw(y + dy, x + dx); rigid integer px (suite2p), edges replicated")
    out = dict(dy=dy.reshape(-1, 1), dx=dx.reshape(-1, 1), dyRaw=dy.reshape(-1, 1), dxRaw=dx.reshape(-1, 1),
               cmax=cmax.reshape(-1, 1), bad=bad.reshape(-1, 1), badS2p=np.asarray(badS2p, bool).reshape(-1, 1),
               nonrigid=nonrigid_out, refImg=refImg.astype(np.float64) * 2, meanImg=meanImg, maxImg=maxImg,
               outRows=outRows.reshape(1, -1).astype(float), outCols=outCols.reshape(1, -1).astype(float),
               crop=crop_info, frameIndex=src.frame_index(), bidi=bidi, files=list(src.files), outfile=outfile,
               params=params, timeElapsed=float(time.time() - t0))
    os.makedirs(os.path.dirname(outfile) or ".", exist_ok=True)
    stem = os.path.splitext(outfile)[0]
    save_h5(stem + "_shifts.mat", out)
    log(f"motion correction done in {time.time() - t0:.1f} s -> {outfile if write_tif else stem + '_shifts.mat'}")

    if diag_dir:
        try:
            from ..diagnostics import mc_figure
            D["bin_raw"] = (D["bin_raw"].cpu().numpy() / np.maximum(D["bin_n"], 1)[:, None, None]).astype(np.float32)
            D["bin_cor"] = (D["bin_cor"].cpu().numpy() / np.maximum(D["bin_n"], 1)[:, None, None]).astype(np.float32)
            mc_figure(out, D, diag_dir, name or os.path.basename(stem), log=log)
        except Exception as e:
            log(f"Warning: Summary figure failed: {e}")
        if dgn is not None:
            try:
                from ..mc_diag import session
                session(dgn.data(out, [os.path.splitext(os.path.basename(f))[0] for f in src.files]), diag_dir,
                        name or os.path.basename(stem), log=log)
            except Exception as e:
                log(f"Warning: Diagnostic figures failed: {e}")
    return out
