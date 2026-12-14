"""Diagnostic figures (the paper's quality checks), written to <session>\\axial\\.

    00_stack_vs_session.png    session mean image, green stack at the session depth, overlay;
                               red reference vs red stack at the green depth (red check)
    01_depth_heatmap.png       correlation of every block with every stack plane (sharp bright
                               ridge = confident depth), depth trace on top
    02_depth_trace.png         depth over time (relative to the reference depth), its histogram,
                               and the block confidence (best - median correlation)
    03_profiles.png            example ROIs: stack profile vs the profile measured in the session
                               (F binned by estimated depth); reliable region shaded
    04_correction_summary.png  per ROI: share of time left out, 5th / 95th percentile of
                               corrected / original F, stack-vs-session profile correlation
"""
from __future__ import annotations

import os

import numpy as np


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _norm(img, lo=1, hi=99.5):
    a = np.asarray(img, np.float32)
    f = np.isfinite(a)
    if not f.any():
        return np.zeros_like(a)
    p0, p1 = np.percentile(a[f], [lo, hi])
    return np.clip((np.nan_to_num(a, nan=p0) - p0) / max(p1 - p0, 1e-9), 0, 1)


def stack_vs_session(sess, check, out_dir, red_ref=None, red_at_green=None):
    plt = _plt()
    gvol = check.get("green_volume")
    g = check["gate"]
    ncol = 3 + (red_ref is not None) + (red_at_green is not None)
    fig, ax = plt.subplots(1, ncol, figsize=(4 * ncol, 4))
    mean = _norm(sess.mean_img)
    ax[0].imshow(mean, cmap="gray")
    ax[0].set_title("session mean")
    if gvol is not None and "green_plane" in g:
        p = float(g["green_plane"])
        i0 = int(np.floor(p))
        i1 = min(i0 + 1, gvol.shape[0] - 1)
        pl = (1 - (p - i0)) * gvol[i0] + (p - i0) * gvol[i1]
        st = _norm(pl)
        ax[1].imshow(st, cmap="gray")
        ax[1].set_title(f"green stack, plane {p + 1:.1f} ({g.get('green_depth_um', np.nan):.1f} um)")
        ax[2].imshow(np.dstack([st, mean, np.zeros_like(mean)]))
        ax[2].set_title("overlay: stack red, session green")
    k = 3
    if red_ref is not None:
        ax[k].imshow(_norm(red_ref), cmap="magma")
        ax[k].set_title("red reference (ref_field_MC_registeration)")
        k += 1
    if red_at_green is not None:
        ax[k].imshow(_norm(red_at_green), cmap="magma")
        r = check["red"]
        ax[k].set_title(f"red stack at the green depth\nred check: {r.get('flag')} -> {r.get('source')}")
    for a in ax:
        a.axis("off")
    fig.suptitle(f"{os.path.basename(sess.sess_dir)}  |  gate: {'OK' if g['ok'] else 'FAILED'}"
                 + ("" if g["ok"] else "  (" + "; ".join(g["reasons"]) + ")"), fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "00_stack_vs_session.png"), dpi=110)
    plt.close(fig)


def depth_figures(res, fs, out_dir, title=""):
    plt = _plt()
    corr, zb, starts = res["zcorr"], res["block_depth"], res["block_start"]
    z_um, z_ref = res["z_um"], res["z_ref"]
    t = starts / fs / 60
    fig, ax = plt.subplots(figsize=(13, 4))
    # each block relative to its best plane, so the ridge (best-matching planes) stands out
    with np.errstate(invalid="ignore"):
        rel_c = np.clip(corr - np.nanmax(corr, axis=0, keepdims=True), -0.15, 0)
    ax.imshow(rel_c, aspect="auto", cmap="gray", origin="lower", interpolation="nearest",
              extent=[t[0], t[-1] if len(t) > 1 else 1, z_um[0] - 2.5, z_um[-1] + 2.5])
    ax.plot(t, zb, ".", ms=1.5, color="tab:red", label="estimated depth")
    ax.axhline(z_ref, color="tab:cyan", lw=0.8, label="reference depth")
    ax.set_xlabel("time (min)")
    ax.set_ylabel("stack depth (um)")
    ax.set_title(f"{title}  correlation of each block with each stack plane, minus the block's best "
                 f"(white = best match)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "01_depth_heatmap.png"), dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(3, 1, figsize=(13, 7), gridspec_kw=dict(height_ratios=[2, 1, 1]))
    rel = zb - z_ref
    ax[0].plot(t, rel, lw=0.6, color="k")
    ax[0].axhline(0, color="tab:cyan", lw=0.8)
    ax[0].set_ylabel("depth - reference (um)\n(+ = toward later stack planes)")
    ax[0].set_title(f"{title}  depth over time; unresolved blocks are gaps")
    ax[1].plot(t, res["block_margin"], lw=0.5, color="tab:gray")
    ax[1].set_ylabel("best - median corr")
    ax[1].set_xlabel("time (min)")
    f = np.isfinite(rel)
    if f.any():
        ax[2].hist(rel[f], bins=40, color="k")
    ax[2].set_xlabel("depth - reference (um)")
    ax[2].set_ylabel("blocks")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "02_depth_trace.png"), dpi=110)
    plt.close(fig)


def correction_figures(cres, ztrace, z_ref, out_dir, title="", n_examples=12):
    plt = _plt()
    grid, prof, rel = cres["grid"], cres["roi_grid"], cres["reliable"]
    F = cres["F"]
    pc = cres["profile_corr"]
    order = np.argsort(-np.nan_to_num(np.ptp(np.nan_to_num(cres["factor"], nan=1.0), axis=1)))
    pick = order[:n_examples]
    z = np.asarray(ztrace, float)
    fin = np.isfinite(z)
    ncol = 4
    nrow = int(np.ceil(len(pick) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.6 * nrow), squeeze=False)
    i_ref = int(np.clip(round((z_ref - grid[0]) / (grid[1] - grid[0] if grid.size > 1 else 1)), 0, grid.size - 1))
    for a, i in zip(axs.ravel(), pick):
        p = prof[i] / prof[i, i_ref]
        a.plot(grid - z_ref, p, color="k", lw=1, label="stack")
        if rel[i].any():
            r = grid[rel[i]] - z_ref
            a.axvspan(r.min(), r.max(), color="tab:green", alpha=0.12)
        if fin.sum() > 100:
            edges = np.arange(np.floor(z[fin].min()), np.ceil(z[fin].max()) + 1, 1.0)
            k = np.digitize(z, edges) - 1
            cs, ms = [], []
            for b in range(len(edges) - 1):
                sel = (k == b) & fin
                if sel.sum() >= 50:
                    cs.append((edges[b] + edges[b + 1]) / 2 - z_ref)
                    ms.append(np.median(F[i, sel]))
            if ms:
                ref = np.interp(0, cs, ms)
                a.plot(cs, np.array(ms) / ref, "o-", ms=3, color="tab:green", lw=1, label="session")
        a.axvline(0, color="tab:cyan", lw=0.8)
        a.set_title(f"ROI {i}  r={pc[i]:.2f}", fontsize=8)
        a.tick_params(labelsize=7)
    for a in axs.ravel()[len(pick):]:
        a.axis("off")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f"{title}  profiles (normalised at the reference depth; x = depth - reference, um); "
                 f"shaded = reliable region", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "03_profiles.png"), dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
    ax[0].hist(100 * cres["nan_frac"], bins=40, color="k")
    ax[0].set_xlabel("% of time left out (NaN)")
    ax[0].set_ylabel("ROIs")
    p05, p95 = cres["ratio_p05"], cres["ratio_p95"]
    ok = np.isfinite(p05) & np.isfinite(p95)
    if ok.any():
        ax[1].hist(p05[ok], bins=40, alpha=0.7, color="tab:blue", label="5th pct")
        ax[1].hist(p95[ok], bins=40, alpha=0.7, color="tab:orange", label="95th pct")
    ax[1].set_xlabel("corrected / original F")
    ax[1].legend(fontsize=8)
    f = np.isfinite(pc)
    if f.any():
        ax[2].hist(pc[f], bins=40, color="tab:green")
        ax[2].axvline(np.median(pc[f]), color="k", lw=1)
    ax[2].set_xlabel("stack vs session profile corr")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "04_correction_summary.png"), dpi=110)
    plt.close(fig)
