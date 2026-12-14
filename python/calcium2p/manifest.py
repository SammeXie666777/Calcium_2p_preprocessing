"""Settings fingerprint of a motion correction, kept beside its outputs (<movie>_manifest.json).

An output made with other settings (or other .sbx files) is redone when cfg.redo_if_settings_changed;
outputs without a manifest (e.g. made by MATLAB) count as done.
"""
from __future__ import annotations

import hashlib
import json
import os


def mc_settings(cfg, sbx_files, channel, out_crop=None):
    s = dict(s2p=dict(sorted(cfg.s2p.items())), crop=list(cfg.crop), channel=channel,
             drop_first_frame=cfg.drop_first_frame, crop_prctile=cfg.crop_prctile, crop_sample=cfg.crop_sample,
             out_crop=list(out_crop) if out_crop is not None and len(out_crop) else [],
             bidi=[cfg.bidi_shift, cfg.bidi_nframes, cfg.bidi_max_lag, cfg.bidi_bands],
             outliers=[cfg.reject_outliers, cfg.outlier_window, cfg.outlier_nmad, cfg.outlier_min_jump,
                       cfg.min_peak_ratio],
             files=[[os.path.basename(f), os.path.getsize(f if f.lower().endswith(".sbx") else f + ".sbx")]
                    for f in sbx_files])
    return json.loads(json.dumps(s, default=str))


def fingerprint(settings):
    return hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]


def path_for(movie_path):
    return os.path.splitext(movie_path)[0] + "_manifest.json"


def read(movie_path):
    p = path_for(movie_path)
    if not os.path.isfile(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write(movie_path, settings, extra=None):
    d = dict(fingerprint=fingerprint(settings), settings=settings, **(extra or {}))
    with open(path_for(movie_path), "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, default=str)


def changed(movie_path, settings):
    """None if there is no manifest, else True / False"""
    m = read(movie_path)
    if m is None:
        return None
    return m.get("fingerprint") != fingerprint(settings)


def diff(movie_path, settings):
    m = read(movie_path) or {}
    old = m.get("settings", {})
    return [k for k in sorted(set(old) | set(settings)) if old.get(k) != settings.get(k)]
