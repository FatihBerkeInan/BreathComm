"""Breath detection (calibration) and target-vs-measured match score."""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks


def detect_breaths(t, v):
    """Detect breaths in a volume trace.

    Returns a dict of baseline statistics plus the per-breath list, or None if
    fewer than two breaths are found. A breath = trough -> peak (inspiration)
    -> next trough (expiration).
    """
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    t, v = t[ok], v[ok]
    if len(t) < 50:
        return None
    fs = 1.0 / float(np.median(np.diff(t)))
    win = max(1, int(0.25 * fs))
    vs = np.convolve(v, np.ones(win) / win, mode="same")
    span = np.percentile(vs, 95) - np.percentile(vs, 5)
    if span <= 0:
        return None
    prom = 0.25 * span
    dist = max(1, int(0.8 * fs))
    peaks, _ = find_peaks(vs, prominence=prom, distance=dist)
    troughs, _ = find_peaks(-vs, prominence=prom, distance=dist)

    by_onset = {}
    for p in peaks:
        before, after = troughs[troughs < p], troughs[troughs > p]
        if not len(before) or not len(after):
            continue
        a, b = before[-1], after[0]
        br = dict(onset=float(t[a]), t_insp=float(t[p] - t[a]), t_exp=float(t[b] - t[p]),
                  amplitude=float(vs[p] - vs[a]))
        # two peaks sharing one onset trough: keep the larger
        if a not in by_onset or br["amplitude"] > by_onset[a]["amplitude"]:
            by_onset[a] = br
    breaths = [by_onset[k] for k in sorted(by_onset)]
    if len(breaths) < 2:
        return None

    amp = np.array([b["amplitude"] for b in breaths])
    ti = np.array([b["t_insp"] for b in breaths])
    te = np.array([b["t_exp"] for b in breaths])
    dur = ti + te
    onsets = np.array([b["onset"] for b in breaths])
    rate = 60.0 / float(np.mean(np.diff(onsets))) if len(onsets) > 1 else 60.0 / float(dur.mean())
    return {
        "n_breaths": len(breaths),
        "rate_bpm": rate,
        "amplitude": float(amp.mean()), "amplitude_sd": float(amp.std()),
        "breath_duration": float(dur.mean()), "breath_duration_sd": float(dur.std()),
        "t_insp": float(ti.mean()), "t_insp_sd": float(ti.std()),
        "t_exp": float(te.mean()), "t_exp_sd": float(te.std()),
        "breaths": breaths,
    }


def match_score(measured, target):
    """1 - RMS(error)/RMS(target), clipped to [0, 1]. None if not computable.

    Uses absolute magnitudes (no normalisation of the measured trace), so
    breathing half as deep as the target costs ~50%.
    """
    y = np.asarray(measured, float)
    g = np.asarray(target, float)
    m = np.isfinite(y) & np.isfinite(g)
    if m.sum() < 10:
        return None
    ref = float(np.sqrt(np.mean(g[m] ** 2)))
    if ref < 1e-6:
        return None
    err = float(np.sqrt(np.mean((y[m] - g[m]) ** 2)))
    return float(np.clip(1.0 - err / ref, 0.0, 1.0))


def match_label(score):
    if score is None:
        return ""
    if score >= 0.8:
        return "Good match"
    if score >= 0.6:
        return "Fair match"
    return "Keep trying"
