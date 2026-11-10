"""Feasibility test: reconstruct the spirometer volume waveform from ECG + EMG.

Dataset: Biagetti et al. (2019), Data in Brief 25:104217, CC BY 4.0.
8 healthy adults; spirometer airflow (AD Instruments ML311 + MLT1000L flow head) and
diaphragm surface EMG (lowest right intercostal space, midclavicular line), both 2 kHz,
recorded simultaneously during deep / normal / quiet breathing.

There is no separate ECG lead: the EMG electrode picks up the heart's QRS complexes, so
the ECG is DERIVED from the same channel (5-40 Hz band) and the EMG proper is taken from
the 30-450 Hz band with the QRS complexes blanked out.

Model: ridge regression from lagged features (3 s of history + 0.5 s ahead) to volume,
trained and tested within each subject with blocked 5-fold cross-validation (3 s guard
gap). Feature sets: ECG only (heart rate + R amplitude), EMG only (RMS envelope), both.
Chance level: same pipeline with the features circularly shifted against the target.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.signal as ss
from scipy.interpolate import interp1d
from scipy.ndimage import uniform_filter1d
from scipy.stats import pearsonr, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from breathcomm.analysis import detect_breaths  # noqa: E402  (same breath detector as the app)

DATA = ROOT / "data" / "diaphragmatic_sEMG"
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)
FS = 2000
FS_M = 20                      # model rate (Hz)
DEC = FS // FS_M
LAGS = np.arange(-60, 11)      # in 50 ms steps: 3 s past ... 0.5 s future
ALPHAS = [1, 10, 100, 1000, 10000]
SETS = {"ECG": ["hr", "ramp"], "EMG": ["env"], "ECG+EMG": ["hr", "ramp", "env"]}
rng = np.random.default_rng(0)


# ------------------------------------------------------------------ signals
def bandpass(x, lo, hi, order=4):
    b, a = ss.butter(order, [lo, hi], btype="band", fs=FS)
    return ss.filtfilt(b, a, x)


def reference_volume(flow):
    """Spirometer flow (L/s) -> volume above end-expiratory level (L).

    The flow head output is quantized (0.123 L/s steps) with a resting offset, so the
    plain integral drifts. Standard breath-by-breath correction: integrate, find the
    end-expiratory troughs, and subtract a piecewise-linear baseline through them.
    """
    hist, edges = np.histogram(flow, bins=np.arange(flow.min(), flow.max() + 0.01, 0.01))
    offset = edges[np.argmax(hist)] + 0.005            # resting flow level (device offset)
    b, a = ss.butter(4, 10, fs=FS)
    f = ss.filtfilt(b, a, flow - offset)
    vol = np.cumsum(f) / FS
    b, a = ss.butter(2, 1.0, fs=FS)
    vs = ss.filtfilt(b, a, vol)
    # local detrend for trough prominence: subtract a 20 s running median
    step = FS // 10
    coarse = vs[::step]
    trend = np.interp(np.arange(len(vs)), np.arange(len(coarse)) * step,
                      ss.medfilt(coarse, 201))
    span = np.percentile(vs - trend, 95) - np.percentile(vs - trend, 5)
    tr, _ = ss.find_peaks(-(vs - trend), distance=int(1.2 * FS), prominence=0.15 * span)
    anchors = np.concatenate(([0], tr, [len(vs) - 1]))
    base = np.interp(np.arange(len(vs)), anchors, vs[anchors])
    return vs - base, f, offset


def r_peaks(ecg):
    pol = 1 if np.percentile(ecg, 99.5) >= -np.percentile(ecg, 0.5) else -1
    x = pol * ecg
    pk, _ = ss.find_peaks(x, distance=int(0.33 * FS), prominence=0.4 * np.percentile(x, 99.5))
    rr = np.diff(pk) / FS
    keep = np.ones(len(pk), bool)
    keep[1:] &= rr > 0.6 * np.median(rr)              # drop double detections
    return pk[keep], x


def emg_envelope(emg, pk):
    x = bandpass(emg, 30, 450)
    mask = np.ones_like(x)
    for p in pk:                                       # blank QRS (-40 ms, +80 ms)
        mask[max(0, p - int(0.04 * FS)): p + int(0.08 * FS)] = 0
    w = int(0.1 * FS)
    num = np.maximum(uniform_filter1d(x ** 2 * mask, w), 0.0)   # clip float round-off
    den = np.maximum(uniform_filter1d(mask, w), 1e-3)
    return np.sqrt(num / den)


def to_model_rate(x):
    n = len(x) // DEC * DEC
    return x[:n].reshape(-1, DEC).mean(axis=1)


def subject_features(sid):
    m = sio.loadmat(DATA / f"S{sid}.mat")
    air, emg_raw = m["air_breathing"], m["emg_breathing"]
    t = air[:, 0]
    flow = air[:, 1]
    emg = np.interp(t, emg_raw[:, 0], emg_raw[:, 1])  # put EMG on the spirometer clock
    vol, flow_c, offset = reference_volume(flow)
    ecg = bandpass(emg, 5, 40)
    pk, ecg_pos = r_peaks(ecg)
    tb = pk / FS
    hr_beats = 60 / np.diff(tb)
    tm = (np.arange(len(t) // DEC) + 0.5) / FS_M
    hr = interp1d(tb[1:], hr_beats, kind="linear", bounds_error=False,
                  fill_value=(hr_beats[0], hr_beats[-1]))(tm)
    ramp = interp1d(tb, ecg_pos[pk], kind="linear", bounds_error=False,
                    fill_value=(ecg_pos[pk[0]], ecg_pos[pk[-1]]))(tm)
    env = to_model_rate(emg_envelope(emg, pk))
    return {
        "t": tm, "vol": to_model_rate(vol), "flow": to_model_rate(flow_c),
        "hr": hr, "ramp": ramp, "env": env,
        "n_beats": len(pk), "hr_median": float(np.median(hr_beats)), "flow_offset": float(offset),
        "raw": {"t": t, "flow": flow_c, "emg": emg, "ecg": ecg, "pk": pk},
    }


# ------------------------------------------------------------------ model
def lagged(F):
    """F: (n, k) standardized features -> (n, k*len(LAGS)) with edge padding."""
    n = len(F)
    cols = []
    for L in LAGS:                                     # L<0: past, L>0: future
        idx = np.clip(np.arange(n) + L, 0, n - 1)
        cols.append(F[idx])
    return np.hstack(cols)


def blocks(n, k=5):
    edges = np.linspace(0, n, k + 1).astype(int)
    return [(edges[i], edges[i + 1]) for i in range(k)]


def fit_predict(F, y, gap=int(3 * FS_M)):
    """Blocked k-fold: out-of-fold predictions of y from lagged features."""
    n = len(y)
    pred = np.empty(n)
    for a, b in blocks(n):
        train = np.ones(n, bool)
        train[max(0, a - gap): min(n, b + gap)] = False
        mu, sd = F[train].mean(0), F[train].std(0) + 1e-12
        X = lagged((F - mu) / sd)
        ym = y[train].mean()
        # inner blocked CV for ridge alpha
        tr_idx = np.flatnonzero(train)
        best, best_err = ALPHAS[0], np.inf
        inner = np.array_split(tr_idx, 4)
        for al in ALPHAS:
            err = 0.0
            for v in inner:
                tr2 = np.setdiff1d(tr_idx, np.arange(v[0] - gap, v[-1] + gap))
                mdl = Ridge(alpha=al).fit(X[tr2], y[tr2] - ym)
                err += np.sum((mdl.predict(X[v]) + ym - y[v]) ** 2)
            if err < best_err:
                best, best_err = al, err
        mdl = Ridge(alpha=best).fit(X[train], y[train] - ym)
        pred[a:b] = mdl.predict(X[a:b]) + ym
    return pred


def wave_metrics(y, p):
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    span = float(np.percentile(y, 95) - np.percentile(y, 5))
    return {"r": float(pearsonr(y, p)[0]), "rmse_L": rmse, "nrmse_pct": 100 * rmse / span}


def breath_metrics(t, y, p):
    res = detect_breaths(t, y)
    if res is None:
        return None
    vt_true, vt_pred = [], []
    for b in res["breaths"]:
        m = (t >= b["onset"]) & (t <= b["onset"] + b["t_insp"] + b["t_exp"])
        if m.sum() < 5:
            continue
        vt_true.append(y[m].max() - y[m].min())
        vt_pred.append(p[m].max() - p[m].min())
    vt_true, vt_pred = np.array(vt_true), np.array(vt_pred)
    # deep vs normal: 1-D two-means split of the true tidal volumes
    s = np.sort(np.log(vt_true))
    costs = [np.var(s[:i]) * i + np.var(s[i:]) * (len(s) - i) for i in range(2, len(s) - 1)]
    thr = np.exp((s[np.argmin(costs) + 1] + s[np.argmin(costs) + 2]) / 2)
    deep = vt_true > thr
    auc = float(roc_auc_score(deep, vt_pred)) if 3 <= deep.sum() <= len(deep) - 3 else np.nan
    return {"n_breaths": int(len(vt_true)), "vt_r": float(pearsonr(vt_true, vt_pred)[0]),
            "n_deep": int(deep.sum()), "deep_auc": auc, "vt_true": vt_true.tolist(),
            "vt_pred": vt_pred.tolist(), "deep": deep.tolist()}


# ------------------------------------------------------------------ run
def main():
    results, examples = [], {}
    for sid in range(1, 9):
        d = subject_features(sid)
        y = d["vol"]
        row = {"subject": f"S{sid}", "beats": d["n_beats"], "hr_median": round(d["hr_median"], 1),
               "duration_s": round(len(y) / FS_M, 1)}
        preds = {}
        for name, keys in SETS.items():
            F = np.column_stack([d[k] for k in keys])
            p = fit_predict(F, y)
            preds[name] = p
            wm = wave_metrics(y, p)
            bm = breath_metrics(d["t"], y, p)
            # chance: circularly shift features against the target (>= 30 s), 10 times
            chance = []
            for _ in range(10):
                sh = rng.integers(int(30 * FS_M), len(y) - int(30 * FS_M))
                chance.append(pearsonr(y, fit_predict(np.roll(F, sh, axis=0), y))[0])
            row[name] = {**wm, "chance_r": float(np.mean(chance)),
                         **({k: v for k, v in bm.items() if k not in ("vt_true", "vt_pred", "deep")} if bm else {})}
            row[name + "_breaths"] = bm
            # flow reconstruction (secondary)
            pf = fit_predict(F, d["flow"])
            row[name]["flow_r"] = float(pearsonr(d["flow"], pf)[0])
        examples[sid] = {"t": d["t"], "vol": y, **{k: v for k, v in preds.items()},
                         "env": d["env"], "hr": d["hr"], "ramp": d["ramp"]}
        results.append(row)
        print(f"S{sid}: " + "  ".join(f"{k}: r={row[k]['r']:.2f} (chance {row[k]['chance_r']:.2f}) "
                                      f"NRMSE={row[k]['nrmse_pct']:.0f}% VTr={row[k].get('vt_r', np.nan):.2f} "
                                      f"AUC={row[k].get('deep_auc', np.nan):.2f}" for k in SETS), flush=True)

    # group summary + paired tests (n = 8, exact Wilcoxon signed-rank)
    summ = {}
    for k in SETS:
        for metric in ("r", "chance_r", "rmse_L", "nrmse_pct", "vt_r", "deep_auc", "flow_r"):
            v = np.array([r[k].get(metric, np.nan) for r in results], float)
            summ[f"{k}|{metric}"] = (float(np.nanmean(v)), float(np.nanstd(v, ddof=1)))
    tests = {}
    for a, b in (("ECG+EMG", "EMG"), ("ECG+EMG", "ECG"), ("EMG", "ECG")):
        for metric in ("r", "nrmse_pct"):
            va = np.array([r[a][metric] for r in results]); vb = np.array([r[b][metric] for r in results])
            tests[f"{a} vs {b} [{metric}]"] = float(wilcoxon(va, vb).pvalue)
    for k in SETS:
        va = np.array([r[k]["r"] for r in results]); vb = np.array([r[k]["chance_r"] for r in results])
        tests[f"{k} vs chance [r]"] = float(wilcoxon(va, vb).pvalue)

    with open(OUT / "results.json", "w") as f:
        json.dump({"per_subject": results, "summary": summ, "tests": tests}, f, indent=2)
    np.savez_compressed(OUT / "examples.npz", **{f"S{s}_{k}": v for s, d in examples.items() for k, v in d.items()})
    print("\nSUMMARY (mean ± SD over 8 subjects)")
    for k, (m, s) in summ.items():
        print(f"  {k:28s} {m:7.3f} ± {s:.3f}")
    print("\nWilcoxon signed-rank (n = 8)")
    for k, p in tests.items():
        print(f"  {k:32s} p = {p:.4f}")


if __name__ == "__main__":
    main()
