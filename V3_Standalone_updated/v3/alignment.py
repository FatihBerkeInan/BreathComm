"""V3 RR candidates, affine clock fitting, pairing and identity checks."""

import numpy as np
import pandas as pd
from numba import njit

CONSENSUS_TOLERANCE_S = 0.005


@njit(cache=True)
def _search(x, y, ppms, tol):
    mid = np.median(x)
    best = (-1, -1, -np.inf, -np.inf)
    aa, bb, winner = 0.0, 1.0, 0.0
    for ppm in ppms:
        rate = 1 + ppm * 1e-6
        offsets = y - rate * (x - mid)
        ordered = np.sort(offsets)
        right = 0
        count, width, start, stop = -1, np.inf, 0, 0
        for left in range(len(ordered)):
            while right < len(ordered) and ordered[right] <= ordered[left] + 2 * tol:
                right += 1
            n = right - left
            w = ordered[right - 1] - ordered[left]
            if n > count or (n == count and w < width):
                count, width, start, stop = n, w, left, right
        center = (ordered[start] + ordered[stop - 1]) / 2
        residual = np.abs(offsets - center)
        key = (
            count,
            int(np.sum(residual <= 2 * tol)),
            -np.median(residual[residual <= tol]),
            -abs(ppm),
        )
        if key > best:
            best = key
            aa, bb, winner = center - rate * mid, rate, ppm
    return best, aa, bb, winner


def consensus_clock(x, y, a, b, tol=0.005):
    """Compiled equivalent of Subject19's exhaustive maximum-consensus search."""
    coarse = _search(x, y, np.arange(-1000.0, 1000.001, 5.0), tol)
    fine = _search(
        x,
        y,
        np.arange(
            max(-1000.0, coarse[3] - 5), min(1000.0, coarse[3] + 5) + 0.125, 0.25
        ),
        tol,
    )
    chosen = max((coarse, fine), key=lambda item: item[0])
    return chosen[1], chosen[2]


def seed_offsets(rp, rg, n=16, p_rr_good=None, g_rr_good=None):
    """Same 16-RR fingerprints; cap at 128 distributed valid training windows.
    Short recordings use all windows. No V1/V2 timing enters this search.
    """
    if len(rp) < n + 1 or len(rg) < n + 1:
        raise RuntimeError("Too few detected peaks for 16-RR fingerprints")
    p, g = np.diff(rp), np.diff(rg)
    windows = np.lib.stride_tricks.sliding_window_view(g, n)
    gv = ((windows >= 0.30) & (windows <= 1.80)).all(axis=1)
    gv &= np.lib.stride_tricks.sliding_window_view(g_rr_good, n).all(axis=1)
    starts = []
    for i in range(0, len(p) - n + 1, n // 2):
        if (
            int(rp[i] // 60) % 2 == 0
            and int(rp[i + n] // 60) == int(rp[i] // 60)
            and p_rr_good[i : i + n].all()
        ):
            starts.append(i)
    if len(starts) > 128:
        starts = np.asarray(starts)[np.linspace(0, len(starts) - 1, 128).astype(int)]
    records = []
    for i in starts:
        errors = np.median(abs(windows - p[i : i + n]), axis=1)
        errors[~gv] = np.inf
        for k in np.argsort(errors)[:3]:
            if np.isfinite(errors[k]) and errors[k] < 0.08:
                records.append(
                    dict(
                        patch_anchor=int(i),
                        ge_anchor=int(k),
                        offset_s=float(rg[k] - rp[i]),
                        rr_median_error_s=float(errors[k]),
                    )
                )
    table = pd.DataFrame(records)
    if table.empty:
        raise RuntimeError("Too few valid RR chunks or no candidate below 80 ms")
    table["bin"] = np.round(table.offset_s / 2).astype(int)
    groups = (
        table.groupby("bin")
        .agg(
            votes=("patch_anchor", "nunique"),
            cost=("rr_median_error_s", "median"),
            offset=("offset_s", "median"),
        )
        .sort_values(["votes", "cost"], ascending=[False, True])
    )
    offsets = []
    for row in groups.itertuples():
        if all(abs(row.offset - o) > 1 for o in offsets):
            offsets.append(float(row.offset))
        if len(offsets) == 20:
            break
    return offsets, table


def pair(rp, rg, a, b, tol=0.08, p_good=None, g_good=None):
    """Pair eligible detections only; return their original, uncompressed indices."""
    pi = np.flatnonzero(np.ones(len(rp), bool) if p_good is None else p_good)
    gj = np.flatnonzero(np.ones(len(rg), bool) if g_good is None else g_good)
    if not len(pi) or len(gj) < 2:
        return np.array([], int), np.array([], int)
    pred = a + b * rp[pi]
    good_rg = rg[gj]
    j = np.searchsorted(good_rg, pred).clip(1, len(good_rg) - 1)
    j = np.where(abs(good_rg[j] - pred) < abs(good_rg[j - 1] - pred), j, j - 1)
    d = good_rg[j] - pred
    ii = np.flatnonzero(abs(d) <= tol)
    order = ii[np.argsort(abs(d[ii]))]
    used = set()
    take = []
    for i in order:
        if j[i] not in used:
            used.add(j[i])
            take.append(i)
    ii = np.asarray(sorted(take), int)
    return pi[ii], gj[j[ii]]


def alignment(rp, rg, p_good=None, g_good=None, p_rr_good=None, g_rr_good=None):
    p_good = np.ones(len(rp), bool) if p_good is None else np.asarray(p_good, bool)
    g_good = np.ones(len(rg), bool) if g_good is None else np.asarray(g_good, bool)
    p_rr_good = (
        (p_good[:-1] & p_good[1:]) if p_rr_good is None else np.asarray(p_rr_good, bool)
    )
    g_rr_good = (
        (g_good[:-1] & g_good[1:]) if g_rr_good is None else np.asarray(g_rr_good, bool)
    )
    offsets, seeds = seed_offsets(rp, rg, p_rr_good=p_rr_good, g_rr_good=g_rr_good)
    candidates = []
    for offset in offsets:
        # Count training beat agreements only for the initial local offset search.
        training = rp[((rp // 60).astype(int) % 2 == 0) & p_good]
        grid = offset + np.arange(-1.5, 1.501, 0.01)
        counts = [len(pair(training, rg, o, 1, 0.06, g_good=g_good)[0]) for o in grid]
        a = float(grid[int(np.argmax(counts))])
        b = 1.0
        for _ in range(5):
            i, j = pair(rp, rg, a, b, 0.10, p_good, g_good)
            train = (rp[i] // 60).astype(int) % 2 == 0
            if train.sum() < 30:
                break
            x = rp[i[train]]
            y = rg[j[train]]
            a, b = consensus_clock(x, y, a, b)
        i, j = pair(rp, rg, a, b, 0.08, p_good, g_good)
        hold = (rp[i] // 60).astype(int) % 2 == 1
        resid = rg[j] - (a + b * rp[i])
        con = (
            (np.diff(i) == 1)
            & (np.diff(j) == 1)
            & p_rr_good[i[:-1]]
            & g_rr_good[j[:-1]]
        )
        rrerr = abs(np.diff(rg[j]) - b * np.diff(rp[i]))
        conhold = con & hold[:-1] & hold[1:]
        rrmatch = float(np.mean(rrerr[conhold] < 0.020)) if conhold.any() else 0.0
        expected = int(
            np.sum(
                p_good
                & ((rp // 60).astype(int) % 2 == 1)
                & (a + b * rp >= rg[0])
                & (a + b * rp <= rg[-1])
            )
        )
        recall = float(hold.sum() / max(expected, 1))
        jitter = (
            float(np.median(abs(resid[hold] - np.median(resid[hold]))) * 1000)
            if hold.any()
            else np.inf
        )
        close5 = int((hold & (abs(resid) <= CONSENSUS_TOLERANCE_S)).sum())
        close10 = int((hold & (abs(resid) <= 0.010)).sum())
        train_mask = ~hold
        train_close5 = int((train_mask & (abs(resid) <= CONSENSUS_TOLERANCE_S)).sum())
        score = float(close5 / max(expected, 1))
        candidates.append(
            dict(
                offset_s=a,
                rate=b,
                ppm=1e6 * (b - 1),
                pairs=len(i),
                holdout_pairs=int(hold.sum()),
                holdout_pair_fraction=recall,
                holdout_consecutive_intervals=int(conhold.sum()),
                holdout_rr_agree_20ms=rrmatch,
                holdout_residual_mad_ms=jitter,
                holdout_close_pairs_5ms=close5,
                holdout_close_pairs_10ms=close10,
                training_close_pairs_5ms=train_close5,
                score=score,
            )
        )
    ranked = pd.DataFrame(candidates).sort_values(
        [
            "holdout_close_pairs_5ms",
            "holdout_close_pairs_10ms",
            "training_close_pairs_5ms",
        ],
        ascending=False,
    )
    # Merge duplicate hypotheses, while preserving alternative whole-beat locks.
    unique = []
    for row in ranked.to_dict("records"):
        if all(
            abs(
                (row["offset_s"] - old["offset_s"])
                + (row["rate"] - old["rate"]) * np.median(rp)
            )
            > 0.20
            for old in unique
        ):
            unique.append(row)
    ranked = pd.DataFrame(unique)
    best = ranked.iloc[0].to_dict()
    i, j = pair(rp, rg, best["offset_s"], best["rate"], 0.08, p_good, g_good)
    # Independent RR identity diagnostic around the winning beat assignment.
    hold = (rp[i] // 60).astype(int) % 2 == 1
    con = np.flatnonzero(
        (np.diff(i) == 1)
        & (np.diff(j) == 1)
        & hold[:-1]
        & hold[1:]
        & p_rr_good[i[:-1]]
        & g_rr_good[j[:-1]]
    )
    fingerprint = []
    for k in range(-5, 6):
        jj = j[con] + k
        m = (jj >= 0) & (jj + 1 < len(rg))
        valid = np.flatnonzero(m)
        m[valid] &= g_rr_good[jj[valid]]
        err = abs(
            (rg[jj[m] + 1] - rg[jj[m]])
            - best["rate"] * (rp[i[con[m]] + 1] - rp[i[con[m]]])
        )
        fingerprint.append(
            dict(
                beat_shift=k,
                median_rr_error_ms=float(np.median(err) * 1000) if len(err) else np.nan,
                intervals=len(err),
            )
        )
    fp = pd.DataFrame(fingerprint)
    zero = float(fp.loc[fp.beat_shift == 0, "median_rr_error_ms"].iloc[0])
    other = float(fp.loc[fp.beat_shift != 0, "median_rr_error_ms"].min())
    margin = other / max(zero, 1e-6)
    second = float(ranked.iloc[1].score) if len(ranked) > 1 else np.nan
    residual = 1000 * (rg[j] - best["offset_s"] - best["rate"] * rp[i])
    eligible_overlap = int(
        np.sum(
            p_good
            & (best["offset_s"] + best["rate"] * rp >= rg[0])
            & (best["offset_s"] + best["rate"] * rp <= rg[-1])
        )
    )
    best.update(
        fit_objective="maximize training pairs within +/-5 ms; rank candidate clocks by held-out close-pair count, not average error",
        consensus_tolerance_ms=5.0,
        eligible_patch_peaks_in_overlap=eligible_overlap,
        pairs_within_5ms=int((abs(residual) <= 5.0).sum()),
        pairs_within_10ms=int((abs(residual) <= 10.0).sum()),
        pairs_within_20ms=int((abs(residual) <= 20.0).sum()),
        median_absolute_error_ms=float(np.median(abs(residual))),
        fingerprint_margin=margin,
        runner_up_score=second,
        status=(
            "supported by held-out RR checks"
            if best["holdout_pairs"] >= 50
            and best["holdout_pair_fraction"] >= 0.70
            and best["holdout_rr_agree_20ms"] >= 0.70
            and margin >= 1.5
            and (not np.isfinite(second) or best["score"] >= 1.1 * second)
            else "ambiguous candidate: independent review required"
        ),
    )
    pairs = pd.DataFrame(
        dict(
            patch_peak_number=i,
            ge_peak_number=j,
            patch_time_s=rp[i],
            ge_time_s=rg[j],
            predicted_ge_s=best["offset_s"] + best["rate"] * rp[i],
            residual_ms=residual,
            within_5ms=abs(residual) <= 5.0,
            within_10ms=abs(residual) <= 10.0,
            holdout=hold,
        )
    )
    return best, pairs, ranked, seeds, fp
