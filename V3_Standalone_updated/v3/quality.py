"""Amplitude and RR eligibility; original detections remain intact."""

import numpy as np
import pandas as pd


def peak_quality(data):
    """Keep every detection; create alignment-only amplitude and RR masks."""
    peaks = data["peaks"]
    times = data["t"][peaks]
    amplitude = abs(data["filtered"][peaks])
    positive = amplitude[np.isfinite(amplitude) & (amplitude > 0)]
    global_median = float(np.median(positive)) if len(positive) else 1.0
    logs = np.log(np.maximum(amplitude, 1e-12))
    # A robust, slowly varying reference accommodates changes in electrode contact.
    series = pd.Series(logs)
    center = (
        series.rolling(61, center=True, min_periods=9).median().fillna(np.median(logs))
    )
    deviation = abs(series - center)
    mad = (
        deviation.rolling(61, center=True, min_periods=9)
        .median()
        .fillna(np.median(deviation))
    )
    width = np.clip(4 * 1.4826 * mad.to_numpy(), np.log(1.5), np.log(2.5))
    lower = np.exp(center.to_numpy() - width)
    upper = np.exp(center.to_numpy() + width)
    amp_ok = (
        np.isfinite(amplitude)
        & (amplitude >= lower)
        & (amplitude <= upper)
        & (amplitude >= 0.25 * global_median)
        & (amplitude <= 4 * global_median)
    )
    rr = np.diff(times)
    crosses = np.searchsorted(data["gaps"], peaks[1:], side="right") != np.searchsorted(
        data["gaps"], peaks[:-1], side="right"
    )
    physiological = (rr >= 0.30) & (rr <= 1.80) & ~crosses
    typical = (
        pd.Series(np.where(physiological, rr, np.nan))
        .rolling(61, center=True, min_periods=9)
        .median()
    )
    fallback = float(np.nanmedian(np.where(physiological, rr, np.nan)))
    typical = typical.fillna(fallback).to_numpy()
    rr_reasonable = physiological & (
        abs(rr - typical) <= np.maximum(0.04, 0.20 * typical)
    )
    usable_rr = rr_reasonable & amp_ok[:-1] & amp_ok[1:]
    # No new interval is formed across a rejected detection.
    peak_ok = amp_ok & (np.r_[usable_rr, False] | np.r_[False, usable_rr])
    table = pd.DataFrame(
        dict(
            peak_number=np.arange(len(peaks)),
            sample_index=peaks,
            time_s=times,
            amplitude_abs=amplitude,
            amplitude_lower=lower,
            amplitude_upper=upper,
            amplitude_eligible=amp_ok,
            alignment_eligible=peak_ok,
        )
    )
    table["exclusion_reason"] = np.where(
        ~amp_ok,
        "amplitude outlier",
        np.where(~peak_ok, "no reasonable adjacent RR", ""),
    )
    data["peak_eligible"] = peak_ok
    data["rr_eligible"] = usable_rr
    data["quality_table"] = table
    return table


def rr_table(data):
    if "peak_eligible" not in data:
        peak_quality(data)
    p = data["peaks"]
    t = data["t"]
    return pd.DataFrame(
        dict(
            start_peak_number=np.arange(len(p) - 1),
            end_peak_number=np.arange(1, len(p)),
            peak_index=p[1:],
            time_s=t[p[1:]],
            rr_s=np.diff(t[p]),
            endpoints_amplitude_eligible=data[
                "quality_table"
            ].amplitude_eligible.to_numpy()[:-1]
            & data["quality_table"].amplitude_eligible.to_numpy()[1:],
            valid_rr=data["rr_eligible"],
        )
    )
