"""ECG overlay, aligned RR intervals, and peak timing residuals."""

import numpy as np
from IPython.display import display
from .quality import rr_table


def plot_alignment(run, start_ge_minute=None, window_seconds=10):
    channels = run["channels"]
    result = run["result"]
    matched_pairs = run["pairs"]
    SUBJECT = run["subject"]
    START_GE_MINUTE = start_ge_minute
    WINDOW_SECONDS = window_seconds
    import matplotlib.pyplot as plt

    patch = channels["patch"]
    monitor = channels["ge"]
    patch_time = result["offset_s"] + result["rate"] * patch["t"]
    monitor_time = monitor["t"]
    if START_GE_MINUTE is None:
        center = float(np.median(matched_pairs.predicted_ge_s))
    else:
        center = float(START_GE_MINUTE) * 60.0
    left = center - WINDOW_SECONDS / 2
    right = center + WINDOW_SECONDS / 2

    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    for data, times, color, label in [
        (monitor, monitor_time, "#bd4058", "GE lead II"),
        (patch, patch_time, "#087e8b", "SCRIBE"),
    ]:
        sample = data["filtered"][:: max(1, len(data["filtered"]) // 100000)]
        finite = sample[np.isfinite(sample)]
        midpoint = float(np.median(finite))
        scale = max(float(np.percentile(np.abs(finite - midpoint), 99)), 1e-12)
        lo = max(0, int(np.searchsorted(times, left)) - 1)
        hi = min(len(times), int(np.searchsorted(times, right)) + 1)
        if hi <= lo:
            continue
        values = (data["filtered"][lo:hi] - midpoint) / scale
        boundaries = data["gaps"][(data["gaps"] > lo) & (data["gaps"] < hi)] - lo
        tx = np.insert(np.asarray(times[lo:hi]), boundaries, np.nan)
        yy = np.insert(np.asarray(values), boundaries, np.nan)
        axes[0].plot(tx - center, yy, color=color, lw=0.9, label=label)
        peak_positions = data["peaks"]
        visible = (times[peak_positions] >= left) & (times[peak_positions] <= right)
        eligible = data["peak_eligible"]
        for mask, marker, marker_color in [
            (visible & eligible, "o", color),
            (visible & ~eligible, "x", "#777777"),
        ]:
            chosen = peak_positions[mask]
            axes[0].plot(
                times[chosen] - center,
                (data["filtered"][chosen] - midpoint) / scale,
                marker,
                color=marker_color,
                ms=3,
                linestyle="none",
            )
    axes[0].set(
        xlim=(left - center, right - center),
        xlabel=f"Seconds relative to GE elapsed minute {center / 60:.3f}",
        ylabel="Scaled 10â€“35 Hz ECG",
        title=f"{SUBJECT}: V3 alignment | {result['status']}",
    )
    axes[0].legend()
    for name, data in channels.items():
        intervals = rr_table(data)
        good = intervals.valid_rr.to_numpy()
        rr_time = intervals.time_s.to_numpy()
        rr_duration = intervals.rr_s.to_numpy()
        if name == "patch":
            rr_time = result["offset_s"] + result["rate"] * rr_time
            rr_duration = result["rate"] * rr_duration
        axes[1].plot(rr_time[good] / 60, rr_duration[good], ".", ms=2, label=name)
    axes[1].set(
        xlabel="GE elapsed minutes (V3-aligned)", ylabel="Eligible RR interval (s)"
    )
    axes[1].legend()
    axes[2].scatter(
        matched_pairs.predicted_ge_s / 60,
        matched_pairs.residual_ms,
        c=np.where(matched_pairs.holdout, "#b66f1b", "#087e8b"),
        s=3,
    )
    axes[2].axhspan(-5, 5, color="#087e8b", alpha=0.12)
    axes[2].axhline(0, color="black", lw=0.6)
    axes[2].set(
        xlabel="GE elapsed minutes",
        ylabel="GE minus prediction (ms)",
        title="Full paired span; orange = odd-minute candidate-selection blocks",
    )
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    display(fig)
    plt.close(fig)
