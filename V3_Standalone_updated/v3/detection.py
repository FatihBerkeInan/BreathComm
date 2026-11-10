from pathlib import Path

"""Gap-safe ECG filtering and NeuroKit peak detection."""
import numpy as np
import neurokit2 as nk
from scipy.signal import butter, sosfiltfilt

ORDER = 4


def detect(data, band):
    """Gap-safe SOS bandpass; NeuroKit method on overlapping 60-s blocks."""
    t, y, fs = data["t"], data["y"], data["fs"]
    valid = np.isfinite(y)
    edges = np.unique(
        np.r_[0, len(y), data["gaps"], np.flatnonzero(np.diff(valid.astype(int))) + 1]
    )
    z = np.full(len(y), np.nan)
    peaks = []
    diagnostics = []
    sos = butter(ORDER, band, btype="bandpass", fs=fs, output="sos")
    for lo, hi in zip(edges[:-1], edges[1:]):
        if not valid[lo] or hi - lo < 5 * fs:
            continue
        z[lo:hi] = sosfiltfilt(sos, y[lo:hi])
        step = int(60 * fs)
        pad = int(2 * fs)
        for left in range(lo, hi, step):
            right = min(hi, left + step)
            a = max(lo, left - pad)
            b = min(hi, right + pad)
            if b - a < 5 * fs:
                continue
            block = z[a:b]
            sign = (
                1
                if np.percentile(block, 99.5) >= abs(np.percentile(block, 0.5))
                else -1
            )
            try:
                _, info = nk.ecg_peaks(
                    sign * block,
                    sampling_rate=int(round(fs)),
                    method="neurokit",
                    correct_artifacts=False,
                )
                found = np.asarray(info["ECG_R_Peaks"], int) + a
                # Snap NeuroKit detections to the strongest local QRS extremum (max 25 ms).
                radius = max(1, int(0.025 * fs))
                snapped = []
                for k in found:
                    q = max(a, k - radius)
                    r = min(b, k + radius + 1)
                    snapped.append(q + int(np.argmax(abs(z[q:r]))))
                found = np.asarray(snapped, int)
                found = found[
                    (found >= left)
                    & (found < right)
                    & (found >= lo + int(0.3 * fs))
                    & (found < hi - int(0.3 * fs))
                ]
                peaks.extend(found.tolist())
                diagnostics.append(
                    dict(
                        start_s=float(t[left]),
                        end_s=float(t[right - 1]),
                        polarity=sign,
                        peaks=len(found),
                    )
                )
            except (ValueError, IndexError, ZeroDivisionError) as e:
                diagnostics.append(dict(start_s=float(t[left]), error=str(e), peaks=0))
    # Resolve any overlap-boundary duplicates using QRS amplitude, never synthesize beats.
    peaks = np.unique(peaks).astype(int)
    chosen = []
    for p in peaks:
        if chosen and t[p] - t[chosen[-1]] < 0.25:
            if abs(z[p]) > abs(z[chosen[-1]]):
                chosen[-1] = p
        else:
            chosen.append(p)
    data["filtered"] = z
    data["peaks"] = np.asarray(chosen, int)
    data["detector_blocks"] = diagnostics
    print(
        f"{Path(data['source']).name}: {len(chosen)} NeuroKit peaks; {t[-1]/60:.2f} min",
        flush=True,
    )
    return data
