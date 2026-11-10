"""Display all available extracted waveform channels on native device clocks."""

from pathlib import Path
import pickle
import numpy as np
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from .data import settings


def draw(t, y, label, start_minute, duration_seconds):
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if t.ndim != 1 or y.ndim != 1 or len(t) != len(y) or not len(t):
        return
    t = t - t[0]
    keep = (
        np.isfinite(t)
        & (t >= start_minute * 60)
        & (t <= start_minute * 60 + duration_seconds)
    )
    x = t[keep]
    v = y[keep]
    if not len(x):
        return
    # Preserve gaps and invalid values. Overview reduction is display-only.
    step = max(1, len(x) // 20000)
    x = x[::step]
    v = v[::step]
    dt = np.median(np.diff(x)) if len(x) > 1 else 1
    gaps = np.flatnonzero((np.diff(x) > 3 * dt) | (np.diff(x) <= 0)) + 1
    x = np.insert(x, gaps, np.nan)
    v = np.insert(v, gaps, np.nan)
    fig, ax = plt.subplots(figsize=(12, 2.5))
    ax.plot(x / 60, v, lw=0.6)
    ax.set(
        title=label,
        xlabel="Minutes from this recording start (native clock)",
        ylabel="Source units",
    )
    ax.grid(alpha=0.2)
    fig.tight_layout()
    plt.show()


def show_all(subject, start_minute=0, duration_seconds=60):
    cfg = settings()
    seen = set()
    count = 0
    for base in cfg["parsed_scribe_roots"]:
        for path in sorted((Path(base) / subject).rglob("PARSED_*.pkl")):
            # Prefer repaired extraction when both versions exist.
            key = str(path.relative_to(Path(base) / subject))
            if key in seen:
                continue
            seen.add(key)
            with path.open("rb") as f:
                data = pickle.load(f)
            if isinstance(data, dict) and "time" in data:
                t = np.asarray(data["time"])
                for name, y in data.items():
                    if (
                        name not in ("time", "meta")
                        and isinstance(y, np.ndarray)
                        and y.ndim == 1
                        and len(y) == len(t)
                    ):
                        draw(
                            t,
                            y,
                            f"SCRIBE {path.parent.name}: {name}",
                            start_minute,
                            duration_seconds,
                        )
                        count += 1
            elif isinstance(data, (tuple, list)) and len(data) > 1:
                t = np.asarray(data[0], dtype=float) / 4096.0
                for i, y in enumerate(data[1:], 1):
                    if isinstance(y, np.ndarray) and y.ndim == 1 and len(y) == len(t):
                        draw(
                            t,
                            y,
                            f"SCRIBE {path.parent.name}: {path.stem} channel {i}",
                            start_minute,
                            duration_seconds,
                        )
                        count += 1
            del data
    for path in sorted(
        (Path(cfg["ge_root"]) / f"study_{subject}" / "GEWAVE").glob("*.parquet")
    ):
        for channel in pq.read_schema(path).names:
            if channel == "time":
                continue
            try:
                table = pq.read_table(path, columns=["time", channel])
                t = table["time"].to_numpy().astype("datetime64[ns]")
                y = np.asarray(table[channel].to_numpy(), dtype=float)
            except (ValueError, TypeError):
                continue
            valid = ~np.isnat(t)
            if not valid.any():
                continue
            t = t[valid]
            y = y[valid]
            y[np.isclose(y, -6553.6, atol=0.01, rtol=0)] = np.nan
            seconds = (t - t[0]).astype("timedelta64[ns]").astype(np.int64) / 1e9
            sampled = np.isfinite(y)
            draw(
                seconds[sampled],
                y[sampled],
                f"GE {channel}: {path.name}",
                start_minute,
                duration_seconds,
            )
            count += 1
    if not count:
        print("No extracted waveform channels found. Check data_sources.json.")
