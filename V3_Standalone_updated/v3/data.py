"""Read Dropbox data only. All code imports stay inside this package."""

from pathlib import Path
import json
import numpy as np
from .clocks import index_clock, rev2_sample_clock

HOME = Path(__file__).resolve().parents[1]


def settings():
    return json.loads((HOME / "data_sources.json").read_text())


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def source_data(raw, clock, source):
    t = np.asarray(clock, float)
    y = np.asarray(raw["ecg"], float)
    gaps = np.flatnonzero((np.diff(t) > 3 / float(raw["fs"])) | (np.diff(t) <= 0)) + 1
    if "gap_idx" in raw:
        gaps = np.unique(np.r_[gaps, np.asarray(raw["gap_idx"], int) + 1])
    origin = float(t[0])
    return dict(
        t=t - origin,
        y=y,
        fs=float(raw["fs"]),
        gaps=gaps,
        source=str(source),
        origin=origin,
    )


def load_inputs(subject, collection=None):
    cfg = settings()
    rows = [
        x
        for x in cfg["recordings"]
        if x["subject"] == subject
        and (collection is None or x["collection"] == collection)
    ]
    if not rows:
        raise ValueError(f"No extracted ECG data for {subject}")
    if len(rows) > 1:
        raise ValueError(
            "Choose COLLECTION from: " + str([x["collection"] for x in rows])
        )
    row = rows[0]
    p = load_npz(row["patch_ecg"])
    g = load_npz(row["ge_ecg"])
    info = {"patch_clock": "parsed timestamps"}
    if str(p.get("device", "")) == "rev2":
        t, info = rev2_sample_clock(subject, p["t"], cfg["raw_scribe_root"])
        keep = np.r_[True, np.diff(t) > 0]
        p["t"], p["ecg"] = t[keep], p["ecg"][keep]
    return (
        row,
        {
            "patch": source_data(p, p["t"], row["patch_ecg"]),
            "ge": source_data(g, index_clock(g), row["ge_ecg"]),
        },
        info,
    )
