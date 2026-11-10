"""Monitor sample-index clock and SCRIBE packet-clock repair."""

from pathlib import Path
import numpy as np

ECG_FS_REV2 = 256.0
SPP = 19
TICKS = 8192.0
NOMINAL_STEP = 608
GAP_TICKS = 50
SHIFT = 0.1126
CONFIRM = 3


def frame_packets(buf: bytes, data_len: int, meta_len: int, tag: int):
    """Return (starts, events): byte offsets of accepted packets, and resync events."""
    b = np.frombuffer(buf, dtype=np.uint8)
    plen = data_len + meta_len
    n = b.size
    starts, events = [], []
    p = 0
    while p + plen <= n:
        if b[p + data_len] == tag:
            starts.append(p)
            p += plen
            continue
        # lost framing: find the next offset confirmed by CONFIRM consecutive tags
        q = p + 1
        found = None
        while q + CONFIRM * plen <= n:
            if all(b[q + k * plen + data_len] == tag for k in range(CONFIRM)):
                found = q
                break
            q += 1
        events.append(
            {
                "at_byte": int(p),
                "resume_byte": None if found is None else int(found),
                "skipped_bytes": None if found is None else int(found - p),
                "packet_index_before": len(starts),
            }
        )
        if found is None:
            break
        p = found
    return np.asarray(starts, dtype=np.int64), events


def ge_segments(G: dict) -> np.ndarray:
    """Segment id per GE sample: increments after each gap > 10 ms."""
    seg = np.zeros(G["t"].size, np.int32)
    for g in G["gap_idx"]:
        seg[g + 1 :] += 1
    return seg


def index_clock(G: dict) -> np.ndarray:
    """Monitor time as a straight line in sample index, per gap-free segment."""
    seg = ge_segments(G)
    ti = np.empty_like(G["t"])
    for s in np.unique(seg):
        m = np.flatnonzero(seg == s)
        c = np.polyfit(m.astype(float), G["t"][m], 1)
        ti[m] = np.polyval(c, m.astype(float))
    return ti


def rev2_packet_timestamps(pid: str, raw_root) -> np.ndarray:
    with open(Path(raw_root) / pid / "ecg0.irl", "rb") as fh:
        buf = fh.read()
    starts, _ = frame_packets(buf, 57, 7, 0x45)
    b = np.frombuffer(buf, dtype=np.uint8)
    return (
        np.stack([b[s + 58 : s + 62] for s in starts]).copy().view("<u4").ravel()
        / TICKS
    )


def rev2_sample_clock(
    pid: str, t_parsed: np.ndarray, raw_root
) -> tuple[np.ndarray, dict]:
    """Map parser (timestamp) time to sample-count time. Runs of packets are broken where the
    timestamp step departs from nominal by > GAP_TICKS (a genuine gap); each run is anchored at its
    first timestamp and advances at exactly 19 samples / 256 Hz per packet."""
    ts = rev2_packet_timestamps(pid, raw_root)
    steps = np.diff(ts) * TICKS
    brk = np.flatnonzero(np.abs(steps - NOMINAL_STEP) > GAP_TICKS) + 1
    run_id = np.zeros(ts.size, int)
    run_id[brk] = 1
    run_id = np.cumsum(run_id)
    first = np.r_[0, brk]
    k_in_run = np.arange(ts.size) - first[run_id]
    t_sc = (
        ts[first[run_id]] + k_in_run * SPP / ECG_FS_REV2
    )  # sample-count time at each packet end
    idx = SPP * (np.arange(ts.size) + 1.0)
    i = np.interp(t_parsed + SHIFT, ts, idx)  # sample index of each parsed point
    t_new = np.interp(i, idx, t_sc) - SHIFT
    info = {
        "packets": int(ts.size),
        "runs": int(run_id[-1] + 1),
        "short_steps_pct": round(100 * float(np.mean(np.abs(steps - 592) < 1)), 2),
        "timestamp_minus_sample_clock_end_ms": round(
            1000 * float((ts[-1] - ts[0]) - (t_sc[-1] - t_sc[0])), 1
        ),
    }
    return t_new, info
