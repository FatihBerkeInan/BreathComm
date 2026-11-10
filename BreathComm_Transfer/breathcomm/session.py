"""Participants, word->template mapping, trial sequences and CSV recording.

Folder layout:

    data/<participant_id>/participant.json          mapping, baseline, calibration history
    data/<participant_id>/calibration_<stamp>.csv   raw calibration stream
    data/<participant_id>/session_<stamp>/
        session.json        config, mapping, baseline, sequence, template params
        sequence.csv        planned trial order
        events.csv          event markers (stream timestamps)
        trials.csv          one row of metadata per saved trial
        raw_stream.csv      every sample received while the experiment ran
        trials/trial_###_<WORD>.csv   per-sample trial data
        trials/trial_###_<WORD>.json  trial metadata incl. template + mapping
"""
from __future__ import annotations

import csv
import json
import random
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from .acquisition import C_ECG, C_EMG, C_RAW, C_T, C_VOL, COLS


def _stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def safe_id(pid: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", pid.strip()) or "P000"


# ------------------------------------------------------------------ mapping

def make_mapping(words, template_ids, seed):
    rng = random.Random(seed)
    if len(template_ids) < len(words):
        raise ValueError("More words than templates in the library")
    return dict(zip(words, rng.sample(list(template_ids), len(words))))


class ParticipantStore:
    def __init__(self, data_root, pid):
        self.pid = safe_id(pid)
        self.folder = Path(data_root) / self.pid
        self.data = {}

    @property
    def path(self):
        return self.folder / "participant.json"

    @classmethod
    def load_or_create(cls, data_root, pid, words, template_ids):
        s = cls(data_root, pid)
        if s.path.exists():
            s.data = json.loads(s.path.read_text())
            mapping = s.data.setdefault("mapping", {})
            missing = [w for w in words if w not in mapping]
            if missing:  # vocabulary grew: assign unused templates
                free = [t for t in template_ids if t not in mapping.values()]
                random.Random().shuffle(free)
                mapping.update(dict(zip(missing, free)))
                s.save()
        else:
            seed = random.SystemRandom().randrange(2 ** 31)
            s.data = {
                "participant_id": s.pid,
                "created": datetime.now().isoformat(timespec="seconds"),
                "mapping": make_mapping(words, template_ids, seed),
                "mapping_seed": seed,
                "baseline": None,
                "calibrations": [],
            }
            s.save()
        return s

    @property
    def mapping(self):
        return self.data["mapping"]

    def randomize_mapping(self, words, template_ids):
        seed = random.SystemRandom().randrange(2 ** 31)
        self.data["mapping"] = make_mapping(words, template_ids, seed)
        self.data["mapping_seed"] = seed
        self.save()

    def set_mapping(self, mapping):
        self.data["mapping"] = dict(mapping)
        self.data["mapping_seed"] = None   # manually edited
        self.save()

    def save(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2))

    def save_calibration(self, rows, result, baseline_dict, columns=None):
        self.folder.mkdir(parents=True, exist_ok=True)
        stamp = _stamp()
        f = self.folder / f"calibration_{stamp}.csv"
        np.savetxt(f, rows, fmt="%.6f", delimiter=",", header=",".join(columns or COLS), comments="")
        summary = {k: v for k, v in result.items() if k != "breaths"}
        self.data["baseline"] = baseline_dict
        self.data.setdefault("calibrations", []).append(
            {"time": datetime.now().isoformat(timespec="seconds"), "file": f.name, **summary})
        self.save()
        return f


# ---------------------------------------------------------------- sequences

def generate_sequence(words, reps, order="block", seed=None):
    """Randomised trial list with no word repeated back-to-back.

    block   - every word once per block of len(words) trials (balanced over time)
    shuffle - fully shuffled, only constraint is no immediate repeats
    Returns [{"trial": n, "word": w, "repetition": k}, ...].
    """
    rng = random.Random(seed)
    words = list(words)
    if len(words) == 1:
        seq = words * reps
    elif order == "block":
        seq = []
        for _ in range(reps):
            block = words[:]
            rng.shuffle(block)
            while seq and block[0] == seq[-1]:
                rng.shuffle(block)
            seq += block
    else:
        for _ in range(1000):
            counts = {w: reps for w in words}
            seq, last = [], None
            while len(seq) < reps * len(words):
                cands = [w for w in words if counts[w] > 0 and w != last]
                if not cands:
                    break
                last = rng.choices(cands, weights=[counts[c] for c in cands])[0]
                counts[last] -= 1
                seq.append(last)
            if len(seq) == reps * len(words):
                break
        else:
            raise RuntimeError("Could not build a sequence without repeats")
    seen = {}
    out = []
    for i, w in enumerate(seq, 1):
        seen[w] = seen.get(w, 0) + 1
        out.append({"trial": i, "word": w, "repetition": seen[w]})
    return out


# ----------------------------------------------------------------- recorder

TRIAL_FIELDS = [
    "participant_id", "trial_number", "target_word", "template_id", "repetition_number",
    "trial_start", "countdown_start", "target_start", "target_end", "trial_end",
    "wall_start", "wall_end", "fs_nominal", "fs_measured", "n_samples",
    "match_score", "feedback_shown", "match_indicator_shown", "file", "template_params",
]

SAMPLE_HEADER = [
    "participant_id", "trial_number", "target_word", "template_id", "repetition_number",
    "timestamp", "phase", "target_waveform_value", "spirometer_value", "spirometer_volume",
    "ECG_value", "EMG_value",
]


class SessionRecorder:
    def __init__(self, participant_folder, participant_id, meta):
        self.pid = participant_id
        self.folder = Path(participant_folder) / f"session_{_stamp()}"
        (self.folder / "trials").mkdir(parents=True, exist_ok=True)
        (self.folder / "session.json").write_text(json.dumps(meta, indent=2, default=str))
        self._ev_file = open(self.folder / "events.csv", "w", newline="")
        self._ev = csv.writer(self._ev_file)
        self._ev.writerow(["participant_id", "trial_number", "event", "timestamp", "wall_time", "info"])
        self._tr_file = open(self.folder / "trials.csv", "w", newline="")
        self._tr = csv.DictWriter(self._tr_file, fieldnames=TRIAL_FIELDS)
        self._tr.writeheader()
        self._raw_file = None
        self._raw_index = 0
        self.n_trials_saved = 0
        self.recent_events = []
        self.last_trial_file = None

    def write_sequence(self, seq):
        with open(self.folder / "sequence.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["trial", "word", "repetition"])
            w.writeheader()
            w.writerows(seq)

    def log_event(self, event, timestamp, trial_number="", info=""):
        wall = datetime.now().isoformat(timespec="milliseconds")
        self._ev.writerow([self.pid, trial_number, event, f"{timestamp:.6f}", wall, info])
        self._ev_file.flush()
        self.recent_events.append((trial_number, event, timestamp))
        del self.recent_events[:-200]

    def start_raw(self, buffer):
        self._raw_file = open(self.folder / "raw_stream.csv", "w", newline="")
        self._raw_file.write(",".join(COLS) + "\n")
        self._raw_index = buffer.total

    def flush_raw(self, buffer):
        if self._raw_file is None:
            return
        rows, self._raw_index = buffer.since(self._raw_index)
        if len(rows):
            np.savetxt(self._raw_file, rows, fmt="%.6f", delimiter=",")
            self._raw_file.flush()

    def save_trial(self, meta, rows, target, phase, template_meta, mapping):
        n = meta["trial_number"]
        name = f"trial_{n:03d}_{meta['target_word']}"
        path = self.folder / "trials" / f"{name}.csv"
        prefix = f"{self.pid},{n},{meta['target_word']},{meta['template_id']},{meta['repetition_number']}"
        with open(path, "w", newline="") as f:
            f.write(",".join(SAMPLE_HEADER) + "\n")
            for r, g, ph in zip(rows, target, phase):
                f.write(f"{prefix},{r[C_T]:.6f},{ph},{g:.6f},{r[C_RAW]:.6f},{r[C_VOL]:.6f},"
                        f"{r[C_ECG]:.6f},{r[C_EMG]:.6f}\n")
        (self.folder / "trials" / f"{name}.json").write_text(json.dumps(
            {**meta, "template": template_meta, "participant_template_mapping": mapping}, indent=2))
        row = {k: meta.get(k, "") for k in TRIAL_FIELDS}
        row["participant_id"] = self.pid
        row["file"] = f"trials/{name}.csv"
        row["template_params"] = json.dumps(template_meta["breaths"])
        self._tr.writerow(row)
        self._tr_file.flush()
        self.n_trials_saved += 1
        self.last_trial_file = path
        return path

    def close(self):
        for f in (self._ev_file, self._tr_file, self._raw_file):
            if f is not None and not f.closed:
                f.close()
