"""Respiratory target templates.

A template is three breaths described by parameters (depth, length, shape, pause).
Parameters are resolved against the participant's calibrated baseline into
physical units (volume in L, time in s) and rendered as one continuous
volume-like waveform.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class Baseline:
    """Participant's resting breathing, measured on the Calibration screen."""
    amplitude: float = 0.5        # mean tidal volume (L, or device units)
    t_insp: float = 1.5           # mean inspiratory time (s)
    t_exp: float = 2.0            # mean expiratory time (s)
    rate_bpm: float = 15.0
    breath_duration: float = 4.0
    n_breaths: int = 0
    source: str = "default"       # "default" until a calibration is accepted

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = d or {}
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class TemplateGenConfig:
    # Depth levels relative to baseline tidal volume.
    depth_levels: dict = field(default_factory=lambda: {"S": 0.7, "M": 1.0, "D": 1.3})
    # Breath length relative to baseline Ti / Te.
    length_factors: dict = field(default_factory=lambda: {"short": 0.6, "normal": 1.0, "long": 1.35})
    hold_s: float = 0.8               # end-inspiratory hold for "plateau" breaths
    max_duration_s: float = 12.0      # templates longer than this are uniformly time-compressed
    tail_s: float = 0.4               # flat tail after breath 3
    fs: float = 100.0                 # template rendering rate (display/interp only)
    scale_timing_to_baseline: bool = True
    ti_limits: tuple = (0.6, 3.5)
    te_limits: tuple = (0.8, 4.5)


@dataclass(frozen=True)
class BreathSpec:
    depth: str                  # key into depth_levels: "S", "M", "D"
    length: str                 # key into length_factors: "short", "normal", "long"
    shape: str = "smooth"       # "smooth" | "sharp" | "ramp" | "plateau"
    pause_after: float = 0.8    # s of rest before the next breath


@dataclass(frozen=True)
class TemplateSpec:
    template_id: str
    breaths: tuple
    description: str = ""


B = BreathSpec

# Library of distinct three-breath patterns. Words are mapped onto a subset of
# these per participant (see session.make_mapping).
LIBRARY = [
    TemplateSpec("T01", (B("S", "short"), B("D", "long"), B("S", "short")),
                 "small short -> large long -> small short"),
    TemplateSpec("T02", (B("D", "short"), B("S", "long"), B("D", "long")),
                 "large short -> small long -> large long"),
    TemplateSpec("T03", (B("D", "long"), B("D", "short"), B("S", "long")),
                 "large long -> large short -> small long"),
    TemplateSpec("T04", (B("S", "long"), B("M", "short"), B("D", "short")),
                 "small long -> medium short -> large short"),
    TemplateSpec("T05", (B("M", "normal"), B("M", "normal", "plateau"), B("S", "short")),
                 "medium -> medium with breath-hold -> small short"),
    TemplateSpec("T06", (B("D", "short", "sharp", pause_after=1.8), B("S", "short"), B("S", "short")),
                 "quick deep sniff, long pause -> small short -> small short"),
    TemplateSpec("T07", (B("S", "short"), B("S", "short"), B("D", "normal", "plateau")),
                 "small short -> small short -> deep with hold"),
    TemplateSpec("T08", (B("M", "long", "ramp"), B("S", "short", pause_after=0.5), B("M", "long", "ramp")),
                 "slow ramp -> small short -> slow ramp"),
    TemplateSpec("T09", (B("D", "normal", "plateau"), B("S", "short"), B("M", "normal")),
                 "deep with hold -> small short -> medium"),
    TemplateSpec("T10", (B("S", "long"), B("S", "long"), B("D", "short", "sharp")),
                 "small long -> small long -> quick deep"),
    TemplateSpec("T11", (B("M", "short"), B("D", "long", "ramp"), B("M", "short")),
                 "medium short -> deep slow ramp -> medium short"),
    TemplateSpec("T12", (B("D", "long", pause_after=1.6), B("S", "short", pause_after=0.4), B("D", "short")),
                 "deep long, pause -> small short -> deep short"),
]
LIBRARY_BY_ID = {s.template_id: s for s in LIBRARY}


def _rise(shape, x):
    """0 -> 1 over x in [0, 1]."""
    if shape == "sharp":
        return 1.0 - (1.0 - x) ** 2.2
    if shape == "ramp":
        return 0.75 * x + 0.25 * (1.0 - np.cos(np.pi * x)) / 2.0
    return (1.0 - np.cos(np.pi * x)) / 2.0


def _fall(shape, x):
    """1 -> 0 over x in [0, 1]; front-loaded like passive exhalation."""
    if shape == "sharp":
        return (1.0 - x) ** 2.2
    return (1.0 + np.cos(np.pi * x ** 0.75)) / 2.0


@dataclass
class Breath:
    index: int
    depth: str
    length: str
    shape: str
    amplitude: float
    t_insp: float
    t_hold: float
    t_exp: float
    pause_after: float
    start: float = 0.0

    @property
    def duration(self):
        return self.t_insp + self.t_hold + self.t_exp


class Template:
    def __init__(self, spec: TemplateSpec, breaths, t, v, baseline: Baseline):
        self.spec = spec
        self.template_id = spec.template_id
        self.description = spec.description
        self.breaths = breaths
        self.t = t
        self.v = v
        self.duration = float(t[-1])
        self.baseline = baseline

    @property
    def peak(self):
        return float(self.v.max())

    @property
    def breath_starts(self):
        return [b.start for b in self.breaths]

    def value(self, tau):
        """Target value at template-relative time(s) tau; 0 outside the template."""
        return np.interp(tau, self.t, self.v, left=0.0, right=0.0)

    def to_metadata(self):
        return {
            "template_id": self.template_id,
            "description": self.description,
            "duration_s": round(self.duration, 4),
            "breaths": [
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(b).items()}
                for b in self.breaths
            ],
            "baseline": self.baseline.to_dict(),
        }


def build_template(spec: TemplateSpec, baseline: Baseline, cfg: TemplateGenConfig) -> Template:
    ti_base = baseline.t_insp if cfg.scale_timing_to_baseline else 1.5
    te_base = baseline.t_exp if cfg.scale_timing_to_baseline else 2.0
    n = len(spec.breaths)
    breaths = []
    for i, bs in enumerate(spec.breaths):
        f = cfg.length_factors[bs.length]
        breaths.append(Breath(
            index=i + 1, depth=bs.depth, length=bs.length, shape=bs.shape,
            amplitude=cfg.depth_levels[bs.depth] * baseline.amplitude,
            t_insp=float(np.clip(ti_base * f, *cfg.ti_limits)),
            t_hold=cfg.hold_s if bs.shape == "plateau" else 0.0,
            t_exp=float(np.clip(te_base * f, *cfg.te_limits)),
            pause_after=bs.pause_after if i < n - 1 else 0.0,
        ))

    body = sum(b.duration + b.pause_after for b in breaths)
    if body + cfg.tail_s > cfg.max_duration_s:
        k = (cfg.max_duration_s - cfg.tail_s) / body
        for b in breaths:
            b.t_insp *= k
            b.t_hold *= k
            b.t_exp *= k
            b.pause_after *= k

    s = 0.0
    for b in breaths:
        b.start = s
        s += b.duration + b.pause_after
    total = s + cfg.tail_s

    t = np.arange(0.0, total + 0.5 / cfg.fs, 1.0 / cfg.fs)
    v = np.zeros_like(t)
    for b in breaths:
        a, h = b.start, b.start + b.t_insp
        e, z = h + b.t_hold, h + b.t_hold + b.t_exp
        m = (t >= a) & (t < h)
        v[m] = b.amplitude * _rise(b.shape, (t[m] - a) / b.t_insp)
        m = (t >= h) & (t < e)
        v[m] = b.amplitude
        m = (t >= e) & (t < z)
        v[m] = b.amplitude * _fall(b.shape, (t[m] - e) / b.t_exp)
    return Template(spec, breaths, t, v, baseline)


# ---------------------------------------------------------------- schedules
# A schedule maps absolute stream time -> target value (NaN = no target shown).

class RepeatingSchedule:
    """Template repeating forever (training), with a rest gap between repetitions."""

    def __init__(self, template: Template, anchor: float, gap: float = 2.5, flat_before: bool = False):
        self.template = template
        self.anchor = anchor
        self.period = template.duration + gap
        self.flat_before = flat_before

    def __call__(self, ts):
        ts = np.asarray(ts, float)
        tau = ts - self.anchor
        v = self.template.value(np.mod(tau, self.period))
        if self.flat_before:
            v = np.where(tau < 0, 0.0, v)
        return v

    def repetition(self, now):
        return int(np.floor((now - self.anchor) / self.period)) + 1

    def cycle_start(self, now):
        return self.anchor + (self.repetition(now) - 1) * self.period


class SingleSchedule:
    """One presentation starting at `start`; flat inside `window`, NaN outside."""

    def __init__(self, template: Template, start: float, window=None):
        self.template = template
        self.start = start
        self.window = window

    def __call__(self, ts):
        ts = np.asarray(ts, float)
        v = self.template.value(ts - self.start)
        if self.window is not None:
            v = np.where((ts >= self.window[0]) & (ts <= self.window[1]), v, np.nan)
        return v
