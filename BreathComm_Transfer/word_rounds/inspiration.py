"""Calibration and targets for an inspiration-only analog sensor.

An inactive interval cannot distinguish expiration from a breath hold.
"""
from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.ndimage import uniform_filter1d

from breathcomm.templates import Baseline, Template


# End-to-onset intervals, in seconds before the existing 12-second compression.
# Each template has a distinct ordered pair, independent of amplitude and length.
GAP_PAIRS_S = {
    'T01': (.6, 1.2), 'T02': (.6, 1.8), 'T03': (.6, 2.4),
    'T04': (1.2, .6), 'T05': (1.2, 1.8), 'T06': (1.2, 2.4),
    'T07': (1.8, .6), 'T08': (1.8, 1.2), 'T09': (1.8, 2.4),
    'T10': (2.4, .6), 'T11': (2.4, 1.2), 'T12': (2.4, 1.8),
}


def sensor_template_config(cfg):
    """Change only the requested level factors in the sensor-mode app."""
    return replace(cfg, depth_levels={'S': .75, 'M': 1.25, 'D': 1.75},
                   length_factors={'short': .5, 'normal': 1., 'long': 1.5})


@dataclass
class InspirationBaseline(Baseline):
    inactive_gap_s: float = 2.0

    def to_dict(self):
        result = asdict(self)
        result.pop('t_exp')  # Legacy base-class field is not a measurement here.
        result.update(signal_semantics='inspiration_only', expiration_measured=False,
                      rate_definition='inspiration_onset_frequency',
                      inactive_meaning='expiration_or_hold_not_distinguished')
        return result


def detect_inspirations(t, signal):
    t, signal = np.asarray(t, float), np.asarray(signal, float)
    valid = np.isfinite(t) & np.isfinite(signal)
    t, signal = t[valid], signal[valid]
    if len(t) < 50 or np.any(np.diff(t) < -1e-6) or t[-1]-t[0] < 2:
        return None
    keep = np.r_[True, np.diff(t) > 1e-6]
    t, signal = t[keep], signal[keep]
    # Detection copy only. Original recorded samples are never resampled.
    grid = np.arange(t[0], t[-1], .01)
    raw = np.interp(grid, t, signal)
    # Estimate sensor noise before smoothing, so smoothed random noise is not
    # mistaken for small breathing pulses. Flat inactive intervals dominate this
    # robust estimate for the supported inspiration-only waveform.
    noise = float(np.median(np.abs(np.diff(raw)))) / (.6745*np.sqrt(2))
    y = uniform_filter1d(raw, size=9, mode='nearest')
    base = float(np.percentile(y, 10))
    y = y-base
    span = float(np.percentile(y, 95))
    on = max(.12*span, 6*noise, 1e-6)
    off = on*.5
    if span <= on:
        return None
    events = []
    start = None
    # An inspiration already in progress at the left edge has unknown onset.
    clipped = y[0] > off
    for i, value in enumerate(y):
        if clipped:
            if value <= off:
                clipped = False
            continue
        if start is None and value >= on:
            start = i
        elif start is not None and value <= off:
            if events and grid[start]-events[-1]['end'] < .2:
                previous = events.pop()
                start = int(round((previous['onset']-grid[0])/.01))
            events.append(dict(onset=float(grid[start]), end=float(grid[i]),
                               inspiration_s=float(grid[i]-grid[start]),
                               amplitude=float(y[start:i+1].max())))
            start = None
    # No artificial end is assigned to a pulse clipped at the right edge.
    events = [e for e in events if e['inspiration_s'] >= .25]
    if len(events) < 2:
        return None
    periods = np.diff([e['onset'] for e in events])
    gaps = np.array([b['onset']-a['end'] for a,b in zip(events, events[1:])])
    amplitude = np.array([e['amplitude'] for e in events])
    duration = np.array([e['inspiration_s'] for e in events])
    return dict(n_breaths=len(events), n_inspirations=len(events),
                amplitude=float(amplitude.mean()), amplitude_sd=float(amplitude.std()),
                t_insp=float(duration.mean()), t_insp_sd=float(duration.std()),
                inactive_gap_s=float(gaps.mean()), inactive_gap_sd=float(gaps.std()),
                breath_duration=float(periods.mean()), breath_duration_sd=float(periods.std()),
                rate_bpm=float(60/periods.mean()), breaths=events,
                signal_semantics='inspiration_only', expiration_measured=False,
                inactive_meaning='expiration_or_hold_not_distinguished',
                detection_threshold=float(on), detection_baseline=float(base))


@dataclass
class InspirationPulse:
    index: int
    depth: str
    length: str
    shape: str
    amplitude: float
    inspiration_s: float
    inactive_s: float
    start: float = 0.

    @property
    def duration(self):
        return self.inspiration_s+self.inactive_s


def build_inspiration_template(spec, baseline, cfg):
    pulses = []
    gaps = GAP_PAIRS_S[spec.template_id]
    for i, b in enumerate(spec.breaths):
        factor = cfg.length_factors[b.length]
        pulses.append(InspirationPulse(i+1, b.depth, b.length,
            'smooth',
            cfg.depth_levels[b.depth]*baseline.amplitude,
            float(np.clip(baseline.t_insp*factor, *cfg.ti_limits)),
            gaps[i] if i < 2 else float(np.clip(baseline.inactive_gap_s, .2, 4.5))))
    body = sum(p.duration for p in pulses)
    scale = min(1., (cfg.max_duration_s-cfg.tail_s)/body)
    cursor = 0.
    for p in pulses:
        p.inspiration_s *= scale
        p.inactive_s *= scale
        p.start = cursor
        cursor += p.duration
    t = np.linspace(0, cursor+cfg.tail_s, int(np.ceil((cursor+cfg.tail_s)*cfg.fs))+1)
    v = np.zeros_like(t)
    for p in pulses:
        m = (t>=p.start) & (t<p.start+p.inspiration_s)
        x = (t[m]-p.start)/p.inspiration_s
        shape = np.sin(np.pi*x)**2
        v[m] = p.amplitude*shape
    template = Template(spec, pulses, t, v, baseline)
    template.description = 'Three inspiration pulses; baseline intervals are expiration or hold, not distinguished.'
    return template
