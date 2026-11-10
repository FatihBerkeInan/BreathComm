import time

import numpy as np

from breathcomm.acquisition import (C_T, C_VOL, RingBuffer, SimulatedSource, SourceClock,
                                    SpiroProcessor)
from breathcomm.analysis import detect_breaths, match_score
from breathcomm.session import generate_sequence, make_mapping
from breathcomm.templates import LIBRARY, Baseline, TemplateGenConfig, build_template

WORDS = ["YES", "NO", "HELP", "WATER", "STOP", "PAIN", "MORE", "BATHROOM"]


def test_templates_three_breaths_distinct_and_bounded():
    cfg = TemplateGenConfig()
    b = Baseline()
    tpls = [build_template(s, b, cfg) for s in LIBRARY]
    for t in tpls:
        assert len(t.breaths) == 3
        assert t.duration <= cfg.max_duration_s + 1e-6
        assert t.v.min() >= -1e-9 and abs(t.v[0]) < 1e-9 and abs(t.v[-1]) < 1e-9
    # pairwise distinct shapes
    grid = np.linspace(0, 12, 600)
    for i in range(len(tpls)):
        for j in range(i + 1, len(tpls)):
            assert np.abs(tpls[i].value(grid) - tpls[j].value(grid)).max() > 0.05


def test_template_scales_with_baseline():
    cfg = TemplateGenConfig()
    a = build_template(LIBRARY[0], Baseline(amplitude=0.5), cfg)
    b = build_template(LIBRARY[0], Baseline(amplitude=1.0), cfg)
    assert np.isclose(b.peak, 2 * a.peak)


def test_sequence_no_repeats_and_balanced():
    for order in ("block", "shuffle"):
        seq = generate_sequence(WORDS, 10, order, seed=3)
        words = [s["word"] for s in seq]
        assert len(words) == 80
        assert all(words[i] != words[i + 1] for i in range(79))
        assert all(words.count(w) == 10 for w in WORDS)
        for w in WORDS:
            assert [s["repetition"] for s in seq if s["word"] == w] == list(range(1, 11))
    assert generate_sequence(WORDS, 10, "block", 7) == generate_sequence(WORDS, 10, "block", 7)


def test_mapping_unique_and_reproducible():
    ids = [s.template_id for s in LIBRARY]
    m = make_mapping(WORDS, ids, 42)
    assert len(set(m.values())) == len(WORDS)
    assert m == make_mapping(WORDS, ids, 42)


def test_ring_buffer_wrap_and_range():
    rb = RingBuffer(100)
    for k in range(5):
        t = np.arange(k * 30, (k + 1) * 30) / 10.0
        rb.append(np.column_stack([t] + [t] * 4))
    assert rb.total == 150
    last = rb.last(100)
    assert np.all(np.diff(last[:, 0]) > 0) and last[-1, 0] == 14.9
    rb.update_fs_estimate()
    r = rb.range(10.0, 12.0)
    assert np.isclose(r[0, 0], 10.0) and np.isclose(r[-1, 0], 12.0)
    rows, idx = rb.since(140)
    assert len(rows) == 10 and idx == 150


def test_processor_keeps_magnitude():
    t = np.arange(0, 60, 0.002)
    v = 0.4 * (1 - np.cos(2 * np.pi * 0.25 * t)) / 2 + 0.3 + 0.001 * t   # offset + drift
    out = SpiroProcessor("volume", auto_zero=True).process(t, v)
    seg = out[t > 20]
    assert abs((seg.max() - seg.min()) - 0.4) < 0.02      # amplitude preserved
    assert abs(seg.min()) < 0.03                            # end-expiration near 0
    # flow input integrates back to the same amplitude
    flow = np.gradient(v - 0.001 * t, t)
    out2 = SpiroProcessor("flow", auto_zero=True).process(t, flow)
    seg2 = out2[t > 30]
    assert abs((seg2.max() - seg2.min()) - 0.4) < 0.04


def test_detect_breaths_on_synthetic():
    t = np.arange(0, 60, 0.002)
    p = np.mod(t * 0.25, 1)
    v = 0.5 * np.where(p < 0.4, (1 - np.cos(np.pi * p / 0.4)) / 2, (1 + np.cos(np.pi * (p - 0.4) / 0.6)) / 2)
    r = detect_breaths(t, v)
    assert abs(r["rate_bpm"] - 15) < 0.5
    assert abs(r["amplitude"] - 0.5) < 0.02
    assert abs(r["t_insp"] - 1.6) < 0.15 and abs(r["t_exp"] - 2.4) < 0.15


def test_match_score_uses_real_magnitude():
    g = np.sin(np.linspace(0, 3 * np.pi, 500)) ** 2
    assert match_score(g, g) == 1.0
    assert abs(match_score(0.5 * g, g) - 0.5) < 1e-9
    assert match_score(np.zeros_like(g), g) == 0.0


def test_simulator_streams_all_channels():
    rb, clk = RingBuffer(20000), SourceClock()
    src = SimulatedSource(rb, SpiroProcessor(), clk, fs=500)
    src.start()
    time.sleep(1.2)
    src.stop()
    rows = rb.last(rb.total)
    assert 450 < len(rows) < 800
    assert np.isfinite(rows).all()
    assert abs(1 / np.median(np.diff(rows[:, C_T])) - 500) < 1
    assert clk.now() is not None


def test_serial_parser():
    from breathcomm.acquisition import SerialSource
    rb, clk = RingBuffer(1000), SourceClock()
    s = SerialSource(rb, SpiroProcessor(), clk, "COM_TEST")
    a = s.parse_lines([b"timestamp,spiro,ecg,emg", b"12.001, 0.13, 0.0041, 0.028",
                       b"12.006,0.14,0.0047", b"12.006,0.99,0,0", b"12.011,0.16,0.0052,0.035\r"], 0.0)
    assert s.parse_errors == 1
    assert a.shape == (3, 4) and np.allclose(a[:, 0], [12.001, 12.006, 12.011])
    assert np.isnan(a[1, 3])                        # missing EMG column -> NaN
    ms = SerialSource(rb, SpiroProcessor(), clk, "X", columns="spiro,ecg", nominal_fs=500)
    b = ms.parse_lines([b"0.1,1", b"0.2,2", b"0.3,3"], 5.0)   # no timestamp column -> host time
    assert np.allclose(np.diff(b[:, 0]), 0.002) and np.isnan(b[0, 3])
