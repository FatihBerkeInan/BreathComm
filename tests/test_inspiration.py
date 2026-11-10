import numpy as np

from breathcomm.templates import LIBRARY, TemplateGenConfig
from word_rounds.acquisition import ZeroedFlowProcessor
from word_rounds.inspiration import (InspirationBaseline, build_inspiration_template,
                                     detect_inspirations, sensor_template_config, GAP_PAIRS_S)


def test_revised_levels_shapes_and_independent_gap_codes():
    original = TemplateGenConfig()
    cfg = sensor_template_config(original)
    assert original.depth_levels == {'S': .7, 'M': 1., 'D': 1.3}
    assert cfg.depth_levels == {'S': .75, 'M': 1.25, 'D': 1.75}
    assert cfg.length_factors == {'short': .5, 'normal': 1., 'long': 1.5}
    assert cfg.max_duration_s == original.max_duration_s
    assert cfg.ti_limits == original.ti_limits
    assert len(set(GAP_PAIRS_S.values())) == len(LIBRARY)
    baseline = InspirationBaseline(amplitude=100, t_insp=1.5, inactive_gap_s=1)
    for spec in LIBRARY:
        target = build_inspiration_template(spec, baseline, cfg)
        assert target.duration <= 12.01
        for p in target.breaths:
            assert p.shape == 'smooth'
            assert p.amplitude == 100*cfg.depth_levels[p.depth]
            fractions = np.array([.25, .5, .75])
            expected = p.amplitude*np.sin(np.pi*fractions)**2
            np.testing.assert_allclose(target.value(p.start+p.inspiration_s*fractions),
                                       expected, atol=.1)
        np.testing.assert_allclose([p.inactive_s for p in target.breaths[:2]],
                                   GAP_PAIRS_S[spec.template_id])


def pulse_signal(t, starts, duration=2):
    signal = np.zeros_like(t)
    for start in starts:
        m = (t >= start) & (t < start+duration)
        signal[m] = 100*np.sin(np.pi*(t[m]-start)/duration)**2
    return signal


def test_inspiration_duration_includes_whole_pulse_not_just_rise():
    t = np.arange(0, 45, .01)
    result = detect_inspirations(t, pulse_signal(t, [2, 10, 23, 37]))
    assert result['n_inspirations'] == 4
    assert 1.5 < result['t_insp'] < 2.1
    assert result['inactive_gap_s'] > 8
    assert result['expiration_measured'] is False
    assert 't_exp' not in result
    assert all('t_exp' not in event for event in result['breaths'])


def test_baseline_noise_and_incomplete_pulses_do_not_count():
    t = np.arange(0, 20, .01)
    assert detect_inspirations(t, np.zeros_like(t)) is None
    assert detect_inspirations(t, np.random.default_rng(3).normal(0, .02, len(t))) is None
    # Pulses crossing the recording edges have unknown onset/end and are excluded.
    result = detect_inspirations(t, pulse_signal(t, [-1, 5, 10, 19]))
    assert result['n_inspirations'] == 2


def test_inspiration_templates_have_zero_inactive_intervals_and_no_expiration_measure():
    baseline = InspirationBaseline(amplitude=100, t_insp=2, inactive_gap_s=4)
    assert 't_exp' not in baseline.to_dict()
    for spec in LIBRARY:
        target = build_inspiration_template(spec, baseline, TemplateGenConfig())
        assert len(target.breaths) == 3
        assert target.duration <= 12.01
        assert np.all(target.v >= 0)
        metadata = target.to_metadata()
        assert 't_exp' not in metadata['baseline']
        for p, meta in zip(target.breaths, metadata['breaths']):
            assert 't_exp' not in meta and 't_hold' not in meta
            inactive = np.linspace(p.start+p.inspiration_s+.01, p.start+p.duration-.01, 10)
            np.testing.assert_allclose(target.value(inactive), 0, atol=.001)


def test_sensor_processing_cannot_report_negative_flow():
    t = np.arange(0, 20, .002)
    raw = 100 + pulse_signal(t, [2, 7, 12]) - .2*t
    measured = ZeroedFlowProcessor('sensor').process(t, raw)
    assert np.all(measured >= 0)
    assert raw[-1] < raw[0]  # Recorded raw samples are not modified.
