import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import csv
import pytest
import numpy as np
from openpyxl import load_workbook
from PyQt5.QtWidgets import QApplication

from breathcomm.config import AppConfig, DEFAULT_WORDS
from word_rounds.acquisition import SerialSource, RingBuffer, SpiroProcessor, SourceClock
from word_rounds.protocol import sequence
from word_rounds.__main__ import Window


def test_rounds():
    for seed in range(100):
        seq = sequence(seed)
        assert len(seq) == 24
        blocks = [[x['word'] for x in seq[i:i+8]] for i in range(0, 24, 8)]
        assert len(set(map(tuple, blocks))) == 3
        assert all(set(b) == set(DEFAULT_WORDS) for b in blocks)
        assert all(a['word'] != b['word'] for a, b in zip(seq, seq[1:]))
        assert seq == sequence(seed)


def test_belt_parser():
    src = SerialSource(RingBuffer(100), SpiroProcessor(), SourceClock(), 'COM1',
                       columns='timestamp,ecg,resp_belt,spiro', time_scale=.001)
    rows = src.parse_lines(['1000,2,3,4', '1002,5,6,7'], 0)
    np.testing.assert_allclose(rows, [[1, 4, 2, 3], [1.002, 7, 5, 6]])


def test_buffered_firmware_protocol_and_faults():
    src = SerialSource(RingBuffer(100), SpiroProcessor(), SourceClock(), 'COM4',
                       columns='timestamp,spiro,emg,resp_belt', time_scale=.001,
                       nominal_fs=1200, device_protocol='breathcomm_r4')
    assert not src.device_ready
    rows = src.parse_lines([
        b'# INFO BreathComm_R4_Buffered_v1 sample_hz=1200 adc_bits=14',
        b'timestamp,spiro,emg,resp_belt',
        b'1000.000,1536,8448,3072',
        b'# STATUS sample_hz=1200 dropped=0',
        b'1000.833,1600,8500,3100'], 0)
    np.testing.assert_allclose(rows, [[1,1536,8448,3072], [1.000833,1600,8500,3100]])
    assert src.parse_errors == 0
    assert src.firmware == 'BreathComm_R4_Buffered_v1'
    assert src.device_ready
    with pytest.raises(RuntimeError, match='buffer_overrun'):
        src.parse_lines([b'# ERROR buffer_overrun dropped_rows=1'], 0)
    assert not src.connected
    assert 'buffer_overrun' in src.message


def test_usb_cleanup_does_not_hide_acquisition_fault(monkeypatch):
    import serial
    import threading
    closing, release = threading.Event(), threading.Event()
    commands = []
    class Device:
        in_waiting = 64
        def read(self, count): return b'# INFO BreathComm_R4_Buffered_v1.1\n# ERROR buffer_overrun dropped_rows=1\n'
        def write(self, data): commands.append(data); return len(data)
        def close(self):
            closing.set()
            release.wait(3)
        def cancel_read(self): pass
    monkeypatch.setattr(serial, 'serial_for_url', lambda *a, **kw: Device())
    src = SerialSource(RingBuffer(100), SpiroProcessor(), SourceClock(), 'TEST')
    src.start()
    try:
        assert closing.wait(2)
        assert not src.connected
        assert 'buffer_overrun' in src.message
        assert src._thread.is_alive()
        assert commands == [b'Stop\n']
    finally:
        release.set()
        src.stop()


def test_emg_parser_and_recording_header(tmp_path):
    from word_rounds.protocol import Recording
    src = SerialSource(RingBuffer(100), SpiroProcessor(), SourceClock(), 'COM4',
                       columns='timestamp,spiro,emg,resp_belt', time_scale=.001)
    rows = src.parse_lines(['1000,55,526,16', '1002,57,530,17'], 0)
    np.testing.assert_allclose(rows, [[1,55,526,16], [1.002,57,530,17]])
    rec = Recording(tmp_path/'emg', {'source':'serial', 'acquisition':
                    {'columns':'timestamp,spiro,emg,resp_belt', 'spiro_signal':'sensor'}}, 1)
    assert rec.header[-2:] == ['emg', 'resp_belt']
    assert 'spiro_signal' in rec.header and 'spiro_volume' not in rec.header
    rec.close()


def test_flow_zero_removes_resting_offset():
    from word_rounds.acquisition import ZeroedFlowProcessor
    from breathcomm.analysis import detect_breaths
    processor = ZeroedFlowProcessor(nominal_fs=100)
    assert np.isnan(processor.process(np.arange(100)/100, np.full(100, 92.))).all()
    assert processor.ready and processor.flow_zero == 92
    t = np.arange(1, 61, .01)
    raw = 92 + 12*np.sin(2*np.pi*(t-1)/4)
    volume = processor.process(t, raw)
    assert np.max(np.abs(volume)) < 30
    assert detect_breaths(t, volume)['n_breaths'] >= 10
    processor.request_zero()
    assert not processor.ready


def test_direct_sensor_mode_detects_unidirectional_pulses():
    from word_rounds.acquisition import ZeroedFlowProcessor
    from breathcomm.analysis import detect_breaths
    t = np.arange(0, 60, .002)
    phase = np.mod(t, 2.4)/2.4
    raw = 47 + 60*np.maximum(0, np.sin(2*np.pi*phase))**3
    processor = ZeroedFlowProcessor('sensor')
    measured = processor.process(t, raw)
    result = detect_breaths(t, measured)
    assert result['n_breaths'] >= 22
    assert 24 < result['rate_bpm'] < 26
    assert 50 < result['amplitude'] < 65


def test_save_keeps_reader_running(tmp_path):
    app = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    cfg.data_root = str(tmp_path)
    win = Window(cfg)
    win.timer.stop()
    class Source:
        def stop(self): raise AssertionError('Saving must not stop the live reader')
    win.st.source = Source()
    win.st.buffer.append(np.array([[0,1,1,2,3], [.002,1,1,2,3]]))
    win.begin()
    win.finish('stopped')
    assert (win.rec.folder/'recording.xlsx').exists()
    assert not win.active and win.start_button.isEnabled()
    win.st.source = None
    win.close()


def test_start_keeps_live_preview_connection(tmp_path):
    from word_rounds.acquisition import ZeroedFlowProcessor
    app = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    cfg.data_root = str(tmp_path)
    cfg.acq.columns = 'timestamp,spiro,ecg,resp_belt'
    win = Window(cfg)
    win.timer.stop()
    class Source:
        def is_live(self): return True
        def stop(self): raise AssertionError('START must preserve the live connection')
    src = win.st.source = Source()
    win.st.processor = ZeroedFlowProcessor('volume')
    win._connected_config = win.connection_config()
    win.st.buffer.append(np.array([[1,92,10,530,60], [1.002,94,12,531,62]]))
    win.start()
    assert win.active and win.st.source is src
    assert win.previews.isHidden()
    assert win.st.buffer.total == 2
    # Avoid closing a mock source; finish the local test recording explicitly.
    win.st.source = None
    win.finish('stopped')
    win.close()


def test_calibration_display_fits_adc_signal(tmp_path):
    app = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    cfg.data_root = str(tmp_path)
    win = Window(cfg)
    win.timer.stop()
    t = np.arange(0, 10, .01)
    raw = 92 + 20*np.sin(t)
    vol = 200 + 80*np.sin(t)
    win.st.buffer.append(np.column_stack([t, raw, vol, t*0, t*0]))
    win.st.now = lambda: t[-1]
    win.refresh_signals()
    assert win.st.frame.ymin < vol.min() < vol.max() < win.st.frame.ymax
    assert win.raw_card.frozen.ymin < raw.min() < raw.max() < win.raw_card.frozen.ymax
    assert win.large.past == 10
    win.resize(1450, 1000)
    win.grab().save(str(tmp_path/'calibration_preview.png'))
    win.close()


def run_session(tmp_path, stop_early=False, signal='volume'):
    app = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    cfg.acq.spiro_signal = signal
    cfg.data_root = str(tmp_path)
    win = Window(cfg)
    win.timer.stop()

    class Source:
        label = 'Test simulation'
        kind = 'sim'
        target_fn = None
        def is_live(self): return True
        def stop(self): pass

    win.st.source = Source()
    win.st.now = lambda: win.st.buffer.latest_time()

    def push(a, b):
        ts = np.arange(a, b, .01)
        v = .25*(1-np.cos(2*np.pi*ts/4))
        win.st.buffer.append(np.column_stack([ts, v, v, np.sin(ts*7), v*.8]))

    push(0, .02)
    win.begin()
    for t in range(1, 65):
        push(t-1+.02, t+.02)
        win.tick()
    assert win.planned
    assert abs(win.cal_end-win.cal_start-60) < 1e-9
    if stop_early:
        word = next(s for s in win.segments if s['phase'] == 'word')
        push(64.02, word['start']+1)
        win.tick()
        win.finish('stopped')
    else:
        end = win.segments[-1]['end']
        for t in np.arange(64.02, end+1, .5):
            if not win.active: break
            push(t, t+.5)
            win.tick()
    folder = win.rec.folder
    wb = load_workbook(folder/'recording.xlsx', read_only=True, data_only=True)
    assert wb.sheetnames == ['Session', 'Word order', 'Time ranges', 'Samples 1']
    assert len(list(wb['Word order'].values)) == 25
    ranges = list(wb['Time ranges'].values)
    word_ranges = [r for r in ranges[1:] if r[0] == 'word']
    assert len(word_ranges) == 24
    previews = [s for s in win.segments if s['phase'] == 'word_preview']
    words = [s for s in win.segments if s['phase'] == 'word']
    assert len(previews) == 24
    for preview, word in zip(previews, words):
        assert preview['end']-preview['start'] == pytest.approx(2)
        assert preview['end'] == word['start'] == preview['target_start']
        assert preview['template'] is word['template']
        assert preview['word'] == word['word']
    rests = [s for s in win.segments if s['phase'] == 'rest']
    assert all(s['end']-s['start'] == pytest.approx(2) for s in rests)
    if stop_early:
        assert any(r[-1] == 'interrupted' for r in word_ranges)
        assert any(r[-1] == 'not_recorded' for r in word_ranges)
    else:
        assert all(r[-1] == 'complete' for r in word_ranges)
    samples = list(wb['Samples 1'].values)
    assert samples[0][-2:] == ('ecg', 'resp_belt')
    assert any(r[2] == 'calibration' for r in samples[1:])
    preview_samples = [r for r in samples[1:] if r[2] == 'word_preview']
    assert preview_samples
    assert all(r[7] is None and r[8] == 0 for r in preview_samples)
    assert any(r[2] == 'word' and r[7] == 3 for r in samples[1:]) if not stop_early else True
    with open(folder/'samples.csv', newline='') as f:
        assert sum(1 for _ in csv.reader(f)) == len(samples)
    wb.close()
    win.close()


def test_complete_session(tmp_path):
    run_session(tmp_path)


def test_interrupted_session(tmp_path):
    run_session(tmp_path, True)


def test_sensor_mode_completes_all_three_rounds(tmp_path):
    run_session(tmp_path, signal='sensor')
