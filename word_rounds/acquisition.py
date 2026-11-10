"""Hardware abstraction layer.

Every data source produces rows of

    timestamp, spirometer_value, ecg_value, resp_belt_value

on its own thread and pushes them into a shared RingBuffer. The UI never talks
to a source directly: it reads the buffer at display rate, so acquisition rate
and display frame rate are fully decoupled.

To add real hardware, subclass DataSource, implement _run() and call
self.push(t, spiro, ecg, resp_belt) with numpy arrays (see SerialSource).
"""
from __future__ import annotations

import collections
import threading
import time

import numpy as np

# Columns stored in the ring buffer.
COLS = ("timestamp", "spirometer_value", "spirometer_volume", "ecg", "resp_belt")
C_T, C_RAW, C_VOL, C_ECG, C_RESP_BELT = range(5)


class RingBuffer:
    """Thread-safe fixed-size store of the raw stream (all channels)."""

    def __init__(self, capacity: int):
        self.cap = int(capacity)
        self._d = np.full((self.cap, len(COLS)), np.nan)
        self._n = 0
        self._lock = threading.Lock()
        self.fs_est = None

    @property
    def total(self):
        return self._n

    def append(self, block):
        block = np.asarray(block, float)
        m = len(block)
        if m == 0:
            return
        with self._lock:
            if m > self.cap:
                self._n += m - self.cap
                block, m = block[-self.cap:], self.cap
            i = self._n % self.cap
            first = min(m, self.cap - i)
            self._d[i:i + first] = block[:first]
            if first < m:
                self._d[:m - first] = block[first:]
            self._n += m

    def _last_locked(self, k):
        k = int(min(k, self._n, self.cap))
        if k <= 0:
            return np.empty((0, len(COLS)))
        end = self._n % self.cap
        start = end - k
        if start >= 0:
            return self._d[start:end].copy()
        return np.vstack((self._d[start:], self._d[:end]))

    def last(self, k):
        with self._lock:
            return self._last_locked(k)

    def since(self, index):
        """Rows appended after absolute sample count `index`; returns (rows, new_index)."""
        with self._lock:
            return self._last_locked(self._n - index), self._n

    def latest_time(self):
        with self._lock:
            if self._n == 0:
                return None
            return float(self._d[(self._n - 1) % self.cap, C_T])

    def update_fs_estimate(self):
        rows = self.last(512)
        if len(rows) > 10:
            dt = np.diff(rows[:, C_T])
            dt = dt[dt > 0]
            if len(dt):
                self.fs_est = 1.0 / float(np.median(dt))
        return self.fs_est

    def range(self, t0, t1):
        """All rows with t0 <= t <= t1 (ordered)."""
        latest = self.latest_time()
        if latest is None:
            return np.empty((0, len(COLS)))
        fs = self.fs_est or 1000.0
        k = int(max(0.0, latest - t0) * fs * 1.3) + 64
        while True:
            rows = self.last(k)
            if len(rows) == 0 or rows[0, C_T] <= t0 or k >= min(self._n, self.cap):
                break
            k *= 2
        m = (rows[:, C_T] >= t0) & (rows[:, C_T] <= t1)
        return rows[m]


class SourceClock:
    """Maps host time onto the source's timestamp axis.

    The offset is the minimum observed (host - sample time), i.e. the lowest
    latency seen, allowed to creep upward slowly to follow clock drift. This
    gives a smooth 'now' between sample batches, so the display can scroll at
    screen rate while staying on the sensor's time base.
    """

    DRIFT_PER_S = 1e-3

    def __init__(self):
        self.offset = None
        self._last_host = None

    def reset(self):
        self.offset = None
        self._last_host = None

    def update(self, t_latest):
        host = time.perf_counter()
        off = host - t_latest
        if self.offset is None or abs(off - self.offset) > 2.0:
            self.offset = off
        elif off < self.offset:
            self.offset = off
        else:
            self.offset += min(off - self.offset, self.DRIFT_PER_S * (host - self._last_host))
        self._last_host = host

    def now(self):
        if self.offset is None:
            return None
        return time.perf_counter() - self.offset


class SpiroProcessor:
    """Raw spirometer value -> displayed volume.

    * flow input is integrated (leaky integrator, removes DC drift)
    * optional auto-zero subtracts a slowly smoothed rolling minimum
      (end-expiratory level). This shifts the trace but never rescales it:
      the displayed magnitude is the real measured magnitude.
    * zero_now() adds a manual offset so the current level reads 0.
    """

    def __init__(self, signal_type="volume", auto_zero=True, leak_tau=15.0,
                 zero_window=8.0, zero_smooth=1.0):
        self.signal_type = signal_type
        self.auto_zero = auto_zero
        self.leak_tau = leak_tau
        self.zero_window = zero_window
        self.zero_smooth = zero_smooth
        self.reset()

    def reset(self):
        self._vol = 0.0
        self._last_t = None
        self._minq = collections.deque()
        self._base = None
        self._zero_request = False
        self.manual_offset = 0.0

    def zero_now(self):
        self._zero_request = True

    def process(self, t, x):
        out = np.empty(len(x))
        flow = self.signal_type == "flow"
        q = self._minq
        for i in range(len(x)):
            ti, xi = float(t[i]), float(x[i])
            dt = 0.0 if self._last_t is None else min(max(ti - self._last_t, 0.0), 0.1)
            self._last_t = ti
            if xi != xi:  # NaN
                out[i] = np.nan
                continue
            if flow:
                self._vol += xi * dt - self._vol * dt / self.leak_tau
                v = self._vol
            else:
                v = xi
            if self.auto_zero:
                while q and q[-1][1] >= v:
                    q.pop()
                q.append((ti, v))
                while q[0][0] < ti - self.zero_window:
                    q.popleft()
                m = q[0][1]
                if self._base is None:
                    self._base = m
                else:
                    self._base += (m - self._base) * min(1.0, dt / self.zero_smooth)
                v -= self._base
            if self._zero_request:
                self.manual_offset = v
                self._zero_request = False
            out[i] = v - self.manual_offset
        return out


class ZeroedFlowProcessor(SpiroProcessor):
    """Preserve raw ADC samples; subtract a measured resting zero before integration."""

    def __init__(self, signal_type='flow', auto_zero=True, nominal_fs=500, flow_zero=None):
        super().__init__(signal_type=signal_type, auto_zero=auto_zero)
        self.flow_zero = flow_zero
        self.zero_samples = max(1, int(nominal_fs))
        self._rest = []

    @property
    def ready(self):
        return self.signal_type != 'flow' or self.flow_zero is not None

    def request_zero(self):
        self.reset()
        self.flow_zero = None
        self._rest = []

    def process(self, t, x):
        if self.signal_type == 'sensor':
            # This sensor reports inspiration only. Baseline tracking can
            # briefly undershoot during drift; never label that as negative flow.
            return np.maximum(super().process(t, x), 0.)
        if self.signal_type != 'flow':
            return super().process(t, x)
        t, x = np.asarray(t), np.asarray(x)
        if self.flow_zero is None:
            take = min(len(x), self.zero_samples-len(self._rest))
            self._rest.extend(x[:take][np.isfinite(x[:take])].tolist())
            result = np.full(len(x), np.nan)
            if len(self._rest) >= self.zero_samples:
                self.flow_zero = float(np.median(self._rest))
                self._rest = []
                self.reset()
                result[take:] = super().process(t[take:], x[take:]-self.flow_zero)
            return result
        return super().process(t, x-self.flow_zero)


class DataSource:
    kind = "base"
    label = "Base"

    def __init__(self, buffer: RingBuffer, processor: SpiroProcessor, clock: SourceClock):
        self.buffer = buffer
        self.processor = processor
        self.clock = clock
        self._thread = None
        self._stop = threading.Event()
        self.connected = False
        self.message = ""
        self.last_push_host = 0.0

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_safe, daemon=True, name=self.kind)
        self._thread.start()

    def stop(self):
        self._stop.set()
        ser = getattr(self, '_serial', None)
        if ser is not None:
            try:
                ser.cancel_read()
            except (OSError, AttributeError):
                pass
        if self._thread is not None:
            self._thread.join(timeout=3)
            if self._thread.is_alive():
                raise RuntimeError('Sensor reader has not stopped; wait before reconnecting the port.')
        self.connected = False

    def _run_safe(self):
        try:
            self._run()
        except Exception as e:  # surfaced in the status bar
            self.message = f"Error: {e}"
        finally:
            self.connected = False

    def _run(self):
        raise NotImplementedError

    def push(self, t, spiro, ecg, resp_belt):
        t = np.asarray(t, float)
        spiro = np.asarray(spiro, float)
        vol = self.processor.process(t, spiro)
        self.buffer.append(np.column_stack((t, spiro, vol, ecg, resp_belt)))
        self.clock.update(float(t[-1]))
        self.last_push_host = time.perf_counter()

    def is_live(self):
        return self.connected and (time.perf_counter() - self.last_push_host) < 1.0


class SimulatedSource(DataSource):
    """Synthetic spirometer + ECG + RESP_BELT for testing without hardware.

    modes:
      follow      - a simulated participant tracks the active target (with lag,
                    gain error and noise) and breathes spontaneously otherwise
      spontaneous - normal resting breathing only
      keyboard    - hold SPACE to inhale, release to exhale
    """

    kind = "sim"
    label = "Simulated"

    def __init__(self, buffer, processor, clock, fs=500.0, mode="follow",
                 signal_type="volume", baseline_amp=0.5, seed=None):
        super().__init__(buffer, processor, clock)
        self.fs = float(fs)
        self.mode = mode
        self.signal_type = signal_type
        self.baseline_amp = baseline_amp
        self.rng = np.random.default_rng(seed)
        self.target_fn = None      # callable(ts) -> target values (NaN = no target)
        self.key_down = False

    def _run(self):
        dt = 1.0 / self.fs
        t_origin = time.perf_counter()
        n_done = 0
        y = 0.0              # participant lung volume above FRC
        phi = 0.0            # spontaneous breathing phase
        prev_v = 0.0
        next_beat = 0.3
        beats = collections.deque()
        self.connected = True
        self.message = f"Simulated ({self.mode}) @ {self.fs:.0f} Hz"
        while not self._stop.wait(0.01):
            n_target = int((time.perf_counter() - t_origin) * self.fs)
            n = n_target - n_done
            if n <= 0:
                continue
            if n > self.fs:
                n_done = n_target - int(self.fs)
                n = int(self.fs)
            ts = np.arange(n_done, n_done + n) * dt
            n_done += n

            # --- spontaneous breathing (always computed; used when no target)
            f = 0.25 + 0.02 * np.sin(2 * np.pi * ts / 23.0)
            phases = phi + np.cumsum(2 * np.pi * f * dt)
            phi = float(phases[-1]) % (2 * np.pi)
            p = np.mod(phases, 2 * np.pi) / (2 * np.pi)
            amp = self.baseline_amp * (1 + 0.12 * np.sin(2 * np.pi * ts / 17.0))
            shape = np.where(p < 0.4, (1 - np.cos(np.pi * p / 0.4)) / 2,
                             (1 + np.cos(np.pi * np.clip((p - 0.4) / 0.6, 0, 1) ** 0.75)) / 2)
            spont = amp * shape

            vol = np.empty(n)
            if self.mode == "keyboard":
                for i in range(n):
                    if self.key_down:
                        y += 0.55 * dt * max(0.0, 1.0 - y / 2.5)
                    else:
                        y -= y * dt / 0.8
                    vol[i] = y
            else:
                desired = spont
                fn = self.target_fn if self.mode == "follow" else None
                if fn is not None:
                    lag = 0.22 + 0.08 * np.sin(2 * np.pi * ts / 13.0)
                    gain = 0.93 + 0.10 * np.sin(2 * np.pi * ts / 9.3) + 0.04 * np.sin(2 * np.pi * ts / 3.1)
                    tgt = np.asarray(fn(ts - lag), float)
                    desired = np.where(np.isfinite(tgt), gain * tgt, spont)
                a = dt / 0.18
                for i in range(n):
                    y += (desired[i] - y) * a
                    vol[i] = y
            vol = vol + 0.003 * np.sin(2 * np.pi * 1.15 * ts) + self.rng.normal(0, 0.002, n)

            flow = np.diff(np.concatenate(([prev_v], vol))) / dt
            prev_v = float(vol[-1])
            spiro = flow if self.signal_type == "flow" else vol

            # --- ECG: PQRST beats with respiratory sinus arrhythmia (mV)
            while next_beat < ts[-1] + 1.0:
                beats.append(next_beat)
                next_beat += 60.0 / (68.0 + 4.0 * np.sin(2 * np.pi * 0.25 * next_beat))
            while beats and beats[0] < ts[0] - 1.0:
                beats.popleft()
            ecg = 0.05 * vol + self.rng.normal(0, 0.01, n)
            for bt in beats:
                d = ts - bt
                if d[0] > 0.6 or d[-1] < -0.4:
                    continue
                ecg += (0.12 * np.exp(-((d + 0.20) / 0.025) ** 2)
                        - 0.10 * np.exp(-((d + 0.03) / 0.010) ** 2)
                        + 1.00 * np.exp(-(d / 0.012) ** 2)
                        - 0.25 * np.exp(-((d - 0.03) / 0.010) ** 2)
                        + 0.30 * np.exp(-((d - 0.25) / 0.050) ** 2))

            # Synthetic belt displacement follows breathing volume with noise.
            self.push(ts, spiro, ecg, vol + self.rng.normal(0, 0.003, n))


class SerialSource(DataSource):
    """Line-oriented serial/USB stream, e.g. `12.001,0.13,0.0041,0.028\\n`.

    `columns` names each comma-separated field; recognised names are
    timestamp, spiro, ecg, resp_belt (anything else is ignored). Missing channels
    are stored as NaN.
    """

    kind = "serial"
    label = "Serial / USB"

    def __init__(self, buffer, processor, clock, port, baud=115200,
                 columns="timestamp,spiro,ecg,resp_belt", time_scale=1.0,
                 use_host_time=False, delimiter=",", nominal_fs=500.0, device_protocol='csv'):
        super().__init__(buffer, processor, clock)
        self.port = port
        self.baud = int(baud)
        self.columns = [c.strip().lower() for c in columns.split(",")]
        self.time_scale = float(time_scale)
        self.use_host_time = use_host_time or "timestamp" not in self.columns
        self.delimiter = delimiter
        self.parse_errors = 0
        self.nominal_fs = float(nominal_fs)
        self._idx = {name: i for i, name in enumerate(self.columns)}
        self._last_t = None
        self.firmware = None
        self.device_protocol = device_protocol

    @property
    def device_ready(self):
        return self.device_protocol == 'csv' or bool(self.firmware)

    def parse_lines(self, lines, host_now):
        """Parse complete text lines -> array of (t, spiro, ecg, resp_belt) rows."""
        rows = []
        dt_nom = 1.0 / self.nominal_fs
        for line in lines:
            if isinstance(line, bytes):
                line = line.decode("ascii", "ignore")
            if line.startswith('# ERROR'):
                self.message = f'Arduino acquisition fault: {line.strip()}'
                self.connected = False
                raise RuntimeError(self.message)
            if line.startswith('# INFO BreathComm_R4_Buffered'):
                self.firmware = line.split()[2]
                self.message = f'{self.port} @ {self.baud} baud — {self.firmware}'
            if line.startswith('#') or line.strip() == 'timestamp,spiro,emg,resp_belt':
                continue
            parts = line.strip().split(self.delimiter)
            try:
                vals = [float(p) for p in parts]
            except ValueError:
                self.parse_errors += 1   # header / garbage line
                continue
            get = lambda k: vals[self._idx[k]] if k in self._idx and self._idx[k] < len(vals) else np.nan
            if self.use_host_time:
                # a chunk of lines arrives at once: space them at the nominal
                # rate, resyncing to the host clock if they drift apart
                t = host_now if self._last_t is None else self._last_t + dt_nom
                if abs(t - host_now) > 0.2:
                    t = host_now
            else:
                t = get("timestamp") * self.time_scale
            if self._last_t is not None and t <= self._last_t:
                if t < self._last_t - 1.0:
                    self.message = "Warning: device timestamp went backwards"
                continue
            self._last_t = t
            rows.append((t, get("spiro"), get("emg") if "emg" in self._idx else get("ecg"), get("resp_belt")))
        return np.asarray(rows, float).reshape(-1, 4)

    def _run(self):
        import serial  # pyserial
        # serial_for_url accepts "COM5", "/dev/ttyUSB0", or "socket://host:port"
        ser = serial.serial_for_url(self.port, self.baud, timeout=0.02, write_timeout=.25)
        self._serial = ser
        self.connected = True
        self.message = f"{self.port} @ {self.baud} baud"
        t_origin = time.perf_counter()
        pending = b""
        try:
            if self.device_protocol == 'breathcomm_r4':
                # DTR can toggle too quickly for firmware to see a disconnect;
                # request identity instead of relying on its initial banner.
                ser.write(b'What is your name?\n')
            while not self._stop.is_set():
                chunk = ser.read(min(4096, max(1, ser.in_waiting)))
                if not chunk:
                    continue
                pending += chunk
                *lines, pending = pending.split(b"\n")
                a = self.parse_lines(lines, time.perf_counter() - t_origin)
                if len(a):
                    self.push(a[:, 0], a[:, 1], a[:, 2], a[:, 3])
        except Exception as exc:
            # Publish the cause BEFORE CloseHandle: some Windows USB drivers
            # can block while closing a failed device, hiding the original fault.
            self.message = f'Error: {exc}'
            raise
        finally:
            self.connected = False
            if self.firmware or self.device_protocol == 'breathcomm_r4':
                try:
                    # Stop the known firmware before closing its native-USB
                    # handle. Closing while it is transmitting can stall the
                    # Windows driver. Unknown serial devices receive no command.
                    ser.write(b'Stop\n')
                except (OSError, serial.SerialException):
                    pass
            ser.close()
            self._serial = None


def list_serial_ports():
    try:
        from serial.tools import list_ports
        return [(p.device, p.description) for p in list_ports.comports()]
    except Exception:
        return []


def make_source(acq, buffer, processor, clock, baseline_amp=0.5):
    if acq.source == "serial":
        return SerialSource(buffer, processor, clock, acq.port, acq.baud, acq.columns,
                            acq.time_scale, acq.use_host_time, nominal_fs=acq.nominal_fs,
                            device_protocol=getattr(acq, 'device_protocol', 'csv'))
    return SimulatedSource(buffer, processor, clock, fs=acq.nominal_fs, mode=acq.sim_mode,
                           signal_type=acq.spiro_signal, baseline_amp=baseline_amp)

