# Buffered UNO R4 firmware

New firmware for Arduino UNO R4 Minima, based on the hardware-timer and
buffering approach in the supplied `ArdunoR4ECGEMGCode.ino`.

## Wiring and acquisition

| Pin | Sensor |
| --- | --- |
| A0 | Respiratory belt |
| A2 | EMG |
| A4 | Spirometer |

Connect sensor grounds to Arduino GND. Unused A1/A3 are not sampled.
Readings are raw 14-bit ADC counts, 0–16383, without filtering, integration,
RMS, or startup subtraction. Requested ADC resolution does not guarantee
14 effective noise-free bits. The app uses sensor mode, keeping calibration
and target amplitudes in ADC counts above baseline.

A hardware timer runs at 3600 Hz. Each interrupt reads one channel and makes
a discarded conversion on the next channel to allow input settling. Each
channel is sampled at 1200 Hz. Adjacent channel readings are about 278 us
apart; a row spans about 556 us. They are not simultaneous measurements.
The timestamp belongs to the start of the A0 read.

A 512-slot single-producer circular buffer holds 511 complete rows (about
426 ms). USB formatting happens in the main loop, outside the interrupt.
Unread rows are never overwritten. Overflow drops a new row and emits an
explicit error. Timer-start failure, delayed timer callbacks, and USB-write
failure also emit errors. `Status` reports maximum callback duration so
actual timing can be checked on hardware; compilation alone does not verify
the sampling rate or timing under load. Version 1.1 assigns ADC sampling
interrupt priority 9, above native USB (12) and below timekeeping (8), so
USB service cannot delay the sampling callback. Maximum tick gap is reported
alongside maximum ISR duration.

## App compatibility

Flash `word_rounds_r4_buffered.ino` with board **Arduino UNO R4 Minima**
(`arduino:renesas_uno:minima`). After flashing, open
`run_word_rounds_buffered.bat` or `run_word_rounds.bat` in the project root.
Both now use the buffered firmware. Change the port argument if Windows assigns another port.

- Serial baud setting: 500000 (native USB CDC transport).
- Sample rate: 1200 samples per second per channel.
- Column order: `timestamp,spiro,emg,resp_belt`.
- Timestamp unit: milliseconds, three decimal places; app scale = 0.001.
- Example row: `1250.833,1536,8448,3072`.
- One row per newline, without `|` separators or multiline batches.
- Starts automatically when a USB serial reader connects.
- Stops sampling while disconnected; reconnect discards stale queued rows.
- Timestamps are extended beyond the approximately 71-minute `micros()` wrap
  while acquisition runs. Stop/resume preserves timestamp order, but excludes
  time spent stopped. This is acquisition time, not wall-clock time.

The updated app ignores `# INFO` and `# STATUS` lines. A `# ERROR` line stops
the recording with an acquisition error, rather than silently ignoring data
loss. Live hardware checks should confirm the measured rate, channel response,
and zero overruns before collecting participant data. Recalibrate after flashing:
the ADC count range has changed from 10-bit to 14-bit.
The launchers request firmware identity explicitly so a rapid USB reconnect
cannot miss the startup banner. The app sends `Stop` before closing a known
buffered-firmware connection, avoiding Windows USB shutdown stalls.

## Optional serial commands

Send commands terminated by newline. They are read without blocking:

| Command | Action |
| --- | --- |
| `Start` | Start sampling if stopped; leaves a running stream unchanged |
| `Stop` | Stop sampling and discard queued rows |
| `Status` | Report configured rate, ADC bits, queue depth, drop count, late ticks, maximum ISR duration |
| `What is your name?` | Return firmware identification |
| `What are your data IDs?` | Return sensor labels and timestamp units |

Timer allocation and initialization are checked. The firmware does not include
the uploaded sketch's unused RMS/derived-output helpers, reporting decimation,
or intentional 100 ms output delay. All three actual sensors are always reported
at the full rate. This keeps the current app's three-channel requirements intact.
