# BreathComm: respiratory-pattern communication experiment

A desktop app (PyQt5) in which every word has a three-breath target waveform. The
participant sees the **gray target** scroll right-to-left toward a **NOW cursor**
and breathes to make the **green spirometer trace** follow it. Both traces share the
same time axis and the same fixed y-axis. The green trace is never normalised.

## Run

```
run_app.bat                                   # simulated spirometer, participant P001
run_app.bat --participant P007
run_app.bat --source serial --port COM5 --baud 115200 --signal flow
run_app.bat --source serial --port COM5 --columns timestamp,spiro,ecg,emg --time-scale 0.001
```

Or: `%USERPROFILE%\anaconda3\python.exe -m breathcomm --help`. Requirements are PyQt5, numpy,
scipy and pyserial (all included in Anaconda). Tests: `python -m pytest tests`.

## Screens

| Tab | What it does |
|---|---|
| **CALIBRATION** | "Breathe normally for 60 s". Live trace, then rate, amplitude, breath duration, Ti and Te. **ACCEPT BASELINE** rescales every template to this participant (shallow/normal/deep = 0.7/1.0/1.3 × baseline amplitude; short/normal/long = 0.6/1.0/1.35 × baseline Ti/Te). **ZERO SPIROMETER** sets the current level to 0. |
| **TRAINING** | Grid of all words, each with its template and the live signal. Click a word to enlarge it. The buttons are **START PRACTICE / PAUSE / RESTART PATTERN / NEXT WORD**, and there is an optional match badge. Nothing here is recorded. |
| **EXPERIMENT** | Generates a randomised sequence (words × repetitions, never the same word twice in a row, either block-randomised or fully shuffled, with a stored seed). Each trial runs: countdown 3-2-1-GO, the target, a post-roll, save, a pause, then the next trial. The active card is enlarged and the other words are dimmed. The match indicator and the green feedback can each be switched off. |
| **DATA / SESSION STATUS** | Participant ID, the word→template mapping (random per participant, editable, saved), data-source selection, display settings, session folder and recent events. |

The status bar shows participant, mode, spirometer/ECG/EMG state and the measured sampling rate.

Simulated modes: *follows the target* is a virtual participant with lag, gain error and noise.
*Spontaneous* is resting breathing. *Keyboard*: hold **SPACE** to inhale.

## Data (`data/<participant>/`)

```
participant.json                 mapping, mapping seed, baseline, calibration history
calibration_<stamp>.csv          raw calibration stream
session_<stamp>/
  session.json                   full config, mapping, baseline, template params, source info
  sequence.csv                   planned trial order
  events.csv                     markers on the stream time axis
  trials.csv                     one metadata row per trial (times, template params, fs, match score, feedback flags)
  raw_stream.csv                 every sample received while the experiment ran
  trials/trial_###_<WORD>.csv    per sample: participant_id, trial_number, target_word, template_id,
                                 repetition_number, timestamp, phase, target_waveform_value,
                                 spirometer_value (raw), spirometer_volume (displayed), ECG_value, EMG_value
  trials/trial_###_<WORD>.json   trial metadata + template + participant-template mapping
```

Event markers: `EXPERIMENT_START, TRIAL_START, COUNTDOWN_START, TARGET_START,
BREATH_1_START, BREATH_2_START, BREATH_3_START, TARGET_END, TRIAL_END` (also
`TRIAL_ABORTED`, `EXPERIMENT_PAUSED/RESUMED/STOPPED/END`). Each timestamp is the **scheduled
stream time** of the event, so it lines up exactly with the sample timestamps.

## Hardware

The acquisition layer (`breathcomm/acquisition.py`) is separate from the UI. A source runs on
its own thread and calls `push(t, spiro, ecg, emg)` into a ring buffer. The display reads that
buffer at screen rate (about 60 fps, independent of the sampling rate) and averages samples only
in its drawing copy. The raw data is never modified.

* **Serial / USB**: one text line per sample, e.g. `12.001,0.13,0.0041,0.028`. Column order is
  configurable. Missing channels become NaN. Timestamps can be in s, ms or µs, or the samples can
  be stamped on arrival. The port can be `COM5` or `socket://host:port`, so a network stream
  also works.
* **Flow vs volume**: if the device outputs flow, choose *Flow* and it is integrated to volume
  (with a leaky integrator). Auto-zero keeps the end-expiratory level at 0 by shifting the trace,
  never rescaling it. It assumes breath-holds shorter than ~8 s; turn it off if you need longer ones.
* **Arduino Uno**: flash `arduino/breathcomm_uno/breathcomm_uno.ino` (A0 = spirometer,
  A1 = ECG, A2 = EMG, D10/D11 = AD8232 lead-off). It samples at 500 Hz using a hardware timer
  and sends `ms,spiro,ecg,emg` at 250000 baud. In the app choose Serial / USB, set baud 250000,
  and set Timestamps to *milliseconds*, or run
  `run_app.bat --source serial --port COM3 --baud 250000 --time-scale 0.001 --signal flow`.
  Keep the spirometer free of airflow for ~1 s after connecting, because the Uno resets and
  measures its zero offset then. Values are in ADC counts, so run Calibration first.
* **New hardware**: subclass `DataSource`, implement `_run()`, and add it to `make_source()`.

## Changing things

* Words: `DEFAULT_WORDS` in `config.py`. The library has 12 templates, so up to 12 words.
* Templates: `LIBRARY` in `templates.py`. Each breath has depth (S/M/D), length
  (short/normal/long), shape (smooth/sharp/ramp/plateau) and a pause. Levels and factors are
  in `TemplateGenConfig`. Templates longer than 12 s are compressed uniformly.
* Display window (4 s history + 12 s upcoming by default), theme, and the gap between training
  repetitions: `DisplayConfig`.
* **ECG + EMG only (no spirometer feedback)**: untick *Show live spirometer feedback*. The
  spirometer is still recorded but not displayed, and `feedback_shown` is saved per trial. Trial
  files hold every channel on a common time base with event markers, ready for ECG/EMG classification.
