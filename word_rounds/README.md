# Three Word Rounds

Double-click `run_word_rounds.bat` in the project folder. The original
`run_app.bat`, `breathcomm` app, and existing `data` folder are unchanged.
Dependencies: the original app's dependencies plus `openpyxl` (available in
the existing Anaconda installation).

Enter a participant ID, select Simulation or Serial / USB, then START SESSION.
Simulation is clearly labeled and generates synthetic signals for testing.

Protocol:
1. Ascending 1–2–3 countdown (one second each).
2. Exactly 60 seconds of normal breathing calibration. Templates are scaled
   automatically from this session's detected baseline. Failed calibration
   saves the session and requires starting again.
3. Ascending 1–2–3 countdown before each round.
4. Eight words presented one at a time. Each word first appears for a two-second
   preparation preview, with its first target pulse still ahead of the NOW cursor.
   Its three-breath target then starts, followed by two seconds of rest.
   All eight patterns are previewed below.
5. Three rounds total (24 word presentations). Each round has a different
   randomized order, with no repeated word across round boundaries.

Words: YES, NO, HELP, WATER, STOP, PAIN, MORE, BATHROOM. The word-to-template
mapping is saved per participant in the new data folder and stays fixed across
all rounds. Each session records its randomization seed and complete mapping.

## Sensors

The new buffered firmware is `arduino/word_rounds_r4_buffered/word_rounds_r4_buffered.ino`.
After flashing it, use `run_word_rounds_buffered.bat`: 1200 Hz per channel,
14-bit ADC readings, 500000 baud, and the same A0/A2/A4 wiring. It preserves
the app's existing CSV column order and millisecond timestamp scale. Firmware
acquisition errors stop the recording explicitly. Both word-round launchers now
use the buffered firmware. See the new sketch's README for commands and
timing details.

Serial lines default to `timestamp,spiro,ecg,resp_belt`, for example
`12.001,0.13,0.0041,0.028`. Configure the port, baud, column order, and timestamp
scale in the app. Use `0.001` for millisecond device timestamps. Choose flow if
the spirometer sends flow rather than volume. All three channels are required
to start. Missing values are blank in Excel, never replaced with zero.

The connected UNO R4 Minima uses the buffered sketch above:
A0 = respiratory belt, A2 = EMG, A4 = spirometer. It sends
`timestamp,spiro,emg,resp_belt` at 1200 Hz and 500000 baud, with millisecond
timestamps and raw 14-bit ADC values. EMG is saved as EMG in CSV and Excel.
The launcher connects to COM4 without beginning a recording; press START
SESSION when ready. The launcher uses sensor mode for the A4 pulse waveform. Values are device counts,
not calibrated physical units. The original Uno firmware is unchanged.

Live signals are visible before START SESSION. The lower chart always shows
the raw A4 ADC signal; the large chart shows the processed sensor waveform
in sensor mode, or processed volume in volume/flow mode. Sensor mode removes
the resting baseline without integrating the pulses. Calibration and targets
use that same waveform in ADC counts, with no claim of physical volume.
This is an inspiration-only sensor: positive pulses indicate inspiration;
baseline indicates expiration or a breath hold, which cannot be distinguished.
Calibration detects the whole inspiration pulse, not just its rising half.
It reports inspiration duration, amplitude, onset rate, and the inactive
interval between inspirations. It does not estimate expiration duration.
Targets use three positive inspiration pulses separated by baseline intervals;
a sustained positive target means sustained inspiration, never a breath hold.
In sensor mode all target pulses now use the same smooth sine-squared mountain
shape. Amplitude levels are 0.75/1.25/1.75 times the calibrated amplitude;
inspiration-duration factors remain 0.5/1.0/1.5 times calibration. The two between-pulse gaps use distinct ordered pairs of
0.6/1.2/1.8/2.4 seconds (see `GAP_PAIRS_S` in `inspiration.py`), replacing
the old baseline-plus-pause rule between pulses. The inactive interval after
the third pulse, duration limits, and 0.4-second tail are unchanged. The existing
12-second cap still compresses all pulse and inactive durations uniformly when
needed, so actual durations can be shorter than their requested factors/gaps.
The two-second preparation preview is separate from this cap. Recordings mark it
as `word_preview`, retain the upcoming word/template identity, and record zero
target with no active breath until the word starts. These changes apply to the
word-rounds launcher; the original `breathcomm` app is unchanged.
Choose flow only for a sensor whose output represents signed airflow.
During preview
and calibration, each chart fits its signal range. Word rounds use the fixed
calibrated range shared with the targets. Flow mode measures one second of
resting ADC values at connection and subtracts that zero before integration;
keep airflow stopped during this step. Use ZERO FLOW again with no airflow
if needed before starting. Raw recorded samples remain unchanged, and the
subtracted zero is saved in session metadata as `flow_zero_adc`.
The window title ends in "Live A4" in the updated version. Calibration hides
the word previews to give both signal charts more space. START SESSION keeps
the existing live sensor connection when its settings have not changed.
Saving a recording keeps live preview connected. In sensor mode the processed
spreadsheet column is named `spiro_signal`, and session metadata records the
calibration mode. Existing recordings remain unchanged.

Command-line example:
```
run_word_rounds.bat --port COM4
```

## Saved data

Each session gets a unique folder under `word_rounds_data/<participant>/`.
`recording.xlsx` is written on completion, STOP AND SAVE, normal window close,
or detected stream failure. Sheets:

- Session: participant, source, configuration, random seed, calibration,
  mapping, templates, and completion status.
- Word order: all 24 planned words with round and position.
- Time ranges: countdown, calibration, word, and rest boundaries in device
  seconds and session-relative seconds, including interrupted/unrecorded status.
- Samples: every received sample during the protocol, ECG, raw spirometer,
  processed spirometer volume, respiration belt, phase, word, round, position,
  template, target value, and active breath number. No downsampling.

Ranges are start-inclusive and end-exclusive. Breath numbers identify target
breaths; they do not claim to detect successful participant responses.
Word ranges cover the three-breath target and its brief flat tail. Raw sensor
values retain source units. Processed volume is an additional display channel.

`samples.csv` is flushed continuously and `session.json` retains planned ranges
for recovery after a forced exit or power failure. A crash cannot guarantee a
finished Excel workbook. Samples automatically spill into another worksheet if
Excel's row limit is reached. Acquisition uses the original app's serial
transport design, which cannot identify samples a device never transmits.

