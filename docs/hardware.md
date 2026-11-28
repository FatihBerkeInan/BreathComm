# Hardware and acquisition

The final poster and buffered acquisition code describe the following setup:

| Channel | Sensor | Role |
| :--- | :--- | :--- |
| A0 | Respiratory belt | Chest expansion and primary word-decoding input |
| A2 | Surface EMG | Additional wearable muscle-activity input |
| A4 | Spirometer | Recorded reference for waveform reconstruction |

Firmware target: **Arduino UNO R4 Minima**. The included firmware requests 14-bit ADC counts (0–16383) and uses a timer/buffer to acquire approximately 1,200 samples/s/channel. Requested resolution is not a measurement of effective noise-free resolution.

Channel reads are interleaved, not simultaneous: the A0 timestamp and the subsequent channels are separated by fractions of a millisecond. Full timing and error behavior are documented in the [firmware README](../arduino/word_rounds_r4_buffered/README.md).

## Desktop acquisition

After flashing the included firmware and checking the connected port:

```bash
python -m word_rounds --source serial --port COM4 --baud 500000 --sample-rate 1200 --device-protocol breathcomm_r4 --columns timestamp,spiro,emg,resp_belt --time-scale 0.001 --signal sensor
```

Replace COM4 with the actual port. The four fields are timestamp, spirometer, EMG, and belt. Device timestamps are milliseconds and are scaled by 0.001.

Use one serial reader at a time. Check channel response, sampling rate, and overflow messages before a recording. This source release does not establish hardware timing under all operating conditions.

## Three-breath protocol

Each word has three inspiration pulses with specified depth, duration, and gaps. The main recording protocol uses eight words and three rounds. Calibration and randomized presentation are implemented in [word_rounds](../word_rounds/).

The generic acquisition simulator has separate demonstration defaults. Its default repetition count and synthetic signals should not be treated as the final study protocol.

