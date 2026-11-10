BREATHCOMM: THREE WORD ROUNDS (WINDOWS)

1. Copy this entire folder to the other computer and extract it if it is zipped.
2. Install Python 3.12 from https://www.python.org/downloads/ if it is not already installed. During installation select "Add Python to PATH". Internet is required to install packages on first launch.
3. Connect the Arduino UNO R4 Minima with the buffered firmware installed. See arduino\word_rounds_r4_buffered\README.md if it needs flashing. Wiring: A0 respiratory belt, A2 EMG, A4 spirometer; connect sensor grounds to GND.
4. Double-click START_BREATHCOMM.bat. The first launch creates a local .venv folder and installs dependencies. Later launches reuse it.
5. If only one serial port is detected the app connects automatically. Otherwise find the Arduino COM port in Windows Device Manager, enter it in the app, and start the session. Close Arduino Serial Monitor and other apps using the port.
6. Enter a participant ID and press START SESSION. Complete calibration and the three rounds. Recordings are saved inside word_rounds_data under the participant ID. Each session has recording.xlsx, samples.csv, and session.json.

The .venv folder is specific to the laptop: delete it from a copied folder before running on another laptop. Do not copy participant recordings unless you intend to share them. The app expects buffered firmware at 1200 Hz with raw 14-bit ADC readings. The current amplitude multipliers are 0.75, 1.25, and 1.75 times the calibrated baseline.

If installation fails, verify internet access and Python 3.12, then rerun the launcher. Data files must be saved to a folder where the Windows user has write permission.
