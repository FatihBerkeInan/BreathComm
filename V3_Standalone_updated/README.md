# Standalone V3

Open this folder in JupyterLab or VS Code with a Python notebook kernel.
Install requirements.txt into that kernel's environment if needed.
Use NumPy 2 or later: some existing parsed pickle files reference NumPy 2 modules. The base Anaconda environment checked during preparation has NumPy 1.26.4 and cannot read every extraction. Install the requirements in the environment you select as the notebook kernel.

## Start here

- subject_waveforms.ipynb: choose a subject; read, filter and interactively view full-duration SCRIBE and GE waveforms. Loading, filter implementation and plotting code are visible in separate cells.
- alignment_steps.ipynb: load and repair clocks, detect ECG peaks, screen eligibility, fit V3, inspect results. Run one stage at a time.

The waveform viewer requires the ipympl widget backend (included in requirements.txt).
Use the toolbar to zoom/pan and Full recording to reset. Zoom refreshes from full display samples; overview bins retain extrema. Filtering is gap-safe and display-only, with skipped segments reported. Signal amplitudes remain in source units. BioZ uses a native-rate Butterworth display filter, not the Dropbox viewer's resampled nominal-ohm/ICG branch.

Small v3 Python modules remain the single reusable implementation of alignment. The alignment notebook also displays their source in optional inspection cells. Existing programmatic imports still work; v3/waveforms.py is the legacy static viewer, superseded for interactive use by subject_waveforms.ipynb.

## Data and interpretation

data_sources.json points to read-only Dropbox extractions. No Dropbox code is imported. Display channels use native per-channel elapsed clocks. Only the ECG alignment workflow fits a cross-device clock map. V3 candidate-selection block agreement is not an independent accuracy estimate.

The notebooks are saved without large outputs. Run from this folder so data_sources.json and the local v3 package are found.
