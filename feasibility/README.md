# Feasibility test: reconstructing the spirometer waveform from ECG + EMG

## Data
Biagetti G., Carnielli V.P., Crippa P., Falaschetti L., Scacchia V., Scalise L., Turchetti C. (2019).
*Dataset from spirometer and sEMG wireless sensor for diaphragmatic respiratory activity monitoring.*
Data in Brief 25:104217. doi:10.1016/j.dib.2019.104217. License CC BY 4.0.

- 8 healthy adults (23–30 y). Spirometer airflow (AD Instruments ML311 + MLT1000L flow head) and
  diaphragm surface EMG (lowest right intercostal space, midclavicular line), both at 2 kHz, recorded
  simultaneously; 5 deep + 5 normal breaths repeated, plus 30 s quiet breathing (~6.4 min per subject).
- **No separate ECG lead.** The heart's QRS complexes are clearly visible in the EMG channel, so the
  ECG is derived from it (5–40 Hz band). This mimics a single chest electrode carrying both signals.
- Download: `data/biagetti2019_diaphragmatic_sEMG.zip` (from the Elsevier supplementary file).

## Method (`run_feasibility.py`)
1. **Reference volume:** flow minus its resting offset → 10 Hz low-pass → integrated → breath-by-breath
   baseline correction (piecewise-linear through end-expiratory troughs). The raw flow is quantized
   (0.123 L/s steps) with a ≈ −0.5 L/s offset, so the plain integral drifts.
2. **ECG features:** R-peaks in the 5–40 Hz band → instantaneous heart rate and R-peak amplitude.
3. **EMG feature:** 30–450 Hz band, QRS complexes blanked (−40/+80 ms), 100 ms RMS envelope.
4. **Model:** ridge regression from 3 s of past and 0.5 s of future feature history (20 Hz) to volume.
   Trained and tested **within each subject** with blocked 5-fold cross-validation (3 s guard gaps;
   ridge penalty chosen by inner blocked CV), so every prediction is on unseen data.
5. **Chance level:** same pipeline with the features circularly time-shifted (≥ 30 s), 10 repeats.
6. **Metrics:** waveform Pearson r, RMSE and RMSE normalized to the 5–95th-percentile range (NRMSE);
   per breath: reconstructed vs true tidal volume (r) and deep-vs-normal discrimination (ROC AUC).
   Group comparisons: Wilcoxon signed-rank, n = 8.

## Results (mean ± SD over 8 subjects, held-out data)

| Features | Waveform r | Chance r | NRMSE | Flow r | Per-breath V_T r | Deep vs normal AUC |
|---|---|---|---|---|---|---|
| ECG only | 0.42 ± 0.19 | −0.02 | 29% | 0.46 | 0.29 | 0.77 |
| EMG only | 0.53 ± 0.28 | −0.04 | 26% | 0.55 | 0.45 | 0.85 |
| **ECG + EMG** | **0.64 ± 0.17** | 0.01 | **24%** | **0.65** | 0.45 | 0.84 |

- ECG + EMG > EMG alone: higher r in all 8 subjects (Wilcoxon p = 0.008); ECG + EMG > ECG alone (p = 0.023).
- Every feature set is above chance (p = 0.008).
- Best subject r = 0.90 (S1); weakest r = 0.34 (S3, which has EMG motion artifacts).
- Figure: `out/Feasibility_ECG_EMG_to_spiro.png`; all numbers: `out/results.json`.

## Limitations
- Only 8 subjects and ~6 min each; deep/normal breaths only (not our 3-breath command patterns).
- ECG is derived from the EMG electrode, not a proper ECG lead; our planned AD8232 lead should be cleaner.
- Diaphragm site, not the parasternal site planned in the proposal.
- Absolute liters are unreliable in this dataset (flow quantization; S3/S6 reach 6–8 L), so errors are
  reported normalized per subject. Models are calibrated per subject, as in the app.
- The model uses 0.5 s of future samples (offline analysis); a real-time decoder would be causal.

Run: `python run_feasibility.py` (≈ 4 min), then `python make_feasibility_figure.py`.
