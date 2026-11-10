# Respiratory belt mountain-feature experiment

This is a separate offline experiment. App, firmware, templates and existing analysis files were not changed. Both recordings still identify the participant as P001; no assumption of different people is made.

| Recording | Current 68 features | Mountain features only (37) | Combined features (105) |
|---|---:|---:|---:|
| October 27, 9:44 AM (Subject1 folder) | 19/24 (79.2%) | 7/24 (29.2%) | 16/24 (66.7%) |
| October 27, 10:24 AM | 23/24 (95.8%) | 23/24 (95.8%) | 24/24 (100.0%) |

## What was added

The original 32-point drift-corrected belt waveform and derivative plus four amplitude statistics remain unchanged (68 features). Only the new feature branch uses additional smoothing: a third-order 1 Hz low-pass filter at the approximately 20 Hz model rate, followed by a nine-sample second-order Savitzky-Golay smoother. Both operate on each completed known word window. This is offline, noncausal processing, not a tested live implementation.

Peaks must have at least 10% of the window range in prominence and be at least 0.8 seconds apart. At most the three most prominent peaks are retained in chronological order; the detector does not force three peaks to exist. Start/end are 20% excursion crossings between the peak and neighboring troughs, not exact physiological breath boundaries.

The 37 new features describe candidate peak count; per-breath presence, start/peak/end time, baseline-relative start/peak/end magnitude, rise time, fall time, total duration; and two between-breath gaps, peak intervals, and amplitude ratios. Amplitudes are normalized to the calibration belt 5th-to-95th-percentile range. This avoids using spirometer amplitude for belt scaling. Raw absolute belt offset is not treated as useful breathing amplitude.

## Validation

Both original baselines reproduced every saved prediction exactly. Outer leave-one-round-out evaluation has 16 training and eight test word presentations per fold. Classifier selection occurs only inside those 16 training presentations, holding out one training round at a time. Feature standardization is fitted on training data only. Original classifiers are nearest centroid, ridge (0.1/10/1000), nearest neighbor, and DTW nearest neighbor. Combined features additionally select a peak-feature weight of 0.25, 1, or 4 inside training rounds. Blocks are scaled to comparable average feature energy. The augmented DTW distance includes a training-standardized peak-feature distance, so it also receives the new information.

No spirometer, EMG, target values, word order, position, round number, or word label enters the predictor features. Rounds provide grouping and protocol boundaries provide segmentation. Event times are relative to the supplied word start. The protocol-defined window length and endpoint clipping can therefore influence timing features. This does not demonstrate autonomous word/breath segmentation.

## Interpretation

In the latest recording, the combined method fixes the previous YES-to-BATHROOM error in round 3, with no new mistakes. It scores 8/8 on each held-out round. The improvement is one presentation (4.2 percentage points); a two-sided exact paired test is p=1.0, so the gain is not statistically established.

In the earlier recording, the combined method fixes zero baseline errors and introduces three new errors. Its fold scores are 7/8, 7/8, and 2/8, versus baseline 7/8, 7/8, and 5/8. The exact paired p-value is 0.25. Three usable peaks were detected in 20/24 earlier trials, with only two in four trials; all 24 latest trials had three usable peaks. Missed peaks and uncertain trough boundaries can make the added features unstable. With only 16 training examples per fold, extra features and model selection can also overfit.

These recordings have already been examined previously. This is exploratory evidence, not a prospective test or proof of improvement on another person/session. Do not replace the current system based on this result. Freeze the detector and evaluate an untouched recording next.

## Files

- comparison.png: accuracy comparison.
- Each session subfolder: all_landmarks.png for visual inspection of every detected breath, comparison.csv, folds.csv, predictions.csv, landmark_features.csv, detected_events.csv, and results.json.
- run_experiment.py: reproducible standalone experiment. It imports unchanged belt preprocessing from analysis_p001/point_count_analysis.py in the parent project.

Detector sanity checks passed on a synthetic three-peak signal. No live hardware performance was tested.
