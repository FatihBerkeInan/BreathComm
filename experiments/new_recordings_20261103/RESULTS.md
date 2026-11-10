# Word classification on the newly uploaded recordings

Seven new complete recordings contributed 168 word trials. Belt-only classification scored **92/168 (54.8%)**, compared with **42/168 (25.0%)** for EMG and **62/168 (36.9%)** for belt plus EMG. Chance is 12.5% across eight words. Belt-only performed better than the combined inputs in every new recording.

## Primary results

| Recording label | Belt only | EMG only | Belt + EMG |
| --- | --- | --- | --- |
| P002 | 62.5% (15/24) | 45.8% (11/24) | 58.3% (14/24) |
| P003 | 29.2% (7/24) | 0.0% (0/24) | 20.8% (5/24) |
| P004 | 37.5% (9/24) | 33.3% (8/24) | 29.2% (7/24) |
| P005 | 41.7% (10/24) | 16.7% (4/24) | 20.8% (5/24) |
| P006__final_ | 50.0% (12/24) | 12.5% (3/24) | 29.2% (7/24) |
| P007 | 87.5% (21/24) | 25.0% (6/24) | 50.0% (12/24) |
| P008__fin_ | 75.0% (18/24) | 41.7% (10/24) | 50.0% (12/24) |
| Overall | 54.8% (92/168) | 25.0% (42/168) | 36.9% (62/168) |

P006 uses the `P006__final_` folder and P008 uses `P008__fin_`. Each recording contains three complete rounds, with eight words per round.

## How these scores were obtained

- The existing 32-point classifier representation was kept unchanged: 68 belt features, 210 EMG features, or 278 combined features. No smoothing or point-count optimization was performed on this upload.
- Belt: causal 5 Hz low-pass followed by 0.03 Hz high-pass; derivative from the low-pass signal with a 50 ms trailing mean. EMG: causal 20-450 Hz band-pass and six log-RMS envelopes. Features use approximately 20 Hz block averages.
- Each round was held out once. The other two rounds trained the model. Classifier choice used only an inner split of those two training rounds; feature scaling used training data only.
- The six original candidates were centroid, ridge at 0.1/10/1000 regularization, nearest neighbor, and DTW. Ties retain the original candidate priority.
- The original 5,000 within-round label permutation procedure was run for every recording and input combination. Its raw and within-recording modality-adjusted p-values are in `accuracy.csv`. They are not adjusted across every subject and model comparison.
- Word boundaries were supplied by the experiment. Templates, timestamps, word order, and spirometry were not classifier features. These are within-recording results, not cross-person generalization or continuous word detection.
- With only three examples of each word per recording, each outer fold trains on two examples per word. Accuracy estimates are therefore exploratory and sensitive to individual trials.

## All fixed candidates, for comparison

| Classifier | Belt only | EMG only | Belt + EMG |
| --- | --- | --- | --- |
| centroid | 54.2% | 19.6% | 35.1% |
| ridge_0.1 | 53.0% | 23.2% | 36.3% |
| ridge_10 | 57.7% | 23.2% | 36.3% |
| ridge_1000 | 56.0% | 20.8% | 38.1% |
| 1nn | 50.0% | 22.6% | 33.9% |
| dtw | 28.0% | 23.2% | 31.0% |

These candidates each use training-only scaling and held-out rounds, but this table is a post hoc comparison of test results. The primary table above uses classifier selection inside the training folds. The highest aggregate fixed-model belt score is ridge_10 at 97/168 (57.7%); selecting it after viewing this table would require a new independent recording to validate that choice.

## Data-quality findings and exclusions

- The upload contains 26 recordings. Ten have three fully observed eight-word rounds: seven new recordings and three exact copies of earlier recordings. Incomplete attempts and the simulated recording were excluded from this protocol.
- The newest P001 recording (`session_20261103_085129_215688`) has only 12 fully observed word windows plus a partial next word. It was not treated as a complete 24-trial test.
- Several new session files retain status `recording` and range status `planned`. Eligibility was checked against the actual CSV samples, including observed word labels, start/end coverage, and continuity. Their intact 24 word windows were evaluated despite stale metadata status.
- P006 final contains a 37.47-second acquisition gap during calibration, before the analysis rounds. All word trials are continuous. The global sample-count/duration estimate would incorrectly give about 1099 Hz, so its sample rate was estimated from intact round intervals (about 1200 Hz). The original filter and feature settings were then applied at that rate. No missing calibration data was interpolated or fabricated.
- P008 final reaches 13,612 belt counts, and 23.24% of its word-phase belt samples are at least 13,000. This flags a possible upper-range problem, but the threshold alone does not establish clipping or explain particular classification errors.
- Source recordings, production models, and the existing notebook were not modified.

## Historical recordings rerun for reference

| Recording | Belt only | EMG only | Belt + EMG |
| --- | --- | --- | --- |
| P001/Subject1 | 79.2% | 20.8% | 58.3% |
| P001/session_20261020_231037_227334 | 45.8% | 8.3% | 20.8% |
| P001/session_20261027_102422_191698 | 95.8% | 37.5% | 58.3% |

Historical saved predictions were reproduced exactly for all three recordings. They were excluded from the seven-recording overall scores.

## Files

- `new_recordings_accuracy.csv`: primary scores and permutation statistics for the seven new recordings.
- `new_recordings_predictions.csv`: every held-out prediction.
- `new_recordings_per_word.csv`: performance for each word and sensor combination.
- `new_recordings_fixed_models.csv`: aggregate results of each fixed classifier.
- `selected_models_by_round.csv`: model chosen by each training split, including historical recordings.
- `recording_audit.csv` and `word_window_audit.csv`: complete inclusion/exclusion and timing checks.
- `confusion_matrices.json`: confusion matrices in the word order from `settings.json`.
- `run_models.py`: reproducible runner. Keep it in `breathcomm_app/experiments/new_recordings_20261103/` and run with Anaconda Python. It imports the project's existing original classifier implementation.

The archived bundle contains no raw sensor recordings. Original records remain in `word_rounds_data_new/word_rounds_data/`.
