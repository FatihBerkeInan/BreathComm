# P001: spirometer reconstruction and eight-word recognition

## Main finding

Respiratory belt alone performed best in this recording. Adding the current EMG features did not improve performance. Word decoding reached 11/24 correct (45.8%), which is above the 12.5% chance level but insufficient for reliable word selection.

## Data and validation

- One completed P001 session; three randomized rounds, eight words per round.
- Only 24 word trials, with three examples per class. Each test fold contains eight presentations.
- Outer evaluation leaves one entire round out; inner evaluation uses only the two training rounds to choose models.
- No random sample/window split; neighboring samples of the same presentation cannot appear in both training and test.
- No stimulus target, word order, timestamps, position, round ID, or word label is used as a model input. Round IDs and presentation boundaries are used only for grouping and segmentation.
- The analysis is participant-specific and exploratory. It is not a test on a new person or a new recording session.

## Spirometer reconstruction

The reference is the saved nonnegative inspiration-only sensor waveform in ADC counts, not lung volume. Zero cannot distinguish expiration from holding. The calibration period is excluded from regression fitting and evaluation. Reconstruction uses 20 Hz summary samples, causal filters, and 0–3 seconds of sensor history. Filtering is initialized independently in each round. The first four seconds of each round are omitted to allow history and filter warm-up.

| Inputs | Correlation r | R² | RMSE (ADC) | NRMSE | Inspiration AUC |
|---|---:|---:|---:|---:|---:|
| Respiratory belt | 0.740 | 0.547 | 391.3 | 22.4% | 0.946 |
| EMG | 0.033 | -0.020 | 587.1 | 33.6% | 0.486 |
| Belt + EMG | 0.721 | 0.518 | 403.5 | 23.1% | 0.947 |

R² = 0 corresponds to a constant-mean reference; negative R² indicates worse performance. Correlation is not percent accuracy. NRMSE is RMSE divided by the reference 5th-to-95th percentile range. AUC measures ranking inspiration versus baseline (threshold = 15% of training-round reference 95th percentile), not exact waveform reconstruction.

Regression candidates: standardized ridge regression (penalties 1, 100, 10000) and constrained histogram gradient-boosted trees (150 iterations, maximum seven leaves, maximum depth three). Selection minimizes mean squared error on the inner held-out training round.

Belt features: causal low-pass belt signal, high-pass belt signal, smoothed derivative, and trailing standard deviation. EMG features: causal 20–450 Hz band-pass RMS envelopes at 100/300/1000 ms and RMS power summaries from 20–80, 80–200, and 200–450 Hz bands. Features are standardized on training rounds only.

## Eight-word recognition

Classification receives the full, known presentation window before making a prediction. It does not find command boundaries in a continuous stream. Every presentation is encoded by 32 time-normalized sensor-shape bins plus sensor amplitude summaries. No target waveform enters the classifier.

| Inputs | Correct | Accuracy | Round 1 | Round 2 | Round 3 | Permutation p, corrected |
|---|---:|---:|---:|---:|---:|---:|
| Respiratory belt | 11/24 | 45.8% | 3/8 | 4/8 | 4/8 | 0.0018 |
| EMG | 2/24 | 8.3% | 1/8 | 1/8 | 0/8 | 0.9702 |
| Belt + EMG | 5/24 | 20.8% | 2/8 | 2/8 | 1/8 | 0.4301 |

Classifier candidates: nearest centroid, ridge multiclass scores (penalties 0.1, 10, 1000), Euclidean 1-nearest-neighbor, and constrained dynamic-time-warping 1-nearest-neighbor. The inner validation accuracy chooses the method; predefined ties favor the simpler centroid method.

The permutation test repeats the entire nested classifier-selection process for 5,000 label permutations, independently shuffling labels within each round while preserving one example of each class per round. The reported corrected p-value uses the maximum null accuracy across the three sensor combinations. This checks an above-chance association in this session; it does not establish practical reliability or generalization.

## Interpretation and next validation

- Belt-based models partially recover inspiration timing and waveform shape, but miss some pulse amplitudes and sharp events.
- The tested EMG features alone do not reconstruct the spirometer above the constant baseline or decode the word patterns above chance. This applies to this recording and these methods, not to EMG in general.
- Combined inputs were slightly worse than belt-only reconstruction and substantially worse for words. With so few trials, extra EMG features can add noise and overfitting.
- Keep the next complete P001 session untouched as a new test set. Collect more examples of every word across multiple sessions before tuning further.
- Assess new participants separately, and evaluate automatic command segmentation and abstention before considering live word selection.

## Files

- `reconstruction_heldout_predictions.csv`: every held-out reconstruction sample.
- `word_trial_predictions.csv`: every actual/predicted word, sensor set, round, and correctness.
- `results.json`: methods, fold metrics, model selections, and confusion matrices.
- `classification_permutation_null.npz`: permutation null counts.
- Reproduce with `analysis_p001/run_analysis.py`, then `analysis_p001/make_figures.py`.