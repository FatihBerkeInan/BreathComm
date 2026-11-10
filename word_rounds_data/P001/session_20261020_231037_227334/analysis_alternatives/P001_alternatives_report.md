# P001: expanded reconstruction and word decoding

## Scope and validation

Nested whole-round holdout. Model/features/input choice use only inner training rounds. Entire recording previously examined: all results exploratory; require untouched new-session validation.

Eight known pre-segmented word presentations per round, three rounds, one participant. No target waveform, word order, absolute clock, or round number as predictive features. No new permutation significance claimed for expanded search.

All filters are causal and initialized separately by round. Regression uses 20 Hz features, 0–3 seconds of past input, and excludes the first four seconds for warm-up. Word classification observes the full known presentation window. The reconstructed-spirometer branch therefore uses only the available post-warm-up samples of the first presentation in each round. Standardization is fitted on training inputs only. No source recordings were altered.

## Reconstruction

| Inputs | Earlier r | New r | Earlier R² | New R² | New RMSE ADC |
|---|---:|---:|---:|---:|---:|
| Respiratory belt | 0.740 | 0.734 | 0.547 | 0.538 | 395.0 |
| EMG | 0.033 | 0.045 | -0.020 | -0.015 | 585.9 |
| Belt + EMG | 0.721 | 0.721 | 0.518 | 0.518 | 403.5 |

Additional methods: extra-trees, random forests, deeper boosted trees, distance-weighted nearest neighbors and an approximate RBF kernel ridge model. Original ridge and boosted models remain candidates. Inner validation minimizes mean squared error, not correlation. Correlation is not accuracy; R² compares against a constant overall mean. The reference is inspiration-only, in uncalibrated ADC counts.

## Word decoding

Compared 159 combinations of input, feature family and classifier inside nested round-based validation.

| Input choice | Earlier correct | New correct | New accuracy |
|---|---:|---:|---:|
| Respiratory belt | 11/24 | 12/24 | 50.0% |
| EMG | 2/24 | 3/24 | 12.5% |
| Belt + EMG | 5/24 | 5/24 | 20.8% |
| Any inputs | not tested | 12/24 | 50.0% |

The Any inputs row lets inner training validation choose the sensor combination as well as method. The three other rows fix the sensor combination in advance. The best of those three is still a sensor choice made after inspecting results; a fresh session must test the final frozen procedure.

Feature families: original 32-point representations; expanded 48-point normalized shapes; amplitude summaries; relative spectral power; autocorrelation; and breathing-event timing. Belt features include drift-corrected displacement, smoothed derivative and rectified derivative. EMG includes log-RMS envelopes (100/400 ms) of 20–450, 20–80, 80–200 and 200–450 Hz bands. Timing features include peak counts and positions, peak heights and positive-activity cumulative timing quantiles. These are generic waveform features, not external word templates.

Classifiers: nearest centroid, ridge classifiers (0.1/10/1000), nearest neighbor, RBF SVM (C 0.1/1/10), logistic regression and extra-trees. A separate branch classifies cross-fitted reconstructed spirometer features with centroid, ridge or SVM. LDA was excluded because inner fitting has only eight samples for eight classes, which does not meet its fitting requirement.

Ridge100 mapping to spirometer learned only from training-round spirometry. Training reconstructions cross-fit by round, or four guarded temporal blocks when only one training round is available. 3-second guards. No test spirometry is supplied to word classifier.

## Exploratory candidate scores: do not confuse with independent validation

The CSV catalog lists each fixed candidate’s outer-round performance. Picking its highest score after seeing those scores is a post-hoc choice, unlike the nested selection rows above. Scores here are included for transparency, not as a new unbiased estimate. No expanded-search permutation p-value is claimed.

Top five fixed candidates (post-hoc ranking):

- Respiratory belt|original / extra_trees: 18/24 (75.0%).
- Respiratory belt|shape / centroid: 14/24 (58.3%).
- Respiratory belt|reconstructed_spiro / svm1: 14/24 (58.3%).
- Respiratory belt|reconstructed_spiro / centroid: 14/24 (58.3%).
- Respiratory belt|shape / extra_trees: 14/24 (58.3%).

Two-step candidates (post-hoc ranking):

- Respiratory belt|reconstructed_spiro / svm1: 14/24 (58.3%).
- Respiratory belt|reconstructed_spiro / centroid: 14/24 (58.3%).
- Belt + EMG|reconstructed_spiro / ridge10: 12/24 (50.0%).
- Belt + EMG|reconstructed_spiro / centroid: 11/24 (45.8%).
- Belt + EMG|reconstructed_spiro / svm1: 11/24 (45.8%).
- Respiratory belt|reconstructed_spiro / ridge10: 10/24 (41.7%).
- EMG|reconstructed_spiro / svm1: 5/24 (20.8%).
- EMG|reconstructed_spiro / centroid: 5/24 (20.8%).
- EMG|reconstructed_spiro / ridge10: 4/24 (16.7%).

## Selection by held-out round

| Inputs | Test round | Selected features | Selected classifier | Inner correct /16 | Test correct /8 |
|---|---:|---|---|---:|---:|
| Respiratory belt | 1 | Respiratory belt / shape | ridge.1 | 8 | 4 |
| EMG | 1 | EMG / original | ridge.1 | 5 | 1 |
| Belt + EMG | 1 | Belt + EMG / original | centroid | 6 | 2 |
| Any inputs | 1 | Respiratory belt / shape | ridge.1 | 8 | 4 |
| Respiratory belt | 2 | Respiratory belt / shape | centroid | 9 | 4 |
| EMG | 2 | EMG / summary | centroid | 4 | 2 |
| Belt + EMG | 2 | Belt + EMG / shape | ridge.1 | 4 | 2 |
| Any inputs | 2 | Respiratory belt / shape | centroid | 9 | 4 |
| Respiratory belt | 3 | Respiratory belt / reconstructed_spiro | centroid | 8 | 4 |
| EMG | 3 | EMG / summary | ridge.1 | 4 | 0 |
| Belt + EMG | 3 | Belt + EMG / summary | centroid | 4 | 1 |
| Any inputs | 3 | Respiratory belt / reconstructed_spiro | centroid | 8 | 4 |

## Practical limits and next step

There are only 24 word presentations (three per class) from a single recording. Increasing the search can overfit this recording even with nested folds because the dataset has already informed analysis decisions. These numbers do not establish continuous-stream word detection or performance in a new session or person. The top direct candidate has been frozen in frozen_word_candidate.joblib with a manifest identifying its training session, feature representation, classifier and SHA256. This final artifact is trained on all 24 presentations; it is not used to calculate the held-out scores. Test it on an untouched second session without further tuning. EMG performance here does not establish whether EMG is useful in other recordings or electrode placements.

## Reproduce

Run analysis_p001/try_alternatives.py, then analysis_p001/plot_alternatives.py. The original analysis and recording remain unchanged. Full selections, all trial predictions and candidate scores are included alongside this report.