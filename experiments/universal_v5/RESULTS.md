# Universal V5.1: complete new-subject breath-decoder results

All six leave-one-subject-out test folds finished and are preserved in results/structured_unseen_predictions.csv. Each input has 144 unique predictions, 24 for each held-out person. P003 remains collected, retained and excluded under analysis_cohort.json because the respiratory belt stayed near 270 counts for most word samples (93.3% between 250 and 290), not confirmed ADC clipping.

| Input | Previous pattern classifier | Shared breath decoder |
| --- | ---: | ---: |
| belt | 32.6% (47/144) | 52.1% (75/144) |
| emg | 10.4% (15/144) | 11.1% (16/144) |
| combined | 34.0% (49/144) | 52.1% (75/144) |

| Subject | Belt | EMG | Belt + EMG |
| --- | ---: | ---: | ---: |
| P002 | 20/24 (83.3%) | 8/24 (33.3%) | 20/24 (83.3%) |
| P004 | 8/24 (33.3%) | 3/24 (12.5%) | 7/24 (29.2%) |
| P005 | 7/24 (29.2%) | 1/24 (4.2%) | 8/24 (33.3%) |
| P006__final_ | 9/24 (37.5%) | 2/24 (8.3%) | 8/24 (33.3%) |
| P007 | 14/24 (58.3%) | 0/24 (0.0%) | 14/24 (58.3%) |
| P008__fin_ | 17/24 (70.8%) | 2/24 (8.3%) | 18/24 (75.0%) |

## What was learned

For each outer fold, train on five people and test on the sixth. The decoder detects sensor-only breath candidates, uses shared supervised classifiers for depth and duration, then combines category probabilities with gaps and onset/peak intervals across candidate triples to score all eight configured words. Signals and timing are normalized within a word window. Regularized logistic versus ExtraTrees and timing weights 0, 0.5, 2 or 8 are chosen by leave-person-out validation inside the training people. The test person's labeled word trials are never used to fit scalers, classifiers or timing regression. The saved predictions record selected kind and timing weight for each outer fold.

Compared with earlier shared waveform/event features, belt gains 28 correct words and combined gains 26. EMG alone gains one and remains close to eight-word chance (12.5%). This is a useful developmental signal for the individual-breath approach, not a confirmed product accuracy estimate.

## Important difference from the earlier classifier

The breath decoder receives ALL EIGHT candidate templates for the held-out person, never the actual word or its single correct template. Those candidate timings were generated from that person's spirometer baseline calibration. No spirometer waveform is an input feature, but calibration-derived configuration is an indirect dependency. This is transfer without labeled word training, NOT transfer without calibration.

The previous shared pattern classifier needs only the configured word-to-pattern mapping. Random word assignments differ across participants, so a common factory codebook or explicit mapping remains necessary. These two methods do not have identical setup-information requirements; the gain must not be attributed solely to the machine-learning classifier.

Existing acquisition files supply complete word windows. The evaluation does not solve continuous live word-onset detection. Whole-window smoothing and normalization are offline. Labels on individual breaths are weak labels aligned with intended templates, not independent manual breath annotations. Six people are a small, repeatedly explored development cohort. Fresh users with a fixed mapping and a prespecified calibration protocol are needed to confirm the gain.

## Completion status

- COMPLETE: all six unseen-person folds and all three sensor inputs; model/weight choice nested inside training people.
- VERIFIED: optimized decoder full posteriors match the original decoder within 1e-12 on 64 synthetic cases spanning 3-6 candidate breaths and all four timing weights; see decoder_equivalence.json.
- INCOMPLETE: remaining pooled held-round folds, full nested selection between pattern and breath families, and final structured-model refit/export.
- A completed first pooled-round checkpoint is retained for diagnosis but is not reported as full pooled-round accuracy.
- Automatic approval review stopped the continuing job over an unverified Visual Studio telemetry connection despite a Python network guard. No permission was granted to that destination. Do not treat the unfinished steps as completed or bypass that rejection.

The earlier fitted pattern models, deployment configuration and historical V5 results remain available and unchanged. No new final structured deployment model is claimed. RESULTS_pattern_only.md preserves the previous report. inspect_results.ipynb defaults to the completed unseen-person breath predictions. The acquisition app and V1-V4 are unchanged. Raw recordings are not included in the archive.
