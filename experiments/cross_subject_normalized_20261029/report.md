# Cross-subject calibration normalization

The user confirmed the recordings came from different people. Earlier subject = Subject1 folder, October 27 at 9:44 AM. Later subject = session_20261027_102422_191698, 10:24 AM. Both metadata files still say P001; no source metadata was changed.

| Train on | Test on | Original | Calibration-normalized |
|---|---|---:|---:|
| Earlier subject | Later subject | 8/24 (33.3%) | 15/24 (62.5%) |
| Later subject | Earlier subject | 14/24 (58.3%) | 14/24 (58.3%) |

## Method

Use only respiratory belt, with the same original 68 features and same six classifier candidates. The first 64 shape features are already standardized within each word and remain exactly unchanged. Divide the four amplitude statistics by each subject's own normal-breathing calibration range (95th minus 5th percentile after causal 5 Hz smoothing, excluding the first two seconds). Calibration ranges were 128.23 counts for the earlier subject and 280.64 counts for the later subject. This changes amplitude units to fractions of typical calibrated belt excursion. DTW already uses standardized shapes and is unchanged.

Choose the classifier using three-fold whole-round validation on the training subject only; fit the chosen model and feature standardizer on that subject's 24 trials. Test once on all 24 trials from the other subject. The test subject supplies unlabeled normal-breathing calibration only, not labeled word examples, for the normalization. Selected classifiers remain ridge alpha=10 in the earlier-to-later direction and nearest centroid in the reverse direction. Original predictions were reproduced exactly. Within-window shape features were verified unchanged.

Normalization improves earlier-to-later accuracy by 29.2 percentage points (seven net additional correct words). The reverse direction has the same number of correct predictions but not necessarily the same errors. This is promising evidence that amplitude scaling contributes to cross-subject failure, not proof that it is the only cause. Remaining errors and asymmetry prevent reliable communication use.

Only two subjects with 24 word presentations each are available here. The recordings also differ in template amplitude settings. Their labels and outcomes have been examined previously; this is an exploratory comparison. It is calibration-assisted transfer, not zero-calibration transfer. Known word boundaries are still supplied. No autonomous continuous recognition or generalization to an unseen third person has been established.

All changes are confined to this experiment folder. No app, firmware, template, working classifier, source recording, or previous result was changed. The rejected mountain features were not used.

Files: comparison.csv, predictions.csv, model_selection.csv, results.json, and standalone run_experiment.py (imports the previous isolated cross-recording prediction helper and unchanged point-count preprocessing from the project).
