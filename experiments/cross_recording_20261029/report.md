# Cross-recording word classification

Original working app, firmware, templates and classification code remain unchanged. This experiment uses the original 68 respiratory-belt waveform features, not the rejected mountain features.

| Training recording | Test recording | Correct | Accuracy | Selected classifier |
|---|---|---:|---:|---|
| October 27, 9:44 AM (Subject1) | October 27, 10:24 AM | 8/24 | 33.3% | Ridge, alpha 10 |
| October 27, 10:24 AM | October 27, 9:44 AM (Subject1) | 14/24 | 58.3% | Nearest centroid |

Chance for eight equally represented words is 12.5%. Previous nested within-recording accuracies were 79.2% for the earlier recording and 95.8% for the later recording. The cross-recording scores do not demonstrate reliable communication performance.

## Method

For each direction, choose among the original six classifier candidates using leave-one-round-out validation inside the training recording only. Fit the chosen classifier and feature standardizer to all 24 training presentations, and predict all 24 presentations in the other recording. No target-recording fitting or parameter selection is performed. Training CV scores used for model choice are not reported as an unbiased performance estimate. The sensor-only prediction features contain no target waveform or word labels. Known protocol word boundaries are supplied, as in the previous pipeline.

The word-to-template mapping is identical in both recordings. Template amplitude settings differ between these recordings, and belt calibration ranges differ. Thus this comparison includes recording and protocol differences, not merely a possible subject difference. Both metadata files identify P001; different-person identity remains unconfirmed. Even if the recordings are different people, two people and 24 test words per person cannot establish population-wide performance. Both recordings have been examined previously, so the results remain exploratory.

In the earlier-to-later direction the model predicts MORE for 18/24 trials. Distribution differences in waveform/amplitude features are a plausible contributor, not an established causal explanation. The next experiment could predefine calibration-based amplitude normalization and evaluate it with the same source-only selection, but it has not been tested or installed here.

## Files

results.json contains scores, per-round counts and confusion matrices; predictions.csv lists every held-out prediction; training_model_selection.csv records source-only candidate scores. run_experiment.py reproduces the test from the unchanged project preprocessing module.
