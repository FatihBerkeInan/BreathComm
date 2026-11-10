# Universal V5: six subjects, pooled classifiers

P003 was collected and retained intact, then excluded from new analyses by user request because the respiratory belt stayed near its lower floor: 93.3% of word samples between 250 and 290 counts, usually near 270. This is not proven ADC clipping. Cohort policy: project analysis_cohort.json and local cohort.json. Six included people, 24 trials each, 144 total; P008 saturation remains included.

## Completed results

| Input | Entirely unseen subject | Pooled held-out rounds |
| --- | ---: | ---: |
| belt | 32.6% (47/144) | 38.9% (56/144) |
| emg | 10.4% (15/144) | 31.2% (45/144) |
| combined | 34.0% (49/144) | 50.7% (73/144) |

Entirely unseen subject: train on five people (120 trials), test on the sixth (24), repeated six times. Model selection uses leave-person-out validation INSIDE the five training people. Test-subject data supply no labels, fitted scalers or model parameters. Pooled held-out rounds: one shared model trains on two rounds from all six people (96 trials), tests on their remaining round (48), repeated three times. Inner selection also holds out training people. This tests known people in new rounds and does not establish new-user accuracy.

| Subject | Belt | EMG | Combined |
| --- | ---: | ---: | ---: |
| P002 | 10/24 (41.7%) | 4/24 (16.7%) | 8/24 (33.3%) |
| P004 | 5/24 (20.8%) | 2/24 (8.3%) | 5/24 (20.8%) |
| P005 | 4/24 (16.7%) | 2/24 (8.3%) | 4/24 (16.7%) |
| P006__final_ | 6/24 (25.0%) | 3/24 (12.5%) | 11/24 (45.8%) |
| P007 | 13/24 (54.2%) | 3/24 (12.5%) | 14/24 (58.3%) |
| P008__fin_ | 9/24 (37.5%) | 1/24 (4.2%) | 7/24 (29.2%) |

## Model and signal processing

One shared template-ID model per input mode; no subject identity input. Normalized belt and robust EMG waveforms, derivative shape, peak timing, relative amplitude, area, width, onset/offset and time fractions. Twelve candidate configurations per mode: L1 nearest/class-mean, ridge, RBF SVM and ExtraTrees, using waveform/event/combined features. All scaling and candidate selection use training partitions only. Neither the target waveform nor actual template/word is a feature. No spirometer signal or baseline calibration is required by the completed classifier. Absolute trial duration is not an explicit feature.

After evaluation, three shared models were refit on all 144 trials. Their replay on training data is not test accuracy. Full-data configuration selection scores in models/configurations.json and deployment.json are not independently validated results; use nested estimates above. Full input hashes, every prediction, inner choices and candidate scores are saved.

## Randomized mappings require care

Words have different pattern assignments across people. YES is T06 for P002, T09 for P004, T01 for P005/P007, T03 for P006, and T05 for P008. Directly pooling word labels therefore teaches contradictory patterns. The completed shared model predicts a template ID from twelve possible codes, restricted at inference to the eight configured codes, then translates using the configured word-to-template mapping. This needs no labeled training from a new person, but requires a known mapping. A factory product should use one consistent mapping or explicitly configure it.

Fixed direct-word SVM controls achieved only 14.6% belt, 12.5% EMG, 16.7% combined on unseen people (eight-word chance is 12.5%). They are retained in results/predictions.csv. This control is confounded by deliberately different mappings and is not purely a sensor-quality comparison.

## Personalized comparison and limits

Personalized V4 on the SAME six retained people: belt 110/144 (76.4%), EMG 57/144 (39.6%), combined 108/144 (75.0%). Those models use labeled rounds from each person. Original seven-person 67.3% belt results use a different denominator. Neither is directly interchangeable with universal results.

Current new-person accuracy is too low to claim accurate plug-and-play communication. Six people provide development validation, not a prospective confirmation cohort. Inner model choices are unstable with so few people. Selecting the best candidate after viewing outer results would be optimistic, and is not substituted for nested evaluation.

Word windows are already segmented using recorded acquisition ranges. Boundary timing can carry information; continuous live onset detection is not evaluated. Whole-window smoothing/normalization is offline. Existing recording reader expects a complete 24-window session. No acquisition app or live product model was changed. P005 weak response, P008 saturation and variable breathing pace remain in the cohort.

## Optional structured comparison: incomplete

evaluate_structured.py was started for shared individual-breath depth/duration classification plus timing decoding. Automatic approval review interrupted it over an unverified Visual Studio telemetry connection. A Python network guard did not resolve that execution-environment rejection. Its partial checkpoint, if present, is retained for diagnosis but is NOT a completed six-person result and is excluded from every result above. Do not run that optional script until the environment issue is resolved. No structured model or gain is claimed.

## Use

- inspect_results.ipynb displays frozen held-out accuracy with Matplotlib widgets.
- run_evaluation.bat repeats the completed classifier evaluation and report generation.
- predict_recording.py --recording PATH_TO_SESSION --mode belt --output predictions.csv loads the final shared model for offline inference. Replaying a training session does not measure generalization.
- processing.py and universal.py implement the shared model without imports from earlier experiments. Scripts that rerun evaluation expect the original project/raw-data layout.

P003 raw data, the acquisition app and V1-V4 historical results remain unchanged.
