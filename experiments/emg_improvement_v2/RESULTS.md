# V2 signal-processing and word-classification research

## Result and status

The saved V2 candidate improves the retrospective aggregate scores. The largest change is replacing the original feature-concatenation fusion with a training-selected weighted combination. EMG improves substantially for P002 and P004, but the gain is not uniform across people.

| Inputs | V1 | V2 candidate | Gain |
| --- | --- | --- | --- |
| EMG | 25.0% (42/168) | 31.5% (53/168) | +6.5 points |
| Respiratory belt | 54.8% (92/168) | 63.1% (106/168) | +8.3 points |
| Belt + EMG | 36.9% (62/168) | 59.5% (100/168) | +22.6 points |

| Subject | EMG V1 | EMG V2 | Belt V1 | Belt V2 | Combined V1 | Combined V2 |
| --- | --- | --- | --- | --- | --- | --- |
| P002 | 45.8% | 83.3% | 62.5% | 79.2% | 58.3% | 87.5% |
| P003 | 0.0% | 4.2% | 29.2% | 20.8% | 20.8% | 8.3% |
| P004 | 33.3% | 50.0% | 37.5% | 58.3% | 29.2% | 50.0% |
| P005 | 16.7% | 8.3% | 41.7% | 33.3% | 20.8% | 33.3% |
| P006__final_ | 12.5% | 20.8% | 50.0% | 75.0% | 29.2% | 66.7% |
| P007 | 25.0% | 16.7% | 87.5% | 100.0% | 50.0% | 100.0% |
| P008__fin_ | 41.7% | 37.5% | 75.0% | 75.0% | 50.0% | 70.8% |

These predictions hold out entire rounds, never fit a classifier to the word trial it predicts, and do not take the trial's target waveform, actual word or template ID as an inference input. However, preprocessing families were developed by inspecting and repeatedly testing these same seven people. These are **retrospective development results, not an untouched confirmation set**. The two fixed V2 components are engineering candidates chosen after exploration; their apparent gains may be optimistic. Collecting new recordings is the next validation step.

The combined model's radius and EMG weight are chosen using only the two outer-training rounds; ties favor less EMG. The full-recording fitted model files use all 24 trials to prepare future inference and are not used to calculate the held-out scores above.

## What the actual signals show

- P002 and P004 have large, nearly periodic sharp deflections that dominate conventional RMS. Their regularity and shape are consistent with cardiac contamination, but no separate ECG reference was recorded, so this is an interpretation rather than a confirmed ECG diagnosis.
- P003's raw EMG spans only a small ADC range and has little visible three-breath modulation. Its belt is also nearly flat for many instructed breaths. Filtering cannot recover a reliable three-breath code when the recorded channel does not contain one.
- P005 and P006 show more tonic/slowly changing activity than clean repetitions of the intended three pulses. P007 has a large amplitude-state change within round 1. P008 has substantial belt upper-range exposure (already documented in V1).
- Your area/peak/width/pause hypothesis was tested explicitly. Features included burst area fractions, peak height, width at 50% and 80% prominence, onset/offset, gaps, activity center, rise/fall rate and height/area ratios. A hierarchical model also classified three intended depth categories and three intended length categories before matching each subject's known word codebook.
- The semantic approach did not beat the saved V1 EMG score: its best fixed exploratory candidate achieved 39/168. In template-aligned diagnostic crops, intended depth vs gated-EMG peak had subjectwise Spearman correlations from about -0.13 to +0.32, mostly near zero. Those template-aligned crops are **diagnostics only** and never enter the word classifier.
- EMG area under the envelope is an activity-time measure. It is not a measured volume of air. Intended small/medium/large depth also need not equal small/medium/large EMG in a noisy surface recording.

## Saved V2 processing

### EMG

1. Causal fourth-order 20-450 Hz Butterworth band-pass on each observed EMG word window.
2. Form approximately 20 ms blocks. Convert each block's median absolute amplitude to a Gaussian-equivalent amplitude estimate by dividing by 0.6745.
3. Median-smooth at approximately 260, 500 and 1020 ms; lightly Gaussian-smooth at about 60 ms. Median smoothing suppresses brief extreme peaks more strongly than squared-amplitude RMS.
4. Retain 32 normalized shape points and a small set of magnitude/area-distribution statistics for each envelope.
5. Fit three ridge classifiers (alpha=10), standardizing features with training data only. Standardize their class scores and average across the three time scales.

This is a robust-envelope classifier, not a claim that true respiratory EMG has been fully separated from ECG. Conventional RMS, ARV, high-pass cutoffs of 20/40/80 Hz, 60 Hz harmonic notches, low-frequency motion, simple QRS gating, single-channel cardiac-template subtraction, multiband activity and fixed sample entropy were also tested. Their manifests and outcomes, including failures, are retained.

### Belt

The original causal belt filters and two classifier channels are retained (drift-corrected belt and smoothed derivative). Each word is normalized and represented by the original 32 points, then interpolated to 96 comparison points. Instead of a high-dimensional concatenation classifier, V2 uses mean absolute waveform distance to the training examples of each class. The default matcher permits no time warping, preserving discriminative gaps. The fusion procedure may select a one-point warp (about one percent of the window) using training rounds.

### Fusion

EMG and belt class scores are normalized separately and combined with weights from 0, 0.1, 0.25, 0.5, 0.75 or 1 for EMG. The weight and small belt warp are selected in an inner training-only round split. A zero EMG weight is allowed when the extra channel does not help training validation. The combined candidate still trails the fixed belt matcher overall; use the fixed belt default when maximizing the present aggregate score is the priority.

## Ablations and unsuccessful approaches

| Procedure | Inputs | Outcome |
| --- | --- | --- |
| V1: nested candidate selection | EMG | 42/168 (25.0%) |
| Broad V2 within-subject nested search | EMG | 29/168 (17.3%) |
| Broad V2 pipeline selected on other people | EMG | 28/168 (16.7%) |
| Three-size / three-duration semantic classifier | EMG | Best fixed exploratory candidate: 39/168 (23.2%) |
| Pooled template-code learning, nested round selection | EMG | 37/168 (22.0%) |
| Robust median envelope multiscale ridge ensemble (saved V2) | EMG | 53/168 (31.5%) |
| Single best robust-envelope candidate (post hoc) | EMG | 55/168 (32.7%) |
| Single best fixed-sample-entropy candidate (post hoc) | EMG | 55/168 (32.7%) |
| Timing-preserving L1 waveform matcher (saved V2) | Belt | 106/168 (63.1%) |
| Training-only selection of small timing warp and EMG weight | Combined | 100/168 (59.5%) |

The broad initial search contained 508 feature/model candidates, a later artifact/envelope bank 217, fixed sample entropy 120, constrained matching 65, semantic models 36, and pooled learning 348. Each bank's options were written before running that bank. This is a large retrospective exploration for 168 trials, and test-score maxima must not be read as independent proof. Broad within-subject tuning often performed worse because each inner split has only one example per word for training.

## Uncertainty

Subject-cluster bootstrap intervals for the V2-minus-V1 gain were approximately: EMG -3.6 to +19.0 percentage points; belt -1.2 to +17.9; combined +8.9 to +35.7. These describe variation across the seven recorded people, do not correct for the model search, and should not be used as confirmatory significance claims. EMG improved in four subjects and worsened in three. A separate new recording set is needed to establish the magnitude of improvement.

## Literature used

1. [ReSurfEMG: A Python Package for Comprehensive Analysis of Respiratory Surface EMG (2025)](https://www.mdpi.com/1424-8220/25/20/6465). This original software/methodology study shows that filtering changes envelope duration, peak and electrical time product, and describes artifact removal and fixed sample entropy. It motivated testing robust envelopes and explicitly checking their timing effects.
2. [Surface EMG-based quantification of inspiratory effort: a quantitative comparison with Pes (2021)](https://link.springer.com/article/10.1186/s13054-021-03833-w). This original study used EMG-time products to estimate inspiratory effort, with substantial between-person variation in conversion. It supports investigating area while avoiding an interpretation as airflow volume.
3. [Advanced waveform analysis of diaphragm surface EMG (2024)](https://link.springer.com/article/10.1186/S13054-024-04978-0). This original study used ECG-reference gating, 200 ms RMS, baseline and signal-quality checks; many low-quality waveforms were excluded. Here no subject/trial was removed to improve the V2 score, and we did not claim ECG-reference cleaning because our dataset has no reference ECG.

## Version preservation and reproducibility

- `baseline_v1/`: frozen original source, audit, results and 21 V1 model artifacts.
- `models_v2/`: seven fitted V2 subject models plus fixed belt defaults and a selection manifest.
- `model_v2.py`: readable inference API. `predict` accepts only measured belt/EMG feature arrays; it does not accept the true word or template.
- `inspect_v2.ipynb`: Matplotlib widget notebook for the selected subject/word, raw signals, envelopes and model points.
- `prepare_signals.py`, `additional_signals.py`, `search_models.py`, `semantic_models.py`, `pooled_models.py`, `entropy_envelopes.py`, `search_entropy.py`, `elastic_models.py`, `evaluate_fusion.py`: complete research stages. Run the preparation and initial search before later stages as described in README.md.
- `v2_final_predictions.csv`: every held-out prediction from the saved V2 procedures.
- `comparison_summary.csv`, `paired_comparison.csv`: direct matched comparisons.
- `data_hashes.json`: input recordings fixed by SHA-256. All seven hashes matched V1.
- Saved inference was reloaded successfully. Raw-data extraction reproduced cached training/evaluation features to 1e-9 for the first and last word in every round of every subject (42 checks).

Source recordings, the production data-collection app and the existing subject notebook were not modified. The bundle omits raw-signal caches; they can be regenerated from the existing local recordings.
