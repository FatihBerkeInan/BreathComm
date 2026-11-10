# Subject-specific V6 research comparison

## Decision

Keep the original V4 belt model as the recommended system. None of the tested fixed alternatives, waveform hybrids, training-selected challenger strategies or capture extensions exceeded its held-out 110/144 (76.4%). Original belt+EMG remains 108/144 (75.0%). This experiment does not establish that the research directions can never help, only that these implemented versions did not improve this small dataset. No production/acquisition code or V4 saved model was replaced.

| Procedure | Correct / 144 | Accuracy |
| --- | ---: | ---: |
| V4 belt, preserved | 110/144 | 76.4% |
| V4 combined, preserved | 108/144 | 75.0% |
| Conservative challenger selection | 109/144 | 75.7% |
| Aggressive challenger selection | 108/144 | 75.0% |
| Duration/ordinal family + waveform | 105/144 | 72.9% |
| Semi-Markov family + waveform | 104/144 | 72.2% |
| Alignment family + waveform | 100/144 | 69.4% |
| Convolution family + waveform | 100/144 | 69.4% |
| Trial-level EMG gate | 106/144 | 73.6% |

| Subject | V4 belt | Conservative V6 | Aggressive V6 |
| --- | ---: | ---: | ---: |
| P002 | 20/24 | 20/24 | 20/24 |
| P004 | 12/24 | 12/24 | 11/24 |
| P005 | 11/24 | 10/24 | 10/24 |
| P006__final_ | 22/24 | 22/24 | 22/24 |
| P007 | 23/24 | 23/24 | 23/24 |
| P008__fin_ | 22/24 | 22/24 | 22/24 |

## Scope and evaluation

Six retained subjects, 24 trials each. P003 is retained but excluded under analysis_cohort.json because its belt stayed near its lower floor. Each outer fold trains on two rounds (16 words) from one subject and tests on their third (8 words). Training-round validation chooses challengers and mixture weights. Challenger selection never uses outer test labels. Ties favor the original baseline; the conservative rule requires at least two additional correct inner-validation predictions before switching.

The frozen V4 baseline uses its existing optimized breath settings and mixture weights, selected from the outer training rounds. These same settings supply its inner scores, so those inner baseline scores are an optimized training-validation reference, not an independent performance estimate. Outer test predictions remain held out. All these recordings have already been explored repeatedly; new sessions are needed to confirm a developmental gain. Exact V4 parity checked on 288 belt/combined predictions. No subject or bad trial was silently discarded.

## Methods implemented

- Adaptive local-baseline, hysteresis breath boundaries versus original peak-width candidates.
- Duration-aware ordered candidate-triplet decoding with continuous target durations, measured gaps, peak intervals and small/medium/large probabilities.
- Two-threshold ordinal models versus ordinary multinomial logistic models. Actual per-template compressed duration is used in timing regression.
- A seven-state explicit-duration semi-Markov model: rest/breath/rest/breath/rest/breath/rest; empirical subject emission amplitude and duration ratios. This deliberately simple HSMM may underfit waveform details.
- Narrow-band DTW (one/two frames at 64 samples) and bounded onset shifts. This is whole-word constrained alignment, not a completed breath-by-breath alignment implementation.
- Independent compact ROCKET-style random-convolution features; independent MiniRocket-inspired fixed 84-kernel transforms with training-derived quantile biases. These are reduced local implementations, NOT the official MiniRocket/MultiRocket library or a reproduction of its benchmark results. MultiRocket itself was not installed/tested.
- Small one-frame shifts/noise augmentation on training waveforms, preserving event order.
- Relative breath height/area/duration and candidate sequence matching.
- Trial-level EMG margin/quality gate, plus belt-only fallback.
- Every challenger alone and mixed at 25%/50% with V4 belt evidence. Eighteen standalone challenger configurations. Full exact results in accuracy.csv; training choices in each subject's selection JSON. Family rows above are chosen using training validation and may include a waveform hybrid.

## Capture-window experiment

Visual inspection found some breaths still rising at the end of P004 word windows. Capture was therefore extended into the immediately following recorded rest only, never the next word preview; candidate maximum extra latency is two seconds. Raw files and original timestamps were not edited. Extending requires extra recorded time and answers a different latency question.

| Capture policy | Correct / 144 | Accuracy |
| --- | ---: | ---: |
| Original window | 110/144 | 76.4% |
| Add 1 second of rest | 103/144 | 71.5% |
| Add 2 seconds of rest | 97/144 | 67.4% |
| Extend when original endpoint is active | 96/144 | 66.7% |
| Training-selected capture | 109/144 | 75.7% |
| Conservative capture selection | 107/144 | 74.3% |

Extra capture sometimes fixes an individual prediction, but harms aggregate accuracy. More recorded rest can change phase normalization or admit unrelated movement. It is not a successful overall fix here.

## Why improvement was difficult

P004 and P005 account for 25 of 34 V4 belt errors. In P005, some word repetitions are nearly flat around 270 counts, while other repetitions of that same word show thousand-count excursions. For example, MORE round 1 and NO round 2 have little respiratory belt structure in the plotted examples. Relative normalization can amplify small fluctuations into apparent peaks; the adaptive detector does not repair absent signal. P004 examples contain missing/merged peaks and markedly different responses between repetitions. These observations suggest acquisition/behavior variability contributes; they do not establish a particular hardware cause.

Only two training examples per word are available in an outer fold, and one in each inner training fold. Complex models and selection among many candidates can be unstable. Large convolution feature sets, duration models trained on uncertain boundaries, and shape alignment that changes informative timing can therefore lose to the simple original hybrid. These are explanations consistent with the observations, not separately proven causal ablations.

Boundary plots are a VISUAL audit, not manually verified onset/offset ground truth. No formal breath-boundary accuracy is claimed, and the published BreathFinder algorithm was not installed/reproduced. Training breath labels are inferred from intended templates and are not verified executed breaths.

## Next useful work

Manually annotate a small set of ambiguous training breaths and compare boundaries to the recorded spirometer as a training/diagnostic reference. Keep held-out spirometer data out of model inference. Add a prospective capture quality check and re-record weak examples rather than label normalized noise. Collect additional independent rounds/sessions, particularly for P004/P005, with consistent belt setup and clearer breathing-code execution. Do not further exclude P005 without a separate documented decision.

An exploratory fixed low-response threshold (3 Hz belt 95th-minus-5th percentile below 100 ADC counts) is recorded in quality_coverage_diagnostic.json. This is a diagnostic, not a fitted or deployed rejection policy. Any accepted-only accuracy must be reported with coverage; all-trial model accuracy remains 110/144.

## Files and reproducibility

inspect_v6.ipynb: interactive results, confusion matrix and boundary examples. evaluate.py --subject SUBJECT: reproduce model comparison. evaluate_capture.py --subject SUBJECT: capture test. verify.py checks the dynamic programs and reloads all 18 held-round bundles. report.py rebuilds this report and archive. Subject model bundles reproduce held-out decisions; they are not new deployment defaults. Source/data hashes and exact choices are saved. Initial 13-candidate search preserved under results/iteration1; final search expands to 18. Both searches used these same development recordings.

Research foundations: [BreathFinder](https://doi.org/10.2147/NSS.S468431), [Soft-DTW](https://proceedings.mlr.press/v70/cuturi17a.html), [MultiRocket](https://doi.org/10.1007/s10618-022-00844-1), [ordinal regression](https://jmlr.org/papers/v18/15-495.html). Proposed applications and negative results here are specific to our implementation/data.
