# Unified V4: one processing, training and inference system

## Result

The package successfully reproduces the previously saved pipelines. Combining extra evidence through training-selected recipes yields a modest EMG gain and a very small combined-mode gain. Packaging itself does not change accuracy. Belt remains the strongest mode on these recordings.

| Mode | Previously saved pipeline | Unified adaptive candidate | Change |
| --- | --- | --- | --- |
| Belt | 67.3% (113/168) | 67.3% (113/168) | +0 words |
| EMG | 31.5% (53/168) | 34.5% (58/168) | +5 words |
| Combined | 65.5% (110/168) | 66.1% (111/168) | +1 words |

| Subject | Adaptive belt | Adaptive EMG | Adaptive combined |
| --- | --- | --- | --- |
| P002 | 83.3% | 83.3% | 83.3% |
| P003 | 12.5% | 4.2% | 12.5% |
| P004 | 50.0% | 54.2% | 50.0% |
| P005 | 45.8% | 16.7% | 41.7% |
| P006__final_ | 91.7% | 20.8% | 91.7% |
| P007 | 95.8% | 25.0% | 95.8% |
| P008__fin_ | 91.7% | 37.5% | 87.5% |

All scores use the same seven subjects and 168 word presentations, including saturation-affected recordings. For each person, one entire round is held out, the other two rounds supply training, and component choices/weights use only inner training-round evaluations. This is **within-person, retrospective development**, not unseen-person generalization or independent confirmation. These same seven recordings were used in earlier method development, so the measured gains can be optimistic.

## What was combined

- One shared raw CSV reader and signal-processing path; no runtime imports from V1/V2/V3 experiment directories.
- Original causal belt low-pass/high-pass and smoothed derivative, normalized shape representation and timing-preserving absolute-distance matching.
- Robust EMG envelopes at three smoothing scales with training-standardized ridge classifiers.
- A constrained, derivative-aware EMG waveform matcher added as an optional second EMG view. Training validation chooses its contribution, including zero.
- Supervised individual-breath depth/duration probabilities plus calibrated gap/onset/peak interval likelihoods, evaluated against all eight known word definitions.
- Joint belt/EMG breath features as an optional additional code decoder.
- A compact list of twelve candidate combined recipes. Selection can use a belt hybrid, joint breath evidence, EMG evidence or restrained mixtures. It does not blindly concatenate all features.
- Upper-plateau and lower-floor quality flags. These are reported, do not modify samples, and do not silently exclude any trial.

`stable` reproduces the previously saved best pipelines: belt V3 hybrid, EMG V2 robust ensemble, and combined V3 joint-breath hybrid. All 168 predictions in each of those modes were checked against their original files and matched exactly. `adaptive` is the new candidate and the package default. Both strategies remain available for comparison.

In combined mode, training validation chose a recipe that effectively ignores EMG in 10 of 21 subject/round folds. Therefore, having both sensors available does not imply both must influence every decision. The combined result does not demonstrate that EMG adds useful information beyond the belt: 66.1% is still below belt-only 67.3%.

## Does this make sense?

Yes as a software/research system: preprocessing, quality checks, word vocabulary, fitting, subject models and evaluation now live in one directory with a consistent API. This makes reruns, future recordings and debugging much easier. The measured improvement from further component combination is limited: five extra EMG words and one extra combined word. We should not claim that merely collecting every technique into one model produces a large accuracy gain.

The adaptive EMG gain occurs in P004, P005 and P007; the other four subjects are unchanged relative to the stable EMG ensemble. Combined-mode changes are mixed across people. Fresh recordings are required before treating the new default as a confirmed improvement.

## Running it

The package uses the installed Anaconda Python environment. Keep the directory beside `word_rounds_data_new`, or pass the data location explicitly:

```text
python evaluate.py --data C:/Users/fatih/Desktop/breathcomm_app/word_rounds_data_new/word_rounds_data
```

`run_evaluation.bat` runs that evaluation with the default sibling dataset location and leaves the window open on completion/error. `evaluate.py` regenerates all six comparison outputs and saves seven fitted subject models. The optional `--no-save-models` flag skips final full-data fitting.

For saved-model inference:

```text
python predict_recording.py --model models/P002.joblib --recording PATH_TO_SESSION --mode belt --strategy adaptive --output predictions.csv
```

The mode choices are `belt`, `emg` and `combined`. The strategy choices are `stable` and `adaptive`. Models are subject-specific and tied to that person's known word/template mapping. The input is a complete, pre-segmented recording with known word windows; this package does not perform continuous-stream word-boundary detection. The prediction function receives measured signal features only; actual test word/template labels are not prediction inputs.

The saved models are fitted on all 24 available word presentations for future inference. Replaying them on those same training presentations is not an independent accuracy test; the results in this report come from separate outer-fold fits. Word score softmax values are estimated model outputs, not independently calibrated probabilities.

## Files

- `processing.py`: raw extraction, filters, envelopes, model vectors and quality flags.
- `breath.py`: individual-breath classification and timing/code decoding.
- `system.py`: common fitted components, training-only selection and three-mode prediction API.
- `evaluate.py`: subject-wise held-out-round evaluation and final model fitting.
- `predict_recording.py`: saved-model command-line inference.
- `inspect_system.ipynb`: clean Matplotlib-widget inspection and result tables.
- `models/`: seven fitted subject systems, each supporting all modes and both strategies.
- `results/`: all held-out predictions, overall/per-person metrics, training choices, data hashes and quality flags.
- `verification.json`: reproducibility and input-isolation checks.
- `runtime_versions.json`: exact installed software versions used for this package.

Raw recordings, previous V1/V2/V3 code and the acquisition app were not changed. The archive contains model feature representations but does not contain the raw recordings.
