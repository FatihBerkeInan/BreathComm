# V3: individual breath categories and probabilistic word decoding

## Main result

The requested hierarchy was implemented and tested: predict depth/duration probabilities for individual measured breaths, then decode all eight possible word codes using those probabilities and inter-breath timing.

The best tested combination is **V2 belt waveform evidence + V3 belt breath-code evidence: 113/168 = 67.3%**. V2 belt alone was **106/168 = 63.1%**. This is seven additional correct words. Both use entire held-out rounds. The V3 decoder alone is weaker than V2, so it is saved as complementary evidence rather than a replacement.

| Subject | V2 belt | V2 + V3 breath code |
| --- | --- | --- |
| P002 | 19/24 (79.2%) | 20/24 (83.3%) |
| P003 | 5/24 (20.8%) | 3/24 (12.5%) |
| P004 | 14/24 (58.3%) | 12/24 (50.0%) |
| P005 | 8/24 (33.3%) | 11/24 (45.8%) |
| P006__final_ | 18/24 (75.0%) | 22/24 (91.7%) |
| P007 | 24/24 (100.0%) | 23/24 (95.8%) |
| P008__fin_ | 18/24 (75.0%) | 22/24 (91.7%) |

All seven recordings have been used in retrospective development, including earlier V2 work. These results are not confirmation on fresh recordings and are not cross-subject generalization. The 4.2-percentage-point aggregate gain needs independent replication.

## Does timing help the breath decoder?

| Breath-level inputs | Depth/duration only | Add timing likelihood |
| --- | --- | --- |
| EMG | 28/168 (16.7%) | 31/168 (18.5%) |
| Belt | 46/168 (27.4%) | 88/168 (52.4%) |
| Belt + EMG | 50/168 (29.8%) | 84/168 (50.0%) |

The depth/duration-only ablation uses the same fitted category models with the timing term switched off. Its classifier/settings were selected for the timed procedure, so this is a component ablation, not a separately optimized no-timing system. The hybrid always includes a belt waveform model, including when its additional breath-code input is EMG; no hybrid result is described as EMG-only.

Adding explicit EMG-minus-belt peak/onset/offset lags to the combined breath features changed V3 combined accuracy from **84/168 (50.0%) to 86/168 (51.2%)**. This is only two cases, not clear evidence of a reliable extra benefit. The best hybrid still uses belt-based breath evidence.

## Training one breath at a time

1. Each outer fold reserves one entire round. All three breaths of every held-out word stay out of training.
2. On the training rounds, candidate breaths are associated in chronological order with the three intended template breaths, allowing a small shared response delay. Each associated training breath receives its intended S/M/D depth and short/normal/long duration labels.
3. Features of ONE measured breath include amplitude, area, detected width, normalized height/area, activity center, peak position and eight within-breath shape samples. Combined inputs extract EMG activity within belt-detected breath intervals.
4. Separate supervised classifiers predict three depth probabilities and three duration probabilities. Regularized logistic regression and small extra-tree ensembles are chosen by inner training-round validation.
5. Expected-to-measured timing is calibrated only on training data using a ridge model, with robust residual scales. This accounts for threshold crossings and envelope timing being different from stimulus boundaries.

Templates define the **intended** depth and duration, not an independent measurement of what the person actually performed. The category accuracy estimates below assess agreement with those intended labels. They are not validated physiological depth or duration ground truth. Templates may also clip or compress durations; the exact numerical durations for each subject and word are exported.

## Prediction without knowing the actual word

- Detect up to six candidate respiratory bursts using only the chosen sensor signal. No actual word, template waveform or trial-specific template ID enters detection.
- Consider every chronological three-breath subset. Fewer than three detections produces an undetected/rejected word in standalone V3; the hybrid falls back to V2.
- For every possible word, sum log probabilities of its three depth labels and three duration labels. Add a robust timing likelihood for two end-to-next-onset gaps, onset-to-onset intervals and peak-to-peak intervals.
- Marginalize over candidate triples and normalize scores across the eight known word definitions. This explicitly uses uncertain breath classifications rather than forcing one category before decoding.
- The codebook contains all eight definitions for the subject; it is not the held-out trial's true template. The actual word is consulted only afterward for evaluation.
- The returned probabilities are model estimates. Their sums were verified, but probability calibration on unseen data has not been established.

## Example: individual-breath probabilities

P002, round 1, STOP, using belt-detected breaths:

| Breath | Small | Medium | Large | Short | Medium duration | Long |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 9.1% | 69.0% | 21.8% | 8.8% | 76.9% | 14.3% |
| 2 | 57.0% | 40.3% | 2.7% | 96.0% | 3.7% | 0.3% |
| 3 | 87.9% | 11.9% | 0.2% | 99.8% | 0.2% | 0.0% |

The CSV also records the selected onset/peak/offset, intended category, predicted category and the full distribution over words. This example is from the held-out evaluation, not replay of a model fitted on the same trial.

## Measured timing versus templates

The independent timing diagnostic chooses the three strongest detected events without consulting any word code, then compares their ordered gaps with the true template afterward. Across subjects, mean within-subject Spearman correlations were approximately **0.59 for belt gaps** and **0.04 for EMG gaps**; for peak-to-peak intervals approximately **0.74 and 0.15**, respectively. Mean absolute uncalibrated gap error was about **0.72 s for belt** and **1.10 s for EMG**. These summaries include only windows with three detections, not missing detections.

Thus belt timing is useful, while EMG timing is much less stable. Cross-sensor event matching by order also showed large variability in EMG-minus-belt latency; it does not support one universal fixed EMG delay. `independent_timing_statistics.csv` retains subjectwise sample counts and correlations, and `timing_by_word.csv` gives actual template/observed gap comparisons for every word with measurable triples.

Belt detection provided three-event sequences for 135/168 windows (405/504 intended breaths). EMG provided sequences for 165/168 windows, but many were noise/spikes rather than identifiable respiratory bursts. More detections do not mean more correct breaths. On detected belt sequences, nominal depth accuracy was about 43.7% and nominal duration accuracy 59.5%; this helps explain why a purely categorical decoder still trails V2's full waveform model.

## Files and preserved versions

- `word_predictions.csv`: standalone V3 predictions with/without timing, including normalized word probability vectors.
- `breath_probabilities.csv`: one row for each detected ordered breath, with all six depth/duration probabilities.
- `template_breath_codes.csv`: all intended depth/duration labels and exact numeric template durations/gaps.
- `timing_by_word.csv`, `independent_timing_comparison.csv`, `independent_timing_statistics.csv`: template versus sensor gap measurements.
- `timing_comparison.csv` and `timing_statistics.csv`: additional decoder-selected event diagnostics; these are conditional on decoding, unlike the independent diagnostic.
- `cross_sensor_lags.csv`: differences between EMG and belt detected event timing.
- `hybrid_predictions.csv` and `hybrid_training_selection.csv`: matched V2/V3 hybrid results and training-only evidence weights.
- `latency_ablation/`: full results with explicit EMG-to-belt timing features.
- `models/`: fitted breath classifiers, timing calibration and subject hybrid models. Full-data models are for future inference, not for calculating these held-out scores.
- `run_breath_decoder.py`, `evaluate_hybrid.py`, `run_latency_ablation.py`, `hybrid_model.py`: model and inference code.

V1 and V2 are preserved at their original locations. `MODEL_VERSIONS.md` records this V3 candidate. The data-collection app and original recordings were not changed.

## Running the code

Keep this folder at `breathcomm_app/experiments/breath_decoder_v3/` next to the existing V2 folder and dataset. Use the Anaconda Python environment. Run `run_breath_decoder.py`, `run_latency_ablation.py`, `evaluate_hybrid.py`, `hybrid_model.py`, `diagnostics.py`, then `make_report.py`. The V2 caches/features and model source are prerequisites. `hybrid_model.predict` accepts a measured trial and V2 feature arrays; saved-model tests produced identical predictions after removing the actual word, template and trial-position metadata.
