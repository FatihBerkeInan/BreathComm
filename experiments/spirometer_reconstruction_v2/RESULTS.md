# Spirometer reconstruction V2

This experiment reconstructs the recorded inspiration-only spirometer ADC waveform from the respiratory belt. It does not estimate calibrated flow in L/s, expiration, or lung volume. All immediate methods are causal. All tests hold out an entire round from the same person.

## Immediate reconstruction

The conservative training-selected candidate reduced reconstruction RMSE in 5 of the six current cohort subjects. Historical P001 is reported separately. No working model or acquisition code was replaced.

| Subject | Correlation: original → new | R²: original → new | RMSE reduction |
| --- | ---: | ---: | ---: |
| P001_historical | 0.692 → 0.720 | 0.479 → 0.517 | +3.8% |
| P002 | 0.573 → 0.667 | 0.327 → 0.444 | +9.1% |
| P004 | 0.159 → 0.159 | 0.025 → 0.025 | +0.0% |
| P005 | 0.244 → 0.264 | 0.039 → 0.064 | +1.3% |
| P006__final_ | 0.643 → 0.667 | 0.412 → 0.442 | +2.6% |
| P007 | 0.447 → 0.498 | 0.196 → 0.247 | +3.2% |
| P008__fin_ | 0.662 → 0.690 | 0.438 → 0.475 | +3.3% |


Positive RMSE reduction means improvement; negative means worse. The table uses the conservative policy, chosen within each outer training set. Full results for every tested candidate and the unrestricted selector are retained in results/all_metrics.csv.

| Procedure | Mean subject r | Mean subject R² | Mean normalized RMSE |
| --- | ---: | ---: | ---: |
| baseline | 0.455 | 0.239 | 42.1% |
| selected | 0.509 | 0.294 | 40.8% |
| conservative | 0.491 | 0.283 | 41.1% |


The six-person summary is an equal-weight average of subject metrics, excluding historical P001 and P003. Normalized RMSE uses each fold's training-target 95th-minus-5th percentile span; large values remain visible. ADC gains differ across recordings, so raw RMSE is not pooled into one cross-person number. Per-subject ADC RMSE is in the CSV files.

## What changed

The original family is reproduced with ridge alpha 1/100/10000 and the original gradient-boosted tree recipe. New candidates add multiscale belt velocity, positive/negative velocity, acceleration, moving-baseline differences and variability; standard nonlinear boosting; an inspiration-activity gate plus amplitude model; a square-root target model; extra trees; and faster first-order 10/20 Hz belt filters with a short derivative average. Fast models append these to the original history and current dynamics. There are ten predeclared immediate candidates in total, including four reference candidates. New transformations are fitted using training rounds only.

Each outer fold trains on two rounds and tests the third. Within those two training rounds, leave-one-round-out validation minimizes mean squared error to select a model. The conservative policy requires at least a 5% inner-validation MSE reduction over the training-selected original family before switching. This threshold was set before execution. No target waveform, intended word, trial position, presentation phase, or clock is a feature. Phase masks are used only to report word-period metrics. The full continuous held-out round includes rest, preview and word samples; the initial four seconds are excluded consistently for filter/history warmup.

All signal filtering is forward-only. Samples are binned to approximately 20 Hz, and each output is timestamped at its bin's final input sample. Old filters/history and new feature recipes are saved in pipeline.py and evaluate.py. The original P001 archived baseline is checked numerically in its input JSON; the archived predictions are also retained as a separate procedure. No test-target shift, amplitude rescaling, target-informed alignment or post-hoc best-lag scoring is applied.

## Explicit latency experiment

| Added latency | Procedure | Mean subject r | Mean subject R² |
| --- | --- | ---: | ---: |
| 250 ms | delayed_selected | 0.620 | 0.421 |
| 250 ms | immediate_baseline | 0.455 | 0.240 |
| 250 ms | immediate_conservative | 0.491 | 0.283 |
| 250 ms | immediate_selected | 0.509 | 0.294 |
| 500 ms | delayed_selected | 0.637 | 0.447 |
| 500 ms | immediate_baseline | 0.455 | 0.240 |
| 500 ms | immediate_conservative | 0.491 | 0.283 |
| 500 ms | immediate_selected | 0.509 | 0.294 |


At 250/500 ms latency the model uses belt input at acquisition time t+delay to estimate the earlier spirometer value y(t). This is a delayed estimate, not immediate prediction. Four fixed models are compared with nested training-round selection at each latency. Immediate comparison curves are cropped to the exact same target timestamps as the delayed curves. The latency values were fixed in advance, and target data from the held-out round never choose the algorithm or delay. Small differences between the immediate rows at the two delays reflect slightly different end crops.

## How to interpret the results

These are within-person, same-session development comparisons. They do not establish unseen-person performance or new-session accuracy. Thousands of neighboring samples are correlated and are not independent trials. There are only three rounds per recording. The six recordings have already been inspected in word-classification research; fresh sessions are needed to confirm reconstruction gains. P003 remains excluded under analysis_cohort.json and all raw recordings are retained. Poorly responsive belt recordings remain included in the current six-person totals.

The 5% switching margin protects against small inner-validation gains, but it cannot guarantee that a switch helps the held-out round. Correlation measures shape agreement; R² and RMSE also penalize amplitude and baseline errors. A model with negative R² is worse than a test-mean reference. All metrics are reported without calling them percentage accuracy.

Verification reloaded 42 immediate models and 42 delayed models and replayed 191,421 predicted samples. Scrambling the spirometer target left all input features unchanged; changing future belt samples left earlier features unchanged. Input raw/session hashes remained unchanged, and the historical P001 reference predictions matched the archive to numerical precision.

## Inspect and reproduce

Open reconstruction_comparison.html for full-duration interactive overlays, a subject/round selector, zoom and a range slider. Click the 250/500 ms legend entries to show the delayed estimates, plotted against their original target time. Open inspect_reconstruction.ipynb for readable analysis cells. Each plotted reconstruction is held out. models/ contains the evaluated fold models and their training-round selections; these are research artifacts, not silently installed defaults. Run evaluate.py --subject SUBJECT, then evaluate_delay.py --subject SUBJECT from the original project to reproduce from local raw data. Run verify.py and report.py to validate and rebuild these deliverables. The package does not duplicate participants' raw sample CSVs.
