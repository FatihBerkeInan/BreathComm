# Spirometer word prediction and template agreement

## Answer

The measured-spirometer matched-V4 decoder outperformed the preserved top belt model in this development dataset: 117/144 versus 110/144. Task accuracy and closeness to a prescribed waveform are separate outcomes. These tests do not establish that the wearable model measures respiratory physiology better than a clinical reference.

## Word prediction

| Procedure | Correct / 144 | Accuracy |
| --- | ---: | ---: |
| Current top belt-only V4 | 110/144 | 76.4% |
| Current belt + EMG V4 | 108/144 | 75.0% |
| Measured spirometer, matched V4 | 117/144 | 81.2% |
| Measured spirometer, nested waveform selection | 109/144 | 75.7% |
| Measured spirometer, fixed template correlation | 123/144 | 85.4% |
| Measured spirometer, fixed template ADC error | 118/144 | 81.9% |
| Measured spirometer, fixed waveform matcher | 111/144 | 77.1% |
| Belt, fixed waveform matcher | 93/144 | 64.6% |
| Reconstructed spirometer, cross-fitted matcher (500 ms) | 104/144 | 72.2% |
| Belt, nested waveform selection | 96/144 | 66.7% |


| Subject | Top belt | Belt + EMG | Spiro matched V4 | Spiro template correlation | Reconstructed matcher |
| --- | ---: | ---: | ---: | ---: | ---: |
| P002 | 20/24 | 20/24 | 22/24 | 20/24 | 20/24 |
| P004 | 12/24 | 12/24 | 15/24 | 18/24 | 11/24 |
| P005 | 11/24 | 10/24 | 15/24 | 16/24 | 9/24 |
| P006__final_ | 22/24 | 22/24 | 21/24 | 23/24 | 23/24 |
| P007 | 23/24 | 23/24 | 22/24 | 22/24 | 18/24 |
| P008__fin_ | 22/24 | 21/24 | 22/24 | 24/24 | 23/24 |


Six subjects, 24 instructed word trials each, with three rounds of eight words. Every outer test holds out one full round from that person; model and hyperparameter selection uses only the other two rounds. The matched-V4 experiment substitutes measured spirometer for belt in the same processing and classifier architecture, with fresh training-round-only selection. The preserved belt-only and belt+EMG predictions are copied exactly from the earlier V4 comparison. EMG was not an input to the matched spirometer output; the reused system also computes unused components internally.

The generic six-candidate waveform family is evaluated identically for spirometer and belt: class-mean L1, nearest L1, ridge, RBF SVM at C=1/10, and small bounded-shift matching. Its selection is nested within each outer training set. Fixed L1 rows are a clean matched sensor control. Fixed template rules compare the observed sensor waveform to ALL eight configured candidates, either by Pearson correlation or by ADC MSE; they never select the actual test-word template using its label. Those fixed rules require the configured codebook and baseline calibration, with no labeled word examples. They are reported separately, not selected after the test as a new validated deployment policy.

Word features use only sensor samples inside the known presentation window. No true test word, trial order, position, phase label or clock enters a classifier. The intended word is used as the supervised label and to score correctness. This measures recognition of instructed breathing codes, not spontaneous communication or independently verified executed-word intent. Chance is 12.5%. All 144 retained-cohort trials are counted.

For matched spirometer V4 versus top belt, the paired changes are 22 corrected and 15 regressed trials. A six-subject cluster bootstrap estimates the accuracy difference as +4.9 percentage points, with a descriptive 95% interval [-1.4, +11.1]. Exact trial-level McNemar summaries are supplied as descriptive values; neighboring trials are not guaranteed independent and six people provide weak population-level precision. Multiple development comparisons were made, so these summaries do not establish a confirmatory superiority claim.

## Reconstruction-to-word control

The 500 ms reconstruction row uses a fixed L1 word classifier, matched to the fixed measured-spirometer and belt controls. For EACH outer fold, each training round is reconstructed by a regressor fitted only on the other outer-training round. The held-out test round is reconstructed using the two outer-training rounds and the preserved V2 model selection. Test spirometry never trains either stage. Reusing the previous all-round out-of-fold reconstructions to train the word classifier would have leaked outer-test spirometry through the reconstruction model; that shortcut was not used.

This row adds 500 ms acquisition latency and has only a fixed waveform word matcher, so it does not establish the maximum attainable accuracy of a reconstruction-based system. Its regressor settings were optimized for waveform MSE, not word accuracy. A valid claim about reconstruction being unnecessary is limited to whether it improves this implemented task pipeline. No universal conclusion that reconstruction is useless follows.

## Template agreement

| Reconstruction delay | Compared signal | Mean word-template correlation | Calibration-normalized RMSE |
| --- | --- | ---: | ---: |
| 0 ms | measured_spiro | 0.686 | 53.7% |
| 0 ms | reconstructed_spiro | 0.546 | 39.1% |
| 250 ms | measured_spiro | 0.686 | 53.7% |
| 250 ms | reconstructed_spiro | 0.615 | 38.3% |
| 500 ms | measured_spiro | 0.686 | 53.7% |
| 500 ms | reconstructed_spiro | 0.632 | 37.5% |


Each comparison uses the same word-window timestamps for the original and reconstructed sensor. The template is the saved calibrated sin-squared inspiration-pulse waveform at its original scheduled start. No lag fitting, warping, test-target amplitude scaling, or peak alignment is performed. Results include 144 word windows per row. Correlation is averaged across word windows; undefined correlations are counted in the CSV rather than silently treated as perfect. RMSE includes every window and is normalized by the participant's saved calibration amplitude, not by the observed test signal's amplitude. The percentage is a signal-error scale, not percentage accuracy.

At 500 ms delay, reconstruction has lower template ADC MSE on 72/144 windows and higher template correlation on 51/144 windows. The two metrics can disagree: amplitude shrinkage can lower squared error while losing breath shape or timing. Means for all six subjects and exact per-window results are retained, so the earlier best-subject plot is not being used as a population summary.

## What can be concluded

- Among these tested pipelines, the tables answer which sensor better recognizes the instructed codes on these recordings. Fresh independent sessions are needed to confirm the ordering.
- Template agreement measures compliance with the intended command. The prescribed template is not a measurement of the breathing actually executed. A device can correctly measure a deviation from the instruction.
- A smoother or amplitude-shrunk reconstruction may look closer to the instruction while discarding genuine respiratory variation. That is not proof of more accurate airflow measurement.
- Spirometry standards concern measured flow/volume and lung-function outcomes, calibration and maneuver quality. This experiment uses inspiration-only ADC recordings, not calibrated clinical airflow/volume validation. It therefore cannot establish superiority over a clinical gold standard. See the official ATS/ERS technical statement: https://pmc.ncbi.nlm.nih.gov/articles/PMC6794117/ .
- Direct word prediction may make intermediate waveform reconstruction unnecessary for a particular communication implementation if it performs better and reduces latency. Reconstruction may still serve waveform interpretation, sensor validation or other physiological endpoints.

## Limits and reproducibility

These are repeatedly explored, same-person, same-session development recordings, not an unseen-person or new-session test. P003 remains excluded under the existing user-directed cohort policy because of belt quality; all source files are retained. Since that exclusion was based on belt quality, do not extend the present sensor ranking to every collected participant without a separate sensitivity analysis. No other person or weak trial is omitted.

Exact predictions, confusion inputs, per-trial template errors, source hashes, nested selections and fitted spirometer fold models are included. Verification replayed 1152 word predictions from the saved models and checked that the top belt/belt+EMG reference predictions match earlier results. Sources and working defaults remain unchanged. Open inspect_comparison.ipynb or run run_evaluation.bat from the original project. Reproduction requires the original raw recordings and saved V2 reconstruction models, which are not duplicated in this archive. The copied source modules are retained alongside the new benchmark code.
