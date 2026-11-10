# Template correlation on belt and reconstructed spirometry

The direct belt rule with training-selected representation and template timing offset scored 111/144 (77.1%), versus preserved V4 belt 110/144 (76.4%). This is one additional correct trial, not an established generalizable improvement. Reconstruction-to-template correlation did not exceed the 76.4% reference in this experiment. Keep the working V4 default intact pending fresh-session confirmation.

| Procedure | Correct / 144 | Accuracy |
| --- | ---: | ---: |
| Preserved top V4 belt model | 110/144 | 76.4% |
| Direct belt level, exact unshifted template rule | 46/144 | 31.9% |
| Belt derivative, unshifted template rule | 107/144 | 74.3% |
| Positive belt derivative, unshifted template rule | 99/144 | 68.8% |
| Direct belt, training-selected representation/offset | 111/144 | 77.1% |
| Previous belt reconstruction + correlation, immediate | 101/144 | 70.1% |
| Previous belt reconstruction + correlation, 250 ms | 108/144 | 75.0% |
| Previous belt reconstruction + correlation, 500 ms | 105/144 | 72.9% |
| Belt reconstruction + correlation, word-selected settings | 105/144 | 72.9% |
| Belt + EMG reconstruction + correlation, immediate | 105/144 | 72.9% |
| Belt + EMG reconstruction + correlation, 250 ms | 108/144 | 75.0% |
| Belt + EMG reconstruction + correlation, 500 ms | 107/144 | 74.3% |
| Belt + EMG reconstruction + correlation, word-selected settings | 109/144 | 75.7% |
| Measured spirometer + correlation reference | 123/144 | 85.4% |


| Subject | V4 belt | Direct selected correlation | Previous reconstruction, 250 ms | Belt + EMG reconstruction, word-selected |
| --- | ---: | ---: | ---: | ---: |
| P002 | 20/24 | 16/24 | 16/24 | 20/24 |
| P004 | 12/24 | 8/24 | 10/24 | 12/24 |
| P005 | 11/24 | 16/24 | 15/24 | 12/24 |
| P006__final_ | 22/24 | 23/24 | 21/24 | 20/24 |
| P007 | 23/24 | 24/24 | 22/24 | 21/24 |
| P008__fin_ | 22/24 | 24/24 | 24/24 | 24/24 |


## Direct template-correlation matching

The exact spirometer rule was first applied to the 3 Hz filtered belt level: correlate the observed word waveform with every one of the eight saved calibrated sin-squared inspiration templates and choose the largest Pearson correlation. This exact unshifted level rule does not fit a word classifier. The derivative and positive-derivative variants emphasize belt change rather than level. Derivatives use a fixed 80 ms smoothing scale on the full known word window.

Before execution, the comparison declared three representations (level, derivative, positive derivative) and five fixed template offsets (0, -0.5, +0.25, +0.5, +1 seconds). For each outer held-out round, the selected direct policy chooses the representation/offset with the highest correct count on the OTHER two rounds (16 trials); ties follow the declared order. Because these rules have no other fitted parameters, those training trials serve as the validation set for that choice. The test labels never choose the representation or offset. All fixed variants, including poor ones, remain in accuracy.csv.

An offset changes the template within the already-recorded word window; it is not extra acquisition latency and does not shift the recorded waveform. It is fixed from training when predicting the held-out round. There is no test-word-specific best-lag search, time warping, amplitude fitting, or selection of the true template from a test label. Every test evaluates all eight candidate words. Known presentation windows and configured personalized templates are required, as in the previous benchmark.

## Reconstruction routes

First, the fixed correlation decoder was applied to the existing held-round belt-to-spirometer reconstructions at 0/250/500 ms. No new supervised word classifier is fitted to those outputs, so the old held-round reconstructions can be reused without the extra cross-fitting needed for a learned second-stage word classifier.

Second, new belt-only and belt+EMG reconstructions compare four algorithms (ridge alpha 100, original boosted trees, rich-dynamics boosted trees, fast-filter boosted trees) and three delays (0/250/500 ms). Each outer fold trains on two rounds and tests the third. Each inner regression trains on one outer-training round and predicts the other. Reconstruction inputs are sensor-derived features; spirometer targets and intended words from the outer test round are excluded from all fitting and selection.

The fixed-latency rows select the regression algorithm by inner waveform MSE. A separate word-selected policy chooses algorithm AND latency by inner word-classification accuracy. Only then is that regressor fitted on both outer-training rounds and applied to the held-out round. Delayed reconstruction at acquisition time t+delay estimates spirometer y(t), and correlation uses the original target time. These models require paired training spirometry; fixed template correlation at test time does not require measured test spirometry.

## How much better is 77.1%?

The direct selected policy corrected 20 V4 errors and introduced 19 new errors, for a net gain of one word. The descriptive six-subject cluster-bootstrap 95% interval for the accuracy difference is [-9.7, +11.1] percentage points. The exact trial-level paired binomial/McNemar value is 1.000; correlated within-person trials and repeated development comparisons limit its interpretation. These results do not establish that the new rule is reliably superior.

The recordings have already been used in many development experiments. No test winner was silently substituted as a deployed model. The 15 fixed direct variants and the reconstruction grid were written before this experiment ran. Independent sessions are needed to distinguish a real gain from development-set variability. The direct and reconstructed methods predict after a full known word presentation, not from arbitrary continuous speech or early breathing intention. All six retained subjects and all 144 trials are counted; P003 remains excluded under the existing policy and its raw samples are retained.

## Files and verification

inspect_template_correlation.ipynb provides readable result tables, per-subject scores, exact training choices and paired changes. results/ includes every prediction and all eight correlation scores, selected reconstructed curves, and source/input hashes. models/ includes every evaluated reconstruction policy needed for replay. verify.py replayed 4320 word decisions and checked 162 training-only selections across 36 saved model bundles. Raw recordings and earlier results remained unchanged. Reproduction requires the original raw recordings and preserved V2/word-benchmark result files, which are not duplicated here. Run run_evaluation.bat from the original project.
