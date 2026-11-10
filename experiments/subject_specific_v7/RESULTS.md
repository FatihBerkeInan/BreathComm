# Subject-specific V7: regularized belt classifiers

Keep V4 belt as the working default. The conservative training-selected V7 policy did not improve it.

| Procedure | Correct / 144 | Accuracy |
| --- | ---: | ---: |
| baseline | 110/144 | 76.4% |
| conservative | 110/144 | 76.4% |
| selected | 102/144 | 70.8% |
| hybrid_robust_diag_0.25 | 107/144 | 74.3% |


The best fixed row was identified after examining aggregate outer-fold results. Its score is exploratory and subject to selection bias. It is not an independently validated winner or a deployable selection policy.

| Subject | V4 belt | Conservative | Selected | Best fixed (exploratory) |
| --- | ---: | ---: | ---: | ---: |
| P002 | 20/24 | 20/24 | 20/24 | 20/24 |
| P004 | 12/24 | 12/24 | 9/24 | 11/24 |
| P005 | 11/24 | 11/24 | 7/24 | 9/24 |
| P006__final_ | 22/24 | 22/24 | 21/24 | 22/24 |
| P007 | 23/24 | 23/24 | 23/24 | 23/24 |
| P008__fin_ | 22/24 | 22/24 | 22/24 | 22/24 |


## Comparison

Six subjects, 24 words each. Each outer fold trains on two rounds and tests the remaining round. All 144 trials are counted, including weak belt responses. P003 remains excluded under the existing cohort policy; its raw files are retained. No spirometer, EMG, actual test word, trial position, or round identity enters the new classifiers. The preserved V4 belt component uses its existing belt-only model. Within-window time is normalized to phase, as in V4.

There are three representations (original causal waveform; quantile-normalized curve and derivative; cumulative excursion and curve), each with six classifiers: ridge, RBF SVM, diagonal residual metric, shrinkage covariance residual metric, nearest example, and soft training-quality-weighted matching. Each is also mixed with V4 at 25%, 50%, and 75%, giving 18 standalone challengers and 54 hybrids. The grid was written before execution. No second grid was tuned after reading these results.

Training-quality weights use only the training belt span, clipped to a narrow range. No test is rejected, and no example is excluded. Covariance metrics learn repeated-word nuisance variation only from training repetitions, with 80% identity shrinkage; one-example inner training uses identity. This difference in training size can limit how well the inner comparison ranks those metrics.

Training-selected policy chooses the highest inner-validation correct count, ties favoring V4. Conservative policy switches only with at least two more inner-validation correct predictions. As in V6, V4 breath settings were optimized on the two outer training rounds before supplying its inner scores. Thus those inner baseline scores are an optimized reference, not an independent estimate. Outer test labels never select a fold's policy. The fixed aggregate winner is explicitly reported separately.

## Limits and decision

These same six recordings have been explored repeatedly. Even a higher outer-fold development score needs new recordings to demonstrate generalization. Only two training repetitions per word are available per outer fold. Normalization and covariance learning cannot recover absent belt responses.

Paired corrected/regressed counts and unadjusted exact binomial comparisons are in results/paired_changes.json. These are descriptive, do not account for correlated within-subject trials or repeated research, and do not establish a confirmed gain. Acquisition, V4 defaults, old models, and raw files remain unchanged.

## Reproduce and inspect

Run evaluate.py from the original BreathComm project to rebuild the comparison. It reuses the preserved V6 baseline fold bundles and original local recordings. models/ contains the fitted V7 fold bundles with their baseline components; predict.score_bundle accepts signal dictionaries without labels. A held-round bundle is a research model, not a model trained on every available round. Open inspect_v7.ipynb for the full ranking and subject comparison. All 324 challenger model reloads were checked numerically, and all 144 baseline predictions match the V4 reference.
