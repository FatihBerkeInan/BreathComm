# Correlation-fusion word decoding

The new belt + EMG decoder classified **350 of 408 words (85.8%)** across the 17 reporting recording IDs. It scored 8.1 percentage points above the previous adaptive hybrid and 2.0 points above belt template matching. Both comparisons fell short of the adjusted significance threshold.

| Decoder | Reporting cohort, 17 IDs | Sensitivity, all 18 IDs |
| --- | ---: | ---: |
| Belt template correlation | 342/408 (83.8%) | 346/432 (80.1%) |
| Belt + EMG correlation fusion | **350/408 (85.8%)** | **355/432 (82.2%)** |
| EMG template correlation | 95/408 (23.3%) | 104/432 (24.1%) |
| Previous belt + EMG adaptive hybrid | 317/408 (77.7%) | 325/432 (75.2%) |

The reporting cohort follows the original [S13 exclusion](methods.md#reporting-exclusion). The previous EMG ensemble scored 24.0% on that cohort and is documented with the original evaluation. [Previous results](results.md) � [Exact accuracy and SD](../results/correlation_fusion_v1/accuracy.csv)

![Word accuracy by decoder, shown as mean and sample standard deviation across recording IDs](../results/correlation_fusion_v1/figures/accuracy.svg)

Bars show mean accuracy, whiskers show sample SD across recording IDs, and the dashed line marks 12.5% uniform chance.

## Exploratory statistical comparisons

The two-sided exact paired permutation test uses the absolute mean paired difference. For the grouped analysis, average each known repeat-recording pair before testing, giving each group equal weight. The test then flips the signs of group differences under the assumption of independent groups and sign symmetry. Holm adjustment covers the two fusion comparisons separately within each cohort and unit of analysis. These retrospective tests use the same development dataset as the original evaluation.

| Fusion compared with | Mean difference, recording IDs | Raw p, recording IDs | Holm p, recording IDs | Holm p, repeats grouped |
| --- | ---: | ---: | ---: | ---: |
| Belt template | +1.96 pp | 0.5000 | 0.5000 | 0.5000 |
| Previous adaptive hybrid | +8.09 pp | 0.0371 | 0.0742 | 0.0586 |

The recording-level analysis uses 17 IDs and the grouped analysis uses 15 groups. With all 18 recording IDs included, grouped Holm p-values were 0.3125 against belt and 0.1333 against the previous hybrid. [All paired tests and effect estimates](../results/correlation_fusion_v1/paired-tests.csv)

## How the decoder uses EMG

The fusion combines belt correlation with correlation to learned EMG-envelope templates. One complete round is held out per fold, and the two training rounds determine the EMG weight. Training selected zero EMG weight in **40 of 51** reporting folds. Compared with belt alone, fusion improved three recording IDs, reduced accuracy for one, and tied for 13. [Code and reproduction](../research/correlation_fusion_v1/) � [Weight counts](../results/correlation_fusion_v1/emg-weights.csv)

![Number of folds at each training-selected EMG weight](../results/correlation_fusion_v1/figures/emg-weights.svg)

## Word confusion

Each row contains 51 held-out trials for one true word. Columns show predicted words. [Confusion counts](../results/correlation_fusion_v1/confusion-counts.csv)

![Confusion matrices of belt template matching, belt plus EMG fusion, and EMG template matching](../results/correlation_fusion_v1/figures/confusion-matrices.svg)
