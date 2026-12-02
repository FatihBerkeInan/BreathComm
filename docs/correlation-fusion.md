# Correlation-fusion word decoding

Belt + EMG fusion classified **350 of 408 words (85.8%)** across the 17 reporting recording IDs. It scored 2.0 percentage points above belt template matching (adjusted p = 0.50).

| Decoder | Reporting cohort, 17 IDs | Sensitivity, all 18 IDs |
| --- | ---: | ---: |
| Belt template correlation | 342/408 (83.8%) | 346/432 (80.1%) |
| Belt + EMG correlation fusion | **350/408 (85.8%)** | **355/432 (82.2%)** |
| EMG template correlation | 95/408 (23.3%) | 104/432 (24.1%) |

The reporting cohort follows the [S13 exclusion](methods.md#reporting-exclusion). [Exact accuracy and SD](../results/correlation_fusion_v1/accuracy.csv)

![Word accuracy by decoder, shown as mean and sample standard deviation across recording IDs](../results/correlation_fusion_v1/figures/word-accuracy-paired.svg)

Each dot is a recording ID. Gray lines connect the same ID across inputs, black diamonds and whiskers show mean ± sample SD, and the dashed line marks 12.5% chance.

## Exploratory statistical comparisons

The two-sided exact paired permutation test uses the absolute mean paired difference. For the grouped analysis, average each known repeat-recording pair before testing, giving each group equal weight. The test then flips the signs of group differences under the assumption of independent groups and sign symmetry. Holm adjustment covers the two fusion comparisons separately within each cohort and unit of analysis. These tests use the retrospective development dataset.

| Fusion compared with | Mean difference, recording IDs | Raw p, recording IDs | Holm p, recording IDs | Holm p, repeats grouped |
| --- | ---: | ---: | ---: | ---: |
| Belt template | +1.96 pp | 0.5000 | 0.5000 | 0.5000 |

The recording-level analysis uses 17 IDs and the grouped analysis uses 15 groups. With all 18 recording IDs included, the grouped Holm p-value against belt was 0.3125. [All paired tests and effect estimates](../results/correlation_fusion_v1/paired-tests.csv)

## How the decoder uses EMG

The fusion combines belt correlation with correlation to learned EMG-envelope templates. One complete round is held out per fold, and the two training rounds determine the EMG weight. Training selected zero EMG weight in **40 of 51** reporting folds. Compared with belt alone, fusion improved three recording IDs, reduced accuracy for one, and tied for 13. [Code and reproduction](../research/correlation_fusion_v1/) � [Weight counts](../results/correlation_fusion_v1/emg-weights.csv)

![Number of folds at each training-selected EMG weight](../results/correlation_fusion_v1/figures/emg-weights.svg)

## Word confusion

Each row contains 51 held-out trials for one true word. Columns show predicted words. [Confusion counts](../results/correlation_fusion_v1/confusion-counts.csv)

![Confusion matrices of belt template matching, belt plus EMG fusion, and EMG template matching](../results/correlation_fusion_v1/figures/confusion-matrices.svg)
