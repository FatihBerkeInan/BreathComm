# Results

These results use the reporting choices described in [Methods](methods.md).

## Word classification

| Input | Correct / total | Accuracy | SD across recording IDs |
| :--- | ---: | ---: | ---: |
| Belt | 342 / 408 | 83.8% | 17.9 percentage points |
| Belt + EMG | 317 / 408 | 77.7% | 24.1 percentage points |
| EMG | 98 / 408 | 24.0% | 20.0 percentage points |

![Final best-system word comparison](figures/word-accuracy.svg)

The three systems use different decoder families. Eight-class uniform chance is 12.5%.

### Which words were confused?

![Aggregate confusion matrices for belt, combined, and EMG](figures/confusion-matrices.svg)

The belt matrix contains 408 decisions and 342 correct classifications. Its exact aggregate counts are in [belt-confusion-counts.csv](../results/belt-confusion-counts.csv). No participant-level prediction files are distributed.

### Supplementary hybrid comparison

![Supplementary matched-hybrid comparison](figures/matched-decoder.svg)

Belt 319/408 (78.2%); combined 317/408 (77.7%). This comparison should not be confused with the belt template-correlation headline result.

## Reconstruction at 500 ms added acquisition delay

| Input | Mean Pearson r | Mean R² |
| :--- | ---: | ---: |
| Belt | 0.530 | 0.263 |
| Belt + EMG | 0.521 | 0.202 |
| EMG | 0.121 | -0.023 |

![Reconstruction correlation and R squared](figures/reconstruction.svg)

The target is inspiration-only spirometer ADC. Metrics summarize all held-out-round phases after warm-up; they are not percentages of airflow or volume recovered. Exact means and sample SD are in [reconstruction-summary.csv](../results/reconstruction-summary.csv).

## Sensitivity to the reporting exclusion

| Input | All 18 IDs | Reporting cohort: 17 IDs |
| :--- | ---: | ---: |
| Belt word accuracy | 80.1% (346/432) | 83.8% (342/408) |
| Belt + EMG word accuracy | 75.2% (325/432) | 77.7% (317/408) |
| EMG word accuracy | 25.2% (109/432) | 24.0% (98/408) |

The exclusion was made after results were reviewed. See the [complete aggregate sensitivity table](../results/cohort-sensitivity.csv) and [methods](methods.md).

