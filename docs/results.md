# Results

This page preserves the original evaluation, including the original hybrid decoder, reconstruction, figures, and statistical comparisons. See the [follow-up correlation-fusion experiment](correlation-fusion.md) for the new decoder. The [original repository snapshot](https://github.com/FatihBerkeInan/BreathComm/tree/c2919a3070f1d14d220114a76cded35d6672f939) contains the prior code and results together.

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


## Additional exploratory statistical results

These analyses were added after model development, result review, and the S13 reporting exclusion. All p-values below are Holm-adjusted within the stated family. The saved calculations use one summary per recording ID. Their inferential interpretation assumes independent units; repeated recordings from the same person would require participant-level grouping and reanalysis. They are not confirmatory or causal sensor-effect tests.

### Nine primary paired comparisons

Two-sided exact paired permutation tests enumerate all 131,072 (2^17) sign-flip assignments across the 17 recording-level differences. The statistic is the absolute mean paired difference. One Holm correction covers all nine comparisons. Positive differences favor the first system; accuracy differences are percentage points. Reconstruction uses 500 ms delay and all held-out-round phases after warm-up.

| Outcome | Comparison | Mean difference | Adjusted p | p < 0.05 |
| --- | --- | --- | --- | --- |
| Word accuracy (%) | Belt minus Belt + EMG | 6.13 | 0.3281 | No |
| Word accuracy (%) | Belt minus EMG | 59.80 | 0.0004272 | Yes |
| Word accuracy (%) | Belt + EMG minus EMG | 53.68 | 0.0004272 | Yes |
| Reconstruction r | Belt minus Belt + EMG | 0.0087 | 0.3281 | No |
| Reconstruction r | Belt minus EMG | 0.4090 | 0.0001373 | Yes |
| Reconstruction r | Belt + EMG minus EMG | 0.4003 | 0.0001373 | Yes |
| Reconstruction R2 | Belt minus Belt + EMG | 0.0612 | 0.1593 | No |
| Reconstruction R2 | Belt minus EMG | 0.2866 | 0.0004272 | Yes |
| Reconstruction R2 | Belt + EMG minus EMG | 0.2254 | 0.02417 | Yes |

Both belt configurations outperformed EMG alone in these tests. No primary difference between belt and combined input reached the adjusted threshold. Nonsignificance does not establish equivalence or absence of EMG benefit. [Exact primary results](../results/primary-paired-tests.csv).

### Secondary matched-decoder comparisons

Three accuracy comparisons use a separate Holm family. The belt result here is 78.2%, rather than the 83.8% template-correlation headline.

| Comparison | Difference (percentage points) | Adjusted p |
| --- | --- | --- |
| Belt minus Belt + EMG | 0.49 | 0.5000 |
| Belt minus EMG | 54.17 | 0.0001831 |
| Belt + EMG minus EMG | 53.68 | 0.0001831 |

[Exact matched-decoder results](../results/matched-decoder-tests.csv).

### Accuracy relative to chance

One-sided exact sign tests assess whether median recording-level accuracy exceeds 12.5%; ties are omitted. These three tests use a separate Holm correction, and do not treat the 408 word trials as independent observations.

| Input | Above chance | Below chance | Ties | Adjusted p |
| --- | --- | --- | --- | --- |
| Belt | 17 | 0 | 0 | 0.00002289 |
| Belt + EMG | 16 | 0 | 1 | 0.00003052 |
| EMG | 11 | 4 | 2 | 0.05923 |

Belt and combined accuracy exceeded chance under these tests; EMG did not reach the adjusted threshold. [Exact sign-test results](../results/above-chance-sign-tests.csv).

### Reconstruction RMSE and zero-delay results

Values are mean ± sample SD across the 17 recording IDs. RMSE is in ADC counts. RMSE and delay comparisons are descriptive; no RMSE or 0-versus-500 ms significance test was performed.

| Input | 500 ms RMSE |
| --- | --- |
| Belt | 267.75 ± 233.46 |
| Belt + EMG | 273.75 ± 238.01 |
| EMG | 339.18 ± 322.17 |

| Input | 0 ms Pearson r | 0 ms R² | 0 ms RMSE |
| --- | --- | --- | --- |
| Belt | 0.411 ± 0.222 | 0.157 ± 0.286 | 301.81 ± 273.31 |
| Belt + EMG | 0.396 ± 0.239 | 0.116 ± 0.325 | 305.53 ± 273.59 |
| EMG | 0.072 ± 0.170 | -0.050 ± 0.130 | 345.39 ± 329.89 |

[500 ms summary](../results/reconstruction-500ms-summary.csv) · [0 ms summary](../results/reconstruction-0ms-summary.csv).

### Full-cohort statistical sensitivity

Including S13 preserved the threshold decisions for all nine comparisons. The complete 18-ID sensitivity analysis enumerates 2^18 assignments and applies its own Holm correction across nine tests.

| Outcome | Comparison | Adjusted p |
| --- | --- | --- |
| Word accuracy (%) | Belt minus Belt + EMG | 0.5447 |
| Word accuracy (%) | Belt minus EMG | 0.0006409 |
| Word accuracy (%) | Belt + EMG minus EMG | 0.0006409 |
| Reconstruction r | Belt minus Belt + EMG | 0.5447 |
| Reconstruction r | Belt minus EMG | 0.0001831 |
| Reconstruction r | Belt + EMG minus EMG | 0.00006866 |
| Reconstruction R2 | Belt minus Belt + EMG | 0.2614 |
| Reconstruction R2 | Belt minus EMG | 0.0006409 |
| Reconstruction R2 | Belt + EMG minus EMG | 0.02496 |

[Exact full-cohort tests](../results/full-cohort-sensitivity-tests.csv). Published CSV wording uses recording IDs consistently; numeric values are preserved from the saved analysis tables.
