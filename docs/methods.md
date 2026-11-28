# Methods and interpretation

## Source of the reported results

The public tables and figures are selected from the completed final-dataset evaluation and the final publication-reporting outputs on the project Desktop. No new model fitting was performed to improve the displayed results.

The original complete evaluation has **18 recording IDs**. The primary reporting cohort has **17 IDs and 408 held-out words**, with 24 words per ID. Numbered IDs can include repeat recordings from the same person, so 17 IDs must not be described as 17 independent participants.

## Reporting exclusion

S13 was excluded from reporting after results were reviewed because belt values were near the observed lower floor, 250–290 ADC counts, for an average of 97.2% of samples across word windows. This is a post hoc quality exclusion, not confirmed ADC clipping. The same reporting cohort is used for all three input setups and both tasks. S03 remains included.

The complete 18-ID sensitivity comparison is retained as an aggregate [table](../results/cohort-sensitivity.csv). No recordings are discarded locally by this public-source packaging step.

## Evaluation

For each recording, one whole round is reserved for testing and the other two are used for training. This is repeated for all three held-out rounds. Word-policy selection uses training rounds; regression candidates use inner training-round mean squared error. Held-out labels are not used for the per-fold choice.

The decoder families were chosen from previously explored candidates, and the recordings were used during development. These are retrospective within-recording development estimates, not independent-session, unseen-person, patient, or fresh live-app results.

## Word decoding

- Belt: direct template correlation, with signal form and timing policy selected from training rounds.
- Belt + EMG: adaptive hybrid decoding.
- EMG: ensemble decoding.

The main comparison shows the best evaluated system per input setup. It is not a matched-model sensor ablation. A supplementary hybrid comparison gives belt 319/408 (78.2%) and combined 317/408 (77.7%).

## Reconstruction

The regression target is the recorded inspiration-only spirometer ADC waveform, not calibrated airflow or volume. The primary metrics include all held-out-round phases after a four-second feature warm-up, at **500 ms added acquisition delay**. This delay permits later wearable samples for estimating an earlier target; it must not be described as zero-latency prediction.

EMG-only models exclude belt inputs. Candidate regressors include ridge and histogram gradient boosting with the frozen feature families.

## Uncertainty

Means and sample SD describe recording IDs. Error bars are not independence-based confidence intervals. No significance stars or new inferential claims are added to this presentation. Negative R² values are retained.

## Live interfaces

The simulator, three-round acquisition program, and pattern-following game are distinct interfaces. The existing saved-profile live classifier is not shipped with participant-trained models. The offline 83.8% score must not be presented as live-interface accuracy.

