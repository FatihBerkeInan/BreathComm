# Reproduction and source notes

## Public research assets

The [data-v1 release](https://github.com/FatihBerkeInan/breathcomm_app/releases/tag/data-v1) contains the final study recordings, de-identified session metadata, saved evaluation models, selection settings, predictions, and archive checksums. See [download and replay instructions](data-and-models.md).

All 18 final recording IDs are included. Main reporting uses 17 IDs, with S13 retained for sensitivity analysis. Repeated-recording groups are recorded without personal names. Sample CSV bytes retain their original hashes. Names, demographics, collection dates, serial-port fields and personal folder mappings are excluded; the public metadata hashes reflect those changes.

## Results provenance

- Main word and reconstruction figures and tables: final publication result exports.
- Confusion matrices, hybrid comparison and sensitivity table: the 17-ID reporting edition.
- Numerical analysis source and saved models: final-dataset evaluation pipeline.

The release does not retune models, change signal values, rerank recordings or introduce exclusions. Stored checkpoint models and predictions are retained as evaluation artifacts.

## Replay verification

The public source was tested against released S01 data and checkpoints. Word-system reload checks verified 72 held-out predictions. All 18 reconstruction checkpoints were reloaded, verifying 42,516 saved predictions. Source hashes were checked before and after evaluation. This is an end-to-end release check on one recording, not a fresh retraining of the full cohort.

The archive integrity checks cover both downloads. All 378 model files were load-checked during packaging, and their individual hashes are indexed in the model archive. The packaging environment is recorded in [release-environment.txt](../research/release-environment.txt).

## Evaluation scope

Models are personalized, with entire rounds held out within each recording. They are not universal new-person classifiers. The direct belt template matcher uses training-round policy selection and is recomputed from the released signal and codebook. The simulator and synthetic checks are separate from study evaluation.

## Team

Fatih B. Inan · Al Ahmadi · Zain Ali · Hayden Lewis · Shannen Wang
