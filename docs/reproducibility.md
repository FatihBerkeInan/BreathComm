# Reproduction and source notes

This public source edition was assembled on 2026-11-28 from the final BreathComm Desktop project.

## Results provenance

- Main word/reconstruction figures and summary tables: `Main_Publication_Results`.
- Confusion matrices, hybrid comparison, and sensitivity table: `publication_results_excluding_S13`.
- Protocol/hardware illustrations: the revised poster figure set.
- Processing/evaluation diagram: final report outline figure set.
- Numerical analysis source: `experiments/final_dataset_v1`.

These names describe local source editions, not additional data folders shipped in this repository. Figures are selected existing exports. No reranking, new fitting, model retuning, or new participant exclusion was performed for the repository presentation.

## What can be reproduced publicly?

The application simulator, synthetic calibration checks, aggregate counts, and software paths are available without study data. The public summary CSVs contain aggregate results only.

Reproducing study-level accuracy or fitting a participant-specific model requires authorized local recordings. Raw traces, individual recording tables, trial-level predictions, identifying metadata, personal folder mappings, participant-trained models, and notebook output are excluded from the current source tree.

## Packaging changes

The public evaluator preserves the analysis functions and adds explicit local-manifest/output options. The manifest creator calculates hashes locally. Machine-specific temporary directories in the synthetic game tests are replaced with the operating system's temporary directory.

The GUI simulator and research evaluation are separate workflows. Neither a running simulator nor a synthetic check confirms live physiological classification accuracy.

## Attribution

BMED 3110 team: Al Ahmadi, Zain Ali, Fatih B. Inan, Hayden Lewis, and Shannen Wang, as listed in the final report outline. This repository presents a collaborative course project and subsequent research/development work. Contact Fatih B. Inan for project questions.

