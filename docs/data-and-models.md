# Download and test the study data

The [data-v1 release](https://github.com/FatihBerkeInan/breathcomm_app/releases/tag/data-v1) provides the final recordings and saved evaluation models.

| Download | Contents |
|---|---|
| [Recordings](https://github.com/FatihBerkeInan/breathcomm_app/releases/download/data-v1/BreathComm-recordings-v1.zip) | 18 recording IDs, unchanged sample CSVs, de-identified session metadata and a hash manifest |
| [Pretrained models](https://github.com/FatihBerkeInan/breathcomm_app/releases/download/data-v1/BreathComm-models-v1.zip) | 378 fold-trained model files, selection settings, saved predictions and model hashes |
| [Checksums](https://github.com/FatihBerkeInan/breathcomm_app/releases/download/data-v1/SHA256SUMS.txt) | SHA-256 hashes for both archives |

## Quick start

From a fresh copy of the repository, using Python 3.11 or 3.12:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r research/requirements.txt -r research/release-environment.txt
.venv\Scripts\python.exe tools/download_research_assets.py
.venv\Scripts\python.exe research/replay_release.py --subject S01 --task words
```

The download helper checks archive hashes and extracts `dataset/` and `pretrained/` into the repository root. These extracted folders remain ignored by git. Alternatively, download both ZIPs manually, verify their hashes and extract them into the same location.

## Replay the saved models

```powershell
# Word decoding for one recording
.venv\Scripts\python.exe research/replay_release.py --subject S01 --task words

# Spirometer reconstruction for the same recording
.venv\Scripts\python.exe research/replay_release.py --subject S01 --task reconstruction

# All 17 reporting IDs
.venv\Scripts\python.exe research/replay_release.py --all --task all

# Include S13 for the 18-ID sensitivity cohort
.venv\Scripts\python.exe research/replay_release.py --all --include-excluded --task all
```

The wrapper verifies model hashes before loading. The evaluator verifies sample and metadata hashes, checks held-out-round assignments, and reloads predictions from the saved models. The direct belt-template matcher is recalculated from the released recording and stored training-round selection procedure. Outputs are written locally under `pretrained/<ID>/`.

For model compatibility, the versions used to package and replay the artifacts are recorded in [release environment](../research/release-environment.txt). Joblib files use Python pickle, so load model files only from a trusted source. Package-version changes may affect loading or exact numerical parity.

## Train from scratch

Use a new output directory so the evaluator fits new models instead of reusing release checkpoints:

```powershell
.venv\Scripts\python.exe research/evaluate.py --manifest dataset/manifest.json --subject S01 --output research/outputs --task all
```

The numerical pipeline is the same as the published research source. Retraining can take substantially longer than replay.

## Dataset and model structure

Each `dataset/<ID>/` contains `samples.csv` and `session.json`. The sample columns include relative acquisition times, trial labels, template targets, respiratory-belt ADC, EMG and spirometer reference values. The template codebook and timing ranges needed for evaluation are retained.

Each `pretrained/<ID>/` contains three word-system folds and 18 reconstruction models: three input setups, two added delays, and three held-out rounds. Selection settings and saved predictions accompany the models. These are personalized evaluation checkpoints, not a single universal classifier or a ready-to-use model for a new person.

The release includes **18 numbered recording IDs**, with **17 used for main reporting**. S13 is retained but excluded from the main result after a near-floor belt-signal review. S07/S15 and S09/S12 are repeated-recording groups; recording IDs should not be treated as independent unique participants.

Names, demographic records, collection dates, serial-port fields and personal folder mappings are excluded. Sample CSV bytes are unchanged. Session metadata hashes therefore differ from the private source edition, while sample hashes remain identical. Use the released manifest with these artifacts.

The data are intended for analysis, testing and reproducibility. Do not attempt participant identification. Results are retrospective within-recording evaluation and do not establish clinical or unseen-person performance.
