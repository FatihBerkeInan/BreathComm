# Code guide

## Runnable applications

- `python -m breathcomm --source sim --participant DEMO --windowed`: simulated acquisition and template-training interface.
- `python -m word_rounds --source sim --participant DEMO`: three-round acquisition interface.
- `python poster_game/app.py`: pattern-following game with a simulated mode.

The game stores newly generated local scores/recordings under its ignored data directory. Study recordings and trained evaluation models are provided separately through the [research release](data-and-models.md).

## Analysis source

The [research](../research/) directory contains:

| File | Purpose |
| :--- | :--- |
| processing.py | Read synchronized samples and construct word-level signal representations |
| breath.py | Breath features, category models, and structured decoding |
| system.py | Personalized adaptive word-decoding system |
| pipeline.py | Causal features and regression families |
| evaluate.py | Training-round policy choice, held-out evaluation, model reload checks, and source-hash verification |
| prepare_manifest.py | Create a private local input manifest from a supplied recording |

The numerical functions come from the final evaluation. The public adapter replaces the original Desktop-specific input manifest and output paths with explicit command-line arguments. Saved recording-derived evaluation models are available as release downloads.

## Running with the released data

Follow the [download and replay guide](data-and-models.md). It includes verified downloads, a saved-model replay wrapper, and commands for training from scratch.

## Running with your own local recording

Install the research dependencies from the research directory:

```bash
cd research
pip install -r requirements.txt
python prepare_manifest.py --recording /path/to/local/session --id recording01 --manifest input_manifest.local.json
python evaluate.py --manifest input_manifest.local.json --subject recording01 --output outputs --task words
```

Use `--task reconstruction` or `--task all` for regression. Full fitting can take substantially longer than starting a simulator.

A recording folder must contain `samples.csv` and `session.json` in the acquisition format. The manifest creator hashes both files; the evaluator checks those hashes before and after processing. The manifest, outputs, and models are ignored by Git.

## Tests

```bash
python tools/check_release.py
python poster_game/verify_calibration.py
```

The release check validates aggregate counts, documentation links, synthetic template-word decoding, and the curated file list. Calibration checks use generated signals, not participant recordings.

