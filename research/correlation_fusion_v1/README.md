# Correlation fusion for word decoding

The decoder predicts one of eight words from belt waveform correlation, learned EMG waveform correlation, or a weighted combination of both. This is a follow-up experiment evaluated within each recording across three rounds.

- **Belt:** Correlate the measured belt waveform with the prescribed word templates. Choose the belt level, derivative, or positive derivative and one of five timing shifts using training accuracy.
- **EMG:** Average the 96-point normalized EMG envelopes by word in the training rounds. Predict the word whose learned average waveform correlates most strongly with the held-out envelope.
- **Fusion:** Standardize each sensor's eight scores separately. Compute `(1 - w) x belt_score + w x emg_score` for every word and select the highest score. Choose the EMG weight `w` from `0, 0.10, 0.25, 0.50, 0.75, 1.00` by holding out each of the two training rounds in turn. Ties favor the smaller weight. Refit templates and select the belt policy on both training rounds before scoring the outer test round.

## Reproduce the evaluation

Set up the [research release and pinned environment](../../docs/data-and-models.md). Run from the repository root. The runner reads the release manifests and checksum-verified word-model bundles containing the derived signals. Use only trusted release files with joblib.

```bash
python research/correlation_fusion_v1/run.py --output research/outputs/fusion-v1
python research/correlation_fusion_v1/summarize.py research/outputs/fusion-v1 results/correlation_fusion_v1
```

The first command checks the belt scores against the frozen predictions and verifies that changing outer test labels leaves the inner selection intact. It saves predictions, selected weights and fitted templates locally. The second command generates aggregate tables and SVG figures. See the [published results](../../docs/correlation-fusion.md) and [previous evaluation](../../docs/results.md).
