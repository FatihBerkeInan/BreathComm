# Reproduce V2 research

Keep this directory at `breathcomm_app/experiments/emg_improvement_v2/`, with the original project code and `word_rounds_data_new/word_rounds_data/` available. Use the existing Anaconda Python environment (numpy, pandas, scipy, scikit-learn, matplotlib, numba, joblib, nbformat; ipympl for notebook widgets).

Run in this order:

1. `python prepare_signals.py`
2. `python search_models.py`
3. `python semantic_models.py`
4. `python pooled_models.py`
5. `python additional_signals.py`
6. `python search_additional.py`
7. `python entropy_envelopes.py`
8. `python search_entropy.py`
9. `python elastic_models.py`
10. `python evaluate_fusion.py`
11. `python model_v2.py`

Steps 3, 4, 7 and 8 are research ablations, not required for V2 inference. Cached signals are local intermediate data and intentionally omitted from the downloadable archive. `baseline_v1` Python files are source snapshots, not standalone entry points at their archived locations.

For new predictions, import `WordModelV2` from `model_v2.py`, load the appropriate `models_v2/<subject>.joblib`, call `extract_window` on the measured round and known word window, and pass the returned arrays to the model's `predict`. The `belt_default` model is the fixed belt matcher; `model` includes training-selected fusion. Models were fitted on all 24 available trials for future inference, so replay on those same trials is not an independent accuracy test.

Read RESULTS.md before interpreting the gains. V2 is a retrospective research candidate. V1 remains preserved and the acquisition app was not changed.
