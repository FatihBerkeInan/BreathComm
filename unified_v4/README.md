# Unified V4

Start with RESULTS.md for the measured accuracy and limits. Open inspect_system.ipynb with the Anaconda kernel, or run run_evaluation.bat. Source files are ordinary readable Python. Raw recordings are not included; pass their existing location to evaluate.py. Saved models support belt, emg, and combined modes. The default strategy is adaptive; stable reproduces V2/V3 reference pipelines.

Dependencies: numpy, pandas, scipy, scikit-learn, joblib. Matplotlib, ipympl and nbformat are used for the inspection notebook/report. See runtime_versions.json for the environment used. When loading saved joblib models, use a matching software environment.

The package directory is self-contained for runtime inference and evaluation and does not import earlier experiment directories. Models are specific to the recorded subject and word-template mapping. No live serial acquisition or continuous word segmentation is implemented here.
