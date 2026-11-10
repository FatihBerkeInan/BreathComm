# P001 belt respiratory features and RFECV

Outer leave-one-round-out; RFECV uses inner leave-one-training-round-out. Scaling and elimination are refitted within every inner split. Final all-data fit has no new test score.

Exploratory: only 24 known word windows from one previously inspected session, original templates. Event timings are belt activity proxies, not validated airflow inspiration or hold measures. No new permutation significance or independent-session accuracy claimed.

Extracted 170 features. RFECV retained 5 in the final all-data candidate fit.

                               method  correct  n  accuracy_percent  balanced_accuracy_percent
        Waveform features (68), Ridge       10 24         41.666667                  41.666667
      All respiratory features, Ridge        1 24          4.166667                   4.166667
    RFECV respiratory features, Ridge        2 24          8.333333                   8.333333
All respiratory features, Extra Trees        6 24         25.000000                  25.000000

## Final candidate features (not independently validated)

- across_breaths_amplitude_cal_cv
- pair2_rise_time_s_difference
- autocorrelation_3_s
- window_skew
- breath2_peak_curvature_cal_per_s2

## Reproduce

python analysis_p001/belt_feature_analysis.py

EMG and spirometer measurements are not loaded by this analysis. Source recordings are unchanged.