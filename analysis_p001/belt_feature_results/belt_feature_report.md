# P001 belt respiratory features and RFECV

Outer leave-one-round-out; RFECV uses inner leave-one-training-round-out. Scaling and elimination are refitted within every inner split. Final all-data fit has no new test score.

Exploratory: only 24 known word windows from one previously inspected session, original templates. Detector noise threshold and relative features revised after a first-pass signal audit; classifier changed from linear Ridge to nonlinear Extra Trees. The initial run is retained separately. Event timings are belt activity proxies, not validated airflow inspiration or hold measures. No new permutation significance or independent-session accuracy claimed.

Extracted 188 features. RFECV retained 143 in the final all-data candidate fit.

                                 method  correct  n  accuracy_percent  balanced_accuracy_percent
          Waveform features (68), Ridge       10 24         41.666667                  41.666667
        All respiratory features, Ridge        5 24         20.833333                  20.833333
RFECV respiratory features, Extra Trees        6 24         25.000000                  25.000000
  All respiratory features, Extra Trees        9 24         37.500000                  37.500000

## Final candidate features (not independently validated)

- breath3_rise_time_s
- breath2_peak_s
- across_breaths_rise_time_s_mean
- breath3_rise_fraction
- pair2_peak_interval_s
- breath2_onset_s
- pair2_rise_time_s_ratio
- breath3_duration_s_relative_to_max
- breath3_fall_time_s
- breath3_onset_s
- pair1_peak_interval_s
- breath3_peak_s
- breath1_area_shape_factor
- breath1_rise_fraction
- breath3_width50_s
- pair2_onset_interval_s
- across_breaths_amplitude_cal_cv
- breath1_fall_time_s_relative_to_max
- pair1_rise_time_s_difference
- breath3_fall_time_s_relative_to_max
- breath2_duration_s
- pair2_area_cal_s_difference
- across_breaths_rise_time_s_cv
- pair1_onset_interval_s
- pair2_amplitude_cal_difference
- breath1_duration_s
- breath3_initial_fall_cal_per_s
- pair2_rise_time_s_difference
- across_breaths_fall_time_s_sd
- pair2_duration_s_difference
- breath2_offset_s
- breath1_offset_s
- breath1_peak_s
- breath1_amplitude_rank
- breath1_area_cal_s_relative_to_max
- across_breaths_duration_s_sd
- breath2_rise_area_cal_s
- across_breaths_rise_time_s_sd
- breath2_rise_time_s_relative_to_max
- breath3_final_rise_cal_per_s
- across_breaths_area_cal_s_cv
- pair2_fall_time_s_difference
- across_breaths_area_cal_s_sd
- across_breaths_duration_s_mean
- across_breaths_fall_time_s_mean
- breath3_duration_s
- pair1_area_cal_s_difference
- across_breaths_max_fall_cal_per_s_cv
- across_breaths_fall_time_s_cv
- breath1_rise_time_s
- breath3_area_shape_factor
- breath3_rise_time_s_relative_to_max
- pair1_rise_time_s_ratio
- pair2_duration_s_ratio
- across_breaths_width50_s_mean
- pair1_inactive_gap_s
- pair2_amplitude_cal_ratio
- pair2_inactive_gap_s
- window_kurtosis
- across_breaths_duration_s_cv
- breath2_amplitude_cal_relative_to_max
- relative_power_1_2_hz
- breath3_offset_s
- breath3_peak_curvature_cal_per_s2
- breath2_width50_s
- pair1_fall_time_s_difference
- pair2_area_cal_s_ratio
- breath1_fall_time_s
- breath1_final_fall_cal_per_s
- pair1_fall_time_s_ratio
- window_skew
- breath3_area_cal_s_relative_to_max
- autocorrelation_3_s
- breath3_amplitude_cal_relative_to_max
- window_p75_cal
- pair1_amplitude_cal_difference
- breath2_fall_area_cal_s
- breath2_final_rise_cal_per_s
- window_slope_mean_cal_per_s
- breath1_duration_s_relative_to_max
- across_breaths_amplitude_cal_mean
- breath2_fall_time_s
- final_rate_cal_per_s
- autocorrelation_2_s
- breath1_amplitude_cal_relative_to_max
- pair1_amplitude_cal_ratio
- window_p25_cal
- window_p95_cal
- window_slope_p5_cal_per_s
- breath1_rise_time_s_relative_to_max
- pair1_duration_s_difference
- across_breaths_area_cal_s_mean
- breath1_amplitude_cal
- breath1_rise_area_cal_s
- breath1_signal_sd_cal
- breath2_peak_curvature_cal_per_s2
- window_slope_rms_cal_per_s
- across_breaths_max_fall_cal_per_s_mean
- curvature_rms_cal_per_s2
- window_iqr_cal
- relative_power_2_5_hz
- across_breaths_width50_s_cv
- pair2_fall_time_s_ratio
- window_mad_cal
- window_rms_cal
- breath2_signal_sd_cal
- relative_power_0.5_1_hz
- across_breaths_amplitude_cal_sd
- breath1_max_rise_cal_per_s
- breath1_width50_s
- across_breaths_max_fall_cal_per_s_sd
- breath1_final_rise_cal_per_s
- breath2_excursion_cal
- breath2_rise_fraction
- breath1_area_cal_s
- breath1_max_fall_cal_per_s
- autocorrelation_4_s
- breath2_area_cal_s
- window_slope_minimum_cal_per_s
- window_slope_sd_cal_per_s
- autocorrelation_0.25_s
- breath1_prominence_cal
- breath3_complete
- initial_rate_cal_per_s
- breath2_initial_rise_cal_per_s
- pair1_duration_s_ratio
- window_slope_p95_cal_per_s
- breath1_fall_area_cal_s
- breath2_duration_s_relative_to_max
- breath3_max_rise_cal_per_s
- across_breaths_width50_s_sd
- breath1_slope_sd_cal_per_s
- breath2_area_shape_factor
- relative_power_0.25_0.5_hz
- breath1_initial_fall_cal_per_s
- breath3_fall_area_cal_s
- total_variation_cal
- spectral_centroid_hz
- spectral_entropy
- breath2_initial_fall_cal_per_s
- across_breaths_max_rise_cal_per_s_mean
- detected_peak_count
- dominant_frequency_hz

## Reproduce

python analysis_p001/belt_feature_analysis.py

EMG and spirometer measurements are not loaded by this analysis. Source recordings are unchanged.