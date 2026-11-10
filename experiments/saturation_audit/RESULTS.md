# Raw-signal saturation audit

The main seven recordings were checked across all three RAW channels, with calibration/setup distinguished from word trials. Other serial recordings in the uploaded folder were also scanned and are retained in the CSV audit.

## Main finding: P008 respiratory belt

The P008 final recording has strong evidence of upper saturation/flat-topping near 13,600 ADC counts. During word trials, 13.48% of belt samples are in the narrow 13,580-13,632 plateau band, with the longest continuous episode about 2.591 seconds. 19 of 24 word windows contain an episode of at least 50 ms in that band. Maximum raw belt value is 13,612. The earlier 23.24% figure referred to all values >=13,000, a broader threshold; it was not the fraction proven to be flat-topped.

Repeated peaks approach the same ceiling and remain almost constant there. Once a waveform is saturated, its true peak height, upper area and precise shape cannot be recovered uniquely by filtering or smoothing. Excessive gain is a plausible cause; a sensor/output-amplifier limit or other analog acquisition behavior could also produce this. The CSV cannot identify which component is responsible or what gain setting was used.

## This is not the uint16 integer ceiling

The recorded firmware identifier is BreathComm_R4_Buffered_v1.1. The available firmware sets ADC_BITS=14 and calls analogReadResolution(ADC_BITS). Its configured digital range is 0-16,383. Samples are stored in uint16_t (capacity up to 65,535) and printed as raw ADC readings; no 13,000/13,600 numeric clamp is present in the inspected firmware. None of the main seven raw channels reaches 16,383 or zero. The observed P008 plateau is therefore below the nominal ADC full scale, and does not support blaming an integer storage overflow. Confirm the analog source and ADC behavior on hardware to locate the limit.

The incomplete P001 recording `session_20261103_085129_215688` also shows the same empirical upper plateau: about 0.80% of its recorded word-phase samples in that band, with a longest episode about 0.51 seconds. It was excluded from the seven-subject classification analysis because it was incomplete.

## Other subjects and channels

The other six main subjects show no comparable upper-ceiling plateau in their belt recordings. No comparable upper or lower flat rail was found in EMG or raw spirometry in these seven recordings. This means no obvious saturation was detected, not that every subtle analog distortion is ruled out.

The respiratory belt repeatedly rests near 270 counts in several subjects. During word trials, the 250-290 band contains about 93.3% of P003 belt samples, 74.0% of P005, 70.5% of P006 final, 47.7% of P004 and 35.2% of P002. Some of this may be a legitimate resting/zero-tension level. P003 is particularly concerning because the spirometer still shows active breaths while the belt stays close to this floor. Lower analog saturation, offset/zero adjustment, belt tension/contact or a low-response sensor are possible; the recording alone cannot distinguish them. These lower-floor fractions must not be presented as confirmed clipped percentages.

## Live plotting and practical interpretation

The current fixed belt display range 0-13,200 is below the observed plateau at about 13,600. It can hide the top in the plot even though the raw values are still recorded. A fixed 0-16,383 display would expose the entire configured ADC range without auto-scaling. No plot or gain setting was changed by this audit.

For a hardware check, monitor raw belt values while changing gain/offset or belt tension and making progressively larger breaths. A peak that stays pinned to the same ceiling despite greater input supports saturation; if lowering gain restores a rounded peak, that identifies excessive gain as a contributor. The target is headroom at both the top and bottom, not merely keeping the displayed curve below 13,000.

## Files

- raw_channel_audit.csv: per recording/channel, overall and word-only min/max, nominal ADC rail hits, plateau/floor fractions and longest episodes.
- word_level_audit.csv: each word's belt peak and plateau/floor exposure.
- upper_plateau_episodes.csv: observed upper-plateau intervals >=50 ms with word/round identifiers.
- figures/P008_upper_plateau.png: raw flat top, full ADC scale and a magnified view.
- figures/P003_lower_floor.png: lower-floor belt signal alongside measured spirometer breaths.
- audit_saturation.py: reproducible read-only audit.

Thresholds: empirical upper band 13,580-13,632, belt lower-floor diagnostic band 250-290. Episode runs split on phase changes and timestamp gaps >10 ms. These thresholds are inspection aids, not hard-coded sensor specifications or signal corrections.
