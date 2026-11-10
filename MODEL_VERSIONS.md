# BreathComm classification versions

V1 is preserved at `experiments/emg_improvement_v2/baseline_v1/`. Its seven-new-recording scores are EMG 25.0%, belt 54.8%, and concatenated belt+EMG 36.9% (168 trials).

V2 research candidate is at `experiments/emg_improvement_v2/`. Its retrospective held-out-round scores are robust EMG ensemble 31.5%, timing-preserving belt matcher 63.1%, and training-selected late fusion 59.5%. It improves some subjects strongly and worsens others. These seven recordings were used for development; fresh recordings are required to confirm gains.

The fixed belt matcher is the preferred V2 default by present aggregate accuracy. The old acquisition app and subject notebook remain unchanged. See RESULTS.md and version_manifest.json for model settings, limitations, exact predictions, input/source hashes and saved models. Do not discard V1 or present V2 as independently confirmed.


## V3 breath decoder

Saved at `experiments/breath_decoder_v3/`. Learns individual breath depth/duration probabilities from training templates, then decodes words with measured gaps and onset/peak intervals. Standalone V3 belt decoder: 88/168 (52.4%); hybrid with V2 belt waveform evidence: 113/168 (67.3%), versus V2 belt 106/168 (63.1%). These seven recordings were used for development, so the gain needs new-recording confirmation. V1/V2 remain intact. See RESULTS.md for missing breath detections, weak supervision, probabilities, timing comparisons and saved models.


## Raw-signal saturation audit

See `experiments/saturation_audit/RESULTS.md`. P008 final belt shows strong upper saturation near 13600 counts (13.48% of word samples in the narrow plateau band; 19/24 word windows affected; longest plateau 2.59 s). Partial P001 20261103_085129 also has upper plateaus. Lower-floor belt behavior near 270 counts is especially concerning in P003, but cannot be equated with confirmed clipping. No obvious EMG or spirometer rail clipping was found in the main seven. The configured ADC ceiling is 16383, so the 13600 plateau is below nominal full scale. No source samples or model results were changed.


## Unified V4

Self-contained package at `unified_v4/`, supporting belt, EMG and combined modes with one raw-processing path. Stable mode exactly reproduces all 168 predictions per saved V2/V3 reference pipeline. Adaptive candidate: belt 113/168 (67.3%), EMG 58/168 (34.5%), combined 111/168 (66.1%). EMG gains five words and combined gains one relative to stable pipelines. These are retrospective within-person development scores on the same seven recordings; fresh data is required for confirmation. V1/V2/V3 remain unchanged. See unified_v4/RESULTS.md and version_manifest.json.


## Universal V5

P003 collected and retained, excluded by user request due to belt near-floor response (93.3% between 250-290 counts). New cohort policy: analysis_cohort.json. See experiments/universal_v5/RESULTS.md. Nested unseen-person belt 47/144 (32.6%), EMG 15/144 (10.4%), combined 49/144 (34.0%). Pooled held-round belt 56/144 (38.9%), EMG 45/144 (31.3%), combined 73/144 (50.7%). Randomized word mappings require shared pattern decoding plus known mapping. Additional structured comparison blocked/incomplete due to automatic approval rejection over unverified Visual Studio telemetry. V1-V4 preserved.


## Universal V5.1

All six held-out-person breath decoder folds complete: belt 75/144 (52.1%), EMG 16/144 (11.1%), combined 75/144 (52.1%). No labeled word training from held-out person, but candidate timing depends on that person's baseline calibration. See experiments/universal_v5/BREATH_RESULTS.md. Decoder full posteriors verified on 64 synthetic cases to 1e-12. Remaining pooled-round folds, family selection and final structured-model export remain blocked by automatic review of an unverified Visual Studio telemetry connection. Earlier fitted pattern V5 models and results preserved. P003 remains excluded and retained.


## Subject-specific V6

Research comparison in experiments/subject_specific_v6. P003 excluded and retained. Eighteen challengers, waveform hybrids, training-selected conservative/aggressive strategies and rest-only capture extensions tested on 144 held-out trials. No gain: original V4 belt 110/144 (76.4%) remains best; conservative 109/144 (75.7%), aggressive 108/144 (75.0%). V4 combined 108/144 (75.0%). Poorly repeatable/near-flat P004/P005 examples documented. Original V4/acquisition preserved. See RESULTS.md, exact predictions and verification.

## Subject-specific V7

Separate research comparison in experiments/subject_specific_v7. Eighteen regularized waveform classifiers and 54 V4 hybrids tested on the same 144 held-out trials, with P003 excluded and retained. No gain: V4 belt and conservative training-selected V7 both 110/144 (76.4%); unrestricted training selection 102/144 (70.8%). Best fixed challenger after inspecting development results: robust diagonal metric at 25% with V4, 107/144 (74.3%). All 324 fitted challenger reloads checked; baseline parity on 144 predictions. Original working system, acquisition, and raw data preserved. These repeatedly explored recordings remain development evidence, not independent confirmation. See RESULTS.md and inspect_v7.ipynb.

## Spirometer reconstruction V2

Separate experiment in experiments/spirometer_reconstruction_v2. Predicts inspiration-only spirometer ADC from belt, with entire same-person rounds held out and nested training-round selection. Six current subjects, P003 excluded and retained; historical P001 reported separately. Equal-subject mean correlation/R2: original family 0.455/0.239; conservative immediate candidate 0.491/0.283; unrestricted selector 0.509/0.294. Conservative candidate lowers RMSE in five of six subjects and keeps P004 unchanged. Explicit 250 ms delayed estimates reach mean 0.620/0.421, and 500 ms reach 0.637/0.447; these use added acquisition latency and are compared on identical target samples to immediate references. Historical P001 causal reference exactly reproduced: r 0.692, R2 0.479; new conservative r 0.720, R2 0.517. Verified 84 reloaded models, 191421 replayed predictions, causal features, target independence and unchanged raw hashes. Existing acquisition, word classifier, and working defaults preserved. Not calibrated flow or volume; not unseen-subject validation. See RESULTS.md, inspect_reconstruction.ipynb and reconstruction_comparison.html.

## Measured spirometer word benchmark

Separate analysis in experiments/spirometer_word_benchmark, same six current subjects and 144 held-out word trials. Matched V4 using measured spirometer: 117/144 (81.25%), versus preserved top belt 110/144 (76.4%) and belt+EMG 108/144 (75.0%). Fixed scheduled-template correlation using spirometer: 123/144 (85.4%); measured-spirometer fixed waveform matcher: 111/144 (77.1%). Cross-fitted reconstructed-spirometer waveform matcher with 500 ms added acquisition latency: 104/144 (72.2%). Reconstruction training features were generated within each outer training set, preventing leakage of outer-test spirometry. Verified 1152 replayed word predictions, 288 preserved V4 reference predictions and 36 cross-fit regressors. At 500 ms, template shape correlation favors measured spirometer (mean word r 0.686 vs 0.632), whereas calibrated-template normalized RMSE favors reconstruction (53.7% vs 37.5%); lower MSE on only 72/144 windows. Different objectives can disagree. These development data do not establish clinical gold-standard superiority or show a benefit of reconstruction for this tested word-decoding pipeline. Raw recordings, cohort policy, and working defaults remain unchanged. See RESULTS.md and inspect_comparison.ipynb.

## Template correlation on belt and reconstructed spirometry

Separate comparison in experiments/template_correlation_v1, same six subjects and 144 held-out words. Training-selected direct belt representation/template offset: 111/144 (77.1%), one extra correct word over preserved V4 belt 110/144 (76.4%). Exact unshifted template correlation on belt level: 46/144 (31.9%); unshifted belt derivative: 107/144 (74.3%). Selection among three fixed representations and five template offsets uses only the two outer-training rounds. Previous belt reconstruction plus template correlation: 101/144 immediate, 108/144 at 250 ms, 105/144 at 500 ms. New belt+EMG reconstruction with training word-accuracy selection of algorithm and delay: 109/144 (75.7%); no reconstruction route beat V4. Direct-correlation gain is developmental and too small to establish reliable superiority. Keep V4 working default intact pending independent-session confirmation. Verification replayed all 4320 decisions, 36 saved outer reconstruction bundles and 162 training-only selections. Source data, prior results and acquisition preserved. See RESULTS.md, exact predictions and inspect_template_correlation.ipynb.
