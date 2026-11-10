from pathlib import Path
import pickle,json,hashlib,zipfile
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];V2=ROOT/'experiments/emg_improvement_v2'


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def run():
    words=pd.read_csv(HERE/'word_predictions.csv');hybrid=pd.read_csv(HERE/'hybrid_predictions.csv')
    breaths=pd.read_csv(HERE/'breath_probabilities.csv');timing=pd.read_csv(HERE/'independent_timing_statistics.csv')
    latency=pd.read_csv(HERE/'latency_ablation/word_predictions.csv')
    for sensor in ['EMG','Belt','Belt + EMG']:
        frame=words[(words.sensor==sensor)&(words.procedure=='selected_with_timing')]
        assert len(frame)==168 and not frame.duplicated(['subject','round','position']).any()
    rows=[]
    for sensor in ['EMG','Belt','Belt + EMG']:
        a=words[(words.sensor==sensor)&(words.procedure=='same_model_without_timing')].correct.sum()
        b=words[(words.sensor==sensor)&(words.procedure=='selected_with_timing')].correct.sum()
        rows.append([sensor,f'{a}/168 ({100*a/168:.1f}%)',f'{b}/168 ({100*b/168:.1f}%)'])
    primary=table(['Breath-level inputs','Depth/duration only','Add timing likelihood'],rows)
    hrows=[]
    v2=pd.read_csv(V2/'v2_final_predictions.csv')
    for subject in hybrid.subject.unique():
        a=v2[(v2.subject==subject)&(v2.procedure=='Belt_timing_fixed')].correct.sum()
        b=hybrid[(hybrid.subject==subject)&(hybrid.breath_sensor=='Belt')].correct.sum()
        hrows.append([subject,f'{a}/24 ({100*a/24:.1f}%)',f'{b}/24 ({100*b/24:.1f}%)'])
    example=breaths[(breaths.subject=='P002')&(breaths.sensor=='Belt')&(breaths['round']==1)&(breaths.word=='STOP')]
    example_rows=[]
    for r in example.to_dict('records'):
        example_rows.append([r['breath'],*[f'{100*r[k]:.1f}%' for k in ['p_depth_small','p_depth_medium','p_depth_large',
                             'p_duration_short','p_duration_medium','p_duration_long']]])
    timing_by_word=pd.read_csv(HERE/'independent_timing_comparison.csv').groupby(['subject','sensor','word','gap_number']).agg(
        template_gap_s=('template_gap_s','first'),median_measured_gap_s=('measured_gap_s','median'),n=('measured_gap_s','size')).reset_index()
    timing_by_word.to_csv(HERE/'timing_by_word.csv',index=False)
    stats=[]
    for sensor,g in breaths.groupby('sensor'):
        stats.append(dict(sensor=sensor,detected_ordered_breaths=len(g),expected_breaths=504,
            depth_accuracy_on_detected=100*(g.intended_depth==g.predicted_depth).mean(),
            duration_accuracy_on_detected=100*(g.intended_duration==g.predicted_duration).mean()))
    pd.DataFrame(stats).to_csv(HERE/'breath_category_accuracy.csv',index=False)
    # Visualize detected boundaries and the template beside measured traces.
    subjects=pickle.load((V2/'cache/signals.pkl').open('rb'))
    subject='P002';word='STOP';trial=next(t for t in subjects[subject]['trials'] if t['round']==1 and t['word']==word)
    x=trial['time'];target=np.zeros(len(x))
    for b in trial['template']['breaths']:
        mask=(x>=b['start'])&(x<b['start']+b['inspiration_s'])
        target[mask]=b['amplitude']*np.sin(np.pi*(x[mask]-b['start'])/b['inspiration_s'])**2
    fig,axes=plt.subplots(2,1,sharex=True,figsize=(11,6))
    for ax,sensor,y in zip(axes,['Belt','EMG'],[trial['belt_rawlow'],trial['banks']['median_abs_25']]):
        ax.fill_between(x,0,.85*target/(target.max()+1e-8),transform=ax.get_xaxis_transform(),color='gray',alpha=.18)
        ax.plot(x,y,color='#238b62' if sensor=='Belt' else '#8056a5',lw=1)
        selected=breaths[(breaths.subject==subject)&(breaths.sensor==sensor)&(breaths['round']==1)&(breaths.word==word)]
        for r in selected.to_dict('records'):
            ax.axvspan(r['onset_s'],r['offset_s'],alpha=.12,color='#e67e22')
            ax.axvline(r['peak_s'],color='#e67e22',lw=.8)
        ax.set_ylabel(sensor+' processed\n(ADC)');ax.grid(alpha=.15)
        ax.spines[['top','right']].set_visible(False)
    axes[-1].set_xlabel('Seconds within the word window')
    fig.suptitle('P002 STOP: gray = intended template; orange = detected breath intervals')
    fig.tight_layout();fig.savefig(HERE/'figures/breath_detection_example.png',dpi=140);plt.close(fig)
    report=f'''# V3: individual breath categories and probabilistic word decoding

## Main result

The requested hierarchy was implemented and tested: predict depth/duration probabilities for individual measured breaths, then decode all eight possible word codes using those probabilities and inter-breath timing.

The best tested combination is **V2 belt waveform evidence + V3 belt breath-code evidence: 113/168 = 67.3%**. V2 belt alone was **106/168 = 63.1%**. This is seven additional correct words. Both use entire held-out rounds. The V3 decoder alone is weaker than V2, so it is saved as complementary evidence rather than a replacement.

{table(['Subject','V2 belt','V2 + V3 breath code'],hrows)}

All seven recordings have been used in retrospective development, including earlier V2 work. These results are not confirmation on fresh recordings and are not cross-subject generalization. The 4.2-percentage-point aggregate gain needs independent replication.

## Does timing help the breath decoder?

{primary}

The depth/duration-only ablation uses the same fitted category models with the timing term switched off. Its classifier/settings were selected for the timed procedure, so this is a component ablation, not a separately optimized no-timing system. The hybrid always includes a belt waveform model, including when its additional breath-code input is EMG; no hybrid result is described as EMG-only.

Adding explicit EMG-minus-belt peak/onset/offset lags to the combined breath features changed V3 combined accuracy from **84/168 (50.0%) to 86/168 (51.2%)**. This is only two cases, not clear evidence of a reliable extra benefit. The best hybrid still uses belt-based breath evidence.

## Training one breath at a time

1. Each outer fold reserves one entire round. All three breaths of every held-out word stay out of training.
2. On the training rounds, candidate breaths are associated in chronological order with the three intended template breaths, allowing a small shared response delay. Each associated training breath receives its intended S/M/D depth and short/normal/long duration labels.
3. Features of ONE measured breath include amplitude, area, detected width, normalized height/area, activity center, peak position and eight within-breath shape samples. Combined inputs extract EMG activity within belt-detected breath intervals.
4. Separate supervised classifiers predict three depth probabilities and three duration probabilities. Regularized logistic regression and small extra-tree ensembles are chosen by inner training-round validation.
5. Expected-to-measured timing is calibrated only on training data using a ridge model, with robust residual scales. This accounts for threshold crossings and envelope timing being different from stimulus boundaries.

Templates define the **intended** depth and duration, not an independent measurement of what the person actually performed. The category accuracy estimates below assess agreement with those intended labels. They are not validated physiological depth or duration ground truth. Templates may also clip or compress durations; the exact numerical durations for each subject and word are exported.

## Prediction without knowing the actual word

- Detect up to six candidate respiratory bursts using only the chosen sensor signal. No actual word, template waveform or trial-specific template ID enters detection.
- Consider every chronological three-breath subset. Fewer than three detections produces an undetected/rejected word in standalone V3; the hybrid falls back to V2.
- For every possible word, sum log probabilities of its three depth labels and three duration labels. Add a robust timing likelihood for two end-to-next-onset gaps, onset-to-onset intervals and peak-to-peak intervals.
- Marginalize over candidate triples and normalize scores across the eight known word definitions. This explicitly uses uncertain breath classifications rather than forcing one category before decoding.
- The codebook contains all eight definitions for the subject; it is not the held-out trial's true template. The actual word is consulted only afterward for evaluation.
- The returned probabilities are model estimates. Their sums were verified, but probability calibration on unseen data has not been established.

## Example: individual-breath probabilities

P002, round 1, STOP, using belt-detected breaths:

{table(['Breath','Small','Medium','Large','Short','Medium duration','Long'],example_rows)}

The CSV also records the selected onset/peak/offset, intended category, predicted category and the full distribution over words. This example is from the held-out evaluation, not replay of a model fitted on the same trial.

## Measured timing versus templates

The independent timing diagnostic chooses the three strongest detected events without consulting any word code, then compares their ordered gaps with the true template afterward. Across subjects, mean within-subject Spearman correlations were approximately **0.59 for belt gaps** and **0.04 for EMG gaps**; for peak-to-peak intervals approximately **0.74 and 0.15**, respectively. Mean absolute uncalibrated gap error was about **0.72 s for belt** and **1.10 s for EMG**. These summaries include only windows with three detections, not missing detections.

Thus belt timing is useful, while EMG timing is much less stable. Cross-sensor event matching by order also showed large variability in EMG-minus-belt latency; it does not support one universal fixed EMG delay. `independent_timing_statistics.csv` retains subjectwise sample counts and correlations, and `timing_by_word.csv` gives actual template/observed gap comparisons for every word with measurable triples.

Belt detection provided three-event sequences for 135/168 windows (405/504 intended breaths). EMG provided sequences for 165/168 windows, but many were noise/spikes rather than identifiable respiratory bursts. More detections do not mean more correct breaths. On detected belt sequences, nominal depth accuracy was about 43.7% and nominal duration accuracy 59.5%; this helps explain why a purely categorical decoder still trails V2's full waveform model.

## Files and preserved versions

- `word_predictions.csv`: standalone V3 predictions with/without timing, including normalized word probability vectors.
- `breath_probabilities.csv`: one row for each detected ordered breath, with all six depth/duration probabilities.
- `template_breath_codes.csv`: all intended depth/duration labels and exact numeric template durations/gaps.
- `timing_by_word.csv`, `independent_timing_comparison.csv`, `independent_timing_statistics.csv`: template versus sensor gap measurements.
- `timing_comparison.csv` and `timing_statistics.csv`: additional decoder-selected event diagnostics; these are conditional on decoding, unlike the independent diagnostic.
- `cross_sensor_lags.csv`: differences between EMG and belt detected event timing.
- `hybrid_predictions.csv` and `hybrid_training_selection.csv`: matched V2/V3 hybrid results and training-only evidence weights.
- `latency_ablation/`: full results with explicit EMG-to-belt timing features.
- `models/`: fitted breath classifiers, timing calibration and subject hybrid models. Full-data models are for future inference, not for calculating these held-out scores.
- `run_breath_decoder.py`, `evaluate_hybrid.py`, `run_latency_ablation.py`, `hybrid_model.py`: model and inference code.

V1 and V2 are preserved at their original locations. `MODEL_VERSIONS.md` records this V3 candidate. The data-collection app and original recordings were not changed.

## Running the code

Keep this folder at `breathcomm_app/experiments/breath_decoder_v3/` next to the existing V2 folder and dataset. Use the Anaconda Python environment. Run `run_breath_decoder.py`, `run_latency_ablation.py`, `evaluate_hybrid.py`, `hybrid_model.py`, `diagnostics.py`, then `make_report.py`. The V2 caches/features and model source are prerequisites. `hybrid_model.predict` accepts a measured trial and V2 feature arrays; saved-model tests produced identical predictions after removing the actual word, template and trial-position metadata.
'''
    (HERE/'RESULTS.md').write_text(report,encoding='utf-8')
    manifest=dict(version='V3 breath-probability and interval decoder',status='Retrospective candidate',
        n_subjects=7,n_words=168,expected_breaths=504,
        best_hybrid_correct=113,best_hybrid_accuracy=100*113/168,comparison_v2_correct=106,
        evaluation='Outer held-out rounds; inner training-round model/timing/fusion tuning',
        unchanged_versions=['V1','V2'],
        code_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.glob('*.py')},
        data_sha256=json.loads((V2/'data_hashes.json').read_text()))
    (HERE/'version_manifest.json').write_text(json.dumps(manifest,indent=2))
    versions=ROOT/'MODEL_VERSIONS.md';previous=versions.read_text(encoding='utf-8')
    if '## V3 breath decoder' not in previous:
        versions.write_text(previous+'''\n\n## V3 breath decoder

Saved at `experiments/breath_decoder_v3/`. Learns individual breath depth/duration probabilities from training templates, then decodes words with measured gaps and onset/peak intervals. Standalone V3 belt decoder: 88/168 (52.4%); hybrid with V2 belt waveform evidence: 113/168 (67.3%), versus V2 belt 106/168 (63.1%). These seven recordings were used for development, so the gain needs new-recording confirmation. V1/V2 remain intact. See RESULTS.md for missing breath detections, weak supervision, probabilities, timing comparisons and saved models.
''',encoding='utf-8')
    archive=ROOT/'breath_decoder_v3_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for file in sorted(HERE.rglob('*')):
            if file.is_file() and '__pycache__' not in file.parts:z.write(file,Path('breath_decoder_v3')/file.relative_to(HERE))
        z.write(versions,'MODEL_VERSIONS.md')
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(primary);print('Saved:',archive,archive.stat().st_size,'bytes')


if __name__=='__main__':run()
