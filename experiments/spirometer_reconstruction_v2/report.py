"""Create complete reconstruction comparison, interactive waveforms and notebook."""
from pathlib import Path
import json, hashlib, zipfile
import offline_guard
import numpy as np
import pandas as pd
import nbformat
import plotly.graph_objects as go

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def run():
    verification = json.loads((HERE/'verification.json').read_text())
    cohort = json.loads((ROOT/'analysis_cohort.json').read_text())['included_subjects']
    subjects = ['P001_historical']+cohort
    metrics = pd.concat([pd.read_csv(HERE/'results'/f'{s}_belt_metrics.csv') for s in subjects], ignore_index=True)
    metrics.to_csv(HERE/'results/all_metrics.csv', index=False)
    delayed = pd.concat([pd.read_csv(HERE/'results'/f'{s}_delay_metrics.csv') for s in subjects], ignore_index=True)
    delayed.to_csv(HERE/'results/all_delay_metrics.csv', index=False)
    macro = metrics[metrics.subject.isin(cohort)].groupby('procedure')[['r', 'r2', 'nrmse_train_span', 'word_r2']].mean()
    macro.to_csv(HERE/'results/cohort_macro_metrics.csv')
    delay_macro = delayed[delayed.subject.isin(cohort)].groupby(['delay_seconds', 'procedure'])[['r', 'r2', 'nrmse_train_span']].mean()
    delay_macro.to_csv(HERE/'results/cohort_delay_macro_metrics.csv')
    comparison = metrics[metrics.procedure.isin(['baseline', 'selected', 'conservative'])].pivot(index='subject', columns='procedure', values=['r', 'r2', 'rmse_adc'])
    comparison.to_csv(HERE/'results/subject_comparison.csv')
    paired = []
    all_selections = []
    fig = go.Figure()
    buttons = []
    groups = []
    for subject in subjects:
        frame = pd.read_csv(HERE/'results'/f'{subject}_belt_predictions.csv.gz')
        delay_frame = pd.read_csv(HERE/'results'/f'{subject}_delay_predictions.csv.gz')
        for held in [1, 2, 3]:
            base = frame[(frame['round'] == held)&(frame.procedure == 'baseline')]
            candidate = frame[(frame['round'] == held)&(frame.procedure == 'conservative')]
            np.testing.assert_array_equal(base.time, candidate.time)
            paired.append(dict(subject=subject, held_round=held,
                baseline_mse=float(np.mean((base.measured-base.predicted)**2)),
                candidate_mse=float(np.mean((candidate.measured.to_numpy()-candidate.predicted.to_numpy())**2))))
            start_index = len(fig.data)
            group_name = f'{subject} / held-out round {held}'
            groups.append((group_name, start_index))
            for name, values, color, width in [
                ('Measured spirometer', base.measured, '#222222', 2.4),
                ('Original reconstruction', base.predicted, '#e07a24', 1.6),
                ('New conservative reconstruction', candidate.predicted, '#1766c2', 1.7)]:
                fig.add_trace(go.Scattergl(x=base.time, y=values, name=name, mode='lines',
                    line=dict(color=color, width=width), visible=start_index == 0,
                    hovertemplate='%{x:.2f} s<br>%{y:.2f} ADC<extra>%{fullData.name}</extra>'))
            for delay, color in [(.25, '#239454'), (.5, '#8855b7')]:
                q = delay_frame[(delay_frame['round'] == held)&(delay_frame.delay_seconds == delay)&
                                (delay_frame.procedure == 'delayed_selected')]
                fig.add_trace(go.Scattergl(x=q.time, y=q.predicted,
                    name=f'Estimate with {int(delay*1000)} ms delay', mode='lines',
                    line=dict(color=color, width=1.7), visible='legendonly' if start_index == 0 else False))
        all_selections.extend(json.loads((HERE/'results'/f'{subject}_belt_selection.json').read_text()))
    for name, i in groups:
        visible = [False]*len(fig.data)
        visible[i:i+3] = [True, True, True]
        visible[i+3:i+5] = ['legendonly', 'legendonly']
        buttons.append(dict(label=name, method='update', args=[{'visible': visible},
            {'title': name+' · immediate reconstruction', 'xaxis.autorange': True, 'yaxis.autorange': True}]))
    fig.update_layout(title=groups[0][0]+' · immediate reconstruction', template='plotly_white',
        height=680, margin=dict(t=130), xaxis_title='Recorded source time (seconds)',
        yaxis_title='Inspiration-only spirometer signal (ADC counts)',
        xaxis=dict(rangeslider=dict(visible=True)), legend=dict(orientation='h', y=1.10),
        updatemenus=[dict(buttons=buttons, x=0, y=1.23, xanchor='left', yanchor='top')],
        hovermode='x unified')
    fig.write_html(HERE/'reconstruction_comparison.html', include_plotlyjs=True,
                   config=dict(scrollZoom=True, displaylogo=False))
    pd.DataFrame(paired).to_csv(HERE/'results/paired_round_errors.csv', index=False)
    (HERE/'results/all_selections.json').write_text(json.dumps(all_selections, indent=2))
    table = '| Subject | Correlation: original → new | R²: original → new | RMSE reduction |\n| --- | ---: | ---: | ---: |\n'
    improved = 0
    for subject in subjects:
        b = metrics[(metrics.subject == subject)&(metrics.procedure == 'baseline')].iloc[0]
        c = metrics[(metrics.subject == subject)&(metrics.procedure == 'conservative')].iloc[0]
        reduction = 100*(1-c.rmse_adc/b.rmse_adc)
        improved += int(reduction > 1e-8 and subject in cohort)
        table += f'| {subject} | {b.r:.3f} → {c.r:.3f} | {b.r2:.3f} → {c.r2:.3f} | {reduction:+.1f}% |\n'
    b, c = macro.loc['baseline'], macro.loc['conservative']
    cohort_table = '| Procedure | Mean subject r | Mean subject R² | Mean normalized RMSE |\n| --- | ---: | ---: | ---: |\n'
    for name in ['baseline', 'selected', 'conservative']:
        row = macro.loc[name]
        cohort_table += f'| {name} | {row.r:.3f} | {row.r2:.3f} | {100*row.nrmse_train_span:.1f}% |\n'
    dt = '| Added latency | Procedure | Mean subject r | Mean subject R² |\n| --- | --- | ---: | ---: |\n'
    for (delay, procedure), row in delay_macro.iterrows():
        dt += f'| {int(1000*delay)} ms | {procedure} | {row.r:.3f} | {row.r2:.3f} |\n'
    report = f'''# Spirometer reconstruction V2

This experiment reconstructs the recorded inspiration-only spirometer ADC waveform from the respiratory belt. It does not estimate calibrated flow in L/s, expiration, or lung volume. All immediate methods are causal. All tests hold out an entire round from the same person.

## Immediate reconstruction

The conservative training-selected candidate reduced reconstruction RMSE in {improved} of the six current cohort subjects. Historical P001 is reported separately. No working model or acquisition code was replaced.

{table}

Positive RMSE reduction means improvement; negative means worse. The table uses the conservative policy, chosen within each outer training set. Full results for every tested candidate and the unrestricted selector are retained in results/all_metrics.csv.

{cohort_table}

The six-person summary is an equal-weight average of subject metrics, excluding historical P001 and P003. Normalized RMSE uses each fold's training-target 95th-minus-5th percentile span; large values remain visible. ADC gains differ across recordings, so raw RMSE is not pooled into one cross-person number. Per-subject ADC RMSE is in the CSV files.

## What changed

The original family is reproduced with ridge alpha 1/100/10000 and the original gradient-boosted tree recipe. New candidates add multiscale belt velocity, positive/negative velocity, acceleration, moving-baseline differences and variability; standard nonlinear boosting; an inspiration-activity gate plus amplitude model; a square-root target model; extra trees; and faster first-order 10/20 Hz belt filters with a short derivative average. Fast models append these to the original history and current dynamics. There are ten predeclared immediate candidates in total, including four reference candidates. New transformations are fitted using training rounds only.

Each outer fold trains on two rounds and tests the third. Within those two training rounds, leave-one-round-out validation minimizes mean squared error to select a model. The conservative policy requires at least a 5% inner-validation MSE reduction over the training-selected original family before switching. This threshold was set before execution. No target waveform, intended word, trial position, presentation phase, or clock is a feature. Phase masks are used only to report word-period metrics. The full continuous held-out round includes rest, preview and word samples; the initial four seconds are excluded consistently for filter/history warmup.

All signal filtering is forward-only. Samples are binned to approximately 20 Hz, and each output is timestamped at its bin's final input sample. Old filters/history and new feature recipes are saved in pipeline.py and evaluate.py. The original P001 archived baseline is checked numerically in its input JSON; the archived predictions are also retained as a separate procedure. No test-target shift, amplitude rescaling, target-informed alignment or post-hoc best-lag scoring is applied.

## Explicit latency experiment

{dt}

At 250/500 ms latency the model uses belt input at acquisition time t+delay to estimate the earlier spirometer value y(t). This is a delayed estimate, not immediate prediction. Four fixed models are compared with nested training-round selection at each latency. Immediate comparison curves are cropped to the exact same target timestamps as the delayed curves. The latency values were fixed in advance, and target data from the held-out round never choose the algorithm or delay. Small differences between the immediate rows at the two delays reflect slightly different end crops.

## How to interpret the results

These are within-person, same-session development comparisons. They do not establish unseen-person performance or new-session accuracy. Thousands of neighboring samples are correlated and are not independent trials. There are only three rounds per recording. The six recordings have already been inspected in word-classification research; fresh sessions are needed to confirm reconstruction gains. P003 remains excluded under analysis_cohort.json and all raw recordings are retained. Poorly responsive belt recordings remain included in the current six-person totals.

The 5% switching margin protects against small inner-validation gains, but it cannot guarantee that a switch helps the held-out round. Correlation measures shape agreement; R² and RMSE also penalize amplitude and baseline errors. A model with negative R² is worse than a test-mean reference. All metrics are reported without calling them percentage accuracy.

Verification reloaded {verification['immediate_models_reloaded']} immediate models and {verification['delayed_models_reloaded']} delayed models and replayed {verification['prediction_samples_replayed']:,} predicted samples. Scrambling the spirometer target left all input features unchanged; changing future belt samples left earlier features unchanged. Input raw/session hashes remained unchanged, and the historical P001 reference predictions matched the archive to numerical precision.

## Inspect and reproduce

Open reconstruction_comparison.html for full-duration interactive overlays, a subject/round selector, zoom and a range slider. Click the 250/500 ms legend entries to show the delayed estimates, plotted against their original target time. Open inspect_reconstruction.ipynb for readable analysis cells. Each plotted reconstruction is held out. models/ contains the evaluated fold models and their training-round selections; these are research artifacts, not silently installed defaults. Run evaluate.py --subject SUBJECT, then evaluate_delay.py --subject SUBJECT from the original project to reproduce from local raw data. Run verify.py and report.py to validate and rebuild these deliverables. The package does not duplicate participants' raw sample CSVs.
'''
    (HERE/'RESULTS.md').write_text(report, encoding='utf-8')
    (HERE/'README.md').write_text('Spirometer reconstruction experiment, separate from working defaults. Start with RESULTS.md, inspect_reconstruction.ipynb, or reconstruction_comparison.html.\n')
    notebook = nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell(report),
        nbformat.v4.new_markdown_cell('## Load saved held-out results\nNo training runs automatically.'),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport pandas as pd\nimport plotly.graph_objects as go\nroot = Path.cwd()\nif not (root/'results/all_metrics.csv').exists():\n    root = root/'experiments/spirometer_reconstruction_v2'\nmetrics = pd.read_csv(root/'results/all_metrics.csv')\nmetrics.query(\"procedure in ['baseline','conservative','selected']\")"),
        nbformat.v4.new_markdown_cell('## Inspect any held-out round\nChange subject and held_round, then zoom or drag the slider.'),
        nbformat.v4.new_code_cell("subject = 'P001_historical'\nheld_round = 1\nframe = pd.read_csv(root/'results'/f'{subject}_belt_predictions.csv.gz')\nbase = frame.query(\"procedure == 'baseline' and round == @held_round\")\nnew = frame.query(\"procedure == 'conservative' and round == @held_round\")\nfig = go.Figure()\nfor name, y in [('Measured spirometer', base.measured), ('Original', base.predicted), ('New conservative', new.predicted)]:\n    fig.add_scattergl(x=base.time, y=y, mode='lines', name=name)\nfig.update_layout(template='plotly_white', height=550, title=f'{subject}: held-out round {held_round}',\n                  xaxis_title='Source time (s)', yaxis_title='Spirometer ADC counts', xaxis_rangeslider_visible=True)\nfig.show()"),
        nbformat.v4.new_markdown_cell('## Latency comparison\nThese estimates use 250/500 ms of additional acquisition time.'),
        nbformat.v4.new_code_cell("pd.read_csv(root/'results/cohort_delay_macro_metrics.csv')"),
        nbformat.v4.new_markdown_cell('## Exact training choices'),
        nbformat.v4.new_code_cell("import json\npd.DataFrame(json.loads((root/'results/all_selections.json').read_text()))[['subject','held_round','training_rounds','baseline','selected','conservative']]")
    ])
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            compile(cell.source, '<notebook cell>', 'exec')
    nbformat.write(notebook, HERE/'inspect_reconstruction.ipynb')
    assert len(fig.data) == 105 and len(buttons) == 21
    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}
    (HERE/'manifest.json').write_text(json.dumps(dict(version='spirometer_reconstruction_v2',
        cohort=cohort, historical_subject='P001_historical', source_sha256=source,
        immediate_candidates=10, fixed_added_latencies_s=[.25, .5], working_defaults_unchanged=True), indent=2))
    archive = ROOT/'spirometer_reconstruction_v2_results.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in HERE.rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                z.write(path, str(Path('spirometer_reconstruction_v2')/path.relative_to(HERE)))
    print(table.replace('→', '->'))
    print(cohort_table)
    print(dt)
    print(archive, archive.stat().st_size)


if __name__ == '__main__':
    run()
