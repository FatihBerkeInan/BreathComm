"""Two matched-scale template comparisons, using a fixed held-out round."""
from pathlib import Path
import json, zipfile
import offline_guard
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE/'template_comparison_P006'
OUT.mkdir(exist_ok=True)
metrics = pd.read_csv(HERE/'results/all_delay_metrics.csv')
eligible = metrics[metrics.procedure == 'delayed_selected']
best = eligible.loc[eligible.r2.idxmax()]
assert best.subject == 'P006__final_' and best.delay_seconds == .5
subject, held, delay = best.subject, 1, float(best.delay_seconds)
meta_path = next((ROOT/'word_rounds_data_new/word_rounds_data'/subject).glob('session_*/session.json'))
meta = json.loads(meta_path.read_text())
frame = pd.read_csv(HERE/'results'/f'{subject}_delay_predictions.csv.gz')
q = frame[(frame['round'] == held)&(frame.procedure == 'delayed_selected')&
          (frame.delay_seconds == delay)].copy()
windows = sorted([r for r in meta['ranges'] if r.get('round') == held and r.get('phase') == 'word'],
                 key=lambda r: r['start_source_s'])
origin = windows[0]['start_source_s']
q = q[q.time >= origin].copy()
x = q.time.to_numpy()-origin
target_t = np.arange(origin, q.time.max(), .01)
target_y = np.full(len(target_t), np.nan)
for window in windows:
    mask = (target_t >= window['start_source_s'])&(target_t < window['end_source_s'])
    local = target_t[mask]-window['start_source_s']
    values = np.zeros(mask.sum())
    for breath in meta['templates'][window['word']]['breaths']:
        active = (local >= breath['start'])&(local < breath['start']+breath['inspiration_s'])
        phase = (local[active]-breath['start'])/breath['inspiration_s']
        values[active] = breath['amplitude']*np.sin(np.pi*phase)**2
    target_y[mask] = values
maximum = 1.15*max(np.nanmax(target_y), q.measured.max(), q.predicted.max())
for kind, column, color, title in [
    ('original', 'measured', '#202d3a', 'Template + original spirometer'),
    ('reconstructed', 'predicted', '#176dc0', 'Template + reconstructed spirometer')]:
    fig, ax = plt.subplots(figsize=(15,4.4))
    ax.plot(target_t-origin, target_y, color='#df8224', lw=2, ls='--', label='Prescribed template', zorder=2)
    label = 'Original measured spirometer' if kind == 'original' else 'Reconstructed spirometer (500 ms delay)'
    ax.plot(x, q[column], color=color, lw=1.65, label=label, zorder=3)
    for i, window in enumerate(windows):
        a, b = window['start_source_s']-origin, window['end_source_s']-origin
        ax.axvspan(a, b, color='#e9eff5', alpha=.45 if i%2 == 0 else .15, zorder=0)
        ax.text((a+b)/2, maximum*.96, window['word'], ha='center', va='top', fontsize=9, color='#526273')
    ax.set(xlim=(0,x.max()), ylim=(0,maximum), xlabel='Time since first word begins (seconds)',
           ylabel='Inspiration-only spirometer signal (ADC counts)')
    ax.grid(axis='y', alpha=.17)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(.5,1.18), ncol=2, frameon=False, fontsize=10)
    fig.suptitle(title, x=.065, ha='left', fontsize=19, fontweight='bold')
    fig.text(.065,.87,'Subject 6 | Held-out round 1 | Identical time and amplitude scales in both graphs',
             color='#526273', fontsize=10)
    fig.text(.065,.025,'Template uses the saved calibration and scheduled timing. Signals are shown at 20 Hz; no amplitude normalization or post-hoc alignment.',
             color='#526273', fontsize=9)
    fig.subplots_adjust(left=.065,right=.985,bottom=.17,top=.75)
    fig.savefig(OUT/f'P006_template_and_{kind}_spirometer.png',dpi=180,facecolor='white')
    plt.close(fig)
q.assign(seconds_since_first_word=x).to_csv(OUT/'held_out_signals.csv',index=False)
pd.DataFrame(dict(seconds_since_first_word=target_t-origin,template_adc=target_y)).to_csv(OUT/'scheduled_template.csv',index=False)
interactive = make_subplots(rows=2,cols=1,shared_xaxes=True,
    subplot_titles=['Template + original spirometer','Template + reconstructed spirometer (500 ms delay)'],vertical_spacing=.13)
for row, column, color in [(1,'measured','#202d3a'),(2,'predicted','#176dc0')]:
    interactive.add_trace(go.Scattergl(x=target_t-origin,y=target_y,name='Prescribed template',
        line=dict(color='#df8224',dash='dash',width=2),legendgroup='template',showlegend=row==1),row=row,col=1)
    interactive.add_trace(go.Scattergl(x=x,y=q[column],name='Original spirometer' if row==1 else 'Reconstructed (500 ms delay)',
        line=dict(color=color,width=1.8)),row=row,col=1)
interactive.update_yaxes(range=[0,maximum],title_text='ADC counts')
interactive.update_xaxes(range=[0,x.max()])
interactive.update_xaxes(title_text='Time since first word begins (s)',row=2,col=1)
interactive.update_layout(height=850,template='plotly_white',title='Subject 6, held-out round 1',
    legend=dict(orientation='h',y=1.08),margin=dict(t=135),hovermode='x unified')
interactive.write_html(OUT/'P006_template_comparison.html',include_plotlyjs=True,config=dict(scrollZoom=True,displaylogo=False))
note = dict(subject=subject,held_out_round=held,added_acquisition_delay_s=delay,
    selection='Highest subject-level held-out R2 among evaluated delayed reconstructions; round 1 fixed for illustration.',
    subject_all_rounds_r=float(best.r),subject_all_rounds_r2=float(best.r2),
    template='Saved prescribed calibration amplitude and scheduled word starts; sin(pi*phase)^2 inspiration pulses.',
    scaling='ADC units, common axes, no fitted template amplitude, no post-hoc lag adjustment.',
    measured_signal='Original recorded spirometer, averaged into approximately 20 Hz bins, matching reconstruction evaluation.',
    reconstruction='500 ms delayed estimate plotted at the earlier target time, trained on rounds 2 and 3.',
    template_is_not_a_reconstruction_input=True)
(OUT/'comparison_details.json').write_text(json.dumps(note,indent=2))
archive = ROOT/'P006_template_spirometer_comparison.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in OUT.iterdir():
        z.write(p,p.name)
    z.write(Path(__file__),Path(__file__).name)
print(archive)
print(OUT)
