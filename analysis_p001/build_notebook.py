"""Build the reproducible, executable P001 analysis notebook."""
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
cells = []
def md(text): cells.append(nbf.v4.new_markdown_cell(text.strip()))
def code(text): cells.append(nbf.v4.new_code_cell(text.strip()))

md('''# P001: signals to reconstructed spirometry and words
Run all cells to regenerate the analysis from the collected recording. Results and
figures appear directly below each stage and are also saved in `p001_notebook_results`.

**Recording:** P001, session `20261020_231037_227334`, the completed inspiration-only
hardware recording previously analyzed. This recording uses the original breathing
templates, not the revised templates. No source recording is modified.

1. Recording and raw signals
2. Filtering and feature extraction
3. Baseline machine learning with held-out rounds
4. Expanded models and the two-step reconstruction-to-word pipeline
5. Reconstruction overlays, word predictions, and confusion matrices

**Interpretation:** Spirometry is an inspiration-only signal in ADC counts, not lung
volume. Word windows are supplied by the experiment. All scores are exploratory:
one participant, one session, 24 trials. No claim of continuous-stream word decoding.
''')
code('''import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
import sys, json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from IPython.display import display, Markdown

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / 'analysis_p001' / 'run_analysis.py').exists())
sys.path.insert(0, str(ROOT / 'analysis_p001'))
import run_analysis as baseline
import try_alternatives as expanded
SESSION = ROOT / 'word_rounds_data' / 'P001' / 'session_20261020_231037_227334'
OUTPUT = ROOT / 'analysis_p001' / 'p001_notebook_results'
BASE_OUT, EXP_OUT = OUTPUT / 'baseline', OUTPUT / 'expanded'
for folder in (OUTPUT, BASE_OUT, EXP_OUT): folder.mkdir(parents=True, exist_ok=True)
baseline.SESSION = SESSION
baseline.META = json.loads((SESSION / 'session.json').read_text())
baseline.OUT, expanded.OUT = BASE_OUT, EXP_OUT
plt.rcParams.update({'figure.figsize': (13, 4), 'figure.dpi': 110,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': .2})
def show_figure(name):
    plt.gcf().savefig(OUTPUT / (name + '.png'), dpi=150, bbox_inches='tight')
    plt.show()
print('Data:', SESSION)
print('New outputs:', OUTPUT)
''')
md('''## 1. Recording overview
The raw channels are the actual measured spirometer, respiration belt, and EMG.
The stored processed spirometer is the reference target for reconstruction.
The stimulus target, word order, and timestamps are not predictive features.
''')
code('''df = pd.read_csv(SESSION / 'samples.csv', low_memory=False)
meta = baseline.META
fs = (len(df)-1) / (df.source_time_s.iloc[-1]-df.source_time_s.iloc[0])
word_ranges = [r for r in meta['ranges'] if r['phase']=='word']
display(pd.DataFrame([{'Participant': 'P001', 'Status': meta['status'],
    'Samples': len(df), 'Sampling rate (Hz)': round(fs, 3),
    'Duration (s)': round(df.source_time_s.iloc[-1]-df.source_time_s.iloc[0], 2),
    'Word presentations': len(word_ranges), 'Rounds': 3, 'Words': 8}]))
display(pd.DataFrame(word_ranges)[['round','position','word','template_id',
                                  'start_source_s','end_source_s']])
first = next(r for r in word_ranges if r['round']==1)
t0 = first['start_source_s']
view = df[(df.source_time_s>=t0) & (df.source_time_s<t0+30)]
fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
for ax, column, label in zip(axes,
        ['spiro_raw','spiro_signal','resp_belt','emg'],
        ['Raw spirometer (ADC)','Recorded processed spirometer (ADC)',
         'Raw respiration belt (ADC)','Raw EMG (ADC)']):
    ax.plot(view.source_time_s-t0, view[column], lw=.65)
    ax.set_ylabel(label)
axes[-1].set_xlabel('Seconds from first word')
fig.suptitle('P001: first 30 seconds of word recordings')
fig.tight_layout()
show_figure('01_raw_signals')
''')
md('''## 2. Signal processing
Filters are causal and start independently within each round. The belt pipeline
uses a 5 Hz low-pass, a 0.03 Hz high-pass, a smoothed derivative, and trailing
standard deviation. EMG uses a 20–450 Hz band-pass plus RMS envelopes.
The 100 ms log-RMS shown below is one of the actual model features.
''')
code('''ranges1 = [r for r in meta['ranges'] if r.get('round')==1]
start1, end1 = min(r['start_source_s'] for r in ranges1), max(r['end_source_s'] for r in ranges1)
round1 = df[(df.source_time_s>=start1) & (df.source_time_s<end1)]
tx = round1.source_time_s.to_numpy()
belt_raw, emg_raw = round1.resp_belt.to_numpy(), round1.emg.to_numpy()
belt_low = baseline.causal_filter(belt_raw, fs, 5, 'lowpass')
belt_hp = baseline.causal_filter(belt_low, fs, .03, 'highpass', 2)
belt_d = baseline.trailing_mean(np.r_[0, np.diff(belt_low)]*fs, max(1, round(fs*.05)))
emg_bp = baseline.causal_filter(emg_raw, fs, [20,450], 'bandpass', 4)
emg_rms = np.sqrt(np.maximum(baseline.trailing_mean(emg_bp**2, round(fs*.1)), 0))
mask = (tx>=t0) & (tx<t0+30)
fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
axes[0].plot(tx[mask]-t0, belt_raw[mask], alpha=.55, label='Raw belt')
axes[0].plot(tx[mask]-t0, belt_low[mask], label='5 Hz low-pass'); axes[0].legend()
axes[0].set_ylabel('Belt (ADC)')
axes[1].plot(tx[mask]-t0, belt_hp[mask], label='Drift-corrected belt'); axes[1].legend()
axes[1].set_ylabel('Belt (ADC)')
axes[2].plot(tx[mask]-t0, emg_bp[mask], lw=.55); axes[2].set_ylabel('Band-pass EMG (ADC)')
axes[3].plot(tx[mask]-t0, np.log1p(emg_rms[mask])); axes[3].set_ylabel('EMG log(1 + RMS)')
axes[-1].set_xlabel('Seconds from first word'); fig.tight_layout()
show_figure('02_processing')
''')
md('''## 3. Extract the model features
The regression uses 20 Hz summaries and current/past feature values at
0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, and 3 seconds.
Word classification uses 32 normalized shape samples plus amplitude statistics.
The dots below are the exact shape samples passed into the original classifier.
Peak markers are an additional visual diagnostic; they are not features in that
original classifier. Peak counts/positions are used by some expanded candidates.
''')
code('''rounds, trials, measured_fs = baseline.preprocess()
feature_info = pd.DataFrame([{'Inputs': name, 'Regression features per sample': rounds[0]['X'][i].shape[1],
    'Classification features per trial': len(trials[0]['features'][i]),
    'Word trials': len(trials)} for i,name in enumerate(baseline.MODALITIES)])
display(feature_info)
trial = trials[0]
shape = trial['series'][0]*np.sqrt(2)
sample_times = np.linspace(0, first['end_source_s']-first['start_source_s'], 32)
fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
for j, label in enumerate(['Normalized drift-corrected belt', 'Normalized belt derivative']):
    axes[j].plot(sample_times, shape[:,j], '-o', ms=4, label='32 classifier feature samples')
    peaks,_ = signal.find_peaks(shape[:,j], prominence=.6, distance=2)
    axes[j].scatter(sample_times[peaks], shape[peaks,j], marker='x', s=80,
                    color='tab:red', label='Diagnostic local peaks')
    axes[j].set_ylabel(label); axes[j].legend(loc='upper right')
axes[-1].set_xlabel('Seconds within known word window')
fig.suptitle(f"Feature extraction example: Round 1, {trial['word']}"); fig.tight_layout()
show_figure('03_feature_samples')
display(pd.DataFrame({'Time within trial (s)':sample_times,
    'Belt shape feature':shape[:,0], 'Derivative shape feature':shape[:,1]}).head(12))
''')
md('''## 4. Run baseline reconstruction and word recognition
Each complete round is held out in turn. Model selection and standardization use
only the training rounds. The classifier observes the complete known word window.
The permutation test reruns selection for 5,000 within-round label permutations.
''')
code('''started = time.perf_counter()
reg_metrics, reg_folds = baseline.reconstruction(rounds)
word_metrics, word_folds, confusion = baseline.classification(trials, permutations=5000)
reg_table, word_table = pd.DataFrame(reg_metrics), pd.DataFrame(word_metrics)
display(Markdown('### Baseline reconstruction'))
display(reg_table.round(4))
display(Markdown('### Baseline word recognition'))
display(word_table.round(4))
print(f'Baseline fitting and evaluation: {time.perf_counter()-started:.1f} s')
''')
md('''## 5. Run the expanded model comparison
This reruns the expanded candidate search, including direct word classifiers and
the two-step sensors → reconstructed spirometry → word pipeline. Model selection
occurs inside held-out-round folds. Separate candidate rankings are post-hoc and
must not be presented as independently validated accuracy.
''')
code('''started = time.perf_counter()
expanded_trials = expanded.prepare_trials()
assert [(r['round'],r['word']) for r in trials] == [(r['round'],r['word']) for r in expanded_trials]
expanded_reg, expanded_reg_folds = expanded.run_reg(rounds)
expanded_words, expanded_folds, candidate_count = expanded.run_class(rounds, trials, expanded_trials)
display(Markdown('### Expanded reconstruction'))
display(pd.DataFrame(expanded_reg).round(4))
display(Markdown('### Expanded word prediction: selection inside training rounds'))
display(pd.DataFrame(expanded_words).drop(columns='confusion').round(4))
display(Markdown('### Models and features selected for each held-out round'))
display(pd.DataFrame(expanded_folds))
print(f'Expanded comparison: {candidate_count} candidates; {time.perf_counter()-started:.1f} s')
''')
md('''## 6. Reconstructed versus actual spirometer
The first 45 evaluation seconds of held-out Round 3 are shown, not a segment chosen
for a good match. Training uses the other rounds. Correlation is not percent accuracy.
''')
code('''pred = pd.read_csv(BASE_OUT/'reconstruction_heldout_predictions.csv')
fig, axes = plt.subplots(3,1,figsize=(13,9),sharex=True,sharey=True)
for ax, name in zip(axes, baseline.MODALITIES):
    p = pred[(pred.inputs==name)&(pred.test_round==3)]
    origin = p.source_time_s.min(); p = p[p.source_time_s<origin+45]
    ax.plot(p.source_time_s-origin,p.spirometer,label='Actual spirometer',color='black',lw=1.5)
    ax.plot(p.source_time_s-origin,p.prediction,label='Reconstructed',alpha=.85,lw=1.3)
    scores = next(r for r in reg_folds if r['inputs']==name and r['test_round']==3)
    ax.set_title(f"{name}: r={scores['r']:.3f}, R²={scores['r2']:.3f}",loc='left')
    ax.set_ylabel('Inspiration (ADC)'); ax.legend()
axes[-1].set_xlabel('Seconds within held-out evaluation window'); fig.tight_layout()
show_figure('04_reconstruction_vs_actual')
''')
md('''## 7. Model performance and word predictions
The first table is the expanded procedure's belt-only actual/predicted word list.
The confusion matrix uses the same predictions. The diagonal contains correct words.
''')
code('''predicted_words = pd.read_csv(EXP_OUT/'word_predictions.csv')
belt_words = predicted_words[predicted_words.inputs=='Respiratory belt']
display(belt_words[['round','position','actual','predicted','correct']].reset_index(drop=True))
fig, axes = plt.subplots(1,2,figsize=(13,4.5))
names = baseline.MODALITIES
axes[0].bar(names,[r['r2'] for r in reg_metrics]); axes[0].axhline(0,color='black',lw=.7)
axes[0].set_ylabel('Held-out R²'); axes[0].set_title('Baseline reconstruction')
axes[1].bar(names,[next(r['accuracy_percent'] for r in expanded_words if r['inputs']==n) for n in names])
axes[1].axhline(12.5,color='red',ls='--',label='Chance: 12.5%')
axes[1].set_ylim(0,100); axes[1].set_ylabel('Correct word predictions (%)')
axes[1].set_title('Expanded word-recognition procedure'); axes[1].legend()
fig.tight_layout(); show_figure('05_model_comparison')
cm = np.array(next(r['confusion'] for r in expanded_words if r['inputs']=='Respiratory belt'))
fig, ax = plt.subplots(figsize=(8,7))
im=ax.imshow(cm,cmap='Blues',vmin=0,vmax=3)
for i in range(8):
    for j in range(8): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>=2 else 'black')
ax.set_xticks(range(8),baseline.WORDS,rotation=45,ha='right'); ax.set_yticks(range(8),baseline.WORDS)
ax.set_xlabel('Predicted word'); ax.set_ylabel('Actual word'); ax.grid(False)
ax.set_title('Expanded belt-only procedure: held-out word predictions')
fig.colorbar(im,ax=ax,label='Trials'); fig.tight_layout(); show_figure('06_word_confusion')
''')
md('''## 8. Exploratory candidate rankings and exported results
Selecting the highest row after inspecting the held-out scores adds selection bias.
The frozen candidate must be tested on a new untouched session. It was trained using
the original templates and should not be assumed valid for the revised patterns.
''')
code('''catalog = pd.read_csv(EXP_OUT/'exploratory_candidate_scores.csv')
display(Markdown('### Top fixed candidates, ranked post-hoc'))
display(catalog.head(12))
display(Markdown('### Two-step reconstruction-to-word candidates, ranked post-hoc'))
display(catalog[catalog.features.str.endswith('|reconstructed_spiro')])
summary = dict(participant='P001', session=SESSION.name, baseline_reconstruction=reg_metrics,
    baseline_word_prediction=word_metrics, expanded_reconstruction=expanded_reg,
    expanded_word_prediction=expanded_words, candidate_count=candidate_count,
    interpretation='Exploratory within-session, whole-round validation. Known word windows; original templates; inspiration-only ADC reference.')
(OUTPUT/'notebook_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
display(pd.DataFrame([{'Output':str(p.relative_to(OUTPUT)), 'Bytes':p.stat().st_size}
    for p in sorted(OUTPUT.rglob('*')) if p.is_file() and p.suffix in ('.csv','.png','.json','.joblib')]))
print('All analysis cells finished. Figures, tables, held-out predictions, and frozen candidate saved to:',OUTPUT)
''')
nb=nbf.v4.new_notebook(cells=cells,metadata={
    'kernelspec':{'display_name':'Python (Anaconda)','language':'python','name':'python3'},
    'language_info':{'name':'python','version':'3.12'},
})
path=HERE/'P001_signal_to_words.ipynb'
nbf.write(nb,path)
print(path)
