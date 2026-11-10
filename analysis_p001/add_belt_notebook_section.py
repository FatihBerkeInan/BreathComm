"""Add a self-contained belt-only report to the existing notebook; preserve old cells."""
import base64
import contextlib
import io
from pathlib import Path
import shutil
import nbformat
import pandas as pd
from IPython.display import Image

ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'analysis_p001'/'P001_signal_to_words.ipynb'
nb=nbformat.read(path,as_version=4)
shutil.copy2(path,ROOT/'tmp'/'P001_before_belt_features.ipynb')
new=[]
def md(source): new.append(nbformat.v4.new_markdown_cell(source.strip()))
def code(source): new.append(nbformat.v4.new_code_cell(source.strip()))

md('''# Latest analysis: respiratory belt features and feature elimination
This section uses **respiratory belt only**. The earlier EMG and reconstruction
analysis is preserved below, but no EMG or spirometer signal is loaded by the new
feature-selection pipeline.

We extracted **188 candidate features** describing three detected belt movements:
durations, amplitudes, inactive gaps, initial/final rates of change, maximum slopes,
areas, widths, amplitude/duration ratios, variation, spectrum, and autocorrelation.

**Method:** Extra Trees classifier with recursive feature elimination and
cross-validation (RFECV). Every outer test fold holds out an entire round. Inner
validation uses only the two training rounds to choose how many features to retain;
scaling and feature elimination are refitted inside each split. Final all-data
feature selection is for a future test candidate, not a new accuracy estimate.

The analysis has already been run from the original P001 recording. The cells below
display those new results. Change `RERUN_BELT_ANALYSIS` to `True` to regenerate them.
This section can run independently of every older notebook cell.

**Limitations:** one previously examined session, 24 trials, original templates,
known word boundaries. Belt onset/offset and inactivity are signal proxies, not
validated airflow inspiration/expiration/hold measurements. Missing breaths are
flagged, never forced to exist. A first-pass detector audit led to a noise-based
threshold and relative features; those initial results are retained separately.

[Scikit-learn RFECV documentation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.RFECV.html)
''')
code('''from pathlib import Path
import sys, json
import pandas as pd
from IPython.display import display, Image

belt_root = next(p for p in [Path.cwd(), *Path.cwd().parents]
    if (p/'analysis_p001'/'belt_feature_analysis.py').exists())
sys.path.insert(0,str(belt_root/'analysis_p001'))
belt_out = belt_root/'analysis_p001'/'belt_feature_results'
belt_session = belt_root/'word_rounds_data'/'P001'/'session_20261020_231037_227334'
RERUN_BELT_ANALYSIS = False
if RERUN_BELT_ANALYSIS:
    from belt_feature_analysis import run_pipeline
    belt_result = run_pipeline(belt_session,belt_out)
else:
    belt_result = json.loads((belt_out/'results.json').read_text())
print('Subject:',belt_result['subject'],'| Trials:',belt_result['n_trials'])
print('Candidate features:',belt_result['n_features'])
print('EMG used:',belt_result['emg_used'],'| Spirometer used:',belt_result['spirometer_used'])
print('Results:',belt_out)
''')
md('''## Extracted features and detection quality
Calibration normalization uses the independent normal-breathing calibration segment.
Relative-to-maximum features and ranks additionally describe the within-word pattern
despite changes in overall effort. Only the three most prominent detected peaks
are described, in chronological order. Extra/missing movements are recorded in
quality/count features. Zero-filled missing event features have explicit flags.

Onsets and offsets use 20% excursion crossings. Widths use half-height crossings.
Slopes include the initial/final quarter of rising and falling segments. Areas are
above the line joining the local troughs. A flat or low-motion belt period is not
automatically a breath hold.''')
code('''belt_features = pd.read_csv(belt_out/'belt_trial_features.csv')
belt_dictionary = pd.read_csv(belt_out/'feature_dictionary.csv')
display(belt_dictionary.groupby('group').size().rename('Number of features').reset_index())
display(belt_features[['round','word','detected_peak_count','described_breath_count',
    'complete_breath_count','breath1_amplitude_cal','breath2_amplitude_cal',
    'breath3_amplitude_cal','pair1_inactive_gap_s','pair2_inactive_gap_s']].round(3))
print('Complete feature matrix:',belt_out/'belt_trial_features.csv')
print('Feature definitions:',belt_out/'feature_dictionary.csv')
''')
code("display(Image(filename=str(belt_out/'belt_feature_detection.png')))")
md('''## Whole-round held-out model comparison
All four methods predict the same 24 word windows. The waveform comparator is a
fixed Ridge classifier on the original 68 belt waveform features. The earlier
45.8% result used nested selection among several classifiers, so its procedure
differs from this fixed comparator. Chance for eight words is 12.5%.

The full and reduced Extra Trees classifiers use the same fixed tree settings;
their comparison isolates the effect of feature elimination.''')
code('''belt_metrics = pd.read_csv(belt_out/'model_metrics.csv')
display(belt_metrics.round(2))
display(pd.read_csv(belt_out/'results_by_round.csv'))
display(Image(filename=str(belt_out/'belt_model_comparison.png')))
''')
md('''## Feature reduction and stability
The curve shows **inner training-round validation**, not test-round scores used
to choose the feature count. Selected counts differed across outer folds. The
stability chart counts how often each feature was retained across those training
sets; correlated features can substitute for one another.

Feature selection did **not** improve held-out accuracy in this run. The final
all-24-trial fit retained 143 features, while outer training fits retained 18, 5,
and 5. This disagreement is evidence of unstable selection with the current small
dataset, not evidence that we have identified an optimal set of biomarkers.''')
code('''display(Image(filename=str(belt_out/'feature_elimination_curve.png')))
display(Image(filename=str(belt_out/'feature_selection_stability.png')))
belt_stability = pd.read_csv(belt_out/'feature_stability.csv')
display(belt_stability[belt_stability.selected_outer_folds>0].reset_index(drop=True))
print('Features in final all-data fit:',belt_result['final_fit_feature_count'])
print('Full selected-feature list:',belt_out/'feature_stability.csv')
''')
md('''## Word-by-word predictions and confusion matrix
These are the RFECV pipeline's held-out predictions, not predictions from fitting
and testing on the same 24 presentations.''')
code('''belt_predictions = pd.read_csv(belt_out/'heldout_word_predictions.csv')
display(belt_predictions[belt_predictions.method=='RFECV respiratory features, Extra Trees']
    [['round','position','actual','predicted','correct']].reset_index(drop=True))
display(Image(filename=str(belt_out/'belt_rfecv_confusion.png')))
''')
md('''## Detection audit for every trial
This view is included so missed, clipped, or inconsistent belt movements remain
visible. It contains no manual correction and does not impose template timings.''')
code("display(Image(filename=str(belt_out/'all_trial_detection_audit.png')))")
md('''## What the current experiment supports
The broad respiratory feature set and RFECV are now implemented and reproducible.
They did not outperform the waveform comparator in this session. Third-breath
rise time was selected in two of three outer training folds; other features
were selected in at most one. This is insufficient to call any subset reliably
best. More repeats and an untouched session are needed to test the frozen method.

The initial detector/linear-selector run remains in `belt_feature_results_initial`.
The new analysis module is `analysis_p001/belt_feature_analysis.py`.

---
# Earlier analysis, preserved
The following cells retain the original reconstruction and mixed-modality work.
They are not required to run the belt-only section above.''')

# These report cells genuinely execute locally; expensive fits were completed by
# belt_feature_analysis.py. Default notebook mode transparently reads those files.
namespace={'__name__':'__main__'}
count=max((c.get('execution_count') or 0 for c in nb.cells),default=0)
for cell in new:
    cell.metadata['tags']=['belt_feature_analysis']
    if cell.cell_type!='code':continue
    count+=1;outputs=[]
    def display(value):
        if isinstance(value,pd.DataFrame):
            data={'text/html':value.to_html(index=False),'text/plain':value.to_string(index=False)}
        elif isinstance(value,Image):
            data={'image/png':base64.b64encode(value.data).decode(),'text/plain':'Belt feature analysis figure'}
        else:data={'text/plain':str(value)}
        outputs.append(nbformat.v4.new_output('display_data',data=data))
    namespace['display']=display
    # The first cell imports IPython.display.display; use the same capture function
    # after running setup, before any display calls in subsequent cells.
    buffer=io.StringIO()
    with contextlib.redirect_stdout(buffer):
        exec(compile(cell.source,'<belt-report-cell>','exec'),namespace)
    namespace['display']=display
    if buffer.getvalue():outputs.append(nbformat.v4.new_output('stream',name='stdout',text=buffer.getvalue()))
    cell.outputs=outputs;cell.execution_count=count
nb.cells=new+[c for c in nb.cells if 'belt_feature_analysis' not in c.metadata.get('tags',[])]
nb.metadata['belt_feature_analysis']={'session':'session_20261020_231037_227334',
    'features':188,'predictors':'respiratory belt only','analysis_completed':True,
    'report_cells_executed':True,'new_emg_analysis':False}
nbformat.validate(nb)
nbformat.write(nb,path)
print('Updated existing notebook:',path)
print('Added belt report cells:',len(new))
