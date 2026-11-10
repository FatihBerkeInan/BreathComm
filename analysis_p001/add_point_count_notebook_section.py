"""Prepend the completed controlled point-count experiment, preserving prior work."""
import base64
import contextlib
import io
from pathlib import Path
import nbformat
import pandas as pd
from IPython.display import Image

root=Path(__file__).resolve().parents[1]
path=root/'analysis_p001'/'P001_signal_to_words.ipynb'
nb=nbformat.read(path,as_version=4)
cells=[]
def md(source):cells.append(nbformat.v4.new_markdown_cell(source.strip()))
def code(source):cells.append(nbformat.v4.new_code_cell(source.strip()))

md('''# Latest experiment: does the number of waveform points improve word prediction?
**Result: no improvement in this recording.** We compared **8, 16, 24, 32, 48,
64, and 96 points per channel**, using respiratory belt only. The original
32-point classifier-selection procedure was reproduced exactly: all 24 predictions
matched the original saved predictions.

Both channels remain the drift-corrected belt signal and its smoothed derivative.
The causal filters, 20 Hz binning, within-window normalization, four amplitude
statistics, source recording, and word windows remain the same. Feature vectors
contain `2 × point count + 4` values. Changing these interpolation points does not
change the recording's acquisition rate or the 20 Hz preprocessing rate.

Two comparisons are reported: a fixed Ridge classifier (alpha=10), and the same
training-only classifier selection used by the original procedure. Its DTW
alignment window retains the same relative time fraction (6/32 of the word).

Point counts are also selected **inside training folds**, with complete rounds
held out for testing. Ties favor fewer points. Picking the highest fixed-count
test score after looking at the table is post-hoc; it is not the nested result.

This is an exploratory test on the same previously inspected P001 session with
only 24 word presentations and the original templates. No new-session or new-person
improvement is established. All earlier belt-feature and EMG work is preserved below.
''')
code('''from pathlib import Path
import sys, json
import pandas as pd
from IPython.display import display, Image

points_root=next(p for p in [Path.cwd(),*Path.cwd().parents]
    if (p/'analysis_p001'/'point_count_analysis.py').exists())
sys.path.insert(0,str(points_root/'analysis_p001'))
points_out=points_root/'analysis_p001'/'point_count_results'
RERUN_POINT_COMPARISON=False
if RERUN_POINT_COMPARISON:
    from point_count_analysis import run_analysis
    points_result=run_analysis(output=points_out)
else:
    points_result=json.loads((points_out/'results.json').read_text())
print('Subject:',points_result['subject'],'| Trials:',points_result['n_trials'])
print('Point counts:',points_result['points'])
print('This section displays the freshly completed experiment; set the rerun flag to True to repeat fitting.')
''')
md('''## Fixed point-count comparison
The fixed Ridge column changes only representation resolution for one fixed
classifier. The selected-classifier column applies the identical inner classifier
search at each point count. **32 and 48 tie in the latter column; no point count
beats the original 32-point result.**''')
code('''points_table=pd.read_csv(points_out/'point_count_comparison.csv')
display(points_table[['points_per_channel','total_features','fixed_ridge_correct',
    'fixed_ridge_accuracy_percent','selected_classifier_correct',
    'selected_classifier_accuracy_percent']].round(2))
display(Image(filename=str(points_out/'point_count_accuracy.png')))
''')
md('''## Point-count selection using only the training rounds
These rows are the appropriate comparisons when point count is treated as a
hyperparameter. Each procedure lost one correct prediction relative to its own
32-point comparator: fixed Ridge went from 10/24 to 9/24, and joint classifier/point
selection went from 11/24 to 10/24. There is no observed improvement to validate.

The exact paired sign-flip calculation groups changes by round. With only three
rounds it has eight possible outcomes, so its p-value is extremely coarse and
cannot establish generalization.''')
code('''display(pd.read_csv(points_out/'nested_comparison.csv').round(3))
points_choices=pd.read_csv(points_out/'training_selections.csv')
display(points_choices[points_choices.procedure.str.startswith('training_selected')]
    .reset_index(drop=True))
''')
md('''## What changes visually when the point count changes?
The same observed belt waveform is shown below at each resolution. These are
equally spaced shape samples, not peak/onset landmarks.''')
code("display(Image(filename=str(points_out/'point_count_sampling_example.png')))")
md('''## Conclusion
Retain **32 points per signal channel** as the current default. Increasing to 48
did not improve the original procedure, and larger resolutions performed worse.
The comparison does not establish that 32 is universally optimal; it supports
keeping the existing setting for now. No live-app setting or existing model was
replaced by this experiment.

Reproducible implementation: `analysis_p001/point_count_analysis.py`.
All held-out predictions, inner validation scores, and fold selections are saved
in `analysis_p001/point_count_results`.

---
''')

namespace={'__name__':'__main__'}
count=max((c.get('execution_count') or 0 for c in nb.cells),default=0)
for cell in cells:
    cell.metadata['tags']=['point_count_analysis']
    if cell.cell_type!='code':continue
    count+=1;outputs=[]
    def display(value):
        if isinstance(value,pd.DataFrame):
            data={'text/html':value.to_html(index=False),'text/plain':value.to_string(index=False)}
        elif isinstance(value,Image):
            data={'image/png':base64.b64encode(value.data).decode(),'text/plain':'Point-count experiment figure'}
        else:data={'text/plain':str(value)}
        outputs.append(nbformat.v4.new_output('display_data',data=data))
    namespace['display']=display
    buffer=io.StringIO()
    with contextlib.redirect_stdout(buffer):exec(compile(cell.source,'<point-count-report>','exec'),namespace)
    namespace['display']=display
    if buffer.getvalue():outputs.append(nbformat.v4.new_output('stream',name='stdout',text=buffer.getvalue()))
    cell.execution_count=count;cell.outputs=outputs
nb.cells=cells+[c for c in nb.cells if 'point_count_analysis' not in c.metadata.get('tags',[])]
nb.metadata['point_count_analysis']={'completed':True,'n_trials':24,'points':[8,16,24,32,48,64,96],
    'conclusion':'No observed improvement; retain 32-point default','emg_used':False}
nbformat.validate(nb);nbformat.write(nb,path)
print('Updated:',path)
