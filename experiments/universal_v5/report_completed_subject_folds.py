"""Publish complete unseen-person folds without claiming interrupted work finished."""
from pathlib import Path
import json,zipfile,hashlib
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def run():
    checkpoint=pd.read_csv(HERE/'results/structured_predictions.csv');frame=checkpoint[checkpoint.protocol=='unseen_subject'].copy();frame['family']='structured'
    expected=set(json.loads((HERE/'cohort.json').read_text())['included_subjects'])
    assert set(frame.subject)==expected and 'P003' not in set(frame.subject)
    for mode in ['belt','emg','combined']:
        part=frame[frame['mode']==mode];assert len(part)==144;assert part[['subject','round','position']].drop_duplicates().shape[0]==144;assert part.groupby('subject').size().eq(24).all()
    frame.to_csv(HERE/'results/structured_unseen_predictions.csv',index=False)
    for group,name in [(['mode'],'structured_unseen_accuracy.csv'),(['subject','mode'],'structured_unseen_accuracy_by_subject.csv')]:
        s=frame.groupby(group).correct.agg(['sum','size']);s['accuracy_percent']=100*s['sum']/s['size'];s.to_csv(HERE/'results'/name)
    old=pd.read_csv(HERE/'results/predictions.csv');old=old[(old.protocol=='unseen_subject')&old['mode'].isin(['belt','emg','combined'])]
    table='| Input | Previous pattern classifier | Shared breath decoder |\n| --- | ---: | ---: |\n'
    for mode in ['belt','emg','combined']:
        a=old[old['mode']==mode];b=frame[frame['mode']==mode]
        table+=f'| {mode} | {100*a.correct.mean():.1f}% ({int(a.correct.sum())}/144) | {100*b.correct.mean():.1f}% ({int(b.correct.sum())}/144) |\n'
    by=frame.groupby(['subject','mode']).correct.sum().unstack();per='| Subject | Belt | EMG | Belt + EMG |\n| --- | ---: | ---: | ---: |\n'
    for subject,row in by.iterrows():per+=f'| {subject} | {int(row.belt)}/24 ({row.belt/24*100:.1f}%) | {int(row.emg)}/24 ({row.emg/24*100:.1f}%) | {int(row.combined)}/24 ({row.combined/24*100:.1f}%) |\n'
    # Record paired changes, not only net accuracy differences.
    paired=old.merge(frame,on=['subject','round','position','mode'],suffixes=('_old','_breath'))
    changes=[]
    for mode,q in paired.groupby('mode'):
        changes.append(dict(mode=mode,corrected=int((~q.correct_old&q.correct_breath).sum()),regressed=int((q.correct_old&~q.correct_breath).sum())))
    (HERE/'results/structured_paired_changes.json').write_text(json.dumps(changes,indent=2))
    report='''# Universal V5.1: complete new-subject breath-decoder results

All six leave-one-subject-out test folds finished and are preserved in results/structured_unseen_predictions.csv. Each input has 144 unique predictions, 24 for each held-out person. P003 remains collected, retained and excluded under analysis_cohort.json because the respiratory belt stayed near 270 counts for most word samples (93.3% between 250 and 290), not confirmed ADC clipping.

'''+table+'''
'''+per+'''
## What was learned

For each outer fold, train on five people and test on the sixth. The decoder detects sensor-only breath candidates, uses shared supervised classifiers for depth and duration, then combines category probabilities with gaps and onset/peak intervals across candidate triples to score all eight configured words. Signals and timing are normalized within a word window. Regularized logistic versus ExtraTrees and timing weights 0, 0.5, 2 or 8 are chosen by leave-person-out validation inside the training people. The test person's labeled word trials are never used to fit scalers, classifiers or timing regression. The saved predictions record selected kind and timing weight for each outer fold.

Compared with earlier shared waveform/event features, belt gains 28 correct words and combined gains 26. EMG alone gains one and remains close to eight-word chance (12.5%). This is a useful developmental signal for the individual-breath approach, not a confirmed product accuracy estimate.

## Important difference from the earlier classifier

The breath decoder receives ALL EIGHT candidate templates for the held-out person, never the actual word or its single correct template. Those candidate timings were generated from that person's spirometer baseline calibration. No spirometer waveform is an input feature, but calibration-derived configuration is an indirect dependency. This is transfer without labeled word training, NOT transfer without calibration.

The previous shared pattern classifier needs only the configured word-to-pattern mapping. Random word assignments differ across participants, so a common factory codebook or explicit mapping remains necessary. These two methods do not have identical setup-information requirements; the gain must not be attributed solely to the machine-learning classifier.

Existing acquisition files supply complete word windows. The evaluation does not solve continuous live word-onset detection. Whole-window smoothing and normalization are offline. Labels on individual breaths are weak labels aligned with intended templates, not independent manual breath annotations. Six people are a small, repeatedly explored development cohort. Fresh users with a fixed mapping and a prespecified calibration protocol are needed to confirm the gain.

## Completion status

- COMPLETE: all six unseen-person folds and all three sensor inputs; model/weight choice nested inside training people.
- VERIFIED: optimized decoder full posteriors match the original decoder within 1e-12 on 64 synthetic cases spanning 3-6 candidate breaths and all four timing weights; see decoder_equivalence.json.
- INCOMPLETE: remaining pooled held-round folds, full nested selection between pattern and breath families, and final structured-model refit/export.
- A completed first pooled-round checkpoint is retained for diagnosis but is not reported as full pooled-round accuracy.
- Automatic approval review stopped the continuing job over an unverified Visual Studio telemetry connection despite a Python network guard. No permission was granted to that destination. Do not treat the unfinished steps as completed or bypass that rejection.

The earlier fitted pattern models, deployment configuration and historical V5 results remain available and unchanged. No new final structured deployment model is claimed. RESULTS_pattern_only.md preserves the previous report. inspect_results.ipynb defaults to the completed unseen-person breath predictions. The acquisition app and V1-V4 are unchanged. Raw recordings are not included in the archive.
'''
    path=HERE/'RESULTS.md';backup=HERE/'RESULTS_pattern_only.md'
    if not backup.exists():backup.write_bytes(path.read_bytes())
    path.write_text(report,encoding='utf-8');(HERE/'BREATH_RESULTS.md').write_text(report,encoding='utf-8')
    (HERE/'README.md').write_text('# Universal V5.1\n\nAll six unseen-person breath-decoder test folds completed. See RESULTS.md for results, calibration dependency and remaining blocked work. Final structured-model export and full pooled-round comparison are incomplete. Existing fitted pattern models remain available.\n',encoding='utf-8')
    checks=dict(complete_unseen_subject_predictions=432,per_input_trials=144,included_subjects=sorted(expected),P003_excluded_and_raw_retained=True,source_checkpoint_sha256=hashlib.sha256((HERE/'results/structured_predictions.csv').read_bytes()).hexdigest(),full_round_comparison_complete=False,final_structured_model_export_complete=False)
    (HERE/'completed_subject_checks.json').write_text(json.dumps(checks,indent=2))
    p=HERE/'inspect_results.ipynb';book=nbformat.read(p,as_version=4)
    book.cells[0].source='# Universal V5.1: complete held-out-person results\nP003 is retained but excluded. The breath decoder requires calibration-derived candidate timings; the earlier pattern model does not. Full round comparison and final breath-model export remain incomplete.'
    book.cells[1].source="%matplotlib widget\nfrom pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\nFOLDER = next(p for p in [Path.cwd(), Path.cwd()/'experiments/universal_v5'] if (p/'results/structured_unseen_predictions.csv').exists())\nPREDICTIONS_FILE = 'structured_unseen_predictions.csv'  # 'final_predictions.csv' for earlier pattern V5\npredictions = pd.read_csv(FOLDER/'results'/PREDICTIONS_FILE)\nsummary = predictions.groupby(['protocol','mode']).correct.agg(['sum','size','mean'])\ndisplay(summary)"
    book.cells[2].source=book.cells[2].source.replace("# or 'pooled_held_round'","# Complete new-person breath results; pooled breath comparison unfinished")
    book.cells[-1].source='The breath model uses all candidate template timings derived from the held-out person\'s baseline calibration. It uses no labeled word training from that person. Word windows are already segmented. This is not a calibration-free live product test. Read RESULTS.md for completed and blocked work.'
    nbformat.write(book,p)
    fig,ax=plt.subplots(figsize=(8,4));x=np.arange(3)
    for offset,label,data in [(-.18,'Pattern V5 (mapping only)',old),(.18,'Breath decoder (calibrated templates)',frame)]:ax.bar(x+offset,[100*data[data['mode']==m].correct.mean() for m in ['belt','emg','combined']],.36,label=label)
    ax.set(xticks=x,xticklabels=['Belt','EMG','Combined'],ylim=(0,100),ylabel='Unseen-person word accuracy (%)');ax.axhline(12.5,ls=':',color='gray');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(HERE/'results/breath_comparison.png',dpi=160);plt.close(fig)
    version=ROOT/'MODEL_VERSIONS.md';text=version.read_text(encoding='utf-8')
    if '## Universal V5.1' not in text:version.write_text(text+'\n\n## Universal V5.1\n\nAll six held-out-person breath decoder folds complete: belt 75/144 (52.1%), EMG 16/144 (11.1%), combined 75/144 (52.1%). No labeled word training from held-out person, but candidate timing depends on that person\'s baseline calibration. See experiments/universal_v5/BREATH_RESULTS.md. Remaining pooled-round folds, family selection, final structured-model export and equivalence verification remain blocked by automatic review of an unverified Visual Studio telemetry connection. Earlier fitted pattern V5 models and results preserved. P003 remains excluded and retained.\n',encoding='utf-8')
    archive=ROOT/'universal_v5_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(ROOT/'analysis_cohort.json','analysis_cohort.json')
        for p in sorted(HERE.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,Path('universal_v5')/p.relative_to(HERE))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(table);print(per);print('Updated archive',archive.stat().st_size,'bytes')

if __name__=='__main__':run()
