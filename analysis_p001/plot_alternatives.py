"""Render the expanded P001 experiments without changing their results."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SESSION=Path(__file__).resolve().parents[1]/'word_rounds_data/P001/session_20261020_231037_227334'
OUT=SESSION/'analysis_alternatives'
r=json.loads((OUT/'results.json').read_text());before=json.loads((SESSION/'analysis_ml/results.json').read_text())
names=['Respiratory belt','EMG','Belt + EMG'];short=['Belt','EMG','Belt + EMG'];colors=['#16866c','#8657b3','#e2982e']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#cbd5e1','axes.labelcolor':'#334155','xtick.color':'#475569','ytick.color':'#475569','grid.color':'#e2e8f0'})
fig,axes=plt.subplots(1,2,figsize=(14,6));x=np.arange(3);w=.33
for ax,key,metric in [(axes[0],'reconstruction','r2'),(axes[1],'classification','accuracy_percent')]:
    a=[next(v for v in before[key] if v['inputs']==n)[metric] for n in names]
    b=[next(v for v in r[key] if v['inputs']==n)[metric] for n in names]
    ax.bar(x-w/2,a,w,color='#cbd5e1',label='Earlier methods')
    ax.bar(x+w/2,b,w,color=colors,label='Expanded methods')
    for j,(v,z) in enumerate(zip(a,b)):
        ax.text(j-w/2,max(0,v)+(.025 if metric=='r2' else 2),f'{v:.2f}' if metric=='r2' else f'{v:.1f}%',ha='center',fontsize=10)
        ax.text(j+w/2,max(0,z)+(.025 if metric=='r2' else 2),f'{z:.2f}' if metric=='r2' else f'{z:.1f}%',ha='center',fontsize=10,weight='bold')
    ax.set_xticks(x,short);ax.grid(True,axis='y');ax.set_axisbelow(True)
    ax.legend(frameon=False,loc='upper right')
axes[0].set_ylim(-.17,.9);axes[0].set_ylabel('R² on held-out rounds');axes[0].set_title('Spirometer reconstruction',loc='left',weight='bold')
axes[1].set_ylim(0,100);axes[1].set_ylabel('Correct word predictions (%)');axes[1].set_title('Eight-word recognition',loc='left',weight='bold')
axes[1].axhline(12.5,color='#64748b',ls='--',lw=1);axes[1].text(-.45,14,'Chance: 12.5%',fontsize=9,color='#64748b')
fig.suptitle('P001 — testing additional methods',x=.07,ha='left',fontsize=22,weight='bold',color='#172b4d')
fig.text(.07,.87,'Whole rounds held out; training rounds choose features and model separately for each sensor combination.',color='#475569',fontsize=10)
fig.text(.07,.035,'One participant; 24 known word windows. This recording has already been examined.\nExpanded results are exploratory and need confirmation on an untouched new recording.',fontsize=10,color='#64748b')
fig.subplots_adjust(left=.075,right=.98,bottom=.2,top=.76,wspace=.3)
fig.savefig(OUT/'P001_alternatives_comparison.png',dpi=170);plt.close(fig)

best=max(r['classification'][:3],key=lambda a:a['correct']);cm=np.array(best['confusion']);words=before['words']
fig,ax=plt.subplots(figsize=(9,8));im=ax.imshow(cm,cmap='Greens',vmin=0,vmax=3)
for i in range(8):
    for j in range(8):
        if cm[i,j]:ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>1 else '#172b4d',fontsize=14,weight='bold')
ax.set_xticks(range(8),words,rotation=40,ha='right');ax.set_yticks(range(8),words);ax.set_xlabel('Predicted word');ax.set_ylabel('Actual word');ax.spines[:].set_visible(False)
fig.colorbar(im,ax=ax,fraction=.046,pad=.04).set_ticks([0,1,2,3])
fig.suptitle(f"{best['inputs']} — {best['correct']}/24 words correct ({best['accuracy_percent']:.1f}%)",fontsize=17,weight='bold',x=.08,ha='left',color='#172b4d')
fig.text(.08,.9,'Expanded methods selected using training rounds only; three test presentations per word.',fontsize=10,color='#475569')
fig.text(.08,.025,'Exploratory result within P001. Known word boundaries; no new-session or new-person validation.',fontsize=9,color='#64748b')
fig.subplots_adjust(left=.17,right=.87,top=.84,bottom=.18);fig.savefig(OUT/'P001_alternatives_confusion.png',dpi=170);plt.close(fig)

pred=pd.read_csv(OUT/'reconstruction_predictions.csv');fig,axes=plt.subplots(3,1,figsize=(15,9),sharex=True,sharey=True)
for i,n in enumerate(names):
    d=pred[(pred.inputs==n)&(pred.test_round==3)];t0=d.source_time_s.min();d=d[d.source_time_s<t0+45]
    fold=next(a for a in r['reconstruction_folds'] if a['inputs']==n and a['test_round']==3)
    axes[i].plot(d.source_time_s-t0,d.measured,color='#25374b',lw=1.5,label='Measured spirometer')
    axes[i].plot(d.source_time_s-t0,d.predicted,color=colors[i],lw=1.2,label='Prediction')
    axes[i].set_title(f"{short[i]} | selected: {fold['model']} | r = {fold['r']:.2f}, R² = {fold['r2']:.2f}",loc='left',fontsize=12,weight='bold')
    axes[i].set_ylabel('Inspiration (ADC)');axes[i].grid(True,axis='y');axes[i].legend(frameon=False,fontsize=9,loc='upper right')
axes[-1].set_xlim(0,45);axes[-1].set_xlabel('Seconds within held-out evaluation window')
fig.suptitle('Expanded reconstruction methods — unseen Round 3',x=.075,ha='left',fontsize=21,weight='bold',color='#172b4d')
fig.text(.075,.92,'First 45 evaluation seconds shown. Each model uses current/past input signals; no test spirometer values as input.',fontsize=10,color='#475569')
fig.text(.075,.025,'Reference is the inspiration-only ADC signal, not expiration or lung volume.',fontsize=10,color='#64748b')
fig.subplots_adjust(left=.075,right=.98,top=.85,bottom=.11,hspace=.4);fig.savefig(OUT/'P001_alternatives_waveforms.png',dpi=160);plt.close(fig)

catalog=pd.read_csv(OUT/'exploratory_candidate_scores.csv');pipeline=catalog[catalog.features.str.endswith('|reconstructed_spiro')]
top=catalog.iloc[0];allpred=pd.read_csv(OUT/'all_candidate_word_predictions.csv')
bp=allpred[(allpred.features==top.features)&(allpred.model==top.model)]
assert len(bp)==24 and bp.correct.sum()==int(top.correct)
fig,ax=plt.subplots(figsize=(11,6));vals=[45.8333333333333,r['classification'][-1]['accuracy_percent'],top.accuracy_percent]
bars=ax.bar(range(3),vals,color=['#cbd5e1','#16866c','#e2982e'],width=.6);bars[2].set_hatch('//')
for j,v in enumerate(vals):ax.text(j,v+2,f'{v:.1f}%\n{round(v*24/100)}/24 correct',ha='center',fontsize=13,weight='bold')
ax.set_xticks(range(3),['Earlier procedure','Expanded procedure\nTraining rounds choose method','Highest candidate score\nChosen after comparing test scores'])
ax.set_ylim(0,102);ax.set_ylabel('Correct word predictions (%)');ax.axhline(12.5,color='#64748b',ls='--',lw=1,label='Chance: 12.5%');ax.legend(frameon=False,loc='upper left');ax.grid(True,axis='y');ax.set_axisbelow(True)
fig.suptitle('P001 — small held-out gain; promising exploratory candidate',x=.08,ha='left',fontsize=17,weight='bold',color='#172b4d')
fig.text(.08,.87,'Each prediction comes from a model trained on other rounds. The orange score has extra selection bias.',fontsize=10,color='#475569')
fig.text(.08,.025,'24 presentations; one participant; known word windows. Neither score is a new-session accuracy estimate.\nThe 75% candidate is frozen for future testing; its selection used these test results.',fontsize=10,color='#64748b')
fig.subplots_adjust(left=.09,right=.98,top=.78,bottom=.24);fig.savefig(OUT/'P001_word_improvement.png',dpi=170);plt.close(fig)
cm=np.zeros((8,8),int)
for _,v in bp.iterrows():cm[words.index(v.actual),words.index(v.predicted)]+=1
fig,ax=plt.subplots(figsize=(9,8));im=ax.imshow(cm,cmap='Oranges',vmin=0,vmax=3)
for i in range(8):
    for j in range(8):
        if cm[i,j]:ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=14,color='white' if cm[i,j]>1 else '#172b4d',weight='bold')
ax.set_xticks(range(8),words,rotation=40,ha='right');ax.set_yticks(range(8),words);ax.set_xlabel('Predicted word');ax.set_ylabel('Actual word');ax.spines[:].set_visible(False)
fig.colorbar(im,ax=ax,fraction=.046,pad=.04).set_ticks([0,1,2,3])
fig.suptitle(f"Exploratory belt-only candidate — {int(top.correct)}/24 correct",x=.08,ha='left',fontsize=17,weight='bold',color='#172b4d')
fig.text(.08,.9,'Extra-trees classifier; each round tested using models trained on the other two rounds.',fontsize=10,color='#475569')
fig.text(.08,.025,'Candidate selected after comparing test scores across many methods. New-session performance is unknown.',fontsize=9,color='#64748b')
fig.subplots_adjust(left=.17,right=.87,top=.84,bottom=.18);fig.savefig(OUT/'P001_exploratory_candidate_confusion.png',dpi=170);plt.close(fig)
lines=['# P001: expanded reconstruction and word decoding','','## Scope and validation','',r['validation'],'',r['scope'],'',
'All filters are causal and initialized separately by round. Regression uses 20 Hz features, 0–3 seconds of past input, and excludes the first four seconds for warm-up. Word classification observes the full known presentation window. The reconstructed-spirometer branch therefore uses only the available post-warm-up samples of the first presentation in each round. Standardization is fitted on training inputs only. No source recordings were altered.','',
'## Reconstruction','', '| Inputs | Earlier r | New r | Earlier R² | New R² | New RMSE ADC |','|---|---:|---:|---:|---:|---:|']
for n in names:
    a=next(v for v in before['reconstruction'] if v['inputs']==n);b=next(v for v in r['reconstruction'] if v['inputs']==n)
    lines.append(f"| {n} | {a['r']:.3f} | {b['r']:.3f} | {a['r2']:.3f} | {b['r2']:.3f} | {b['rmse']:.1f} |")
lines+=['','Additional methods: extra-trees, random forests, deeper boosted trees, distance-weighted nearest neighbors and an approximate RBF kernel ridge model. Original ridge and boosted models remain candidates. Inner validation minimizes mean squared error, not correlation. Correlation is not accuracy; R² compares against a constant overall mean. The reference is inspiration-only, in uncalibrated ADC counts.','',
'## Word decoding','',f"Compared {r['n_classification_candidates']} combinations of input, feature family and classifier inside nested round-based validation.",'', '| Input choice | Earlier correct | New correct | New accuracy |','|---|---:|---:|---:|']
for b in r['classification']:
    a=next((v for v in before['classification'] if v['inputs']==b['inputs']),None)
    lines.append(f"| {b['inputs']} | {str(a['correct'])+'/24' if a else 'not tested'} | {b['correct']}/24 | {b['accuracy_percent']:.1f}% |")
lines+=['','The Any inputs row lets inner training validation choose the sensor combination as well as method. The three other rows fix the sensor combination in advance. The best of those three is still a sensor choice made after inspecting results; a fresh session must test the final frozen procedure.','',
'Feature families: original 32-point representations; expanded 48-point normalized shapes; amplitude summaries; relative spectral power; autocorrelation; and breathing-event timing. Belt features include drift-corrected displacement, smoothed derivative and rectified derivative. EMG includes log-RMS envelopes (100/400 ms) of 20–450, 20–80, 80–200 and 200–450 Hz bands. Timing features include peak counts and positions, peak heights and positive-activity cumulative timing quantiles. These are generic waveform features, not external word templates.','',
'Classifiers: nearest centroid, ridge classifiers (0.1/10/1000), nearest neighbor, RBF SVM (C 0.1/1/10), logistic regression and extra-trees. A separate branch classifies cross-fitted reconstructed spirometer features with centroid, ridge or SVM. LDA was excluded because inner fitting has only eight samples for eight classes, which does not meet its fitting requirement.','',r['pipeline'],'',
'## Exploratory candidate scores: do not confuse with independent validation','','The CSV catalog lists each fixed candidate’s outer-round performance. Picking its highest score after seeing those scores is a post-hoc choice, unlike the nested selection rows above. Scores here are included for transparency, not as a new unbiased estimate. No expanded-search permutation p-value is claimed.','',
'Top five fixed candidates (post-hoc ranking):','']
for _,v in catalog.head(5).iterrows():lines.append(f"- {v['features']} / {v['model']}: {int(v['correct'])}/24 ({v['accuracy_percent']:.1f}%).")
lines+=['','Two-step candidates (post-hoc ranking):','']
for _,v in pipeline.iterrows():lines.append(f"- {v['features']} / {v['model']}: {int(v['correct'])}/24 ({v['accuracy_percent']:.1f}%).")
lines+=['','## Selection by held-out round','','| Inputs | Test round | Selected features | Selected classifier | Inner correct /16 | Test correct /8 |','|---|---:|---|---|---:|---:|']
for v in r['classification_folds']:lines.append(f"| {v['inputs']} | {v['test_round']} | {v['features'].replace('|',' / ')} | {v['model']} | {v['inner_correct']} | {v['correct']} |")
lines+=['','## Practical limits and next step','','There are only 24 word presentations (three per class) from a single recording. Increasing the search can overfit this recording even with nested folds because the dataset has already informed analysis decisions. These numbers do not establish continuous-stream word detection or performance in a new session or person. The top direct candidate has been frozen in frozen_word_candidate.joblib with a manifest identifying its training session, feature representation, classifier and SHA256. This final artifact is trained on all 24 presentations; it is not used to calculate the held-out scores. Test it on an untouched second session without further tuning. EMG performance here does not establish whether EMG is useful in other recordings or electrode placements.','','## Reproduce','','Run analysis_p001/try_alternatives.py, then analysis_p001/plot_alternatives.py. The original analysis and recording remain unchanged. Full selections, all trial predictions and candidate scores are included alongside this report.']
(OUT/'P001_alternatives_report.md').write_text('\n'.join(lines),encoding='utf-8')
print('Figures and report saved:',OUT)
