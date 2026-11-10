import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'word_rounds_data/P001/session_20261020_231037_227334/analysis_ml'
r=json.loads((OUT/'results.json').read_text());reg=pd.DataFrame(r['reconstruction']);cl=pd.DataFrame(r['classification'])
colors=['#16866c','#8657b3','#e2982e'];labels=['Belt only','EMG only','Belt + EMG']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#cbd5e1','axes.labelcolor':'#334155','xtick.color':'#475569','ytick.color':'#475569','grid.color':'#e2e8f0','figure.facecolor':'white','savefig.facecolor':'white'})
fig,axes=plt.subplots(1,2,figsize=(14,5.7))
x=np.arange(3)
axes[0].bar(x,reg.r2,color=colors,width=.58)
axes[0].axhline(0,color='#94a3b8',lw=1)
axes[0].set_ylim(-.15,1);axes[0].set_xticks(x,labels);axes[0].set_ylabel('R² on held-out rounds (higher is better)')
axes[0].set_title('Reconstructing the measured inspiration waveform',loc='left',fontsize=13,weight='bold')
for i,row in reg.iterrows():axes[0].text(i,max(row.r2,0)+.04,f"R² {row.r2:.2f}\nr {row.r:.2f}",ha='center',fontsize=11)
axes[1].bar(x,cl.accuracy_percent,color=colors,width=.58)
axes[1].axhline(12.5,color='#64748b',ls='--',lw=1.3,label='Chance: 12.5%')
axes[1].set_ylim(0,100);axes[1].set_xticks(x,labels);axes[1].set_ylabel('Correct word predictions (%)')
axes[1].set_title('Recognizing eight word patterns',loc='left',fontsize=13,weight='bold')
for i,row in cl.iterrows():axes[1].text(i,row.accuracy_percent+3,f"{row.accuracy_percent:.1f}%\n{int(row.correct)} / 24",ha='center',fontsize=11)
axes[1].legend(loc='upper right',frameon=False)
for ax in axes:ax.grid(True,axis='y');ax.set_axisbelow(True)
fig.suptitle('P001 — belt alone worked best in this recording',x=.07,ha='left',fontsize=21,weight='bold',color='#172b4d')
fig.text(.07,.875,'Train on two rounds, test on the third; rotate through all rounds. Model selection uses training rounds only.',fontsize=10,color='#475569')
fig.text(.07,.035,'Exploratory results from one participant. Only three examples per word. Word windows are known in advance.\nSpirometer reconstruction refers to the inspiration-only ADC signal; it does not reconstruct expiration or lung volume.',fontsize=9,color='#64748b')
fig.subplots_adjust(left=.075,right=.98,top=.77,bottom=.20,wspace=.34)
fig.savefig(OUT/'P001_ML_comparison.png',dpi=170);plt.close(fig)

p=pd.read_csv(OUT/'reconstruction_heldout_predictions.csv')
fig,axes=plt.subplots(3,1,figsize=(15,9),sharex=True,sharey=True)
for i,name in enumerate(r['reconstruction'][j]['inputs'] for j in range(3)):
 d=p[(p.inputs==name)&(p.test_round==3)].copy();t0=d.source_time_s.min();d=d[d.source_time_s<t0+45]
 xx=d.source_time_s-t0
 axes[i].plot(xx,d.spirometer,color='#25374b',lw=1.6,label='Measured spirometer')
 axes[i].plot(xx,d.prediction,color=colors[i],lw=1.25,label=f'Predicted from {labels[i].lower()}')
 fm=next(a for a in r['reconstruction_by_round'] if a['inputs']==name and a['test_round']==3)
 axes[i].set_title(f"{labels[i]} — held-out Round 3: r = {fm['r']:.2f}, R² = {fm['r2']:.2f}",loc='left',fontsize=12,weight='bold')
 axes[i].set_ylabel('Inspiration (ADC)');axes[i].grid(True,axis='y');axes[i].legend(loc='upper right',frameon=False,fontsize=9)
 axes[i].yaxis.set_major_locator(MaxNLocator(4))
axes[-1].set_xlabel('Seconds from start of the held-out evaluation window');axes[-1].set_xlim(0,45)
fig.suptitle('P001 — measured versus reconstructed spirometer',x=.075,ha='left',fontsize=21,weight='bold',color='#172b4d')
fig.text(.075,.915,'All predictions below were made by models trained on Rounds 1–2. The first 45 test seconds are shown, not a best-fit segment.',fontsize=10,color='#475569')
fig.text(.075,.025,'Models use current and past sensor features only (up to 3 seconds of history). Predictions are constrained to be nonnegative.\nTiming is partially recovered from the belt, but the exact pulse height and shape are not reproduced reliably.',fontsize=9,color='#64748b')
fig.subplots_adjust(left=.075,right=.98,top=.85,bottom=.11,hspace=.43)
fig.savefig(OUT/'P001_heldout_reconstruction.png',dpi=160);plt.close(fig)

cm=np.array(r['confusion_matrices']['Respiratory belt']);fig,ax=plt.subplots(figsize=(9,8))
im=ax.imshow(cm,cmap='Greens',vmin=0,vmax=3)
for i in range(8):
 for j in range(8):
  if cm[i,j]:ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>1 else '#172b4d',fontsize=13,weight='bold')
ax.set_xticks(np.arange(8),r['words'],rotation=40,ha='right');ax.set_yticks(np.arange(8),r['words'])
ax.set_xlabel('Predicted word');ax.set_ylabel('Actual word');ax.spines[:].set_visible(False)
cbar=fig.colorbar(im,ax=ax,fraction=.046,pad=.04);cbar.set_ticks([0,1,2,3]);cbar.set_label('Held-out presentations')
fig.suptitle('Belt-only word recognition — 11 of 24 correct',x=.09,ha='left',fontsize=17,weight='bold',color='#172b4d')
fig.text(.09,.915,'Three presentations per word. Correct predictions are on the diagonal.',fontsize=10,color='#475569')
fig.text(.09,.03,'Accuracy: 45.8%; chance: 12.5%. Models were selected using training rounds only.\nThis is preliminary pattern recognition for P001, with known word boundaries.',fontsize=9,color='#64748b')
fig.subplots_adjust(left=.16,right=.87,top=.85,bottom=.18)
fig.savefig(OUT/'P001_word_confusion_belt.png',dpi=170);plt.close(fig)

fold=pd.read_csv(OUT/'word_accuracy_by_round.csv')
lines=['# P001: spirometer reconstruction and eight-word recognition','','## Main finding','','Respiratory belt alone performed best in this recording. Adding the current EMG features did not improve performance. Word decoding reached 11/24 correct (45.8%), which is above the 12.5% chance level but insufficient for reliable word selection.','','## Data and validation','','- One completed P001 session; three randomized rounds, eight words per round.','- Only 24 word trials, with three examples per class. Each test fold contains eight presentations.','- Outer evaluation leaves one entire round out; inner evaluation uses only the two training rounds to choose models.','- No random sample/window split; neighboring samples of the same presentation cannot appear in both training and test.','- No stimulus target, word order, timestamps, position, round ID, or word label is used as a model input. Round IDs and presentation boundaries are used only for grouping and segmentation.','- The analysis is participant-specific and exploratory. It is not a test on a new person or a new recording session.','','## Spirometer reconstruction','','The reference is the saved nonnegative inspiration-only sensor waveform in ADC counts, not lung volume. Zero cannot distinguish expiration from holding. The calibration period is excluded from regression fitting and evaluation. Reconstruction uses 20 Hz summary samples, causal filters, and 0–3 seconds of sensor history. Filtering is initialized independently in each round. The first four seconds of each round are omitted to allow history and filter warm-up.','', '| Inputs | Correlation r | R² | RMSE (ADC) | NRMSE | Inspiration AUC |','|---|---:|---:|---:|---:|---:|']
for row in r['reconstruction']:lines.append(f"| {row['inputs']} | {row['r']:.3f} | {row['r2']:.3f} | {row['rmse_adc']:.1f} | {row['nrmse_percent']:.1f}% | {row['mean_inspiration_auc']:.3f} |")
lines+=['','R² = 0 corresponds to a constant-mean reference; negative R² indicates worse performance. Correlation is not percent accuracy. NRMSE is RMSE divided by the reference 5th-to-95th percentile range. AUC measures ranking inspiration versus baseline (threshold = 15% of training-round reference 95th percentile), not exact waveform reconstruction.','', 'Regression candidates: standardized ridge regression (penalties 1, 100, 10000) and constrained histogram gradient-boosted trees (150 iterations, maximum seven leaves, maximum depth three). Selection minimizes mean squared error on the inner held-out training round.','', 'Belt features: causal low-pass belt signal, high-pass belt signal, smoothed derivative, and trailing standard deviation. EMG features: causal 20–450 Hz band-pass RMS envelopes at 100/300/1000 ms and RMS power summaries from 20–80, 80–200, and 200–450 Hz bands. Features are standardized on training rounds only.','','## Eight-word recognition','','Classification receives the full, known presentation window before making a prediction. It does not find command boundaries in a continuous stream. Every presentation is encoded by 32 time-normalized sensor-shape bins plus sensor amplitude summaries. No target waveform enters the classifier.','', '| Inputs | Correct | Accuracy | Round 1 | Round 2 | Round 3 | Permutation p, corrected |','|---|---:|---:|---:|---:|---:|---:|']
for row in r['classification']:
 f=[a['correct'] for a in r['classification_by_round'] if a['inputs']==row['inputs']]
 lines.append(f"| {row['inputs']} | {row['correct']}/24 | {row['accuracy_percent']:.1f}% | {f[0]}/8 | {f[1]}/8 | {f[2]}/8 | {row['permutation_p_familywise']:.4f} |")
lines+=['','Classifier candidates: nearest centroid, ridge multiclass scores (penalties 0.1, 10, 1000), Euclidean 1-nearest-neighbor, and constrained dynamic-time-warping 1-nearest-neighbor. The inner validation accuracy chooses the method; predefined ties favor the simpler centroid method.','', 'The permutation test repeats the entire nested classifier-selection process for 5,000 label permutations, independently shuffling labels within each round while preserving one example of each class per round. The reported corrected p-value uses the maximum null accuracy across the three sensor combinations. This checks an above-chance association in this session; it does not establish practical reliability or generalization.','','## Interpretation and next validation','','- Belt-based models partially recover inspiration timing and waveform shape, but miss some pulse amplitudes and sharp events.','- The tested EMG features alone do not reconstruct the spirometer above the constant baseline or decode the word patterns above chance. This applies to this recording and these methods, not to EMG in general.','- Combined inputs were slightly worse than belt-only reconstruction and substantially worse for words. With so few trials, extra EMG features can add noise and overfitting.','- Keep the next complete P001 session untouched as a new test set. Collect more examples of every word across multiple sessions before tuning further.','- Assess new participants separately, and evaluate automatic command segmentation and abstention before considering live word selection.','','## Files','','- `reconstruction_heldout_predictions.csv`: every held-out reconstruction sample.','- `word_trial_predictions.csv`: every actual/predicted word, sensor set, round, and correctness.','- `results.json`: methods, fold metrics, model selections, and confusion matrices.','- `classification_permutation_null.npz`: permutation null counts.','- Reproduce with `analysis_p001/run_analysis.py`, then `analysis_p001/make_figures.py`.']
(OUT/'P001_analysis_report.md').write_text('\n'.join(lines),encoding='utf-8')
print('Saved figures and report:',OUT)
