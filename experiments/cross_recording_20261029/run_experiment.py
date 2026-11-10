"""Original belt feature pipeline, cross-recording test. No production changes."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'analysis_p001'))
from point_count_analysis import load_trials,dtw,WORDS
OUT=Path(__file__).resolve().parent
MODELS=('centroid','ridge_10','dtw','ridge_0.1','ridge_1000','1nn')
def predict(train,test,model):
 y=np.array([WORDS.index(t['word']) for t in train])
 if model=='dtw':
  distances=np.array([[dtw(a['series'][32],b['series'][32]) for b in train] for a in test]);return y[distances.argmin(1)]
 X=np.vstack([t['features'][32] for t in train]);Z=np.vstack([t['features'][32] for t in test]);s=StandardScaler().fit(X);X=s.transform(X);Z=s.transform(Z)
 if model=='centroid':
  centers=np.vstack([X[y==i].mean(0) for i in range(8)]);return ((Z[:,None,:]-centers[None,:,:])**2).sum(2).argmin(1)
 if model=='1nn':return y[((Z[:,None,:]-X[None,:,:])**2).sum(2).argmin(1)]
 alpha=float(model.split('_')[1]);op=np.linalg.solve(X@X.T+alpha*np.eye(len(X)),(Z@X.T).T).T;return (op@np.eye(8)[y]).argmax(1)
def main():
 names=['Subject1','session_20261027_102422_191698'];sessions=[ROOT/'word_rounds_data/P001'/n for n in names]
 trials=[load_trials(s)[0] for s in sessions];summaries=[];rows=[];cvrows=[]
 for a,b in [(0,1),(1,0)]:
  train,test=trials[a],trials[b];scores=[]
  for model in MODELS:
   correct=0
   for held in [1,2,3]:
    tr=[t for t in train if t['round']!=held];va=[t for t in train if t['round']==held];p=predict(tr,va,model);correct+=int((p==[WORDS.index(t['word']) for t in va]).sum())
   scores.append(correct);cvrows.append(dict(training=names[a],classifier=model,correct=correct,n=24))
  selected=MODELS[int(np.argmax(scores))];p=predict(train,test,selected);y=np.array([WORDS.index(t['word']) for t in test]);correct=int((p==y).sum())
  summ=dict(training=names[a],testing=names[b],selected_model=selected,training_cv_correct=max(scores),test_correct=correct,n=24,accuracy_percent=100*correct/24,by_round={str(g):int(((p==y)&np.array([t['round']==g for t in test])).sum()) for g in [1,2,3]},confusion=confusion_matrix(y,p,labels=range(8)).tolist())
  summaries.append(summ)
  for t,q in zip(test,p):rows.append(dict(training=names[a],testing=names[b],classifier=selected,round=t['round'],position=t['position'],actual=t['word'],predicted=WORDS[q],correct=t['word']==WORDS[q]))
  print(json.dumps(summ),flush=True)
 pd.DataFrame(rows).to_csv(OUT/'predictions.csv',index=False);pd.DataFrame(cvrows).to_csv(OUT/'training_model_selection.csv',index=False)
 (OUT/'results.json').write_text(json.dumps(dict(results=summaries,words=WORDS,features='Original 68 belt features, no peak features',validation='Classifier chosen by training-recording leave-one-round-out validation; final model fitted to all 24 training presentations; tested on 24 presentations in separate recording; target recording labels not used in fitting/selection; source-only scaling; no pooled fitting',subject_caveat='Both recordings labeled P001. Different-person identity is not established by metadata.'),indent=2))
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
