"""Evaluate all three sensor modes from raw recordings with held-out rounds."""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np,pandas as pd,joblib
from threadpoolctl import threadpool_limits
from processing import SUBJECTS,read_recording
from system import System,WORDS

HERE=Path(__file__).resolve().parent


def run(data_root,save_models=True):
    predictions=[];selected=[];quality=[];hashes=[];begin=time.monotonic()
    for subject in SUBJECTS:
        paths=sorted((Path(data_root)/subject).glob('*/samples.csv'))
        if len(paths)!=1:raise ValueError(f'Expected one recording in {subject}; found {len(paths)}')
        folder=paths[0].parent
        with paths[0].open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        hashes.append(dict(subject=subject,recording=str(folder),sha256=digest))
        data=read_recording(folder)
        for row in data['rows']:quality.append(dict(subject=subject,round=row['round'],position=row['position'],**row['signal']['quality']))
        for held in [1,2,3]:
            train=[r for r in data['rows'] if r['round']!=held];test=[r for r in data['rows'] if r['round']==held]
            fitted=System().fit(train,data['codebook'])
            scores=fitted.all_scores([r['signal'] for r in test])
            selected.append(dict(subject=subject,test_round=held,config=fitted.config))
            for procedure,values in scores.items():
                for row,guess in zip(test,values.argmax(1)):
                    predictions.append(dict(subject=subject,procedure=procedure,round=held,position=row['position'],
                        actual=row['word'],predicted=WORDS[guess],correct=WORDS[guess]==row['word']))
            print(subject,'held round',held,'complete',flush=True)
        pd.DataFrame(predictions).to_csv(HERE/'results/predictions.csv',index=False)
        (HERE/'results/training_selection.json').write_text(json.dumps(selected,indent=2))
        if save_models:
            model=System().fit(data['rows'],data['codebook'])
            joblib.dump(dict(system=model,subject=subject,recording=str(folder),fs=data['fs'],
                codebook=data['codebook'],data_hash=digest),HERE/'models'/f'{subject}.joblib')
        print(subject,'checkpoint',f'{time.monotonic()-begin:.1f}s',flush=True)
    frame=pd.DataFrame(predictions)
    summary=frame.groupby('procedure').correct.agg(['sum','size']);summary['accuracy_percent']=100*summary['sum']/summary['size']
    summary.to_csv(HERE/'results/accuracy.csv')
    by_subject=frame.groupby(['procedure','subject']).correct.agg(['sum','size']);by_subject['accuracy_percent']=100*by_subject['sum']/by_subject['size']
    by_subject.to_csv(HERE/'results/accuracy_by_subject.csv')
    pd.DataFrame(quality).to_csv(HERE/'results/quality_flags.csv',index=False)
    (HERE/'results/input_hashes.json').write_text(json.dumps(hashes,indent=2))
    print(summary.to_string(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,default=HERE.parent/'word_rounds_data_new/word_rounds_data')
    parser.add_argument('--no-save-models',action='store_true');args=parser.parse_args()
    with threadpool_limits(limits=1):run(args.data,not args.no_save_models)
