"""Apply one saved subject model to a complete, pre-segmented recording."""
from pathlib import Path
import argparse
import pandas as pd,joblib
from processing import read_recording


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--recording',type=Path,required=True)
    p.add_argument('--mode',choices=['belt','emg','combined'],default='belt')
    p.add_argument('--strategy',choices=['stable','adaptive'],default='adaptive')
    p.add_argument('--output',type=Path,default=Path('predictions.csv'))
    args=p.parse_args();saved=joblib.load(args.model);data=read_recording(args.recording)
    # Word/template labels in this recording are never passed to predict().
    rows=[]
    for row in data['rows']:
        prediction=saved['system'].predict(row['signal'],args.mode,args.strategy)
        rows.append(dict(round=row['round'],position=row['position'],predicted=prediction['word'],
            upper_plateau_fraction=prediction['quality']['upper_plateau_fraction'],
            lower_floor_fraction=prediction['quality']['lower_floor_fraction']))
    pd.DataFrame(rows).to_csv(args.output,index=False)
    print(args.output.resolve())
