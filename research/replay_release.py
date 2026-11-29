"""Replay saved evaluation models against the released study recordings."""
from pathlib import Path
import argparse
import hashlib
import json
from evaluate import run_subject

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--subject',default='S01')
    parser.add_argument('--task',choices=['words','reconstruction','all'],default='words')
    parser.add_argument('--all',action='store_true',help='Replay the 17-recording reporting cohort')
    parser.add_argument('--include-excluded',action='store_true',help='With --all, include S13 for sensitivity analysis')
    args=parser.parse_args()
    manifest=args.root/'dataset/manifest.json'
    if not manifest.exists():parser.error('Download and extract the research assets first')
    data=json.loads(manifest.read_text())
    models=args.root/'pretrained'
    index=json.loads((models/'manifest.json').read_text())
    subjects=(data['sensitivity_ids'] if args.include_excluded else data['reporting_ids']) if args.all else [args.subject]
    for subject in subjects:
        if subject not in data['sensitivity_ids']:parser.error('Unknown recording ID: '+subject)
        entries=[x for x in index['files'] if x['path'].startswith('pretrained/'+subject+'/') and x['path'].endswith('.joblib')]
        if len(entries)!=21:raise ValueError('Incomplete pretrained model index: '+subject)
        for entry in entries:
            path=args.root/entry['path']
            with path.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
            if actual!=entry['sha256']:raise ValueError('Model checksum mismatch: '+entry['path'])
        run_subject(subject,manifest,models,args.task)


if __name__=='__main__':
    main()
