"""Download, verify, and extract the BreathComm data-v1 release assets."""
from pathlib import Path
import argparse
import hashlib
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parents[1]
BASE='https://github.com/FatihBerkeInan/breathcomm_app/releases/download/data-v1/'
ASSETS={
    'BreathComm-recordings-v1.zip':'4d51096dcbc3a2fed362f7bc94411b06d3433eb53015a95477b0fc3c10f059bd',
    'BreathComm-models-v1.zip':'d214cb4d53434963ba69f7c5e9af35d130cb10cd2793f33ad951a426c7da803e',
}


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=ROOT/'.research_assets')
    parser.add_argument('--destination',type=Path,default=ROOT)
    args=parser.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    destination=args.destination.resolve();destination.mkdir(parents=True,exist_ok=True)
    for name,expected in ASSETS.items():
        archive=args.cache/name
        if not archive.exists() or digest(archive)!=expected:
            temporary=archive.with_suffix('.part')
            print('Downloading',name,flush=True)
            with urllib.request.urlopen(BASE+name,timeout=60) as source,temporary.open('wb') as output:
                while chunk:=source.read(1024*1024):output.write(chunk)
            if digest(temporary)!=expected:raise ValueError('Checksum mismatch: '+name)
            temporary.replace(archive)
        print('Verified',name,flush=True)
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                target=(destination/member.filename).resolve()
                if not target.is_relative_to(destination):raise ValueError('Unsafe archive path')
                if member.is_dir():target.mkdir(parents=True,exist_ok=True);continue
                target.parent.mkdir(parents=True,exist_ok=True)
                with bundle.open(member) as source,target.open('wb') as output:
                    while chunk:=source.read(1024*1024):output.write(chunk)
        print('Extracted',name,flush=True)
    print('Ready. Run: python research/replay_release.py --subject S01 --task words')


if __name__=='__main__':
    main()
