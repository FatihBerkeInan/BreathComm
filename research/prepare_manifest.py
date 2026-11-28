"""Create a private, hash-verified input manifest for one local recording."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--id', required=True, help='Non-identifying recording ID')
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.id):
        parser.error('Use only letters, digits, underscores, and hyphens for the ID')
    recording = args.recording.resolve()
    hashes = {}
    for name, key in [('samples.csv', 'samples_sha256'), ('session.json', 'metadata_sha256')]:
        with (recording / name).open('rb') as stream:
            hashes[key] = hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest = args.manifest.resolve()
    if manifest.exists():
        parser.error('Manifest already exists; choose a new local filename')
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({'records': [{'subject': args.id, 'recording': str(recording), **hashes}]}, indent=2), encoding='utf-8')
    print('Created local input manifest. Keep it outside version control.')


if __name__ == '__main__':
    main()
