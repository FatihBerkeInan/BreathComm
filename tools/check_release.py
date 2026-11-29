"""Check the public file selection, aggregate evidence, and synthetic matcher."""
from pathlib import Path
import ast
import csv
import re
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_CSV = {'word-summary.csv', 'reconstruction-summary.csv', 'cohort-sensitivity.csv', 'belt-confusion-counts.csv'}


def main():
    files = [p for p in ROOT.rglob('*') if p.is_file() and not any(x in p.parts for x in ['.git', '__pycache__', '.venv', '.research_assets', 'dataset', 'pretrained'])]
    for path in files:
        relative = path.relative_to(ROOT)
        assert not any(x in relative.parts for x in ['data', 'datasets', 'recordings', 'models', 'outputs']), relative
        assert path.suffix not in ['.joblib', '.pkl', '.pickle', '.ipynb', '.zip', '.npz', '.npy', '.xlsx'], relative
        if path.suffix == '.csv':
            assert relative.parts[0] == 'results' and path.name in ALLOWED_CSV, relative
        if path.suffix in ['.py', '.md', '.ino', '.svg', '.json']:
            text = path.read_text(encoding='utf-8-sig')
            assert not re.search(r'C:' + r'\\Users\\|session_20\d{6}_', text), relative
        if path.suffix == '.py':
            ast.parse(path.read_text(encoding='utf-8-sig'))
        if path.suffix == '.md':
            text = path.read_text(encoding='utf-8')
            links = re.findall(r'\]\(([^)]+)\)', text) + re.findall(r'src="([^"]+)"', text)
            for link in links:
                if link.startswith(('http:', 'https:', 'mailto:', '#')):
                    continue
                assert (path.parent / link.split('#')[0]).exists(), (relative, link)

    with (ROOT/'results/word-summary.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(r['Input'], int(r['Correct']), int(r['Trials'])) for r in rows] == [('Belt',342,408),('Belt + EMG',317,408),('EMG',98,408)]
    for row in rows:
        assert np.isclose(float(row['Accuracy_percent']), 100*int(row['Correct'])/int(row['Trials']))
    with (ROOT/'results/belt-confusion-counts.csv').open() as stream:
        counts = list(csv.reader(stream))[1:]
    matrix = np.array([[int(value) for value in row[1:]] for row in counts])
    assert matrix.sum() == 408 and matrix.trace() == 342
    with (ROOT/'results/cohort-sensitivity.csv').open() as stream:
        sensitivity = list(csv.DictReader(stream))
    assert len(sensitivity) == 6 and {int(r['Word_trials']) for r in sensitivity} == {408,432}

    sys.path.insert(0, str(ROOT/'research'))
    from evaluate import curve, direct_options
    from system import WORDS
    t = np.arange(0, 8, .02)
    book = {word:{'breaths':[{'start':.3+j*2+i*.07, 'inspiration_s':.55+i*.06, 'amplitude':1.0} for j in range(3)]} for i,word in enumerate(WORDS)}
    synthetic = [{'signal':{'time':t, 'belt_rawlow':curve(book[word],t)}} for word in WORDS]
    scores = direct_options(synthetic, book)['level_lag0.0']
    assert np.array_equal(scores.argmax(1), np.arange(8))
    assert np.isfinite(scores).all()
    print('PASS: curated files, local links, aggregate counts, and eight synthetic word patterns')
    print('Synthetic checks do not establish live or clinical accuracy.')


if __name__ == '__main__':
    main()
