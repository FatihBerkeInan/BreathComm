"""Run a saved research fold bundle on belt signals, without word/round metadata."""
from metric_models import normalize


def score_bundle(bundle, signals, policy='conservative'):
    base = bundle['baseline'].all_scores(signals)['adaptive_belt']
    name = bundle[policy]
    if name == 'baseline':
        return base
    if name.startswith('hybrid_'):
        model_name, weight = name[7:].rsplit('_', 1)
        weight = float(weight)
        return (1-weight)*base+weight*bundle['models'][model_name].scores(signals)
    return bundle['models'][name].scores(signals)
