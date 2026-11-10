"""Run detection, eligibility, and V3 alignment from source extractions."""

import hashlib
import numpy as np
from .data import load_inputs
from .detection import detect
from .quality import peak_quality
from . import alignment as core


def run(subject, collection=None):
    row, channels, clock_info = load_inputs(subject, collection)
    for name, data in channels.items():
        print(f"Filtering and detecting {name}...", flush=True)
        detect(data, (10.0, 35.0))
        peak_quality(data)
    p, g = channels["patch"], channels["ge"]
    print("Fitting V3...", flush=True)
    # Memoize identical clock searches within this run only.
    import types

    memo = {}

    def fit(x, y, a, b, tol=0.005):
        key = hashlib.sha256(x.tobytes() + y.tobytes()).digest()
        if key not in memo:
            memo[key] = core.consensus_clock(x, y, a, b, tol)
        return memo[key]

    scope = dict(core.alignment.__globals__)
    scope["consensus_clock"] = fit
    align = types.FunctionType(
        core.alignment.__code__,
        scope,
        core.alignment.__name__,
        core.alignment.__defaults__,
    )
    result, pairs, candidates, seeds, fingerprint = align(
        p["t"][p["peaks"]],
        g["t"][g["peaks"]],
        p["peak_eligible"],
        g["peak_eligible"],
        p["rr_eligible"],
        g["rr_eligible"],
    )
    return dict(
        subject=subject,
        row=row,
        channels=channels,
        result=result,
        pairs=pairs,
        clock_info=clock_info,
    )
