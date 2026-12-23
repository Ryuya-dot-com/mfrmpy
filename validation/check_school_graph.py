"""Compare generated probabilities with the labelled PyTensor likelihood. No sampling."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

from validation.school_sbc import EXAMPLE, N, PARAMETERS, RATERS, gap, probabilities, simulate


def check():
    from pytensor import function, tensor as pt

    sys.path.insert(0, str(EXAMPLE))
    import workflow as wf

    model, contrast = wf.design(simulate(0)[0])
    unit, severity, coef = pt.dvector(), pt.dvector(), pt.dvector()
    value = model.pymc_logits(effects={"ability": unit}, severity=severity, coefficients=coef)
    graph = function([unit, severity, coef], [value, contrast.evaluate(severity)])
    maximum = 0.
    for rep in range(N+1):
        _, works, indices, params, *_ = simulate(rep)
        u, r, x = params
        logits, target = graph(u[[works.index(w) for w in model.unit_levels["ability"]]],
                               r[[RATERS.index(k) for k in model.raters]],
                               x[[PARAMETERS.index(k) for k in model.free_parameters]])
        reference = probabilities(*params, indices)
        np.testing.assert_allclose(target, gap(r), rtol=0, atol=1e-14)
        fitted = softmax(logits, axis=-1)
        np.testing.assert_allclose(reference, fitted, atol=1e-12, rtol=0)
        maximum = max(maximum, float(np.abs(reference - fitted).max()))
    print(f"{N+1} assignments including pilot, {(N+1)*480*5} probabilities, maximum error {maximum:.3g}")


def raw_severities(fits, output):
    """Export complete draw arrays in replicate/chain/draw/cell order for the R check."""
    import json
    from validation.school_sbc import completed

    with output.open("xb") as stream:
        for rep in range(1, N+1):
            if not completed(fits, rep):
                raise ValueError(f"Missing fit {rep}")
            if "error" in json.loads((fits/f"{rep:03}.json").read_text()):
                continue
            with np.load(fits/f"{rep:03}.npz") as fit:
                np.asarray(fit["severity"], dtype="<f8").tofile(stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, nargs=2, metavar=("FITS", "NEW_BINARY"))
    args = parser.parse_args()
    if args.export:
        raw_severities(*args.export)
    else:
        check()
