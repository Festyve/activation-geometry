"""Best average Spearman correlation attainable by one ranking, ties allowed.

This module can be run on the frozen forecasts before evaluation. It has no
dependency on MLX or on any generated replies.
"""

import argparse
from math import sqrt

import numpy as np
from scipy.stats import rankdata

from .analyze import MODELS, SETS, predictions, read
from .items import OUT, dump


def normalized_ranks(votes):
    x = np.asarray(votes, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or min(x.shape) < 1:
        raise ValueError("Need a nonempty finite matrix of scores")
    r = rankdata(x, axis=1, method="average")
    c = r - r.mean(1, keepdims=True)
    d = np.linalg.norm(c, axis=1, keepdims=True)
    if not (d > 0).all():
        raise ValueError("Spearman correlation is undefined for constant rows")
    return c / d


def best_ranking(votes):
    """Maximize mean Spearman rho with the rows over all nonflat weak orders.

    Sort the average unit rank vector, then optimize contiguous tie blocks.
    For a fixed squared norm only the largest numerator can matter.
    Backpointers recover a maximizing ranking in the original column order.
    """
    r = normalized_ranks(votes)
    u = r.mean(0)
    n = len(u)
    order = np.argsort(u, kind="stable")
    prefix = np.r_[0.0, np.cumsum(u[order])]
    # For a block [i,j) the centered midrank is (i+j-n)/2. Track
    # FOUR times the squared norm, an integer for every prefix.
    states = [{0: (0.0, None, None)}]
    for j in range(1, n + 1):
        current = {}
        for i in range(j):
            b = i + j - n
            gain = (prefix[j] - prefix[i]) * b / 2
            cost = (j - i) * b * b
            for prev, (val, _, _) in states[i].items():
                new = prev + cost
                if new not in current or current[new][0] < val + gain:
                    current[new] = (val + gain, i, prev)
        states.append(current)
    value, weight = max((v[0] * 2 / sqrt(w), w) for w, v in states[n].items() if w)
    witness = np.zeros(n, float)
    j = n
    while j:
        _, i, weight = states[j][weight]
        witness[order[i:j]] = (i + 1 + j) / 2
        j = i
    q = normalized_ranks([witness])[0]
    strict = np.arange(n) - (n - 1) / 2
    strict = float(u[order] @ strict / np.linalg.norm(strict))
    relaxed = float(np.linalg.norm(u))
    assert np.isclose(u @ q, value)
    assert strict - 1e-10 <= value <= relaxed + 1e-10
    return {
        "strict": strict,
        "ties_allowed": float(value),
        "norm_bound": relaxed,
        "witness_ranks": witness.tolist(),
        "witness_correlations": (r @ q).tolist(),
        "pairwise_correlations": (r @ r.T).tolist(),
    }


def forecast_file(name):
    f = read(name + "-forecast.json")
    result = {}
    for ds in SETS:
        p = predictions(f, ds)["both"]
        result[ds] = {
            "all": best_ranking(p),
            "AB": best_ranking(p[:2]),
            "XY": best_ranking(p[2:]),
        }
    return result


def evaluate(name):
    # Use the earlier forecast-only file unchanged.
    forecast = read(name + "-forecast.json")
    lock = read(name + "-ceilings.json")
    if lock != forecast_file(name):
        for ds in SETS:
            assert np.isclose(
                forecast_file(name)[ds]["all"]["ties_allowed"],
                lock[ds]["all"]["ties_allowed"],
            )
    result = {}
    summary = read("summary.json")["cells"]
    for ds in SETS:
        cell = summary[name + "-" + ds]
        pred = predictions(forecast, ds)["both"]
        forced = np.array(cell["observed_forced"])
        p, y = map(normalized_ranks, [pred, forced])
        avg = (p * y).sum(1).mean()
        shared = p.mean(0) @ y.mean(0)
        dependent = ((p - p.mean(0)) * (y - y.mean(0))).sum(1).mean()
        assert np.isclose(shared + dependent, avg)
        assert np.isclose(avg, cell["tests"]["mc_both"]["estimate"])
        free = cell["tests"]["free_single"]["estimate"]
        cap = lock[ds]["all"]["ties_allowed"]
        if free is not None:
            assert abs(free) <= cap + 1e-6
        bound = best_ranking(forced)
        result[ds] = {
            "forced_ceiling": bound,
            "forecast_ceiling": cap,
            "mc_match": float(avg),
            "shared": float(shared),
            "code_dependent": float(dependent),
            "excess_over_single_forecast": float(avg - bound["ties_allowed"]),
            "excess_over_single_outcome": float(avg - cap),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["forecast", "evaluate"])
    parser.add_argument("models", nargs="+", choices=MODELS)
    args = parser.parse_args()
    for name in args.models:
        if args.stage == "forecast":
            result = forecast_file(name)
            dump(OUT / (name + "-ceilings.json"), result)
            print(name, {k: v["all"]["ties_allowed"] for k, v in result.items()})
        else:
            dump(OUT / (name + "-decomposition.json"), evaluate(name))


if __name__ == "__main__":
    main()
