"""Build a local, self-contained HTML review from the released margins and forecasts."""

import json
import sys
from pathlib import Path

from .report import MODELS, OUT, collate, read


def data():
    all_rows = {}
    for m in MODELS:
        prefix = f"{m}-test-transfer"
        i, j, rev, R, Y = collate(prefix)
        meta = read(OUT / (prefix + "-forecast.csv"))
        names = list(dict.fromkeys(r["recipient"] for r in meta))
        methods = ["sum", "solo", "equal_angle", "independent", "blend", "gradient"]
        scores = [
            "solo_drop",
            "clean_drop",
            "relative_norm",
            "cosine",
            "unembedding",
            "logit_gram",
        ]
        risks = {s: R[s].tolist() for s in scores}
        old = Y["single"] > 0
        losses = {s: (old & (Y[s] <= 0)).sum(1).tolist() for s in methods}
        decisions = {s: (Y[s] > 0).sum(1).tolist() for s in methods}
        side = {
            r["method"]: float(r["mean_kl"])
            for r in read(OUT / "collateral.csv")
            if r["model"] == m and r["panel"] == "transfer"
        }
        all_rows[m] = {
            "i": i.tolist(),
            "j": j.tolist(),
            "rev": rev.tolist(),
            "names": names,
            "scores": risks,
            "losses": losses,
            "clean": old.sum(1).tolist(),
            "wins": decisions,
            "side": side,
        }
    return all_rows


if __name__ == "__main__":
    html = Path(__file__).with_name("explorer.html.in").read_text()
    html = html.replace(
        "__DATA__", json.dumps(data(), separators=(",", ":")).replace("<", "\\u003c")
    )
    Path(sys.argv[1]).write_text(html)
