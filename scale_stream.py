"""Memory-conserving execution of scale.py with the same pairs and scoring code.

Evaluate one panel at a time and release mapped pages between layers. The checkpoint
files are read-only. Temporary data are removed when their file handle closes.
"""

import sys
import tempfile
import time

import numpy as np

from corpus import ROOT
from downstream import Calibrate
from engine import Weights
from scale import Panel
from scale_data import MODELS


class LazyMLP(dict):
    """Store the three MLP matrices as memory-mapped checkpoint tensors."""

    def __getitem__(self, k):
        t = super().__getitem__(k)
        return t.float().numpy() if k.startswith("mlp.") else t


def parameters(f, i):
    prefix = f"model.layers.{i}."
    return LazyMLP(
        {
            k[len(prefix) :]: (
                f.tensor(k)
                if k.startswith(prefix + "mlp.")
                else f.tensor(k).float().numpy()
            )
            for k in f.fs
            if k.startswith(prefix)
        }
    )


def run(name, suite):
    start = time.monotonic()
    with Weights(name) as f, tempfile.TemporaryFile(dir=ROOT) as fd:
        fit = Calibrate(name, suite, f)
        for i in range(f.cfg.num_hidden_layers):
            w = parameters(f, i)
            fit.layer(f.cfg, w, i + 1)
            del w
            if 4 * (i + 1) % f.cfg.num_hidden_layers == 0:
                print(
                    name,
                    suite,
                    "training",
                    i + 1,
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
        cal = fit.collect(f)
        del fit
        panel = Panel(f, name, suite, cal)
        shape = panel.arms.shape
        size = panel.arms.nbytes
        del panel.arms
        fd.truncate(size)
        for i in range(f.cfg.num_hidden_layers):
            w = parameters(f, i)
            panel.arms = np.memmap(fd, mode="r+", shape=shape, dtype="f")
            panel.layer(w, f.cfg, i + 1)
            del w
            panel.arms.flush()
            del panel.arms
            print(
                name,
                suite,
                "block",
                i + 1,
                "elapsed",
                round(time.monotonic() - start, 2),
                flush=True,
            )
        panel.arms = np.memmap(fd, mode="r", shape=shape, dtype="f")
        panel.evaluate(f, name in MODELS)
        del panel.arms
    print(name, suite, "complete", round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    for suite in sys.argv[2:] or ["semantic", "natural"]:
        assert suite in ["semantic", "natural"]
        run(sys.argv[1], suite)
