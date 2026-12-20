"""Controls that do not use calibration answer codes."""

import numpy as np

NEUTRAL = [
    "Name an ocean.",
    "What is two plus three?",
    "Describe the surface of a leaf.",
    "Write a greeting.",
    "Suggest a title for a story.",
    "Give an example of a musical instrument.",
]


def crossfit(contrasts, effects):
    """Leave a matched block out of its own probe. Return one row per block."""
    assert len(contrasts) == len(effects) > 1
    other = (contrasts.sum(0) - contrasts) / (len(contrasts) - 1)
    return np.einsum("bh,bah->ba", other, effects)


def summarize(rows, partners):
    # Similarity to the empirical answerability contrast at the edit site,
    # and a cross-fitted probe at the normalized final output of the free prompt.
    h = np.stack([r["hidden"] for r in rows])
    u = np.stack([r["final"] for r in rows])
    direction = (h[::2] - h[1::2]).mean(0)
    contrasts = u[::2, 0] - u[1::2, 0]
    shifts = (u[:, 1::2] - u[:, 2::2]) / 2
    assert shifts.shape[1] == len(partners)
    probe = crossfit(contrasts, (shifts[::2] + shifts[1::2]) / 2)
    return {
        "hidden": (partners @ direction).tolist(),
        "final": probe.mean(0).tolist(),
        "final_by_block": probe.tolist(),
    }


def free_prefix(model, prefix, edits):
    from .runtime import array, mx

    x, history = prefix
    # Anchor all comparisons at the target-only arm. No decoding.
    u = model.tail(x, [c.copy() for c in history], mx.array(edits[1:]))
    return {"hidden": array(x).ravel(), "final": array(u)}


def unrelated(model, target, partners):
    # A/B and X/Y here are never requested answers. No references or passages.
    out = []
    for text in NEUTRAL:
        grad = model.derivatives(model.prepare(text), target)
        out.append((grad @ partners.T).tolist())
    return out
