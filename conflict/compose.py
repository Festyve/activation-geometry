"""Composition uses only singleton summaries. It never sees the evaluation text."""

import numpy as np
from scipy.special import expit

from .forward import unit


def repair(s, V, G, shift, solo):
    # Local cost of losing vulnerable choices. tau=.75 logits.
    p = expit(solo / 0.75)
    wt = p * (1 - p)
    wt = wt / wt.sum(1, keepdims=True)
    dual = np.einsum("it,itd->id", wt, G)
    size = np.linalg.norm(dual, axis=1)
    u = unit(dual)
    damage = -np.einsum("it,ijt->ij", wt, shift)
    deficit = np.clip(
        damage / np.maximum(size[:, None], 1e-8),
        0,
        0.20 * np.linalg.norm(V, axis=1, keepdims=True),
    )
    # Minimum length step solving two linear inequalities before restoring pair norm.
    rho = np.clip(u @ u.T, -0.9999, 0.9999)
    coef = np.maximum(0, (deficit - rho * deficit.T) / (1 - rho * rho))
    coef = np.where(deficit.T <= rho * deficit, deficit, coef)
    k = coef[:, :, None] * u[:, None, :]
    return s + k + k.transpose(1, 0, 2), u, deficit


def combine(table):
    V = table["V"].astype(float)
    sc = table["scores"].astype(float)
    _clean, solo = sc[:2]
    G = table["G"].astype(float)
    n = len(V)
    S = V[:, None, :] + V[None, :, :]
    radius = np.linalg.norm(S, axis=-1, keepdims=True)

    def budget(a):
        return (unit(a) * radius).astype("f")

    def own(A):
        return budget(A[:, None, :] + A[None, :, :])

    def shift(g):
        return np.einsum("itd,jd->ijt", g, V, optimize=True)

    def risk(effect):
        return np.maximum(
            0,
            expit(solo[:, None, :] / 0.75) - expit((solo[:, None, :] + effect) / 0.75),
        ).mean(-1)

    def row(a):
        return np.broadcast_to(a[:, None], (n, n))

    def scale(C):
        d = np.sqrt(np.maximum(C.diagonal(), 1e-12))
        return C / (d[:, None] * d[None, :])

    length = np.linalg.norm(V, axis=-1)
    C = table["C"]
    frag = np.exp(-np.abs(solo)).mean(-1)
    scores = {
        "cosine": -unit(V) @ unit(V).T,
        "relative_norm": length[None, :] / length[:, None],
        "fragile": row(frag),
        "unembedding": -unit(table["W"].mean(1)) @ unit(V).T,
        "logit_gram": -scale(C),
    }
    drift = sc[2:].mean(0) - solo
    ratio = (length[None, :] / length[:, None])[:, :, None]
    scores["drift_only"] = risk(drift[:, None, :] * ratio**2)
    # Equalizing weights of the positive logit Gram, then simplex projection.
    # Single shared strength, no tokenwise scaling. Ridge relative to the pair diagonal.
    a = C.diagonal()[:, None]
    b = np.maximum(C, 0)
    reg = 0.01 * (a + a.T) / 2
    det = (a + reg) * (a.T + reg) - b * b
    raw = (a.T + reg - b) / det
    simplex = np.clip(0.5 * (1 + raw - raw.T), 0, 1)
    first = simplex[:, :, None] * unit(V)[:, None, :]
    edits = {
        "sum": S.astype("f"),
        "fragile": own((1 + frag[:, None]) * V),
        "gram": budget(first + first.transpose(1, 0, 2)),
    }
    for tag, g, base in [
        ("clean", G[0], 0.0),
        ("solo", G[1], 0.0),
        ("smoothed", G[2:].mean(0), drift[:, None, :] * ratio**2),
    ]:
        effect = shift(g) + base
        scores[tag] = risk(effect)
        scores[tag + "_drop"] = -effect.mean(-1)
        fixed, direction, deficit = repair(S, V, g, effect, solo)
        edits[tag] = budget(fixed)
        if tag == "solo":
            # Two independent adaptations and a partner-aware reweighting in span.
            edits["independent"] = own(
                unit(V + 0.1 * length[:, None] * direction) * length[:, None]
            )
            edits["gradient"] = own(unit(g.mean(1)) * length[:, None])
            weighted = (1 + deficit / length[:, None])[:, :, None] * V[:, None, :]
            edits["reweight"] = budget(weighted + weighted.transpose(1, 0, 2))
            # Same angle from the sum, allocate to both directions equally.
            base_dir = unit(S)
            comp = (fixed * base_dir).sum(-1, keepdims=True)
            tangent = np.linalg.norm(fixed - comp * base_dir, axis=-1, keepdims=True)
            equal = direction[:, None, :] + direction[None, :, :]
            equal = unit(equal - (equal * base_dir).sum(-1, keepdims=True) * base_dir)
            edits["equal_angle"] = budget(comp * base_dir + tangent * equal)
            assert np.allclose(
                np.linalg.norm(edits["equal_angle"] - S, axis=-1),
                np.linalg.norm(edits["solo"] - S, axis=-1),
                atol=2e-5,
            )
    raw = unit(G[0].mean(1))
    edits["clean_gradient"] = own(raw * length[:, None])
    edits["blend"] = own(unit(raw + unit(V)) * length[:, None])
    edits["readout"] = own(unit(table["W"].mean(1)) * length[:, None])
    for val in edits.values():
        assert np.isfinite(val).all()
        assert np.allclose(val, val.transpose(1, 0, 2), atol=1e-5)
        assert np.allclose(np.linalg.norm(val, axis=-1), radius[:, :, 0], rtol=1e-5)
    return scores, edits
