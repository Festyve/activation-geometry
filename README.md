# When do activation edits add up?

**An empirical study of activation geometry in language models** · 19 December 2026 · AI-assisted and unreviewed

[Read the eight-page report](activation-geometry.pdf) · [Mathematical appendix](docs/theory.md) · [Prior work](docs/prior-art.md) · [Reproduce](docs/reproduce.md)

If a language model responds to four separate activation edits, how well can their individual responses predict what it will do when all four edits happen at once? We rotate the same 4D space and keep the joint edit fixed. We also ask whether a common rescaling can remove apparent interactions and whether our fitted axes are near the best possible for the chosen loss.

## Main replication

On 512 new articles, the paired donor-aware fit reduced the KL error in predicting the joint edit’s next-token distribution relative to PCA by **24.4%** (95% interval 14.9% to 34.7%), pooling the KL ratios across models and depths on the log scale. It won in 15 of 16 model-by-depth settings, and in 57.0% of individual site-passage comparisons. It optimizes a second-order estimate of the error from adding the four effects, weighted by actual differences between natural passages. The scale-invariant method is a separate diagnostic.

![Ratios by block and method with paired intervals](replication.png)

| Base checkpoint or subset | Paired vs PCA, 95% interval | Sites won | Normal vs PCA, 95% interval |
|---|---:|---:|---:|
| Qwen2.5-0.5B | 0.747 [0.588, 0.890] | 4 of 4 | 0.745 [0.617, 0.871] |
| Qwen2.5-1.5B | 0.779 [0.693, 0.883] | 4 of 4 | 1.030 [0.944, 1.106] |
| Qwen2.5-3B | 0.824 [0.566, 1.150] | 4 of 4 | 0.787 [0.553, 1.142] |
| SmolLM2-1.7B | 0.682 [0.556, 0.811] | 3 of 4 | 0.509 [0.426, 0.616] |
| First two models | 0.763 [0.665, 0.863] | 8 of 8 | 0.876 [0.790, 0.951] |
| Two later models | 0.749 [0.586, 0.925] | 7 of 8 | 0.633 [0.515, 0.772] |
| All four models | 0.756 [0.653, 0.851] | 15 of 16 | 0.745 [0.654, 0.836] |

Each entry is the geometric mean across sites of ratios of mean full-vocabulary KL, with a paired 95% percentile interval. Below 1 favors the listed method. We resampled 256 two-article donor pairs 5,000 times, sharing each draw across all models, methods and depths. These intervals condition on the chosen checkpoints and fixed fitted axes. The four depths per model are correlated. Only the paired versus PCA replication was designated the main follow-up contrast.

- **Back to absolute units.** Across all replication site-passage combinations, the average KL from the true joint output was 0.054728 nats for no edit, 0.004986 for PCA and 0.004218 for the paired fit. The median 4D projection retained 8.1% of the full donor difference’s squared length.
- **Stronger controls.** Paired versus raw curvature gave 0.984 [0.918, 1.071]. Paired versus motion alone gave 0.899 [0.868, 0.936]. A factorized fit using all combinations of training Hessians and donor displacements gave 0.722 [0.614, 0.825] against PCA. Directly comparing paired with factorized gives 1.048 [1.008, 1.088]. These comparisons are descriptive.
- **Sensitivity.** Leaving one article pair out changed the pooled ratio to between 0.724 and 0.778. Trimming the largest 1% of maximum errors within each site gave 0.818. [Details](results/sensitivity.csv)

### A high-variance result

The 3B model alone has a paired ratio of 0.824 [0.566, 1.150]. The interval includes 1. At block 9, two article pairs accounted for 66.2% of summed PCA loss. Replaying the union of the two highest-error passages for each of PCA and paired through complete Transformers sequences recovered all eight measured KL values within 0.013% relative error. See [the replay](results/outlier-replay.csv) and [concentration by site](results/concentration.csv). We kept all observations.

## What changed during the study

1. The [original plan](docs/experiment-plan.md) fit axes on 96 passages from 48 WikiText-2 validation articles. We tested on 48 separate articles and 48 excerpts from eight books at 32 tokens per passage. The normal-curvature fit beat PCA on KL at 10 of 16 sites overall. On Qwen 1.5B it lost at all three earlier sites.
2. After inspecting the two smaller Qwen models, we [specified two displacement-aware fits](docs/follow-up.md). Qwen 3B and SmolLM2 1.7B were evaluated after this decision, using the same texts. A local improvement can disappear downstream. At Qwen 3B block 9 on the original sample the paired fit lowered local squared error 14% but raised KL 11%.
3. Before any inference on the [512 new articles](docs/replication-plan.md), we fixed the 64-token replication protocol, contrast and pooling rule. The ratio for the two later models was 0.749 [0.586, 0.925]. The replication changes both context length and donor sampling. The project has no external preregistration.

## What the mathematics buys us

Pairwise tests can miss an inconsistency. In three or more dimensions two pairs sharing one direction can need different derivatives of the same gain. [Sections 1–4](docs/theory.md) give an exact shared least-squares test, a 3D counterexample, a neighborhood result derived from the classical Darboux equations, a quantitative stability bound, and a small-step limit. Under the sampled PCA frames, the normal Gram is numerically full rank on all held-out sites in 2D, 4D and 8D. The smallest observed ratio of extremal eigenvalues was 0.0161. This obstructs exact second-order separation even allowing invertible slanted axes **within those subspaces**.

There are two ways to check the optimizer. The spectral certificate uses fourth-order frame symmetry. A quadratic certificate uses idempotence on the traceless subspace. Across 48 normal, paired and factorized 4D training fits, the largest verified relative gap was 3.65e-11. In 8D the largest training gap for the normal fit was 0.00254. We computed the bounds in floating point without interval arithmetic. They do not certify optimality for future text or next-token KL.

We also fit the strict shared-scale criterion directly in a post hoc derivative-only check. Its pooled held-out local loss relative to the normal fit ranged from 0.99752 to 1.00121 across sites. The maximum remaining training gap for this harder fit was 3.62%. The distinction is mathematically real and small on the sampled data. The paired donor-aware fit uses the raw Hessian. Its gains cannot be attributed to scale correction.

## Verify and reuse

Use Python 3.11 from the repository root. The following checks use only the published numerical data. The [reproduction guide](docs/reproduce.md) also covers loading and verifying the original weights and recomputing every intervention.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy
python verify_weighted.py
python verify.py
python verify_shared.py
python test_geometry.py
python audit.py
```

[Per-site losses](results/cells.csv) · [Paired comparisons](results/contrasts.csv) · [Derivative tests](results/geometry-summary.csv) · [Finite scale checks](results/corner-summary.csv) · [Propagation](results/transmission.csv) · [Pinned inputs](results/weights.json)

The [earlier pilot](pilot/research_note.md) and [five-model planar study](planar/REPORT.md) are archived with their own protocols. They do not contribute to the pooled result above. The [novelty review](docs/prior-art.md) explains the substantial overlap with prior work. No unique dictionary of human concepts or increase in task accuracy is established.

All work in this public repository was assembled on December 19, 2026 in Toronto. Some Git author dates and times were assigned for contribution-calendar display. Committer timestamps record actual commit times. Model weights, original passages, raw hidden vectors and private caches are excluded.
