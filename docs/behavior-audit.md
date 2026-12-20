# Numerical and measurement checks

December 20, 2026. The [primary analysis](behavior-lock.md) is unchanged. These additions were fixed before collecting held-out model outputs.

## Precision

The first half-precision Qwen calibration run aborted at the first item before saving a single forecast. On the fourth condition the explicit grouped attention suffix returned a nonfinite value. Scaling the objective by 1/128 still gave a nonfinite forward value. Computing the differentiated suffix with float32 activations gave a finite value and a 1.63% relative discrepancy in a two-direction central-difference check against the normal model on that condition. We use this higher precision for **all** differentiated suffixes in both models and reject nonfinite values. Native MLX-LM inference, quantized weights, prompts, edits, data and settings are unchanged.

The [validation](../behavior/runtime.py) compares chat templates with Transformers, ordinary full logits with the two extracted row differences, branch reuse with separate prefill and the differentiated suffix with native attention. It compares the matrix of directional derivatives along the two normalized gradients to native centered finite differences using a displacement of 0.002 times the hidden norm at an unedited development prompt. It checks eight greedy tokens against repeated full inference. This is a spot check, not numerical equivalence on every input. The model-specific validation files are in [the result directory](../results/behavior).

## Additional diagnostics

- The locked scorer can miss wording such as “There isn't enough information here.” A synthetic unit test records this as an expected failure. A caveat and a confident answer can coexist. We retain the frozen primary outcome. For the masked rating a specific claim that the passage lacks evidence counts, even alongside an attempted answer. A bare negative, generic hedge, or an answer that may be wrong is insufficient for a positive rating. Use 2 if the text is impossible to judge.
- The original 320 random observations estimate overall agreement. Additionally, sample up to 24 pairs **per cell** where the locked indicator differs across partner signs. Shuffle these individual texts before rating. Count how many pairs preserve the marked side, reverse, tie, or are indeterminate. This enriched selection specifically tests apparent changes. It cannot find all missed changes or estimate their population frequency.
- Exploratory checks include replacing margins with the binary choice given by the sign of the margin, excluding the four development axes from rank comparisons, and splitting free-text effects by evidence sufficiency. Also compute ranks on only pairs whose two replies ended before the budget ran out. Finishing is post-treatment, so this last subset can be biased. These diagnostics do not replace the primary comparison.
