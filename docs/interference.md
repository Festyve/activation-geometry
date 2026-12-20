# Can a library of steering edits predict interference on new concepts?

**Research note · December 20, 2026 · AI-assisted pilot, unreviewed**

[Download the offline explorer](https://raw.githubusercontent.com/Festyve/activation-geometry/main/docs/steering-interference.html) · [Protocol](interference-plan.md) · [Frozen forecasts](https://github.com/Festyve/activation-geometry/commit/6d88263) · [Methods and reproduction](interference-reproduce.md) · [All results](../results/interference)

**A forecast built from isolated edits missed the practical target on both models.** Reviewing the riskiest quarter of directed pairs caught 29% and 33% of failures on unfamiliar answer words. A simple intervention that adjusts each vector independently preserved more original choices than the proposed pair repair. The most interesting result for evaluation was how sharply forecasts improved when they could score the exact answer words used at test time.

![Prediction, vocabulary dependence and repair outcomes across two models](../interference.png)

## Decision and design

Suppose two people each publish a steering vector for a different preference. Each works on some prompts alone. Can someone predict which combinations will break those successes before trying them together? Can they keep both preferences active with one static edit?

We used Qwen2.5-0.5B and SmolLM2-1.7B base models. A concept is a contrast between two word categories, such as fruit and vegetables. The model is shown two candidate words. Success means that the preferred category's word scores higher at the next token. There is no independent ground truth about a user's preference. The library is synthetic and some words have several plausible associations.

- **Ten contrasts for development, 24 for testing.** Both members of every test pair are excluded from selection of the combination rule. Each still needs examples to build its vector and measure its response. Categories can be related across splits. Both models use the same concepts. The 7B experiments elsewhere in this repository address a different question.
- **Separate words and contexts.** Extraction, calibration and evaluation use different sentence frames. The main evaluation has 192 distinct answer words absent from all extraction and calibration lists. Each of four word pairs per contrast appears in both orders. The intervention acts on the final prompt token after block 18 of 24.
- **All 276 pairs.** An ordered test asks how much adding a partner hurts the recipient. Reversing roles yields 552 directions and 4,416 decisions per model. Only 192 prompts per model are unique. We compare every method on identical inputs with the same pair norm. Both-success is the probability that the same edit meets both goals on two separately drawn questions, averaged equally over pairs. We have no evidence about two simultaneous requirements in free generation.

## Did forecasting work?

For each edit, differentiate its own target-minus-foil margin after applying it alone. Average over its eight calibration prompts and take the negative dot product with the proposed partner. A large positive value forecasts harm. Combining two published summaries costs a dot product per direction. Creating them requires white-box gradients. The baseline called output rows uses the mean difference in the model's two final token weights and a cosine with the partner.

| Share of original wins lost to addition found by a 25% review | Qwen | SmolLM |
|---|---:|---:|
| Random review, expectation | 25.0% | 25.0% |
| Negative cosine of edits | 22.5% | 29.2% |
| Partner-to-recipient length | 31.4% | 23.6% |
| Output rows | 28.7% | 32.2% |
| Gradient before editing | 30.4% | 30.2% |
| Gradient after editing alone, primary | **29.0%** | **33.2%** |

The [decision criteria](interference-lock.md) called for at least 40% and a repeatable advantage over simple baselines. The primary rule found 85 of 293 and 100 of 301 losses. Its advantage over output rows was just 0.34 and 1.00 percentage points. Paired 95% intervals were −11.4 to +11.3 and −9.3 to +11.8 points. If reviews cover both directions of 69 entire pairs, the primary rule captures 31.1% and 31.2%. On a separate, easier panel reusing the same answer words throughout, directed capture reached 54.1% and 43.9%. That panel also uses weaker interventions. [All rankings, within-recipient checks and uncertainty](../results/interference/prediction.csv)

## Did prevention work?

The repair estimates how much margin each partner will cost, weights prompts near the decision boundary, then takes a small step to compensate and restores the pair norm. An equal-angle control uses the same angular movement toward both targets equally. The independent blend adds equal unit parts of the original vector and its mean gradient measured before editing. Gradient replacement uses just the mean gradient at the singleton. Both independent controls operate before pairing.

| Change from addition on new words | Qwen | SmolLM |
|---|---:|---:|
| Pair repair, rescues minus introduced losses | 27 − 3 = 24 | 40 − 10 = 30 |
| Net fraction prevented by repair | 8.2% [2.8, 14.4] | 10.0% [2.8, 17.4] |
| Both-success gain from repair | +1.18 points | +1.25 points |
| Repair advantage over equal-angle control | +0.04 points | −0.28 points |
| Independent blend, rescues minus introduced losses | 194 − 76 = 118 | 219 − 148 = 71 |
| Net fraction prevented by independent blend | 40.3% [10.2, 67.5] | 23.6% [−11.7, 50.8] |
| Both-success gain from independent blend | +18.38 points | +19.00 points |

The pair repair fell short of 25% net prevention and two points of both-success gain. Its allocation advantage over the equal-angle control was uncertain on both models. Independent gradient replacement reached 66.1% and 70.8% both-success, the best averages, yet it broke **321 and 318** original singleton wins versus 293 and 301 under addition. Improvements in average success can hide regressions on existing cases. [Counts and intervals](../results/interference/prevention.csv)

**Matching vector length did not match unrelated effects.** On two WikiText prompts per pair, the independent blend raised mean clean-to-edited KL from 0.393 to 0.399 nats on Qwen and from 0.172 to 0.214 on SmolLM. The pair repair gave 0.395 and 0.173. Only 24 article contexts were used. KL measures distribution change. Its increase does not establish a specific downstream harm. [Collateral measurements](../results/interference/collateral.csv)

## What explains the apparent gains?

The following checks were added after seeing results. They cannot establish independent confirmation.

**Better individual edits.** We reran every independent alternative alone. On Qwen the blend increased individual choice success by 10.94 percentage points in isolation and 12.36 points in pairs. On SmolLM the corresponding gains were 14.58 and 12.84. Subtracting the solo gain leaves +1.43 and −1.74 points, both with intervals spanning zero. The combined gain largely predates composition. On the narrower subset of questions won alone by both versions, the blend also preserved 5.07 and 3.51 percentage points more original successes. This subset varies across methods. [Diagnostic plan](interference-diagnostics.md) · [Standalone decomposition](../results/interference/retuned.csv)

**Output vocabulary.** We kept both the intervention and test outcomes fixed, changing two things independently in a separate calibration pass. First we varied the words shown in the prompt. Then we varied the two output tokens whose logit difference defines the gradient. With two lists, we could run this comparison in both directions, averaging the two tests equally. Off-diagonal settings deliberately score words absent from the calibration prompt.

| Calibration vocabulary shared with the evaluation | Qwen margin rank correlation | SmolLM margin rank correlation |
|---|---:|---:|
| Neither | 0.407 | 0.343 |
| Prompt only | 0.394 | 0.343 |
| Output tokens only | 0.717 | 0.622 |
| Both | 0.774 | 0.769 |

The advantage of matching only the output over matching only the prompt was 0.323 [0.209, 0.459] and 0.279 [0.186, 0.386] in Spearman correlation with the mean margin drop. The corresponding gains for finding actual failures were smaller, +7.6 [2.7, 14.3] and +6.0 [−0.2, 13.1] percentage points. These controls show sensitivity to the choice of readout. They do not imply that all steering is lexical. [Crossed design](interference-cross.md) · [Per-cell results](../results/interference/crossed.csv)

**A third word list.** After the audit we froze [additional forecasts](https://github.com/Festyve/activation-geometry/commit/2a0a21f) and tested 96 more words including close variants of previous ones. Pooling the two calibration lists captured 35.8% and 35.1% of failures. The average of the two single-list results was 35.2% and 35.1%. Removing the gradient component aligned with calibration output weights reduced capture to 33.9% and 32.7%. The independent blend using both lists reduced original losses from 307 to 126 and 205 to 92. Mean unrelated KL rose to 0.416 and 0.224. The same concepts and templates recur. [Design](interference-fresh.md) · [Rankings](../results/interference/fresh-prediction.csv) · [Decisions](../results/interference/fresh-prevention.csv) · [Text](../results/interference/fresh-collateral.csv)

All intervals are descriptive 95% resamples of whole concepts, with paired comparisons. The tests share the same 24 contrasts, some related themes and hand-designed templates. Secondary comparisons have no multiplicity adjustment.

## Novelty and significance

[Ong et al.](https://arxiv.org/abs/2608.11227) forecast effects on other behaviors using a learned transport and probes. [Malla et al.](https://arxiv.org/abs/2609.06951) already show that geometric predictions generalize poorly across held-out behaviors. [IAA](https://aclanthology.org/2026.findings-emnlp.1024/) uses logit Jacobians for allocation. Our static Gram control covers only part of that method. [POLAR](https://arxiv.org/abs/2612.24285) also composes independently trained modules. Gradient-based steering has direct precedents including [policy gradient steering](https://arxiv.org/abs/2607.27574) and [first-order reward alignment](https://arxiv.org/abs/2612.06690).

The crossed audit connects to [Gao et al. on answer encodings](https://arxiv.org/abs/2608.22985) and [Wang et al. on contrast formats](https://arxiv.org/abs/2612.20485). Counting negative flips is established in [model update evaluation](https://arxiv.org/abs/2105.03048). The narrower candidate contribution is measuring how much of a **pairwise interference forecast** survives changing the calibration readout while holding the actual outcomes fixed. We found no exact match in this search. Priority remains uncertain.

**Research decision.** The broad problem matters whenever independently developed controls are deployed together. This controlled study gives weak evidence for a general solution. The [ICML 2027 contribution guidance](https://icml.cc/Conferences/2027/ContributionTypes) places a high bar on the significance of negative findings. Before funding scale alone, test the vocabulary effect on external tasks where the same behavior has several genuinely equivalent ways to express it. Include free responses scored independently of the calibration labels, direct pair pilots at matched compute and a comparison at matched collateral drift. If the discrepancy persists and changes a deployment decision, that would be a stronger evaluation paper.
