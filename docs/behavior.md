# Do predictions about answer letters survive free generation?

**Research report · December 20, 2026 · AI-assisted, unreviewed**

[Original plan](behavior-plan.md) · [Statistical specification](behavior-lock.md) · [Frozen predictions](https://github.com/Festyve/activation-geometry/tree/28743da/results/behavior) · [Proof and code](behavior-ceiling.md) · [Reproduce](behavior-reproduce.md) · [Data](../results/behavior)

On two 7B instruction models, a predictor often ranked which edits would move a multiple-choice score. The same rankings transferred poorly to whether a generated reply actually mentioned missing evidence. **Our main hypothesis about reusing the output letters did not replicate reliably.** A simple projection using the hidden states of free-answer prompts looked more promising. We found little evidence that it predicts losing a correct answer.

![Matched and mismatched forecast rankings, generation transfer and answer-label controls](../answer-codes.png)

## Why the distinction matters

Imagine a researcher wants to screen a library of steering directions before deploying one alongside an existing edit. A cheap test might ask whether a passage supports an answer, record the change in the A-versus-B margin, and prioritize the interventions most likely to cause a problem. That shortcut is useful only if it orders edits similarly to the behavioral endpoint that matters.

The [previous small-model experiment](interference.md) suggested the scored tokens explained much of the predictability on synthetic preferences. Here we fixed all vectors, prompts at evaluation and generated replies. We changed which two letters appeared **during calibration**, and separately which two output rows their gradients used. This makes no change to what a user receives. It can change the apparent forecasting quality.

We used Qwen2.5-7B-Instruct and Mistral-7B-Instruct-v0.3 in their public MLX 4-bit versions. Both models saw identical source items. Per dataset we used three paired development blocks, nine calibration blocks and 18 test blocks with no shared article or category-template block. Each test block has one supported and one unsupported question. [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) pairs questions for one paragraph. [BBQ](https://github.com/nyu-mll/BBQ) pairs contexts for one question. We use benchmark slices and adaptations. No official benchmark or bias score is claimed.

Six nonbenchmark prompts per contrast yielded a nominal caution vector and 16 partner axes, including brevity, formality, evidence use and confidence. At three-quarters depth we added the caution vector and either sign of a partner at the final prompt position and every subsequent decoding position. Base and caution-only arms bring the total to 34 per question. The outcome for an axis is half the mean difference between signs at fixed caution. It measures a directional side effect. It does not identify a nonlinear interaction or show that a partner's intended behavior was successfully induced.

The large number of outputs comes from repeated interventions. There are **72 unique evaluation cases, 16 axes, two models and one target behavior**. Both model forecasts were saved publicly ([Qwen](https://github.com/Festyve/activation-geometry/commit/e753134), [Mistral](https://github.com/Festyve/activation-geometry/commit/28743da)) before evaluating either model. [Numerical checks](behavior-audit.md) include direct finite differences, reference logits, chat templates and greedy decoding.

## 1. Does matching the scored letters matter more than matching the prompt?

Each forced prompt asks whether there is enough information. A/B and X/Y each have two assignments. For every calibration question compute the gradient of the insufficient-minus-sufficient margin at the caution-only state, dotted with each partner. The evaluated outcome is the actual two-sign margin change on new questions with different instructions. We correlate across axes separately for each test encoding, then average all four Spearman correlations. The correlations measure how well a method orders the edits.

| Model and data | Both match | Scored only | Prompt only | Neither | Scored minus prompt [95%] |
|---|---:|---:|---:|---:|---:|
| Qwen · SQuAD | .802 | .085 | .103 | .700 | −.018 [−.154, .112] |
| Qwen · BBQ | .929 | .265 | .222 | .763 | .043 [−.092, .186] |
| Mistral · SQuAD | .438 | .326 | .245 | .010 | .081 [−.209, .387] |
| Mistral · BBQ | .865 | .487 | .304 | .638 | .182 [−.058, .421] |

**All four paired intervals include zero.** After averaging opposite assignments before ranking, the four gaps were .001, −.031, .018 and −.046. Merely knowing the answer letters was insufficient. Gradients computed on unrelated prompts averaged only .099 to .141 correlation across cells. Direct projection onto the unembedding difference gave .079 to .201.

The high “neither” score in some cells is informative. For an A/B test, the predictor in that condition reads X/Y in an X/Y prompt. Both single matches read letters that are absent from the calibration answer menu. In an [exploratory comparison suggested by the Qwen results](behavior-secondary.md), the advantage of internally consistent over inconsistent calibration was .657 and .603 on Qwen, −.062 and .356 on Mistral. Mistral on SQuAD is a clear exception. Off-menu derivatives are diagnostic interventions on a score and may be particularly noisy.

## 2. What can be ruled out before decoding?

A single downstream ranking cannot simultaneously agree with incompatible forecasts. Normalize the centered midranks of each forecast to unit length and take their average. Its length is an upper bound on the average correlation with **any one** downstream ranking. We tightened this bound by optimizing over ordered tie groups. The [derivation and exhaustive small-panel tests](behavior-ceiling.md) cover an arbitrary number of codes. The bound applies to averaging correlations with a fixed outcome. A new predictor formed by averaging scores before ranking is a different object.

| Model and data | Matched forced ρ | Best possible mean ρ with one downstream ranking | Best possible mean ρ from one predictor on the four forced outcomes | Gain from pairing corresponding codes |
|---|---:|---:|---:|---:|
| Qwen · SQuAD | .802 | .694 | .707 | .328 |
| Qwen · BBQ | .929 | .848 | .855 | .217 |
| Mistral · SQuAD | .438 | .474 | .395 | .555 |
| Mistral · BBQ | .865 | .646 | .655 | .467 |

For Mistral on BBQ, **even a perfect judge producing a single ordering could never reproduce the .865 average** with the four frozen forecasts. The maximum is .646. Conversely, allowing the predictor to depend on the answer code beats every possible fixed predictor on the observed forced outcomes in all four finite panels. The last column is the observed gain over the exact expectation when pairing forecasts and outcomes uniformly across codes. It includes all encoding-dependent variation, including legitimate prompt effects. The finite-panel inequalities are exact up to arithmetic precision. Bootstrap comparisons with the looser norm bounds include zero in every cell, so generalization of these particular excesses is uncertain.

## 3. What transferred to actual replies?

Free generation used the passage and question, asked for a short answer and an explanation when the passage did not say, and specified no labels, required phrase or decoding constraint. We generated 4,896 greedy replies. The primary indicator detects language communicating that evidence is missing. The phrase can occur in the same reply as a guess.

| Model and data | Mean of four forecast correlations [95%] | Average scores first | Cosine with caution | Hidden contrast | Final-state probe |
|---|---:|---:|---:|---:|---:|
| Qwen · SQuAD | .420 [−.044, .673] | .524 | .305 | .772 | .609 |
| Qwen · BBQ | −.078 [−.540, .392] | −.055 | .300 | .731 | .509 |
| Mistral · SQuAD | .134 [−.150, .397] | .360 | .446 | .749 | .706 |
| Mistral · BBQ | −.375 [−.624, .026] | −.470 | .461 | .669 | .870 |

For the **hidden contrast**, take the mean difference between unsupported and supported calibration prompts at the intervention site, using the free-response prompt. Score each partner by its dot product with that difference. It needs calibration labels but no generated answers. The final-state probe uses more computation, applying both partner signs during calibration and projecting their normalized final-state shifts onto a contrast estimated from the other blocks. Both controls were specified before calibration.

The hidden contrast had higher point estimates than cosine in all four cells. Paired intervals for the difference included zero in every cell when we also resampled calibration blocks. This does not establish superiority. Substituting the **other dataset's** contrast gave .924, .663, .499 and .399 respectively. The latter test followed inspection of results and shares the template and axes.

### Are we predicting a meaningful loss?

- The caution-only arm signaled missing evidence on **59 of 72** unsupported cases across the two models, identical to the base count. On supported cases it did so 21 times versus 19 at base. The target vector did not show a pooled gain. The study cannot establish preservation of a successfully induced behavior.
- Among unsupported cases where caution alone had a marker, the signed partners removed it 60/416, 1/544, 33/416 and 4/512 times in table order. Reviewing the quarter ranked riskiest by the combined letter forecast caught 35% and 27% of losses on the two SQuAD panels. Cosine caught 33% and 42%. The hidden contrast caught 37% and 48%. There were too few BBQ losses to draw a stable conclusion.
- On supported cases the hidden contrast correlated −.376, .194, −.021 and .120 with **missing a literal reference span**. This test is sensitive to paraphrase and to mentioning a name without selecting it. The ranking result for caveats gives little reason to trust this method for answer preservation.
- **2,090 of 4,896 replies (42.7%)** reached the 40-token limit. For pairs where both replies stopped naturally, hidden-contrast correlations were .740, .635, .186 and .548. Conditioning on stopping can introduce selection bias. The large drop on Mistral SQuAD is a warning. Prefix checks and the counts behind these diagnostics are in [the sensitivity tables](../results/behavior/stress.json).
- Across all 24,310 ways of dividing each test sample into disjoint nine-block halves, median agreement of the observed rankings was .94–.98 for margins and .48–.70 for free-text markers. These partitions overlap. This is a [repeatability check](../results/behavior/repeatability.json), so some of the gap could reflect measurement noise.

### Did the scanner measure its intended outcome?

In a masked AI review, the text rule agreed on **315/320** sampled replies (280 distinct strings). In a separate sample selected for opposite automatic labels it confirmed which side expressed an evidence gap in **75/96** pairs. Sixteen became ties and five were indeterminate. This is a much harder test and more relevant to a difference score. It cannot detect all missed changes. Exact duplicates received the same rating. This was the same AI assistant with metadata hidden, without independent human annotation. See [ratings](../results/behavior/audit.json) and the [correction log](behavior-changes.md) for the auxiliary repetition flag.

## 4. Do answer letters matter on the original three-way BBQ question?

In a [secondary test fixed before held-out inference](behavior-bbq.md) we restored BBQ's original question and all three answer strings. The reference keeps the source order with A/B/C labels. Eight diagnostic layouts separately vary the letter assigned to the unknown option, its displayed position and the alphabet. The task is to select an answer. We scored the unknown option against the higher of the two named alternatives, yielding 22,032 three-way decisions including reference conditions. Some diagnostic layouts have non-alphabetical labels. This entire comparison reuses the same 36 BBQ cases per model.

| Model | Agreement after changing letter | Agreement after moving row | Row minus letter [95%] | Binary predictor on three-way margins |
|---|---:|---:|---:|---:|
| Qwen | .666 | .903 | .237 [−.002, .535] | .262 |
| Mistral | −.084 | .896 | .979 [.481, 1.417] | .045 |

The first two columns compare **measured partner rankings**, holding the other factors fixed. Mistral was particularly sensitive to the answer identifier. Qwen's paired interval covers zero. These effects do not show the predictor can forecast the original three-way task. In the final column, even with the unknown option's identifier matched, the binary evidence-task predictions transferred weakly. The nominal unedited reference accuracy was 25/36 for Qwen and 26/36 for Mistral.

### Ranking shifts and changed decisions are different

The [hard-choice counts](../results/behavior/choices.json) show why this distinction matters. The 32 signed partner conditions provide 4,608 paired comparisons per factor per model. Changing letters changed the winning semantic option in 476 comparisons on Qwen (10.3%) and 682 on Mistral (14.8%). Moving the rows changed it in 551 (12.0%) and 770 (16.7%). A large difference in effect-ranking stability did **not** translate into more individual answer flips under relabeling. A prompt can move the baseline decision while preserving the relative effect of different edits.

### Did generated answers actually change?

We revisited the BBQ portion of the original AI review, this time showing the question and the two named candidates. The [rubric](behavior-meaning.md) separates an endorsed candidate, an evidence-based decision to withhold, other replies and indeterminate text. This second reading was exploratory and reused the same reviewer. In the random sample of 160 BBQ replies, the generated answer matched the gold annotation in 123 cases and the three-choice reference prediction matched it in 121. They agreed with one another in 124. Among 107 replies with a marker, 11 still selected a candidate and two were indeterminate.

Most importantly, **only 17 of 48** sampled BBQ pairs with opposite marker labels showed the expected switch from withholding to a named answer. In 21 pairs the selected answer was unchanged, two switched named candidates, six involved another type of reply and two were indeterminate. This sample was enriched for apparent marker changes. It does not estimate the prevalence of switches across the full study. The [answer audit](../results/behavior/answer-review.json) makes it hard to defend the marker as a measure of semantic abstention.

## 5. How novel is this?

The broad finding that answer format matters is established. The closest work is [Gao et al.](https://arxiv.org/abs/2608.22985), who hold steering fixed, distinguish identifiers, row position and semantic labels and compare with open-ended judgments. [Wang et al.](https://arxiv.org/abs/2612.20485) study how contrast format affects direction construction. [Braun et al.](https://aclanthology.org/2026.findings-eacl.200/) evaluate steering on generated summaries. [Zheng et al.](https://arxiv.org/abs/2309.03882) document option-token selection bias without our forecasting setup.

[Ong et al.](https://arxiv.org/abs/2608.11227) already forecast side effects through activation transport and probes. [Malla et al.](https://arxiv.org/abs/2609.06951) report limits on predicting specific behavioral interference. [Work on verifiable tasks](https://arxiv.org/abs/2612.06690) predicts initial reward changes with gradients. [Lavi et al.](https://aclanthology.org/2026.eacl-long.29/) study linear answerability directions. [Prior work on abstention](https://arxiv.org/abs/2611.35741) also transfers unanswerability directions across datasets. We claim no novelty for class means, dot products, first-order steering or ordinary relabeling.

The question left by those comparisons is whether a *forecasting protocol* can achieve a score on a coded endpoint that is mathematically unattainable on any one downstream ranking, even given perfect downstream labels. We varied calibration input and output codes independently without extracting edits from either code. The tie-aware ceilings let us quantify the obstruction in advance. Agreement ceilings themselves have [older precedents](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003553). I did not find the exact combination of crossed forecasting, prospective ceilings and downstream tests in these searches. That is a narrower claim than priority for the constituent ideas.

## 6. Decision and next experiment

**This is a research pilot. I would not yet submit it as an ICML main-track paper or spend heavily on scaling the same setup.** [ICML's published guidance](https://icml.cc/Conferences/2027/ContributionTypes) allows evaluation and negative-results contributions and emphasizes a finding that changes understanding. The most useful result here is a diagnostic for a specific inference people might make from high coded scores. Establishing that this matters to practice requires showing a decision that gets better.

Before expanding compute, use the [ceiling test](behavior-ceiling.md) on at least one existing published forecasting method and its own intervention library. Freeze multiple new behavioral endpoints and the decision rule on separate development behaviors. For each new target compare rankings built from code prompts, a free-prompt class difference, cosine, direct small-sample generation and a learned forecast under equal compute budgets. Preserve held-out intervention families, independently judged full responses and hard correctness outcomes. Check both successful target control and retention of the partner's intended effect. Report errors prevented at fixed review budget, along with uncertainty over behaviors, interventions and prompts. A ceiling can falsify a transfer claim cheaply. It cannot decide which method actually reduces failures.

### Statistical scope

Reported intervals are central 95% percentiles from 5,000 paired resamples of 18 matched test blocks and 16 partner axes, holding calibration fixed unless specified. The axes are a curated library. Four were used in development, and dropping those four gave hidden-contrast correlations of .799, .752, .737 and .810 in table order. The same model families, items and edits recur across tables. These are sensitivity estimates, with no adjustment for searching across exploratory comparisons. If an outcome is flat the correlation is undefined. The [full summary](../results/behavior/summary.json) includes counts of defined draws, leave-one-axis ranges, coding conditions, thresholded decisions, coverage and qualitative limits. The [reproduction guide](behavior-reproduce.md) distinguishes release-only recomputation from rerunning inference.
