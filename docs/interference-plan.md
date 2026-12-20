# Can a library predict which edits will break each other?

Written before running the new steering experiments, December 20, 2026. This is a new pilot, separate from the earlier decomposition and 7B studies. This file fixes the question and splits. We will choose hyperparameters on development concepts and record a second lock before scoring the test pairs.

## What is already known?

- [Ong et al.](https://arxiv.org/abs/2608.11227) forecast directed effects of single steers on other behaviors with a learned linear transport and behavior probes. They hold out a row or column. [Malla et al.](https://arxiv.org/abs/2609.06951) hold out behaviors, find weak prediction from geometry and study drift under random perturbations. Both use generated responses.
- [Interference-Aware Composition](https://aclanthology.org/2026.findings-emnlp.1024/) allocates steering strength using a symmetric logit Jacobian Gram matrix and scales edits during decoding. [POLAR](https://arxiv.org/abs/2612.24285) reconciles independently learned modules. [Orthogonal and Parametrized Multi-Attribute Steering](https://arxiv.org/abs/2610.37517) tackles entangled directions.
- [Gradient alignment](https://arxiv.org/abs/2612.06690) already explains first-order steerability. [Preference steering](https://research.google/pubs/personalizing-llms-with-preference-based-activation-steering/) is an existing use case.

We take no priority for forecasting, gradient alignment, multi-attribute control or holding out a behavior. The narrower question is whether a small summary made **at each edit in isolation** can replace pair-specific pilots for predicting and preventing the loss of already successful choices. Both members of a test pair are excluded from method selection. A directed response measured at a successful edit may capture vulnerabilities that a clean derivative misses. We have not verified an exact precedent. A difference of protocol alone would be a weak contribution.

## Decision problem

A publisher constructs a contrastive steering vector and a compact description of how its own objective changes with additional edits. Each concept gets independent calibration prompts. A composer sees only these summaries and must choose one common vector per pair without running the pair or seeing test prompts, answers or gradients. It cannot route on the question. Testing all pairs after freezing the predictions supplies ground truth. This setup requires white-box access at publication time. Unseen means unseen by the design or fitting of the combination rule. Each new concept still has examples.

Use a controlled preference task with two plausible candidate continuations and no objectively correct default. An edit should make one semantic category win. Separate a repeated-answer setting from the harder setting where the words change after calibration. Build 10 development and 24 evaluation contrasts. Use every within-split pair. All calibration, extraction and evaluation prompt templates differ. Compare a base Qwen2.5-0.5B model to SmolLM2-1.7B with the same split. Select settings on development alone. Use a common norm budget for all pair repairs. No paid compute.

- Predict loss of a singleton win under naive addition. Include cosine, size, singleton fragility, output geometry and a clean-gradient forecast. Check whether a forecast can rank different partners for a fixed recipient.
- Prevent failures. Count rescues and new failures, including net success on both objectives. Compare equal addition, simple reweighting and independently retuning each component. Check whether any gain survives a strong first-order baseline and carries to held-out words. Check unrelated text for side effects.
- Quantify dependence by omitting whole concepts and resampling concepts rather than treating pairs as independent. Report raw counts and the cost of the summaries.
- A small change to logit error alone will not count as evidence of practical significance. A persuasive result should improve decisions on new words, replicate, survive the controls and preserve unrelated text. A later test on open generation, stronger models and external data would still be required.

These are two separate prompts under a static intervention. They test compatible retrieval of two preferences. They cannot establish joint satisfaction in one unconstrained generation. Stop short of any deployment or conference claim on this basis.
