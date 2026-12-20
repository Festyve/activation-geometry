# When do LLM activations have a preferred set of features?

**Research lead · December 19, 2026**

Two interpreters can extract different feature directions from the same model. A reasonable next check is whether their directions span the same plane. The harder question is whether the **model’s own computation** gives us grounds to prefer one set of directions inside it.

I would ask whether a basis selected from downstream behavior predicts independent effects on new tasks. I would also ask where that independence first breaks down. The output normalization alone can change the apparent answer in a small pilot below. This is a hypothesis for further testing.

## What prior work already covers

- [Open Problems in Mechanistic Interpretability](https://arxiv.org/html/2501.16496v1) reviews the gap between finding directions and explaining what the weights do with them. [Unstable Features, Reproducible Subspaces](https://arxiv.org/abs/2606.12138) reports that some unstable sparse autoencoder features concentrate in reproducible subspaces. Their individual effects are often weak, so checking the causal importance of a candidate plane comes first.
- [Engels et al.](https://arxiv.org/abs/2405.14860) find circular calendar features and test them with interventions. Their definition of irreducibility concerns independence and co-occurrence. Our narrower property is whether a chosen downstream score adds the effects of two coordinates.
- [The Local Interaction Basis](https://arxiv.org/abs/2405.10928) and [Jacobian SAEs](https://arxiv.org/abs/2502.18147) already use derivatives to study how networks compute. [Sparse additive function decompositions facing basis transforms](https://arxiv.org/abs/2403.15563) already uses mixed derivatives and joint block diagonalization to find additive structure. [Maehara and Murota](https://doi.org/10.1137/090779966) give a general matrix algorithm. I would not claim a new diagonalization method.
- [The Curse of Multiple Mediators](https://arxiv.org/abs/2606.27510) studies interactions in activation patching. [Anthropic’s review of self-repair](https://transformer-circuits.pub/2024/march-update) describes LayerNorm changing apparent intervention effects. The proposed contribution would be to predict **whether feature disagreements can be resolved, which consumer of the representation resolves them, and when the answer transfers**.
- Reading activations in English is a related problem. [Activation Oracles](https://proceedings.mlr.press/v306/karvonen26a.html) and [natural language autoencoders](https://transformer-circuits.pub/2026/nla/) already do this. [Li et al.](https://proceedings.mlr.press/v306/li26k.html) show how a reader’s own knowledge can contaminate the interpretation. Fluent descriptions cannot settle the choice of basis.

## A test with a narrow, falsifiable claim

Fix an activation site, a two-dimensional plane with an orthonormal reference basis, a set of prompts, and one real-valued score per prompt. Let fᵢ(z) be that score after adding a vector z in the plane to the activation for prompt i. All other inputs stay fixed. A simple, testable model says that there are two fixed independent directions u and v such that

    fᵢ(su + tv) = constantᵢ + gᵢ(s) + hᵢ(t)

near the origin for every prompt. The functions may vary across prompts. If the model holds and the scores are twice differentiable, uᵀHᵢv must be zero for every Hessian Hᵢ at the origin. A positive minimum over bases rules out this particular additive model. A zero at the sampled points is only a necessary condition. Repeat at other points and with finite interventions.

**Three outcomes.** When only a narrow set of orthogonal rotations gives negligible interaction, test whether these axes replicate. When all rotations do, this test cannot select axes. When even the best rotation produces a substantial interaction, check nonorthogonal axes and competing explanations. Generic nonlinearities, joint use of independently stored variables, and perturbations outside the model’s usual activation distribution can all give positive results.

### Calculation in two dimensions

Write Hᵢ as [[aᵢ+bᵢ, cᵢ], [cᵢ, aᵢ−bᵢ]]. Stack the columns b and c into B and let n be the number of prompts. For unit vectors at angles α and β, the vector of mixed derivatives is

    a cos(α−β) + B [cos(α+β), sin(α+β)]ᵀ.

For orthogonal directions the first term vanishes. The minimum and maximum root mean square (RMS) interactions are the square roots of the smallest and largest eigenvalues of BᵀB/n. For arbitrary unit directions, project B off the column a, taking the identity projection when a is zero. The smallest singular value of the projected B divided by √n is a lower bound because projection cannot increase the norm. A second bound follows by subtracting ‖a‖/√n from the orthogonal minimum and clipping at zero. The code uses the larger bound. These are deterministic statements for the measured Hessians. Sampling error and numerical error require separate treatment.

### Controlled example

Use the same isotropic Gaussian z=(x,y) and two equally likely prompts. Define D=(x²−y²)/2, X=xy and R=(x²+y²)/2. For every choice below, the population gradient second moment averaged over z is the identity. A pooled first-order metric cannot distinguish them.

| Scores for the two prompts | Minimum RMS, orthogonal | Maximum RMS, orthogonal | Lower bound, all unit directions |
|---|---:|---:|---:|
| D and −D | 0 | 1 | 0 |
| R and −R | 0 | 0 | 0 |
| D and X | 0.7071 | 0.7071 | 0.7071 |

In the last row, the mixed derivatives are cos(α+β) and sin(α+β). Their squares sum to one. This directly proves that even an oblique basis cannot make both computations additive. Conversely, a network could compute x and y separately and then multiply them. Rejecting additive use does **not** establish one indivisible stored concept.

The included synthetic script checked all three cases under 100 random rotations each. It recovered the Hessians by finite differences and checked the selected directions on fresh samples. This validates the calculation in a constructed example.

## Exploratory run on a pretrained transformer

I used [EleutherAI’s Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m) with a custom NumPy forward pass, reading the official half-precision weights into double precision. I checked the analytic mixed derivatives against numerical differences. I have not cross-checked the forward pass against the Transformers implementation.

**Task selection.** In initial tests the model scored 0/15 on longer comma-separated month sequences and 0/15 on number sequences within 12 choices. I also explored simple list and repetition formats without finding reliable performance. I switched to common word pairs, where the model picked the designated completion on 47 of 48 prompts among 12 candidates. This is exploratory task selection. Some combinations are awkward, such as travel prefixes paired with “World War.” The score tests word association, not general reasoning.

**Site and outcome.** I perturbed the normalized input to the final feedforward network at the last token. This leaves the parallel attention branch intact. The score was the target logit minus the average logit over the 12 choices. I used the leading two principal components from fitting prompts, a convenient proxy that carries no guarantee of semantic meaning. I compared 100 random orthonormal planes with the same step length. They were not individually matched for sensitivity or activation density.

**Procedure.** For each plane I fitted the orthogonal rotation minimizing RMS mixed curvature on the fitting prompts. I did that separately for the intact model and a control where the final LayerNorm denominator stays at its unperturbed value for each prompt. This control is a different function. Its purpose is to localize sensitivity to the normalization step. For each held-out prompt, I measured the four-corner contrast

    [f(+hu+hv) − f(+hu−hv) − f(−hu+hv) + f(−hu−hv)] / 4.

For small h this approximates h² uᵀHv. The step was one quarter of the RMS standard deviation along the two fitted principal axes. The table reports RMS contrasts in logit units. Numbers in parentheses count random planes with interaction at least as large as the fitted PCA plane, out of 100. They are descriptive ranks, not p-values.

| Fit → test | Intact model | Fixed normalization scale |
|---|---:|---:|
| Same 12 pairs, new prefixes | 0.00786 (3) | 0.00258 (100) |
| Even → odd pair indices | 0.01313 (25) | 0.00529 (92) |
| Odd → even pair indices | 0.01172 (24) | 0.00910 (39) |

The first split fits “I live in” and “We visited” and tests “They went to” and “He is from.” Splits two and three fit six pairs with all prefixes and test the other six. Planes and step sizes are refitted for each split. The same prefix-split ranking pattern held at half and double the step. The contrast for familiar pairs is small compared with the typical single-direction response of 0.132 logits in the intact model. The stronger result weakens on disjoint pairs. This run gives **no reliable evidence of an indivisible concept**. It shows why a convincing experiment should report these controls.

## The experiment worth doing

1. **Find a disagreement.** At multiple layers in at least two larger model families, train or reuse independent sparse autoencoders. Find subspaces that replicate across seeds while the individual directions disagree. Check that replacing the subspace with naturally occurring values alters a specific behavior. Include stable features, random planes matched for first-order effects, and known synthetic mechanisms.
2. **Separate encoding from use.** Independently change two input factors in a factorial design. Measure the directions each factor writes into the plane. Then estimate additive separability at several downstream consumers, before and after normalization. Two stable writing directions followed by a multiplication give a different explanation from a continuously rotating code. In higher dimensions test blocks and explicitly allow inconclusive results.
3. **Make a prediction before testing.** Choose the basis, layer, step sizes and tolerance on discovery data. On new entities and new tasks, predict the joint effect from the two individual effects. Compare against the autoencoder axes, PCA, random rotations, and a Jacobian-based basis. Verify with matched natural substitutions and dose sweeps. Bootstrap by entity and task family. Record the best achievable score separately from the score of the frozen discovery basis.
4. **Decide what would kill the claim.** If gains disappear on held-out entities or can be reproduced by sensitivity-matched random planes, drop the claim of privileged coordinates. If the apparent interaction arises only at normalization, report it as a property of the readout. If axes learned at one consumer predict interventions at unseen consumers across model families, that would be strong positive evidence for reusable computational units.

[ICML’s review criteria](https://icml.cc/Conferences/2026/ReviewerInstructions) reward soundness, presentation, significance, and originality. The [2026 award selection](https://blog.icml.cc/2026/07/05/announcing-the-icml-2026-awards/) also emphasized durability and broad interest. A validated method that tells researchers when to trust a feature could meet that ambition. A two-dimensional diagnostic and this pilot alone fall short.

## Reproduction

The accompanying archive contains the two scripts and raw results. It omits model weights. Python 3.11 and NumPy 2.4.6 were used. From the extracted directory, run the following with NumPy installed. The pilot verifies the SHA-256 digests of all three downloaded files.

```sh
python3 activation_test.py
mkdir -p weights
for file in model.safetensors config.json tokenizer.json
do
    curl -fLsS "https://huggingface.co/EleutherAI/pythia-14m/resolve/main/$file" -o "weights/$file"
done
python3 pythia_pilot.py weights
```

The raw log reports best and worst orthogonal RMS curvature on the test data, a lower bound for oblique directions, and the test curvature with the training rotation. The last four columns give the single-direction scale and finite contrasts at half, base, and double step. The pilot uses fixed token IDs from the vocabulary for words with leading spaces and literal commas.
