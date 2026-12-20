# Additional controls for the two 7B models

Recorded after a development-model execution check and before loading either 7B model. These are descriptive analyses. The two comparisons in [the main plan](scale-plan.md) remain unchanged. All scores use the same held-out pairs.

## Does measuring the rest of the model help?

Ordinary mixed-curvature optimization uses the local squared norm of a block update. The error under evaluation is a KL at the end of the network. Train an alternative metric on the **96 fit prompts only**.

For each local subspace axis and each normalized sum of two axes, measure a central second difference of the final residual, before the last RMSNorm. Use a common step of half the root mean squared training displacement length. Recover mixed terms by polarization. Apply the derivative of the final RMSNorm and unembedding. Form the Gram of these ten logit vectors under the softmax covariance at the clean prompt. Divide each Gram by its full symmetric-tensor trace, so a single high-gain context cannot set the entire metric. Average the matrices. This is a finite-difference approximation, with additional training expense.

Compare three uses of that metric. First, use ordinary joint diagonalization. Second, fit one factorized basis with the actual training displacement distribution. Third, use the new metric to choose a rotation of the **original local ordinary split**, conditional on the projected displacement, preserving its component lengths. Also test a matched rotation of the downstream ordinary split against its own baseline. No method gets held-out model outputs when selecting a rotation. All use four singleton model runs at inference.

## Which orders can a rotation detect?

For every site, use float64 local evaluations on 12 fixed examples per suite. In the semantic panel use the first held-out reciprocal pair per task. For natural text use the first 12 held-out examples. Compare sums of singleton responses from the original ordinary split, the length-preserving random rotation and the random orthogonal column rotation fixing the all-ones vector. Also compare the latter two column orientations after averaging each with its reflection through the centroid. Here the two column orientations are identity and the random column rotation. Vary step by powers of two from one to 1/64. The small-step powers expected for **norms** are 2 for the length-preserving rotation, 3 for the column rotation and 4 for its symmetrized version, if the first allowed term survives. Report the slopes of the aggregated root mean square contrasts. This is a local diagnostic, separate from the KL results. We will also compare changes in singleton sums at the full step, locally and after propagation.

These tests concern the unweighted sum of four effects at the corner. They are not an evaluation of the optimal fit over all subsets in [Behavioral Compositionality](https://arxiv.org/abs/2610.21261).
