# A second four-query problem

This supplementary comparison was specified after developing the fixed-total design and testing software on a 0.5B model. Neither 7B model had finished downloading. No 7B outputs had been seen. Keep both original confirmatory endpoints. These new methods change what is permitted to serve as a query.

In the original problem, all four probes are orthogonal components of one decomposition, and the prediction sums their changes. Now require **each** probe to be an orthogonal projection of the same target z, but allow more than one decomposition and signed prediction weights. A projection u satisfies ⟨u,z−u⟩=0. The target is never queried by an estimator.

Draw a seeded unit vector v perpendicular to z. For squared-length share a, query az ± √(a(1−a)) ‖z‖ v and call the mean response S(a). Use the unique quadratic interpolant through the baseline, S(b/2) and S(b), evaluated at one. This uses four probes. It is exact on quadratic maps, including vector outputs. All methods operate in the final pre-normalization residual. An analogous score is computed locally.

- The main **exploratory** version uses b = 2/3. Its four queries form two complementary orthogonal splits. The sum of squared input lengths is twice ‖z‖². Also compare ordinary additive prediction averaged across these same two splits. This control uses literally identical model queries.
- For an energy-matched comparison to the original four-axis fit, use b = 1/3, giving total squared length ‖z‖². This extrapolation amplifies numerical noise more strongly.
- Compare with two off-constraint quadratic fits using edits along the target ray. Use the same two projected fractions as the b = 2/3 rule, or match the two distances to the target. These fits each require just two model calls. Add a four-call ray extrapolation through four positive Chebyshev extrema scaled to maximum ray fraction 2/3, plus the baseline. A better result for an off-constraint method will be reported.
- Use the same prompts, layers, samples, metrics and paired uncertainty as the main study. Report all contrasts as descriptive. No prediction improvement in this broadened problem will be counted as learning a more additive fixed basis.

The method uses classical interpolation and Chebyshev extrapolation. The research questions are which projection queries are necessary, how a cap on each edit affects stability, and how this theory works on finite language model activations.
