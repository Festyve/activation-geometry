# What two-dimensional activation experiments can identify

These are derivations for this study. The ingredients include classical conjugate directions, matrix diagonalization, ridge functions, and the Fisher expansion of KL. Priority for the combination is unverified.

## 1. A precise question

Fix a network site, a two-dimensional linear intervention plane with an orthonormal reference frame, and a finite list of contexts. Write the vector of centered, bias-corrected logits for context i as yᵢ(z) at displacement z. Subtract the output bias and the unembedded affine offset of final LayerNorm, then subtract the vocabulary mean. In the two families here, the result is a linear readout of the final residual (centered over hidden coordinates for LayerNorm) divided by a positive scalar. Treating the scalar as a nuisance makes sense for some questions about computation. The scalar still matters for probabilities.

Assume yᵢ is twice continuously differentiable and nonzero at the origin. Ask whether **one pair of independent, unit-length directions u and v** makes the mixed derivative vanish at the origin for every context, after allowing a separate positive smooth scalar rescaling sᵢ(z) in each context. This asks whether the second-order Taylor expansion can be split into a sum of one-variable functions in those axes. It does not require the axes to be orthogonal.

## 2. Exact criterion up to positive scalar rescaling

For one context, let P project orthogonally off span{y, ∂₁y, ∂₂y} at the origin. Define the vector-valued bilinear form

    N(u,v) = P D²y[u,v] / ‖y‖.

**Proposition.** The form N is unchanged by replacing y by s(z)y for any positive smooth s. For independent u and v, N(u,v) = 0 if and only if a positive rescaling can make the mixed derivative vanish at the evaluation point. Its norm is the minimum achievable mixed-derivative norm divided by the norm of the rescaled output at that point.

**Proof.** The span used to construct P does not change under positive scaling. By the product rule,

    D²(sy)[u,v] = s D²y[u,v] + sᵤ yᵥ + sᵥ yᵤ + sᵤᵥ y.

Projection deletes the final three terms. Dividing by ‖sy‖ cancels s. This gives a lower bound on any rescaled mixed-derivative norm. For equality set s(0)=1. Since u and v are independent, yᵤ and yᵥ span the same tangent directions as the original derivatives. Choose the three derivative coefficients to cancel the component inside span{y,yᵤ,yᵥ}. Any triple A,B,C is realizable in the coordinates z=tu+rv by taking

    s(t,r) = exp(A t + B r + (C − AB) t r).

This realizes first derivatives A and B and mixed derivative C at zero. The argument works even for dependent output tangents. It proves the claim pointwise. □

Allowing any positive scaling is more permissive than allowing the actual LayerNorm denominator alone. A nonzero residual excludes every such scaling. A zero residual cannot identify which physical operation supplied the scale. For a scalar score the span is already the entire output whenever y ≠ 0. This explains why the first pilot’s one-dimensional readout cannot by itself answer this question.

## 3. Classify every shared pair, including nonorthogonal pairs

For each output coordinate in each context express its symmetric 2×2 matrix in N as

    [[a+b, c],
     [c, a−b]].

Stack rows (a,b,c) into a matrix M. Let the two directions have angles α and β. Then

    M q = stacked N(u,v)
    q = (cos(α−β), cos(α+β), sin(α+β))ᵀ.

This follows by expanding the bilinear form. Independence is equivalent to |q₀| < 1. A candidate nonzero kernel vector k is admissible precisely when k₀² < k₁² + k₂². Normalize the last two components to length one, set α+β to their polar angle and set α−β to arccos of the normalized first component. The sign choice for the latter swaps the pair. An overall sign change of k has no effect on the unordered lines.

| Rank of M | Exact shared axes for second-order additivity up to scale |
|---|---|
| 3 | None |
| 2 | One unordered pair if the kernel line is admissible, otherwise none |
| 1 | Infinitely many. A two-dimensional kernel intersects q₀=0 in at least one line, with nearby admissible lines |
| 0 | All independent pairs |

The boundary k₀² = k₁²+k₂² only gives parallel lines. Dropping this strict condition can produce a false positive. For orthogonal axes restrict M to its last two columns B. Ranks 2, 1 and 0 of B then give none, one and all, respectively.

In real networks binary rank alone is uninformative. In this study the 3×3 Gram matrices on both held-out word splits in each model had smallest-to-largest eigenvalue ratios between 0.176 and 0.408. These are numerically substantial obstructions. They apply to the selected planes. They do not rule out other planes or other definitions of a feature.

### Quantitative estimate

For n contexts use G=MᵀM/n. The root mean square for a given pair is √(qᵀGq). For orthogonal axes with angle φ, the last two components of q are (−sin 2φ, cos 2φ). The smallest eigenvalue of the trailing 2×2 block gives minimum squared interaction. The eigenvector determines the minimizing rotation up to sign and permutation when the eigenvalues differ. A uniform random rotation has mean squared interaction equal to half the trace of that block.

For arbitrary unit directions, relax q₀ to all reals. The smallest eigenvalue of Bᵀ(I−Πₐ)B/n is a lower bound on squared interaction, where Πₐ projects onto the first column a of M. The reverse triangle inequality gives a second lower bound on RMS of max(0, σmin(B)/√n − ‖a‖/√n). We report the greater RMS bound. This is a lower bound even for nearly parallel directions. The numerical implementation avoids instantiating a vocabulary-sized projection by working with a Cholesky square root of the centered unembedding Gram matrix.

### Finite changes

For four signed interventions at (±h,±h), normalize each output vector and measure the distance from each corner to the linear span of the other three. Divide distances by four, then take RMS over corners and prompts. If separate positive scalings made the four corners additive, every such distance would vanish. The converse needs compatible signs, and for multiple rectangles it also needs consistency across shared vertices. The statistic is a diagnostic, not a global test of additivity. With independent y, yᵤ and yᵥ the distance divided by 4h² converges to ‖N(u,v)‖. Subtract the other three corners in the alternating sum and use convergence of their span. We explicitly tested this small-step limit.

## 4. When can a whole patch of activations be made additive?

This distinction matters even if all pointwise tests pass. Suppose y, yₜ, yᵣ are independent throughout an open rectangle and y is sufficiently smooth. For fixed axes, a zero projected mixed derivative throughout means

    yₜᵣ = a yₜ + b yᵣ + c y.

The coefficients now depend on location. The rescaled output sy is additively separable on the rectangle **if and only if**

    ∂ₜa = ∂ᵣb = ab + c.

Indeed, the product rule requires (log s)ᵣ=−a and (log s)ₜ=−b. Their compatibility gives the first equality. The coefficient of y requires sₜᵣ/s=−c, giving the second. Conversely these equalities allow the two first derivatives to be integrated on the rectangle and force (sy)ₜᵣ=0. Integrating again gives a sum of two one-variable functions. This is the classical [Laplace-invariant condition](https://eprints.gla.ac.uk/112436/1/112436.pdf) written for the readout. See also [projective translation nets](https://arxiv.org/abs/1802.05063).

Example. For y=(1,t,r+tr²) near zero every projected interaction vanishes because the span fills three dimensions. Here a=c=0 and b=2r/(1+2tr). At zero ∂ᵣb=2. No one smooth rescaling makes this entire patch additive in these coordinates.

## 5. Why exact additive axes are generally too much to expect

Here hold the final scale fixed and consider the last MLP with other residual terms held constant. This second argument uses the classic [uniqueness idea for ridge functions](https://www.cambridge.org/core/books/abs/ridge-functions/uniqueness/95546F16FD60F54779B2D160577B5AEB). It describes a particular neural architecture and a particular decomposition criterion.

**GELU.** A readout is a sum of terms Cⱼ GELU(wⱼ·z+bⱼ) plus an affine term, where Cⱼ is a vector. A nonzero projected input direction wⱼ is isolated if no other nonzero gate direction is parallel to it. If Cⱼ≠0, additivity on any open rectangle requires (wⱼ·u)(wⱼ·v)=0 for every isolated direction. Three distinct isolated directions therefore exclude every independent pair of axes in a plane.

To prove this, suppose DᵤDᵥ of the sum vanishes. For every other nonzero gate direction, differentiate once along a line perpendicular to it. These constant-coefficient operations commute and annihilate all other terms. Each operation contributes a nonzero scalar times one higher derivative to the isolated term. GELU is analytic and nonpolynomial, so no finite derivative vanishes on an open interval. The claimed zero product follows.

**SwiGLU.** A term has the form C (p·z+d) SiLU(w·z+b). One isolated gate with C≠0 and p independent of w already precludes an additive basis on any open rectangle. To see this, apply the same isolation argument with **two** perpendicular derivatives per other gate. These remove its linear multiplier as well. A gate with zero projected direction contributes only an affine function. For the surviving term, the coefficient of p·z after differentiation is a nonzero constant times

    (w·u)(w·v) SiLU⁽ᵐ⁺²⁾(w·z+b),

where m is the number of isolating derivatives. Vary p·z while fixing w·z to see that the product must vanish. If w·u=0, then p·u and w·v are both nonzero. The remaining term is proportional to (p·u)(w·v) SiLU⁽ᵐ⁺¹⁾ and cannot vanish on an interval. The other case is symmetric. □

The script checks projected directions numerically and verifies three nonzero output coefficients for each primary plane. Classical results motivate the proof. The pointwise projection test in sections 2–3 deals separately with arbitrary final scaling. Neither argument proves how many concepts were stored upstream.

## 6. From a fixed edit to a probability prediction

Let r be the pre-normalization residual, g the real normalization and output head, and p=softmax(g(r)). A donor supplies displacement δ in the plane. Use two separately measured residual differences along orthogonal axes to predict the full displacement. With amplitude ε the leading residual error is

    ε² (u·δ)(v·δ) D²r[u,v] + O(ε³).

For a vector d equal to Dg times that leading coefficient, the KL divergence from the joint distribution to the prediction is

    ε⁴ dᵀ(diag(p)−ppᵀ)d / 2 + O(ε⁵).

This follows by Taylor expanding log-sum-exp. Write q=(−sin 2φ,cos 2φ), b=((δ₁²−δ₂²)/2,δ₁δ₂) and K for the 2×2 Gram of Dg applied to ((r₁₁−r₂₂)/2,r₁₂) under the categorical Fisher matrix. With S=E[bbᵀ | prompt], the leading expected error coefficient is

    mean over prompts of (qᵀKq)(qᵀSq)/2.

This is a quartic in the two-vector q. The code searches one 90° period and refines local minima. Substituting the identity for K gives the displacement-only baseline. Substituting the identity for S gives the Fisher-only baseline. The expansion neglects higher derivatives, and the distribution of donor edits can shift. Its empirical advantage was inconsistent.

## Reproducibility of the mathematics

Run `python validate.py` after extraction. The script checks 700 rotated and rescaled synthetic cases, four-corner invariance, oblique lower bounds, analytic versus finite-step agreement, and example isolated gates. Numerical checks support the implementation. The derivations have not undergone peer review.
