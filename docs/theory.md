# When do coordinate effects add up to a common gain?

This note gives the arguments used in the natural-text study. Results 1–3 concern arbitrary fixed independent axes. Result 4 concerns the finite test. Results 5–7 address the separate problem of finding axes. The results use elementary calculus, classical conjugate-net geometry and spectral optimization. [Prior art](prior-art.md) discusses overlap. The numbering denotes statements in this note, without a priority claim.

## Setup

Let $y: B\subset\mathbb R^d\to\mathbb R^m$ be nonzero and $C^3$, and set $q=y/\|y\|$. One context gives one such map. Use coordinates along an arbitrary fixed frame of independent input directions. A positive **lift** is $s q$ with $s>0$. An additive lift takes the form $c+\sum_i f_i(x_i)$ for vector-valued functions $f_i$. On a rectangular box, this is equivalent to all its mixed second derivatives vanishing throughout the box. The derivative in direction $i$ then depends only on coordinate $i$ and can be integrated separately.

A direction in this note is a line in an intervention subspace. A lift is a mathematical nuisance parameter. In a transformer, rescaling a residual vector can change the next residual update, and rescaling logits can change probabilities. The experiments therefore evaluate true probability changes separately.

## 1. Pointwise loss for shared scaling

Write $T_i=q_i$, $h_{ij}=\langle q_i,q_j\rangle$, and $B_{ij}=q_{ij}+h_{ij}q$. Subscripts denote differentiation. For each pair $i<j$ let

$$
R_{ij}(g)=B_{ij}+g_i T_j+g_j T_i,\qquad
E_{\rm shared}=\min_{g\in\mathbb R^d}\sum_{i<j}\|R_{ij}(g)\|^2 .
$$

**Claim.** At a single point this equals the least sum of squared mixed derivatives of any positive lift divided by its squared norm. Zero is equivalent to second-order additivity up to scale there. This does not require full rank. It is unchanged by multiplying $y$ by an arbitrary positive smooth function.

**Proof.** At the point, prescribe $s=1$ and $s_i=g_i$. The tangential part orthogonal to $q$ of $(sq)_{ij}$ is $R_{ij}(g)$. Its radial part is $(s_{ij}-h_{ij})q$. Every mixed $s_{ij}$ can be set independently to $h_{ij}$ using an exponential of a quadratic with mixed log coefficient $h_{ij}-g_i g_j$. Minimizing the remaining quadratic gives the claim. Invariance follows immediately from the definition of $q$. When fitting multiple contexts, take a different $g$ per context, with a single common input frame.

**Computation.** Let $J=y'$ and $H=y''$. One can replace $B_{ij}$ in this minimization by $\widetilde B_{ij}=(I-qq^\top)H_{ij}/\|y\|$. Indeed the difference is of the form $a_iT_j+a_jT_i$ with $a_i=\partial_i\log\|y\|$. It merely translates the unknown. The code stores the Gram matrices of $T$, $\widetilde B$, and their cross products. If $L_{ij}=\langle T_i,T_j\rangle$ and $r_i=\sum_{j\ne i}\langle\widetilde B_{ij},T_j\rangle$, the normal matrix $W$ has diagonal $\operatorname{tr} L-L_{ii}$ and off-diagonal $L_{ij}$. Thus

$$
E_{\rm shared}=\sum_{i<j}\|\widetilde B_{ij}\|^2-r^\top W^\dagger r .
$$

The pseudoinverse handles rank loss. This is one $d\times d$ solve for the whole context. [The tests](../test_geometry.py) compare the shortcut to a direct solve with independent radial unknowns for each pair.

### Two distinct ways a pairwise test can fail

Let $N_{ij}$ project $\widetilde B_{ij}$ off **all** the $T_k$. Let the pair loss project each $\widetilde B_{ij}$ off only $T_i,T_j$. Then

$$
E_{\rm normal}=\sum_{i<j}\|N_{ij}\|^2
\le E_{\rm pair}\le E_{\rm shared}.
$$

Both inequalities are equalities for $d=2$. For $d=3$ set $y(0)=e_0,\ y_i=e_i,\ H_{ii}=i e_4$ in $\mathbb R^5$ with all unlisted mixed terms zero. These jets are realized by a quadratic map. The diagonal normal form has simple spectrum, fixing its orthogonal diagonalizing frame up to signs and permutations.

- With $H_{12}=e_3$, the normal loss is zero and pair loss is one. The third tangent cannot be removed by rescaling this pair.
- With $H_{12}=e_2$, every pair separately has zero loss. Pair 12 wants $g_1=-1$ while pair 13 wants $g_1=0$. The shared loss is $1/2$. In particular there is **no orthogonal frame** of zero shared loss. A frame would have to diagonalize the simple normal form first.

For full column rank of $T$, each pair has a unique pair of least-squares coefficients $a_{ij}\in\mathbb R^2$. Pythagoras gives an additional interpretation. The shared loss minus pair loss is exactly $\min_g\sum_{i<j}\|(T_j,T_i)((g_i,g_j)^\top-a_{ij})\|^2$. This measures disagreement between estimates of the same scale derivative. If $T$ has orthonormal columns, it is the sum of within-coordinate squared deviations from their respective means.

## 2. A third coordinate makes compatibility automatic

This is a specialization of [the multidimensional Darboux equations](https://ocnmp.episciences.org/12932/pdf#page=10). The [literature note](prior-art.md) gives the substitution.

**Claim.** Suppose $d\ge3$, $B$ is an open rectangular box, and $T$ has full column rank throughout $B$. Fix the frame throughout. A positive additive lift exists on $B$ if and only if $E_{\rm shared}(x)=0$ at **every** point. It is unique up to a constant positive multiplier.

**Proof.** Necessity is the product rule. For sufficiency the pointwise solutions $g(x)$ are unique because $g_iT_j+g_jT_i=0$ for all pairs implies $g=0$. They are $C^1$ by the full-rank normal equations. Use symmetric indices $R_{ji}=R_{ij}$ and put

$$
D_{ij}=\partial_jg_i+g_i g_j-h_{ij}.
$$

For three distinct indices, differentiate $q_{ij}=R_{ij}-g_iq_j-g_jq_i-h_{ij}q$ in $k$ and subtract the corresponding derivative of $q_{kj}$ in $i$. Equality of third derivatives gives, modulo the radial vector $q$,

$$
0=(\partial_i g_k-\partial_k g_i)T_j-D_{jk}T_i+D_{ji}T_k
 +\partial_kR_{ij}-\partial_iR_{kj}-g_iR_{jk}+g_kR_{ij}. \tag{1}
$$

Here $R$ is identically zero. Independence of the three tangent columns forces $\partial_i g_k=\partial_k g_i$ and $D_{jk}=0$. A third index can be chosen for every pair. On a box the closed field has a potential $\phi$, with $\nabla\phi=g$. Taking $s=\exp\phi$ gives $(sq)_{ij}=s(R_{ij}+D_{ij}q)=0$ for $i\ne j$. Uniqueness follows from uniqueness of $g$ and connectedness.

**Why dimension matters.** On a small box about zero use the unnormalized map $y(x,t)=(1,x,t+xt^2)$. Its projective differential has rank two. At every point the pointwise loss vanishes, since $y,y_x,y_t$ span the output. A positive multiplier $a$ giving $(ay)_{xt}=0$ would have to satisfy $a_{xt}=0,\ a_t=0,\ \partial_x\log a=-2t/(1+2xt)$ by the three components. The last condition depends on $t$ while $a_t=0$. No such lift exists. A pointwise test on finitely many prompts also gives no neighborhood guarantee in any dimension.

## 3. A quantitative bound under approximate compatibility

Here is a sufficient bound, deliberately conservative. Use a box containing the origin on which $\|x\|_1\le r$. Suppose $\sigma_{\min}(T)\ge\mu>0$, $\|T_i\|\le L$, $|g_i|\le G$, $\|R_{ij}\|\le\epsilon$ and $\|\partial_kR_{ij}\|\le\eta$ for distinct indices. Set

$$
\delta=2(\eta+G\epsilon)/\mu,\qquad
\phi(x)=\int_0^1 g(tx)\cdot x\,dt,\quad s=e^\phi,\quad F=s q.
$$

Then for $d\ge3$,

$$
\left\|F(x)-F(0)-\sum_i(F(x_i e_i)-F(0))\right\|
\le e^{Gr}r^2\left[\delta+\tfrac12\{\epsilon+\delta+\tfrac12r\delta(L+G)\}\right].
$$

**Proof.** Project (1) off $q$ and apply the pseudoinverse of $T$. Each displayed curl component and each off-diagonal $D_{ij}$ has absolute value at most $\delta$. Differentiating the radial integral, then subtracting $\int_0^1 \frac{d}{dt}(t g_i(tx))\,dt$, gives $|\partial_i\phi-g_i|\le r\delta/2$. Use the auxiliary fields $V_i=s(q_i+g_iq)$. Both

$$
\|\partial_i F-V_i\|\le e^{Gr}r\delta/2,\qquad
\|\partial_jV_i\|\le e^{Gr}\{\epsilon+\delta+r\delta(L+G)/2\},\quad i\ne j
$$

follow by expansion. In the second bound, the terms with $\partial_j\phi$ replaced by $g_j$ sum to $s(R_{ij}+D_{ij}q)$. Integrate along the coordinate path from zero to $x$. Compare each edge to its translate on the corresponding coordinate axis using $V_i$ on both paths. The first bound costs at most $e^{Gr}r^2\delta$ total. The second is multiplied by $\sum_{j<i}|x_i x_j|\le r^2/2$. This proves the inequality without taking second derivatives of the approximate potential.

The experiments measure sampled second derivatives and finite errors. They do **not** estimate the required uniform third-derivative or conditioning bounds on a whole box. The guarantee does not apply to an unobserved region on the strength of a sample average.


## 4. Finite pair corners converge to the same loss

Fix the baseline lift at $q_0$. Use observations $q_i=q(x+t e_i)$ and $q_{ij}=q(x+t e_i+t e_j)$ in this section only. Define

$$
C(t)=\min_{a_i,b_{ij}\ge0}
\sum_{i<j}\|b_{ij}q_{ij}-a_iq_i-a_jq_j+q_0\|^2.
$$

There is one weight per singleton. A relaxed version gives each pair its own singleton weights. Nonnegativity takes the closure of the positive domain. A zero with a zero coefficient alone does not certify a positive lift. [The code](../corners.py) records when an unconstrained optimum touches the boundary and uses nonnegative least squares then.

**Claim.** At full tangent rank, $C(t)/t^4\to E_{\rm shared}$, and the analogous relaxed limit is $E_{\rm pair}$. Independent signs on the coordinate steps preserve both limits.

**Proof.** First allow real weights. Eliminate $b_{ij}$ by projecting off $q_{ij}$ with projector $\Pi_{ij}$. Write $a_i=1+t g_i$. After division by $t^2$, the constant term becomes $\Pi_{ij}(q_{ij}-q_i-q_j+q_0)/t^2\to B_{ij}$. The coefficient of $g_i$ is $-\Pi_{ij}q_i/t\to T_j$ and conversely for $g_j$. The limiting system has full column rank, so the solutions converge continuously and $a_i,b_{ij}\to1$. Positivity therefore holds for sufficiently small steps. Independent signs amount to flipping axes. Pairwise elimination has the same proof.

Pair corners alone leave arbitrary higher-order behavior possible. For example adding $x_1x_2x_3 w$ for a fixed vector $w$ to an additive map leaves all baseline pair corners unchanged. A full cube needs further assumptions, as in [the classical construction of quadrilateral nets](https://www.mathnet.ru/eng/rm5589).

## 5. Finding shared axes and excluding all perfect frames

For each output coordinate of $N$ and each context, take the symmetric $d\times d$ matrix of its second derivatives after projection. Stack their vectorizations, weighting each context by the inverse square root of the context count. Let $A$ be the resulting Gram on the space of symmetric matrices with the Frobenius inner product. This space has dimension $m=d(d+1)/2$. Equivalently we can form $A$ from dot products of projected output vectors, without storing any individual output components.

- Orthogonal frames of zero normal loss exist exactly when all these real symmetric matrices commute. Simultaneous orthogonal diagonalization follows by successively restricting to eigenspaces. If the joint eigenvalue signatures are distinct, the frame is determined up to a signed permutation. Test the common-scale equations in this frame to decide exactness of the **shared** loss. Degenerate eigenspaces can require a further search.
- For independent axes, zero normal loss implies simultaneous diagonalization by congruence. This requires $\operatorname{rank}(A)\le d$ because invertible congruence preserves the dimension of the spanned matrix space. Rank at most $d$ is only necessary.
- Let $k=d(d-1)/2$. For orthogonal $U$, the $k$ unit symmetrized mixed products are orthonormal and traceless. Twice the normal loss is the trace of $A$ on their span. It is bounded below by the sum of the smallest $k$ eigenvalues of the compression of $A$ to traceless matrices. For a Haar frame the expectation of twice the loss is $k/(m-1)$ times that compressed trace. Indeed conjugation by orthogonal matrices acts irreducibly on the traceless symmetric matrices. To see this, diagonalize any nonzero member of an invariant subspace, subtract a transposition of two unequal entries and permute to get all traceless diagonal matrices. Plane rotations then generate all mixed components. The averaged projector is scalar on this space by its invariant eigenspaces.
- For any invertible $U$, twice the loss is at least $\sigma_{\min}(U)^4$ times the sum of the smallest $k$ eigenvalues of **uncompressed** $A$. The mixed columns are now the images of an orthonormal set under $X\mapsto UXU^\top$, whose minimum singular value is $\sigma_{\min}(U)^2$. Apply the same trace bound to their span. Without conditioning or scale constraints this lower bound can approach zero.

We fit orthogonal frames with cyclic Jacobi sweeps. Rotating a pair through angle $\theta$ changes the half-difference of diagonal entries into $b\cos(2\theta)+c\sin(2\theta)$ with $b=(H_{ii}-H_{jj})/2$ and $c=H_{ij}$ for each matrix. The principal eigenvector of the aggregate $2\times2$ Gram of $(b,c)$ maximizes the resulting diagonal energy. We use an identity start and three seeded orthogonal starts. There is no assumption of global convergence.

## 6. A checkable global bound and a frame alignment guarantee

Let $P_U$ project onto the span of $u_i u_i^\top$, where $u_i$ are the orthonormal columns of $U$. Viewed as a fourth-order tensor it is $\sum_i u_i^{\otimes4}$ and hence fully symmetric. Let $v=I/\sqrt d$, $r=d-1$, and take **any** self-adjoint operator $Z$ on symmetric matrices whose full fourth-order symmetrization is zero. Write $B=A+Z$, and compress $B$ to $v^\perp$ to get $B_0$. Order its eigenvalues in descending order. Then

$$
E_{\rm normal}(U)\ \ge\ {\cal L}(Z)=
\frac{\operatorname{tr}A-\langle v,Bv\rangle-\sum_{j=1}^r\lambda_j(B_0)}2 .
$$

**Proof.** The energy is $(\operatorname{tr}A-\langle A,P_U\rangle)/2$. Every $P_U$ is orthogonal to $Z$ and contains $v$. The part orthogonal to $v$ is a rank-$r$ projector. The Ky Fan inequality bounds its captured energy by the top $r$ eigenvalue sum. The zero correction recovers the traceless bound in Section 5.

**Alignment.** If $\gamma=\lambda_r-\lambda_{r+1}>0$, a frame with excess $\Delta=E_{\rm normal}-{\cal L}$ has projector distance at most $\sqrt{2\Delta/\gamma}$ from the top spectral projector enlarged by $v$, in the metric $\|P-P'\|_F/\sqrt2$. To prove this, expand the trace in the eigenbasis. Every unit of mass moved outside the first $r$ eigenvectors costs at least $\gamma$ in trace. Thus frames $U,V$ with respective excesses $\Delta_U,\Delta_V$ satisfy

$$
\max_\pi\frac1d\sum_i |\langle u_i,v_{\pi(i)}\rangle|^2
\ \ge\ 1-\frac1d\left(\sqrt{2\Delta_U/\gamma}+\sqrt{2\Delta_V/\gamma}\right)^2 .
$$

The squared projector distance between the frames is $d-\sum_{ij}(u_i^\top v_j)^4$. Their squared overlaps are doubly stochastic. Decomposing this matrix as a convex combination of permutations implies that the maximum assignment sum dominates the sum of its squared entries. Apply the triangle inequality. For a global minimizer use $\Delta_V\le\Delta_U$. A small objective gap alone can give a vacuous alignment guarantee when the spectral gap is tiny.

**Computation.** We first seek a correction that nearly separates the fitted diagonal subspace from its complement in the spectrum. If needed we minimize a smoothed sum of leading eigenvalues using an auxiliary threshold, projecting every proposed correction into the kernel of symmetrization. The final bound always uses the actual eigenvalues. Optimizer failure can weaken this bound without invalidating the argument. The [verifier](../verify.py) checks saved matrices using all 24 index permutations and recomputes the bounds. Calculations use floating point, without interval arithmetic. They concern the empirical **normal** objective. They give a lower bound on shared loss and do not certify the optimality of a frame for shared loss, downstream KL, or future populations.

## 7. A different objective for finite donor edits

Let $z$ be the donor displacement in the PCA basis, and let $f$ be the raw output before any scalar normalization. The leading error of the singleton predictor at step $t$ is

$$
f(tz)-f(0)-\sum_i[f(t u_i u_i^\top z)-f(0)]
=\tfrac12 t^2 H[(I-P_U)zz^\top]+O(t^3),
$$

where $H$ acts linearly on symmetric matrices by contraction. The constant and linear terms cancel. This formula directly gives the empirical paired loss in [weighted.py](../weighted.py) by squaring and dividing by $\|f(0)\|^2$. The factorized version averages over independent draws of a Hessian and a displacement from the fitting set. With isotropic fourth moments, the factorized average reduces to a constant times the ordinary raw mixed energy, since the mixed products have equal variance and zero cross-covariances. Natural donor displacements can be markedly anisotropic.

Neither the raw nor the projected Hessian of an intermediate block specifies the downstream Hessian. Composition adds $D^2F[J_i,J_j]$ to $DF[H_{ij}]$ for a downstream map $F$. For instance, take $f(x)=x$ and $F(x)=x+x_1 x_2 e_1$. The local interaction is zero in every frame and the downstream one is nonzero in the original frame, even though $DF(0)=I$. The probability test therefore uses the actual remaining blocks, normalization, tied head, and vocabulary softmax.


## 8. A numerical certificate for the displacement-aware loss

This is a separate certificate for Section 7. It uses the known [fourth-order projection representation of frames](https://arxiv.org/pdf/1909.00922#page=17) and the standard idea of adding quadratic equality constraints to a quadratic objective, as in [semidefinite relaxations for frame fields](https://arxiv.org/abs/1908.05411). We do not need a converse characterizing which projectors are frames.

**Reduction.** On the traceless symmetric subspace $E$ of dimension $n=d(d+1)/2-1$, let $Q=I-P_U$ denote the restriction of the mixed projector. Let $x$ be the traceless part of $zz^\top$ in an orthonormal basis of $E$. Compress the raw residual-normalized Hessian Gram to $E$, giving $K$. The paired objective is

$$
f(Q)=\tfrac14\mathbb E[(Qx)^\top K (Qx)] = \operatorname{vec}(Q)^\top C\operatorname{vec}(Q),
\qquad C=\tfrac14\mathbb E[K\otimes xx^\top],
$$

using row-major vectorization and empirical averaging. The factorized version replaces this expectation with the product of its two marginals.

Fix a fitted $Q_0$. Every feasible difference $D=Q-Q_0$ is a fully symmetric fourth-order tensor annihilating the identity. Indeed the identity terms cancel and each diagonal projector is a sum of fourth powers with the same contraction. Such tensors are the degree-four harmonic tensors. Their dimension is $\binom{d+3}{4}-\binom{d+1}{2}$, which is 25 in 4D. The contraction is onto because its adjoint is multiplication by squared radius on homogeneous quadratics, an injective map. We construct a Frobenius-orthonormal basis of that kernel and use $t$ for coordinates of $D$ in it. Both $Q$ and $Q_0$ are orthogonal projectors, so

$$
D^2+Q_0D+DQ_0-D=0.
$$

**Bound.** When $f_0=f(Q_0)>0$, for any symmetric multiplier $\Lambda$ form the polynomial

$$
p(t)=f(Q_0+D)/f_0-1+\langle\Lambda,D^2+Q_0D+DQ_0-D\rangle=t^\top B t+g^\top t .
$$

In feasible frames it equals relative excess over the fit. If $B$ is positive definite, completing the square gives a relative suboptimality upper bound of $g^\top B^{-1}g/4$ using the fit as denominator. Moreover any frame as good as the fit has $\|D\|_F\le\|g\|/\lambda_{\min}(B)$ by Cauchy-Schwarz. Section 6 therefore lower-bounds mean matched squared cosine to a global minimizer by $1-\|g\|^2/(2d\lambda_{\min}(B)^2)$. This controls axes for a fixed training sample, without addressing generalization.

We find multipliers by minimizing $b$ subject to a positive semidefinite matrix with leading block $B$, final column $(g/2,b)$ and corresponding final row. This matrix is $26\times26$ in 4D. The code uses [Clarabel](https://clarabel.org/) for the search. For any returned values, including solver inaccuracies, if the smallest eigenvalue of that matrix is $-\rho$ or greater with $\rho\ge0$, the relative suboptimality is at most

$$
b+\rho(1+2(d-1)).
$$

To see this, evaluate the quadratic form on $(t,1)$ and use $\|t\|^2=\|P_U-P_{U_0}\|_F^2\le2(d-1)$ because both diagonal projectors contain the identity. We recompute the eigenspectrum and take the stronger of this bound and completing the square when applicable. The [second verifier](../verify_weighted.py) uses saved $C$, axes and dual coefficients. It checks the harmonic structure and quadratic identity on independently generated rotations. The bound is an algebraic consequence of the displayed inequalities, with the same floating-point qualification as in Section 6.

Small gaps show that a bad empirical prediction cannot be blamed on a substantially suboptimal **training surrogate**. They provide no guarantee that another rotation could not do better on true held-out KL.


**Cross-check for normal curvature.** After the spectral check left nonzero gaps in Qwen 3B, we also applied the quadratic bound in 4D to the same frozen normal fits. Let $A_0$ be the normal Gram compressed to the traceless subspace. For a projector $Q$, $\operatorname{tr}(Q A_0 Q)/2=\operatorname{tr}(A_0 Q)/2$ by cyclicity. Taking $C=A_0\otimes I_n/2$ in the quadratic certificate therefore bounds the normal objective. Both the original spectral bounds and the subsequent quadratic checks are retained. This cross-check does not refit the tested frames.


## 9. Fitting the shared-scale objective directly

This post hoc diagnostic uses the original 4D local derivatives. It was added after seeing three models. It leaves all finite-intervention fits and held-out predictions unchanged. The question is whether the simpler normal fit leaves much avoidable **shared** interaction on the table.

Use canonical PCA coordinates throughout and write $P=P_U$ for the diagonal projector on symmetric matrices. For one context, let $L$ be the Gram of $T$, and use $P(L)$ to denote the matrix obtained by retaining only its diagonal in the frame. For the first-order gain derivatives in canonical coordinates, the normal matrix from Section 1 is

$$
W(P;L)=\operatorname{tr}(L)I+L-2P(L).
$$

This follows by rotating the diagonal and off-diagonal entries of the normal matrix back to canonical coordinates. Eliminate the gain at every objective evaluation by solving this system. For the orientation derivative, hold the optimizing gain fixed. Its derivative drops out by first-order optimality. This is variable projection. We optimize exponential rotations from the original five baseline frames.

**A quadratic function below the shared loss.** Fix a fitted projector $P_0$ and compute its optimizing gain $h$ in each context. Use the corrected tensor $B'_{ij}=\widetilde B_{ij}+h_i T_j+h_j T_i$, Gram $K'$ and cross Gram $D'_{ij,k}=\langle B'_{ij},T_k\rangle$. For any candidate projector $P$, keep $h$ fixed and write $Q=I-P$ in the full symmetric space. If $r_i(Q)=\sum_j(QD')_{ij,j}$, completing the square in the **additional** gain gives exactly

$$
E_{\rm shared}(P)=\tfrac12\operatorname{tr}(QK'Q)-r(Q)^\top W(P;L)^{-1}r(Q).
$$

In the first term we used idempotence. The contraction for $r$ follows by differentiating the first term with respect to the additional gain. It is linear in $Q$ and zero at $Q_0$. Any positive definite lower bound $M\preceq W(P;L)$ uniform in $P$ therefore supplies a quadratic **lower** bound by replacing the inverse with $M^{-1}$. The inequality is an equality at $P_0$. We use full-rank tangents here.

**Uniform bound.** Write the eigensystem of $L$ as $(\lambda_j,v_j)$. For a unit vector $v$, $P(vv^\top)\succeq vv^\top/d$ by Cauchy-Schwarz in the rotated frame. Thus $W(P;vv^\top)\preceq I+(1-2/d)vv^\top$. Also $W(P;L)$ is positive semidefinite whenever $L$ is, by the original least-squares construction. For each eigenvalue $a$ set $\beta_j=(a-\lambda_j)_+$. By linearity,

$$
W(P;L)\succeq \left[(d-1)a-\sum_j\beta_j\right] I
 -(1-2/d)\sum_j\beta_j v_jv_j^\top.
$$

The smallest eigenvalue choice gives $(d-1)\lambda_{\min}I$. Select the displayed matrix whose smallest eigenvalue is largest. This choice is made separately for each context and is fixed across frames.

**Tightening.** Average the resulting quadratics and apply Section 8. The first bound can be weak, even though its underlying quadratic touches at the trial frame. As a second bound, convexly combine each context’s quadratic with its simpler normal loss. This is still a lower bound. The mixture coefficients enter the semidefinite constraint linearly when the denominator is kept fixed. Search for coefficients in $[0,1]$ and multipliers jointly, clip numerical deviations, and recertify the resulting fixed mixture. Also check the all-normal choice. Use the strongest verified bound. A mixture no longer needs to touch the fitted shared loss, so the final relative gap is computed against the actual shared fit, with no alignment claim.

The [implementation](../shared.py) and [verifier](../verify_shared.py) include the small fitting Grams needed to recompute the bound. The CSV records the first uniform-bound gap and the best verified gap. The reported held-out ratio compares the shared loss at the directly fitted axes to the shared loss at the normal axes. This diagnostic has no independent downstream KL endpoint.

