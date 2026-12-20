# What can scalar two-piece tests reveal?

A two-piece test splits one edit into two orthogonal changes. Suppose it returns only the squared norm of the part that failed to add up. Can we recover the same quantity for a given decomposition into many pieces? If we can rotate the tests, there is a sharp answer for the leading small-step term. In four dimensions the generic cost is **six scalar tests using three distinct totals**. Both numbers are necessary, and the same construction minimizes worst-case noise amplification.

This observation model differs from [fixed-total vector recovery](fixed-total.md), where one sees a response vector and can take inner products later. It also differs from [signed prediction of the actual response](projections.md). We address a local scalar interaction measurement, not the cost of running a joint intervention directly.

## Setup

Translate the clean input to zero. Let $D=[d_1,\ldots,d_k]$ contain pairwise orthogonal pieces of $z=\sum_i d_i$, with $\|z\|=1$ after choosing units. Write

$$
M=zz^\top-DD^\top,\qquad
q(M)=\tfrac14\|H[M]\|^2.
$$

Here H is a vector Hessian, acting linearly on symmetric matrices. At step t, the squared error between the true joint response and the sum of singleton effects added to the baseline, divided by $t^4$, tends to $q(M)$. Other fixed positive semidefinite output metrics are allowed, including the clean readout metric in the [local expansion](rotation-theory.md) with a constant rescaling for KL. Only traceless matrices enter. A non-unit original total multiplies the normalized quadratic score by $\|z\|^4$.

We want the number $q(M)$ for a known target M and an unknown positive semidefinite quadratic form q on traceless symmetric matrices. This is a worst case over all such q. Every one is realizable by a quadratic response with enough output dimensions, by factoring its positive semidefinite matrix. One observation returns $q(B)$ for a binary split of any unit total. If the pieces are $x\perp y$, then $B=xy^\top+yx^\top$. Its only possible nonzero eigenvalues are $\pm\|x\|\|y\|$, with magnitude at most $1/2$. Query cost counts scalar tests. Model calls may be shared when actually implementing such tests.

## Theorem

Let M be any real symmetric traceless matrix of rank $r\ge2$, with nonzero eigenvalues $\lambda_i$ and orthonormal eigenvectors $v_i$. The input need not be an interaction matrix for the theorem.

1. The exact worst-case query complexity of recovering $q(M)$ is $\binom{r}{2}$ binary tests, even for deterministic adaptive algorithms.
2. At least $r-1$ distinct total directions are required, even without a limit on the number of tests.
3. With error at most $\epsilon$ in each observation, the optimal worst-case absolute error is $\epsilon\,\Gamma(M)$, where

$$
\boxed{\Gamma(M)=4\sum_{i<j}|\lambda_i\lambda_j|
=2\left[\left(\sum_i|\lambda_i|\right)^2-\|M\|_F^2\right].}
$$

A single fixed family attains all three bounds. A zero matrix needs no tests. If the target is itself binary, querying it is allowed. A unit-total split into k nonzero orthogonal components has rank k when $k\ge2$. In the component basis M is congruent to $\mathbf1\mathbf1^\top-I_k$ under a nonsingular diagonal scaling. In particular M has exactly one positive eigenvalue.

### Construction

Put $P_i=v_i v_i^\top$. For $i<j$, choose total $v_i$ and pieces $(v_i+v_j)/2$ and $(v_i-v_j)/2$. They are orthogonal and give $B_{ij}=(P_i-P_j)/2$. The answer is

$$
q(M)=-4\sum_{i<j}\lambda_i\lambda_j q(B_{ij}).
$$

Expand the squared distances in the bilinear form of q and use $\sum_i\lambda_i=0$. This is a zero-sum weighted distance identity. It applies also to indefinite quadratic forms. The totals are $v_1,\ldots,v_{r-1}$, and the absolute weights sum to $\Gamma(M)$.

### Necessity of the query count

Write $X^{[2]}$ here for the **second multiplicative compound** of X, the matrix of all two-by-two minors with row and column pairs in the same order. Equivalently this is the map $\bigwedge^2 X$. Its entries are quadratic polynomials in X. Its rank is $\binom{\operatorname{rank} X}{2}$, by diagonalization for symmetric X.

For a deterministic algorithm follow the transcript for $q_0(X)=\|X\|_F^2$. The evaluation functional $q\mapsto q(M)$ must lie in the span of the evaluation functionals at the queried matrices $B_l$. Otherwise there is a quadratic form vanishing at those matrices and nonzero at M. Adding and subtracting a small multiple of that form to $q_0$ gives two positive definite forms with identical transcripts and different answers. This proves necessity even for nonlinear, adaptive reconstruction. It uses the full-dimensional positive definite cone, so it need not apply under a low-rank promise on q.

Apply that linear relation to every entry of the compound. We obtain $M^{[2]}=\sum_l c_l B_l^{[2]}$. Every term on the right has rank at most one. The rank on the left is $\binom r2$. This also explains why summing the squared errors of the original component pairs can fail. They measure only some diagonal terms in the quadratic form. The tests above rotate into the eigenbasis of M and use signs.

### Necessity of varying totals

Let E span all total directions queried on that transcript. The range of each binary compound lies in $E\wedge\mathbb R^d$ because $x\wedge y=(x+y)\wedge y$. Hence the same is true of $\bigwedge^2\operatorname{range}M$. Project onto the quotient by E. Its image must vanish, so the projected range of M has dimension at most one. Consequently $\dim E\ge r-1$. In particular no number of binary scalar observations about a single fixed total can solve a general rank-three target. This obstruction disappears when the observation gives the actual Hessian response vector.

### Sharp noise bound

For symmetric M choose S to be the matrix sign of $M^{[2]}$, with sign zero on the kernel. The quadratic form

$$
p(X)=4\langle S,X^{[2]}\rangle_F
$$

has $p(M)=4\|M^{[2]}\|_*=\Gamma(M)$, where the star denotes the sum of singular values. For an allowed binary B its compound has at most one nonzero eigenvalue, $-\|x\|^2\|y\|^2$. Therefore $|p(B)|\le1$. Add and subtract $\epsilon p$ from $c\|X\|_F^2$ for c large enough to make both forms positive. Both can return the center transcript within the noise budget at **every** allowed test, yet their target answers differ by $2\epsilon\Gamma(M)$. This matches the construction even with arbitrarily many queries. Repeated measurements can help under independent noise, which is a different model.

### Uniform bound for activation splits

For a unit-total orthogonal split with r nonzero pieces, put $\delta=\|M\|_F^2=z^\top Mz$, as in the [information bound](fixed-total.md). Let L be its unique positive eigenvalue. Then $\delta\le L$ and $\delta\ge rL^2/(r-1)$ by Cauchy–Schwarz on the negative eigenvalues. It follows that

$$
\Gamma(M)=8L^2-2\delta\le\frac{2(r-1)(3r-4)}{r^2}<6 .
$$

Equal shares attain the upper bound. At r = 4 the worst amplification is **3**. It stays bounded with increasing dimension under this normalization, even though the query count grows quadratically.

## What is identifiable?

Averaging over donor edits can erase an important distinction. Let Q project a traceless symmetric matrix onto its off-diagonal part in a candidate orthogonal frame. Define K as the average Hessian Gram and R as the second moment of the traceless part of $zz^\top$, both on the traceless space. Under independent sampling of curvature and displacement the loss is

$$
\tfrac14\operatorname{tr}(K Q R Q)=\tfrac14\operatorname{tr}(R Q K Q).
$$

An isotropic R gives ordinary mixed-curvature optimization. An isotropic K gives motion-only fitting. Even a complete table of these averaged losses across frames cannot in general distinguish the two factors if neither is measured separately. For example, take one distribution uniform over unit vectors and another mixing that law with a point mass at a fixed axis. Use the second moments of their traceless outer products as K and R, and then exchange them. Both are feasible displacement moments, both are feasible Hessian Grams, and their anisotropies differ. All frame scores are unchanged. This is a population counterexample under independence, with no claim of ambiguity once actual donor vectors or Hessians are given.

In contrast, individually chosen binary scalar tests determine q everywhere on the traceless space by the theorem. For simultaneous recovery on the whole space of dimension $n=d(d+1)/2-1$, a basis of $n(n+1)/2$ such evaluations exists by spanning, and fewer cannot suffice for an arbitrary q. This is 45 for d = 4, compared with six to recover one generic target. The [optimization checks](training-bounds.md) examine the actual fitted frames separately.

## Finite scale and prior art

For a smooth response the normalized squared contrast has expansion $q(M)+O(t)$, or $q(M)+O(t^2)$ after averaging the scores at opposite signs when the response is sufficiently smooth. The same orders apply to the error against the corresponding many-piece response, since the constant terms agree. The amplification bound is for errors in **normalized scores**. It does not remove cancellation or division by $t^4$ in the underlying measurement. See the [experiment plan](binary-plan.md) for a separate finite-scale check.

The construction is classical quadratic polarization in distance form. The lower bound uses standard [compound matrices](https://arxiv.org/abs/2204.00676) and the [rank method for decompositions](https://arxiv.org/pdf/1803.01623#page=21). Related measurement problems occur in elasticity, for example in [pure shear axes](https://academic.oup.com/qjmam/article-pdf/59/4/551/5470701/hbl015.pdf#page=9). Our candidate contribution is the joint characterization of scalar binary queries, distinct totals and noise for this particular restricted measurement problem. Priority is unsettled.
