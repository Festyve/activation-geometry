# What a sum-preserving rotation can detect

This note is about a specific vector prediction made from a baseline and singleton responses. [The study plan](scale-plan.md) fixes the endpoints. [The design theorem](fixed-total.md) uses the calculation below. [Projection queries](projections.md) consider a different class of predictors.

## 1. Two controls preserve different matrices

Translate the base input to the origin. Let $F:\mathbb R^d\to\mathbb R^m$ be a smooth response, $D=[d_1,\ldots,d_k]$ a collection of edits with total $z=D\mathbf1$, and

$$
A_t(D)=F(0)+\sum_i(F(t d_i)-F(0)),\qquad M(D)=zz^\top-DD^\top.
$$

For Hessian $H=F''(0)$ viewed as a linear map on symmetric matrices,

$$
F(tz)-A_t(D)=\tfrac12 t^2 H[M(D)]+O(t^3).
$$

This follows by cancellation of the constant and linear Taylor terms. A bounded third derivative on the radial segments gives a remainder in norm at most $L_3 |t|^3(\|z\|^3+\sum_i\|d_i\|^3)/6$. For downstream KL, let $g$ map the output state to logits and $p$ be the clean softmax. With $G=J_g^\top(\operatorname{diag}p-pp^\top)J_g$ at the baseline, the KL of the joint output against the summed prediction has leading term $t^4\|H[M(D)]\|_G^2/8$. This follows by a second-order expansion of log-sum-exp about the true logits, then continuity of the softmax covariance. The coefficient can vanish.

**Column rotations.** If $Q^\top Q=I$ and $Q\mathbf1=\mathbf1$, then $DQ$ preserves the total and the entire second moment $DD^\top$. Every quadratic response has the same summed prediction for every such rotation. This invariance characterizes the orbit. Given the same column count, equality of totals and equality of the summed predictions for all scalar quadratic forms imply equality of the second moments. Center each matrix by subtracting $z\mathbf1^\top/k$. Their row vectors have identical Gram matrices in the space perpendicular to $\mathbf1$. The isometry carrying one row family to the other extends to an orthogonal map there. Extend by the identity on $\mathbf1$.

This statement concerns $A_t$. It does not establish invariance of individual outputs, subset ordering or the residual after fitting a function to all coalitions. For a quadratic map those coefficients can change under conjugation by Q. This distinction matters for interpreting the column rotation used by [Ma, Mei and Sala](https://arxiv.org/abs/2610.21261).

**Length-preserving rotations.** Take $D\mapsto RD$, with $R^\top R=I$ and $Rz=z$. Every inner product and every component length is preserved. This parametrizes all splits with this total and Gram matrix $D^\top D$ by the same isometry extension argument, now on columns. Every column subset has the same norm as before. The second-order matrix becomes $R M R^\top$. For orthogonal components let $p_i=\|d_i\|^2/\|z\|^2$. Direct expansion gives

$$
\operatorname{tr} M=0,\qquad \|M\|_F^2=\|z\|^4(1-\sum_i p_i^2).
$$

Concentration onto a single component gives zero interaction under every response map. This is a confound when comparing unconstrained bases. The matched fit cannot use it. For a square orthogonal split the entire orbit has constant $M$ exactly for a one-component split or equal lengths in all dimensions. Indeed invariance forces $DD^\top=a I+bzz^\top$ by sign changes and permutations in the perpendicular space. In the orthogonal frame of the components the left side is diagonal. If two or more components are nonzero the off-diagonal terms force $b=0$.

## 2. An analytic random-rotation baseline

Write $e=z/\|z\|$, $P=I-ee^\top$, $p=d-1\ge2$, $v=PMe$, $C=PMP-\operatorname{tr}(PM)P/p$, $B=(e^\top M e)ee^\top+\operatorname{tr}(PM)P/p$. Let $u_i$ be an orthonormal basis of the perpendicular space, $V_i=e u_i^\top+u_i e^\top$, and $T_j$ a Frobenius-orthonormal basis of the $h=p(p+1)/2-1$ traceless symmetric matrices supported there. For a positive semidefinite matrix $K$ acting on vectorized matrices put $\ell(A)=\operatorname{vec}(A)^\top K\operatorname{vec}(A)/4$. Uniform rotation in the stabilizer of z gives

$$
\mathbb E_R \ell(RMR^\top)
=\ell(B)+\frac{\|v\|^2}{p}\sum_i\ell(V_i)+\frac{\|C\|_F^2}{h}\sum_j\ell(T_j).
$$

Indeed B is fixed. Both other components have mean zero by isotropy. Perpendicular reflection kills their cross term. The rotated v has scalar covariance there. For C, an invariant quadratic form on symmetric matrices depends only on the eigenvalues, so it is a linear combination of the squared trace and sum of squared eigenvalues. On traceless matrices the second coefficient is set by the preserved squared norm. The zero edit is treated separately, with zero cost.

The [implementation](../isometry.py) uses random starts and a projected skew gradient with Cayley updates to decrease this quadratic cost on the orbit. The original split is always feasible. Reverting on numerical increases gives a pointwise guarantee for the supplied Gram only. No guarantee of global optimization or improvement of downstream KL follows. The training fit uses the mean training Gram and the displacement. The context fit uses a new local derivative measurement.

## 3. A cubic observable and a fourth-order check

The column rotation has a more precise interpretation. Let $k\ge3$, $p=k-1$ and $B$ be a $k$ by $p$ orthonormal basis for the space perpendicular to the all-ones vector. Let $v_i=B^\top e_i$, where now $e_i$ indexes columns. A uniform column rotation produces columns $z/k+DBOv_i$, with $O$ Haar on $O(p)$. The centered simplex vectors satisfy $\sum_i v_i=0$, $\sum_i v_i v_i^\top=I$ and $v_i^\top v_j=\delta_{ij}-1/k$.

Define the tensor $T$ by pulling $F'''(0)$ back along $DB$ in all three arguments, and let $T_0$ be its trace-free projection in those arguments, per output. The expected squared distance of $A_t(DQ)$ from its rotation mean satisfies

$$
\lim_{t\to0}t^{-6}\mathbb E_Q\|A_t(DQ)-\mathbb E_{Q'} A_t(DQ')\|^2
=\frac{\|T_0\|_F^2}{6 k(k+3)} .
$$

**Derivation.** All terms through the second order are constant. At third order the terms containing the centroid are also constant, by the first two centered moment identities. The varying coefficient is the contraction of T with $O^{\otimes 3}S/6$, where $S=\sum_i v_i^{\otimes3}$. Its mean is zero by reflection. S has zero trace since all $v_i$ have the same length. The sum of all cubed inner products gives $\|S\|^2=(k-1)(k-2)/k$. Trace-free symmetric cubic tensors are the degree-three spherical harmonics. This is an irreducible orthogonal representation of dimension $p(p-1)(p+4)/6$, including the real two-dimensional degree-three harmonic space when p is two. Hence the self-adjoint second moment is scalar on that space, as each eigenspace would otherwise be invariant. Its trace gives the displayed coefficient after division by 36. Taylor remainders are uniform on these compact orbits. See [Dai and Xu](https://arxiv.org/abs/1304.2585) for the harmonic facts.

Pairing each orientation with its antipode about the centroid removes the varying cubic term. The resulting difference between two symmetrized predictions is $O(t^4)$ for $C^4$ responses. The first allowed coefficient can vanish. This is related to the moment exactness of a regular simplex and antipodal cubature. The coefficients concern smooth directional responses. They are unrelated to counting the number of active feature labels in a set-function expansion.

The [local check](../scale_orders.py) computes response contrasts in double precision and obtains directional Taylor coefficients independently by polynomial recurrences for RMSNorm and SiLU. Centering before multiplying by the down projection reduces cancellation. It does not fit any power to the 7B observations before specifying the predicted orders.
