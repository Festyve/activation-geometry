# Recovering interactions from a single calibration direction

## Observation model

Let e be a fixed unit vector in $\mathbb R^d$, with $d\ge3$. Each experiment splits e into **any number** of pairwise orthogonal pieces $d_i$. Let $D$ have these columns and let $M=ee^\top-DD^\top$. For a smooth vector response F we can observe

$$
Y_h(D)=\frac{2}{h^2}\left(F(he)-F(0)-\sum_i [F(hd_i)-F(0)]\right).
$$

For quadratic F this is exactly $H[M]$, with Hessian H. For smooth F it converges to that value. As $\operatorname{tr} M=0$, an isotropic Hessian component never contributes. Estimating H on $\mathcal S_0$, the space of traceless symmetric matrices, suffices to predict second-order interactions for **any** orthogonal split, even along a different total vector.

A design is a probability distribution over these experiments, including distributions that mix numbers of pieces and lengths. On $\mathcal S_0$ use the Frobenius inner product. Define its information operator by

$$
\mathcal I A=\mathbb E[M\langle M,A\rangle].
$$

For one output coordinate and independent homoscedastic measurement errors in Y, the least informed direction has information proportional to the smallest eigenvalue per observation. This is the classical E-optimality criterion. The normalization is per observed contrast, with equal weight. It does not assign equal cost to different probe counts or address shared errors from reusing the same baseline and joint output. The theorem itself is deterministic linear algebra and needs no noise model.

## Sharp design theorem

The best possible smallest eigenvalue is

$$
\boxed{\lambda_*=\frac{d+1}{2(d-1)(d+2)^2}} .
$$

It is attained by a **binary** split, uniform in orientation around e. The two squared lengths are

$$
a_\pm=\tfrac12\left(1\pm\frac{1}{\sqrt{d+2}}\right).
$$

Every optimizer uses these shares and just two nonzero components almost surely. Many distributions on orientations may attain the optimum. Among nonsingular designs the condition number of the information operator is at least $d(d+1)/2$, also attained by this design.

### Proof of the upper bounds

Write $p=d-1$, $P=I-ee^\top$, $A=DD^\top$, and $\delta=e^\top M e$. For $p_i=\|d_i\|^2$, orthogonality gives $\sum_i p_i=1$, $d_i^\top e=p_i$ and $\operatorname{tr} A^2=\sum_i p_i^2$. Consequently

$$
\delta=1-\sum_i p_i^2=\|M\|_F^2=\operatorname{tr}(PAP).
$$

Decompose $\mathcal S_0$ into three orthogonal summands with dimensions 1, p and $h=p(p+1)/2-1$.

1. The line through $ee^\top-P/p$ has squared projected norm $d\delta^2/p$.
2. The cross block has the form $ev^\top+ve^\top$ with $v=PMe$.
3. The traceless block on the perpendicular space has projected squared norm $\|PAP\|_F^2-\delta^2/p$. This is at most $(1-1/p)\delta^2$ because PAP is positive semidefinite of trace $\delta$. Equality for positive trace requires rank one.

Put $s=(\mathbb E\delta^2)^{1/2}$. The minimum eigenvalue cannot exceed the average Rayleigh quotient on any subspace. Taking first the last summand and then the last two together gives

$$
\lambda_{\min}\le
\min\left\{\frac{2s^2}{p(p+2)},\ \frac{s-ds^2/p}{p+h}\right\}.
$$

For the second expression use $\mathbb E\delta\le s$. The first expression increases. The second peaks at $p/(2d)$, strictly before the positive intersection $s_*=(d+1)/(2(d+2))$. Substituting the intersection gives $\lambda_*$. The scalar summand has Rayleigh quotient $ds^2/p$. Dividing it by the first upper bound proves the condition number claim.

At equality $\delta=s_*$ almost surely, by equality in Cauchy–Schwarz. Also PAP must have rank one almost surely. The range of A is spanned by the nonzero orthogonal pieces and contains e. Projecting that range onto its perpendicular space loses exactly one dimension, and the rank of PAP equals this projected dimension. Hence there are two nonzero pieces. Solving $2a(1-a)=s_*$ yields the displayed shares.

### Attainment

Let u be uniform on the unit sphere in the perpendicular space, $a=a_+$, $x=ae+\sqrt{a(1-a)}u$ and $y=e-x$. They are orthogonal. Their M has the form

$$
M=\delta(ee^\top-uu^\top) - (2a-1)\sqrt{a(1-a)}(eu^\top+ue^\top).
$$

Isotropy and reflection give a block diagonal information matrix with scalar blocks, by the [rotation identities](rotation-theory.md). Its respective eigenvalues are

$$
\frac{d\delta^2}{p},\qquad
\frac{\delta-2\delta^2}{p},\qquad
\frac{2\delta^2}{p(p+2)}.
$$

At $\delta=s_*$ the last two are both $\lambda_*$, and the first is $d(d+1)/2$ times larger. This proves attainment. Balanced binary splits have $\delta=1/2$ and lose the entire p-dimensional cross block.

## Finite designs, conditioning and prediction

Any spherical 4-design in the perpendicular space works since only degree-four moments enter. For d = 4 we use the 12 unit vertices obtained by cyclically permuting $(0,\pm1,\pm\varphi)$ and normalizing, where $\varphi=(1+\sqrt5)/2$. Directly averaging gives zero for any monomial of odd parity in a coordinate and gives $1/3,1/5,1/15$ for $u_i^2,u_i^4,u_i^2u_j^2$ respectively when $i\ne j$. This matches the uniform sphere. The information spectrum in four dimensions is eight copies of $5/216$ and one of $50/216$. Nine independent contrasts are algebraically necessary in four dimensions. Twelve are convenient for exact conditioning.

For a finite equal-weight optimal design with n contrasts, the smallest singular value of the measurement matrix on $\mathcal S_0$ is $\sqrt{n\lambda_*}$. Thus a vector of measurement errors with root mean square Euclidean norm $\eta$ produces a least-squares Hessian error of at most $\eta/\sqrt{\lambda_*}$ in Frobenius norm. The target interaction error from this estimate is at most $\|M_{\rm target}\|_F\eta/(2\sqrt{\lambda_*})$ at second order, with actual target lengths in $M_{\rm target}$. For bounded third derivatives the bias in each binary $Y_h$ is at most $L_3 h(1+a^{3/2}+(1-a)^{3/2})/3$ for positive h. Finite evaluation noise in the observed contrast is amplified by $2/h^2$. Choosing h balances these effects. There is a separate target Taylor remainder.

The [recovery code](../recovery.py) draws e perpendicular to the desired target at each prompt, uses half the target length as h, and estimates the missing interaction by contracting the minimum-norm solution. This needs 25 additional calls beyond the baseline and the ordinary four singletons. Quadratic identities hold without fitting per-output coefficients. The [experiment plan](recovery-plan.md) describes the unconstrained 20-query central comparison. The design optimality result does not predict which has lower finite error.

## Relation to prior results

The trace ambiguity is consistent with classical [orthogonal additivity](https://link.springer.com/article/10.1007/s00010-014-0288-0). The design criterion and optimality of uniform spherical measures for invariant regression are established in the literature on [quadratic response surfaces](https://arxiv.org/abs/1403.3805) and [spherical regression](https://arxiv.org/abs/1710.10526). The angle $1/\sqrt{d+2}$ for the difference $x-y$ with e also occurs for [maximal equiangular lines](https://www.math.auckland.ac.nz/~waldron/Preprints/Numerical-t-designs/numerical-t-designs.pdf#page=7). The candidate contribution is the optimal bound and equality characterization over all orthogonal decompositions of **one fixed total** with the indicated observation and norm. We have not established bibliographic priority.
