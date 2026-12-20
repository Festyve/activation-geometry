# Predicting the joint edit with projection queries

**Problem.** Suppose the only allowed nonzero probes are orthogonal projections u of a fixed nonzero target z, with $\|u\|^2\le b\|z\|^2$ for a fixed $0<b<1$. The clean response $F(0)$ is available. We seek $F(z)$ for vector-valued F. A probe may use any line, independently of the other probes. A direct target evaluation is excluded. This is an extrapolation problem. If the target can simply be evaluated, one forward pass is cheaper.

A separate question asks whether components in **one fixed orthogonal frame** add up. The signed estimator here cannot answer that question. It is also unrelated to showing that one latent feature corresponds to a human concept.

## Exact query count and amplification

For input dimension at least two and integer $r\ge1$, exact prediction for every polynomial of total degree at most r requires and suffices to use $2r$ additional probes in the worst case. The optimal worst-case amplification of uniformly bounded additive observation noise, including noise at the baseline, is

$$
T_r(2/b-1),
$$

where $T_r$ is the degree-r Chebyshev polynomial of the first kind. One scheme attains both bounds. The query lower bound allows deterministic adaptivity. The stability lower bound allows any number of queries.

**Necessity.** A projection satisfies $u^\top(z-u)=0$. Conversely this condition makes u the projection onto its own line for nonzero u. The allowed points therefore lie on a sphere with diameter from zero to z. Any two distinct observations lie on a line missing z, since no three distinct points of the sphere are collinear. For at most $2r-1$ queries plus baseline, group the observed points into at most r pairs, with a possible singleton. For each group there is an affine linear form vanishing on it and nonzero at z. The product is an admissible polynomial, indistinguishable from zero at every observation. Apply this argument along the all-zero transcript to handle adaptive queries.

With exactly $2r$ probes plus the baseline, a successful fixed set must be coplanar with z. Otherwise three observed vectors relative to z are linearly independent. Their affine span misses z, so use one affine form for all three and pair the remaining $2r-2$ points. Conversely $2r+1$ distinct coplanar samples suffice by uniqueness of degree-r trigonometric interpolation on their circle. After multiplying by the r-th power of the complex circle coordinate a trigonometric polynomial becomes an ordinary polynomial of degree at most $2r$.

**Construction.** For any unit vector v perpendicular to z define

$$
u_\pm(a)=az\pm\sqrt{a(1-a)}\,\|z\|v,\qquad S(a)=\tfrac12(F(u_+(a))+F(u_-(a))).
$$

The two probes each have squared-length fraction a. Odd transverse powers cancel. A monomial of longitudinal degree j and transverse degree $2k$ becomes proportional to $a^j[a(1-a)]^k$, with degree $j+2k$. Thus S is a polynomial of degree at most r and $S(1)=F(z)$. Interpolate S at $a_i=b(1-\cos(i\pi/r))/2$ for $0\le i\le r$, and evaluate at one. The zero node uses the baseline.

**Stability.** The scalar polynomial $T_r(2u^\top z/(b\|z\|^2)-1)$ is bounded by one at every allowed input. At the target its value is $T_r(2/b-1)$. The positive and negative polynomial, scaled by a noise bound, are indistinguishable under adversarial noise that returns all zeros. No estimator can do better. For the construction, the signs of the interpolation weights at one alternate as $(-1)^{r-i}$, exactly the values of the scaled Chebyshev polynomial on the nodes. Consequently the sum of absolute weights equals its value at one. Splitting each nonzero node weight equally between the two probes preserves that sum. The triangle inequality gives the result for norm-bounded vector errors.

For a smooth response with order-$r+1$ derivative norm at most L on the relevant ball, the error is bounded by

$$
\frac{L\|z\|^{r+1}}{(r+1)!}\left[1+b^{(r+1)/2}T_r(2/b-1)\right]+\epsilon T_r(2/b-1).
$$

Use Taylor expansion about zero and exactness on its degree-r polynomial. This bound can be loose. Small b keeps the probes short but amplifies noise and nonpolynomial remainders.

## Four queries

For r = 2 and b = 2/3, each pair $u_+(1/3),u_-(2/3)$ and $u_-(1/3),u_+(2/3)$ is a full orthogonal split. The quadratic estimate is $F(0)-3S(1/3)+3S(2/3)$. The average additive prediction on the **same four inputs** is $S(1/3)+S(2/3)-F(0)$. These two predictors have worst-case noise factors 7 and 3 respectively. Only the first is exact on every quadratic.

The total squared length of the four queries is $3b\|z\|^2$. Setting $b=1/3$ matches the energy of one orthogonal decomposition and gives $10F(0)-24S(1/6)+15S(1/3)$, with noise factor 49. It can fail on finite responses. Along the target ray itself two partial edits and the baseline suffice for a quadratic, with no requirement that these be projections. [The comparison plan](projection-plan.md) and [the code](../projection.py) include that control.

## Priority and scope

The mathematics uses classical ideas. Interpolation on spheres and circles has a large literature, including [Xu](https://epubs.siam.org/doi/10.1137/S003614290139946X). The coplanarity argument is a small dependent-point-set argument. Chebyshev extrapolation is classical, including [the Hoel–Levine design discussed here](https://eldorado.tu-dortmund.de/server/api/core/bitstreams/d0f7fb83-8d15-4bb5-8984-e257ca42f067/content#page=7) and [sharp bounds for even trigonometric polynomials](https://arxiv.org/abs/1809.07466). We make no claim to invent those results. What is tested here is their application to restricted activation interventions, the consequence for query budgets, and the empirical cost of leaving the ordinary additive prediction rule.
