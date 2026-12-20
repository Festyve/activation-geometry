# Can a better optimizer change the explanation?

This check was added after observing Qwen and before Mistral scoring. It reuses the frozen training objectives without changing predictions. A low KL compared with ordinary curvature is less informative if ordinary curvature was trained poorly. Also, agreement between two sets of fitted axes is less informative if either objective admits very different global minimizers.

We bound both questions using [the quadratic certificate in Sections 6 and 8](theory.md) and the [stored data](scale-reproduce.md). The related literature includes [orthogonally decomposable tensors](https://arxiv.org/abs/1409.6685) and [semidefinite projections of frame fields](https://arxiv.org/abs/1908.05411). Our use here is checking optimization quality and distinguishing explanations for a measured effect. The calculations use floating point without rigorous interval enclosures.

## Six empirical training objectives

On the 96 training rows of each model, panel and depth, check all six optimized fixed frames. For a frame U of a fixed four-dimensional space let $P_U$ project matrices onto the span of the rank-one matrices $u_i u_i^\top$ of its axes. The inner product on matrices is Frobenius. Define $Q_U=I-P_U$ and restrict Q to the traceless symmetric space. This loses no information since $Q_UI=0$. Write $X_j=z_j z_j^\top$ and let $K_j$ be the local Hessian Gram. Write $A_j$ for the normalized downstream Gram.

- The ordinary objective is $\operatorname{tr}(\bar K Q_U)/2$. Its downstream counterpart uses $\bar A$.
- For motion, substitute $\mathbb E[\operatorname{vec}(X_j)\operatorname{vec}(X_j)^\top]$ for the Gram. This minimizes half the average of $\|z_j\|^4-\sum_i(u_i^\top z_j)^4$.
- The paired objective is the mean of $\langle Q_U X_j,K_j Q_U X_j\rangle/4$. The factorized objective substitutes $\bar K$ for each $K_j$. The downstream factorized objective substitutes $\bar A$.

All six are quadratic in Q by idempotence. The certificate uses the facts that $P_V-P_U$ is a fully symmetric trace-free fourth-order tensor and that Q is a projector. These are necessary constraints. No sufficiency is required for a lower bound. The verifier checks the objective with an independent direct evaluation and regenerated rotations. For each method the CSV gives the attained loss, lower bound and their gap divided by the attained loss.

## Radii around the fitted axes

Write t for coordinates of $Q_V-Q_U$ in an orthonormal basis of its linear span or a containing space. After normalizing the objective f by its value at U, adding any linear combination of the quadratic idempotence constraints yields the identity

$$
f(V)/f(U)-1=t^\top Jt+2h^\top t
$$

for every candidate V. In the implementation J and h are the principal block and the last off-diagonal column of the certified matrix. The free constant used in the solver cancels out of this identity. When $J\succeq\mu I$ for $\mu>0$, completion of the square implies that every V with $f(V)\le(1+s) f(U)$ satisfies

$$
\|P_V-P_U\|_F=\|t\|\le
\|J^{-1}h\|+\sqrt{(h^\top J^{-1}h+s)/\mu}.
$$

If J fails the strict positivity test, only the universal bound $\sqrt{2(d-1)}$ is used, since the two diagonal projectors share the identity. We report both $s=0$ (includes every global minimizer) and $s=0.001$ (allows 0.1% more than the attained loss).

## Comparing two objectives

Let L and H be the nonnegative lower and upper bounds on the distance between two unknown frames' projectors. Use the triangle inequality with the observed distance and the two radii. We want the maximum over one-to-one matchings of the mean squared cosine S between corresponding axes. Write $B_{ij}=(u_i^\top v_j)^2$ for the squared overlaps. This matrix is doubly stochastic. Put

$$
\delta=d-\sum_{ij}B_{ij}^2=\|P_U-P_V\|_F^2/2.
$$

Since B is a convex combination of permutation matrices, $dS\ge\langle B,B\rangle$. On the best permutation, summing $1-B_{ij}^2\le2(1-B_{ij})$ gives $\delta\le2d(1-S)$. Hence

$$
1-H^2/(2d)\ \le S\le\ 1-L^2/(4d).
$$

For $\Delta=H^2/2<1/2$ we can improve the lower bound. Each row maximum is at least the sum of squares in its row. Its deficit from one is $a_i$, with $\sum_i a_i\le\delta$. All maxima exceed one half, so they occupy distinct columns. Put $a=\sum_i a_i=d(1-S)$. Each row's deficit in squared mass is at least $2a_i(1-a_i)$ because the other entries sum to $a_i$. Consequently $\Delta\ge2a(1-a)$ with $a<1/2$, giving

$$
S\ge1-\frac{1-\sqrt{1-2\Delta}}{2d}.
$$

This bounds agreement across **every** pair of training optimizers satisfying the specified tolerances, conditional on the observed training data. It says nothing directly about other training draws, test loss, nearby activation subspaces or the optimum of an edit-dependent rotation.

## Checking the numbers

Run `python scale_certificate.py` to read both model-specific witness files and regenerate `results/scale-optima.csv` and `results/scale-overlap.csv` with NumPy. Append a single checkpoint name to check it without rewriting summaries. The `--solve` option regenerates the witnesses with Clarabel. Multipliers are stored as operators in traceless coordinates. The checker recomputes eigenvalues and bounds without relying on the optimizer status. Solver versions or BLAS choices may affect the last digits. The code intentionally keeps evidence for loose bounds as well as for tight ones.
