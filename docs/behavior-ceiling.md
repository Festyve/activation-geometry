# How well could these forecasts possibly transfer?

**Secondary diagnostic, specified during calibration and before reading forecast rankings or running the held-out evaluation.** The [primary statistic](behavior-lock.md) stays unchanged.

Suppose the question has two semantic answers and we choose among four ways of lettering them. A method produces four rankings of the same edits. We want to know how well these rankings could, on average, agree with one downstream behavior measured without letters. We can put a sharp ceiling on that number **before decoding a single answer**. For example, if half of the forecasts are the exact reverse of the other half, the average correlation with *any* fixed outcome is zero.

The idea is related to agreement ceilings in representational similarity analysis ([Nili et al., 2014](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003553), [Schütt et al., 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10446828/)). Here the disagreement is induced by controlled changes in answer coding, with fixed questions and edits. We give an explicit finite optimization over tied ranks, apply it to both sides of a prediction problem and publish the first side before observing downstream behavior. We make no claim to invent correlation ceilings, concordance or rank aggregation.

## Exact finite bound

Let $p_1,\ldots,p_m$ be the forecasts across $n$ interventions. Replace each row by its centered, unit-length midrank vector $r_i$. Let $u$ be the mean of the $r_i$. A flat row makes the statistic undefined. For any **one** nonconstant outcome $z$ with centered, unit-length midranks $t$, we have

$$
\frac{1}{m}\sum_i \rho_S(p_i,z)=u^\top t \leq C(p) \leq \|u\|_2,
\qquad C(p)=\max_{\text{nonflat weak orders }t} u^\top t .
$$

The norm bound is computable solely from agreement between forecast rows. Its square is the average of their full pairwise correlation matrix, including the diagonal. The exact ceiling $C$ can be smaller because a normalized rank vector cannot have arbitrary spacings. For a strict outcome ranking, sort by $u$ and use ranks $1,\ldots,n$. For tied outcomes, sorting alone need not be optimal.

**Proof and algorithm.** For any fixed collection of tie groups in rank order, swapping an inversion in the pairing of $u$ with the midranks cannot lower the numerator and preserves the denominator. Thus after sorting $u$, some optimum has contiguous tie blocks. A block covering zero-based positions $[i,j)$ contributes centered midrank $(i+j-n)/2$ to every item. Set $b=i+j-n$ and let $U_j$ be the sum of the first $j$ sorted entries of $u$. Track $D(j,w)$, the largest unnormalized dot product achievable for a prefix of length $j$ with four times squared centered-rank norm $w$. Initialize $D(0,0)=0$ and other states as unreachable. Each added block gives the update

$$
D(j,w+(j-i)b^2) \gets \max\{D(j,w+(j-i)b^2),\,D(i,w)+b(U_j-U_i)/2\}.
$$

Every ordered partition is covered. For a fixed state the future contributions are identical for all histories. Maximizing $2D(n,w)/\sqrt{w}$ over positive $w$ therefore gives the exact ceiling up to floating-point arithmetic. Backtracking provides a witnessing ranking. The norm index is an integer of order at most $n^3$, giving simple worst-case time $O(n^5)$ and space $O(n^4)$. Sparse states suffice for 16 axes. [The tests](../behavior/test_ceiling.py) compare the solver with exhaustive enumeration for small panels including ties, reversals and perfect agreement.

## Two distinct uses

1. **Forecasts only.** The ceiling limits the mean correlation of the four forecast rankings with any one downstream result, including a perfect human evaluation. It does **not** limit an individual encoding's correlation or the performance of a newly combined predictor such as averaging scores before ranking.
2. **Observed multiple-choice effects only.** Interchange the roles. If code-specific forecasts score above $C(y)$ computed on the four observed rankings, *no fixed ranking of interventions* can attain that average multiple-choice score on the measured panel, even with hindsight. This is a statement about the measurement, not proof that every encoding-dependent change is spurious.

There is also a signed accounting identity. If $s_i$ is the normalized rank vector of the observed forced effects under code $i$ and $v$ their mean, then

$$
\frac1m\sum_i r_i^\top s_i = u^\top v + \frac1m\sum_i (r_i-u)^\top(s_i-v).
$$

The first term equals expected agreement after uniformly permuting the pairing of codes. The second is the gain or loss from matching the codes on the two sides. This decomposition applies directly to the mean Spearman score. Neither term is by itself a measure of semantic understanding. Reversal changes both the answer mapping and the order of the descriptions.

## Reuse

With NumPy and SciPy installed in the repository root the following needs no model or data downloads.

~~~python
from behavior.ceiling import best_ranking
panel = [[1, 2, 3, 4], [2, 1, 3, 4]]
print(best_ranking(panel))
~~~

Each row is one encoding of the same task. Columns must refer to the same edits in the same order and be signed toward the same semantic endpoint. Compare the returned `ties_allowed` value with the transfer level that would make the evaluation useful. A low ceiling can rule out that particular average-transfer goal. A high ceiling provides no evidence that the method actually works.
