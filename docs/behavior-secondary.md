# Additional analysis after viewing the Qwen forced margins

The four factorial means were already planned. After inspecting the aggregate forced-margin correlations for Qwen, we noticed that **both** and **neither** appeared stronger than the two single matches. We have not inspected the Mistral test outcomes or any individual held-out generations at the time of this addition. Mistral inference has begun. Both models' forecasts and the original primary comparison remain fixed. This analysis is exploratory, including on Mistral, which uses the same items and interventions.

For each evaluation code let $B$ be the correlation for matching both aspects of that code, $N$ matching neither, $I$ matching only the calibration prompt and $O$ matching only the scored output. Estimate

$$
H=\frac{B+N-I-O}{2}
$$

and the simpler difference $B-N$. The original primary contrast remains $O-I$. A positive $H$ and a small $O-I$ can coexist. The prediction to check on Mistral is $H>0$ in both datasets. Here $N$ means a different, **internally consistent** prompt and readout in calibration. Both single matches instead ask a gradient about two letters that the calibration prompt never offered as answer labels. A difference can reflect reading an irrelevant contrast, including differences in signal size, semantic role or numerical reliability. It cannot establish a distinct token-level mechanism on its own.

Also check how stable the two [ceiling comparisons](behavior-ceiling.md) are. For resampling, use the looser but inexpensive Euclidean norm of the mean normalized ranks. A positive excess over this bound also implies excess over the exact tied-rank optimum for the same resample. The exact finite ceiling for the observed panel remains the main descriptive calculation. Use the original resampling scheme throughout.
