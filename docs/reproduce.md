# Reproduction guide

Run from the repository root. [The planar study](../planar/README.md) and [the pilot](../pilot/research_note.md) are separate earlier experiments. The scripts here cover the natural-text study.

## Check published results without any weights

Python 3.11 was used on an Apple silicon CPU. The certificates are small numerical arrays. To check the donor-aware 4D certificates you need NumPy only. The projected-curvature verifier also imports SciPy. The full instructions below include dependencies for all experiments and figures.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy
python verify_weighted.py
python verify.py
python verify_shared.py
python test_geometry.py
python weighted.py
```

These checks validate spectral or quadratic inequalities for the supplied empirical objective matrices. They cannot establish that inputs came from a given model. To test that link independently, rebuild the empirical matrices with the full run. The numerical checks use tolerances. QR sign conventions and floating-point roundoff can vary between libraries.

## Full run

```sh
python -m pip install -r requirements.txt
export ROOTDIR="$PWD/weights"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python fetch.py --download
python fetch.py
python corpus.py
python replicate.py --sample
python test_geometry.py
python test_compatibility.py
python weighted.py
for model in Qwen2.5-0.5B Qwen2.5-1.5B Qwen2.5-3B SmolLM2-1.7B
do
    python validate_engine.py "$model"
    python study.py "$model"
    python study.py --followup "$model"
    python corners.py "$model"
    python certify.py "$model"
    python weighted_bound.py "$model"
    python shared.py "$model"
    python stability.py "$model"
    python replicate.py "$model"
done
python verify.py
python verify_weighted.py
python verify_shared.py
python audit.py
python analyze.py
python sensitivity.py
python chart.py
python paper.py
```

The pinned environment is in [requirements.txt](../requirements.txt). Allow about 14 GB for the four base checkpoints plus additional working space for caches, dependencies and outputs. No remote model code is executed. We stream one layer in float32 at a time and use float64 for the small geometry problems. The run was designed for a 16 GB host. The 512-article replication is the most expensive step. For a smaller reproduction, add `--model Qwen2.5-0.5B` to both fetch invocations and run the loop only for that model. Pass that model name to audit.py, analyze.py and sensitivity.py too. The full paper requires all models. Running the scripts replaces the corresponding tracked numerical outputs, so use a clean clone when preserving the originals matters.

The scripts use [pinned revisions and file digests](../results/weights.json) for [Qwen 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B), [Qwen 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B), [Qwen 3B](https://huggingface.co/Qwen/Qwen2.5-3B) and [SmolLM2 1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B). Data come from [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext) and [Project Gutenberg](https://www.gutenberg.org/). The Gutenberg editions can change. The downloader fails on any changed digest. To reproduce the original selection precisely you will then need the matching historical file. Check upstream terms for the relevant jurisdiction. There is no redistribution of those texts, weight tensors or cached hidden vectors here.

## What is measured

The sample manifests in results record hashes and source indices. The original study fits on 96 passages from 48 validation articles. The next 48 passages are WikiText test articles, one per article. The last 48 are six excerpts per book, using IDs 1342, 2701, 84, 11, 1661, 98, 1260 and 5200. Each passage ends at a model-independent word boundary. Use the final 32 tokens without a BOS token. The replication uses 64 tokens at new boundaries in 512 articles, pairing successive records after seeded random sampling. The corpus's training file supplies only held-out replication data. None of these labels implies that a base model was never exposed to those texts during pretraining.

A block number is one-based. Edit the input of its last-position gated MLP **after** its post-attention normalization. Keep the skip connection fixed. Reuse unchanged prefix keys and values through the rest of the model. The final position gets its own counterfactual key, value and query in every remaining block. A duplicate zero edit is the common baseline in the prediction formulas. Model validation compares clean and nonzero edited forwards with Hugging Face Transformers, plus analytic MLP derivatives against float64 PyTorch automatic differentiation.

Take ordinary centered PCA on fitting activations in each block, with no whitening. The simultaneous edit is the projection of a donor difference into the first four PCs. Each of the seven frames splits the same edit into its four signed coordinate components. The singletons are separately propagated. At the edited block and again at the final residual we predict the joint state by adding the four differences from baseline to the baseline. For the probability endpoint the final predicted residual passes through the real final RMSNorm and tied output head. Compare its full softmax with the softmax of the actual joint forward using KL in nats, true first. No token or class is selected for this loss. This tests compositional prediction, without testing language-model accuracy.

| Key | Fit |
|---|---|
| pca | Original centered PCA axes |
| jac | Eigenvectors of the mean Jacobian Gram for the normalized local output |
| motion | Maximize summed fourth powers of training donor coordinates, ignoring the network response |
| raw | Minimize ordinary squared mixed block curvature, with per-prompt division by baseline output norm squared |
| normal | Remove the radial direction and all first derivatives before minimizing mixed curvature |
| paired | Minimize the squared raw second-order singleton prediction error for 96 training passage and donor combinations |
| factor | Same objective averaged across all 96 × 96 independent combinations of training Hessians and training displacements |

The follow-up starts from each of the five initial frames and optimizes over exponential rotations. The main geometric fit minimizes the **normal** objective. The stricter common-scale residual is evaluated separately. The scalar correction is absent from the raw, paired and factor predictors. See [derivations](theory.md).

## Files and uncertainty

- Per-model files ending in geometry contain the mean squared local losses for each dimension, split, method and site. Axes are columns serialized one column at a time relative to the fitting PCA basis. Prompts contain per-prompt 4D geometry. Followup denotes the separate donor-aware fits.
- Transfer and replication files have one row per model, block, method and prompt. State errors, true joint change, duplicate noise and baseline length are squared norms. Edit share is also a squared ratio. Local and tail refer to the source output and the last pre-normalization residual. Clean KL compares the joint output to an unedited prediction. The mismatch flag records whether argmax labels differ from the true joint output. NLL concerns only the original next token.
- Corners use all six two-coordinate edits with the same signed coordinate steps. One unit is the root mean variance of the first four fitted PC scores. The finite squared residuals are divided by the fourth power of step size. Active flags identify a nonpositive unconstrained weight before constrained refitting.
- Certificates and proof arrays supply the actual Gram matrices and numerical witnesses. Held-out fits in the normal certificates are oracle references performed within a test domain. They never participate in the intervention comparison. All donor-aware certificates concern training objectives.
- Stability uses 64 resamples of the 48 fitting articles, retaining both excerpts. Match frame axes by maximizing summed squared cosines, conditional on the fixed PCA subspace. The original frame acts as a reference. This is a narrower question than end-to-end representation stability.
- Cells records means. Contrasts uses 5,000 paired percentile resamples and geometric means of ratios of cell means. Mismatch uses differences in fractions. Selected cell-specific intervals compare KL with PCA. Original resampling uses article or book clusters conditional on assigned donors. Replication resamples whole reciprocal pairs across all methods, models and depths. These intervals condition on the fitted frames and checkpoints. Secondary comparisons have no multiple-testing correction.
- Sensitivity, ranking and quadratic-controls are exploratory diagnostics. For trimming, within each cell drop the top 1% of the larger of the two KLs for each prompt. Omit the same prompts in both arms. The random controls use 2,048 Haar orthogonal frames on the original held-out donor differences for the raw quadratic surrogate only. They do not run these frames through the model.

The dated plans are [initial](experiment-plan.md), [follow-up](follow-up.md), and [replication](replication-plan.md). The initial study and its first 21 commits were assembled on December 19, 2026 in Toronto. The 7B extension uses the actual clock. Some Git author dates and times were assigned separately for contribution-calendar display. The committer timestamps give actual commit times. The plans are an audit trail, without external preregistration.

### Post hoc transmission analysis

For each basis relative to PCA, the transmission table gives ratios of mean squared errors at source and final residual, then the ratio of mean output KL. For each transition from error A to error B, form the ratio expected if the per-passage conversion B/A stayed at its PCA value. This is the mean of candidate A divided by PCA A, weighting the passages by PCA B. The composition factor divides this reweighted ratio by the ordinary ratio for A. The gain factor divides the observed ratio for B by the reweighted ratio. Multiplying both factors by the A ratio recovers the B ratio. This is descriptive accounting. It cannot isolate which individual attention head, normalization or vocabulary direction caused an observed change.

The weighted proof archives also contain an independent quadratic check of the ordinary normal objective in 4D. The original spectral check covers 2D, 4D and 8D. No model fitting was repeated to improve a bound.

### Outlier replay

After the Qwen 3B replication, block 9 had a particularly wide interval. The two largest reciprocal-pair contributions to PCA KL accounted for 66.2% of its summed loss. The concentration table reports this quantity for each method and site. Run `python replay_outliers.py` after the 3B replication. It selects the two largest individual KLs for each of the paired and PCA fits, takes the union of those passage indices and replays both methods for all four, using full-length Hugging Face Transformers forwards. This bypasses the cached-prefix intervention engine. It reuses the fitted basis and checks implementation accuracy on the same data. The maximum relative KL discrepancy over the eight comparisons was 0.0122% or less. The measured outliers stay in the primary analysis.

