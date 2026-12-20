# Reproduce the 7B extension

Start in the repository root with Python 3.11. This extends [the original study](reproduce.md). The GitHub plans for the original primary tests and the subsequent controls predate any inference on the two 7B checkpoints. They are [the primary plan](scale-plan.md), [the downstream and order checks](scale-extension.md), [the fixed-total experiment](recovery-plan.md) and [the projection comparisons](projection-plan.md). They are internal, without independent registration. The 0.5B Qwen model was used to develop the code and excluded from 7B inference statistics. The 7B work uses ordinary Git timestamps.

## From released data

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy
python scale_audit.py
python scale_analysis.py
python scale_secondary.py
python scale_certificate.py
python binary.py
python binary_summary.py
python test_design.py
python projection.py
```

The audit checks the training and test size, patch identities, matched lengths, conditional rotation fit, analytic random baseline, recovery design spectrum and recorded scalar residual identities. It has no need for weights. To verify the correspondence of outputs to the models, run the independent Transformers checks and the full experiment. Exact equality across BLAS implementations is not expected.

## From the models

Download official public checkpoints one at a time if disk space is limited. Each is about 15 GB. The original WikiText and book hashes are checked as the natural-text loader uses the original sample protocol. The following commands retrieve the data without any of the earlier model weights.

```sh
python -m pip install -r requirements.txt
export ROOTDIR="$PWD/weights"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python - <<'PY'
import json
from pathlib import Path
from corpus import DATA, sources
from fetch import fetch
first=json.loads(Path("results/manifest.json").read_text())
for name,url in sources.items():
    fetch(url,DATA/name,first["files"][name],True)
more=json.loads(Path("results/replication-samples.json").read_text())
fetch(more["source"],DATA/"train.parquet",more["sha256"],True)
PY
python test_isometry.py
python test_design.py
python recovery.py
python projection.py
python scale_orders.py
for model in Qwen2.5-7B Mistral-7B-v0.3
do
    python scale_data.py --download "$model"
    python scale_validate.py "$model"
    if [ "$model" = "Mistral-7B-v0.3" ]; then
        python scale_stream.py "$model"
        python scale_binary.py
    else
        python scale.py "$model"
    fi
    python scale_audit.py "$model"
done
python scale_analysis.py
python scale_secondary.py
python scale_certificate.py --solve
python binary.py
python binary_summary.py
python composition_data.py
python composition.py
python composition_analysis.py
python scale_chart.py
python binary_chart.py
python scale_report.py
```

The download step verifies every file against [pinned public revisions and digests](../results/scale-weights.json). The engine handles the exact architectures of [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B) and [Mistral-7B-v0.3](https://huggingface.co/mistralai/Mistral-7B-v0.3). It loads unquantized weights, maps one transformer block into float32 at a time, and uses float64 for small geometry and probability statistics. The models have different architectures and tokenizers. Both have separate input embeddings and output heads. No remote model code is loaded. For the semantic prompts Mistral receives its tokenizer's beginning-of-sequence token. The natural windows use the final 32 tokens of longer unpadded text without added special tokens. We use all available context inside each window.

The main execution uses two passes. First evaluate central differences on the 96 training examples and compute the downstream training metric. Then run the two panels layer by layer. Last-position interventions can share the prefix because the transformer is causal. Attention recomputes the edited token's own key, value and query. Real queries never attend to left padding. The validation compares against clean and edited full-sequence forwards through the installed Transformers library on eight clean and eight edited sequences per checkpoint. It checks final normalized states and top token, with the first-quarter intervention. It does not re-run every edited sequence independently.

## Study units

[The semantic prompts](../results/scale-prompts.json) are synthetic controlled contrasts written for this study. The first 96 rows are for fitting. Each adjacent pair supplies edits in both directions. The remaining 288 prompts come from six tasks, 24 reciprocal pairs each. Four new phrasings per task each contribute six test pairs. Members of a pair have opposite labeled answers. Both tokenizers are checked for an exact one-token continuation. The color assignment query balances first and second position. The other relational tasks exchange the two subjects. Semantics here means an observable shift between specified answer words. Task templates, answer choice, grammatical form, token similarity and lexical ambiguity all limit that interpretation.

[The article manifest](../results/scale-articles.json) identifies 96 WikiText articles by their positions in the training file. These were excluded from the prior 512-article evaluation by ID. They are a remaining subset of the corpus. Two windows per article, possibly overlapping, are clustered with both windows of its matched donor. Natural-text fitting uses the 96 earlier training passages. There is no assertion that the base models never saw these documents during pretraining.

The semantic and natural panels have different subspaces and intervention paths. They are deliberately analyzed separately. In both, x and z below are local coordinates at the last token. The input change is the projection of a donor minus source difference into a fitted four-dimensional space. The semantic space uses uncentered SVD of unit training differences. Add the change after attention and before the MLP, recomputing the RMSNorm and carrying the change through the skip. In the natural study use activation PCA and add the change to the MLP's already normalized input with a fixed skip. See [the derivative code](../isometry.py).

## Method key

Each of the first 14 methods adds the four singleton state changes to the clean state. Every method predicts the same joint intervention. At the endpoint the predicted final residual is passed through the true final norm, unembedding and full-vocabulary softmax.

| Code | Basis or split |
|---|---|
| pca | Training SVD axes for semantics or ordinary PCA for natural text |
| raw | Ordinary local curvature joint diagonalization with 12 deterministic starts |
| motion | Concentrate donor displacement onto a few axes by maximizing training fourth powers |
| paired | Fit the quadratic error with each training Hessian paired with its actual donor displacement |
| factor | Fit the error over the product of the two training distributions |
| matched | Rotate the ordinary split with its joint vector and all lengths fixed, using the mean local training curvature Gram |
| random | One random rotation with that same constraint per example |
| right | Orthogonal column mixing fixing the sum, which preserves the second moment and can change individual lengths |
| context | As matched, using a fresh local Hessian at the test input |
| single_raw | Ordinary curvature optimization using a fresh test-input Hessian and two starts |
| tail_raw | Ordinary curvature with a training Gram of downstream finite differences and the output Fisher metric |
| tail_factor | Factorized fit using that downstream Gram |
| tail_matched | Match the local ordinary split using the downstream Gram |
| tail_own | Match the downstream ordinary split using the downstream Gram |

The split files store only small numerical arrays. For each one-based block b, keys begin with b followed by the number and an underscore. K and pos hold local Grams and displacement coordinates, training rows first. end holds the 96 normalized downstream training Grams and step gives the common finite-difference radius. frames contains fixed rotations in order pca, raw, motion, paired, factor, tail_raw, tail_factor. The edits array starts with the no-op, joint and matched-norm random patch, then four probes each in the order in the table. The remaining entries are the 45 calibration and 16 projection or ray probes. Probe indices can be regenerated with [recovery.py](../recovery.py) and [projection.py](../projection.py). No high-dimensional model states are included.

The **recovery** files report residual corrections for raw or factor with 25 additional fixed-sum probes or 20 central probes, suffixed by the source frame. The **projection** files cover arc, average on identical inputs, equal_energy with the original total query energy, ray and distance with two ray probes, and ray4 with four. These methods change the prediction rule. See the [recovery theorem](fixed-total.md), [projection theorem](projections.md) and [rotation calculations](rotation-theory.md) for definitions.

## Endpoints and uncertainty

For each example kl measures KL(true joint || predicted) in nats. clean_kl uses the unchanged baseline. The local and tail errors are squared Euclidean norms after the edited block and at the final residual before normalization. A contrast is squared distance from the ordinary prediction. Noise compares a duplicate unchanged path to the clean state. The margin is the donor answer logit minus the source answer logit. A positive joint-minus-clean change favors the donor. The null is a uniformly random direction of the same length in the fitted subspace, applied separately to each case. Switch rates condition on source preference before intervention. They measure a forced choice between two candidate tokens, with no claim of a generated free-text answer. The joint patch and its switch rate are common to all decompositions.

The main summary is an equally weighted geometric mean of ratios of site means. It differs from the ratio of two grand means. Paired percentile intervals use 10,000 shared draws across all methods, depths and models. Resample 24 pairs with replacement in each semantic task. Resample 48 matched article clusters in the natural panel. All model comparisons condition on the two checkpoints, trained subspaces, phrasings and random controls. We use 97.5% marginal intervals for each of the two original comparisons, targeting 95% family coverage by Bonferroni. Bootstrapping is approximate. Secondary intervals use 95% without multiplicity adjustment.

The analysis writes files beginning with scale-. Ratios contains the pooled contrasts, with sim_low and sim_high the 97.5% endpoints. Cells reports means, medians and ratios by model and depth. Effects records answer shifts and switch rates. Tasks includes separate tasks, template-index deletions and the full sample. Sensitivity gives leave-one-cluster ranges and trimming by maximum within-case loss in each site. Mechanism reports surrogate losses and split geometry, including the contrast relative to ordinary prediction error. Orders records observed local powers and normalized Taylor remainders at decreasing step sizes.

## Smaller memory footprint

This study used `python scale_stream.py Mistral-7B-v0.3` in place of the scale.py command for Mistral. It processes the two suites separately, backs the counterfactual state array with a temporary file under ROOTDIR, and converts the MLP weights to float32 on access. The same calibration and evaluation classes process the same 32-prompt batches. The temporary file is closed after each suite. Allow about 2.3 GB of temporary space for that file. To resume at a specific suite, append semantic or natural to this command. No random draws or scores depend on the order of the suites.

## Exploratory checks and figure

After both models are scored, run `python scale_secondary.py` for alignment and subgroup results and `python scale_chart.py` for the summary chart. The decisions table records disagreements with the actual edited choice and top token. This decision check was added after seeing both semantic panels. These diagnostics were added after seeing Qwen2.5-7B. The alignment score matches axes by exhaustive permutation, maximizing mean squared inner product. The less-concentrated and more-concentrated groups split at the median largest component share of the raw fit in each site. Both-correct requires the clean model to prefer the labeled source answer in both prompt directions. In each bootstrap draw, resample original pairs and take the ratio using the same selected rows for both arms. This estimates within-site ratios on those subgroups. Membership and the threshold are held fixed. These checks cannot replace the full-sample comparisons.

## Checking the training objectives

Run `python scale_certificate.py` to regenerate the optimization and axis overlap bounds without a model or solver. The dual multipliers are the small files ending in scale-witnesses.json. The optional `--solve` argument generates new witnesses with Clarabel. The [mathematical note](training-bounds.md) specifies the loss conventions and limitations. No new training or replacement of a fitted frame takes place. The reported gaps concern empirical training losses.

## Scalar two-piece checks

Read the [post hoc plan](binary-plan.md) and [binary theorem](binary.md). Run `python binary.py` to verify the algebra on synthetic tests and on both models' stored local Hessian Grams and splits. This produces scale-binary-check.csv. The numerical error is the sum of absolute discrepancies divided by the sum of target losses. For the local finite-step check, `python scale_binary.py --test` needs no model files. Without that argument it makes an additional clean pass through Mistral-7B-v0.3, then uses the stored splits and recomputed activations at the original sites. Run this before clearing the Mistral checkpoint.

The finite test uses 27 inputs per sign and step, sharing repeated totals and components across tests. These include the clean input, target and four target components, six pair totals, three rotated totals and twelve rotated components. The local implementation checks against direct evaluation on synthetic data and checks the positive full-step target against the original single-precision results. It uses double precision inside the measured local blocks. Neither check certifies the accuracy of predictions obtained by extrapolating a small-step formula. Run `python binary_summary.py` to analyze Mistral-7B-v0.3-binary.csv and regenerate scale-binary-steps.csv, including the number of negative estimates and the empirical rate of convergence. Here 'both' averages the scalar losses at the two signs, and a row with method and block set to 'all' pools the sums across the three methods and four depths. The initial 7B panels and all their KL estimates are unchanged.

Use the pinned plotting and ReportLab dependencies in requirements.txt for `python scale_chart.py` and `python scale_report.py`. Use `python binary_chart.py` for the supplementary figure. These build the PNGs and PDF without downloading the models.

## Two questions per record

This is the separate [transfer test](composition-plan.md) on Mistral. Keep the weights available after the main run. Run `python composition_data.py`, `python composition.py` and then `python composition_analysis.py`. The last step needs only NumPy and the released tables. It regenerates the three scale-composition CSVs. Each scenario has four rows, question A in both versions followed by question B in both versions. The rows share one resampling weight. Flipping the low bit of the row index selects the opposite version, flipping the next bit selects the other question.

The model replays the 96 original training contexts to recover the original four-dimensional plane. A training-only orthogonal alignment resolves sign changes and is checked against saved training coordinates. The frozen frames, local and downstream metrics all come from the first experiment. No frames are refitted. The new archive stores a clean duplicate, the joint, the random control shared by both questions and negated in reverse, the question's own edit and the other question's edit. The next seven groups of four are the contrast axes, ordinary, motion, factorized, downstream ordinary, local matched and downstream matched. The natural two-call prediction uses own plus other minus the baseline. We record the top-token disagreement with the actual intervention and whether the predicted logit margin would select the donor over the source. The both-gains measure is the frequency that both questions shift toward their respective donors, averaged over versions and sites. It can count a partial shift even if the preferred label stays the same.

The fourth composition output, scale-composition-sensitivity.csv, was added after inspecting the full transfer results. For each reference, the ratio measures downstream matched KL divided by reference KL. We recompute the geometric mean of ratios after deleting each scenario, task combination or version label in turn. The table also gives the range of estimates within those groups alone. These are descriptive sensitivity checks. The means in scale-composition-cells.csv are arithmetic over observations. The distributional predictions are evaluated against the common patch. A wrong two-choice or top-token prediction counts disagreement with the actual edited model, which can itself be incorrect.
