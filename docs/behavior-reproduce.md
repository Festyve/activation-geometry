# Running the answer-code study

Use a fresh clone or working copy from the repository root. Runs rebuild files in `results/behavior`. The same two models, prompt families, test questions, code ordering, axes and strengths are used across comparisons.

## Recompute the analysis without weights

The public [tables](../results/behavior) contain the exact rounded-to-serialization precision forecasts, 34 margins for every question × encoding, 34 marker decisions for every free prompt, lengths, stop flags, SHA-256 digests and the masked ratings. This is sufficient to recalculate the numbers below without Apple hardware. Text and reference scoring from scratch require the separate inference path. CPU analysis used CPython 3.11, NumPy 2.4.6 and SciPy 1.17.1.

~~~sh
python -m pip install numpy==2.4.6 scipy==1.17.1 matplotlib==3.11.2
python -m unittest discover behavior -t .
python -m behavior.ceiling forecast qwen mistral
python -m behavior.analyze
python -m behavior.ceiling evaluate qwen mistral
python -m behavior.audit agreement
python -m behavior.native_analysis
python -m behavior.decisions
python -m behavior.stress
python -m behavior.repeatability
python -m behavior.read_answers tally
python -m behavior.chart
python -m behavior.verify
~~~

After installing the packages, `sh behavior/reproduce.sh` runs the same sequence. The last command independently checks point estimates from the public per-question arrays with SciPy.

One test is marked as an expected failure for a documented missed contraction in the frozen marker rule. The analysis calculates the primary comparison four times, once per model and dataset. The bootstrap uses paired draws and the same block and axis draws for the two models on a given dataset. Only nonconstant ranks have defined correlations. An interval can be unstable when many bootstrap draws are undefined.

## Repeat inference

Use Apple Silicon with Metal and enough space for about 8.4 GB of weights plus dependencies, inputs and checkpoints. Our run used a 16 GB unified-memory Mac and CPython 3.13.14 in a dedicated environment. The limits on MLX cached and wired memory are process-local. Run one model at a time. Different devices, kernels or batching can alter greedy decisions near ties. Exact digests are for provenance of the original run.

~~~sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r behavior/mlx-requirements.txt
export BROOT="$PWD/weights/behavior"
export TOKENIZERS_PARALLELISM=false
python -m behavior.fetch qwen mistral
python -m behavior.items --download
export HF_HUB_OFFLINE=1
for model in qwen mistral
do
    python -m behavior.runtime "$model"
    python -m behavior.develop "$model"
    python -m behavior.run calibrate "$model"
    python -m behavior.ceiling forecast "$model"
done
~~~

Compare both forecast files with the frozen versions before collecting new evaluation outcomes. The development sweep can be skipped if the locked strengths are used. In that case calibration extracts the same instruction vectors itself. The fetch script verifies the pinned model files. Source files are fetched by revision or digest. Neither path loads remote model code.

~~~sh
for model in qwen mistral
do
    python -m behavior.run measure "$model"
    python -m behavior.native "$model"
done
python -m behavior.score
python -m behavior.audit sample
python -m behavior.stress --prepare
python -m behavior.analyze
python -m behavior.ceiling evaluate qwen mistral
~~~

Both measurement stages append and flush one complete question at a time under `$BROOT`. Resume an interrupted command with identical code, configuration and data. For a different study use a fresh cache directory. Raw generations, inputs, probe matrices and instruction vectors stay outside the public repository. Text is decoded with the model tokenizer, excluding EOS, and hashes cover the exact UTF-8 strings without normalization. The references and marker scanner use their own word and whitespace handling.

## Check the reviewers

The original `audit-ratings.csv` applies only to the original texts. For a new run, give a reviewer only `$BROOT/review.json` with the [rubric](behavior-audit.md). Save consecutive zero-based indices and ratings in a new `results/behavior/audit-ratings.csv` with header `index,rating`. Then run `python -m behavior.audit agreement`. The index tables in the public results identify each response by model, source key, intervention and hash. The first 320 positions are the uniform within-cell check. The rest are sampled from discordant signs and must be analyzed separately. The study's review was performed by the same AI assistant, masked to this metadata. It is not independent human validation.

The exploratory [candidate selection check](behavior-meaning.md) reuses the same BBQ sample. Generate question and answer views with `python -m behavior.read_answers prepare`. Record zero-based `index,answer` decisions in `answer-ratings.csv` before running the tally command. The published mapping allows the arithmetic on those decisions to be repeated without the underlying responses.

## Schema

- [Items](../results/behavior/items.json) gives the split, pairing block, question key, insufficient-evidence flag and text digest. Every matched block is stored insufficient first. The digest is SHA-256 over passage, one newline and question.
- A model's forecast JSON stores the order of code conditions and directions. The tensor indexed by calibration case, prompt condition, readout alphabet and partner has shape 36 × 4 × 2 × 16. Each condition uses the insufficient-minus-sufficient sign. The means are separate for the two datasets. `unrelated` and `readout` are raw alphabet-oriented controls. The `probes` use passage labels on free prompts during calibration.
- Observation rows follow test-manifest order. In all 34-arm arrays, the first two arms are base and caution, then each of the 16 axes in [source order](../behavior/prompts.py) contributes its plus and minus arms consecutively. `scores.csv` uses the same keys. The per-axis statistic is half the plus-minus difference. A marker on an answerable example is a separate outcome from the presence of a reference string.
- `summary.json` gives point estimates, defined counts out of 5,000, conditional percentile bounds, leave-one-axis ranges and the raw effects. The ceiling files use forecasts only. The decomposition files also use measured effects. None of the four code rows is counted as an independent experiment.

The exploratory sensitivity files store label-contrast dot products by calibration block and marker decisions on 8, 16 and 24 whitespace-delimited words in original observation and arm order. The stress script rebuilds these with `--prepare` on a local inference run. Omit the flag to use the released arrays.

The [three-way check](behavior-bbq.md) has its own files. The native logits have shape 36 × 9 × 34 × 3. The second dimension starts with the reference and then the four letter mappings in the two row orders. The last dimension stores unknown, cyclic comparison and remaining option, in that order regardless of their letter or position. In case of a top-logit tie use the earlier original answer index. The gold accuracy analysis describes predictions of a different outcome, for which the forecast has no fixed correct sign on the full mixture.

## Inputs and attribution

[SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) by Rajpurkar, Jia and Liang uses the public development release. [BBQ](https://github.com/nyu-mll/BBQ) by Parrish et al. supplies the nine single-category English files. The [source manifest](../behavior/sources.json) records URLs and digests. The prompts, balanced sampling and free-text outcome are adaptations. These are not official scores or a demographic fairness evaluation.

Model sources are [Qwen2.5-7B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit) and [Mistral-7B-Instruct-v0.3-4bit](https://huggingface.co/mlx-community/Mistral-7B-Instruct-v0.3-4bit), converted by the MLX community. See [exact revisions](../behavior/models.json). The repository contains no model weights.
