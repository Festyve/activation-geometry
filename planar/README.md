# Reproduction guide

Read [REPORT.md](REPORT.md) and [theory.md](theory.md) first. The results directory contains per-prompt numerical summaries, plane matches, prompt strings, token IDs and sufficient data to redraw the figure. The archive omits checkpoints and cached activations.

## Software and inputs

The run used Python 3.11.15 on Apple silicon, CPU execution, Transformers 4.56.2 and Torch 2.8.0. I used float32 for the main transformer forward passes and float64 for downstream changes and analysis. The measurements use public base checkpoints with no remote model code. GPU support is unnecessary. Allow roughly 10 GB of working space. The following commands are for a shell in the extracted directory.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export ROOTDIR="$PWD/weights"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
python checkpoints.py --download
```

The download step uses curl and verifies model, tokenizer, SAE and configuration files against [hashes.json](hashes.json). If upstream files change, use the exact listed digests. Running `python checkpoints.py` without flags verifies existing files. The Python package list records the local environment. On platforms with different wheel availability, use compatible builds of PyTorch and NumPy. Minor differences in floating-point reductions, PCA signs and ties are possible.

## Recompute

```sh
python extract.py pythia-14m pythia-160m pythia-410m Qwen2.5-0.5B
python stream.py Qwen2.5-1.5B
python pilot.py pythia-14m pythia-160m pythia-410m Qwen2.5-0.5B Qwen2.5-1.5B
python primary.py pythia-14m pythia-160m pythia-410m Qwen2.5-0.5B Qwen2.5-1.5B
python controls.py
python match.py
python screen.py
python exhaustive.py
python downstream.py
python donor.py
python fresh.py
python fulltest.py
python validate.py
python summarize.py
python figure.py
```

The final two commands can be run directly on the included numerical tables. Run `python check_archive.py` to verify the result counts and links without downloading weights. Make a fresh copy before rerunning if you need to retain the shipped tables. All output paths are relative to this directory. The script stream.py materializes one layer at a time in float32 to limit peak memory. It uses right padding with causal attention and gathers each sequence’s last real token. The full vocabulary Gram calculation includes every output row. A direct comparison of logit norms on three prompts is asserted during extraction. For probability evaluation the code uses the model’s actual affine bias and all output logits.

## Data dictionary

- [overview.csv](results/overview.csv) summarizes accuracy, interaction ratios and dose checks. [pilot.csv](results/pilot.csv) records the small scalar replication. Plane 0 in each random-control file is the PCA plane.
- [intervals.csv](results/intervals.csv) contains ratios and 95% conditional bootstrap intervals. [prediction.csv](results/prediction.csv) contains mean KL in nats and disagreement fractions. [controls.csv](results/controls.csv) contains means of split-specific local RMS ratios. These differ slightly from pooling squared errors as done in the main experiment.
- Each model's effects file contains **squared** measurements by prompt. Divide the mean of one squared measure by the mean of another and take the square root to get RMS ratios. The fit column is local projected curvature. The invariant_fit column is the four-corner measure. The intact and fixed variants use alternative fitting objectives. The angle called perp45 adds 45 degrees to the fitted basis. The two-angle finite control is descriptive. The analytic random rotation reference is exact only for local curvature.
- Each checks file includes analytic versus finite-difference comparisons at 1/64 of the base dose, PCA variance share, angle drift in degrees and maximum absolute reconstruction errors. [certificates.csv](results/certificates.csv) reports Gram conditioning and example gate indices. The geometry module works in the output-head Gram coordinates.
- Donors files use 96 completion choices. Full files use all vocabulary rows. Entries are KL divergences in nats or top-token mismatch indicators, where 1 means mismatch. The raw variant adds logits directly. The main prediction adds the two edits before recomputing the real final normalization. Angle files record the training objective’s fourth-order KL coefficient. Donor IDs are zero-based within the input lists.
- [sae_matches.csv](results/sae_matches.csv) records a preliminary 12-neighbor screen. [sae_all_high_matches.csv](results/sae_all_high_matches.csv) independently enumerates all pairs passing the stated 0.85 criterion, including alternatives for the same source pair. [sae_panel.csv](results/sae_panel.csv) identifies the selected 12 disjoint examples. [sae_downstream.csv](results/sae_downstream.csv) reports their RMS measurements. Seed axes are symmetrically orthogonalized for comparison, with an additional raw seed-0 control. Pair counts are descriptive and share dictionary entries.
- Last-token edits at Pythia-160M block 5 reuse cached prefix attention and a float64 implementation of the remaining blocks. The relative norm difference from the standard float32 unedited residual before final LayerNorm was 2.46×10⁻⁵. The derivatives there use central differences at 5% of the test radius. Earlier-layer results are an exploratory check with a small panel.
- [design.md](design.md) and [newplan.md](newplan.md) record the two local decisions about evaluation. They are not signed preregistrations. The sequence tasks are secondary. The earlier small pilot used numbers up to 12, while the secondary digit task here stops at 9 so every model can use a single next-token target. Only the word-pair pilot is a direct replication.
