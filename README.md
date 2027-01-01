# Learning Spatial Representations via Self-Supervised Learning

Code and configurations for the master's thesis of the same name.

An agent walks at random through a simulated 3D environment. A convolutional autoencoder compresses
each camera frame to a 64-D visual latent, and a recurrent encoder with $k$-winners competition is
trained to predict its own next code given action and self-motion. Position becomes linearly
decodable from the resulting code, and individual units develop localized place fields.

> **Start here:** [One-file baseline](#the-whole-model-in-one-file) · [Quickstart](QUICKSTART.md) ·
> [Install](#install) · [Reproducing the thesis](#reproducing-the-thesis) ·
> [Cluster guides](#running-on-a-cluster)

```mermaid
flowchart LR
    Env["3D Arena (WallGap / Museum)<br/>Random Walk"] --> AE["Conv Autoencoder<br/>64-D Visual Latent"]
    AE --> Enc["Online Encoder<br/>3-layer LSTM + k-Winners (10/512)"]
    AE --> EMA["Target Encoder (EMA)<br/>Stop-Gradient Next-Step Code"]
    Enc -->|"Place Code z_t"| Pred["Predictor (2-layer GRU)<br/>+ Action & Self-Motion"]
    Pred -->|"Predicted z_{t+1}"| Loss["Cosine Prediction Loss<br/>+ VICReg (Var & Cov)"]
    EMA -->|"Target z_{t+1}"| Loss
    Enc -.->|"Frozen Code"| Downstream["Measures, Analysis &<br/>RL Navigation (PPO / DQN)"]
```

## The whole model in one file

Want to read or run the baseline without learning the full package? [`minimal/place_cells.py`](minimal/place_cells.py)
contains the entire pipeline from top to bottom—WallGap environment, random walk, autoencoder,
encoder with $k$-winners competition, predictor, EMA target encoder, losses, training loop, and
core measures. It only needs `torch`, `numpy`, `gymnasium`, `miniworld==2.1.0`, `pyglet==1.5.31`,
and `matplotlib` (pinned in `constraints.txt`). `tests/test_minimal_matches_package.py` verifies
parity with the full package.

```bash
python minimal/place_cells.py --smoke                # ~1 minute on a laptop
python minimal/place_cells.py --condition winners_5  # thesis condition at full size
```

- **Printed metrics:** linear position decoding RMSE, mean spatial information above the shift
  null, and fraction of silent units.
- **Saved outputs (`--output-dir`, default `place_cells_run/`):** `episodes/` (collected episodes),
  `rate_maps.png` (top 16 units), `rate_maps_all.png` (all units), `activity_episode.png` (activity
  along one test episode), `training_curves.png`, and `rate_maps.npz` (rate maps, occupancy, and
  per-unit measures).
- **Conditions:** `--condition` defaults to `baseline` (`configs/thesis/baseline.yaml`) and
  supports every single-model WallGap ablation (`winners_1/5/26/51/128`, `no_competition`,
  regularizer/weight-decay/EMA/prediction/motion/width/cell-type variants, `code_128`, `code_256`,
  `untrained`, `objects_removed`). Explicit CLI flags override `--condition` and `--smoke`.
- **Full-size requirements:** one GPU, ~50 GB disk, ~32 GB RAM, and `--workers` processes
  (default 8). On headless Linux, the script enables EGL automatically; inside a GPU batch script
  on a cluster, set `PLACECELL_REQUESTED_GPUS=1` before sourcing `scripts/slurm/env_miniworld.sh`
  so NVIDIA EGL library paths are configured (avoid sourcing it directly in an interactive shell
  because it enables `set -euo pipefail` and calls `exit 1` on errors).

## Install

Pick the setup guide for your machine:

| Machine | Guide | Best for |
|---|---|---|
| Your own computer (Linux, macOS, or Windows via WSL2) | [docs/guide_local.md](docs/guide_local.md) | Smoke tests, `minimal/place_cells.py`, single conditions |
| Lab cluster (`hpc3`) | [docs/guide_hpc3.md](docs/guide_hpc3.md) | Full thesis reproduction with spack & `klab` SLURM profile |
| Any other SLURM cluster | [docs/guide_slurm.md](docs/guide_slurm.md) | Custom site script + launcher profile |

**Recommended (conda via `setup_env.sh`):**

```bash
git clone https://github.com/PeterKeffer/placecell-thesis.git && cd placecell-thesis
bash scripts/setup_env.sh          # --dry-run previews steps; --site <name> loads cluster tools
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/miniforge3/envs/placecell
pc doctor
```

**Or directly with [`uv`](https://docs.astral.sh/uv/) / `pip` (Python 3.11 or 3.12; NumPy 1.26 has no wheels for 3.13):**

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[rl,jax,dev]" -c constraints.txt   # or: pip install -e ".[rl,jax,dev]" -c constraints.txt
pc doctor
```

`setup_env.sh` installs Python 3.12 (bootstrapping Miniforge only if no conda is available and
`--site` is unset), pins all packages to `constraints.txt`, cleans up its temporary cache under
`<prefix>/setup_tmp`, and prints the exact activation command. `pc doctor` verifies Python,
PyTorch/JAX devices, one MiniWorld frame, one museum frame, and write access.

The pinned setup uses PyTorch 2.16.0 on CPU, CUDA and MPS.

On Apple Silicon, the pinned `faiss-cpu` wheel requires macOS 15 or newer. For the optional
ResNet backbone, install torchvision with `python -m pip install torchvision -c constraints.txt`.

> **Rendering notes:** MiniWorld (WallGap) needs an OpenGL context—NVIDIA EGL or software Mesa on
> Linux, an awake display on macOS (`caffeinate -u -t 5 && caffeinate -d -i pc ...`), or WSL2 on
> Windows. JAXenstein (museum) renders in JAX and needs no display.

## Smoke test

```bash
pc reproduce --profile local --smoke --only baseline
pc pipeline --config configs/experiment/smoke_museum.yaml   # museum pipeline, no display needed
pytest tests/
```

The first command runs the 7-job baseline chain at toy size (data, visual encoder, model, stored
forward pass, measures, one navigation policy, and summaries) into `smoke/`. Pass comma-separated
names (for example `--only baseline,no_competition,retrofitted_competition`, ~10 minutes on a
laptop) to test multiple conditions, or omit `--only` to exercise all 154 smoke jobs (~90 minutes,
~1.7 GB on an M-series Mac).

## How a run works

- **Stage caching:** `pc pipeline -c <config>` runs stages in order and writes immutable outputs
  under `artifacts/` with run records under `runs/by_id/`. Stages whose inputs and config match an
  existing artifact are reused automatically (`policies.artifact_reuse: reuse_if_config_match`), so
  all WallGap conditions share one dataset, split, and visual encoder.
- **Composable, strictly validated configs:** Each file in `configs/thesis/` inherits from
  `baseline.yaml` (or `museum.yaml`) and overrides only what changes. Unknown keys fail immediately
  against `src/placecell_research/config/`. Preview any resolved config with
  `pc inspect-config -c <config>` and override any field with `-o key=value`.
- **Tags & devices:** `--place-tag <name>` registers a trained model for later `tag:<name>`
  references. Each stage resolves its own `device` (`auto` picks CUDA → MPS → CPU).
- **Optional GPU training.** Keep `spatial_model.training.acceleration=native` for reproduction.
  [Benchmark the MPS and CUDA modes](docs/training_acceleration.md) on synthetic batches before
  choosing one for a new run.

## Reproducing the thesis

```bash
pc reproduce --profile local   # run locally, one job at a time
pc reproduce --profile hpc3    # submit to hpc3 as a SLURM dependency chain
pc reproduce --profile slurm   # submit to any SLURM cluster (see docs/guide_slurm.md)
```

`pc reproduce` builds the complete dependency graph from `configs/thesis/` and
`configs/reproduce.yaml`: all three data chains, every model condition across its thesis seeds
(42, 1, 2 for three-seed rows; 42 otherwise), stored forward passes, `pc measures`, downstream
navigation policies, and `pc summarize`. Use `--only <names>`, `--seeds <list>`, `--smoke`, or
`--dry-run` to narrow or preview the plan. Finished steps are recorded in `runs/reproduce/done/`
and skipped automatically on rerun.

### Thesis conditions

| Thesis section | Configs (`configs/thesis/*.yaml`) | Seeds / notes |
|---|---|---|
| Baseline & untrained | `baseline`, `untrained` | 3 seeds |
| Prediction target & regularizers | `no_prediction`, `no_ema`, `next_visual_latent_target`, `same_step_no_predictor`, `same_step_with_predictor`, `reconstruction_target`, `variance_regularizer_off`, `covariance_regularizer_off`, `both_regularizers_off` | 3 seeds (1 seed for `next_visual_latent_target`, `reconstruction_target`) |
| Weight decay | `weight_decay_0`, `weight_decay_1e-6`, `weight_decay_1e-5`, `weight_decay_1e-4`, `both_regularizers_off_no_weight_decay`, `no_prediction_no_weight_decay`, `reconstruction_target_no_weight_decay`, `no_competition_no_weight_decay` | 1 seed (`weight_decay_1e-5` forces a fresh training) |
| Self-motion & history | `actions_only`, `self_motion_only`, `no_motion_input`, `feedforward_encoder` | 3 seeds (`feedforward_encoder`: 1 seed) |
| Competition | `winners_1`, `winners_5`, `winners_26`, `winners_51`, `winners_128`, `no_competition`, `l1_0.003`, `l1_0.01`, `l1_0.03` | `baseline` is the 10-winner point; `no_competition` and `l1_0.003` use 3 seeds |
| Competition after training | `competition_added_after_training`, `retrofitted_competition` | Start from `no_competition` (`retrofitted_competition`: 3 seeds) |
| Architecture & code width | `encoder_<width>_predictor_<width>` (8 configs), `encoder_gru_predictor_gru`, `encoder_gru_predictor_lstm`, `encoder_lstm_predictor_lstm`, `code_128`, `code_256` | 1 seed (`baseline` is 1,024 / 512) |
| Objects removed | `objects_removed` | 1 seed; collects its own dataset |
| Second environment | `museum`, `museum_untrained` | 3 seeds |
| Navigation | `configs/thesis/navigation/*.yaml` (28 configs) | 3 policy seeds (7, 8, 9); reads `tag:baseline` |

<details>
<summary><strong>Manual single-condition commands, seeds, dependent models & five-stage decoding</strong></summary>

For a single condition `C` (default training seed 42; collection, split, and visual encoder always keep seed 42):

```bash
pc pipeline -c configs/thesis/C.yaml --place-tag C
pc collect-representations -c configs/thesis/C.yaml -o reuse.place_model_artifact_id=tag:C
pc measures -c configs/thesis/C.yaml -o reuse.place_model_artifact_id=tag:C
```

Additional seeds (`1`, `2`) and aggregation across seeds:

```bash
pc pipeline -c configs/thesis/C.yaml -o seed.training_seed=1 --place-tag C_seed1
pc collect-representations -c configs/thesis/C.yaml -o reuse.place_model_artifact_id=tag:C_seed1
pc measures -c configs/thesis/C.yaml -o reuse.place_model_artifact_id=tag:C_seed1
pc summarize measures --output measures/summary.csv
```

`pc measures` writes `measures/<condition>__seed<seed>__<model>.csv`, plus `_units.csv` (per-unit
metrics) and `_within_episode.csv` (step-by-step decoding error). `pc summarize` groups by
condition and writes `n`, mean, and sample SD (omitting columns with missing values).

**Conditions with special dependencies:**
- `retrofitted_competition`: loads `best_primary` weights from `tag:no_competition`
  (`policies.training_resume: weights_only`), freezes the recurrent encoder, and trains the head,
  predictor, and embeddings for 128 epochs with 10 winners. For seed 1, pass
  `-o seed.training_seed=1 -o reuse.place_model_artifact_id=tag:no_competition_seed1`.
- `competition_added_after_training`: trains nothing; applies read-time top-10 masking
  (`measures.read_time_top_k: 10`) to `tag:no_competition` via `pc measures`.
- `weight_decay_1e-5`: forces a fresh run of the baseline recipe without rerunning data stages—pass
  `--dataset auto` to `pc pipeline`.

**Five-stage & input decoding:**
`pc collect-representations` stores only `encoder.place_codes` by default. Collect all five stages
for the layer-by-layer decoding table (for `feedforward_encoder`, replace `encoder.hidden_state`
with `encoder.backbone_output`):

```bash
pc collect-representations -c configs/thesis/C.yaml -o reuse.place_model_artifact_id=tag:C \
  -o 'representation_collection.sources=[encoder.hidden_state,encoder.pre_sparsifier,encoder.place_codes,predictor.hidden_state,predictor.place_codes]'
```

Pass `--inputs` to `pc measures` to also decode the visual latent and the 16-frame latent stack.

</details>

<details>
<summary><strong>Mapping thesis tables to CSV columns</strong></summary>

| Thesis table | Measures CSV columns |
|---|---|
| Scorecard: decoding & single units (mean ± SD) | `decode_encoder.place_codes_position_ridge_rmse`, `..._ridge_r2`, `..._position_mlp_rmse`, `..._heading_ridge_median_error_degrees`, `silent_fraction`, `information_above_null95_all_units_mean`, `field_area_percent_finite_median`, `_q25`, `_q75` |
| Single-unit measures (all models) | `spatial_information_bits_all_units_mean` and `*_all_units_zero_filled_median` (fields, split-half, traversal response, variance explained) |
| Population measures (all models) | `participation_ratio`, `step_trustworthiness`, `step_continuity`, `partial_spearman_euclidean`, `mean_units_per_visited_location` |
| Decoding at five stages | `decode_<source>_*` (after collecting all five sources) |
| Shuffled-code chance decoding | `decode_<source>_position_ridge_shuffled_code_rmse` |
| Within-episode decoding error | `_within_episode.csv`; `decode_<source>_position_ridge_first_step_rmse`, `_last_512_steps_rmse` |
| Full ablation tables | `full_*` columns, `participation_ratio`, `step_trustworthiness` |
| Single-traversal responses | `traversal_*` columns |
| Navigation success | Output of `pc navigation-measures` |

</details>

## Navigation

Downstream PPO and 3-step DQN agents (`configs/thesis/navigation/`, 28 configs across two goals:
`north` at `(0, 18)` and `south` at `(18, -22)`) read the frozen `baseline` model (`tag:baseline`,
loaded from `best_primary`; all other measures use `last`). Train `baseline` first, then run with
policy seeds `7`, `8`, and `9`:

```bash
pc downstream-train -c configs/thesis/navigation/ppo_place_code_north.yaml -o seed=7
pc navigation-measures runs/by_id --epsilon 0.05 --output navigation/policies.csv
pc summarize navigation/policies.csv --output navigation/summary.csv
```

- **Inputs (7):** `place_code` (L2-normalized $k$-winners code), `recurrent_state` (top LSTM
  layer), `visual_latent`, `pixels` (60×80 RGB CNN trained end-to-end), `coordinates` (true
  position / 36), `synthetic_place_cells`, and `synthetic_grid_cells` (512 analytic units). Every
  input is concatenated with the scaled goal position and $(\sin\theta, \cos\theta)$.
- **Task:** Episodes start anywhere in the four rooms, last up to 1,024 steps, and give reward
  $1 - 0.2 \times \text{step} / 1024$ upon reaching the goal.
- **Evaluation (`pc navigation-measures`):** Takes the newest finished run per config/seed, scores
  30 deterministic test starts (plus `--epsilon 0.05` noisy starts), counts period-1/2 absorbing
  failure loops in the final 64 poses, and computes sample-efficiency milestones (first of 3
  consecutive 100k-step bins ≥50% and ≥80% success).

## What the measures compute

| Measure group | Scope | Summary |
|---|---|---|
| **Single units** | First 512 test episodes | Rectified 60×60 rate maps, Skaggs information above 999 circular shifts, 4-connected fields, split-half correlation, held-out $R^2$, and traversal hit rate |
| **Decoding** | 512 train / val / test episodes (step 15+) | Ridge (10 penalties) + 2×128 MLP for position and heading; shift and shuffled-code chance controls; per-step within-episode error |
| **Similarity** | First 128 test episodes | Cosine similarity vs. Euclidean distance across 8M cross-episode pairs; half-distance overall and for aligned (<45°) vs. opposite (>135°) headings |
| **Traversals** | All test episodes | Unsmoothed 60×60 field/core traversal hit rates, 8-sector heading preference (even/odd split), and circular-shift null |
| **Population** | Analysis report (all test episodes) | Participation ratio, trustworthiness/continuity ($k=15$), partial Spearman correlation controlling for path distance, and mean active fields per bin |
| **Training curves** | Every 8 epochs during training | Validation `xy_decode_rmse`, `participation_ratio`, and `never_selected_fraction` in `logs/stage_train_model.log` |

<details>
<summary><strong>Exact parameters and definitions</strong></summary>

- **Single units:** Positive part of each unit on 60×60 bins with Gaussian smoothing $\sigma = 0.3$
  bins. Skaggs information compared against 999 within-episode circular shifts ($\ge 5\%$ of
  episode length); information above null is $\max(I - P_{95}, 0)$, averaged over all units with
  silent units at zero. Fields are 4-connected components above 20% of peak; area is normalized by
  visited bins. Split-half correlation uses raw signed codes averaged over even/odd plus 20 random
  balanced splits. Held-out variance explained is $1 - \text{SS}_{\text{res}} / \text{SS}_{\text{tot}}$
  between unsmoothed even and odd rate maps (both directions). Traversal hit rate is the fraction
  of field traversals reaching 30% of the unit's 99.5th-percentile activity (units with $\ge 5$
  traversals).
- **Decoding:** Ridge regression with train-set standardization and 10 penalties ($10^{-6}$ to
  $10^{3}$) selected on validation; 2-layer 128-unit ReLU MLP (AdamW, up to 200 epochs, early
  stopping on validation). Heading is decoded as $(\sin\theta, \cos\theta)$ and scored by median
  angular error.
- **Similarity:** 8 million pairs sampled from different episodes (every 4th step); half-distance
  is where mean cosine similarity drops to half its contact value.
- **Traversals:** Forward pass over all test episodes (`evaluation.device`, auto GPU/CPU); 20%
  field and 50% core thresholds, 30% of 99.5th-percentile response, 8 heading sectors (preferred
  sector chosen on even episodes, scored on odd), 999 shifts (`measures.traversal_shifts`; 100 for
  museum).
- **Population:** Participation ratio on 5,000 random steps; trustworthiness and continuity
  ($k = 15$) on 4,096 random steps; partial Spearman of code distance ($1 - r$) vs. Euclidean
  distance controlling for path distance on 20×20 bins.

</details>

## Running on a cluster

Execution profiles in `configs/launcher/` define where and how jobs run: `local`, `slurm` (neutral
defaults), and `hpc3` (lab H100 profile; see [docs/guide_hpc3.md](docs/guide_hpc3.md) and
[docs/guide_slurm.md](docs/guide_slurm.md)). Keep personal settings (account, QOS, partition, SSH
host/checkout) outside git in `~/.config/placecell/user.yaml` or `PLACECELL_*` environment
variables (`pc doctor` prints which file it reads).

| Command | What it does |
|---|---|
| `pc reproduce --profile hpc3` | Submits the full dependency chain with concurrency lanes (`max_concurrent_*_jobs`) |
| `pc submit -c <config> -o launcher=hpc3` | Renders and submits one SLURM batch script (`--dry-run` writes without submitting) |
| `pc hpc -c <config> -o launcher=hpc3` | From a laptop: syncs checkout, freezes code in `.code_snapshots/`, submits, streams log |
| `pc hpc-logs --job-id <id>` / `pc remote-sync` | Reattach to a running job's log / sync checkout without submitting |
| `pc reproduce --profile hpc3 --remote` | Syncs from a laptop and runs `pc reproduce` on the cluster login node |

**Node-safety guardrails (built into `launch/submit.py`):**
- Per-job `TMPDIR`/caches, capped BLAS/OpenMP threads, and a 1-minute CUDA sanity check before GPU work starts.
- 120 s timeout warning that forwards `SIGTERM` to the entire process group and cleans up temporary files on exit or `scancel`.
- Collection workers run spawned (one env per worker, bounded by CPU allocation) with 300 s stall and 90% memory watchdogs.
- Failed upstream jobs cancel dependents automatically, and concurrency lanes cap active GPU/CPU jobs.

## Compute

Measured on full-size WallGap runs (8,192 episodes × 2,048 steps):

| Stage | Resources | Typical runtime |
|---|---|---|
| Data collection | 1 GPU (WallGap EGL or museum JAX) | ~3 h |
| Visual autoencoder | 1 GPU | ~2 h |
| Place-cell model (128 epochs) | 1 H100-class GPU | ~4 h |
| `pc analyze` (all test episodes) | 16 CPUs (example-episode GIF infers 1 episode) | ~5 h |
| `pc collect-representations` | 1 GPU | minutes |
| `pc measures` | GPU or CPU (`evaluation.device`); chunked shift nulls | minutes–hours |
| Navigation (3M steps / policy) | CPU (GPU for `pixels`); 7 policies in parallel | PPO ~6–7 h, DQN ~9–11 h per batch of 7 |

Full thesis reproduction (3 data chains, 83 model trainings, 84 measure jobs, 84 navigation policies)
takes ~750 GPU hours for models (~2 weeks at 2 concurrent GPUs), ~700 hours for navigation, and
well under 1 TB of disk (raw dataset >10 GB, encoded 2.6 GB, trained model 1.4 GB, stored forward
pass 3.5 GB for place codes / ~20 GB for all five stages).

## Repository layout

```text
configs/
  thesis/                   50 thesis condition configs + navigation/ (28 RL configs)
  experiment/ downstream/   base WallGap, museum, smoke, PPO, and DQN recipes
  launcher/ study/          execution profiles (local, slurm, hpc3) + sweep/curriculum examples
  reproduce.yaml            seeds, stage decoding, and smoke sizes for pc reproduce
src/placecell_research/
  config/ launch/ reproduce/  typed schema, pc CLI, SLURM/remote launchers, reproduction planner
  stages/ envs/ collection/   pipeline stages, MiniWorld WallGap, JAXenstein museum, collectors
  datasets/ vision/           Zarr I/O, splits, staging, convolutional autoencoder
  spatial_model/ objectives/  encoder, predictor, sparsifiers, EMA teacher, losses
  acceleration/                optional Metal and CUDA recurrent kernels
  training/ evaluation/       training loop, checkpointing, inference, decoders
  analysis/ numerics/         pc analyze modules and rate-map/geometry kernels
  measures/ downstream/       pc measures, pc summarize, RL navigation agents
  studies/ artifacts/ tracking/  sweeps, curricula, artifact registry, run records
minimal/place_cells.py      self-contained one-file baseline and pipeline
docs/                       local, hpc3, and generic SLURM setup guides
scripts/                    environment setup, SLURM scripts and training benchmark
tests/                      pytest suite
CITATION.cff                machine-readable thesis citation metadata
.github/workflows/ci.yml    GitHub Actions ruff + pytest workflow
```

<details>
<summary><strong>Other CLI commands (sweeps, curricula, single stages)</strong></summary>

- `pc sweep -c configs/study/example_grid.yaml` — train a parameter grid over an existing data
  chain (run `pc pipeline -c configs/experiment/smoke_museum.yaml` first).
- `pc curriculum -c configs/study/example_curriculum.yaml` — build data and train a multi-phase
  curriculum.
- `pc analyze` — enable any extra module from `src/placecell_research/analysis/registry.py` under
  `analysis.targets.<target>.modules`.
- Single stages: `pc inspect-config`, `pc collect`, `pc create-split`, `pc train-vision`,
  `pc encode-dataset`, `pc train-model`, `pc evaluate`, `pc downstream-train`,
  `pc downstream-rollout`, `pc --version`, `pc --help`.

</details>

## Citation

If you use this codebase or its configurations, please cite it via [CITATION.cff](CITATION.cff)
(also available from GitHub's **Cite this repository** panel).
