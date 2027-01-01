# Running on your own computer

Works on Linux, macOS, or Windows (via WSL2), with or without a GPU. Local machines are ideal for
smoke tests, `minimal/place_cells.py`, and single conditions. Full thesis reproduction takes ~750
GPU hours for models and ~700 hours for navigation ([Compute](../README.md#compute)), so use a
cluster for the full plan ([hpc3](guide_hpc3.md) or [any SLURM cluster](guide_slurm.md)).

## 1. Set up

**Option A — conda via `setup_env.sh`:**

```bash
git clone https://github.com/PeterKeffer/placecell-thesis.git && cd placecell-thesis
bash scripts/setup_env.sh
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/miniforge3/envs/placecell
pc doctor
```

`setup_env.sh` uses your existing conda (or installs Miniforge into `--prefix`, default
`~/miniforge3`), creates `<prefix>/envs/placecell` pinned to `constraints.txt`, and prints the
exact activation command. Pass `--dry-run` to preview without changing anything, or `--gpu cpu` /
`--gpu cuda` to override device detection.

**Option B — [`uv`](https://docs.astral.sh/uv/) (Python 3.12):**

```bash
git clone https://github.com/PeterKeffer/placecell-thesis.git && cd placecell-thesis
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[rl,jax,dev]" -c constraints.txt
pc doctor
```

### Platform notes

| Machine | PyTorch / JAX | MiniWorld (WallGap) rendering |
|---|---|---|
| macOS | PyTorch on MPS, JAX on CPU | Window system (keep display awake: `caffeinate -u -t 5 && caffeinate -d -i <cmd>`) |
| Linux (NVIDIA GPU) | CUDA builds | System NVIDIA EGL driver (`libEGL.so.1`) |
| Linux (CPU only) | CPU builds | Software Mesa EGL (set the Mesa env vars from `scripts/slurm/env_miniworld.sh`) |
| Windows | Use WSL2 | Same as Linux above |

The museum environment (JAXenstein) renders in JAX and needs no display or EGL setup.

On Apple Silicon with macOS 27, importing SciPy can fail with `__DATA/__thread_bss`.
In the active Python 3.12 environment, select the other ARM build of the same pinned
SciPy version. This command leaves PyTorch and the other dependencies in place.

```bash
MACOSX_DEPLOYMENT_TARGET=12.0 uv pip install --python-platform aarch64-apple-darwin \
  --reinstall-package scipy --no-deps -c constraints.txt scipy
```

## 2. Smoke test

```bash
pc reproduce --profile local --smoke --only baseline
pytest tests/
```

The smoke run executes the full baseline chain at toy size (data, visual encoder, model, forward
pass, measures, one navigation policy, and summaries) into `smoke/`. Omitting `--only` runs all
154 smoke jobs (~90 minutes, ~1.7 GB on an M-series Mac).

## 3. Run conditions

```bash
pc reproduce --profile local --dry-run
pc reproduce --profile local --only baseline,no_competition --seeds 42
pc reproduce --profile local
```

`--dry-run` prints the planned commands without running them. Any upstream dependencies are added
automatically. If a step fails, fix the issue and rerun the same command—completed steps are
skipped.

## 4. Where results live

- `measures/summary.csv` — mean and SD across seeds per condition
- `measures/<condition>__seed<seed>__<model>.csv` — per-model measures (`_units.csv` and
  `_within_episode.csv` sit alongside it)
- `navigation/summary.csv` and `navigation/policies.csv` — RL navigation results
- `artifacts/` and `runs/by_id/` — cached datasets, checkpoints, reports, and logs

See [Reproducing the thesis](../README.md#reproducing-the-thesis) for the column-to-table mapping.
