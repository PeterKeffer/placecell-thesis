# Quickstart

Choose the path that fits what you want to do:

| Goal | Where to look |
|---|---|
| Run the 1-file baseline in ~1 minute | `python minimal/place_cells.py --smoke` ([below](#one-file-smoke-run)) |
| Run the full package locally (Linux, macOS, or Windows via WSL2) | [docs/guide_local.md](docs/guide_local.md) |
| Reproduce on the lab cluster (`hpc3`) | [docs/guide_hpc3.md](docs/guide_hpc3.md) |
| Reproduce on another SLURM cluster | [docs/guide_slurm.md](docs/guide_slurm.md) |

## First local run

```bash
git clone https://github.com/PeterKeffer/placecell-thesis.git && cd placecell-thesis
bash scripts/setup_env.sh
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/miniforge3/envs/placecell
pc doctor
pc reproduce --profile local --smoke --only baseline
```

Prefer [`uv`](https://docs.astral.sh/uv/)? Replace `setup_env.sh` + `conda activate` with:

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[rl,jax,dev]" -c constraints.txt
```

`pc reproduce --profile local --smoke --only baseline` runs the 7-job baseline chain at toy size
and writes to `smoke/`.
- **macOS:** MiniWorld needs an awake display—run `caffeinate -u -t 5 && caffeinate -d -i pc reproduce ...`.
- **Windows:** Run inside WSL2 for MiniWorld EGL and cluster-script compatibility.

## One-file smoke run

Once the environment is active, run the standalone baseline without the full package pipeline:

```bash
python minimal/place_cells.py --smoke
```

This finishes in ~1 minute on a laptop and writes `episodes/`, plots, and `rate_maps.npz` to
`place_cells_run/`.

See [README.md](README.md) for the model overview, thesis conditions, and measures.
