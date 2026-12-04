# Running on any SLURM cluster

Guide for adapting the repository to a SLURM cluster other than `hpc3` ([hpc3 guide](guide_hpc3.md)).
Setup takes three small pieces: an optional site script (for `module load` / `spack`), a shared
launcher profile, and your personal values in `~/.config/placecell/user.yaml`.

## 1. Site script (only if your cluster uses modules or spack)

Skip this if `conda` is already on `PATH` (or if you want `setup_env.sh` to install Miniforge).
Otherwise create `scripts/slurm/site/<cluster>.sh` (see `scripts/slurm/site/hpc3.sh` for a full
spack example):

```bash
export http_proxy=http://<proxy>:<port> https_proxy=http://<proxy>:<port>
_placecell_shell_options="$(shopt -po nounset pipefail || true)"
case "$-" in *e*) _placecell_shell_options+=$'\nset -e' ;; esac
set +euo pipefail
module load miniconda3   # or: spack load miniconda3
module load git
eval "${_placecell_shell_options}"
unset _placecell_shell_options
```

- The shell-option wrapper preserves `set -euo pipefail` inside batch scripts, where `module` and
  `spack` helpers often return non-zero.
- If MiniWorld needs `libGLU` from a module, export its `lib` directory as
  `PLACECELL_EXTRA_LIBRARY_PATH`.
- `setup_env.sh --site <cluster>` and every job source this script automatically before activating
  the environment.

## 2. Set up the environment

```bash
git clone https://github.com/PeterKeffer/placecell-thesis.git && cd placecell-thesis
bash scripts/setup_env.sh --site <cluster> --prefix <folder on shared storage>
# run the activation command printed at the end of setup_env.sh
pc doctor --no-render
```

Omit `--site <cluster>` if you didn't write a site script. Keep the checkout and `<prefix>/envs/placecell`
(~8 GB) on storage visible to compute nodes; temporary install files stay under `<prefix>/setup_tmp`
and are deleted afterward. On a login node with `sbatch`, `setup_env.sh` automatically selects CUDA
builds of PyTorch and JAX.

## 3. Configure the launcher profile & personal values

Copy `configs/launcher/slurm.yaml` to `configs/launcher/<cluster>.yaml` for cluster-wide defaults:

| Key | Purpose |
|---|---|
| `partition`, `account`, `qos` | Shared cluster defaults (leave empty if per-user) |
| `gpu_type`, `mig_gpu_types` | GPU type for `--gres`; MIG types to refuse (MiniWorld needs a full GPU) |
| `exclude_nodes`, `constraint` | Nodes to avoid / SLURM node features to require |
| `job_resources.measures.partition`, `job_resources.summary.partition` | CPU partition for GPU-less jobs |
| `max_concurrent_gpu_jobs`, `max_concurrent_cpu_jobs` | Lane caps on simultaneously running reproduction jobs |
| `site_env_script` | Relative path to your step-1 script (`site/<cluster>.sh`) |

Put personal overrides in `~/.config/placecell/user.yaml` (never committed to git; these override
the profile, as do `PLACECELL_SLURM_PARTITION`, `PLACECELL_SLURM_ACCOUNT`, and `PLACECELL_SLURM_QOS`):

```yaml
launcher:
  partition: <GPU partition>
  account: <account, if required>
  qos: <qos, if required>
exports:
  PLACECELL_MESA_PREFIX: <software Mesa build, for MiniWorld on CPU nodes>
```

> **EGL on compute nodes:** GPU nodes need system `libEGL.so.1` and the NVIDIA EGL vendor JSON
> (set `PLACECELL_EGL_LIBRARY` if `libEGL.so.1` is outside `/usr/lib64`,
> `/usr/lib/x86_64-linux-gnu`, or `/usr/lib/aarch64-linux-gnu`).
> MiniWorld jobs on CPU nodes need software Mesa in `PLACECELL_MESA_PREFIX`.

## 4. Submit and monitor jobs

```bash
pc reproduce --profile <cluster> --dry-run             # inspect generated #SBATCH & source lines
pc reproduce --profile <cluster> --smoke --only baseline
pc reproduce --profile <cluster>
```

Without a custom profile, `--profile slurm` uses neutral defaults plus your `user.yaml`. Rerunning
`pc reproduce` submits only unfinished, non-queued steps.

```bash
squeue --me -o '%.10i %.45j %.8T %.10M %R'
tail -f runs/slurm_logs/pc.train.baseline.s42_<jobid>.out
scancel <jobid>
squeue --me -h -o '%i %j' | awk '$2 ~ /^pc\./ {print $1}' | xargs -r scancel
```

## 5. Results & submitting from a laptop

Outputs go to `measures/`, `navigation/`, `artifacts/`, `runs/by_id/`, and `runs/slurm_logs/`
([column mapping](../README.md#reproducing-the-thesis)).

To launch from a laptop, add a `remote:` block to the laptop's `~/.config/placecell/user.yaml`:

```yaml
remote:
  host: <ssh alias of login node>
  repo_root: <checkout path on cluster>
  python: <python path printed by setup_env.sh>
```

Then use `pc reproduce --profile <cluster> --remote` or
`pc hpc -c configs/thesis/<condition>.yaml -o launcher=<cluster>`
([Running on a cluster](../README.md#running-on-a-cluster)).
