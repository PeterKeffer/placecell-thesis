# Running on the lab cluster (`hpc3`)

Guide for the lab cluster used for the thesis, where `spack` provides conda, git, and `mesa-glu`
(`libGLU` for MiniWorld) and internet access goes through a proxy. `scripts/slurm/site/hpc3.sh`
configures both and is sourced automatically by `setup_env.sh --site hpc3` and every submitted job.

> **Storage rule:** Keep the checkout, conda environment, and all outputs on `/share/klab/<user>`
> (students: `/share/klab/labstudents/<your folder>`), not in `$HOME`.

## 1. One-time setup

```bash
ssh <user>@hpc3.rz.uos.de -o ServerAliveInterval=60 -o ServerAliveCountMax=10
tmux new -s placecell
export http_proxy=http://rhn-proxy.rz.uos.de:3128 https_proxy=http://rhn-proxy.rz.uos.de:3128
spack load git@2.31.1
cd /share/klab/<user>
git clone https://github.com/PeterKeffer/placecell-thesis.git && cd placecell-thesis
bash scripts/setup_env.sh --site hpc3 --prefix /share/klab/<user>/<folder>
```

- `tmux` keeps the install alive if SSH drops (`tmux attach -t placecell` to reattach).
- Proxy and `spack load git` are only needed before the clone; afterward `scripts/slurm/site/hpc3.sh`
  handles them.
- `setup_env.sh --site hpc3` uses spack's `miniconda3@4.10.3` (never installs Miniforge), creates
  an ~8 GB environment at `<folder>/envs/placecell`, and stages temp files in `<folder>/setup_tmp`
  so `/tmp` cannot fill up.

## 2. Activate (every login)

```bash
cd /share/klab/<user>/placecell-thesis
source scripts/slurm/site/hpc3.sh && eval "$(conda shell.bash hook)" && conda activate /share/klab/<user>/<folder>/envs/placecell
pc doctor --no-render
```

(`setup_env.sh` prints this exact line with your full paths.) `--no-render` skips OpenGL checks on
the GPU-less login node; every batch job verifies CUDA, EGL, and MiniWorld textures before running.

## 3. Submit reproduction jobs

```bash
pc reproduce --profile hpc3 --dry-run
pc reproduce --profile hpc3 --smoke --only baseline
pc reproduce --profile hpc3
```

- `--dry-run` prints the plan and writes scripts without submitting.
- `--smoke --only baseline` submits 7 toy jobs into `smoke/` to verify the end-to-end chain.
- Rerunning `pc reproduce` skips finished and already-queued jobs. Filter with `--only` / `--seeds`.

### Lab profile defaults (`configs/launcher/hpc3.yaml`)

No personal `user.yaml` is needed on `hpc3`. The profile enforces lab policy automatically:
- **Access & partitions:** `account: klab`, `qos: klab`; GPU jobs on `klab-gpu`, CPU jobs
  (`pc measures`, summaries) on `klab-cpu` (`klab-l40s` is also available to lab members).
- **GPUs:** Requests a full H100 80 GB (`--gres=gpu:H100.80gb:1`) and refuses 10 GB MIG slices
  (MIG lacks graphics APIs for MiniWorld and sufficient VRAM).
- **Nodes:** Excludes `klab-7` (intermittent CUDA failures). To target the B200 node (`klab-8`,
  batch jobs only), pass `-o launcher.gpu_type=B200`.
- **Resources & concurrency:** 200 GB RAM, 16 CPUs, 48 h per GPU job; capped at **2 concurrent GPU
  jobs** and **7 concurrent CPU jobs** (raise `-o launcher.max_concurrent_gpu_jobs=N` only with lab
  agreement).

## 4. Monitor and cancel jobs

```bash
squeue --me -o '%.10i %.45j %.8T %.10M %R'
tail -f runs/slurm_logs/pc.train.baseline.s42_<jobid>.out
scancel <jobid>
squeue --me -h -o '%i %j' | awk '$2 ~ /^pc\./ {print $1}' | xargs -r scancel
```

Jobs are named `pc.<step>`. Canceling one job also cancels its downstream dependents; the last
command cancels only your `pc.*` reproduction jobs.

## 5. Results

Outputs land in `measures/` (`summary.csv` and per-model CSVs), `navigation/` (`summary.csv`,
`policies.csv`), `artifacts/`, `runs/by_id/`, and `runs/slurm_logs/`. See
[Reproducing the thesis](../README.md#reproducing-the-thesis) for the column-to-table mapping.

## 6. Interactive GPU debugging

```bash
sinfo -h -o "%N %G"
salloc -p klab-gpu -x klab-8 --gres=gpu:H100.80gb:1 -c 8 --mem 64G -t 04:00:00 srun --pty bash
```

(`-x klab-8` avoids the batch-only B200 node; interactive sessions are capped at 4 hours.)

## 7. Submitting from a laptop

Create `~/.config/placecell/user.yaml` on your laptop:

```yaml
remote:
  host: <ssh alias of hpc3>
  repo_root: /share/klab/<user>/placecell-thesis
  python: /share/klab/<user>/<folder>/envs/placecell/bin/python
```

Then run `pc reproduce --profile hpc3 --remote` (full plan) or
`pc hpc -c configs/thesis/<condition>.yaml -o launcher=hpc3` (single run with streamed logs).
See [Running on a cluster](../README.md#running-on-a-cluster).

## Troubleshooting

- **`OSError: [Errno 28] No space left on device`:** `/tmp` is full. `setup_env.sh` keeps its temp
  files under `--prefix`; for manual installs run `export TMPDIR=/share/klab/<user>` first.
- **`undefined symbol: EVP_KDF_ctrl` from `git`:** Run `spack load git@2.31.1` (handled by
  `hpc3.sh`).
- **Job stuck on `ReqNodeNotAvail`:** Check `sinfo -Nl -n <node>`. Drained "kill task failed" nodes
  need an admin; otherwise allow ~15 minutes for scheduling.
