# Spatial training on Apple and NVIDIA GPUs

The default `native` mode uses PyTorch. Start there for thesis reproduction. For a new
experiment, time the same model and batch size on the GPU you plan to use. The setting
only affects the spatial training step. Evaluation and checkpoint loading use PyTorch.

The [pinned environment](../constraints.txt) uses PyTorch 2.16.0 on all three devices.
On macOS, a single CPU sequence with gradients disabled uses PyTorch's native LSTM
because oneDNN fails to initialize that inference call. This leaves GPU execution unchanged.

## Benchmark

After [installation](guide_local.md#1-set-up), run from the repository root.

```bash
python scripts/benchmark_training.py --device mps
python scripts/benchmark_training.py --device mps --modes mps_fused mps_mixed mps_mixed mps_fused
python scripts/benchmark_training.py --device cuda
python scripts/benchmark_training.py --device cuda --modes native cuda_graph cuda_fused cuda_mixed
python scripts/benchmark_training.py --device cuda --allow-tf32 --modes native cuda_graph cuda_fused cuda_mixed
```

The benchmark builds the [thesis baseline](../configs/thesis/baseline.yaml) with the same
seed for every mode. It cycles two synthetic batches of 16 sequences with 128 frames,
64 visual features, discrete actions and self-motion. It needs no environment, dataset or
checkpoint. To test the full training shape, set `--batch-size 32 --steps 2048` if
memory permits. Start with `--warmup 1 --updates 2` and one mode per process. Long
native MPS updates can exceed the macOS GPU responsiveness limit.

The JSON lines include the device, PyTorch version and warm-up time. By default the script
warms up for four updates and times 32 updates, including host transfer, forward, backward,
clipping, optimizer and teacher update.
It synchronizes the device at the interval boundaries. Use `--warmup`, `--updates` and
`--modes` to repeat in reverse order. Compare `ms_per_update` at fixed shapes.
The benchmark skips data loading and checkpoint writes. It disables TensorFloat-32 (TF32)
by default. Use `--allow-tf32` to match the CUDA training baseline. Compare modes at the
same `allow_tf32` setting, recorded in the first JSON line.
Synthetic loss is a sanity check. Compare validation metrics across seeds on real data
before adopting a different numerical mode.

### Long sequences on CUDA

On a 10 GiB RTX 3080 under WSL, try `cuda_mixed` with expandable memory segments
before reducing the batch size. Test with and without the environment variable
in separate processes. The setting affects only the command it prefixes.

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True python scripts/benchmark_training.py \
  --device cuda --allow-tf32 --modes cuda_mixed --batch-size 32 --steps 2048 \
  --warmup 1 --updates 4
```

The CUDA header records the allocator environment. Each mode reports peak
allocated and reserved memory in MiB, including warm-up. Reserved memory includes
cached blocks. PyTorch labels [expandable segments](https://docs.pytorch.org/docs/main/notes/cuda.html#optimizing-memory-usage-with-pytorch-alloc-conf)
experimental. If memory is still tight, try `--batch-size 16`. A smaller batch
changes the number of optimizer updates per epoch.

With the command above, PyTorch 2.16.0 processed 101,261 frames/s versus 14,671
with the default allocator. Peak reserved memory fell from 10,290 to 8,556 MiB.
This short comparison used seeds 42–45 and four timed updates per seed on one
card. Check your own GPU and batch shape. The FP32 `cuda_fused` mode needed more
than 10 GiB of live tensors at 32 × 2,048 in a separate test with TF32 off.

## Training

Choose one mode with the existing CLI override or set `acceleration` under
`spatial_model.training` in YAML. Preview a run with `pc inspect-config` in place of
`pc pipeline`.

```bash
pc pipeline -c configs/thesis/baseline.yaml -o spatial_model.training.acceleration=mps_fused
pc pipeline -c configs/thesis/baseline.yaml -o spatial_model.training.acceleration=mps_mixed
PYTORCH_ALLOC_CONF=expandable_segments:True pc pipeline -c configs/thesis/baseline.yaml \
  -o spatial_model.training.acceleration=cuda_mixed
```

| Mode | Recurrent layers | Optimizer and execution |
|---|---|---|
| `native` | PyTorch | Configured optimizer, eager execution |
| `mps_fused` | Custom FP32 Metal | Configured optimizer, eager execution |
| `mps_mixed` | Custom Metal with FP16 inputs and FP32 accumulation | Configured optimizer, eager execution |
| `cuda_graph` | PyTorch cuDNN | Configured Adam or AdamW, CUDA Graph |
| `cuda_fused` | Custom FP32 CUDA | Fused Adam or AdamW, CUDA Graph |
| `cuda_mixed` | cuDNN FP16 | Fused Adam or AdamW, CUDA Graph |

- **Precision.** The CUDA modes respect `training.allow_tf32`. Set it to `false` for
  strict FP32 matrix products. Mixed precision is local to the LSTM and GRU. Master weights,
  k-winners, loss, optimizer state and moving-average teacher updates stay in FP32.
  Both mixed modes scale the loss by 256 and check the loss and gradient norm before
  the optimizer and teacher updates. If they overflow, training stops.
- **Mixed precision on MPS.** Use global gradient clipping without separate cell-type
  heads. The Metal kernels use FP16 copies of recurrent weights and store gates and
  hidden activations in FP16. Matrix sums inside the kernels, the LSTM cell state
  and backward carries stay in FP32. Outputs return to FP32 before competition.
  Use the training option without wrapping the model in autocast.
- **Custom kernels.** Use LSTM width 1,024 or GRU width 512 and a training batch size
  divisible by 16. Sequence length can vary. A short batch that cannot fill a tile,
  any explicit initial state and stepwise calls use PyTorch. Metal needs
  `torch.mps.compile_shader`. The CUDA kernel uses the private
  `torch.cuda._compile_kernel` API, NVRTC and CUDA headers. Set `CUDA_HOME` to the toolkit
  root before Python starts. Use `cuda_graph` or `cuda_mixed` without the custom compiler.
- **CUDA Graphs.** The [compatibility checks](../src/placecell_research/config/acceleration.py)
  cover the latent LSTM/GRU model with fixed k-winners or no competition, one-step
  prediction and VICReg. Use global clipping and full sequences. Warm-up computes
  gradients without advancing Adam or the teacher. Padded batches, smaller final
  batches and changed shapes run eagerly. `train/cuda_graph` reports the fraction
  of updates that used replay.
- **Reuse.** The training mode participates in artifact matching. Native runs keep
  their previous resume fingerprints. Use the same mode for a full optimizer resume.
  To switch modes, specify the source artifact or checkpoint in `reuse` and set
  `-o policies.training_resume=weights_only`. All modes keep the model's parameter
  names and shapes.
  Rounding or a change in the order of sums can change which cells win close competitions.

## Extending the kernels

The [recurrent adapter](../src/placecell_research/acceleration/recurrent.py) takes an
ordinary batch-first `nn.LSTM` or `nn.GRU`. It returns the sequence and terminal states,
including first-order gradients. This example starts from zero initial state.

```python
import torch
from placecell_research.acceleration import fused_recurrent

device = "cuda" if torch.cuda.is_available() else "mps"
layer = torch.nn.GRU(512, 512, batch_first=True, device=device)
inputs = torch.randn(16, 127, 512, device=device)
sequence, hidden = fused_recurrent(layer, inputs)
sequence.square().mean().backward()
```

The device modules own packing and launches. PyTorch computes the input projection and
the weight gradients over all timesteps. MPS accumulates weight gradients in blocks of
up to 32,768 rows to avoid slow matrix products at 32 × 2,048. Check both the short
and full training shapes when changing the block size. Keep the shape checks in sync
with the shader constants.

The [gradient step](../src/placecell_research/training/gradients.py) is shared
by eager and captured execution. Keep optimizer, teacher, callbacks and checkpoint writes
outside capture.

```bash
pytest -q tests/test_fused_recurrent.py tests/test_training_acceleration.py
```

Run on each target GPU. CPU-only runs skip the device tests. Check outputs, terminal
states, input and parameter gradients, a partial batch between two full batches,
finite-value handling and a native checkpoint load before comparing update times.
