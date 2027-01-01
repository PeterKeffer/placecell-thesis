"""Time complete spatial training updates on identical synthetic batches, without rendering."""

import argparse
import gc
import json
import os
import platform
import tempfile
import time
from pathlib import Path
from typing import get_args

import torch

from placecell_research.config import load_experiment_config
from placecell_research.config.schema import SelectionPolicyConfig, TrainingAcceleration
from placecell_research.objectives import build_objectives
from placecell_research.spatial_model.builder import ModelBuildContext, build_place_model
from placecell_research.training import TrainLoopConfig, train_model

BASELINE = Path(__file__).resolve().parents[1] / "configs/thesis/baseline.yaml"


def _now():
    if hasattr(time, "CLOCK_MONOTONIC_RAW"):
        return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    return time.perf_counter()


def benchmark(args, mode, batches):
    config = load_experiment_config(BASELINE).spatial_model
    config.training.epochs = 1
    config.training.batch_size = args.batch_size
    config.training.acceleration = mode
    config.training.allow_tf32 = args.allow_tf32
    config.training.selection = SelectionPolicyConfig(
        save_best_primary=False, save_best_validation_loss=False, save_last=False
    )
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    model = build_place_model(config, ModelBuildContext(3, 64, 4, len(batches)))
    objectives = build_objectives(model, config)
    timestamps = {}

    def record_time(progress):
        if progress.completed in (0, args.warmup, len(batches)):
            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()
            timestamps[progress.completed] = _now()

    with tempfile.TemporaryDirectory() as work:
        loop = TrainLoopConfig(
            config.training,
            Path(work),
            device,
            sequence_length=args.steps,
            progress_callback=record_time,
        )
        result = train_model(model, objectives, config, batches, None, loop)
    seconds = timestamps[len(batches)] - timestamps[args.warmup]
    return {
        "mode": mode,
        "warmup_seconds": timestamps[args.warmup] - timestamps[0],
        "ms_per_update": 1000 * seconds / args.updates,
        "frames_per_second": args.batch_size * args.steps * args.updates / seconds,
        "mean_loss": result.final_metrics["loss/total"],
        "graph_fraction": result.final_metrics.get("train/cuda_graph", 0.0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], required=True)
    parser.add_argument("--modes", nargs="+", choices=get_args(TrainingAcceleration))
    parser.add_argument(
        "--allow-tf32", action="store_true", help="Allow TF32 as in the CUDA training baseline."
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=128, help="frames per sequence")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--updates", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.allow_tf32 and args.device != "cuda":
        parser.error("--allow-tf32 requires --device cuda.")
    if min(args.batch_size, args.warmup, args.updates) < 1 or args.steps < 2:
        parser.error("Use positive batch size, warmup and updates, and at least two frames.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable in this PyTorch environment.")
    modes = (
        args.modes
        or {
            "cpu": ["native"],
            "mps": ["native", "mps_fused"],
            "cuda": ["native", "cuda_graph", "cuda_mixed"],
        }[args.device]
    )
    device_name = {
        "cpu": platform.machine,
        "mps": torch.backends.mps.get_name,
        "cuda": torch.cuda.get_device_name,
    }[args.device]()
    settings = {
        **vars(args),
        "modes": modes,
        "device_name": device_name,
        "torch": torch.__version__,
    }
    if args.device == "cuda":
        settings["allocator_env"] = {
            key: os.environ[key]
            for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")
            if key in os.environ
        }
    print(json.dumps(settings), flush=True)
    generator = torch.Generator().manual_seed(args.seed)
    shape = (args.batch_size, args.steps)
    # Cycle a fixed pair so the host memory budget is independent of the update count.
    pair = [
        {
            "latent": torch.randn(*shape, 64, generator=generator),
            "actions": torch.randint(0, 3, shape, generator=generator),
            "kinematics": torch.randn(*shape, 4, generator=generator),
            "valid_steps": torch.ones(shape, dtype=torch.bool),
        }
        for _ in range(2)
    ]
    batches = [pair[i % 2] for i in range(args.warmup + args.updates)]
    for mode in modes:
        gc.collect()
        if args.device == "mps":
            torch.mps.empty_cache()
        elif args.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        result = benchmark(args, mode, batches)
        if args.device == "cuda":
            result["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
            result["peak_reserved_MiB"] = torch.cuda.max_memory_reserved() / 2**20
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
