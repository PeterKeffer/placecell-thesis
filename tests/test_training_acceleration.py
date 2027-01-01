"""Integration checks for spatial training, including replay across irregular batches."""

import math
from pathlib import Path

import pytest
import torch
from torch import nn

from placecell_research.acceleration.recurrent import run_recurrent, training_recurrence
from placecell_research.config import load_experiment_config, validate_experiment_config
from placecell_research.config.acceleration import validate_acceleration
from placecell_research.config.schema import (
    ObjectiveConfig,
    SelectionPolicyConfig,
    SparsifierConfig,
    SpatialModelConfig,
    TemporalFamilyConfig,
)
from placecell_research.objectives import build_objectives
from placecell_research.spatial_model.builder import ModelBuildContext, build_place_model
from placecell_research.spatial_model.components.temporal.recurrent import LSTMSequenceTemporal
from placecell_research.training import TrainLoopConfig, train_model
from placecell_research.training.cuda_graph import CudaGraph
from placecell_research.training.gradients import GradientStep, _scaled_backward
from placecell_research.training.optimizer import build_optimizer


def _config(mode):
    fused = mode in ("mps_fused", "mps_mixed", "cuda_fused")
    config = SpatialModelConfig(
        encoder=TemporalFamilyConfig(
            family="lstm", layer_sizes=[1024 if fused else 32], normalize_codes=False
        ),
        predictor=TemporalFamilyConfig(
            family="gru", layer_sizes=[512 if fused else 32], normalize_codes=False
        ),
        sparsifier=SparsifierConfig(type="kwinners", k_fraction=0.25),
        objectives={
            "prediction": ObjectiveConfig(type="prediction_alignment"),
            "vicreg": ObjectiveConfig(type="vicreg", targets=["encoder.place_codes"]),
        },
    )
    training = config.training
    training.acceleration = mode
    training.batch_size = 16
    training.code_dim = 32
    training.epochs = 1
    training.allow_tf32 = False
    training.selection = SelectionPolicyConfig(
        save_best_primary=False, save_best_validation_loss=False, save_last=False
    )
    return config


def _batch(count=16, seed=3):
    generator = torch.Generator().manual_seed(seed)
    return {
        "latent": torch.randn(count, 7, 8, generator=generator),
        "actions": torch.randint(0, 3, (count, 7), generator=generator),
        "kinematics": torch.randn(count, 7, 2, generator=generator),
        "valid_steps": torch.ones(count, 7, dtype=torch.bool),
    }


def _build(config):
    torch.manual_seed(42)
    model = build_place_model(config, ModelBuildContext(3, 8, 2, 4))
    return model, build_objectives(model, config)


def _train(config, device, tmp_path, batches):
    model, objectives = _build(config)
    recorded = []
    loop = TrainLoopConfig(
        config.training,
        tmp_path,
        torch.device(device),
        step_metrics_callback=lambda metrics, step: recorded.append(metrics),
    )
    train_model(model, objectives, config, batches, None, loop)
    return model, recorded


def test_default_and_cli_overrides():
    from placecell_research.stages.train_place_model import _place_model_resume_fingerprint_payload

    path = Path(__file__).resolve().parents[1] / "configs/thesis/baseline.yaml"
    native = load_experiment_config(path)
    assert native.spatial_model.training.acceleration == "native"
    payload = _place_model_resume_fingerprint_payload(native)
    assert "acceleration" not in payload["spatial_model"]["training"]
    for mode in ("cuda_graph", "cuda_mixed", "cuda_fused", "mps_fused", "mps_mixed"):
        config = load_experiment_config(path, [f"spatial_model.training.acceleration={mode}"])
        validate_experiment_config(config)
        assert config.spatial_model.training.acceleration == mode
        payload = _place_model_resume_fingerprint_payload(config)
        assert payload["spatial_model"]["training"]["acceleration"] == mode


def test_unsupported_modes_fail_before_training():
    config = _config("mps_fused")
    with pytest.raises(ValueError, match="requires mps"):
        validate_acceleration(config, config.training, "cpu")
    config.training.batch_size = 15
    with pytest.raises(ValueError, match="multiple of 16"):
        validate_acceleration(config, config.training, "mps")
    config = _config("mps_mixed")
    config.training.gradient_clip_mode = "component"
    with pytest.raises(ValueError, match="global clipping"):
        validate_acceleration(config, config.training, "mps")
    config = _config("cuda_mixed")
    config.sparsifier.kwinners_boost_strength = 0.1
    with pytest.raises(ValueError, match="fixed k-winners"):
        validate_acceleration(config, config.training, "cuda")
    config.training.bptt_window = 3
    with pytest.raises(ValueError, match="full sequences"):
        validate_acceleration(config, config.training, "cuda")


@pytest.mark.parametrize("mode", ["mps_fused", "mps_mixed"])
def test_partial_batch_and_initial_state_keep_native_recurrence(mode):
    layer = nn.GRU(8, 8, batch_first=True)
    inputs = torch.randn(16, 5, 8)
    state = torch.randn(1, 16, 8)
    with training_recurrence(mode):
        torch.testing.assert_close(run_recurrent(layer, inputs[:3], None), layer(inputs[:3]))
        torch.testing.assert_close(run_recurrent(layer, inputs, state), layer(inputs, state))
    torch.testing.assert_close(run_recurrent(layer, inputs, None), layer(inputs))


@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
def test_single_sequence_cpu_lstm_inference(context):
    model = LSTMSequenceTemporal(5, [8, 4]).eval()
    inputs = torch.randn(1, 6, 5)
    state = ([torch.randn(1, 8), torch.randn(1, 4)], [torch.randn(1, 8), torch.randn(1, 4)])
    expected = model.forward_sequence(inputs, state)
    enabled = torch.backends.mkldnn.enabled
    with context():
        torch.testing.assert_close(model.forward_sequence(inputs, state), expected)
        outputs = []
        for frame in inputs.unbind(1):
            output, state = model.forward_step(frame, state)
            outputs.append(output)
        torch.testing.assert_close((torch.stack(outputs, dim=1), state), expected)
    assert torch.backends.mkldnn.enabled == enabled


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_mps_mixed_keeps_reduced_precision_inside_the_recurrence():
    layer = nn.LSTM(1024, 1024, batch_first=True, device="mps")
    inputs = torch.randn(16, 5, 1024, device="mps")
    saved_dtypes = set()

    def record_dtype(tensor):
        saved_dtypes.add(tensor.dtype)
        return tensor

    with training_recurrence("mps_mixed"):
        with torch.autograd.graph.saved_tensors_hooks(record_dtype, lambda tensor: tensor):
            output, (hidden, cell) = run_recurrent(layer, inputs, None)
    assert torch.float16 in saved_dtypes
    assert output.dtype == hidden.dtype == cell.dtype == torch.float32


def _gradient_step():
    config = _config("cuda_graph")
    model, objectives = _build(config)
    optimizer, groups = build_optimizer(model, objectives.auxiliary_heads, config.training)
    parameters = [p for group in groups.values() for p in group]
    return GradientStep(model, objectives, config, config.training, optimizer, parameters)


def test_graph_replay_requires_dense_matching_inputs():
    graph = CudaGraph(_gradient_step())
    batch = _batch()
    assert graph.accepts(batch)
    assert not graph.accepts(_batch(count=3))
    graph.inputs = batch
    assert graph.accepts(_batch(seed=9))
    assert not graph.accepts({**batch, "actions": batch["actions"].int()})
    assert not graph.accepts({k: v[:, :-1] for k, v in batch.items()})
    assert not graph.accepts({**batch, "extra": torch.tensor(0)})
    padded = _batch()
    padded["valid_steps"][0, -1] = False
    assert not graph.accepts(padded)


@pytest.mark.parametrize("max_norm", [0.1, 100.0])
def test_scaled_gradients_match_global_clipping(max_norm):
    parameter = nn.Parameter(torch.tensor([2.0, -3.0]))
    unused = nn.Parameter(torch.zeros(1))
    reference = nn.Parameter(parameter.detach().clone())
    reference.square().sum().backward()
    expected_norm = nn.utils.clip_grad_norm_([reference], max_norm)
    norm = _scaled_backward(parameter.square().sum(), [parameter, unused], max_norm)
    torch.testing.assert_close(norm, expected_norm)
    torch.testing.assert_close(parameter.grad, reference.grad)
    assert unused.grad is None


def test_dense_step_matches_masked_loss_and_gradients():
    step = _gradient_step()
    batch = _batch()
    expected_metrics, _ = step(batch)
    expected_grads = [p.grad for p in step.parameters]
    metrics, _ = step(batch, dense=True)
    torch.testing.assert_close(metrics, expected_metrics)
    torch.testing.assert_close([p.grad for p in step.parameters], expected_grads)


@pytest.mark.parametrize(
    "mode", ["mps_fused", "mps_mixed", "cuda_graph", "cuda_mixed", "cuda_fused"]
)
def test_training_replay_and_native_checkpoint(mode, tmp_path):
    device = mode.split("_")[0]
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    config = _config(mode)
    padded = _batch(seed=4)
    padded["valid_steps"][:, -2:] = False
    batches = [_batch(), padded, _batch(count=3), _batch(seed=5)]
    accelerated, recorded = _train(config, device, tmp_path, batches)
    if device == "cuda":
        assert [m["train/cuda_graph"] for m in recorded] == [1, 0, 0, 1]
    config.training.acceleration = "native"
    native, reference = _train(config, device, tmp_path, batches)
    for actual, expected in zip(recorded, reference, strict=True):
        assert math.isfinite(actual["train/grad_norm"])
        torch.testing.assert_close(
            actual["loss/total"],
            expected["loss/total"],
            atol=0.01 if mode.endswith("_mixed") else 1e-4,
            rtol=0,
        )
    native.cpu().load_state_dict(accelerated.state_dict(), strict=True)
    assert all(p.dtype == torch.float32 for p in accelerated.parameters())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_mps_mixed_stops_before_updating_on_gradient_overflow(tmp_path):
    config = _config("mps_mixed")
    model, objectives = _build(config)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.register_hook(lambda grad: torch.full_like(grad, torch.inf))
    loop = TrainLoopConfig(config.training, tmp_path, torch.device("mps"))
    with pytest.raises(FloatingPointError, match="gradient norm"):
        train_model(model, objectives, config, [_batch()], None, loop)
    torch.testing.assert_close(model.cpu().state_dict(), initial, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_nonfinite_replay_stops_before_optimizer_or_teacher_update(tmp_path):
    config = _config("cuda_mixed")
    model, objectives = _build(config)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    batch = _batch()
    batch["latent"].fill_(float("nan"))
    loop = TrainLoopConfig(config.training, tmp_path, torch.device("cuda"))
    with pytest.raises(FloatingPointError):
        train_model(model, objectives, config, [batch], None, loop)
    torch.testing.assert_close(model.cpu().state_dict(), initial, rtol=0, atol=0)
