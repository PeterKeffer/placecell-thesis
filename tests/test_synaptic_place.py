"""Causality, bounds and integration of the online synaptic rule."""

from pathlib import Path

import pytest
import torch
import yaml

from placecell_research.config.schema import SpatialModelConfig
from placecell_research.spatial_model.builder import ModelBuildContext, build_place_model
from placecell_research.spatial_model.synaptic_place import SynapticPlaceEncoder


@pytest.fixture
def encoder():
    path = Path(__file__).resolve().parents[1] / "configs/spatial_model/gru_expansion_kwinners.yaml"
    config = SpatialModelConfig(**yaml.safe_load(path.read_text()))
    context = ModelBuildContext(
        num_actions=4, observation_dim=64, kinematics_dim=2, total_optimizer_steps=10
    )
    torch.manual_seed(42)
    return build_place_model(config, context).eval().encoder_stack


def memory(encoder, n=512):
    return SynapticPlaceEncoder(encoder, torch.zeros(256), torch.ones(256), torch.arange(1024) < n)


def test_sparse_causal_updates_and_saturation(encoder):
    room = memory(encoder, 1)
    x = torch.linspace(-1, 1, 256)
    raw = encoder.encoder_head.linear(x)
    indices = encoder.encoder_head.linear.weight_mask[0].nonzero().flatten()
    local = x[indices]
    delta = (local.sign() * (local.abs() >= 0.5)).to(torch.int8)
    assert room.weights.shape == (1, 51)
    assert torch.equal(room.columns[0], indices)
    for count in range(1, 5):
        original = room.recall(x, raw)
        output, changed = room.step(x, raw, learn=True)
        assert torch.equal(output, original)
        assert changed.tolist() == ([0] if count <= 3 else [])
        assert torch.equal(room.weights[0], min(count, 3) * delta)
    unchanged = room.weights.clone()
    _, changed = room.step(-x, raw, learn=True)
    assert not len(changed)
    assert torch.equal(room.weights, unchanged)


def test_synapse_can_change_sign_and_ignores_disconnected_inputs(encoder):
    room = memory(encoder, 1)
    x = torch.ones(256)
    raw = torch.arange(1024).float()
    room.step(x, raw, learn=True)
    x[room.columns[0, 0]] = -1
    x[~room.mask[0].bool()] = -100
    for _ in range(2):
        room.step(x, raw, learn=True)
    assert room.weights[0, 0] == -1
    assert (room.weights[0, 1:] == 3).all()
    assert room.weights.dtype == torch.int8
    a = room.recall(x, raw)
    x[~room.mask[0].bool()] = 100
    b = room.recall(x, raw)
    assert a[0] > 0
    assert torch.equal(a, b)


@torch.inference_mode()
def test_walk_reset_and_batch_recall_preserve_weights_and_frozen_encoder(encoder):
    before = {name: v.clone() for name, v in encoder.state_dict().items()}
    room = memory(encoder)
    frames = torch.randn(24, 64)
    outputs = encoder(frames[None])
    room.std.fill_(0.05)
    for i, frame in enumerate(frames):
        code, changed = room.observe(frame, learn=True)
        assert code.count_nonzero() == 15
        assert code.norm() == pytest.approx(1.0)
        assert len(changed) <= 15 and (changed < 512).all()
        if not i:
            torch.testing.assert_close(code, outputs.place_codes[0, 0])
    assert room.weights.count_nonzero() > 0
    snapshot = room.weights.clone()
    room.begin_walk()
    sequence = room.recall(outputs.hidden_state, outputs.pre_sparsifier)
    for i, frame in enumerate(frames):
        code, changed = room.observe(frame, learn=False)
        assert not len(changed)
        torch.testing.assert_close(code, sequence[0, i], atol=2e-5, rtol=2e-5)
    assert torch.equal(snapshot, room.weights)
    assert not memory(encoder).weights.any()
    for name, data in encoder.state_dict().items():
        assert torch.equal(before[name], data)


def test_no_eligible_cells_and_no_signal(encoder):
    raw = torch.randn(1024)
    for room in (memory(encoder, 0), memory(encoder)):
        code, changed = room.step(torch.zeros(256), raw, learn=True)
        assert not len(changed)
        assert torch.equal(code, encoder.sparsifier(raw))


def test_rejects_training_or_mixed_agents(encoder):
    with pytest.raises(ValueError, match="eval mode"):
        memory(encoder.train())
    room = memory(encoder.eval())
    with pytest.raises(ValueError, match="one hidden state"):
        room.step(torch.ones(3, 256), torch.ones(3, 1024), learn=True)
