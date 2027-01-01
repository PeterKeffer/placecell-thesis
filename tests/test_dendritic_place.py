"""Unit tests for compartmentalized multi-branch dendritic place plasticity."""

from pathlib import Path

import pytest
import torch
import yaml

from placecell_research.config.schema import SpatialModelConfig
from placecell_research.spatial_model.builder import ModelBuildContext, build_place_model
from placecell_research.spatial_model.dendritic_place import DendriticPlaceEncoder


@pytest.fixture
def encoder():
    path = Path(__file__).resolve().parents[1] / "configs/spatial_model/gru_expansion_kwinners.yaml"
    config = SpatialModelConfig(**yaml.safe_load(path.read_text()))
    context = ModelBuildContext(
        num_actions=4, observation_dim=64, kinematics_dim=2, total_optimizer_steps=10
    )
    torch.manual_seed(42)
    return build_place_model(config, context).eval().encoder_stack


def test_episode_zero_matches_frozen_encoder_and_step_is_causal(encoder):
    mem = DendriticPlaceEncoder(encoder, torch.zeros(256), torch.ones(256), n_branches=4)
    h = torch.randn(256)
    raw = encoder.encoder_head.linear(h)
    frozen = encoder.sparsifier(raw)
    torch.testing.assert_close(mem.recall(h, raw), frozen)

    # First learning step must emit the pre-update code, then modify dendrites.
    code_before, changed = mem.step(h, raw, learn=True)
    torch.testing.assert_close(code_before, frozen)
    assert len(changed) == mem.recruit_k
    assert int((mem.updates > 0).sum()) == mem.recruit_k

    # Subsequent recall reflects the newly formed dendritic drive.
    code_after = mem.recall(h, raw)
    assert not torch.equal(code_after, frozen)
    assert (code_after[changed] > 0).all()


def test_compartmentalized_branches_reuse_same_cell_without_overwriting(encoder):
    mem = DendriticPlaceEncoder(
        encoder,
        torch.zeros(256),
        torch.ones(256),
        n_branches=4,
        input_sparsity=1.0,
        recruit_k=1,
        tau=0.6,
    )
    raw = torch.zeros(1024)
    raw[0] = 1.0  # nonzero std
    # Create two orthogonal room patterns A and B.
    x_a = torch.zeros(256)
    x_a[:128] = 1.0
    x_b = torch.zeros(256)
    x_b[128:] = 1.0

    # Learn pattern A onto some cell c on branch b_a.
    _, c_a = mem.step(x_a, raw, learn=True)
    cell = int(c_a[0].item())
    b_a = int(mem.updates[cell].argmax().item())
    w_a_snapshot = mem.weights[cell, b_a].clone()

    # Force homeostasis to make the exact same cell win recruitment for orthogonal pattern B.
    mem.rate.fill_(10.0)
    mem.rate[cell] = 0.0
    _, c_b = mem.step(x_b, raw, learn=True)
    assert int(c_b[0].item()) == cell

    # Pattern B must be routed to a DIFFERENT branch, leaving branch b_a intact.
    active_branches = (mem.updates[cell] > 0).nonzero().flatten().tolist()
    assert len(active_branches) == 2 and b_a in active_branches
    torch.testing.assert_close(mem.weights[cell, b_a], w_a_snapshot)

    # Both orthogonal patterns must now activate the exact same cell at readout.
    assert mem.recall(x_a, raw)[cell] > 0
    assert mem.recall(x_b, raw)[cell] > 0


@torch.inference_mode()
def test_streaming_observe_matches_batch_recall_and_preserves_frozen_encoder(encoder):
    before = {name: v.clone() for name, v in encoder.state_dict().items()}
    mem = DendriticPlaceEncoder(encoder, torch.zeros(256), torch.full((256,), 0.05), n_branches=6)
    frames = torch.randn(24, 64)
    outputs = encoder(frames[None])
    for i, frame in enumerate(frames):
        code, changed = mem.observe(frame, learn=True)
        assert code.count_nonzero() == 15
        assert code.norm() == pytest.approx(1.0)
        if i == 0:
            torch.testing.assert_close(code, outputs.place_codes[0, 0])
    assert int((mem.updates > 0).sum()) > 0

    w_snap = mem.weights.clone()
    u_snap = mem.usage.clone()
    r_snap = mem.rate.clone()
    mem.begin_walk()
    assert mem.state is None

    batch = mem.recall(outputs.hidden_state, outputs.pre_sparsifier)
    for i, frame in enumerate(frames):
        code, changed = mem.observe(frame, learn=False)
        assert len(changed) == 0
        torch.testing.assert_close(code, batch[0, i], atol=2e-5, rtol=2e-5)

    assert torch.equal(mem.weights, w_snap)
    assert torch.equal(mem.usage, u_snap)
    assert torch.equal(mem.rate, r_snap)
    for name, data in encoder.state_dict().items():
        assert torch.equal(before[name], data)


def test_validation_guards(encoder):
    with pytest.raises(ValueError, match="eval mode"):
        DendriticPlaceEncoder(encoder.train(), torch.zeros(256), torch.ones(256))
    encoder.eval()
    with pytest.raises(ValueError, match="calibration mean"):
        DendriticPlaceEncoder(encoder, torch.zeros(128), torch.ones(128))
    with pytest.raises(ValueError, match="n_branches"):
        DendriticPlaceEncoder(encoder, torch.zeros(256), torch.ones(256), n_branches=0)
    with pytest.raises(ValueError, match="input_sparsity"):
        DendriticPlaceEncoder(encoder, torch.zeros(256), torch.ones(256), input_sparsity=0.0)
    mem = DendriticPlaceEncoder(encoder, torch.zeros(256), torch.ones(256))
    with pytest.raises(ValueError, match="one hidden state"):
        mem.step(torch.ones(2, 256), torch.ones(2, 1024), learn=True)
