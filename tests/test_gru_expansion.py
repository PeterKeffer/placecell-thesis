"""Integration checks for the sparse recurrent expansion."""

from pathlib import Path

import pytest
import torch
import yaml

from placecell_research.config.schema import SparsifierConfig, SpatialModelConfig
from placecell_research.spatial_model.builder import ModelBuildContext, build_place_model
from placecell_research.spatial_model.components.heads import SparseLinear
from placecell_research.spatial_model.components.sparsifiers import KWinnersSparsifier
from placecell_research.spatial_model.online_place import InactiveUnits, OnlinePlaceEncoder


@pytest.fixture
def model():
    path = Path(__file__).resolve().parents[1] / "configs/spatial_model/gru_expansion_kwinners.yaml"
    config = SpatialModelConfig(**yaml.safe_load(path.read_text()))
    context = ModelBuildContext(
        num_actions=4, observation_dim=64, kinematics_dim=2, total_optimizer_steps=10
    )
    torch.manual_seed(42)
    return build_place_model(config, context)


def test_expansion_and_teacher_use_the_same_sparse_code(model):
    stack = model.encoder_stack
    projection = stack.encoder_head.linear
    assert isinstance(projection, SparseLinear)
    assert projection.weight.shape == (1024, 256)
    assert (projection.weight_mask.sum(1) == 51).all()
    assert [g.hidden_size for g in stack.encoder_temporal.gru_layers] == [256, 256]
    assert [g.hidden_size for g in model.predictor_temporal.gru_layers] == [192]

    batch = {
        "latent": torch.randn(2, 7, 64),
        "actions": torch.randint(0, 4, (2, 7)),
        "kinematics": torch.randn(2, 7, 2),
        "valid_steps": torch.ones(2, 7, dtype=torch.bool),
    }
    modules = model.forward_sequence(batch).modules
    codes = modules["encoder"].place_codes
    target = modules["teacher"].place_codes
    assert (codes.count_nonzero(-1) == 15).all()
    torch.testing.assert_close(codes.norm(dim=-1), torch.ones(2, 7))
    torch.testing.assert_close(target, codes)
    assert not target.requires_grad

    prediction = modules["predictor"].place_codes
    (prediction[:, :-1] - target[:, 1:]).square().mean().backward()
    assert projection.weight.grad.abs().sum() > 0
    assert (projection.weight.grad[projection.weight_mask == 0] == 0).all()
    assert stack.encoder_temporal.gru_layers[0].weight_ih_l0.grad.abs().sum() > 0
    assert model.predictor_head.linear.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.teacher_controller.parameters())


def test_output_normalization_is_opt_in_and_after_binarization():
    x = torch.tensor([[2.0, -1.0, 4.0, 0.0]])
    original = KWinnersSparsifier(0.5, 4)
    torch.testing.assert_close(original(x), torch.tensor([[2.0, 0.0, 4.0, 0.0]]))
    binary = KWinnersSparsifier(0.5, 4, binarize=True, normalize_output=True)
    torch.testing.assert_close(binary(x), torch.tensor([[1.0, 0.0, 1.0, 0.0]]) / 2**0.5)
    normalized = KWinnersSparsifier(0.5, 4, normalize_output=True)
    torch.testing.assert_close(normalized(x * 0), x * 0)
    with pytest.raises(ValueError, match="kwinners_normalize_output"):
        SparsifierConfig(type="none", kwinners_normalize_output=True)


@torch.inference_mode()
def test_one_room_keeps_its_patterns_across_walks_without_changing_the_encoder(model):
    stack = model.eval().encoder_stack
    frames = torch.randn(17, 64)
    original = stack(frames[None])
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    reference = torch.randn(80, 256)
    mean, std = reference.mean(0), reference.std(0)
    room = OnlinePlaceEncoder(stack, mean, std)
    for t, frame in enumerate(frames):
        code, unit = room.observe(frame, learn=t == len(frames) - 1)
        torch.testing.assert_close(code, original.place_codes[0, t], atol=1e-6, rtol=1e-5)
    assert unit == int(code.argmax())
    assert (room.strength > 0).sum() == 1
    assert (room.keys[room.mask == 0] == 0).all()
    assert room.keys[unit].norm() == pytest.approx(1.0)

    room.begin_walk()
    keys = room.keys.clone()
    for frame in frames:
        recalled, written = room.observe(frame, learn=False)
        assert written is None
    assert recalled[unit] > code[unit]
    assert recalled.norm() == pytest.approx(1.0)
    assert recalled.count_nonzero() == 15
    torch.testing.assert_close(keys, room.keys)
    batch = room.recall(original.hidden_state, original.pre_sparsifier)
    torch.testing.assert_close(recalled, batch[0, -1], atol=1e-6, rtol=1e-5)
    fresh = OnlinePlaceEncoder(stack, mean, std)
    torch.testing.assert_close(
        fresh.recall(original.hidden_state, original.pre_sparsifier), original.place_codes
    )
    for key, value in model.state_dict().items():
        assert torch.equal(weights[key], value)


def test_online_memory_never_overwrites_or_writes_outside_the_winners(model):
    stack = model.eval().encoder_stack
    memory = OnlinePlaceEncoder(stack, torch.zeros(256), torch.ones(256))
    hidden = torch.randn(256)
    scores = stack.encoder_head.project(hidden)
    first_code, first = memory.step(hidden, scores, learn=True)
    first_key = memory.keys[first].clone()
    for _ in range(14):
        _, unit = memory.step(hidden, scores, learn=True)
        assert first_code[unit] > 0
    _, skipped = memory.step(hidden, scores, learn=True)
    assert skipped is None
    assert memory.strength.count_nonzero() == 15
    assert torch.equal(first_key, memory.keys[first])


@torch.inference_mode()
def test_inactive_recruitment_uses_only_familiar_statistics_and_stops_on_recall(model):
    stack = model.eval().encoder_stack
    familiar = stack(torch.randn(4, 25, 64))
    states = familiar.hidden_state.flatten(0, 1)
    scores = familiar.pre_sparsifier.flatten(0, 1)
    codes = familiar.place_codes.flatten(0, 1)
    pool = InactiveUnits.from_reference(scores, codes)
    memory = OnlinePlaceEncoder(stack, states.mean(0), states.std(0), gain=48, inactive=pool)
    visit = stack(torch.randn(1, 17, 64))
    key, drive = visit.hidden_state[0, -1], visit.pre_sparsifier[0, -1]
    original, unit = memory.step(key, drive, learn=True)
    assert unit is not None
    assert not codes[:, unit].any()
    assert original[unit] == 0
    recalled, second = memory.step(key, drive, learn=True)
    assert recalled[unit] > 0
    assert second is None
    assert memory.strength.count_nonzero() == 1
    assert recalled.count_nonzero() == 15
    torch.testing.assert_close(recalled.norm(), torch.tensor(1.0))


@torch.inference_mode()
def test_centered_recruitment_resolves_displacements_smaller_than_bias_roundoff(model):
    stack = model.eval().encoder_stack
    linear = stack.encoder_head.linear
    linear.bias[:2] = -1
    linear.weight[:2].zero_()
    feature = int(linear.weight_mask[1].argmax())
    linear.weight[1, feature] = 1e-8
    center = torch.full((256,), 0.25)
    sample = torch.ones_like(center)
    scores = linear(sample)
    assert torch.equal(scores[:2], linear(center)[:2])
    pool = InactiveUnits(
        torch.arange(1024) < 2,
        linear(center),
        torch.full_like(scores, 1e-6),
        center_before_projection=True,
    )
    memory = OnlinePlaceEncoder(stack, center, torch.ones_like(center), inactive=pool)
    _, selected = memory.step(sample, scores, learn=True)
    assert selected == 1


def test_online_memory_rejects_training_and_mixed_agents(model):
    with pytest.raises(ValueError, match="eval mode"):
        OnlinePlaceEncoder(model.encoder_stack, torch.zeros(256), torch.ones(256))
    memory = OnlinePlaceEncoder(model.eval().encoder_stack, torch.zeros(256), torch.ones(256))
    with pytest.raises(ValueError, match="one hidden state"):
        memory.step(torch.zeros(2, 256), torch.zeros(2, 1024), learn=True)
