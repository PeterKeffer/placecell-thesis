"""Episodic protection uses only evidence predating the first change in a walk."""

from pathlib import Path

import pytest
import torch
import yaml

from placecell_research.config.schema import SpatialModelConfig
from placecell_research.spatial_model.builder import ModelBuildContext, build_place_model
from placecell_research.spatial_model.consolidation import (
    ConsolidatingPlaceEncoder,
    EpisodeLockedPlaceEncoder,
)
from placecell_research.spatial_model.synaptic_place import SynapticPlaceEncoder


@pytest.fixture
def parts():
    path = Path(__file__).parents[1] / "configs/spatial_model/gru_expansion_kwinners.yaml"
    config = SpatialModelConfig(**yaml.safe_load(path.read_text()))
    context = ModelBuildContext(
        num_actions=4, observation_dim=64, kinematics_dim=2, total_optimizer_steps=10
    )
    torch.manual_seed(42)
    encoder = build_place_model(config, context).eval().encoder_stack
    return encoder, torch.zeros(256), torch.ones(256), torch.arange(1024) == 23


@pytest.fixture
def room(parts):
    return ConsolidatingPlaceEncoder(*parts)


def test_episode_lock_leaves_unused_cells_available_for_later_walks(parts):
    room = EpisodeLockedPlaceEncoder(*parts[:3], torch.arange(1024) < 2)
    scores = torch.arange(1024).float()
    x = torch.zeros(256)
    x[(room.mask[0] > 0) & (room.mask[1] == 0)] = 1
    for _ in range(2):
        _, changed = room.step(x, scores, learn=True)
        assert changed.tolist() == [0]
    original = room.weights[0].clone()
    assert original.max() == 2
    room.begin_walk()
    _, changed = room.step(torch.ones(256), scores, learn=True)
    assert changed.tolist() == [1]
    assert torch.equal(room.weights[0], original)
    room.begin_walk()
    _, changed = room.step(torch.ones(256), scores, learn=True)
    assert not len(changed)


def test_one_confirm_per_later_walk_and_only_matching_connections(room):
    raw = torch.arange(1024).float()
    x = torch.ones(256)
    x[room.columns[0, 0]] = -1
    room.step(x, raw, learn=True)
    room.begin_walk()
    x[room.columns[0, 1]] = 0.1
    original = room.recall(x, raw)
    code, _ = room.step(x, raw, learn=True)
    assert torch.equal(original, code)
    assert room.last_confirmed.tolist() == [23]
    assert room.stability[0, :3].tolist() == [1, 0, 1]
    assert room.weights[0, :3].tolist() == [-2, 1, 2]
    x[room.columns[0, 1]] = 1
    for _ in range(10):
        room.step(x, raw, learn=True)
        assert not len(room.last_confirmed)
    assert room.stability[0, :3].tolist() == [1, 0, 1]
    assert room.weights[0, :3].tolist() == [-2, 3, 2]
    room.begin_walk()
    _, changed = room.step(x, raw, learn=True)
    assert room.stability[0, :3].tolist() == [2, 1, 2]
    assert room.weights[0, :3].tolist() == [-2, 3, 2]
    assert not len(changed)
    x[room.columns[0, :2]] *= -1
    room.step(x, raw, learn=True)
    assert room.weights[0, :3].tolist() == [-2, 2, 2]


def test_silent_learner_cannot_confirm_itself_after_writing(room):
    raw = torch.arange(1024).float()
    x = torch.ones(256)
    for _ in range(8):
        room.step(x, raw, learn=True)
    assert not room.stability.any()
    room.begin_walk()
    raw[23] = -1e6
    x[room.columns[0, 0]] = -1
    code, changed = room.step(x, raw, learn=True)
    assert code[23] == 0 and changed.tolist() == [23]
    raw[23] = 1e6
    code, _ = room.step(x, raw, learn=True)
    assert code[23] > 0 and not room.stability.any()


def test_agreement_required_and_zero_erases_confirmation(room):
    raw = torch.arange(1024).float()
    raw[23] = 1e6
    x = torch.ones(256)
    room.step(x, raw, learn=True)
    room.begin_walk()
    room.step(-x, raw, learn=True)
    assert not room.stability.any()
    room.step(x, raw, learn=True)
    room.begin_walk()
    x[room.columns[0, 0]] = -1
    room.step(x, raw, learn=True)
    assert room.weights[0, 0] == 1 and room.stability[0, 0] == 1
    room.begin_walk()
    room.step(x, raw, learn=True)
    assert room.weights[0, 0] == 0 and room.stability[0, 0] == 0
    assert (room.stability[0, 1:] == 2).all()
    _, changed = room.step(x, raw, learn=True)
    assert room.weights[0, 0] == 0 and not len(changed)
    room.begin_walk()
    room.step(x, raw, learn=True)
    assert room.weights[0, 0] == -1


def test_first_walk_matches_base_and_probes_cannot_write(parts):
    encoder, mean, std, _ = parts
    inputs = (encoder, mean, std * 0.05, torch.arange(1024) % 2 == 1)
    room = ConsolidatingPlaceEncoder(*inputs)
    base = SynapticPlaceEncoder(*inputs)
    for frame in torch.randn(32, 64):
        expected = base.observe(frame, learn=True)
        actual = room.observe(frame, learn=True)
        assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))
    assert room.weights.any() and torch.equal(room.weights, base.weights)
    assert not room.stability.any()
    snapshot = room.weights.clone()
    room.begin_walk()
    assert room.state is None
    pending = room.pending.clone()
    for frame in torch.randn(16, 64):
        _, changed = room.observe(frame, learn=False)
        assert not len(changed)
    assert torch.equal(room.weights, snapshot)
    assert torch.equal(room.pending, pending)
    assert not room.stability.any() and not room.exhausted.any()
    fresh = ConsolidatingPlaceEncoder(*inputs)
    assert not fresh.weights.any() and not fresh.stability.any()
