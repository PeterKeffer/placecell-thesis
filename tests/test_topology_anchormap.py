from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from placecell_research.analysis import topology_umap
from placecell_research.analysis.base import AnalysisInput
from placecell_research.analysis.registry import ANALYSIS_MODULES, run_analysis_modules
from placecell_research.config import load_experiment_config, validate_experiment_config

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs" / "experiment"


def _spatial_input(
    *,
    num_episodes: int = 4,
    episode_length: int = 32,
    code_dim: int = 12,
    seed: int = 0,
) -> AnalysisInput:
    """Synthetic 2D spatial codes where each unit responds to a smooth position feature."""
    rng = np.random.default_rng(seed)
    positions = rng.uniform(-1.0, 1.0, size=(num_episodes, episode_length, 2)).astype(np.float32)
    centers = rng.uniform(-1.0, 1.0, size=(code_dim, 2)).astype(np.float32)
    distances_sq = np.sum((positions[:, :, None, :] - centers[None, None, :, :]) ** 2, axis=-1)
    representation = np.exp(-2.0 * distances_sq).astype(np.float32)
    representation += rng.normal(scale=0.01, size=representation.shape).astype(np.float32)
    heading = rng.uniform(-np.pi, np.pi, size=(num_episodes, episode_length)).astype(np.float32)
    valid_mask = np.ones((num_episodes, episode_length), dtype=bool)
    return AnalysisInput(
        representation=representation,
        position_xy=positions,
        heading=heading,
        kinematics=None,
        actions=None,
        valid_mask=valid_mask,
        source_name="encoder.place_codes",
        label="synthetic",
        split_name="test",
    )


def test_anchormap_modules_are_registered() -> None:
    assert "topology_anchormap_steps" in ANALYSIS_MODULES
    assert "topology_anchormap_pooled" in ANALYSIS_MODULES
    assert ANALYSIS_MODULES["topology_anchormap_steps"]().name == "topology_anchormap_steps"
    assert ANALYSIS_MODULES["topology_anchormap_pooled"]().name == "topology_anchormap_pooled"


@pytest.mark.parametrize("experiment_name", ["wallgap", "museum"])
def test_standard_experiment_configs_include_and_validate_anchormap(experiment_name: str) -> None:
    config = load_experiment_config(
        CONFIG_ROOT / f"{experiment_name}.yaml",
        overrides=[
            "analysis.anchormap_preset=global",
            "analysis.anchormap_device=cpu",
            "analysis.anchormap_global_target=geodesic",
            "analysis.anchormap_perplexity=15",
            "analysis.anchormap_n_neighbors=30",
            "analysis.anchormap_n_jobs=2",
        ],
    )
    validate_experiment_config(config)
    modules = config.analysis.targets["encoder_place_cells"].modules
    assert "topology_anchormap_steps" in modules
    assert "topology_anchormap_pooled" in modules
    assert config.analysis.anchormap_preset == "global"
    assert config.analysis.anchormap_device == "cpu"
    assert config.analysis.anchormap_global_target == "geodesic"
    assert config.analysis.anchormap_perplexity == 15.0
    assert config.analysis.anchormap_n_neighbors == 30
    assert config.analysis.anchormap_n_jobs == 2


@pytest.mark.parametrize("failure_stage", [None, "load", "construct", "fit"])
def test_anchormap_preserves_pytorch_thread_budget(monkeypatch, failure_stage: str | None) -> None:
    state = {"threads": 4}
    monkeypatch.setattr(torch, "get_num_threads", lambda: state["threads"])
    monkeypatch.setattr(torch, "set_num_threads", lambda value: state.update(threads=value))

    def change_threads(stage: str) -> None:
        state["threads"] = 16
        if stage == failure_stage:
            raise RuntimeError("AnchorMap failed")

    class Estimator:
        def __init__(self, **kwargs):
            change_threads("construct")

        def fit_transform(self, features):
            change_threads("fit")
            return features[:, :2]

    def load_estimator():
        change_threads("load")
        return Estimator

    monkeypatch.setattr(topology_umap, "_load_anchormap_estimator", load_estimator)
    features = np.arange(16 * 3, dtype=np.float32).reshape(16, 3)
    if failure_stage is None:
        result = topology_umap._fit_anchormap_embedding(features, metric="euclidean", config={})
        np.testing.assert_array_equal(result, features[:, :2])
    else:
        with pytest.raises(RuntimeError, match="AnchorMap failed"):
            topology_umap._fit_anchormap_embedding(features, metric="euclidean", config={})
    assert state["threads"] == 4


def test_resolve_anchormap_n_jobs_defaults_by_platform(monkeypatch) -> None:
    monkeypatch.setattr(topology_umap.sys, "platform", "darwin")
    assert topology_umap._resolve_anchormap_n_jobs({}) == 1
    assert topology_umap._resolve_anchormap_n_jobs({"anchormap_n_jobs": 4}) == 4

    monkeypatch.setattr(topology_umap.sys, "platform", "linux")
    assert topology_umap._resolve_anchormap_n_jobs({}) is None
    assert topology_umap._resolve_anchormap_n_jobs({"anchormap_n_jobs": 2}) == 2


def test_anchormap_cosine_metric_normalizes_inputs_and_handles_zero_rows(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class SpyEstimator:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def fit_transform(self, features):
            captured["features"] = np.array(features, copy=True)
            return features[:, :2]

    monkeypatch.setattr(topology_umap, "_load_anchormap_estimator", lambda: SpyEstimator)
    rng = np.random.default_rng(7)
    features = rng.normal(size=(20, 5)).astype(np.float32) * 5.0
    features[0] = 0.0

    topology_umap._fit_anchormap_embedding(
        features,
        metric="cosine",
        config={
            "anchormap_preset": "global",
            "anchormap_device": "cpu",
            "manifold_random_seed": 11,
        },
    )

    passed = captured["features"]
    assert isinstance(passed, np.ndarray)
    assert np.isfinite(passed).all()
    np.testing.assert_array_equal(passed[0], np.zeros(5, dtype=np.float32))
    np.testing.assert_allclose(np.linalg.norm(passed[1:], axis=1), 1.0, atol=1e-5)
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["preset"] == "global"
    assert kwargs["device"] == "cpu"
    assert kwargs["random_state"] == 11


def test_anchormap_skips_cleanly_when_fewer_than_16_samples(tmp_path, analysis_settings) -> None:
    tiny_input = _spatial_input(num_episodes=1, episode_length=10, code_dim=6, seed=3)
    config = analysis_settings(
        manifold_pool_num_bins_x=3,
        manifold_pool_num_bins_y=3,
        manifold_pool_min_count=1,
    )
    results = run_analysis_modules(
        tiny_input,
        tmp_path,
        config,
        ["topology_anchormap_steps", "topology_anchormap_pooled"],
    )

    step_result = results["topology_anchormap_steps"]
    assert step_result.metrics["step_anchormap_skipped"] == 1.0
    assert math.isnan(step_result.metrics["step_anchormap_trustworthiness"])
    assert step_result.figures == {}
    assert "at least 16 samples" in step_result.metadata["topology_anchormap_steps_skipped_reason"]

    pooled_result = results["topology_anchormap_pooled"]
    assert pooled_result.metrics["pooled_anchormap_skipped"] == 1.0
    assert math.isnan(pooled_result.metrics["pooled_anchormap_trustworthiness"])
    assert pooled_result.figures == {}
    assert "at least 16 samples" in pooled_result.metadata["topology_manifold_skipped_reason"]


def test_anchormap_cosine_skips_collinear_ray_representations(tmp_path, analysis_settings) -> None:
    analysis_input = _spatial_input(num_episodes=2, episode_length=16, code_dim=4, seed=5)
    scales = np.linspace(1.0, 2.0, num=32, dtype=np.float32).reshape(2, 16, 1)
    direction = np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float32).reshape(1, 1, 4)
    analysis_input.representation = scales * direction

    results = run_analysis_modules(
        analysis_input,
        tmp_path,
        analysis_settings(manifold_metric="cosine"),
        ["topology_anchormap_steps"],
    )
    step_result = results["topology_anchormap_steps"]
    assert step_result.metrics["step_anchormap_skipped"] == 1.0
    assert (
        "representation degenerate"
        in (step_result.metadata["topology_anchormap_steps_skipped_reason"])
    )


def test_anchormap_steps_and_pooled_run_end_to_end(tmp_path, analysis_settings) -> None:
    analysis_input = _spatial_input(num_episodes=8, episode_length=32, code_dim=12, seed=1)
    config = analysis_settings(
        manifold_metric="cosine",
        manifold_max_points=32,
        manifold_pool_num_bins_x=5,
        manifold_pool_num_bins_y=5,
        manifold_pool_min_count=2,
        manifold_trustworthiness_neighbors=5,
        manifold_random_seed=7,
        anchormap_device="cpu",
        anchormap_global_target="euclidean",
    )

    results = run_analysis_modules(
        analysis_input,
        tmp_path,
        config,
        ["topology_anchormap_steps", "topology_anchormap_pooled"],
    )

    step_result = results["topology_anchormap_steps"]
    assert "step_anchormap_skipped" not in step_result.metrics
    assert step_result.metrics["step_anchormap_points"] == 32.0
    assert step_result.metrics["step_anchormap_feature_dim"] == 12.0
    assert 0.0 <= step_result.metrics["step_anchormap_trustworthiness"] <= 1.0
    assert set(step_result.figures) == {
        "step_anchormap_embedding",
        "step_anchormap_world_by_representation",
    }
    for figure_path in step_result.figures.values():
        assert figure_path.exists() and figure_path.stat().st_size > 0

    pooled_result = results["topology_anchormap_pooled"]
    assert "pooled_anchormap_skipped" not in pooled_result.metrics
    assert pooled_result.metrics["pooled_anchormap_points"] >= 16.0
    assert pooled_result.metrics["pooled_anchormap_feature_dim"] == 12.0
    assert 0.0 <= pooled_result.metrics["pooled_anchormap_trustworthiness"] <= 1.0
    assert set(pooled_result.figures) == {
        "pooled_anchormap_embedding",
        "pooled_anchormap_world_by_representation",
    }
    for figure_path in pooled_result.figures.values():
        assert figure_path.exists() and figure_path.stat().st_size > 0
