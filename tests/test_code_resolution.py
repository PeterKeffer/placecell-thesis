"""The local code metric recovers a known geometry and does not mistake noise for resolution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from placecell_research.analysis.base import AnalysisInput
from placecell_research.analysis.code_resolution import (
    CodeResolutionModule,
    _bins_touching_walls,
    _cross_validated_metric,
)
from placecell_research.analysis.registry import ANALYSIS_MODULES
from placecell_research.analysis.world_overlay import WorldOverlay

_BINS = 12
_BOUNDS = ((0.0, 12.0), (0.0, 12.0))


def _input(representation: np.ndarray, positions: np.ndarray) -> AnalysisInput:
    return AnalysisInput(
        representation=representation.astype(np.float32),
        position_xy=positions.astype(np.float32),
        heading=None,
        kinematics=None,
        actions=None,
        valid_mask=np.ones(positions.shape[:2], dtype=bool),
        source_name="encoder.place_codes",
        label="encoder",
        split_name="test",
    )


def _positions(episodes: int = 8) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.uniform(0.0, 12.0, size=(episodes, 6000, 2))


def test_linear_code_gives_its_exact_metric() -> None:
    centers = np.arange(_BINS) + 0.5
    x, y = np.meshgrid(centers, centers)
    weights = np.array([[2.0, 0.0], [0.0, 0.5], [1.0, 1.0]])
    maps = np.einsum("ui,iyx->uyx", weights, np.stack([x, y]))

    metric = _cross_validated_metric(maps, maps, _BOUNDS)

    typical_length = np.linalg.norm(maps, axis=0).mean()
    expected = weights.T @ weights / typical_length**2
    np.testing.assert_allclose(
        metric[1:-1, 1:-1], np.broadcast_to(expected, (_BINS - 2, _BINS - 2, 2, 2))
    )
    assert np.isnan(metric[0]).all() and np.isnan(metric[:, -1]).all()


def test_noise_does_not_look_like_resolution() -> None:
    rng = np.random.default_rng(1)
    first, second = rng.normal(size=(2, 64, 30, 30))

    cross_validated = np.trace(_cross_validated_metric(first, second, _BOUNDS), axis1=2, axis2=3)
    naive = np.trace(_cross_validated_metric(first, first, _BOUNDS), axis1=2, axis2=3)

    assert abs(np.nanmean(cross_validated)) < 0.05 * np.nanmean(naive)


def test_module_reports_stretch_along_the_direction_coded_less(
    tmp_path: Path, analysis_settings
) -> None:
    positions = _positions()
    code = np.stack([3.0 * positions[..., 0], positions[..., 1]], axis=-1)
    settings = analysis_settings(num_bins_x=_BINS, num_bins_y=_BINS, render_dpi=60)

    result = CodeResolutionModule().run(_input(code, positions), tmp_path, settings)

    assert result.metrics["median_code_stretch"] == pytest.approx(3.0, rel=0.1)
    assert result.metrics["resolved_bin_fraction"] == 1.0
    assert result.figures["code_resolution"].exists()
    table = np.genfromtxt(result.tables["code_resolution"], delimiter=",", names=True)
    np.testing.assert_allclose(np.abs(np.sin(table["least_change_direction_rad"])), 1.0, atol=0.02)


def test_module_skips_a_single_episode(tmp_path: Path, analysis_settings) -> None:
    positions = _positions(episodes=1)

    result = CodeResolutionModule().run(
        _input(positions, positions), tmp_path, analysis_settings(num_bins_x=8, num_bins_y=8)
    )

    assert result.metadata["reason"] == "fewer_than_two_episodes"
    assert result.figures == {}


def test_wall_bins_follow_the_whole_segment() -> None:
    overlay = WorldOverlay(env_id="test", segments=(((3.5, 0.0), (3.5, 6.0)),))

    touched = _bins_touching_walls(overlay, _BOUNDS, (_BINS, _BINS))

    assert touched[:6, 3].all()
    assert touched.sum() == 7


def test_registered() -> None:
    assert ANALYSIS_MODULES["code_resolution"] is CodeResolutionModule
