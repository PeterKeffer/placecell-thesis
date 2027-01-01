"""Single passes through place fields: unit choice, path segments and the off-field share."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from placecell_research.analysis.base import AnalysisInput
from placecell_research.analysis.field_crossings import (
    FieldCrossingsModule,
    _path_segments,
    _spread_over_arena,
)
from placecell_research.analysis.registry import ANALYSIS_MODULES

_FIELD_CENTERS = np.array([[2.5, 2.5], [7.5, 2.5], [2.5, 7.5], [7.5, 7.5]])


def _input(representation: np.ndarray, positions: np.ndarray, valid: np.ndarray) -> AnalysisInput:
    return AnalysisInput(
        representation=representation.astype(np.float32),
        position_xy=positions.astype(np.float32),
        heading=None,
        kinematics=None,
        actions=None,
        valid_mask=valid,
        source_name="encoder.place_codes",
        label="encoder",
        split_name="test",
    )


def _place_cell_input() -> AnalysisInput:
    rng = np.random.default_rng(0)
    positions = rng.uniform(0.0, 10.0, size=(4, 4000, 2))
    distance = np.linalg.norm(positions[..., None, :] - _FIELD_CENTERS, axis=-1)
    inside_field = (distance < 1.0).astype(float)
    everywhere = np.ones((4, 4000, 1))
    return _input(
        np.concatenate([inside_field, everywhere], axis=-1),
        positions,
        np.ones((4, 4000), dtype=bool),
    )


def test_module_draws_compact_units_and_measures_activity_outside_the_field(
    tmp_path: Path, analysis_settings
) -> None:
    settings = analysis_settings(
        num_bins_x=20,
        num_bins_y=20,
        smoothing_sigma=0.0,
        render_dpi=60,
        field_crossings_num_units=3,
    )

    result = FieldCrossingsModule().run(_place_cell_input(), tmp_path, settings)

    assert result.figures["field_crossings"].exists()
    assert result.metrics["compact_field_unit_count"] == 4.0
    assert len(result.metadata["shown_units"]) == 3
    assert 4 not in result.metadata["shown_units"]
    outside = result.per_unit_metrics["activity_outside_main_field"]
    assert outside[:4].max() < 0.25
    assert outside[4] == pytest.approx(0.0, abs=1e-6)


def test_module_skips_when_no_field_is_compact(tmp_path: Path, analysis_settings) -> None:
    analysis_input = _place_cell_input()
    analysis_input.representation = analysis_input.representation[..., 4:]

    result = FieldCrossingsModule().run(
        analysis_input, tmp_path, analysis_settings(num_bins_x=20, num_bins_y=20)
    )

    assert result.metadata["reason"] == "no_unit_with_a_compact_main_field"
    assert result.figures == {}


def test_path_segments_never_join_episodes_or_invalid_steps() -> None:
    positions = np.arange(16, dtype=float).reshape(2, 4, 2)
    positions[0, 1] = positions[0, 0]
    valid = np.array([[True, True, True, True], [True, True, False, False]])

    segments, leaving_step = _path_segments(_input(positions, positions, valid))

    np.testing.assert_array_equal(leaving_step, [1, 2, 4])
    np.testing.assert_array_equal(segments[-1], [positions[1, 0], positions[1, 1]])


def test_shown_units_cover_the_arena() -> None:
    centers = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 0.0], [10.0, 0.0], [9.9, 0.0]])

    shown = _spread_over_arena(np.arange(5), centers, count=3)

    assert shown.size == 3
    assert 2 in shown
    assert {0, 1} & set(shown.tolist()) and {3, 4} & set(shown.tolist())


def test_registered() -> None:
    assert ANALYSIS_MODULES["field_crossings"] is FieldCrossingsModule
