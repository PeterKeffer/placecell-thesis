"""Head-direction tuning analysis: heading selectivity plus spatial independence."""

from __future__ import annotations

import numpy as np
import pytest

from placecell_research.analysis import head_direction_tuning
from placecell_research.analysis.base import AnalysisInput
from placecell_research.analysis.head_direction_tuning import HeadDirectionTuningModule
from placecell_research.analysis.registry import ANALYSIS_MODULES
from placecell_research.analysis.shift_nulls import draw_circular_shift_offsets


def test_head_direction_tuning_is_registered_for_config_use() -> None:
    assert "head_direction_tuning" in ANALYSIS_MODULES
    assert ANALYSIS_MODULES["head_direction_tuning"]().name == "head_direction_tuning"


def _build_input() -> AnalysisInput:
    """Three units over a complete position x heading grid."""
    heading_centers = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False, dtype=np.float32)
    positions: list[tuple[float, float]] = []
    headings: list[float] = []
    head_direction: list[float] = []
    conjunctive: list[float] = []
    place: list[float] = []
    preferred_heading = np.pi / 2.0
    repeats = 4

    for x in range(4):
        for y in range(4):
            is_field_position = x == 1 and y == 2
            for heading in heading_centers:
                tuning = float(np.exp(3.0 * np.cos(float(heading) - preferred_heading)))
                for _ in range(repeats):
                    positions.append((float(x), float(y)))
                    headings.append(float(heading))
                    head_direction.append(tuning)
                    conjunctive.append(tuning if is_field_position else 0.0)
                    place.append(1.0 if is_field_position else 0.0)

    steps = len(positions)
    representation = np.stack([head_direction, conjunctive, place], axis=1).reshape(1, steps, 3)
    position_xy = np.asarray(positions, dtype=np.float32).reshape(1, steps, 2)
    heading = np.asarray(headings, dtype=np.float32).reshape(1, steps)
    return AnalysisInput(
        representation=representation.astype(np.float32),
        position_xy=position_xy,
        heading=heading,
        kinematics=None,
        actions=None,
        valid_mask=np.ones((1, steps), dtype=bool),
        source_name="encoder.place_codes",
        label="encoder",
        split_name="test",
    )


def _config() -> dict[str, float | int]:
    return {
        "head_direction_num_bins": 16,
        "head_direction_num_bins_x": 4,
        "head_direction_num_bins_y": 4,
        "head_direction_min_occupancy_per_bin": 2,
        "head_direction_min_heading_bins": 8,
        "head_direction_min_active_spatial_bins": 4,
        "head_direction_vector_length_threshold": 0.45,
        "head_direction_spatial_coverage_threshold": 0.45,
        "head_direction_position_invariance_threshold": 0.75,
        "head_direction_hd_cell_score_threshold": 0.1,
    }


def test_head_direction_tuning_separates_hd_conjunctive_and_place_units(
    tmp_path, analysis_settings
) -> None:
    result = HeadDirectionTuningModule().run(
        _build_input(), tmp_path, analysis_settings(**_config())
    )

    vector_lengths = result.per_unit_metrics["heading_vector_length"]
    spatial_coverage = result.per_unit_metrics["spatial_coverage_fraction"]
    hd_candidates = result.per_unit_metrics["is_hd_candidate"]
    conjunctive_candidates = result.per_unit_metrics["is_conjunctive_candidate"]
    hd_cell_scores = result.per_unit_metrics["hd_cell_score"]

    assert vector_lengths[0] > 0.75
    assert spatial_coverage[0] > 0.95
    assert hd_cell_scores[0] > 0.75
    assert hd_cell_scores[1] < 0.1
    assert hd_cell_scores[2] < 0.1
    assert hd_candidates.tolist() == [1.0, 0.0, 0.0]
    assert conjunctive_candidates.tolist() == [0.0, 1.0, 0.0]


def test_head_direction_tuning_reports_aggregate_metrics(tmp_path, analysis_settings) -> None:
    result = HeadDirectionTuningModule().run(
        _build_input(), tmp_path, analysis_settings(**_config())
    )

    assert np.isclose(result.metrics["fraction_hd_candidate"], 1.0 / 3.0)
    assert np.isclose(result.metrics["fraction_conjunctive_candidate"], 1.0 / 3.0)
    assert result.metadata["head_direction_assessable_unit_count"] == 3


def test_head_direction_tuning_writes_per_unit_csv(tmp_path, analysis_settings) -> None:
    result = HeadDirectionTuningModule().run(
        _build_input(), tmp_path, analysis_settings(**_config())
    )

    table_path = result.tables["per_unit_metrics"]
    lines = table_path.read_text().splitlines()
    assert lines[0].startswith(
        "unit_index,heading_vector_length,heading_vector_length_excess,"
        "heading_vector_length_null_p,heading_vector_length_significant,preferred_heading_rad"
    )
    assert len(lines) == 4


def test_head_direction_tuning_renders_preferred_direction_rose(
    tmp_path, analysis_settings
) -> None:
    result = HeadDirectionTuningModule().run(
        _build_input(), tmp_path, analysis_settings(**_config())
    )

    assert "preferred_direction_rose" in result.figures
    assert result.figures["preferred_direction_rose"].exists()


def test_head_direction_tuning_marks_unassessable_units_when_heading_missing(
    tmp_path, analysis_settings
) -> None:
    analysis_input = _build_input()
    analysis_input.heading = None

    result = HeadDirectionTuningModule().run(
        analysis_input, tmp_path, analysis_settings(**_config())
    )

    assert np.all(np.isnan(result.per_unit_metrics["heading_vector_length"]))
    assert result.metadata["head_direction_assessable_unit_count"] == 0
    assert "preferred_direction_rose" not in result.figures


CORNERS = np.asarray([(0.0, 0.0), (0.0, 3.0), (3.0, 0.0), (3.0, 3.0)], dtype=np.float32)


def _null_config() -> dict[str, float | int]:
    return {
        **_config(),
        "head_direction_num_bins_x": 2,
        "head_direction_num_bins_y": 2,
        "head_direction_null_shuffles": 100,
    }


def _random_walk_input(
    activations, *, heading_step: float, seed: int, num_episodes: int = 4, num_steps: int = 500
) -> AnalysisInput:
    """Interleaved visits to four corners under an aperiodic heading random walk."""
    rng = np.random.default_rng(seed)
    headings = np.zeros((num_episodes, num_steps), dtype=np.float32)
    positions = np.zeros((num_episodes, num_steps, 2), dtype=np.float32)
    for episode in range(num_episodes):
        heading = rng.uniform(0.0, 2.0 * np.pi)
        for step in range(num_steps):
            heading += rng.normal(0.0, heading_step)
            headings[episode, step] = heading
            positions[episode, step] = CORNERS[step % 4]
    at_corner = np.tile(np.arange(num_steps) % 4 == 0, (num_episodes, 1))
    return AnalysisInput(
        representation=np.stack(activations(headings, at_corner), axis=2).astype(np.float32),
        position_xy=positions,
        heading=headings,
        kinematics=None,
        actions=None,
        valid_mask=np.ones((num_episodes, num_steps), dtype=bool),
        source_name="encoder.place_codes",
        label="encoder",
        split_name="test",
    )


def test_hd_null_flags_heading_tuned_not_place_units(tmp_path, analysis_settings) -> None:
    """Heading tuning that repeats across interleaved visits survives the circular-shift null."""
    analysis_input = _random_walk_input(
        lambda headings, at_corner: [
            np.exp(3.0 * np.cos(headings - np.pi / 2.0)),
            np.where(at_corner, np.exp(3.0 * np.cos(headings - np.pi / 2.0)), 0.0),
            at_corner.astype(np.float32),
        ],
        heading_step=0.9,
        seed=11,
    )

    result = HeadDirectionTuningModule().run(
        analysis_input, tmp_path, analysis_settings(**_null_config())
    )

    significant = result.per_unit_metrics["heading_vector_length_significant"]
    excess = result.per_unit_metrics["heading_vector_length_excess"]
    assert significant.tolist() == [1.0, 1.0, 0.0]
    assert excess[0] > 0.5
    assert result.per_unit_metrics["is_hd_candidate_significant"].tolist() == [1.0, 0.0, 0.0]
    assert "fraction_heading_selective_significant" in result.metrics
    assert "fraction_hd_candidate_significant" in result.metrics


def test_hd_null_does_not_flag_a_temporal_bout(tmp_path, analysis_settings) -> None:
    """A bout of activity is not heading selectivity, however slowly the heading drifts."""
    analysis_input = _random_walk_input(
        lambda headings, at_corner: [
            np.where(
                np.tile(
                    (np.arange(headings.shape[1]) >= 120) & (np.arange(headings.shape[1]) < 220),
                    (headings.shape[0], 1),
                ),
                1.0,
                0.0,
            ),
            np.ones_like(headings),
        ],
        heading_step=0.08,
        seed=5,
    )

    result = HeadDirectionTuningModule().run(
        analysis_input, tmp_path, analysis_settings(**_null_config())
    )

    null_p = result.per_unit_metrics["heading_vector_length_null_p"]
    assert result.per_unit_metrics["assessable"][0] == 1.0
    assert null_p[0] > 0.5
    assert result.per_unit_metrics["heading_vector_length_significant"].tolist() == [0.0, 0.0]


def test_hd_null_draws_every_configured_shuffle(tmp_path, analysis_settings) -> None:
    """The null count is calibrated: p must be (1 + exceedances) / (1 + shuffles), nothing else."""
    num_shuffles = 40
    config = {**_config(), "head_direction_null_shuffles": num_shuffles}

    result = HeadDirectionTuningModule().run(_build_input(), tmp_path, analysis_settings(**config))

    p_values = result.per_unit_metrics["heading_vector_length_null_p"]
    finite_p_values = p_values[np.isfinite(p_values)]
    assert finite_p_values.size == 3
    exceedance_counts = finite_p_values.astype(np.float64) * (num_shuffles + 1) - 1.0
    assert np.allclose(exceedance_counts, np.round(exceedance_counts), atol=1e-4)
    assert np.all(exceedance_counts <= num_shuffles + 1e-4)


@pytest.mark.parametrize("workers", [1, 4])
def test_hd_null_matches_rolled_headings(monkeypatch, workers) -> None:
    """The FFT null must equal scoring each episode against its explicitly rolled headings."""
    monkeypatch.setenv("PLACECELL_ANALYSIS_WORKERS", str(workers))
    rng = np.random.default_rng(3)
    episode_lengths = np.asarray([1, 64, 97, 2, 150], dtype=np.int64)
    num_samples, num_units, num_heading_bins = int(episode_lengths.sum()), 7, 12
    rates = rng.random((num_samples, num_units)) * (rng.random((num_samples, num_units)) < 0.3)
    rates[:, 2] = 0.0
    rates[:, 3] = 0.7
    heading_bins = rng.integers(0, num_heading_bins - 1, num_samples)
    occupancy = np.bincount(heading_bins, minlength=num_heading_bins).astype(np.float64)
    sampled = occupancy > 0
    heading_vectors = np.exp(2j * np.pi * (np.arange(num_heading_bins) + 0.5) / num_heading_bins)
    episode_stops = np.cumsum(episode_lengths)

    shift_rng = np.random.default_rng(head_direction_tuning._NULL_RNG_SEED)
    expected = np.full((25, num_units), np.nan)
    for shuffle_index in range(25):
        offsets = draw_circular_shift_offsets(
            episode_lengths, shift_rng, head_direction_tuning._NULL_MIN_SHIFT_FRACTION
        )
        rolled_bins = np.concatenate(
            [
                np.roll(heading_bins[stop - length : stop], -offset)
                for stop, length, offset in zip(
                    episode_stops, episode_lengths, offsets, strict=True
                )
            ]
        )
        for unit_index in range(num_units):
            sums = np.bincount(
                rolled_bins, weights=rates[:, unit_index], minlength=num_heading_bins
            )
            means = sums[sampled] / occupancy[sampled]
            if means.sum() > 0:
                expected[shuffle_index, unit_index] = (
                    abs(np.sum(means * heading_vectors[sampled])) / means.sum()
                )

    actual = head_direction_tuning._heading_vector_length_null_matrix(
        rates,
        heading_bins=heading_bins,
        heading_occupancy=occupancy,
        sampled_heading_mask=sampled,
        heading_vectors=heading_vectors,
        episode_lengths=episode_lengths,
        num_null_shuffles=25,
    )

    assert np.isnan(actual[:, 2]).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-6)


def test_hd_vector_length_requires_circular_coverage(tmp_path, analysis_settings) -> None:
    heading_centers = np.linspace(0.0, np.pi / 2.0, 16, endpoint=False, dtype=np.float32)
    positions: list[tuple[float, float]] = []
    headings: list[float] = []
    for x in range(4):
        for y in range(4):
            for heading in heading_centers:
                for _ in range(4):
                    positions.append((float(x), float(y)))
                    headings.append(float(heading))
    steps = len(positions)
    analysis_input = AnalysisInput(
        representation=np.ones((1, steps, 1), dtype=np.float32),
        position_xy=np.asarray(positions, dtype=np.float32).reshape(1, steps, 2),
        heading=np.asarray(headings, dtype=np.float32).reshape(1, steps),
        kinematics=None,
        actions=None,
        valid_mask=np.ones((1, steps), dtype=bool),
        source_name="encoder.place_codes",
        label="encoder",
        split_name="test",
    )

    result = HeadDirectionTuningModule().run(
        analysis_input, tmp_path, analysis_settings(**_config())
    )

    assert result.metadata["head_direction_assessable_unit_count"] == 0
    assert not np.isfinite(result.per_unit_metrics["heading_vector_length"]).any()
