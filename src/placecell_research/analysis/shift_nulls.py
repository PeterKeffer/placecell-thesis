"""Episode-preserving circular-shift nulls for spatial-information scores."""

from __future__ import annotations

import numba
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix

from placecell_research.numerics.work_blocks import run_over_index_blocks

from ..numerics.rate_map_kernels import (
    compute_spatial_bin_assignments,
    skaggs_spatial_information,
)


def circular_shift_step_layout(
    episode_lengths: np.ndarray,
    step_order: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Everything a circular roll needs about each flat step, listed in step_order."""
    episode_starts = np.concatenate(([0], np.cumsum(episode_lengths)[:-1]))
    step_episode = np.repeat(np.arange(episode_lengths.size), episode_lengths)
    step_within_episode = np.arange(step_episode.size) - episode_starts[step_episode]
    return (
        step_episode[step_order],
        episode_starts[step_episode][step_order],
        episode_lengths[step_episode][step_order],
        step_within_episode[step_order],
    )


def _flat_valid_activity_and_positions(
    representation: np.ndarray,
    position_xy: np.ndarray,
    valid: np.ndarray,
    *,
    contributing_episodes: np.ndarray,
    episode_lengths: np.ndarray,
    selected_units: np.ndarray,
    num_selected_units: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Valid steps of every contributing episode, concatenated, as [steps, selected units]."""
    num_units = representation.shape[-1]
    all_units_selected = num_selected_units == num_units
    if all_units_selected and contributing_episodes.size == representation.shape[0] and valid.all():
        return (
            representation.reshape(-1, num_units).astype(np.float32, copy=False),
            position_xy.reshape(-1, position_xy.shape[-1]),
        )
    total_valid_steps = int(episode_lengths.sum())
    flat_activity = np.empty((total_valid_steps, num_selected_units), dtype=np.float32)
    flat_positions = np.empty((total_valid_steps, position_xy.shape[-1]), dtype=position_xy.dtype)
    next_row = 0
    for episode_index, episode_valid_steps in zip(
        contributing_episodes, episode_lengths, strict=False
    ):
        episode_valid = valid[episode_index]
        episode_activity = representation[episode_index, episode_valid]
        flat_activity[next_row : next_row + episode_valid_steps] = (
            episode_activity if all_units_selected else episode_activity[:, selected_units]
        )
        flat_positions[next_row : next_row + episode_valid_steps] = position_xy[
            episode_index, episode_valid
        ]
        next_row += int(episode_valid_steps)
    return flat_activity, flat_positions


def draw_circular_shift_offsets(
    episode_lengths: np.ndarray,
    rng: np.random.Generator,
    min_shift_fraction: float,
) -> np.ndarray:
    """One roll offset per episode; episodes shorter than two steps are never shifted."""
    offsets = np.zeros(episode_lengths.size, dtype=np.int64)
    for episode_index, episode_length in enumerate(episode_lengths):
        if episode_length < 2:
            continue
        minimum_shift = max(1, int(episode_length * min_shift_fraction))
        if 2 * minimum_shift >= episode_length:
            minimum_shift = 1
        offsets[episode_index] = int(
            rng.integers(minimum_shift, episode_length - minimum_shift + 1)
        )
    return offsets


@numba.njit(nogil=True)
def _add_shifted_dense_activity(
    activity: np.ndarray,
    linear_bins: np.ndarray,
    episode_starts: np.ndarray,
    episode_lengths: np.ndarray,
    offsets: np.ndarray,
    activity_sums: np.ndarray,
) -> None:
    """Add every step's activity to the bin occupied offsets[episode] steps later."""
    for episode in range(episode_lengths.size):
        start, length = episode_starts[episode], episode_lengths[episode]
        for step in range(length):
            shifted_bin = linear_bins[start + (step + offsets[episode]) % length]
            for unit in range(activity.shape[1]):
                activity_sums[shifted_bin, unit] += activity[start + step, unit]


@numba.njit(nogil=True)
def _add_shifted_sparse_activity(
    values: np.ndarray,
    units: np.ndarray,
    step_bounds: np.ndarray,
    linear_bins: np.ndarray,
    episode_starts: np.ndarray,
    episode_lengths: np.ndarray,
    offsets: np.ndarray,
    activity_sums: np.ndarray,
) -> None:
    """The dense sum over compressed sparse rows, one row per step."""
    for episode in range(episode_lengths.size):
        start, length = episode_starts[episode], episode_lengths[episode]
        for step in range(length):
            shifted_bin = linear_bins[start + (step + offsets[episode]) % length]
            for entry in range(step_bounds[start + step], step_bounds[start + step + 1]):
                activity_sums[shifted_bin, units[entry]] += values[entry]


def circular_shift_spatial_information_null(
    representation: np.ndarray,
    position_xy: np.ndarray,
    valid_mask: np.ndarray | None,
    *,
    num_bins_x: int,
    num_bins_y: int,
    smoothing_sigma: float,
    min_occupancy: float,
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
    num_shuffles: int = 100,
    rng_seed: int = 0,
    min_shift_fraction: float = 0.05,
    unit_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Null Skaggs distribution from episode-preserving circular activity shifts."""
    valid = (
        np.ones(representation.shape[:2], dtype=bool)
        if valid_mask is None
        else valid_mask.astype(bool, copy=False)
    )
    num_units = representation.shape[-1]
    selected_units = (
        np.ones(num_units, dtype=bool) if unit_mask is None else np.asarray(unit_mask, dtype=bool)
    )
    null_scores = np.full((num_shuffles, num_units), np.nan, dtype=np.float32)
    episode_lengths = np.count_nonzero(valid, axis=1).astype(np.int64)
    contributing_episodes = np.flatnonzero(episode_lengths > 0)
    if contributing_episodes.size == 0 or not selected_units.any():
        return null_scores
    episode_lengths = episode_lengths[contributing_episodes]
    num_selected_units = int(selected_units.sum())
    flat_activity, flat_positions = _flat_valid_activity_and_positions(
        representation,
        position_xy,
        valid,
        contributing_episodes=contributing_episodes,
        episode_lengths=episode_lengths,
        selected_units=selected_units,
        num_selected_units=num_selected_units,
    )
    linear_bins, _, _, _ = compute_spatial_bin_assignments(
        flat_positions,
        num_bins_x=num_bins_x,
        num_bins_y=num_bins_y,
        bounds=bounds,
    )
    num_bins = num_bins_x * num_bins_y
    occupancy = (
        np.bincount(linear_bins, minlength=num_bins)
        .reshape(num_bins_y, num_bins_x)
        .astype(np.float32, copy=False)
    )
    if smoothing_sigma > 0.0:
        occupancy = gaussian_filter(occupancy, sigma=smoothing_sigma)
    safe_occupancy = np.where(occupancy >= min_occupancy, occupancy, np.nan)

    episode_starts = np.cumsum(episode_lengths) - episode_lengths
    rng = np.random.default_rng(rng_seed)
    shuffle_offsets = [
        draw_circular_shift_offsets(episode_lengths, rng, min_shift_fraction)
        for _ in range(num_shuffles)
    ]
    sparse_activity = (
        csr_matrix(flat_activity)
        if np.count_nonzero(flat_activity) <= flat_activity.size // 16
        else None
    )

    def score_shuffles(shuffle_indices: range) -> None:
        activity_sums = np.empty((num_bins, num_selected_units), dtype=np.float64)
        for shuffle_index in shuffle_indices:
            activity_sums.fill(0.0)
            shift_layout = (
                linear_bins,
                episode_starts,
                episode_lengths,
                shuffle_offsets[shuffle_index],
                activity_sums,
            )
            if sparse_activity is None:
                _add_shifted_dense_activity(flat_activity, *shift_layout)
            else:
                _add_shifted_sparse_activity(
                    sparse_activity.data,
                    sparse_activity.indices,
                    sparse_activity.indptr,
                    *shift_layout,
                )
            activity_maps = activity_sums.T.astype(np.float32).reshape(
                num_selected_units, num_bins_y, num_bins_x
            )
            if smoothing_sigma > 0.0:
                activity_maps = gaussian_filter(
                    activity_maps, sigma=(0.0, smoothing_sigma, smoothing_sigma)
                )
            rate_maps = activity_maps / safe_occupancy[None, :, :]
            null_scores[shuffle_index, selected_units] = skaggs_spatial_information(
                rate_maps, occupancy
            )

    run_over_index_blocks(num_shuffles, score_shuffles, uses_blas=False)
    return null_scores
