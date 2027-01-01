"""Split-half rate-map reliability: does a unit reproduce its map on half the episodes?"""

from __future__ import annotations

from dataclasses import dataclass

import numba
import numpy as np

from .bin_maps import (
    batched_masked_map_correlation,
    smooth_flat_bin_maps,
    smoothed_safe_occupancy,
)
from .occupancy import (
    EpisodeBinStatistics,
    episode_activity_sums,
    prepare_episode_bin_statistics,
    unit_chunk_ranges,
)
from .work_blocks import run_over_index_blocks


@dataclass(slots=True)
class BalancedSplitSupports:
    """Pre-packed masks and safe half occupancies for multi-split rate-map correlations."""

    first_half_indices: np.ndarray
    first_half_counts: np.ndarray
    safe_first_occupancies: np.ndarray
    safe_second_occupancies: np.ndarray
    support_masks: np.ndarray

    def __bool__(self) -> bool:
        return self.first_half_counts.shape[0] > 0

    def __len__(self) -> int:
        return int(self.first_half_counts.shape[0])


def _balanced_split_masks(
    num_episodes: int,
    num_random_splits: int,
    rng_seed: int,
) -> list[np.ndarray]:
    """Even/odd anchor split plus num_random_splits random balanced episode splits."""
    split_masks = [(np.arange(num_episodes, dtype=np.int64) % 2) == 0]
    if num_episodes >= 4 and num_random_splits > 0:
        rng = np.random.default_rng(rng_seed)
        for _ in range(int(num_random_splits)):
            permuted = rng.permutation(num_episodes)
            mask = np.zeros(num_episodes, dtype=bool)
            mask[permuted[: num_episodes // 2]] = True
            split_masks.append(mask)
    return split_masks


def prepare_balanced_split_supports(
    step_counts: np.ndarray,
    *,
    num_bins_y: int,
    num_bins_x: int,
    smoothing_sigma: float,
    min_occupancy: float,
    minimum_episodes_per_half: int,
    num_random_splits: int,
    rng_seed: int,
) -> BalancedSplitSupports:
    """Pre-packed split masks, support masks, and safe half occupancies."""
    first_half_episode_lists: list[np.ndarray] = []
    support_masks: list[np.ndarray] = []
    safe_first_occupancies: list[np.ndarray] = []
    safe_second_occupancies: list[np.ndarray] = []
    for split_mask in _balanced_split_masks(step_counts.shape[0], num_random_splits, rng_seed):
        first_visits = np.sum(step_counts[split_mask] > 0, axis=0, dtype=np.int32)
        second_visits = np.sum(step_counts[~split_mask] > 0, axis=0, dtype=np.int32)
        support_mask = (
            (first_visits >= int(minimum_episodes_per_half))
            & (second_visits >= int(minimum_episodes_per_half))
        ).reshape(num_bins_y, num_bins_x)
        if not support_mask.any():
            continue
        first_half_episode_lists.append(np.flatnonzero(split_mask).astype(np.int32, copy=False))
        support_masks.append(support_mask)
        safe_first_occupancies.append(
            smoothed_safe_occupancy(
                step_counts[split_mask].sum(axis=0, dtype=np.float32),
                num_bins_y=num_bins_y,
                num_bins_x=num_bins_x,
                smoothing_sigma=smoothing_sigma,
                min_occupancy=min_occupancy,
            )
        )
        safe_second_occupancies.append(
            smoothed_safe_occupancy(
                step_counts[~split_mask].sum(axis=0, dtype=np.float32),
                num_bins_y=num_bins_y,
                num_bins_x=num_bins_x,
                smoothing_sigma=smoothing_sigma,
                min_occupancy=min_occupancy,
            )
        )
    if not first_half_episode_lists:
        return BalancedSplitSupports(
            first_half_indices=np.empty((0, 0), dtype=np.int32),
            first_half_counts=np.empty((0,), dtype=np.int32),
            safe_first_occupancies=np.empty((0, num_bins_y, num_bins_x), dtype=np.float32),
            safe_second_occupancies=np.empty((0, num_bins_y, num_bins_x), dtype=np.float32),
            support_masks=np.empty((0, num_bins_y, num_bins_x), dtype=bool),
        )
    max_half = max(int(indices.size) for indices in first_half_episode_lists)
    first_half_indices = np.zeros((len(first_half_episode_lists), max_half), dtype=np.int32)
    first_half_counts = np.empty((len(first_half_episode_lists),), dtype=np.int32)
    for split_index, indices in enumerate(first_half_episode_lists):
        first_half_indices[split_index, : indices.size] = indices
        first_half_counts[split_index] = indices.size
    return BalancedSplitSupports(
        first_half_indices=first_half_indices,
        first_half_counts=first_half_counts,
        safe_first_occupancies=np.stack(safe_first_occupancies),
        safe_second_occupancies=np.stack(safe_second_occupancies),
        support_masks=np.stack(support_masks),
    )


@numba.njit(nogil=True)
def _sum_first_half_splits(
    chunk_activity_sums: np.ndarray,
    first_half_indices: np.ndarray,
    first_half_counts: np.ndarray,
    first_half_sums: np.ndarray,
) -> None:
    """Sum selected first-half episodes per split without BLAS thread contention."""
    num_splits = first_half_counts.shape[0]
    chunk_width, _num_episodes, num_bins = chunk_activity_sums.shape
    for split_index in range(num_splits):
        count = first_half_counts[split_index]
        for unit in range(chunk_width):
            for bin_index in range(num_bins):
                first_half_sums[split_index, unit, bin_index] = 0.0
            for idx in range(count):
                ep = first_half_indices[split_index, idx]
                for bin_index in range(num_bins):
                    first_half_sums[split_index, unit, bin_index] += chunk_activity_sums[
                        unit, ep, bin_index
                    ]


def accumulate_multi_split_correlations(
    chunk_activity_sums: np.ndarray,
    split_supports: BalancedSplitSupports,
    correlation_sums: np.ndarray,
    correlation_counts: np.ndarray,
    *,
    num_bins_y: int,
    num_bins_x: int,
    smoothing_sigma: float,
) -> None:
    """Add each supported split's rate-map correlation into the running per-unit sums."""
    if not split_supports:
        return
    num_splits = len(split_supports)
    chunk_width, _num_episodes, num_bins = chunk_activity_sums.shape
    first_half_sums = np.empty((num_splits, chunk_width, num_bins), dtype=np.float32)
    _sum_first_half_splits(
        chunk_activity_sums,
        split_supports.first_half_indices,
        split_supports.first_half_counts,
        first_half_sums,
    )
    total_sums = chunk_activity_sums.sum(axis=1, dtype=np.float32)

    if smoothing_sigma > 0.0:
        smoothed_first = smooth_flat_bin_maps(
            first_half_sums,
            num_bins_y=num_bins_y,
            num_bins_x=num_bins_x,
            smoothing_sigma=smoothing_sigma,
        )
        smoothed_total = smooth_flat_bin_maps(
            total_sums,
            num_bins_y=num_bins_y,
            num_bins_x=num_bins_x,
            smoothing_sigma=smoothing_sigma,
        )
        smoothed_second = smoothed_total[None, :, :, :] - smoothed_first
    else:
        smoothed_first = first_half_sums.reshape(num_splits, chunk_width, num_bins_y, num_bins_x)
        smoothed_second = (total_sums[None, :, :] - first_half_sums).reshape(
            num_splits, chunk_width, num_bins_y, num_bins_x
        )

    first_maps = smoothed_first / split_supports.safe_first_occupancies[:, None, :, :]
    second_maps = smoothed_second / split_supports.safe_second_occupancies[:, None, :, :]
    support = split_supports.support_masks[:, None, :, :]
    first_maps = np.where(support, first_maps, np.nan)
    second_maps = np.where(support, second_maps, np.nan)

    split_correlations = batched_masked_map_correlation(
        first_maps.reshape(-1, num_bins_y, num_bins_x),
        second_maps.reshape(-1, num_bins_y, num_bins_x),
    ).reshape(num_splits, chunk_width)
    for correlations in split_correlations:
        finite = np.isfinite(correlations)
        correlation_sums[finite] += correlations[finite]
        correlation_counts[finite] += 1


def finalize_multi_split_correlations(
    correlation_sums: np.ndarray,
    correlation_counts: np.ndarray,
) -> np.ndarray:
    """Mean over supported splits; NaN for units with no supported split."""
    correlations = np.full(correlation_sums.shape, np.nan, dtype=np.float32)
    supported_units = correlation_counts > 0
    correlations[supported_units] = (
        correlation_sums[supported_units] / correlation_counts[supported_units]
    ).astype(np.float32)
    return correlations


def compute_split_half_rate_map_correlations(
    representation: np.ndarray,
    position_xy: np.ndarray,
    valid_mask: np.ndarray | None,
    num_bins_x: int,
    num_bins_y: int,
    *,
    smoothing_sigma: float,
    min_occupancy: float,
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
    unit_chunk_size: int = 16,
    episode_statistics: EpisodeBinStatistics | None = None,
    num_random_splits: int = 20,
    rng_seed: int = 0,
    minimum_episodes_per_half: int = 2,
) -> np.ndarray:
    """Split-half rate-map correlation per unit, averaged over balanced episode splits."""
    statistics = episode_statistics or prepare_episode_bin_statistics(
        representation,
        position_xy,
        valid_mask,
        num_bins_x=num_bins_x,
        num_bins_y=num_bins_y,
        bounds=bounds,
    )
    if statistics is None:
        return np.full((representation.shape[-1],), np.nan, dtype=np.float32)

    split_supports = prepare_balanced_split_supports(
        statistics.episode_bin_step_counts.astype(np.float32, copy=False),
        num_bins_y=num_bins_y,
        num_bins_x=num_bins_x,
        smoothing_sigma=smoothing_sigma,
        min_occupancy=min_occupancy,
        minimum_episodes_per_half=minimum_episodes_per_half,
        num_random_splits=num_random_splits,
        rng_seed=rng_seed,
    )
    correlation_sums = np.zeros((statistics.num_units,), dtype=np.float64)
    correlation_counts = np.zeros((statistics.num_units,), dtype=np.int64)
    unit_chunk_bounds = unit_chunk_ranges(statistics.num_units, unit_chunk_size)

    def process_chunks(chunk_indices: range) -> None:
        for chunk_index in chunk_indices:
            start_index, stop_index = unit_chunk_bounds[chunk_index]
            chunk_activity_sums = episode_activity_sums(statistics, start_index, stop_index)
            accumulate_multi_split_correlations(
                chunk_activity_sums,
                split_supports,
                correlation_sums[start_index:stop_index],
                correlation_counts[start_index:stop_index],
                num_bins_y=num_bins_y,
                num_bins_x=num_bins_x,
                smoothing_sigma=smoothing_sigma,
            )

    run_over_index_blocks(len(unit_chunk_bounds), process_chunks)
    return finalize_multi_split_correlations(correlation_sums, correlation_counts)
