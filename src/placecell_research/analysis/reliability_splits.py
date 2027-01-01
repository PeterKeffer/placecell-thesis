"""Reliability of a rate map across episode subsets."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba
import numpy as np

from ..numerics.bin_maps import (
    batched_masked_map_correlation,
    rate_maps_from_activity_sums_with_safe_occupancy,
    smooth_flat_bin_maps,
    smoothed_safe_occupancy,
)
from ..numerics.occupancy import (
    EpisodeBinStatistics,
    episode_activity_sums,
    prepare_episode_bin_statistics,
    unit_chunk_ranges,
)
from ..numerics.split_half import (
    accumulate_multi_split_correlations,
    finalize_multi_split_correlations,
    prepare_balanced_split_supports,
)
from ..numerics.work_blocks import run_over_index_blocks


@dataclass(slots=True)
class RevisitActivityMetrics:
    """Rate-map revisit metrics computed from shared episode/bin activity sums."""

    bin_consistency_maps: np.ndarray
    bin_coefficient_of_variation_maps: np.ndarray
    consistency_visit_counts: np.ndarray
    split_half_agreement_maps: np.ndarray
    split_half_agreement_support_counts: np.ndarray
    split_half_rate_map_correlation: np.ndarray
    episode_rate_map_correlation: np.ndarray


def _empty_episode_metric_maps(
    *,
    num_units: int,
    num_bins_y: int,
    num_bins_x: int,
) -> tuple[np.ndarray, np.ndarray]:
    empty_maps = np.full((num_units, num_bins_y, num_bins_x), np.nan, dtype=np.float32)
    empty_visits = np.zeros((num_bins_y, num_bins_x), dtype=np.float32)
    return empty_maps, empty_visits


_THRESHOLD_BUFFER_BYTES = 128 * 1024**2


def _compute_global_unit_thresholds(
    flat_values: np.ndarray,
    *,
    threshold_mode: str,
    threshold_fraction: float,
    threshold_quantile: float,
    use_absolute_activations: bool,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """Compute exact per-unit thresholds with at most one unit block in float64."""
    normalized_mode = str(threshold_mode).strip().lower()
    if normalized_mode == "quantile_per_unit":
        level, scale = threshold_quantile, 1.0
    elif normalized_mode == "peak_fraction":
        level, scale = 0.995, float(threshold_fraction)
    else:
        raise ValueError(
            "threshold_mode must be one of {'peak_fraction', 'quantile_per_unit'}, "
            f"got {threshold_mode!r}."
        )
    num_samples, num_units = flat_values.shape
    bytes_per_unit = max(1, num_samples * np.dtype(np.float64).itemsize)
    units_per_block = max(1, min(32, _THRESHOLD_BUFFER_BYTES // bytes_per_unit))
    block_ranges = [
        (start, min(start + units_per_block, num_units))
        for start in range(0, num_units, units_per_block)
    ]
    thresholds = np.empty(num_units, dtype=np.float32)

    def compute_blocks(block_indices: range) -> None:
        for block_index in block_indices:
            start, stop = block_ranges[block_index]
            quantile_source = np.array(flat_values[:, start:stop].T, dtype=np.float64, order="C")
            if use_absolute_activations:
                np.abs(quantile_source, out=quantile_source)
            block_thresholds = (
                np.quantile(quantile_source, np.float64(level), axis=1, overwrite_input=True)
                * scale
            )
            thresholds[start:stop] = np.maximum(block_thresholds, float(epsilon))
            del quantile_source

    run_over_index_blocks(len(block_ranges), compute_blocks)
    return thresholds


def _compute_bin_consistency_chunk(
    chunk_activity_sums: np.ndarray,
    step_counts: np.ndarray,
    visited_mask_by_episode: np.ndarray,
    *,
    num_bins_y: int,
    num_bins_x: int,
    minimum_visited_episodes: int,
    active_bin_peak_fraction: float,
    active_episode_threshold_fraction_of_bin_mean: float,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    num_bins = num_bins_x * num_bins_y
    chunk_width = chunk_activity_sums.shape[0]
    episode_means = np.full_like(chunk_activity_sums, np.nan, dtype=np.float32)
    np.divide(
        chunk_activity_sums,
        step_counts[None, :, :],
        out=episode_means,
        where=visited_mask_by_episode[None, :, :],
    )
    finite_episode_mask = np.isfinite(episode_means)
    finite_episode_means = np.where(finite_episode_mask, episode_means, 0.0)
    visit_count = np.sum(finite_episode_mask, axis=1, dtype=np.int32)
    sum_means = finite_episode_means.sum(axis=1, dtype=np.float32)
    sum_squares = np.square(finite_episode_means, dtype=np.float32).sum(axis=1, dtype=np.float32)
    valid_bins = visit_count >= int(minimum_visited_episodes)

    mean_per_bin = np.zeros((chunk_width, num_bins), dtype=np.float32)
    np.divide(
        sum_means,
        visit_count,
        out=mean_per_bin,
        where=valid_bins,
    )
    variance_per_bin = np.zeros((chunk_width, num_bins), dtype=np.float32)
    np.divide(
        sum_squares,
        visit_count,
        out=variance_per_bin,
        where=valid_bins,
    )
    variance_per_bin = np.maximum(variance_per_bin - np.square(mean_per_bin), 0.0)

    coefficient_of_variation = np.full((chunk_width, num_bins), np.nan, dtype=np.float32)
    np.divide(
        np.sqrt(variance_per_bin).astype(np.float32, copy=False),
        np.abs(mean_per_bin) + float(epsilon),
        out=coefficient_of_variation,
        where=valid_bins,
    )

    positive_mean_per_bin = np.maximum(mean_per_bin, 0.0).astype(np.float32, copy=False)
    positive_peak = np.max(np.where(valid_bins, positive_mean_per_bin, 0.0), axis=1)
    active_bin_threshold = np.maximum(
        positive_peak[:, None] * float(active_bin_peak_fraction),
        float(epsilon),
    )
    active_bin_mask = valid_bins & (positive_mean_per_bin >= active_bin_threshold)
    coefficient_of_variation[~active_bin_mask] = np.nan

    consistency = np.full((chunk_width, num_bins), np.nan, dtype=np.float32)
    consistency[valid_bins] = 0.0
    local_activity_threshold = np.maximum(
        positive_mean_per_bin * float(active_episode_threshold_fraction_of_bin_mean),
        float(epsilon),
    ).astype(np.float32, copy=False)
    locally_active_episode_counts = np.sum(
        finite_episode_mask & (episode_means >= local_activity_threshold[:, None, :]),
        axis=1,
        dtype=np.int32,
    )
    np.divide(
        locally_active_episode_counts,
        visit_count,
        out=consistency,
        where=active_bin_mask,
    )
    return (
        consistency.reshape(chunk_width, num_bins_y, num_bins_x).astype(np.float32, copy=False),
        coefficient_of_variation.reshape(chunk_width, num_bins_y, num_bins_x).astype(
            np.float32,
            copy=False,
        ),
    )


def _compute_split_half_agreement_chunk(
    even_activity: np.ndarray,
    odd_activity: np.ndarray,
    safe_even_occupancy: np.ndarray,
    safe_odd_occupancy: np.ndarray,
    support_mask: np.ndarray,
    *,
    num_bins_y: int,
    num_bins_x: int,
    smoothing_sigma: float,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    even_rate_maps = rate_maps_from_activity_sums_with_safe_occupancy(
        even_activity,
        safe_even_occupancy,
        num_bins_y=num_bins_y,
        num_bins_x=num_bins_x,
        smoothing_sigma=smoothing_sigma,
    )
    odd_rate_maps = rate_maps_from_activity_sums_with_safe_occupancy(
        odd_activity,
        safe_odd_occupancy,
        num_bins_y=num_bins_y,
        num_bins_x=num_bins_x,
        smoothing_sigma=smoothing_sigma,
    )
    valid_mask_by_bin = np.isfinite(even_rate_maps) & np.isfinite(odd_rate_maps)
    valid_mask_by_bin &= support_mask[None, :, :]
    denominator = np.abs(even_rate_maps) + np.abs(odd_rate_maps) + float(epsilon)
    agreement_chunk = np.full_like(even_rate_maps, np.nan, dtype=np.float32)
    agreement_chunk[valid_mask_by_bin] = np.clip(
        1.0
        - (
            np.abs(even_rate_maps[valid_mask_by_bin] - odd_rate_maps[valid_mask_by_bin])
            / denominator[valid_mask_by_bin]
        ),
        0.0,
        1.0,
    ).astype(np.float32, copy=False)
    correlations = batched_masked_map_correlation(even_rate_maps, odd_rate_maps)
    return agreement_chunk, correlations


def _episode_rate_map_correlation_support(
    step_counts: np.ndarray,
    *,
    num_bins_y: int,
    num_bins_x: int,
    smoothing_sigma: float,
    min_occupancy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    total_occupancy = step_counts.sum(axis=0, dtype=np.float32)
    visited_bin_counts = np.count_nonzero(step_counts > 0, axis=1)
    other_visited_bin_counts = np.count_nonzero(
        (total_occupancy[None, :] - step_counts) > 0,
        axis=1,
    )
    supported_episode_mask = (visited_bin_counts >= 2) & (other_visited_bin_counts >= 2)
    if not np.any(supported_episode_mask):
        return None

    smoothed_episode_occupancy = smooth_flat_bin_maps(
        step_counts,
        num_bins_y=num_bins_y,
        num_bins_x=num_bins_x,
        smoothing_sigma=smoothing_sigma,
    )
    smoothed_total_occupancy = smooth_flat_bin_maps(
        total_occupancy[None, :],
        num_bins_y=num_bins_y,
        num_bins_x=num_bins_x,
        smoothing_sigma=smoothing_sigma,
    )[0]
    safe_episode_occupancy = np.where(
        smoothed_episode_occupancy >= min_occupancy,
        smoothed_episode_occupancy,
        np.nan,
    )
    smoothed_other_occupancy = smoothed_total_occupancy[None, :, :] - smoothed_episode_occupancy
    safe_other_occupancy = np.where(
        smoothed_other_occupancy >= min_occupancy,
        smoothed_other_occupancy,
        np.nan,
    )
    return supported_episode_mask, safe_episode_occupancy, safe_other_occupancy


def _compute_episode_rate_map_correlation_chunk(
    chunk_activity_sums: np.ndarray,
    supported_episode_mask: np.ndarray,
    safe_episode_occupancy: np.ndarray,
    safe_other_occupancy: np.ndarray,
    *,
    num_bins_y: int,
    num_bins_x: int,
    smoothing_sigma: float,
) -> np.ndarray:
    total_activity = chunk_activity_sums.sum(axis=1, dtype=np.float32)
    smoothed_episode_activity = smooth_flat_bin_maps(
        chunk_activity_sums,
        num_bins_y=num_bins_y,
        num_bins_x=num_bins_x,
        smoothing_sigma=smoothing_sigma,
    )
    smoothed_total_activity = smooth_flat_bin_maps(
        total_activity,
        num_bins_y=num_bins_y,
        num_bins_x=num_bins_x,
        smoothing_sigma=smoothing_sigma,
    )
    episode_rate_maps = smoothed_episode_activity / safe_episode_occupancy[None, :, :, :]
    other_rate_maps = (
        smoothed_total_activity[:, None, :, :] - smoothed_episode_activity
    ) / safe_other_occupancy[None, :, :, :]
    pair_correlations = batched_masked_map_correlation(
        episode_rate_maps.reshape(-1, num_bins_y, num_bins_x),
        other_rate_maps.reshape(-1, num_bins_y, num_bins_x),
    ).reshape(chunk_activity_sums.shape[0], chunk_activity_sums.shape[1])
    supported_correlations = pair_correlations[:, supported_episode_mask]
    finite = np.isfinite(supported_correlations)
    finite_counts = finite.sum(axis=1)
    means = np.full(supported_correlations.shape[0], np.nan, dtype=np.float32)
    has_support = finite_counts > 0
    means[has_support] = (
        np.where(finite, supported_correlations, 0.0).sum(axis=1, dtype=np.float32)[has_support]
        / finite_counts[has_support]
    )
    return means


def _split_half_support(
    step_counts: np.ndarray,
    *,
    num_bins_y: int,
    num_bins_x: int,
    smoothing_sigma: float,
    min_occupancy: float,
    minimum_episodes_per_half: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    visited_by_episode = step_counts > 0
    even_episode_mask = (np.arange(step_counts.shape[0], dtype=np.int32) % 2) == 0
    odd_episode_mask = ~even_episode_mask
    even_occupancy = step_counts[even_episode_mask].sum(axis=0, dtype=np.float32)
    odd_occupancy = step_counts[odd_episode_mask].sum(axis=0, dtype=np.float32)
    even_episode_visits = np.sum(visited_by_episode[even_episode_mask], axis=0, dtype=np.int32)
    odd_episode_visits = np.sum(visited_by_episode[odd_episode_mask], axis=0, dtype=np.int32)
    support_counts = (
        np.minimum(even_episode_visits, odd_episode_visits)
        .reshape(
            num_bins_y,
            num_bins_x,
        )
        .astype(np.float32, copy=False)
    )
    support_mask = (
        (even_episode_visits >= int(minimum_episodes_per_half))
        & (odd_episode_visits >= int(minimum_episodes_per_half))
    ).reshape(num_bins_y, num_bins_x)
    safe_even_occupancy = smoothed_safe_occupancy(
        even_occupancy,
        num_bins_y=num_bins_y,
        num_bins_x=num_bins_x,
        smoothing_sigma=smoothing_sigma,
        min_occupancy=min_occupancy,
    )
    safe_odd_occupancy = smoothed_safe_occupancy(
        odd_occupancy,
        num_bins_y=num_bins_y,
        num_bins_x=num_bins_x,
        smoothing_sigma=smoothing_sigma,
        min_occupancy=min_occupancy,
    )
    return (
        even_episode_mask,
        odd_episode_mask,
        safe_even_occupancy,
        safe_odd_occupancy,
        support_counts,
        support_mask,
    )


@numba.njit(nogil=True)
def _count_active_episodes_per_bin(
    flat_values: np.ndarray,
    episode_ids: np.ndarray,
    spatial_bins: np.ndarray,
    thresholds: np.ndarray,
    use_absolute: bool,
    unit_start: int,
    unit_stop: int,
    num_bins: int,
    spike_episode_counts: np.ndarray,
) -> None:
    """Count distinct episodes with >=1 strong step per (unit, bin) in one sequential scan."""
    num_steps = flat_values.shape[0]
    tile_width = 32
    for tile_start in range(unit_start, unit_stop, tile_width):
        tile_stop = min(tile_start + tile_width, unit_stop)
        width = tile_stop - tile_start
        last_episode = np.full((width, num_bins), -1, dtype=np.int32)
        for step in range(num_steps):
            ep = episode_ids[step]
            spatial_bin = spatial_bins[step]
            for local_unit in range(width):
                unit = tile_start + local_unit
                value = flat_values[step, unit]
                if use_absolute and value < 0.0:
                    value = -value
                if value >= thresholds[unit]:
                    if last_episode[local_unit, spatial_bin] != ep:
                        last_episode[local_unit, spatial_bin] = ep
                        spike_episode_counts[unit, spatial_bin] += 1


def compute_reliability_maps(
    representation: np.ndarray,
    position_xy: np.ndarray,
    valid_mask: np.ndarray | None,
    num_bins_x: int,
    num_bins_y: int,
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
    threshold_mode: str = "peak_fraction",
    threshold_fraction: float = 0.3,
    threshold_quantile: float = 0.95,
    use_absolute_activations: bool = False,
    unit_chunk_size: int = 64,
    episode_statistics: EpisodeBinStatistics | None = None,
    precomputed_thresholds: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-bin firing reliability across episodes."""
    statistics = episode_statistics or prepare_episode_bin_statistics(
        representation,
        position_xy,
        valid_mask,
        num_bins_x=num_bins_x,
        num_bins_y=num_bins_y,
        bounds=bounds,
    )
    if statistics is None:
        return _empty_episode_metric_maps(
            num_units=representation.shape[-1],
            num_bins_y=num_bins_y,
            num_bins_x=num_bins_x,
        )

    num_bins = num_bins_x * num_bins_y
    thresholds = (
        np.ascontiguousarray(precomputed_thresholds, dtype=np.float32)
        if precomputed_thresholds is not None
        else _compute_global_unit_thresholds(
            statistics.flat_values,
            threshold_mode=threshold_mode,
            threshold_fraction=threshold_fraction,
            threshold_quantile=threshold_quantile,
            use_absolute_activations=use_absolute_activations,
        )
    )

    spike_episode_counts = np.zeros((statistics.num_units, num_bins), dtype=np.int32)
    episode_ids = np.ascontiguousarray(statistics.episode_bin_codes // num_bins, dtype=np.int32)
    spatial_bins = np.ascontiguousarray(statistics.episode_bin_codes % num_bins, dtype=np.int32)
    flat_values = statistics.flat_values
    unit_chunks = unit_chunk_ranges(statistics.num_units, unit_chunk_size)

    def count_unit_chunks(chunk_indices: range) -> None:
        for chunk_index in chunk_indices:
            start_index, stop_index = unit_chunks[chunk_index]
            _count_active_episodes_per_bin(
                flat_values,
                episode_ids,
                spatial_bins,
                thresholds,
                bool(use_absolute_activations),
                start_index,
                stop_index,
                num_bins,
                spike_episode_counts,
            )

    run_over_index_blocks(len(unit_chunks), count_unit_chunks)

    reliability_maps = np.full(
        (statistics.num_units, num_bins_y, num_bins_x), np.nan, dtype=np.float32
    )
    visited_mask = statistics.visited_episode_counts > 0
    if np.any(visited_mask):
        reliability_flat = reliability_maps.reshape(statistics.num_units, -1)
        reliability_flat[:, visited_mask] = (
            spike_episode_counts[:, visited_mask] / statistics.visited_episode_counts[visited_mask]
        ).astype(np.float32, copy=False)
    return (
        reliability_maps,
        statistics.visited_episode_counts.reshape(num_bins_y, num_bins_x).astype(
            np.float32, copy=False
        ),
    )


@numba.njit(nogil=True)
def _compute_field_traversal_block(
    flat_values: np.ndarray,
    episode_ids: np.ndarray,
    spatial_bins: np.ndarray,
    segment_start: np.ndarray,
    flat_field_masks: np.ndarray,
    thresholds: np.ndarray,
    use_absolute: bool,
    minimum_traversals: int,
    has_headings: bool,
    sin_headings: np.ndarray,
    cos_headings: np.ndarray,
    num_heading_sectors: int,
    unit_start: int,
    unit_stop: int,
    traversal_reliability: np.ndarray,
    traversal_counts: np.ndarray,
    directional_reliability: np.ndarray,
    directional_counts: np.ndarray,
) -> None:
    """Stream field traversals and directional sector counts per unit with no temp arrays."""
    num_steps = flat_values.shape[0]
    num_bins = flat_field_masks.shape[1]
    sector_width = (2.0 * math.pi) / num_heading_sectors
    selection_totals = np.empty(num_heading_sectors, dtype=np.int32)
    selection_hits = np.empty(num_heading_sectors, dtype=np.int32)
    held_out_totals = np.empty(num_heading_sectors, dtype=np.int32)
    held_out_hits = np.empty(num_heading_sectors, dtype=np.int32)

    for unit_index in range(unit_start, unit_stop):
        has_any_field_bin = False
        for bin_index in range(num_bins):
            if flat_field_masks[unit_index, bin_index]:
                has_any_field_bin = True
                break
        if not has_any_field_bin:
            continue

        threshold = thresholds[unit_index]
        if has_headings:
            for sector in range(num_heading_sectors):
                selection_totals[sector] = 0
                selection_hits[sector] = 0
                held_out_totals[sector] = 0
                held_out_hits[sector] = 0

        in_prev = False
        num_traversals = 0
        hit_count = 0
        cur_hit = False
        cur_sin = 0.0
        cur_cos = 0.0
        cur_ep = 0

        for step in range(num_steps):
            in_cur = flat_field_masks[unit_index, spatial_bins[step]]
            if in_cur:
                if (not in_prev) or segment_start[step]:
                    if in_prev and has_headings:
                        angle = math.atan2(cur_sin, cur_cos)
                        sector = (
                            int(math.floor((angle + math.pi) / sector_width)) % num_heading_sectors
                        )
                        if (cur_ep & 1) == 1:
                            held_out_totals[sector] += 1
                            if cur_hit:
                                held_out_hits[sector] += 1
                        else:
                            selection_totals[sector] += 1
                            if cur_hit:
                                selection_hits[sector] += 1
                    num_traversals += 1
                    cur_hit = False
                    cur_sin = 0.0
                    cur_cos = 0.0
                    cur_ep = episode_ids[step]
                if not cur_hit:
                    value = flat_values[step, unit_index]
                    if use_absolute and value < 0.0:
                        value = -value
                    if value >= threshold:
                        cur_hit = True
                        hit_count += 1
                if has_headings:
                    cur_sin += sin_headings[step]
                    cur_cos += cos_headings[step]
                in_prev = True
            else:
                if in_prev:
                    if has_headings:
                        angle = math.atan2(cur_sin, cur_cos)
                        sector = (
                            int(math.floor((angle + math.pi) / sector_width)) % num_heading_sectors
                        )
                        if (cur_ep & 1) == 1:
                            held_out_totals[sector] += 1
                            if cur_hit:
                                held_out_hits[sector] += 1
                        else:
                            selection_totals[sector] += 1
                            if cur_hit:
                                selection_hits[sector] += 1
                    in_prev = False

        if in_prev and has_headings:
            angle = math.atan2(cur_sin, cur_cos)
            sector = int(math.floor((angle + math.pi) / sector_width)) % num_heading_sectors
            if (cur_ep & 1) == 1:
                held_out_totals[sector] += 1
                if cur_hit:
                    held_out_hits[sector] += 1
            else:
                selection_totals[sector] += 1
                if cur_hit:
                    selection_hits[sector] += 1

        traversal_counts[unit_index] = num_traversals
        if num_traversals < minimum_traversals:
            continue
        traversal_reliability[unit_index] = hit_count / num_traversals
        if not has_headings:
            continue

        best_sector = -1
        best_rate = -1.0
        for sector in range(num_heading_sectors):
            sel_total = selection_totals[sector]
            ho_total = held_out_totals[sector]
            if sel_total >= minimum_traversals and ho_total >= minimum_traversals:
                rate = selection_hits[sector] / sel_total
                if rate > best_rate:
                    best_rate = rate
                    best_sector = sector
        if best_sector >= 0:
            directional_reliability[unit_index] = (
                held_out_hits[best_sector] / held_out_totals[best_sector]
            )
            directional_counts[unit_index] = held_out_totals[best_sector]


def compute_field_traversal_reliability(
    statistics: EpisodeBinStatistics,
    field_masks: np.ndarray,
    *,
    threshold_mode: str = "peak_fraction",
    threshold_fraction: float = 0.3,
    threshold_quantile: float = 0.95,
    use_absolute_activations: bool = False,
    minimum_traversals: int = 5,
    flat_headings: np.ndarray | None = None,
    num_heading_sectors: int = 8,
    precomputed_thresholds: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per unit: fraction of field traversals with at least one strong activation."""
    if field_masks.shape[0] != statistics.num_units:
        raise ValueError(
            f"field_masks has {field_masks.shape[0]} units, statistics has {statistics.num_units}."
        )
    num_bins = statistics.num_bins_x * statistics.num_bins_y
    episode_ids = np.ascontiguousarray(statistics.episode_bin_codes // num_bins, dtype=np.int32)
    spatial_bins = np.ascontiguousarray(statistics.episode_bin_codes % num_bins, dtype=np.int32)
    thresholds = (
        np.ascontiguousarray(precomputed_thresholds, dtype=np.float32)
        if precomputed_thresholds is not None
        else _compute_global_unit_thresholds(
            statistics.flat_values,
            threshold_mode=threshold_mode,
            threshold_fraction=threshold_fraction,
            threshold_quantile=threshold_quantile,
            use_absolute_activations=use_absolute_activations,
        )
    )
    segment_start = np.ascontiguousarray(statistics.segment_start, dtype=np.bool_)
    flat_field_masks = np.ascontiguousarray(
        field_masks.reshape(statistics.num_units, -1), dtype=np.bool_
    )
    traversal_reliability = np.full(statistics.num_units, np.nan, dtype=np.float32)
    traversal_counts = np.zeros(statistics.num_units, dtype=np.int32)
    directional_reliability = np.full(statistics.num_units, np.nan, dtype=np.float32)
    directional_counts = np.zeros(statistics.num_units, dtype=np.int32)

    has_headings = flat_headings is not None
    if has_headings:
        headings = np.asarray(flat_headings, dtype=np.float64).reshape(-1)
        if headings.shape[0] != statistics.flat_values.shape[0]:
            raise ValueError(
                f"flat_headings has {headings.shape[0]} steps, statistics has "
                f"{statistics.flat_values.shape[0]}."
            )
        sin_headings = np.ascontiguousarray(np.sin(headings), dtype=np.float64)
        cos_headings = np.ascontiguousarray(np.cos(headings), dtype=np.float64)
    else:
        sin_headings = np.empty(0, dtype=np.float64)
        cos_headings = np.empty(0, dtype=np.float64)

    flat_values = statistics.flat_values

    def process_unit_block(unit_range: range) -> None:
        _compute_field_traversal_block(
            flat_values,
            episode_ids,
            spatial_bins,
            segment_start,
            flat_field_masks,
            thresholds,
            bool(use_absolute_activations),
            int(minimum_traversals),
            has_headings,
            sin_headings,
            cos_headings,
            int(num_heading_sectors),
            unit_range.start,
            unit_range.stop,
            traversal_reliability,
            traversal_counts,
            directional_reliability,
            directional_counts,
        )

    run_over_index_blocks(statistics.num_units, process_unit_block)
    return traversal_reliability, traversal_counts, directional_reliability, directional_counts


def compute_reliability_lift_maps(
    reliability_maps: np.ndarray,
    visited_episode_counts: np.ndarray,
) -> np.ndarray:
    """Per-bin reliability minus the unit's visit-weighted overall hit rate."""
    finite = np.isfinite(reliability_maps)
    weights = np.where(finite, visited_episode_counts[None, :, :], 0.0).astype(np.float64)
    weighted_hits = np.where(finite, reliability_maps, 0.0).astype(np.float64) * weights
    total_weights = weights.sum(axis=(1, 2))
    overall_hit_rate = np.zeros(reliability_maps.shape[0], dtype=np.float64)
    has_visits = total_weights > 0
    overall_hit_rate[has_visits] = (
        weighted_hits.sum(axis=(1, 2))[has_visits] / total_weights[has_visits]
    )
    return (reliability_maps - overall_hit_rate[:, None, None].astype(np.float32)).astype(
        np.float32, copy=False
    )


def compute_revisit_activity_metrics(
    representation: np.ndarray,
    position_xy: np.ndarray,
    valid_mask: np.ndarray | None,
    num_bins_x: int,
    num_bins_y: int,
    *,
    smoothing_sigma: float,
    min_occupancy: float,
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
    minimum_visited_episodes: int = 2,
    active_bin_peak_fraction: float = 0.05,
    active_episode_threshold_fraction_of_bin_mean: float = 0.5,
    minimum_episodes_per_half: int = 1,
    unit_chunk_size: int = 8,
    epsilon: float = 1e-6,
    episode_statistics: EpisodeBinStatistics | None = None,
    num_random_splits: int = 20,
    rng_seed: int = 0,
) -> RevisitActivityMetrics:
    """Compute revisit metrics in one pass over episode/bin activity sums."""
    statistics = episode_statistics or prepare_episode_bin_statistics(
        representation,
        position_xy,
        valid_mask,
        num_bins_x=num_bins_x,
        num_bins_y=num_bins_y,
        bounds=bounds,
    )
    if statistics is None:
        empty_maps, empty_visits = _empty_episode_metric_maps(
            num_units=representation.shape[-1],
            num_bins_y=num_bins_y,
            num_bins_x=num_bins_x,
        )
        empty_correlations = np.full((representation.shape[-1],), np.nan, dtype=np.float32)
        return RevisitActivityMetrics(
            bin_consistency_maps=empty_maps,
            bin_coefficient_of_variation_maps=empty_maps.copy(),
            consistency_visit_counts=empty_visits,
            split_half_agreement_maps=empty_maps.copy(),
            split_half_agreement_support_counts=empty_visits.copy(),
            split_half_rate_map_correlation=empty_correlations,
            episode_rate_map_correlation=empty_correlations.copy(),
        )

    bin_consistency_maps = np.full(
        (statistics.num_units, num_bins_y, num_bins_x),
        np.nan,
        dtype=np.float32,
    )
    bin_coefficient_of_variation_maps = np.full_like(bin_consistency_maps, np.nan)
    split_half_agreement_maps = np.full_like(bin_consistency_maps, np.nan)
    episode_rate_map_correlation = np.full((statistics.num_units,), np.nan, dtype=np.float32)

    step_counts = statistics.episode_bin_step_counts.astype(np.float32, copy=False)
    visited_mask_by_episode = step_counts > 0
    (
        even_episode_mask,
        odd_episode_mask,
        safe_even_occupancy,
        safe_odd_occupancy,
        split_half_agreement_support_counts,
        support_mask,
    ) = _split_half_support(
        step_counts,
        num_bins_y=num_bins_y,
        num_bins_x=num_bins_x,
        smoothing_sigma=smoothing_sigma,
        min_occupancy=min_occupancy,
        minimum_episodes_per_half=minimum_episodes_per_half,
    )
    episode_support = _episode_rate_map_correlation_support(
        step_counts,
        num_bins_y=num_bins_y,
        num_bins_x=num_bins_x,
        smoothing_sigma=smoothing_sigma,
        min_occupancy=min_occupancy,
    )
    split_supports = prepare_balanced_split_supports(
        step_counts,
        num_bins_y=num_bins_y,
        num_bins_x=num_bins_x,
        smoothing_sigma=smoothing_sigma,
        min_occupancy=min_occupancy,
        minimum_episodes_per_half=max(int(minimum_episodes_per_half), 1),
        num_random_splits=num_random_splits,
        rng_seed=rng_seed,
    )
    split_correlation_sums = np.zeros((statistics.num_units,), dtype=np.float64)
    split_correlation_counts = np.zeros((statistics.num_units,), dtype=np.int64)

    unit_chunk_bounds = unit_chunk_ranges(statistics.num_units, unit_chunk_size)

    def process_unit_chunks(chunk_indices: range) -> None:
        for chunk_index in chunk_indices:
            start_index, stop_index = unit_chunk_bounds[chunk_index]
            chunk_activity_sums = episode_activity_sums(statistics, start_index, stop_index)
            (
                bin_consistency_maps[start_index:stop_index],
                bin_coefficient_of_variation_maps[start_index:stop_index],
            ) = _compute_bin_consistency_chunk(
                chunk_activity_sums,
                step_counts,
                visited_mask_by_episode,
                num_bins_y=num_bins_y,
                num_bins_x=num_bins_x,
                minimum_visited_episodes=minimum_visited_episodes,
                active_bin_peak_fraction=active_bin_peak_fraction,
                active_episode_threshold_fraction_of_bin_mean=(
                    active_episode_threshold_fraction_of_bin_mean
                ),
                epsilon=epsilon,
            )
            (
                split_half_agreement_maps[start_index:stop_index],
                _even_odd_correlation_chunk,
            ) = _compute_split_half_agreement_chunk(
                chunk_activity_sums[:, even_episode_mask, :].sum(axis=1, dtype=np.float32),
                chunk_activity_sums[:, odd_episode_mask, :].sum(axis=1, dtype=np.float32),
                safe_even_occupancy,
                safe_odd_occupancy,
                support_mask,
                num_bins_y=num_bins_y,
                num_bins_x=num_bins_x,
                smoothing_sigma=smoothing_sigma,
                epsilon=epsilon,
            )
            accumulate_multi_split_correlations(
                chunk_activity_sums,
                split_supports,
                split_correlation_sums[start_index:stop_index],
                split_correlation_counts[start_index:stop_index],
                num_bins_y=num_bins_y,
                num_bins_x=num_bins_x,
                smoothing_sigma=smoothing_sigma,
            )
            if episode_support is not None:
                supported_episode_mask, safe_episode_occupancy, safe_other_occupancy = (
                    episode_support
                )
                episode_rate_map_correlation[start_index:stop_index] = (
                    _compute_episode_rate_map_correlation_chunk(
                        chunk_activity_sums,
                        supported_episode_mask,
                        safe_episode_occupancy,
                        safe_other_occupancy,
                        num_bins_y=num_bins_y,
                        num_bins_x=num_bins_x,
                        smoothing_sigma=smoothing_sigma,
                    )
                )

    run_over_index_blocks(len(unit_chunk_bounds), process_unit_chunks)

    split_half_rate_map_correlation = finalize_multi_split_correlations(
        split_correlation_sums, split_correlation_counts
    )
    visit_counts = statistics.visited_episode_counts.reshape(num_bins_y, num_bins_x).astype(
        np.float32,
        copy=False,
    )
    return RevisitActivityMetrics(
        bin_consistency_maps=bin_consistency_maps,
        bin_coefficient_of_variation_maps=bin_coefficient_of_variation_maps,
        consistency_visit_counts=visit_counts,
        split_half_agreement_maps=split_half_agreement_maps,
        split_half_agreement_support_counts=split_half_agreement_support_counts,
        split_half_rate_map_correlation=split_half_rate_map_correlation,
        episode_rate_map_correlation=episode_rate_map_correlation.astype(np.float32, copy=False),
    )
