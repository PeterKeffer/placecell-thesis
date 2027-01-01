"""Every walk near a place field, drawn in the unit's own activity."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from scipy import ndimage

from ..figure_style import ACTIVITY_COLORMAP, CLAY, INK, MUTED
from ..numerics.rate_map_kernels import RateMapComputation
from .base import AnalysisInput, AnalysisResult
from .figures import save_figure
from .helpers import get_or_compute_rate_maps
from .world_overlay import (
    WorldOverlay,
    draw_world_segments_on_axis,
    finalize_arena_axis,
    overlay_bounds,
    resolve_world_overlay,
)

_FIELD_PEAK_FRACTION = 0.5
_COMPACT_FIELD_SHARE = (0.003, 0.06)
_WINDOW_FRACTION = 0.21
_COLUMNS = 4


@dataclass(slots=True)
class FieldCrossingsModule:
    """Show the single passes that a unit's averaged rate map is made of."""

    name: str = "field_crossings"
    cost_tier: str = "standard"

    def required_representations(self) -> set[str]:
        return set()

    def run(self, analysis_input: AnalysisInput, output_dir: Path, config: dict) -> AnalysisResult:
        world_overlay = resolve_world_overlay(
            str(analysis_input.metadata.get("env_id", "")),
            analysis_input.metadata.get("env_kwargs"),
        )
        rate_maps = get_or_compute_rate_maps(
            analysis_input,
            num_bins_x=int(config["num_bins_x"]),
            num_bins_y=int(config["num_bins_y"]),
            smoothing_sigma=float(config["smoothing_sigma"]),
            min_occupancy=float(config["min_occupancy"]),
            bounds=overlay_bounds(world_overlay) if world_overlay is not None else None,
        )
        main_fields = _main_field_masks(rate_maps.rate_maps)
        outside_fraction = _activity_outside_field(rate_maps, main_fields)
        floor_share = main_fields.sum(axis=(1, 2)) / np.isfinite(rate_maps.rate_maps[0]).sum()
        candidates = np.flatnonzero(
            (floor_share >= _COMPACT_FIELD_SHARE[0]) & (floor_share <= _COMPACT_FIELD_SHARE[1])
        )
        metrics = {
            "compact_field_unit_count": float(candidates.size),
            "median_activity_outside_main_field": float(np.median(outside_fraction[candidates]))
            if candidates.size
            else float("nan"),
        }
        per_unit_metrics = {"activity_outside_main_field": outside_fraction}
        if candidates.size == 0:
            return AnalysisResult(
                metrics=metrics,
                per_unit_metrics=per_unit_metrics,
                figures={},
                tables={},
                metadata={"reason": "no_unit_with_a_compact_main_field"},
            )

        centers = _field_centers(rate_maps, main_fields)
        shown = _spread_over_arena(
            candidates, centers, count=int(config["field_crossings_num_units"])
        )
        path = (
            output_dir
            / self.name
            / f"field_crossings__{analysis_input.source_name}__{analysis_input.split_name}.png"
        )
        _render_crossings(
            path,
            analysis_input=analysis_input,
            rate_maps=rate_maps,
            centers=centers,
            shown_units=shown,
            candidate_count=int(candidates.size),
            outside_fraction=outside_fraction,
            world_overlay=world_overlay,
            render_dpi=int(config["render_dpi"]),
        )
        return AnalysisResult(
            metrics=metrics,
            per_unit_metrics=per_unit_metrics,
            figures={"field_crossings": path},
            tables={},
            metadata={"shown_units": shown.tolist()},
        )


def _main_field_masks(rate_maps: np.ndarray) -> np.ndarray:
    """[units, y, x] the connected patch around each unit's peak, down to half of the peak."""
    masks = np.zeros(rate_maps.shape, dtype=bool)
    for mask, rate_map in zip(masks, np.nan_to_num(rate_maps, nan=0.0), strict=True):
        peak = float(rate_map.max())
        if peak <= 1e-8:
            continue
        labels, _ = ndimage.label(rate_map >= _FIELD_PEAK_FRACTION * peak)
        mask[:] = labels == labels[np.unravel_index(np.argmax(rate_map), rate_map.shape)]
    return masks


def _activity_outside_field(rate_maps: RateMapComputation, main_fields: np.ndarray) -> np.ndarray:
    """Share of each unit's total activity that falls outside its main field."""
    activity = np.clip(np.nan_to_num(rate_maps.rate_maps, nan=0.0), 0.0, None)
    activity = activity * rate_maps.occupancy
    total = activity.sum(axis=(1, 2))
    inside = np.where(main_fields, activity, 0.0).sum(axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 1e-8, 1.0 - inside / total, np.nan).astype(np.float32)


def _bin_centers(bounds: tuple[float, float], num_bins: int) -> np.ndarray:
    return bounds[0] + (np.arange(num_bins) + 0.5) * (bounds[1] - bounds[0]) / num_bins


def _field_centers(rate_maps: RateMapComputation, main_fields: np.ndarray) -> np.ndarray:
    """[units, 2] activity-weighted field centres; NaN for units without a field."""
    mass = np.where(main_fields, np.nan_to_num(rate_maps.rate_maps, nan=0.0), 0.0)
    _, num_bins_y, num_bins_x = mass.shape
    x_bounds, y_bounds = rate_maps.bounds
    with np.errstate(divide="ignore", invalid="ignore"):
        return (
            np.stack(
                [
                    mass.sum(axis=1) @ _bin_centers(x_bounds, num_bins_x),
                    mass.sum(axis=2) @ _bin_centers(y_bounds, num_bins_y),
                ],
                axis=1,
            )
            / mass.sum(axis=(1, 2))[:, None]
        )


def _spread_over_arena(candidates: np.ndarray, centers: np.ndarray, *, count: int) -> np.ndarray:
    """Start at the most central field, then keep adding the one furthest from those taken."""
    candidate_centers = centers[candidates]
    middle = np.median(candidate_centers, axis=0)
    chosen = [int(np.argmin(np.linalg.norm(candidate_centers - middle, axis=1)))]
    gap = np.linalg.norm(candidate_centers - candidate_centers[chosen[0]], axis=1)
    while len(chosen) < min(count, candidates.size):
        gap[chosen[-1]] = -1.0
        chosen.append(int(np.argmax(gap)))
        gap = np.minimum(
            gap, np.linalg.norm(candidate_centers - candidate_centers[chosen[-1]], axis=1)
        )
    return np.sort(candidates[chosen])


def _path_segments(analysis_input: AnalysisInput) -> tuple[np.ndarray, np.ndarray]:
    """Moving steps as [segments, 2 endpoints, xy], plus the flat index of the step they leave."""
    position = analysis_input.position_xy
    valid = analysis_input.valid_mask.astype(bool, copy=False)
    moved = np.any(position[:, 1:] != position[:, :-1], axis=-1)
    episode, step = np.nonzero(valid[:, :-1] & valid[:, 1:] & moved)
    segments = np.stack([position[episode, step], position[episode, step + 1]], axis=1)
    return segments, episode * position.shape[1] + step


def _render_crossings(
    path: Path,
    *,
    analysis_input: AnalysisInput,
    rate_maps: RateMapComputation,
    centers: np.ndarray,
    shown_units: np.ndarray,
    candidate_count: int,
    outside_fraction: np.ndarray,
    world_overlay: WorldOverlay | None,
    render_dpi: int,
) -> None:
    segments, leaving_step = _path_segments(analysis_input)
    flat_codes = analysis_input.representation.reshape(-1, analysis_input.representation.shape[-1])
    bounds = np.asarray(rate_maps.bounds)
    half_width = 0.5 * min(
        _WINDOW_FRACTION * float(np.ptp(bounds, axis=1).max()), float(np.ptp(bounds, axis=1).min())
    )
    num_bins_y, num_bins_x = rate_maps.rate_maps.shape[1:]
    colormap = plt.get_cmap(ACTIVITY_COLORMAP)

    rows = int(np.ceil(shown_units.size / _COLUMNS))
    figure, axes = plt.subplots(
        rows, _COLUMNS, figsize=(12.0, 1.5 + 3.3 * rows), squeeze=False, constrained_layout=True
    )
    for axis in axes.flat[shown_units.size :]:
        axis.axis("off")
    for axis, unit in zip(axes.flat, shown_units, strict=False):
        middle = np.clip(centers[unit], bounds[:, 0] + half_width, bounds[:, 1] - half_width)
        near = np.all(np.abs(segments[:, 0] - middle) < 1.1 * half_width, axis=1)
        activity = np.clip(flat_codes[leaving_step[near], unit], 0.0, None)
        responding = activity[activity > 0.0]
        scale = float(np.quantile(responding, 0.95)) if responding.size else 1.0
        strength = np.clip(activity / scale, 0.0, 1.0)
        weakest_first = np.argsort(strength, kind="stable")
        axis.add_collection(
            LineCollection(
                segments[near][weakest_first],
                colors=colormap(0.12 + 0.88 * strength[weakest_first]),
                linewidths=0.35 + 1.5 * strength[weakest_first],
                capstyle="round",
                rasterized=True,
            )
        )
        rate_map = np.nan_to_num(rate_maps.rate_maps[unit], nan=0.0)
        axis.contour(
            _bin_centers(rate_maps.bounds[0], num_bins_x),
            _bin_centers(rate_maps.bounds[1], num_bins_y),
            rate_map,
            [_FIELD_PEAK_FRACTION * rate_map.max()],
            colors=CLAY,
            linewidths=1.5,
        )
        if world_overlay is not None:
            draw_world_segments_on_axis(
                axis, world_overlay.segments, line_color=INK, line_width=2.0, alpha=1.0
            )
        finalize_arena_axis(
            axis,
            x_bounds=(middle[0] - half_width, middle[0] + half_width),
            y_bounds=(middle[1] - half_width, middle[1] + half_width),
            world_overlay=world_overlay,
        )
        axis.set_xticks([])
        axis.set_yticks([])
        axis.spines[:].set_visible(False)
        axis.set_title(f"Unit {unit}", fontsize=10, loc="left")
        axis.set_xlabel(
            f"{100.0 * outside_fraction[unit]:.0f}% of its activity outside the main field",
            fontsize=8,
            color=MUTED,
        )
    colorbar = figure.colorbar(
        plt.cm.ScalarMappable(cmap=ACTIVITY_COLORMAP), ax=axes, shrink=0.45, aspect=25, pad=0.02
    )
    colorbar.set_ticks([0.0, 1.0], labels=["silent", "strong"])
    colorbar.outline.set_visible(False)
    figure.suptitle(
        "Every walk near a field, drawn in the unit's own activity: "
        f"{analysis_input.source_name.replace('_', ' ').replace('.', ' ')} "
        f"({analysis_input.split_name})\n",
        fontsize=13,
    )
    figure.supxlabel(
        f"{shown_units.size} of {candidate_count} units with a compact main field, picked to "
        f"cover the arena. Each window is {2.0 * half_width:.3g} world units wide.\n"
        "Strong: the 95th percentile of the unit's responses in the window. "
        "Red outline: half of the peak in the averaged rate map.",
        fontsize=8.5,
        color=MUTED,
    )
    save_figure(figure, path, dpi=render_dpi)
    plt.close(figure)
