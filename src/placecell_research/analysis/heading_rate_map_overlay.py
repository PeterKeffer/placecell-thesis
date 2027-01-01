"""Per-neuron rate maps with heading overlays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numba
import numpy as np

from ..figure_style import CLAY, GRID, MUTED, TEAL
from ..numerics.rate_map_kernels import compute_spatial_bin_assignments, every_step_valid
from ..numerics.work_blocks import run_over_index_blocks
from .base import AnalysisInput, AnalysisResult
from .figures import save_figure
from .helpers import (
    get_or_compute_rate_maps,
    write_csv,
)
from .rate_map_rendering import draw_unit_rate_map
from .world_overlay import (
    WorldOverlay,
    heading_on_map,
    overlay_bounds,
    resolve_world_overlay,
)

_EPS = 1e-9
_TWO_PI = 2.0 * np.pi
_UNITS_PER_ROW = 4


@dataclass(slots=True)
class HeadingRateMapOverlayMetrics:
    heading_bin_rates: np.ndarray
    heading_bin_reliability: np.ndarray
    heading_bin_support: np.ndarray
    heading_bin_occupancy: np.ndarray
    heading_bin_field_occupancy: np.ndarray
    preferred_heading_rad: np.ndarray
    heading_vector_length: np.ndarray
    activation_corridor_deg: np.ndarray
    peak_to_mean: np.ndarray
    heading_support_fraction: np.ndarray


@dataclass(slots=True)
class HeadingRateMapOverlayModule:
    """Render each unit's rate map above its in-field tuning to facing direction."""

    name: str = "heading_rate_map_overlay"
    cost_tier: str = "standard"

    def required_representations(self) -> set[str]:
        return set()

    def run(self, analysis_input: AnalysisInput, output_dir: Path, config: dict) -> AnalysisResult:
        num_units = int(analysis_input.representation.shape[-1])
        if analysis_input.heading is None:
            nan_values = np.full(num_units, np.nan, dtype=np.float32)
            return AnalysisResult(
                metrics={"units_rendered": 0.0},
                per_unit_metrics={
                    "activation_corridor_deg": nan_values.copy(),
                    "heading_peak_to_mean": nan_values.copy(),
                    "heading_vector_length": nan_values.copy(),
                    "heading_support_fraction": nan_values.copy(),
                },
                figures={},
                tables={},
                metadata={"reason": "heading_missing"},
            )

        num_bins_x = int(config["heading_rate_map_overlay_num_bins_x"])
        num_bins_y = int(config["heading_rate_map_overlay_num_bins_y"])
        world_overlay = resolve_world_overlay(
            str(analysis_input.metadata.get("env_id", "")),
            analysis_input.metadata.get("env_kwargs"),
        )
        world_bounds = overlay_bounds(world_overlay) if world_overlay is not None else None
        rate_maps = get_or_compute_rate_maps(
            analysis_input,
            num_bins_x=num_bins_x,
            num_bins_y=num_bins_y,
            smoothing_sigma=float(config["heading_rate_map_overlay_smoothing_sigma"]),
            min_occupancy=float(config["heading_rate_map_overlay_min_occupancy"]),
            bounds=world_bounds,
        )
        overlay = _compute_heading_rate_map_overlay_metrics(
            analysis_input,
            config=config,
            bounds=rate_maps.bounds,
        )

        ranked_units = _rank_units(rate_maps.rate_maps, overlay.activation_corridor_deg)
        top_k = int(config["heading_rate_map_overlay_top_k"])
        ranked_units = ranked_units[:top_k] if top_k > 0 else ranked_units
        module_dir = output_dir / self.name
        figures = _render_pages(
            module_dir,
            analysis_input=analysis_input,
            rate_maps=rate_maps.rate_maps,
            bounds=rate_maps.bounds,
            world_overlay=world_overlay,
            overlay=overlay,
            unit_indices=ranked_units,
            field_threshold_fraction=float(
                config["heading_rate_map_overlay_field_threshold_fraction"]
            ),
            page_size=int(config.get("heading_rate_map_overlay_page_size", 8)),
            render_dpi=int(config["heading_rate_map_overlay_render_dpi"]),
        )
        table_path = _write_table(module_dir, analysis_input, overlay)
        rendered_corridors = overlay.activation_corridor_deg[ranked_units]
        rendered_corridors = rendered_corridors[np.isfinite(rendered_corridors)]
        return AnalysisResult(
            metrics={
                "units_rendered": float(ranked_units.size),
                "median_activation_corridor_deg": float(np.median(rendered_corridors))
                if rendered_corridors.size
                else float("nan"),
            },
            per_unit_metrics={
                "activation_corridor_deg": overlay.activation_corridor_deg,
                "heading_peak_to_mean": overlay.peak_to_mean,
                "heading_vector_length": overlay.heading_vector_length,
                "heading_support_fraction": overlay.heading_support_fraction,
            },
            figures=figures,
            tables={"per_unit_metrics": table_path},
            metadata={
                "heading_rate_map_overlay_num_bins_x": num_bins_x,
                "heading_rate_map_overlay_num_bins_y": num_bins_y,
                "heading_rate_map_overlay_page_size": max(
                    1, int(config.get("heading_rate_map_overlay_page_size", 8))
                ),
            },
        )


@numba.njit(nogil=True)
def _accumulate_heading_overlay_counts(
    codes: np.ndarray,
    combined_bins: np.ndarray,
    active_threshold: float,
    unit_start: int,
    unit_stop: int,
    combined_activity: np.ndarray,
    combined_fired: np.ndarray,
) -> None:
    """Accumulate clipped activity and firing counts per (spatial*heading bin, unit)."""
    num_steps = codes.shape[0]
    for step in range(num_steps):
        bin_index = combined_bins[step]
        for unit in range(unit_start, unit_stop):
            value = codes[step, unit]
            if value > 0.0:
                combined_activity[bin_index, unit] += value
                if value > active_threshold:
                    combined_fired[bin_index, unit] += 1.0
            elif 0.0 > active_threshold:
                combined_fired[bin_index, unit] += 1.0


def _compute_heading_rate_map_overlay_metrics(
    analysis_input: AnalysisInput,
    *,
    config: dict,
    bounds: tuple[tuple[float, float], tuple[float, float]] | None,
) -> HeadingRateMapOverlayMetrics:
    num_units = int(analysis_input.representation.shape[-1])
    num_bins_x = int(config["heading_rate_map_overlay_local_num_bins_x"])
    num_bins_y = int(config["heading_rate_map_overlay_local_num_bins_y"])
    num_heading_bins = int(config.get("heading_rate_map_overlay_num_heading_bins", 36))
    min_heading_occupancy = int(
        config.get("heading_rate_map_overlay_min_occupancy_per_heading_bin", 5)
    )
    empty = _empty_metrics(num_units, num_heading_bins)
    if analysis_input.heading is None:
        return empty

    codes = analysis_input.representation.reshape(-1, num_units)
    positions = analysis_input.position_xy.reshape(-1, 2)
    headings = heading_on_map(
        analysis_input.heading.reshape(-1), analysis_input.metadata.get("env_id")
    )
    if not every_step_valid(analysis_input.valid_mask):
        valid_flat = analysis_input.valid_mask.reshape(-1).astype(bool, copy=False)
        codes, positions, headings = codes[valid_flat], positions[valid_flat], headings[valid_flat]
    if codes.shape[0] == 0:
        return empty

    active_threshold = float(config["heading_rate_map_overlay_active_threshold"])
    field_threshold_fraction = float(config["heading_rate_map_overlay_field_threshold_fraction"])
    heading_bins = (
        np.floor((headings % _TWO_PI) / (_TWO_PI / num_heading_bins)).astype(int)
    ) % num_heading_bins

    spatial_bins, _, _, _ = compute_spatial_bin_assignments(
        positions,
        num_bins_x=num_bins_x,
        num_bins_y=num_bins_y,
        bounds=bounds,
    )
    num_spatial_bins = num_bins_x * num_bins_y
    num_combined = num_spatial_bins * num_heading_bins
    combined_bins = np.ascontiguousarray(
        spatial_bins * num_heading_bins + heading_bins, dtype=np.int64
    )
    combined_occupancy = (
        np.bincount(combined_bins, minlength=num_combined)
        .astype(np.float64)
        .reshape(num_spatial_bins, num_heading_bins)
    )
    combined_activity_flat = np.zeros((num_combined, num_units), dtype=np.float64)
    combined_fired_flat = np.zeros((num_combined, num_units), dtype=np.float64)

    def accumulate_unit_block(unit_range: range) -> None:
        _accumulate_heading_overlay_counts(
            codes,
            combined_bins,
            active_threshold,
            unit_range.start,
            unit_range.stop,
            combined_activity_flat,
            combined_fired_flat,
        )

    run_over_index_blocks(num_units, accumulate_unit_block)
    combined_activity = combined_activity_flat.reshape(
        num_spatial_bins, num_heading_bins, num_units
    )
    combined_fired = combined_fired_flat.reshape(num_spatial_bins, num_heading_bins, num_units)
    spatial_occupancy = combined_occupancy.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        spatial_mean = combined_activity.sum(axis=1) / spatial_occupancy[:, None]
    occupied = spatial_occupancy > 0.0
    peak_per_unit = np.nanmax(
        np.where(occupied[:, None] & np.isfinite(spatial_mean), spatial_mean, -np.inf), axis=0
    )
    safe_peak = np.where(peak_per_unit > _EPS, peak_per_unit, np.inf)
    field_mask = (
        occupied[:, None]
        & np.isfinite(spatial_mean)
        & (spatial_mean >= field_threshold_fraction * safe_peak[None, :])
    ).astype(np.float64)

    global_heading_occupancy = np.bincount(heading_bins, minlength=num_heading_bins).astype(
        np.float64
    )

    infield_occupancy = field_mask.T @ combined_occupancy
    infield_activity = np.einsum("su,shu->uh", field_mask, combined_activity)
    infield_fired = np.einsum("su,shu->uh", field_mask, combined_fired)
    del combined_activity
    del combined_fired
    with np.errstate(divide="ignore", invalid="ignore"):
        infield_rates = np.where(
            infield_occupancy > 0.0, infield_activity / infield_occupancy, np.nan
        )
        infield_reliability = np.where(
            infield_occupancy > 0.0, infield_fired / infield_occupancy, np.nan
        )

    heading_centers = (
        (np.arange(num_heading_bins, dtype=np.float64) + 0.5) * _TWO_PI / num_heading_bins
    )
    heading_vectors = np.exp(1j * heading_centers)
    sampled_heading = infield_occupancy >= float(min_heading_occupancy)
    out = empty
    out.heading_bin_rates[:] = infield_rates.astype(np.float32, copy=False)
    out.heading_bin_reliability[:] = infield_reliability.astype(np.float32, copy=False)
    out.heading_bin_support[:] = sampled_heading.astype(np.float32, copy=False)
    out.heading_bin_occupancy[:] = global_heading_occupancy.astype(np.float32, copy=False)
    out.heading_bin_field_occupancy[:] = infield_occupancy.astype(np.float32, copy=False)

    for unit_index in range(num_units):
        valid_heading = sampled_heading[unit_index] & np.isfinite(infield_rates[unit_index])
        unit_curve = infield_rates[unit_index]
        valid_values = unit_curve[valid_heading]
        if valid_values.size == 0:
            continue
        total_value = float(valid_values.sum())
        peak_value = float(valid_values.max())
        mean_value = float(valid_values.mean())
        if total_value <= _EPS or peak_value <= _EPS or mean_value <= _EPS:
            continue
        vector = np.sum(unit_curve[valid_heading] * heading_vectors[valid_heading]) / total_value
        peak_bin = int(np.nanargmax(np.where(valid_heading, unit_curve, np.nan)))
        out.preferred_heading_rad[unit_index] = float(np.angle(vector))
        out.heading_vector_length[unit_index] = float(abs(vector))
        out.activation_corridor_deg[unit_index] = float(
            _circular_true_run_length(valid_heading & (unit_curve >= 0.5 * peak_value), peak_bin)
            * 360.0
            / num_heading_bins
        )
        out.peak_to_mean[unit_index] = float(peak_value / mean_value)
        out.heading_support_fraction[unit_index] = float(
            np.count_nonzero(valid_heading) / num_heading_bins
        )
    return out


def _empty_metrics(num_units: int, num_heading_bins: int) -> HeadingRateMapOverlayMetrics:
    nan_units = np.full(num_units, np.nan, dtype=np.float32)
    return HeadingRateMapOverlayMetrics(
        heading_bin_rates=np.full((num_units, num_heading_bins), np.nan, dtype=np.float32),
        heading_bin_reliability=np.full((num_units, num_heading_bins), np.nan, dtype=np.float32),
        heading_bin_support=np.zeros((num_units, num_heading_bins), dtype=np.float32),
        heading_bin_occupancy=np.zeros(num_heading_bins, dtype=np.float32),
        heading_bin_field_occupancy=np.zeros((num_units, num_heading_bins), dtype=np.float32),
        preferred_heading_rad=nan_units.copy(),
        heading_vector_length=nan_units.copy(),
        activation_corridor_deg=nan_units.copy(),
        peak_to_mean=nan_units.copy(),
        heading_support_fraction=nan_units.copy(),
    )


def _render_pages(
    output_dir: Path,
    *,
    analysis_input: AnalysisInput,
    rate_maps: np.ndarray,
    bounds: tuple[tuple[float, float], tuple[float, float]],
    world_overlay: WorldOverlay | None,
    overlay: HeadingRateMapOverlayMetrics,
    unit_indices: np.ndarray,
    field_threshold_fraction: float,
    page_size: int,
    render_dpi: int,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures: dict[str, Path] = {}
    page_size = max(1, int(page_size))
    for page_index, start in enumerate(range(0, unit_indices.size, page_size)):
        page_units = unit_indices[start : start + page_size]
        rows = int(np.ceil(len(page_units) / _UNITS_PER_ROW))
        figure = plt.figure(figsize=(12.0, 0.8 + 5.4 * rows), constrained_layout=True)
        figure.suptitle(
            f"Where each unit responds, and facing which way: "
            f"{analysis_input.source_name.replace('_', ' ').replace('.', ' ')} "
            f"({analysis_input.split_name})\n",
            fontsize=13,
        )
        figure.supxlabel(
            f"Maps: activity relative to the unit's peak, outlined at "
            f"{100.0 * field_threshold_fraction:.0f}% of it. "
            "Circles: mean activity inside the outline per facing direction, relative to the best "
            "one;\ngaps were sampled too rarely. Red bar: preferred direction, reaching the rim "
            "at strength 1.",
            fontsize=8.5,
            color=MUTED,
        )
        grid = figure.add_gridspec(2 * rows, _UNITS_PER_ROW, height_ratios=[1.45, 1.0] * rows)
        for position, unit_index in enumerate(page_units.astype(int, copy=False)):
            row, column = divmod(position, _UNITS_PER_ROW)
            map_axis = figure.add_subplot(grid[2 * row, column])
            draw_unit_rate_map(
                map_axis, rate_maps[unit_index], bounds=bounds, world_overlay=world_overlay
            )
            _draw_field_outline(
                map_axis, rate_maps[unit_index], bounds, threshold_fraction=field_threshold_fraction
            )
            map_axis.set_title(f"Unit {unit_index}", fontsize=10, loc="left", fontweight="bold")
            _draw_heading_tuning(
                figure.add_subplot(grid[2 * row + 1, column], projection="polar"),
                unit_index,
                overlay,
                y_down=world_overlay is not None and world_overlay.y_down,
            )
        path = (
            output_dir / f"heading_rate_map_overlay__{analysis_input.source_name}"
            f"__{analysis_input.split_name}__{start}_{start + len(page_units)}.png"
        )
        save_figure(figure, path, dpi=render_dpi)
        plt.close(figure)
        figures[f"heading_rate_map_overlay_page_{page_index}"] = path
    return figures


def _draw_heading_tuning(
    axis: plt.PolarAxes,
    unit_index: int,
    overlay: HeadingRateMapOverlayMetrics,
    *,
    y_down: bool,
) -> None:
    """In-field activity per facing direction, oriented like the map above it."""
    normalized_rates, valid = _normalized_heading_rates(overlay, unit_index)
    bin_indices = np.arange(normalized_rates.size + 1)
    angles = (bin_indices + 0.5) * _TWO_PI / normalized_rates.size
    closed_rates = np.where(valid, normalized_rates, np.nan)[bin_indices % normalized_rates.size]
    axis.fill_between(
        angles, 0.0, closed_rates, where=np.isfinite(closed_rates), color=TEAL, alpha=0.25, lw=0
    )
    axis.plot(angles, closed_rates, color=TEAL, linewidth=1.8)
    if _has_preferred_heading(overlay, unit_index):
        preferred = overlay.preferred_heading_rad[unit_index]
        axis.plot(
            [preferred, preferred],
            [0.0, overlay.heading_vector_length[unit_index]],
            color=CLAY,
            linewidth=2.8,
            solid_capstyle="round",
        )
    axis.set_theta_direction(-1 if y_down else 1)
    axis.set_ylim(0.0, 1.0)
    axis.set_yticks([0.5, 1.0], [])
    axis.set_xticks(
        np.arange(4) * np.pi / 2.0, ["E", "S", "W", "N"] if y_down else ["E", "N", "W", "S"]
    )
    axis.tick_params(labelsize=8, labelcolor=MUTED, pad=-2)
    axis.grid(color=GRID, linewidth=0.7)
    axis.spines["polar"].set_visible(False)
    axis.set_xlabel(
        f"corridor {_fmt_deg(overlay.activation_corridor_deg[unit_index])}"
        f"  ·  strength {_fmt(overlay.heading_vector_length[unit_index])}"
        f"  ·  sampled {_fmt_pct(overlay.heading_support_fraction[unit_index])}",
        fontsize=8,
        color=MUTED,
    )


def _draw_field_outline(
    axis: plt.Axes,
    rate_map: np.ndarray,
    bounds: tuple[tuple[float, float], tuple[float, float]],
    *,
    threshold_fraction: float,
) -> None:
    values = np.nan_to_num(rate_map, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(values.max())
    if peak <= _EPS:
        return
    (x_low, x_high), (y_low, y_high) = bounds
    num_bins_y, num_bins_x = values.shape
    axis.contour(
        x_low + (np.arange(num_bins_x) + 0.5) * (x_high - x_low) / num_bins_x,
        y_low + (np.arange(num_bins_y) + 0.5) * (y_high - y_low) / num_bins_y,
        values,
        levels=[threshold_fraction * peak],
        colors=CLAY,
        linewidths=0.9,
        zorder=3,
    )


def _rank_units(rate_maps: np.ndarray, activation_corridor_deg: np.ndarray) -> np.ndarray:
    peaks = (
        np.nan_to_num(rate_maps, nan=0.0, posinf=0.0, neginf=0.0)
        .reshape(rate_maps.shape[0], -1)
        .max(axis=1)
    )
    return np.argsort(peaks * np.isfinite(activation_corridor_deg), kind="stable")[::-1].astype(
        np.int64
    )


def _has_preferred_heading(overlay: HeadingRateMapOverlayMetrics, unit_index: int) -> bool:
    vector_length = float(overlay.heading_vector_length[unit_index])
    return bool(np.isfinite(vector_length) and vector_length >= 0.05)


def _normalized_heading_rates(
    overlay: HeadingRateMapOverlayMetrics,
    unit_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    rates = np.nan_to_num(overlay.heading_bin_rates[unit_index], nan=0.0, posinf=0.0, neginf=0.0)
    valid = np.isfinite(overlay.heading_bin_rates[unit_index]) & (
        overlay.heading_bin_support[unit_index] > 0.0
    )
    normalized = np.zeros_like(rates, dtype=np.float64)
    if np.any(valid):
        peak = float(rates[valid].max())
        if peak > _EPS:
            normalized = rates.astype(np.float64, copy=False) / peak
    return normalized, valid


def _circular_true_run_length(mask: np.ndarray, index: int) -> int:
    if not bool(mask[index]):
        return 0
    length = 1
    for direction in (-1, 1):
        cursor = (index + direction) % mask.size
        while cursor != index and bool(mask[cursor]):
            length += 1
            cursor = (cursor + direction) % mask.size
    return min(length, int(mask.size))


def _write_table(
    output_dir: Path, analysis_input: AnalysisInput, overlay: HeadingRateMapOverlayMetrics
) -> Path:
    rows = [
        [
            unit_index,
            float(overlay.activation_corridor_deg[unit_index]),
            float(overlay.peak_to_mean[unit_index]),
            float(overlay.heading_vector_length[unit_index]),
            float(overlay.heading_support_fraction[unit_index]),
            float(overlay.preferred_heading_rad[unit_index]),
        ]
        for unit_index in range(overlay.activation_corridor_deg.shape[0])
    ]
    return write_csv(
        output_dir / f"heading_rate_map_overlay_per_unit__{analysis_input.source_name}"
        f"__{analysis_input.split_name}.csv",
        [
            "unit_index",
            "activation_corridor_deg",
            "heading_peak_to_mean",
            "heading_vector_length",
            "heading_support_fraction",
            "preferred_heading_rad",
        ],
        rows,
    )


def _fmt(value: float) -> str:
    return "n/a" if not np.isfinite(value) else f"{float(value):.2f}"


def _fmt_deg(value: float) -> str:
    return "n/a" if not np.isfinite(value) else f"{float(value):.0f} deg"


def _fmt_pct(value: float) -> str:
    return "n/a" if not np.isfinite(value) else f"{100.0 * float(value):.0f}%"
