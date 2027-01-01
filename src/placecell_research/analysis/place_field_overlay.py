"""Replay of one episode: the active units' fields on the map beside their activity over time."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from ..figure_style import ACTIVITY_COLORMAP, CLAY, INK, MUTED
from .base import AnalysisInput, AnalysisResult
from .episode_dynamics import select_episode_index
from .figures import figure_to_rgb_array, save_gif
from .helpers import get_or_compute_rate_maps
from .world_overlay import (
    WorldOverlay,
    draw_world_segments_on_axis,
    finalize_arena_axis,
    heading_on_map,
    overlay_bounds,
    resolve_world_overlay,
)

logger = logging.getLogger(__name__)


def _kwinners_k_from_fraction(num_units: int, k_fraction: float | None) -> int:
    """Top-k count for a fraction, mirroring KWinnersSparsifier; 0 means disabled."""
    if k_fraction is None or float(k_fraction) <= 0.0:
        return 0
    return max(1, int(round(int(num_units) * float(k_fraction))))


def _active_unit_indices(
    step_activation: np.ndarray,
    *,
    threshold: float,
    max_cells: int,
    kwinners_k: int = 0,
) -> tuple[np.ndarray, int]:
    """Return active-unit indices (strongest first) and how many were dropped."""
    activation = np.asarray(step_activation)
    active = np.flatnonzero(activation > float(threshold))
    if active.size == 0:
        return active.astype(np.int64), 0
    descending_order = np.argsort(activation[active], kind="stable")[::-1]
    ordered = active[descending_order]
    limit = int(kwinners_k) if int(kwinners_k) > 0 else int(max_cells)
    dropped = 0
    if limit > 0 and ordered.size > limit:
        dropped = int(ordered.size - limit)
        ordered = ordered[:limit]
    return ordered.astype(np.int64), dropped


def _normalize_fields(rate_maps: np.ndarray) -> np.ndarray:
    """Self-normalize each unit's rate map to its own peak; NaN and negatives become 0."""
    fields = np.nan_to_num(np.asarray(rate_maps, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    fields = np.clip(fields, 0.0, None)
    peaks = fields.reshape(fields.shape[0], -1).max(axis=1)
    safe_peaks = np.where(peaks > 1e-12, peaks, 1.0).astype(np.float32)
    return (fields / safe_peaks[:, None, None]).astype(np.float32)


def _weighted_field_map(normalized_fields: np.ndarray, activity: np.ndarray) -> np.ndarray:
    """Activity-weighted sum of the fields, relative to its own peak."""
    combined = np.tensordot(activity, normalized_fields, axes=1)
    return combined / max(float(combined.max()), 1e-12)


def _activity_raster(episode_activity: np.ndarray, shown_units: np.ndarray) -> np.ndarray:
    """[units, steps] activity relative to each unit's peak, ordered by when the unit is active."""
    activity = np.clip(episode_activity[:, shown_units], 0.0, None).T
    relative = activity / np.maximum(activity.max(axis=1, keepdims=True), 1e-12)
    mean_step = relative @ np.arange(relative.shape[1]) / np.maximum(relative.sum(axis=1), 1e-12)
    return relative[np.argsort(mean_step, kind="stable")]


def _frame_step_indices(episode_length: int, max_frames: int) -> np.ndarray:
    """Pick step indices to render, striding long episodes while keeping both endpoints."""
    if episode_length <= 0:
        return np.zeros(0, dtype=np.int64)
    if max_frames is None or int(max_frames) <= 0 or episode_length <= int(max_frames):
        return np.arange(episode_length, dtype=np.int64)
    sampled = np.linspace(0, episode_length - 1, num=int(max_frames))
    return np.unique(np.round(sampled).astype(np.int64))


class _OverlayFrameRenderer:
    """Persistent figure reused across all frames of one place-field overlay GIF."""

    def __init__(
        self,
        *,
        visited: np.ndarray,
        raster: np.ndarray,
        extent: tuple[float, float, float, float],
        positions: np.ndarray,
        headings: np.ndarray | None,
        world_overlay: WorldOverlay | None,
        source_name: str,
        split_name: str,
    ) -> None:
        self.visited = visited
        self.positions = positions
        self.headings = headings
        self.total_steps = len(positions)
        self.heading_length = 0.05 * max(extent[1] - extent[0], extent[3] - extent[2])
        self.figure = plt.figure(figsize=(10.4, 6.2))
        self.figure.suptitle(
            f"{source_name.replace('_', ' ').replace('.', ' ')} ({split_name}): "
            "one episode as the code sees it",
            x=0.03,
            y=0.975,
            ha="left",
            fontsize=13,
        )

        map_axis = self.figure.add_axes((0.03, 0.05, 0.42, 0.78))
        self.image = map_axis.imshow(
            np.ma.masked_all(visited.shape),
            origin="lower",
            extent=extent,
            cmap=ACTIVITY_COLORMAP,
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
            zorder=1,
        )
        if world_overlay is not None:
            draw_world_segments_on_axis(map_axis, world_overlay.segments, line_color=INK)
        (self.trail_line,) = map_axis.plot([], [], color=MUTED, linewidth=1.0, alpha=0.8, zorder=7)
        (self.heading_line,) = map_axis.plot(
            [], [], color=CLAY, linewidth=2.6, solid_capstyle="round", zorder=8
        )
        (self.marker,) = map_axis.plot(
            [], [], "o", color=CLAY, markersize=8, markeredgecolor="white", zorder=9
        )
        finalize_arena_axis(
            map_axis,
            x_bounds=(extent[0], extent[1]),
            y_bounds=(extent[2], extent[3]),
            world_overlay=world_overlay,
        )
        map_axis.axis("off")
        self.map_title = map_axis.set_title("", fontsize=10, loc="left", color=MUTED)

        raster_axis = self.figure.add_axes((0.52, 0.12, 0.45, 0.71))
        raster_axis.imshow(
            raster,
            aspect="auto",
            cmap=ACTIVITY_COLORMAP,
            vmin=0.0,
            vmax=1.0,
            extent=(0.0, self.total_steps, len(raster), 0.0),
        )
        self.future_cover = raster_axis.add_patch(
            Rectangle((0.0, 0.0), self.total_steps, len(raster), facecolor="white", zorder=2)
        )
        self.now_line = raster_axis.axvline(0.0, color=CLAY, linewidth=1.3, zorder=3)
        raster_axis.set_yticks([])
        raster_axis.spines[:].set_visible(False)
        raster_axis.set_xlabel("step in the episode")
        raster_axis.set_ylabel(f"{len(raster)} units, ordered by when they are active")
        raster_axis.set_title(
            "Activity relative to each unit's peak", fontsize=10, loc="left", color=MUTED
        )

    def render(self, *, field_map: np.ndarray, current_index: int, active_count: int) -> np.ndarray:
        self.image.set_data(np.ma.masked_where(~self.visited, field_map))
        self.trail_line.set_data(*self.positions[: current_index + 1].T)
        x, y = self.positions[current_index]
        self.marker.set_data([x], [y])
        if self.headings is not None:
            heading = float(self.headings[current_index])
            self.heading_line.set_data(
                [x, x + self.heading_length * np.cos(heading)],
                [y, y + self.heading_length * np.sin(heading)],
            )
        self.map_title.set_text(
            f"Fields of the {active_count} active units, weighted by activity  ·  "
            f"step {current_index + 1}/{self.total_steps}"
        )
        self.future_cover.set_x(current_index + 1)
        self.now_line.set_xdata([current_index + 1] * 2)
        return figure_to_rgb_array(self.figure, close=False)

    def close(self) -> None:
        plt.close(self.figure)


@dataclass(slots=True)
class PlaceFieldOverlayModule:
    """Animate one episode: active units' fields on the map, their activity over time beside it."""

    name: str = "place_field_overlay"
    cost_tier: str = "standard"

    def required_representations(self) -> set[str]:
        return set()

    def run(self, analysis_input: AnalysisInput, output_dir: Path, config: dict) -> AnalysisResult:
        num_bins_x = int(config.get("num_bins_x", 60))
        num_bins_y = int(config.get("num_bins_y", 60))
        smoothing_sigma = float(config.get("smoothing_sigma", 0.3))
        min_occupancy = float(config.get("min_occupancy", 1e-6))
        active_threshold = float(config.get("place_field_overlay_active_threshold", 0.0))
        requested_max_cells = int(config["place_field_overlay_max_cells"])
        max_frames = int(config.get("place_field_overlay_max_frames", 240))
        frame_duration = float(config["place_field_overlay_frame_duration"])

        env_id = str(analysis_input.metadata.get("env_id", ""))
        world_overlay = resolve_world_overlay(env_id, analysis_input.metadata.get("env_kwargs"))
        world_bounds = overlay_bounds(world_overlay) if world_overlay is not None else None

        rate_map_result = get_or_compute_rate_maps(
            analysis_input,
            num_bins_x=num_bins_x,
            num_bins_y=num_bins_y,
            smoothing_sigma=smoothing_sigma,
            min_occupancy=min_occupancy,
            bounds=world_bounds,
        )
        normalized_fields = _normalize_fields(rate_map_result.rate_maps)
        (x_bounds, y_bounds) = rate_map_result.bounds
        extent = (x_bounds[0], x_bounds[1], y_bounds[0], y_bounds[1])

        effective_max_cells = max(0, requested_max_cells)
        num_units = int(analysis_input.representation.shape[-1])
        raw_kwinners_fraction = config.get("place_field_overlay_kwinners_k_fraction")
        kwinners_k = _kwinners_k_from_fraction(
            num_units,
            None if raw_kwinners_fraction in {None, ""} else float(raw_kwinners_fraction),
        )
        active_selection_limit = kwinners_k if kwinners_k > 0 else effective_max_cells

        random_seed = config.get("example_episode_random_seed")
        episode_index = select_episode_index(
            analysis_input.valid_mask,
            requested_episode_index=int(config.get("example_episode_index", -1)),
            random_seed=None if random_seed in {None, ""} else int(random_seed),
        )
        episode_length = int(analysis_input.valid_mask[episode_index].sum())
        episode_representation = analysis_input.representation[episode_index, :episode_length]
        positions = analysis_input.position_xy[episode_index, :episode_length]
        headings = (
            None
            if analysis_input.heading is None
            else heading_on_map(analysis_input.heading[episode_index, :episode_length], env_id)
        )

        frame_steps = _frame_step_indices(episode_length, max_frames)
        active_units_per_frame: list[np.ndarray] = []
        dropped_cell_count = 0
        for step in frame_steps:
            active_units, dropped = _active_unit_indices(
                episode_representation[int(step)],
                threshold=active_threshold,
                max_cells=effective_max_cells,
                kwinners_k=kwinners_k,
            )
            active_units_per_frame.append(active_units)
            dropped_cell_count += dropped
        max_active_cells = max(active_units.size for active_units in active_units_per_frame)

        renderer = _OverlayFrameRenderer(
            visited=np.isfinite(rate_map_result.rate_maps).any(axis=0),
            raster=_activity_raster(
                episode_representation, np.unique(np.concatenate(active_units_per_frame))
            ),
            extent=extent,
            positions=positions,
            headings=headings,
            world_overlay=world_overlay,
            source_name=analysis_input.source_name,
            split_name=analysis_input.split_name,
        )
        try:
            frames = [
                renderer.render(
                    field_map=_weighted_field_map(
                        normalized_fields[active_units],
                        episode_representation[int(step), active_units],
                    ),
                    current_index=int(step),
                    active_count=int(active_units.size),
                )
                for step, active_units in zip(frame_steps, active_units_per_frame, strict=True)
            ]
        finally:
            renderer.close()

        if dropped_cell_count > 0 and kwinners_k > 0:
            logger.info(
                "place_field_overlay applied k-winners display (k=%d) for %s; showing the top %d "
                "active cells per frame (%d weaker activations excluded across %d frames).",
                kwinners_k,
                analysis_input.source_name,
                kwinners_k,
                dropped_cell_count,
                len(frame_steps),
            )
        elif dropped_cell_count > 0:
            logger.warning(
                "place_field_overlay capped active cells to %d/frame for %s; dropped %d "
                "weakest cell-activations across %d frames.",
                effective_max_cells,
                analysis_input.source_name,
                dropped_cell_count,
                len(frame_steps),
            )

        module_dir = output_dir / self.name
        gif_path = (
            module_dir
            / f"place_field_overlay__{analysis_input.source_name}__{analysis_input.split_name}.gif"
        )
        save_gif(gif_path, frames, duration=frame_duration)

        return AnalysisResult(
            metrics={
                "selected_episode_index": float(episode_index),
                "selected_episode_length": float(episode_length),
                "frames_rendered": float(len(frame_steps)),
                "max_active_cells_in_frame": float(max_active_cells),
                "dropped_cell_count": float(dropped_cell_count),
                "active_selection_k": float(active_selection_limit),
            },
            per_unit_metrics={},
            figures={"place_field_overlay_gif": gif_path},
            tables={},
            metadata={
                "active_threshold": active_threshold,
                "max_cells_per_frame": effective_max_cells,
                "active_selection_mode": "kwinners" if kwinners_k > 0 else "threshold",
                "kwinners_k": kwinners_k,
                "env_id": env_id,
            },
        )
