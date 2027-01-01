"""How finely the population code resolves position, and in which direction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import EllipseCollection
from matplotlib.colors import Normalize
from scipy import ndimage

from ..figure_style import ACTIVITY_COLORMAP, INK, MUTED
from ..numerics.rate_map_kernels import compute_rate_maps, infer_bounds
from .base import AnalysisInput, AnalysisResult
from .figures import save_figure
from .helpers import write_csv
from .rate_map_rendering import bounds_to_extent
from .world_overlay import (
    WorldOverlay,
    draw_world_segments_on_axis,
    finalize_arena_axis,
    overlay_bounds,
    resolve_world_overlay,
)

Bounds = tuple[tuple[float, float], tuple[float, float]]

_ELLIPSE_SPACING_BINS = 2


@dataclass(slots=True)
class CodeResolutionModule:
    """Local metric of the code: how much it changes per unit walked, for every direction.

    The metric is J^T J for the Jacobian J of the mean code with respect to position. Taking the
    two Jacobians from separate episode halves keeps sampling noise from inflating it.
    """

    name: str = "code_resolution"
    cost_tier: str = "standard"

    def required_representations(self) -> set[str]:
        return set()

    def run(self, analysis_input: AnalysisInput, output_dir: Path, config: dict) -> AnalysisResult:
        episodes_with_data = np.flatnonzero(analysis_input.valid_mask.any(axis=1))
        if episodes_with_data.size < 2:
            return _skipped("fewer_than_two_episodes")
        world_overlay = resolve_world_overlay(
            str(analysis_input.metadata.get("env_id", "")),
            analysis_input.metadata.get("env_kwargs"),
        )
        bounds = (
            overlay_bounds(world_overlay)
            if world_overlay is not None
            else infer_bounds(analysis_input.position_xy[analysis_input.valid_mask.astype(bool)])
        )
        first, second = (
            compute_rate_maps(
                analysis_input.representation[half],
                analysis_input.position_xy[half],
                analysis_input.valid_mask[half],
                num_bins_x=int(config["num_bins_x"]),
                num_bins_y=int(config["num_bins_y"]),
                smoothing_sigma=0.0,
                min_occupancy=float(config["code_resolution_min_samples_per_half"]),
                bounds=bounds,
            ).rate_maps
            for half in (episodes_with_data[::2], episodes_with_data[1::2])
        )
        if world_overlay is not None:
            walls = _bins_touching_walls(world_overlay, bounds, first.shape[1:])
            first[:, walls] = np.nan
            second[:, walls] = np.nan
        metric = _average_over_neighbors(_cross_validated_metric(first, second, bounds))
        assessed = np.isfinite(metric[..., 0, 0])
        if not assessed.any():
            return _skipped("no_bin_with_enough_samples_around_it")

        eigenvalues = np.full((*assessed.shape, 2), np.nan)
        eigenvectors = np.full((*assessed.shape, 2, 2), np.nan)
        eigenvalues[assessed], eigenvectors[assessed] = np.linalg.eigh(metric[assessed])
        resolved = assessed & (np.nan_to_num(eigenvalues[..., 0]) > 0.0)
        mean_squared_change = eigenvalues.mean(axis=-1)
        change_per_unit = np.sqrt(np.clip(mean_squared_change, 0.0, None))
        stretch = np.full(assessed.shape, np.nan)
        stretch[resolved] = np.sqrt(eigenvalues[resolved, 1] / eigenvalues[resolved, 0])
        # eigh sorts ascending, so the first eigenvector is the direction of least change.
        blurry_direction = np.arctan2(eigenvectors[..., 1, 0], eigenvectors[..., 0, 0]) % np.pi

        module_dir = output_dir / self.name
        suffix = f"{analysis_input.source_name}__{analysis_input.split_name}"
        table_path = _write_table(
            module_dir / f"code_resolution__{suffix}.csv",
            bounds=bounds,
            assessed=assessed,
            change_per_unit=change_per_unit,
            stretch=stretch,
            blurry_direction=blurry_direction,
        )
        figures = {}
        if resolved.any():
            figures["code_resolution"] = _render(
                module_dir / f"code_resolution__{suffix}.png",
                title=f"{analysis_input.source_name.replace('_', ' ').replace('.', ' ')} "
                f"({analysis_input.split_name})",
                bounds=bounds,
                world_overlay=world_overlay,
                change_per_unit=np.where(assessed, change_per_unit, np.nan),
                resolved=resolved,
                eigenvalues=eigenvalues,
                blurry_direction=blurry_direction,
                render_dpi=int(config["render_dpi"]),
            )
        return AnalysisResult(
            metrics={
                "median_code_change_per_world_unit": float(np.median(change_per_unit[assessed])),
                "median_code_stretch": float(np.median(stretch[resolved]))
                if resolved.any()
                else float("nan"),
                "resolved_bin_fraction": float(resolved.sum() / assessed.sum()),
                "assessed_bin_count": float(assessed.sum()),
            },
            per_unit_metrics={},
            figures=figures,
            tables={"code_resolution": table_path},
        )


def _skipped(reason: str) -> AnalysisResult:
    return AnalysisResult(
        metrics={}, per_unit_metrics={}, figures={}, tables={}, metadata={"reason": reason}
    )


def _bin_centers(bounds: tuple[float, float], num_bins: int) -> np.ndarray:
    return bounds[0] + (np.arange(num_bins) + 0.5) * (bounds[1] - bounds[0]) / num_bins


def _bins_touching_walls(
    world_overlay: WorldOverlay, bounds: Bounds, grid_shape: tuple[int, int]
) -> np.ndarray:
    """[y, x] bins a wall runs through, where one mean would mix both sides of the wall."""
    low = np.array([bounds[0][0], bounds[1][0]])
    num_bins = np.array([grid_shape[1], grid_shape[0]])
    bin_size = (np.array([bounds[0][1], bounds[1][1]]) - low) / num_bins
    touched = np.zeros(grid_shape, dtype=bool)
    for start, stop in np.asarray(world_overlay.segments, dtype=np.float64):
        num_points = int(np.ceil(4.0 * np.max(np.abs(stop - start) / bin_size))) + 1
        points = np.linspace(start, stop, num_points)
        column, row = np.clip(((points - low) / bin_size).astype(int), 0, num_bins - 1).T
        touched[row, column] = True
    return touched


def _cross_validated_metric(first: np.ndarray, second: np.ndarray, bounds: Bounds) -> np.ndarray:
    """[y, x, 2, 2] squared relative code change per world unit; NaN without all four neighbors."""
    usable = np.isfinite(first).all(axis=0) & np.isfinite(second).all(axis=0)
    first = np.where(usable, first, np.nan).astype(np.float64)
    second = np.where(usable, second, np.nan).astype(np.float64)
    _, num_bins_y, num_bins_x = first.shape
    bin_width = (bounds[0][1] - bounds[0][0]) / num_bins_x
    bin_height = (bounds[1][1] - bounds[1][0]) / num_bins_y

    def jacobian(maps: np.ndarray) -> np.ndarray:
        derivatives = np.full((2, *maps.shape), np.nan)
        derivatives[0, :, :, 1:-1] = (maps[:, :, 2:] - maps[:, :, :-2]) / (2.0 * bin_width)
        derivatives[1, :, 1:-1, :] = (maps[:, 2:, :] - maps[:, :-2, :]) / (2.0 * bin_height)
        return derivatives

    metric = np.einsum("iuyx,juyx->yxij", jacobian(first), jacobian(second))
    metric = 0.5 * (metric + metric.swapaxes(-1, -2))
    metric[~np.isfinite(metric).all(axis=(-1, -2)) | ~usable] = np.nan
    if not usable.any():
        return metric
    typical_code_length = np.linalg.norm(0.5 * (first + second)[:, usable], axis=0).mean()
    return metric / max(typical_code_length**2, 1e-12)


def _average_over_neighbors(metric: np.ndarray) -> np.ndarray:
    """Mean over the assessed bins of each 3x3 neighborhood, kept only where assessed itself."""
    assessed = np.isfinite(metric[..., 0, 0])
    window = (3, 3)
    weight = ndimage.uniform_filter(assessed.astype(np.float64), window, mode="constant")
    summed = ndimage.uniform_filter(
        np.where(assessed[..., None, None], metric, 0.0), (*window, 1, 1), mode="constant"
    )
    averaged = np.full(metric.shape, np.nan)
    averaged[assessed] = summed[assessed] / weight[assessed][:, None, None]
    return averaged


def _write_table(
    path: Path,
    *,
    bounds: Bounds,
    assessed: np.ndarray,
    change_per_unit: np.ndarray,
    stretch: np.ndarray,
    blurry_direction: np.ndarray,
) -> Path:
    x_centers = _bin_centers(bounds[0], assessed.shape[1])
    y_centers = _bin_centers(bounds[1], assessed.shape[0])
    rows = [
        [
            float(x_centers[column]),
            float(y_centers[row]),
            float(change_per_unit[row, column]),
            float(stretch[row, column]),
            float(blurry_direction[row, column]),
        ]
        for row, column in np.argwhere(assessed)
    ]
    return write_csv(
        path,
        ["x", "y", "code_change_per_world_unit", "stretch", "least_change_direction_rad"],
        rows,
    )


def _render(
    path: Path,
    *,
    title: str,
    bounds: Bounds,
    world_overlay: WorldOverlay | None,
    change_per_unit: np.ndarray,
    resolved: np.ndarray,
    eigenvalues: np.ndarray,
    blurry_direction: np.ndarray,
    render_dpi: int,
) -> Path:
    norm = Normalize(0.0, float(np.nanquantile(change_per_unit, 0.98)))
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 7.4), constrained_layout=True)
    axes[0].imshow(
        np.ma.masked_invalid(change_per_unit),
        origin="lower",
        extent=bounds_to_extent(bounds),
        cmap=ACTIVITY_COLORMAP,
        norm=norm,
        interpolation="nearest",
    )
    axes[0].set_title("How fast the code changes", fontsize=11, loc="left")

    spacing = _ELLIPSE_SPACING_BINS
    row, column = np.nonzero(resolved[::spacing, ::spacing])
    row, column = row * spacing, column * spacing
    if row.size == 0:
        row, column = np.nonzero(resolved)
    num_bins_y, num_bins_x = resolved.shape
    gap = spacing * min(
        (bounds[0][1] - bounds[0][0]) / num_bins_x, (bounds[1][1] - bounds[1][0]) / num_bins_y
    )
    distance_per_change = 1.0 / np.sqrt(eigenvalues[row, column])
    shown_change = 0.4 * gap / float(np.median(distance_per_change))
    radii = np.minimum(shown_change * distance_per_change, gap)
    y_down = world_overlay is not None and world_overlay.y_down
    angle = np.degrees(blurry_direction[row, column]) * (-1.0 if y_down else 1.0)
    finite_change = change_per_unit[row, column]
    for axis in axes:
        if world_overlay is not None:
            draw_world_segments_on_axis(axis, world_overlay.segments, line_color=INK)
        finalize_arena_axis(
            axis, x_bounds=bounds[0], y_bounds=bounds[1], world_overlay=world_overlay
        )
        axis.axis("off")
    axes[1].add_collection(
        EllipseCollection(
            2.0 * radii[:, 0],
            2.0 * radii[:, 1],
            angle,
            units="xy",
            offsets=np.stack(
                [
                    _bin_centers(bounds[0], num_bins_x)[column],
                    _bin_centers(bounds[1], num_bins_y)[row],
                ],
                axis=1,
            ),
            offset_transform=axes[1].transData,
            facecolors=plt.get_cmap(ACTIVITY_COLORMAP)(norm(finite_change)),
            edgecolors=INK,
            linewidths=0.4,
        )
    )
    axes[1].set_title(
        f"How far you walk until it changed by {100.0 * shown_change:.0f}%",
        fontsize=11,
        loc="left",
    )
    colorbar = figure.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=ACTIVITY_COLORMAP),
        ax=axes,
        location="bottom",
        shrink=0.4,
        aspect=45,
        pad=0.02,
    )
    colorbar.outline.set_visible(False)
    colorbar.set_label("relative code change per world unit", fontsize=9)
    figure.suptitle(f"Where the code is sharp and where it is blurry: {title}\n", fontsize=13)
    figure.supxlabel(
        "100% is the length of a typical population vector. Right: small means fine resolution; "
        f"a stretched ellipse is vaguer along its long axis (radii end at {gap:.1f} world units).\n"
        "Noise-corrected by combining separate episode halves. White: too few samples around the "
        "bin, next to a wall, or (right) not distinguishable from noise.",
        fontsize=8.5,
        color=MUTED,
    )
    save_figure(figure, path, dpi=render_dpi)
    plt.close(figure)
    return path
