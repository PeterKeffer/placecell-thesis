"""Manifold topology via exact zero-dependency Vietoris-Rips persistent homology (Z_2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.distance import pdist, squareform

from ..numerics.rate_map_kernels import flatten_valid_steps
from .base import AnalysisInput, AnalysisResult


def farthest_point_sample(points: np.ndarray, num_points: int, *, seed: int = 0) -> np.ndarray:
    """Deterministic greedy farthest-point sampling for uniform manifold coverage."""
    if num_points <= 0:
        raise ValueError(f"num_points must be positive, got {num_points}.")
    total = len(points)
    if total <= num_points:
        return np.arange(total, dtype=np.int64)
    rng = np.random.default_rng(seed)
    selected = [int(rng.integers(0, total))]
    min_sq_dist = np.sum((points - points[selected[0]]) ** 2, axis=1)
    for _ in range(1, num_points):
        nxt = int(np.argmax(min_sq_dist))
        selected.append(nxt)
        sq_dist = np.sum((points - points[nxt]) ** 2, axis=1)
        min_sq_dist = np.minimum(min_sq_dist, sq_dist)
    return np.asarray(selected, dtype=np.int64)


def knn_core_subsample(
    points: np.ndarray,
    num_points: int,
    *,
    keep_fraction: float = 0.60,
    k_neighbors: int = 12,
    max_candidates: int = 2000,
    seed: int = 0,
) -> np.ndarray:
    """Label-free k-NN density filtering followed by farthest-point sampling."""
    if not 0.0 < keep_fraction <= 1.0:
        raise ValueError(f"keep_fraction must lie in (0, 1], got {keep_fraction}.")
    total = len(points)
    if total <= num_points:
        return np.arange(total, dtype=np.int64)
    rng = np.random.default_rng(seed)
    candidates = (
        rng.choice(total, size=max_candidates, replace=False)
        if total > max_candidates
        else np.arange(total, dtype=np.int64)
    )
    cand_pts = np.asarray(points[candidates], dtype=np.float64)
    if keep_fraction >= 1.0 or len(cand_pts) <= num_points:
        core_idx = candidates
    else:
        dists = squareform(pdist(cand_pts))
        k_eff = max(1, min(int(k_neighbors), len(cand_pts) - 1))
        kth_dist = np.partition(dists, k_eff, axis=1)[:, k_eff]
        threshold = float(np.quantile(kth_dist, keep_fraction))
        core_mask = kth_dist <= threshold
        core_idx = candidates[core_mask] if int(core_mask.sum()) >= num_points else candidates
    fps_local = farthest_point_sample(
        np.asarray(points[core_idx], dtype=np.float64), num_points, seed=seed
    )
    return core_idx[fps_local]


def vietoris_rips_persistence(
    distance_matrix: np.ndarray,
    max_radius: float,
) -> dict[str, np.ndarray]:
    """Exact Vietoris-Rips persistence diagrams (H0, H1, H2) over Z_2 via bitmask XOR + clearing.

    Returns a mapping ``{"H0": (m0, 2), "H1": (m1, 2), "H2": (m2, 2)}`` of ``(birth, death)``
    intervals; classes still alive at ``max_radius`` have ``death = max_radius``.
    """
    dists = np.asarray(distance_matrix, dtype=np.float64)
    if dists.ndim != 2 or dists.shape[0] != dists.shape[1]:
        raise ValueError(f"Expected square distance_matrix, got shape {dists.shape}.")
    if max_radius <= 0.0:
        raise ValueError(f"max_radius must be positive, got {max_radius}.")

    num_vertices = dists.shape[0]
    edges: list[tuple[float, int, int]] = []
    for u in range(num_vertices):
        for v in range(u + 1, num_vertices):
            d = float(dists[u, v])
            if d <= max_radius:
                edges.append((d, u, v))
    edges.sort()

    num_edges = len(edges)
    edge_index: dict[tuple[int, int], int] = {}
    edge_val = np.empty(num_edges, dtype=np.float64)
    adj: list[set[int]] = [set() for _ in range(num_vertices)]

    parent = list(range(num_vertices))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    h0_pairs: list[tuple[float, float]] = []
    h1_creator_edges: list[int] = []
    for ei, (d, u, v) in enumerate(edges):
        edge_index[(u, v)] = ei
        edge_val[ei] = d
        adj[u].add(v)
        adj[v].add(u)
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[rv] = ru
            if d > 0.0:
                h0_pairs.append((0.0, d))
        else:
            h1_creator_edges.append(ei)

    # Enumerate 2-simplices (triangles) and 3-simplices (tetrahedra) up to max_radius.
    triangles: list[tuple[float, int, int, int]] = []
    for u in range(num_vertices):
        neighbors = sorted(v for v in adj[u] if v > u)
        for i_v, v in enumerate(neighbors):
            for w in neighbors[i_v + 1 :]:
                if w in adj[v]:
                    val = max(float(dists[u, v]), float(dists[u, w]), float(dists[v, w]))
                    triangles.append((val, u, v, w))
    triangles.sort()

    tri_index: dict[tuple[int, int, int], int] = {}
    tri_val = np.empty(len(triangles), dtype=np.float64)
    for ti, (val, u, v, w) in enumerate(triangles):
        tri_index[(u, v, w)] = ti
        tri_val[ti] = val

    tetrahedra: list[tuple[float, int, int, int, int]] = []
    for _, u, v, w in triangles:
        for z in adj[u].intersection(adj[v], adj[w]):
            if z > w:
                val = max(
                    float(dists[u, v]),
                    float(dists[u, w]),
                    float(dists[u, z]),
                    float(dists[v, w]),
                    float(dists[v, z]),
                    float(dists[w, z]),
                )
                tetrahedra.append((val, u, v, w, z))
    tetrahedra.sort()

    # Reduce boundary matrix d_3 (tetrahedra -> triangles) first for clearing.
    low3: dict[int, int] = {}
    cleared_tris: set[int] = set()
    h2_pairs: list[tuple[float, float]] = []
    for val, u, v, w, z in tetrahedra:
        col = (
            (1 << tri_index[(v, w, z)])
            | (1 << tri_index[(u, w, z)])
            | (1 << tri_index[(u, v, z)])
            | (1 << tri_index[(u, v, w)])
        )
        while col:
            pivot = col.bit_length() - 1
            if pivot in low3:
                col ^= low3[pivot]
            else:
                low3[pivot] = col
                cleared_tris.add(pivot)
                birth = float(tri_val[pivot])
                if val > birth + 1e-12:
                    h2_pairs.append((birth, float(val)))
                break

    # Reduce boundary matrix d_2 (triangles -> edges), skipping cleared H2 pivots.
    low2: dict[int, int] = {}
    killed_edges: set[int] = set()
    h1_pairs: list[tuple[float, float]] = []
    for ti, (val, u, v, w) in enumerate(triangles):
        if ti in cleared_tris:
            continue
        col = (1 << edge_index[(u, v)]) | (1 << edge_index[(u, w)]) | (1 << edge_index[(v, w)])
        while col:
            pivot = col.bit_length() - 1
            if pivot in low2:
                col ^= low2[pivot]
            else:
                low2[pivot] = col
                killed_edges.add(pivot)
                birth = float(edge_val[pivot])
                if val > birth + 1e-12:
                    h1_pairs.append((birth, float(val)))
                break
        else:
            h2_pairs.append((float(val), float(max_radius)))

    for ei in h1_creator_edges:
        if ei not in killed_edges:
            h1_pairs.append((float(edge_val[ei]), float(max_radius)))

    def _to_array(pairs: list[tuple[float, float]]) -> np.ndarray:
        if not pairs:
            return np.zeros((0, 2), dtype=np.float64)
        return np.asarray(pairs, dtype=np.float64)

    return {
        "H0": _to_array(h0_pairs),
        "H1": _to_array(h1_pairs),
        "H2": _to_array(h2_pairs),
    }


def _sorted_lifetimes(diagram: np.ndarray) -> np.ndarray:
    if diagram.size == 0:
        return np.zeros((0,), dtype=np.float64)
    lifetimes = diagram[:, 1] - diagram[:, 0]
    finite = lifetimes[np.isfinite(lifetimes) & (lifetimes > 0.0)]
    return np.sort(finite)[::-1]


def _significant_betti(
    lifetimes_desc: np.ndarray,
    *,
    fraction: float,
    min_absolute_lifetime: float,
) -> int:
    if lifetimes_desc.size == 0:
        return 0
    longest = float(lifetimes_desc[0])
    if longest < min_absolute_lifetime:
        return 0
    cutoff = max(fraction * longest, min_absolute_lifetime)
    return int((lifetimes_desc >= cutoff).sum())


def _gap_ratio(lifetimes_desc: np.ndarray, count: int) -> float:
    """Ratio of the shortest significant bar to the next noise bar (0.0 if none significant)."""
    if count <= 0 or lifetimes_desc.size < count:
        return 0.0
    signal_floor = float(lifetimes_desc[count - 1])
    if lifetimes_desc.size <= count:
        return float("inf")
    noise_peak = float(lifetimes_desc[count])
    return signal_floor / max(noise_peak, 1e-9)


@dataclass(slots=True)
class ManifoldTopologyModule:
    """Persistent-homology Betti numbers (H0, H1, H2) of the population activity manifold."""

    name: str = "manifold_topology"
    cost_tier: str = "heavy"

    def required_representations(self) -> set[str]:
        return set()

    def run(
        self,
        analysis_input: AnalysisInput,
        output_dir: Path,
        config: dict[str, Any],
    ) -> AnalysisResult:
        del output_dir
        flat, _positions = flatten_valid_steps(
            analysis_input.representation, analysis_input.position_xy, analysis_input.valid_mask
        )
        if flat.shape[0] < 24:
            return AnalysisResult(
                metrics={},
                per_unit_metrics={},
                figures={},
                tables={},
                metadata={"manifold_topology_skipped": "too few samples"},
            )

        points = np.asarray(flat, dtype=np.float64)
        std = points.std(axis=0)
        points = points[:, std > 1e-9]
        if points.shape[1] < 2:
            return AnalysisResult(
                metrics={},
                per_unit_metrics={},
                figures={},
                tables={},
                metadata={"manifold_topology_skipped": "degenerate (no live units)"},
            )

        if bool(config.get("topology_standardize", False)):
            points = (points - points.mean(axis=0)) / points.std(axis=0)

        num_landmarks = int(config.get("topology_num_landmarks", 60))
        keep_fraction = float(config.get("topology_core_fraction", 0.60))
        k_neighbors = int(config.get("topology_knn_k", 12))
        seed = int(config.get("topology_random_seed", 0))
        radius_quantile = float(config.get("topology_radius_quantile", 0.65))
        metric = str(config.get("topology_distance_metric", "euclidean"))

        landmark_idx = knn_core_subsample(
            points,
            num_landmarks,
            keep_fraction=keep_fraction,
            k_neighbors=k_neighbors,
            seed=seed,
        )
        landmarks = points[landmark_idx]
        dist_matrix = squareform(pdist(landmarks, metric=metric))
        upper = dist_matrix[np.triu_indices(len(landmarks), k=1)]
        positive = upper[upper > 0.0]
        if positive.size == 0:
            return AnalysisResult(
                metrics={},
                per_unit_metrics={},
                figures={},
                tables={},
                metadata={"manifold_topology_skipped": "zero pairwise distances"},
            )

        median_dist = float(np.median(positive))
        max_radius = float(np.quantile(positive, radius_quantile))
        diagrams = vietoris_rips_persistence(dist_matrix, max_radius=max_radius)

        fraction = float(config.get("topology_lifetime_fraction", 0.50))
        min_rel_h1 = float(config.get("topology_min_rel_h1", 0.25))
        min_rel_h2 = float(config.get("topology_min_rel_h2", 0.18))

        h1_life = _sorted_lifetimes(diagrams["H1"])
        h2_life = _sorted_lifetimes(diagrams["H2"])

        betti_1 = _significant_betti(
            h1_life, fraction=fraction, min_absolute_lifetime=min_rel_h1 * median_dist
        )
        betti_2 = _significant_betti(
            h2_life, fraction=fraction, min_absolute_lifetime=min_rel_h2 * median_dist
        )
        # Connected components at max_radius (always 1 on a connected landmark complex).
        h0_life = _sorted_lifetimes(diagrams["H0"])
        betti_0 = 1 + int((h0_life > max_radius).sum())

        h1_gap = _gap_ratio(h1_life, betti_1)
        h2_gap = _gap_ratio(h2_life, betti_2)
        return AnalysisResult(
            metrics={
                "betti_0": float(betti_0),
                "betti_1": float(betti_1),
                "betti_2": float(betti_2),
                "h1_top1_lifetime": float(h1_life[0]) if h1_life.size > 0 else 0.0,
                "h1_top2_lifetime": float(h1_life[1]) if h1_life.size > 1 else 0.0,
                "h2_top1_lifetime": float(h2_life[0]) if h2_life.size > 0 else 0.0,
                "h2_top2_lifetime": float(h2_life[1]) if h2_life.size > 1 else 0.0,
                "h1_gap_ratio": float(h1_gap) if np.isfinite(h1_gap) else 999.0,
                "h2_gap_ratio": float(h2_gap) if np.isfinite(h2_gap) else 999.0,
                "topology_median_distance": median_dist,
            },
            per_unit_metrics={},
            figures={},
            tables={},
            metadata={
                "topology_backend": "exact_z2_vr",
                "topology_num_landmarks": len(landmarks),
                "topology_max_radius": max_radius,
            },
        )
