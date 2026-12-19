"""Unit and checkpoint regression tests for persistent homology and operator audits."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from placecell_research.analysis.base import AnalysisInput
from placecell_research.analysis.manifold_topology import ManifoldTopologyModule
from placecell_research.analysis.operator_audits import (
    audit_hex_connectivity,
    audit_ring_connectivity,
    measure_attractor_contraction,
)
from placecell_research.spatial_model.lie_mec import (
    FreeLieReLU1DOperator,
    FreeLieReLU2DOperator,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RUN_DIR = _REPO_ROOT / "runs" / "option_a_1214"
_HAS_TRAINED_OPS = (_RUN_DIR / "exp25_lie1d_hd_op.pt").exists() and (
    _RUN_DIR / "exp24_ops" / "A4_shell5_r52_s45.pt"
).exists()


def _wrap_input(points: np.ndarray) -> AnalysisInput:
    n = len(points)
    return AnalysisInput(
        representation=points[None].astype(np.float32),
        position_xy=np.zeros((1, n, 2), dtype=np.float32),
        heading=None,
        kinematics=None,
        actions=None,
        valid_mask=np.ones((1, n), dtype=bool),
        source_name="mec.test",
        label="test",
        split_name="test",
    )


def test_manifold_topology_distinguishes_circle_torus_and_disk() -> None:
    module = ManifoldTopologyModule()

    # Exact S^1 circle -> betti_1 = 1, betti_2 = 0
    angles = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    res_s1 = module.run(
        _wrap_input(circle),
        Path("/tmp"),
        {
            "topology_num_landmarks": 48,
            "topology_core_fraction": 1.0,
            "topology_radius_quantile": 0.85,
        },
    )
    assert res_s1.metadata["topology_backend"] == "exact_z2_vr"
    assert res_s1.metrics["betti_1"] == 1.0
    assert res_s1.metrics["betti_2"] == 0.0

    # Exact flat T^2 torus -> betti_1 = 2, betti_2 = 1
    grid = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    uu, vv = np.meshgrid(grid, grid)
    torus = np.stack(
        [np.cos(uu).ravel(), np.sin(uu).ravel(), np.cos(vv).ravel(), np.sin(vv).ravel()], axis=-1
    ) / math.sqrt(2.0)
    res_t2 = module.run(
        _wrap_input(torus),
        Path("/tmp"),
        {
            "topology_num_landmarks": 64,
            "topology_core_fraction": 1.0,
            "topology_radius_quantile": 0.72,
        },
    )
    assert res_t2.metrics["betti_1"] == 2.0
    assert res_t2.metrics["betti_2"] == 1.0
    assert res_t2.metrics["h2_gap_ratio"] > 3.0

    # Planar 2D square disk -> betti_1 = 0, betti_2 = 0
    gx, gy = np.meshgrid(np.linspace(0.0, 1.0, 10), np.linspace(0.0, 1.0, 10))
    disk = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    res_disk = module.run(
        _wrap_input(disk),
        Path("/tmp"),
        {
            "topology_num_landmarks": 56,
            "topology_core_fraction": 1.0,
            "topology_radius_quantile": 0.65,
        },
    )
    assert res_disk.metrics["betti_1"] == 0.0
    assert res_disk.metrics["betti_2"] == 0.0


def test_ring_connectivity_audit_exact_circulant_recovery() -> None:
    n_units = 24
    rng = np.random.default_rng(7)
    perm = rng.permutation(n_units)
    angles = np.linspace(0.0, 2.0 * math.pi, n_units, endpoint=False)[perm]
    w_dir = np.stack([np.cos(angles), np.sin(angles)], axis=-1)

    dphi = angles[:, None] - angles[None, :]
    a_mat = 0.25 * np.cos(dphi) + 0.9 * np.eye(n_units)
    bw_mat = 0.40 * np.sin(dphi)

    audit = audit_ring_connectivity(a_mat, bw_mat, w_dir)
    assert audit.num_live_units == n_units
    assert audit.a_off_cos1.r2 > 0.999
    assert audit.bw_off_sin1.r2 > 0.999
    assert audit.a_symmetry_ratio > 0.999
    assert audit.bw_antisymmetry_ratio > 0.999


def test_hex_connectivity_audit_exact_3wave_recovery() -> None:
    n_units = 24
    lam = 7.0
    k_mag = 2.0 * math.pi / lam
    ks = [
        np.array([k_mag * math.cos(a), k_mag * math.sin(a)])
        for a in (0.2, 0.2 + 2.0 * math.pi / 3.0, 0.2 + 4.0 * math.pi / 3.0)
    ]
    rng = np.random.default_rng(11)
    p1 = rng.uniform(0.0, 2.0 * math.pi, size=n_units)
    p2 = rng.uniform(0.0, 2.0 * math.pi, size=n_units)
    p3 = -(p1 + p2)
    phases = np.stack([p1, p2, p3], axis=0)

    ys, xs = np.mgrid[0:23, 0:23]
    ratemaps = np.zeros((23, 23, n_units), dtype=np.float64)
    for u in range(n_units):
        val = (
            np.cos(ks[0][0] * xs + ks[0][1] * ys - p1[u])
            + np.cos(ks[1][0] * xs + ks[1][1] * ys - p2[u])
            + np.cos(ks[2][0] * xs + ks[2][1] * ys - p3[u])
        )
        ratemaps[:, :, u] = np.maximum(val, 0.0)

    dp = phases[:, :, None] - phases[:, None, :]
    a_mat = 0.1 * (np.cos(dp[0]) + np.cos(dp[1]) + np.cos(dp[2])) + np.eye(n_units)
    bx_mat = -0.2 * (ks[0][0] * np.sin(dp[0]) + ks[1][0] * np.sin(dp[1]) + ks[2][0] * np.sin(dp[2]))
    by_mat = -0.2 * (ks[0][1] * np.sin(dp[0]) + ks[1][1] * np.sin(dp[1]) + ks[2][1] * np.sin(dp[2]))

    audit = audit_hex_connectivity(a_mat, bx_mat, by_mat, ratemaps)
    assert 115.0 <= audit.wavevector_angles_deg[0] <= 125.0
    assert 115.0 <= audit.wavevector_angles_deg[1] <= 125.0
    assert audit.a_off_hex_cos1.pearson_r > 0.99
    assert audit.bx_off_hex_sin.pearson_r > 0.99
    assert audit.by_off_hex_sin.pearson_r > 0.99
    assert audit.bx_cross_talk_ratio < 0.05
    assert audit.by_cross_talk_ratio < 0.05


def test_attractor_contraction_separates_linear_identity_from_contracting_can() -> None:
    angles = torch.linspace(0.0, 2.0 * math.pi, 65)[:-1]
    ref = torch.zeros(64, 8)
    ref[:, 0] = (torch.cos(angles) + 1.0) * 0.5
    ref[:, 1] = (torch.sin(angles) + 1.0) * 0.5
    ref = torch.nn.functional.normalize(ref, dim=-1)

    linear_audit = measure_attractor_contraction(
        lambda state: state,
        ref,
        sigmas=(0.25,),
        num_steps=8,
        num_samples=32,
    )
    assert linear_audit.levels[0.25].contraction_pct == pytest.approx(0.0, abs=1e-4)

    def project_to_ref(state: torch.Tensor) -> torch.Tensor:
        nearest = torch.cdist(state, ref).argmin(dim=1)
        return ref[nearest]

    can_audit = measure_attractor_contraction(
        project_to_ref,
        ref,
        sigmas=(0.25,),
        num_steps=8,
        num_samples=32,
    )
    assert can_audit.levels[0.25].contraction_pct > 99.0


@pytest.mark.skipif(
    not _HAS_TRAINED_OPS, reason="Local option_a_1214 operator checkpoints not present."
)
def test_trained_operators_pass_kunin_connectivity_topology_and_contraction_audits() -> None:
    # 1D Lie-ReLU HD operator
    hd_ckpt = torch.load(_RUN_DIR / "exp25_lie1d_hd_op.pt", map_location="cpu")
    op_hd = FreeLieReLU1DOperator(d_hd=32).eval()
    op_hd.load_state_dict(hd_ckpt["op"], strict=True)
    ring_audit = audit_ring_connectivity(op_hd.A, op_hd.Bw, hd_ckpt["W_dir"])
    assert ring_audit.num_live_units == 31
    assert ring_audit.bw_off_sin3.r2 > 0.70
    assert ring_audit.a_symmetry_ratio > 0.80

    # Synthetic S^1 states for contraction + persistent homology
    h_cur = op_hd.live_origin().unsqueeze(0)
    ring_states = [h_cur[0]]
    dphi = torch.tensor([2.0 * math.pi / 128.0])
    with torch.no_grad():
        for _ in range(127):
            h_cur = op_hd.step(h_cur, dphi)
            ring_states.append(h_cur[0])
    m_hd = torch.stack(ring_states, dim=0)
    contr_hd = measure_attractor_contraction(
        lambda s: op_hd.step(s, torch.zeros(s.shape[0])),
        m_hd,
        sigmas=(0.30,),
        num_steps=16,
        num_samples=64,
    )
    assert contr_hd.levels[0.30].contraction_pct > 90.0

    # 2D A4 Hex Grid operator
    op_gr = FreeLieReLU2DOperator(d_grid=24).eval()
    op_gr.load_state_dict(
        torch.load(_RUN_DIR / "exp24_ops" / "A4_shell5_r52_s45.pt", map_location="cpu"), strict=True
    )
    lattice = op_gr.rollout_lattice(size=23, cell_step=1.0, substeps_per_cell=4)
    hex_audit = audit_hex_connectivity(op_gr.A, op_gr.Bx, op_gr.By, lattice)
    assert 115.0 <= hex_audit.wavevector_angles_deg[0] <= 125.0
    assert hex_audit.a_off_hex_cos1.pearson_r > 0.70
    assert hex_audit.bx_cross_talk_ratio < 0.02

    ph_gr = ManifoldTopologyModule().run(
        _wrap_input(lattice.reshape(-1, 24).numpy()),
        Path("/tmp"),
        {
            "topology_num_landmarks": 60,
            "topology_core_fraction": 1.0,
            "topology_radius_quantile": 0.62,
        },
    )
    assert ph_gr.metrics["betti_1"] == 2.0
    assert ph_gr.metrics["betti_2"] == 1.0
