"""Tests for fixed-size local Delta synaptic anchoring directly into Lie-ReLU attractors."""

from __future__ import annotations

import torch

from placecell_research.spatial_model.lie_mec import (
    FreeLieReLU1DOperator,
    FreeLieReLU2DOperator,
)
from placecell_research.spatial_model.synaptic_mec_anchor import (
    CompetitiveHebbPlaceLayer,
    FixedFlyHash,
    consolidate_local_delta,
    consolidate_synced_grid_to_matrix,
    explore_synaptic_grid_wake_sleep,
    explore_synaptic_hd,
    rollout_synaptic_grid,
    rollout_synaptic_hd,
)


def test_fly_hash_sparsity_and_local_delta_matches_exact_ridge() -> None:
    torch.manual_seed(0)
    fly = FixedFlyHash(d_in=16, m_dim=64, k_win=8, seed=7)
    x = torch.randn(40, 16)
    z = fly(x)
    assert z.shape == (40, 64)
    assert (z > 0).sum(dim=-1).max().item() <= 8
    assert torch.allclose(z.norm(dim=-1), torch.ones(40), atol=1e-4)

    h_bar = torch.full((12,), 0.2)
    h = torch.randn(40, 12) * 0.3 + h_bar
    lam = 2.0
    w_local = consolidate_local_delta(z, h, h_bar, lam=lam, n_steps=160)
    w_exact = torch.linalg.solve(z.T @ z + lam * torch.eye(64), z.T @ (h - h_bar)).T
    assert w_local.shape == (12, 64)
    assert float((w_local - w_exact).abs().max().item()) < 2e-3


def test_synaptic_hd_and_grid_fixed_size_causality_and_dark_pi() -> None:
    torch.manual_seed(11)
    op_hd = FreeLieReLU1DOperator(d_hd=16)
    op_g = FreeLieReLU2DOperator(d_grid=12)
    fly_hd = FixedFlyHash(d_in=10, m_dim=32, k_win=6, seed=13)
    fly_g = FixedFlyHash(d_in=10, m_dim=48, k_win=8, seed=17)

    obs_short = torch.randn(2, 24, 10)
    obs_long = torch.randn(4, 36, 10)
    w_short = torch.randn(2, 24) * 0.1
    w_long = torch.randn(4, 36) * 0.1

    anchor_s = explore_synaptic_hd(op_hd, fly_hd(obs_short), w_short, num_cycles=2)
    anchor_l = explore_synaptic_hd(op_hd, fly_hd(obs_long), w_long, num_cycles=2)
    # Synaptic matrix size is strictly fixed regardless of exploration duration.
    assert anchor_s.w_mat.shape == (16, 32)
    assert anchor_l.w_mat.shape == (16, 32)

    z_te = fly_hd(torch.randn(3, 20, 10))
    w_te = torch.randn(3, 20) * 0.1
    out_a, _ = rollout_synaptic_hd(anchor_s, op_hd, z_te, w_te)

    # Strict causality: mutating frames after t=9 cannot affect states at t <= 9.
    z_mut = z_te.clone()
    z_mut[:, 10:] = torch.randn_like(z_mut[:, 10:])
    out_b, _ = rollout_synaptic_hd(anchor_s, op_hd, z_mut, w_te)
    assert torch.allclose(out_a[:, :10], out_b[:, :10], atol=1e-6)

    # Pure dark path integration matches open-loop Lie1D steps identically.
    dark_mask = torch.zeros(3, 20)
    out_dark, lstep = rollout_synaptic_hd(anchor_s, op_hd, z_te, w_te, visible_mask=dark_mask)
    assert (lstep == -1).all()
    cur = anchor_s.origin.unsqueeze(0).expand(3, -1).clone()
    for t in range(20):
        if t > 0:
            cur = op_hd.step(cur, w_te[:, t])
        assert torch.allclose(out_dark[:, t], cur, atol=1e-5)

    # 2D Grid wake-sleep and CLS consolidation both produce fixed (D_grid, M) matrices.
    dx = torch.randn(2, 24) * 0.2
    dy = torch.randn(2, 24) * 0.2
    zg_exp = fly_g(obs_short)
    g_anchor = explore_synaptic_grid_wake_sleep(op_g, zg_exp, dx, dy, num_cycles=2, seed_len=12)
    assert g_anchor.w_mat.shape == (12, 48)

    zg_te = fly_g(torch.randn(2, 16, 10))
    dx_te = torch.randn(2, 16) * 0.2
    dy_te = torch.randn(2, 16) * 0.2
    g_out_a, _ = rollout_synaptic_grid(g_anchor, op_g, zg_te, dx_te, dy_te)
    zg_mut = zg_te.clone()
    zg_mut[:, 8:] = torch.randn_like(zg_mut[:, 8:])
    g_out_b, _ = rollout_synaptic_grid(g_anchor, op_g, zg_mut, dx_te, dy_te)
    assert torch.allclose(g_out_a[:, :8], g_out_b[:, :8], atol=1e-6)

    cal_t2 = op_g.self_calibrate_torus(n_bins=8)
    fake_ph = torch.rand(2, 24, 2) * 6.0
    cls_anchor = consolidate_synced_grid_to_matrix(op_g, cal_t2, zg_exp, fake_ph)
    assert cls_anchor.w_mat.shape == (12, 48)


def test_competitive_hebb_place_layer_sparsity_and_tiling() -> None:
    torch.manual_seed(21)
    layer = CompetitiveHebbPlaceLayer(d_in=24, n_place=64, k_win=6, seed=3)
    x_exp = torch.randn(200, 24)
    layer.fit_competitive_hebb(x_exp, epochs=6)
    out = layer.forward(torch.randn(5, 10, 24))
    assert out.shape == (5, 10, 64)
    assert (out > 0).sum(dim=-1).max().item() <= 6
    assert torch.allclose(out.norm(dim=-1), torch.ones(5, 10), atol=1e-4)
    # Homeostatic tiling keeps most place units alive.
    alive = int((layer.forward(x_exp) > 0).any(dim=0).sum().item())
    assert alive >= 40
