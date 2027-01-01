"""Tests for Lie-ReLU emergence objectives and zero-gradient episodic Hopfield anchoring."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from placecell_research.spatial_model.episodic_mec_anchor import (
    EpisodicHopfieldMemory,
    build_episodic_grid_memory,
    build_episodic_hd_memory,
    build_synced_grid_map,
    build_synced_hd_map,
    rollout_episodic_grid,
    rollout_episodic_hd,
    rollout_synced_grid,
    rollout_synced_hd,
)
from placecell_research.spatial_model.lie_mec import (
    FreeLieReLU1DOperator,
    FreeLieReLU2DOperator,
)
from placecell_research.spatial_model.lie_mec_objectives import (
    lie_1d_operator_loss,
    lie_2d_operator_loss,
    rotate_2d_velocity_batch,
    within_walk_variance_loss,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RUN_DIR = _REPO_ROOT / "runs" / "option_a_1214"
_HAS_EMERGENT_OPS = (_RUN_DIR / "exp25_lie1d_hd_op.pt").exists() and (
    _RUN_DIR / "exp24_ops" / "A4_shell5_r52_s45.pt"
).exists()


def test_lie_1d_and_2d_emergence_objectives_backprop_cleanly() -> None:
    torch.manual_seed(0)
    op1 = FreeLieReLU1DOperator(d_hd=16)
    h0 = torch.nn.functional.normalize(torch.rand(4, 16) + 0.1, dim=-1)
    omega = torch.randn(4, 16) * 0.25
    omega[:, 0] = 0.0
    losses_1d = lie_1d_operator_loss(op1, h0, omega, neg_slope=0.05)
    assert set(losses_1d) == {"total", "local", "path", "vicreg"}
    assert torch.isfinite(losses_1d["total"])
    losses_1d["total"].backward()
    assert op1.A.grad is not None and torch.isfinite(op1.A.grad).all()
    assert op1.Bw.grad is not None and torch.isfinite(op1.Bw.grad).all()

    op2 = FreeLieReLU2DOperator(d_grid=12)
    z0 = torch.nn.functional.normalize(torch.rand(4, 12) + 0.1, dim=-1)
    dx = torch.randn(4, 16) * 0.4
    dy = torch.randn(4, 16) * 0.4
    dx[:, 0] = 0.0
    dy[:, 0] = 0.0
    gen = torch.Generator().manual_seed(7)
    rx, ry = rotate_2d_velocity_batch(dx, dy, generator=gen)
    torch.testing.assert_close(
        rx.square() + ry.square(), dx.square() + dy.square(), atol=1e-5, rtol=1e-5
    )

    losses_2d = lie_2d_operator_loss(op2, z0, rx, ry, neg_slope=0.05)
    assert set(losses_2d) == {"total", "local", "path", "vicreg"}
    assert torch.isfinite(losses_2d["total"])
    losses_2d["total"].backward()
    assert op2.Bx.grad is not None and op2.By.grad is not None

    wvar = within_walk_variance_loss(torch.nn.functional.normalize(torch.rand(4, 8, 12), dim=-1))
    assert wvar.ndim == 0 and float(wvar) >= 0.0


def test_episodic_hopfield_memory_novelty_dedup_and_delay_guard() -> None:
    mem = EpisodicHopfieldMemory(key_dim=8, val_dim=6, max_slots=10, novelty_thresh=0.95)
    k1 = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    v1 = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert mem.write(k1, v1, step_id=1) is True
    assert mem.count == 1
    # Near-duplicate key merges softly instead of consuming a new slot.
    assert mem.write(k1, v1, step_id=2) is False
    assert mem.count == 1

    # Min-delay guard prevents matching the current trajectory's own recent write.
    val_blocked, sim_blocked = mem.query_single(k1, current_step=10, min_delay=32)
    assert sim_blocked == 0.0
    assert float(val_blocked.norm()) == 0.0

    val_ok, sim_ok = mem.query_single(k1, current_step=40, min_delay=32)
    assert sim_ok == pytest.approx(1.0, abs=1e-5)
    torch.testing.assert_close(val_ok, v1, atol=1e-5, rtol=1e-5)


def test_episodic_hd_and_grid_zero_gradient_lock_and_causality() -> None:
    torch.manual_seed(42)
    op_hd = FreeLieReLU1DOperator(d_hd=16).eval()
    keys_hd = torch.nn.functional.normalize(torch.randn(2, 20, 12), dim=-1)
    omega = torch.randn(2, 20) * 0.1
    omega[:, 0] = 0.0
    before_hd = {k: v.clone() for k, v in op_hd.state_dict().items()}

    mem_hd, stats_hd = build_episodic_hd_memory(op_hd, keys_hd, omega, num_passes=2)
    assert stats_hd.slots > 0
    assert stats_hd.locked_walks >= 1

    # Query with the stored sequence -> locks immediately and stays strictly causal.
    out_a, lock_a = rollout_episodic_hd(mem_hd, op_hd, keys_hd, omega)
    assert out_a.shape == (2, 20, 16)
    assert lock_a[0] == 0

    keys_future = keys_hd.clone()
    keys_future[:, 8:] = torch.randn_like(keys_future[:, 8:])
    out_b, _ = rollout_episodic_hd(mem_hd, op_hd, keys_future, omega)
    torch.testing.assert_close(out_a[:, :8], out_b[:, :8])
    for k, v in op_hd.state_dict().items():
        assert torch.equal(before_hd[k], v)

    # 2D Grid episodic build and rollout
    op_gr = FreeLieReLU2DOperator(d_grid=12).eval()
    dx = torch.randn(2, 20) * 0.2
    dy = torch.randn(2, 20) * 0.2
    dx[:, 0] = 0.0
    dy[:, 0] = 0.0
    mem_gr, stats_gr = build_episodic_grid_memory(op_gr, keys_hd, dx, dy, num_passes=2)
    assert stats_gr.slots > 0
    out_g, lock_g = rollout_episodic_grid(mem_gr, op_gr, keys_hd, dx, dy)
    assert out_g.shape == (2, 20, 12)
    assert lock_g[0] == 0
    torch.testing.assert_close(out_g.norm(dim=-1), torch.ones(2, 20), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not _HAS_EMERGENT_OPS, reason="Local emergent Lie-ReLU checkpoints absent")
def test_zero_data_calibration_and_synced_episodic_causality_and_dark_pi() -> None:
    hd_ck = torch.load(_RUN_DIR / "exp25_lie1d_hd_op.pt", map_location="cpu")
    op_hd = FreeLieReLU1DOperator(d_hd=32).eval()
    op_hd.load_state_dict(hd_ck["op"], strict=True)
    cal_s1 = op_hd.self_calibrate_atlas(n_bins=128, w_dir=hd_ck["W_dir"])
    assert cal_s1.self_cos > 0.995

    op_g = FreeLieReLU2DOperator(d_grid=24).eval()
    op_g.load_state_dict(
        torch.load(_RUN_DIR / "exp24_ops" / "A4_shell5_r52_s45.pt", map_location="cpu"),
        strict=True,
    )
    cal_t2 = op_g.self_calibrate_torus(n_bins=32)
    assert cal_t2.self_cos > 0.99
    assert 55.0 <= cal_t2.angle_deg <= 65.0

    # Build synced S^1 and T^2 maps on synthetic walks and verify causality + pure dark PI.
    torch.manual_seed(3)
    keys = torch.nn.functional.normalize(torch.randn(3, 32, 16), dim=-1)
    # Create shared visual landmarks between walks 0, 1, 2 so edges form.
    keys[1, 4:14] = keys[0, 10:20]
    keys[2, 8:18] = keys[0, 10:20]
    omega = torch.randn(3, 32) * 0.08
    omega[:, 0] = 0.0
    smap_hd, build_hd = build_synced_hd_map(op_hd, cal_s1, keys, omega, chunk_len=16)
    assert smap_hd.stats.slots > 0
    assert build_hd.shape == (3, 32)

    h_a, _, _ = rollout_synced_hd(smap_hd, op_hd, cal_s1, keys, omega)
    keys_fut = keys.clone()
    keys_fut[:, 12:] = torch.nn.functional.normalize(torch.randn_like(keys_fut[:, 12:]), dim=-1)
    h_b, _, _ = rollout_synced_hd(smap_hd, op_hd, cal_s1, keys_fut, omega)
    torch.testing.assert_close(h_a[:, :12], h_b[:, :12])

    mask_dark = torch.ones(3, 32)
    mask_dark[:, 12:] = 0.0
    h_dk_a, _, _ = rollout_synced_hd(smap_hd, op_hd, cal_s1, keys, omega, visible_mask=mask_dark)
    h_dk_b, _, _ = rollout_synced_hd(
        smap_hd, op_hd, cal_s1, keys_fut, omega, visible_mask=mask_dark
    )
    torch.testing.assert_close(h_dk_a, h_dk_b)

    dx = torch.randn(3, 32) * 0.25
    dy = torch.randn(3, 32) * 0.25
    dx[:, 0] = 0.0
    dy[:, 0] = 0.0
    smap_g, build_g = build_synced_grid_map(op_g, cal_t2, keys, dx, dy, chunk_len=16)
    assert smap_g.stats.slots > 0
    assert build_g.shape == (3, 32, 2)

    z_a, _, _ = rollout_synced_grid(smap_g, op_g, cal_t2, keys, dx, dy)
    z_b, _, _ = rollout_synced_grid(smap_g, op_g, cal_t2, keys_fut, dx, dy)
    torch.testing.assert_close(z_a[:, :12], z_b[:, :12])
    z_dk_a, _, _ = rollout_synced_grid(smap_g, op_g, cal_t2, keys, dx, dy, visible_mask=mask_dark)
    z_dk_b, _, _ = rollout_synced_grid(
        smap_g, op_g, cal_t2, keys_fut, dx, dy, visible_mask=mask_dark
    )
    torch.testing.assert_close(z_dk_a, z_dk_b)
