"""Unit and checkpoint integration tests for spatial_model.lie_mec."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from placecell_research.spatial_model.lie_mec import (
    FreeLieReLU1DOperator,
    FreeLieReLU2DOperator,
    MultiScaleLieMEC,
    SparseGlobalRemapAnchor,
    VisualRingAnchor,
    decode_ring_heading,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RUN_DIR = _REPO_ROOT / "runs" / "option_a_1214"
_HAS_TRAINED_CKPTS = all(
    (_RUN_DIR / rel).exists()
    for rel in (
        "exp25_lie1d_hd_op.pt",
        "exp25b_hd_emergent_lie1d_8w_fixed.pt",
        "exp24_ops/A4_shell5_r52_s45.pt",
        "exp25_e2e_zero_id_grid_g100.pt",
    )
)


def _build_tiny_mec(gains: tuple[float, ...] = (1.0, 0.7, 0.45)) -> MultiScaleLieMEC:
    torch.manual_seed(0)
    hd_op = FreeLieReLU1DOperator(d_hd=16)
    hd_anc = VisualRingAnchor(in_dim=12, hidden=32, n_units=16, dropout=0.0)
    grid_op = FreeLieReLU2DOperator(d_grid=12)
    grid_ancs = [SparseGlobalRemapAnchor(in_dim=12, hidden=64, k_win=8, d_grid=12) for _ in gains]
    return MultiScaleLieMEC(
        hd_operator=hd_op,
        hd_anchor=hd_anc,
        grid_operator=grid_op,
        grid_anchors=grid_ancs,
        gains=gains,
    ).eval()


def test_operators_and_anchors_shapes_and_unit_norms() -> None:
    torch.manual_seed(1)
    op1 = FreeLieReLU1DOperator(d_hd=16).eval()
    h0 = op1.live_origin()
    assert h0.shape == (16,)
    assert float(h0.norm()) == pytest.approx(1.0, abs=1e-5)
    with torch.no_grad():
        h1 = op1.step_angle(h0.unsqueeze(0), torch.tensor([0.5]))
    assert h1.shape == (1, 16)
    assert float(h1.norm()) == pytest.approx(1.0, abs=1e-5)

    op2 = FreeLieReLU2DOperator(d_grid=12).eval()
    lattice = op2.rollout_lattice(size=7, substeps_per_cell=2)
    assert lattice.shape == (7, 7, 12)
    torch.testing.assert_close(lattice.norm(dim=-1), torch.ones(7, 7), atol=1e-5, rtol=1e-5)

    hd_anc = VisualRingAnchor(in_dim=12, hidden=32, n_units=16, dropout=0.0).eval()
    gr_anc = SparseGlobalRemapAnchor(in_dim=12, hidden=64, k_win=8, d_grid=12).eval()
    obs = torch.randn(2, 5, 12)
    z_hd = hd_anc(obs)
    z_gr = gr_anc(obs)
    assert z_hd.shape == (2, 5, 16)
    assert z_gr.shape == (2, 5, 12)
    assert (z_gr >= 0).all()
    torch.testing.assert_close(z_gr.norm(dim=-1), torch.ones(2, 5), atol=1e-5, rtol=1e-5)


def test_mec_rollout_is_strictly_causal() -> None:
    mec = _build_tiny_mec(gains=(1.0, 0.7))
    obs = torch.randn(2, 12, 12)
    speed = torch.rand(2, 12) * 0.4
    omega = torch.randn(2, 12) * 0.1
    out_a = mec.rollout(obs, speed, omega)

    obs_mod = obs.clone()
    obs_mod[:, 6:] = torch.randn_like(obs_mod[:, 6:]) * 5.0
    out_b = mec.rollout(obs_mod, speed, omega)

    assert out_a.grid_codes_concat.shape == (2, 12, 24)
    assert len(out_a.grid_codes_by_scale) == 2
    torch.testing.assert_close(out_a.hd_codes[:, :6], out_b.hd_codes[:, :6])
    torch.testing.assert_close(out_a.heading_rad[:, :6], out_b.heading_rad[:, :6])
    torch.testing.assert_close(out_a.grid_codes_concat[:, :6], out_b.grid_codes_concat[:, :6])


def test_dark_mask_runs_pure_operator_path_integration() -> None:
    mec = _build_tiny_mec(gains=(1.0,))
    obs = torch.randn(2, 8, 12)
    speed = torch.rand(2, 8) * 0.3
    omega = torch.randn(2, 8) * 0.1
    dark_mask = torch.zeros(2, 8)
    dark_mask[:, 0] = 1.0

    out_dark_a = mec.rollout(obs, speed, omega, visible_mask=dark_mask)
    obs_future = obs.clone()
    obs_future[:, 1:] = torch.randn_like(obs_future[:, 1:]) * 10.0
    out_dark_b = mec.rollout(obs_future, speed, omega, visible_mask=dark_mask)

    torch.testing.assert_close(out_dark_a.hd_codes, out_dark_b.hd_codes)
    torch.testing.assert_close(out_dark_a.grid_codes_concat, out_dark_b.grid_codes_concat)


def test_validation_guards_fail_fast() -> None:
    with pytest.raises(ValueError, match="positive"):
        FreeLieReLU1DOperator(d_hd=0)
    with pytest.raises(ValueError, match="odd integer"):
        FreeLieReLU2DOperator(d_grid=8).rollout_lattice(size=6)
    with pytest.raises(ValueError, match="k_win"):
        SparseGlobalRemapAnchor(in_dim=8, hidden=16, k_win=16, d_grid=8)

    mec = _build_tiny_mec(gains=(1.0,))
    with pytest.raises(ValueError, match="speed shape"):
        mec.rollout(torch.randn(2, 5, 12), torch.zeros(2, 4), torch.zeros(2, 5))


@pytest.mark.skipif(not _HAS_TRAINED_CKPTS, reason="Local option_a_1214 checkpoints not present.")
def test_trained_zero_id_mec_checkpoints_load_and_roll_out() -> None:
    mec = MultiScaleLieMEC.from_checkpoints(
        hd_operator_path=_RUN_DIR / "exp25_lie1d_hd_op.pt",
        hd_anchor_path=_RUN_DIR / "exp25b_hd_emergent_lie1d_8w_fixed.pt",
        grid_operator_path=_RUN_DIR / "exp24_ops" / "A4_shell5_r52_s45.pt",
        grid_anchor_paths=[_RUN_DIR / "exp25_e2e_zero_id_grid_g100.pt"],
        gains=(1.00,),
    )
    w_dir, stats = mec.hd_operator.self_calibrate_phasor()
    assert w_dir.shape == (32, 2)
    assert stats["closure_cos"] > 0.98
    assert stats["live_units"] == 31
    assert stats["circle_err_med_deg"] < 2.0

    obs = torch.randn(2, 16, 64)
    speed = torch.full((2, 16), 0.3)
    omega = torch.full((2, 16), 0.05)
    out = mec.rollout(obs, speed, omega)
    assert out.hd_codes.shape == (2, 16, 32)
    assert out.grid_codes_concat.shape == (2, 16, 24)
    heading, resultant = decode_ring_heading(out.hd_codes, mec.w_dir)
    assert heading.shape == (2, 16)
    assert torch.isfinite(resultant).all()
