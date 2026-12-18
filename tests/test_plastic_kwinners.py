"""Unit and integration tests for local metaplastic k-Winners place memory."""

from __future__ import annotations

import pytest
import torch

from placecell_research.config.schema import SpatialModelConfig
from placecell_research.spatial_model.builder import ModelBuildContext, build_place_model
from placecell_research.spatial_model.plastic_kwinners import (
    CausalKeyNorm,
    PlasticKWinnersHead,
    PlasticPlaceEncoder,
    topk_relu_power,
)


def _tiny_encoder(code_dim: int = 32, hidden_dim: int = 32):
    config = SpatialModelConfig(
        encoder={"family": "lstm", "layer_sizes": [hidden_dim], "normalize_codes": False},
        predictor={"layer_sizes": [hidden_dim], "normalize_codes": False},
        sparsifier={"type": "none"},
        training={"code_dim": code_dim},
    )
    context = ModelBuildContext(
        num_actions=4, observation_dim=16, kinematics_dim=2, total_optimizer_steps=10
    )
    torch.manual_seed(7)
    return build_place_model(config, context).eval().encoder_stack


def test_causal_key_norm_modes_and_state_roundtrip() -> None:
    torch.manual_seed(0)
    seq = torch.randn(12, 32) + 2.5

    ln = CausalKeyNorm(32, mode="layernorm")
    streamed_ln = ln.stream(seq)
    torch.testing.assert_close(streamed_ln, ln.normalize(seq))
    assert ln.steps == 0
    torch.testing.assert_close(streamed_ln.norm(dim=-1), torch.ones(12), atol=1e-5, rtol=1e-5)

    for mode in ("causal_center", "causal_zscore"):
        norm = CausalKeyNorm(32, mode=mode)
        out_stream = norm.stream(seq)
        assert norm.steps == 12
        assert out_stream[0].norm().item() == pytest.approx(0.0, abs=1e-6)
        torch.testing.assert_close(
            out_stream[1:].norm(dim=-1), torch.ones(11), atol=1e-5, rtol=1e-5
        )

        norm_step = CausalKeyNorm(32, mode=mode)
        out_steps = torch.stack([norm_step.update_step(row) for row in seq], dim=0)
        torch.testing.assert_close(out_stream, out_steps)

        saved = norm.state_dict()
        restored = CausalKeyNorm(32, mode=mode)
        restored.load_state_dict(saved)
        torch.testing.assert_close(norm.normalize(seq), restored.normalize(seq))


@pytest.mark.parametrize("mode", ["ach_top1", "softwta"])
@pytest.mark.parametrize("key_norm", ["layernorm", "causal_center"])
def test_novelty_consolidation_unit_norm_and_sparsity(mode: str, key_norm: str) -> None:
    head = PlasticKWinnersHead(
        in_features=32,
        num_units=64,
        k_winners=6,
        mode=mode,
        key_norm=key_norm,
        seed=123,
    )
    g = torch.Generator().manual_seed(11)
    p_a = torch.randn(32, generator=g)
    p_b = torch.randn(32, generator=g)
    # Make p_b orthogonal to p_a so it must recruit distinct units
    p_b = p_b - (torch.dot(p_a, p_b) / torch.dot(p_a, p_a)) * p_a

    # First visit emits causal pre-update code, then recruits unit(s)
    expected_pre = head.encode(p_a)
    code_0, changed_0 = head.step(p_a, learn=True)
    if key_norm == "layernorm":
        torch.testing.assert_close(code_0, expected_pre)
    assert code_0.count_nonzero().item() <= 6
    assert (code_0 >= 0).all()
    assert len(changed_0) >= 1

    # Repeated visits to p_a strongly raise its response and consolidate its top unit
    for _ in range(4):
        head.step(p_a, learn=True)
    after_a_code = head.encode(p_a)
    top_a = int(after_a_code.argmax().item())
    w_top_a_before_b = head.weights[top_a].clone()
    usage_a_before_b = float(head.usage[top_a].item())
    assert usage_a_before_b > 0.3

    # Presenting orthogonal p_b must recruit different unit(s) without overwriting top_a
    for _ in range(5):
        head.step(p_b, learn=True)
    top_b = int(head.encode(p_b).argmax().item())
    assert top_b != top_a
    torch.testing.assert_close(head.weights[top_a], w_top_a_before_b, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(head.weights.norm(dim=-1), torch.ones(64), atol=1e-5, rtol=1e-5)

    # Read-only encode and learn=False step must never mutate weights or usage
    snap_w = head.weights.clone()
    snap_u = head.usage.clone()
    c_read = head.encode(p_a)
    c_step, changed_none = head.step(p_a, learn=False)
    assert len(changed_none) == 0
    torch.testing.assert_close(c_read, c_step)
    assert torch.equal(head.weights, snap_w)
    assert torch.equal(head.usage, snap_u)


def test_multiroom_frozen_linear_decoder_survives_room_b_without_reset() -> None:
    """Learning Room B in the same head preserves a frozen linear Room-A position decoder."""
    g = torch.Generator().manual_seed(99)
    dim = 64
    # Two orthogonal 2D spatial manifolds (Room A in dims 0..31, Room B in dims 32..63)
    basis_a = torch.randn(4, 32, generator=g)
    basis_b = torch.randn(4, 32, generator=g)

    def make_room(n: int, *, room: str) -> tuple[torch.Tensor, torch.Tensor]:
        xy = torch.rand(n, 2, generator=g) * 2.0 - 1.0
        feats_2d = torch.cat([xy, xy.sin(), xy.cos()], dim=-1)[:, :4]
        full = torch.zeros(n, dim)
        if room == "A":
            full[:, :32] = feats_2d @ basis_a
        else:
            full[:, 32:] = feats_2d @ basis_b
        return full, xy

    a_write, _ = make_room(180, room="A")
    a_fit, a_fit_xy = make_room(160, room="A")
    a_test, a_test_xy = make_room(120, room="A")
    b_write, _ = make_room(180, room="B")
    b_test, _ = make_room(120, room="B")

    head = PlasticKWinnersHead(
        in_features=dim,
        num_units=256,
        k_winners=12,
        mode="ach_top1",
        key_norm="layernorm",
        seed=42,
    )
    head.observe_sequence(a_write, learn=True)

    # Fit and freeze linear Ridge decoder D_A BEFORE Room B is ever visited
    x_fit = head.encode(a_fit).double()
    y_fit = a_fit_xy.double()
    mx, my = x_fit.mean(0), y_fit.mean(0)
    xc = x_fit - mx
    gram = xc.T @ xc + 1e-2 * torch.eye(256, dtype=torch.float64)
    w_dec = torch.linalg.solve(gram, xc.T @ (y_fit - my))

    def eval_frozen(codes: torch.Tensor, target_xy: torch.Tensor) -> float:
        pred = (codes.double() - mx) @ w_dec + my
        return float((pred - target_xy.double()).pow(2).sum(-1).mean().sqrt().item())

    rmse_before_b = eval_frozen(head.encode(a_test), a_test_xy)
    assert rmse_before_b < 0.35

    # Visit Room B with ZERO reset, then re-evaluate OLD frozen D_A on Room A
    head.observe_sequence(b_write, learn=True)
    codes_a_after = head.encode(a_test)
    codes_b_after = head.encode(b_test)
    rmse_after_b = eval_frozen(codes_a_after, a_test_xy)
    assert rmse_after_b < rmse_before_b + 0.15

    # Room A and Room B population codes must remain strongly separated
    mean_a = torch.nn.functional.normalize(codes_a_after.mean(0), dim=0)
    mean_b = torch.nn.functional.normalize(codes_b_after.mean(0), dim=0)
    assert float(torch.dot(mean_a, mean_b).item()) < 0.25


@pytest.mark.parametrize("source", ["pre_sparsifier", "place_codes", "hidden_state"])
@torch.inference_mode()
def test_plastic_place_encoder_integrates_with_frozen_encoder_stack(source: str) -> None:
    encoder = _tiny_encoder(code_dim=24, hidden_dim=32)
    frozen_before = {name: param.clone() for name, param in encoder.state_dict().items()}

    plastic = PlasticPlaceEncoder(
        encoder,
        num_units=64,
        k_winners=8,
        source=source,
        mode="ach_top1",
        key_norm="layernorm",
        seed=5,
    )
    frames = torch.randn(16, 16)
    for frame in frames:
        code, changed = plastic.observe(frame, learn=True)
        assert code.shape == (64,)
        assert code.count_nonzero().item() <= 8
        assert len(changed) <= 1

    assert plastic.head.usage.sum().item() > 0.0
    snap_w = plastic.head.weights.clone()
    snap_u = plastic.head.usage.clone()

    # begin_walk resets recurrent carry only; step-by-step recall matches batched recall
    plastic.begin_walk()
    batched = plastic.recall(frames)
    stepwise = []
    for frame in frames:
        code, changed = plastic.observe(frame, learn=False)
        assert len(changed) == 0
        stepwise.append(code)
    torch.testing.assert_close(torch.stack(stepwise, dim=0), batched, atol=2e-5, rtol=2e-5)

    # Synapses and frozen encoder parameters must remain completely untouched
    assert torch.equal(plastic.head.weights, snap_w)
    assert torch.equal(plastic.head.usage, snap_u)
    for name, param in encoder.state_dict().items():
        assert torch.equal(frozen_before[name], param)

    # State dict round-trip reproduces identical codes
    saved = plastic.head.state_dict()
    clone = PlasticPlaceEncoder(encoder, num_units=64, k_winners=8, source=source, seed=99)
    clone.head.load_state_dict(saved)
    torch.testing.assert_close(clone.recall(frames), batched)


def test_validation_guards() -> None:
    encoder = _tiny_encoder()
    with pytest.raises(ValueError, match="eval mode"):
        PlasticPlaceEncoder(encoder.train())
    with pytest.raises(ValueError, match="Unsupported source"):
        PlasticPlaceEncoder(encoder.eval(), source="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="k_winners"):
        topk_relu_power(torch.ones(4), 5)
    with pytest.raises(ValueError, match="Unsupported mode"):
        PlasticKWinnersHead(8, 16, k_winners=4, mode="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported key_norm"):
        CausalKeyNorm(8, mode="bad")  # type: ignore[arg-type]

    head = PlasticKWinnersHead(8, 16, k_winners=4)
    with pytest.raises(ValueError, match="one feature vector"):
        head.step(torch.ones(2, 8))
    with pytest.raises(ValueError, match="last dimension"):
        head.encode(torch.ones(2, 9))
