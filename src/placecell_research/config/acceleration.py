"""Compatibility checks for explicit GPU training modes."""

from .context_channels import TRANSITION_KINEMATICS_CHANNELS
from .schema import SpatialModelConfig, SpatialTrainingConfig


def validate_acceleration(
    model: SpatialModelConfig, training: SpatialTrainingConfig, device: str
) -> None:
    mode = training.acceleration
    if mode == "native":
        return
    required_device = mode.split("_")[0]
    if device != "auto" and device.split(":")[0] != required_device:
        raise ValueError(f"{mode} requires {required_device}, got {device}. Use native instead.")
    if mode in ("cuda_fused", "mps_fused", "mps_mixed"):
        if training.batch_size % 16:
            raise ValueError(f"{mode} requires training.batch_size to be a multiple of 16.")
        for temporal in (model.encoder, model.predictor):
            width = {"lstm": 1024, "gru": 512}.get(temporal.family)
            if (
                width is None
                or set(temporal.layer_sizes) != {width}
                or temporal.adaptive_state_alpha is not None
                or temporal.state_tau != 1
            ):
                raise ValueError(f"{mode} requires standard LSTM-1024 or GRU-512 layers.")
    if mode == "mps_mixed" and (training.gradient_clip_mode != "global" or model.cell_type_heads):
        raise ValueError("mps_mixed requires global clipping without separate cell-type heads.")
    if mode in ("mps_fused", "mps_mixed"):
        return

    # Capture only the stateless, full-sequence path. Warm-up must not update a controller
    # or advance randomness, and replay cannot follow Python decisions about trainability.
    if (
        training.phases
        or training.bptt_window
        or training.predictor_update_interval != 1
        or training.gradient_clip_mode != "global"
        or training.optimizer not in ("adam", "adamw")
    ):
        raise ValueError(
            f"{mode} requires Adam or AdamW, global clipping, full sequences, "
            "no phases and predictor_update_interval=1."
        )
    inputs = model.inputs
    if (
        inputs.observation_source != "latent"
        or inputs.encoder_context_channels
        or inputs.predictor_input_mode != "encoder"
        or set(inputs.predictor_context_channels) - TRANSITION_KINEMATICS_CHANNELS - {"action"}
        or inputs.kinematics_velocity_scale != 1
        or inputs.input_corruption.enabled
        or inputs.visual_masking.stride != 1
        or inputs.visual_masking.blackout_probability
        or model.regularization.sites
        or model.code_blocks
        or model.predictor_free_partition_fraction
        or model.teacher_student.predictor_ema
        or model.cell_type_heads
        or any(
            t.family not in ("lstm", "gru")
            or t.backbone_type != "identity"
            or t.dropout
            or t.slow_leak_alpha
            or t.adaptive_state_alpha is not None
            or t.state_tau != 1
            for t in (model.encoder, model.predictor)
        )
    ):
        raise ValueError(f"{mode} requires the unmasked latent LSTM/GRU sequence model.")
    for sparsifier in (model.sparsifier, model.predictor_sparsifier):
        if (
            sparsifier.type not in ("none", "kwinners")
            or sparsifier.kwinners_boost_strength
            or sparsifier.kwinners_balance_bias_rate
            or sparsifier.kwinners_selection_noise_scale
            or sparsifier.kwinners_k_anneal_start
        ):
            raise ValueError(f"{mode} requires fixed k-winners or no sparsifier.")
    if (
        model.prediction_bootstrap.enabled
        or model.inverse_dynamics.enabled
        or model.orthonormality.encoder_weight
        or model.orthonormality.predictor_weight
        or any(
            obj.type not in ("prediction_alignment", "vicreg")
            or obj.loss_type not in ("cosine", "mse")
            or obj.anchor_stride != 1
            for obj in model.objectives.values()
        )
    ):
        raise ValueError(f"{mode} supports one-step cosine/MSE prediction and dense VICReg.")
