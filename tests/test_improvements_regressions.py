"""Regression tests for performance, correctness, CLI, and standalone script improvements."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
from typer.testing import CliRunner

from placecell_research.analysis.base import AnalysisInput
from placecell_research.analysis.episode_dynamics import select_episode_index
from placecell_research.artifacts.manifests import ArtifactManifest
from placecell_research.artifacts.registry import ArtifactRegistry
from placecell_research.config.schema import (
    ExperimentConfig,
    ObjectiveConfig,
    SpatialModelConfig,
)
from placecell_research.datasets.dataset import build_training_dataloaders
from placecell_research.datasets.schema import (
    ACTIONS_KEY,
    HEADING_KEY,
    KINEMATICS_KEY,
    LATENT_KEY,
    LENGTH_KEY,
    POSITION_KEY,
    SOURCE_SEED_KEY,
    TERMINATED_KEY,
    TRUNCATED_KEY,
    VALID_MASK_KEY,
    DatasetSummary,
)
from placecell_research.datasets.zarr_io import save_dataset_zarr_atomic
from placecell_research.launch.cli import app
from placecell_research.measures.decoding import scores, shift_control
from placecell_research.measures.traversal import (
    episode_spans,
    hits_per_traversal,
    shifted_hit_rates,
    shifted_index,
    traversal_table,
)
from placecell_research.objectives.registry import build_objectives
from placecell_research.reproduce import execute
from placecell_research.reproduce.execute import submit_to_slurm
from placecell_research.reproduce.plan import Step, build_plan
from placecell_research.spatial_model.builder import ModelBuildContext, build_place_model
from placecell_research.stages._analyze_model_run import execute_comparative_work_items
from placecell_research.stages.analyze_model import AnalysisSourceReference, CollectionPlan
from placecell_research.training.checkpointing import save_checkpoint
from placecell_research.training.loop import TrainLoopConfig, train_model
from placecell_research.training.optimizer import build_optimizer
from placecell_research.training.scheduling import build_scheduler
from placecell_research.utils.seeds import seed_everything

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = REPO_ROOT / "configs"


def _load_minimal_module():
    spec = importlib.util.spec_from_file_location(
        "place_cells_regression", REPO_ROOT / "minimal" / "place_cells.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_slurm_resume_chains_onto_highest_numeric_job_id(tmp_path: Path, monkeypatch) -> None:
    """Resumed SLURM submissions must sort lane tails by numeric job_id, not step name."""
    state_dir = tmp_path / "runs" / "reproduce"
    state_dir.mkdir(parents=True)
    # Alphabetically "z_step" comes after "a_step", so dict iteration puts 101 last unless sorted.
    (state_dir / "slurm_jobs.json").write_text(
        json.dumps(
            {
                "a_step": {"job_id": "102", "lane": 0, "gpu": True},
                "z_step": {"job_id": "101", "lane": 0, "gpu": True},
            },
            sort_keys=True,
        )
    )
    monkeypatch.setattr(
        execute, "_active_job_states", lambda _ids: {"101": "PENDING", "102": "PENDING"}
    )
    monkeypatch.setattr(
        execute, "default_launcher_overrides", lambda overrides, _profile: overrides
    )
    monkeypatch.setattr(execute, "run_sbatch", lambda _path: "Submitted batch job 103\n")
    captured_dependencies: list[str] = []

    def fake_write_script(script_dir: Path, script_text: str, *, stem: str) -> Path:
        script_dir.mkdir(parents=True, exist_ok=True)
        path = script_dir / f"{stem}.sh"
        path.write_text(script_text)
        return path

    def fake_render_script(launcher, *, dependency, **_):
        del launcher
        captured_dependencies.append(str(dependency))
        return "#!/bin/bash\n"

    monkeypatch.setattr(execute, "write_slurm_script", fake_write_script)
    monkeypatch.setattr(execute, "render_slurm_script", fake_render_script)

    config = CONFIG_ROOT / "thesis" / "baseline.yaml"
    steps = [
        Step("a_step", "train", config, ("pipeline",), (), environment_kind="miniworld"),
        Step("z_step", "train", config, ("pipeline",), (), environment_kind="miniworld"),
        Step("next_step", "train", config, ("pipeline",), (), environment_kind="miniworld"),
    ]
    submit_to_slurm(
        steps,
        profile="hpc3",
        repo_root=tmp_path,
        state_dir=state_dir,
        launcher_overrides=["launcher.max_concurrent_gpu_jobs=1"],
        dry_run=False,
        echo=lambda _msg: None,
    )
    assert captured_dependencies == ["afterany:102"]


def test_build_plan_rejects_empty_selection_and_seed_intersection() -> None:
    with pytest.raises(ValueError, match="No reproduction jobs match"):
        build_plan(CONFIG_ROOT, only=["winners_1"], seeds=[1])


def test_rnn_biases_are_excluded_from_weight_decay() -> None:
    config = SpatialModelConfig()
    config.encoder.layer_sizes = [16, 16]
    config.predictor.layer_sizes = [16]
    config.training.code_dim = 16
    config.training.weight_decay = 1e-4
    config.training.optimizer = "adamw"
    config.objectives = {"prediction_cosine": ObjectiveConfig(type="prediction_alignment")}
    model = build_place_model(
        config,
        ModelBuildContext(
            num_actions=3, observation_dim=8, kinematics_dim=2, total_optimizer_steps=4
        ),
    )
    objectives = build_objectives(model, config)
    optimizer, _ = build_optimizer(model, objectives.auxiliary_heads, config.training)
    decayed_ids = {
        id(param)
        for group in optimizer.param_groups
        if group["weight_decay"] > 0.0
        for param in group["params"]
    }
    rnn_bias_count = 0
    for name, param in model.named_parameters():
        leaf = name.rsplit(".", 1)[-1]
        if leaf.startswith("bias_"):
            rnn_bias_count += 1
            assert id(param) not in decayed_ids, f"RNN bias {name} should not receive weight decay"
    assert rnn_bias_count > 0


def test_weights_only_resume_resets_step_count_and_skips_selector_on_non_eval_epochs(
    tmp_path: Path,
) -> None:
    config = SpatialModelConfig()
    config.encoder.layer_sizes = [8]
    config.predictor.layer_sizes = [8]
    config.training.code_dim = 8
    config.training.epochs = 4
    config.training.batch_size = 2
    config.training.optimizer = "adamw"
    config.training.selection.tie_break_metric = "loss/total"
    config.objectives = {"prediction_cosine": ObjectiveConfig(type="prediction_alignment")}
    context = ModelBuildContext(
        num_actions=3, observation_dim=4, kinematics_dim=2, total_optimizer_steps=4
    )
    model = build_place_model(config, context)
    objectives = build_objectives(model, config)
    optimizer, _ = build_optimizer(model, objectives.auxiliary_heads, config.training)
    scheduler = build_scheduler(optimizer, config.training)

    parent_ckpt = tmp_path / "parent.pt"
    save_checkpoint(
        parent_ckpt,
        model,
        objectives.auxiliary_heads,
        optimizer,
        scheduler,
        epoch=99,
        step=500,
        metrics={},
    )

    teacher_steps: list[int] = []
    original_update_teacher = model.update_teacher

    def record_teacher_step(step: int) -> None:
        teacher_steps.append(step)
        original_update_teacher(step)

    model.update_teacher = record_teacher_step

    batch = {
        "latent": torch.randn(2, 4, 4),
        "actions": torch.randint(0, 3, (2, 4)),
        "kinematics": torch.randn(2, 4, 2),
        "valid_steps": torch.ones(2, 4, dtype=torch.bool),
    }

    eval_epochs_seen: list[int] = []

    def evaluate_fn(*_args) -> dict[str, float]:
        eval_idx = len(eval_epochs_seen)
        eval_epochs_seen.append(eval_idx)
        score = 1.0 if eval_idx == 0 else 2.0
        return {
            "validation.total_loss": score,
            "validation.xy_decode_rmse": score,
        }

    run_dir = tmp_path / "resumed"
    result = train_model(
        model=model,
        built_objectives=objectives,
        model_config=config,
        train_loader=[batch],
        validation_loader=[batch],
        loop_config=TrainLoopConfig(
            training=config.training,
            checkpoint_dir=run_dir,
            device=torch.device("cpu"),
            resume_checkpoint=parent_ckpt,
            resume_policy="weights_only",
            eval_every_n_epochs=4,
        ),
        evaluate_fn=evaluate_fn,
    )
    # Teacher updates must restart at step 0, not inherit parent's step 500.
    assert teacher_steps == [0, 1, 2, 3]
    # Epoch 0 and epoch 3 (final) are evaluated; best_primary must be saved at epoch 0 (not 1 or 2).
    assert len(eval_epochs_seen) == 2
    assert result.best_primary_path is not None
    saved_best = torch.load(result.best_primary_path, map_location="cpu", weights_only=False)
    assert saved_best["epoch"] == 0


def test_seed_everything_seeds_cuda_all_and_mps(monkeypatch) -> None:
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda s: calls.append(("cuda", s)))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "manual_seed", lambda s: calls.append(("mps", s)))

    seed_everything(123)
    assert calls == [("cuda", 123), ("mps", 123)]


def _write_encoded_dataset(
    registry: ArtifactRegistry,
    tmp_path: Path,
    artifact_id: str,
    *,
    num_episodes: int,
    episode_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    stage_dir = tmp_path / f"stage_{artifact_id}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    latents = np.stack(
        [np.full((episode_length, 4), float(idx), dtype=np.float32) for idx in range(num_episodes)]
    )
    positions = np.stack(
        [
            np.stack([np.linspace(0, 1, episode_length), np.full(episode_length, float(idx))], -1)
            for idx in range(num_episodes)
        ]
    ).astype(np.float32)
    arrays = {
        LATENT_KEY: latents,
        ACTIONS_KEY: np.zeros((num_episodes, episode_length), dtype=np.int64),
        POSITION_KEY: positions,
        HEADING_KEY: np.zeros((num_episodes, episode_length), dtype=np.float32),
        KINEMATICS_KEY: np.zeros((num_episodes, episode_length, 2), dtype=np.float32),
        VALID_MASK_KEY: np.ones((num_episodes, episode_length), dtype=bool),
        LENGTH_KEY: np.full((num_episodes,), episode_length, dtype=np.int64),
        TERMINATED_KEY: np.zeros((num_episodes,), dtype=bool),
        TRUNCATED_KEY: np.ones((num_episodes,), dtype=bool),
        SOURCE_SEED_KEY: np.arange(num_episodes, dtype=np.int64),
    }
    save_dataset_zarr_atomic(
        stage_dir / "dataset.zarr",
        arrays,
        DatasetSummary(
            env_id="MiniWorld-WallGapAsymLarge-v0",
            num_episodes=num_episodes,
            episode_length=episode_length,
            num_actions=3,
            modalities=["latent"],
        ),
    )
    ArtifactManifest(
        artifact_id=artifact_id,
        artifact_type="encoded_dataset",
    ).write(stage_dir / "manifest.json")
    registry.register_directory("encoded_dataset", artifact_id, stage_dir)
    registry.mark_artifact_completed("encoded_dataset", artifact_id)
    return latents, positions


def _write_split(
    registry: ArtifactRegistry, tmp_path: Path, artifact_id: str, payload: dict[str, list[int]]
) -> None:
    stage_dir = tmp_path / f"stage_{artifact_id}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "split_indices.json").write_text(json.dumps(payload))
    ArtifactManifest(
        artifact_id=artifact_id,
        artifact_type="split_set",
    ).write(stage_dir / "manifest.json")
    registry.register_directory("split_set", artifact_id, stage_dir)
    registry.mark_artifact_completed("split_set", artifact_id)


def test_preloaded_training_dataloaders_disable_worker_duplication(tmp_path: Path) -> None:
    registry = ArtifactRegistry(tmp_path / "artifacts")
    _write_encoded_dataset(registry, tmp_path, "ds_test", num_episodes=4, episode_length=6)
    _write_split(
        registry,
        tmp_path,
        "split_test",
        {"train_episode_ids": [0, 1], "validation_episode_ids": [2, 3]},
    )
    config = ExperimentConfig()
    config.dataset.artifact_id = "ds_test"
    config.dataset.artifact_type = "encoded_dataset"
    config.splits.artifact_id = "split_test"
    config.spatial_model.inputs.observation_source = "latent"
    config.spatial_model.training.num_workers = 8
    config.spatial_model.training.batch_size = 2

    train_loader, validation_loader, *_ = build_training_dataloaders(
        config, artifact_root=tmp_path / "artifacts"
    )
    assert isinstance(train_loader, DataLoader)
    assert train_loader.num_workers == 0
    assert validation_loader.num_workers == 0


def test_combined_episode_dynamics_preselects_single_episode(tmp_path: Path, monkeypatch) -> None:
    registry = ArtifactRegistry(tmp_path / "artifacts")
    latents, positions = _write_encoded_dataset(
        registry, tmp_path, "ds_comb", num_episodes=5, episode_length=5
    )
    split_ids = [4, 2, 0, 3, 1]
    _write_split(registry, tmp_path, "split_comb", {"test_episode_ids": split_ids})

    valid_all = np.ones((len(split_ids), 5), dtype=bool)
    expected_split_index = select_episode_index(
        valid_all, requested_episode_index=-1, random_seed=7
    )
    expected_dataset_id = split_ids[expected_split_index]

    seen_plans: list[CollectionPlan] = []

    def fake_build_analysis_input(reference, *, collection_plan, **_kwargs):
        seen_plans.append(collection_plan)
        return AnalysisInput(
            representation=np.ones((1, 5, 4), dtype=np.float32),
            position_xy=positions[expected_dataset_id][None],
            heading=np.zeros((1, 5), dtype=np.float32),
            kinematics=None,
            actions=None,
            valid_mask=np.ones((1, 5), dtype=bool),
            source_name=reference.source_name,
            label=reference.label,
            split_name=reference.split_name,
            latent=latents[expected_dataset_id][None],
            metadata={"env_id": "MiniWorld-WallGapAsymLarge-v0"},
        )

    monkeypatch.setattr(
        "placecell_research.stages._analyze_model_run.validate_artifact_compatibility",
        lambda *_a, **_kw: None,
    )
    refs = [
        AnalysisSourceReference(
            label="encoder_place_cells",
            source_name="encoder.place_codes",
            model_artifact_id="m1",
            dataset_artifact_id="ds_comb",
            dataset_artifact_type="encoded_dataset",
            split_artifact_id="split_comb",
            split_name="test",
        )
    ]
    comparative_results = {}
    execute_comparative_work_items(
        [
            (
                "combined_example_episode",
                {
                    "module": "combined_episode_dynamics",
                    "example_episode_index": -1,
                    "example_episode_random_seed": 7,
                },
                refs,
            )
        ],
        single_results={},
        comparative_results=comparative_results,
        analysis_config={"max_cost_tier": "standard"},
        analysis_workspace=tmp_path / "workspace",
        partial_analysis_dir=tmp_path / "partial",
        run_directory=SimpleNamespace(),
        registry=registry,
        device=torch.device("cpu"),
        model_cache={},
        batch_size=4,
        analysis_max_episodes=None,
        used_input_artifact_ids=set(),
        progress=SimpleNamespace(advance=lambda **_kw: None),
        make_collection_plan=CollectionPlan,
        required_comparative_batch_keys=lambda _payload: ["latent", "rgb"],
        build_analysis_input=fake_build_analysis_input,
        snapshot_partial_and_refresh=lambda *_a, **_kw: None,
        preserve_workspace_and_refresh=lambda *_a, **_kw: None,
    )
    assert len(seen_plans) == 1
    assert seen_plans[0].episode_ids == (expected_dataset_id,)
    result = next(iter(comparative_results.values()))
    assert result.metrics["selected_episode_index"] == float(expected_split_index)


def test_compressed_shifted_hit_rates_match_uncompressed_reference() -> None:
    rng = np.random.default_rng(11)
    num_units, num_bins, steps_per_ep, num_eps = 5, 16, 40, 6
    total_steps = steps_per_ep * num_eps
    field_masks = rng.random((num_units, num_bins)) < 0.25
    strong_all = rng.random((total_steps, num_units)) < 0.2
    spatial_bins = rng.integers(0, num_bins, size=total_steps, dtype=np.int64)
    episode_ids = np.repeat(np.arange(num_eps, dtype=np.int64), steps_per_ep)
    segment_start = np.zeros(total_steps, dtype=bool)
    segment_start[::steps_per_ep] = True
    starts, lengths = episode_spans(episode_ids)
    units = list(range(num_units))

    actual = shifted_hit_rates(
        field_masks, strong_all, spatial_bins, segment_start, units, starts, lengths, 13, 4
    )
    ref_rng = np.random.default_rng(0)
    expected = np.full((num_units, 13), np.nan, dtype=np.float32)
    for shift_idx in range(13):
        idx = shifted_index(starts, lengths, ref_rng)
        for unit in units:
            in_field = field_masks[unit][spatial_bins]
            start_indices, _ = traversal_table(in_field, segment_start)
            if start_indices.size == 0:
                continue
            expected[unit, shift_idx] = hits_per_traversal(
                in_field & strong_all[:, unit][idx], start_indices
            ).mean()
    np.testing.assert_array_equal(actual, expected)


def test_decoding_guards_constant_targets_and_empty_shift_control() -> None:
    pred = np.ones((4, 2), dtype=np.float32)
    const_target = np.full((4, 2), 3.0, dtype=np.float32)
    result = scores(pred, const_target, "position")
    assert result["rmse"] == pytest.approx(2.0)
    assert math.isnan(result["r2"])

    empty = shift_control(np.zeros((0, 2), dtype=np.float32), [])
    assert empty.shape == (0, 2)


def test_cli_version_flag() -> None:
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "placecell-research" in result.stdout


def test_minimal_hardening_edge_cases(tmp_path: Path) -> None:
    if importlib.util.find_spec("miniworld") is None:
        pytest.skip("minimal/place_cells.py needs MiniWorld")
    place_cells = _load_minimal_module()

    # 1. winners > code_dim returns pre_competition instead of crashing in topk.
    pre = torch.randn(2, 5, 16)
    torch.testing.assert_close(place_cells.competition(pre, 512), pre)

    # 2. --smoke shrinks width even for wide thesis conditions, while preserving untrained epochs=1.
    wide_smoke = place_cells.parse_args(["--smoke", "--condition", "encoder_512_predictor_512"])
    assert (wide_smoke.encoder_width, wide_smoke.predictor_width) == (64, 64)
    untrained_smoke = place_cells.parse_args(["--smoke", "--condition", "untrained"])
    assert untrained_smoke.epochs == 1

    # 3. save_activity_figure handles an episode with zero active units cleanly.
    walls = np.array([[[0.0, 0.0], [1.0, 1.0]]], dtype=np.float32)
    place_cells.save_activity_figure(
        tmp_path,
        episode=0,
        code=np.zeros((10, 8), dtype=np.float32),
        position=np.zeros((10, 2), dtype=np.float32),
        rate_maps=np.full((8, place_cells.SPATIAL_BINS, place_cells.SPATIAL_BINS), np.nan),
        walls=walls,
    )
    assert (tmp_path / "activity_episode.png").is_file()

    # 4. Chunked rate_maps_and_spatial_information is invariant to unit_chunk.
    rng = np.random.default_rng(2)
    codes = np.maximum(rng.normal(size=(3, 60, 16)).astype(np.float32), 0.0)
    pos = rng.uniform((-24, -30), (24, 36), (3, 60, 2)).astype(np.float32)
    a = place_cells.rate_maps_and_spatial_information(codes, pos, shuffles=7, unit_chunk=5)
    b = place_cells.rate_maps_and_spatial_information(codes, pos, shuffles=7, unit_chunk=64)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
