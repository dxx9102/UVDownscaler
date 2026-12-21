from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import xarray as xr

from uvdownscaler.checkpoint import load_checkpoint_payload, save_checkpoint_bundle
from uvdownscaler.cli import main
from uvdownscaler.config import ProjectConfig
from uvdownscaler.data import (
    NetCDFCatalog,
    ResidualStatistics,
    UVDownscalerDataset,
    UVDownscalerInferenceDataset,
    compute_training_statistics,
    parse_time_bound,
)
from uvdownscaler.errors import CheckpointCompatibilityError, DataValidationError
from uvdownscaler.gdex_report import (
    _shared_cell_validity,
    generate_gdex_report,
)
from uvdownscaler.models.deterministic import DeterministicUNet
from uvdownscaler.models.diffusion import EDMPrecond

START = "2023-01-01T00:00:00"
END = "2023-01-01T04:00:00"
GDEX_TIMES = [
    "2023-01-01T00:00:00",
    "2023-01-01T00:30:00",
    "2023-01-01T01:00:00",
    "2023-01-01T02:00:00",
    "2023-01-01T03:00:00",
    "2023-01-01T04:00:00",
]


@pytest.fixture(autouse=True)
def _single_thread_torch() -> Iterator[None]:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous_threads)


def _write_gdex(
    path: Path,
    *,
    latitude: np.ndarray | None = None,
    longitude: np.ndarray | None = None,
) -> None:
    times = np.asarray(GDEX_TIMES, dtype="datetime64[ns]")
    if latitude is None:
        latitude = np.linspace(3.75, -0.75, 10, dtype=np.float64)
    if longitude is None:
        longitude = np.linspace(-0.5, 3.5, 17, dtype=np.float64)
    lat_grid, lon_grid = np.meshgrid(latitude, longitude, indexing="ij")
    u = np.broadcast_to(
        (5.0 + 0.4 * lat_grid + 0.1 * lon_grid)[None, :, :],
        (times.size, latitude.size, longitude.size),
    ).astype(np.float32)
    v = np.broadcast_to(
        (3.0 - 0.2 * lat_grid + 0.15 * lon_grid)[None, :, :],
        (times.size, latitude.size, longitude.size),
    ).astype(np.float32)
    xr.Dataset(
        {
            "u10": (
                ("time", "latitude", "longitude"),
                u,
                {"units": "m s-1", "standard_name": "eastward_wind"},
            ),
            "v10": (
                ("time", "latitude", "longitude"),
                v,
                {"units": "m s-1", "standard_name": "northward_wind"},
            ),
        },
        coords={"time": times, "latitude": latitude, "longitude": longitude},
    ).to_netcdf(path, engine="netcdf4")


def _save_checkpoint_pair(project_config: ProjectConfig, tmp_path: Path) -> tuple[Path, Path]:
    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    deterministic_path = tmp_path / "deterministic.ckpt"
    deterministic = DeterministicUNet(
        base_channels=project_config.model.base_channels,
        depth=project_config.model.depth,
        time_embedding_dim=project_config.model.time_embedding_dim,
    )
    save_checkpoint_bundle(
        deterministic_path,
        stage="deterministic",
        model=deterministic,
        config=project_config,
        statistics=statistics,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
    )

    project_config.diffusion.sampler_steps = 2
    project_config.diffusion.ensemble_members = 2
    project_config.diffusion.member_chunk_size = 1
    project_config.diffusion.inference_batch_size = 2
    project_config.diffusion.seed = 7
    project_config.diffusion.sigma_min = 0.002
    project_config.diffusion.sigma_max = 2.0
    project_config.diffusion.rho = 7.0
    project_config.training.deterministic_checkpoint = str(deterministic_path)
    diffusion = EDMPrecond(
        sigma_data=1.0,
        condition_channels=10,
        base_channels=project_config.model.base_channels,
        depth=project_config.model.depth,
        time_embedding_dim=project_config.model.time_embedding_dim,
        head_mode="land_sea",
    )
    diffusion_path = save_checkpoint_bundle(
        tmp_path / "diffusion.ckpt",
        stage="diffusion",
        model=diffusion,
        config=project_config,
        statistics=statistics,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
        residual_statistics=ResidualStatistics(0.0, 0.0, 1.0),
        deterministic_model=deterministic,
    )
    return deterministic_path, diffusion_path


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_paired_denominators_equal(
    deterministic: dict[str, Any], diffusion: dict[str, Any]
) -> None:
    for region in ("all", "land", "sea"):
        for key in ("samples", "cells", "direction_cells"):
            assert deterministic["metrics"][region][key] == diffusion["metrics"][region][key]
    for month in deterministic["monthly"]:
        for region in ("all", "land", "sea"):
            for key in ("samples", "cells", "direction_cells"):
                assert (
                    deterministic["monthly"][month]["metrics"][region][key]
                    == diffusion["monthly"][month]["metrics"][region][key]
                )


def test_generate_gdex_report_writes_complete_artifacts_and_uses_no_hr_target(
    project_config: ProjectConfig,
    synthetic_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deterministic_checkpoint, diffusion_checkpoint = _save_checkpoint_pair(project_config, tmp_path)
    gdex_file = tmp_path / "gdex.nc"
    _write_gdex(gdex_file)
    mask_file = synthetic_root / project_config.data.static_file
    output_dir = tmp_path / "gdex-report"

    def fail_target_read(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("GDEX evaluation must not read high-resolution target values")

    monkeypatch.setattr(NetCDFCatalog, "load_sample_arrays", fail_target_read)

    paths = generate_gdex_report(
        project_config,
        deterministic_checkpoint=deterministic_checkpoint,
        diffusion_checkpoint=diffusion_checkpoint,
        gdex_file=gdex_file,
        mask_file=mask_file,
        start=START,
        end=END,
        output_dir=output_dir,
        device_request="cpu",
        limit=3,
        config_path=tmp_path / "config.yaml",
    )

    for key, path in paths.items():
        assert path.is_dir() if key == "figures_dir" else path.is_file()

    deterministic_metrics = _read_json(paths["deterministic_metrics"])
    diffusion_metrics = _read_json(paths["diffusion_metrics"])
    paired = _read_json(paths["paired_comparison"])
    alignment = _read_json(paths["alignment"])
    case_summary = _read_json(paths["case_summary"])
    metadata = _read_json(paths["metadata"])

    assert deterministic_metrics["samples"] == diffusion_metrics["samples"] == 3
    assert deterministic_metrics["period"] == {
        "start": START,
        "end": END,
        "end_exclusive": True,
    }
    assert sorted(deterministic_metrics["monthly"]) == ["2023-01"]
    _assert_paired_denominators_equal(deterministic_metrics, diffusion_metrics)
    assert paired["paired_samples"] == 3
    assert paired["checkpoint_compatibility"] == metadata["checkpoint_compatibility"]
    assert all(
        value
        for key, value in metadata["checkpoint_compatibility"].items()
        if isinstance(value, bool)
    )

    assert alignment["time_alignment"]["matched_times"] == 4
    assert alignment["time_alignment"]["temporal_interpolation"] is False
    assert alignment["matched_before_limit"] == 4
    assert alignment["selected_samples"] == 3
    assert alignment["limit"] == 3
    assert alignment["interpolation"]["boundary_mode"] == "reject"
    assert alignment["interpolation"]["boundary_extension_used"] is False
    assert alignment["interpolation"]["strictly_no_spatial_extrapolation"] is True
    assert alignment["interpolation"]["boundary_outside_points_total"] == 0
    boundary = alignment["interpolation"]["boundary_extension"]
    for coordinate in ("latitude", "longitude"):
        assert boundary[coordinate]["outside_points"] == 0
        assert boundary[coordinate]["below_source_points"] == 0
        assert boundary[coordinate]["above_source_points"] == 0
    assert metadata["validation"]["strictly_no_spatial_extrapolation"] is True
    assert metadata["boundary_extension_used"] is False
    assert metadata["boundary_outside_points_total"] == 0
    assert metadata["validation"]["shared_validity_for_both_models"] is True
    assert metadata["validation"]["d1_case_selection_independent_of_diffusion"] is True

    expected_metric_figures = {
        "regional_wind_metrics_comparison.png",
        "regional_wind_metrics_comparison.pdf",
        "monthly_wind_speed_comparison.png",
        "monthly_wind_speed_comparison.pdf",
        "monthly_wind_direction_comparison.png",
        "monthly_wind_direction_comparison.pdf",
    }
    assert expected_metric_figures <= {item.name for item in (output_dir / "figures").iterdir()}
    case_figures = list((output_dir / "figures" / "cases").iterdir())
    assert case_figures
    assert {path.suffix for path in case_figures} == {".png", ".pdf"}

    cases = case_summary["cases"]
    assert {case["label"] for case in cases} == {
        "typical",
        "best",
        "worst",
        "high_wind",
    }
    for case in cases:
        assert case["seed"] == 7 + case["index"] // 2
        assert case["batch_index"] == case["index"] // 2
        for figure in case["figures"]:
            assert (Path.cwd() / figure).is_file()

    summary = paths["summary"].read_text(encoding="utf-8")
    assert "nearest-edge" not in summary
    assert "严格内部双线性插值" in summary
    assert "不进行空间外推" in summary
    assert "training_statistics" in summary
    assert "figures/cases/" in summary
    assert str(Path.cwd()) not in summary
    assert str(tmp_path) not in summary
    assert all(Path(path).is_file() for path in metadata["output_files"])


def test_generate_gdex_report_rejects_outside_grid_before_inference(
    project_config: ProjectConfig,
    synthetic_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deterministic_checkpoint, diffusion_checkpoint = _save_checkpoint_pair(project_config, tmp_path)
    gdex_file = tmp_path / "gdex-outside.nc"
    _write_gdex(
        gdex_file,
        latitude=np.asarray([3.0, 2.0, 1.0, 0.0], dtype=np.float64),
        longitude=np.asarray([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
    )
    mask_file = synthetic_root / project_config.data.static_file
    output_dir = tmp_path / "gdex-report-rejected"

    import uvdownscaler.gdex_report as gdex_report_module

    def fail_inference(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("GDEX boundary validation must precede model inference")

    monkeypatch.setattr(gdex_report_module, "WindInference", fail_inference)

    with pytest.raises(
        ValueError, match=r"outside the GDEX source range|extrapolation is forbidden"
    ):
        generate_gdex_report(
            project_config,
            deterministic_checkpoint=deterministic_checkpoint,
            diffusion_checkpoint=diffusion_checkpoint,
            gdex_file=gdex_file,
            mask_file=mask_file,
            start=START,
            end=END,
            output_dir=output_dir,
            device_request="cpu",
            limit=3,
        )

    assert not output_dir.exists()


def test_d1_case_selection_is_independent_of_diffusion_predictions(
    project_config: ProjectConfig,
    synthetic_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deterministic_checkpoint, diffusion_checkpoint = _save_checkpoint_pair(project_config, tmp_path)
    gdex_file = tmp_path / "gdex.nc"
    _write_gdex(gdex_file)
    mask_file = synthetic_root / project_config.data.static_file

    import uvdownscaler.inference as inference_module

    original = inference_module.WindInference.diffusion_ensemble
    case_sets: list[list[tuple[str, int]]] = []

    for offset in (0.0, 500.0):

        def shifted_diffusion(
            self: Any,
            batch: dict[str, torch.Tensor],
            *,
            members: int | None = None,
            seed: int | None = None,
            deterministic: tuple[torch.Tensor, torch.Tensor] | None = None,
            shift: float = offset,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            member_values, mean_values = original(
                self,
                batch,
                members=members,
                seed=seed,
                deterministic=deterministic,
            )
            return member_values + shift, mean_values + shift

        monkeypatch.setattr(inference_module.WindInference, "diffusion_ensemble", shifted_diffusion)
        paths = generate_gdex_report(
            project_config,
            deterministic_checkpoint=deterministic_checkpoint,
            diffusion_checkpoint=diffusion_checkpoint,
            gdex_file=gdex_file,
            mask_file=mask_file,
            start=START,
            end=END,
            output_dir=tmp_path / f"case-selection-{offset:g}",
            device_request="cpu",
        )
        case_summary = _read_json(paths["case_summary"])
        case_sets.append([(case["label"], case["index"]) for case in case_summary["cases"]])

    assert case_sets[0] == case_sets[1]


def test_shared_cell_validity_rejects_bad_shapes_and_aligns_denominators() -> None:
    prediction = np.ones((2, 2, 3, 4), dtype=np.float32)
    target = np.ones_like(prediction)
    diffusion = np.ones_like(prediction)
    gdex_valid = np.ones((2, 3, 4), dtype=bool)
    mask = np.ones((3, 4), dtype=np.int8)
    mask[0, 0] = 0
    gdex_valid[0, 1, 1] = False
    target[0, 0, 2, 2] = np.nan
    diffusion[1, 1, 0, 0] = np.nan

    shared = _shared_cell_validity(prediction, diffusion, target, gdex_valid, mask)

    assert shared.dtype == np.bool_
    assert shared.shape == (2, 3, 4)
    assert not shared[0, 1, 1]
    assert not shared[0, 2, 2]
    assert not shared[1, 0, 0]
    assert shared[1, 2, 3]
    with pytest.raises(ValueError, match="Paired predictions"):
        _shared_cell_validity(prediction, diffusion[:, :1], target, gdex_valid, mask)


def test_inference_dataset_matches_training_dataset_and_never_reads_hr_target(
    project_config: ProjectConfig,
    synthetic_root: Path,
    tmp_path: Path,
) -> None:
    catalog = NetCDFCatalog(project_config)
    timestamp = parse_time_bound("2023-01-01T00:00:00")
    statistics = compute_training_statistics(catalog)

    for use_statistics in (False, True):
        selected_statistics = statistics if use_statistics else None
        supervised = UVDownscalerDataset(
            catalog,
            "val",
            selected_statistics,
            times=[timestamp],
        )[0]
        inference = UVDownscalerInferenceDataset(
            catalog,
            selected_statistics,
            times=[timestamp],
        )[0]
        assert set(inference) == {"wind", "terrain", "mask", "baseline", "time_features"}
        for key in inference:
            assert torch.equal(inference[key], supervised[key])

    high_file = synthetic_root / "uv10_2023_clipped_HR.nc"
    unavailable = high_file.with_suffix(".nc.unavailable")
    high_file.rename(unavailable)
    try:
        inference = UVDownscalerInferenceDataset(
            catalog,
            statistics,
            times=[timestamp],
        )[0]
        assert inference["wind"].shape == (3, 2, 9, 15)
    finally:
        unavailable.rename(high_file)


def _resave_payload(payload: dict[str, Any], path: Path) -> Path:
    torch.save(payload, path)
    return path


@pytest.mark.parametrize(
    ("mutation", "exception", "message"),
    [
        ("diffusion_head", CheckpointCompatibilityError, "diffusion_head_mode='land_sea'"),
        ("embedded_state", CheckpointCompatibilityError, "embedded deterministic tensor"),
        ("model_config", CheckpointCompatibilityError, "deterministic model configuration differs"),
        ("training_statistics", CheckpointCompatibilityError, "different training_statistics"),
        ("data_contract", CheckpointCompatibilityError, "different data_contract"),
    ],
)
def test_generate_gdex_report_rejects_inconsistent_checkpoint_pairs(
    project_config: ProjectConfig,
    synthetic_root: Path,
    tmp_path: Path,
    mutation: str,
    exception: type[Exception],
    message: str,
) -> None:
    deterministic_checkpoint, diffusion_checkpoint = _save_checkpoint_pair(project_config, tmp_path)
    gdex_file = tmp_path / "gdex.nc"
    _write_gdex(gdex_file)
    mask_file = synthetic_root / project_config.data.static_file
    payload = load_checkpoint_payload(diffusion_checkpoint)

    if mutation == "diffusion_head":
        payload["diffusion_head_mode"] = "shared"
    elif mutation == "embedded_state":
        state = payload["deterministic_model_state_dict"]
        key = next(iter(state))
        state[key] = state[key] + 1.0
    elif mutation == "model_config":
        payload["deterministic_model_config"]["deterministic_head_mode"] = "land_sea"
    elif mutation == "training_statistics":
        payload["training_statistics"]["target_wind"]["u_mean"] += 0.1
    elif mutation == "data_contract":
        payload["data_contract"]["terrain_normalization"] = "different-terrain-contract"
    else:
        raise AssertionError(f"Unknown mutation {mutation!r}")
    mutated_checkpoint = _resave_payload(payload, tmp_path / f"{mutation}.ckpt")

    with pytest.raises(exception, match=message):
        generate_gdex_report(
            project_config,
            deterministic_checkpoint=deterministic_checkpoint,
            diffusion_checkpoint=mutated_checkpoint,
            gdex_file=gdex_file,
            mask_file=mask_file,
            start=START,
            end=END,
            output_dir=tmp_path / f"rejected-{mutation}",
            device_request="cpu",
        )


def test_generate_gdex_report_rejects_checkpoint_grid_mismatch(
    project_config: ProjectConfig,
    synthetic_root: Path,
    tmp_path: Path,
) -> None:
    deterministic_checkpoint, diffusion_checkpoint = _save_checkpoint_pair(project_config, tmp_path)
    gdex_file = tmp_path / "gdex.nc"
    _write_gdex(gdex_file)
    mask_file = synthetic_root / project_config.data.static_file
    payload = load_checkpoint_payload(diffusion_checkpoint)
    payload["grid"]["latitude"] = payload["grid"]["latitude"] + 0.01
    shifted_checkpoint = _resave_payload(payload, tmp_path / "shifted-grid.ckpt")

    with pytest.raises(DataValidationError, match=r"align|match"):
        generate_gdex_report(
            project_config,
            deterministic_checkpoint=deterministic_checkpoint,
            diffusion_checkpoint=shifted_checkpoint,
            gdex_file=gdex_file,
            mask_file=mask_file,
            start=START,
            end=END,
            output_dir=tmp_path / "grid-mismatch",
            device_request="cpu",
        )


@pytest.mark.parametrize(
    ("mask_mutation", "message"),
    [
        ("nonbinary", "only binary values 0 and 1"),
        ("coordinates", r"align"),
    ],
)
def test_generate_gdex_report_rejects_incompatible_explicit_mask(
    project_config: ProjectConfig,
    synthetic_root: Path,
    tmp_path: Path,
    mask_mutation: str,
    message: str,
) -> None:
    deterministic_checkpoint, diffusion_checkpoint = _save_checkpoint_pair(project_config, tmp_path)
    gdex_file = tmp_path / "gdex.nc"
    _write_gdex(gdex_file)
    source_mask = synthetic_root / project_config.data.static_file
    with xr.open_dataset(source_mask, engine="netcdf4") as dataset:
        incompatible = dataset.load()
    if mask_mutation == "nonbinary":
        incompatible["land_sea_mask"].values[0, 0] = -1.0
    elif mask_mutation == "coordinates":
        incompatible = incompatible.assign_coords(lat=incompatible.lat.values + 0.01)
    else:
        raise AssertionError(f"Unknown mask mutation {mask_mutation!r}")
    incompatible_mask = tmp_path / f"{mask_mutation}-mask.nc"
    incompatible.to_netcdf(incompatible_mask, engine="netcdf4")

    with pytest.raises(DataValidationError, match=message):
        generate_gdex_report(
            project_config,
            deterministic_checkpoint=deterministic_checkpoint,
            diffusion_checkpoint=diffusion_checkpoint,
            gdex_file=gdex_file,
            mask_file=incompatible_mask,
            start=START,
            end=END,
            output_dir=tmp_path / f"mask-rejected-{mask_mutation}",
            device_request="cpu",
        )


def test_evaluate_gdex_cli_forwards_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "data:\n  root: ${UVDOWNSCALER_DATA_ROOT}\n"
        "split:\n  train_years: [2022]\n  val_years: [2023]\n  test_years: [2024]\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("UVDOWNSCALER_DATA_ROOT", str(tmp_path))
    calls: list[tuple[ProjectConfig, dict[str, Any]]] = []

    def generate(config: ProjectConfig, **kwargs: Any) -> dict[str, Path]:
        calls.append((config, kwargs))
        return {"summary": tmp_path / "summary.md", "figures_dir": tmp_path / "figures"}

    monkeypatch.setattr("uvdownscaler.cli.generate_gdex_report", generate)
    code = main(
        [
            "evaluate-gdex",
            "--config",
            str(config_path),
            "--deterministic-checkpoint",
            "deterministic.ckpt",
            "--diffusion-checkpoint",
            "diffusion.ckpt",
            "--gdex-file",
            "gdex.nc",
            "--mask-file",
            "fj_HR.nc",
            "--start",
            START,
            "--end",
            END,
            "--output-dir",
            "reports/gdex",
            "--device",
            "cuda",
            "--limit",
            "5",
            "--set",
            "diffusion.member_chunk_size=4",
        ]
    )

    assert code == 0
    assert len(calls) == 1
    config, kwargs = calls[0]
    assert config.data.root == str(tmp_path)
    assert config.diffusion.member_chunk_size == 4
    assert kwargs == {
        "deterministic_checkpoint": "deterministic.ckpt",
        "diffusion_checkpoint": "diffusion.ckpt",
        "gdex_file": "gdex.nc",
        "mask_file": "fj_HR.nc",
        "start": START,
        "end": END,
        "output_dir": Path("reports/gdex"),
        "device_request": "cuda",
        "limit": 5,
        "config_path": config_path,
    }
    assert json.loads(capsys.readouterr().out) == {
        "summary": str(tmp_path / "summary.md"),
        "figures_dir": str(tmp_path / "figures"),
    }
