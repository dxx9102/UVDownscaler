from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from uvdownscaler.checkpoint import load_checkpoint_payload, save_checkpoint_bundle
from uvdownscaler.config import ProjectConfig
from uvdownscaler.data import (
    NetCDFCatalog,
    ResidualStatistics,
    compute_training_statistics,
)
from uvdownscaler.models.deterministic import DeterministicUNet
from uvdownscaler.models.diffusion import EDMPrecond
from uvdownscaler.period_report import generate_period_report

START = "2023-01-01T01:00:00"
END = "2024-01-01T03:00:00"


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
    project_config.diffusion.inference_batch_size = 1
    project_config.diffusion.seed = 7
    project_config.diffusion.sigma_min = 0.002
    project_config.diffusion.sigma_max = 80.0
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


def test_generate_period_report_writes_metrics_figures_and_case_summary(
    project_config: ProjectConfig, tmp_path: Path
) -> None:
    deterministic_checkpoint, diffusion_checkpoint = _save_checkpoint_pair(project_config, tmp_path)
    output_dir = tmp_path / "report"

    paths = generate_period_report(
        project_config,
        deterministic_checkpoint=deterministic_checkpoint,
        diffusion_checkpoint=diffusion_checkpoint,
        start=START,
        end=END,
        output_dir=output_dir,
        device_request="cpu",
    )

    for key, path in paths.items():
        assert path.is_dir() if key == "figures" else path.is_file()
    assert paths["figures"] == (output_dir / "figures").resolve()
    deterministic_metrics = _read_json(paths["deterministic_metrics"])
    diffusion_metrics = _read_json(paths["diffusion_metrics"])
    case_summary = _read_json(paths["case_summary"])
    metadata = _read_json(paths["metadata"])

    assert deterministic_metrics["stage"] == "deterministic"
    assert diffusion_metrics["stage"] == "diffusion"
    assert deterministic_metrics["split"] == diffusion_metrics["split"] == "period"
    assert deterministic_metrics["samples"] == diffusion_metrics["samples"] == 4
    assert diffusion_metrics["ensemble_members"] == 2
    expected_period = {
        "start": START,
        "end": END,
        "end_exclusive": True,
    }
    assert deterministic_metrics["period"] == diffusion_metrics["period"] == expected_period
    assert deterministic_metrics["monthly"]["2023-01"]["samples"] == 3
    assert deterministic_metrics["monthly"]["2024-01"]["samples"] == 1
    assert {month: values["samples"] for month, values in diffusion_metrics["monthly"].items()} == {
        "2023-01": 3,
        "2024-01": 1,
    }
    for region in ("all", "land", "sea"):
        for metric, expected in deterministic_metrics["baseline_metrics"][region].items():
            assert diffusion_metrics["baseline_metrics"][region][metric] == pytest.approx(
                expected, rel=1e-6, abs=1e-9
            )

    expected_metric_figures = {
        "regional_wind_metrics_comparison.png",
        "regional_wind_metrics_comparison.pdf",
        "monthly_wind_speed_comparison.png",
        "monthly_wind_speed_comparison.pdf",
        "monthly_wind_direction_comparison.png",
        "monthly_wind_direction_comparison.pdf",
    }
    figures_dir = output_dir / "figures"
    assert expected_metric_figures <= {path.name for path in figures_dir.iterdir()}

    cases = case_summary["cases"]
    assert cases
    assert case_summary["period"] == expected_period
    for case in cases:
        assert 0 <= case["index"] < 4
        assert START <= case["timestamp"] < END
        assert case["batch_index"] == case["index"]
        assert case["seed"] == 7 + case["index"]
        for path in (
            figures_dir / "cases" / f"{case['label']}.png",
            figures_dir / "cases" / f"{case['label']}.pdf",
        ):
            assert path.is_file()

    summary = paths["summary"].read_text(encoding="utf-8")
    assert START in summary
    assert END in summary
    assert "2 个成员" in summary
    assert "regional_wind_metrics_comparison.png" in summary
    assert "monthly_wind_speed_comparison.png" in summary
    assert "monthly_wind_direction_comparison.png" in summary

    assert metadata["period"] == expected_period
    assert metadata["samples"] == 4
    assert metadata["monthly_samples"] == {"2023-01": 3, "2024-01": 1}
    assert metadata["inputs"]["diffusion_head_mode"] == "land_sea"
    assert metadata["diffusion_sampling"]["ensemble_members"] == 2
    assert metadata["diffusion_sampling"]["sampler_steps"] == 2
    assert all(metadata["validation"].values())
    assert metadata["cases"] == cases
    assert all(Path(path).is_file() for path in metadata["output_files"])


def test_generate_period_report_rejects_invalid_diffusion_head_mode(
    project_config: ProjectConfig, tmp_path: Path
) -> None:
    deterministic_checkpoint, diffusion_checkpoint = _save_checkpoint_pair(project_config, tmp_path)
    payload = load_checkpoint_payload(diffusion_checkpoint)
    payload["diffusion_head_mode"] = "shared"
    shared_checkpoint = tmp_path / "shared.ckpt"
    torch.save(payload, shared_checkpoint)

    with pytest.raises(ValueError, match="diffusion_head_mode='land_sea'"):
        generate_period_report(
            project_config,
            deterministic_checkpoint=deterministic_checkpoint,
            diffusion_checkpoint=shared_checkpoint,
            start=START,
            end=END,
            output_dir=tmp_path / "shared-report",
            device_request="cpu",
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("embedded_path", "embedded deterministic checkpoint does not match"),
        ("embedded_state", "embedded deterministic tensor .* differs from D1"),
    ],
)
def test_generate_period_report_rejects_inconsistent_deterministic_provenance(
    project_config: ProjectConfig,
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    deterministic_checkpoint, diffusion_checkpoint = _save_checkpoint_pair(project_config, tmp_path)
    payload = load_checkpoint_payload(diffusion_checkpoint)
    if mutation == "embedded_path":
        payload["config"]["training"]["deterministic_checkpoint"] = str(tmp_path / "other.ckpt")
    else:
        state = payload["deterministic_model_state_dict"]
        key = next(iter(state))
        state[key] = state[key] + 1.0
    inconsistent_checkpoint = tmp_path / f"{mutation}.ckpt"
    torch.save(payload, inconsistent_checkpoint)

    with pytest.raises(ValueError, match=message):
        generate_period_report(
            project_config,
            deterministic_checkpoint=deterministic_checkpoint,
            diffusion_checkpoint=inconsistent_checkpoint,
            start=START,
            end=END,
            output_dir=tmp_path / f"{mutation}-report",
            device_request="cpu",
        )
