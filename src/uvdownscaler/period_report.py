"""Windowed D1, diffusion land/sea-head, and bilinear-baseline reporting."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from uvdownscaler.checkpoint import load_checkpoint_payload
from uvdownscaler.config import ProjectConfig
from uvdownscaler.data import (
    NetCDFCatalog,
    UVDownscalerDataset,
    close_worker_files,
    parse_time_bound,
)
from uvdownscaler.evaluation import (
    evaluate_period,
    evaluate_period_with_sample_records,
    write_metrics,
)
from uvdownscaler.inference import WindInference, diffusion_batch_seed, resolve_device
from uvdownscaler.portable_paths import artifact_path
from uvdownscaler.visualization import (
    _checkpoint_sampling_settings,
    _plot_comparison_case,
    plot_period_metrics,
    select_representative_cases,
)

_REGIONS = ("all", "land", "sea")
_REGION_LABELS = {"all": "全区域", "land": "陆地", "sea": "海洋"}
_CASE_LABELS = {
    "typical": "确定性典型样例",
    "sea_high_wind": "海面大风样例",
    "best_improvement": "确定性相对基线改善最多",
    "model_degradation": "确定性相对基线退化最多",
}
_MODEL_LABELS = {
    "baseline": "双线性插值基线",
    "deterministic": "确定性模型 D1",
    "diffusion": "扩散模型(海陆头)",
}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _resolve_checkpoint(path: str | Path, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"{label} checkpoint does not exist: {resolved}")
    return resolved


def _validate_checkpoint_pair(
    deterministic_checkpoint: Path, diffusion_checkpoint: Path
) -> dict[str, float | int]:
    deterministic_payload = load_checkpoint_payload(deterministic_checkpoint)
    diffusion_payload = load_checkpoint_payload(diffusion_checkpoint)
    if deterministic_payload.get("stage") != "deterministic":
        raise ValueError("The deterministic checkpoint must contain a deterministic-stage bundle.")
    if diffusion_payload.get("stage") != "diffusion":
        raise ValueError("The diffusion checkpoint must contain a diffusion-stage bundle.")
    if diffusion_payload.get("diffusion_head_mode") != "land_sea":
        raise ValueError(
            "The diffusion checkpoint must use diffusion_head_mode='land_sea', "
            f"received {diffusion_payload.get('diffusion_head_mode')!r}."
        )
    config = diffusion_payload.get("config")
    training = config.get("training") if isinstance(config, dict) else None
    raw_embedded = training.get("deterministic_checkpoint") if isinstance(training, dict) else None
    if not isinstance(raw_embedded, str) or not raw_embedded.strip():
        raise ValueError(
            "Diffusion checkpoint config.training.deterministic_checkpoint is missing."
        )
    embedded_checkpoint = Path(raw_embedded).expanduser().resolve()
    if embedded_checkpoint != deterministic_checkpoint:
        raise ValueError(
            "Diffusion checkpoint embedded deterministic checkpoint does not match: "
            f"{embedded_checkpoint} != {deterministic_checkpoint}."
        )

    expected_state = deterministic_payload.get("model_state_dict")
    embedded_state = diffusion_payload.get("deterministic_model_state_dict")
    if not isinstance(expected_state, dict) or not isinstance(embedded_state, dict):
        raise ValueError("Checkpoints do not contain comparable deterministic model state dicts.")
    if set(expected_state) != set(embedded_state):
        raise ValueError("Diffusion checkpoint embedded deterministic state keys differ from D1.")
    for key in sorted(expected_state):
        expected_tensor = expected_state[key]
        embedded_tensor = embedded_state[key]
        if (
            not isinstance(expected_tensor, torch.Tensor)
            or not isinstance(embedded_tensor, torch.Tensor)
            or expected_tensor.shape != embedded_tensor.shape
            or expected_tensor.dtype != embedded_tensor.dtype
            or not torch.equal(expected_tensor, embedded_tensor)
        ):
            raise ValueError(
                f"Diffusion checkpoint embedded deterministic tensor {key!r} differs from D1."
            )
    return _checkpoint_sampling_settings(diffusion_payload)


def _validate_inference_grid(catalog: NetCDFCatalog, inference: WindInference) -> None:
    expected_grid = inference.payload["grid"]
    if list(catalog.shape) != expected_grid["shape"]:
        raise ValueError(
            f"Checkpoint grid shape {expected_grid['shape']} does not match {catalog.shape}."
        )
    if not np.allclose(
        catalog.high_lat, expected_grid["latitude"].numpy(), equal_nan=False
    ) or not np.allclose(catalog.high_lon, expected_grid["longitude"].numpy(), equal_nan=False):
        raise ValueError("Checkpoint coordinates do not match source target coordinates.")


def _vector_rmse(prediction: np.ndarray, target: np.ndarray, valid: np.ndarray) -> float:
    squared_error = np.square(prediction - target, dtype=np.float64).sum(axis=0)
    return float(np.sqrt(squared_error[valid].mean(dtype=np.float64)))


def _render_cases(
    config: ProjectConfig,
    *,
    catalog: NetCDFCatalog,
    diffusion_checkpoint: Path,
    sampling_settings: dict[str, float | int],
    sample_records: list[dict[str, Any]],
    allowed_times: list[np.datetime64],
    period: dict[str, Any],
    output_dir: Path,
    device_request: str,
) -> tuple[list[dict[str, Any]], Path, list[list[Path]]]:
    selected = select_representative_cases(sample_records)
    selected_cases = [
        (label, record) for label in _CASE_LABELS if (record := selected.get(label)) is not None
    ]
    if not selected_cases:
        raise ValueError("No representative period cases were selected.")
    for label, record in selected_cases:
        index = record["index"]
        if index < 0 or index >= len(allowed_times):
            raise ValueError(
                f"Selected case {label!r} index {index} is outside the {len(allowed_times)} period samples."
            )
        expected_time = allowed_times[index]
        record_time = parse_time_bound(record["timestamp"], label="case timestamp")
        if record_time != expected_time:
            raise ValueError(
                f"Selected case {label!r} timestamp {record_time} does not match period index "
                f"{index}: {expected_time}."
            )

    device = resolve_device(device_request)
    inference = WindInference(
        "diffusion",
        str(diffusion_checkpoint),
        device,
        sampling_settings,
        config,
    )
    _validate_inference_grid(catalog, inference)
    sorted_cases = sorted(selected_cases, key=lambda item: item[1]["index"])
    case_times = [allowed_times[record["index"]] for _, record in sorted_cases]
    dataset = UVDownscalerDataset(
        catalog,
        "period",
        inference.statistics,
        times=case_times,
    )
    if config.data.cache_high_res:
        catalog.ensure_high_res_cached(case_times)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    cases_dir = output_dir / "figures" / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    rendered_by_label: dict[str, dict[str, Any]] = {}
    figure_paths_by_label: dict[str, list[Path]] = {}
    try:
        with torch.no_grad():
            for (label, record), batch in zip(sorted_cases, loader, strict=True):
                deterministic_pair = inference.deterministic_prediction(batch)
                deterministic_prediction = deterministic_pair[0][0].detach().cpu().numpy()
                batch_index = int(record["index"]) // int(sampling_settings["inference_batch_size"])
                seed = diffusion_batch_seed(int(sampling_settings["seed"]), batch_index)
                members, diffusion_mean = inference.diffusion_ensemble(
                    batch, seed=seed, deterministic=deterministic_pair
                )
                if members.shape[0] != int(sampling_settings["ensemble_members"]):
                    raise ValueError(
                        f"Case {label!r} diffusion member count {members.shape[0]} does not "
                        f"match checkpoint ensemble_members {sampling_settings['ensemble_members']}."
                    )
                diffusion_prediction = diffusion_mean[0].detach().cpu().numpy()
                target = batch["raw_target"][0].numpy()
                baseline = batch["raw_baseline"][0].numpy()
                valid = np.logical_and.reduce(
                    [
                        np.isfinite(target).all(axis=0),
                        np.isfinite(baseline).all(axis=0),
                        np.isfinite(deterministic_prediction).all(axis=0),
                        np.isfinite(diffusion_prediction).all(axis=0),
                    ]
                )
                if not valid.any():
                    raise ValueError(f"Selected case {label!r} has no mutually finite cells.")
                baseline_rmse = _vector_rmse(baseline, target, valid)
                deterministic_rmse = _vector_rmse(deterministic_prediction, target, valid)
                diffusion_rmse = _vector_rmse(diffusion_prediction, target, valid)
                case = {
                    "label": label,
                    "index": int(record["index"]),
                    "timestamp": record["timestamp"],
                    "batch_index": batch_index,
                    "seed": seed,
                }
                figures = _plot_comparison_case(
                    case,
                    target,
                    baseline,
                    deterministic_prediction,
                    diffusion_prediction,
                    catalog.high_lat,
                    catalog.high_lon,
                    cases_dir,
                )
                rendered_by_label[label] = {
                    **case,
                    "baseline_vector_rmse_mps": baseline_rmse,
                    "deterministic_vector_rmse_mps": deterministic_rmse,
                    "diffusion_vector_rmse_mps": diffusion_rmse,
                    "diffusion_minus_deterministic_rmse_mps": (diffusion_rmse - deterministic_rmse),
                    "diffusion_rmse_change_percent_vs_deterministic": (
                        100.0 * (diffusion_rmse - deterministic_rmse) / deterministic_rmse
                        if deterministic_rmse
                        else None
                    ),
                    "figures": [artifact_path(path) for path in figures],
                }
                figure_paths_by_label[label] = figures
    finally:
        close_worker_files(dataset)

    ordered_cases = [rendered_by_label[label] for label, _ in selected_cases]
    ordered_figure_paths = [figure_paths_by_label[label] for label, _ in selected_cases]
    case_summary_path = output_dir / "case_summary.json"
    _write_json(
        case_summary_path,
        {
            "period": period,
            "selection_source": "deterministic D1 per-sample vector RMSE within the period",
            "cases": ordered_cases,
            "metric_definitions": {
                "vector_rmse": "sqrt(mean((u_pred-u_true)^2 + (v_pred-v_true)^2))",
                "diffusion_minus_deterministic_rmse_mps": "diffusion RMSE minus D1 RMSE",
            },
        },
    )
    return ordered_cases, case_summary_path, ordered_figure_paths


def _metric_value(
    deterministic_metrics: dict[str, Any],
    diffusion_metrics: dict[str, Any],
    model: str,
    region: str,
    metric: str,
    *,
    month: str | None = None,
) -> float | None:
    if model == "baseline":
        source = (
            diffusion_metrics["baseline_metrics"]
            if month is None
            else diffusion_metrics["monthly"][month]["baseline_metrics"]
        )
    elif model == "deterministic":
        source = (
            deterministic_metrics["metrics"]
            if month is None
            else deterministic_metrics["monthly"][month]["metrics"]
        )
    else:
        source = (
            diffusion_metrics["metrics"]
            if month is None
            else diffusion_metrics["monthly"][month]["metrics"]
        )
    value = source.get(region, {}).get(metric)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(
            f"Report metric {model}.{region}.{metric} must be finite or null, received {value!r}."
        )
    return float(value)


def _format_metric(value: float | None, digits: int = 3) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}"


def _write_summary(
    path: Path,
    *,
    destination: Path,
    deterministic_metrics: dict[str, Any],
    diffusion_metrics: dict[str, Any],
    deterministic_checkpoint: Path,
    diffusion_checkpoint: Path,
    sampling_settings: dict[str, float | int],
    cases: list[dict[str, Any]],
    figures: list[Path],
    case_figures: list[list[Path]],
    direction_min_speed: float,
) -> None:
    period = deterministic_metrics["period"]
    lines = [
        "# UVDownscaler 指定时间窗口评估报告",
        "",
        f"- 评估窗口: `[{period['start']}, {period['end']})` (起始包含、结束不包含)",
        f"- 样本数: {deterministic_metrics['samples']}",
        "- 月份样本数: "
        + ", ".join(
            f"{month}={deterministic_metrics['monthly'][month]['samples']}"
            for month in sorted(deterministic_metrics["monthly"])
        ),
        f"- 确定性模型 checkpoint: `{artifact_path(deterministic_checkpoint)}`",
        f"- 扩散模型 checkpoint: `{artifact_path(diffusion_checkpoint)}` "
        "(`diffusion_head_mode=land_sea`)",
        f"- 扩散采样: {sampling_settings['ensemble_members']} 个成员, "
        f"{sampling_settings['sampler_steps']} 步 Heun, seed={sampling_settings['seed']}",
        "",
        "## 全区域与海陆指标",
        "",
    ]
    for region in _REGIONS:
        lines.extend(
            [
                f"### {_REGION_LABELS[region]}",
                "",
                "| 模型 | 风速 RMSE (m/s) | 风向 MAE (°) | 风向 RMSE (°) | 矢量 RMSE (m/s) |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for model in ("baseline", "deterministic", "diffusion"):
            values = [
                _metric_value(deterministic_metrics, diffusion_metrics, model, region, metric)
                for metric in (
                    "wind_speed_rmse",
                    "wind_direction_mae_deg",
                    "wind_direction_rmse_deg",
                    "vector_rmse",
                )
            ]
            lines.append(
                f"| {_MODEL_LABELS[model]} | "
                + " | ".join(_format_metric(value) for value in values)
                + " |"
            )
        lines.append("")

    lines.extend(["## 月度风速与风向指标", ""])
    months = sorted(deterministic_metrics["monthly"])
    for region in _REGIONS:
        lines.extend(
            [
                f"### {_REGION_LABELS[region]}",
                "",
                "| 月份 | 模型 | 风速 RMSE (m/s) | 风向 MAE (°) | 风向 RMSE (°) |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        for month in months:
            for model in ("baseline", "deterministic", "diffusion"):
                values = [
                    _metric_value(
                        deterministic_metrics,
                        diffusion_metrics,
                        model,
                        region,
                        metric,
                        month=month,
                    )
                    for metric in (
                        "wind_speed_rmse",
                        "wind_direction_mae_deg",
                        "wind_direction_rmse_deg",
                    )
                ]
                lines.append(
                    f"| {month} | {_MODEL_LABELS[model]} | "
                    + " | ".join(_format_metric(value) for value in values)
                    + " |"
                )
        lines.append("")

    lines.extend(
        [
            "## 代表性样例",
            "",
            "样例依据确定性模型 D1 在该时间窗口内的逐样本矢量 RMSE 选择, "
            f"扩散模型使用 {sampling_settings['ensemble_members']} 成员集合均值。",
            "",
            "| 样例类别 | 目标时间 | 窗口索引 | 双线性 RMSE (m/s) | D1 RMSE (m/s) | 扩散 RMSE (m/s) |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for case in cases:
        lines.append(
            f"| {_CASE_LABELS.get(case['label'], case['label'])} | {case['timestamp']} | "
            f"{case['index']} | {case['baseline_vector_rmse_mps']:.3f} | "
            f"{case['deterministic_vector_rmse_mps']:.3f} | "
            f"{case['diffusion_vector_rmse_mps']:.3f} |"
        )
    lines.extend(["", "## 可视化文件", ""])
    for figure in figures:
        relative = figure.relative_to(destination).as_posix()
        lines.append(f"- [{relative}]({relative})")
    for case, paths in zip(cases, case_figures, strict=True):
        for figure in paths:
            relative = figure.relative_to(destination).as_posix()
            lines.append(
                f"- {_CASE_LABELS.get(case['label'], case['label'])}: [{relative}]({relative})"
            )
    lines.extend(
        [
            "",
            "## 指标口径",
            "",
            "- 风速指标使用标量风速 `sqrt(u^2 + v^2)` 的 RMSE。",
            "- 风向指标在目标风速不低于 "
            f"{direction_min_speed:g} m/s 的有效格点上计算, 并按 `[-180, 180]` 度包裹。",
            "- `land` 与 `sea` 仅根据静态 `land_sea_mask` (1=陆地、0=海洋) 划分。",
            "- 所有区划、月份和全窗口指标均由同一批有效格点聚合, 未对月度指标做简单平均。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def generate_period_report(
    config: ProjectConfig,
    *,
    deterministic_checkpoint: str | Path,
    diffusion_checkpoint: str | Path,
    start: str | np.datetime64,
    end: str | np.datetime64,
    output_dir: str | Path,
    device_request: str = "auto",
    limit: int | None = None,
) -> dict[str, Path]:
    """Evaluate D1 and diffusion land/sea heads over ``[start, end)`` and write a report."""

    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive when provided.")
    deterministic_path = _resolve_checkpoint(deterministic_checkpoint, "Deterministic")
    diffusion_path = _resolve_checkpoint(diffusion_checkpoint, "Diffusion")
    sampling_settings = _validate_checkpoint_pair(deterministic_path, diffusion_path)
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    deterministic_metrics, sample_records = evaluate_period_with_sample_records(
        config,
        checkpoint=str(deterministic_path),
        start=start,
        end=end,
        device_request=device_request,
        limit=limit,
    )
    diffusion_metrics = evaluate_period(
        config,
        stage="diffusion",
        checkpoint=str(diffusion_path),
        start=start,
        end=end,
        device_request=device_request,
        limit=limit,
        diffusion_values=sampling_settings,
    )

    figures_dir = destination / "figures"
    metric_figures = plot_period_metrics(diffusion_metrics, deterministic_metrics, figures_dir)

    metrics_dir = destination / "metrics"
    deterministic_metrics_path = metrics_dir / "deterministic.json"
    diffusion_metrics_path = metrics_dir / "diffusion.json"
    write_metrics(deterministic_metrics, deterministic_metrics_path)
    write_metrics(diffusion_metrics, diffusion_metrics_path)

    catalog = NetCDFCatalog(config)
    allowed_times = catalog.times_between(start, end)
    if limit is not None:
        allowed_times = allowed_times[:limit]
    if len(allowed_times) != deterministic_metrics["samples"]:
        raise ValueError(
            "Selected period sample count changed between evaluation and case visualization: "
            f"{len(allowed_times)} != {deterministic_metrics['samples']}."
        )
    cases, case_summary_path, case_figure_paths = _render_cases(
        config,
        catalog=catalog,
        diffusion_checkpoint=diffusion_path,
        sampling_settings=sampling_settings,
        sample_records=sample_records,
        allowed_times=allowed_times,
        period=deterministic_metrics["period"],
        output_dir=destination,
        device_request=device_request,
    )

    summary_path = destination / "summary.md"
    _write_summary(
        summary_path,
        destination=destination,
        deterministic_metrics=deterministic_metrics,
        diffusion_metrics=diffusion_metrics,
        deterministic_checkpoint=deterministic_path,
        diffusion_checkpoint=diffusion_path,
        sampling_settings=sampling_settings,
        cases=cases,
        figures=metric_figures,
        case_figures=case_figure_paths,
        direction_min_speed=config.evaluation.wind_direction_min_speed,
    )

    output_files = [
        deterministic_metrics_path,
        diffusion_metrics_path,
        case_summary_path,
        summary_path,
        *metric_figures,
        *[path for case_figures in case_figure_paths for path in case_figures],
    ]
    metadata_path = destination / "metadata.json"
    metadata = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "period": deterministic_metrics["period"],
        "samples": deterministic_metrics["samples"],
        "monthly_samples": {
            month: deterministic_metrics["monthly"][month]["samples"]
            for month in sorted(deterministic_metrics["monthly"])
        },
        "inputs": {
            "deterministic_checkpoint": artifact_path(deterministic_path),
            "diffusion_checkpoint": artifact_path(diffusion_path),
            "diffusion_head_mode": "land_sea",
        },
        "diffusion_sampling": {
            key: sampling_settings[key]
            for key in (
                "sampler_steps",
                "ensemble_members",
                "member_chunk_size",
                "seed",
                "sigma_min",
                "sigma_max",
                "rho",
                "inference_batch_size",
            )
        },
        "cases": cases,
        "figure_files": [artifact_path(path) for path in metric_figures],
        "output_files": [artifact_path(path) for path in output_files],
        "validation": {
            "period_matches": True,
            "samples_match": True,
            "monthly_samples_match": True,
            "baseline_metrics_match": True,
            "diffusion_head_mode_land_sea": True,
            "embedded_deterministic_state_matches_d1": True,
            "case_indices_and_timestamps_match_period": True,
            "ensemble_members_match_checkpoint": True,
        },
    }
    _write_json(metadata_path, metadata)
    return {
        "metadata": metadata_path,
        "summary": summary_path,
        "deterministic_metrics": deterministic_metrics_path,
        "diffusion_metrics": diffusion_metrics_path,
        "case_summary": case_summary_path,
        "figures": figures_dir,
    }
