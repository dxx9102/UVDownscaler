"""Command-line entry points for inspection, training, evaluation, and prediction."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

from uvdownscaler.baseline_analysis import analyze_baseline_residuals, write_baseline_analysis
from uvdownscaler.config import load_config
from uvdownscaler.data import (
    NetCDFCatalog,
    compute_training_statistics,
    load_statistics,
    save_statistics,
)
from uvdownscaler.errors import UVDownscalerError
from uvdownscaler.evaluation import evaluate_split, render_metrics, write_metrics
from uvdownscaler.gdex_report import generate_gdex_report
from uvdownscaler.period_report import generate_period_report
from uvdownscaler.prediction import predict_split
from uvdownscaler.training import prepare_residual_statistics, train_stage
from uvdownscaler.visualization import (
    visualize_comparison,
    visualize_deterministic,
    visualize_diffusion,
)

_SCIENTIFIC_NOTATION_PATTERN = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)[eE][+-]?\d+")


def _parse_overrides(values: list[str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for item in values:
        key, separator, raw_value = item.partition("=")
        if not separator or not key or not raw_value:
            raise ValueError(f"--set expects key=value, received {item!r}.")
        if _SCIENTIFIC_NOTATION_PATTERN.fullmatch(raw_value):
            overrides[key] = float(raw_value)
        else:
            overrides[key] = yaml.safe_load(raw_value)
    return overrides


def _load(args: argparse.Namespace):
    overrides = _parse_overrides(args.overrides)
    if args.data_root:
        overrides["data.root"] = args.data_root
    return load_config(args.config, overrides=overrides)


def _add_common_config(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config", type=Path, default=Path("configs/default.yaml"), help="YAML config"
    )
    parser.add_argument("--data-root", help="Override data.root without editing repository YAML")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Override one dataclass field, for example data.batch_size=2; "
            "scientific notation such as deterministic.weight_decay=1e-4 is accepted"
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="uvdownscaler", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect-data", help="Validate files and report split intersections"
    )
    _add_common_config(inspect_parser)
    inspect_parser.add_argument(
        "--skip-missing", action="store_true", help="Skip full missing-value scan"
    )
    inspect_parser.add_argument("--output", type=Path, help="Optional report JSON path")

    statistics_parser = subparsers.add_parser(
        "prepare-statistics", help="Compute and cache training normalization statistics"
    )
    _add_common_config(statistics_parser)
    statistics_parser.add_argument("--force", action="store_true", help="Recompute existing cache")

    residual_statistics_parser = subparsers.add_parser(
        "prepare-residual-statistics",
        help="Compute and cache residual statistics for a deterministic checkpoint",
    )
    _add_common_config(residual_statistics_parser)
    residual_statistics_parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Deterministic checkpoint bundle"
    )
    residual_statistics_parser.add_argument(
        "--force", action="store_true", help="Recompute existing residual statistics cache"
    )

    train_parser = subparsers.add_parser("train", help="Train deterministic or diffusion stage")
    _add_common_config(train_parser)
    train_parser.add_argument("--stage", choices=("deterministic", "diffusion"), required=True)
    train_parser.add_argument("--resume", help="Lightning checkpoint used to resume this stage")

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate a saved stage bundle")
    _add_common_config(evaluate_parser)
    evaluate_parser.add_argument("--stage", choices=("deterministic", "diffusion"), required=True)
    evaluate_parser.add_argument("--checkpoint", required=True)
    evaluate_parser.add_argument("--split", choices=("val", "test"), default="val")
    evaluate_parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    evaluate_parser.add_argument("--limit", type=int, help="Evaluate only the first N target times")
    evaluate_parser.add_argument("--output", type=Path, help="Optional metrics JSON path")

    period_parser = subparsers.add_parser(
        "evaluate-period",
        help="Evaluate D1 and diffusion land/sea heads over a date window and write a report",
    )
    _add_common_config(period_parser)
    period_parser.add_argument(
        "--deterministic-checkpoint", required=True, help="Deterministic D1 checkpoint bundle"
    )
    period_parser.add_argument(
        "--diffusion-checkpoint", required=True, help="Diffusion land/sea-head checkpoint bundle"
    )
    period_parser.add_argument(
        "--start", required=True, help="Inclusive period start (ISO date or timestamp)"
    )
    period_parser.add_argument(
        "--end", required=True, help="Exclusive period end (ISO date or timestamp)"
    )
    period_parser.add_argument(
        "--output-dir", type=Path, required=True, help="Report directory for metrics and figures"
    )
    period_parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    period_parser.add_argument("--limit", type=int, help="Use only the first N period samples")

    gdex_parser = subparsers.add_parser(
        "evaluate-gdex",
        help="Evaluate D1 and diffusion ensemble mean against interpolated GDEX truth",
    )
    _add_common_config(gdex_parser)
    gdex_parser.add_argument(
        "--deterministic-checkpoint", required=True, help="Deterministic D1 checkpoint bundle"
    )
    gdex_parser.add_argument(
        "--diffusion-checkpoint", required=True, help="Diffusion land/sea-head checkpoint bundle"
    )
    gdex_parser.add_argument(
        "--gdex-file", required=True, help="Physical u10/v10 GDEX reference NetCDF"
    )
    gdex_parser.add_argument(
        "--mask-file", required=True, help="Explicit static file containing land_sea_mask"
    )
    gdex_parser.add_argument(
        "--start", required=True, help="Inclusive evaluation start (ISO date or timestamp)"
    )
    gdex_parser.add_argument(
        "--end", required=True, help="Exclusive evaluation end (ISO date or timestamp)"
    )
    gdex_parser.add_argument(
        "--output-dir", type=Path, required=True, help="Report directory for metrics and figures"
    )
    gdex_parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    gdex_parser.add_argument("--limit", type=int, help="Use only the first N matched samples")

    analysis_parser = subparsers.add_parser(
        "analyze-baseline-residuals", help="Analyze raw interpolated baseline residuals"
    )
    _add_common_config(analysis_parser)
    analysis_parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    analysis_parser.add_argument("--limit", type=int, help="Analyze only the first N target times")
    analysis_parser.add_argument("--output-dir", type=Path, required=True)

    visualize_parser = subparsers.add_parser(
        "visualize-deterministic", help="Plot deterministic evaluation and representative cases"
    )
    _add_common_config(visualize_parser)
    visualize_parser.add_argument("--checkpoint", required=True)
    visualize_parser.add_argument("--metrics-json", type=Path, required=True)
    visualize_parser.add_argument("--output-dir", type=Path, required=True)
    visualize_parser.add_argument("--limit", type=int, help="Use only the first N test times")

    diffusion_visualize_parser = subparsers.add_parser(
        "visualize-diffusion",
        help="Plot diffusion JSON aggregates and fixed deterministic-report cases",
    )
    _add_common_config(diffusion_visualize_parser)
    diffusion_visualize_parser.add_argument("--checkpoint", required=True)
    diffusion_visualize_parser.add_argument("--metrics-json", type=Path, required=True)
    diffusion_visualize_parser.add_argument("--base-metrics-json", type=Path, required=True)
    diffusion_visualize_parser.add_argument("--case-report", type=Path, required=True)
    diffusion_visualize_parser.add_argument("--output-dir", type=Path, required=True)

    comparison_visualize_parser = subparsers.add_parser(
        "visualize-comparison",
        help="Plot deterministic-selected cases with target, bilinear and both models",
    )
    _add_common_config(comparison_visualize_parser)
    comparison_visualize_parser.add_argument("--checkpoint", required=True)
    comparison_visualize_parser.add_argument("--case-report", type=Path, required=True)
    comparison_visualize_parser.add_argument("--output-dir", type=Path, required=True)

    predict_parser = subparsers.add_parser("predict", help="Write CF-style prediction NetCDF")
    _add_common_config(predict_parser)
    predict_parser.add_argument("--stage", choices=("deterministic", "diffusion"), required=True)
    predict_parser.add_argument("--checkpoint", required=True)
    predict_parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    predict_parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    predict_parser.add_argument("--output", type=Path)
    predict_parser.add_argument("--save-members", action="store_true")
    predict_parser.add_argument("--limit", type=int)
    predict_parser.add_argument("--start")
    predict_parser.add_argument("--end")
    predict_parser.add_argument("--members", type=int, help="Override ensemble member count")
    predict_parser.add_argument("--seed", type=int, help="Override ensemble seed")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = _load(args)
        if args.command == "inspect-data":
            report = NetCDFCatalog(config).report(include_missing=not args.skip_missing)
            rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
            print(rendered)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(rendered + "\n", encoding="utf-8")
        elif args.command == "prepare-statistics":
            catalog = NetCDFCatalog(config)
            if not args.force:
                cached = load_statistics(catalog, required=False)
                if cached is not None:
                    print(f"statistics: reused {config.data.statistics_file}")
                    return 0
            statistics = compute_training_statistics(catalog)
            destination = save_statistics(catalog, statistics)
            print(f"statistics: {destination}")
        elif args.command == "prepare-residual-statistics":
            prepare_residual_statistics(
                config,
                checkpoint_path=args.checkpoint,
                force=args.force,
            )
        elif args.command == "train":
            config.training.resume = args.resume
            checkpoint = train_stage(config, args.stage)
            print(f"checkpoint: {checkpoint}")
        elif args.command == "evaluate":
            result = evaluate_split(
                config,
                stage=args.stage,
                checkpoint=args.checkpoint,
                split=args.split,
                device_request=args.device,
                limit=args.limit,
            )
            rendered = render_metrics(result)
            print(rendered)
            if args.output:
                write_metrics(result, args.output)
        elif args.command == "evaluate-period":
            paths = generate_period_report(
                config,
                deterministic_checkpoint=args.deterministic_checkpoint,
                diffusion_checkpoint=args.diffusion_checkpoint,
                start=args.start,
                end=args.end,
                output_dir=args.output_dir,
                device_request=args.device,
                limit=args.limit,
            )
            print(json.dumps({name: str(path) for name, path in paths.items()}, indent=2))
        elif args.command == "evaluate-gdex":
            paths = generate_gdex_report(
                config,
                deterministic_checkpoint=args.deterministic_checkpoint,
                diffusion_checkpoint=args.diffusion_checkpoint,
                gdex_file=args.gdex_file,
                mask_file=args.mask_file,
                start=args.start,
                end=args.end,
                output_dir=args.output_dir,
                device_request=args.device,
                limit=args.limit,
                config_path=args.config,
            )
            print(json.dumps({name: str(path) for name, path in paths.items()}, indent=2))
        elif args.command == "analyze-baseline-residuals":
            result = analyze_baseline_residuals(config, split=args.split, limit=args.limit)
            paths = write_baseline_analysis(result, args.output_dir)
            print(json.dumps({name: str(path) for name, path in paths.items()}, indent=2))
        elif args.command == "visualize-deterministic":
            paths = visualize_deterministic(
                config,
                checkpoint=args.checkpoint,
                metrics_json=args.metrics_json,
                output_dir=args.output_dir,
                limit=args.limit,
            )
            print(json.dumps({name: str(path) for name, path in paths.items()}, indent=2))
        elif args.command == "visualize-diffusion":
            paths = visualize_diffusion(
                config,
                checkpoint=args.checkpoint,
                metrics_json=args.metrics_json,
                base_metrics_json=args.base_metrics_json,
                case_report=args.case_report,
                output_dir=args.output_dir,
            )
            print(json.dumps({name: str(path) for name, path in paths.items()}, indent=2))
        elif args.command == "visualize-comparison":
            paths = visualize_comparison(
                config,
                checkpoint=args.checkpoint,
                case_report=args.case_report,
                output_dir=args.output_dir,
            )
            print(json.dumps({name: str(path) for name, path in paths.items()}, indent=2))
        elif args.command == "predict":
            output = args.output or (
                Path(config.output.directory)
                / f"{args.stage}_{args.split}_{args.checkpoint.split('/')[-1].replace('.ckpt', '')}.nc"
            )
            destination = predict_split(
                config,
                stage=args.stage,
                checkpoint=args.checkpoint,
                split=args.split,
                output=output,
                device_request=args.device,
                save_members=args.save_members or config.output.save_members,
                limit=args.limit,
                start=args.start,
                end=args.end,
                members_override=args.members,
                seed_override=args.seed,
            )
            print(f"prediction: {destination}")
        return 0
    except (UVDownscalerError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
