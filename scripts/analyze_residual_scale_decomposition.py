#!/usr/bin/env python3
"""Run scale-plus-perpendicular residual diagnostics for extreme winds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from uvdownscaler.config import load_config
from uvdownscaler.residual_scale_diagnostics import analyze_residual_scale_decomposition


def _parse_months(value: str) -> tuple[int, ...]:
    try:
        months = tuple(int(item) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("months must be comma-separated integers") from exc
    if not months or any(month < 1 or month > 12 for month in months):
        raise argparse.ArgumentTypeError("months must contain values in [1, 12]")
    return months


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--months", type=_parse_months, default=(7, 9))
    parser.add_argument("--start", help="Inclusive first target date")
    parser.add_argument("--end", help="Inclusive last target date")
    parser.add_argument("--threshold-mps", type=float, default=12.0)
    parser.add_argument("--epsilon", type=float, default=1.0e-8)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--limit", type=int, help="Analyze only the first N selected times")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--coordinate-space",
        choices=("target_normalized", "physical", "both"),
        default="target_normalized",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    overrides = {"data.root": str(args.data_root)} if args.data_root is not None else None
    config = load_config(args.config, overrides=overrides)
    paths = analyze_residual_scale_decomposition(
        config,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        months=args.months,
        start=args.start,
        end=args.end,
        threshold_mps=args.threshold_mps,
        epsilon=args.epsilon,
        batch_size=args.batch_size,
        limit=args.limit,
        device_request=args.device,
        coordinate_space=args.coordinate_space,
    )
    print(json.dumps({name: str(path) for name, path in paths.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
