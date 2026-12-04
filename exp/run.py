"""Public command-line entrypoint. Importing or requesting --help has no side effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from exp.experiment import ROOT, evaluate, resolve_path, train


def _read_config(path: Path, overrides: list[str]) -> dict:
    config = json.loads(Path(path).read_text())
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Expected KEY=JSON_VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        value = json.loads(raw)
        node = config
        parts = key.split(".")
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                raise KeyError(f"Unknown configuration key: {key}")
            node = node[part]
        if parts[-1] not in node:
            raise KeyError(f"Unknown configuration key: {key}")
        node[parts[-1]] = value
    return config


def _output_path(value: str | None, config: dict, suffix: str) -> Path:
    if value:
        return resolve_path(value)
    from datetime import datetime
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return ROOT / "runs" / f"{config['name']}_{suffix}_{stamp}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="train from one JSON configuration")
    train_parser.add_argument("--config", type=Path, required=True)
    train_parser.add_argument("--data", type=Path,
                              help="override the configured dataset path")
    train_parser.add_argument("--output", type=str)
    train_parser.add_argument("--device", default="cuda:0")
    train_parser.add_argument("--threads", type=int, default=4)
    train_parser.add_argument("--set", dest="overrides", action="append", default=[],
                              metavar="KEY=JSON_VALUE")

    eval_parser = commands.add_parser("evaluate", help="evaluate a checkpoint on a data split")
    eval_parser.add_argument("--config", type=Path, required=True)
    eval_parser.add_argument("--checkpoint", type=Path, required=True)
    eval_parser.add_argument("--data", type=Path)
    eval_parser.add_argument("--output", type=str)
    eval_parser.add_argument("--points", type=int)
    eval_parser.add_argument("--downsample", type=int)
    eval_parser.add_argument("--test-only", action="store_true",
                             help="treat every trajectory in --data as the test split")
    eval_parser.add_argument("--device", default="cuda:0")
    eval_parser.add_argument("--batch-size", type=int, default=128)
    eval_parser.add_argument("--set", dest="overrides", action="append", default=[],
                             metavar="KEY=JSON_VALUE")

    args = parser.parse_args(argv)
    config_path = resolve_path(args.config)
    config = _read_config(config_path, args.overrides)
    if args.command == "train":
        result = train(config, _output_path(args.output, config, "train"),
                       args.device, args.threads,
                       data_path=resolve_path(args.data) if args.data else None)
    else:
        result = evaluate(config, resolve_path(args.checkpoint),
                          _output_path(args.output, config, "eval"),
                          data_path=args.data, points=args.points,
                          downsample=args.downsample, test_only=args.test_only,
                          device_name=args.device, batch_size=args.batch_size)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
