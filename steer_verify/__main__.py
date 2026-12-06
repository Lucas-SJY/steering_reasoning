"""python -m steer_verify {prepare,extract,analyze,all} [options]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(prog="steer_verify", description=__doc__)
    ap.add_argument("stage", choices=["prepare", "extract", "analyze", "all"])
    ap.add_argument("--data-dir", type=Path, default=Path("dataset/corrected_sft_v9"),
                    help="directory of sample_*.json label files")
    ap.add_argument("--work-dir", type=Path, default=Path("runs/demo/work"),
                    help="prepared data and feature memmaps (large)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="results, figures and report (default: <work-dir>/../results)")
    # prepare
    ap.add_argument("--n-per-label", type=int, default=1000, help="sample size per label per fold")
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--max-traces", type=int, default=None, help="random subset, for a quick run")
    ap.add_argument("--seed", type=int, default=0)
    # extract
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--format", choices=["plain", "labeled"], default="plain",
                    help="plain: CoT without [label] tags (the verification); labeled: with "
                         "them in context (a control: how much the visible tag moves a span's "
                         "representation)")
    ap.add_argument("--pool", choices=["last", "mean"], default="last")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"])
    ap.add_argument("--band", type=float, nargs=2, default=(0.25, 0.80),
                    help="candidate layers as fractions of the block count")
    ap.add_argument("--layer-step", type=int, default=2)
    # analyze
    ap.add_argument("--layer", type=int, default=None, help="force a layer instead of the best")
    ap.add_argument("--no-robustness", action="store_true",
                    help="skip re-running the verdict at every candidate layer")
    args = ap.parse_args()
    out_dir = args.out_dir or args.work_dir.parent / "results"

    if args.stage in ("prepare", "all"):
        from .data import prepare
        prepare(args.data_dir, args.work_dir, args.n_per_label, args.folds, args.seed,
                args.max_traces)
    if args.stage in ("extract", "all"):
        from .extract import extract
        extract(args.work_dir, args.model, args.format, args.pool, args.device, args.dtype,
                tuple(args.band), args.layer_step)
    if args.stage in ("analyze", "all"):
        from .report import write_report
        from .verify import analyze
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "args.json").write_text(json.dumps(
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=1))
        analyze(args.work_dir, out_dir, args.layer, args.seed, robustness=not args.no_robustness)
        write_report(out_dir)


if __name__ == "__main__":
    main()
