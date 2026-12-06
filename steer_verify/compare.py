"""Cross-model agreement of two runs over the same spans.

    python -m steer_verify.compare runs/qwen3-0.6b_full/results runs/qwen3-8b_plain_last/results \
        --out runs/cross_model_suspicious.csv

Writes the spans that both runs call suspicious, with the same suggested label, at at least
half of each run's candidate layers -- the shortlist least likely to be an artefact of one model or
one layer -- sorted by the second run's strength, and prints the agreement statistics.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["uid", "sample_id", "span_idx", "label", "decision", "suggested_label", "z_own_dim",
        "z_own_pca", "n_layers_suspicious", "n_layers", "strength", "n_tok", "text"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path)
    ap.add_argument("--out", type=Path, default=Path("runs/cross_model_suspicious.csv"))
    args = ap.parse_args()
    a = pd.read_csv(args.run_a / "span_verdicts.csv", usecols=COLS, keep_default_na=False)
    b = pd.read_csv(args.run_b / "span_verdicts.csv", usecols=COLS, keep_default_na=False)
    if not ((a.uid.values == b.uid.values).all() and (a.label.values == b.label.values).all()):
        raise SystemExit("the two runs do not cover the same spans in the same order")

    print("decision crosstab, % of spans (rows: A, columns: B)")
    print((100 * pd.crosstab(a.decision, b.decision, normalize="all")).round(1).to_string())
    sa, sb = a.decision == "suspicious", b.decision == "suspicious"
    print(f"\nsuspicious in both: {(sa & sb).sum():,}; of B's suspicious, "
          f"{(sa & sb).sum() / sb.sum():.0%} are suspicious in A "
          f"(independent runs would give {sa.mean():.0%})")
    print(f"correlation of z_own_dim: {np.corrcoef(a.z_own_dim, b.z_own_dim)[0, 1]:.2f}")

    major = lambda r: r.n_layers_suspicious >= (r.n_layers + 1) // 2  # noqa: E731
    keep = sa & sb & (a.suggested_label == b.suggested_label) & major(a) & major(b)
    out = b[keep].assign(z_own_dim_a=a.z_own_dim[keep], z_own_pca_a=a.z_own_pca[keep])
    out = out.sort_values("strength", ascending=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"\nshortlist (both runs, same suggestion, >= half of the layers): {len(out):,} spans "
          f"-> {args.out}")
    print(out.groupby(["label", "suggested_label"]).size().sort_values(ascending=False)
          .head(10).to_string())


if __name__ == "__main__":
    main()
