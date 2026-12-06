"""Figures and report.md for one analysis run (static PNGs, reference data-viz palette)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from . import DECISIONS, LABELS  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_SEQ = LinearSegmentedColormap.from_list(
    "blue_seq", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#1757ac", "#6aabf1", "#efefef", "#f19a9a", "#dc3c3d"])
STATUS = {"consistent": "#0aac23", "uncertain": "#fbb315", "suspicious": "#dc3c3d"}
SERIES_1 = "#257de0"
SHORT = {"restating_problem": "restating", "recalling_knowledge": "recalling",
         "logical_deduction": "deduction", "reflecting": "reflecting", "verifying": "verifying",
         "correcting_itself": "correcting", "concluding": "concluding"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})


def _hgrid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _heat(ax, M, rows, cols, cmap, norm=None, fmt="{:.2f}", vmin=None, vmax=None, cbar_label=""):
    im = ax.imshow(M, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), [SHORT.get(c, c) for c in cols], rotation=35, ha="right")
    ax.set_yticks(range(len(rows)), [SHORT.get(r, r) for r in rows])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    lo, hi = im.norm.vmin, im.norm.vmax
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                continue
            frac = (v - lo) / (hi - lo + 1e-12)
            dark = frac > 0.62 if norm is None else abs(v) > 0.6 * max(abs(lo), abs(hi))
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.5,
                    color="#ffffff" if dark else INK)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7.5)
    if cbar_label:
        cb.set_label(cbar_label, color=INK2, fontsize=8)


def fig_layers(out: Path, curve: pd.DataFrame, best: int, chosen: int, cands: list[int]) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
    for ax, tag, title in ((axes[0], "centered", "Centered cosine (used for selection)"),
                           (axes[1], "raw", "Raw cosine (for reference)")):
        ax.axvspan(min(cands) - 0.5, max(cands) + 0.5, color="#f3f3f3", zorder=0)
        ax.plot(curve.layer, curve[f"score_{tag}"], color=SERIES_1, lw=2, solid_capstyle="round")
        cand = curve[curve.layer.isin(cands)]
        ax.plot(cand.layer, cand[f"score_{tag}"], "o", ms=4, color=SERIES_1, mec="#ffffff", mew=1)
        v = float(curve.loc[curve.layer == chosen, f"score_{tag}"].iloc[0])
        ax.plot([chosen], [v], "o", ms=8, color=SERIES_1, mec="#ffffff", mew=2, zorder=5)
        ax.annotate(f"layer {chosen}" + (" (best)" if chosen == best else ""), (chosen, v),
                    xytext=(6, 6), textcoords="offset points", color=INK, fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("hidden-state index (input of block l)")
        ax.set_ylabel("mean(intra) - mean(inter)")
        _hgrid(ax)
    fig.get_layout_engine().set(h_pad=0.15)
    fig.text(0.01, -0.06, "Shaded: candidate layers (25th-80th percentile, step 2), as in "
             "SteeringSafety's direction search.", color=INK2, fontsize=8)
    name = "fig_layer_scores.png"
    fig.savefig(out / name)
    plt.close(fig)
    return name


def fig_layer_label_heat(out: Path, curve: pd.DataFrame) -> str:
    M = np.stack([curve[f"centered:{lab}"].to_numpy() for lab in LABELS])
    fig, ax = plt.subplots(figsize=(10, 2.8))
    im = ax.imshow(M, cmap=BLUE_SEQ, aspect="auto", vmin=0)
    ax.set_yticks(range(len(LABELS)), [SHORT[l] for l in LABELS])
    step = max(1, len(curve) // 18)
    ax.set_xticks(range(0, len(curve), step), curve.layer.to_numpy()[::step])
    ax.set_xlabel("hidden-state index")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("intra - inter (centered)", color=INK2, fontsize=8)
    ax.set_title("Per-label separation across layers")
    name = "fig_layer_scores_by_label.png"
    fig.savefig(out / name)
    plt.close(fig)
    return name


def fig_matrix(out: Path, M: np.ndarray, title: str, name: str, label: str, diverging=True) -> str:
    fig, ax = plt.subplots(figsize=(5.4, 4.4), layout="constrained")
    if diverging:
        lim = float(np.nanmax(np.abs(M)))
        _heat(ax, M, LABELS, LABELS, DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), cbar_label=label)
    else:
        _heat(ax, M, LABELS, LABELS, BLUE_SEQ, vmin=0, vmax=float(np.nanmax(M)), cbar_label=label)
    ax.set_title(title)
    fig.savefig(out / name)
    plt.close(fig)
    return name


def fig_decisions(out: Path, summary: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(8, 3.4))
    y = np.arange(len(LABELS))[::-1]
    left = np.zeros(len(LABELS))
    for d in DECISIONS:
        w = summary.loc[LABELS, f"{d}_pct"].to_numpy()
        ax.barh(y, w, left=left, height=0.6, color=STATUS[d], label=d, edgecolor="#ffffff",
                linewidth=2)
        for yi, l0, wi in zip(y, left, w):
            if wi >= 7:
                ax.text(l0 + wi / 2, yi, f"{wi:.0f}%", ha="center", va="center", fontsize=7.5,
                        color="#0b0b0b" if d == "uncertain" else "#ffffff")
        left += w
    ax.set_yticks(y, [f"{SHORT[l]}  (n={summary.loc[l, 'n']:,})" for l in LABELS])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of the label's spans")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, handlelength=1)
    ax.set_title("Verdict per annotated label", pad=24)
    name = "fig_decisions_by_label.png"
    fig.savefig(out / name)
    plt.close(fig)
    return name


def fig_pairs(out: Path, summary: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    for ax, kind in zip(axes, ("suspicious", "uncertain")):
        P = pd.read_csv(out / f"pairs_{kind}.csv", index_col=0).reindex(index=LABELS, columns=LABELS)
        pct = 100 * P.to_numpy(dtype=float) / summary.loc[LABELS, "n"].to_numpy()[:, None]
        np.fill_diagonal(pct, np.nan)
        _heat(ax, pct, LABELS, LABELS, BLUE_SEQ, vmin=0, vmax=max(float(np.nanmax(pct)), 1e-9),
              fmt="{:.1f}", cbar_label="% of the row label's spans")
        ax.set_title(f"{kind.capitalize()}: annotated (row) -> preferred label (column)")
    name = "fig_label_pairs.png"
    fig.savefig(out / name)
    plt.close(fig)
    return name


def fig_confusion(out: Path, heldout: dict) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    for ax, m in zip(axes, ("dim", "pca")):
        C = np.asarray(heldout[m]["confusion"], dtype=float)
        R = 100 * C / np.maximum(C.sum(1, keepdims=True), 1)
        _heat(ax, R, LABELS, LABELS, BLUE_SEQ, vmin=0, vmax=100, fmt="{:.0f}",
              cbar_label="% of the row label's spans")
        ax.set_title(f"{m.upper()}: annotated (row) vs top label (column), held-out")
    name = "fig_confusion.png"
    fig.savefig(out / name)
    plt.close(fig)
    return name


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.to_numpy()) + " |")
    return "\n".join(lines)


def write_report(out: Path) -> None:
    res = json.loads((out / "summary.json").read_text())
    curve = pd.read_csv(out / "layer_scores.csv")
    summary = pd.read_csv(out / "label_summary.csv", index_col=0)
    best, chosen, cands = res["best_layer"], res["layer"], res["candidate_layers"]
    figs = {
        "layers": fig_layers(out, curve, best, chosen, cands),
        "layers_by_label": fig_layer_label_heat(out, curve),
        "class_cos": fig_matrix(out, pd.read_csv(out / "class_cos_centered.csv", index_col=0)
                                .to_numpy(), f"Mean centered cosine between labels, layer {chosen}",
                                "fig_class_cos.png", "mean cosine"),
        "dir_dim": fig_matrix(out, pd.read_csv(out / "direction_cos_dim.csv", index_col=0)
                              .to_numpy(), f"Cosine between DiffInMeans directions, layer {chosen}",
                              "fig_direction_cos_dim.png", "cosine"),
        "dir_pca": fig_matrix(out, pd.read_csv(out / "direction_cos_pca.csv", index_col=0)
                              .to_numpy(), f"Cosine between PCA directions, layer {chosen}",
                              "fig_direction_cos_pca.png", "cosine"),
        "decisions": fig_decisions(out, summary),
        "pairs": fig_pairs(out, summary),
        "confusion": fig_confusion(out, res["heldout"]),
    }
    if (out / "decisions_by_layer.csv").exists():
        figs["robust"] = "decisions_by_layer.csv"

    dec = res["decisions"]
    n = res["n_spans"]
    ho = res["heldout"]
    per_label = pd.DataFrame({
        "label": LABELS,
        "n": [f"{summary.loc[l, 'n']:,}" for l in LABELS],
        "consistent %": [summary.loc[l, "consistent_pct"] for l in LABELS],
        "uncertain %": [summary.loc[l, "uncertain_pct"] for l in LABELS],
        "suspicious %": [summary.loc[l, "suspicious_pct"] for l in LABELS],
        "AUC dim": [f"{ho['dim']['auc_one_vs_rest'][l]:.3f}" for l in LABELS],
        "AUC pca": [f"{ho['pca']['auc_one_vs_rest'][l]:.3f}" for l in LABELS],
        "cos(dim, pca)": [f"{res['dim_vs_pca_cos'][l]:.2f}" for l in LABELS],
        "top suggestions (suspicious)": [summary.loc[l, "top_suggested_for_suspicious"] or "-"
                                         for l in LABELS],
    })
    reasons = pd.read_csv(out / "uncertain_reasons.csv", index_col=0).reindex(LABELS).fillna(0)
    reason_cols = [c for c in ("both_support", "dim_only", "pca_only", "both_reject")
                   if c in reasons.columns]
    reason_tab = (100 * reasons[reason_cols].div(reasons[reason_cols].sum(1), axis=0)).round(1)
    reason_tab.insert(0, "label", reason_tab.index)
    spread = {}
    for m in ("dim", "pca"):
        C = pd.read_csv(out / f"direction_cos_{m}.csv", index_col=0).to_numpy()
        spread[m] = float(np.abs(C[~np.eye(len(C), dtype=bool)]).mean())
    stable = res.get("suspicious_stable_majority_layers")
    lines = [
        f"# Annotation verification report: {res['model']}",
        "",
        f"- traces {res['n_traces']:,}, spans {n:,}; per-label sample {res['n_sample']:,} spans "
        f"(both folds); CoT format `{res['format']}`, pooling `{res['pool']}`",
        f"- candidate layers {cands}; best by mean(intra) - mean(inter): **{best}**; "
        f"verdicts use layer **{chosen}** of {res['n_blocks']} blocks",
        f"- how much label signal the representation carries (held-out, cross-fitted): "
        f"DiffInMeans picks the annotated label out of 7 for {ho['dim']['accuracy']:.1%} of spans "
        f"(balanced {ho['dim']['balanced_accuracy']:.1%}; chance 14.3%). One-vs-rest AUC of each "
        f"label's own direction is in the table below. PCA's 7-way pick is weaker "
        f"({ho['pca']['accuracy']:.1%}), so suggested labels come from DiffInMeans only",
        f"- spread of the directions: mean |cos| between different labels' directions is "
        f"{spread['dim']:.2f} for DiffInMeans and {spread['pca']:.2f} for PCA (higher = the "
        f"labels' directions overlap more)",
        "",
        "## Verdicts",
        "",
        f"consistent **{dec['consistent']:,}** ({dec['consistent'] / n:.1%}), "
        f"uncertain **{dec['uncertain']:,}** ({dec['uncertain'] / n:.1%}), "
        f"suspicious **{dec['suspicious']:,}** ({dec['suspicious'] / n:.1%})"
        + (f"; {stable:,} suspicious spans are suspicious at at least half of the candidate layers"
           if stable is not None else ""),
        "",
        _md_table(per_label),
        "",
        f"![decisions]({figs['decisions']})",
        "",
        "Each method tests the span against its annotated label's direction (calibrated cosine "
        "z >= 0: support). `both_support` = consistent, `both_reject` = suspicious, and "
        "uncertain splits into `dim_only` (only DiffInMeans supports) and `pca_only` "
        "(% of the label's spans).",
        "",
        _md_table(reason_tab),
        "",
        "## Between labels",
        "",
        "Where non-consistent spans point: each cell is the share of the row label's spans whose "
        "best alternative under DiffInMeans is the column label (left: both methods reject the "
        "annotation; right: the methods disagree).",
        "",
        f"![pairs]({figs['pairs']})",
        "",
        f"![class cos]({figs['class_cos']})",
        "",
        f"![dim]({figs['dir_dim']})  ![pca]({figs['dir_pca']})",
        "",
        f"![confusion]({figs['confusion']})",
        "",
        "## Layer selection",
        "",
        f"![layers]({figs['layers']})",
        "",
        f"![layers by label]({figs['layers_by_label']})",
        "",
        "## Files",
        "",
        "- `span_verdicts.csv`: one row per span: decision, reason, suggested label, calibrated "
        "scores (`z_own_*` against the annotated label, `z_alt_dim` for the best alternative), "
        "`outranked_dim`, stability across layers, text",
        "- `examples_suspicious.md`: the strongest suspicious spans per label, with neighbours",
        "- `label_summary.csv`, `pairs_suspicious.csv`, `pairs_uncertain.csv`, "
        "`uncertain_reasons.csv`, `decisions_by_layer.csv`",
        "- `layer_scores.csv`, `class_cos_*.csv`, `direction_cos_*.csv`, `directions.npz`, "
        "`summary.json`",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"[report] {out / 'report.md'}", flush=True)
