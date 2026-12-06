"""Stage 3 -- analyze: layer selection, cross-fitted directions, per-span verdicts.

Layer selection. For every hidden-state index the per-label sample (both folds) gives a 7 x 7
matrix of mean cosine similarity between and within labels; per label
score = mean(intra-label cosine) - mean(inter-label cosine), and a layer's score is the mean
over labels. The best layer is the highest-scoring one among the candidate layers (the paper's
25th-80th percentile grid, step 2), unless --layer forces one.

Cross-fitting. Directions for fold k are fit on the sample spans of the *other* folds and
applied to every span of fold k, so no span is ever judged by a direction it helped build.

Verdict ("cosine with the candidate behavior"). For a span annotated y, each method m (DIM,
PCA) looks at the calibrated cosine z_m[y] between the span and the direction of its *own*
label -- a one-vs-rest test of the annotation:
  support  z_m[y] >= 0   (the span is on y's side of y's boundary)
  reject   z_m[y] <  0
and the two methods combine into
  consistent   both support
  suspicious   both reject
  uncertain    they disagree (reason: dim_only = only DIM supports, pca_only = only PCA does)
``suggested_label`` (non-consistent spans) is the label whose DIM direction scores the span
highest among c != y. Only DIM ranks labels: its 7-way pick is clearly more accurate than
PCA's (Qwen3-8B: 67% vs 42% held-out), and with Qwen3-0.6B the seven PCA directions even
collapse toward one shared axis (mean |cos| 0.52 between labels), where a PCA argmax is decided
by calibration offsets rather than by the span. ``outranked_dim`` marks spans, consistent ones included,
for which DIM scores another label above the annotated one.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import DECISIONS, LABELS
from .data import read_spans
from .geometry import (METHODS, Directions, class_cos_matrix, direction_cos, fit_directions,
                       separation_scores)

K = len(LABELS)
CHUNK = 20000


# ---------------------------------------------------------------------------- layer selection
def layer_curve(work_dir: Path, spans: pd.DataFrame, n_hs: int) -> tuple[pd.DataFrame, dict]:
    sample = np.load(work_dir / "features" / "sample_all_layers.npy", mmap_mode="r")
    s = spans[spans.sample_row >= 0].sort_values("sample_row")
    y = s.label_id.to_numpy()
    rows, mats = [], {}
    for l in range(n_hs):
        X = np.asarray(sample[l], dtype=np.float32)
        row = {"layer": l}
        for center, tag in ((True, "centered"), (False, "raw")):
            M, n = class_cos_matrix(X, y, K, center)
            intra, inter, score = separation_scores(M, n)
            row[f"score_{tag}"] = float(score.mean())
            row[f"intra_{tag}"] = float(intra.mean())
            row[f"inter_{tag}"] = float(inter.mean())
            for c, lab in enumerate(LABELS):
                row[f"{tag}:{lab}"] = float(score[c])
            mats[(l, tag)] = M
        rows.append(row)
    return pd.DataFrame(rows), mats


# ------------------------------------------------------------------------------- cross-fitting
def load_layer(work_dir: Path, layer: int) -> np.ndarray:
    return np.load(work_dir / "features" / f"layer_{layer:02d}.npy", mmap_mode="r")


def crossfit(work_dir: Path, spans: pd.DataFrame, layer: int, seed: int,
             keep_scores: bool = True) -> tuple[dict, list[Directions]]:
    X_all = load_layer(work_dir, layer)
    y = spans.label_id.to_numpy()
    fold = spans.fold.to_numpy()
    in_sample = spans.in_sample.to_numpy().astype(bool)
    n = len(spans)
    out = {f"{k}_{m}": np.zeros((n, K), dtype=np.float32) for k in ("z", "cos") for m in METHODS}
    dirs = []
    for k in sorted(np.unique(fold)):
        fit = np.flatnonzero(in_sample & (fold != k))
        D = fit_directions(np.asarray(X_all[fit], dtype=np.float32), y[fit], K, layer, seed)
        dirs.append(D)
        audit = np.flatnonzero(fold == k)
        for a in range(0, len(audit), CHUNK):
            idx = audit[a:a + CHUNK]
            X = np.asarray(X_all[idx], dtype=np.float32)
            for m in METHODS:
                z, c = D.z(X, m)
                out[f"z_{m}"][idx], out[f"cos_{m}"][idx] = z, c
    if not keep_scores:
        out = {k: v for k, v in out.items() if k.startswith("z_")}
    return out, dirs


def decide(z_dim: np.ndarray, z_pca: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    ar = np.arange(len(y))
    names = np.array(LABELS, dtype=object)
    own_d, own_p = z_dim[ar, y], z_pca[ar, y]
    zo = z_dim.copy()
    zo[ar, y] = -np.inf
    alt = zo.argmax(1)                      # DIM's best label other than the annotated one
    z_alt = zo.max(1)
    sd, sp = own_d >= 0, own_p >= 0
    decision = np.where(sd & sp, "consistent", np.where(~sd & ~sp, "suspicious", "uncertain"))
    reason = np.select([sd & sp, ~sd & ~sp, sd & ~sp], ["both_support", "both_reject", "dim_only"],
                       default="pca_only")
    return pd.DataFrame({
        "decision": decision, "reason": reason,
        "suggested_label": np.where(decision == "consistent", "", names[alt]),
        "z_own_dim": own_d, "z_own_pca": own_p,
        "alt_label_dim": names[alt], "z_alt_dim": z_alt,
        "outranked_dim": z_alt > own_d,
        "top_dim": names[z_dim.argmax(1)],
        # larger = further below the annotated label's boundary under both methods
        "strength": -(own_d + own_p) / 2,
    })


# ------------------------------------------------------------------------------------ metrics
def heldout_metrics(scores: dict, y: np.ndarray) -> dict:
    out = {}
    for m in METHODS:
        z, c = scores[f"z_{m}"], scores[f"cos_{m}"]
        pred = z.argmax(1)
        conf = np.zeros((K, K), dtype=np.int64)
        np.add.at(conf, (y, pred), 1)
        recall = np.diag(conf) / np.maximum(conf.sum(1), 1)
        precision = np.diag(conf) / np.maximum(conf.sum(0), 1)
        auc = [float(roc_auc_score(y == k, c[:, k])) if 0 < (y == k).sum() < len(y) else None
               for k in range(K)]
        out[m] = {
            "accuracy": float((pred == y).mean()),
            "balanced_accuracy": float(recall.mean()),
            "recall": dict(zip(LABELS, recall.round(4).tolist())),
            "precision": dict(zip(LABELS, precision.round(4).tolist())),
            "auc_one_vs_rest": dict(zip(LABELS, auc)),
            "confusion": conf.tolist(),
        }
    return out


# --------------------------------------------------------------------------------- the stage
def analyze(work_dir: Path, out_dir: Path, layer: int | None, seed: int,
            robustness: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((work_dir / "extract_meta.json").read_text())
    spans = read_spans(work_dir)
    tokens = pd.read_csv(work_dir / "span_tokens.csv", keep_default_na=False)
    spans = spans.merge(tokens, on="uid", how="left")
    cands = meta["candidate_layers"]
    y = spans.label_id.to_numpy()

    # 1. layer-wise similarity on the per-label sample
    curve, mats = layer_curve(work_dir, spans, meta["n_hidden_states"])
    curve["candidate"] = curve.layer.isin(cands)
    curve.to_csv(out_dir / "layer_scores.csv", index=False)
    best = int(curve[curve.candidate].sort_values("score_centered").layer.iloc[-1])
    chosen = best if layer is None else int(layer)
    if chosen not in cands:
        raise SystemExit(f"layer {chosen} has no full-dataset features; candidates: {cands}")
    print(f"[analyze] best layer by mean(intra) - mean(inter): {best}; using {chosen}", flush=True)
    for tag in ("centered", "raw"):
        pd.DataFrame(mats[(chosen, tag)], index=LABELS, columns=LABELS).to_csv(
            out_dir / f"class_cos_{tag}.csv")

    # 2. cross-fitted directions and verdicts at the chosen layer
    scores, dirs = crossfit(work_dir, spans, chosen, seed)
    verdicts = decide(scores["z_dim"], scores["z_pca"], y)
    for m in METHODS:
        verdicts[f"cos_own_{m}"] = scores[f"cos_{m}"][np.arange(len(y)), y]

    # 3. robustness: the same verdict at every candidate layer
    if robustness:
        per_layer = {}
        for l in cands:
            z, _ = crossfit(work_dir, spans, l, seed, keep_scores=False)
            per_layer[l] = decide(z["z_dim"], z["z_pca"], y).decision.to_numpy()
            print(f"[analyze] robustness layer {l}: "
                  f"{(per_layer[l] == 'suspicious').mean():.1%} suspicious", flush=True)
        stack = np.stack(list(per_layer.values()))
        verdicts["n_layers_suspicious"] = (stack == "suspicious").sum(0)
        verdicts["n_layers_consistent"] = (stack == "consistent").sum(0)
        verdicts["n_layers"] = len(cands)
        pd.DataFrame({d: [(per_layer[l] == d).mean() for l in cands] for d in DECISIONS},
                     index=pd.Index(cands, name="layer")).to_csv(out_dir / "decisions_by_layer.csv")

    table = pd.concat([spans[["uid", "sample_id", "span_idx", "label", "fold", "in_sample",
                              "n_tok", "last_token"]].reset_index(drop=True),
                       verdicts.reset_index(drop=True),
                       spans[["text"]].reset_index(drop=True)], axis=1)
    table.to_csv(out_dir / "span_verdicts.csv", index=False)

    # 4. summaries
    summary = (table.groupby("label").decision.value_counts(normalize=False).unstack(fill_value=0)
               .reindex(index=LABELS, columns=DECISIONS, fill_value=0))
    summary.insert(0, "n", summary.sum(1))
    for d in DECISIONS:
        summary[f"{d}_pct"] = (100 * summary[d] / summary.n).round(2)
    sus = table[table.decision == "suspicious"]
    unc = table[table.decision == "uncertain"]
    summary["top_suggested_for_suspicious"] = [
        ", ".join(f"{k} ({v})" for k, v in sus[sus.label == lab].suggested_label
                  .value_counts().head(3).items()) for lab in LABELS]
    summary.to_csv(out_dir / "label_summary.csv")
    for name, part in (("suspicious", sus), ("uncertain", unc)):
        pd.crosstab(part.label, part.suggested_label).reindex(
            index=LABELS, columns=LABELS, fill_value=0).to_csv(out_dir / f"pairs_{name}.csv")
    reasons = table.groupby("label").reason.value_counts().unstack(fill_value=0).reindex(LABELS)
    reasons.to_csv(out_dir / "uncertain_reasons.csv")

    # 5. diagnostics: held-out separability and direction geometry
    metrics = heldout_metrics(scores, y)
    dcos = [direction_cos(D) for D in dirs]
    geo = {k: np.mean([g[k] for g in dcos], axis=0) for k in dcos[0]}
    for m in METHODS:
        pd.DataFrame(geo[m], index=LABELS, columns=LABELS).to_csv(out_dir / f"direction_cos_{m}.csv")
    np.savez(out_dir / "directions.npz", layer=chosen, labels=np.array(LABELS),
             **{f"fold{i}_{k}": v for i, D in enumerate(dirs)
                for k, v in (("mu", D.mu), ("dim", D.vec["dim"]), ("pca", D.vec["pca"]),
                             ("t_dim", D.t["dim"]), ("t_pca", D.t["pca"]),
                             ("s_dim", D.s["dim"]), ("s_pca", D.s["pca"]))})
    result = {
        "model": meta["model"], "format": meta["format"], "pool": meta["pool"],
        "n_traces": meta["n_traces"], "n_spans": int(len(table)), "n_sample": meta["n_sample"],
        "candidate_layers": cands, "best_layer": best, "layer": chosen,
        "n_blocks": meta["n_blocks"],
        "decisions": table.decision.value_counts().reindex(DECISIONS, fill_value=0).to_dict(),
        "dim_vs_pca_cos": dict(zip(LABELS, geo["dim_vs_pca"].round(4).tolist())),
        "pc1_explained_variance": dict(zip(
            LABELS, np.mean([D.pc1_evr for D in dirs], axis=0).round(4).tolist())),
        "heldout": metrics,
    }
    if robustness:
        stable = (table.decision == "suspicious") & (table.n_layers_suspicious >= (len(cands) + 1) // 2)
        result["suspicious_stable_majority_layers"] = int(stable.sum())
    (out_dir / "summary.json").write_text(json.dumps(result, indent=1))
    write_examples(table, out_dir / "examples_suspicious.md")
    print(f"[analyze] decisions: {result['decisions']}", flush=True)
    return result


def write_examples(table: pd.DataFrame, path: Path, per_label: int = 8, width: int = 400) -> None:
    """The most strongly suspicious spans of each label, with their neighbours for context."""
    by_key = table.set_index(["sample_id", "span_idx"])

    def show(sid, idx):
        if (sid, idx) not in by_key.index:
            return None
        r = by_key.loc[(sid, idx)]
        t = r.text if len(r.text) <= width else r.text[:width] + " ..."
        return f"[{r.label}] {t}"

    lines = ["# Most suspicious spans per label", "",
             "Sorted by `strength` = -(z_own_dim + z_own_pca) / 2: how far, in calibrated units, "
             "the span sits below its annotated label's boundary under both methods. The "
             "suggested label is DIM's best alternative. `stable` = suspicious at that many of "
             "the candidate layers.", ""]
    sus = table[table.decision == "suspicious"]
    for lab in LABELS:
        part = sus[sus.label == lab].sort_values("strength", ascending=False).head(per_label)
        lines += [f"## {lab}  ({(sus.label == lab).sum()} suspicious)", ""]
        for _, r in part.iterrows():
            stable = (f", stable {r.n_layers_suspicious}/{r.n_layers}"
                      if "n_layers_suspicious" in r else "")
            lines += [f"**{r.sample_id} span {r.span_idx}**: annotated `{r.label}` -> suggested "
                      f"`{r.suggested_label}` (z_own dim {r.z_own_dim:.2f}, pca {r.z_own_pca:.2f}; "
                      f"strength {r.strength:.2f}{stable})", ""]
            for off, tag in ((-1, "prev"), (0, "SPAN"), (1, "next")):
                s = show(r.sample_id, r.span_idx + off)
                if s:
                    lines.append(f"> {'**' if off == 0 else ''}{tag}{'**' if off == 0 else ''}: "
                                 f"{s.replace(chr(10), ' ')}")
                    lines.append(">")
            lines.append("")
    path.write_text("\n".join(lines))
