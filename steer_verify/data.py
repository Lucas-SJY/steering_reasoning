"""Stage 1 -- prepare: traces with and without labels, folds, and the per-label sample.

The assistant text is built exactly as train/src/prepare_data.py builds the SFT target
(``build_example`` with ``--label-format bracket --think-format think``): every span is
stripped, optionally prefixed with ``[label] ``, and spans are joined by a blank line inside
``<think>\\n...``. Only the prefix up to the last span is kept: the model is causal, so the
text after ``</think>`` cannot change any span's hidden state.

For every span we record the character range of its *text* (never the ``[label]`` tag) in
both versions, so the extractor can find the span's tokens in either one.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import LABEL_TO_ID, LABELS

THINK_OPEN = "<think>\n"
SEP = "\n\n"


def load_label_files(data_dir: Path) -> list[dict]:
    """All ``sample_*.json`` files of the annotation, sorted by id."""
    files = sorted(Path(data_dir).glob("sample_*.json"))
    if not files:
        raise SystemExit(f"no sample_*.json under {data_dir}")
    traces = []
    for f in files:
        d = json.loads(f.read_text())
        spans = []
        for s in d["spans"]:
            text = s["text"].strip()
            if not text:  # build_example drops empty spans too
                continue
            if s["label"] not in LABEL_TO_ID:
                raise SystemExit(f"{f.name}: unknown label {s['label']!r}")
            spans.append({"label": s["label"], "text": text, "start": s["start"], "end": s["end"]})
        if spans and (d.get("question") or "").strip():
            traces.append({"id": d["id"], "question": d["question"].strip(), "spans": spans})
    return traces


def build_cot(spans: list[dict], labeled: bool) -> tuple[str, list[tuple[int, int]]]:
    """Assistant prefix and the char range of each span's text inside it."""
    out, ranges, pos = [THINK_OPEN], [], len(THINK_OPEN)
    for i, s in enumerate(spans):
        if i:
            out.append(SEP)
            pos += len(SEP)
        if labeled:
            tag = f"[{s['label']}] "
            out.append(tag)
            pos += len(tag)
        out.append(s["text"])
        ranges.append((pos, pos + len(s["text"])))
        pos += len(s["text"])
    text = "".join(out)
    assert all(text[a:b] == s["text"] for (a, b), s in zip(ranges, spans))
    return text, ranges


def prepare(data_dir: Path, work_dir: Path, n_per_label: int, folds: int, seed: int,
            max_traces: int | None) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    traces = load_label_files(data_dir)
    n_all = len(traces)
    if max_traces and max_traces < len(traces):
        keep = np.sort(rng.choice(len(traces), size=max_traces, replace=False))
        traces = [traces[i] for i in keep]

    # Folds are assigned per trace, so the spans of one trace never sit on both sides of
    # the cross-fit: neighbouring spans share context and would leak.
    fold_of = np.empty(len(traces), dtype=int)
    fold_of[rng.permutation(len(traces))] = np.arange(len(traces)) % folds

    rows = []
    with open(work_dir / "traces.jsonl", "w") as fh:
        for t_idx, tr in enumerate(traces):
            plain, r_plain = build_cot(tr["spans"], labeled=False)
            labeled, r_lab = build_cot(tr["spans"], labeled=True)
            fh.write(json.dumps({
                "id": tr["id"], "trace_idx": t_idx, "question": tr["question"],
                "cot": {"plain": plain, "labeled": labeled},
                "char_spans": {"plain": r_plain, "labeled": r_lab},
            }, ensure_ascii=False) + "\n")
            for s_idx, s in enumerate(tr["spans"]):
                rows.append({
                    "sample_id": tr["id"], "trace_idx": t_idx, "span_idx": s_idx,
                    "label": s["label"], "label_id": LABEL_TO_ID[s["label"]],
                    "fold": int(fold_of[t_idx]), "sent_start": s["start"], "sent_end": s["end"],
                    "text": s["text"],
                })
    spans = pd.DataFrame(rows)
    spans.insert(0, "uid", np.arange(len(spans)))

    # "Prepare 1000 examples for each label": N per label inside every fold, drawn without
    # replacement. A fold short of N spans for a label contributes all it has.
    spans["in_sample"] = False
    counts = {}
    for f in range(folds):
        for lab in LABELS:
            pool = spans.index[(spans.fold == f) & (spans.label == lab)].to_numpy()
            take = rng.choice(pool, size=min(n_per_label, len(pool)), replace=False)
            spans.loc[take, "in_sample"] = True
            counts[f"fold{f}/{lab}"] = int(len(take))
    spans["sample_row"] = -1
    sample_idx = spans.index[spans.in_sample].to_numpy()
    spans.loc[sample_idx, "sample_row"] = np.arange(len(sample_idx))

    spans.to_csv(work_dir / "spans.csv", index=False)
    meta = {
        "data_dir": str(data_dir), "n_label_files": n_all, "n_traces": len(traces),
        "n_spans": int(len(spans)), "n_sample": int(len(sample_idx)), "folds": folds,
        "n_per_label": n_per_label, "seed": seed, "sample_counts": counts,
        "label_counts": spans.label.value_counts().to_dict(),
    }
    (work_dir / "prepare_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[prepare] {len(traces)} traces, {len(spans)} spans, {len(sample_idx)} in the "
          f"per-label sample ({n_per_label}/label/fold x {folds} folds)")
    short = {k: v for k, v in counts.items() if v < n_per_label}
    if short:
        print(f"[prepare] labels short of {n_per_label} in a fold: {short}")


def read_traces(work_dir: Path) -> list[dict]:
    with open(work_dir / "traces.jsonl") as fh:
        return [json.loads(line) for line in fh]


def read_spans(work_dir: Path) -> pd.DataFrame:
    return pd.read_csv(work_dir / "spans.csv", keep_default_na=False)
