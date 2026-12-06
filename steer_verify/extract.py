"""Stage 2 -- extract: one forward pass per trace, hidden states at every span.

Following SteeringSafety (App. A.1.1), activations are read from the residual stream at the
*input* of each transformer block. With ``output_hidden_states=True`` a decoder-only HF model
returns ``L + 1`` tensors: index ``l < L`` is the input of block ``l`` (index 0 is the token
embedding), index ``L`` is the final, normed output. "Layer l" below always means that index.

The sequence fed to the model is the one the SFT trainer sees: the user turn rendered through
the chat template with a generation prompt, then ``<think>\\n`` and the spans, without their
``[label]`` tags by default. Each span's representation is the hidden state at its last token
(``--pool last``, the plan and the paper's position -1), or the mean over its tokens
(``--pool mean``). If keeping all ``L + 1`` full-length states of a long trace runs out of GPU
memory, that trace is redone with forward hooks that keep only the span positions; the hooks
read the very same tensors (checked to be bit-identical), so the fallback changes nothing but
memory.

Two feature stores are written, both float16 ``.npy`` memmaps:
  features/sample_all_layers.npy  [n_layers+1, n_sample, d]  the per-label sample, every layer
                                                             (layer-wise similarity curve)
  features/layer_XX.npy           [n_spans, d]               every span, at each candidate
                                                             layer (verification)
Candidate layers are the paper's direction-selection grid: the 25th to 80th percentile of the
layers, step 2.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .data import read_spans, read_traces

F16_MAX = 65504.0


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[name]


def candidate_layers(n_blocks: int, lo: float, hi: float, step: int) -> list[int]:
    start, stop = math.ceil(lo * n_blocks), math.floor(hi * n_blocks)
    return list(range(max(start, 1), min(stop, n_blocks - 1) + 1, step))


def build_prompt(tokenizer, question: str) -> tuple[str, str]:
    if getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
        return prompt, "chat_template"
    return f"{question}\n\n", "plain"


def span_token_ranges(offsets: np.ndarray, char_spans) -> list[tuple[int, int]]:
    """Inclusive (first, last) token index of each char range.

    last  = the last token that starts before the span's final char ends, which for a span
            followed by a blank line is often a merged ".\\n\\n" token: the token that closes it.
    first = the first token that ends after the span's first char.
    """
    starts, ends = offsets[:, 0], offsets[:, 1]
    out = []
    for a, b in char_spans:
        last = int(np.searchsorted(starts, b, side="left")) - 1
        first = int(np.searchsorted(ends, a, side="right"))
        if not (0 <= first <= last):
            raise ValueError(f"span chars {a}:{b} map to no token")
        out.append((first, last))
    return out


def make_pool_fn(pool: str, lo: torch.Tensor, hi: torch.Tensor):
    """[T, d] states of one layer -> [n_spans, d] float32 span vectors."""
    if pool == "last":
        return lambda h: h.index_select(0, hi).float()
    cnt = (hi - lo + 1).unsqueeze(1).float()

    def mean(h):
        cs = torch.cat([torch.zeros_like(h[:1], dtype=torch.float32), h.float().cumsum(0)])
        return (cs[hi + 1] - cs[lo]) / cnt
    return mean


def features_from_hidden_states(model, ids_t, n_hs: int, pool_fn) -> torch.Tensor:
    """The plan's route: output_hidden_states=True, then pool every layer. [n_hs, S, d]."""
    out = model(input_ids=ids_t, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    if len(hs) != n_hs:
        raise SystemExit(f"expected {n_hs} hidden states, got {len(hs)}")
    feats = torch.stack([pool_fn(h[0]) for h in hs])
    del out, hs
    return feats


def features_from_hooks(model, ids_t, n_hs: int, pool_fn) -> torch.Tensor:
    """Same tensors as features_from_hidden_states, without keeping full-length states:
    a pre-hook on block l sees hidden_states[l], a hook on the final norm sees the last one."""
    caught: list = [None] * n_hs

    def pre(i):
        def hook(_mod, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            caught[i] = pool_fn(h[0])
        return hook

    handles = [blk.register_forward_pre_hook(pre(i), with_kwargs=True)
               for i, blk in enumerate(model.layers)]
    handles.append(model.norm.register_forward_hook(
        lambda _m, _i, out: caught.__setitem__(n_hs - 1, pool_fn(out[0]))))
    try:
        model(input_ids=ids_t, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return torch.stack(caught)


def extract(work_dir: Path, model_name: str, fmt: str, pool: str, device_name: str,
            dtype_name: str, band: tuple[float, float], layer_step: int,
            log_every: int = 50) -> None:
    from transformers import AutoModel, AutoTokenizer

    traces = read_traces(work_dir)
    spans = read_spans(work_dir)
    device = pick_device(device_name)
    dtype = pick_dtype(dtype_name, device)
    print(f"[extract] model={model_name} device={device} dtype={dtype} format={fmt} pool={pool}",
          flush=True)

    tok = AutoTokenizer.from_pretrained(model_name)
    if not tok.is_fast:
        raise SystemExit("a fast tokenizer is required for offset mapping")
    load_kw = {"dtype": dtype}
    if device.type == "cuda":
        load_kw["device_map"] = {"": device.index or 0}
    # AutoModel, not AutoModelForCausalLM: no LM head, so no [seq, vocab] logits tensor.
    model = AutoModel.from_pretrained(model_name, **load_kw)
    if device.type != "cuda":
        model = model.to(device)
    model.eval()
    n_blocks = model.config.num_hidden_layers
    d = model.config.hidden_size
    n_hs = n_blocks + 1
    layers = candidate_layers(n_blocks, band[0], band[1], layer_step)
    print(f"[extract] {n_blocks} blocks, d={d}, candidate layers {layers}", flush=True)

    feat_dir = work_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    n_spans = len(spans)
    sample_rows = spans.sample_row.to_numpy()
    n_sample = int((sample_rows >= 0).sum())
    sample_mm = np.lib.format.open_memmap(feat_dir / "sample_all_layers.npy", mode="w+",
                                          dtype=np.float16, shape=(n_hs, n_sample, d))
    layer_mm = {l: np.lib.format.open_memmap(feat_dir / f"layer_{l:02d}.npy", mode="w+",
                                             dtype=np.float16, shape=(n_spans, d))
                for l in layers}

    # uid lookup: spans.csv is ordered by trace then span, so each trace is a contiguous block.
    first_uid = spans.groupby("trace_idx").uid.min().to_dict()
    tok_first = np.full(n_spans, -1, dtype=np.int64)
    tok_last = np.full(n_spans, -1, dtype=np.int64)
    last_tok_text = [""] * n_spans
    seq_len = np.zeros(len(traces), dtype=np.int64)
    clipped = 0
    n_fallback = 0
    prompt_mode = None
    t0, n_tok_done = time.time(), 0

    for k, tr in enumerate(traces):
        prompt, prompt_mode = build_prompt(tok, tr["question"])
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        enc = tok(tr["cot"][fmt], add_special_tokens=False, return_offsets_mapping=True)
        offsets = np.asarray(enc["offset_mapping"], dtype=np.int64)
        ranges = span_token_ranges(offsets, tr["char_spans"][fmt])
        P = len(p_ids)
        firsts = np.array([P + a for a, _ in ranges])
        lasts = np.array([P + b for _, b in ranges])
        ids = (p_ids + enc["input_ids"])[: int(lasts.max()) + 1]   # causal: nothing after is needed
        seq_len[k] = len(ids)

        lo = torch.as_tensor(firsts, device=device)
        hi = torch.as_tensor(lasts, device=device)
        pool_fn = make_pool_fn(pool, lo, hi)
        ids_t = torch.tensor([ids], device=device)
        with torch.inference_mode():
            feats = None
            try:
                feats = features_from_hidden_states(model, ids_t, n_hs, pool_fn)
            except torch.cuda.OutOfMemoryError:
                pass   # retried below, once the traceback no longer pins the forward's tensors
            if feats is None:
                # Holding all n_hs [T, d] states of a long trace can overflow a 24G card;
                # the hooks keep only the span positions and give the same numbers.
                torch.cuda.empty_cache()
                n_fallback += 1
                feats = features_from_hooks(model, ids_t, n_hs, pool_fn)
            over = feats.abs() > F16_MAX
            if over.any():
                clipped += int(over.sum())
                feats = feats.clamp(-F16_MAX, F16_MAX)
            feats = feats.to(torch.float16).cpu().numpy()

        u0 = first_uid[tr["trace_idx"]]
        uids = np.arange(u0, u0 + len(ranges))
        tok_first[uids], tok_last[uids] = firsts, lasts
        for u, p in zip(uids, lasts):
            last_tok_text[u] = tok.decode([ids[p]])
        for l in layers:
            layer_mm[l][uids] = feats[l]
        srow = sample_rows[uids]
        m = srow >= 0
        if m.any():
            sample_mm[:, srow[m]] = feats[:, m]

        n_tok_done += len(ids)
        if (k + 1) % log_every == 0 or k + 1 == len(traces):
            el = time.time() - t0
            eta = el / (k + 1) * (len(traces) - k - 1)
            print(f"[extract] {k + 1}/{len(traces)} traces  {n_tok_done / el:,.0f} tok/s  "
                  f"elapsed {el / 60:.1f}m  eta {eta / 60:.1f}m", flush=True)

    sample_mm.flush()
    for mm in layer_mm.values():
        mm.flush()
    spans["tok_first"], spans["tok_last"] = tok_first, tok_last
    spans["n_tok"] = tok_last - tok_first + 1
    spans["last_token"] = last_tok_text
    spans[["uid", "tok_first", "tok_last", "n_tok", "last_token"]].to_csv(
        work_dir / "span_tokens.csv", index=False)
    meta = {
        "model": model_name, "format": fmt, "pool": pool, "device": str(device),
        "dtype": str(dtype), "n_blocks": n_blocks, "n_hidden_states": n_hs, "d": d,
        "candidate_layers": layers, "band": list(band), "layer_step": layer_step,
        "prompt_mode": prompt_mode, "n_traces": len(traces), "n_spans": n_spans,
        "n_sample": n_sample, "tokens_total": int(seq_len.sum()),
        "seq_len_max": int(seq_len.max()), "seq_len_mean": float(seq_len.mean()),
        "f16_clipped_values": clipped, "oom_hook_fallbacks": n_fallback, "seconds": round(time.time() - t0, 1),
        "layer_index": "hidden_states[l] = input of block l (l < n_blocks); "
                       "hidden_states[n_blocks] = final normed output",
    }
    (work_dir / "extract_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[extract] done in {meta['seconds'] / 60:.1f}m, {meta['tokens_total']:,} tokens, "
          f"{clipped} values clipped to float16 range, {n_fallback} traces via the hook fallback",
          flush=True)
