# Verifying reasoning-span labels with steering directions

A demo that checks the span annotations in `dataset/corrected_sft_v9/` against the model's own
representations. Every span of a DeepSeek-R1 reasoning trace carries one of seven labels
(`restating_problem`, `recalling_knowledge`, `logical_deduction`, `reflecting`, `verifying`,
`correcting_itself`, `concluding`). If a label marks a real kind of reasoning step, spans that
share it should sit together in the residual stream, and a direction built from them should pick
them out. Spans that their own label's direction rejects are flagged for review.

The direction-building methods follow **SteeringSafety** (DiffInMeans and PCA, App. A.1.1),
and the comparison uses cosine similarity as in CAST-style conditional steering.

```
dataset ──► hidden-state extraction ──► DiffInMeans ─┐
            (labels removed, every layer)  PCA ──────┤──► cosine with every label's direction
                                                      └──► final decision: consistent /
                                                           uncertain / suspicious
```

## Pipeline

`python -m steer_verify {prepare,extract,analyze,all}`. Each stage writes into `--work-dir`
(large) or `--out-dir` (results), so stages can be rerun separately.

### 1. prepare (`steer_verify/data.py`)

- Loads every `sample_*.json` (4,935 traces, 190,126 spans).
- Builds each trace **with and without** label tags, exactly as `../train/src/prepare_data.py`
  builds the SFT target: spans stripped, optionally prefixed with `[label] `, joined by a blank
  line after `<think>\n`. The character range of every span's text is recorded in both versions.
- Splits traces into **2 folds** (by trace, so neighbouring spans never straddle the split) and
  draws **1,000 spans per label per fold** (14,000 in total) for direction fitting.

### 2. extract (`steer_verify/extract.py`)

- Input = the user turn through the model's chat template + `<think>\n` + the CoT **without
  labels**; the text after the last span is dropped (the model is causal, it cannot matter).
- **One forward pass per trace** with `output_hidden_states=True`. For each span, the hidden
  state at its **last token** is taken at every layer (`--pool mean` averages the span's tokens
  instead). Token positions come from the fast tokenizer's offset mapping; the last token is
  usually the merged `.\n\n` token that closes the span.
- Layer `l` = `hidden_states[l]` = the residual stream at the **input of block `l`** (index 0 is
  the embedding), which is where SteeringSafety reads activations. This was checked against
  forward pre-hooks on Qwen3.
- Stored as float16 memmaps: all layers for the 14,000-span sample, and the **candidate layers**
  for all 190k spans. Candidates are the paper's direction-search grid: the 25th to 80th
  percentile of the layers, step 2.

### 3. analyze (`steer_verify/verify.py`, `steer_verify/geometry.py`)

**Layer selection.** For each layer, the per-label sample gives a 7×7 matrix of mean pairwise
cosine similarity (diagonal: within a label; off-diagonal: between two labels; computed exactly
from per-label sums of unit vectors, so no 14k×14k matrix is needed). Per label,
`score = mean(intra-class) − mean(inter-class)`; the layer's score is the mean over labels, and
the best candidate layer is used. Vectors are centered on the balanced mean of the labels first:
raw residual-stream vectors share a large common component, which compresses all cosines toward
1 (the raw curve is reported as well).

**Directions** (one per label, label vs. the rest, unit length):

| method | direction |
|---|---|
| DiffInMeans | mean(label) − mean of the other labels' means |
| PCA | first principal component of the label's spans plus an equal-sized, label-balanced draw of the others, sign-flipped so that the label projects higher |

**Calibrated cosine.** For span `x` and label `c`, `cos(x − μ, d_c)`, with `μ` the balanced mean.
Each direction's cosines live on their own scale, so each gets a threshold `t_c` (midpoint of its
own label's mean cosine and the other labels' balanced mean) and a scale `s_c` (std over the fit
sample): `z_c = (cos − t_c) / s_c`, positive on the label's side of the boundary.

**Cross-fitting.** Directions fit on fold A's sample judge every span of fold B, and vice versa,
so no span is judged by a direction it helped build.

**Final decision: cosine with the candidate behavior.** The candidate behavior of a span is
its annotated label `y`. Each method tests the span against `y`'s own direction (one-vs-rest):
it *supports* the annotation if `z_y ≥ 0` and *rejects* it otherwise. Then

| decision | rule |
|---|---|
| consistent | both methods support `y` |
| suspicious | both methods reject `y` |
| uncertain | the methods disagree; `reason` = `dim_only` or `pca_only` (which one supports) |

`suggested_label` is the label whose DiffInMeans direction scores the span highest among the
others. Only DiffInMeans ranks labels: its 7-way pick is clearly more accurate than PCA's
(Qwen3-8B: 67% vs 42% held-out), and with Qwen3-0.6B the seven PCA directions even collapse
toward one shared axis (mean |cos| 0.52 between labels), where a PCA argmax is decided by
calibration offsets rather than by the span. `outranked_dim` marks spans, consistent ones included, for
which DiffInMeans scores another label above the annotated one.

**Robustness.** The same verdict is recomputed at every candidate layer;
`n_layers_suspicious` counts at how many layers a span is suspicious.

**Held-out diagnostics.** One-vs-rest AUC of every label's direction (how well the
representation separates that label), DiffInMeans' 7-way accuracy and confusion matrix, cosine
between each label's DIM and PCA directions, and between different labels' directions.

## Usage

```bash
conda activate steering_repre
pip install torch -r requirements.txt

# quick local check (Apple MPS or CPU): small model, 200 traces, 50 spans/label/fold
python -m steer_verify all --model Qwen/Qwen3-0.6B --max-traces 200 --n-per-label 50 \
    --work-dir runs/smoke/work

# full dataset, local
python -m steer_verify all --model Qwen/Qwen3-0.6B --work-dir runs/qwen3-0.6b_full/work
```

Main options: `--model`, `--format plain|labeled` (labeled keeps the `[label]` tags in context, a
control), `--pool last|mean`, `--n-per-label`, `--folds`, `--band 0.25 0.8`, `--layer-step 2`,
`--layer N` (force a layer), `--no-robustness`.

### On the NRP cluster

`run.sh` mirrors `../train/run.sh` and reads the namespace, registry token and `HF_TOKEN` from
`../train/.env`; nothing secret is stored here.

```bash
./run.sh image      # build + push <registry>/steering-repre:latest (same base image as ../train)
./run.sh secrets    # pull Secret steering-repre-registry, Secret steering-repre-env (HF_TOKEN)
./run.sh submit     # Job steering-repre: 1x A100, Qwen3-8B, all stages
./run.sh logs
./run.sh fetch      # results from the PVC -> runs/<STEER_RUN>/results
./run.sh clean
```

Override with `STEER_MODEL`, `STEER_RUN`, `STEER_ARGS` (extra flags), `STEER_JOB`,
`STEER_PVC`, `STEER_HF_HOME`, `STEER_GPU_KEY` / `STEER_GPU_PRODUCTS`.

- **GPU.** Forward passes only: Qwen3-8B without its LM head is ~15 GB in bf16, so any
  bf16-capable card with 23 GB+ works (A10, RTX 3090/4090, L4, A5000, RTX 5000 Ada, L40, L40S,
  through the generic `nvidia.com/gpu` key). A trace whose full set of hidden states does not fit
  is redone with forward hooks that keep only the span positions (bit-identical results).
  A100s are often all taken; `STEER_GPU_KEY=nvidia.com/a100` with matching products selects them.
- **Storage.** The model is downloaded from the Hub into node-local scratch, next to the feature
  memmaps; only the results go to the PVC (`PVC_NAME` of `../train/.env`), under
  `/data/steering_repre/<STEER_RUN>/`. Loading the PVC's cached copy from a node far from UCSD was
  far slower than a fresh download. The PVC is ReadWriteOnce, so a training Job that uses it
  cannot run at the same time.

## Outputs (`<out-dir>/`)

| file | content |
|---|---|
| `report.md` | summary, tables and figures |
| `span_verdicts.csv` | one row per span: decision, reason, suggested label, `z_own_dim` / `z_own_pca` (calibrated cosine with the annotated label's direction), `z_alt_dim`, `outranked_dim`, layers-suspicious count, text |
| `examples_suspicious.md` | the strongest suspicious spans per label, with the previous and next span |
| `label_summary.csv` | per label: counts and % consistent / uncertain / suspicious |
| `pairs_suspicious.csv`, `pairs_uncertain.csv` | annotated label × preferred label |
| `uncertain_reasons.csv`, `decisions_by_layer.csv` | support/reject pattern per label; verdict shares per layer |
| `layer_scores.csv`, `class_cos_*.csv` | the layer curve; the 7×7 similarity matrix at the chosen layer |
| `direction_cos_*.csv`, `directions.npz` | direction geometry; the directions, thresholds and scales per fold |
| `summary.json` | everything above in numbers, plus held-out metrics |

`python -m steer_verify.compare <run A results> <run B results> --out <csv>` compares two runs
(e.g. two models) span by span and writes the spans both flag.

## Results

Two full runs over all 4,935 traces / 190,126 spans, CoT without labels, last-token pooling:
Qwen3-0.6B locally (layer 7 of 28 selected) and Qwen3-8B on NRP (layer 11 of 36). Reports:
`runs/qwen3-0.6b_full/results/report.md`, `runs/qwen3-8b_plain_last/results/report.md`.

| | Qwen3-0.6B | Qwen3-8B |
|---|---|---|
| DiffInMeans 7-way accuracy, held-out (chance 14.3%) | 62.4% | 66.8% |
| consistent / uncertain / suspicious | 69.2 / 15.4 / 15.5% | 70.8 / 12.8 / 16.3% |

Qwen3-8B, per label:

| label | consistent | uncertain | suspicious | AUC dim | AUC pca | main suggestion when suspicious |
|---|---|---|---|---|---|---|
| concluding | 95.3% | 1.6% | 3.2% | 0.985 | 0.985 | logical_deduction |
| recalling_knowledge | 87.9% | 3.9% | 8.2% | 0.965 | 0.940 | reflecting |
| reflecting | 87.6% | 2.5% | 10.0% | 0.947 | 0.938 | correcting_itself, verifying |
| verifying | 60.9% | 11.1% | 28.0% | 0.805 | 0.713 | logical_deduction, reflecting |
| restating_problem | 60.3% | 25.7% | 14.0% | 0.952 | 0.814 | correcting_itself, logical_deduction |
| logical_deduction | 59.0% | 23.1% | 17.9% | 0.838 | 0.593 | reflecting, restating_problem |
| correcting_itself | 44.7% | 48.0% | 7.3% | 0.906 | 0.536 | (PCA direction uninformative) |

**The two models agree.** The calibrated score against the annotated label correlates at 0.96
across models, and 73% of Qwen3-8B's suspicious spans are suspicious under Qwen3-0.6B too (15%
if the runs were independent). `python -m steer_verify.compare` writes the 16,371 spans that both
models flag, with the same suggested label, at a majority of their layers, to
`runs/cross_model_suspicious.csv`: the review shortlist.

**Where the boundaries are soft** (shortlist counts):

- `verifying` → `reflecting` (4,423): announcements of a check that never happens inside the
  span: "Let me check.", "Wait, let me check.", "Alternatively, maybe I can think about the
  exterior angles."
- `logical_deduction` → `reflecting` / `restating_problem` (2,308 / 1,451): plans and set-up
  rather than inference: "Let me try the inclusion-exclusion approach for the lower bound.",
  "Let me start with the daily rate.". Prompt v9 dropped `planning_next_step`, and these
  sentences seem to have landed in `logical_deduction`.
- `verifying` → `restating_problem` / `logical_deduction` (1,102 / 731): "Let me check the
  problem statement again. The problem says: ...", or plain computation inside a check.
- `reflecting` → `verifying` (544): spans that actually test something: "Wait, that seems like
  the first inequality when b=2 is 4 ≤ 4c ⇒ c ≥1, which is always true."

**Span length is entangled with the labels.** Short `logical_deduction` spans (≤10 tokens) are
68% suspicious, long `reflecting` spans (>80 tokens) 38%. Part of this is real (short
"deductions" are often plans; long "reflections" often contain checks), part is the
representation tracking form as well as function. A length-matched comparison or `--pool mean`
would separate the two.

## Caveats

- A flag says the representation disagrees with the annotation, not that the annotation is
  wrong. Read `suspicious` as "review first", `uncertain` as "the label boundary is soft here".
- The last-token state also encodes what the model expects next (here: a new paragraph), and
  short spans give it little content to work with.
- Directions are fit on the annotations being checked; with mostly-correct labels the class means
  are dominated by correct spans, but a systematic labelling habit would be learned, not flagged.
- PCA is weaker than DiffInMeans here, as in the steering literature: with six labels pooled as
  negatives, the largest variance is often between the negatives, not against the positive
  label (with Qwen3-0.6B all seven PCA directions end up near one axis). Where a label's PCA direction is
  uninformative (one-vs-rest AUC near 0.5, see the report), its spans fall into `uncertain`
  whenever DiffInMeans supports them: read those with the AUC column in mind. Requiring both
  methods to reject keeps `suspicious` conservative.
- The `labeled` format barely changes the results with Qwen3-0.6B: a base model's state at the
  end of a span does not strongly encode a `[label]` tag at the span's start.
