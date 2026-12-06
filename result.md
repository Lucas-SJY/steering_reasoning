# Results: verifying the `corrected_sft_v9` span labels

**Bottom line.** About 70% of spans are *consistent* with their label, 13–15% are *uncertain*
and 16% are *suspicious*. The flags concentrate in `verifying` and `logical_deduction`, while
`concluding`, `reflecting` and `recalling_knowledge` look clean. Two models of very different
size flag largely the same spans, so the flags come from the data, not from one model.

## Setup

- **Data.** All 4,935 traces and 190,126 spans. Each CoT is fed to the model without its
  labels, and each span is represented by the hidden state of its last token.
- **Models.**
  - Qwen3-0.6B, run locally. Layer 7 of 28 was selected.
  - Qwen3-8B, run on NRP. Layer 11 of 36 was selected.
- **Layer choice.** The selected layer maximises mean(intra-class cosine) − mean(inter-class
  cosine).
- **Directions.** For each label there is a DiffInMeans direction and a PCA direction. Both are
  fit on one half of the traces and score the other half (2-fold cross-fitting).
- **Decision rule.** A span is scored against the direction of its annotated label:

  | DiffInMeans | PCA | decision |
  |---|---|---|
  | supports | supports | consistent |
  | supports | rejects | uncertain |
  | rejects | supports | uncertain |
  | rejects | rejects | suspicious |

## Overall

| | Qwen3-0.6B | Qwen3-8B |
|---|---|---|
| DiffInMeans 7-way accuracy, held-out (chance 14.3%) | 62.4% | 66.8% |
| consistent / uncertain / suspicious | 69.2 / 15.4 / 15.5% | 70.8 / 12.8 / 16.3% |

On Qwen3-8B the suspicious rate stays between 15.8% and 16.8% at every candidate layer (9–27).

## Per label (Qwen3-8B)

| label | n | consistent | uncertain | suspicious | AUC DiffInMeans / PCA | most common suggested label |
|---|---|---|---|---|---|---|
| concluding | 24,782 | 95.3% | 1.6% | 3.2% | 0.985 / 0.985 | logical_deduction |
| recalling_knowledge | 14,198 | 87.9% | 3.9% | 8.2% | 0.965 / 0.940 | reflecting |
| reflecting | 30,250 | 87.6% | 2.5% | 10.0% | 0.947 / 0.938 | correcting_itself |
| verifying | 53,720 | 60.9% | 11.1% | **28.0%** | 0.805 / 0.713 | logical_deduction, reflecting |
| restating_problem | 15,466 | 60.3% | 25.7% | 14.0% | 0.952 / 0.814 | correcting_itself |
| logical_deduction | 48,393 | 59.0% | 23.1% | **17.9%** | 0.838 / 0.593 | reflecting |
| correcting_itself | 3,317 | 44.7% | 48.0% | 7.3% | 0.906 / 0.536 | (see note) |

- The suggested label is the label whose DiffInMeans direction scores the span highest, other
  than the annotated one.
- `correcting_itself` has 48% uncertain mostly because its PCA direction is near chance
  (AUC 0.54). That reflects a weak direction, not necessarily bad labels.

## Cross-model agreement

- The score against the annotated label correlates at **0.96** between the two models.
- **73%** of Qwen3-8B's suspicious spans are also suspicious under Qwen3-0.6B. If the two runs
  were independent, the overlap would be 15%.
- **16,371 spans** meet all of the following. They are the review shortlist in
  `runs/cross_model_suspicious.csv`, sorted by strength.
  - Both models call them suspicious.
  - Both models suggest the same label.
  - Both models flag them at at least half of their candidate layers.

## Where the label boundaries are soft

Counts are from the shortlist.

| annotated → suggested | spans | what these spans look like |
|---|---|---|
| verifying → reflecting | 4,423 | Announces a check but never performs it, e.g. "Let me check.", "Wait, let me check." |
| logical_deduction → reflecting / restating_problem | 2,308 / 1,451 | Plans or set-up rather than inference, e.g. "Let me try the inclusion-exclusion approach…" |
| verifying → restating_problem / logical_deduction | 1,102 / 731 | Re-reads the problem statement, or does plain computation inside a check |
| reflecting → verifying | 544 | Actually tests a claim, e.g. "…when b=2 is 4 ≤ 4c ⇒ c ≥ 1, which is always true." |

The `logical_deduction` cases may be a side effect of prompt v9 dropping `planning_next_step`:
planning sentences appear to have been absorbed into `logical_deduction`.

## Caveats

- A flag means the representation disagrees with the annotation. It does not prove the
  annotation is wrong. Read *suspicious* as "review first" and *uncertain* as "the boundary is
  soft here".
- Span length is entangled with the labels:
  - Short `logical_deduction` spans (≤10 tokens) are 68% suspicious.
  - Long `reflecting` spans (>80 tokens) are 38% suspicious.

  Part of this is genuine (short "deductions" are often plans, and long "reflections" often
  contain checks). Part of it is the representation tracking form as well as function. A
  length-matched comparison, or `--pool mean`, would separate the two.

## Files

- Full reports with figures:
  - `runs/qwen3-8b_plain_last/results/report.md`
  - `runs/qwen3-0.6b_full/results/report.md`
- Most suspicious examples per label: `runs/qwen3-8b_plain_last/results/examples_suspicious.md`
- Per-span verdicts: `runs/*/results/span_verdicts.csv`
- Review shortlist: `runs/cross_model_suspicious.csv`
- Method and usage: `README.md`
