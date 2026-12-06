---
license: apache-2.0
task_categories:
  - text-generation
language:
  - en
tags:
  - chain-of-thought
  - reasoning
  - sft
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.jsonl
      - split: validation
        path: validation.jsonl
---
# prompt-v9 labelled reasoning SFT set

The reasoning traces of revision `v2` of this repository, re-annotated with labelling prompt v9,
in the same format, split and row order as `v2`. Only the span labels differ. Built from
DeepSeek-R1 traces derived from
[bespokelabs/Bespoke-Stratos-17k](https://huggingface.co/datasets/bespokelabs/Bespoke-Stratos-17k)
(Apache-2.0); the span labels and the chat formatting are this project's additions.

## Versions

| revision | annotation | train / validation | load with |
|---|---|---|---|
| `main` | bespoke-v2, the original annotation | 5,042 / 102 | `load_dataset("Lucas-SJY/bespoke_for_sft")` |
| `v2` | bespoke-v4, a corrected finer-grained re-annotation, over-long examples removed | 4,841 / 101 | `load_dataset("Lucas-SJY/bespoke_for_sft", revision="v2")` |
| `corrected_sft_v9` (this card) | prompt v9, seven labels | 4,833 / 101 | `load_dataset("Lucas-SJY/bespoke_for_sft", revision="corrected_sft_v9")` |

Every example here is also in `v2`, under the same split and in the same relative order.

## Annotation

Each trace was segmented into numbered sentences and labelled by an agent (opencode driving
Qwen3.8-27B-FP8) following prompt v9. The agent groups consecutive sentences into spans and gives
each span one of seven labels: `restating_problem`, `recalling_knowledge`, `logical_deduction`,
`reflecting`, `verifying`, `correcting_itself`, `concluding`. Prompt v9 has no
`planning_next_step`, so that label does not occur in this revision.

Every label file was checked before use: its id and source model match the trace, every label is
one of the seven, and the spans tile the sentence indices exactly, in order, with no gaps or
overlaps.

## What changed from v2

Only the annotation. The questions, the trace text, the reference answers and the reference
solutions are identical to `v2`: every row was checked against its counterpart there (the user
turn, `answer`, the text after `</think>`, and the reasoning text with the `[label] ` tags and
whitespace removed). Spans per trace: 44.3 in `v2`, 38.5 here.

| label | prompt v9 | v2 (bespoke-v4) | change |
|---|---|---|---|
| `verifying` | 53,623 | 32,073 | +21,550 |
| `logical_deduction` | 48,247 | 53,188 | -4,941 |
| `reflecting` | 30,213 | 48,146 | -17,933 |
| `concluding` | 24,774 | 14,166 | +10,608 |
| `restating_problem` | 15,444 | 17,176 | -1,732 |
| `recalling_knowledge` | 14,193 | 14,165 | +28 |
| `correcting_itself` | 3,315 | 4,064 | -749 |
| `planning_next_step` | 0 | 35,460 | -35,460 |

Both columns count the same examples: the ones in this revision.

`answer` and `solution` are not part of the annotation; they are joined in from bespoke-v2 by
sample id, as in `v2`.

## Examples left out

7 training examples of `v2` have no prompt-v9 labels and are left out:

`sample_000022`, `sample_000868`, `sample_001547`, `sample_001964`, `sample_002600`, `sample_003344`, `sample_005583`. No labelling attempt on them finished: each was cut off by a limit of about 20 minutes per request that we observed on the serving endpoint, or stopped at the output-token limit first.

Validation is complete (101 of 101).

## Length filter

As in `v2`, examples longer than **12,288 tokens** are removed: `sample_002568` (12,364 tokens). Length is
counted with the `Qwen/Qwen3-8B` tokenizer over the whole sequence a trainer sees -- the user
turn rendered through the chat template with a generation prompt, then the assistant target, then
the closing eos. The longest example kept has 12,071 tokens in train and
9,389 in validation.

## Split

`v2` minus the examples above: 4,833 training and 101 validation ids, in `v2`'s
split and row order.

## Format

Chat-style records ready for `apply_chat_template`:

| field | meaning |
|---|---|
| `id` | source sample id |
| `answer` | reference final answer, the `\boxed{}` content |
| `messages` | one user turn and one assistant turn |

Label format `bracket` (each span is written as `[label] text`, spans separated by a blank line),
think format `think`. The user turn is the bare question, which already carries its own
`\boxed{}` instruction.

## Assistant turn

The assistant content embeds the reasoning inside `<think>` tags, which is what the Qwen3 chat
template expects of a thinking turn: it splits the tags back out and re-renders them as
`<think>\n{reasoning}\n</think>\n\n{answer}`. The text after `</think>` is the reference
solution, so the model learns to close the thought and then state a clean `\boxed{}` result.

Because the assistant turn already carries its own `<think>` block, render prompts with the
template default (`enable_thinking=True`). Passing `enable_thinking=False` prepends a second,
empty think block and corrupts the sequence.
