# Verifying reasoning-span labels with steering directions

This demo checks the span labels in `dataset/corrected_sft_v9/` against the model's own hidden
states. If a label marks a real kind of reasoning step, spans that share it should point the same
way in the residual stream. A span that its own label's direction rejects is flagged for review.

The directions follow **SteeringSafety** (DiffInMeans and PCA, App. A.1.1). Results are
summarised in [result.md](result.md).

## Quick start

```bash
pip install torch -r requirements.txt          # inside the conda env steering_repre

# local (CPU or Apple MPS): Qwen3-0.6B, all stages
python -m steer_verify all --model Qwen/Qwen3-0.6B --work-dir runs/qwen3-0.6b_full/work

# NRP cluster: Qwen3-8B on one 24 GB GPU; namespace and tokens are read from ../train/.env
./run.sh image && ./run.sh secrets && ./run.sh submit
./run.sh logs                                  # follow the job
./run.sh fetch                                 # results -> runs/<STEER_RUN>/results

# compare two runs span by span
python -m steer_verify.compare runs/qwen3-0.6b_full/results runs/qwen3-8b_plain_last/results
```

You can run the stages one at a time (`prepare`, `extract`, `analyze`). Useful flags:
- `--pool mean`: average the span's tokens instead of taking the last one;
- `--format labeled`: keep the `[label]` tags in the input, as a control;
- `--layer N`: force a layer instead of selecting one;
- `--n-per-label`: size of the fit sample per label and fold.

Cluster settings (`STEER_MODEL`, `STEER_RUN`, `STEER_ARGS`, GPU type) are environment variables
read by `run.sh`.

## Algorithm

![Pipeline overview](docs/overview.svg)

**The idea.**
1. Feed each reasoning trace to the model *without* its labels, and represent every span by the
   hidden state at its last token.
2. For each label, build a direction from spans that carry it.
3. Ask whether a span lies on its own label's side of that direction.
   - Two different direction methods are used.
   - The directions are built on one half of the data and judge the other half.
4. A label is called into question only when both methods reject it.

The steps below give every formula, what each symbol means, and why the step is there. Example
numbers come from the Qwen3-8B run. Diagrams are drawn by `docs/make_diagrams.py`.

### Notation

| symbol | meaning |
|---|---|
| $K = 7$ | Number of labels. $c$ and $c'$ index labels. |
| $i, j$ | Index spans. $y_i$ is the annotated label of span $i$. |
| $L$ | Number of transformer blocks: 28 in Qwen3-0.6B, 36 in Qwen3-8B. $l \in \{0, \dots, L\}$ indexes hidden states. |
| $D$ | Hidden size: 1,024 in Qwen3-0.6B, 4,096 in Qwen3-8B. |
| $h_l(t) \in \mathbb{R}^D$ | Hidden state at layer $l$, token position $t$. |
| $a_i, b_i$ | Position of the first and the last token of span $i$. |
| $x_i \in \mathbb{R}^D$ | Vector of span $i$ at the layer under study, written $x^{(l)}_i$ when the layer matters. |
| $F_0, F_1$ | The two folds: two disjoint sets of traces. |
| $S^{(k)}$ | Fit sample drawn from fold $k$: 1,000 spans per label. |
| $n_c$ | Number of label-$c$ spans in the sample at hand. |
| $m_c$ | Mean vector of label $c$. |
| $\mu$ | Balanced mean: the average of the label means. |
| $u_i$ | Span vector after centering on $\mu$ and scaling to unit length. |
| $d^{\mathrm{dim}}_c, d^{\mathrm{pca}}_c$ | Unit direction of label $c$ from DiffInMeans and from PCA. $m$ stands for either method. |
| $\cos^m_{i,c}$ | Cosine between span $i$ and direction $d^m_c$. |
| $t^m_c, s^m_c$ | Threshold and scale of direction $d^m_c$. |
| $z^m_{i,c}$ | Calibrated score of span $i$ against label $c$ under method $m$. |
| $\zeta^m_i$ | $z^m_{i,y_i}$: the score of span $i$ against its own annotated label. |
| $\mathcal{L}$, $l^{\ast}$ | The set of candidate layers, and the selected layer. |

### Step 1. Prepare: folds and fit sample

1. Load the 4,935 traces (190,126 spans). Rebuild each chain of thought the way
   `../train/src/prepare_data.py` builds the SFT target:
   - spans joined by blank lines after `<think>\n`;
   - one copy without the `[label]` tags and one with them;
   - the character range of every span recorded.
2. Shuffle the traces and deal them alternately into $F_0$ (2,468 traces, 94,666 spans) and
   $F_1$ (2,467 traces, 95,460 spans). Every span inherits the fold of its trace.
3. In each fold $k$, draw 1,000 spans of each label without replacement. This gives the fit
   sample $S^{(k)}$: 7,000 spans per fold and 14,000 in total.

*Why.*
- **Balanced sample.** The labels are very unbalanced: 53,720 `verifying` against 3,317
  `correcting_itself`. Taking the same number per label keeps frequent labels from dominating any
  mean or direction.
- **Split by trace.** Spans of one trace share topic, notation and wording. Splitting by trace
  rather than by span keeps them on one side, so step 7 is a real held-out test.

### Step 2. Extract span vectors

1. **Input text.** The model reads one string per trace:
   - the question as a user turn, through the chat template;
   - `<think>\n`;
   - the spans, separated by blank lines, **without** `[label]` tags.

   Text after the last span is cut off: the model is causal, so it cannot affect earlier
   positions.
2. **Hidden states.** One forward pass with `output_hidden_states=True` returns $L+1$ tensors.
   Blocks are counted from 0.
   - For $0 \le l < L$, $h_l$ is the residual stream entering block $l$, so $h_0$ is the token
     embeddings. This is where SteeringSafety reads activations.
   - $h_L$ is the output of the last block after the final norm.
3. **Token range.** The tokenizer's character offsets locate each span:
   - $b_i$ is the last token that starts before the span's last character ends;
   - $a_i$ is the first token that ends after its first character.
4. **Span vector.** The default, last-token pooling:

   $$x^{(l)}_i = h_l(b_i)$$

   With `--pool mean`, the average over the span's tokens instead:

   $$x^{(l)}_i = \frac{1}{b_i - a_i + 1}\sum_{t=a_i}^{b_i} h_l(t)$$

5. **Candidate layers.** $\mathcal{L}$ is every second layer from $\lceil 0.25L \rceil$ to
   $\lfloor 0.8L \rfloor$:
   - Qwen3-8B: $\{9, 11, \dots, 27\}$, 10 layers;
   - Qwen3-0.6B: $\{7, 9, \dots, 21\}$, 8 layers.

   The 14,000 sample spans are stored at all $L+1$ layers, all 190,126 spans only at the
   candidate layers.

*Why.*
- **Last token.** Position $b_i$ is the first position that has read the whole span. It is where
  the model has summed the span up before the next one starts. Here $b_i$ is usually the merged
  `.\n\n` token.
- **No labels in the input.** With the tags present, the vectors would partly encode the very
  annotation being checked.
- **Candidate layers.** This is the grid SteeringSafety searches for steering directions. The
  first layers mostly encode surface tokens, and the last ones the next-token prediction.

### Step 3. Center

For a labelled set of span vectors:

$$m_c = \frac{1}{n_c}\sum_{i:\,y_i=c} x_i, \qquad \mu = \frac{1}{K}\sum_{c=1}^{K} m_c, \qquad u_i = \frac{x_i - \mu}{\lVert x_i - \mu \rVert}$$

- $m_c$ is the average vector of label $c$.
- $\mu$ is the average of the seven label means, so every label counts once however many spans
  it has.
- $u_i$ is span $i$ relative to $\mu$, at unit length, so that $u_i^\top u_j$ is a cosine.

*Why.* Residual-stream vectors share a large common component, so the raw cosine between any
two spans is high. At layer 11 of Qwen3-8B:

| | within a label | between labels |
|---|---|---|
| raw mean cosine | 0.870 | 0.843 |
| after centering | 0.159 | −0.025 |

The common component hides exactly the between-label gap the method looks for. Every cosine
below is taken after centering.

### Step 4. Choose the layer

At every layer $l$, on all 14,000 sample spans, with $\mu$ computed on them:

1. Mean cosine between labels $c \ne c'$, and within label $c$ with self-pairs excluded:

   $$M_{cc'} = \frac{1}{n_c n_{c'}}\sum_{i:\,y_i=c}\ \sum_{j:\,y_j=c'} u_i^\top u_j, \qquad \mathrm{intra}_c = \frac{1}{n_c(n_c-1)}\sum_{\substack{i \ne j \\ y_i = y_j = c}} u_i^\top u_j$$

2. Mean cosine between label $c$ and every span of another label, and the label's score:

   $$\mathrm{inter}_c = \frac{\sum_{c' \ne c} n_{c'} M_{cc'}}{\sum_{c' \ne c} n_{c'}}, \qquad \mathrm{score}_c = \mathrm{intra}_c - \mathrm{inter}_c$$

3. The layer's score, and the layer used (unless `--layer` overrides it):

   $$\mathrm{Score}(l) = \frac{1}{K}\sum_{c=1}^{K} \mathrm{score}_c, \qquad l^{\ast} = \arg\max_{l \in \mathcal{L}} \mathrm{Score}(l)$$

The 14,000 × 14,000 cosine matrix is never built. With the per-label sums
$U_c = \sum_{i:\,y_i=c} u_i$:

$$M_{cc'} = \frac{U_c^\top U_{c'}}{n_c n_{c'}}, \qquad \mathrm{intra}_c = \frac{\lVert U_c \rVert^2 - n_c}{n_c(n_c-1)}$$

This holds because $\lVert U_c \rVert^2$ is the sum of all $n_c^2$ pairwise cosines within $c$,
and that sum includes the $n_c$ self-pairs, each equal to 1.

*Why.* $\mathrm{score}_c > 0$ means spans of label $c$ are closer to each other than to spans of
other labels. The larger it is, the more the representation groups spans by label, so the best
layer is where directions are built. For Qwen3-8B the score is:
- 0.019 at the embeddings (layer 0);
- 0.185 at its peak, layer 11, which is selected;
- 0.105 at the last layer.

Selecting one layer out of ten uses both folds, but no direction is fit at this point.

### Step 5. Build the directions: DiffInMeans and PCA

The directions that judge fold $k$ are fit on the other fold's sample, $S^{(1-k)}$ (step 7). In
this step, $m_c$ and $\mu$ are computed on that sample. Each label gets one direction per method,
contrasting the label with the rest.

**DiffInMeans.**

$$\delta_c = m_c - \frac{1}{K-1}\sum_{c' \ne c} m_{c'}, \qquad d^{\mathrm{dim}}_c = \frac{\delta_c}{\lVert \delta_c \rVert}$$

$\delta_c$ points from the average of the other labels' means to label $c$'s mean.

**PCA.**

1. $P_c$, the positives: the 1,000 sample spans of label $c$.
2. $N_c$, the negatives: $\lceil 1000/6 \rceil = 167$ random sample spans from each of the six
   other labels, 1,002 in total. Equal counts per label keep any one label from setting the
   direction.
3. Stack $P_c$ and $N_c$ into a 2,002 × $D$ matrix and subtract its column mean. $v_c$ is its
   first right singular vector, i.e. the first principal component: the direction of largest
   variance.
4. A principal component has no inherent sign. With $\bar{x}_{P}$ and $\bar{x}_{N}$ the mean
   vectors of the positives and the negatives:
   - if $(\bar{x}_{P} - \bar{x}_{N})^\top v_c \ge 0$, then $d^{\mathrm{pca}}_c = v_c$;
   - otherwise $d^{\mathrm{pca}}_c = -v_c$.

   Either way, the positives project higher.
5. $\lambda_1 / \sum_k \lambda_k$ is reported as `pc1_explained_variance`, where $\lambda_k$ are
   the squared singular values. It is the share of variance along $v_c$.

*Why two methods.* They are the two direction-finding methods of SteeringSafety, and they answer
different questions:
- **DiffInMeans** uses only the label means: it is the axis along which label $c$ differs from
  the rest on average.
- **PCA** asks which single axis explains most of the variation once label-$c$ spans and other
  spans are mixed half and half. If the label is the main thing that varies, that axis lines up
  with $\delta_c$. If something else varies more, such as span length or topic, PC1 follows that
  instead.

When two different constructions agree that a span is on the wrong side, the flag is harder to
dismiss. When they disagree, the label boundary is soft there (step 8). The cosine
$d^{\mathrm{dim}\top}_c d^{\mathrm{pca}}_c$ shows how far they agree per label (`dim_vs_pca_cos`
in `summary.json`), for example 0.98 for `reflecting` and 0.19 for `correcting_itself`.

### Step 6. Calibrate the cosine

![Calibration](docs/calibration.svg)

The cosine between span $i$ and the direction of label $c$ is

$$\cos^m_{i,c} = u_i^\top d^m_c$$

Here $u_i$ is centered on the fit sample's $\mu$, and both vectors have unit length.

Each direction is then calibrated on its own fit sample:

$$p^m_c = \frac{1}{n_c}\sum_{i:\,y_i=c} \cos^m_{i,c}, \qquad q^m_c = \frac{1}{K-1}\sum_{c' \ne c} \frac{1}{n_{c'}}\sum_{i:\,y_i=c'} \cos^m_{i,c}$$

$$t^m_c = \frac{p^m_c + q^m_c}{2}, \qquad s^m_c = \mathrm{std}_{\,i \in \text{fit sample}}\ \cos^m_{i,c}, \qquad z^m_{i,c} = \frac{\cos^m_{i,c} - t^m_c}{s^m_c}$$

| symbol | meaning |
|---|---|
| $p^m_c$ | Average cosine of label-$c$ spans with $c$'s direction: a typical positive. |
| $q^m_c$ | Average cosine with $c$'s direction for each other label, then averaged over those labels with equal weight: a typical negative. |
| $t^m_c$ | The boundary, halfway between the two. |
| $s^m_c$ | Standard deviation of this direction's cosine over all 7,000 fit spans. |
| $z^m_{i,c}$ | Distance of span $i$ from $c$'s boundary, in units of $s^m_c$. Positive means on label $c$'s side. |

*Why.* A cosine of 0 is not the boundary, and the seven directions are not on one scale. In the
Qwen3-8B run, the DiffInMeans thresholds $t^{\mathrm{dim}}_c$ range from 0.110
(`logical_deduction`) to 0.250 (`concluding`). A cosine of 0.15 is therefore above the line for
one label and below it for the other. $t$ puts each boundary where its own label and the others
actually separate. Dividing by $s$ makes scores of different labels comparable, which the
suggested label in step 8 relies on.

### Step 7. Cross-fit

![Cross-fitting](docs/crossfit.svg)

Steps 3, 5 and 6 run twice:
- fit on $S^{(1)}$, then score every span of $F_0$;
- fit on $S^{(0)}$, then score every span of $F_1$.

Every one of the 190,126 spans thus gets $\cos^m_{i,c}$ and $z^m_{i,c}$ for all seven labels and
both methods. Each score comes from directions fit on traces the span does not belong to.

*Why.* A span used to build a direction has pulled that direction toward itself, because it is
part of $m_c$ and of $P_c$, so it would look more consistent than it is. Cross-fitting removes
this bias, and it makes every diagnostic in step 10 held-out.

### Step 8. Decide

![Decision for one span](docs/decision.svg)

Span $i$ is scored against its own annotated label:

$$\zeta^{\mathrm{dim}}_i = z^{\mathrm{dim}}_{i,y_i}, \qquad \zeta^{\mathrm{pca}}_i = z^{\mathrm{pca}}_{i,y_i}$$

A method *supports* the annotation if its $\zeta_i \ge 0$, and *rejects* it otherwise.

| $\zeta^{\mathrm{dim}}_i$ | $\zeta^{\mathrm{pca}}_i$ | `decision` | `reason` |
|---|---|---|---|
| ≥ 0 | ≥ 0 | consistent | `both_support` |
| ≥ 0 | < 0 | uncertain | `dim_only` |
| < 0 | ≥ 0 | uncertain | `pca_only` |
| < 0 | < 0 | suspicious | `both_reject` |

Further columns of `span_verdicts.csv`:

- **`suggested_label`**, filled for spans that are not consistent:

  $$\hat{c}_i = \arg\max_{c \ne y_i} z^{\mathrm{dim}}_{i,c}$$

  This is the other label whose DiffInMeans direction scores the span highest. `z_alt_dim` holds
  its score.
- **`outranked_dim`**: whether $z^{\mathrm{dim}}_{i,\hat{c}_i} > \zeta^{\mathrm{dim}}_i$, i.e.
  another label scores higher than the annotated one. It can be true for consistent spans too.
- **`strength`** $= -(\zeta^{\mathrm{dim}}_i + \zeta^{\mathrm{pca}}_i)/2$: how far below both
  boundaries the span lies. Suspicious examples and the review shortlist are sorted by it.

*Why.*
- **One-vs-rest against the annotated label.** The question is whether the representation
  supports *this* annotation. That is the "cosine with the candidate behavior" of the plan, the
  candidate behavior being the label the span was given.
- **Overlapping labels are not rejections.** A span can be supported by its own label and still
  score higher on another. `outranked_dim` records this, but it does not count as a rejection.
- **Both methods are required.** See step 5.
- **The suggestion comes from DiffInMeans only.** Choosing among labels needs scores that are
  comparable across labels. DiffInMeans' 7-way pick is much more accurate than PCA's: 66.8% vs
  42.3% held-out on Qwen3-8B (step 10).

### Step 9. Check robustness across layers

Steps 5 to 8, with their centering, are repeated at every candidate layer $l \in \mathcal{L}$:

| column | meaning |
|---|---|
| `n_layers_suspicious` ($n^{\mathrm{susp}}_i$) | Number of candidate layers at which span $i$ is suspicious. |
| `n_layers_consistent` | Number of candidate layers at which span $i$ is consistent. |
| `n_layers` | $\lvert \mathcal{L} \rvert$, the number of candidate layers. |

A suspicious span is *stable* when
$n^{\mathrm{susp}}_i \ge \lceil \lvert \mathcal{L} \rvert / 2 \rceil$, i.e. at least half of the
candidate layers.

*Why.* $l^{\ast}$ is chosen from an average over all spans, so a single span's verdict may still
depend on the layer. A flag that holds at most layers is not an artefact of the layer choice. On
Qwen3-8B the suspicious share stays between 15.8% and 16.8% at every candidate layer.

### Step 10. Held-out diagnostics

These use the cross-fitted scores of all spans at $l^{\ast}$, and they are stored in
`summary.json` and the report figures.

- **One-vs-rest AUC of direction $c$.** The probability that a random span labelled $c$ has a
  higher $\cos^m_{i,c}$ than a random span with another label. 0.5 means the direction carries no
  information about the label; 1 means perfect separation.

  *Why:* it shows how far each label's flags can be trusted. For `correcting_itself`, PCA has an
  AUC of 0.54, so its PCA vote is close to noise and most of its spans end up uncertain.
- **7-way prediction**, $\hat{y}^m_i = \arg\max_c z^m_{i,c}$:
  - accuracy is the share of spans with $\hat{y}^m_i = y_i$;
  - $\mathrm{recall}_c$ is the share of label-$c$ spans predicted as $c$;
  - balanced accuracy is the mean of $\mathrm{recall}_c$ over labels, so `verifying` does not
    dominate it;
  - the confusion matrix entry $C_{cc'}$ counts the spans labelled $c$ and predicted $c'$.

  *Why:* it tests whether the calibrated scores can rank labels, which is why `suggested_label`
  uses DiffInMeans only. The confusion matrix shows which labels the representation mixes up.
- **Direction geometry.**
  - $d^{m\top}_c d^m_{c'}$ between labels, in `direction_cos_{dim,pca}.csv`;
  - $d^{\mathrm{dim}\top}_c d^{\mathrm{pca}}_c$ per label.

  *Why:* if a method's seven directions were nearly parallel, the method could not tell labels
  apart, and its argmax would be meaningless.

### Step 11. Compare two models

Two runs, A and B, over the same spans (for example Qwen3-0.6B and Qwen3-8B) are compared on:

- the crosstab of their decisions;
- the overlap: the share of B's suspicious spans that A also calls suspicious, set against the
  share expected if the runs were independent (A's overall suspicious rate);
- the Pearson correlation of $\zeta^{\mathrm{dim}}_i$ between the runs.

The **review shortlist** holds the spans that meet all of the following:
- suspicious in both runs;
- the same $\hat{c}_i$ in both runs;
- stable in both runs (step 9).

*Why.* Two models of different size, each with its own selected layer and its own directions,
have no reason to share artefacts. A span that both flag, with the same alternative label, is the
most likely to be a real annotation problem.

### Worked example

Span 34 of `sample_000073`:
- annotated `verifying`;
- text "Let me check.", 4 tokens, last token `.\n\n`;
- in fold $F_0$, so judged by the directions fit on $S^{(1)}$, at layer 11 of Qwen3-8B.

Against its own label, `verifying`:

| | DiffInMeans | PCA |
|---|---|---|
| $\cos_{i,c}$, cosine with the `verifying` direction | 0.072 | −0.029 |
| $t_c$, threshold | 0.134 | 0.110 |
| $s_c$, scale | 0.254 | 0.320 |
| $\zeta_i = (\cos_{i,c} - t_c)/s_c$ | −0.244 | −0.434 |
| supports `verifying`? | no | no |

Both methods reject the label, so the span is **suspicious**:
- `strength` $= (0.244 + 0.434)/2 = 0.339$.
- The DiffInMeans cosine is positive yet below the threshold: the boundary is at $t_c$, not at 0.
- Among the other labels, DiffInMeans scores `reflecting` highest: $\cos = 0.508$, $t = 0.154$,
  $s = 0.260$, so $z = (0.508 - 0.154)/0.260 = 1.364$. That is well inside `reflecting`'s side,
  so `suggested_label` is `reflecting`.
- The span is suspicious at all 10 candidate layers ($n^{\mathrm{susp}}_i = 10$).

The sentence only announces a check that never happens, and the representation places it with
reflection.

## Outputs

`analyze` writes these files to `--out-dir`:

| file | content |
|---|---|
| `report.md` | Summary, tables and figures. |
| `span_verdicts.csv` | One row per span: `decision`, `reason`, `suggested_label`, $\zeta$ scores, `strength`, layer counts, text. |
| `examples_suspicious.md` | The strongest suspicious spans per label, each with the span before and after it. |
| `label_summary.csv` | Per label: counts and shares of consistent, uncertain and suspicious. |
| `summary.json` | Selected layer, held-out metrics, direction statistics. |

The other files hold the intermediate quantities: the layer curve, the 7×7 cosine matrices, the
label pairs, and the directions with their thresholds and scales.

## Results

Both runs cover all spans, with the CoT given without labels and last-token pooling.

| | Qwen3-0.6B | Qwen3-8B |
|---|---|---|
| selected layer | 7 of 28 | 11 of 36 |
| DiffInMeans 7-way accuracy, held-out (chance 14.3%) | 62.4% | 66.8% |
| consistent / uncertain / suspicious | 69.2 / 15.4 / 15.5% | 70.8 / 12.8 / 16.3% |

- **Where the flags are.** They concentrate in `verifying` (28% suspicious on Qwen3-8B) and
  `logical_deduction` (18%).
- **The two models agree.** 73% of Qwen3-8B's suspicious spans are suspicious under Qwen3-0.6B
  too, against 15% if the runs were independent. Their scores correlate at 0.96.
- **Review shortlist.** 16,371 spans, in `runs/cross_model_suspicious.csv`.

[result.md](result.md) gives the per-label numbers and the soft label boundaries, with examples.

## Caveats

- **A flag is not a verdict on the label.** It means the representation disagrees with the
  annotation. Read *suspicious* as "review first" and *uncertain* as "the boundary is soft here".
- **The directions learn from the labels being checked.** With mostly correct labels the means
  are dominated by correct spans. A systematic labelling habit, however, is learned rather than
  flagged.
- **The last-token state encodes more than function.** It also reflects span length and what
  comes next, and short spans give it little to work with. Short `logical_deduction` spans and
  long `reflecting` spans are flagged far more often than others. `--pool mean` or a
  length-matched comparison would separate the two effects.
- **Weak PCA directions push spans into *uncertain*.** Where a label's PCA direction is weak
  (AUC near 0.5, as for `correcting_itself`), its spans land in *uncertain* whenever DiffInMeans
  supports them. Requiring both methods to reject keeps *suspicious* conservative.
- **The labeled control barely changes the result.** With Qwen3-0.6B, keeping the `[label]` tags
  in the input changed little.
