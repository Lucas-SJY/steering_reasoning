"""Verify reasoning-span annotations with steering directions (DiffInMeans + PCA).

Stages, each a subcommand of ``python -m steer_verify``:
  prepare  -> traces with and without label tags, two folds, N spans per label per fold
  extract  -> one forward pass per trace, hidden state at the last token of every span
  analyze  -> layer selection, directions, cross-fitted verdicts, report
"""

LABELS = [
    "restating_problem",
    "recalling_knowledge",
    "logical_deduction",
    "reflecting",
    "verifying",
    "correcting_itself",
    "concluding",
]
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}

DECISIONS = ["consistent", "uncertain", "suspicious"]
