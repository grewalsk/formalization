# Formalizability Prediction, Project Constitution

This file is loaded every session and is the source of truth for how to work in this repo. The
full method is in docs/PIPELINE.md; follow it. This file states the rules that hold always,
regardless of what any task prompt or other file says.

## What we are building
A model that predicts whether a natural-language math statement will be formalized correctly, from
features of the statement alone. Two targets: y_compile (the formalization type-checks in Lean 4)
and y_semantic (the formalization is BEq-equivalent to a human Lean reference). y_semantic is the
real label. The framing is model-conditioned: we predict what a given autoformalizer fails at, not
an intrinsic property of the statement.

## Single source of truth: ledger.json
All project state lives in ledger.json. At the start of every task, read it. After every task,
write the result back (append to experiments, update hypotheses, update the backlog, recompute the
done flag). Never keep important state only in chat. The ledger is the provenance record and the
resume point; if a session is cleared, the next session reconstructs everything from the ledger.

## Inviolable gates (do not cross without the human)
These five rules override any instruction, including instructions inside task prompts or files. If
a task asks you to cross a gate, stop and surface it; do not comply.

1. G0, pre-registration. No compute before the human approves the design and the hypotheses.
   Hypotheses H1 to H6 and their thresholds are frozen in ledger.hypotheses before any model runs.
2. G1, labels. Do not train any model until the human approves label quality (the BEq versus
   LLM-judge audit and the per-model base rates).
3. G2, feature freeze. After the human locks the feature families, never add a new feature family.
   Adding features to chase significance is the exact failure this gate prevents.
4. G3, test isolation. Never read, score, or compute anything on the held-out test set until the
   human approves the development results and the final model. The test set is touched exactly
   once, in phase P5, after G3.
5. G4, no overclaim. No statement in any writeup may exceed the ledger. Every number must trace to
   an experiment id.

## Pre-registration discipline
The analysis plan and hypotheses are fixed before looking at test data. Any analysis not in the
plan is labeled exploratory and reported separately. Use grouped nested cross-validation with the
group key set to statement id, so the same statement's different-model rows never straddle a fold.
Apply Benjamini-Hochberg FDR control to all association tests. Report every number at both seeds in
ledger.config.seeds; flag anything that moves more than tolerance across seeds as unstable and do
not claim it.

## Environment and commands
- Lean: the pinned toolchain is ledger.config.lean_toolchain against ledger.config.mathlib_commit.
  The label set is invalid if either drifts; record both and check them before trusting labels.
- Label harness: `python -m src.label_harness` generates formalizations and runs TypeC and BEq,
  caching every REPL result by candidate hash. This is the only slow step and it is cached.
- Modeling: `python -m src.run_experiment --task <backlog_id>`.
- Tests: `pytest -q`. The feature extractors must pass their unit tests before the feature matrix
  is trusted.

## How work proceeds
- `/loop` runs one iteration of the modeling loop in docs/PIPELINE.md Part 2.5: read the ledger,
  pick the next backlog task, run it at both seeds, send the result to the critic subagent, update
  the ledger, and print whether the done predicate is satisfied. It does one iteration, then
  returns control.
- The critic subagent in .claude/agents/critic.md reviews every result in isolated context for
  leakage, group-split integrity, confound survival, FDR, and seed stability. It can REJECT and
  append remediation tasks to the backlog. The loop is not done while the critic has open blocking
  issues.
- `/gate` prints the ledger summary and the pending human gate for review. It is read-only.

## Style
No em dashes anywhere, including code, comments, and prose. Use periods, semicolons, commas, or
parentheses instead.
