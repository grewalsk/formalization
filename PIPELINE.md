# Formalizability Prediction: Research Design + Autonomous Agent Pipeline

A complete, executable specification for a project that predicts whether a natural-language
mathematical statement will be formalized correctly, from linguistic and structural features
of the statement alone. The document has two halves: the scientific design (Part 1), and a
recursive multi-agent loop that runs the modeling to completion with a human gating only at a
handful of high-leverage checkpoints (Parts 2 and 3).

Written for an AI agent team plus one human reviewer. The human approves at five gates; agents
do everything between gates and keep iterating until a formal "done" predicate is satisfied.

---

## Part 0. Positioning and what is genuinely new

Prior work establishes the ingredients qualitatively but never builds the predictor:

- Domain-level difficulty is known. FIMO reports number theory is harder to formalize than
  algebra; FormalMATH reports provers excel in algebra but fail in calculus; IndiMathBench
  reports geometry is the hardest domain, partly because Mathlib lacks competition-level
  geometric constructs.
- Linguistic-form sensitivity is known qualitatively. Surveys note performance drops when the
  input phrasing deviates from training patterns or when definitions rely on implicit context.
- The compile-vs-semantic gap is documented (Opus 4: 77.9 percent compile, 21.5 percent
  semantically correct on IndiMathBench).

What does not exist: an operationalized, feature-based predictor of per-statement formalization
success with a feature-importance account, trained against a reliable semantic label (BEq), and
framed as model-conditioned (predicting what a given autoformalizer fails at, not an intrinsic
property). That gap is the contribution.

Nearest competitor to differentiate from: Moore and Shah (2025) and the 2026 "paraphrase-induced
failures in Lean 4 autoformalization" line. Those measure robustness under paraphrasing of the
same statement. This project measures which intrinsic features of distinct statements predict
success. Different question, different artifact. Cite both, state the distinction in the intro.

Two reframings that defuse the "this result is obvious" risk:

1. Predict two labels, not one. Compilation success (type-checks) and semantic success (BEq
   equivalence to a human reference) are weakly coupled. Treat "formalizability" as two axes and
   show the predictive features differ. This is the headline, and it is not obvious.
2. State the model-conditioned confound as the framing, not a limitation. The label depends on a
   specific autoformalizer plus judge, so the predictor characterizes a model's failure surface.
   Train per-model and pooled; quantify how much of "hard to formalize" is intrinsic versus
   model-specific (hypothesis H6).

---

## Part 1. Scientific design

### 1.1 Problem statement

For a natural-language statement s with a human-written formal reference r (in Lean 4), and an
autoformalizer M, define two binary outcomes:

- y_compile(s, M) = 1 if M(s) type-checks in Lean 4 (TypeC), else 0.
- y_semantic(s, M) = 1 if M(s) is BEq-equivalent to r, else 0. This is the real success label.

Goal: learn f_compile and f_semantic mapping features phi(s) to P(y = 1), using only properties
of s (and optionally s's domain tag), never properties of M(s). The model output is a calibrated
probability plus a feature-importance account.

The interesting region is the disagreement set D = {(s, M) : y_compile = 1, y_semantic = 0}:
statements that compile to something plausible but wrong. Hypotheses H3 and H4 live here.

### 1.2 Label generation protocol (the heaviest component, runs once, then frozen)

Per (statement s, model M):

1. Generate k formalizations M(s) at a fixed sampling config (record temperature, top_p, seed,
   prompt template hash, model version string). Default k = 8, matching TypeC@8 / BEq@8 practice.
2. Compile each candidate in the Lean 4 REPL against a pinned Mathlib commit. y_compile = 1 if
   any of the k candidates type-checks (pass@k style). Record the pinned toolchain and Mathlib
   commit hash in the ledger; the entire label set is invalid if these drift.
3. For each compiling candidate, run BEq against the human reference r:
   - Place `sorry` as the proof of r to assume it.
   - Run `exact?` to search for a proof of the candidate from r, in the Lean 4 REPL.
   - Repeat in the reverse direction (candidate assumed, search proof of r).
   - The pair is BEq-equivalent only if both directions succeed and the search genuinely uses the
     assumed statement. y_semantic = 1 if any of the k candidates is BEq-equivalent to r.
4. Optional second judge for label-noise estimation: on a random 15 percent audit subset, have a
   strong LLM judge rate semantic equivalence on a 1 to 5 scale (5 = perfect). Compute agreement
   between BEq and the binarized LLM judge (4 or 5 = equivalent). Report this as label-noise
   evidence; do not use the LLM judge as the primary label.

Notes:
- BEq is conservative (it can produce false negatives when the equivalence needs richer tactics
  than `exact?`). That is acceptable: a conservative label means the predictor is predicting
  "reliably-verifiable success," which is the honest target. Record the BEq variant used (strict
  `exact?` only, versus BEq+ with a wider tactic set) as a config flag; run a sensitivity check
  with BEq+ on a subset to confirm conclusions are not artifacts of label strictness.
- Cache every REPL result keyed by (candidate hash, mathlib commit). The label job is the only
  slow step; caching makes the recursive modeling loop instant on reruns.

### 1.3 Corpus

- Base: MiniF2F test split (Lean 4 versions exist) plus ProofNet (Lean 4). Both ship human Lean
  references, which BEq requires. Combined order of several hundred statements.
- Models M: at least three, spanning a generalist (e.g., a frontier chat model), a specialized
  open autoformalizer (e.g., a Kimina-class 7B), and one more for diversity. Each (s, M) pair is
  a row, so three models roughly triples the row count.
- Domain tags: take MiniF2F / ProofNet domain labels (algebra, number theory, geometry,
  combinatorics, analysis). These are known to matter, so domain is a feature, and also a
  stratification axis.
- Contamination note: MiniF2F is old and likely in pretraining. That does not break this project
  (the label is per-model success, contamination just shifts base rates), but record it and run
  H6 per-model so the contamination-driven differences across models are visible rather than
  hidden.

Target n: a few hundred statements times three or more models gives roughly one to two thousand
labeled rows. Comfortably enough for L1 logistic and tree ensembles with honest nested CV.

### 1.4 Feature taxonomy

Features are grouped into families. Each feature is tagged mechanical (objective, cheap, computed
by regex or a parser, leak-safe) or model-derived (needs an LLM or embedding; powerful but must be
generated without seeing M(s) or the test fold). Freeze the family list at gate G2.

Family A. Surface and length (mechanical)
- token_count, char_count, sentence_count
- latex_token_count (count of `\command` tokens and `$...$` spans)
- distinct_symbol_count (unique mathematical symbols)
- digit_run_count (numeric literals present)

Family B. Logical structure (mechanical)
- forall_count, exists_count
- quantifier_alternation_depth (max alternations of forall and exists along the parse, e.g.,
  forall-exists-forall = depth 3); this is the prime suspect feature
- negation_count, max_negation_nesting
- implication_count, biconditional_present (0 or 1)
- connective_count (and, or, implies, iff)

Family C. Mathematical content (mechanical)
- free_variable_count, bound_variable_count
- max_subscript_depth, max_superscript_depth
- has_set_notation (set-builder, membership, union/intersection)
- has_summation_or_integral (sum, prod, integral, limit)
- explicit_domain_ratio: fraction of introduced variables whose type or domain is stated in the
  text (e.g., "for all real x" counts as explicit; bare "for all x" does not). Central to H3.
- hypothesis_count: number of premises/conditions before the goal

Family D. Lexical and readability (mechanical)
- passive_voice_ratio (heuristic via auxiliary + past participle patterns)
- hedge_word_count (suppose, assume, consider, without loss of generality)
- math_token_to_word_ratio
- flesch_reading_ease on the prose-only portion

Family E. Domain (mechanical, from benchmark tags)
- one-hot of {algebra, number_theory, geometry, combinatorics, analysis, other}

Family F. Library-coverage proxy (model-derived, optional, gated)
- concept_rarity: 1 minus max cosine similarity between an embedding of s and embeddings of
  Mathlib declaration docstrings. High rarity = the needed concept is far from anything in the
  library. Proxy for the geometry-is-hard mechanism. Must be computed from s only, never M(s).

Family G. Deep semantic comparator (model-derived, for H5 only)
- A frozen sentence-embedding of s, used only to train a separate "embedding logistic" model as a
  ceiling comparator against the mechanical feature set. Not mixed into the interpretable model.

Leakage rule: model-derived features (F, G) must be produced by a process that never sees M(s),
the reference r beyond what is needed for the library corpus, or the test fold's labels. The
feature agent computes these once over the corpus before any split.

### 1.5 Pre-registered hypotheses

Register these (with directions) before touching the test fold. Pre-registration is enforced by
gate G0; the analysis plan is locked, and any post-hoc analysis is reported separately as
exploratory.

- H1 (expected, sanity): token_count and quantifier_alternation_depth positively predict failure
  for both labels. If this fails, suspect a pipeline bug.
- H2 (non-obvious): after partialling out length, domain (especially geometry) explains more
  variance in y_semantic than any surface-complexity feature. The driver is library coverage, not
  raw complexity.
- H3 (non-obvious): low explicit_domain_ratio predicts y_semantic failure but NOT y_compile
  failure. Unstated domains get silently filled with a plausible-but-wrong type that still
  type-checks. Grounded in the nat-vs-int underflow failure mode.
- H4 (non-obvious, headline): the feature sets predicting y_compile and y_semantic are different
  and weakly correlated (low rank correlation of permutation-importance vectors). Formalizability
  is two axes, not one.
- H5 (locating the signal): the mechanical feature set roughly matches the embedding comparator on
  y_compile, but the embedding wins on y_semantic. The surface signal is enough for "will it
  compile"; "is it correct" needs deeper semantics.
- H6 (model-conditioning): a predictor trained on model A's labels transfers worse to model B's
  labels than within-model CV, and the transfer gap shrinks for y_compile relative to y_semantic.
  Quantifies the intrinsic-versus-model-specific split.

Each hypothesis gets a pre-specified test and an effect-size threshold (Part 3 fills these in).

### 1.6 Modeling plan

Targets: y_compile and y_semantic, modeled separately, plus a disagreement analysis on D.

Baselines (must beat these to claim anything):
- Majority-class.
- Length-only logistic (single feature: token_count). If the full model barely beats this on a
  label, the honest finding is "length is most of the signal" for that label, which is itself a
  reportable result.
- Domain-only model (Family E alone).

Interpretable models (primary):
- L1-regularized logistic regression (sparse, gives a clean feature story).
- L2 logistic (stable coefficients for the importance narrative).
- Gradient-boosted trees and random forest (capture interactions; main predictive model).

Comparator (for H5 only):
- Embedding logistic on Family G. Reported as a ceiling, not the interpretable deliverable.

Per model: calibrated probabilities (isotonic or Platt via CalibratedClassifierCV on the inner
folds), report reliability curves and expected calibration error. A predictor of "probability of
formalizing" is only actionable if calibrated.

Feature importance and structure:
- Permutation importance (model-agnostic) as the primary importance measure.
- SHAP values for the tree model for direction and interaction structure.
- Partial-dependence and accumulated-local-effect plots for the top five features, especially
  quantifier_alternation_depth and explicit_domain_ratio.

Confound control (length is the dominant confounder):
- Variant 1: include length as a covariate and report partial effects of other features.
- Variant 2: length-residualized features (regress each continuous feature on token_count, model
  the residuals) to ask "beyond length, does X matter."
- Variant 3: stratified analysis within length terciles.
- A claim about a feature survives only if it holds across at least two of the three variants.

### 1.7 Evaluation protocol

- Splitting: grouped nested cross-validation. Group key = statement id, so the same statement's
  different-model rows never straddle a fold (prevents trivial leakage). Outer loop estimates
  performance; inner loop tunes hyperparameters. Also report a by-benchmark split (train MiniF2F,
  test ProofNet) as a distribution-shift stressor.
- One-touch test set: hold out a final test partition, by group, touched exactly once after the
  recursive loop converges and gate G3 is passed. Everything before that uses CV on the
  development partition.
- Metrics: ROC-AUC and PR-AUC (classes are imbalanced; PR-AUC matters), plus Brier score for
  calibration, plus balanced accuracy at the calibrated 0.5 threshold.
- Multiple comparisons: the many per-feature univariate association tests get Benjamini-Hochberg
  FDR control at q = 0.05. Hypothesis tests H1 to H6 are pre-registered and reported with their
  own corrected p-values.
- Reproducibility: every reported number is regenerated at two seeds; a number that moves more
  than a pre-set tolerance across seeds is flagged unstable and not claimed.

### 1.8 Threats to validity (write these into the paper, do not hide them)

- Label is model-conditioned and judge-conditioned (BEq strictness). Mitigated by per-model
  reporting, the LLM-judge audit, and the BEq+ sensitivity check.
- Contamination shifts base rates. Mitigated by per-model H6 and by reporting base rates.
- Reference-dependence: BEq compares to one human reference; alternative-but-correct
  formalizations may be marked wrong. This makes the label conservative, not biased toward the
  hypotheses; state it.
- MiniF2F and ProofNet skew to competition and undergraduate math; do not over-generalize to
  research-level formalization.

---

## Part 2. The autonomous agent team and recursive loop

The design goal: agents carry the project from approved-design to finished-modeling without
hand-holding, pausing only at five gates. The loop does not stop until a formal done predicate
holds, and a critic agent has the power to keep it running by injecting remediation tasks.

### 2.1 Architecture

A blackboard architecture. A single shared, append-mostly Project Ledger (JSON on disk, version
controlled) is the only state. Every agent reads the ledger, does work, and writes results back.
An Orchestrator owns the control flow: it picks the next task from a prioritized Backlog,
dispatches it to the owning agent, runs the critic over the result, updates the done predicate,
and stops at gates. No agent talks to another directly; they coordinate only through the ledger.
This makes runs resumable (reload the ledger and continue) and auditable (the ledger is the full
provenance record).

### 2.2 Agent roster

- Orchestrator (PI-agent). Owns the state machine and Backlog. Decides transitions, enforces
  gates, computes the done predicate, never does science itself. Deterministic where possible.
- Data agent. Corpus assembly, dedup, contamination scan, and the label harness (generate
  formalizations, run Lean REPL for TypeC and BEq, cache results, estimate label noise).
- Feature agent. Implements and validates feature extractors, computes the feature matrix once,
  documents each feature, owns the leak-safe generation of model-derived features.
- Modeling agent. Trains baselines and models under nested CV, does hyperparameter search,
  calibration, and seed-stability checks.
- Analysis agent. Permutation importance, SHAP, partial dependence, the three confound-control
  variants, the FDR-corrected association tests, and the pre-registered hypothesis tests.
- Critic agent (red team). Adversarially reviews every result before it is accepted: checks for
  leakage, checks split-group integrity, recomputes a sampled metric independently, checks that
  claimed effects survive the confound variants and seed-stability, and verifies multiple-
  comparison correction was applied. The critic can mark a result REJECTED and push remediation
  tasks onto the Backlog, which keeps the loop alive.
- Writer agent. Generates the paper sections (methods, results, threats) directly from the ledger
  once modeling is done; never invents numbers not in the ledger.
- Human reviewer. Approves at gates G0 to G4. Does not perform tasks.

### 2.3 Project Ledger schema (shared state)

```json
{
  "project": "formalizability-prediction",
  "config": {
    "lean_toolchain": "leanprover/lean4:vX.Y.Z",
    "mathlib_commit": "<hash>",
    "beq_variant": "exact_only | beq_plus",
    "models": ["modelA@ver", "modelB@ver", "modelC@ver"],
    "sampling": {"k": 8, "temperature": 0.0, "top_p": 1.0, "seed": 0},
    "seeds": [0, 1],
    "fdr_q": 0.05,
    "feature_families_frozen": false
  },
  "gates": {
    "G0_design": "pending", "G1_labels": "pending", "G2_feature_freeze": "pending",
    "G3_results": "pending", "G4_writeup": "pending"
  },
  "hypotheses": {
    "H1": {"status": "untested", "test": "...", "threshold": "...", "verdict": null},
    "H2": {"...": "..."}, "H3": {}, "H4": {}, "H5": {}, "H6": {}
  },
  "corpus": {"n_statements": 0, "n_rows": 0, "sources": [], "contamination_notes": ""},
  "labels": {"generated": false, "noise_audit_kappa": null, "cache_dir": ""},
  "features": {"families": [], "matrix_hash": null},
  "experiments": [
    {
      "id": "exp_0001",
      "kind": "baseline | model | ablation | confound | hypothesis | robustness",
      "target": "y_compile | y_semantic",
      "config": {},
      "metrics": {"roc_auc": null, "pr_auc": null, "brier": null, "ece": null},
      "seed_stability": {"max_delta": null, "stable": null},
      "critic": {"status": "pending | accepted | rejected", "notes": ""},
      "artifacts": []
    }
  ],
  "backlog": [ {"task": "...", "owner": "...", "priority": 0} ],
  "done": false
}
```

### 2.4 Phase state machine

Phases run in order; each ends at a gate or an automated check. Backtracking edges exist (a later
phase can push tasks that reopen an earlier one).

- P0 Design. Orchestrator loads the spec, writes config and hypotheses into the ledger. Gate G0:
  human approves the design, label protocol, feature families, and hypotheses. No compute before
  G0. (Pre-registration point.)
- P1 Data and labels. Data agent assembles the corpus, scans contamination, runs the label
  harness (TypeC + BEq), caches REPL results, and runs the label-noise audit. Gate G1: human
  reviews label-noise (BEq vs LLM-judge agreement), base rates per model, and toolchain pinning.
- P2 Features. Feature agent computes the matrix, validates extractors (unit tests on hand-built
  examples with known feature values), and documents each feature. Gate G2 (feature freeze):
  human locks the feature family list. After G2, no new feature family may be added; this is the
  anti-p-hacking gate.
- P3 Baselines. Modeling agent runs majority, length-only, domain-only for both targets. Critic
  verifies. Automated check: baselines logged and accepted.
- P4 Recursive modeling loop. The core. Runs the inner loop (Section 2.5) until the done predicate
  (Section 2.6) holds. Produces all models, ablations, confound variants, hypothesis tests, and
  robustness checks, each critic-gated.
- P5 Final test. Once P4's predicate holds, the orchestrator releases the one-touch test set; the
  modeling agent scores the frozen final models exactly once. Gate G3: human approves the primary
  results and the final model selection.
- P6 Writeup. Writer agent drafts sections from the ledger. Critic checks every number against the
  ledger. Gate G4: human approves claims and draft.
- P7 Done. Ledger sealed; reproducibility bundle (ledger + cache + code hash + environment)
  emitted.

### 2.5 The recursive modeling loop (the heart of P4)

```
function P4_modeling_loop(ledger):
    seed_backlog_with_planned_tasks(ledger)   # all models, ablations, confounds, H1..H6, robustness
    while not done_predicate(ledger):
        if any_gate_triggered(ledger):
            pause_for_human(ledger)            # only fires at G-points; P4 itself has none by default
        task = orchestrator.pick_highest_priority(ledger.backlog)
        if task is None:
            # backlog empty but predicate not satisfied -> something is unproven; ask critic to
            # enumerate what is missing and refill the backlog. This is what prevents premature stop.
            missing = critic.enumerate_open_obligations(ledger)
            if missing is empty:
                break                          # predicate bug or truly nothing left; flag to human
            ledger.backlog.extend(missing)
            continue
        result = dispatch(task)                # data/feature/modeling/analysis agent runs it
        result = enforce_seed_stability(result, ledger.config.seeds)
        review = critic.review(result, ledger) # leakage, group integrity, recompute sample, confound survival, FDR
        if review.status == "rejected":
            ledger.backlog.extend(review.remediation_tasks)   # loop stays alive, fixes the issue
        else:
            ledger.experiments.append(result)
            update_hypothesis_verdicts(ledger, result)        # mark H1..H6 as tested when their test lands
        recompute_done_predicate(ledger)
        save(ledger)
    return ledger
```

The recursion is in three places: the critic refilling the backlog when obligations are open, the
critic injecting remediation tasks on rejection, and update_hypothesis_verdicts possibly spawning
follow-up tasks (e.g., a hypothesis test that is inconclusive spawns a higher-powered re-test or a
clearly-labeled exploratory probe). The loop cannot terminate while any pre-registered obligation
is open or any accepted result is unstable.

### 2.6 The done predicate ("all modeling is done")

```
function done_predicate(ledger):
    return ALL of:
      - every hypothesis H1..H6 has verdict in {supported, refuted, inconclusive-with-reason}
      - both targets have: baselines + L1/L2 logistic + tree ensemble + calibration, all accepted
      - the three confound-control variants have been run for every claimed feature effect
      - the embedding comparator (H5) has been run for both targets
      - permutation importance + SHAP + partial-dependence for top-5 features, accepted
      - performance plateau: best dev PR-AUC improvement over the last K=5 accepted modeling
        experiments is < epsilon (default 0.005), i.e., adding models stopped helping
      - every accepted experiment passed seed-stability (max_delta < tolerance)
      - FDR correction applied to all association tests
      - critic reports zero open blocking issues
      - the one-touch test set has NOT yet been used (P5 does that after G3)
```

Note the predicate gates P4 only; it deliberately excludes the final test, which is released in P5
after a human sees the dev-set story (so the human cannot be tempted to tune against test).

### 2.7 Human-in-the-loop gates (what the human actually does)

The human reviews and approves at exactly five points; agents run autonomously between them.

- G0 (after design, before any compute). Approve: corpus choice, the two-label design, BEq
  protocol and toolchain pinning, the frozen feature families, and the six pre-registered
  hypotheses with their thresholds. This is the pre-registration signature.
- G1 (after labels). Approve: label-noise audit (BEq vs LLM-judge agreement acceptable), per-model
  base rates sane, REPL cache and Mathlib commit recorded. Reject if label noise is too high to
  support modeling.
- G2 (feature freeze). Approve: the final feature family list. After this, agents may not add
  feature families. This is the anti-p-hacking lock.
- G3 (after the recursive loop converges, before final test). Approve: the dev-set results,
  hypothesis verdicts, and the single final model per target to be scored on test. The human is
  signing off on what gets the one test-set look.
- G4 (after writeup). Approve: claims and draft. The critic has already checked every number
  against the ledger; the human checks framing, honesty of threats-to-validity, and that no claim
  exceeds the evidence.

Everything else (data wrangling, labeling, feature engineering within frozen families, training,
ablations, confound controls, hypothesis testing, robustness, drafting) is autonomous.

### 2.8 Backtracking and failure handling

- Leakage found by critic in P4 -> remediation task to the feature or modeling agent; if it
  implicates a feature family, the orchestrator surfaces a G2-reopen request to the human (the one
  case that can unlock the freeze, and only with human sign-off).
- Label drift (toolchain or Mathlib commit changed) -> entire label set invalidated; P1 reopens.
- Performance never plateaus (predicate's plateau clause never true) -> after a cap on modeling
  experiments, the loop records "no plateau reached within budget" as a finding and proceeds; it
  does not spin forever.
- Hypothesis inconclusive -> one higher-powered re-test; if still inconclusive, recorded as
  inconclusive-with-reason (a valid terminal verdict), so the predicate can close.

---

## Part 3. Concrete scaffolding (runnable starting points)

These are real starting modules. The agent team fills the integration points (Lean REPL, model
APIs) and extends the registries.

### 3.1 feature_extractors.py

```python
"""Mechanical, leak-safe feature extractors for natural-language math statements.
Each function takes the NL statement (and optional domain tag) and returns a float.
Model-derived features (Families F, G) are defined as interfaces, not implemented here."""

import re
from dataclasses import dataclass

FORALL = re.compile(r"\b(for all|for every|for each|for any)\b|∀", re.I)
EXISTS = re.compile(r"\b(there exists|there is|for some|exists)\b|∃", re.I)
NEG = re.compile(r"\b(not|no|never|none|cannot|does not|is not)\b|¬|≠|∉", re.I)
IMPL = re.compile(r"\b(if|then|implies|whenever)\b|→|⇒|⟹", re.I)
IFF = re.compile(r"\b(if and only if|iff)\b|↔|⇔", re.I)
SETN = re.compile(r"[∈∉⊆⊂∪∩]|\\in\b|\\subset|\\cup|\\cap|\{.*\|.*\}")
BIGOP = re.compile(r"[∑∏∫]|\\sum|\\prod|\\int|\blim\b|\\lim")
PASSIVE = re.compile(r"\b(is|are|was|were|be|been|being)\s+\w+(ed|en)\b", re.I)
HEDGE = re.compile(r"\b(suppose|assume|consider|without loss of generality|wlog|let)\b", re.I)
LATEXCMD = re.compile(r"\\[a-zA-Z]+")
SUBSCRIPT = re.compile(r"_\{[^}]*\}|_[a-zA-Z0-9]")
SUPERSCRIPT = re.compile(r"\^\{[^}]*\}|\^[a-zA-Z0-9]")
# Variables introduced with an explicit domain, e.g. "real number x", "integer n", "x in R".
EXPLICIT_DOMAIN = re.compile(
    r"\b(real|integer|natural|rational|complex|positive|nonnegative|prime)\b\s+\w*\s*[a-zA-Z]"
    r"|\b[a-zA-Z]\s*(∈|\\in|in)\s*(\\?mathbb\{?[A-Z]\}?|[A-Z])",
    re.I,
)
VAR_INTRO = re.compile(r"\b(let|for all|for every|for some|there exists|given)\b\s+([a-zA-Z])", re.I)


def _prose_only(s: str) -> str:
    # Strip inline LaTeX so readability is computed on words, not symbols.
    return re.sub(r"\$[^$]*\$", " ", s)


def f_surface(s: str) -> dict:
    words = re.findall(r"\b\w+\b", s)
    sentences = [x for x in re.split(r"[.!?]+", s) if x.strip()]
    symbols = set(re.findall(r"[^\w\s]", s))
    return {
        "token_count": float(len(words)),
        "char_count": float(len(s)),
        "sentence_count": float(max(1, len(sentences))),
        "latex_token_count": float(len(LATEXCMD.findall(s))),
        "distinct_symbol_count": float(len(symbols)),
    }


def _alternation_depth(s: str) -> float:
    # Scan quantifier tokens in order; count maximal run of alternating types.
    toks = []
    for m in re.finditer(r"(∀|for all|for every|for each|for any)|(∃|there exists|for some|exists)", s, re.I):
        toks.append("A" if m.group(1) else "E")
    if not toks:
        return 0.0
    best = cur = 1
    for i in range(1, len(toks)):
        if toks[i] != toks[i - 1]:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
    return float(best)


def f_logical(s: str) -> dict:
    return {
        "forall_count": float(len(FORALL.findall(s))),
        "exists_count": float(len(EXISTS.findall(s))),
        "quantifier_alternation_depth": _alternation_depth(s),
        "negation_count": float(len(NEG.findall(s))),
        "implication_count": float(len(IMPL.findall(s))),
        "biconditional_present": float(bool(IFF.search(s))),
        "connective_count": float(len(re.findall(r"\b(and|or)\b", s, re.I))),
    }


def f_mathematical(s: str) -> dict:
    var_intros = VAR_INTRO.findall(s)
    explicit = EXPLICIT_DOMAIN.findall(s)
    n_intro = max(1, len(var_intros))
    return {
        "max_subscript_depth": float(len(SUBSCRIPT.findall(s))),
        "max_superscript_depth": float(len(SUPERSCRIPT.findall(s))),
        "has_set_notation": float(bool(SETN.search(s))),
        "has_summation_or_integral": float(bool(BIGOP.search(s))),
        "explicit_domain_ratio": float(min(1.0, len(explicit) / n_intro)),
        "hypothesis_count": float(len(re.findall(r"\b(suppose|assume|given|if)\b", s, re.I))),
    }


def f_lexical(s: str) -> dict:
    prose = _prose_only(s)
    words = re.findall(r"\b\w+\b", prose)
    n = max(1, len(words))
    math_tokens = len(re.findall(r"[^\w\s]", s))
    syll = sum(max(1, len(re.findall(r"[aeiouy]+", w, re.I))) for w in words)
    sents = max(1, len([x for x in re.split(r"[.!?]+", prose) if x.strip()]))
    flesch = 206.835 - 1.015 * (n / sents) - 84.6 * (syll / n)
    return {
        "passive_voice_ratio": float(len(PASSIVE.findall(prose)) / n),
        "hedge_word_count": float(len(HEDGE.findall(s))),
        "math_token_to_word_ratio": float(math_tokens / n),
        "flesch_reading_ease": float(flesch),
    }


DOMAINS = ["algebra", "number_theory", "geometry", "combinatorics", "analysis", "other"]


def f_domain(domain_tag: str) -> dict:
    tag = (domain_tag or "other").lower()
    tag = tag if tag in DOMAINS else "other"
    return {f"domain_{d}": float(d == tag) for d in DOMAINS}


# Registry the feature agent extends. Model-derived families F, G are interfaces below.
MECHANICAL_FAMILIES = {
    "surface": f_surface, "logical": f_logical,
    "mathematical": f_mathematical, "lexical": f_lexical,
}


def extract_mechanical(s: str, domain_tag: str = "other") -> dict:
    feats = {}
    for fn in MECHANICAL_FAMILIES.values():
        feats.update(fn(s))
    feats.update(f_domain(domain_tag))
    return feats


# --- Model-derived interfaces (Families F, G); implemented by the feature agent, leak-safe ---
def concept_rarity(s: str, mathlib_doc_embeddings) -> float:
    """1 - max cosine(embed(s), embed(mathlib_decl_docs)). Compute over corpus once.
    MUST NOT see the autoformalizer output M(s) or the test fold labels."""
    raise NotImplementedError

def statement_embedding(s: str) -> "np.ndarray":
    """Frozen sentence embedding of s for the H5 comparator only. Never mixed into the
    interpretable feature matrix."""
    raise NotImplementedError
```

### 3.2 label_harness.py (BEq + TypeC wrapper, integration points marked)

```python
"""Generate formalizations and label them. The Lean REPL calls are the only slow/cached step."""

import hashlib, json, os

def cache_key(candidate_lean: str, mathlib_commit: str) -> str:
    return hashlib.sha256((mathlib_commit + "::" + candidate_lean).encode()).hexdigest()

def lean_typechecks(candidate_lean: str, repl) -> bool:
    """Submit candidate to the pinned Lean 4 REPL; True if it type-checks. INTEGRATION POINT."""
    raise NotImplementedError

def beq_equivalent(candidate_lean: str, reference_lean: str, repl, variant="exact_only") -> bool:
    """Bidirectional equivalence via the Lean 4 REPL.
    Forward: assume reference with `sorry`, search proof of candidate via `exact?`.
    Reverse: assume candidate, search proof of reference. Equivalent iff both succeed and
    the search genuinely uses the assumed statement. INTEGRATION POINT (wrap a REPL client)."""
    raise NotImplementedError

def label_pair(statement, reference_lean, model, k, repl, cache_dir, mathlib_commit, variant):
    """Returns dict with y_compile, y_semantic, and the k candidates' per-candidate verdicts."""
    candidates = model.formalize(statement, k=k)  # INTEGRATION POINT: autoformalizer call
    y_compile = 0; y_semantic = 0; per = []
    for c in candidates:
        key = cache_key(c, mathlib_commit)
        path = os.path.join(cache_dir, key + ".json")
        if os.path.exists(path):
            v = json.load(open(path))
        else:
            tc = lean_typechecks(c, repl)
            eq = beq_equivalent(c, reference_lean, repl, variant) if tc else False
            v = {"typechecks": tc, "beq": eq}
            json.dump(v, open(path, "w"))
        per.append(v)
        y_compile = max(y_compile, int(v["typechecks"]))
        y_semantic = max(y_semantic, int(v["beq"]))
    return {"y_compile": y_compile, "y_semantic": y_semantic, "candidates": per}
```

### 3.3 modeling.py (nested CV, calibration, importance)

```python
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.inspection import permutation_importance

def nested_cv_evaluate(X, y, groups, estimator, param_grid, seeds=(0, 1), n_splits=5):
    """Grouped nested CV. Outer estimates performance; inner tunes. Repeats over seeds for
    stability. Returns per-seed metrics and the max cross-seed delta for the stability gate."""
    from sklearn.model_selection import GridSearchCV
    results = []
    for seed in seeds:
        outer = GroupKFold(n_splits=n_splits)
        aucs, praucs, briers = [], [], []
        for tr, te in outer.split(X, y, groups):
            inner = GroupKFold(n_splits=3)
            gs = GridSearchCV(estimator, param_grid, scoring="average_precision",
                              cv=inner.split(X[tr], y[tr], groups[tr]))
            gs.fit(X[tr], y[tr])
            cal = CalibratedClassifierCV(gs.best_estimator_, method="isotonic", cv=3)
            cal.fit(X[tr], y[tr])
            p = cal.predict_proba(X[te])[:, 1]
            aucs.append(roc_auc_score(y[te], p))
            praucs.append(average_precision_score(y[te], p))
            briers.append(brier_score_loss(y[te], p))
        results.append({"seed": seed, "roc_auc": float(np.mean(aucs)),
                        "pr_auc": float(np.mean(praucs)), "brier": float(np.mean(briers))})
    max_delta = max(abs(results[0][m] - results[1][m]) for m in ("roc_auc", "pr_auc", "brier")) \
                if len(results) > 1 else 0.0
    return {"per_seed": results, "max_delta": float(max_delta),
            "stable": bool(max_delta < 0.02)}

def importance_report(X, y, groups, feature_names):
    """Permutation importance from a tree model on a held-out grouped split."""
    gkf = GroupKFold(n_splits=5)
    tr, te = next(gkf.split(X, y, groups))
    clf = GradientBoostingClassifier(random_state=0).fit(X[tr], y[tr])
    imp = permutation_importance(clf, X[te], y[te], scoring="average_precision",
                                 n_repeats=20, random_state=0)
    order = np.argsort(imp.importances_mean)[::-1]
    return [(feature_names[i], float(imp.importances_mean[i]),
             float(imp.importances_std[i])) for i in order]
```

### 3.4 confound_controls.py (the length checks every claim must pass)

```python
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import average_precision_score

def residualize_on_length(X, length_col_idx):
    """Variant 2: regress each continuous feature on token_count; return residuals.
    A feature effect that vanishes here was just length in disguise."""
    L = X[:, [length_col_idx]]
    Xr = X.copy()
    for j in range(X.shape[1]):
        if j == length_col_idx:
            continue
        beta = LinearRegression().fit(L, X[:, j])
        Xr[:, j] = X[:, j] - beta.predict(L)
    return Xr

def length_stratified_auc(X, y, feature_idx, length_col_idx, n_strata=3):
    """Variant 3: within-length-tercile univariate predictive power of one feature."""
    L = X[:, length_col_idx]
    edges = np.quantile(L, np.linspace(0, 1, n_strata + 1))
    out = []
    for k in range(n_strata):
        m = (L >= edges[k]) & (L <= edges[k + 1])
        if m.sum() < 30 or len(np.unique(y[m])) < 2:
            out.append(None); continue
        p = LogisticRegression().fit(X[m][:, [feature_idx]], y[m]) \
                .predict_proba(X[m][:, [feature_idx]])[:, 1]
        out.append(float(average_precision_score(y[m], p)))
    return out
```

### 3.5 loop_controller.py (the orchestrator skeleton)

```python
"""Blackboard orchestrator for the recursive modeling loop. Agents are handlers keyed by owner.
The human gate function blocks until approval is recorded in the ledger."""

import json

def load(path): return json.load(open(path))
def save(ledger, path): json.dump(ledger, open(path, "w"), indent=2)

def any_gate_triggered(ledger):
    # P4 has no internal gate by default; reopened-G2 is the exception, surfaced as a flag.
    return ledger.get("reopen_request") is not None

def done_predicate(ledger):
    h = ledger["hypotheses"]
    hyp_done = all(h[k]["verdict"] in ("supported", "refuted", "inconclusive") for k in h)
    exps = [e for e in ledger["experiments"] if e["critic"]["status"] == "accepted"]
    def has(kind, target=None):
        return any(e["kind"] == kind and (target is None or e["target"] == target) for e in exps)
    coverage = all([
        has("baseline", "y_compile"), has("baseline", "y_semantic"),
        has("model", "y_compile"), has("model", "y_semantic"),
        has("confound"), has("hypothesis"), has("robustness"),
    ])
    stable = all(e["seed_stability"]["stable"] for e in exps if e["kind"] == "model")
    # plateau: last 5 accepted model experiments improved dev PR-AUC by < epsilon
    model_praucs = [e["metrics"]["pr_auc"] for e in exps if e["kind"] == "model"]
    plateau = (len(model_praucs) >= 6 and
               (max(model_praucs[-5:]) - max(model_praucs[:-5])) < 0.005)
    no_blocking = not any(e["critic"]["status"] == "rejected" for e in ledger["experiments"])
    test_untouched = not ledger.get("final_test_used", False)
    return all([hyp_done, coverage, stable, plateau, no_blocking, test_untouched])

def run_P4(ledger, path, dispatch, critic, human_gate):
    while not done_predicate(ledger):
        if any_gate_triggered(ledger):
            human_gate(ledger, gate="G2_reopen"); ledger["reopen_request"] = None
        if not ledger["backlog"]:
            missing = critic.enumerate_open_obligations(ledger)  # refill or confirm truly done
            if not missing:
                break
            ledger["backlog"].extend(missing); save(ledger, path); continue
        ledger["backlog"].sort(key=lambda t: t["priority"])
        task = ledger["backlog"].pop(0)
        result = dispatch(task, ledger)                          # owning agent executes
        review = critic.review(result, ledger)                   # leakage/groups/confound/FDR/stability
        if review["status"] == "rejected":
            ledger["backlog"].extend(review["remediation_tasks"])
        else:
            ledger["experiments"].append(result)
            critic.update_hypothesis_verdicts(ledger, result)
        save(ledger, path)
    ledger["done"] = done_predicate(ledger)
    save(ledger, path)
    return ledger
```

### 3.6 Hypothesis test specifications (fill the thresholds at G0)

```
H1  test: sign and significance of token_count, quantifier_alternation_depth coefficients
        (L2 logistic), both targets. threshold: positive, BH-corrected p < 0.05.
H2  test: nested-model likelihood-ratio of adding domain dummies AFTER length, on y_semantic,
        vs adding top surface feature after length. threshold: domain delta-AUC > surface
        delta-AUC by > 0.03, holds in residualized + stratified variants.
H3  test: explicit_domain_ratio coefficient sign across the two targets. threshold: significant
        negative for y_semantic, NOT significant for y_compile (interaction test of feature x
        target with BH correction).
H4  test: Spearman correlation of permutation-importance vectors for y_compile vs y_semantic.
        threshold: rho < 0.5 (pre-registered "weakly correlated" boundary), bootstrap CI excludes
        0.7.
H5  test: paired delta PR-AUC, mechanical-set model vs embedding model, per target, grouped CV.
        threshold: |delta| < 0.03 on y_compile; embedding - mechanical > 0.05 on y_semantic.
H6  test: train on model A labels, evaluate on model B labels (cross-model), vs within-model CV,
        for both targets. threshold: transfer gap (within minus cross PR-AUC) larger for
        y_semantic than y_compile; report the gap with bootstrap CIs.
```

---

## Part 4. Milestones and gate checklists

- Milestone 1 (G0). Spec frozen, hypotheses and thresholds registered, toolchain pinned. Output:
  signed ledger config + hypotheses block. No compute spent.
- Milestone 2 (G1). Labeled corpus with BEq and TypeC, label-noise audit (target: BEq vs LLM-judge
  agreement reported; flag if Cohen kappa < 0.6 on the audit subset), per-model base rates.
- Milestone 3 (G2). Feature matrix computed, extractors unit-tested, families frozen.
- Milestone 4 (G3). Recursive loop converged: all six hypotheses have verdicts, both targets fully
  modeled and calibrated, every claimed feature effect survives two of three confound variants,
  embedding comparator run, all results seed-stable, critic clean. Final models selected.
- Milestone 5 (final test). One-touch test scoring of the selected models.
- Milestone 6 (G4). Draft with methods, results, and an honest threats-to-validity section; every
  number traced to the ledger. Reproducibility bundle emitted.

What the human is really protecting at each gate: G0 stops fishing (pre-registration), G1 stops
modeling on garbage labels, G2 stops p-hacking via feature creep, G3 stops test-set tuning, G4
stops overclaiming. Between gates, the agents run the recursive loop to completion on their own.
