---
description: Print the ledger summary and the pending human gate for review
allowed-tools: Read, Bash
---

Read ledger.json and print a concise human-review summary. Do not change anything; this is
read-only for the human at a gate.

Print:

- The pending gate (G0 to G4) and exactly what the human must check for it, drawn from
  docs/PIPELINE.md Part 2.7 and Part 4. State the specific reject conditions for that gate.
- Corpus size and per-model base rates for y_compile and y_semantic (once past G1).
- The label-noise audit number (BEq versus LLM-judge agreement) if past G1.
- Hypotheses H1 to H6 with their current verdicts (untested, supported, refuted, inconclusive).
- Count of accepted experiments by kind and target, and the best dev PR-AUC per target.
- Any open critic remediation tasks sitting in the backlog.
- Whether the done predicate is satisfied.

End with a single line: the one decision the human needs to make right now.
