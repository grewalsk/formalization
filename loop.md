---
description: Run one iteration of the P4 modeling loop against ledger.json
allowed-tools: Read, Edit, Write, Bash, Grep, Glob, Task
---

Run exactly one iteration of the recursive modeling loop defined in docs/PIPELINE.md Part 2.5.
Do one iteration only, then return control.

Steps:

1. Read ledger.json.

2. Gate check. If any gate this task would need (G0, G1, or G2) is still pending in ledger.gates,
   STOP and print which gate blocks progress and what the human must approve. Do not proceed.

3. Done check. If the done predicate in docs/PIPELINE.md Part 2.6 is already satisfied, print
   "DONE" with a one-screen summary and STOP.

4. Empty-backlog handling. If ledger.backlog is empty but done is not satisfied, spawn the critic
   subagent (Task -> critic) and ask it to enumerate open obligations: untested hypotheses,
   missing confound variants, unstable results, missing calibration. Append whatever it returns to
   ledger.backlog, save ledger.json, print what was added, and STOP.

5. Otherwise, pop the highest-priority task from ledger.backlog (lower priority number runs first).
   Execute it using the src modules:
   - data, feature, modeling, or analysis work as the task specifies.
   - run at both seeds in ledger.config.seeds and record the max cross-seed delta on the reported
     metric.
   - never compute on the held-out test set here; that is phase P5, after G3.

6. Spawn the critic subagent (Task -> critic) on the result. Pass the full experiment record and
   the relevant ledger context (config, the hypothesis the task targets if any).

7. Apply the critic verdict:
   - REJECT: append the critic's remediation_tasks to ledger.backlog. Do not record the experiment
     as accepted.
   - ACCEPT: append the experiment to ledger.experiments with critic status accepted, and update
     any hypothesis verdict it resolves in ledger.hypotheses.

8. Recompute the done predicate. Save ledger.json. Print: the task that ran, the critic verdict,
   the hypotheses still open, the best dev PR-AUC per target so far, and whether done is now true.
