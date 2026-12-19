# Design record: the persistent-mode loop

Condensed and portable; the published dated record (calibration tables, null
results, eight science sessions (2026-12-18/19)) is the companion case-study repo
(`Science`: `results/FINDINGS.md`). The earlier origin-project records
(`llm-serve/bench-results/FINDINGS.md`, `llm-serve/docs/persistent-mode.md`,
four bench-order experiments 2026-12-16..18) are private and not published.
This file is what generalizes from all of them.

## Thesis

A small local model plus a *cheap iterate-and-verify* harness can grind real goals
overnight — if, and only if, the harness makes iteration cheap (prompt cache), honest
(executable verifier), and bounded (budgets, plateaus). The loop is the harness; it is
not a model feature and it never touches the engine's lifecycle.

## Why append-only conversations

Prompt-cache economics: restoring 164k tokens measured 1.5 s vs 76 s re-prefill. The
whole design bends toward keeping one conversation byte-stable so engines restore
prefixes instead of recomputing them: forks copy the prefix exactly (branch diversity
comes from per-request `temperature`/`seed`, not from divergent prefixes), feedback is
appended, never rewritten. Measured steady-state reuse across overnight runs: 95-98%.

## Why an executable verifier

The model's self-assessment is not a signal. The verifier is the spec: exit status =
pass, `SCORE:` line = progress measure that powers ranking and plateau detection. Two
consequences that matter:

1. **Feedback reachability beats search quality.** bench-order nights 1-3: ~50 sampled
   hypotheses across three loop generations all stuck at the same structural error;
   night 4 added one line to the verifier output (the numbers the hidden rule produced)
   and the goal passed in 2 rounds, 6 requests, generalizing on the hidden tree. Before
   tuning the loop, ask whether each mismatch *teaches structure*.
2. **Grade honest, archive everything.** Night 2's run-best (0.72) was lost because
   retirement evicted the holder after bad draws and its file got overwritten — the
   `best/` archive with the archived verifier output exists because of that.
3. **Policy beats environment.** A goal whose honesty depends on what the artifact
   may touch (held-out rows on disk, label files) needs the verifier to *enforce*
   that boundary: `sandbox.py` policy-sandboxes artifact execution (AST import
   allow-list + guarded `__import__` + restricted builtins + RLIMITs), because the
   common shortcut paths — open/importlib/label files — otherwise let the artifact
   find the deterministic split and read the labels straight off disk, and the
   memorizer anchor then fails. It is deterrence with legible feedback, not
   containment: the attribute-chain leak (random._os) is documented in the README
   and pinned by a regression test. Calibrate the sandbox like the score: memorizer
   fixture must score 0, reference solution must pass through the full sandbox path
   and still hit its anchor; a sandbox that false-zeros honest artifacts burns loop
   rounds on policy trivia.

## Plateau semantics

Single mode: the score repeats for `plateau_after` iterations. Branch mode: stagnation
— `plateau_after` rounds without the per-round best *improving* — because sampled
search oscillates and an all-equal window never fires (night 2 ground for 22 extra
rounds under the old rule). A plateau of passes is convergence, not a stop: min_iterations
measures the converged cache steady state.

## The ladder, and its honesty rule

The reseed/elite/ticket-floor ladder exists because exploitation alone converges to one
wrong belief (night 1) and un-ticketed fresh arms judge exploration unfairly (night 3).
Every intervention is logged with its staleness count; transcripts and `best/` survive
so any run can be re-graded offline. A non-passing run with recorded curves is an
answered experiment, not a failure — but note persist.py deliberately exits 1 on
every non-pass stop (so schedulers notice); the outcome line on stdout is the real
signal, so parse the outcome line, not the exit code. (An earlier version of this
file told runners to exit 0 on plateaus; the code never did — corrected after
external review 2026-12-19.)

## Known ceilings (be honest about what the loop does not buy)

- **Model ceiling**: loop cleverness compensated a lot (0.60 → 0.72 plateau break) but
  could not teach what the feedback made unreachable; that's a goal-design fix.
- **Context ceiling**: one conversation, `context_tokens` guard. Big goals need
  decomposition: subgoals with own verifiers, chained across nights via `best/` and
  elite seeds.
- **Single-file artifacts**: one `target_file` per goal today; multi-file goals are a
  known extension point, not yet built.
- **Verifier fairness**: a loop optimizes exactly what it grades; the calibration
  habits (hidden target trees, memorization-cap probes, offline re-grading) are part of
  the design, not optional polish.
