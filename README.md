# loop-kit

Two stdlib files: `persist.py`, a **persistent-mode loop** — a single append-only
conversation driven against an executable verifier and a budget, for any
OpenAI-compatible endpoint; and `sandbox.py`, a verifier-side helper that runs goal
artifacts under an import-policy seal (allow-list + restricted builtins + resource
limits; deterrence, not containment). Point the
loop at a local engine or an API; it never starts, stops, or reconfigures anything.

Born in the `llm-serve` project (2026-12-16..18) and hardened by four overnight
experiments against a live shared engine. The published, dated record of what each
mechanism bought — including the null results — lives in the companion case-study
repo (`Science`: `results/FINDINGS.md`); the earlier `llm-serve` records
(`bench-results/FINDINGS.md`, `docs/persistent-mode.md`) are private and not
published. Design record: [docs/design.md](docs/design.md).

## 30-second tour

```bash
python3 persist.py scaffold my-goal          # writes goals/my-goal/{goal.json,seed.md,checks/}
# edit seed.md (the brief + contract), replace the verifier's TODO with real checks
python3 persist.py --goal goals/my-goal/goal.json --url http://127.0.0.1:8096
```

Each round: ask → take the largest fenced block from the reply → write it to
`target_file` in the goal's workspace → run the verifier → feed the verifier's full
output back as the next user turn. Stop on pass, budget, context ceiling, or plateau.

## The two contracts

- **Verifier**: any command; run with cwd = the workspace (per-branch workspace when
  branching). Exit `0` = pass. Stdout should contain a line `SCORE: <0..1>` — scores
  rank branches and drive plateau detection. Use absolute paths in `verifier.cmd`:
  relative ones resolve against each branch's workspace and silently re-point the grader.
- **Reply**: exactly one fenced block, the whole file. The loop is strict by design:
  no fence → the iteration is skipped with a feedback nudge, and the score is skipped,
  not faked.

## Artifact sandbox (`sandbox.py`)

When the verifier's honesty depends on what the *artifact* can touch — held-out data
on disk, shared fixtures, the label file itself — enforcement by absence is luck.
`sandbox.py` enforces a policy in two layers over the same allow-list:

- `check_imports(src)` — AST scan; names illegal imports *before* any code runs,
  so the violation becomes a legible diff line.
- `run_artifact(path, func, args=...)` — runs the artifact in a restricted child
  (restricted) interpreter: guarded `__import__` (removing it outright would break every import),
  no `open`/`eval`/`exec`/`compile`, RLIMIT_CPU + RLIMIT_AS, wall timeout, empty cwd,
  `-I` isolation. The AST layer names illegal imports before code runs; the guarded
  `__import__` also catches dynamic `__import__("os")` the AST layer cannot see.
  Neither layer is containment — see the honest limit below.

Default allow-list = the computational stdlib (math, statistics, random, itertools…).
Honest limit: this is an import *policy*, not an OS-level jail, and it is not a
security boundary. Pure-Python attribute access on allow-listed modules leaks the
world: `random._os` hands back `os`, and `typing.sys.modules["builtins"]` restores
`open` — an artifact that used those could read the verifier's files, including
hidden labels, and the seal would report ok. (`tests/test_sandbox.py`
`TestDocumentedBoundary` pins exactly this so docs and code cannot drift.) What the
policy does buy is the overwhelmingly common real case: a shortcut-seeking model
reaching for `open`/`importlib`/`numpy` gets named and diffed, not silently
rewarded; and runaway memory/CPU/wall-time is bounded. Deterrence + legible
feedback, not containment. If a goal needs real containment, run the verifier's
child yourself under a separate uid, `unshare -n`, or bwrap with read-only binds.
Calibrate the sandbox like the score: a memorizer fixture must fail, and the
reference solution must run through the full sandbox path and still hit its anchor —
and make sure the fixture would PASS unsealed, or a 0.00 proves nothing
(a memorizer that crashes for unrelated reasons anchors 0.00 with or without the
seal; caught in external review 2026-12-19).

## goal.json keys

| key | meaning |
|---|---|
| `objective` | one sentence, verifier-worded |
| `prompt_file` | seed: the full brief/contract (default `seed.md`) |
| `target_file` | file the fenced reply is written to |
| `verifier` | `{cmd, timeout_s}` — absolute cmd paths |
| `budget` | `wall_s`, `iterations`, `output_tokens`, `context_tokens` (all stop conditions) |
| `stop` | `plateau_after`, `min_iterations` |
| `model` | optional model override |
| `sampling` | `{"temperature": t}` — branch mode only: per-branch per-round seeds ride every request (greedy otherwise; without it branches collapse to identical replies on deterministic engines) |
| `branch` | search control, all default off; see below |

## Branch search (`"branch"`)

`--branches N` runs best-of-N per round with per-branch workspaces and transcript v2.
The knobs encode four nights of live lessons:

| key | what it fixes |
|---|---|
| `reseed_after: k` | after k stale rounds of the per-round best, retire the worst branch and inject a **fresh conversation from the seed prompt** — fork-the-best becomes an echo chamber (night 1: plateaued at 0.60) |
| `nudge_after: k` | prepend an anti-anchoring line after a branch repeats its own score k rounds — delivered, but shown NOT to revive anchored arms (night 2) |
| `diverse_retire` | rank-tied evictions drop the file most similar to the best branch's |
| `elite_reseed` | alternate reseed arms start from the all-time-best artifact **plus its archived verifier output** (`best/` next to the goal) — anchoring to a file reproduces that file (night 3) |
| `ticket_floor: n` | fresh arms get ≥ n asks guaranteed; retirement and the plateau clock wait for unspent tickets (night 3 judged the ladder on 2-round arms) |

Retirement ranks by **all-time** branch best (one bad temp>0 draw must not evict the
best artifact holder); branching plateau stops on stagnation (k rounds without
improvement), not an all-equal window.

## Etiquette flags (shared engines)

- `--hold-file F` — refuse to iterate while F exists (maintenance calendars).
- `--yield-poll-s S` — between rounds, wait while `/metrics` `live.state` is busy or
  requests are queued ahead; engines without that section are a no-op, never a stall.
- `--engine-log` — optional: counts conversation-cache parks/restores/spills per round
  from engine log lines (Strata format; harmless when absent).

## On-disk state (all under the goal directory)

```
goals/<name>/
  goal.json  seed.md  checks/
  workspace/[<bid>/]<target>   # per-branch when branching
  transcript.jsonl             # v1 (single) / v2 (branches); --resume continues
  best/<target> + meta.json + feedback.txt   # all-time-best artifact, archived at score time
```

`best/` deliberately lives outside the workspace: a verifier that scans the workspace
would otherwise grade our own bookkeeping.

## Tests

```bash
python3 -m unittest discover -s tests      # 72 tests (persist 55, sandbox 17), no engine, no GPU
```

The suite is the gate: any change runs green before anything consumes it.
Copy-per-project is how loop kits die — consume this repo (path or git tag) instead.
