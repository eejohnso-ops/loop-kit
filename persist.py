#!/usr/bin/env python3
"""Persistent-mode loop: one long conversation driven against a verifier and a budget.

    persist.py --goal goals/example/goal.json [--url URL] [--iterations 8] [--resume]
    persist.py scaffold my-goal          # scaffold goals/my-goal/{goal.json,seed.md,checks}

Design note: docs/design.md. This is the harness, not a model feature: it holds ONE
append-only conversation so an OpenAI-compatible server's prompt cache restores the
context instead of re-prefilling it (measured 1.5 s vs 76 s for 164k tokens on the
origin box, 2026-12-16), it judges every attempt with an executable verifier instead of
asking the model, and it stops on a budget or a plateau rather than when the answer
looks finished.

Each iteration: send the conversation -> take the largest fenced block out of the reply ->
write it to goal["target_file"] in the workspace -> run goal["verifier"] -> feed the
verifier's output back as the next user turn. Score comes from a "SCORE: <number>" line,
pass from the exit status.

Nothing here starts, stops or restarts an engine: it talks to whatever OpenAI-compatible
serve layer you point --url at, and with --hold-file it refuses to iterate while a
maintenance file of your choosing exists (the origin box uses one to keep out of a GPU
swap's calendar). With --branches N each round asks N conversations (best-of-N search,
docs/design.md) and --yield-poll-s makes it courteous about interactive traffic when the
engine reports /metrics live.state.

Extracted from the llm-serve project 2026-12-18, after four overnight experiments
(goals/bench-order) had beaten every mechanism in here against a live engine. The
published dated evidence and methodology live in the companion case-study repo
(Science, results/FINDINGS.md); llm-serve's own records are private, unpublished.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)


def http_json(url: str, payload: dict | None, timeout: float = 30.0) -> dict:
    """GET when payload is None, POST json otherwise. The serve layer needs no key by default."""
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# ---------------------------------------------------------------- goal and budget


class Goal:
    def __init__(self, path: Path, data: dict):
        self.path = path
        self.dir = path.parent
        self.objective: str = data["objective"]
        self.seed: str = self._read(data.get("prompt_file", "seed.md"))
        self.target_file: str | None = data.get("target_file")
        self.verifier: dict = data["verifier"]
        self.budget: dict = data.get("budget", {})
        self.plateau_after: int = int(data.get("stop", {}).get("plateau_after", 0))
        self.min_iterations: int = int(data.get("stop", {}).get("min_iterations", 0))
        self.model: str | None = data.get("model")
        # branch mode only: per-request sampling that makes best-of-N branches actually
        # differ (the live engine defaults to greedy; seed is per-branch per-round).
        # Single-branch runs never send these, keeping phase-1 requests byte-identical.
        self.sampling: dict = data.get("sampling", {})
        # branch search control, all default off so phase-1/2 behavior is unchanged:
        # reseed_after = plateau ladder of fresh-seed interventions (one every k stale
        # rounds), nudge_after = anti-anchoring line after a branch repeats its own
        # score k rounds running, diverse_retire = among rank-tied evictions drop the
        # file most similar to the best branch's (the echo chamber starts as a clone).
        # All three are night-1 lessons from goals/bench-order, see FINDINGS 19:07.
        bcfg = data.get("branch", {})
        self.reseed_after: int = int(bcfg.get("reseed_after", 0))
        self.nudge_after: int = int(bcfg.get("nudge_after", 0))
        self.diverse_retire: bool = bool(bcfg.get("diverse_retire", False))
        # alternate reseed arms start from the ARCHIVED best artifact instead of the
        # bare seed prompt (elitism alongside exploration, night-2 lesson: the run's
        # 0.72 was lost because nothing remembered it)
        self.elite_reseed: bool = bool(bcfg.get("elite_reseed", False))
        # guaranteed asks for a fresh seeded arm before retirement or plateau-stop can
        # touch it: night 3 retired its fresh arms at 2-3 cold misses and then called
        # the experiment conclusive - the ladder was buying lottery tickets it never
        # scratched. 0 = off.
        self.ticket_floor: int = int(bcfg.get("ticket_floor", 0))

    def _read(self, rel: str) -> str:
        p = (self.dir / rel) if not Path(rel).is_absolute() else Path(rel)
        return p.read_text(encoding="utf-8")

    def limit(self, name: str, default: float) -> float:
        return float(self.budget.get(name, default))


class Budget:
    """Hard stops. Wall clock first, because a loop that outruns the schedule is worse
    than a loop that stops early: qwen-swap.py owns this GPU's calendar."""

    def __init__(self, goal: Goal, iterations: int | None, wall_s: float | None):
        self.max_wall_s = wall_s if wall_s is not None else goal.limit("wall_s", 1800.0)
        self.max_iterations = iterations if iterations is not None else int(goal.limit("iterations", 12))
        self.max_output = int(goal.limit("output_tokens", 200_000))
        self.context_ceiling = int(goal.limit("context_tokens", 200_000))
        self.started = time.time()
        self.output_tokens = 0
        self.iterations = 0

    def stop_reason(self) -> str | None:
        if self.iterations >= self.max_iterations:
            return f"iterations {self.iterations}"
        if time.time() - self.started > self.max_wall_s:
            return f"wall clock {time.time() - self.started:.0f}s > {self.max_wall_s:.0f}s"
        if self.output_tokens > self.max_output:
            return f"output tokens {self.output_tokens} > {self.max_output}"
        return None


# ---------------------------------------------------------------- the conversation


class Conversation:
    """Append-only. A rewritten prefix is what makes the engine re-prefill instead of
    restoring, so nothing here ever edits a message already sent."""

    def __init__(self, objective: str, seed: str):
        self.messages = [{"role": "system", "content": objective},
                         {"role": "user", "content": seed}]
        self.output_tokens = 0
        self.last: dict = {}

    def ask(self, url: str, model: str | None, max_tokens: int, temperature: float = 0.0,
            seed: int | None = None) -> str:
        body = {"messages": self.messages, "max_tokens": max_tokens, "temperature": temperature,
                "chat_template_kwargs": {"enable_thinking": False}}
        if seed is not None:
            body["seed"] = seed
        if model:
            body["model"] = model
        r = http_json(f"{url}/v1/chat/completions", body, timeout=1800)
        content = r["choices"][0]["message"].get("content") or ""
        self.messages.append({"role": "assistant", "content": content})
        self.output_tokens += int(r.get("usage", {}).get("completion_tokens", 0))
        t = r.get("timings", {})
        # per-request, not the box-wide /metrics delta: on a shared engine the delta also
        # counts everyone else's traffic, which made an early smoke run report reuse that
        # this loop never caused. And note the units: prompt_n is only the tokens this
        # request actually prefilled, cache_n the ones it skipped, so the denominator is
        # their sum (usage.prompt_tokens agrees: 15 = prompt_n 15 + cache_n 0 cold).
        prompt_n, cache_n = int(t.get("prompt_n", 0)), int(t.get("cache_n", 0))
        total = int(r.get("usage", {}).get("prompt_tokens", 0)) or (prompt_n + cache_n)
        self.last = {"prompt_n": prompt_n, "cache_n": cache_n, "prompt_total": total,
                     "decode_tps": t.get("predicted_per_second")}
        return content

    def feedback(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def clone(self) -> "Conversation":
        """A fork for best-of-N branching. The copied prefix stays byte-identical on
        purpose: that is what lets the engine's parked conversation restore the shared
        part and re-prefill only the divergent tail."""
        c = Conversation("", "")
        c.messages = list(self.messages)
        c.output_tokens = self.output_tokens
        c.last = dict(self.last)
        return c

    def prompt_tokens(self) -> int:
        # the serve layer reports exact counts; this is only a budget guard so a runaway
        # loop cannot walk past --max-context
        return sum(len(m["content"]) for m in self.messages) // 3


def fenced_block(text: str) -> str | None:
    """The largest fenced block in the reply - a second small block is usually prose."""
    blocks = FENCE.findall(text)
    if not blocks:
        return None
    return max(blocks, key=len).rstrip("\n") + "\n"


def stagnation(seq: list, reseed_after: int) -> tuple[int, int]:
    """Per-round bests -> (rounds since the running best last improved, how many
    fresh-seed interventions the ladder calls for by now: one every reseed_after
    stale rounds). A pure function so plateau, reseed and their interaction are
    testable without running the loop. reseed_after=0 turns the ladder off."""
    run_best, stale = None, 0
    for s in seq:
        if run_best is None or s > run_best:
            run_best, stale = s, 0
        else:
            stale += 1
    return stale, (stale // reseed_after) if reseed_after else 0


def file_similarity(path_a: str | None, path_b: str | None) -> float:
    """Text similarity of two branches' target files, 0.0 when either is missing.
    Used only to break rank ties in retirement - cheap, and file text is what a
    branch's hypothesis actually looks like from the outside."""
    if not path_a or not path_b:
        return 0.0
    try:
        a = Path(path_a).read_text(encoding="utf-8")
        b = Path(path_b).read_text(encoding="utf-8")
    except OSError:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def best_dir(goal: Goal) -> Path:
    """Where the all-time-best artifact archive lives: the GOAL directory, never the
    workspace. The verifier scans the workspace tree, and writing into the tree under
    measurement would change the measurement (night 2's verifier walks the fixture
    tree; an archived scan.py inside it would have been graded as an artifact)."""
    return transcript_path(goal).parent / "best"


# ---------------------------------------------------------------- verifier


def run_verifier(goal: Goal, workspace: Path, timeout: float | None = None) -> dict:
    """The contract: exit 0 = pass, and a 'SCORE: <float>' line in stdout when there is a
    number to track. Anything the model cannot cheat is fair game; a verifier that only
    the model grades is not this loop. A goal may widen the default 600 s with
    verifier.timeout_s - the tune-sweep bench stage needs minutes of real engine time."""
    if timeout is None:
        timeout = float(goal.verifier.get("timeout_s", 600))
    cmd = goal.verifier["cmd"]
    cwd = goal.verifier.get("cwd") or str(workspace)
    cwd = str((goal.dir / cwd) if not Path(cwd).is_absolute() else Path(cwd))
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        out, err, code = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out, err, code = (e.stdout or ""), (e.stderr or ""), 124
    out = out if isinstance(out, str) else out.decode(errors="replace")
    err = err if isinstance(err, str) else err.decode(errors="replace")
    score = None
    for line in out.splitlines():
        if line.startswith("SCORE:"):
            try:
                score = float(line.split(":", 1)[1].strip().split()[0])
            except (ValueError, IndexError):
                pass
    return {"pass": code == 0, "code": code, "score": score,
            "output": (out + ("\n" + err if err else "")).strip()[-4000:]}


def _grade_key(goal: Goal, workspace: Path) -> str | None:
    """Score-cache key: md5 over (verifier config, every workspace file's path+bytes,
    sorted). Byte-identical verifier-visible workspace => a deterministic verifier
    returns the same verdict, so re-running it is pure waste (measured on 16w: ~194
    CPU-cap-killed artifacts alone re-graded all night). Returns None (no memo) when
    the tree is unhashably large or unreadable - always the safe fallback.
    __pycache__/.pyc are excluded: they are byproducts, not artifact state."""
    try:
        files = sorted(p for p in workspace.rglob("*")
                       if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
        if len(files) > 5000:
            return None
        h = hashlib.md5(json.dumps(goal.verifier, sort_keys=True).encode())
        for p in files:
            h.update(str(p.relative_to(workspace)).encode())
            h.update(p.read_bytes())
        return h.hexdigest()
    except OSError:
        return None


class ScoreCache:
    """Opt-in (--score-cache) memo of verifier verdicts, persisted to score_cache.json
    in the goal dir so --resume keeps it. Honest bookkeeping: every memoized row carries
    memo:true and grade_s 0.0, and wall totals report memo/fresh counts. Wall-clock
    timeouts (code 124) are NEVER memoized - that verdict is load-dependent; a
    deterministic CPU-cap kill (nonzero exit, not a wall timeout) IS memoized, which is
    the single biggest re-grade waste the throughput measurements found.
    A verifier that grades differently for identical workspaces (reads the clock,
    network, or randomness) must not use this flag - documented, and not our verifiers."""

    def __init__(self, path: Path):
        self.path = path
        self.hits = 0
        self.fresh = 0
        try:
            self.map = json.loads(path.read_text())
        except (OSError, ValueError):
            self.map = {}

    def lookup(self, key: str) -> dict | None:
        v = self.map.get(key)
        if v is not None and v.get("code") != 124:
            return {**v, "memo": True}
        return None

    def store(self, key: str, v: dict) -> None:
        self.map[key] = {k: v[k] for k in ("pass", "code", "score", "output")}
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.map))
        tmp.replace(self.path)


def _timed_verifier(goal: Goal, workspace: Path, cache: ScoreCache | None = None) -> tuple[dict, float]:
    """run_verifier + its own wall seconds. Rows carry ask_s/grade_s separately:
    a single wall_s is ambiguous under --grade-parallel (the wave's end was
    subtracted from each ask's start, inflating early branches)."""
    if cache is None:
        t = time.perf_counter()
        return run_verifier(goal, workspace), time.perf_counter() - t
    key = _grade_key(goal, workspace)
    if key is not None:
        hit = cache.lookup(key)
        if hit is not None:
            cache.hits += 1
            return hit, 0.0
    t = time.perf_counter()
    v = run_verifier(goal, workspace)
    dt = time.perf_counter() - t
    cache.fresh += 1
    if key is not None:
        cache.store(key, v)
    return v, dt


# ---------------------------------------------------------------- engine telemetry


PARK_RE = re.compile(r"conversation cache: (parked|restored|spilled) (\d+) tokens")


def count_cache_events(log_path: Path, start_offset: int) -> tuple[dict, int]:
    """Park/restore/spill counts for the lines written since start_offset.

    /metrics' conversation_cache.parks/restores counters under-count against the engine
    log (the live panel said parks 12 / restores 0 while the log had hundreds of each),
    so the loop's acceptance gate reads the log."""
    counts = {"parked": 0, "restored": 0, "spilled": 0, "tokens": {"parked": 0, "restored": 0, "spilled": 0}}
    if not log_path.exists():
        return counts, start_offset
    size = log_path.stat().st_size
    if size < start_offset:                 # rotated or truncated: start over
        start_offset = 0
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        f.seek(start_offset)
        for line in f:
            m = PARK_RE.search(line)
            if m:
                counts[m.group(1)] += 1
                counts["tokens"][m.group(1)] += int(m.group(2))
        end = f.tell()
    return counts, end


def totals(url: str) -> dict:
    """/metrics totals, the reuse ratio gate: docs/persistent-mode.md phase 1 wants
    reused/prompt above ~0.95, which is what proves the conversation was restored."""
    try:
        t = http_json(f"{url}/metrics", None, timeout=5).get("totals", {})
    except Exception:
        return {}
    return {"prompt_tokens": int(t.get("prompt_tokens", 0)), "reused": int(t.get("reused", 0))}


def ratio(before: dict, after: dict) -> float | None:
    if not before or not after:
        return None
    dp = after["prompt_tokens"] - before["prompt_tokens"]
    dr = after["reused"] - before["reused"]
    return None if dp <= 0 else round(dr / dp, 4)


def live_state(url: str) -> dict | None:
    """The serve layer's live section: {"state": idle|reading|generating|unloaded,
    "queued": n} (values from terminal/serve/server.py of the engine tree). None when the
    endpoint answers but reports no live section, or is unreachable: the loop treats
    "cannot see the etiquette" as "not blocked by it", so a bare /metrics never stalls it."""
    try:
        m = http_json(f"{url}/metrics", None, timeout=5).get("live")
    except Exception:
        return None
    return m if isinstance(m, dict) else None


# ---------------------------------------------------------------- transcript / resume


def transcript_path(goal: Goal) -> Path:
    return goal.dir / "transcript.jsonl"


def save_state(goal: Goal, convs: list[tuple[str, Conversation]], history: list[dict],
               rounds: list[float], branching: bool) -> None:
    with transcript_path(goal).open("w", encoding="utf-8") as f:
        if branching:
            rec = {"version": 2,
                   "branches": [{"id": bid, "messages": c.messages, "output_tokens": c.output_tokens}
                                for bid, c in convs],
                   "iterations": history, "rounds": rounds}
        else:
            rec = {"messages": convs[0][1].messages, "iterations": history}   # v1: phase-1 transcripts resume unchanged
        f.write(json.dumps(rec) + "\n")


def load_state(goal: Goal) -> tuple[list[tuple[str, Conversation]], list[dict], list[float]] | None:
    p = transcript_path(goal)
    if not p.exists():
        return None
    try:
        rec = json.loads(p.read_text(encoding="utf-8").strip().splitlines()[-1])
        if rec.get("version") == 2:
            convs = []
            for b in rec["branches"]:
                c = Conversation("", "")
                c.messages, c.output_tokens = b["messages"], int(b.get("output_tokens", 0))
                convs.append((b["id"], c))
            return convs, rec["iterations"], rec.get("rounds", [])
        conv = Conversation("", "")
        conv.messages = rec["messages"]
        return [("a", conv)], rec["iterations"], []
    except (json.JSONDecodeError, KeyError, IndexError):
        return None


# ---------------------------------------------------------------- the loop


def run(goal: Goal, url: str, iterations: int | None, wall_s: float | None, resume: bool,
        hold_file: Path, engine_log: Path | None, max_tokens: int, workspace: Path,
        sleep_s: float = 0.0, quiet: bool = False, branches: int = 1,
        yield_poll_s: float | None = None, grade_parallel: int = 1,
        pipeline: bool = False, score_cache: bool = False) -> dict:
    """One round = ask and grade every live branch. branches=1 keeps phase-1 semantics
    exactly: one conversation, same row keys, same workspace, v1 transcript. With N>1 the
    worst branch of the round is retired and the best forked to refill (docs phase 2:
    this needs --conversation-cache-slots >= N, and forks share their prefix so the
    engine restores it instead of re-prefilling). goal["branch"] tunes the search
    without touching the request contract: reseed_after replaces the worst with a
    FRESH seed-prompt conversation when the per-round best goes stale (night 1 proved
    fork-the-best becomes an echo chamber), nudge_after prepends an anti-anchoring
    line when a branch repeats its own score, diverse_retire breaks retirement ties
    by file similarity to the best. All default off: phase-1/2 runs are byte-stable.
    yield_poll_s waits out a busy engine between rounds: on this box the loop shares
    the standby with people."""
    def say(*a):
        if not quiet:
            print(*a, flush=True)

    width = max(1, int(branches))
    branching = width > 1
    workspace.mkdir(parents=True, exist_ok=True)

    def branch_ws(bid: str) -> Path:
        return workspace / bid if branching else workspace

    resumed = load_state(goal) if resume else None
    if resumed:
        convs, history, rounds = resumed
        prior, prior_rounds = len(history), len(rounds)
        say(f"resumed: {len(convs)} branch(es), {len(history)} iterations")
    else:
        convs = [(f"b{i}" if branching else "a", Conversation(goal.objective, goal.seed))
                 for i in range(width)]
        history, rounds, prior, prior_rounds = [], [], 0, 0

    budget = Budget(goal, iterations, wall_s)
    cache = ScoreCache(transcript_path(goal).parent / "score_cache.json") if score_cache else None
    if cache is not None:
        say(f"score cache: {len(cache.map)} verdicts loaded ({cache.path.name})")
    pass_iter = None
    existing_nums = [int(b[1:]) for b, _ in convs if b[1:].isdigit()]
    next_id = [max(existing_nums, default=-1) + 1]
    # branch-search bookkeeping (night-1 lessons, FINDINGS 19:07): birth round of each
    # seeded branch (fresh arms are protected while young), the reseed-ladder count
    # (per run - a resume exists to try something new, so the ladder restarts with it),
    # and per-branch score history for the anti-anchoring nudge.
    born: dict[str, int] = {}
    n_reseeded = 0
    branch_scores: dict[str, list] = {}
    asks: dict[str, int] = {}   # requests per branch, for the ticket floor

    branch_best: dict[str, tuple] = {}   # bid -> (passed, best score seen EVER)

    def remember(bid: str, row: dict) -> None:
        cand = (1 if row["pass"] else 0, row["score"] if row["score"] is not None else -1.0)
        cur = branch_best.get(bid)
        if cur is None or cand > cur:
            branch_best[bid] = cand

    def rank_key(bid: str, row: dict | None = None) -> tuple:
        # ALL-TIME, not this round's score: temp-1.0 resampling is volatile, and
        # night 2 retired the branch holding the run's best artifact (0.72) the
        # round after a couple of bad samples. The best artifact is the branch's
        # permanent record; a bad draw is noise.
        return branch_best.get(bid, (0, -1.0))

    meta_path = best_dir(goal) / "meta.json"
    try:
        _meta = json.loads(meta_path.read_text(encoding="utf-8"))
        best_score, best_passed = float(_meta["score"]), bool(_meta["pass"])
        best_branch = str(_meta.get("branch", "?"))
    except (OSError, KeyError, ValueError, TypeError):
        best_score, best_passed, best_branch = -1.0, False, "?"

    def archive_best(bid: str, row: dict, vout: str = "") -> None:
        """Persist the all-time-best artifact the moment it scores - night 2's 0.72
        existed for one round and was then overwritten and lost forever. The verifier
        OUTPUT travels with it: an elite reseed that gets the file but not the mismatch
        diff is half-fed (night-3 lesson)."""
        d = best_dir(goal)
        d.mkdir(parents=True, exist_ok=True)
        try:
            text = Path(row["wrote"]).read_text(encoding="utf-8")
        except (OSError, KeyError, TypeError):
            return
        (d / goal.target_file).write_text(text, encoding="utf-8")
        if vout:
            (d / "feedback.txt").write_text(vout[:8000], encoding="utf-8")
        (d / "meta.json").write_text(json.dumps(
            {"score": row["score"], "pass": row["pass"], "branch": bid,
             "round": row.get("round"), "i": row["i"], "at": int(time.time())}) + "\n",
            encoding="utf-8")

    for _r in history:
        if "branch" in _r:
            remember(_r["branch"], _r)   # a resume keeps the all-time records

    def fork(src_bid: str) -> str:
        src = next(c for b, c in convs if b == src_bid)
        if src.prompt_tokens() > budget.context_ceiling:
            # a clone of an over-ceiling conversation is born dead: the next
            # round's ceiling check insta-drops it (night-10 arm W: b9->b10
            # fork chain emptied the live list this way). Refuse the fork and
            # reseed instead - the lineage's record survives in branch_best.
            say(f"branch: fork from {src_bid} refused (parent over context "
                f"ceiling) - reseeded fresh instead")
            return seed_branch(elitist=True)
        nid = f"b{next_id[0]}"
        next_id[0] += 1
        convs.append((nid, src.clone()))
        if src_bid in branch_best:
            branch_best[nid] = branch_best[src_bid]   # same permanent record, fresh draw
        return nid

    def seed_branch(elitist: bool = False) -> str:
        """A reseed: a NEW conversation from the seed prompt only - no history, no
        workspace - so a plateau can inject hypotheses the lineages never carried.
        Re-sampling inside an anchored conversation cannot re-hypothesize: that was
        night-1's echo chamber (0.60 five rounds running). An ELITIST reseed instead
        starts from the archived best artifact: same cold start, but its first words
        are "here is the best so far - now break its assumptions"."""
        nid = f"b{next_id[0]}"
        next_id[0] += 1
        conv = Conversation(goal.objective, goal.seed)
        if elitist and goal.target_file:
            try:
                text = (best_dir(goal) / goal.target_file).read_text(encoding="utf-8")
            except OSError:
                text = None
            if text is not None:
                fb = ""
                try:
                    fb = (best_dir(goal) / "feedback.txt").read_text(encoding="utf-8")[:4000]
                except OSError:
                    pass
                conv.feedback(f"Best artifact so far (branch {best_branch}, "
                              f"score {best_score}):\n```\n{text}```\n"
                              + (f"What the verifier said about this file:\n{fb}\n" if fb else "")
                              + "Start from this file, "
                              "but the search has stalled at this score: re-derive the rule "
                              "from the verifier feedback and change the hypothesis itself, "
                              "not the details. Reply with exactly one fenced block "
                              "containing the whole file, and nothing else.")
        convs.append((nid, conv))
        born[nid] = len(rounds)
        return nid

    if goal.min_iterations > budget.max_iterations:
        say(f"note: min_iterations {goal.min_iterations} exceeds the iteration budget "
            f"{budget.max_iterations}; the budget wins")
    offset = engine_log.stat().st_size if engine_log and engine_log.exists() else 0
    box0 = totals(url)
    say(f"goal: {goal.objective[:100]}")
    say(f"target {goal.target_file or '(none)'}  verifier {' '.join(goal.verifier['cmd'])}"
        + (f"  branches {width}" if branching else ""))

    reason = "unknown"
    while True:
        if hold_file and hold_file.exists():
            say(f"stop: maintenance hold {hold_file} - qwen-swap owns this GPU")
            reason = "hold"
            break
        reason = budget.stop_reason()
        if reason:
            say(f"stop: budget - {reason}")
            break
        if yield_poll_s:
            yield_reason = None
            while True:
                st = live_state(url)
                if st is None:            # no live section: can't read the etiquette, don't stall on it
                    break
                state, queued = st.get("state"), int(st.get("queued") or 0)
                if state == "idle" and queued == 0:
                    break
                why = {"reading": "engine reading a prompt", "generating": "engine generating",
                       "unloaded": "engine unloaded (a swap is running)"}.get(
                           state, f"{queued} request(s) queued ahead")
                yield_reason = budget.stop_reason()
                if yield_reason:
                    break
                say(f"yield: {why} - waiting {yield_poll_s}s")
                time.sleep(yield_poll_s)
            if yield_reason:
                reason = yield_reason
                say(f"stop: budget while yielding - {reason}")
                break

        round_rows, dropped, context_stop = [], [], False
        pending = []   # (bid, conv, ws_b, wrote, t0, ask_i, ask_s[, fut]) for the grade phase
        grade_pool = None
        if pipeline:
            # throughput probe (2026-12-20 pre-registration): grading for a
            # branch starts the moment ITS ask returns; the next branch is
            # asked without waiting for any grading. All of the round's grades
            # still complete before rows/feedback/branch-control run, so
            # decisions are identical to non-pipelined - only timing moves.
            from concurrent.futures import ThreadPoolExecutor
            grade_pool = ThreadPoolExecutor(max_workers=max(1, grade_parallel))
        for bid, conv in list(convs):
            if conv.prompt_tokens() > budget.context_ceiling:
                if len(convs) > 1:
                    say(f"branch {bid}: ~{conv.prompt_tokens()} tokens past context_ceiling - dropped")
                    dropped.append(bid)
                    continue
                say(f"stop: conversation ~{conv.prompt_tokens()} tokens past context_ceiling")
                context_stop = True
                break
            t0 = time.time()
            # branch mode with goal "sampling": temperature > 0 and a per-branch,
            # per-round seed - without them --deterministic + greedy defaults make
            # every branch byte-identical (measured 2026-12-17 16:45)
            if branching:
                temp = float(goal.sampling.get("temperature", 0.0))
                seed = 1000 + int(bid[1:]) + 13 * (len(rounds) + 1)
            else:
                temp, seed = 0.0, None
            reply = conv.ask(url, goal.model, max_tokens, temperature=temp, seed=seed)
            budget.iterations += 1
            asks[bid] = asks.get(bid, 0) + 1
            ws_b = branch_ws(bid)
            wrote = None
            if goal.target_file:
                block = fenced_block(reply)
                if block is None:
                    conv.feedback("No fenced block. Reply with exactly one fenced block "
                                  "containing the whole file, then nothing else.")
                else:
                    wrote = ws_b / goal.target_file
                    wrote.parent.mkdir(parents=True, exist_ok=True)
                    wrote.write_text(block, encoding="utf-8")
            ask_s = round(time.time() - t0, 1)
            fut = None
            if pipeline and (wrote is not None or not goal.target_file):
                fut = grade_pool.submit(_timed_verifier, goal, ws_b, cache)
            pending.append((bid, conv, ws_b, wrote, t0, budget.iterations, ask_s, fut))

        # grade phase: generation is done; grading is a pure subprocess per branch,
        # so with grade_parallel>1 all branches grade concurrently (the ask phase
        # stays sequential - one engine conversation cache per conversation).
        # grade_parallel==1 grades inline in branch order: byte-identical legacy.
        # Under --pipeline the submits already happened per ask; nothing to do here
        # but drain the futures below.
        graded = {}
        if not pipeline and len(pending) > 1 and grade_parallel > 1:
            from concurrent.futures import ThreadPoolExecutor
            todo = [(b, ws) for b, _c, ws, w, _t, _ai, _ask, _f in pending
                    if w is not None or not goal.target_file]
            with ThreadPoolExecutor(max_workers=grade_parallel) as ex:
                # timed per branch: grade_s is this branch's own subprocess
                # RUN time only; queue wait for a grade slot appears nowhere
                # in the row (it shows up in the monitor's verifier phase).
                for (b, _ws), (v, gt) in zip(
                        todo, ex.map(
                            lambda bw: _timed_verifier(goal, bw[1], cache), todo)):
                    graded[b] = (v, gt)
        pend2 = []
        for bid, conv, ws_b, wrote, t0, ask_i, ask_s, fut in pending:
            if wrote is None and goal.target_file:
                v, grade_s = None, 0.0
            elif pipeline:
                v, grade_s = fut.result() if fut is not None else (None, 0.0)
            else:
                if grade_parallel > 1:
                    v, grade_s = graded[bid]
                else:
                    v, grade_s = _timed_verifier(goal, ws_b, cache)
            pend2.append((bid, conv, wrote, t0, v, ask_i, ask_s, grade_s))
        if grade_pool is not None:
            grade_pool.shutdown(wait=True)

        for bid, conv, wrote, t0, v, ask_i, ask_s, grade_s in pend2:
            row = {"i": ask_i, "pass": bool(v and v["pass"]),
                   "score": v["score"] if v else None, "code": v["code"] if v else None,
                   "wrote": str(wrote) if wrote else None,
                   "wall_s": round(ask_s + grade_s, 1), "ask_s": ask_s,
                   "grade_s": round(grade_s, 1),
                   "reuse": (round(conv.last["cache_n"] / conv.last["prompt_total"], 4)
                             if conv.last.get("prompt_total") else None),
                   "prompt_n": conv.last.get("prompt_n"), "cache_n": conv.last.get("cache_n"),
                   "prompt_total": conv.last.get("prompt_total")}
            if cache is not None:
                row["memo"] = bool(v and v.get("memo"))
            if branching:
                row["branch"] = bid
                row["round"] = len(rounds) + 1
            history.append(row)
            round_rows.append(row)
            if branching:
                branch_scores.setdefault(bid, []).append(row["score"])
            remember(bid, row)
            if v is not None and goal.target_file and row["wrote"]:
                s = row["score"] if row["score"] is not None else -1.0
                if (row["pass"] and not best_passed) or s > best_score:
                    best_passed = best_passed or row["pass"]
                    best_score = max(best_score, s)
                    best_branch = bid
                    archive_best(bid, row, v["output"] if v.get("output") else "")
            if v and not row["pass"]:
                nudge = ""
                if branching and goal.nudge_after and row["score"] is not None:
                    streak = 1
                    for s in reversed(branch_scores[bid][:-1]):
                        if s == row["score"]:
                            streak += 1
                        else:
                            break
                    if streak >= goal.nudge_after:
                        nudge = (f"This hypothesis has scored {row['score']} for {streak} "
                                 "rounds in a row - the mismatch lines repeat because the rule "
                                 "is wrong, not the details. Re-read the want/got output line "
                                 "by line and try a fundamentally different rule.\n")
                conv.feedback(nudge + f"Verifier exit {v['code']}. Output:\n{v['output'][:4000]}\n"
                              "Fix the file and reply with the whole file in one fenced block.")
            elif row["pass"]:
                # These turns exist to measure cache reuse on a conversation that has already
                # converged, which is the steady state of a long-lived goal, not extra work.
                conv.feedback("The verifier passed. Reply with the same whole file in one fenced "
                              "block, changed only if you spot a real violation of the brief.")

        if context_stop:
            reason = "context"
            break

        if engine_log:
            ev, offset = count_cache_events(engine_log, offset)
        else:
            ev = {"parked": 0, "restored": 0, "spilled": 0}
        for row in round_rows:
            row["cache"] = {k: ev[k] for k in ("parked", "restored", "spilled")}
            say(f"  {row['i']:2d} {'PASS' if row['pass'] else 'fail':4s} "
                f"score {row['score']} reuse {row['reuse']} cache {row['cache']} in {row['wall_s']}s"
                + (f" [{row['branch']}]" if branching else ""))

        budget.output_tokens = sum(c.output_tokens for _, c in convs)
        if branching:
            by_id = {row["branch"]: row for row in round_rows}
            scored = [row["score"] for row in round_rows if row["score"] is not None]
            if scored:
                rounds.append(max(scored))
            for bid in dropped:
                convs[:] = [(b, c) for b, c in convs if b != bid]
            if branching and not convs:
                # every live branch was past the context ceiling: without a
                # guard the ask loop just spins on an empty list until the
                # wall clock ends the run (night-10 arm W zombie, 0% CPU for
                # an hour). Stop cleanly and say so.
                say("stop: every branch past context_ceiling - no live "
                    "branch can continue")
                context_stop = True
            while len(convs) < width and round_rows:
                best = max(convs, key=lambda bc: rank_key(bc[0], by_id.get(bc[0])))
                fork(best[0])
            if len(convs) == width and round_rows:
                ranked = sorted(convs, key=lambda bc: rank_key(bc[0], by_id.get(bc[0])))
                best = ranked[-1]

                # eviction candidates: not the best, not young (exploitation would eat
                # a fresh hypothesis on its first cold score and undo the whole point
                # of reseeding), and a seeded arm that has not yet collected its
                # ticket_floor asks is unretirable - an unlucky draw is not evidence
                def protected(bid: str) -> bool:
                    if len(rounds) - born.get(bid, 0) <= goal.reseed_after:
                        return True
                    return bid in born and asks.get(bid, 0) < goal.ticket_floor

                cands = [bc for bc in ranked if bc is not best and not protected(bc[0])]
                if cands and goal.diverse_retire:
                    wkey = rank_key(cands[0][0], by_id.get(cands[0][0]))
                    tied = [bc for bc in cands if rank_key(bc[0], by_id.get(bc[0])) == wkey]
                    if len(tied) > 1:
                        # keep the odd one out: retire the clone that reads most like
                        # the best branch's file - that is what an echo chamber looks
                        # like in the workspace before the scores even agree
                        cands = [max(tied, key=lambda bc: file_similarity(
                            (by_id.get(bc[0]) or {}).get("wrote"),
                            (by_id.get(best[0]) or {}).get("wrote")))] + cands[len(tied):]
                stale, want = stagnation(rounds[prior_rounds:], goal.reseed_after)
                # the ladder keeps firing while unbought tickets hold the plateau clock
                held = any(b in born and asks.get(b, 0) < goal.ticket_floor
                           for b, _ in convs)
                ladder_ok = (not goal.plateau_after or stale <= goal.plateau_after
                             or held)
                if cands and want > n_reseeded and ladder_ok:
                    worst = cands[0]
                    convs.remove(worst)
                    elitist = goal.elite_reseed and n_reseeded % 2 == 1
                    nid = seed_branch(elitist)
                    n_reseeded += 1
                    say(f"reseed({'elite' if elitist else 'fresh'}): retired {worst[0]}, "
                        f"seeded {nid} from the {'archived best (score ' + str(best_score) + ')' if elitist else 'seed prompt'}"
                        f" (best score stuck {stale} rounds)")
                elif cands and (rank_key(best[0], by_id.get(best[0]))
                                > rank_key(cands[0][0], by_id.get(cands[0][0]))):
                    worst = cands[0]
                    convs.remove(worst)
                    nid = fork(best[0])
                    say(f"branch: retired {worst[0]}, forked {best[0]} -> {nid}")
        save_state(goal, convs, history, rounds, branching)

        if any(row["pass"] for row in round_rows) and pass_iter is None:
            pass_iter = budget.iterations
        if pass_iter is not None and budget.iterations >= goal.min_iterations:
            reason = "verifier passed"      # stable: callers match on this string
            break
        # Only this run's scores: a resume exists to try something new (a changed verifier,
        # a new idea), so comparing against pre-resume scores stops it on the first turn.
        if goal.plateau_after and pass_iter is None:
            # A plateau of failures is a reason to stop; a plateau of passes is the converged
            # steady state min_iterations asks for, so it must not cut that measurement short.
            if branching:
                # stagnation, not the all-equal window: night 2's 0.64/0.68 oscillation
                # kept the window non-uniform and the plateau never fired
                stale_p, _ = stagnation(rounds[prior_rounds:], 0)
                unbought = [b for b, _ in convs if b in born
                            and asks.get(b, 0) < goal.ticket_floor]
                if stale_p > goal.plateau_after and unbought:
                    say(f"plateau held: fresh arm(s) {' '.join(unbought)} still under "
                        f"the ticket floor ({goal.ticket_floor} asks)")
                elif stale_p > goal.plateau_after:
                    say(f"stop: plateau - per-round best has not improved for {stale_p} rounds")
                    reason = "plateau"
                    break
            else:
                seq = [row["score"] for row in history[prior:] if row["score"] is not None]
                if len(seq) > goal.plateau_after:
                    window = seq[-(goal.plateau_after + 1):]
                    if len(set(window)) == 1:
                        say(f"stop: score stuck at {window[0]} for {goal.plateau_after} iterations")
                        reason = "plateau"
                        break
        if sleep_s:
            time.sleep(sleep_s)

    box1 = totals(url)
    box = {"before": box0, "after": box1, "reuse": ratio(box0, box1)}
    dp = box1.get("prompt_tokens", 0) - box0.get("prompt_tokens", 0)
    dr = box1.get("reused", 0) - box0.get("reused", 0)
    say(f"box totals over the run: prompt {dp} reused {dr} reuse {box['reuse']}"
        + ("" if box["reuse"] is not None else " (no /metrics endpoint: reuse unverifiable)"))
    if cache is not None:
        say(f"score cache: {cache.fresh} fresh / {cache.hits} memo (verdicts file {cache.path.name})")
    return {"reason": reason, "passed_at": pass_iter, "iterations": history,
            "output_tokens": sum(c.output_tokens for _, c in convs), "box": box}


SCHEMA_GOAL = {
    "objective": "One sentence: what the finished artifact must achieve, as judged by "
                 "the verifier - not as described by the model.",
    "prompt_file": "seed.md",
    "target_file": "answer.py",
    "verifier": {"cmd": ["REPLACED-AT-SCAFFOLD"], "timeout_s": 60},
    "budget": {"wall_s": 21600, "iterations": 100, "output_tokens": 500000,
               "context_tokens": 120000},
    "stop": {"plateau_after": 8},
    # optional keys, all default OFF (see docs/design.md for the evidence behind each):
    # "model": "model-name",
    # "sampling": {"temperature": 1.0},                 branch mode: per-branch per-round seeds
    # "branch": {"reseed_after": 2, "nudge_after": 2,   plateau re-hypothesizing ladder,
    #            "diverse_retire": true,                anti-echo-chamber tie-break,
    #            "elite_reseed": true,                  alternate arm starts from best/ archive
    #            "ticket_floor": 4},                    fresh arms get >= 4 asks guaranteed
}

SCHEMA_SEED = """Task: write answer.py so the verifier passes.

The verifier contract: exit 0 = pass; its stdout carries a "SCORE: <0..1>" line.
Reply with exactly one fenced block containing the whole file, and nothing else.
Every failure's full verifier output comes back as the next message: the diff is the
feedback channel, so make it teach - mismatches that reveal structure are worth more
than scores (see docs/design.md, the bench-order lesson).
"""

SCHEMA_VERIFY = """#!/usr/bin/env python3
\"\"\"Verifier template: grade the artifact in the current directory (the branch's
workspace). Print SCORE: <0..1>; exit 0 only when genuinely done.\"\"\"
import pathlib
import sys

text = pathlib.Path("answer.py").read_text() if pathlib.Path("answer.py").exists() else ""
# FAIL CLOSED until you replace this with real checks; prefer hidden/second inputs.
ok = False  # TODO: e.g. exec the artifact and assert on hidden inputs
print("SCORE: %.1f" % (1.0 if ok else 0.0))
sys.exit(0 if ok else 1)
"""


def scaffold(name: str, root: Path) -> int:
    d = root / "goals" / name
    if d.exists():
        print(f"refusing: {d} already exists")
        return 1
    (d / "checks").mkdir(parents=True)
    verify = d / "checks" / "verify.py"
    goal = dict(SCHEMA_GOAL)
    goal["verifier"] = {"cmd": ["python3", str(verify.resolve())], "timeout_s": 60}
    # absolute on purpose: relative verifier cmds resolve against each branch's
    # workspace, which silently re-points the grader (bench-order lesson, 2026-12-17)
    verify.write_text(SCHEMA_VERIFY, encoding="utf-8")
    (d / "seed.md").write_text(SCHEMA_SEED, encoding="utf-8")
    (d / "goal.json").write_text(json.dumps(goal, indent=2) + "\n", encoding="utf-8")
    print(f"scaffolded {d}: edit seed.md, replace the verifier TODO, then run")
    print(f"  persist.py --goal {d / 'goal.json'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", nargs="?", default="run", choices=("run", "scaffold"),
                    help="run (default) executes a goal; scaffold writes a starter goal tree")
    ap.add_argument("name", nargs="?", help="scaffold: goal name under ./goals/")
    ap.add_argument("--goal", type=Path, help="goals/<name>/goal.json (run mode)")
    ap.add_argument("--url", default="http://127.0.0.1:8096",
                    help="OpenAI-compatible endpoint (default the origin box's standby engine)")
    ap.add_argument("--iterations", type=int, help="override the goal's iteration budget")
    ap.add_argument("--wall-s", type=float, help="override the goal's wall-clock budget")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--resume", action="store_true", help="continue from transcript.jsonl")
    ap.add_argument("--min-iterations", type=int,
                    help="keep going after a pass, to measure cache reuse")
    ap.add_argument("--hold-file", type=Path,
                    help="refuse to iterate while this file exists (engine maintenance)")
    ap.add_argument("--branches", type=int, default=1,
                    help="best-of-N: N conversations per round, worst retired and best forked "
                         "each round; wants prompt-cache slots >= N on the engine")
    ap.add_argument("--grade-parallel", type=int, default=1,
                    help="grade this many branches concurrently (1 = legacy inline grading)")
    ap.add_argument("--pipeline", action="store_true",
                    help="with --grade-parallel: start each branch's grading the moment its "
                         "ask returns; the next branch is asked without waiting for any "
                         "grading (rows/decisions still round-synchronized; probe-gated)")
    ap.add_argument("--yield-poll-s", type=float, default=20.0,
                    help="between rounds, wait while the engine is busy or requests are queued "
                         "in front (0 disables); no-op without /metrics live.state")
    ap.add_argument("--engine-log", type=Path,
                    help="optional engine log to count conversation-cache events per round")
    ap.add_argument("--workspace", type=Path, help="default goals/<name>/workspace")
    ap.add_argument("--score-cache", action="store_true",
                    help="memoize verifier verdicts for byte-identical verifier-visible "
                         "workspaces (opt-in; deterministic verifiers only; rows carry "
                         "memo:true and the run reports fresh/memo counts)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    if a.command == "scaffold":
        if not a.name:
            ap.error("scaffold needs a goal name")
        return scaffold(a.name, Path.cwd())

    if not a.goal:
        ap.error("--goal is required in run mode")
    gp = a.goal if a.goal.is_absolute() else Path.cwd() / a.goal
    goal = Goal(gp, json.loads(gp.read_text(encoding="utf-8")))
    ws = a.workspace or (goal.dir / "workspace")
    print("argv: " + " ".join(sys.argv), flush=True)  # reproducible invocation record
    r = run(goal, a.url.rstrip("/"), a.iterations, a.wall_s, a.resume, a.hold_file,
            a.engine_log, a.max_tokens, ws, quiet=a.quiet, branches=a.branches,
            yield_poll_s=a.yield_poll_s or None, grade_parallel=a.grade_parallel,
            pipeline=a.pipeline, score_cache=a.score_cache)
    return 0 if r["reason"] == "verifier passed" else 1


if __name__ == "__main__":
    sys.exit(main())
