"""Tests for scripts/persist.py, the persistent-mode loop in docs/persistent-mode.md.

No GPU and no engine: the conversation goes to a canned OpenAI-shaped server on
127.0.0.1 and the verifier is a throwaway script, so the loop's own logic - budgets,
stop conditions, fence extraction, verifier contract, resume, and the telemetry math -
is what is under test.
"""
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import unittest

spec = importlib.util.spec_from_file_location(
    "persist", Path(__file__).resolve().parents[1] / "persist.py")
persist = importlib.util.module_from_spec(spec)
spec.loader.exec_module(persist)

VERIFY = """\
import pathlib, sys
t = pathlib.Path("answer.py")
ok = t.exists() and "PASS" in t.read_text()
print("SCORE: %.1f" % (1.0 if ok else 0.0))
sys.exit(0 if ok else 1)
"""

CACHE_LOG_LINES = (
    "strata serve: conversation cache: parked 222 tokens in 113.0 ms; parked=4 bytes=6126818444 evictions=5\n"
    "strata serve: conversation cache: spilled 127532 tokens to the SSD tier (evicted from RAM, "
    "written in the background) in 4871.6 ms; on SSD 4, 4666 MiB\n"
    "strata serve: conversation cache: restored 163989 tokens (live) in 1529.7 ms; parked=4 bytes=7667837468\n"
    "[strata] done: 245 tokens in 3 s (107.3 tok/s) (stop, cancel=False)\n"
)


class FakeServe:
    """Chat + metrics endpoints. replies cycles; the code block on the last reply is the
    one that makes the verifier pass. live: dict or callable served under /metrics["live"],
    exactly like the serve layer's state section."""

    def __init__(self, replies, log_path=None, live=None, delay_s: float = 0.0):
        self.replies = list(replies)
        self.calls = 0
        self.delay_s = delay_s
        self.seen = []
        self.log_path = log_path
        self.live = live
        self.totals = {"prompt_tokens": 1000, "reused": 950}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj):
                body = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/metrics":
                    obj = {"totals": outer.totals}
                    if outer.live is not None:
                        obj["live"] = outer.live() if callable(outer.live) else outer.live
                    self._send(obj)
                else:
                    self._send({})

            def do_POST(self):
                if outer.delay_s:
                    import time as _t
                    _t.sleep(outer.delay_s)
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n) or b"{}")
                outer.seen.append(body)
                reply = outer.replies[min(outer.calls, len(outer.replies) - 1)]
                outer.calls += 1
                if outer.log_path is not None:      # the engine parks/restores as it serves
                    with outer.log_path.open("a", encoding="utf-8") as f:
                        f.write(CACHE_LOG_LINES)
                outer.totals = {"prompt_tokens": outer.totals["prompt_tokens"] + 500,
                                "reused": outer.totals["reused"] + 480}
                self._send({"choices": [{"message": {"content": reply}}],
                            "usage": {"completion_tokens": 40, "prompt_tokens": 500,
                                      "prompt_tokens_details": {"cached_tokens": 480}},
                            # real Strata units: prompt_n is only what was prefilled, so
                            # 500 prompt tokens = 20 prefilled + 480 skipped from cache
                            "timings": {"prompt_n": 20, "cache_n": 480,
                                        "predicted_per_second": 118.0}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class LoopHarness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.goal_dir = self.root / "goals" / "t"
        self.goal_dir.mkdir(parents=True)
        (self.goal_dir / "seed.md").write_text("Write answer.py so the verifier passes.\n")
        self.workspace = self.root / "ws"
        self.workspace.mkdir()
        (self.workspace / "verify.py").write_text(VERIFY)
        self.hold = self.root / "hold"

    def goal(self, **over):
        data = {"objective": "Make the verifier pass.",
                "target_file": "answer.py",
                "verifier": {"cmd": ["python3", str(self.workspace / "verify.py")]},
                "budget": {"wall_s": 300, "iterations": 6, "output_tokens": 100000,
                           "context_tokens": 100000},
                "stop": {"plateau_after": 2}}
        data.update(over)
        p = self.goal_dir / "goal.json"
        p.write_text(json.dumps(data))
        return persist.Goal(p, json.loads(p.read_text()))


class UnitTests(LoopHarness):
    def test_fenced_block_takes_the_largest(self):
        text = "note\n```py\nx = 1\n```\nfull file:\n```python\n" + "y = 2\n" * 20 + "```"
        self.assertEqual(persist.fenced_block(text).count("y = 2"), 20)

    def test_fenced_block_none(self):
        self.assertIsNone(persist.fenced_block("no code here"))

    def test_verifier_contract_pass_and_score(self):
        g = self.goal()
        (self.workspace / "answer.py").write_text("# PASS\n")
        r = persist.run_verifier(g, self.workspace)
        self.assertTrue(r["pass"])
        self.assertEqual(r["score"], 1.0)

    def test_verifier_contract_fail(self):
        g = self.goal()
        (self.workspace / "answer.py").write_text("print(1)\n")
        r = persist.run_verifier(g, self.workspace)
        self.assertFalse(r["pass"])
        self.assertEqual(r["score"], 0.0)

    def test_verifier_timeout_is_a_failure_not_a_crash(self):
        g = self.goal(verifier={"cmd": ["python3", "-c", "import time; time.sleep(5)"]})
        r = persist.run_verifier(g, self.workspace, timeout=0.3)
        self.assertFalse(r["pass"])
        self.assertEqual(r["code"], 124)

    def test_goal_can_widen_the_verifier_timeout(self):
        # the tune-sweep bench stage needs minutes of engine time; the timeout has to be
        # settable per goal without changing the loop's default
        g = self.goal(verifier={"cmd": ["python3", "-c", "import time; time.sleep(5)"],
                                "timeout_s": 0.4})
        r = persist.run_verifier(g, self.workspace)
        self.assertEqual(r["code"], 124)          # the goal's 0.4 s won, not the default 600

    def test_cache_events_parsed_from_real_log_lines(self):
        log = self.root / "strata.log"
        log.write_text(CACHE_LOG_LINES)
        ev, end = persist.count_cache_events(log, 0)
        self.assertEqual(ev["parked"], 1)
        self.assertEqual(ev["restored"], 1)
        self.assertEqual(ev["spilled"], 1)
        self.assertEqual(ev["tokens"]["restored"], 163989)
        with log.open("a") as f:
            f.write("strata serve: conversation cache: parked 5 tokens in 1 ms; parked=4 bytes=1 evictions=0\n")
        ev2, _ = persist.count_cache_events(log, end)
        self.assertEqual((ev2["parked"], ev2["restored"]), (1, 0))   # only the new line

    def test_cache_events_after_truncation_restarts(self):
        log = self.root / "strata.log"
        log.write_text(CACHE_LOG_LINES)
        self.assertEqual(persist.count_cache_events(log, 10 ** 9)[0]["parked"], 1)

    def test_cache_events_missing_log_is_not_an_error(self):
        ev, off = persist.count_cache_events(self.root / "nope.log", 0)
        self.assertEqual(ev["restored"], 0)
        self.assertEqual(off, 0)

    def test_reuse_ratio_uses_the_deltas(self):
        self.assertEqual(persist.ratio({"prompt_tokens": 1000, "reused": 900},
                                       {"prompt_tokens": 2000, "reused": 1860}), 0.96)
        self.assertIsNone(persist.ratio({}, {"prompt_tokens": 1, "reused": 1}))
        self.assertIsNone(persist.ratio({"prompt_tokens": 5, "reused": 5},
                                        {"prompt_tokens": 5, "reused": 5}))

    def test_budget_stops_on_each_axis(self):
        g = self.goal()
        b = persist.Budget(g, 3, 300)
        b.iterations = 3
        self.assertIn("iterations", b.stop_reason())
        b = persist.Budget(g, None, None)
        b.output_tokens = 10 ** 9
        self.assertIn("output tokens", b.stop_reason())
        g2 = self.goal(budget={"wall_s": 0})
        self.assertIn("wall clock", persist.Budget(g2, None, None).stop_reason())

    def test_totals_survive_a_dead_endpoint(self):
        self.assertEqual(persist.totals("http://127.0.0.1:1"), {})

    def test_live_state_reads_the_section_or_none(self):
        srv = FakeServe(["x"], live={"state": "generating", "queued": 2})
        self.addCleanup(srv.close)
        self.assertEqual(persist.live_state(srv.url)["state"], "generating")
        bare = FakeServe(["x"])                       # metrics without a live section
        self.addCleanup(bare.close)
        self.assertIsNone(persist.live_state(bare.url))
        self.assertIsNone(persist.live_state("http://127.0.0.1:1"))   # dead endpoint, no crash

    def test_clone_shares_the_prefix_but_not_the_future(self):
        c = persist.Conversation("obj", "seed")
        c.messages.append({"role": "assistant", "content": "one"})
        c.output_tokens = 40
        d = c.clone()
        d.messages.append({"role": "user", "content": "two"})
        d.output_tokens = 90
        self.assertEqual(c.messages[-1]["content"], "one")   # original untouched
        self.assertEqual(d.messages[:len(c.messages)], c.messages)
        self.assertEqual((c.output_tokens, d.output_tokens), (40, 90))


class YieldTests(LoopHarness):
    """--yield-poll-s is the shared-engine etiquette: wait while live.state is busy or
    requests are queued ahead, never stall when the endpoint reports no live section."""

    def test_yield_waits_until_idle_then_asks_once(self):
        states = [{"state": "generating", "queued": 0},
                  {"state": "idle", "queued": 3},        # queued ahead still means wait
                  {"state": "idle", "queued": 0}]
        seen = {"n": 0}

        def live():                                       # /metrics is polled by totals too: clamp, don't exhaust
            s = states[min(seen["n"], len(states) - 1)]
            seen["n"] += 1
            return s

        srv = FakeServe(["```python\n# PASS\n```"], live=live)
        self.addCleanup(srv.close)
        r = persist.run(self.goal(), srv.url, None, 300, False, self.hold, None, 200,
                        self.workspace, quiet=True, yield_poll_s=0.01)
        self.assertEqual(r["reason"], "verifier passed")
        self.assertEqual(srv.calls, 1)
        self.assertGreaterEqual(seen["n"], 3)             # waited through busy and queued before asking

    def test_yield_never_stalls_when_live_is_absent(self):
        srv = FakeServe(["```python\n# PASS\n```"])          # metrics with no live section
        self.addCleanup(srv.close)
        r = persist.run(self.goal(), srv.url, None, 300, False, self.hold, None, 200,
                        self.workspace, quiet=True, yield_poll_s=0.01)
        self.assertEqual(r["reason"], "verifier passed")
        self.assertEqual(srv.calls, 1)

    def test_yield_honours_the_wall_clock_budget_while_waiting(self):
        srv = FakeServe(["```python\n# PASS\n```"], live={"state": "generating", "queued": 0})
        self.addCleanup(srv.close)
        r = persist.run(self.goal(), srv.url, None, 0.05, False, self.hold, None, 200,
                        self.workspace, quiet=True, yield_poll_s=0.01)
        self.assertIn("wall clock", r["reason"])
        self.assertEqual(srv.calls, 0)


class BranchTests(LoopHarness):
    """--branches N: one round asks and grades N conversations, the worst is retired and
    the best forked, and a fork keeps the shared prefix (that is the whole point: the
    engine restores the prefix instead of re-prefilling it)."""

    def goal_narrow(self, **over):
        # a verifier that scores the answer's content, so branches can be ranked apart
        (self.workspace / "grade.py").write_text(
            "import pathlib, sys\n"
            "t = pathlib.Path('answer.py').read_text() if pathlib.Path('answer.py').exists() else ''\n"
            "s = 1.0 if 'WIN' in t else (0.5 if 'MID' in t else 0.0)\n"
            "print('SCORE: %.1f' % s)\nsys.exit(0 if s == 1.0 else 1)\n")
        data = {"objective": "Make answer.py contain WIN.",
                "target_file": "answer.py",
                "verifier": {"cmd": ["python3", str(self.workspace / "grade.py")]},
                "budget": {"wall_s": 300, "iterations": 12, "output_tokens": 100000,
                           "context_tokens": 100000},
                "stop": {"plateau_after": 0}}
        data.update(over)
        p = self.goal_dir / "goal.json"
        p.write_text(json.dumps(data))
        return persist.Goal(p, json.loads(p.read_text()))

    def run_branches(self, replies, branches, goal=None, iterations=None):
        srv = FakeServe(replies)
        self.addCleanup(srv.close)
        r = persist.run(goal or self.goal_narrow(), srv.url, iterations, 300, False,
                        self.hold, None, 200, self.workspace, quiet=True, branches=branches)
        return r, srv

    def test_round_asks_every_branch_once(self):
        # all three branches reply the same losing file: one round of 3 asks, then the
        # budget (not a fork, scores are tied) ends it
        r, srv = self.run_branches(["```python\nlose\n```"], 3, iterations=3)
        self.assertEqual(srv.calls, 3)
        self.assertEqual({h["branch"] for h in r["iterations"]}, {"b0", "b1", "b2"})
        self.assertTrue(all(h["round"] == 1 for h in r["iterations"]))

    def test_grade_parallel_same_rows_different_wall(self):
        # grade_parallel must not change WHICH rows are produced or their order -
        # only overlap the subprocess grading. A sleeping verifier makes the
        # overlap visible in the round's total wall time.
        (self.workspace / "slow.py").write_text(
            "import time, pathlib, sys\n"
            "time.sleep(3)\n"
            "t = pathlib.Path('answer.py').read_text() if pathlib.Path('answer.py').exists() else ''\n"
            "s = 1.0 if 'WIN' in t else 0.0\n"
            "print('SCORE: %.1f' % s)\nsys.exit(0 if s == 1.0 else 1)\n")
        g = self.goal_narrow(verifier={"cmd": ["python3", str(self.workspace / "slow.py")]})
        replies = ["```python\nWIN\n```", "```python\nlose\n```", "```python\nlose\n```"]
        srv = FakeServe(replies)
        self.addCleanup(srv.close)
        import time as _t
        t0 = _t.perf_counter()
        r1 = persist.run(g, srv.url, 3, 300, False, self.hold, None, 200,
                         self.workspace, quiet=True, branches=3)
        w1 = _t.perf_counter() - t0
        srv2 = FakeServe(replies)
        self.addCleanup(srv2.close)
        t0 = _t.perf_counter()
        r2 = persist.run(g, srv2.url, 3, 300, False, self.hold, None, 200,
                         self.workspace, quiet=True, branches=3, grade_parallel=3)
        w2 = _t.perf_counter() - t0
        key = lambda rows: [(h["branch"], h["round"], h["score"], h["pass"])
                            for h in rows]
        self.assertEqual(key(r1["iterations"]), key(r2["iterations"]))
        self.assertLess(w2, w1 * 0.85)   # 3x 3 s of grading -> ~one 3 s wave

    def test_grade_parallel_per_ask_stamps_and_split_timings(self):
        # correction 23 (c): every row carries ITS OWN ask index (not the
        # end-of-round count), and ask_s/grade_s separately (wall_s kept as
        # their sum for continuity; pre-fix runs keep the old stamps).
        (self.workspace / "slow2.py").write_text(
            "import time, pathlib, sys\n"
            "time.sleep(1)\n"
            "t = pathlib.Path('answer.py').read_text() if pathlib.Path('answer.py').exists() else ''\n"
            "s = 1.0 if 'WIN' in t else 0.0\n"
            "print('SCORE: %.1f' % s)\nsys.exit(0 if s == 1.0 else 1)\n")
        g = self.goal_narrow(verifier={"cmd": ["python3", str(self.workspace / "slow2.py")]})
        replies = ["```python\nWIN\n```", "```python\nlose\n```", "```python\nlose\n```"] * 2
        for gp in (1, 3):
            srv = FakeServe(replies)
            self.addCleanup(srv.close)
            r = persist.run(g, srv.url, 3, 300, False, self.hold, None, 200,
                            self.workspace, quiet=True, branches=3, grade_parallel=gp)
            rows = r["iterations"]
            self.assertEqual([h["i"] for h in rows], [1, 2, 3])
            for h in rows:
                self.assertGreaterEqual(h["ask_s"], 0.0)
                self.assertGreaterEqual(h["grade_s"], 1.0)   # the 1 s sleep, seen per row
                self.assertAlmostEqual(h["wall_s"], h["ask_s"] + h["grade_s"], delta=0.3)

    def test_pipeline_same_rows_and_overlap(self):
        # throughput probe correctness gate (pre-registered 2026-12-20): with
        # --pipeline, rows are SCORE-IDENTICAL to the non-pipelined run (same
        # i stamps, same branch decisions) and each branch is graded EXACTLY
        # ONCE; with slow asks and serial (gp1) slow grading, the pipeline
        # hides the whole grading tail inside the ask phase (measurable win).
        counter = self.workspace / "grades.txt"
        (self.workspace / "slow3.py").write_text(
            "import time, pathlib, sys\n"
            "with open(%r, 'a') as f: f.write('g\\n')\n"
            "time.sleep(1.0)\n"
            "t = pathlib.Path('answer.py').read_text() if pathlib.Path('answer.py').exists() else ''\n"
            "s = 1.0 if 'WIN' in t else 0.0\n"
            "print('SCORE: %%.1f' % s)\nsys.exit(0 if s == 1.0 else 1)\n" % str(counter))
        g = self.goal_narrow(verifier={"cmd": ["python3", str(self.workspace / "slow3.py")]})
        replies = ["```python\nWIN\n```", "```python\nlose\n```", "```python\nlose\n```"]
        key = lambda rows: [(h["i"], h["branch"], h["round"], h["score"], h["pass"])
                            for h in rows]
        runs = {}
        for gp in (1, 3):
            for pip in (False, True):
                counter.write_text("")
                srv = FakeServe(replies * 2, delay_s=1.5)
                self.addCleanup(srv.close)
                import time as _t
                t0 = _t.perf_counter()
                r = persist.run(g, srv.url, 3, 300, False, self.hold, None, 200,
                                self.workspace, quiet=True, branches=3,
                                grade_parallel=gp, pipeline=pip)
                runs[(gp, pip)] = (r, _t.perf_counter() - t0)
                self.assertEqual(counter.read_text().count("g"), 3)  # graded exactly once
        for gp in (1, 3):   # identical rows pipelined vs not, at both gp settings
            self.assertEqual(key(runs[(gp, False)][0]["iterations"]),
                             key(runs[(gp, True)][0]["iterations"]))
        w1, w2 = runs[(1, False)][1], runs[(1, True)][1]
        self.assertLess(w2, w1 * 0.85)  # 4.5 s of asks hide 3.0 s of serial grading

    def test_best_of_n_retires_the_worst_and_forks_the_best(self):
        # round 1: b0 wins (WIN), b1 mid, b2 loses. best strictly beats worst, so b2 is
        # retired and b0 forked to keep width 3. min_iterations keeps the loop alive past
        # the pass to observe exactly that.
        g = self.goal_narrow(stop={"plateau_after": 0, "min_iterations": 6})
        replies = ["```python\nWIN\n```", "```python\nMID\n```", "```python\nlose\n```",
                   "```python\nWIN\n```", "```python\nWIN\n```", "```python\nWIN\n```",
                   "```python\nWIN\n```"]
        r, srv = self.run_branches(replies, 3, goal=g, iterations=9)
        self.assertEqual(r["reason"], "verifier passed")
        ids = {h["branch"] for h in r["iterations"]}
        self.assertIn("b3", ids)                    # the fork exists and was asked
        self.assertNotIn("b2", {h["branch"] for h in r["iterations"] if h["round"] == 2})

    def test_branch_workspaces_are_isolated(self):
        r, srv = self.run_branches(["```python\nWIN\n```"], 2, iterations=2)
        for b in ("b0", "b1"):
            self.assertEqual((self.workspace / b / "answer.py").read_text().strip(), "WIN")

    def test_branching_transcript_is_v2_and_resumes(self):
        r, _ = self.run_branches(["```python\nMID\n```"], 2, iterations=2)
        rec = json.loads((self.goal_dir / "transcript.jsonl").read_text().strip().splitlines()[-1])
        self.assertEqual(rec["version"], 2)
        self.assertEqual(len(rec["branches"]), 2)
        self.assertEqual(rec["rounds"], [0.5])
        srv2 = FakeServe(["```python\nWIN\n```"])
        self.addCleanup(srv2.close)
        r2 = persist.run(self.goal_narrow(), srv2.url, 2, 300, True, self.hold, None, 200,
                         self.workspace, quiet=True, branches=2)
        self.assertEqual(r2["reason"], "verifier passed")   # both branches now write WIN
        self.assertEqual(len(r2["iterations"]), 4)          # 2 resumed + 2 new

    def test_branch_sampling_reaches_requests_and_differs_per_branch(self):
        # goal "sampling" applies to branch-mode requests only, and the per-branch
        # per-round seed keeps best-of-N from collapsing into N identical replies
        # (measured on the live --deterministic engine 2026-12-17)
        g = self.goal_narrow(sampling={"temperature": 1.0})
        srv = FakeServe(["```python\nWIN\n```"])
        self.addCleanup(srv.close)
        persist.run(g, srv.url, 2, 300, False, self.hold, None, 200, self.workspace,
                    quiet=True, branches=2)
        self.assertEqual([b.get("temperature") for b in srv.seen], [1.0, 1.0])
        self.assertEqual(len({b.get("seed") for b in srv.seen}), 2)
        self.assertTrue(all(b.get("seed") is not None for b in srv.seen))

    def test_single_mode_requests_stay_phase_1_identical(self):
        # no seed key at all, temperature stays the 0.0 the phase-1 contract used
        srv = FakeServe(["```python\nWIN\n```"])
        self.addCleanup(srv.close)
        persist.run(self.goal_narrow(sampling={"temperature": 1.0}), srv.url, None, 300,
                    False, self.hold, None, 200, self.workspace, quiet=True, branches=1)
        self.assertTrue(srv.seen)
        for b in srv.seen:
            self.assertNotIn("seed", b)
            self.assertEqual(b["temperature"], 0.0)

    def test_single_branch_stays_v1_and_unnamed(self):
        # the phase-1 contract: no branch/round keys, transcript has no version field
        r, srv = self.run_branches(["```python\nWIN\n```"], 1)
        self.assertEqual(r["reason"], "verifier passed")
        self.assertNotIn("branch", r["iterations"][0])
        rec = json.loads((self.goal_dir / "transcript.jsonl").read_text().strip())
        self.assertNotIn("version", rec)


    def test_stagnation_counts_stale_rounds_and_the_reseed_ladder(self):
        # (rounds since the running best improved, interventions the ladder calls for):
        # one fresh seed every reseed_after stale rounds, and any improvement resets
        self.assertEqual(persist.stagnation([0.48, 0.6, 0.6], 2), (1, 0))
        self.assertEqual(persist.stagnation([0.48, 0.6, 0.6, 0.6], 2), (2, 1))
        self.assertEqual(persist.stagnation([0.6, 0.6, 0.6, 0.6], 2), (3, 1))
        self.assertEqual(persist.stagnation([0.6, 0.6, 0.6, 0.6, 0.6], 2), (4, 2))
        self.assertEqual(persist.stagnation([0.5, 0.5, 0.7, 0.7], 2), (1, 0))
        self.assertEqual(persist.stagnation([0.6, 0.6, 0.6], 0), (2, 0))  # ladder off

    def test_reseed_replaces_the_worst_with_a_fresh_conversation_when_stuck(self):
        # night 1's shape: the per-round best sits at 0.5 (MID) forever. reseed_after 2
        # means a fresh seed-prompt conversation appears at the end of rounds 3 and 5
        # - the loop can no longer collapse into forks of one anchored belief
        g = self.goal_narrow(branch={"reseed_after": 2},
                             stop={"plateau_after": 0}, )
        r, srv = self.run_branches(["```python\nMID\n```"], 3, goal=g, iterations=15)
        self.assertTrue(r["reason"].startswith("iterations"))
        rows = r["iterations"]
        by_round = {}
        for h in rows:
            by_round.setdefault(h["branch"], set()).add(h["round"])
        self.assertEqual(by_round["b0"], {1, 2, 3})           # retired at end of round 3
        self.assertEqual(by_round["b3"], {4, 5})              # the first reseed, fresh
        self.assertNotIn("b4", by_round)                      # second reseed, never asked
        rec = json.loads((self.goal_dir / "transcript.jsonl").read_text().strip().splitlines()[-1])
        msgs = {b["id"]: b["messages"] for b in rec["branches"]}
        self.assertIn("b4", msgs)
        self.assertLess(len(msgs["b4"]), len(msgs["b3"]))     # b4 carries only the seed

    def test_fresh_seed_survives_its_first_cold_score(self):
        # the fresh branch (b3) scores 0.0 in round 4 while the plateau holds 0.5: without
        # the youth protection, exploit retires it immediately and reseeding changes nothing
        g = self.goal_narrow(branch={"reseed_after": 2}, stop={"plateau_after": 0})
        replies = (["```python\nMID\n```"] * 9 +       # rounds 1-3: all stuck at 0.5
                   ["```python\nMID\n```", "```python\nMID\n```", "```python\nlose\n```",
                    "```python\nMID\n```", "```python\nMID\n```", "```python\nMID\n```"])
        r, srv = self.run_branches(replies, 3, goal=g, iterations=15)
        by_round = {}
        for h in r["iterations"]:
            by_round.setdefault(h["branch"], set()).add(h["round"])
        self.assertEqual(by_round.get("b3"), {4, 5})   # protected despite scoring 0.0

    def test_nudge_is_prepended_when_a_branch_repeats_its_own_score(self):
        # the anti-anchoring line reaches the model as feedback - it must be visible in
        # a later request's messages, and only after the streak, never in single mode
        g = self.goal_narrow(branch={"nudge_after": 2}, stop={"plateau_after": 0})
        r, srv = self.run_branches(["```python\nMID\n```"], 3, goal=g, iterations=9)
        nudges = [("in a row" in m["content"])
                  for b in srv.seen for m in b["messages"] if m["role"] == "user"]
        self.assertFalse(any(nudges[:3]))              # round-1 feedback: no streak yet
        self.assertTrue(any(nudges))                   # round-2 feedback: streak of 2

    def test_diverse_retire_drops_the_clone_and_keeps_the_odd_one_out(self):
        # b1 and b2 tie at 0.5, but b2's file reads like the winner's: b2 is the echo,
        # b1 is the divergent arm - the default (first-ranked) would retire b1 instead
        g = self.goal_narrow(branch={"diverse_retire": True},
                             stop={"plateau_after": 0, "min_iterations": 4})
        replies = ["```python\nWIN delta gamma beta\n```",      # b0 wins
                   "```python\nMID zzz qqq xyz\n```",           # b1 tie, unlike winner
                   "```python\nMID delta gamma beta\n```"]      # b2 tie, like winner
        r, srv = self.run_branches(replies, 3, goal=g, iterations=6)
        r2 = {h["branch"] for h in r["iterations"] if h["round"] == 2}
        self.assertIn("b1", r2)          # the divergent arm survives
        self.assertNotIn("b2", r2)       # the clone of the winner is retired
        self.assertIn("b3", r2)          # and the winner was forked as usual


    def test_all_time_ranking_keeps_the_holder_of_the_best_artifact(self):
        # night 2's flaw: b0 scored WIN then a couple of bad draws and WAS retired for
        # it. Ranking on all-time best means one bad round can never evict the branch
        # whose record is the best - here b0 draws lose in round 3 while b2 sits at MID,
        # and it is b2 that goes, not b0
        g = self.goal_narrow(stop={"plateau_after": 0, "min_iterations": 12})
        replies = (["```python\nMID\n```"] * 3 +
                   ["```python\nWIN\n```", "```python\nMID\n```", "```python\nMID\n```"] +
                   ["```python\nlose\n```", "```python\nMID\n```", "```python\nMID\n```"])
        r, srv = self.run_branches(replies, 3, goal=g, iterations=12)
        r4 = {h["branch"] for h in r["iterations"] if h["round"] == 4}
        self.assertIn("b0", r4)            # the 0.72-analogue survives its bad draw
        self.assertNotIn("b2", r4)         # steady-but-mediocre is what retires
        self.assertIn("b4", r4)

    def test_best_artifact_is_archived_in_the_goal_dir_not_the_workspace(self):
        g = self.goal_narrow()
        r, srv = self.run_branches(["```python\nWIN\n```", "```python\nMID\n```"], 2,
                                   goal=g, iterations=2)
        self.assertEqual((self.goal_dir / "best" / "answer.py").read_text().strip(), "WIN")
        meta = json.loads((self.goal_dir / "best" / "meta.json").read_text())
        self.assertEqual((meta["score"], meta["branch"]), (1.0, "b0"))
        self.assertFalse((self.workspace / "best").exists())  # never inside the graded tree

    def test_elitist_reseed_starts_from_the_archived_best(self):
        # reseed #1 (stale 2) is the fresh seed; reseed #2 (stale 4) is ELITIST: its
        # first words are the archived best file, invitation to break its assumptions
        g = self.goal_narrow(branch={"reseed_after": 2, "elite_reseed": True},
                             stop={"plateau_after": 0})
        r, srv = self.run_branches(["```python\nMID\n```"], 3, goal=g, iterations=18)
        self.assertTrue(r["reason"].startswith("iterations"))
        elitists = [m for b in srv.seen for m in b["messages"]
                    if m["role"] == "user" and "Best artifact so far" in m["content"]]
        self.assertTrue(elitists)                     # the elite arm saw the archive
        self.assertTrue(any("What the verifier said about this file" in m["content"]
                            for b in srv.seen for m in b["messages"] if m["role"] == "user"))
        self.assertIn("SCORE: 0.5",
                      (self.goal_dir / "best" / "feedback.txt").read_text())
        self.assertFalse(any("Best artifact so far" in m["content"]
                             for m in srv.seen[0]["messages"]))  # round 1 saw nothing

    def test_ticket_floor_protects_fresh_arms_and_holds_the_plateau(self):
        # night 3 retired fresh arms on 2-3 cold draws and called the experiment done.
        # The floor guarantees ticket_floor asks; the plateau clock waits while tickets
        # remain. b3 loses EVERY ask yet keeps its seat until the four are spent.
        g = self.goal_narrow(branch={"reseed_after": 2, "ticket_floor": 4},
                             stop={"plateau_after": 3})
        M, L = "```python\nMID\n```", "```python\nlose\n```"
        replies = [M, M, M, M, M, M, M, M, M, M, M, L, M, M, L,
                   M, L, L, M, L, L, M, L, M]
        r, srv = self.run_branches(replies, 3, goal=g, iterations=24)
        rows_b3 = [h for h in r["iterations"] if h["branch"] == "b3"]
        self.assertEqual([h["round"] for h in rows_b3], [4, 5, 6, 7])  # exactly 4 asks
        self.assertTrue(all(h["score"] in (0.0, None) for h in rows_b3))
        self.assertTrue(r["reason"].startswith("iterations"))          # plateau held

    def test_branch_plateau_uses_stagnation_not_the_equal_window(self):
        # night 2: round bests oscillated 0.64/0.68 forever and the all-equal window
        # never fired. Stagnation ("has not IMPROVED for k rounds") does fire.
        g = self.goal_narrow(stop={"plateau_after": 2})
        replies = (["```python\nMID\n```"] * 3 + ["```python\nlose\n```"] * 3 +
                   ["```python\nMID\n```"] * 3 + ["```python\nlose\n```"] * 3)
        r, srv = self.run_branches(replies, 3, goal=g, iterations=24)
        self.assertEqual(r["reason"], "plateau")
        self.assertEqual(len(r["iterations"]), 12)    # stopped at round 4, not round 8


    def test_run_survives_a_dead_endpoint_when_nothing_is_asked(self):
        # the extraction smoke found this: run()'s closing summary must not assume
        # /metrics exists - a consumed project may point at an offline endpoint
        r = persist.run(self.goal(), "http://127.0.0.1:1", 0, 300, False, self.hold,
                        None, 200, self.workspace, quiet=True)
        self.assertTrue(r["reason"].startswith("iterations"))
        self.assertIsNone(r["box"]["reuse"])


class LoopTests(LoopHarness):
    def run_loop(self, replies, resume=False, iterations=None, engine_log=None, goal=None):
        srv = FakeServe(replies, log_path=engine_log)
        self.addCleanup(srv.close)
        g = goal or self.goal()
        r = persist.run(g, srv.url, iterations, 300, resume, self.hold, engine_log, 200,
                        self.workspace, quiet=True)
        return r, srv

    def test_loop_passes_and_writes_the_target_file(self):
        r, srv = self.run_loop(["```python\nprint('nope')\n```", "# PASS\n```python\n# PASS\n```"])
        self.assertEqual(r["reason"], "verifier passed")
        self.assertEqual(len(r["iterations"]), 2)
        self.assertTrue((self.workspace / "answer.py").read_text().startswith("# PASS"))
        self.assertEqual(r["iterations"][0]["pass"], False)
        self.assertEqual(r["iterations"][1]["pass"], True)

    def test_min_iterations_keeps_going_past_a_pass(self):
        # Phase 1's gate is cache reuse over a conversation, so the driver has to be able to
        # run past a pass. plateau_after is 0 here on purpose: four identical scores would
        # otherwise trip the plateau stop before min_iterations is reached.
        g = self.goal(stop={"plateau_after": 0, "min_iterations": 4})
        r, srv = self.run_loop(["# PASS\n```python\n# PASS\n```"], goal=g)
        self.assertEqual(r["reason"], "verifier passed")
        self.assertEqual(r["passed_at"], 1)
        self.assertEqual(len(r["iterations"]), 4)
        self.assertTrue(all(h["pass"] for h in r["iterations"]))
        self.assertEqual(srv.calls, 4)

    def test_no_min_iterations_stops_at_the_first_pass(self):
        r, srv = self.run_loop(["# PASS\n```python\n# PASS\n```"])
        self.assertEqual(r["reason"], "verifier passed")
        self.assertEqual(r["passed_at"], 1)
        self.assertEqual(len(r["iterations"]), 1)

    def test_a_resume_gets_its_own_plateau_window(self):
        # Two failing runs in a row: the second one changed the verifier, so its scores must
        # not inherit the first one's plateau and stop after a single turn.
        replies = ["```python\nprint('bad')\n```"] * 8
        r1, s1 = self.run_loop(replies)
        self.assertEqual(r1["reason"], "plateau")
        # Same plateau_after both runs. Before the fix the resumed run compared against the
        # old scores and quit after a single turn; its own window has to hold plateau_after+1.
        r2, s2 = self.run_loop(replies, resume=True, iterations=4)
        self.assertEqual(len(r2["iterations"]) - len(r1["iterations"]), 3)
        self.assertEqual(r2["reason"], "plateau")

    def test_plateau_does_not_cut_short_a_passing_run(self):
        # plateau_after 2 with all-passing replies: the old code stopped at 3 iterations and
        # never reached min_iterations 5.
        g = self.goal(stop={"plateau_after": 2, "min_iterations": 5})
        r, srv = self.run_loop(["# PASS\n```python\n# PASS\n```"], goal=g)
        self.assertEqual(r["reason"], "verifier passed")
        self.assertEqual(len(r["iterations"]), 5)

    def test_reuse_is_this_request_cache_n_not_the_box_delta(self):
        # the box-wide /metrics delta counted other traffic on a shared engine and made
        # the loop claim reuse it did not cause; timings.cache_n is the honest number
        r, _ = self.run_loop(["x\n```python\n# PASS\n```"])
        self.assertEqual(r["iterations"][0]["reuse"], 0.96)     # 480/500 from timings
        self.assertEqual(r["iterations"][0]["cache_n"], 480)
        self.assertEqual(r["iterations"][0]["prompt_n"], 20)
        self.assertEqual(r["iterations"][0]["prompt_total"], 500)   # usage wins over 20+480 only by luck

    def test_box_totals_summarise_the_run(self):
        r, _ = self.run_loop(["x\n```python\n# PASS\n```"])
        self.assertEqual(r["box"]["before"]["prompt_tokens"], 1000)
        self.assertEqual(r["box"]["after"]["prompt_tokens"], 1500)
        self.assertEqual(r["box"]["reuse"], 0.96)               # 480/500, box-wide

    def test_verifier_output_is_fed_back_as_the_next_turn(self):
        _, srv = self.run_loop(["```python\nprint(1)\n```", "```python\n# PASS\n```"])
        second = srv.seen[-1]["messages"][-1]
        self.assertEqual(second["role"], "user")
        self.assertIn("Verifier exit 1", second["content"])

    def test_conversation_only_grows(self):
        _, srv = self.run_loop(["```python\nprint(1)\n```", "```python\n# PASS\n```"])
        first, second = srv.seen[0]["messages"], srv.seen[1]["messages"]
        self.assertEqual(second[:len(first)], first)         # append-only prefix

    def test_no_fence_gets_feedback_instead_of_a_write(self):
        r, srv = self.run_loop(["no code at all", "```python\n# PASS\n```"])
        self.assertIsNone(r["iterations"][0]["wrote"])
        self.assertIn("No fenced block", srv.seen[-1]["messages"][-1]["content"])
        self.assertEqual(r["reason"], "verifier passed")

    def test_no_fence_skips_the_verifier_for_that_iteration(self):
        r, _ = self.run_loop(["no code at all", "```python\n# PASS\n```"])
        self.assertIsNone(r["iterations"][0]["score"])   # nothing new was written, nothing graded
        self.assertIsNone(r["iterations"][0]["code"])

    def test_iteration_budget_stops_a_loop_that_never_passes(self):
        r, _ = self.run_loop(["```python\nprint(1)\n```"], iterations=2)
        self.assertEqual(r["reason"], "iterations 2")
        self.assertEqual(len(r["iterations"]), 2)

    def test_plateau_stop_when_the_score_stops_moving(self):
        g = self.goal(stop={"plateau_after": 2}, budget={"iterations": 9, "wall_s": 300,
                                                          "output_tokens": 10 ** 9,
                                                          "context_tokens": 10 ** 9})
        r, _ = self.run_loop(["```python\nprint(1)\n```"], goal=g)
        self.assertEqual(r["reason"], "plateau")

    def test_hold_file_stops_the_loop_before_it_asks_anything(self):
        self.hold.write_text("")
        r, srv = self.run_loop(["```python\n# PASS\n```"])
        self.assertEqual(r["reason"], "hold")
        self.assertEqual(srv.calls, 0)

    def test_transcript_written_then_resumed(self):
        r, _ = self.run_loop(["```python\nprint(1)\n```"], iterations=1)
        tp = self.goal_dir / "transcript.jsonl"
        self.assertTrue(tp.exists())
        rec = json.loads(tp.read_text().strip())
        self.assertEqual(len(rec["iterations"]), 1)
        sent = len(rec["iterations"])
        r2, srv = self.run_loop(["```python\n# PASS\n```"], resume=True)
        self.assertEqual(r2["reason"], "verifier passed")
        # resumed conversation carries the earlier turns: the first request of the second
        # run is longer than the resumed transcript's own message count minus none
        self.assertGreater(len(srv.seen[0]["messages"]), sent + 1)

    def test_corrupt_transcript_starts_over(self):
        (self.goal_dir / "transcript.jsonl").write_text("{not json\n")
        r, _ = self.run_loop(["```python\n# PASS\n```"], resume=True)
        self.assertEqual(r["reason"], "verifier passed")

    def test_engine_log_counts_parks_during_the_loop(self):
        log = self.root / "strata.log"
        log.write_text("strata serve: conversation cache: parked 99 tokens in 1 ms; parked=1 bytes=1 evictions=0\n")
        r, srv = self.run_loop(["```python\n# PASS\n```"], engine_log=log)
        self.assertEqual(srv.calls, 1)
        # only what the engine wrote during this iteration, not the line already in the file
        self.assertEqual(r["iterations"][0]["cache"], {"parked": 1, "restored": 1, "spilled": 1})


class ResponseUnitsTests(unittest.TestCase):
    """Conversation.ask must read the engine's units right: prompt_n is only what was
    prefilled, so prompt_total is usage.prompt_tokens when present, otherwise the sum."""

    def one_shot_server(self, payload):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        return f"http://127.0.0.1:{srv.server_address[1]}"

    def test_usage_prompt_tokens_wins_when_present(self):
        url = self.one_shot_server({"choices": [{"message": {"content": "x"}}],
                                    "usage": {"prompt_tokens": 700, "completion_tokens": 1},
                                    "timings": {"prompt_n": 20, "cache_n": 480}})
        c = persist.Conversation("o", "s")
        c.ask(url, None, 8)
        self.assertEqual(c.last["prompt_total"], 700)
        self.assertEqual((c.last["prompt_n"], c.last["cache_n"]), (20, 480))

    def test_timings_sum_is_the_fallback(self):
        url = self.one_shot_server({"choices": [{"message": {"content": "x"}}],
                                    "usage": {"completion_tokens": 1},
                                    "timings": {"prompt_n": 20, "cache_n": 480}})
        c = persist.Conversation("o", "s")
        c.ask(url, None, 8)
        self.assertEqual(c.last["prompt_total"], 500)      # 20 prefilled + 480 skipped

    def test_cold_request_reuses_nothing(self):
        url = self.one_shot_server({"choices": [{"message": {"content": "x"}}],
                                    "usage": {"prompt_tokens": 15, "completion_tokens": 2},
                                    "timings": {"prompt_n": 15, "cache_n": 0}})
        c = persist.Conversation("o", "s")
        c.ask(url, None, 8)
        self.assertEqual(c.last["cache_n"], 0)
        self.assertEqual(c.last["prompt_total"], 15)


if __name__ == "__main__":
    unittest.main()
