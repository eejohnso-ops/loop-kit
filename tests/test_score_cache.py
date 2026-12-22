"""Score-cache tests: byte-identical verifier-visible workspaces grade once.

Motivation is measured (16w night, FINDINGS): ~43% zero-scores re-graded every
round, ~194 CPU-cap kills re-run all night; the observer showed 97.8% of
workspace files md5-stable minute-to-minute. The cache is opt-in: default rows
must stay byte-identical to pre-cache transcripts.
"""
import json
import pathlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_persist import FakeServe, LoopHarness, persist


class ScoreCacheTests(LoopHarness):
    def counting_goal(self):
        """Verifier scores 0.5 for MID / 0.4 for TIE, and appends one line per REAL
        invocation to a counter OUTSIDE the workspace (a verifier that wrote into the
        graded tree would itself change the fingerprint - a nice fact to keep true)."""
        cnt = self.goal_dir / "count.txt"
        (self.goal_dir / "count.py").write_text(
            "import pathlib, sys\n"
            f"p = pathlib.Path({str(cnt)!r})\n"
            "p.write_text((p.read_text() if p.exists() else '') + 'g\\n')\n"
            "t = pathlib.Path('answer.py').read_text() if pathlib.Path('answer.py').exists() else ''\n"
            "s = 0.5 if 'MID' in t else (0.4 if 'TIE' in t else 0.0)\n"
            "print('SCORE: %.1f' % s)\nsys.exit(1)\n")
        return self.goal(verifier={"cmd": ["python3", str(self.goal_dir / "count.py")],
                                   "timeout_s": 60},
                        stop={"plateau_after": 0})

    def run_cached(self, replies, iterations, cache=True):
        g = self.counting_goal()
        srv = FakeServe(replies)
        self.addCleanup(srv.close)
        r = persist.run(g, srv.url, iterations, 300, False, self.hold, None, 200,
                        self.workspace, quiet=True, score_cache=cache)
        cnt = self.goal_dir / "count.txt"
        return r, (cnt.read_text().count("g") if cnt.exists() else 0)

    def test_identical_artifact_grades_once_when_enabled(self):
        r, nverifier = self.run_cached(["```python\nMID\n```"], 4)
        rows = r["iterations"]
        self.assertEqual(len(rows), 4)
        self.assertEqual([row["score"] for row in rows], [0.5] * 4)
        self.assertEqual([row.get("memo") for row in rows], [False, True, True, True])
        self.assertEqual(nverifier, 1)          # subprocess ran exactly once
        self.assertEqual(rows[1]["grade_s"], 0.0)
        self.assertTrue((self.goal_dir / "score_cache.json").exists())

    def test_default_path_unchanged_rows_have_no_memo_key(self):
        r, nverifier = self.run_cached(["```python\nMID\n```"], 4, cache=False)
        self.assertEqual([row["score"] for row in r["iterations"]], [0.5] * 4)
        self.assertTrue(all("memo" not in row for row in r["iterations"]))
        self.assertEqual(nverifier, 4)         # every round really graded
        self.assertFalse((self.goal_dir / "score_cache.json").exists())

    def test_alternating_content_memoizes_per_unique_artifact(self):
        # FakeServe serves its list in order (repeating the LAST one past the end),
        # so give all four replies to force the workspace to alternate content.
        r, nverifier = self.run_cached(["```python\nMID\n```", "```python\nTIE\n```",
                                        "```python\nMID\n```", "```python\nTIE\n```"], 4)
        rows = r["iterations"]
        self.assertEqual([row["score"] for row in rows], [0.5, 0.4, 0.5, 0.4])
        self.assertEqual([row.get("memo") for row in rows], [False, False, True, True])
        self.assertEqual(nverifier, 2)         # one grade per UNIQUE workspace

    def test_wall_timeouts_are_never_memoized(self):
        c = persist.ScoreCache(self.goal_dir / "score_cache.json")
        c.store("k", {"pass": False, "code": 124, "score": None, "output": "t"})
        self.assertIsNone(c.lookup("k"))       # load-dependent verdict: re-run
        c.store("j", {"pass": False, "code": 1, "score": 0.0, "output": "killed"})
        self.assertEqual(c.lookup("j")["score"], 0.0)   # deterministic fail: memo


if __name__ == "__main__":
    unittest.main()
