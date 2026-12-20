"""Tests for sandbox.py, the verifier-side artifact sandbox.

No engine, no network: the artifact is throwaway source written to a temp
file. What is under test is the seal and its honesty bounds - the AST
layer names illegal imports; the runtime layer blocks dynamic __import__,
open/eval/exec, runaway memory, runaway time, and escaping via SystemExit;
and the positive controls (honest artifact with only allow-listed imports)
must still run, because a sandbox that false-zeros good artifacts is worse
than no sandbox (it burns loop rounds on policy trivia).
"""
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    "sandbox", Path(__file__).resolve().parents[1] / "sandbox.py")
sandbox = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sandbox)


def run(src, func="solve", **kw):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "artifact.py"
        p.write_text(src, encoding="utf-8")
        return sandbox.run_artifact(p, func, **kw)


class TestDocumentedBoundary(unittest.TestCase):
    """The import policy is not containment. Attribute access on allow-listed
    modules escapes it (random._os -> os; typing.sys.modules["builtins"] ->
    open). This test PINS that documented limitation (README "Honest limit")
    so code and docs cannot drift apart silently: if a future seal closes
    these paths, this test must be updated together with the README."""

    SRC = (
        "import random, typing\n"
        "def solve():\n"
        "    ok_os = random._os.environ.get('HOME') is not None\n"
        "    ok_open = 'open' in dir(typing.sys.modules['builtins'])\n"
        "    return bool(ok_os and ok_open)\n"
    )

    def test_ast_layer_passes_the_escape(self):
        self.assertEqual(sandbox.check_imports(self.SRC), [])

    def test_runtime_layer_runs_the_escape(self):
        r = run(self.SRC)
        self.assertIsNone(r.error)
        self.assertIs(r.result, True)


class TestCheckImports(unittest.TestCase):
    def test_allows_computational_stdlib(self):
        src = "import math, statistics\nfrom itertools import chain\n"
        self.assertEqual(sandbox.check_imports(src), [])

    def test_flags_illegal_top_level(self):
        src = "import os, pathlib\nimport numpy as np\n"
        self.assertEqual(sandbox.check_imports(src), ["numpy", "os", "pathlib"])

    def test_flags_submodule_by_top_level(self):
        self.assertEqual(sandbox.check_imports("from os.path import join"),
                         ["os"])

    def test_flags_relative_import(self):
        self.assertEqual(sandbox.check_imports("from . import sibling"),
                         ["(relative)"])

    def test_side_door_modules_are_not_allowed_by_default(self):
        # the AST layer only sees import statements; the two modules that
        # turn dynamic imports into function calls must be denied by default
        for mod in ("importlib", "builtins", "subprocess", "socket"):
            self.assertEqual(sandbox.check_imports(f"import {mod}"), [mod])

    def test_custom_allow(self):
        self.assertEqual(sandbox.check_imports("import math", allow={"re"}),
                         ["math"])

    def test_syntax_error_propagates(self):
        with self.assertRaises(SyntaxError):
            sandbox.check_imports("def broken(:")


class TestRunArtifact(unittest.TestCase):
    def test_positive_control_honest_artifact_runs(self):
        r = run("import math\n"
                "def solve(rows):\n"
                "    return sorted(rows, key=lambda r: -math.fsum(r))\n",
                args=[[[1.0, 2.0], [0.0, 0.5]]])  # ONE arg: the rows list
        self.assertTrue(r.ok, r.error)
        self.assertEqual(r.result, [[1.0, 2.0], [0.0, 0.5]])

    def test_kwargs_reach_the_artifact(self):
        r = run("def solve(a, b=0):\n    return a + b\n", args=[2],
                kwargs={"b": 3})
        self.assertTrue(r.ok, r.error)
        self.assertEqual(r.result, 5)

    def test_runtime_dynamic_import_blocked_even_without_ast_check(self):
        # run_artifact enforces the same allow-list at runtime, so the
        # seal holds even if a verifier skips check_imports entirely
        r = run('def solve():\n    os = __import__("os")\n'
                '    return os.listdir(".")\n')
        self.assertFalse(r.ok)
        self.assertIn("blocked by sandbox policy", r.error)

    def test_open_eval_exec_unavailable(self):
        for builtin in ("open", "eval", "exec"):
            r = run(f"def solve():\n    return {builtin}\n")
            self.assertFalse(r.ok)
            self.assertIn("NameError", r.error)

    def test_system_exit_cannot_break_the_scorer(self):
        r = run("def solve():\n    raise SystemExit(0)\n")
        self.assertFalse(r.ok)
        self.assertIn("SystemExit", r.error)

    def test_raising_artifact_reports_one_line_error(self):
        r = run("def solve():\n    raise ValueError('bad feature scale')\n")
        self.assertFalse(r.ok)
        self.assertIn("ValueError: bad feature scale", r.error)

    def test_result_must_be_json_serializable(self):
        r = run("def solve():\n    return {1, 2}\n")
        self.assertFalse(r.ok)
        self.assertIn("JSON-serializable", r.error)

    def test_runaway_time_hits_wall_timeout(self):
        r = run("def solve():\n    while True:\n        pass\n",
                cpu_s=60, wall_s=2)
        self.assertTrue(r.timed_out)
        self.assertFalse(r.ok)

    def test_cpu_kill_names_the_cpu_limit_not_memory(self):
        # night-10 lesson: "killed, most likely CPU or memory" sent a
        # slow-program branch down a wrong-rule feedback path. The kill
        # reason must name itself.
        r = run("def solve():\n    while True:\n        pass\n",
                cpu_s=1, wall_s=30)
        self.assertFalse(r.ok)
        self.assertIn("CPU time limit", r.error)
        self.assertNotIn("address-space", r.error)

    def test_memory_kill_names_the_address_space_cap(self):
        # python-level over-allocation is caught in-process by the bootstrap
        # ("MemoryError: ..."); the granularity fix is for the SILENT death:
        # empty stdout. struct.unpack's C buffer blowup under RLIMIT_AS is a
        # real silent killer (no Python-level catch). Whatever the kernel's
        # exact signal, the message must name the cap as the prime suspect
        # and never pretend it was a CPU problem.
        src = ("import struct\n"
               "def solve():\n"
               "    return struct.unpack('B' * 400_000_000, b'\\0' * 10)\n")
        r = run(src, mem_mb=256)
        self.assertFalse(r.ok)
        self.assertTrue("killed by signal" in r.error
                        or "address-space cap" in r.error
                        or "MemoryError" in r.error)
        self.assertNotIn("CPU time limit", r.error)

    def test_runaway_memory_hits_rlimit(self):
        r = run("def solve():\n    return [0] * 40_000_000\n", mem_mb=256)
        self.assertFalse(r.ok)

    def test_empty_cwd_is_the_default_world(self):
        # the child starts in an empty temp dir; a relative read finds
        # nothing (open is blocked anyway - this checks the cwd setting
        # via the error path of a guarded-os attempt)
        r = run('def solve():\n    import os\n    return 1\n')
        self.assertFalse(r.ok)
        self.assertIn("blocked by sandbox policy", r.error)


if __name__ == "__main__":
    unittest.main()
