"""sandbox.py - a verifier-side helper for running goal artifacts under an
import policy (deterrence, not containment - see README "Honest limit").

Two policy layers, lifted from the Science project's HTRU2 goal design
(2026-12-18), where the threat was a memorizer: with a deterministic
split and filesystem access, an artifact can re-implement the split and
read held-out labels straight from disk, so an import policy that allows
os/pathlib fails the verifier's own memorizer calibration anchor.

  Layer 1: check_imports(src, allow) - AST scan of import statements.
  Layer 2: run_artifact(path, func, ...) - run the artifact in a child
      interpreter with restricted builtins (guarded __import__, no
      open/eval/exec/compile/input/breakpoint/exit/quit), RLIMIT_CPU and
      RLIMIT_AS, a wall-clock timeout, an empty cwd, and -I isolation.

Both layers enforce the same allow-list, so either alone blocks imports
of non-listed names (attribute chains on ALLOW-LISTED modules are out of
scope - README "Honest limit" + TestDocumentedBoundary);
together they also make violations legible as feedback (the AST layer
names the illegal import before any code runs).

Honesty: this DETERS shortcut-seeking - a small model reaching for
open() or os to peek at labels. It does NOT contain a determined
adversary: pure-Python sandboxes have known __subclasses__-style escapes.
The resource limits bound runaway code, not malice.

Typical use from a goal verifier (goals/<name>/checks/verify.py):

    import sys; sys.path.insert(0, os.path.expanduser("~/Projects/loop-kit"))
    import sandbox

    bad = sandbox.check_imports(source)
    if bad:
        print("SCORE: 0.00")
        for name in sorted(bad):
            print(f"diff: forbidden import {name!r}; allow-list: "
                  + ", ".join(sorted(sandbox.DEFAULT_ALLOW)))
        sys.exit(1)
    run = sandbox.run_artifact(ws / "answer.py", "solve", args=[rows])
    if not run.ok:
        ...  # run.error is a one-line reason, usable as feedback

The artifact's return value must be JSON-serializable (rows, indices,
floats). Data flows in through args, never from disk - keep it that way
in the goal contract, or the artifact will go looking for it.
"""
import ast
import dataclasses
import json
import subprocess
import sys
import tempfile
from pathlib import Path

# The computational stdlib: everything an honest artifact needs to compute,
# nothing it can use to touch the filesystem, the network, or processes.
DEFAULT_ALLOW = frozenset(
    "math statistics random itertools functools collections operator copy "
    "dataclasses typing enum re bisect heapq array struct fractions decimal "
    "json".split()
)

BLOCKED_BUILTINS = ("open", "eval", "exec", "compile", "input", "breakpoint",
                    "exit", "quit")

_BOOTSTRAP = '''\
import builtins as _b, json as _j, sys as _s
_cfg = _j.load(_s.stdin)
_allow = frozenset(_cfg["allow"])
_real_import = _b.__import__
def _guarded(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] not in _allow:
        raise ImportError("import blocked by sandbox policy: %r" % (name,))
    return _real_import(name, globals, locals, fromlist, level)
_bi = {k: v for k, v in vars(_b).items()
       if k not in set(_cfg["blocked"]) and k != "__import__"}
_bi["__import__"] = _guarded
_ns = {"__builtins__": _bi, "__name__": "__artifact__"}
try:
    _src = _b.open(_cfg["path"], encoding="utf-8").read()
    exec(compile(_src, _cfg["path"], "exec"), _ns)
    _out = {"ok": True,
            "result": _ns[_cfg["func"]](*_cfg["args"], **_cfg["kwargs"])}
except BaseException as _e:  # SystemExit included: the artifact gets no escape
    _out = {"ok": False, "error": "%s: %s" % (type(_e).__name__, _e)}
try:
    _txt = _j.dumps(_out)
except (TypeError, ValueError) as _e2:
    # dumps() first, write() once: a partial dump would corrupt the fallback
    _txt = _j.dumps({"ok": False,
                     "error": "result not JSON-serializable: %s" % _e2})
_s.stdout.write(_txt)
'''


def check_imports(src, allow=DEFAULT_ALLOW):
    """AST layer: return the sorted set of imported top-level module names
    not in allow ("(relative)" counts as a violation). Raises SyntaxError -
    let the caller decide whether a broken artifact is a 0 or a skip."""
    bad = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in allow:
                    bad.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            top = "(relative)" if node.level else (node.module or "").split(".")[0]
            if top not in allow:
                bad.add(top)
    return sorted(bad)


@dataclasses.dataclass
class RunResult:
    returncode: int
    result: object
    error: str
    timed_out: bool
    stderr: str

    @property
    def ok(self):
        return self.returncode == 0 and self.error is None and not self.timed_out


def run_artifact(path, func, args=(), kwargs=None, allow=DEFAULT_ALLOW,
                 cpu_s=120, mem_mb=2048, wall_s=None):
    """Layer 2: execute ``path``'s ``func(*args, **kwargs)`` in a sealed
    child. Wall timeout defaults to cpu_s + 15. Returns a RunResult; check
    .ok, then read .result / .error."""
    cfg = json.dumps({"path": str(path), "func": func, "args": list(args),
                      "kwargs": dict(kwargs or {}), "allow": sorted(allow),
                      "blocked": list(BLOCKED_BUILTINS)})

    def _limits():  # child-only, before exec: bounded CPU and address space
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 5))
        mem = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))

    with tempfile.TemporaryDirectory(prefix="loopkit-sandbox-") as empty_cwd:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _BOOTSTRAP], input=cfg,
                capture_output=True, text=True, cwd=empty_cwd,
                timeout=wall_s if wall_s is not None else cpu_s + 15,
                preexec_fn=_limits)
        except subprocess.TimeoutExpired:
            return RunResult(None, None, "wall timeout", True, "")
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        rc = proc.returncode
        if rc is not None and rc < 0:
            sig = -rc
            if sig == 24 or sig == 25:
                why = "CPU time limit reached (SIGXCPU/SIGXFSZ at ~%d s)" % cpu_s
            elif sig == 9 and "MemoryError" in proc.stderr:
                why = ("MemoryError: address-space cap %d MiB (RLIMIT_AS) - "
                       "the program is memory-hungry, not slow" % mem_mb)
            elif sig == 9:
                why = ("SIGKILL: usually the %d MiB address-space cap "
                       "(RLIMIT_AS) or the kernel OOM killer" % mem_mb)
            else:
                why = "killed by signal %d" % sig
        else:
            why = "exit %s" % rc
        out = {"ok": False,
               "error": "no result from child: %s (stderr=%r)"
                        % (why, proc.stderr[-400:])}
    return RunResult(proc.returncode, out.get("result"),
                     None if out.get("ok") else out.get("error", "child failed"),
                     False, proc.stderr)
