"""Grade one webharbor.v1 episode inside its site container.

Runs as root in the upstream ``wildawm/webharbor:<site>-v1`` image (``python3``,
stdlib only), after the host copied the episode's run dir (``trajectory.json`` +
``screenshots/``) and the task's ``tests/`` into the container. It is upstream
``tests/test.sh`` minus ``build_trajectory.py`` (the run dir is already built):
copy the seed and live databases into the run dir, rebuild the site's
``verify/`` from the task's tests, install the ``docker`` stand-in, run the
task's verifier, and parse its verdict.

One deliberate difference from ``test.sh``: an output with no parseable verdict
(or a timeout) is reported as ``error`` instead of being scored ``pass: false``.

Run (from ``main.py`` via ``docker exec``)::

    python3 /opt/cua-v1/grade.py --run-dir /tmp/wh_run_dir --tests-dir /tests \\
        --site amazon --db-name amazon_store.db --verify-module verify_5 --timeout 240

Prints one JSON object on stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

INITIAL_DB = Path("/var/lib/webharbor/initial.db")
SITES_ROOT = Path("/opt/WebSyn")
SHIM_DIR = Path("/tmp/webharbor_bin")

# test.sh's stand-in: verifiers written for a host next to the container call
# ``docker cp <c>:<path> <dest>`` / ``docker exec <c> <cmd>``; here both are local.
_DOCKER_SHIM = r"""#!/bin/bash
local_path() {
  case "$1" in
    /*|.*) printf '%s' "$1" ;;
    *:*) printf '%s' "${1#*:}" ;;
    *) printf '%s' "$1" ;;
  esac
}
case "${1:-}" in
  cp) exec cp -a "$(local_path "$2")" "$(local_path "$3")" ;;
  exec)
    shift
    while [ "${1:-}" = "-i" ] || [ "${1:-}" = "-t" ] || [ "${1:-}" = "-it" ]; do shift; done
    shift
    exec "$@"
    ;;
  *) echo "webharbor docker stand-in: unsupported command: $*" >&2; exit 1 ;;
esac
"""


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Grade one webharbor.v1 episode.")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--tests-dir", type=Path, required=True)
    ap.add_argument("--site", required=True)
    ap.add_argument("--db-name", required=True)
    ap.add_argument("--verify-module", required=True)
    ap.add_argument("--timeout", type=float, default=240.0)
    return ap.parse_args(argv)


def parse_verdict(raw: str) -> dict[str, Any] | None:
    """The verifier's verdict object: the whole stdout as JSON, else the last
    block that starts with a line ``{`` (verifiers may log before it).
    ``None`` when there is no verdict."""
    try:
        verdict = json.loads(raw)
        if isinstance(verdict, dict):
            return verdict
    except ValueError:
        pass
    lines = raw.splitlines()
    for start in reversed([i for i, line in enumerate(lines) if line.strip() == "{"]):
        try:
            verdict = json.loads("\n".join(lines[start:]))
        except ValueError:
            continue
        if isinstance(verdict, dict):
            return verdict
    return None


def count_checks(verdict: dict[str, Any]) -> tuple[int, int]:
    """``(passed, failed)`` evidence entries.

    Dict evidence counts by its truthy ``pass`` key, or by ``ok`` for the
    verifiers (mta, parkers, porsche, public-storage, re-max) that emit
    ``{"check", "ok"}`` dicts; string evidence counts by its ``PASS``/``FAIL``
    prefix. The verdict's own ``pass`` — not these counts — governs the reward.
    """
    passed = failed = 0
    for entry in verdict.get("evidence") or []:
        if isinstance(entry, dict):
            if entry.get("pass", entry.get("ok")):
                passed += 1
            else:
                failed += 1
            continue
        text = str(entry).lstrip("[")
        if text.startswith("PASS"):
            passed += 1
        elif text.startswith("FAIL"):
            failed += 1
    return passed, failed


def _prepare(args: argparse.Namespace) -> Path:
    """Run-dir databases, the site's ``verify/`` layout and the docker stand-in;
    returns the verifier script."""
    site_dir = SITES_ROOT / args.site
    live_db = site_dir / "instance" / args.db_name
    run_dir = args.run_dir
    (run_dir / "initial_state").mkdir(parents=True, exist_ok=True)
    (run_dir / "after_state").mkdir(parents=True, exist_ok=True)
    for dest in (
        run_dir / "initial.db",
        run_dir / "initial_state" / args.db_name,
        run_dir / "initial_state.db",
    ):
        shutil.copyfile(INITIAL_DB, dest)
    for dest in (
        run_dir / "after.db",
        run_dir / "after_state" / args.db_name,
        run_dir / "after_state.db",
    ):
        shutil.copyfile(live_db, dest)

    verify_dir = site_dir / "verify"
    shutil.rmtree(verify_dir, ignore_errors=True)
    shutil.copytree(args.tests_dir, verify_dir)
    shutil.copyfile(args.tests_dir / "tasks.jsonl", site_dir / "tasks.jsonl")

    SHIM_DIR.mkdir(parents=True, exist_ok=True)
    shim = SHIM_DIR / "docker"
    shim.write_text(_DOCKER_SHIM, encoding="utf-8")
    shim.chmod(0o755)
    return verify_dir / f"{args.verify_module}.py"


def grade(args: argparse.Namespace) -> dict[str, Any]:
    result: dict[str, Any] = {
        "reward": None,
        "verdict": None,
        "checks_passed": 0,
        "checks_failed": 0,
        "exit_code": None,
        "stderr_tail": "",
        "error": None,
    }
    try:
        verifier = _prepare(args)
    except OSError as e:
        result["error"] = f"grader_failed: {type(e).__name__}: {e}"
        return result
    try:
        proc = subprocess.run(
            [sys.executable, str(verifier), "--run_dir", str(args.run_dir)],
            cwd=verifier.parent,
            env={**os.environ, "PATH": f"{SHIM_DIR}:{os.environ.get('PATH', '')}"},
            capture_output=True,
            text=True,
            timeout=args.timeout,
        )
    except subprocess.TimeoutExpired:
        result["error"] = "timeout"
        return result
    result["exit_code"] = proc.returncode
    result["stderr_tail"] = proc.stderr[-2000:]
    verdict = parse_verdict(proc.stdout)
    if verdict is None:
        result["error"] = "no_verdict"
        return result
    passed, failed = count_checks(verdict)
    result.update(
        reward=1 if verdict.get("pass") else 0,
        verdict=verdict,
        checks_passed=passed,
        checks_failed=failed,
    )
    return result


def main(argv: list[str] | None = None) -> None:
    print(json.dumps(grade(_parse_args(argv)), ensure_ascii=False))


if __name__ == "__main__":
    main()
