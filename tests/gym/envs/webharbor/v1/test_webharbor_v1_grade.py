"""webharbor.v1 in-site-container grader (runtime/grade.py).

Run:
    uv run pytest tests/gym/envs/webharbor/v1/test_webharbor_v1_grade.py
"""

from __future__ import annotations

import json

import pytest

from lite.gym.envs.webharbor.v1.runtime import grade as grade_mod


def test_parse_verdict_whole_output_or_last_brace_block():
    assert grade_mod.parse_verdict('{"pass": true}') == {"pass": True}
    logged = 'checking...\nPASS nav\n{\n "pass": false,\n "evidence": []\n}\n'
    assert grade_mod.parse_verdict(logged) == {"pass": False, "evidence": []}


@pytest.mark.parametrize(
    "raw", ["", "Traceback (most recent call last):\nKeyError: x", "[1, 2]", "{\n broken"]
)
def test_parse_verdict_none_without_a_verdict(raw):
    assert grade_mod.parse_verdict(raw) is None


def test_count_checks_counts_dict_and_string_evidence():
    verdict = {"evidence": [{"pass": True}, {"pass": False}, "PASS nav", "[FAIL] answer", "note"]}
    assert grade_mod.count_checks(verdict) == (2, 2)


@pytest.fixture()
def site(tmp_path, monkeypatch):
    """A fake site container layout: seed snapshot, live DB, task tests."""
    sites_root = tmp_path / "opt" / "WebSyn"
    (sites_root / "amazon" / "instance").mkdir(parents=True)
    (sites_root / "amazon" / "instance" / "amazon.db").write_bytes(b"after")
    initial = tmp_path / "initial.db"
    initial.write_bytes(b"seed")
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "tasks.jsonl").write_text("{}\n")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "trajectory.json").write_text(json.dumps({"steps": []}))
    monkeypatch.setattr(grade_mod, "INITIAL_DB", initial)
    monkeypatch.setattr(grade_mod, "SITES_ROOT", sites_root)
    monkeypatch.setattr(grade_mod, "SHIM_DIR", tmp_path / "bin")
    return tmp_path, tests, run_dir


def _args(run_dir, tests, timeout=30.0):
    return grade_mod._parse_args(
        [
            "--run-dir",
            str(run_dir),
            "--tests-dir",
            str(tests),
            "--site",
            "amazon",
            "--db-name",
            "amazon.db",
            "--verify-module",
            "verify_5",
            "--timeout",
            str(timeout),
        ]
    )


def test_grade_pass_copies_databases_and_runs_verifier(site):
    tmp_path, tests, run_dir = site
    (tests / "verify_5.py").write_text(
        "import json, os, sys\n"
        "run = sys.argv[sys.argv.index('--run_dir') + 1]\n"
        "ok = open(os.path.join(run, 'initial.db'), 'rb').read() == b'seed'"
        " and open(os.path.join(run, 'after_state', 'amazon.db'), 'rb').read() == b'after'"
        " and os.path.isfile(os.path.join(os.path.dirname(__file__), '..', 'tasks.jsonl'))"
        " and os.access(os.path.join(os.environ['PATH'].split(':')[0], 'docker'), os.X_OK)\n"
        "print('log line')\n"
        "print(json.dumps({'pass': ok, 'evidence': [{'pass': ok}]}, indent=1))\n"
    )
    result = grade_mod.grade(_args(run_dir, tests))
    assert result["error"] is None, result
    assert result["reward"] == 1 and result["checks_passed"] == 1
    assert (tmp_path / "opt" / "WebSyn" / "amazon" / "verify" / "verify_5.py").is_file()


def test_grade_fail_verdict_is_a_score(site):
    _, tests, run_dir = site
    (tests / "verify_5.py").write_text(
        'print(\'{"pass": false, "evidence": ["FAIL answer"]}\')\nraise SystemExit(1)\n'
    )
    result = grade_mod.grade(_args(run_dir, tests))
    assert result["error"] is None and result["reward"] == 0
    assert result["checks_failed"] == 1 and result["exit_code"] == 1


def test_grade_reports_no_verdict_instead_of_failing(site):
    _, tests, run_dir = site
    (tests / "verify_5.py").write_text("raise KeyError('steps')\n")
    result = grade_mod.grade(_args(run_dir, tests))
    assert result["error"] == "no_verdict" and result["reward"] is None
    assert "KeyError" in result["stderr_tail"]


def test_grade_reports_timeout(site):
    _, tests, run_dir = site
    (tests / "verify_5.py").write_text("import time\ntime.sleep(30)\n")
    result = grade_mod.grade(_args(run_dir, tests, timeout=0.5))
    assert result["error"] == "timeout" and result["reward"] is None


def test_count_checks_honors_ok_keyed_evidence():
    """Five sites emit {"check", "ok"} evidence dicts; they must count as
    checks, not auto-fail (found on the real 3,384-task run)."""
    verdict = {
        "pass": True,
        "evidence": [
            {"check": "task_id", "ok": True},
            {"check": "nav", "ok": True},
            {"pass": False},
            "PASS text",
            "FAIL text",
        ],
    }
    assert grade_mod.count_checks(verdict) == (3, 2)
