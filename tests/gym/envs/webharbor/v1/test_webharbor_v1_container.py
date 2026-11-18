"""webharbor.v1 container pair (container.py): naming, boot argv, grading plumbing.

Run:
    uv run pytest tests/gym/envs/webharbor/v1/test_webharbor_v1_container.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time

import pytest

from lite.gym.envs.webharbor.v1 import container as c
from lite.gym.errors import TrueInfraFailure, WebHarborVerifierError, is_retryable
from lite.gym.utils.config.naming import container_name_prefix, match_pattern


@pytest.fixture()
def factory(monkeypatch):
    monkeypatch.setattr(c, "allocate_ports", lambda **kw: [26042])
    monkeypatch.setattr(
        c.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 0, b"", b"")
    )
    return c.WebHarborV1ContainerFactory(
        site_image="wildawm/webharbor:amazon-v1",
        browser_image="cua-lite/webharbor.webvoyager:latest",
        site_port=40001,
        session_id="sess",
        server_port=30200,
        task_id="amazon--5",
    )


def test_only_the_site_container_is_reaper_visible(factory):
    pair = factory.build()
    pattern = match_pattern(
        container_name_prefix(server_port=30200, token_hash=None), "webharbor.v1"
    )
    assert re.search(pattern, pair.name)
    assert not re.search(pattern, pair.browser_name)
    assert pair.name.startswith(container_name_prefix(server_port=30200, token_hash=None))
    assert pair.browser_name.startswith(container_name_prefix(server_port=30200, token_hash=None))
    assert pair.api_port == 26042 and pair._ports_owned == (26042,)
    assert pair.base_url == "http://localhost:26042"


def test_start_runs_site_then_browser_in_its_namespaces(factory, monkeypatch):
    pair = factory.build()
    runs: list[dict] = []
    monkeypatch.setattr(c, "docker_run_detached", lambda **kw: runs.append(kw))
    monkeypatch.setattr(pair, "_wait_ready", lambda: None)
    monkeypatch.setattr(pair, "_register", lambda: None)  # keep the fake out of the atexit reaper
    pair.start()
    site, browser = runs
    assert site["name"] == pair.name and site["image"] == "wildawm/webharbor:amazon-v1"
    assert "env" not in site  # the site image's own env (WH_SITE/WH_PORT/...) is used as-is
    assert site["ports"] == ((26042, 8000),)
    assert site["volumes"][0].endswith("runtime/grade.py:/opt/cua-v1/grade.py:ro")
    assert browser["network"] == browser["pid"] == f"container:{pair.name}"
    assert browser["init"] is True and browser["auto_remove"] is True
    assert browser["entrypoint"] == "bash" and browser["command"] == (
        "/opt/cua-v1/browser_entrypoint.sh",
    )
    assert browser["env"]["WH_PORT"] == "40001"
    # The sidecar serves on the port the site publishes and writes the run
    # package where grading reads it.
    assert browser["env"]["WH_RPC_PORT"] == str(site["ports"][0][1])
    assert browser["env"]["WH_RUN_DIR"] == c._RUN_DIR
    assert "ports" not in browser
    assert any(
        v.endswith(":/etc/chromium/policies/managed/webharbor-v1.json:ro")
        for v in browser["volumes"]
    )


def test_a_failed_docker_run_is_a_retryable_infra_failure(factory, monkeypatch):
    """``docker run`` exiting non-zero (the site died before the sidecar joined
    its namespaces) surfaces typed, as an infra failure a fresh reset recovers."""
    pair = factory.build()

    def exit_125(**kw):
        raise RuntimeError(
            "docker run x failed (exit 125): cannot join network of a non running container"
        )

    monkeypatch.setattr(c, "docker_run_detached", exit_125)
    monkeypatch.setattr(pair, "_register", lambda: None)
    with pytest.raises(TrueInfraFailure, match="boot failed") as raised:
        pair.start()
    assert is_retryable(raised.value)


def test_pre_destroy_removes_the_sidecar_first(factory, monkeypatch):
    pair = factory.build()
    removed: list[str] = []
    monkeypatch.setattr(c, "docker_rm_f", lambda name, **kw: removed.append(name))
    pair._pre_destroy()
    assert removed == [pair.browser_name]


def _grade(pair, monkeypatch, result: dict | Exception, **kwargs):
    calls: list[list[str]] = []
    monkeypatch.setattr(
        c, "_docker_cp_stream", lambda src, dst: calls.append(["cp-stream", src, dst])
    )

    def fake_run(argv, timeout, env=None, stdin=None):
        calls.append(argv + ([f"<stdin {len(stdin)}B>"] if stdin else []))
        if argv[1] == "exec":
            if isinstance(result, Exception):
                raise result
            return "noise\n" + json.dumps(result) + "\n"
        return ""

    monkeypatch.setattr(c, "_run", fake_run)
    out = pair.grade(
        tests_tar=b"tar-bytes",
        site="amazon",
        db_name="amazon_store.db",
        verify_module="verify_5",
        timeout_s=240.0,
        task="amazon--5",
        **kwargs,
    )
    return out, calls


def test_grade_moves_run_dir_and_tests_then_execs_grader(factory, monkeypatch):
    pair = factory.build()
    verdict = {
        "reward": 1,
        "verdict": {"pass": True},
        "checks_passed": 3,
        "checks_failed": 0,
        "error": None,
    }
    out, calls = _grade(
        pair, monkeypatch, verdict, judge_env={"OPENAI_API_KEY": "sk-secret", "JUDGE_MODEL": "m"}
    )
    assert out == verdict
    assert calls[0] == ["cp-stream", f"{pair.browser_name}:/tmp/wh_run_dir", f"{pair.name}:/tmp/"]
    assert calls[1] == ["docker", "cp", "-", f"{pair.name}:/", "<stdin 9B>"]
    exec_argv = calls[2]
    # Judge settings travel by NAME: the key never appears in the argv.
    assert ["-e", "OPENAI_API_KEY"] == exec_argv[2:4] and "sk-secret" not in " ".join(exec_argv)
    assert exec_argv[exec_argv.index("--verify-module") + 1] == "verify_5"


@pytest.mark.parametrize(
    "result,kind",
    [
        ({"error": "timeout", "reward": None}, "timeout"),
        ({"error": "no_verdict", "reward": None, "stderr_tail": "KeyError"}, "no_verdict"),
        ({"error": "grader_failed: OSError: x", "reward": None}, "grader_failed"),
        (RuntimeError("docker exec failed"), "grader_failed"),
        (subprocess.TimeoutExpired(["docker"], 300), "timeout"),
    ],
)
def test_grade_without_a_verdict_raises_typed_error(factory, monkeypatch, result, kind):
    pair = factory.build()
    with pytest.raises(WebHarborVerifierError) as raised:
        _grade(pair, monkeypatch, result, judge_env={})
    assert raised.value.kind == kind and raised.value.task == "amazon--5"


def test_grade_parses_output_with_unicode_line_separators(factory, monkeypatch):
    """json.dumps(ensure_ascii=False) leaves U+2028/U+2029/U+0085 raw in the
    grader's JSON line; reading the verdict must split the output on "\\n" only,
    or the line breaks into fragments that do not parse."""
    import json as jsonlib

    detail = "a\u2028b\u2029c\u0085d"
    payload = {
        "reward": 1,
        "verdict": {"pass": True, "evidence": [{"pass": True, "detail": detail}]},
        "checks_passed": 1,
        "checks_failed": 0,
        "error": None,
    }
    out = jsonlib.dumps(payload, ensure_ascii=False) + "\n"
    assert len(out.splitlines()) == 4  # the trap: splitlines splits the payload

    pair = factory.build()
    calls = []
    monkeypatch.setattr(c, "_docker_cp_stream", lambda src, dst: calls.append(src))

    def fake_run(argv, timeout, env=None, stdin=None):
        calls.append(argv)
        if argv[1] == "exec":
            return out
        return ""

    monkeypatch.setattr(c, "_run", fake_run)
    result = pair.grade(
        tests_tar=b"x",
        site="amazon",
        db_name="amazon_store.db",
        verify_module="verify_5",
        timeout_s=240.0,
        judge_env={},
        task="amazon--5",
    )
    assert result["verdict"]["evidence"][0]["pass"] is True


# docker stand-in for _docker_cp_stream: "cp SRC -" streams $FAKE_SRC and
# "cp - DST" writes stdin to $FAKE_DST; $FAKE_MODE makes one side fail or hang
# (recording the hung process's pid, which `exec` keeps).
_FAKE_DOCKER = r"""#!/bin/bash
if [ "$2" = "-" ]; then
    [ "$FAKE_MODE" = writer_hangs ] && { echo $$ > "$FAKE_PIDS/writer"; exec sleep 30; }
    exec cat > "$FAKE_DST"
fi
[ "$FAKE_MODE" = reader_fails ] && { echo "Error: No such container: $2" >&2; exit 1; }
[ "$FAKE_MODE" = reader_hangs ] && { echo $$ > "$FAKE_PIDS/reader"; exec sleep 30; }
exec cat "$FAKE_SRC"
"""


@pytest.fixture()
def fake_docker(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(_FAKE_DOCKER, encoding="utf-8")
    (bin_dir / "docker").chmod(0o755)
    (tmp_path / "pids").mkdir()
    (tmp_path / "src").write_bytes(b"run-dir tar")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SRC", str(tmp_path / "src"))
    monkeypatch.setenv("FAKE_DST", str(tmp_path / "dst"))
    monkeypatch.setenv("FAKE_PIDS", str(tmp_path / "pids"))
    monkeypatch.delenv("FAKE_MODE", raising=False)
    monkeypatch.setattr(c, "_DOCKER_CP_TIMEOUT_S", 1.0)
    return tmp_path


def test_docker_cp_stream_pipes_the_reader_into_the_writer(fake_docker):
    c._docker_cp_stream("browser:/tmp/wh_run_dir", "site:/tmp/")
    assert (fake_docker / "dst").read_bytes() == b"run-dir tar"


def test_docker_cp_stream_reports_the_failing_side(fake_docker, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "reader_fails")
    with pytest.raises(RuntimeError, match="No such container: browser:/tmp/wh_run_dir"):
        c._docker_cp_stream("browser:/tmp/wh_run_dir", "site:/tmp/")


@pytest.mark.parametrize("mode", ["reader_hangs", "writer_hangs"])
def test_docker_cp_stream_kills_a_hung_side_at_the_timeout(fake_docker, monkeypatch, mode):
    """A wedged ``docker cp`` must not pin the grading thread: the timeout kills
    both sides and surfaces (``grade()`` maps it to a typed verifier timeout)."""
    monkeypatch.setenv("FAKE_MODE", mode)
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        c._docker_cp_stream("browser:/tmp/wh_run_dir", "site:/tmp/")
    assert time.monotonic() - started < 10
    (pid_file,) = (fake_docker / "pids").iterdir()
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)
