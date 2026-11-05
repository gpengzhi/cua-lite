"""Tests for the reset-time guest scripts in the osworld and osworld_2 in-container servers.

Each `docker/server.py` runs INSIDE its image, bind-mounted over the baked copy, and these
scripts execute on the guest, so only a live VM proves they work. These cover what the host
can check: the scripts parse, their arguments stay outside the script text, a failed script
raises, /reset runs them before task setup and stops if one fails, and the pip index is
written only when configured and reaches `docker run` through `service_env`.
`test_osworld_env.py` keeps the two servers' sections byte-identical.

Run:
    uv run python -m pytest tests/gym/envs/osworld/test_osworld_server.py -v
"""

from __future__ import annotations

import configparser
import json
import subprocess
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests

from lite.gym.envs.osworld import container as osworld_container
from lite.gym.envs.osworld.docker import server as osworld_server
from lite.gym.envs.osworld_2 import container as osworld_2_container
from lite.gym.envs.osworld_2.docker import server as osworld_2_server

both_servers = pytest.mark.parametrize(
    "server", [osworld_server, osworld_2_server], ids=["osworld", "osworld_2"]
)

_PIP_INDEX = "https://mirror.example/simple"


def _guest_response(status=200, **payload):
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(payload).encode()
    return response


def _record_guest_posts(monkeypatch):
    """Answer every guest POST with success; return the list of ``(url, kwargs)`` it fills."""
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _guest_response(returncode=0, error="")

    monkeypatch.setattr(requests, "post", fake_post)
    return calls


@both_servers
@pytest.mark.parametrize("script", ["_ROOT_GROW_SCRIPT", "_PIP_CONFIG_SCRIPT"])
def test_reset_scripts_parse(server, script):
    bash = subprocess.run(
        ["bash", "-n"], input=getattr(server, script), text=True, capture_output=True
    )
    assert bash.returncode == 0, bash.stderr


@both_servers
def test_grow_passes_the_password_as_an_argument(monkeypatch, server):
    # Outside the script text, shell metacharacters in the password stay inert.
    password = "p'@ss \"w0rd"
    monkeypatch.setattr(server, "_CLIENT_PASSWORD", password)
    calls = _record_guest_posts(monkeypatch)
    server._grow_guest_root()

    url, kwargs = calls[0]
    assert url == f"http://{server._VM_HOST}:{server._VM_SERVER_PORT}/execute"
    assert kwargs["json"]["command"] == [
        "bash",
        "-c",
        server._ROOT_GROW_SCRIPT,
        "root grow",
        password,
    ]


@both_servers
def test_grow_raises_with_stderr_when_the_script_fails(monkeypatch, server):
    monkeypatch.setattr(
        requests,
        "post",
        lambda *a, **k: _guest_response(returncode=1, error="sudo: 1 incorrect password attempt"),
    )
    with pytest.raises(RuntimeError, match="guest root grow failed: .*incorrect password"):
        server._grow_guest_root()


@both_servers
def test_grow_raises_on_a_guest_route_error(monkeypatch, server):
    monkeypatch.setattr(requests, "post", lambda *a, **k: _guest_response(status=500))
    with pytest.raises(requests.HTTPError):
        server._grow_guest_root()


@both_servers
def test_pip_config_passes_the_index_as_an_argument(monkeypatch, server):
    monkeypatch.setattr(server, "_GUEST_PIP_INDEX_URL", _PIP_INDEX)
    calls = _record_guest_posts(monkeypatch)
    server._write_guest_pip_config()

    url, kwargs = calls[0]
    assert url == f"http://{server._VM_HOST}:{server._VM_SERVER_PORT}/execute"
    assert kwargs["json"]["command"] == [
        "bash",
        "-c",
        server._PIP_CONFIG_SCRIPT,
        "pip config",
        _PIP_INDEX,
    ]


@both_servers
def test_pip_config_is_skipped_without_an_index(monkeypatch, server):
    monkeypatch.setattr(server, "_GUEST_PIP_INDEX_URL", "")
    calls = _record_guest_posts(monkeypatch)
    server._write_guest_pip_config()
    assert calls == []


@both_servers
def test_pip_config_raises_with_stderr_when_the_script_fails(monkeypatch, server):
    monkeypatch.setattr(server, "_GUEST_PIP_INDEX_URL", _PIP_INDEX)
    monkeypatch.setattr(
        requests,
        "post",
        lambda *a, **k: _guest_response(returncode=1, error="mkdir: Permission denied"),
    )
    with pytest.raises(RuntimeError, match="guest pip config failed: mkdir: Permission denied"):
        server._write_guest_pip_config()


@both_servers
def test_pip_config_script_writes_a_file_pip_can_read(server, tmp_path):
    script = server._PIP_CONFIG_SCRIPT.replace("/home/user", str(tmp_path))
    for _ in range(2):  # every /reset rewrites it
        subprocess.run(["bash", "-c", script, "pip config", _PIP_INDEX], check=True)

    # pip reads its config files with RawConfigParser.
    config = configparser.RawConfigParser()
    config.read(tmp_path / ".config/pip/pip.conf")
    assert config.sections() == ["global"]
    assert dict(config["global"]) == {"index-url": _PIP_INDEX}


@pytest.mark.parametrize(
    "module, make_factory",
    [
        (
            osworld_container,
            partial(osworld_container.OSWorldContainerFactory, qcow2_path="/x.qcow2"),
        ),
        (
            osworld_2_container,
            partial(
                osworld_2_container.OSWorldV2ContainerFactory,
                qcow2_path="/x.qcow2",
                task_class_dir="/tc",
                assets_path="/assets",
            ),
        ),
    ],
    ids=["osworld", "osworld_2"],
)
def test_service_env_reaches_docker_run(monkeypatch, module, make_factory):
    docker_run = Mock()
    monkeypatch.setattr(module, "allocate_ports", lambda **_: (22000,))
    monkeypatch.setattr(module.subprocess, "run", Mock())  # the factory's pre-reap
    monkeypatch.setattr(module, "docker_run_detached", docker_run)

    container = make_factory(
        service_env={"GUEST_PIP_INDEX_URL": _PIP_INDEX}, session_id="s", task_id="t"
    ).build()
    for boot_step in ("_register", "_launch_server", "_wait_ready"):
        monkeypatch.setattr(container, boot_step, Mock())
    container._start_locked()

    assert docker_run.call_args.kwargs["env"]["GUEST_PIP_INDEX_URL"] == _PIP_INDEX


def _stub_reset(monkeypatch, tmp_path, server, calls):
    """Stub the guest steps, task loading and DesktopEnv so reset() records its steps;
    return its request body."""
    env = SimpleNamespace(
        reset=lambda task_config: calls.append("setup"),
        controller=SimpleNamespace(get_screenshot=lambda: None),
    )
    monkeypatch.setattr(server, "_env", None)
    monkeypatch.setattr(server, "_attached_desktop_env", lambda: env)
    monkeypatch.setattr(server, "_grow_guest_root", lambda: calls.append("grow"))
    monkeypatch.setattr(server, "_write_guest_pip_config", lambda: calls.append("pip"))
    if server is osworld_server:
        monkeypatch.setattr(server, "_task_json", lambda domain, task_id: {"instruction": "i"})
        return server.ResetBody(domain="d", task_id="t")
    (tmp_path / "task_t.py").touch()
    monkeypatch.setattr(server, "_TASK_CLASS_DIR", str(tmp_path))
    monkeypatch.setattr(server, "_load_task_from_file", lambda path: {"instruction": "i"})
    return server.ResetBody(task_id="t")


@both_servers
def test_reset_prepares_the_guest_before_task_setup(monkeypatch, tmp_path, server):
    calls = []
    body = _stub_reset(monkeypatch, tmp_path, server, calls)

    assert server.reset(body)["instruction"] == "i"
    assert calls == ["grow", "pip", "setup"]


@both_servers
@pytest.mark.parametrize(
    "step, done_before_failure",
    [("_grow_guest_root", []), ("_write_guest_pip_config", ["grow"])],
)
def test_failed_guest_step_fails_the_reset_before_task_setup(
    monkeypatch, tmp_path, server, step, done_before_failure
):
    calls = []
    body = _stub_reset(monkeypatch, tmp_path, server, calls)

    def fail():
        raise RuntimeError("guest step failed")

    monkeypatch.setattr(server, step, fail)

    with pytest.raises(RuntimeError, match="guest step failed"):
        server.reset(body)
    assert calls == done_before_failure
