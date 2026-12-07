"""webarena_verified per-episode site containers (container.py): naming, boot argv, readiness.

Run:
    uv run pytest tests/gym/envs/webarena_verified/test_webarena_verified_container.py
"""

from __future__ import annotations

import re
import subprocess
from types import SimpleNamespace

import pytest
import requests

from lite.gym.envs.webarena_verified import container as c
from lite.gym.errors import (
    CapacityExhausted,
    EnvDepsMissingError,
    TrueInfraFailure,
    is_retryable,
)
from lite.gym.utils.config.identity import EnvIdentity
from lite.gym.utils.config.naming import container_name_prefix, match_pattern


@pytest.fixture()
def site(monkeypatch):
    """A factory for unstarted containers on host port 27042, kept out of the atexit reaper."""
    monkeypatch.setattr(c, "allocate_ports", lambda **kw: [27042])
    monkeypatch.setattr(c.WebArenaSiteContainer, "_register", lambda self: None)

    def make(name: str):
        return c.new_site_container(
            name,
            task_id="389",
            identity=EnvIdentity(session_id="sess", server_port=30200),
            boot_timeout=5.0,
        )

    return make


def test_every_site_container_is_reaper_visible_in_the_server_scope(site):
    gitlab = site("gitlab")
    prefix = container_name_prefix(server_port=30200, token_hash=None)
    assert re.search(match_pattern(prefix, "webarena_verified"), gitlab.name)
    assert gitlab.name.startswith(prefix) and "-389-gitlab-" in gitlab.name
    assert gitlab.api_port == 27042 and gitlab._ports_owned == (27042,)
    assert gitlab.base_url == "http://localhost:27042"


@pytest.mark.parametrize(
    "name,container_port",
    [("shopping", 80), ("shopping_admin", 80), ("reddit", 80), ("gitlab", 27042)],
)
def test_start_publishes_the_site_on_localhost_and_tells_it_its_url(
    site, monkeypatch, name, container_port
):
    container = site(name)
    runs: list[dict] = []
    monkeypatch.setattr(c, "docker_run_detached", lambda **kw: runs.append(kw))
    monkeypatch.setattr(container, "_wait_ready", lambda path: runs.append({"ready": path}))
    container.start()
    run, ready = runs
    assert run["name"] == container.name and run["image"] == c.SITE_IMAGES[name].image
    # GitLab's nginx listens on its external URL's port; the others on 80.
    assert run["ports"] == ((27042, container_port),)
    assert run["host_ip"] == "127.0.0.1"  # the images accept auto-login headers
    assert run["env"] == {"WA_ENV_CTRL_EXTERNAL_SITE_URL": "http://localhost:27042"}
    assert ready == {"ready": c.SITE_IMAGES[name].ready_path}


def test_start_publishes_after_docker_run_and_before_readiness(site, monkeypatch):
    container = site("reddit")
    events: list[str] = []
    monkeypatch.setattr(c, "docker_run_detached", lambda **kw: events.append("run"))
    monkeypatch.setattr(container, "_wait_ready", lambda path: events.append("ready"))
    container.start(on_started=lambda: events.append("started"))
    assert events == ["run", "started", "ready"]


def test_a_failed_docker_run_is_a_retryable_infra_failure(site, monkeypatch):
    container = site("reddit")

    def exit_125(**kw):
        raise RuntimeError("docker run x failed (exit 125): port is already allocated")

    monkeypatch.setattr(c, "docker_run_detached", exit_125)
    with pytest.raises(TrueInfraFailure, match="reddit container boot failed") as raised:
        container.start()
    assert is_retryable(raised.value)


def test_wait_ready_polls_until_the_ready_page_answers_200(site, monkeypatch):
    container = site("shopping")
    answers = iter(
        [
            requests.ConnectionError("refused"),
            SimpleNamespace(status_code=302),
            SimpleNamespace(status_code=200),
        ]
    )
    seen: list[tuple[str, dict]] = []
    sessions: list[requests.Session] = []

    class Probe(requests.Session):
        def __init__(self):
            super().__init__()
            sessions.append(self)

        def get(self, url, **kw):
            seen.append((url, kw))
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer

    monkeypatch.setattr(c.requests, "Session", Probe)
    monkeypatch.setattr(c.time, "sleep", lambda s: None)
    monkeypatch.setattr(c.WebArenaSiteContainer, "_container_status", lambda self: "running")
    container._wait_ready("/customer/account/login")
    assert [url for url, _ in seen] == ["http://localhost:27042/customer/account/login"] * 3
    assert all(kw["allow_redirects"] is False for _, kw in seen)
    # One session per wait (no cookies shared between containers on localhost),
    # and no proxy from the environment.
    (probe,) = sessions
    assert probe.trust_env is False


def test_a_site_still_booting_at_the_deadline_is_warming(site, monkeypatch):
    container = site("gitlab")
    container.boot_timeout = 0.0
    with pytest.raises(CapacityExhausted, match="gitlab .* not ready in 0s"):
        container._wait_ready("/users/sign_in")


def test_a_container_that_exited_fails_before_the_boot_deadline(site, monkeypatch):
    container = site("gitlab")
    monkeypatch.setattr(c.WebArenaSiteContainer, "_container_status", lambda self: "exited")
    monkeypatch.setattr(
        c.WebArenaSiteContainer, "_container_log_tail", lambda self, lines=20: "boom"
    )
    with pytest.raises(TrueInfraFailure, match=r"is exited.*docker logs: boom"):
        container._wait_ready("/users/sign_in")


def test_image_present_missing_docker_is_a_deps_error(monkeypatch):
    def missing_cli(*args, **kwargs):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(c.subprocess, "run", missing_cli)
    with pytest.raises(EnvDepsMissingError, match="docker CLI not found"):
        c.image_present("am1n3e/webarena-verified-reddit:latest")


def test_image_present_timeout_is_warming(monkeypatch):
    def hung_cli(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 30)

    monkeypatch.setattr(c.subprocess, "run", hung_cli)
    with pytest.raises(CapacityExhausted, match="timed out"):
        c.image_present("am1n3e/webarena-verified-reddit:latest")


def test_start_missing_docker_is_a_deps_error(site, monkeypatch):
    container = site("reddit")

    def missing_cli(**kwargs):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(c, "docker_run_detached", missing_cli)
    with pytest.raises(EnvDepsMissingError, match="docker CLI not found"):
        container.start()
