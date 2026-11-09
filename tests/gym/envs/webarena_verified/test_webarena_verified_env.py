"""Offline tests for the webarena_verified env: reset, terminate, grading, cleanup, health.

No browser and no sites: ``playwright.async_api`` is a fake whose pages return a
fixed frame and page text, the catalog holds one task, and the official grader is
a stub script that scores a response with ``status == "SUCCESS"`` as 1.0. Unlike
``test_webarena_verified_step.py`` these run without a built ``.cache/`` catalog.
"""

from __future__ import annotations

import importlib
import io
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from PIL import Image

from lite.core.messages.final import make_no_tool_call_final_actions
from lite.core.tools.calls import make_tool_call
from lite.gym.envs.webarena_verified import page as page_module
from lite.gym.errors import EnvDepsMissingError

_MAIN = "lite.gym.envs.webarena_verified.main"
_SITE = "http://localhost:8772"
_TASK = {
    "task_id": 7,
    "intent_template_id": 1,
    "sites": ["shopping"],
    "intent": "Find the cheapest candle",
    "start_urls": [f"{_SITE}/"],
    "instruction": "## Task Input\nFind the cheapest candle.",
    "mutating": False,
}
_SITE_CONFIG = {
    "environments": {
        "__SHOPPING__": {
            "urls": [_SITE],
            "use_header_login": True,
            "credentials": {"username": "emma", "password": "pw"},
        }
    }
}
_ANSWER = (
    '{"task_type": "RETRIEVE", "status": "SUCCESS", "retrieved_data": ["Candle"], '
    '"error_details": null}'
)

# Stands in for `webarena-verified eval-tasks --task-ids N --output-dir D --config C`.
_GRADER = """\
import json, os, sys, time
from pathlib import Path
if os.environ.get("FAKE_GRADER_FAIL"):
    sys.exit("grader crashed")
args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
if os.environ.get("FAKE_GRADER_HANG"):
    print("grading task", args["--task-ids"], flush=True)
    time.sleep(60)
task_dir = Path(args["--output-dir"]) / args["--task-ids"]
ok = json.loads((task_dir / "agent_response.json").read_text()).get("status") == "SUCCESS"
result = {"status": "SUCCESS" if ok else "FAILURE", "score": float(ok)}
(task_dir / "eval_result.json").write_text(json.dumps(result))
"""


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def wav(monkeypatch, tmp_path):
    """``main`` imported against a one-task catalog and the stub grader, in an isolated registry."""
    from lite.gym.utils import config as env_config

    registry_mod = importlib.import_module("lite.gym.registry")
    for name in ("_env_make_kwargs", "_env_supported_kwargs", "_families", "_import_locks",
                 "_imported", "_imported_remote_urls", "_services", "_specs", "_splits"):
        monkeypatch.setattr(registry_mod, name, {})
    for name in ("_declared_env_ids", "_services_started", "_tasks_registered"):
        monkeypatch.setattr(registry_mod, name, set())
    monkeypatch.delenv("CUA_LITE_ENV_SERVER_URL", raising=False)
    # Importing main below also binds it on the package; undo that with the rest.
    package = importlib.import_module("lite.gym.envs.webarena_verified")
    monkeypatch.setattr(package, "main", getattr(package, "main", None), raising=False)

    grader = tmp_path / "webarena-verified"
    grader.write_text(f"#!{sys.executable}\n{_GRADER}")
    grader.chmod(0o755)
    (tmp_path / "tasks.json").write_text(json.dumps([_TASK]))
    (tmp_path / "site_config.json").write_text(json.dumps(_SITE_CONFIG))
    default = Path(page_module.__file__).parent / "configs" / "default.yaml"
    config = yaml.safe_load(default.read_text())
    config["env_kwargs"]["post_action_delay"] = 0.0
    monkeypatch.setenv("HOME", str(tmp_path))
    config["server_kwargs"].update(
        tasks_file=str(tmp_path / "tasks.json"),
        site_config_file=str(tmp_path / "site_config.json"),
        grader_bin="~/webarena-verified",  # as the health() install hint suggests
    )
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.setenv("WEBARENA_VERIFIED_CONFIG", str(tmp_path / "config.yaml"))
    monkeypatch.delitem(sys.modules, _MAIN, raising=False)
    env_config.load.cache_clear()
    yield importlib.import_module(_MAIN)
    sys.modules.pop(_MAIN, None)
    env_config.load.cache_clear()


@pytest.fixture()
def browser(monkeypatch):
    """A fake ``playwright.async_api``; every new page shows the shopping home page."""
    context = MagicMock(pages=[])

    async def new_page():
        page = MagicMock(url=f"{_SITE}/")
        page.goto = AsyncMock()
        page.title = AsyncMock(return_value="One Stop Market")
        page.screenshot = AsyncMock(return_value=_png())
        page.evaluate = AsyncMock(
            side_effect=lambda script: [] if "querySelectorAll" in script else "Welcome"
        )
        page.wait_for_timeout = AsyncMock()
        page.bring_to_front = AsyncMock()
        page.is_closed = MagicMock(return_value=False)
        context.pages.append(page)
        return page

    context.new_page = AsyncMock(side_effect=new_page)
    context.add_init_script = AsyncMock()
    context.close = AsyncMock()
    chromium = MagicMock(new_context=AsyncMock(return_value=context), close=AsyncMock())
    playwright = MagicMock(stop=AsyncMock())
    playwright.chromium.launch = AsyncMock(return_value=chromium)
    api = types.ModuleType("playwright.async_api")
    api.async_playwright = lambda: MagicMock(start=AsyncMock(return_value=playwright))
    monkeypatch.setitem(sys.modules, "playwright", types.ModuleType("playwright"))
    monkeypatch.setitem(sys.modules, "playwright.async_api", api)
    return SimpleNamespace(playwright=playwright, chromium=chromium, context=context)


def _response(env) -> dict:
    return json.loads((env.task_dir / "agent_response.json").read_text())


@pytest.mark.asyncio
async def test_reset_resolves_only_site_hosts_records_the_har_and_logs_in(wav, browser, tmp_path):
    env = wav.LocalWebArenaVerifiedEnv(
        task=_TASK, cursor=False, extra_tools=["response"], trajectory_dir=str(tmp_path / "runs")
    )
    obs = await env.reset()

    launch_args = browser.playwright.chromium.launch.await_args.kwargs["args"]
    assert "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost" in launch_args
    context_kwargs = browser.chromium.new_context.await_args.kwargs
    assert context_kwargs["record_har_path"] == str(env.task_dir / "network.har")
    assert context_kwargs["extra_http_headers"] == {"X-M2-Customer-Auto-Login": "emma:pw"}
    browser.context.pages[0].goto.assert_awaited_once()
    assert obs.text.startswith(_TASK["instruction"]) and obs.image
    await env.close()


@pytest.mark.asyncio
async def test_terminate_asks_for_the_response_json_once_then_ends_unanswered(
    wav, browser, tmp_path
):
    env = wav.LocalWebArenaVerifiedEnv(
        task=_TASK,
        cursor=False,
        extra_tools=["response", "terminate"],
        trajectory_dir=str(tmp_path / "runs"),
    )
    await env.reset()

    first = await env.step([make_tool_call("terminate", {"status": "success"}, call_id="c1")])
    assert not first.terminated and first.reward is None
    assert first.results[0].error == wav._JSON_REQUEST

    second = await env.step([make_tool_call("terminate", {"status": "success"}, call_id="c2")])
    assert second.terminated and second.reward == 0.0
    assert _response(env)["status"] == "UNKNOWN_ERROR"
    assert _response(env)["error_details"].startswith("terminate(")
    await env.close()


@pytest.mark.asyncio
async def test_a_grader_crash_raises_instead_of_scoring_zero(wav, browser, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_GRADER_FAIL", "1")
    env = wav.LocalWebArenaVerifiedEnv(
        task=_TASK, cursor=False, extra_tools=["response"], trajectory_dir=str(tmp_path / "runs")
    )
    await env.reset()
    with pytest.raises(RuntimeError, match="eval-tasks failed for task 7 .*grader crashed"):
        await env.step(make_no_tool_call_final_actions(_ANSWER))
    assert "grader crashed" in (env.task_dir / "grader.log").read_text()
    await env.close()


@pytest.mark.asyncio
async def test_a_grader_timeout_raises_with_its_partial_output(wav, browser, monkeypatch):
    monkeypatch.setenv("FAKE_GRADER_HANG", "1")
    monkeypatch.setattr(wav, "_GRADER_TIMEOUT_S", 1.0)
    env = wav.LocalWebArenaVerifiedEnv(
        task=_TASK, cursor=False, extra_tools=["response"], trajectory_dir=""
    )
    await env.reset()
    with pytest.raises(RuntimeError, match=r"task 7 \(timed out after 1 s\): grading task 7$"):
        await env.step(make_no_tool_call_final_actions(_ANSWER))
    assert "grading task 7" in (env.task_dir / "grader.log").read_text()
    await env.close()


@pytest.mark.asyncio
async def test_trajectory_dir_expands_home(wav, browser, tmp_path):
    env = wav.LocalWebArenaVerifiedEnv(
        task=_TASK, cursor=False, extra_tools=["response"], trajectory_dir="~/runs"
    )
    await env.reset()
    assert env.task_dir.parent.parent == tmp_path / "runs"  # the fixture's HOME
    await env.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("keep", [False, True])
async def test_close_deletes_a_temp_episode_root_and_keeps_a_trajectory_dir(
    wav, browser, tmp_path, keep
):
    trajectory_dir = str(tmp_path / "runs") if keep else ""
    env = wav.LocalWebArenaVerifiedEnv(
        task=_TASK, cursor=False, extra_tools=["response"], trajectory_dir=trajectory_dir
    )
    await env.reset()
    result = await env.step(make_no_tool_call_final_actions(_ANSWER))
    eval_result = env.task_dir / "eval_result.json"
    assert result.reward == 1.0 and eval_result.exists()

    await env.close()
    assert eval_result.exists() is keep


def test_health_names_the_missing_playwright_and_grader(wav, monkeypatch):
    services = wav.WebArenaVerifiedServices()
    monkeypatch.setattr(wav.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(EnvDepsMissingError, match="playwright is not installed"):
        services.health("webarena_verified")

    monkeypatch.setattr(wav.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(wav, "_GRADER_BIN", "/nonexistent/webarena-verified")
    with pytest.raises(EnvDepsMissingError, match="server_kwargs.grader_bin"):
        services.health("webarena_verified")

    monkeypatch.setattr(wav, "_GRADER_BIN", sys.executable)
    services.health("webarena_verified")


def test_task_metadata_carries_mutating_for_the_read_write_split(wav):
    assert wav._task_metadata(_TASK).others["mutating"] is False
    assert wav._task_metadata({**_TASK, "mutating": True}).others["mutating"] is True
