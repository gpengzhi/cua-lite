"""Offline ``step()`` tests of the webarena_verified dom surface (mock pages, no browser)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from lite.core.messages.final import make_no_tool_call_final_actions
from lite.core.tools.calls import make_tool_call
from lite.gym.errors import EnvDepsMissingError

try:
    from lite.gym.envs.webarena_verified.main import (
        LocalWebArenaVerifiedEnv,
        _extract_json_object,
    )
except EnvDepsMissingError as e:  # the task catalog is built locally (.cache is gitignored)
    pytest.skip(str(e), allow_module_level=True)

ANSWER = '{"task_type": "RETRIEVE", "status": "SUCCESS", "retrieved_data": ["x"]}'
TOOLS = ["click", "fill", "select_option", "hover", "scroll", "wait", "goto", "back",
         "switch_tab", "response"]


def _page(url: str) -> MagicMock:
    page = MagicMock(url=url)
    page.title = AsyncMock(return_value="t")
    page.evaluate = AsyncMock(side_effect=lambda js: [] if "querySelectorAll" in js else "body")
    page.bring_to_front = AsyncMock()
    page.goto = AsyncMock()
    return page


def _env(tmp_path, *pages) -> LocalWebArenaVerifiedEnv:
    env = LocalWebArenaVerifiedEnv(
        task={"task_id": 1, "sites": ["shopping"], "intent_template_id": 1,
              "start_urls": [p.url for p in pages], "instruction": "do it", "mutating": False},
        observation_mode="dom",
        extra_tools=TOOLS,
        valid_actions=[],
        skip_eval=True,
    )
    env._episode_root = tmp_path
    env.task_dir.mkdir()
    env._context = MagicMock(pages=list(pages))
    env._page = pages[0]
    env._pages = list(pages)
    env._site_config = {"environments": {}}
    env._take_screenshot = AsyncMock(return_value=None)
    return env


def _call(name: str, **args) -> dict:
    return make_tool_call(name, args, call_id="call_1")


@pytest.mark.parametrize(
    ("text", "expected_type"),
    [
        (ANSWER, "RETRIEVE"),
        (f"Done:\n{ANSWER}", "RETRIEVE"),
        (f'```json\n{{"task_type": "EXAMPLE"}}\n```\n```json\n{ANSWER}\n```', "RETRIEVE"),
        ('{"name": "click", "arguments": {"target": 3}}', None),
        ('{"action": "click", "target": 3}', None),
        ('{"task_type": "RETRIEVE", "status": null}', None),
        (f"Maybe {ANSWER} but let me check again", None),
        ("no json here", None),
    ],
)
def test_extract_json_object_requires_a_response_shape(text, expected_type):
    parsed = _extract_json_object(text)
    assert (parsed["task_type"] if parsed else None) == expected_type


@pytest.mark.asyncio
async def test_switch_tab_changes_the_observed_page(tmp_path):
    first, second = _page("http://a/1"), _page("http://a/2")
    env = _env(tmp_path, first, second)

    result = await env.step([_call("switch_tab", index=1)])

    assert env._page is second
    second.bring_to_front.assert_awaited_once()
    text = result.results[0].text
    assert "URL: http://a/2" in text
    assert "0: http://a/1, 1 (active): http://a/2" in text


@pytest.mark.asyncio
async def test_switch_tab_out_of_range_keeps_the_page_and_reports(tmp_path):
    first = _page("http://a/1")
    env = _env(tmp_path, first)

    result = await env.step([_call("switch_tab", index=5)])

    assert env._page is first
    assert result.results[0].error == "invalid tab index 5"


@pytest.mark.asyncio
async def test_relative_goto_resolves_against_the_current_page(tmp_path):
    page = _page("http://localhost:8772/a/b")
    env = _env(tmp_path, page)

    await env.step([_call("goto", url="/p2")])

    assert page.goto.await_args.args[0] == "http://localhost:8772/p2"


@pytest.mark.asyncio
async def test_invalid_response_call_is_retried_with_paired_feedback(tmp_path):
    env = _env(tmp_path, _page("http://a/1"))

    result = await env.step([_call("response", text="all done")])

    assert not result.terminated
    assert result.results[0].tool_call_id == "call_1"
    assert "not a valid response JSON" in result.results[0].error
    assert "URL: http://a/1" in result.results[0].text


@pytest.mark.asyncio
async def test_no_tool_call_reply_without_json_is_retried_unpaired(tmp_path):
    env = _env(tmp_path, _page("http://a/1"))

    result = await env.step(make_no_tool_call_final_actions("still thinking"))

    assert not result.terminated
    assert result.results[0].tool_call_id is None
    assert result.results[0].text.startswith("Your reply was not a valid response JSON")


@pytest.mark.asyncio
async def test_valid_response_ends_the_episode(tmp_path):
    env = _env(tmp_path, _page("http://a/1"))

    result = await env.step([_call("response", text=ANSWER)])

    assert result.terminated
    assert env._agent_response()["status"] == "SUCCESS"
