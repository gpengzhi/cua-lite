"""Offline tests for the webarena_verified page surface (no browser, no sites)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from lite.gym.envs.webarena_verified.page import (
    PAGE_TOOL_NAMES,
    WebArenaVerifiedPageTools,
    page_observation_text,
    run_page_action,
)


def _page(elements: list[dict] | None = None, body: str = "") -> MagicMock:
    page = MagicMock()
    page.url = "http://localhost:8772/"
    page.title = AsyncMock(return_value="Store")
    page.evaluate = AsyncMock(side_effect=[elements or [], body])
    page.mouse.wheel = AsyncMock()
    page.wait_for_timeout = AsyncMock()
    locator = MagicMock(
        click=AsyncMock(), fill=AsyncMock(), press=AsyncMock(), select_option=AsyncMock()
    )
    page.locator = MagicMock(return_value=locator)
    page.test_locator = locator
    return page


def test_page_tools_are_the_element_tools():
    assert PAGE_TOOL_NAMES == {"click", "fill", "select_option", "hover", "scroll", "wait"}


def test_element_tools_take_an_integer_target():
    schemas = {
        s["function"]["name"]: s["function"]
        for s in WebArenaVerifiedPageTools.get_tool_schemas()
    }
    for name in ("click", "fill", "select_option", "hover"):
        params = schemas[name]["parameters"]
        assert params["properties"]["target"]["type"] == "integer"
        assert "target" in params["required"]
    assert schemas["fill"]["parameters"]["required"] == ["target", "text"]
    assert schemas["scroll"]["parameters"]["properties"]["direction"]["enum"] == ["up", "down"]


@pytest.mark.asyncio
async def test_observation_lists_elements_and_truncates_page_text():
    element = {
        "idx": 3,
        "tag": "a",
        "role": "",
        "name": "Cart",
        "placeholder": "",
        "value": "",
        "href": "/cart",
    }
    page = _page([element], "word " * 2000)

    text = await page_observation_text(page)

    assert text.startswith("URL: http://localhost:8772/\nTitle: Store\n\nInteractive elements:\n")
    assert '[3] a name="Cart" href=/cart' in text
    assert len(text.split("Visible page text (truncated):\n")[1]) == 4000


@pytest.mark.asyncio
async def test_observation_caps_the_element_list_at_150():
    elements = [
        {"idx": i, "tag": "a", "role": "", "name": "", "placeholder": "", "value": "", "href": ""}
        for i in range(200)
    ]
    text = await page_observation_text(_page(elements))
    assert "[149] a" in text and "[150] a" not in text


@pytest.mark.asyncio
async def test_click_targets_the_tagged_element():
    page = _page()
    assert await run_page_action(page, "click", {"target": 7}, [page]) is None
    page.locator.assert_called_once_with('[data-wa-idx="7"]')
    page.test_locator.click.assert_awaited_once_with(timeout=5000)


@pytest.mark.asyncio
async def test_fill_then_submits():
    page = _page()
    args = {"target": 1, "text": "shoes", "submit": True}
    assert await run_page_action(page, "fill", args, [page]) is None
    page.test_locator.fill.assert_awaited_once_with("shoes")
    page.test_locator.press.assert_awaited_once_with("Enter")


@pytest.mark.asyncio
async def test_select_option_passes_the_value():
    page = _page()
    args = {"target": 2, "value": "CA"}
    assert await run_page_action(page, "select_option", args, [page]) is None
    page.test_locator.select_option.assert_awaited_once_with("CA")


@pytest.mark.asyncio
async def test_scroll_direction_sets_the_wheel_sign():
    page = _page()
    await run_page_action(page, "scroll", {"direction": "up"}, [page])
    page.mouse.wheel.assert_awaited_once_with(0, -700)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "args", "expected"),
    [
        ("teleport", {}, "unknown action type: 'teleport'"),
        ("switch_tab", {"index": 5}, "invalid tab index 5"),
    ],
)
async def test_rejected_actions_return_a_model_visible_error(name, args, expected):
    page = _page()
    assert await run_page_action(page, name, args, [page]) == expected


@pytest.mark.asyncio
async def test_playwright_failures_come_back_as_error_text():
    page = _page()
    page.test_locator.click.side_effect = TimeoutError("Timeout 5000ms exceeded")
    error = await run_page_action(page, "click", {"target": 1}, [page])
    assert error == "TimeoutError: Timeout 5000ms exceeded"


@pytest.mark.asyncio
async def test_action_survives_a_page_it_closed():
    page = _page()
    page.wait_for_timeout = AsyncMock(side_effect=RuntimeError("Target page has been closed"))
    assert await run_page_action(page, "click", {"target": 1}, [page]) is None


@pytest.mark.asyncio
async def test_observation_survives_title_during_navigation():
    page = _page()
    page.title = AsyncMock(side_effect=RuntimeError("Execution context was destroyed"))
    assert "Title: \n" in await page_observation_text(page)
