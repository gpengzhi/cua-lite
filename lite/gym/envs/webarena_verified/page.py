"""Element-index surface of ``observation_mode: dom``.

Interactive-element extraction (``data-wa-idx`` tags), the text observation,
and the action semantics, error strings and settle waits, ported from our
in-house WebArena-Verified agent script (``llm_agent.py``; not part of the
upstream WebArena-Verified repo). ``main.py`` exposes the element tools below
through ``extra_tools`` and runs them with :func:`run_page_action`.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Literal

from lite.core.tools.calls import make_tool_call
from lite.core.tools.schemas import BaseTools, install_tool_schemas, tool

logger = logging.getLogger(__name__)

#: Settle after a successful action, and before every observation.
ACTION_SETTLE_MS = 800
OBSERVE_SETTLE_MS = 1000

_TARGET = "Index of the element in the 'Interactive elements' list, e.g. 12 for [12]."


@install_tool_schemas
class WebArenaVerifiedPageTools(BaseTools):
    """Element tools of ``observation_mode: dom``; ``target`` is an observed ``[idx]``."""

    @staticmethod
    @tool(target=_TARGET)
    def click(target: int) -> dict[str, Any]:
        """Click an interactive element."""
        return make_tool_call("click", {"target": target})

    @staticmethod
    @tool(
        target=_TARGET,
        text="Text that replaces the element's current value.",
        submit="Press Enter after filling.",
    )
    def fill(target: int, text: str, submit: bool = False) -> dict[str, Any]:
        """Fill a text input or textarea."""
        return make_tool_call("fill", {"target": target, "text": text, "submit": submit})

    @staticmethod
    @tool(target=_TARGET, value="Option value or visible label to select.")
    def select_option(target: int, value: str) -> dict[str, Any]:
        """Select an option of a <select> element."""
        return make_tool_call("select_option", {"target": target, "value": value})

    @staticmethod
    @tool(target=_TARGET)
    def hover(target: int) -> dict[str, Any]:
        """Hover over an interactive element."""
        return make_tool_call("hover", {"target": target})

    @staticmethod
    @tool(direction="Scroll direction.")
    def scroll(direction: Literal["up", "down"]) -> dict[str, Any]:
        """Scroll the page by about one screen section."""
        return make_tool_call("scroll", {"direction": direction})

    @staticmethod
    @tool()
    def wait() -> dict[str, Any]:
        """Wait briefly for the page to update."""
        return make_tool_call("wait")


PAGE_TOOL_NAMES = frozenset(WebArenaVerifiedPageTools.get_tool_names())

# Collect visible interactive elements and tag them with data-wa-idx for targeting.
EXTRACT_JS = """
() => {
  const sel = 'a[href], button, input, select, textarea, [onclick], [role="button"], '
    + '[role="link"], [role="textbox"], [role="checkbox"], [role="radio"], '
    + '[role="menuitem"], [role="tab"], [role="option"], [role="combobox"], [role="searchbox"]';
  const els = Array.from(document.querySelectorAll(sel)).filter(el => {
    const r = el.getBoundingClientRect();
    const st = window.getComputedStyle(el);
    return r.width > 0 && r.height > 0 && st.visibility !== 'hidden' && st.display !== 'none';
  });
  // Clear last round's tags first: hidden elements are not re-tagged, so a stale
  // data-wa-idx would collide with this round's numbering.
  document.querySelectorAll('[data-wa-idx]').forEach(el => el.removeAttribute('data-wa-idx'));
  els.forEach((el, i) => el.setAttribute('data-wa-idx', String(i)));
  // Only string values: e.g. <li value=3> has a numeric .value, and a form whose
  // input is named "title" exposes that element as form.title.
  const str = v => (typeof v === 'string' ? v : '');
  return els.map((el, i) => {
    const name = (str(el.getAttribute('aria-label')) || str(el.innerText) || str(el.value)
      || str(el.placeholder) || str(el.title)).trim().replace(/\\s+/g, ' ').slice(0, 100);
    return {
      idx: i,
      tag: el.tagName.toLowerCase(),
      role: el.getAttribute('role') || '',
      name,
      type: el.getAttribute('type') || '',
      placeholder: el.getAttribute('placeholder') || '',
      value: String(el.value || '').slice(0, 40),
      href: el.tagName === 'A' ? String(el.getAttribute('href') || '').slice(0, 140) : '',
    };
  });
}
"""


async def page_observation_text(page) -> str:
    """URL, title, up to 150 numbered interactive elements, and 4000 chars of page text."""
    try:
        elements = await page.evaluate(EXTRACT_JS)
    except Exception as e:  # noqa: BLE001 - page may be mid-navigation
        logger.warning(f"Element extraction failed: {e}")
        elements = []

    try:
        title = await page.title()
    except Exception:  # noqa: BLE001 - page may be mid-navigation
        title = ""
    lines = [f"URL: {page.url}", f"Title: {title}", "", "Interactive elements:"]
    for el in elements[:150]:
        bits = [f"[{el['idx']}] {el['tag']}"]
        if el["role"]:
            bits.append(f"role={el['role']}")
        if el["name"]:
            bits.append(f'name="{el["name"]}"')
        if el["placeholder"]:
            bits.append(f'placeholder="{el["placeholder"]}"')
        if el["value"]:
            bits.append(f'value="{el["value"]}"')
        if el["href"]:
            bits.append(f"href={el['href']}")
        lines.append(" ".join(bits))

    try:
        text = await page.evaluate("() => document.body ? document.body.innerText : ''")
    except Exception:  # noqa: BLE001
        text = ""
    text = " ".join(text.split())[:4000]
    lines += ["", "Visible page text (truncated):", text]
    return "\n".join(lines)


async def run_page_action(page, name: str, args: dict[str, Any], open_pages: list) -> str | None:
    """Run one element tool or dom-mode nav tool; return an error string, or None on success.

    ``name`` is a :data:`PAGE_TOOL_NAMES` tool or ``goto``/``back``/``switch_tab``.
    ``switch_tab`` brings the tab to the front; the caller makes it the observed page.
    Settle waits use ``asyncio.sleep`` so a page the action closed does not raise.
    """
    try:
        if name in ("click", "fill", "select_option", "hover"):
            loc = page.locator(f'[data-wa-idx="{int(args["target"])}"]')
            if name == "click":
                await loc.click(timeout=5000)
            elif name == "fill":
                await loc.fill(str(args.get("text", "")))
                if args.get("submit"):
                    await loc.press("Enter")
            elif name == "select_option":
                await loc.select_option(str(args.get("value", "")))
            else:
                await loc.hover(timeout=5000)
        elif name == "scroll":
            await page.mouse.wheel(0, -700 if args.get("direction") == "up" else 700)
        elif name == "wait":
            await asyncio.sleep(1.5)
        elif name == "goto":
            await page.goto(str(args.get("url", "")), wait_until="domcontentloaded", timeout=30000)
        elif name == "back":
            await page.go_back(wait_until="domcontentloaded", timeout=30000)
        elif name == "switch_tab":
            idx = int(args.get("index", 0))
            if not 0 <= idx < len(open_pages):
                return f"invalid tab index {idx}"
            await open_pages[idx].bring_to_front()
        else:
            return f"unknown action type: {name!r}"
    except Exception as e:  # noqa: BLE001 - reported to the model, episode continues
        return f"{type(e).__name__}: {e}"
    await asyncio.sleep(ACTION_SETTLE_MS / 1000)
    return None
