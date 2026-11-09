"""WebArena-Verified CUA-Lite wrapper.

REMOTE browser env: the WebArena-Verified sites (shopping, shopping_admin, reddit,
gitlab, wikipedia, map) run outside CUA-Lite -- started with the official
``webarena-verified env start`` CLI or ``docker run`` -- and this env drives a
host-side Playwright Chromium against them, one browser per episode.

Per episode it records the Playwright HAR the official grader reads, logs in
(HTTP auto-login headers where the optimized images support them, GitLab form
login otherwise), opens every task start URL as its own tab, and exposes a
screenshot + [0,1000] coordinate surface. The final reply is parsed as the
WebArena-Verified response JSON and scored by the official CLI
(``webarena-verified eval-tasks``) once the HAR is flushed.

Prerequisites:
    uv run python lite/gym/envs/webarena_verified/scripts/build_tasks.py \
        --repo <webarena-verified checkout> --site-config <config.json>

Usage:
    uv run python -c "import lite.gym as gym; print(gym.registry.task_ids('webarena_verified'))"
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import urljoin, urlsplit, urlunsplit

from lite.core.metadata import LiteCUAMetadata
from lite.core.tools.calls import RuntimeEnvAction
from lite.core.tools.extra_tools import LiteBrowserNavToolSet, LiteFinishToolSet
from lite.core.tools.schemas import BaseTools, tool_schema_name
from lite.gym.base import LiteBaseEnv
from lite.gym.envs.webarena_verified.page import (
    OBSERVE_SETTLE_MS,
    PAGE_TOOL_NAMES,
    WebArenaVerifiedPageTools,
    page_observation_text,
    run_page_action,
)
from lite.gym.errors import EnvDepsMissingError
from lite.gym.registry import register, registry
from lite.gym.services import BackendFamily, EnvServices, register_family, register_services
from lite.gym.types import (
    EXECUTED_ACTIONS_INFO_KEY,
    LiteEnvObservation,
    LiteEnvStepResult,
    LiteExecutedAction,
)
from lite.gym.utils import config as env_config
from lite.gym.utils.backend.coordinate import norm_to_pixel
from lite.gym.utils.backend.model_inputs import coerce_model_duration, project_model_keys
from lite.gym.utils.feedback.errors import (
    MODEL_ACTION_ERROR_TYPES,
    ToolErrorFeedback,
    append_feedback,
    current_feedback,
    error_only_feedback,
    record_model_action_error,
    record_tool_execution_error,
    unsupported_action_message,
)
from lite.gym.utils.feedback.ingress import (
    invalid_action_message,
    is_active_extra_tool_call,
    prepare_env_tool_calls,
    standalone_tool_call_feedback_with_reason,
)
from lite.gym.utils.feedback.results import (
    build_tool_results_from_decisions,
    ordered_tool_call_ids,
)
from lite.gym.utils.feedback.surface import (
    copy_valid_actions,
    resolve_extra_tools,
    resolve_valid_actions,
)
from lite.gym.wrappers import overlay_cursor_px
from lite.utils.image import encode_png

logger = logging.getLogger(__name__)

ENV_DIR = str(Path(__file__).parent)
CFG = env_config.load(ENV_DIR)

# ---------------------------------------------------------------------------
# Config defaults (configs/default.yaml is the single source of truth)
# ---------------------------------------------------------------------------
_MAX_STEPS = int(CFG.env_kwargs["max_steps"])
_STEP_TIMEOUT = CFG.env_kwargs["step_timeout"]
_POST_ACTION_DELAY = CFG.env_kwargs["post_action_delay"]
_DISPLAY_RESOLUTION = tuple(CFG.env_kwargs["display_resolution"])
_HEADLESS = CFG.env_kwargs["headless"]
_EXTRA_TOOLS = CFG.env_kwargs["extra_tools"]
_INSTRUCTION_SUFFIX = CFG.env_kwargs["instruction_suffix"]
_TRAJECTORY_DIR = CFG.env_kwargs["trajectory_dir"]
_SKIP_EVAL = bool(CFG.env_kwargs["skip_eval"])
_OBSERVATION_MODE = CFG.env_kwargs["observation_mode"]
_DEVICE_SCALE_FACTOR = float(CFG.env_kwargs["device_scale_factor"])
_BLOCK_EXTERNAL_HOSTS = bool(CFG.env_kwargs["block_external_hosts"])

_CACHE_DIR = Path(ENV_DIR) / ".cache"
_TASKS_FILE = Path(CFG.server_kwargs["tasks_file"] or _CACHE_DIR / "tasks.json").expanduser()
_SITE_CONFIG_FILE = Path(
    CFG.server_kwargs["site_config_file"] or _CACHE_DIR / "site_config.json"
).expanduser()
_GRADER_BIN = os.path.expanduser(CFG.server_kwargs["grader_bin"])
_GRADER_TIMEOUT_S = float(CFG.server_kwargs["grader_timeout_s"])
_PAGE_LOAD_TIMEOUT_MS = float(CFG.server_kwargs["page_load_timeout_s"]) * 1000

_ENV_ID = "webarena_verified"
_INSTALL_HINT = (
    "uv run python lite/gym/envs/webarena_verified/scripts/build_tasks.py "
    "--repo <webarena-verified checkout> --site-config <config.json>"
)
_README = "lite/gym/envs/webarena_verified/README.md"

#: Nav tools this env executes. WebArena tasks open 1-3 start tabs, so the tab
#: tools are wired too (online_mind2web forces single-tab browsing instead).
_NAV_TOOLS: tuple[str, ...] = ("goto", "back", "forward", "new_tab", "switch_tab", "close_tab")

#: Calls ``observation_mode: dom`` runs with the semantics of our in-house agent script
#: (``run_page_action``); other nav tools use the shared dispatch below.
_DOM_ROUTED_TOOLS = PAGE_TOOL_NAMES | {"goto", "back", "switch_tab"}

#: HTTP auto-login headers baked into the WebArena-Verified optimized images.
_AUTO_LOGIN_HEADERS = {
    "shopping": "X-M2-Customer-Auto-Login",
    "shopping_admin": "X-M2-Admin-Auto-Login",
    "reddit": "X-Postmill-Auto-Login",
}

_VALID_ACTIONS = resolve_valid_actions(
    CFG.env_kwargs["valid_actions"],
    env_name=_ENV_ID,
    platform="browser",
)


class WebArenaVerifiedTools(BaseTools):
    """What webarena_verified declares beyond the GUI surface: browser nav + tab
    tools, and the page-element tools of ``observation_mode: dom``.

    ``response``/``terminate`` are resolved centrally and must NOT be listed.
    """

    _SCHEMAS: ClassVar[dict[str, dict[str, Any]]] = {
        tool_schema_name(schema): schema
        for schema in [
            *LiteBrowserNavToolSet.get_tool_schemas(include=list(_NAV_TOOLS)),
            *WebArenaVerifiedPageTools.get_tool_schemas(),
        ]
    }


_KNOWN_STANDALONE_TOOL_NAMES = (
    WebArenaVerifiedTools.get_tool_names() | LiteFinishToolSet.get_tool_names()
)

#: Sent back when a dom-mode answer is not a response JSON; the episode continues
#: until max_steps. Our in-house agent script re-prompts the same way.
_JSON_RETRY_TEXT = (
    "Your reply was not a valid response JSON (it needs `task_type` and `status`). Reply "
    "again: call `response` with ONLY the final response JSON as its text, or keep working "
    "on the task with a tool call."
)

_JSON_REQUEST = (
    "terminate does not submit an answer. Every task is scored on the final response "
    "JSON: reply now with only that JSON (task_type, status, retrieved_data, "
    "error_details) and no tool call. Calling terminate again ends the task without an answer."
)

# Headless Chromium draws a native <select> popup into the screenshot, but mouse
# clicks on its options never reach it: the popup closes and the value is
# unchanged, so a coordinate agent sees a list it cannot pick from. This init
# script replaces the native popup with an in-page list of the same options;
# picking a row sets the <select> value and fires input/change like a real pick.
_SELECT_POPUP_JS = r"""
(() => {
  const ID = '__cua_select_popup';
  const remove = () => { const o = document.getElementById(ID); if (o) o.remove(); };
  document.addEventListener('mousedown', (e) => {
    const pop = document.getElementById(ID);
    if (pop && pop.contains(e.target)) return;
    remove();
    const sel = e.target instanceof Element ? e.target.closest('select') : null;
    if (!sel || sel.multiple || sel.size > 1 || sel.disabled) return;
    e.preventDefault();
    sel.focus();
    const r = sel.getBoundingClientRect();
    const box = document.createElement('div');
    box.id = ID;
    Object.assign(box.style, {
      position: 'fixed', left: r.left + 'px', top: r.bottom + 'px',
      minWidth: r.width + 'px', maxHeight: '320px', overflowY: 'auto',
      background: '#fff', border: '1px solid #767676', zIndex: 2147483647,
      font: getComputedStyle(sel).font, boxShadow: '0 2px 6px rgba(0,0,0,.25)',
    });
    for (const child of sel.children) {
      const group = child.tagName === 'OPTGROUP' ? child : null;
      const opts = group ? Array.from(group.children) : [child];
      if (group) {
        const h = document.createElement('div');
        h.textContent = group.label;
        Object.assign(h.style, { padding: '2px 6px', fontWeight: 'bold' });
        box.appendChild(h);
      }
      for (const opt of opts) {
        if (opt.tagName !== 'OPTION') continue;
        const row = document.createElement('div');
        row.textContent = opt.text;
        const picked = opt.index === sel.selectedIndex;
        Object.assign(row.style, {
          padding: group ? '2px 6px 2px 16px' : '2px 6px', whiteSpace: 'nowrap',
          cursor: 'default', color: opt.disabled ? '#999' : '#000',
          background: picked ? '#1a73e8' : '#fff',
        });
        if (picked) row.style.color = '#fff';
        row.addEventListener('mousedown', (ev) => {
          ev.preventDefault();
          ev.stopPropagation();
          if (opt.disabled) return;
          sel.selectedIndex = opt.index;
          sel.dispatchEvent(new Event('input', { bubbles: true }));
          sel.dispatchEvent(new Event('change', { bubbles: true }));
          remove();
        });
        box.appendChild(row);
      }
    }
    document.body.appendChild(box);
  }, true);
  window.addEventListener('scroll', remove, true);
  document.addEventListener('keydown', remove, true);
})();
"""


# ---------------------------------------------------------------------------
# Task catalog + site config
# ---------------------------------------------------------------------------
def _load_tasks() -> list[dict[str, Any]]:
    if not _TASKS_FILE.exists():
        raise EnvDepsMissingError(
            what=f"webarena_verified task catalog missing: {_TASKS_FILE}",
            install=_INSTALL_HINT,
            see=_README,
        )
    return json.loads(_TASKS_FILE.read_text())


def _site_env(site_config: dict[str, Any], site: str) -> dict[str, Any]:
    return site_config["environments"][f"__{site.upper()}__"]


def _site_base_url(site_config: dict[str, Any], site: str) -> str:
    env = _site_env(site_config, site)
    return env["urls"][env.get("active_url_idx") or 0].rstrip("/")


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """The final response JSON from a reply: plain, fenced, or closing a line of prose.

    A candidate counts only with a string ``status`` and ``task_type`` (or its
    upstream alias ``performed_operation``), so tool-call text and format examples
    are skipped. JSON in the middle of prose is a draft, so it does not count.
    """
    candidates = [text.strip()]
    for chunk in text.split("```")[1::2]:
        chunk = chunk.strip()
        candidates.append(chunk[4:].strip() if chunk.startswith("json") else chunk)
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end and text.rstrip().endswith("}"):
        candidates.append(text[start : end + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(obj, dict)
            and isinstance(obj.get("status"), str)
            and isinstance(obj.get("task_type", obj.get("performed_operation")), str)
        ):
            return obj
    return None


def _task_metadata(task: dict[str, Any]) -> LiteCUAMetadata:
    return LiteCUAMetadata(
        dims=("browser", "use"),
        extra_tool_schemas=resolve_extra_tools(
            _EXTRA_TOOLS,
            tools=WebArenaVerifiedTools,
            env_name=_ENV_ID,
        ),
        valid_actions=copy_valid_actions(_VALID_ACTIONS),
        # ``mutating``: the task writes site state (expected task_type MUTATE). Run those
        # serially in task-id order, which already is BrowserGym's curated depends_on
        # order for this benchmark (every parent has a lower id); see the README.
        others={
            "sites": list(task["sites"]),
            "intent_template_id": task["intent_template_id"],
            "mutating": task["mutating"],
        },
    )


def _capture(frames: list, png: bytes | None) -> None:
    """Append a captured frame; a failed capture leaves the turn text-only."""
    if png is not None:
        frames.append(png)


# ---------------------------------------------------------------------------
# Env
# ---------------------------------------------------------------------------
class LocalWebArenaVerifiedEnv(LiteBaseEnv):
    """One WebArena-Verified task in a host Playwright Chromium, scored by the official grader."""

    EXTRA_TOOLS: ClassVar[type[BaseTools]] = WebArenaVerifiedTools

    def __init__(
        self,
        *,
        task: dict[str, Any],
        max_steps: int = _MAX_STEPS,
        post_action_delay: float = _POST_ACTION_DELAY,
        display_resolution: tuple[int, int] = _DISPLAY_RESOLUTION,
        headless: bool = _HEADLESS,
        valid_actions: list[str] | None = _VALID_ACTIONS,
        extra_tools: list[str] | None = _EXTRA_TOOLS,
        instruction_suffix: str = _INSTRUCTION_SUFFIX,
        trajectory_dir: str = _TRAJECTORY_DIR,
        skip_eval: bool = _SKIP_EVAL,
        observation_mode: str = _OBSERVATION_MODE,
        device_scale_factor: float = _DEVICE_SCALE_FACTOR,
        block_external_hosts: bool = _BLOCK_EXTERNAL_HOSTS,
        cursor: bool = True,
        **kwargs,
    ):
        if observation_mode not in ("screenshot", "dom"):
            raise ValueError(
                f"webarena_verified observation_mode must be 'screenshot' or 'dom', "
                f"got {observation_mode!r}"
            )
        self._task = task
        self._max_steps = max_steps
        self._post_action_delay = post_action_delay
        self._display_resolution = tuple(display_resolution)
        self._headless = headless
        self._valid_actions = resolve_valid_actions(
            valid_actions, env_name=_ENV_ID, platform="browser"
        )
        self._extra_tool_schemas = type(self).extra_tool_schemas(extra_tools)
        self._instruction_suffix = instruction_suffix
        self._trajectory_dir = trajectory_dir
        self._skip_eval = skip_eval
        self._dom = observation_mode == "dom"
        self._device_scale_factor = device_scale_factor
        self._block_external_hosts = block_external_hosts
        # The page surface draws no pointer (actions target elements, not coordinates).
        self._cursor = cursor and not self._dom
        self._site_config: dict[str, Any] = {}
        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None
        self._known_pages: list = []
        # dom mode: the agent-visible tab list (and switch_tab indices), refreshed
        # only after an action -- see _sync_observed_pages.
        self._pages: list = []
        self._episode_root: Path | None = None
        self._step_count = 0
        self._agent_final_response: str | None = None
        self._terminate_args: dict[str, Any] | None = None
        self._json_requested = False
        self._screenshot_warned = False
        self._cursor_x, self._cursor_y = self._to_pixel([500, 500])

    # -- metadata ----------------------------------------------------------
    def _runtime_metadata(self) -> LiteCUAMetadata:
        return dataclasses.replace(
            _task_metadata(self._task),
            valid_actions=self._valid_actions,
            extra_tool_schemas=list(self._extra_tool_schemas),
        )

    @property
    def task_dir(self) -> Path:
        """``<episode_root>/<task_id>`` -- the layout ``webarena-verified eval-tasks`` reads."""
        return self._episode_root / str(self._task["task_id"])

    # -- lifecycle ---------------------------------------------------------
    async def reset(self) -> LiteEnvObservation:
        await self.close()
        if not _SITE_CONFIG_FILE.exists():
            raise EnvDepsMissingError(
                what=f"webarena_verified site config missing: {_SITE_CONFIG_FILE}",
                install=_INSTALL_HINT,
                see=_README,
            )
        self._site_config = json.loads(_SITE_CONFIG_FILE.read_text())
        if self._trajectory_dir:
            self._episode_root = (
                Path(self._trajectory_dir).expanduser()
                / f"{self._task['task_id']}_{uuid.uuid4().hex[:8]}"
            )
        else:
            self._episode_root = Path(tempfile.mkdtemp(prefix="webarena_verified_"))
        self.task_dir.mkdir(parents=True, exist_ok=True)
        self._step_count = 0
        self._agent_final_response = None
        self._terminate_args = None
        self._json_requested = False

        try:
            from playwright.async_api import async_playwright

            self._playwright = await async_playwright().start()
            launch_args = ["--no-first-run"]
            if self._block_external_hosts:
                # The sites are offline mirrors; any other host (web fonts, CDNs,
                # gravatar) would hang until a network timeout and stall
                # page.screenshot()'s font wait. Resolve only the configured hosts.
                site_hosts = sorted(
                    {
                        urlsplit(u).hostname
                        for env in self._site_config["environments"].values()
                        for u in env.get("urls", [])
                    }
                    | {"localhost"}
                )
                resolver_rules = "MAP * ~NOTFOUND, " + ", ".join(f"EXCLUDE {h}" for h in site_hosts)
                launch_args.append(f"--host-resolver-rules={resolver_rules}")
            self._browser = await self._playwright.chromium.launch(
                headless=self._headless, args=launch_args
            )
            headers, storage_state = await self._login()
            w, h = self._display_resolution
            self._context = await self._browser.new_context(
                viewport={"width": w, "height": h},
                device_scale_factor=self._device_scale_factor,
                record_har_path=str(self.task_dir / "network.har"),
                record_har_content="embed",
                extra_http_headers=headers or None,
                storage_state=storage_state,
            )
            if not self._dom:  # the page surface picks options with select_option
                await self._context.add_init_script(_SELECT_POPUP_JS)
            for url in self._task["start_urls"]:
                page = await self._context.new_page()
                await page.goto(url, wait_until="domcontentloaded", timeout=_PAGE_LOAD_TIMEOUT_MS)
            self._page = self._context.pages[0]
            self._known_pages = list(self._context.pages)
            self._pages = list(self._context.pages)
            if self._dom:
                page_text = await self._observe_page()
                screenshot = await self._take_screenshot()  # None -> text-only first turn
            else:
                await self._page.bring_to_front()
                await asyncio.sleep(self._post_action_delay)
                self._cursor_x, self._cursor_y = self._to_pixel([500, 500])
                if self._cursor:
                    await self._page.mouse.move(self._cursor_x, self._cursor_y)
                screenshot = await self._take_screenshot()
                if screenshot is None:
                    raise RuntimeError("webarena_verified: cannot capture the first observation")
        except BaseException:
            await self.close()
            raise
        text = self._task["instruction"] + self._instruction_suffix
        if self._dom:
            text += "\n\n" + page_text
        return LiteEnvObservation(
            image=screenshot,
            text=text,
            metadata={"task_dir": str(self.task_dir)},
        )

    async def _login(self) -> tuple[dict[str, str], dict[str, Any] | None]:
        """Auto-login headers for header-capable sites; GitLab form login into a storage state.

        The GitLab login runs in a throwaway context so its requests stay out of the
        graded HAR.
        """
        headers: dict[str, str] = {}
        storage_state = None
        for site in self._task["sites"]:
            env = _site_env(self._site_config, site)
            creds = env.get("credentials") or {}
            if env.get("use_header_login") and site in _AUTO_LOGIN_HEADERS:
                headers[_AUTO_LOGIN_HEADERS[site]] = f"{creds['username']}:{creds['password']}"
            elif site == "gitlab":
                ctx = await self._browser.new_context()
                page = await ctx.new_page()
                await page.goto(
                    f"{_site_base_url(self._site_config, site)}/users/sign_in",
                    timeout=_PAGE_LOAD_TIMEOUT_MS,
                )
                await page.get_by_label("Username or email").fill(creds["username"])
                await page.get_by_label("Password").fill(creds["password"])
                await page.get_by_role("button", name="Sign in").click()
                await page.wait_for_load_state("domcontentloaded")
                storage_state = await ctx.storage_state()
                await ctx.close()
            elif creds:
                raise ValueError(
                    f"webarena_verified: no login path for site {site!r} "
                    "(enable use_header_login in the site config)"
                )
        return headers, storage_state

    async def close(self) -> None:
        """Close the browser and delete a temp episode root (``trajectory_dir: ""``)."""
        await self._close_browser()
        if self._episode_root is not None and not self._trajectory_dir:
            shutil.rmtree(self._episode_root, ignore_errors=True)
            self._episode_root = None

    async def _close_browser(self) -> None:
        """Close the browser; closing the context is what flushes the HAR."""
        for attr, method in (("_context", "close"), ("_browser", "close"), ("_playwright", "stop")):
            obj = getattr(self, attr)
            if obj is not None:
                try:
                    await getattr(obj, method)()
                except Exception:  # noqa: BLE001 - shutdown must reach the next resource
                    pass
                setattr(self, attr, None)
        self._page = None
        self._pages = []

    # -- step --------------------------------------------------------------
    async def step(self, actions: list[RuntimeEnvAction]) -> LiteEnvStepResult:
        result_call_ids = ordered_tool_call_ids(actions)
        metadata = self.metadata
        actions, ingress_errors = prepare_env_tool_calls(actions, metadata)
        terminated = False
        # Model-emitted calls that ended the episode get no continuation result.
        terminal_call_ids: set[str] = set()
        executed_actions: list[LiteExecutedAction] = []
        step_screenshots: list[bytes] = []
        action_errors: dict[str, ToolErrorFeedback] = dict(ingress_errors)
        page_text: str | None = None
        json_retry = False

        for action, result_call_id in actions:
            name = action["name"]
            args = action["arguments"]

            tool_feedback, tool_reason = standalone_tool_call_feedback_with_reason(
                action,
                _KNOWN_STANDALONE_TOOL_NAMES,
                metadata.extra_tool_schemas,
            )
            if tool_feedback is not None:
                if result_call_id:
                    append_feedback(action_errors, result_call_id, tool_feedback)
                executed_actions.append(
                    {"call": "noop", "args": {"name": name, "reason": tool_reason}}
                )
                if tool_feedback.carrier == "current" and not self._dom:
                    _capture(step_screenshots, await self._take_screenshot())
                continue

            # dom surface: element tools (``click(target=...)``, matched by argument
            # keys against the GUI ``click(coordinate=...)``) and goto/back/switch_tab
            # run with the in-house agent script's semantics, except that switch_tab
            # changes the observed page; the error string goes back with the fresh
            # observation.
            if (
                self._dom
                and name in _DOM_ROUTED_TOOLS
                and is_active_extra_tool_call(action, metadata.extra_tool_schemas)
            ):
                if name == "goto":
                    args = {"url": self._normalize_url(str(args.get("url", "")))}
                err = await run_page_action(self._page, name, args, self._pages)
                if name == "switch_tab" and not err:
                    self._page = self._pages[int(args.get("index", 0))]
                await self._sync_observed_pages()
                if err and result_call_id:
                    action_errors[result_call_id] = current_feedback(err)
                executed_actions.append({"call": name, "args": dict(args)})
                continue

            # ``terminate`` is Qwen-style OSWorld's way to stop, but it carries no
            # text and every task is scored on the response JSON. The first bare
            # terminate is answered with a model-visible request for that JSON
            # and the episode continues; a second one ends it.
            if name == "terminate" and not self._json_requested:
                self._json_requested = True
                if result_call_id:
                    action_errors[result_call_id] = error_only_feedback(_JSON_REQUEST)
                executed_actions.append(
                    {"call": "noop", "args": {"name": name, "reason": "json_requested"}}
                )
                continue

            # dom: an answer that is not a response JSON does not end the episode; the
            # next model turn gets the retry text and the current page. A ``response``
            # call pairs it with its call id; a turn with no tool call has no id to pair
            # with, so the text rides on the unpaired observation.
            if (
                self._dom
                and name == "response"
                and _extract_json_object(str(args.get("text") or "")) is None
            ):
                if result_call_id:
                    action_errors[result_call_id] = current_feedback(_JSON_RETRY_TEXT)
                else:
                    json_retry = True
                executed_actions.append(
                    {"call": "noop", "args": {"name": name, "reason": "json_retry"}}
                )
                continue

            # Finish: ``response`` carries the final response JSON text.
            if name in LiteFinishToolSet.get_tool_names():
                terminated = True
                if name == "response":
                    self._agent_final_response = str(args.get("text") or "")
                else:
                    self._terminate_args = dict(args)
                if action.get("call_id"):
                    terminal_call_ids.add(action["call_id"])
                break

            if name not in _NAV_TOOLS:
                invalid_action = invalid_action_message(action, metadata.valid_actions)
                if invalid_action:
                    if result_call_id:
                        action_errors[result_call_id] = error_only_feedback(invalid_action)
                    executed_actions.append(
                        {"call": "noop", "args": {"name": name, "reason": invalid_action}}
                    )
                    continue

            try:
                calls = await self._dispatch_action(name, args)
            except MODEL_ACTION_ERROR_TYPES as e:
                record_model_action_error(action_errors, result_call_id, e, action_name=name)
                executed_actions.append({"call": "noop", "args": {"name": name, "reason": str(e)}})
                break
            except Exception as e:  # noqa: BLE001 - Playwright errors are model-visible feedback
                record_tool_execution_error(action_errors, result_call_id, e, action_name=name)
                executed_actions.append({"call": "noop", "args": {"name": name, "reason": str(e)}})
                break
            executed_actions.extend(calls)
            if not calls and name not in ("wait", "screenshot"):
                if result_call_id:
                    action_errors[result_call_id] = error_only_feedback(
                        unsupported_action_message(name)
                    )
                continue

            # One frame per executed action, after the page settles.
            await asyncio.sleep(self._post_action_delay)
            self._sync_active_page()
            _capture(step_screenshots, await self._take_screenshot())

        self._step_count += 1
        if self._dom and not terminated:
            page_text = await self._observe_page()
            step_screenshots = []
            _capture(step_screenshots, await self._take_screenshot())
        elif not step_screenshots and not terminated:
            await asyncio.sleep(self._post_action_delay)
            self._sync_active_page()
            _capture(step_screenshots, await self._take_screenshot())

        truncated = not terminated and self._step_count >= self._max_steps
        if self._dom:
            obs_text = page_text
            if json_retry:
                obs_text = f"{_JSON_RETRY_TEXT}\n\n{obs_text}"
        else:
            obs_text = await self._tabs_text() if self._context is not None else None

        reward: float | None = None
        eval_info: dict[str, Any] = {}
        if terminated or truncated:
            reward, eval_info = await self._finish_episode()

        return build_tool_results_from_decisions(
            LiteEnvStepResult(
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                info={
                    EXECUTED_ACTIONS_INFO_KEY: executed_actions,
                    "task_dir": str(self.task_dir),
                    **eval_info,
                },
            ),
            ordered_call_ids=result_call_ids,
            continue_call_ids=[cid for cid in result_call_ids if cid not in terminal_call_ids],
            images=step_screenshots,
            text=obs_text,
            feedback=action_errors,
        )

    # -- scoring -----------------------------------------------------------
    def _agent_response(self) -> dict[str, Any]:
        """The WebArena-Verified response object this episode submits to the grader."""
        if self._agent_final_response is not None:
            parsed = _extract_json_object(self._agent_final_response)
            if parsed is not None:
                return parsed
            details = f"final reply is not a response JSON: {self._agent_final_response[:500]}"
        elif self._terminate_args is not None:
            details = f"terminate({self._terminate_args}) without a response JSON"
        else:
            details = f"exceeded max_steps={self._max_steps}"
        return {
            "task_type": "NAVIGATE",
            "status": "UNKNOWN_ERROR",
            "retrieved_data": None,
            "error_details": details,
        }

    async def _finish_episode(self) -> tuple[float | None, dict[str, Any]]:
        await self._close_browser()  # flush network.har before grading
        response = self._agent_response()
        (self.task_dir / "agent_response.json").write_text(json.dumps(response, indent=2))
        if self._agent_final_response is not None:
            (self.task_dir / "final_reply.txt").write_text(self._agent_final_response)
        info: dict[str, Any] = {"agent_response": response}
        if self._skip_eval:
            return None, info
        result = await asyncio.to_thread(self._run_grader)
        info["eval_status"] = result["status"]
        if result["status"] == "error":
            logger.warning(f"Grader status=error for task {self._task['task_id']}; scored 0")
        return float(result["score"]), info

    def _run_grader(self) -> dict[str, Any]:
        """Run the official grader on this episode; raise if the CLI fails to produce a result.

        ``status=error`` in the result is not an infra failure and is kept as score 0: the
        grader also reports it when a reply does not fit the task's result schema, so
        raising would drop wrong answers from the valid runs and inflate the mean.
        """
        task_id = str(self._task["task_id"])
        cmd = [
            _GRADER_BIN,
            "eval-tasks",
            "--task-ids",
            task_id,
            "--output-dir",
            str(self._episode_root),
            "--config",
            str(_SITE_CONFIG_FILE),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=_GRADER_TIMEOUT_S)
            output = proc.stdout + proc.stderr
            failure = f"exit {proc.returncode}" if proc.returncode else None
        except subprocess.TimeoutExpired as e:
            # The partial output arrives as bytes even in text mode.
            output = b"".join(x or b"" for x in (e.stdout, e.stderr)).decode(errors="replace")
            failure = f"timed out after {_GRADER_TIMEOUT_S:g} s"
        log = self.task_dir / "grader.log"
        log.write_text(output)
        result_path = self.task_dir / "eval_result.json"
        if failure or not result_path.exists():
            # The tail travels with the error: close() deletes a temp episode root.
            kept = f"; log: {log}" if self._trajectory_dir else ""
            raise RuntimeError(
                f"webarena-verified eval-tasks failed for task {task_id} "
                f"({failure or 'no eval_result.json'}){kept}: {output.strip()[-500:]}"
            )
        return json.loads(result_path.read_text())

    # -- browser helpers ---------------------------------------------------
    def _to_pixel(self, coord: list[int] | None) -> tuple[int, int]:
        w, h = self._display_resolution
        return norm_to_pixel(coord, w, h, on_malformed="raise")

    def _sync_active_page(self) -> None:
        """Follow a newly opened tab/popup; fall back to the last tab if ours closed."""
        pages = self._context.pages
        opened = [p for p in pages if p not in self._known_pages]
        if opened:
            self._page = opened[-1]
        elif self._page not in pages:
            self._page = pages[-1]
        self._known_pages = list(pages)

    async def _sync_observed_pages(self) -> None:
        """Post-action tab sync of the page surface.

        A newly opened tab becomes the observed page; otherwise the observed page
        only changes if it was closed.
        """
        prev = list(self._pages)
        self._pages = list(self._context.pages)
        new_pages = [pg for pg in self._pages if pg not in prev]
        if new_pages:
            self._page = new_pages[-1]
            await self._page.bring_to_front()
        elif self._page not in self._pages and self._pages:
            self._page = self._pages[-1]

    async def _observe_page(self) -> str:
        """The page observation for the next model step.

        ``Step i/N`` and ``Open tabs: ...`` lines, then the page elements and text.
        ``webarena_verified.history`` keys on this header to collapse old observations.
        """
        await asyncio.sleep(OBSERVE_SETTLE_MS / 1000)
        tab_list = ", ".join(
            f"{i}{' (active)' if pg is self._page else ''}: {pg.url[:70]}"
            for i, pg in enumerate(self._pages)
        )
        return (
            f"Step {self._step_count + 1}/{self._max_steps}\nOpen tabs: {tab_list}\n\n"
            f"{await page_observation_text(self._page)}"
        )

    async def _tabs_text(self) -> str:
        lines = []
        for i, page in enumerate(self._context.pages):
            try:
                title = await page.title()
            except Exception:  # noqa: BLE001 - page mid-navigation
                title = ""
            mark = " (active)" if page is self._page else ""
            lines.append(f"[{i}]{mark} {title[:80]} - {page.url[:200]}")
        return "Open tabs:\n" + "\n".join(lines)

    async def _take_screenshot(self) -> bytes | None:
        """Capture the page; ``None`` when capture fails.

        A screenshot failure is logged and the turn continues text-only instead of
        killing the episode: capture can time out after 30s while a page still has
        unresolved external requests (see ``block_external_hosts``).
        """
        try:
            png = encode_png(await self._page.screenshot())
        except Exception as e:  # noqa: BLE001 - observation degrades to text-only
            if not self._screenshot_warned:
                logger.warning(f"Screenshot failed: {e}")
                self._screenshot_warned = True
            return None
        if not self._cursor:
            return png
        return await asyncio.to_thread(overlay_cursor_px, png, self._cursor_x, self._cursor_y)

    def _normalize_url(self, url: str) -> str:
        """Map a model URL onto a configured site: add a missing scheme, and undo
        ``https`` for http-only local sites (the shared ``goto`` schema says https)."""
        url = url.strip()
        if url.startswith("/"):  # observations list relative hrefs such as ``href=/p2``
            return urljoin(self._page.url, url)
        if "://" not in url:
            url = f"http://{url}"
        parts = urlsplit(url)
        for env in self._site_config["environments"].values():
            for base in env.get("urls", []):
                site = urlsplit(base)
                if parts.netloc == site.netloc and parts.scheme != site.scheme:
                    return urlunsplit((site.scheme, *parts[1:]))
        return url

    async def _dispatch_action(self, name: str, args: dict[str, Any]) -> list[LiteExecutedAction]:
        page = self._page
        calls: list[LiteExecutedAction] = []

        # -- navigation / tabs --
        if name == "goto":
            url = self._normalize_url(str(args.get("url", "")))
            await page.goto(url, wait_until="domcontentloaded", timeout=_PAGE_LOAD_TIMEOUT_MS)
            calls.append({"call": "page.goto", "args": {"url": url}})
        elif name == "back":
            await page.go_back(wait_until="domcontentloaded", timeout=_PAGE_LOAD_TIMEOUT_MS)
            calls.append({"call": "page.go_back", "args": {}})
        elif name == "forward":
            await page.go_forward(wait_until="domcontentloaded", timeout=_PAGE_LOAD_TIMEOUT_MS)
            calls.append({"call": "page.go_forward", "args": {}})
        elif name == "new_tab":
            self._page = await self._context.new_page()
            calls.append({"call": "context.new_page", "args": {}})
        elif name == "switch_tab":
            index = int(args["index"])
            pages = self._context.pages
            if not 0 <= index < len(pages):
                raise ValueError(f"switch_tab index {index} out of range (0..{len(pages) - 1})")
            self._page = pages[index]
            await self._page.bring_to_front()
            calls.append({"call": "page.bring_to_front", "args": {"index": index}})
        elif name == "close_tab":
            if len(self._context.pages) <= 1:
                raise ValueError("close_tab: cannot close the last tab")
            await page.close()
            self._page = self._context.pages[-1]
            await self._page.bring_to_front()
            calls.append({"call": "page.close", "args": {}})

        # -- mouse --
        elif name == "click":
            if args.get("coordinate") is not None:
                self._cursor_x, self._cursor_y = self._to_pixel(args["coordinate"])
            button = args.get("button", "left")
            clicks = args.get("clicks", 1)
            await page.mouse.click(
                self._cursor_x, self._cursor_y, button=button, click_count=clicks
            )
            calls.append(
                {
                    "call": "mouse.click",
                    "args": {
                        "x": self._cursor_x,
                        "y": self._cursor_y,
                        "button": button,
                        "clicks": clicks,
                    },
                }
            )
        elif name == "mouse_move":
            self._cursor_x, self._cursor_y = self._to_pixel(args.get("coordinate"))
            await page.mouse.move(self._cursor_x, self._cursor_y)
            calls.append({"call": "mouse.move", "args": {"x": self._cursor_x, "y": self._cursor_y}})
        elif name in ("mouse_down", "mouse_up"):
            button = args.get("button", "left")
            await (page.mouse.down if name == "mouse_down" else page.mouse.up)(button=button)
            calls.append({"call": f"mouse.{name[6:]}", "args": {"button": button}})
        elif name == "drag":
            sx, sy = (
                self._to_pixel(args["start_coordinate"])
                if args.get("start_coordinate")
                else (self._cursor_x, self._cursor_y)
            )
            ex, ey = self._to_pixel(args.get("coordinate"))
            await page.mouse.move(sx, sy)
            await page.mouse.down()
            for i in range(1, 21):
                await page.mouse.move(sx + (ex - sx) * i // 20, sy + (ey - sy) * i // 20)
            await page.mouse.up()
            self._cursor_x, self._cursor_y = ex, ey
            calls.append({"call": "mouse.drag", "args": {"start": [sx, sy], "end": [ex, ey]}})
        elif name == "scroll":
            if args.get("coordinate"):
                self._cursor_x, self._cursor_y = self._to_pixel(args["coordinate"])
                await page.mouse.move(self._cursor_x, self._cursor_y)
            direction = args.get("direction", "down")
            delta = int(args.get("amount", 3)) * 100 * (-1 if direction in ("up", "left") else 1)
            if direction in ("up", "down"):
                await page.mouse.wheel(0, delta)
            else:
                await page.mouse.wheel(delta, 0)
            calls.append(
                {
                    "call": "mouse.wheel",
                    "args": {"direction": direction, "amount": args.get("amount", 3)},
                }
            )
        elif name == "cursor_position":
            calls.append(
                {"call": "cursor_position", "args": {"x": self._cursor_x, "y": self._cursor_y}}
            )

        # -- keyboard --
        elif name == "type":
            text = args.get("text", "")
            if not isinstance(text, str):
                raise TypeError("type.arguments.text must be a string")
            await page.keyboard.type(text)
            if args.get("press_enter"):
                await page.keyboard.press("Enter")
            calls.append(
                {
                    "call": "keyboard.type",
                    "args": {"text": text, "press_enter": bool(args.get("press_enter"))},
                }
            )
        elif name in ("key", "key_down", "key_up", "hold_key"):
            keys = project_model_keys(args.get("keys", []), action_name=name, backend="playwright")
            if name == "key":
                await page.keyboard.press("+".join(keys))
            elif name == "key_down":
                for k in keys:
                    await page.keyboard.down(k)
            elif name == "key_up":
                for k in reversed(keys):
                    await page.keyboard.up(k)
            else:
                duration = coerce_model_duration(args.get("duration", 1.0), action_name=name)
                for k in keys:
                    await page.keyboard.down(k)
                await asyncio.sleep(duration)
                for k in reversed(keys):
                    await page.keyboard.up(k)
            calls.append({"call": f"keyboard.{name}", "args": {"keys": keys}})

        # -- utility --
        elif name == "wait":
            await asyncio.sleep(
                coerce_model_duration(args.get("duration", 1.0), action_name="wait")
            )
        elif name == "screenshot":
            pass  # a frame is captured after every action
        return calls


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
class WebArenaVerifiedServices(EnvServices):
    """Sites are managed outside CUA-Lite; ``health`` checks this host's side: the
    catalog, the playwright package, and the official grader."""

    def health(self, env_id: str) -> None:
        for path in (_TASKS_FILE, _SITE_CONFIG_FILE):
            if not path.exists():
                raise EnvDepsMissingError(
                    what=f"webarena_verified file missing: {path}",
                    install=_INSTALL_HINT,
                    see=_README,
                )
        if importlib.util.find_spec("playwright") is None:
            raise EnvDepsMissingError(
                what="playwright is not installed",
                install=(
                    "uv pip install playwright && "
                    "uv run --no-sync python -m playwright install chromium"
                ),
                see=_README,
            )
        if shutil.which(_GRADER_BIN) is None:
            # The grader pins pydantic==2.12.0, so it gets a venv of its own.
            venv = "~/.venvs/webarena-verified"
            raise EnvDepsMissingError(
                what=f"official grader not found: {_GRADER_BIN}",
                install=(
                    f"uv venv {venv} && uv pip install --python {venv}/bin/python "
                    f"webarena-verified, then set server_kwargs.grader_bin to "
                    f"{venv}/bin/webarena-verified"
                ),
                see=_README,
            )


def _register_tasks() -> None:
    registry.set_env_make_kwargs(_ENV_ID, CFG.make_kwargs)
    for task in _load_tasks():

        def entry_point(_task=task, **kw):
            return LocalWebArenaVerifiedEnv(task=_task, **kw)

        register(
            f"{_ENV_ID}@{task['task_id']}",
            entry_point,
            split="eval",
            metadata=_task_metadata(task),
            max_steps=_MAX_STEPS,
            step_timeout=_STEP_TIMEOUT,
        )


_register_tasks()
register_services(_ENV_ID, WebArenaVerifiedServices())
register_family(_ENV_ID, BackendFamily.REMOTE)
