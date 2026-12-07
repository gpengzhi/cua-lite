"""WebArena-Verified CUA-Lite wrapper.

DEDICATED browser env: every episode boots its own container of each site its task
writes to (shopping, shopping_admin, reddit, gitlab; ``container.py``), from the official
image, so it starts from the seed data and its writes reach no other episode. The
read-only map and wikipedia sites stay shared, started by ``scripts/install.sh``. A
host-side Playwright Chromium drives the sites, one browser per episode.

Per episode it rebases the site config, task prompt and start URLs onto the episode's
site containers, records the Playwright HAR the official grader reads, logs in (HTTP
auto-login headers where the optimized images support them, GitLab form login
otherwise), opens every task start URL as its own tab, and exposes a screenshot +
[0,1000] coordinate surface. The final reply is parsed as the WebArena-Verified response
JSON and scored by the official CLI (``webarena-verified eval-tasks``, with the episode's
site config) once the HAR is flushed.

Prerequisites:
    uv run python lite/gym/envs/webarena_verified/scripts/build_tasks.py \
        --repo <webarena-verified checkout> --site-config <config.json>

Usage:
    uv run python -c "import lite.gym as gym; print(gym.registry.task_ids('webarena_verified'))"
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import importlib.util
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, NoReturn
from urllib.parse import urljoin, urlsplit, urlunsplit

from lite.core.metadata import LiteCUAMetadata
from lite.core.tools.calls import RuntimeEnvAction
from lite.core.tools.extra_tools import LiteBrowserNavToolSet, LiteFinishToolSet
from lite.core.tools.schemas import BaseTools, tool_schema_name
from lite.gym.base import LiteBaseEnv
from lite.gym.container import spawn_background_destroy
from lite.gym.envs.webarena_verified.container import (
    _PORT_RANGE,
    SITE_IMAGES,
    WebArenaSiteContainer,
    image_present,
    new_site_container,
)
from lite.gym.envs.webarena_verified.page import (
    OBSERVE_SETTLE_MS,
    PAGE_TOOL_NAMES,
    WebArenaVerifiedPageTools,
    page_observation_text,
    run_page_action,
)
from lite.gym.errors import CapacityExhausted, EnvDepsMissingError, EnvUnavailable
from lite.gym.registry import register, registry
from lite.gym.remote.admission import docker_create_slot
from lite.gym.remote.reaper import ContainerServices
from lite.gym.services import (
    BackendFamily,
    EnvServerResource,
    register_family,
    register_services,
)
from lite.gym.types import (
    EXECUTED_ACTIONS_INFO_KEY,
    LiteEnvObservation,
    LiteEnvStepResult,
    LiteExecutedAction,
)
from lite.gym.utils import config as env_config
from lite.gym.utils.backend.coordinate import norm_to_pixel
from lite.gym.utils.backend.model_inputs import coerce_model_duration, project_model_keys
from lite.gym.utils.config.identity import EnvIdentity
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

if TYPE_CHECKING:
    from lite.gym.remote.scope import ServerScope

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
_SITE_BOOT_TIMEOUT_S = float(CFG.server_kwargs["site_boot_timeout_s"])
#: How long a start URL may keep answering 5xx before the boot is called bad
#: (``_goto_until_serving``). Right after boot a per-episode container can serve
#: error pages on paths other than its ready page (gitlab: "GitLab is not
#: responding (502)"), so the episode must not start on the first answer.
_START_URL_5XX_RETRY_S = float(CFG.server_kwargs["start_url_5xx_retry_s"])
#: (first, max) backoff between ``_goto_until_serving`` retries, in seconds.
_START_URL_5XX_BACKOFF_S = (1.0, 10.0)
#: How long a gitlab sign-in POST may take to leave the form before the attempt
#: is treated as failed and retried (slow Rails redirects under load).
_LOGIN_URL_SETTLE_S = 5.0
_EXECUTOR = ThreadPoolExecutor(
    max_workers=int(CFG.server_kwargs["max_workers"]),
    thread_name_prefix="webarena_verified-exec",
)

_ENV_ID = "webarena_verified"
_INSTALL_HINT = (
    "uv run python lite/gym/envs/webarena_verified/scripts/build_tasks.py "
    "--repo <webarena-verified checkout> --site-config <config.json>"
)
_README = "lite/gym/envs/webarena_verified/README.md"
#: The episode's site config, written into its root for the grader (``eval-tasks``
#: reads only the numeric task dirs there).
_EPISODE_SITE_CONFIG = "site_config.json"

#: Every site container of each live episode, keyed by the one the episode reports
#: as ``external_resource_id``. The reaper sees only that id in use; ``reap`` spares
#: the rest of the episode through this map (see ``WebArenaVerifiedServices``).
_EPISODE_CONTAINERS: dict[str, tuple[str, ...]] = {}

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


async def _goto_until_serving(
    page: Any, url: str, *, what: str, retry_s: float
) -> None:
    """``page.goto(url)`` until the site answers the page with HTTP < 500.

    A freshly booted per-episode container passes its ready page before every
    path is warm: right after boot gitlab serves "GitLab is not responding
    (502)" pages that still fire ``domcontentloaded``, so a plain ``goto``
    would land the episode (or the gitlab form login) on an error page. Retry
    with backoff while the answer is 5xx or the navigation itself fails
    (connection refused, timeout) while the container restarts; a site still
    down after ``retry_s`` is a bad boot, so raise ``CapacityExhausted`` (the
    server retries the episode on a fresh boot) instead of letting the agent
    fight a dead site.

    Only the pre-episode navigations go through here: start URLs and the
    gitlab login page. The agent sees whatever its own navigations answer.
    """
    from playwright.async_api import Error as PlaywrightError

    deadline = time.monotonic() + retry_s
    first_delay, max_delay = _START_URL_5XX_BACKOFF_S
    delay = first_delay
    last = "no response"
    while True:
        try:
            response = await page.goto(
                url, wait_until="domcontentloaded", timeout=_PAGE_LOAD_TIMEOUT_MS
            )
        except PlaywrightError as error:
            last = f"{type(error).__name__}: {error}"
        else:
            status = getattr(response, "status", None)
            if status is None or status < 500:
                return
            last = f"HTTP {status}"
        if time.monotonic() >= deadline:
            raise CapacityExhausted.warming(
                what=(
                    f"webarena_verified {what} {url} not serving after "
                    f"{retry_s:.0f}s (last: {last}); the episode's site "
                    "container is a bad boot"
                ),
            )
        await asyncio.sleep(delay)
        delay = min(delay * 2.0, max_delay)


def _is_sign_in_url(url: str) -> bool:
    """Whether ``url`` is the gitlab sign-in form (a failed login stays there)."""
    return urlsplit(url).path.rstrip("/") == "/users/sign_in"


def _rebase(text: str, origins: dict[str, str]) -> str:
    """``text`` with each site-config origin in ``origins`` replaced by its episode
    container's origin. The catalog's prompts and start URLs are rendered with the
    site config, so the site config's URLs of the per-episode sites only name them.

    One pass, longest origin first: a replacement value can never be matched by a
    later rule, and a port is never matched as the head of a longer one (``:8772``
    in ``:87720``)."""
    if not origins:
        return text
    pattern = re.compile(
        "(?:"
        + "|".join(re.escape(origin) for origin in sorted(origins, key=len, reverse=True))
        + r")(?!\d)"
    )
    return pattern.sub(lambda match: origins[match.group(0)], text)


def _validate_site_config(site_config: dict[str, Any]) -> None:
    """Reject site origins that ``_rebase`` cannot map unambiguously.

    Every origin must be unique; a writable site's origin must carry an explicit
    port and stay outside the per-episode container band (the allocator could
    otherwise hand its port to a container). A bad origin would make the browser,
    prompt and grader silently target the wrong site.
    """

    def reject(problem: str) -> NoReturn:
        raise EnvUnavailable(
            what=f"webarena_verified site config {problem}",
            status_code=501,
        )

    environments = site_config.get("environments") or {}
    if not environments:
        reject("has no environments")
    seen: dict[str, str] = {}
    for key, env in environments.items():
        site = key.removeprefix("__").removesuffix("__").lower()
        urls = env.get("urls") or []
        if not urls:
            if site in SITE_IMAGES:
                reject(f"{key} has no urls")
            continue
        raw_idx = env.get("active_url_idx")
        if raw_idx is None:
            idx = 0
        elif isinstance(raw_idx, int) and not isinstance(raw_idx, bool):
            idx = raw_idx
        else:
            reject(f"{key} has a non-integer active_url_idx")
        if not 0 <= idx < len(urls):
            reject(f"{key} active_url_idx={idx} is out of range")
        url = urls[idx]
        parsed = urlsplit(url)
        try:
            port = parsed.port
        except ValueError:
            reject(f"{key} URL {url!r} has an invalid port")
        if site in SITE_IMAGES:
            if port is None:
                reject(f"{key} URL {url!r} must include an explicit port")
            if _PORT_RANGE[0] <= port < _PORT_RANGE[1]:
                reject(
                    f"{key} URL {url!r} uses port {port}, inside the per-episode "
                    f"container band {_PORT_RANGE[0]}-{_PORT_RANGE[1] - 1}"
                )
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin in seen:
            reject(f"{key} and {seen[origin]} share origin {origin}; site origins must be unique")
        seen[origin] = key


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
        # ``mutating``: the task writes site state (expected task_type MUTATE). Every
        # episode runs on fresh containers of the sites it writes, so writers run
        # concurrently with everything else; the flag is for filtering and reporting.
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


def _destroy_all(containers: list[WebArenaSiteContainer]) -> None:
    for c in containers:
        c.destroy()


# ---------------------------------------------------------------------------
# Env
# ---------------------------------------------------------------------------
class LocalWebArenaVerifiedEnv(LiteBaseEnv, EnvServerResource):
    """One WebArena-Verified task on its own site containers, in a host Playwright
    Chromium, scored by the official grader."""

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
        # The episode's sites: its own containers (``_sites``), and the site config
        # rebased onto them, which login, URL normalization and the grader read.
        self._sites: list[WebArenaSiteContainer] = []
        #: Booted containers, published one site at a time so the drift reaper
        #: sees each one as soon as it exists (guarded: boot runs on _EXECUTOR).
        self._published_sites: tuple[WebArenaSiteContainer, ...] = ()
        self._sites_lock = threading.Lock()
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

    @property
    def external_resource_id(self) -> str | None:
        """The episode's first booted site container; ``None`` while it has none
        (before reset and for tasks on the shared map/wikipedia only).

        Published once ``docker run`` returns (before the readiness wait), so the
        name always exists in docker; reporting it earlier would make the ghost
        check (``created_at`` based) classify a not-yet-created container as gone."""
        with self._sites_lock:
            return self._published_sites[0].name if self._published_sites else None

    def _publish_sites(self, booted: list[WebArenaSiteContainer]) -> None:
        """Expose booted containers to the drift reaper as soon as each exists.

        The first is ``external_resource_id``; ``reap`` spares the rest through
        ``_EPISODE_CONTAINERS``. It runs from ``start()``'s ``on_started`` hook,
        after ``docker run`` returns, i.e. only for containers that already exist."""
        names = tuple(c.name for c in booted)
        with self._sites_lock:
            self._published_sites = tuple(booted)
            _EPISODE_CONTAINERS[names[0]] = names

    def _clear_published_sites(self, containers: list[WebArenaSiteContainer]) -> None:
        """Stop reporting the given booted containers.

        Only containers this caller owns are cleared: a cancelled attempt's
        background destroy can finish after a new reset has already published
        its own containers, and must not blank the new episode's reaper state.
        This attempt's reaper entry is keyed by its first booted container, so
        it is dropped even then; only ``_published_sites`` is ownership-checked.
        """
        owned = {c.name for c in containers}
        with self._sites_lock:
            if containers:
                _EPISODE_CONTAINERS.pop(containers[0].name, None)
            if not any(c.name in owned for c in self._published_sites):
                return
            self._published_sites = ()

    # -- lifecycle ---------------------------------------------------------
    async def reset(self) -> LiteEnvObservation:
        await self.close()
        if not _SITE_CONFIG_FILE.exists():
            raise EnvDepsMissingError(
                what=f"webarena_verified site config missing: {_SITE_CONFIG_FILE}",
                install=_INSTALL_HINT,
                see=_README,
            )
        base_config = json.loads(_SITE_CONFIG_FILE.read_text())
        _validate_site_config(base_config)
        # The task's writable sites get containers of their own; map and wikipedia
        # stay on the shared URLs of the site config.
        own_sites = [site for site in self._task["sites"] if site in SITE_IMAGES]
        loop = asyncio.get_running_loop()
        for site in own_sites:
            image = SITE_IMAGES[site].image
            if not await loop.run_in_executor(_EXECUTOR, image_present, image):
                raise EnvDepsMissingError(
                    what=f"webarena_verified site image {image} is not in the local docker store",
                    install=f"bash lite/gym/envs/webarena_verified/scripts/install.sh load {site}",
                    see=_README,
                )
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
            # Boot the episode's sites, then point the site config, prompt and start
            # URLs at them; the grader reads the same rebased config.
            await self._boot_sites(own_sites)
            origins: dict[str, str] = {}
            for c in self._sites:
                configured = urlsplit(_site_base_url(base_config, c.site))
                origins[f"{configured.scheme}://{configured.netloc}"] = c.base_url
            self._site_config = copy.deepcopy(base_config)
            for env in self._site_config["environments"].values():
                env["urls"] = [_rebase(u, origins) for u in env.get("urls", [])]
            (self._episode_root / _EPISODE_SITE_CONFIG).write_text(
                json.dumps(self._site_config, indent=2)
            )
            instruction = _rebase(self._task["instruction"], origins)
            start_urls = [_rebase(u, origins) for u in self._task["start_urls"]]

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
            for url in start_urls:
                page = await self._context.new_page()
                await _goto_until_serving(
                    page, url, what="start URL", retry_s=_START_URL_5XX_RETRY_S
                )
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
        text = instruction + self._instruction_suffix
        if self._dom:
            text += "\n\n" + page_text
        return LiteEnvObservation(
            image=screenshot,
            text=text,
            metadata={"task_dir": str(self.task_dir)},
        )

    async def _boot_sites(self, sites: list[str]) -> None:
        """Start one fresh container per site, one after another, into ``self._sites``.

        ONE docker-create slot is held across the whole episode, so a slot wait
        cannot fail after an earlier site is already up. Each container is
        published (``external_resource_id`` / ``_EPISODE_CONTAINERS``) as soon as
        it exists, so the drift reaper sees it for its whole live window. A
        failed boot removes what it started; a reset cancelled mid-boot leaves the
        boot thread running, and its containers are removed in the background.
        """
        if not sites:
            return
        identity = getattr(self, "identity", None) or EnvIdentity()
        task_id = str(self._task["task_id"])

        def boot() -> list[WebArenaSiteContainer]:
            booted: list[WebArenaSiteContainer] = []
            try:
                with docker_create_slot():
                    for site in sites:
                        booted.append(
                            new_site_container(
                                site,
                                task_id=task_id,
                                identity=identity,
                                boot_timeout=_SITE_BOOT_TIMEOUT_S,
                            )
                        )
                        booted[-1].start(
                            acquire_slot=False,
                            on_started=lambda: self._publish_sites(booted),
                        )
            except BaseException:
                try:
                    _destroy_all(booted)
                finally:
                    self._clear_published_sites(booted)
                raise
            return booted

        def _destroy_booted(containers: list[WebArenaSiteContainer]) -> None:
            try:
                _destroy_all(containers)
            finally:
                self._clear_published_sites(containers)

        boot_cf = _EXECUTOR.submit(boot)
        try:
            self._sites = await asyncio.wrap_future(boot_cf)
        except asyncio.CancelledError:
            spawn_background_destroy(
                boot_cf, on_result=_destroy_booted, thread_name="webarena_verified-bg-destroy"
            )
            raise

    async def _gitlab_storage_state(
        self, base_url: str, creds: dict[str, Any]
    ) -> dict[str, Any]:
        """Form-login to gitlab, retrying the whole attempt through boot-time failures.

        The sign-in page is retried by ``_goto_until_serving``; the POST itself
        can also 5xx or leave the form on the sign-in page, which would leave
        the episode without a session. Each attempt opens a fresh context: the
        form's CSRF token is bound to its session, so a retry inside the old
        context would resubmit a spent token. Everything runs inside
        ``_START_URL_5XX_RETRY_S``; a site still failing after that is a bad
        boot -> ``CapacityExhausted``. The throwaway context keeps login
        traffic out of the graded HAR.
        """
        from playwright.async_api import Error as PlaywrightError

        deadline = time.monotonic() + _START_URL_5XX_RETRY_S
        first_delay, max_delay = _START_URL_5XX_BACKOFF_S
        delay = first_delay
        last = "no attempt"
        while True:
            ctx = await self._browser.new_context()
            try:
                page = await ctx.new_page()
                await _goto_until_serving(
                    page,
                    f"{base_url}/users/sign_in",
                    what="gitlab login page",
                    retry_s=max(0.0, deadline - time.monotonic()),
                )
                await page.get_by_label("Username or email").fill(creds["username"])
                await page.get_by_label("Password").fill(creds["password"])
                await page.get_by_role("button", name="Sign in").click()
                await page.wait_for_load_state("domcontentloaded")
                settle_deadline = time.monotonic() + _LOGIN_URL_SETTLE_S
                while _is_sign_in_url(page.url) and time.monotonic() < settle_deadline:
                    await asyncio.sleep(0.1)
                if not _is_sign_in_url(page.url):
                    return await ctx.storage_state()
                last = f"still on the sign-in page ({page.url})"
            except PlaywrightError as error:
                last = f"{type(error).__name__}: {error}"
            finally:
                # A wedged context can raise from close(); that must not replace
                # the attempt's own outcome (same policy as _close_browser).
                try:
                    await ctx.close()
                except Exception:  # noqa: BLE001 - the attempt's outcome must survive
                    pass
            if time.monotonic() >= deadline:
                raise CapacityExhausted.warming(
                    what=(
                        f"webarena_verified gitlab login {base_url} failed after "
                        f"{_START_URL_5XX_RETRY_S:.0f}s (last: {last}); the "
                        "episode's site container is a bad boot"
                    ),
                )
            await asyncio.sleep(delay)
            delay = min(delay * 2.0, max_delay)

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
                storage_state = await self._gitlab_storage_state(
                    _site_base_url(self._site_config, site), creds
                )
            elif creds:
                raise ValueError(
                    f"webarena_verified: no login path for site {site!r} "
                    "(enable use_header_login in the site config)"
                )
        return headers, storage_state

    async def close(self) -> None:
        """Close the browser, remove the episode's site containers, and delete a temp
        episode root (``trajectory_dir: ""``)."""
        await self._close_browser()
        with self._sites_lock:
            sites = self._sites
            published = self._published_sites
        # A boot cancelled before the final assignment may only have published
        # part of the episode; destroy both views (deduped by name).
        containers = {c.name: c for c in (*sites, *published)}
        if containers:
            await asyncio.get_running_loop().run_in_executor(
                _EXECUTOR, _destroy_all, list(containers.values())
            )
            # Keep reporting the containers while destroy() runs; clear only the
            # state this close still owns (a concurrent boot may have published a
            # newer tuple/list).
            with self._sites_lock:
                if self._published_sites is published:
                    self._published_sites = ()
                if self._sites is sites:
                    self._sites = []
                for name in containers:
                    _EPISODE_CONTAINERS.pop(name, None)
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
            str(self._episode_root / _EPISODE_SITE_CONFIG),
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
def _require_docker() -> None:
    """Fail early (and cheaply) when this host cannot run site containers."""
    if shutil.which("docker") is None:
        raise EnvDepsMissingError(
            what="docker CLI not found (needed for per-episode site containers)",
            install="install the docker CLI and ensure this host can run containers",
            see=_README,
        )


class WebArenaVerifiedServices(ContainerServices):
    """Per-episode site containers are reaped by the composed ``ContainerReaper``;
    ``ensure``/``health`` check this host's side: docker, the catalog, the
    playwright package, and the official grader."""

    def ensure(self, env_id: str) -> None:
        _require_docker()

    def reap(
        self, env_id: str, scope: ServerScope, in_use: set[str], *, boot: bool = False
    ) -> int:
        # An episode reports only its first site container as in use; keep the
        # others of the same episode too.
        in_use = in_use | {
            name for primary in in_use for name in _EPISODE_CONTAINERS.get(primary, ())
        }
        return super().reap(env_id, scope, in_use, boot=boot)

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
        _require_docker()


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
register_family(_ENV_ID, BackendFamily.DEDICATED)
