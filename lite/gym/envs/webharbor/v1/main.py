"""WebHarbor v1 -- CUA-Lite env for the 153-site WebHarbor release, graded by its task verifiers.

DEDICATED: every episode owns a container pair (``container.py``) -- the upstream per-site
image ``wildawm/webharbor:<site>-v1`` (fresh seed database per episode) plus a browser
sidecar running the webharbor.webvoyager Selenium server (``runtime/browser_server.py``).
The host side is a thin JSON-RPC client. When the episode ends, the task's own verifier
grades it inside the site container (``runtime/grade.py``): reward 1.0 / 0.0 from its
verdict, :class:`WebHarborVerifierError` when it produced none.

Tasks come from ``.cache/tasks.json`` (``scripts/install.sh tasks``, built from the
Harbor-format dataset ``ChilleD/WebHarbor-Tasks``). ``split`` is ``train``
(webharbor-train) or ``eval``; ``others.subsets`` lists every upstream subset of a task
(train / test / webvoyager / unused), so an eval picks one with e.g.
``--filter "lambda m: 'test' in m.others['subsets']"``.

The tool surface and step plumbing mirror webharbor.webvoyager's host client on purpose:
both drive the same Selenium action server, so a rollout config written for one runs
unchanged on the other.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import re
import subprocess
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

from lite.core.metadata import LiteCUAMetadata
from lite.core.tools.action_space import LITE_DESKTOP_KEY_ACTION_NAMES
from lite.core.tools.calls import EnvAction, RuntimeEnvAction
from lite.core.tools.extra_tools import (
    LiteBrowserNavToolSet,
    LiteFinishToolSet,
)
from lite.core.tools.schemas import (
    BaseTools,
    make_tool_schema,
    schema_type_error_reason,
    tool_arguments_match_schema_route_keys,
    tool_schema_name,
    tool_schema_validation_errors,
)
from lite.gym.base import LiteBaseEnv
from lite.gym.container import spawn_background_destroy
from lite.gym.envs.webharbor.v1.catalog import task_tests_tar, task_typing_action
from lite.gym.envs.webharbor.v1.container import (
    JUDGE_ENV_KEYS,
    WebHarborV1Container,
    WebHarborV1ContainerFactory,
)
from lite.gym.errors import CapacityExhausted, EnvDepsMissingError, WebHarborSidecarError
from lite.gym.registry import register, registry
from lite.gym.remote.reaper import ContainerServices
from lite.gym.services import EnvServerResource, register_services
from lite.gym.types import (
    EXECUTED_ACTIONS_INFO_KEY,
    LiteEnvObservation,
    LiteEnvStepResult,
)
from lite.gym.utils import config as env_config
from lite.gym.utils.backend.freshness import image_for
from lite.gym.utils.backend.model_inputs import (
    coerce_model_duration,
    project_model_keys,
)
from lite.gym.utils.config.identity import EnvIdentity
from lite.gym.utils.feedback.errors import (
    MODEL_ACTION_ERROR_TYPES,
    ToolErrorFeedback,
    current_feedback,
    invalid_action_arguments_message,
    model_visible_error_detail,
    parse_container_action_error_record,
    record_model_action_error,
    tool_execution_error_message,
    unavailable_action_message,
)
from lite.gym.utils.feedback.ingress import (
    invalid_action_message,
    is_active_extra_tool_call,
    prepare_env_tool_calls,
    standalone_tool_call_feedback,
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
from lite.utils.image import png_from_b64_async

logger = logging.getLogger(__name__)

ENV_ID = "webharbor.v1"
ENV_DIR = Path(__file__).parent
CFG = env_config.load(str(ENV_DIR))
CATALOG_PATH = ENV_DIR / ".cache" / "tasks.json"
TESTS_DIR = ENV_DIR / ".cache" / "tests"  # <site>.tar.gz of each site's verifier tests
_INSTALL = "bash lite/gym/envs/webharbor/v1/scripts/install.sh"
_SEE = "lite/gym/envs/webharbor/v1/README.md"

# ---------------------------------------------------------------------------
# Config defaults
# ---------------------------------------------------------------------------
_MAX_STEPS = CFG.env_kwargs["max_steps"]
_POST_ACTION_DELAY = CFG.env_kwargs["post_action_delay"]
_VIEWPORT = tuple(CFG.env_kwargs["viewport"])
_FIX_BOX_COLOR = CFG.env_kwargs["fix_box_color"]
_USE_SOM = CFG.env_kwargs["use_som"]
_INCLUDE_PAGE_CONTEXT_TEXT = bool(CFG.env_kwargs["include_page_context_text"])
_VALID_ACTIONS = resolve_valid_actions(
    CFG.env_kwargs["valid_actions"],
    env_name=ENV_ID,
    platform="browser",
)
_EXTRA_TOOLS = CFG.env_kwargs["extra_tools"]
_JUDGE: dict[str, Any] = CFG.env_kwargs.get("judge") or {}
_RUN_PACKAGE: dict[str, Any] = CFG.env_kwargs.get("run_package") or {}

_BROWSER_IMAGE = CFG.server_kwargs["browser_image"]
_SITE_MEMORY = CFG.server_kwargs["site_memory"]
_BROWSER_MEMORY = CFG.server_kwargs["browser_memory"]
_BOOT_TIMEOUT_S = float(CFG.server_kwargs["boot_timeout_s"])
_VERIFIER_TIMEOUT_S = float(CFG.server_kwargs["verifier_timeout_s"])
_EXECUTOR = ThreadPoolExecutor(
    max_workers=int(CFG.server_kwargs["max_workers"]),
    thread_name_prefix="webharbor.v1-exec",
)

_RPC_TIMEOUT_S = 180.0
_BROWSER_NAV: tuple[str, ...] = ("back", "goto")
_WEB_TEXT_COORD_RE = re.compile(r"\s*@\s*\(\d+\s*,\s*\d+\)")


# ---------------------------------------------------------------------------
# Tool surface (same as webharbor.webvoyager: the same Selenium action server)
# ---------------------------------------------------------------------------
def _function_tool_schema(
    name: str,
    description: str,
    properties: dict[str, dict[str, Any]],
    required: list[str],
) -> dict[str, Any]:
    return make_tool_schema(
        name,
        description=description,
        parameters={"type": "object", "properties": properties, "required": required},
    )


_LOCAL_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "click": _function_tool_schema(
        "click",
        "Click the interactive element at index [N] in the DOM tree.",
        {
            "index": {
                "type": "integer",
                "description": "The [N] index of the element shown in the DOM tree and "
                "screenshot marks.",
            }
        },
        ["index"],
    ),
    "input": _function_tool_schema(
        "input",
        "Type text into the interactive input element at index [N].",
        {
            "index": {
                "type": "integer",
                "description": "The [N] index of the input element shown in the DOM tree "
                "and screenshot marks.",
            },
            "text": {"type": "string", "description": "The text to enter."},
        },
        ["index", "text"],
    ),
    "scroll": _function_tool_schema(
        "scroll",
        "Scroll the page by a number of viewport pages.",
        {
            "down": {"type": "boolean", "description": "True to scroll down, false to scroll up."},
            "pages": {
                "type": "number",
                "description": "Number of viewport pages to scroll, e.g. 0.5, 1, or 2.",
            },
        },
        ["down", "pages"],
    ),
    "navigate": _function_tool_schema(
        "navigate",
        "Navigate the browser directly to a URL.",
        {"url": {"type": "string", "description": "The URL to navigate to."}},
        ["url"],
    ),
    "go_back": _function_tool_schema(
        "go_back",
        "Navigate to the previous page in browser history.",
        {},
        [],
    ),
}
_LOCAL_TOOL_NAMES = frozenset(_LOCAL_TOOL_SCHEMAS)


class WebHarborV1Tools(BaseTools):
    """Two shared nav tools + the five WebHarbor-style SoM tools of the Selenium
    server. ``response``/``terminate`` are resolved centrally and must NOT be listed."""

    _SCHEMAS: ClassVar[dict[str, dict[str, Any]]] = {
        **{
            tool_schema_name(schema): schema
            for schema in LiteBrowserNavToolSet.get_tool_schemas(include=list(_BROWSER_NAV))
        },
        **_LOCAL_TOOL_SCHEMAS,
    }


_STANDALONE_EXTRA_TOOLS = (
    frozenset({"back", "goto", "input", "navigate", "go_back"}) | LiteFinishToolSet.get_tool_names()
)
_SHAPE_ROUTED_EXTRA_TOOLS = frozenset({"click", "scroll"})
#: Finish tools cannot live in an env's own set, so the union is not optional.
_KNOWN_STANDALONE_TOOL_NAMES = (
    WebHarborV1Tools.get_tool_names() | LiteFinishToolSet.get_tool_names()
)
#: Builder-side no-override default, resolved ONCE at import.
_DEFAULT_EXTRA_TOOL_SCHEMAS = resolve_extra_tools(
    _EXTRA_TOOLS, tools=WebHarborV1Tools, env_name=ENV_ID
)


def _to_container_action(action: EnvAction) -> EnvAction:
    """Canonical ``type`` spells "submit" as a trailing newline; the Selenium
    server takes it as ``press_enter`` (U+000A is not Return for ``send_keys``)."""
    if action["name"] != "type":
        return action
    text = str(action["arguments"].get("text", ""))
    press_enter = text.endswith("\n")
    return {
        **action,
        "arguments": {
            **action["arguments"],
            "text": text[:-1] if press_enter else text,
            "press_enter": press_enter,
        },
    }


def _is_standalone_extra_call(action: EnvAction) -> bool:
    name = action["name"]
    args = action["arguments"]
    if name in _STANDALONE_EXTRA_TOOLS:
        return True
    return (name == "click" and "index" in args) or (name == "scroll" and "pages" in args)


def _shape_routed_extra_argument_error(
    action: EnvAction,
    extra_tool_schemas: list[dict[str, Any]] | None,
) -> str | None:
    """``click``/``scroll`` are either coordinate GUI actions or SoM DOM-index
    extras; once the SoM discriminator key is present, malformed parameters are
    reported against the extra-tool schema instead of reaching the server."""
    name = action["name"]
    if name not in _SHAPE_ROUTED_EXTRA_TOOLS or not _is_standalone_extra_call(action):
        return None
    schema = next(
        (schema for schema in extra_tool_schemas or [] if tool_schema_name(schema) == name),
        None,
    )
    if schema is None:
        return None
    args = action["arguments"]
    if not tool_arguments_match_schema_route_keys(schema, args):
        return invalid_action_arguments_message(
            name, f"{name}.arguments do not match its tool schema"
        )
    errors = tool_schema_validation_errors(schema, args)
    if not errors:
        return None
    err = errors[0]
    path = ".".join(str(part) for part in err.path)
    field = f"{name}.arguments.{path}" if path else f"{name}.arguments"
    if err.validator == "type" and isinstance(err.validator_value, str):
        return invalid_action_arguments_message(
            name, schema_type_error_reason(field, err.validator_value)
        )
    if err.validator == "required":
        missing = str(err.message).split("'", 2)[1:2]
        if missing:
            return invalid_action_arguments_message(
                name, f"{name}.arguments.{missing[0]} is required"
            )
    return invalid_action_arguments_message(name, f"{field} {err.message}")


def _pair_action_errors(
    actions: list[EnvAction],
    result_call_ids: list[str | None],
    action_errors: list[dict[str, Any]] | None,
    legacy_errors: list[str],
) -> dict[str, str]:
    """Attribute server model-action errors to the originating call."""
    paired: dict[str, str] = {}

    def add(index: int, message: str) -> None:
        if index < 0 or index >= len(result_call_ids):
            return
        call_id = result_call_ids[index]
        if not call_id:
            return
        paired[call_id] = f"{paired[call_id]}\n{message}" if call_id in paired else message

    paired_indices: set[int] = set()
    structured_legacy_counts: dict[str, int] = {}

    def invalid_arguments_text(index: int, text: str, *, name: str | None = None) -> str:
        action_name = str(
            name or (actions[index]["name"] if 0 <= index < len(actions) else "action")
        )
        raw_detail = str(text).removeprefix(f"{action_name}: ").strip()
        detail = model_visible_error_detail(
            raw_detail, fallback="arguments could not be interpreted"
        )
        return invalid_action_arguments_message(action_name, detail)

    for raw_record in action_errors or []:
        fallback_name = None
        if isinstance(raw_record, dict):
            raw_index = raw_record.get("index")
            if isinstance(raw_index, int) and 0 <= raw_index < len(actions):
                fallback_name = str(actions[raw_index].get("name") or "action")
        record = parse_container_action_error_record(
            raw_record,
            result_call_ids=result_call_ids,
            fallback_name=fallback_name,
        )
        if record is None:
            continue
        index = record.index
        name = record.name
        error = record.error or record.message
        if record.kind == "model_action":
            add(index, invalid_arguments_text(index, error, name=name))
            legacy_text = f"{name}: {error}"
            structured_legacy_counts[legacy_text] = structured_legacy_counts.get(legacy_text, 0) + 1
        else:
            add(index, tool_execution_error_message(name, "execution failed"))
        paired_indices.add(index)

    next_index = 0
    for error in legacy_errors:
        text = str(error)
        if structured_legacy_counts.get(text, 0) > 0:
            structured_legacy_counts[text] -= 1
            continue
        index = next(
            (
                i
                for i in range(next_index, len(actions))
                if i not in paired_indices and text.startswith(f"{actions[i]['name']}:")
            ),
            None,
        )
        if index is None:
            index = next(
                (i for i in range(len(actions) - 1, -1, -1) if i not in paired_indices), None
            )
            if index is None:
                continue
        else:
            next_index = index + 1
        add(index, invalid_arguments_text(index, text))
        paired_indices.add(index)
    return paired


def _web_observation_text(
    resp: dict[str, Any], *, strip_coords: bool, include_page_context_text: bool
) -> str:
    if not include_page_context_text:
        return ""
    web_text = str(resp.get("web_text") or "")
    if strip_coords:
        web_text = _WEB_TEXT_COORD_RE.sub("", web_text)
    parts: list[str] = []
    if resp.get("url"):
        parts.append(f"CURRENT URL: {resp['url']}")
    if resp.get("title"):
        parts.append(f"PAGE TITLE: {resp['title']}")
    if web_text:
        parts.append(f"DOM:\n{web_text}")
    return "\n".join(parts)


def _web_rejection_feedback_text(
    resp: dict[str, Any], web_text: str, *, include_page_context_text: bool
) -> str | None:
    if not include_page_context_text:
        return None
    if web_text:
        return web_text
    parts: list[str] = []
    if resp.get("url"):
        parts.append(f"CURRENT URL: {resp['url']}")
    if resp.get("title"):
        parts.append(f"PAGE TITLE: {resp['title']}")
    return "\n".join(parts) or "Current page context is unchanged."


# ---------------------------------------------------------------------------
# Catalog + registration
# ---------------------------------------------------------------------------
def _task_metadata(task: dict[str, Any]) -> LiteCUAMetadata:
    """Same-source metadata builder (registered == no-override live)."""
    others = {
        "source": ENV_ID,
        "site": task["site"],
        "subsets": list(task["subsets"]),
        "upstream_task_id": task["upstream_task_id"],
        "upstream_url": task["upstream_url"],
        "start_url": task["start_url"],
        "site_image": task["site_image"],
        "uses_llm_judge": bool(task["uses_llm_judge"]),
        "max_steps": _MAX_STEPS,
        "viewport": tuple(_VIEWPORT),
    }
    return LiteCUAMetadata(
        dims=("browser", "use"),
        valid_actions=copy_valid_actions(_VALID_ACTIONS),
        extra_tool_schemas=list(_DEFAULT_EXTRA_TOOL_SCHEMAS),
        others=others,
    )


def _register_tasks() -> None:
    """Register every catalog row; a missing catalog registers nothing (the
    ``ensure`` hook then reports how to build it)."""
    if not CATALOG_PATH.is_file():
        return
    registry.set_env_make_kwargs(ENV_ID, CFG.make_kwargs)
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    for task_id, task in catalog.items():
        register(
            key=f"{ENV_ID}@{task_id}",
            entry_point=partial(WebHarborV1Env, task_id=task_id, task=task),
            split=task["split"],
            metadata=_task_metadata(task),
        )


def _judge_env(judge: dict[str, Any], site: str) -> dict[str, str]:
    """The judge settings the verifiers read (``OPENAI_API_KEY``/``OPENAI_BASE_URL``/
    ``JUDGE_MODEL``): each from its ``WEBHARBOR_V1_JUDGE_*`` env var when set, else
    the per-run ``env_kwargs.judge``, else the yaml default. Empty when no judge
    model is configured. A ``site`` in ``judge.full_endpoint_sites`` has its verifier
    POST to ``OPENAI_BASE_URL`` as the COMPLETE chat endpoint, so the base URL is
    completed here; every other judge site appends ``/chat/completions`` itself."""
    model = os.environ.get("WEBHARBOR_V1_JUDGE_MODEL") or str(judge.get("model") or "")
    if not model:
        return {}
    base_url = os.environ.get("WEBHARBOR_V1_JUDGE_BASE_URL") or str(judge.get("base_url") or "")
    if base_url and site in (judge.get("full_endpoint_sites") or ()):
        base_url = base_url.rstrip("/") + "/chat/completions"
    key_var = os.environ.get("WEBHARBOR_V1_JUDGE_API_KEY_VAR") or str(
        judge.get("api_key_env_var") or "OPENAI_API_KEY"
    )
    env = dict(zip(JUDGE_ENV_KEYS, (os.environ.get(key_var, ""), base_url, model), strict=True))
    missing = [name for name, value in env.items() if not value]
    if missing:
        raise EnvDepsMissingError(
            what=f"{ENV_ID} judge model {model!r} is configured but {missing} are empty "
            f"(key comes from ${key_var})",
            install=f"export {key_var}=... WEBHARBOR_V1_JUDGE_BASE_URL=...",
            see=_SEE,
        )
    return env


# ---------------------------------------------------------------------------
# Env
# ---------------------------------------------------------------------------
class WebHarborV1Env(LiteBaseEnv, EnvServerResource):
    """One WebHarbor v1 task: a fresh site + browser container pair per episode,
    graded by the task verifier at episode end."""

    EXTRA_TOOLS: ClassVar[type[BaseTools]] = WebHarborV1Tools

    def __init__(
        self,
        *,
        task_id: str,
        task: dict[str, Any],
        max_steps: int = _MAX_STEPS,
        post_action_delay: float = _POST_ACTION_DELAY,
        viewport: tuple[int, int] = _VIEWPORT,
        fix_box_color: bool = _FIX_BOX_COLOR,
        use_som: bool = _USE_SOM,
        include_page_context_text: bool = _INCLUDE_PAGE_CONTEXT_TEXT,
        valid_actions: list[str] | None = _VALID_ACTIONS,
        extra_tools: list[str] | None = _EXTRA_TOOLS,
        judge: dict[str, Any] | None = None,
        run_package: dict[str, Any] | None = None,
        cursor: bool = True,
    ) -> None:
        self._task_id = task_id
        self._task = dict(task)  # the registration-side row is shared: copy, don't alias
        self._max_steps = int(max_steps)
        self._post_action_delay = post_action_delay
        self._cursor = cursor
        self._viewport = tuple(viewport)
        self._fix_box_color = fix_box_color
        self._use_som = use_som
        self._include_page_context_text = include_page_context_text
        self._valid_actions = resolve_valid_actions(
            valid_actions, env_name=ENV_ID, platform="browser"
        )
        self._judge = {**_JUDGE, **(judge or {})}
        self._run_package = {**_RUN_PACKAGE, **(run_package or {})}
        requested = list(extra_tools or [])
        self._extra_tool_schemas = type(self).extra_tool_schemas(extra_tools)
        # A deliberately empty GUI enum (bid-only SoM rows) means "no coordinates".
        self._strip_web_text_coords = self._valid_actions == [] and bool(
            set(requested) & _LOCAL_TOOL_NAMES
        )

        self._container: WebHarborV1Container | None = None
        self._pending: WebHarborV1Container | None = None
        self._pending_cf_future: Any = None
        self._instance_id: str | None = None
        self._agent_response: str | None = None
        self._tests_tar: bytes | None = None
        self._last_observation_image: bytes | None = None
        self._last_observation_text: str | None = None
        self._last_observation_metadata: dict[str, Any] = {}
        self._step_count = 0

    @property
    def max_steps(self) -> int:
        return self._max_steps

    _task_metadata = staticmethod(_task_metadata)

    def _runtime_metadata(self) -> LiteCUAMetadata:
        md = self._task_metadata(self._task)
        return dataclasses.replace(
            md,
            valid_actions=self._valid_actions,
            extra_tool_schemas=self._extra_tool_schemas,
            others={**md.others, "max_steps": self.max_steps, "viewport": self._viewport},
        )

    @property
    def external_resource_id(self) -> str | None:
        c = self._container or self._pending
        return c.name if c is not None else None

    # -----------------------------------------------------------------------
    # Container RPC
    # -----------------------------------------------------------------------
    def _post(
        self, path: str, body: dict[str, Any], *, timeout: float = _RPC_TIMEOUT_S
    ) -> dict[str, Any]:
        if self._container is None:
            raise RuntimeError(f"{ENV_ID} {path} called without a running container")
        url = self._container.base_url + path
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode(),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            if e.code == 503:
                raise CapacityExhausted(
                    what=f"{ENV_ID} browser busy ({path}): {detail}",
                    retry_after_s=30.0,
                ) from e
            # Terminal, not a bare RuntimeError: the remote client would classify
            # the unknown type retryable and re-run a dead episode to the limit.
            raise WebHarborSidecarError(
                f"{ENV_ID} container {path} returned {e.code}: {detail}"
            ) from e
        except urllib.error.URLError as e:
            # The sidecar shares the site container's PID namespace: unreachable
            # means dead, terminal for this episode.
            raise WebHarborSidecarError(f"{ENV_ID} container {path} unreachable: {e.reason}") from e
        except (OSError, ValueError) as e:
            # read()-timeouts and non-JSON 200 bodies from a dying sidecar.
            raise WebHarborSidecarError(f"{ENV_ID} container {path}: {e}") from e

    def _spawn_background_destroy(self, cf: Any, container: WebHarborV1Container | None) -> None:
        """Reap an in-flight build()/start() future's container (a build() future
        RETURNS it, so ``container`` may be None)."""

        def _destroy(c: WebHarborV1Container | None) -> None:
            if c is not None:
                c.destroy()

        spawn_background_destroy(
            cf,
            on_result=lambda res: _destroy(container if container is not None else res),
            on_failure=lambda _e: _destroy(container),
            thread_name="webharbor.v1-bg-destroy",
        )

    async def _teardown_existing(self) -> None:
        loop = asyncio.get_event_loop()
        for attr in ("_container", "_pending"):
            c = getattr(self, attr)
            if c is None:
                continue
            try:
                await loop.run_in_executor(_EXECUTOR, c.destroy)
            finally:
                # Null AFTER destroy, and only if still ours: an eager null blanks
                # external_resource_id while the container is alive, inviting the
                # drift reaper to race our own teardown.
                if getattr(self, attr) is c:
                    setattr(self, attr, None)

    # -----------------------------------------------------------------------
    # Evaluation
    # -----------------------------------------------------------------------
    async def _evaluate(self) -> tuple[float, dict[str, Any]]:
        """Grade the finished episode with the task verifier. A verdict is the
        reward (1.0 pass / 0.0 fail, including "no answer"); no verdict raises
        :class:`WebHarborVerifierError` (the sample is dropped, never scored 0)."""
        assert self._container is not None and self._tests_tar is not None
        loop = asyncio.get_event_loop()
        summary = await loop.run_in_executor(_EXECUTOR, partial(self._post, "/finalize", {}))
        result = await loop.run_in_executor(
            _EXECUTOR,
            partial(
                self._container.grade,
                tests_tar=self._tests_tar,
                site=self._task["site"],
                db_name=self._task["db_name"],
                verify_module=self._task["verify_module"],
                timeout_s=_VERIFIER_TIMEOUT_S,
                judge_env=_judge_env(self._judge, self._task["site"])
                if self._task["uses_llm_judge"]
                else {},
                task=self._task_id,
            ),
        )
        verdict = result["verdict"]
        return float(result["reward"]), {
            "verifier": {
                "pass": bool(verdict.get("pass")),
                "reason": verdict.get("reason"),
                "checks_passed": result["checks_passed"],
                "checks_failed": result["checks_failed"],
                "evidence": verdict.get("evidence"),
                "termination_reason": summary.get("termination_reason"),
            },
        }

    # -----------------------------------------------------------------------
    # Gym interface
    # -----------------------------------------------------------------------
    async def reset(self) -> LiteEnvObservation:
        loop = asyncio.get_event_loop()
        if self._task["uses_llm_judge"] and not _judge_env(self._judge, self._task["site"]):
            raise EnvDepsMissingError(
                what=f"{ENV_ID}@{self._task_id}: its verifier calls an LLM judge "
                "and no judge model is set",
                install="set env_kwargs.judge.model "
                "(or WEBHARBOR_V1_JUDGE_MODEL/_BASE_URL/_API_KEY_VAR), "
                "or skip these tasks with --filter \"lambda m: not m.others['uses_llm_judge']\"",
                see=_SEE,
            )
        if self._pending_cf_future is not None:
            self._spawn_background_destroy(self._pending_cf_future, self._pending)
            self._pending_cf_future = None
            self._pending = None
        await self._teardown_existing()
        self._instance_id = None
        self._agent_response = None
        self._step_count = 0

        site_image = self._task["site_image"]
        if not await loop.run_in_executor(_EXECUTOR, _site_image_present, site_image):
            raise EnvDepsMissingError(
                what=f"{ENV_ID} site image {site_image} is not in the local docker store",
                install=f"{_INSTALL} pull --sites {self._task['site']}",
                see=_SEE,
            )
        # The verifier's tests, read before booting so a missing or stale
        # archive fails the reset instead of the grade at episode end; they
        # also name the action the verifier finds typed text under.
        try:
            self._tests_tar = await loop.run_in_executor(
                _EXECUTOR,
                task_tests_tar,
                TESTS_DIR / f"{self._task['site']}.tar.gz",
                self._task_id,
            )
            typing_action = task_typing_action(self._tests_tar)
        except (OSError, ValueError) as e:
            raise EnvDepsMissingError(
                what=f"{ENV_ID} verifier tests for {self._task_id} are missing or unusable ({e})",
                install=f"{_INSTALL} tasks",
                see=_SEE,
            ) from e

        identity = getattr(self, "identity", None) or EnvIdentity()
        factory = WebHarborV1ContainerFactory(
            site_image=site_image,
            browser_image=_BROWSER_IMAGE,
            site_port=int(self._task["port"]),
            site_memory=_SITE_MEMORY,
            browser_memory=_BROWSER_MEMORY,
            boot_timeout=_BOOT_TIMEOUT_S,
            session_id=identity.session_id,
            token_hash=identity.token_hash,
            server_port=identity.server_port,
            task_id=self._task_id,
        )
        # build() is fast (port + names): a tracked future so a cancel can't orphan the port.
        build_cf = _EXECUTOR.submit(factory.build)
        self._pending_cf_future = build_cf
        try:
            container = await asyncio.wrap_future(build_cf, loop=loop)
        except BaseException:
            self._pending_cf_future = None
            self._spawn_background_destroy(build_cf, None)
            raise
        self._pending = container
        self._pending_cf_future = None

        # start() = docker run site + browser sidecar + wait for /healthz.
        start_cf = _EXECUTOR.submit(container.start)
        self._pending_cf_future = start_cf
        try:
            await asyncio.wrap_future(start_cf, loop=loop)
        except BaseException:
            self._pending_cf_future = None
            self._pending = None
            if start_cf.done():
                await loop.run_in_executor(_EXECUTOR, container.destroy)
            else:
                self._spawn_background_destroy(start_cf, container)
            raise
        self._container = container
        self._pending = None

        resp = await loop.run_in_executor(
            _EXECUTOR,
            partial(
                self._post,
                "/reset",
                {
                    "task_id": self._task_id,
                    "upstream_task_id": self._task["upstream_task_id"],
                    "task_ques": self._task["task_ques"],
                    "instruction": self._task["instruction"],
                    "start_url": self._task["start_url"],
                    "typing_action": typing_action,
                    # The site's run-package layout (configs/default.yaml
                    # ``run_package``): keyword arguments of the sidecar's Recorder.
                    "run_package": self._run_package.get(self._task["site"]) or {},
                    "max_steps": self.max_steps,
                    "viewport": list(self._viewport),
                    "fix_box_color": self._fix_box_color,
                    "use_som": self._use_som,
                    "cursor": self._cursor,
                },
            ),
        )
        self._instance_id = resp["instance_id"]

        png = await png_from_b64_async(resp.get("screenshot_b64"))
        raw_web_text = str(resp.get("web_text") or "")
        web_text = _web_observation_text(
            resp,
            strip_coords=self._strip_web_text_coords,
            include_page_context_text=self._include_page_context_text,
        )
        metadata = {
            "url": resp.get("url", ""),
            "title": resp.get("title", ""),
            "web_text": raw_web_text,
        }
        if web_text:
            metadata["model_web_text"] = web_text
        self._last_observation_image = png
        self._last_observation_text = _web_rejection_feedback_text(
            resp,
            web_text,
            include_page_context_text=self._include_page_context_text,
        )
        self._last_observation_metadata = {**metadata, "downloads": []}
        return LiteEnvObservation(image=png, text=self._task["instruction"], metadata=metadata)

    async def step(self, actions: list[RuntimeEnvAction]) -> LiteEnvStepResult:
        if self._instance_id is None:
            raise RuntimeError(f"{ENV_ID} step() called before reset()")
        result_call_ids = ordered_tool_call_ids(actions)
        metadata = self.metadata
        actions_with_result_ids, action_errors = prepare_env_tool_calls(
            actions,
            metadata,
            defer_extra_schema_validation_for=_SHAPE_ROUTED_EXTRA_TOOLS,
        )
        action_errors: dict[str, ToolErrorFeedback] = dict(action_errors)
        actions_to_send: list[EnvAction] = []
        sent_result_call_ids: list[str | None] = []
        # Identity of each SENT action's ORIGINAL dict (the rebuild below pairs
        # frames by these): the wait/key admission rebinds `action` to a new
        # dict before the append, so the appended object's id no longer matches
        # the slot's dict in actions_with_result_ids.
        sent_original_ids: list[int] = []
        extra_tool_schemas = metadata.extra_tool_schemas

        # Host-side admission: reject what the server must never see.
        for action, result_call_id in actions_with_result_ids:
            original_id = id(action)
            name = action["name"]
            if name == "done":
                if result_call_id:
                    action_errors[result_call_id] = current_feedback(
                        unavailable_action_message(name)
                    )
                continue
            argument_error = _shape_routed_extra_argument_error(action, extra_tool_schemas)
            if argument_error:
                if result_call_id:
                    action_errors[result_call_id] = current_feedback(argument_error)
                continue
            tool_feedback = standalone_tool_call_feedback(
                action,
                _KNOWN_STANDALONE_TOOL_NAMES,
                extra_tool_schemas,
                is_standalone_action_tool=_is_standalone_extra_call,
            )
            if tool_feedback is not None:
                if result_call_id:
                    action_errors[result_call_id] = tool_feedback
                continue
            if _is_standalone_extra_call(action):
                if not is_active_extra_tool_call(action, extra_tool_schemas):
                    if result_call_id:
                        action_errors[result_call_id] = current_feedback(
                            unavailable_action_message(name)
                        )
                    continue
            else:
                invalid_action = invalid_action_message(action, metadata.valid_actions)
                if invalid_action:
                    if result_call_id:
                        action_errors[result_call_id] = current_feedback(invalid_action)
                    continue
            if name == "wait":
                try:
                    duration = coerce_model_duration(
                        action["arguments"].get("duration", 1.0), action_name="wait"
                    )
                except MODEL_ACTION_ERROR_TYPES as e:
                    record_model_action_error(action_errors, result_call_id, e, action_name=name)
                    continue
                action = {**action, "arguments": {**action["arguments"], "duration": duration}}
            if name in LITE_DESKTOP_KEY_ACTION_NAMES:
                try:
                    # Selenium backend: project to W3C WebDriver code points;
                    # missing/empty ``keys`` is a malformed argument.
                    keys = project_model_keys(
                        action["arguments"].get("keys", []), action_name=name, backend="selenium"
                    )
                except MODEL_ACTION_ERROR_TYPES as e:
                    record_model_action_error(action_errors, result_call_id, e, action_name=name)
                    continue
                action = {**action, "arguments": {**action["arguments"], "keys": keys}}
            actions_to_send.append(action)
            sent_result_call_ids.append(result_call_id)
            sent_original_ids.append(original_id)

        # Budget is consumed by the TURN, even when nothing was executable.
        self._step_count += 1
        if not actions_to_send:
            # Nothing to execute, but the turn that exhausts the budget is still graded.
            truncated = self._step_count >= self.max_steps
            reward: float | None = None
            eval_info: dict[str, Any] = {}
            if truncated:
                reward, eval_info = await self._evaluate()
            return build_tool_results_from_decisions(
                LiteEnvStepResult(
                    reward=reward,
                    terminated=False,
                    truncated=truncated,
                    info={
                        EXECUTED_ACTIONS_INFO_KEY: [],
                        "errors": [],
                        "downloads": self._last_observation_metadata.get("downloads", []),
                        "answer": self._agent_response,
                        **eval_info,
                    },
                ),
                ordered_call_ids=result_call_ids,
                continue_call_ids=result_call_ids,
                images=[self._last_observation_image],
                text=self._last_observation_text,
                metadata=self._last_observation_metadata,
                feedback=action_errors,
            )

        # Execute: the browser server runs the batch one action at a time.
        loop = asyncio.get_event_loop()
        resp = await loop.run_in_executor(
            _EXECUTOR,
            partial(
                self._post,
                "/step",
                {
                    "instance_id": self._instance_id,
                    "actions": [_to_container_action(a) for a in actions_to_send],
                    "post_action_delay": self._post_action_delay,
                    "cursor": self._cursor,
                    "step_count": self._step_count,  # the host owns the budget
                },
            ),
        )
        terminated = bool(resp.get("terminated"))
        # Finish calls that ended the episode get no continuation observation.
        terminal_call_ids = (
            {
                action["call_id"]
                for action in actions_to_send
                if action["name"] in LiteFinishToolSet.get_tool_names() and action.get("call_id")
            }
            if terminated
            else set()
        )
        truncated = bool(resp.get("truncated"))

        # One frame per processed action, in order; a host-rejected slot repeats
        # the frame before it (it changed nothing), which for a leading slot is
        # the observation the model acted on.
        pngs = [
            frame
            for frame in [await png_from_b64_async(entry) for entry in resp["screenshots_b64"]]
            if frame is not None
        ]
        if pngs and len(actions_to_send) < len(actions_with_result_ids):
            sent_ids = sent_original_ids
            rebuilt: list[bytes] = []
            executed_frames = iter(pngs)
            previous = self._last_observation_image
            for action, _rid in actions_with_result_ids:
                if id(action) in sent_ids:
                    previous = next(executed_frames, pngs[-1])
                rebuilt.append(previous)
            pngs = rebuilt
        png = pngs[-1] if pngs else None
        if resp.get("answer"):
            self._agent_response = resp["answer"]

        # Grade at episode end.
        reward = None
        eval_info = {}
        if terminated or truncated:
            reward, eval_info = await self._evaluate()

        raw_web_text = str(resp.get("web_text") or "")
        web_text = _web_observation_text(
            resp,
            strip_coords=self._strip_web_text_coords,
            include_page_context_text=self._include_page_context_text,
        )
        obs_metadata = {
            "url": resp.get("url", ""),
            "title": resp.get("title", ""),
            "web_text": raw_web_text,
            "downloads": resp.get("downloads", []),
        }
        if web_text:
            obs_metadata["model_web_text"] = web_text
        self._last_observation_image = png
        self._last_observation_text = _web_rejection_feedback_text(
            resp,
            web_text,
            include_page_context_text=self._include_page_context_text,
        )
        self._last_observation_metadata = obs_metadata
        # Server action failures are per-call feedback, paired to their call id.
        action_errors.update(
            {
                call_id: current_feedback(message)
                for call_id, message in _pair_action_errors(
                    actions_to_send,
                    sent_result_call_ids,
                    list(resp.get("action_errors") or []),
                    list(resp.get("errors") or []),
                ).items()
            }
        )
        return build_tool_results_from_decisions(
            LiteEnvStepResult(
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                info={
                    EXECUTED_ACTIONS_INFO_KEY: resp.get("executed", []),
                    "errors": resp.get("errors", []),
                    "downloads": resp.get("downloads", []),
                    "answer": resp.get("answer"),
                    **eval_info,
                },
            ),
            ordered_call_ids=result_call_ids,
            continue_call_ids=[c for c in result_call_ids if c not in terminal_call_ids],
            images=pngs,
            text=self._last_observation_text,
            metadata=obs_metadata,
            feedback=action_errors,
        )

    async def close(self) -> None:
        loop = asyncio.get_event_loop()
        self._last_observation_image = None
        self._last_observation_text = None
        self._last_observation_metadata = {}
        self._step_count = 0
        if self._container is not None and self._instance_id is not None:
            try:
                await loop.run_in_executor(
                    _EXECUTOR, partial(self._post, "/close", {}, timeout=15.0)
                )
            except Exception as e:
                logger.warning("%s browser close failed: %s", ENV_ID, e)
        self._instance_id = None
        if self._pending_cf_future is not None:
            self._spawn_background_destroy(self._pending_cf_future, self._pending)
            self._pending_cf_future = None
            self._pending = None
        await self._teardown_existing()


# ---------------------------------------------------------------------------
# Env-server services
# ---------------------------------------------------------------------------
class WebHarborV1Services(ContainerServices):
    """Catalog registration on demand, image checks at startup; per-episode
    containers are reaped by the composed ``ContainerReaper``."""

    def register_tasks(self, env_id: str) -> None:
        _register_tasks()

    def ensure(self, env_id: str) -> None:
        if not (CATALOG_PATH.is_file() and TESTS_DIR.is_dir()):
            raise EnvDepsMissingError(
                what=f"{ENV_ID} task catalog {CATALOG_PATH} or tests archives {TESTS_DIR} "
                "not built",
                install=f"{_INSTALL} tasks",
                see=_SEE,
            )
        # The browser sidecar runs the webharbor.webvoyager image, so it must be
        # present and fresh against that env's sources.
        image_for("webharbor.webvoyager", tag=_BROWSER_IMAGE).ensure_runnable()

    def health(self, env_id: str) -> None:
        if not (CATALOG_PATH.is_file() and TESTS_DIR.is_dir()):
            raise EnvDepsMissingError(
                what=f"{ENV_ID} task catalog not built",
                install=f"{_INSTALL} tasks",
                see=_SEE,
            )


def _site_image_present(image: str) -> bool:
    """True when ``image`` is in the local docker image store."""
    r = subprocess.run(["docker", "image", "inspect", image], capture_output=True, timeout=30)
    return r.returncode == 0


register_services(ENV_ID, WebHarborV1Services())
from lite.gym.services import BackendFamily, register_family  # noqa: E402

register_family(ENV_ID, BackendFamily.DEDICATED)
