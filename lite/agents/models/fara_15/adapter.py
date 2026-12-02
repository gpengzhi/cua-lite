"""
Fara1.5 Adapters

Adapter family for **Fara1.5** (``microsoft/Fara1.5-{4B,9B,27B}``), Microsoft's
Qwen3.5-based computer-use agent for web browsing (the "FaraNext browser"
action set). Subclasses :class:`Qwen3VLBaseAdapter` — Fara1.5 shares the
Qwen3-VL/Qwen3.5 coordinate convention (model emits coordinates in a fixed
**1000x1000 display space** == cua-lite normalized [0, 1000]; NO rescaling),
the JSON ``<tool_call>{json}</tool_call>`` tool-call blocks, the native ``<think>``
thinking channel, and the factor-32 smart_resize grid — and overrides the
Fara1.5 deltas:

  * **System prompt** — the reference ``build_fara_fn_call_template``
    composition (``fara/src/fara/agents/fara/_prompts.py``): identity +
    critical-points + the ``<tools>`` function-call framing, joined by blank
    lines. Identity + critical points are the ``system_prompt`` default and
    the inherited ``render_step`` appends the framing. The whole system
    message is the reference prompt (pinned by
    ``tests/agents/models/fara_15/_reference_goldens``) minus the action
    values the config's gates prune: ``read_page_answer_question`` always,
    plus ``visit_url`` / ``web_search`` (with their ``url`` / ``query``
    parameters) where ``goto`` is off (see ``action_space.py``).
    NO ``"You are a helpful assistant."`` prefix (the Fara-1.0 preface) and NO
    Qwen ``# Tools`` header — the identity text IS the system message head.
  * **smart_resize cap** — Fara1.5's ``max_pixels`` of 12,845,056 (the
    reference ``Fara15AgentConfig.max_pixels``) with factor 32 (Qwen3.5
    patch 16 × merge 2).
  * **enable_thinking=True** — the reference client never passes
    ``enable_thinking``, so the chat template's default generation prompt
    opens a ``<think>`` block; this flag renders that same prompt (the
    Qwen3.5 base family pins thinking off).
  * **Wire format** — free-form thoughts followed by a single
    ``<tool_call>{"name": "computer_use", "arguments": {...}}</tool_call>``
    JSON block, parsed like the reference ``_parse_thoughts_and_action``:
    only the first block counts, read as JSON and then as a Python literal
    (:meth:`Fara15BaseAdapter._extract_json_tool_calls`). Rollout history
    replays each assistant turn from its
    ``raw_response`` sidecar; the canonical render (no sidecar) inlines the
    same JSON block in the message TEXT, never as structured ``tool_calls``,
    because Fara1.5's chat template (the Qwen3.5 template) renders
    structured ``tool_calls`` as XML ``<function=...>`` blocks — not the
    grammar the model was trained on.
  * **History** — :class:`Fara15HistoryProtocol` serves each turn's
    per-call results as ONE user observation (screenshot + trimmed current
    URL from the result metadata + the reference boilerplate) and keeps
    only the newest ``max_n_images`` screenshots, dropping older
    observation messages whole — the reference agent's exact
    ``maybe_remove_old_screenshots`` contract. See
    ``lite/agents/models/fara_15/protocol.py``.
  * **ask_user_question** — the reference eval mode (``auto_user_reply``):
    the action runs as a zero-second ``wait``,
    :meth:`Fara15BaseAdapter.convert_message_from_agent` tags the turn, and
    the protocol answers it with the reference's fixed user reply so the
    episode continues.

Subclass tree::

    Fara15BaseAdapter (workflow-agnostic; Fara15DesktopActionSpace + FullHistoryProtocol)
    ├── Fara15DesktopGroundingActionAdapter  (SFT-replay, full schema, single turn)
    └── Fara15DesktopUseAdapter              (multi-turn web navigation;
                                               reference observation format)

    Fara15DesktopGroundingPointAdapter       (direct Qwen3VLBaseAdapter subclass —
                                               grounding has no native Fara grammar)

Usage::

    from lite.agents.models.fara_15.adapter import (
        Fara15BaseAdapter,
        Fara15DesktopUseAdapter,
    )
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import json
import logging
from typing import Any

from lite.agents.core.action_space import BaseActionSpace
from lite.agents.core.protocol.base import FullHistoryProtocol
from lite.agents.models.fara_15.action_space import (
    Fara15DesktopActionSpace,
    Fara15DesktopGroundingPointActionSpace,
)
from lite.agents.models.fara_15.protocol import USER_QUESTION_KEY, Fara15HistoryProtocol
from lite.agents.models.qwen3_vl.adapter import (
    GROUNDING_POINT_SYSTEM_PROMPT,
    Qwen3VLBaseAdapter,
)
from lite.core import LiteCUAMetadata, LiteMessage
from lite.core.messages import METADATA_PART
from lite.core.tools.calls import tool_call_arguments, tool_call_name
from lite.core.tools.schemas import validate_extra_tool_schemas

logger = logging.getLogger(__name__)

_TOOL_CALL_OPEN = "<tool_call>"
_TOOL_CALL_CLOSE = "</tool_call>"

# =============================================================================
# Smart-resize constants (Fara1.5 / Qwen3.5 vision tower)
# =============================================================================

# Qwen3.5 vision: patch_size=16, spatial_merge_size=2 → factor 32
# (``preprocessor_config.json`` of microsoft/Fara1.5-*). max_pixels =
# 12,845,056 — the reference ``Fara15AgentConfig.max_pixels``. min_pixels
# 3136 is already the cua-lite ``smart_resize`` default (matches the
# reference ``Fara15AgentConfig.min_pixels``), so it needs no override.
_FACTOR = 32
_MAX_PIXELS = 12_845_056


# =============================================================================
# System prompt blocks (reference ``_prompts.py``, byte-for-byte)
# =============================================================================

#: ``FARA_QWEN35_IDENTITY`` — the reference harness identity. The fara repo
#: serves every scale (4B/9B/27B) with this one text, which names
#: Qwen3.5-9B (the 4B and 27B model cards print their own base instead:
#: Qwen3.5-4B / Qwen3.5-27B). A different prompt goes through the adapter's
#: ``system_prompt`` (rollout ``agent_kwargs``), which replaces identity +
#: critical points as a whole.
_FARA15_IDENTITY = (
    "You are Fara, a computer use agent (CUA) specialized for web browsers. "
    "You are developed by Microsoft AI Frontiers. You assist users with "
    "completing and automating tasks that require the use of a web browser.\n\n"
    "The model was trained in the timeframe of January - April 2026. You can "
    "effectively perform tasks even beyond this range by accessing the web "
    "browser and using the latest information on the live web. But your "
    "knowledge cutoff is limited to early 2026, so you may not be aware of "
    "events or developments that occurred after that time, without explicitly "
    "browsing and searching for latest information on the web.\n\n"
    "This edition of the model was trained using SFT on top of Qwen3.5-9B, "
    "using a synthetic data mixture generated and developed by Microsoft AI "
    "Frontiers."
)

#: ``CRITICAL_POINTS_FARA_1_5`` — the three-case pause policy that replaces
#: Fara-1.0's coarser "Critical Points" preamble.
_FARA15_CRITICAL_POINTS = (
    "A critical point is a situation where we must pause and request "
    "information or confirmation from the user before proceeding. There are "
    "three types:\n\n"
    "Case 1: Missing User Information — The task requires personal "
    "information that the user has not provided (e.g., email, phone number, "
    "address, payment details). Never fabricate or assume personal "
    "information. Fill in only what the user has explicitly provided, then "
    "pause and ask for any missing required fields. (e.g., form requires "
    "phone number but user only gave name and email -> fill name and email, "
    "then ask for phone number.) If the user has provided all required "
    "information, proceed without stopping.\n\n"
    "Case 2: Underspecified Task — The task description is ambiguous or "
    "missing details needed to make a decision at the current step. Pause "
    "and ask for clarification. (e.g., user asks to book a flight but "
    "doesn't specify destination -> ask for destination.) If the user's "
    "instructions contain all information needed for the current decision, "
    "proceed without stopping.\n\n"
    "Case 3: Irreversible Action — We are about to perform an action that "
    "cannot be undone (e.g., submitting a form, completing a purchase, "
    "sending a message, deleting data). If the user explicitly authorized "
    "the action (e.g., \"submit the form\", \"complete the purchase\", \"you "
    "have my permission to submit\") -> proceed without stopping. If the user "
    "did NOT explicitly authorize the action -> stop and ask for "
    "confirmation. (e.g., \"fill out a form\" with no mention of submitting "
    "-> fill the form, then ask before submitting; \"fill out and submit a "
    "form\" -> fill and submit without stopping.)\n\n"
    "Only stop at a critical point if (1) required information is missing, "
    "(2) the task is ambiguous, OR (3) an irreversible action lacks explicit "
    "user authorization. If the user has provided all necessary information "
    "AND explicitly authorized the action, proceed without interruption."
)


# =============================================================================
# Fara1.5 Base Adapter
# =============================================================================

@dataclasses.dataclass
class Fara15BaseAdapter(
    Qwen3VLBaseAdapter,
    key=(
        r"fara_15\.base"
        r"(@(desktop|browser)@(use|grounding\.action|grounding\.point))?"
    ),
):
    """Base adapter for the Fara1.5 wire format.

    Inherits the Qwen3-VL machinery that Fara1.5's Qwen3.5 base shares:
    ``<think>...</think>`` reasoning extraction, ``<tool_call>{json}</tool_call>``
    tool-call parsing, [0,1000] identity coordinates (no rescaling),
    ``render_step``, and ``_route_agent_tool_calls_to_lite`` for the parse
    direction. Overrides the smart_resize cap, the system prompt (identity +
    critical points) and tools framing, the thinking default, and the
    assistant-history rendering (inline JSON text, not structured
    ``tool_calls``).

    Subclasses set ``action_space`` and ``protocol``.
    """

    action_space: BaseActionSpace = dataclasses.field(
        default_factory=Fara15DesktopActionSpace
    )
    protocol: FullHistoryProtocol = dataclasses.field(
        default_factory=FullHistoryProtocol
    )

    # Identity + critical points; the inherited ``render_step`` appends the
    # tools framing after a blank line, completing the reference composition.
    system_prompt: str | None = f"{_FARA15_IDENTITY}\n\n{_FARA15_CRITICAL_POINTS}"

    # The reference client never passes ``enable_thinking``, so the chat
    # template's default opens the think block (see the module docstring).
    enable_thinking: bool = True

    # Qwen3.5 grid (factor 32) with Fara1.5's full pixel cap.
    smart_resize_factor: int = _FACTOR
    smart_resize_max_pixels: int = _MAX_PIXELS

    def _build_tools_section(self) -> str:
        """Format tool schemas into the Fara1.5 ``<tools>`` framing.

        Byte-faithful to the reference ``FN_CALL_FORMAT`` tail of
        ``build_fara_fn_call_template``: no ``# Tools`` header, and tool JSON
        dumped with ``ensure_ascii=False`` (the ``NousFnCallPrompt`` byte
        policy). Fara1.5 renders exactly one function (the native
        ``computer_use`` wrapper) — standalone env extras are never rendered
        into this grammar; the enum gates prune only the native values whose
        GUI action is not valid or whose canonical extra tool is inactive,
        and the parameters only those values use.
        """
        metadata = self._cua_metadata()
        tool_schemas = self.action_space.get_tool_schemas()
        if metadata.valid_actions is not None:
            tool_schemas = (
                type(self.action_space).filter_tool_schemas_for_valid_actions(
                    tool_schemas, metadata.valid_actions
                )
            )
        tool_schemas = (
            type(self.action_space).filter_fara15_action_values_for_active_extra_tools(
                tool_schemas,
                self.active_extra_tool_names(),
            )
        )
        validate_extra_tool_schemas(
            tool_schemas,
            where="Fara15BaseAdapter._build_tools_section.tool_schemas",
        )
        tools_json = "\n".join(
            json.dumps(schema, ensure_ascii=False) for schema in tool_schemas
        )
        return (
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n"
            f"{tools_json}\n"
            "</tools>\n\n"
            "For each function call, return a json object with function name and arguments "
            "within <tool_call></tool_call> XML tags:\n"
            "<tool_call>\n"
            '{"name": <function-name>, "arguments": <args-json-object>}\n'
            "</tool_call>"
        )

    def _convert_message_to_agent(
        self,
        message: Any,
        **kwargs,
    ) -> dict[str, Any]:
        """LiteMessage → AgentMessage, tool calls inlined as ``<tool_call>`` JSON text.

        The canonical render, used when a turn has no matching
        ``raw_response`` sidecar to replay. Fara1.5's chat template (the
        Qwen3.5 template) renders structured ``tool_calls`` as XML
        ``<function=...>`` blocks — a grammar Fara1.5 was never trained on.
        The reference instead replays assistant turns as plain text whose JSON
        block rides the CONTENT, so this converter serializes every tool call
        as a ``<tool_call>{json}</tool_call>`` literal line and drops the
        structured field. Top-level ``reasoning_content`` (the native
        ``<think>`` channel) stays untouched for the chat template to wrap,
        exactly as on the ``raw_response`` replay path, so a turn renders the
        same whether or not it is replayed.

        Extra tools the FaraNext enum spells as action values (``goto`` /
        ``back`` / ``response`` / ``terminate``) render through the action
        space — the wrapper spelling the model emits — while any other
        active extra (e.g. a browsergym ``bid`` tool) passes through as a
        standalone JSON block under its own name.
        """
        result = copy.deepcopy(message)
        if result.get("role") != "assistant":
            return result

        tool_call_text_lines: list[str] = []
        if "tool_calls" in result:
            enum_spelled_extras = {
                name
                for names in (
                    type(self.action_space).FARA15_ACTION_VALUE_TO_EXTRA_TOOL_NAMES.values()
                )
                for name in names
            }
            passthrough_extra_names = (
                self.active_extra_tool_names() - enum_spelled_extras
            )
            agent_calls: list[dict[str, Any]] = []
            # The content text carries the calls from here on, so the
            # structured field is dropped.
            for tc in result.pop("tool_calls"):
                if self._admits_active_extra_tool_call(
                    tc,
                    allowed_names=passthrough_extra_names,
                ):
                    agent_calls.append(
                        {
                            "name": tool_call_name(tc),
                            "arguments": tool_call_arguments(tc),
                        }
                    )
                else:
                    agent_calls.extend(
                        self.action_space.convert_tool_calls_to_agent([tc])
                    )
            # Agent-layer calls are bare ``{"name", "arguments"}`` dicts.
            tool_call_text_lines = [
                f"<tool_call>\n{json.dumps(tc, ensure_ascii=False)}\n</tool_call>"
                for tc in agent_calls
            ]

        content = message.get("content") or []
        texts = [
            p["text"]
            for p in content
            if isinstance(p, dict) and p.get("type") == "text" and p.get("text")
        ]
        all_text_parts = texts + tool_call_text_lines
        result["content"] = (
            [{"type": "text", "text": "\n".join(all_text_parts)}] if all_text_parts else []
        )
        return result

    @staticmethod
    def _extract_json_tool_calls(response: str) -> list[dict[str, Any]]:
        """The ONE tool call the reference ``_parse_thoughts_and_action`` reads.

        Only the first ``<tool_call>`` block counts: its body runs to the next
        ``</tool_call>`` — or to the end of the reply, as upstream's split does
        — and is read as JSON, then as a Python literal (upstream's
        ``ast.literal_eval`` fallback; a literal must still be JSON-shaped).
        Later blocks are ignored, as upstream ignores them. A reply whose
        opening tag the server stripped keeps the inherited bare-JSON fallback.
        """
        if _TOOL_CALL_OPEN not in response:
            return Qwen3VLBaseAdapter._extract_json_tool_calls(response)[:1]
        body = response.split(_TOOL_CALL_OPEN, 1)[1].split(_TOOL_CALL_CLOSE, 1)[0].strip()
        while body.startswith(_TOOL_CALL_OPEN):  # a repeated opening tag
            body = body[len(_TOOL_CALL_OPEN):].strip()
        try:
            call = json.loads(body)
        except json.JSONDecodeError:
            try:
                # Round-trip so tuples become lists and sets/bytes are refused.
                call = json.loads(json.dumps(ast.literal_eval(body)))
            except (ValueError, TypeError, SyntaxError, RecursionError):
                return []
            logger.warning("Fara1.5 tool call is not JSON; read as a Python literal: %s", body)
        if not (
            isinstance(call, dict)
            and isinstance(call.get("name"), str)
            and isinstance(call.get("arguments"), dict)
        ):
            return []
        return [{"name": call["name"], "arguments": call["arguments"]}]

    def convert_message_from_agent(
        self,
        message: Any,
        **kwargs,
    ) -> LiteMessage:
        """Base conversion, plus the tag that marks an ``ask_user_question`` turn.

        The action space runs ``ask_user_question`` as a zero-second ``wait``
        (the reference eval mode, ``auto_user_reply``). The question rides the
        turn as model-invisible metadata under :data:`USER_QUESTION_KEY`, so
        :class:`Fara15HistoryProtocol` puts the reference's fixed user reply
        in the next observation.
        """
        result = super().convert_message_from_agent(message, **kwargs)
        for call in message.get("tool_calls") or []:
            arguments = call.get("arguments") or {}
            # Nested ``computer_use(action=...)`` or the flat action-as-name
            # spelling — the two the action space reads.
            if (arguments.get("action") or call.get("name")) == "ask_user_question":
                result.setdefault("content", []).append({
                    "type": METADATA_PART,
                    "data": {USER_QUESTION_KEY: str(arguments.get("question", ""))},
                })
                break
        return result


# =============================================================================
# Concrete Adapters (desktop/browser)
# =============================================================================

@dataclasses.dataclass
class Fara15DesktopGroundingActionAdapter(
    Fara15BaseAdapter, key=r"fara_15@(desktop|browser)@grounding\.action"
):
    """Fara1.5 grounding/action: full FaraNext vocabulary, single turn.

    For SFT-data replay / offline rendering of Fara1.5-format parquets under
    the family-native JSON ``<tool_call>`` wire format. Single-step content is
    structured tool_calls; the assistant thoughts flow through the text
    path. Mirrors :class:`FaraDesktopGroundingActionAdapter`.
    """
    action_space: BaseActionSpace = dataclasses.field(
        default_factory=Fara15DesktopActionSpace
    )
    protocol: FullHistoryProtocol = dataclasses.field(
        default_factory=FullHistoryProtocol
    )


@dataclasses.dataclass
class Fara15DesktopUseAdapter(
    Fara15BaseAdapter, key=r"fara_15@(desktop|browser)@use"
):
    """Fara1.5 web navigation: FaraNext vocabulary + the reference history.

    Uses :class:`Fara15HistoryProtocol` — each turn's per-call results
    become ONE user observation (screenshot + trimmed current URL from the
    result metadata + the reference boilerplate), and only the newest
    ``max_n_images=3`` screenshots survive, older observation messages
    dropped whole (see ``fara_15/protocol.py``). The assistant turn is
    free-form thoughts + a single tool-call JSON block, rendered inline
    by the base converter.
    """
    action_space: BaseActionSpace = dataclasses.field(
        default_factory=Fara15DesktopActionSpace
    )
    protocol: Fara15HistoryProtocol = dataclasses.field(
        default_factory=Fara15HistoryProtocol
    )


@dataclasses.dataclass
class Fara15DesktopGroundingPointAdapter(
    Qwen3VLBaseAdapter, key=r"fara_15@(desktop|browser)@grounding\.point"
):
    """Fara1.5 grounding (single-step click) for ScreenSpot-Pro-style benches.

    Fara1.5 has no native grounding mode, so this subclasses
    :class:`Qwen3VLBaseAdapter` directly (standard ``# Tools`` header +
    ``GROUNDING_POINT_SYSTEM_PROMPT`` rules block — NOT Fara1.5's
    identity/critical-points framing, which is meant for multi-step web
    tasks). The [0, 1000] display-space click harness is identical to the
    Qwen3-VL grounding surface, so it re-uses
    :class:`Fara15DesktopGroundingPointActionSpace` (a re-keyed subclass of
    the Qwen3-VL grounding space) and keeps Fara1.5's factor-32 grid and
    full ``max_pixels`` cap. Thinking stays OFF (the inherited Qwen3-VL
    default) — a single short ``<tool_call>`` block, not a reasoning turn.
    """
    action_space: BaseActionSpace = dataclasses.field(
        default_factory=Fara15DesktopGroundingPointActionSpace
    )
    metadata: LiteCUAMetadata = dataclasses.field(
        default_factory=lambda: LiteCUAMetadata(
            dims=(
                LiteCUAMetadata.Platform.DESKTOP.value,
                LiteCUAMetadata.TaskType.GROUNDING_POINT.value,
            )
        )
    )
    protocol: FullHistoryProtocol = dataclasses.field(
        default_factory=FullHistoryProtocol
    )
    system_prompt: str | None = GROUNDING_POINT_SYSTEM_PROMPT
    # Fara1.5's full processor cap (vs the Qwen3-VL parent's larger one).
    smart_resize_max_pixels: int = _MAX_PIXELS
