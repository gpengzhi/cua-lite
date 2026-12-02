"""
Tests for the Fara1.5 adapter family.

Covers the Fara1.5-specific deltas over the inherited Qwen3-VL machinery:

  1. Registry resolution (``fara_15.base`` + ``fara_15@(desktop|browser)@...``)
  2. smart_resize factor=32 + Fara1.5's max_pixels cap (12,845,056)
  3. System message = identity + critical-points + fn-call framing
     (byte-exact vs the reference ``build_fara_fn_call_template`` with every
     enum gate open, pinned by ``_reference_goldens/system_prompt.txt``; the
     shipped surfaces prune ``read_page_answer_question``, plus ``visit_url`` /
     ``web_search`` where ``goto`` is off), with NO
     "You are a helpful assistant." prefix and NO Qwen "# Tools" header
  4. Tools JSON byte policy: ``ensure_ascii=False``
  5. Enum gating from ``valid_actions`` + active extra tools
  6. ``enable_thinking`` default True (the reference serves with the
     chat-template default)
  7. ``parse_raw_assistant_response`` (thoughts prose, think span, JSON
     tool-call blocks)
  8. to-agent rendering: tool calls inlined as JSON text (never structured
     ``tool_calls``), reasoning left on ``reasoning_content`` for the
     chat template
  9. from-agent: identity coordinates (no [0, 1000] rescaling)

Run:
    uv run pytest tests/agents/models/fara_15/test_fara15_adapter.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from lite.agents.core.adapter import AgentAdapterRegistry
from lite.agents.core.protocol.base import FullHistoryProtocol
from lite.agents.models.fara_15.adapter import (
    _FACTOR,
    _FARA15_CRITICAL_POINTS,
    _FARA15_IDENTITY,
    _MAX_PIXELS,
    Fara15BaseAdapter,
    Fara15DesktopGroundingActionAdapter,
    Fara15DesktopGroundingPointAdapter,
    Fara15DesktopUseAdapter,
)
from lite.agents.models.fara_15.protocol import USER_QUESTION_KEY, Fara15HistoryProtocol
from lite.core import LiteCUAMetadata, LiteSample
from lite.core.messages import message_metadata
from lite.core.messages.final import pop_model_output_error
from lite.core.tools import make_tool_call, make_tool_schema
from lite.core.tools.calls import tool_call_arguments, tool_call_name
from lite.core.tools.extra_tools import (
    LiteBrowserNavToolSet,
    LiteFinishToolSet,
)

# Chat-template angle-bracket tokens, as plain literals (same as every
# other family's tests).
_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def _use_sample(n_turns: int = 2, w: int = 1440, h: int = 900) -> LiteSample:
    """A web-navigation sample with real PIL screenshots (needed for resize)."""
    images = [Image.new("RGB", (w, h), "white") for _ in range(n_turns)]
    messages: list[dict] = []
    for i in range(n_turns):
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image", "index": i},
                    {"type": "text", "text": "Find the price." if i == 0 else "next screenshot"},
                ],
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": f"I will click item {i}."},
                ],
                "tool_calls": [
                    make_tool_call(
                        "computer",
                        {"actions": [{"action": "click", "coordinate": [500, 300]}]},
                        call_id=f"call_{i:04d}",
                    ),
                ],
            }
        )
    return LiteSample(
        metadata=LiteCUAMetadata(dims=("browser", "use")),
        messages=messages,
        images=images,
    )


# =============================================================================
# 1. Registry resolution
# =============================================================================


class TestRegistry:
    def test_base(self):
        assert isinstance(AgentAdapterRegistry.get("fara_15.base"), Fara15BaseAdapter)

    def test_use_desktop_and_browser(self):
        assert isinstance(AgentAdapterRegistry.get("fara_15@desktop@use"), Fara15DesktopUseAdapter)
        assert isinstance(AgentAdapterRegistry.get("fara_15@browser@use"), Fara15DesktopUseAdapter)

    def test_grounding_action(self):
        assert isinstance(
            AgentAdapterRegistry.get("fara_15@browser@grounding.action"),
            Fara15DesktopGroundingActionAdapter,
        )

    def test_grounding_point(self):
        a = AgentAdapterRegistry.get("fara_15@desktop@grounding.point")
        assert isinstance(a, Fara15DesktopGroundingPointAdapter)
        # Uses the Qwen grounding rules block, NOT Fara1.5's identity framing.
        assert a.system_prompt is not None and "grounding" in a.system_prompt.lower()
        assert a.smart_resize_max_pixels == _MAX_PIXELS
        assert a.enable_thinking is False


# =============================================================================
# 2. smart_resize constants
# =============================================================================


class TestResizeConstants:
    def test_factor_and_max_pixels(self):
        a = Fara15DesktopUseAdapter()
        assert a.smart_resize_factor == _FACTOR == 32
        assert a.smart_resize_max_pixels == _MAX_PIXELS == 12_845_056

    def test_image_snapped_to_32_grid(self):
        a = Fara15DesktopUseAdapter()
        out = a.process_image(Image.new("RGB", (1440, 900), "white"))
        w, h = out.size
        assert w % 32 == 0 and h % 32 == 0
        assert (w, h) == (1440, 896)


# =============================================================================
# 3. System message shape (reference byte fidelity)
# =============================================================================


def _framing_tail(system_text: str) -> str:
    """The tools-framing tail of a rendered system message."""
    start = system_text.index("You are provided with function signatures")
    return system_text[start:]


def _split_tools(system_text: str) -> tuple[str, dict, str]:
    """``(text before <tools>, the one tool schema, text after </tools>)``."""
    head, rest = system_text.split("<tools>\n", 1)
    tools_line, tail = rest.split("\n</tools>", 1)
    return head, json.loads(tools_line), tail


#: The reference harness's system prompt for the full 18-value action enum,
#: generated from upstream ``fara`` (a675d6d) ``get_computer_use_system_prompt``
#: at ``display_size=1000`` / ``identity="fara_qwen35"`` /
#: ``critical_points="fara-1.5"`` — the exact string the model was trained on.
_REFERENCE_PROMPT_GOLDEN = (
    Path(__file__).parent / "_reference_goldens" / "system_prompt.txt"
)

#: Every web/finish gate open: ``goto`` / ``back`` plus the finish pair (the
#: online_mind2web / webgym / browsergym rows).
_ALL_WEB_EXTRAS = [
    *LiteBrowserNavToolSet.get_tool_schemas(include=["goto", "back"]),
    *LiteFinishToolSet.get_tool_schemas(),
]
#: The WebVoyager row: ``goto`` stays off, since the WebHarbor mirrors are local.
_WEBVOYAGER_EXTRAS = [
    *LiteBrowserNavToolSet.get_tool_schemas(include=["back"]),
    *LiteFinishToolSet.get_tool_schemas(),
]
#: Native values only the reference agent serves; their gate needs an env
#: tool of the same name, which no env ships.
_AGENT_SERVED_VALUES = ("read_page_answer_question",)
#: ``question``'s reference clause names ``read_page_answer_question``, which
#: every shipped surface prunes, so the render drops that ref from it.
_REFERENCE_QUESTION = (
    "The question to ask. Required by `action=read_page_answer_question` "
    "and `action=ask_user_question`."
)
_EDITED_QUESTION = "The question to ask. Required by `action=ask_user_question`."


def _system_text_with_extras(extras: list[dict]) -> str:
    a = AgentAdapterRegistry.get(
        "fara_15@browser@use",
        metadata=LiteCUAMetadata(dims=("browser", "use"), extra_tool_schemas=extras),
    )
    return a.unroll(_use_sample()).steps[-1][0]["content"][0]["text"]


class TestSystemMessage:
    def _system_text(self, sample: LiteSample) -> str:
        a = AgentAdapterRegistry.get("fara_15@browser@use")
        agent_sample = a.unroll(sample)
        return agent_sample.steps[-1][0]["content"][0]["text"]

    def test_identity_head_no_prefix_no_tools_header(self):
        text = self._system_text(_use_sample())
        assert text.startswith(_FARA15_IDENTITY)
        assert "You are Fara, a computer use agent" in text
        # NO Fara-1.0 preface and NO Qwen "# Tools" header.
        assert not text.startswith("You are a helpful assistant.")
        assert "# Tools\n" not in text

    def test_reference_composition_order(self):
        # identity + blank line + critical-points + blank line + framing
        text = self._system_text(_use_sample())
        assert text == "\n\n".join([
            _FARA15_IDENTITY,
            _FARA15_CRITICAL_POINTS,
            _framing_tail(text),
        ])

    def test_all_gates_open_prompt_is_the_reference_golden(self):
        # Every enum gate open (goto / back / finish plus a tool for each
        # agent-served value) → the full 18-value enum → the trained
        # reference prompt, byte-for-byte.
        agent_served_extras = [
            make_tool_schema(name, description="placeholder") for name in _AGENT_SERVED_VALUES
        ]
        text = _system_text_with_extras([*_ALL_WEB_EXTRAS, *agent_served_extras])
        golden = _REFERENCE_PROMPT_GOLDEN.read_text(encoding="utf-8")
        assert _REFERENCE_QUESTION in golden
        assert text == golden

    def test_full_web_surface_prunes_only_the_agent_served_values(self):
        # goto/back/response/terminate: the reference prompt minus the
        # agent-served value. ``pause_and_memorize_fact`` stays, ``fact``
        # clause included, so the trained parameter keeps its action.
        # Everything else stays reference bytes.
        head, schema, tail = _split_tools(_system_text_with_extras(_ALL_WEB_EXTRAS))
        ref_head, ref_schema, ref_tail = _split_tools(
            _REFERENCE_PROMPT_GOLDEN.read_text(encoding="utf-8")
        )
        assert (head, tail) == (ref_head, ref_tail)
        assert schema["function"]["description"] == ref_schema["function"]["description"]

        props = schema["function"]["parameters"]["properties"]
        ref_props = ref_schema["function"]["parameters"]["properties"]
        assert props["action"]["enum"] == [
            value for value in ref_props["action"]["enum"] if value not in _AGENT_SERVED_VALUES
        ]
        assert props["action"]["description"] == "\n".join(
            line for line in ref_props["action"]["description"].split("\n")
            if not any(f"`{value}`" in line for value in _AGENT_SERVED_VALUES)
        )
        assert props["question"]["description"] == _EDITED_QUESTION
        for name in ref_props.keys() - {"action", "question"}:
            assert props[name] == ref_props[name], name

    def test_webvoyager_surface_also_prunes_the_goto_values(self):
        # back/response/terminate, goto off: visit_url / web_search drop with
        # the agent-served value, together with their bullet lines and the
        # url / query parameters only they use; the rest is reference bytes.
        head, schema, tail = _split_tools(_system_text_with_extras(_WEBVOYAGER_EXTRAS))
        ref_head, ref_schema, ref_tail = _split_tools(
            _REFERENCE_PROMPT_GOLDEN.read_text(encoding="utf-8")
        )
        assert (head, tail) == (ref_head, ref_tail)
        assert schema["function"]["description"] == ref_schema["function"]["description"]

        pruned = {*_AGENT_SERVED_VALUES, "visit_url", "web_search"}
        props = schema["function"]["parameters"]["properties"]
        ref_props = ref_schema["function"]["parameters"]["properties"]
        assert props["action"]["enum"] == [
            value for value in ref_props["action"]["enum"] if value not in pruned
        ]
        assert props["action"]["description"] == "\n".join(
            line for line in ref_props["action"]["description"].split("\n")
            if not any(f"`{value}`" in line for value in pruned)
        )
        assert props.keys() == ref_props.keys() - {"url", "query"}
        assert props["question"]["description"] == _EDITED_QUESTION
        for name in props.keys() - {"action", "question"}:
            assert props[name] == ref_props[name], name

    def test_critical_points_block(self):
        text = self._system_text(_use_sample())
        assert "Case 1: Missing User Information" in text
        assert "Case 3: Irreversible Action" in text
        assert "proceed without interruption." in text

    def test_system_prompt_override_replaces_identity_block(self):
        a = AgentAdapterRegistry.get("fara_15@browser@use", system_prompt="CUSTOM PROMPT")
        text = a.unroll(_use_sample()).steps[-1][0]["content"][0]["text"]
        assert text.startswith(
            "CUSTOM PROMPT\n\nYou are provided with function signatures within"
        )
        assert _FARA15_IDENTITY not in text

    def test_fn_call_framing_bytes(self):
        text = self._system_text(_use_sample())
        assert (
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n" in text
        )
        assert f"{_TOOL_OPEN}{_TOOL_CLOSE} XML tags:\n{_TOOL_OPEN}\n" in text
        assert text.rstrip().endswith(
            '{"name": <function-name>, "arguments": <args-json-object>}\n' + _TOOL_CLOSE
        )
        # the schema declares the fixed display space, not resized dims
        assert "The screen's resolution is 1000x1000." in text
        assert "{display_width_px}" not in text

    def test_tools_json_ensure_ascii_false(self):
        schema = make_tool_schema("unicode_tool", description="placeholder")
        schema["function"]["description"] = "Ré­sumé — ✓"
        adapter = Fara15DesktopUseAdapter(metadata=LiteCUAMetadata(dims=("browser", "use")))
        adapter.action_space.get_tool_schemas = lambda: [schema]  # type: ignore[method-assign]
        text = adapter._build_tools_section()
        assert "Ré­sumé — ✓" in text
        assert "\\u2713" not in text

    def test_enum_gated_by_active_extras(self):
        # No env extras offered: web/finish/agent-served values pruned.
        adapter = Fara15DesktopUseAdapter(metadata=LiteCUAMetadata(dims=("browser", "use")))
        text = adapter._build_tools_section()
        assert '"left_click"' in text
        for value in ("visit_url", "history_back", "web_search", "terminate",
                      *_AGENT_SERVED_VALUES):
            assert f'"{value}"' not in text, value
        # wait-backed values follow ``valid_actions``, not the extras
        assert '"ask_user_question"' in text
        assert '"pause_and_memorize_fact"' in text

    def test_web_values_return_with_matching_extras(self):
        adapter = Fara15DesktopUseAdapter(
            metadata=LiteCUAMetadata(
                dims=("browser", "use"),
                extra_tool_schemas=[
                    make_tool_schema(
                        "goto", description="Navigate.",
                        parameters={"type": "object", "properties": {"url": {"type": "string"}}},
                    ),
                ],
            )
        )
        text = adapter._build_tools_section()
        assert '"visit_url"' in text
        assert '"web_search"' in text
        # still no standalone env-extra schema rendered into the prompt
        assert '"name": "goto"' not in text

    def test_valid_actions_gate_prunes_gui_values(self):
        adapter = Fara15DesktopUseAdapter(
            metadata=LiteCUAMetadata(
                dims=("browser", "use"),
                valid_actions=["click", "type"],
            )
        )
        text = adapter._build_tools_section()
        assert '"left_click"' in text and '"type"' in text
        assert '"scroll"' not in text and '"wait"' not in text


# =============================================================================
# 4. enable_thinking + protocol
# =============================================================================


class TestThinkingAndProtocol:
    def test_enable_thinking_default_true(self):
        # The reference serves Fara1.5 through the chat template's default,
        # which leaves the native think channel open.
        assert Fara15DesktopUseAdapter().enable_thinking is True
        assert Fara15BaseAdapter().enable_thinking is True

    def test_use_adapter_uses_fara_history_protocol(self):
        a = Fara15DesktopUseAdapter()
        assert isinstance(a.protocol, Fara15HistoryProtocol)
        assert a.protocol.max_n_images == 3

    def test_grounding_adapters_use_full_history(self):
        assert isinstance(Fara15DesktopGroundingActionAdapter().protocol, FullHistoryProtocol)
        assert isinstance(Fara15DesktopGroundingPointAdapter().protocol, FullHistoryProtocol)


# =============================================================================
# 5. parse_raw_assistant_response
# =============================================================================


class TestParse:
    def _adapter(self) -> Fara15BaseAdapter:
        return Fara15BaseAdapter()

    def test_thoughts_prose_then_json_block(self):
        a = self._adapter()
        raw = (
            "I should click the search box.\n"
            + _TOOL_OPEN + "\n"
            + json.dumps({"name": "computer_use", "arguments": {
                "action": "left_click", "coordinate": [491, 91]}})
            + "\n" + _TOOL_CLOSE
        )
        msg = a.parse_raw_assistant_response(raw)
        assert msg["tool_calls"] == [{
            "name": "computer_use",
            "arguments": {"action": "left_click", "coordinate": [491, 91]},
        }]
        assert msg["content"] == [{"type": "text", "text": "I should click the search box."}]

    def test_think_span_then_json_block(self):
        a = self._adapter()
        raw = (
            "I need to plan." + _THINK_OPEN + "\nLet me look at the page first." + _THINK_CLOSE + "\n"
            + _TOOL_OPEN + "\n"
            + json.dumps({"name": "computer_use", "arguments": {"action": "scroll", "pixels": -300}})
            + "\n" + _TOOL_CLOSE
        )
        msg = a.parse_raw_assistant_response(raw)
        assert msg["tool_calls"][0]["arguments"] == {"action": "scroll", "pixels": -300}
        assert msg.get("reasoning_content")

    def test_malformed_tool_call_is_flagged(self):
        a = self._adapter()
        msg = a.parse_raw_assistant_response("I tried. " + _TOOL_OPEN + "\n" + '{"name": ')
        assert not msg.get("tool_calls")
        # The shared parser marker, read through its public accessor.
        assert pop_model_output_error(msg) is not None

    # Upstream ``_parse_thoughts_and_action``: ONE call, from the first block.

    def test_only_the_first_tool_call_block_counts(self):
        a = self._adapter()
        first = {"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [1, 2]}}
        second = {"name": "computer_use", "arguments": {"action": "key", "keys": ["Enter"]}}
        raw = "".join(
            f"{_TOOL_OPEN}\n{json.dumps(call)}\n{_TOOL_CLOSE}\n" for call in (first, second)
        )
        assert a.parse_raw_assistant_response(raw)["tool_calls"] == [first]

    def test_python_literal_body_is_read_like_upstream(self):
        # Upstream falls back to ``ast.literal_eval`` when the body is not JSON;
        # the tuple comes back as a JSON list.
        a = self._adapter()
        raw = (
            "Clicking.\n" + _TOOL_OPEN + "\n"
            "{'name': 'computer_use', 'arguments': {'action': 'left_click', 'coordinate': (5, 6)}}"
            "\n" + _TOOL_CLOSE
        )
        assert a.parse_raw_assistant_response(raw)["tool_calls"] == [{
            "name": "computer_use",
            "arguments": {"action": "left_click", "coordinate": [5, 6]},
        }]

    def test_unclosed_final_block_is_read_like_upstream(self):
        # Upstream's split reads to the end of the reply when no closing tag
        # follows; a complete JSON body still parses.
        a = self._adapter()
        call = {"name": "computer_use", "arguments": {"action": "scroll", "pixels": -500}}
        raw = "Scrolling.\n" + _TOOL_OPEN + "\n" + json.dumps(call)
        assert a.parse_raw_assistant_response(raw)["tool_calls"] == [call]

    def test_a_literal_that_is_not_json_shaped_is_malformed(self):
        a = self._adapter()
        raw = (
            _TOOL_OPEN + "\n"
            "{'name': 'computer_use', 'arguments': {'action': 'key', 'keys': {'Enter'}}}"
            "\n" + _TOOL_CLOSE
        )
        msg = a.parse_raw_assistant_response(raw)
        assert not msg.get("tool_calls")
        assert pop_model_output_error(msg) is not None


# =============================================================================
# 6. to-agent rendering (inline JSON text)
# =============================================================================


class TestToAgentRendering:
    def _adapter(self) -> Fara15BaseAdapter:
        return Fara15BaseAdapter()

    def test_tool_calls_inlined_as_text(self):
        a = self._adapter()
        conv = a._convert_message_to_agent({
            "role": "assistant",
            "content": [{"type": "text", "text": "I will click."}],
            "tool_calls": [
                make_tool_call(
                    "computer",
                    {"actions": [{"action": "click", "coordinate": [500, 300]}]},
                    call_id="c1",
                ),
            ],
        })
        # Structured tool_calls are dropped: the content text carries them
        # (Fara1.5's chat template would render structured tool_calls as XML).
        assert "tool_calls" not in conv
        text = conv["content"][0]["text"]
        assert text.startswith("I will click.\n" + _TOOL_OPEN)
        body = text.split(_TOOL_OPEN, 1)[1].split(_TOOL_CLOSE, 1)[0]
        assert json.loads(body) == {
            "name": "computer_use",
            "arguments": {"action": "left_click", "coordinate": [500, 300]},
        }
        assert text.endswith(_TOOL_CLOSE)

    def test_reasoning_content_left_for_chat_template(self):
        # Same shape as the raw_response replay path: the chat template wraps
        # reasoning_content in <think>, so it must not also ride the text.
        a = self._adapter()
        conv = a._convert_message_to_agent({
            "role": "assistant",
            "content": [{"type": "text", "text": "Clicking now."}],
            "reasoning_content": "Let me look at the page.",
            "tool_calls": [
                make_tool_call(
                    "computer",
                    {"actions": [{"action": "click", "coordinate": [9, 9]}]},
                    call_id="c1",
                ),
            ],
        })
        assert conv["reasoning_content"] == "Let me look at the page."
        text = conv["content"][0]["text"]
        assert text.startswith("Clicking now.\n" + _TOOL_OPEN)
        assert "Let me look at the page." not in text

    def test_non_assistant_message_untouched(self):
        a = self._adapter()
        msg = {"role": "user", "content": [{"type": "text", "text": "hi"}]}
        assert a._convert_message_to_agent(msg) == msg

    def test_enum_spelled_extra_renders_through_action_space(self):
        # Canonical goto (an enum-spelled extra) becomes computer_use(visit_url),
        # not a standalone JSON block.
        a = self._adapter()
        conv = a._convert_message_to_agent({
            "role": "assistant",
            "content": [],
            "tool_calls": [make_tool_call("goto", {"url": "https://example.com"}, call_id="c1")],
        })
        text = conv["content"][0]["text"]
        body = text.split(_TOOL_OPEN, 1)[1].split(_TOOL_CLOSE, 1)[0]
        assert json.loads(body) == {
            "name": "computer_use",
            "arguments": {"action": "visit_url", "url": "https://example.com"},
        }

    def test_non_enum_extra_passes_through_by_name(self):
        a = self._adapter()
        schema = make_tool_schema(
            "summarize", description="Summarize.",
            parameters={"type": "object", "properties": {"text": {"type": "string"}}},
        )
        a.metadata = LiteCUAMetadata(
            dims=("browser", "use"), extra_tool_schemas=[schema],
        )
        conv = a._convert_message_to_agent({
            "role": "assistant",
            "content": [],
            "tool_calls": [make_tool_call("summarize", {"text": "hi"}, call_id="c1")],
        })
        text = conv["content"][0]["text"]
        body = text.split(_TOOL_OPEN, 1)[1].split(_TOOL_CLOSE, 1)[0]
        assert json.loads(body) == {"name": "summarize", "arguments": {"text": "hi"}}


# =============================================================================
# 7. from-agent conversion (identity coordinates)
# =============================================================================


class TestFromAgent:
    def _adapter(self) -> Fara15BaseAdapter:
        return Fara15BaseAdapter()

    def test_coordinates_pass_through_unchanged(self):
        a = self._adapter()
        msg = a.convert_message_from_agent({
            "role": "assistant",
            "content": [{"type": "text", "text": "I will click."}],
            "tool_calls": [{
                "name": "computer_use",
                "arguments": {"action": "left_click", "coordinate": [491, 91]},
            }],
        })
        call = msg["tool_calls"][0]
        assert tool_call_name(call) == "computer"
        child = tool_call_arguments(call)["actions"][0]
        # [0, 1000] display space == cua-lite normalized: NO rescaling.
        assert child == {"action": "click", "coordinate": [491, 91]}

    def test_terminate_answer_becomes_response(self):
        a = self._adapter()
        msg = a.convert_message_from_agent({
            "role": "assistant",
            "content": [],
            "tool_calls": [{
                "name": "computer_use",
                "arguments": {"action": "terminate", "answer": "42 pages"},
            }],
        })
        assert tool_call_name(msg["tool_calls"][0]) == "response"
        assert tool_call_arguments(msg["tool_calls"][0]) == {"text": "42 pages"}

    def test_content_text_round_trips_verbatim(self):
        a = self._adapter()
        msg = a.convert_message_from_agent({
            "role": "assistant",
            "content": [{"type": "text", "text": "searching now"}],
            "tool_calls": [{
                "name": "computer_use",
                "arguments": {"action": "web_search", "query": "weather"},
            }],
        })
        assert msg["content"] == [{"type": "text", "text": "searching now"}]
        assert tool_call_name(msg["tool_calls"][0]) == "goto"

    def test_ask_user_question_turn_is_tagged_for_the_protocol(self):
        # Eval mode: the ask runs as a zero-second wait, and the question
        # rides the turn as metadata so the protocol renders the user reply.
        a = self._adapter()
        msg = a.convert_message_from_agent({
            "role": "assistant",
            "content": [],
            "tool_calls": [{
                "name": "computer_use",
                "arguments": {"action": "ask_user_question", "question": "Which date?"},
            }],
        })
        assert tool_call_arguments(msg["tool_calls"][0])["actions"] == [
            {"action": "wait", "duration": 0},
        ]
        assert message_metadata(msg) == {USER_QUESTION_KEY: "Which date?"}

    def test_a_native_zero_second_wait_is_not_tagged(self):
        # The tag comes from the native action, never from the wait it runs as.
        a = self._adapter()
        msg = a.convert_message_from_agent({
            "role": "assistant",
            "content": [],
            "tool_calls": [{
                "name": "computer_use",
                "arguments": {"action": "wait", "time": 0},
            }],
        })
        assert tool_call_arguments(msg["tool_calls"][0])["actions"] == [
            {"action": "wait", "duration": 0},
        ]
        assert message_metadata(msg) == {}


# =============================================================================
# 8. Round-trip: model emission -> canonical -> wire render
# =============================================================================


class TestRoundTrip:
    def test_click_turn_round_trip(self):
        a = Fara15BaseAdapter()
        raw = (
            "Clicking the first result.\n"
            + _TOOL_OPEN + "\n"
            + json.dumps({"name": "computer_use", "arguments": {
                "action": "left_click", "coordinate": [700, 250]}})
            + "\n" + _TOOL_CLOSE
        )
        agent_msg = a.parse_raw_assistant_response(raw)
        lite_msg = a.convert_message_from_agent(agent_msg)
        conv = a._convert_message_to_agent(lite_msg)
        text = conv["content"][0]["text"]
        body = text.split(_TOOL_OPEN, 1)[1].split(_TOOL_CLOSE, 1)[0]
        assert json.loads(body) == {
            "name": "computer_use",
            "arguments": {"action": "left_click", "coordinate": [700, 250]},
        }
        assert text.startswith("Clicking the first result.\n" + _TOOL_OPEN)
