"""
Tests for the Fara1.5 action space (FaraNext browser toolset).

Covers:
  1. ``computer_use`` schema: single tool, 18-action enum, parameter set
  2. Enum gates: ``valid_actions`` (GUI-only) + active-extra-tools, and the
     parameters a pruned value leaves serving nothing
  3. to-agent conversion: click variants / drag / scroll / hscroll signs /
     web verbs / finish pair / unrenderable canonical actions and
     inexpressible combinations (both raise)
  4. from-agent conversion: every native action value → canonical call,
     flat action-as-name output, wire aliases and reference defaults
     (``text_value`` / ``duration`` / bare ``wait`` / ``visit_url`` URL
     completion), unknown-action policy

Run:
    uv run pytest tests/agents/models/fara_15/test_fara15_action_space.py -v
"""

from __future__ import annotations

from urllib.parse import quote_plus

import pytest

from lite.agents.core.action_space.errors import ModelToolCallParseError
from lite.agents.models.fara_15.action_space import Fara15DesktopActionSpace
from lite.core.tools import make_tool_call, make_tool_schema
from lite.core.tools.calls import tool_call_arguments, tool_call_name

_SPACE = Fara15DesktopActionSpace()

_WEB_EXTRAS = ["goto", "back", "response", "terminate"]


def _use(
    action: str,
    **kwargs,
) -> list[dict]:
    """Convert one native ``computer_use`` call to canonical Lite calls."""
    args = {"action": action, **kwargs}
    return _SPACE.convert_tool_calls_from_agent(
        [{"name": "computer_use", "arguments": args}],
        active_extra_tool_names=set(_WEB_EXTRAS),
        active_extra_tool_schemas=None,
    )


def _single(calls: list[dict]) -> dict:
    assert len(calls) == 1, calls
    return calls[0]


def _batch_actions(call: dict) -> list[dict]:
    assert tool_call_name(call) == "computer", call
    return tool_call_arguments(call)["actions"]


def _to_agent(call: dict) -> list[dict]:
    return _SPACE.convert_tool_calls_to_agent([call])


# =============================================================================
# 1. Schema
# =============================================================================


class TestSchema:
    def test_single_tool(self):
        schemas = Fara15DesktopActionSpace.get_tool_schemas()
        assert [s["function"]["name"] for s in schemas] == ["computer_use"]

    def test_enum_has_18_fara_next_values(self):
        schema = Fara15DesktopActionSpace.get_tool_schemas()[0]
        enum = schema["function"]["parameters"]["properties"]["action"]["enum"]
        assert enum == [
            "key", "type", "mouse_move", "left_click", "left_click_drag",
            "right_click", "double_click", "triple_click", "scroll", "hscroll",
            "visit_url", "history_back", "web_search",
            "read_page_answer_question", "pause_and_memorize_fact",
            "ask_user_question", "wait", "terminate",
        ]

    def test_parameter_set_matches_reference(self):
        schema = Fara15DesktopActionSpace.get_tool_schemas()[0]
        params = schema["function"]["parameters"]["properties"]
        assert set(params) == {
            "action", "keys", "text", "coordinate", "pixels", "url",
            "query", "fact", "question", "time", "answer",
        }
        assert schema["function"]["parameters"]["required"] == ["action"]
        # terminate carries the ANSWER, not Fara-1.0's status.
        assert "answer" in params and "status" not in params

    def test_resolution_line_is_fixed_display_space(self):
        schema = Fara15DesktopActionSpace.get_tool_schemas()[0]
        doc = schema["function"]["description"]
        assert "The screen's resolution is 1000x1000." in doc


# =============================================================================
# 2. Enum gates
# =============================================================================


class TestGates:
    def test_valid_actions_prunes_gui_values_only(self):
        schemas = Fara15DesktopActionSpace.get_tool_schemas()
        gated = Fara15DesktopActionSpace.filter_tool_schemas_for_valid_actions(
            schemas, ["click", "type"],
        )
        enum = gated[0]["function"]["parameters"]["properties"]["action"]["enum"]
        assert "left_click" in enum and "type" in enum
        assert "scroll" not in enum and "wait" not in enum
        # ask_user_question / pause_and_memorize_fact execute as a wait, so
        # they go with wait
        assert "ask_user_question" not in enum
        assert "pause_and_memorize_fact" not in enum
        # web/finish values are the active-extra gate's job, not this one's
        assert "visit_url" in enum and "terminate" in enum

    def test_active_extra_gate_prunes_web_values(self):
        schemas = Fara15DesktopActionSpace.get_tool_schemas()
        gated = Fara15DesktopActionSpace.filter_fara15_action_values_for_active_extra_tools(
            schemas, set(),
        )
        enum = gated[0]["function"]["parameters"]["properties"]["action"]["enum"]
        for value in ("visit_url", "web_search", "history_back", "terminate",
                      "read_page_answer_question"):
            assert value not in enum, value
        assert "left_click" in enum
        # GUI-gated values: no extra tool stands behind them
        assert "ask_user_question" in enum
        assert "pause_and_memorize_fact" in enum

    def test_web_values_survive_with_matching_extras(self):
        schemas = Fara15DesktopActionSpace.get_tool_schemas()
        gated = Fara15DesktopActionSpace.filter_fara15_action_values_for_active_extra_tools(
            schemas, {"goto", "back", "response", "terminate"},
        )
        enum = gated[0]["function"]["parameters"]["properties"]["action"]["enum"]
        assert "visit_url" in enum and "web_search" in enum
        assert "history_back" in enum and "terminate" in enum

    def test_terminate_survives_when_only_response_active(self):
        schemas = Fara15DesktopActionSpace.get_tool_schemas()
        gated = Fara15DesktopActionSpace.filter_fara15_action_values_for_active_extra_tools(
            schemas, {"response"},
        )
        enum = gated[0]["function"]["parameters"]["properties"]["action"]["enum"]
        assert "terminate" in enum
        assert "visit_url" not in enum

    @pytest.mark.parametrize("value", ["ask_user_question", "pause_and_memorize_fact"])
    def test_wait_backed_values_are_offered_exactly_while_wait_is_valid(self, value):
        schemas = Fara15DesktopActionSpace.get_tool_schemas()
        for valid_actions, offered in ((["click", "wait"], True), (["click"], False)):
            gated = Fara15DesktopActionSpace.filter_tool_schemas_for_valid_actions(
                schemas, valid_actions,
            )
            enum = gated[0]["function"]["parameters"]["properties"]["action"]["enum"]
            assert (value in enum) is offered, valid_actions

    def test_each_gate_names_the_tools_its_value_parses_to(self):
        # The gate must key on what the parse PRODUCES, or a value is offered
        # while its canonical call is unavailable (and vice versa).
        args_by_value = {
            "visit_url": {"url": "https://example.com"},
            "web_search": {"query": "q"},
            "history_back": {},
            "read_page_answer_question": {"question": "q"},
            "terminate": {"answer": "a"},
        }
        gates = Fara15DesktopActionSpace.FARA15_ACTION_VALUE_TO_EXTRA_TOOL_NAMES
        assert set(gates) == set(args_by_value)
        for value, gate in gates.items():
            produced = {tool_call_name(c) for c in _use(value, **args_by_value[value])}
            assert produced <= gate, (value, produced, gate)

    def test_read_page_answer_question_needs_its_own_env_tool(self):
        # The reference agent answers it itself (an LLM read of the page) and
        # no env ships a tool of that name, so the shipped surface prunes it.
        # A tool of that name opens it.
        schemas = Fara15DesktopActionSpace.get_tool_schemas()

        def enum(active: set[str]) -> set[str]:
            gated = Fara15DesktopActionSpace.filter_fara15_action_values_for_active_extra_tools(
                schemas, active,
            )
            return set(gated[0]["function"]["parameters"]["properties"]["action"]["enum"])

        assert "read_page_answer_question" not in enum(set(_WEB_EXTRAS))
        assert "read_page_answer_question" in enum({"read_page_answer_question"})

    def test_a_parameter_drops_with_the_last_value_it_serves(self):
        # Left without its action, a parameter's name gets taken for one
        # (``action: "fact"``), so it drops with the last value it serves.
        schemas = Fara15DesktopActionSpace.get_tool_schemas()
        reference = set(schemas[0]["function"]["parameters"]["properties"])

        def dropped(valid_actions: list[str], extras: set[str]) -> set[str]:
            # The adapter's gate order: valid_actions first, then extras.
            gated = Fara15DesktopActionSpace.filter_tool_schemas_for_valid_actions(
                schemas, valid_actions,
            )
            gated = Fara15DesktopActionSpace.filter_fara15_action_values_for_active_extra_tools(
                gated, extras,
            )
            return reference - set(gated[0]["function"]["parameters"]["properties"])

        gui = ["click", "drag", "type", "key", "mouse_move", "scroll", "wait"]
        web = set(_WEB_EXTRAS)
        # read_page_answer_question is always pruned, but ask_user_question
        # still serves ``question``: the full web surface drops nothing.
        assert dropped(gui, web) == set()
        assert dropped(gui, web - {"goto"}) == {"url", "query"}
        assert dropped([a for a in gui if a != "wait"], web) == {"time", "fact", "question"}
        # ``coordinate`` stays while any click / drag / move value is offered.
        assert dropped([a for a in gui if a != "drag"], web) == set()

    def test_required_by_clauses_name_only_offered_values(self):
        # The reference spells ``coordinate``'s clause "Required by", which the
        # shared filter leaves alone; pruned values must leave it too, or the
        # prompt keeps naming an action the enum no longer offers.
        schemas = Fara15DesktopActionSpace.get_tool_schemas()
        reference = schemas[0]["function"]["parameters"]["properties"]["coordinate"]["description"]
        gated = Fara15DesktopActionSpace.filter_tool_schemas_for_valid_actions(
            schemas, ["click", "type", "key", "mouse_move", "scroll", "wait"],
        )
        coordinate = gated[0]["function"]["parameters"]["properties"]["coordinate"]["description"]
        assert "`action=left_click_drag`" in reference
        assert coordinate == reference.replace(" `action=left_click_drag`,", "")
        # All values offered: reference bytes.
        full = Fara15DesktopActionSpace.filter_tool_schemas_for_valid_actions(
            schemas, ["click", "drag", "type", "key", "mouse_move", "scroll", "wait"],
        )
        assert full[0]["function"]["parameters"]["properties"]["coordinate"]["description"] == reference


# =============================================================================
# 3. to-agent conversion
# =============================================================================


class TestToAgent:
    def test_click_button_and_clicks(self):
        out = _to_agent(make_tool_call("click", {"coordinate": [100, 200]}))
        assert out[0]["arguments"]["action"] == "left_click"
        assert out[0]["arguments"]["coordinate"] == [100, 200]

        out = _to_agent(make_tool_call("click", {"coordinate": [1, 2], "button": "right"}))
        assert out[0]["arguments"]["action"] == "right_click"

        out = _to_agent(make_tool_call("click", {"coordinate": [1, 2], "clicks": 2}))
        assert out[0]["arguments"]["action"] == "double_click"

        out = _to_agent(make_tool_call("click", {"coordinate": [1, 2], "clicks": 3}))
        assert out[0]["arguments"]["action"] == "triple_click"

    def test_middle_click_raises(self):
        with pytest.raises(ValueError, match="middle"):
            _to_agent(make_tool_call("click", {"coordinate": [1, 2], "button": "middle"}))

    def test_inexpressible_click_combinations_raise(self):
        # No enum value carries these: silently rewriting them onto a
        # different variant loses the caller's button or repeat count.
        for args in (
            {"coordinate": [1, 2], "button": "right", "clicks": 2},
            {"coordinate": [1, 2], "clicks": 4},
            {"coordinate": [1, 2], "clicks": 0},
        ):
            with pytest.raises(ValueError, match="no counterpart"):
                _to_agent(make_tool_call("click", args))

    def test_drag_renders_move_then_click_drag(self):
        out = _to_agent(make_tool_call("drag", {
            "start_coordinate": [10, 10], "coordinate": [200, 300],
        }))
        assert [c["arguments"]["action"] for c in out] == ["mouse_move", "left_click_drag"]
        assert out[0]["arguments"]["coordinate"] == [10, 10]
        assert out[1]["arguments"]["coordinate"] == [200, 300]

    def test_drag_without_coordinate_raises(self):
        # A lone mouse_move is a hover, not the drag the caller asked for.
        with pytest.raises(ValueError, match="coordinate"):
            _to_agent(make_tool_call("drag", {"start_coordinate": [10, 10]}))

    def test_scroll_directions(self):
        out = _to_agent(make_tool_call("scroll", {"direction": "down", "amount": 3}))
        assert out[0]["arguments"]["action"] == "scroll"
        assert out[0]["arguments"]["pixels"] == -300

        out = _to_agent(make_tool_call("scroll", {"direction": "up", "amount": 2}))
        assert out[0]["arguments"]["pixels"] == 200

        out = _to_agent(make_tool_call("scroll", {"direction": "left", "amount": 1}))
        assert out[0]["arguments"]["action"] == "hscroll"
        assert out[0]["arguments"]["pixels"] == -100

        out = _to_agent(make_tool_call("scroll", {"direction": "right", "amount": 1}))
        assert out[0]["arguments"]["action"] == "hscroll"
        assert out[0]["arguments"]["pixels"] == 100

    def test_web_verbs(self):
        out = _to_agent(make_tool_call("goto", {"url": "https://example.com"}))
        assert out[0]["arguments"] == {
            "action": "visit_url", "url": "https://example.com",
        }
        out = _to_agent(make_tool_call("back"))
        assert out[0]["arguments"]["action"] == "history_back"

    def test_response_rides_terminate_answer(self):
        out = _to_agent(make_tool_call("response", {"text": "42 pages"}))
        assert out[0]["arguments"]["action"] == "terminate"
        assert out[0]["arguments"]["answer"] == "42 pages"

    def test_terminate_renders_bare(self):
        out = _to_agent(make_tool_call("terminate", {"status": "success"}))
        assert out[0]["arguments"]["action"] == "terminate"
        assert "answer" not in out[0]["arguments"]

    def test_terminate_failure_status_raises(self):
        # The wire carries an answer, not a status: a bare terminate
        # re-parses as success, which would silently flip the failure.
        with pytest.raises(ValueError, match="failure"):
            _to_agent(make_tool_call("terminate", {"status": "failure"}))

    def test_unrenderable_canonical_gui_action_raises(self):
        with pytest.raises(ValueError, match="key_down"):
            _to_agent(make_tool_call("key_down", {"keys": ["ctrl"]}))

    def test_unknown_standalone_tool_passes_through(self):
        out = _to_agent(make_tool_call("summarize", {"text": "hi"}))
        assert out == [{"name": "summarize", "arguments": {"text": "hi"}}]

    def test_agent_side_actions_render_through_the_wrapper(self):
        # A canonical by-name call of either reference-owned value (this
        # family's read_page parse; the Fara-1.0 pause_and_memorize_fact
        # parse) renders as a computer_use value — the spelling the model was
        # trained on — never a standalone JSON block.
        out = _to_agent(make_tool_call(
            "read_page_answer_question", {"question": "who wrote it?"}))
        assert out[0]["arguments"] == {
            "action": "read_page_answer_question", "question": "who wrote it?",
        }
        out = _to_agent(make_tool_call(
            "pause_and_memorize_fact", {"fact": "price is $5"}))
        assert out[0]["arguments"] == {
            "action": "pause_and_memorize_fact", "fact": "price is $5",
        }


# =============================================================================
# 4. from-agent conversion
# =============================================================================


class TestFromAgent:
    def test_click_variants(self):
        call = _single(_use("left_click", coordinate=[491, 91]))
        assert _batch_actions(call) == [{"action": "click", "coordinate": [491, 91]}]

        call = _single(_use("right_click", coordinate=[5, 6]))
        assert _batch_actions(call) == [{"action": "click", "coordinate": [5, 6], "button": "right"}]

        call = _single(_use("double_click", coordinate=[5, 6]))
        assert _batch_actions(call) == [{"action": "click", "coordinate": [5, 6], "clicks": 2}]

        call = _single(_use("triple_click", coordinate=[5, 6]))
        assert _batch_actions(call) == [{"action": "click", "coordinate": [5, 6], "clicks": 3}]

    def test_drag_and_mouse_move(self):
        call = _single(_use("left_click_drag", coordinate=[300, 400]))
        assert _batch_actions(call) == [{"action": "drag", "coordinate": [300, 400]}]

        call = _single(_use("mouse_move", coordinate=[1, 2]))
        assert _batch_actions(call) == [{"action": "mouse_move", "coordinate": [1, 2]}]

    def test_type_and_key(self):
        call = _single(_use("type", text="hello"))
        assert _batch_actions(call) == [{"action": "type", "text": "hello"}]

        # the reference parser accepts the Qwen-heritage ``text_value`` alias
        call = _single(_use("type", text_value="hello"))
        assert _batch_actions(call) == [{"action": "type", "text": "hello"}]

        with pytest.raises(ModelToolCallParseError):
            _use("type")

        call = _single(_use("key", keys=["ctrl", "a"]))
        assert _batch_actions(call) == [{"action": "key", "keys": ["ctrl", "a"]}]

    def test_type_missing_text_is_model_visible_error(self):
        with pytest.raises(ModelToolCallParseError, match="text"):
            _use("type", coordinate=[1, 2])

    def test_scroll_sign_conventions(self):
        call = _single(_use("scroll", pixels=-500))
        assert _batch_actions(call) == [{"action": "scroll", "direction": "down", "amount": 5}]

        call = _single(_use("scroll", pixels=200))
        assert _batch_actions(call) == [{"action": "scroll", "direction": "up", "amount": 2}]

        call = _single(_use("hscroll", pixels=-300))
        assert _batch_actions(call) == [{"action": "scroll", "direction": "left", "amount": 3}]

        call = _single(_use("hscroll", pixels=300))
        assert _batch_actions(call) == [{"action": "scroll", "direction": "right", "amount": 3}]

    @pytest.mark.parametrize(
        "pixels,amount",
        [(-3, 1), (-50, 1), (-99, 1), (-149, 1), (-150, 2), (-449, 4), (-1000, 10)],
    )
    def test_scroll_pixels_are_display_units_even_when_small(self, pixels, amount):
        # Upstream scales ``pixels`` by viewport/1000 — one unit only. A small
        # value is a short scroll (at least one click), never a notch count:
        # the shared Qwen reading would turn -50 into 50 clicks.
        for action, direction in (("scroll", "down"), ("hscroll", "left")):
            call = _single(_use(action, pixels=pixels))
            assert _batch_actions(call) == [
                {"action": "scroll", "direction": direction, "amount": amount},
            ]

    def test_scroll_pixels_required(self):
        with pytest.raises(ModelToolCallParseError, match="pixels"):
            _use("scroll")

    def test_wait_time_fallbacks(self):
        call = _single(_use("wait", time=5))
        assert _batch_actions(call) == [{"action": "wait", "duration": 5}]

        # the reference dispatcher falls back to ``duration`` ...
        call = _single(_use("wait", duration=7))
        assert _batch_actions(call) == [{"action": "wait", "duration": 7}]

        # ... and then to 3 seconds
        call = _single(_use("wait"))
        assert _batch_actions(call) == [{"action": "wait", "duration": 3}]

    def test_web_verbs_to_canonical_nav(self):
        calls = _use("visit_url", url="https://example.com")
        assert tool_call_name(calls[0]) == "goto"
        assert tool_call_arguments(calls[0]) == {"url": "https://example.com"}

        calls = _use("history_back")
        assert tool_call_name(calls[0]) == "back"

        calls = _use("web_search", query="best laptops")
        assert tool_call_name(calls[0]) == "goto"
        expected = f"https://www.bing.com/search?q={quote_plus('best laptops')}&FORM=QBLH"
        assert tool_call_arguments(calls[0]) == {"url": expected}

    def test_visit_url_completed_like_reference(self):
        def goto_url(url: str) -> str:
            return tool_call_arguments(_single(_use("visit_url", url=url)))["url"]

        # a URL with a scheme passes through untouched
        assert goto_url("http://localhost:7560/miniwob/") == "http://localhost:7560/miniwob/"
        assert goto_url("about:blank") == "about:blank"
        # a bare host gets https://, and a phrase becomes a Bing search
        assert goto_url("www.example.com") == "https://www.example.com"
        assert goto_url("cheap flights to tokyo") == (
            f"https://www.bing.com/search?q={quote_plus('cheap flights to tokyo')}&FORM=QBLH"
        )

    def test_terminate_with_answer_is_response(self):
        calls = _use("terminate", answer="42 pages")
        assert tool_call_name(calls[0]) == "response"
        assert tool_call_arguments(calls[0]) == {"text": "42 pages"}

    def test_bare_terminate_is_success_finish(self):
        calls = _use("terminate")
        assert tool_call_name(calls[0]) == "terminate"
        assert tool_call_arguments(calls[0])["status"] == "success"

    def test_ask_user_question_is_a_zero_second_wait(self):
        # Eval mode: nothing runs in the browser; the step only re-observes.
        call = _single(_use("ask_user_question", question="Which city?"))
        assert _batch_actions(call) == [{"action": "wait", "duration": 0}]

    def test_pause_and_memorize_fact_is_a_zero_second_wait(self):
        # The reference stores the fact and never reads it back: the browser
        # does nothing and the step only re-observes.
        call = _single(_use("pause_and_memorize_fact", fact="price is $5"))
        assert _batch_actions(call) == [{"action": "wait", "duration": 0}]

    def test_read_page_answer_question_passes_through_by_name(self):
        calls = _use("read_page_answer_question", question="who wrote it?")
        assert tool_call_name(calls[0]) == "read_page_answer_question"
        assert tool_call_arguments(calls[0]) == {"question": "who wrote it?"}

    def test_flat_action_as_tool_name(self):
        calls = _SPACE.convert_tool_calls_from_agent(
            [{"name": "left_click", "arguments": {"coordinate": [10, 20]}}],
            active_extra_tool_names=set(_WEB_EXTRAS),
        )
        assert _batch_actions(calls[0]) == [{"action": "click", "coordinate": [10, 20]}]

    def test_flat_visit_url_as_tool_name(self):
        calls = _SPACE.convert_tool_calls_from_agent(
            [{"name": "visit_url", "arguments": {"url": "https://example.com"}}],
            active_extra_tool_names=set(_WEB_EXTRAS),
        )
        assert tool_call_name(calls[0]) == "goto"

    def test_active_env_extra_outranks_colliding_native_name(self):
        # An ACTIVE env extra named like a native value is the env's tool.
        scroll_schema = make_tool_schema(
            "scroll",
            description="Env scroll.",
            parameters={"type": "object", "properties": {"delta_y": {"type": "number"}}, "required": ["delta_y"]},
        )
        calls = _SPACE.convert_tool_calls_from_agent(
            [{"name": "scroll", "arguments": {"delta_y": 120}}],
            active_extra_tool_names={"scroll"},
            active_extra_tool_schemas=[scroll_schema],
        )
        assert tool_call_name(calls[0]) == "scroll"
        assert tool_call_arguments(calls[0]) == {"delta_y": 120}

    def test_standalone_env_extra_passes_through(self):
        calls = _SPACE.convert_tool_calls_from_agent(
            [{"name": "summarize", "arguments": {"text": "hi"}}],
            active_extra_tool_names={"summarize"},
            active_extra_tool_schemas=None,
        )
        assert tool_call_name(calls[0]) == "summarize"

    def test_unknown_wrapper_action_is_invalid_batch(self):
        calls = _SPACE.convert_tool_calls_from_agent(
            [{"name": "computer_use", "arguments": {"action": "teleport", "x": 1}}],
            active_extra_tool_names=set(_WEB_EXTRAS),
        )
        call = calls[0]
        assert tool_call_name(call) == "computer"
        actions = tool_call_arguments(call)["actions"]
        assert actions[0]["action"] == "teleport"

    def test_round_trip_click(self):
        native = _to_agent(make_tool_call("click", {"coordinate": [700, 250]}))[0]
        calls = _SPACE.convert_tool_calls_from_agent(
            [native], active_extra_tool_names=set(_WEB_EXTRAS),
        )
        assert _batch_actions(calls[0]) == [{"action": "click", "coordinate": [700, 250]}]

    def test_round_trip_scroll(self):
        native = _to_agent(make_tool_call("scroll", {"direction": "down", "amount": 3}))[0]
        calls = _SPACE.convert_tool_calls_from_agent(
            [native], active_extra_tool_names=set(_WEB_EXTRAS),
        )
        assert _batch_actions(calls[0]) == [
            {"action": "scroll", "direction": "down", "amount": 3},
        ]

    def test_round_trip_response(self):
        native = _to_agent(make_tool_call("response", {"text": "9 results"}))[0]
        assert native["arguments"]["action"] == "terminate"
        calls = _SPACE.convert_tool_calls_from_agent(
            [native], active_extra_tool_names=set(_WEB_EXTRAS),
        )
        assert tool_call_name(calls[0]) == "response"
        assert tool_call_arguments(calls[0]) == {"text": "9 results"}
