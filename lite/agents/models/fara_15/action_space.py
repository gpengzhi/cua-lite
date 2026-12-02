"""
Fara1.5 Action Space (FaraNext browser toolset).

Wire format: a single ``computer_use`` tool with an ``action`` parameter —
the reference ``FaraBrowserComputerUse``
(``fara/src/fara/agents/fara/_prompts.py``) schema, carried verbatim as
``_FARA15_COMPUTER_USE_SCHEMA``. Fara1.5
(``microsoft/Fara1.5-{4B,9B,27B}``) is a Qwen3.5 fine-tune, so it shares
Qwen3-VL/Qwen3.5's coordinate convention — the model emits coordinates in a
fixed **1000x1000 model-display space** (the reference
``FARA_DISPLAY_SIZE``), which is exactly cua-lite's normalized [0, 1000]
space: coordinates pass through with NO rescaling.

The 18-value FaraNext browser enum extends the desktop verbs with web-native
actions (``visit_url`` / ``web_search`` / ``history_back`` /
``read_page_answer_question`` / ``pause_and_memorize_fact`` /
``ask_user_question``) and replaces Fara-1.0's ``terminate(status=...)`` with
``terminate(answer=...)`` — the final answer rides the terminate action
itself.

Native → canonical mapping:

  * GUI verbs map onto :class:`LiteDesktopActionSpace` (click variants,
    ``left_click_drag`` → ``drag``, ``scroll``/``hscroll`` by pixel sign).
  * ``visit_url`` ↔ canonical ``goto`` and ``history_back`` ↔ ``back`` map
    onto the canonical browser-nav verbs. ``visit_url`` completes its URL the
    way the reference dispatcher does (scheme-less → ``https://``, a phrase
    with spaces → Bing search); ``web_search`` becomes a ``goto`` of the Bing
    results URL (matching the reference, which visits Bing).
  * ``terminate(answer=...)`` spells the canonical finish pair: with an
    answer it parses to ``response(text=...)`` (the episode's answer), bare it
    parses to ``terminate(status="success")`` — the same split
    :class:`UITars15V1ActionSpace` makes for ``finished(content=...)``.
  * ``ask_user_question`` follows the reference eval mode
    (``Fara15AgentConfig.auto_user_reply``): the browser does nothing and a
    fixed user reply lets the episode continue. It parses to a zero-second
    ``wait`` — the env's no-op that returns a fresh screenshot — and
    :class:`Fara15BaseAdapter` tags the turn so the history protocol renders
    the reference reply. The canonical record keeps that ``wait`` (the
    question rides the tag); same-family history replays the raw response.
  * ``pause_and_memorize_fact`` has no browser effect in the reference
    either: the agent appends the fact to a list it never reads back, and the
    next turn is the plain screenshot observation. It parses to the same
    zero-second ``wait`` as ``ask_user_question``, and the fact survives in
    the replayed assistant turn, so it stays in the prompt.
  * ``read_page_answer_question`` has no canonical counterpart: the reference
    agent answers it itself with an LLM read of the page markdown, and no
    cua-lite env offers a tool of that name. The gate below prunes it from the
    prompt; if the model emits it anyway it passes through by name and the env
    answers ``unknown tool: read_page_answer_question``.

``ask_user_question`` and ``pause_and_memorize_fact`` execute as ``wait``, so
the ``valid_actions`` gate offers them exactly while ``wait`` is valid. The
web/finish action values are gated by
:attr:`FARA15_ACTION_VALUE_TO_EXTRA_TOOL_NAMES` from
``metadata.extra_tool_schemas`` (never by ``valid_actions``), exactly as the
Fara-1.0 family gates its own enum: a value survives while a canonical tool
it parses to is active.
The self-mapped ``read_page_answer_question`` needs an env tool of its own
name, so it drops out. With ``goto`` / ``back`` / ``response`` /
``terminate`` active the rendered enum is 17 of the 18 trained values; a
config that leaves ``goto`` off also drops ``visit_url`` / ``web_search``.
A pruned value leaves the bullet list and the "Required (only) by" clauses, and
a parameter left serving no value (``url`` / ``query`` with ``goto`` off)
drops out with it — see :func:`_filter_computer_use_enum`.

Usage::

    from lite.agents.models.fara_15.action_space import (
        Fara15DesktopActionSpace,
    )
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import re
from collections.abc import Callable, Collection
from typing import Any, ClassVar
from urllib.parse import quote_plus

from lite.agents.core.action_space.base import (
    BaseActionSpace,
    LiteDesktopActionSpace,
)
from lite.agents.core.action_space.utils.geometry import (
    PIXELS_PER_CLICK,
    compact_number,
    model_duration,
    model_keys,
    required_coord,
    required_model_text,
    required_scroll_pixels,
    scroll_wire_magnitude,
)
from lite.agents.core.action_space.utils.unknown_wrapper_action import unknown_wrapper_action_batch
from lite.agents.core.action_space.utils.wrapper_enum import (
    filter_action_ref_clause,
    filter_wrapper_action_enum,
)
from lite.agents.models.qwen3_vl.action_space import (
    Qwen3VLDesktopGroundingPointActionSpace,
)
from lite.core.tools.action_space import (
    LITE_COMPUTER_ACTION_BATCH_TOOL_NAME,
    merge_adjacent_lite_action_batches,
)
from lite.core.tools.calls import (
    make_tool_call,
    tool_call_arguments,
    tool_call_name,
)
from lite.core.tools.extra_tools import (
    LiteFinishToolSet,
    extra_tool_name_and_arguments_are_admitted,
)
from lite.core.tools.schemas import make_tool_schema, tool_schema_name, tool_schema_parameters

logger = logging.getLogger(__name__)

# Fara1.5 emits scroll ``pixels`` in the 1000x1000 model-display space: the
# reference scales them by viewport/1000, so there is ONE unit. The parse reads
# every magnitude as screen units — 100 per wheel click, at least one click —
# without the shared notch reading for values under 100 (``scroll_clicks``),
# which exists for Qwen prompts that name no unit. The render side writes the
# same screen units through the shared ``scroll_wire_magnitude``.

#: Fara1.5's single provider-native wrapper tool. Its ``action`` enum carries
#: the whole FaraNext browser surface, so every schema gate below prunes that
#: one enum.
_FARA15_NATIVE_TOOL_NAME = "computer_use"

#: The Bing results page the reference dispatcher opens for ``web_search``
#: and for a ``visit_url`` argument that is a phrase rather than a URL.
_BING_SEARCH_URL = "https://www.bing.com/search?q={query}&FORM=QBLH"

#: The reference ``FaraBrowserComputerUse`` schema — text, key order and
#: parameter types are the bytes the model was trained on, pinned by
#: ``tests/agents/models/fara_15/_reference_goldens/system_prompt.txt``. Clauses
#: that name a value the gates prune are rewritten at render time by
#: :func:`_filter_computer_use_enum` (``question`` names
#: ``read_page_answer_question``, which every shipped surface prunes). It is a
#: literal because ``@tool`` generation cannot reproduce those bytes: it
#: reorders keys, adds array ``items``, types ``pixels`` as an integer and
#: appends the duration-cap clause to ``time``.
_FARA15_COMPUTER_USE_SCHEMA = make_tool_schema(
    _FARA15_NATIVE_TOOL_NAME,
    description=(
        "Use a mouse and keyboard to interact with a computer, and take screenshots.\n"
        "* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications.\n"
        "* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot.\n"
        "* The screen's resolution is 1000x1000.\n"
        "* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor.\n"
        "* If you tried clicking on a program or link but it failed to load, even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click.\n"
        "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges."
    ),
    parameters={
        "properties": {
            "action": {
                "description": (
                    "The action to perform. The available actions are:\n"
                    "* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order. Includes \"Enter\", \"Alt\", \"Shift\", \"Tab\", \"Control\", \"Backspace\", \"Delete\", \"Escape\", \"ArrowUp\", \"ArrowDown\", \"ArrowLeft\", \"ArrowRight\", \"PageDown\", \"PageUp\", \"Shift\", etc.\n"
                    "* `type`: Type a string of text on the keyboard.\n"
                    "* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.\n"
                    "* `left_click`: Click the left mouse button.\n"
                    "* `double_click`: Double-click the left mouse button.\n"
                    "* `right_click`: Click the right mouse button.\n"
                    "* `triple_click`: Triple-click the left mouse button (e.g. to select a line of text).\n"
                    "* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the screen.\n"
                    "* `scroll`: Performs a scroll of the mouse scroll wheel.\n"
                    "* `hscroll`: Performs a horizontal scroll (mapped to regular scroll).\n"
                    "* `visit_url`: Visit a specified URL.\n"
                    "* `history_back`: Go back to the previous page in the browser history.\n"
                    "* `web_search`: Perform a web search with a specified query.\n"
                    "* `read_page_answer_question`: Read the current page content and answer a question about it.\n"
                    "* `pause_and_memorize_fact`: Pause and memorize a fact for future reference.\n"
                    "* `ask_user_question`: Ask the user a clarifying question and wait for a response.\n"
                    "* `wait`: Wait specified seconds for the change to happen.\n"
                    "* `terminate`: Terminate the current task and provide the final answer."
                ),
                "enum": [
                    "key", "type", "mouse_move", "left_click", "left_click_drag",
                    "right_click", "double_click", "triple_click", "scroll", "hscroll",
                    "visit_url", "history_back", "web_search",
                    "read_page_answer_question", "pause_and_memorize_fact",
                    "ask_user_question", "wait", "terminate",
                ],
                "type": "string",
            },
            "keys": {
                "description": "Required only by `action=key`.",
                "type": "array",
            },
            "text": {
                "description": "Required only by `action=type`.",
                "type": "string",
            },
            "coordinate": {
                "description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required by `action=left_click`, `action=double_click`, `action=right_click`, `action=triple_click`, `action=left_click_drag`, and `action=mouse_move`.",
                "type": "array",
            },
            "pixels": {
                "description": "The amount of scrolling to perform. Positive values scroll up, negative values scroll down. Required only by `action=scroll` and `action=hscroll`.",
                "type": "number",
            },
            "url": {
                "description": "The URL to visit. Required only by `action=visit_url`.",
                "type": "string",
            },
            "query": {
                "description": "The query to search for. Required only by `action=web_search`.",
                "type": "string",
            },
            "fact": {
                "description": "The fact to remember for the future. Required only by `action=pause_and_memorize_fact`.",
                "type": "string",
            },
            "question": {
                "description": "The question to ask. Required by `action=read_page_answer_question` and `action=ask_user_question`.",
                "type": "string",
            },
            "time": {
                "description": "The seconds to wait. Required only by `action=wait`.",
                "type": "number",
            },
            "answer": {
                "description": "The final answer for the task. Required only by `action=terminate`.",
                "type": "string",
            },
        },
        "required": ["action"],
        "type": "object",
    },
)

#: An ``action=<value>`` reference in a "Required (only) by" clause.
_ACTION_REF_RE = re.compile(r"`action=([^`]+)`")

#: The action values each ``computer_use`` parameter serves, read off its
#: "Required (only) by" clause so the schema text stays the single source.
_FARA15_PARAMETER_ACTION_VALUES = {
    name: frozenset(_ACTION_REF_RE.findall(prop["description"]))
    for name, prop in tool_schema_parameters(_FARA15_COMPUTER_USE_SCHEMA)["properties"].items()
    if name != "action"
}


def _filter_computer_use_enum(
    schemas: list[dict[str, Any]],
    keep_action_value: Callable[[str], bool],
) -> list[dict[str, Any]]:
    """Prune ``computer_use`` action values, and the parameters only they use.

    The shared filter removes each pruned value from the enum, the bullet list
    and the other parameters' "Required only by" clauses. The reference text
    spells the ``coordinate`` / ``question`` clauses "Required by", so those are
    rewritten here to name only the offered values. A parameter left serving no
    value is dropped whole: the model would otherwise take its name for an
    action (``action: "fact"``).
    """
    schemas = filter_wrapper_action_enum(
        schemas,
        wrapper_tool_name=_FARA15_NATIVE_TOOL_NAME,
        keep_action_value=keep_action_value,
    )
    for schema in schemas:
        if tool_schema_name(schema) != _FARA15_NATIVE_TOOL_NAME:
            continue
        properties = tool_schema_parameters(schema)["properties"]
        offered = set(properties["action"]["enum"])
        for name, action_values in _FARA15_PARAMETER_ACTION_VALUES.items():
            if action_values and action_values.isdisjoint(offered):
                properties.pop(name, None)
            elif name in properties:
                properties[name]["description"] = filter_action_ref_clause(
                    properties[name]["description"], offered, marker="Required by ",
                )
    return schemas


def _fara15_action_values(cls) -> frozenset[str]:
    """Every Fara1.5 ``action`` value ``cls``'s from-agent dispatch understands.

    The wrapped GUI values plus the native web/finish values that spell
    standalone canonical tools — i.e. exactly the ``computer_use`` action enum
    the model was trained on. Read when provider output drops the wrapper and
    uses an action value as the tool name, so that flat output converts
    through the same branches as nested output.
    """
    return (
        frozenset(
            action_value
            for action_values in cls.LITE_ACTION_NAME_TO_FARA15_ACTION_VALUES.values()
            for action_value in action_values
        )
        | frozenset(cls.FARA15_ACTION_VALUE_TO_EXTRA_TOOL_NAMES)
    )


# =============================================================================
# Fara1.5 Desktop / Browser Action Space
# =============================================================================

@dataclasses.dataclass
class Fara15DesktopActionSpace(BaseActionSpace, key=r"fara_15@(desktop|browser)"):
    """Fara1.5 FaraNext browser action space — single ``computer_use`` tool.

    Matches the reference ``FaraBrowserComputerUse``: 18 actions with the
    ``terminate(answer=...)`` finish form, rendered from
    ``_FARA15_COMPUTER_USE_SCHEMA``. Coordinates are the fixed 1000x1000
    model-display space — cua-lite [0, 1000] normalized, passed through
    unchanged (no adapter rescaling, unlike the Fara-1.0 family whose wire is
    pixel-in-resized).
    """

    #: Fara1.5 writes scroll magnitudes in screen units (display-space
    #: pixels) — see the scroll comment at the top of this module.
    SCROLL_WIRE_UNIT: ClassVar[int] = PIXELS_PER_CLICK

    platform: str = "desktop"

    @classmethod
    def get_tool_schemas(cls, include: list[str] | None = None) -> list[dict[str, Any]]:
        """The reference ``computer_use`` schema (``include`` filters by tool name)."""
        if include is not None and _FARA15_NATIVE_TOOL_NAME not in include:
            return []
        return [copy.deepcopy(_FARA15_COMPUTER_USE_SCHEMA)]

    @staticmethod
    def computer_use(
        action: str,
        keys: list[str] | None = None,
        text: str | None = None,
        coordinate: list[int] | None = None,
        pixels: int | None = None,
        url: str | None = None,
        query: str | None = None,
        fact: str | None = None,
        question: str | None = None,
        time: float | None = None,
        answer: str | None = None,
    ) -> dict[str, Any]:
        """Build a native ``computer_use`` call; ``None`` arguments are dropped."""
        return make_tool_call(
            _FARA15_NATIVE_TOOL_NAME,
            {
                "action": action,
                "keys": keys,
                "text": text,
                "coordinate": coordinate,
                "pixels": pixels,
                "url": url,
                "query": query,
                "fact": fact,
                "question": question,
                "time": time,
                "answer": answer,
            },
        )

    # -------------------------------------------------------------------------
    # Action filtering
    # -------------------------------------------------------------------------

    # CUA-lite GUI action name → the Fara1.5 action values it maps to.
    LITE_ACTION_NAME_TO_FARA15_ACTION_VALUES = {
        "click": [
            "left_click", "right_click", "double_click", "triple_click",
        ],
        "drag": ["left_click_drag"],
        "type": ["type"],
        "key": ["key"],
        "mouse_move": ["mouse_move"],
        "scroll": ["scroll", "hscroll"],
        # ``ask_user_question`` (eval mode) and ``pause_and_memorize_fact``
        # (a fact the reference stores and never reads back) execute as a
        # zero-second wait.
        "wait": ["wait", "ask_user_question", "pause_and_memorize_fact"],
    }
    # Fara1.5's native web/finish action values are the wire spelling of
    # canonical STANDALONE extra tools; they are scoped by
    # ``filter_fara15_action_values_for_active_extra_tools`` from
    # ``metadata.extra_tool_schemas``, never by ``valid_actions``.
    #
    # The extra-tool names are the ones ``_convert_single_from_agent``
    # PRODUCES. Hence ``web_search -> goto``: the native action navigates to
    # a Bing results page, so it parses to ``goto(url=...)`` and is usable
    # exactly when ``goto`` is active. ``terminate`` spells BOTH finish
    # tools (``answer`` → ``response``, bare → ``terminate``) and survives
    # while either is active — the :class:`UITars15V1ActionSpace`
    # ``finished`` convention.
    #
    # The self-mapped ``read_page_answer_question`` is the reference agent's
    # own channel (an LLM read of the page markdown). It survives only while
    # an env tool of the same name is active, and none ships.
    FARA15_ACTION_VALUE_TO_EXTRA_TOOL_NAMES = {
        "visit_url": frozenset({"goto"}),
        "web_search": frozenset({"goto"}),
        "history_back": frozenset({"back"}),
        "read_page_answer_question": frozenset({"read_page_answer_question"}),
        "terminate": frozenset({"response", "terminate"}),
    }

    @classmethod
    def filter_tool_schemas_for_valid_actions(
        cls,
        schemas: list[dict[str, Any]],
        valid_actions: list[str],
    ) -> list[dict[str, Any]]:
        """Keep the Fara1.5 action values a ``valid_actions`` gate leaves reachable.

        GUI-only gate: every non-GUI native value stays — the active-extra gate
        below owns those.
        """
        allowed = {
            value
            for name in valid_actions
            for value in cls.LITE_ACTION_NAME_TO_FARA15_ACTION_VALUES.get(name) or ()
        }
        allowed.update(cls.FARA15_ACTION_VALUE_TO_EXTRA_TOOL_NAMES)
        return _filter_computer_use_enum(
            schemas,
            keep_action_value=lambda value: value in allowed,
        )

    @classmethod
    def filter_fara15_action_values_for_active_extra_tools(
        cls,
        schemas: list[dict[str, Any]],
        active_extra_tool_names: Collection[str],
    ) -> list[dict[str, Any]]:
        """Drop native action values whose canonical extra tool is not offered.

        Orthogonal to the ``valid_actions`` gate: this one is scoped by the
        env's active standalone extra tools, and prunes only the action values
        in :attr:`FARA15_ACTION_VALUE_TO_EXTRA_TOOL_NAMES` (with the parameters
        only they use).
        """
        active = set(active_extra_tool_names)
        inactive = {
            value
            for value, extra_tool_names in cls.FARA15_ACTION_VALUE_TO_EXTRA_TOOL_NAMES.items()
            if extra_tool_names.isdisjoint(active)
        }
        if not inactive:
            return list(schemas)
        return _filter_computer_use_enum(
            schemas,
            keep_action_value=lambda value: value not in inactive,
        )

    # -------------------------------------------------------------------------
    # Tool Call Conversion (cua-lite ↔ agent format; coordinates are the
    # 1000x1000 display space == cua-lite [0, 1000] — pass through unchanged).
    # -------------------------------------------------------------------------

    def _convert_single_to_agent(self, tool_call: dict[str, Any]) -> list[dict[str, Any]]:
        name = tool_call_name(tool_call)
        args = tool_call_arguments(tool_call)

        results = []

        if name == "computer":
            for child in args["actions"]:
                action = child["action"]
                action_args = {k: v for k, v in child.items() if k != "action"}
                results.extend(self._convert_single_to_agent(make_tool_call(action, action_args)))

        elif name == "click":
            # The FaraNext enum spells each click variant as its own action
            # value, so only these exact combinations are expressible. A
            # combination the enum has no value for (middle button, a repeat
            # count over 3, right plus a count) re-parses as a DIFFERENT
            # action than the caller asked for. Raise rather than silently
            # substitute.
            button = args.get("button", "left")
            clicks = args.get("clicks", 1)
            variants = {
                ("left", 1): "left_click",
                ("left", 2): "double_click",
                ("left", 3): "triple_click",
                ("right", 1): "right_click",
            }
            action = variants.get((button, clicks))
            if action is None:
                raise ValueError(
                    f"Fara1.5 cannot render click(button={button!r}, "
                    f"clicks={clicks}): its action enum has no counterpart "
                    "for that combination"
                )
            results.append(Fara15DesktopActionSpace.computer_use(
                action=action,
                coordinate=args.get("coordinate"),
            )["function"])

        elif name == "type":
            results.append(Fara15DesktopActionSpace.computer_use(
                action="type",
                text=args.get("text", ""),
            )["function"])

        elif name == "key":
            results.append(Fara15DesktopActionSpace.computer_use(
                action="key",
                keys=args.get("keys", []),
            )["function"])

        elif name == "mouse_move":
            results.append(Fara15DesktopActionSpace.computer_use(
                action="mouse_move",
                coordinate=args.get("coordinate"),
            )["function"])

        elif name == "scroll":
            direction = args.get("direction", "down")
            amount = args.get("amount", 3)
            if direction not in ("up", "down", "left", "right"):
                raise ValueError(
                    f"Fara1.5 cannot render scroll(direction={direction!r}): "
                    "its action enum has no counterpart for that direction"
                )
            # ``int(round(...))`` keeps the wire magnitude integral, as the
            # model writes it, even for a float ``amount`` from source data.
            scroll_pixels = scroll_wire_magnitude(int(round(amount)),
                                                  wire_unit=type(self).SCROLL_WIRE_UNIT)
            # Native signs mirror the from-agent parse: scroll → neg=down/
            # pos=up; hscroll → neg=left/pos=right.
            results.append(Fara15DesktopActionSpace.computer_use(
                action="hscroll" if direction in ("left", "right") else "scroll",
                pixels=scroll_pixels if direction in ("up", "right") else -scroll_pixels,
            )["function"])

        elif name == "drag":
            # The native drag is from the CURRENT cursor position: a
            # start_coordinate renders as a mouse_move to it first. Without a
            # drop target there is no drag to render — raising keeps the
            # loss loud instead of shipping a lone hover.
            coord = args.get("coordinate")
            if not coord:
                raise ValueError(
                    "Fara1.5 cannot render drag without 'coordinate': its "
                    "'left_click_drag' needs the drop target"
                )
            if args.get("start_coordinate"):
                results.append(Fara15DesktopActionSpace.computer_use(
                    action="mouse_move",
                    coordinate=args["start_coordinate"],
                )["function"])
            results.append(Fara15DesktopActionSpace.computer_use(
                action="left_click_drag",
                coordinate=coord,
            )["function"])

        elif name == "goto":
            results.append(Fara15DesktopActionSpace.computer_use(
                action="visit_url",
                url=args.get("url", ""),
            )["function"])

        elif name == "back":
            results.append(Fara15DesktopActionSpace.computer_use(
                action="history_back",
            )["function"])

        elif name == "web_search":
            results.append(Fara15DesktopActionSpace.computer_use(
                action="web_search",
                query=args.get("query", ""),
            )["function"])

        elif name == "pause_and_memorize_fact":
            # A canonical by-name call (the Fara-1.0 parse emits one) renders
            # as the trained wrapper value. This family's own parse records
            # the action as a zero-second ``wait``.
            results.append(Fara15DesktopActionSpace.computer_use(
                action="pause_and_memorize_fact",
                fact=args.get("fact", ""),
            )["function"])

        elif name == "read_page_answer_question":
            # A by-name call from the parse side round-trips through the
            # wrapper spelling the model was trained on — never a standalone
            # JSON block.
            results.append(Fara15DesktopActionSpace.computer_use(
                action="read_page_answer_question",
                question=args.get("question", ""),
            )["function"])

        elif name == "wait":
            results.append(Fara15DesktopActionSpace.computer_use(
                action="wait",
                time=compact_number(args.get("duration", 3)),
            )["function"])

        elif name == "response":
            # The native answer channel: canonical ``response`` rides the
            # terminate action's ``answer`` argument.
            results.append(Fara15DesktopActionSpace.computer_use(
                action="terminate",
                answer=args.get("text", ""),
            )["function"])

        elif name == "terminate":
            # The native enum replaced Fara-1.0's ``status`` with ``answer``:
            # a success terminate renders bare (and re-parses as
            # ``terminate(status="success")``); ``reason`` has no carrier and
            # is dropped (annotation, not status). A FAILURE rendered bare
            # would re-parse as success — raise rather than flip it.
            if args.get("status", "success") != "success":
                raise ValueError(
                    f"Fara1.5 cannot render terminate(status="
                    f"{args.get('status')!r}): its action enum carries the "
                    "answer, not a status"
                )
            results.append(Fara15DesktopActionSpace.computer_use(
                action="terminate",
            )["function"])

        elif name in LiteDesktopActionSpace.get_action_names():
            # A canonical GUI action with NO branch above has no FaraNext
            # enum entry (``key_down``/``key_up``/``hold_key``/
            # ``mouse_down``/``mouse_up``/``screenshot``/``cursor_position``).
            # Dropping it silently would delete the action from the wire;
            # raise instead, as the sibling grammars do.
            raise ValueError(
                f"Fara1.5 cannot render canonical tool {name!r}: its action enum "
                "has no counterpart, and dropping it silently loses the action"
            )

        else:
            # A STANDALONE function tool (env extra, custom tool): its
            # CUA-lite name IS its wire name.
            results.append({"name": name, "arguments": args})

        return results

    def convert_tool_calls_from_agent(
        self,
        agent_tool_calls: list[dict[str, Any]],
        *,
        active_extra_tool_names: set[str] | None = None,
        active_extra_tool_schemas: list[dict[str, Any]] | None = None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Parse ``computer_use`` calls back to canonical Lite calls.

        Unknown-action policy: a ``computer_use`` action this family cannot
        express becomes an INVALID ``computer`` action-batch naming the model's
        own action value, so env ingress rejects it and the model sees the
        rejection. Non-wrapper tool names stay by-name calls for env ingress to
        judge.
        """
        # GUI conversions already emit ``computer`` action-batch calls (the
        # LiteDesktopActionSpace constructors), so unlike the Fara-1.0 family
        # there is no re-wrap pass here: one would swallow an ACTIVE env
        # extra whose name collides with a canonical action (browsergym's
        # ``scroll(delta_y=...)``) into an action-batch child, which env
        # ingress rejects.
        result = []
        for tc in agent_tool_calls:
            result.extend(self._convert_single_from_agent(
                tc,
                active_extra_tool_names=active_extra_tool_names,
                active_extra_tool_schemas=active_extra_tool_schemas,
            ))
        return merge_adjacent_lite_action_batches(result)

    def _convert_single_from_agent(
        self,
        agent_tool_call: dict[str, Any],
        *,
        active_extra_tool_names: set[str] | None = None,
        active_extra_tool_schemas: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        name = agent_tool_call["name"]
        args = agent_tool_call["arguments"]
        action = args.get("action", "")

        if name != _FARA15_NATIVE_TOOL_NAME:
            admitted = extra_tool_name_and_arguments_are_admitted(
                name,
                args,
                active_extra_tool_names=active_extra_tool_names,
                active_extra_tool_schemas=active_extra_tool_schemas,
            )
            # The model dropped the ``computer_use`` wrapper and used the
            # native action value AS the tool name, e.g.
            # ``left_click(coordinate=...)``. Read it as that action so flat
            # output converts through the same branches as nested output —
            # ``visit_url``/``history_back``/``terminate`` included. An ACTIVE
            # env extra outranks a colliding native value.
            if not action and not admitted and name in _fara15_action_values(type(self)):
                action = name
            elif not action or admitted:
                # A standalone tool (env extra, custom tool): its Lite name IS
                # its wire name.
                return [make_tool_call(name, args)]
            # Otherwise ``action`` is set under a non-wrapper name: the model
            # kept the native nesting but got the tool name wrong; the
            # dispatch claims it, and the tail guard turns an unknown one into
            # an invalid action-batch call.

        if action == "left_click":
            return [LiteDesktopActionSpace.click(
                coordinate=required_coord(args.get("coordinate"), dimensions=2),
            )]
        if action == "right_click":
            return [LiteDesktopActionSpace.click(
                coordinate=required_coord(args.get("coordinate"), dimensions=2),
                button="right",
            )]
        if action == "double_click":
            return [LiteDesktopActionSpace.click(
                coordinate=required_coord(args.get("coordinate"), dimensions=2),
                clicks=2,
            )]
        if action == "triple_click":
            return [LiteDesktopActionSpace.click(
                coordinate=required_coord(args.get("coordinate"), dimensions=2),
                clicks=3,
            )]
        if action == "mouse_move":
            return [LiteDesktopActionSpace.mouse_move(
                coordinate=required_coord(args.get("coordinate"), dimensions=2),
            )]
        if action == "left_click_drag":
            return [LiteDesktopActionSpace.drag(
                coordinate=required_coord(args.get("coordinate"), dimensions=2),
            )]
        if action == "type":
            # The trained schema's key is ``text``; the reference dispatcher
            # also reads the Qwen-heritage ``text_value`` spelling.
            if "text" not in args and "text_value" in args:
                args = {**args, "text": args["text_value"]}
            return [LiteDesktopActionSpace.type(text=required_model_text(args, action=action))]
        if action == "key":
            return [LiteDesktopActionSpace.key(
                keys=model_keys(args.get("keys", []), action=action),
            )]
        if action in ("scroll", "hscroll"):
            # ``pixels`` is REQUIRED — its sign is the only carrier of the
            # direction (see ``required_scroll_pixels``). Its magnitude is
            # always display-space screen units (see the module comment), so
            # even a small value reads as at least one click, never as notches.
            scroll_pixels = required_scroll_pixels(args, action)
            negative, positive = ("down", "up") if action == "scroll" else ("left", "right")
            return [LiteDesktopActionSpace.scroll(
                direction=negative if scroll_pixels < 0 else positive,
                amount=max(1, round(abs(scroll_pixels) / PIXELS_PER_CLICK)),
            )]
        if action == "wait":
            # The trained schema's key is ``time``; like the reference
            # dispatcher, fall back to ``duration`` and then to 3 seconds.
            return [LiteDesktopActionSpace.wait(
                duration=model_duration(args, action=action, default=args.get("duration", 3)),
            )]
        # Web-native Fara1.5 actions → canonical browser-nav verbs / finish
        # pair / by-name passthrough.
        if action == "visit_url":
            # Canonical ``goto`` takes a full URL, while the model may write a
            # bare host or a search phrase; complete it the way the reference
            # ``_dispatch_action`` does before handing it to the env.
            url = str(args.get("url") or "")
            if url and not url.startswith(("https://", "http://", "file://", "about:")):
                if " " in url:
                    url = _BING_SEARCH_URL.format(query=quote_plus(url))
                else:
                    url = f"https://{url}"
            return [make_tool_call("goto", {"url": url})]
        if action == "history_back":
            return [make_tool_call("back")]
        if action == "web_search":
            # Fara1.5's ``web_search`` navigates to a Bing results page
            # (reference ``_dispatch_action``). cua-lite has no ``web_search``
            # verb, so map it to ``goto`` of the same Bing URL — which every
            # browser env executes.
            url = _BING_SEARCH_URL.format(query=quote_plus(args.get("query", "")))
            return [make_tool_call("goto", {"url": url})]
        if action == "read_page_answer_question":
            # No canonical counterpart (the reference answers it with an LLM
            # over the page text); the env answers the by-name call with
            # model-visible ``unknown tool`` feedback.
            return [
                make_tool_call(
                    "read_page_answer_question",
                    {"question": args.get("question", "")},
                )
            ]
        if action == "pause_and_memorize_fact":
            # The reference stores the fact and never reads it back: nothing
            # runs in the browser, and the next turn is the plain screenshot
            # observation. The fact rides the replayed assistant turn.
            return [LiteDesktopActionSpace.wait(duration=0)]
        if action == "ask_user_question":
            # Eval mode (the reference ``auto_user_reply``): nothing runs in
            # the browser; the zero-second wait just returns a fresh
            # screenshot for the turn that carries the fixed user reply.
            return [LiteDesktopActionSpace.wait(duration=0)]
        if action == "terminate":
            # ``answer`` present → the episode's answer; bare → plain finish.
            # Status has no native carrier, so a bare terminate is success.
            answer = args.get("answer")
            if answer:
                return [LiteFinishToolSet.response(text=str(answer))]
            return [LiteFinishToolSet.terminate(status="success")]
        if name != _FARA15_NATIVE_TOOL_NAME:
            # A non-wrapper tool name that merely carried an ``action``
            # argument naming nothing Fara1.5 knows: it is not a FaraNext
            # action, so it stays a by-name call for env ingress to judge.
            return [make_tool_call(name, args)]

        logger.warning("Unknown Fara1.5 computer_use action: %s(%s)", action, args)
        return [unknown_wrapper_action_batch(LITE_COMPUTER_ACTION_BATCH_TOOL_NAME, args)]


# =============================================================================
# Fara1.5 Grounding (point) — trimmed single-step click
# =============================================================================

@dataclasses.dataclass
class Fara15DesktopGroundingPointActionSpace(
    Qwen3VLDesktopGroundingPointActionSpace,
    key=r"fara_15@(desktop|browser)@point",
):
    """Trimmed ``computer_use`` schema: ``left_click`` only (grounding eval).

    Fara1.5 has no native grounding mode (it is a web-navigation agent). The
    [0, 1000] display-space click harness is exactly the Qwen3-VL grounding
    surface — same coordinate identity, same trimmed schema — so this class
    re-keys it for the Fara1.5 family rather than re-declaring it.
    """
