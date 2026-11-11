"""Project MiCUA GUI rollout controls to canonical CUA-Lite calls."""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from lite.agents.core.action_space.base import LiteDesktopActionSpace
from lite.core.tools.action_space import merge_adjacent_lite_action_batches
from lite.core.tools.action_space.keys import normalize_keys
from lite.core.tools.calls import make_tool_call
from lite.core.tools.extra_tools import LiteFinishToolSet
from lite.core.tools.schemas import tool_call_satisfies_schema

_ANSWER_RE = re.compile(r"(?:^|\n)\[answer\][ \t]*(.*)\Z", re.DOTALL)
_WEBARENA_TASK_TYPES = frozenset({"RETRIEVE", "MUTATE", "NAVIGATE"})
_WEBARENA_RESPONSE_FIELDS = frozenset({"task_type", "status", "retrieved_data", "error_details"})

# PyAutoGUI treats these single glyphs as shifted key presses. Lite carries that
# modifier explicitly, so preserve the native meaning at this projection boundary.
_SHIFTED_PRINTABLE_KEYS = {
    "~": "`",
    "!": "1",
    "@": "2",
    "#": "3",
    "$": "4",
    "%": "5",
    "^": "6",
    "&": "7",
    "*": "8",
    "(": "9",
    ")": "0",
    "_": "-",
    "+": "=",
    "{": "[",
    "}": "]",
    "|": "\\",
    ":": ";",
    '"': "'",
    "<": ",",
    ">": ".",
    "?": "/",
}

_CLICK_PARAMETERS = {
    "click": ("x", "y", "clicks", "interval", "button", "duration", "tween"),
    "leftClick": ("x", "y", "interval", "duration", "tween"),
    "rightClick": ("x", "y", "interval", "duration", "tween"),
    "middleClick": ("x", "y", "interval", "duration", "tween"),
    "doubleClick": ("x", "y", "interval", "button", "duration", "tween"),
    "tripleClick": ("x", "y", "interval", "button", "duration", "tween"),
}

_MICUA_FUNCTION_TO_LITE_ACTION = {
    "click": "click",
    "leftClick": "click",
    "rightClick": "click",
    "middleClick": "click",
    "doubleClick": "click",
    "tripleClick": "click",
    "moveTo": "mouse_move",
    "dragTo": "drag",
    "mouseDown": "mouse_down",
    "mouseUp": "mouse_up",
    "write": "type",
    "typewrite": "type",
    "press": "key",
    "hotkey": "key",
    "keyDown": "key_down",
    "keyUp": "key_up",
    "scroll": "scroll",
    "vscroll": "scroll",
    "hscroll": "scroll",
}


@dataclass(frozen=True)
class ProjectedControl:
    calls: tuple[dict[str, Any], ...]


class ProjectionError(ValueError):
    """MiCUA output that can be corrected before an environment step."""

    retryable = False


def extract_final_answer(response: str) -> str | None:
    """Extract the answer MiCUA appends when termination carries one."""
    match = _ANSWER_RE.search(response or "")
    if match is None:
        return None
    answer = match.group(1).strip()
    return answer or None


def _literal_call(
    code: str,
    *,
    namespace: str = "pyautogui",
) -> tuple[str, list[Any], dict[str, Any]]:
    try:
        tree = ast.parse(code.strip(), mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"invalid MiCUA GUI action: {exc}") from exc
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr):
        raise ValueError("MiCUA GUI action must contain exactly one call")
    call = tree.body[0].value
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
        raise ValueError(f"MiCUA action must be a {namespace} function call")
    if not isinstance(call.func.value, ast.Name) or call.func.value.id != namespace:
        raise ValueError(f"MiCUA GUI action must call {namespace} directly")
    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(
        keyword.arg is None for keyword in call.keywords
    ):
        raise ValueError(f"expanded {namespace} arguments are not supported")
    try:
        args = [ast.literal_eval(arg) for arg in call.args]
        kwargs = {keyword.arg: ast.literal_eval(keyword.value) for keyword in call.keywords}
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{namespace} arguments must be literal values") from exc
    if len(kwargs) != len(call.keywords):
        raise ValueError(f"duplicate {namespace} keyword argument")
    return call.func.attr, args, kwargs


def _bind(
    name: str,
    args: list[Any],
    kwargs: dict[str, Any],
    parameters: tuple[str, ...],
    *,
    namespace: str = "pyautogui",
) -> dict[str, Any]:
    if len(args) > len(parameters):
        raise ValueError(f"{namespace}.{name} received too many positional arguments")
    values = dict(zip(parameters, args, strict=False))
    for key, value in kwargs.items():
        if key not in parameters:
            raise ValueError(f"{namespace}.{name} does not support argument {key!r}")
        if key in values:
            raise ValueError(f"{namespace}.{name} received {key!r} more than once")
        values[key] = value
    return values


def _number(value: Any, *, field: str, action: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"pyautogui.{action} requires numeric {field}")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"pyautogui.{action} requires finite {field}") from exc
    if not math.isfinite(number):
        raise ValueError(f"pyautogui.{action} requires finite {field}")
    return number


def _coordinate(x: Any, y: Any, screen_size: tuple[int, int], *, action: str) -> list[int]:
    width, height = screen_size
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid screenshot size {screen_size!r}")
    px = _number(x, field="x", action=action)
    py = _number(y, field="y", action=action)
    return [
        min(1000, max(0, round(px / width * 1000))),
        min(1000, max(0, round(py / height * 1000))),
    ]


def _native_key_chord(value: str, *, action: str) -> list[str]:
    key = value.strip()
    if not key:
        raise ValueError(f"pyautogui.{action} keys must be non-empty strings")
    if len(key) == 1:
        if key.isascii() and key.isalpha() and key.isupper():
            return ["shift", key.lower()]
        if unshifted := _SHIFTED_PRINTABLE_KEYS.get(key):
            return ["shift", unshifted]
    return normalize_keys(key)


def _keys(
    value: Any,
    *,
    action: str,
    split_chords: bool = False,
    preserve_printable_shift: bool = False,
) -> list[str]:
    values = [value] if isinstance(value, str) else value
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"pyautogui.{action} requires one or more keys")
    if not all(isinstance(key, str) and key.strip() for key in values):
        raise ValueError(f"pyautogui.{action} keys must be non-empty strings")
    if not split_chords and len(values) != 1:
        raise ValueError(f"pyautogui.{action} requires exactly one key")

    keys: list[str] = []
    for value in values:
        keys.extend(
            _native_key_chord(value, action=action)
            if preserve_printable_shift
            else normalize_keys(value.strip())
        )
    return keys


class MiCUAWebProjection:
    """Translate MiCUA GUI command strings into canonical Lite calls."""

    def __init__(
        self,
        extra_tool_schemas: Sequence[Mapping[str, Any]] | None = None,
        valid_actions: Sequence[str] | None = None,
        *,
        require_webarena_response_json: bool = False,
    ) -> None:
        self._valid_actions = None if valid_actions is None else frozenset(valid_actions)
        self._require_webarena_response_json = require_webarena_response_json
        self._extra_tool_schemas = {
            function["name"]: schema
            for schema in extra_tool_schemas or ()
            if isinstance((function := schema.get("function")), Mapping)
            and isinstance(function.get("name"), str)
        }

    def project(
        self,
        response: str,
        control_actions: list[Any],
        screen_size: tuple[int, int],
    ) -> ProjectedControl:
        if screen_size[0] <= 0 or screen_size[1] <= 0:
            raise ValueError(f"invalid screenshot size {screen_size!r}")
        try:
            return self._project(response, control_actions, screen_size)
        except ProjectionError:
            raise
        except ValueError as exc:
            raise ProjectionError(str(exc)) from exc

    def _project(
        self,
        response: str,
        control_actions: list[Any],
        screen_size: tuple[int, int],
    ) -> ProjectedControl:
        if not control_actions:
            raise ValueError("MiCUA requested user input, but ask_user is disabled")

        calls: list[dict[str, Any]] = []
        terminal = False
        for control in control_actions:
            if terminal:
                raise ValueError("MiCUA actions cannot follow a finish action")
            if not isinstance(control, str):
                raise ValueError("MiCUA GUI controls must be command strings")
            if control == "WAIT":
                if self._valid_actions is not None and "wait" not in self._valid_actions:
                    raise ValueError("WAIT requires inactive action 'wait'")
                calls.append(LiteDesktopActionSpace.wait(duration=1.0))
            elif control == "DONE":
                answer = extract_final_answer(response)
                calls.append(
                    LiteFinishToolSet.response(text=answer)
                    if answer is not None
                    else LiteFinishToolSet.terminate(status="success")
                )
                terminal = True
            elif control == "FAIL":
                calls.append(
                    LiteFinishToolSet.terminate(
                        status="failure",
                        reason="MiCUA reported failure",
                    )
                )
                terminal = True
            elif control == "CODE":
                raise ValueError("MiCUA GUI mode must not return CODE")
            elif control.startswith("computer."):
                call = self._project_extra_tool(control)
                calls.append(call)
                terminal = call["function"]["name"] in {"response", "terminate"}
            else:
                calls.extend(self._project_pyautogui(control, screen_size))

        return ProjectedControl(
            calls=tuple(merge_adjacent_lite_action_batches(calls)),
        )

    def _project_extra_tool(self, code: str) -> dict[str, Any]:
        name, args, kwargs = _literal_call(code, namespace="computer")
        schema = self._extra_tool_schemas.get(name)
        if schema is None:
            raise ValueError(f"computer.{name} is not active for this environment")
        function = schema["function"]
        parameters = function.get("parameters", {})
        properties = parameters.get("properties", {})
        parameter_names = tuple(properties) if isinstance(properties, Mapping) else ()
        arguments = _bind(name, args, kwargs, parameter_names, namespace="computer")
        call = make_tool_call(name, arguments)
        if not tool_call_satisfies_schema(call, schema):
            raise ValueError(f"computer.{name} arguments do not satisfy its active schema")
        if name == "response" and self._require_webarena_response_json:
            self._validate_webarena_response(arguments["text"])
        return call

    @staticmethod
    def _validate_webarena_response(text: Any) -> None:
        if not isinstance(text, str):
            raise ValueError("WebArena response text must be a JSON string")
        try:
            response = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError("WebArena response text must be valid JSON") from exc
        if not isinstance(response, dict):
            raise ValueError("WebArena response text must be a JSON object")
        missing = _WEBARENA_RESPONSE_FIELDS - response.keys()
        if missing:
            raise ValueError(
                "WebArena response JSON is missing required fields: " + ", ".join(sorted(missing))
            )
        if response["task_type"] not in _WEBARENA_TASK_TYPES:
            allowed = ", ".join(sorted(_WEBARENA_TASK_TYPES))
            raise ValueError(f"WebArena task_type must be one of: {allowed}")
        if not isinstance(response["status"], str) or not response["status"].strip():
            raise ValueError("WebArena status must be a non-empty string")

    def _project_pyautogui(
        self,
        code: str,
        screen_size: tuple[int, int],
    ) -> list[dict[str, Any]]:
        name, args, kwargs = _literal_call(code)
        canonical_name = _MICUA_FUNCTION_TO_LITE_ACTION.get(name)
        if canonical_name is None:
            raise ValueError(f"pyautogui.{name} is not supported by CUA-Lite web use")
        if self._valid_actions is not None and canonical_name not in self._valid_actions:
            raise ValueError(f"pyautogui.{name} requires inactive action {canonical_name!r}")
        if name in _CLICK_PARAMETERS:
            values = _bind(name, args, kwargs, _CLICK_PARAMETERS[name])
            if "x" not in values or "y" not in values:
                raise ValueError(f"pyautogui.{name} requires x and y")
            interval = values.get("interval", 0)
            if (
                isinstance(interval, bool)
                or not isinstance(interval, (int, float))
                or interval != 0
            ):
                raise ValueError(f"pyautogui.{name} interval is not supported")
            duration = values.get("duration", 0)
            if (
                isinstance(duration, bool)
                or not isinstance(duration, (int, float))
                or duration != 0
                or "tween" in values
            ):
                raise ValueError(f"pyautogui.{name} duration and tween are not supported")
            defaults = {
                "leftClick": (1, "left"),
                "rightClick": (1, "right"),
                "middleClick": (1, "middle"),
                "doubleClick": (2, "left"),
                "tripleClick": (3, "left"),
            }
            clicks, button = defaults.get(name, (1, "left"))
            clicks = values.get("clicks", clicks)
            button = values.get("button", button)
            if isinstance(clicks, bool) or not isinstance(clicks, int) or clicks not in {1, 2, 3}:
                raise ValueError("pyautogui click count must be 1, 2, or 3")
            if not isinstance(button, str) or button not in {"left", "right", "middle"}:
                raise ValueError(f"unsupported mouse button {button!r}")
            return [
                LiteDesktopActionSpace.click(
                    coordinate=_coordinate(values["x"], values["y"], screen_size, action=name),
                    button=button,
                    clicks=clicks,
                )
            ]
        if name in {"write", "typewrite"}:
            values = _bind(name, args, kwargs, ("message", "interval"))
            text = values.get("message")
            if not isinstance(text, str):
                raise ValueError(f"pyautogui.{name} requires string text")
            interval = _number(values.get("interval", 0), field="interval", action=name)
            if interval < 0:
                raise ValueError(f"pyautogui.{name} requires non-negative interval")
            # Lite's canonical type action has no per-character timing field.
            return [LiteDesktopActionSpace.type(text=text)]
        if name == "press":
            values = _bind(name, args, kwargs, ("keys", "presses", "interval"))
            keys = _keys(
                values.get("keys"),
                action=name,
                preserve_printable_shift=True,
            )
            presses = values.get("presses", 1)
            if isinstance(presses, bool) or not isinstance(presses, int) or presses < 1:
                raise ValueError("pyautogui.press requires positive integer presses")
            interval = _number(values.get("interval", 0), field="interval", action=name)
            if interval < 0:
                raise ValueError("pyautogui.press requires non-negative interval")
            # Lite has no inter-key timing field, so retain repetition and drop timing.
            return [LiteDesktopActionSpace.key(keys=keys) for _ in range(presses)]
        if name == "hotkey":
            if kwargs:
                raise ValueError("pyautogui.hotkey keyword arguments are not supported")
            return [
                LiteDesktopActionSpace.key(
                    keys=_keys(
                        args,
                        action=name,
                        split_chords=True,
                        preserve_printable_shift=True,
                    )
                )
            ]
        if name in {"keyDown", "keyUp"}:
            values = _bind(name, args, kwargs, ("key",))
            keys = _keys(values.get("key"), action=name)
            constructor = (
                LiteDesktopActionSpace.key_down
                if name == "keyDown"
                else LiteDesktopActionSpace.key_up
            )
            return [constructor(keys=keys)]
        if name == "moveTo":
            values = _bind(name, args, kwargs, ("x", "y", "duration", "tween"))
            if "x" not in values or "y" not in values:
                raise ValueError("pyautogui.moveTo requires x and y")
            duration = values.get("duration", 0)
            if (
                isinstance(duration, bool)
                or not isinstance(duration, (int, float))
                or duration != 0
                or "tween" in values
            ):
                raise ValueError("pyautogui.moveTo duration and tween are not supported")
            return [
                LiteDesktopActionSpace.mouse_move(
                    coordinate=_coordinate(values["x"], values["y"], screen_size, action=name)
                )
            ]
        if name == "dragTo":
            values = _bind(name, args, kwargs, ("x", "y", "duration", "tween", "button"))
            if "x" not in values or "y" not in values:
                raise ValueError("pyautogui.dragTo requires x and y")
            duration = values.get("duration", 0)
            if (
                isinstance(duration, bool)
                or not isinstance(duration, (int, float))
                or duration != 0
                or "tween" in values
            ):
                raise ValueError("pyautogui.dragTo duration and tween are not supported")
            button = values.get("button", "left")
            if not isinstance(button, str) or button not in {"left", "right", "middle"}:
                raise ValueError(f"unsupported mouse button {button!r}")
            return [
                LiteDesktopActionSpace.drag(
                    coordinate=_coordinate(values["x"], values["y"], screen_size, action=name),
                    button=button,
                )
            ]
        if name in {"mouseDown", "mouseUp"}:
            values = _bind(name, args, kwargs, ("x", "y", "button"))
            calls: list[dict[str, Any]] = []
            if "x" in values or "y" in values:
                if "x" not in values or "y" not in values:
                    raise ValueError(f"pyautogui.{name} requires both x and y")
                calls.append(
                    LiteDesktopActionSpace.mouse_move(
                        coordinate=_coordinate(values["x"], values["y"], screen_size, action=name)
                    )
                )
            button = values.get("button", "left")
            if not isinstance(button, str) or button not in {"left", "right", "middle"}:
                raise ValueError(f"unsupported mouse button {button!r}")
            constructor = (
                LiteDesktopActionSpace.mouse_down
                if name == "mouseDown"
                else LiteDesktopActionSpace.mouse_up
            )
            calls.append(constructor(button=button))
            return calls
        if name in {"scroll", "vscroll", "hscroll"}:
            values = _bind(name, args, kwargs, ("clicks", "x", "y"))
            clicks = _number(values.get("clicks"), field="clicks", action=name)
            if not clicks.is_integer():
                raise ValueError(f"pyautogui.{name} clicks must be an integer")
            if clicks == 0:
                return [LiteDesktopActionSpace.wait(duration=1.0)]
            coordinate = None
            if "x" in values or "y" in values:
                if "x" not in values or "y" not in values:
                    raise ValueError(f"pyautogui.{name} requires both x and y")
                coordinate = _coordinate(values["x"], values["y"], screen_size, action=name)
            if name == "hscroll":
                direction = "right" if clicks > 0 else "left"
            else:
                direction = "up" if clicks > 0 else "down"
            return [
                LiteDesktopActionSpace.scroll(
                    direction=direction,
                    amount=round(abs(clicks)),
                    coordinate=coordinate,
                )
            ]
        raise ValueError(f"pyautogui.{name} is not supported by CUA-Lite web use")


__all__ = [
    "MiCUAWebProjection",
    "ProjectedControl",
    "ProjectionError",
    "extract_final_answer",
]
