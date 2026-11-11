from __future__ import annotations

import pytest

from internal.browser_use.projection import MiCUAWebProjection, ProjectionError
from lite.core.tools.extra_tools import LiteBrowserNavToolSet, LiteFinishToolSet


def _functions(action: dict) -> list[dict]:
    return action["function"]["arguments"]["actions"]


def test_projects_micua_gui_commands_into_one_web_batch() -> None:
    projected = MiCUAWebProjection().project(
        "<intent>Search.</intent>",
        [
            "pyautogui.click(320, 540)",
            "pyautogui.write('query')",
            "pyautogui.hotkey('ctrl', 'a')",
            "pyautogui.scroll(-3, 640, 432)",
        ],
        (1280, 720),
    )

    assert len(projected.calls) == 1
    assert _functions(projected.calls[0]) == [
        {"action": "click", "coordinate": [250, 750]},
        {"action": "type", "text": "query"},
        {"action": "key", "keys": ["ctrl", "a"]},
        {
            "action": "scroll",
            "direction": "down",
            "amount": 3,
            "coordinate": [500, 600],
        },
    ]


def test_projects_active_extra_tool_calls() -> None:
    projection = MiCUAWebProjection(
        [
            *LiteBrowserNavToolSet.get_tool_schemas(include=["back"]),
            *LiteFinishToolSet.get_tool_schemas(include=["response"]),
        ]
    )

    projected = projection.project(
        "done",
        ["computer.back()", "computer.response(text='Paris')"],
        (1280, 720),
    )

    assert projected.calls == (
        {"type": "function", "function": {"name": "back", "arguments": {}}},
        {
            "type": "function",
            "function": {"name": "response", "arguments": {"text": "Paris"}},
        },
    )


def test_projects_valid_webarena_response_json() -> None:
    text = (
        '{"task_type":"RETRIEVE","status":"SUCCESS",'
        '"retrieved_data":["answer"],"error_details":null}'
    )
    projection = MiCUAWebProjection(
        LiteFinishToolSet.get_tool_schemas(include=["response"]),
        require_webarena_response_json=True,
    )

    projected = projection.project(
        "done",
        [f"computer.response(text={text!r})"],
        (1280, 720),
    )

    assert projected.calls[0]["function"] == {
        "name": "response",
        "arguments": {"text": text},
    }


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("00:54:00", "valid JSON"),
        ('"00:54:00"', "JSON object"),
        (
            '{"status":"SUCCESS","retrieved_data":null,"error_details":null}',
            "missing required fields: task_type",
        ),
        (
            '{"task_type":"OTHER","status":"SUCCESS","retrieved_data":null,"error_details":null}',
            "task_type must be one of",
        ),
        (
            '{"task_type":"NAVIGATE","status":"","retrieved_data":null,"error_details":null}',
            "status must be a non-empty string",
        ),
    ],
)
def test_rejects_invalid_webarena_response_json(text: str, message: str) -> None:
    projection = MiCUAWebProjection(
        LiteFinishToolSet.get_tool_schemas(include=["response"]),
        require_webarena_response_json=True,
    )

    with pytest.raises(ProjectionError, match=message):
        projection.project(
            "done",
            [f"computer.response(text={text!r})"],
            (1280, 720),
        )


def test_plain_response_does_not_require_webarena_json() -> None:
    projection = MiCUAWebProjection(LiteFinishToolSet.get_tool_schemas(include=["response"]))

    projected = projection.project(
        "done",
        ["computer.response(text='Paris')"],
        (1280, 720),
    )

    assert projected.calls[0]["function"]["arguments"] == {"text": "Paris"}


def test_projects_active_terminate_without_answer_semantics() -> None:
    projection = MiCUAWebProjection(LiteFinishToolSet.get_tool_schemas(include=["terminate"]))

    projected = projection.project(
        "done",
        ["computer.terminate(status='failure', reason='not possible')"],
        (1280, 720),
    )

    assert projected.calls[0]["function"] == {
        "name": "terminate",
        "arguments": {"status": "failure", "reason": "not possible"},
    }


@pytest.mark.parametrize(
    ("control", "message"),
    [
        ("computer.back()", "not active"),
        ("computer.terminate(status='success', answer='Paris')", "does not support"),
        ("computer.response()", "do not satisfy"),
    ],
)
def test_rejects_inactive_or_invalid_extra_tool_calls(control: str, message: str) -> None:
    projection = MiCUAWebProjection(
        LiteFinishToolSet.get_tool_schemas(include=["response", "terminate"])
    )

    with pytest.raises(ProjectionError, match=message):
        projection.project("done", [control], (1280, 720))


def test_projects_wait_and_final_answer() -> None:
    projection = MiCUAWebProjection()

    wait = projection.project("waiting", ["WAIT"], (1280, 720))
    answer = projection.project("done\n[answer] Paris", ["DONE"], (1280, 720))

    assert _functions(wait.calls[0]) == [{"action": "wait", "duration": 1.0}]
    assert answer.calls[0]["function"] == {
        "name": "response",
        "arguments": {"text": "Paris"},
    }


def test_wait_respects_valid_actions() -> None:
    with pytest.raises(ProjectionError, match="inactive action 'wait'"):
        MiCUAWebProjection(valid_actions=["click"]).project("waiting", ["WAIT"], (1280, 720))

    projected = MiCUAWebProjection(valid_actions=["click", "wait"]).project(
        "waiting", ["WAIT"], (1280, 720)
    )
    assert _functions(projected.calls[0]) == [{"action": "wait", "duration": 1.0}]


def test_projects_terminal_failure() -> None:
    projected = MiCUAWebProjection().project("failed", ["FAIL"], (1280, 720))

    assert projected.calls[0]["function"] == {
        "name": "terminate",
        "arguments": {
            "status": "failure",
            "reason": "MiCUA reported failure",
        },
    }


def test_projects_type_interval_and_repeated_press() -> None:
    projected = MiCUAWebProjection().project(
        "act",
        [
            "pyautogui.typewrite('query', interval=0.05)",
            "pyautogui.press('down', presses=3, interval=0.1)",
        ],
        (1280, 720),
    )

    assert _functions(projected.calls[0]) == [
        {"action": "type", "text": "query"},
        {"action": "key", "keys": ["down"]},
        {"action": "key", "keys": ["down"]},
        {"action": "key", "keys": ["down"]},
    ]


def test_preserves_shifted_printable_press_semantics() -> None:
    projected = MiCUAWebProjection().project(
        "act",
        [
            "pyautogui.press('A', presses=2)",
            "pyautogui.press('!')",
            "pyautogui.press('a')",
            "pyautogui.press('ENTER')",
        ],
        (1280, 720),
    )

    assert _functions(projected.calls[0]) == [
        {"action": "key", "keys": ["shift", "a"]},
        {"action": "key", "keys": ["shift", "a"]},
        {"action": "key", "keys": ["shift", "1"]},
        {"action": "key", "keys": ["a"]},
        {"action": "key", "keys": ["enter"]},
    ]


@pytest.mark.parametrize(
    "control",
    [
        "pyautogui.hotkey('ctrl', 'a')",
        "pyautogui.hotkey('ctrl+a')",
        "pyautogui.hotkey('CTRL+A')",
    ],
)
def test_projects_native_hotkey_spellings(control: str) -> None:
    projected = MiCUAWebProjection().project("act", [control], (1280, 720))

    assert _functions(projected.calls[0]) == [{"action": "key", "keys": ["ctrl", "a"]}]


@pytest.mark.parametrize(
    ("control", "message"),
    [
        ("pyautogui.typewrite('query', interval=-0.1)", "non-negative interval"),
        ("pyautogui.press('down', presses=0)", "positive integer presses"),
        ("pyautogui.press('down', presses=1.5)", "positive integer presses"),
        ("pyautogui.press('down', interval=-0.1)", "non-negative interval"),
        ("pyautogui.press('back')", "unknown key token"),
    ],
)
def test_rejects_invalid_type_and_press_timing(control: str, message: str) -> None:
    with pytest.raises(ProjectionError, match=message):
        MiCUAWebProjection().project("response", [control], (1280, 720))


@pytest.mark.parametrize("valid_actions", [None, []])
def test_valid_actions_null_means_full_surface_but_empty_means_none(
    valid_actions: list[str] | None,
) -> None:
    projection = MiCUAWebProjection(valid_actions=valid_actions)
    if valid_actions is None:
        projected = projection.project("act", ["pyautogui.moveTo(640, 360)"], (1280, 720))
        assert _functions(projected.calls[0]) == [
            {"action": "mouse_move", "coordinate": [500, 500]}
        ]
    else:
        with pytest.raises(ProjectionError, match="inactive action 'mouse_move'"):
            projection.project("act", ["pyautogui.moveTo(640, 360)"], (1280, 720))


@pytest.mark.parametrize(
    ("control", "expected"),
    [
        (
            "pyautogui.leftClick(640, 360, 0)",
            {"action": "click", "coordinate": [500, 500]},
        ),
        (
            "pyautogui.rightClick(640, 360, 0)",
            {"action": "click", "coordinate": [500, 500], "button": "right"},
        ),
        (
            "pyautogui.middleClick(640, 360, 0)",
            {"action": "click", "coordinate": [500, 500], "button": "middle"},
        ),
        (
            "pyautogui.doubleClick(640, 360, 0, 'right')",
            {
                "action": "click",
                "coordinate": [500, 500],
                "button": "right",
                "clicks": 2,
            },
        ),
        (
            "pyautogui.tripleClick(640, 360, 0, 'middle')",
            {
                "action": "click",
                "coordinate": [500, 500],
                "button": "middle",
                "clicks": 3,
            },
        ),
    ],
)
def test_projects_native_click_family_positional_signatures(control: str, expected: dict) -> None:
    projected = MiCUAWebProjection().project("act", [control], (1280, 720))

    assert _functions(projected.calls[0]) == [expected]


@pytest.mark.parametrize(
    ("control", "message"),
    [
        ("pyautogui.leftClick(640, 360, 0.5)", "interval is not supported"),
        ("pyautogui.click(640, 360, clicks=[2])", "click count"),
        ("pyautogui.click(640, 360, button=['left'])", "mouse button"),
        ("pyautogui.click(640, 360, interval=[0])", "interval is not supported"),
        (
            "pyautogui.doubleClick(640, 360, duration=0.5)",
            "duration and tween are not supported",
        ),
        ("pyautogui.moveTo(640, 360, duration=[0])", "duration and tween"),
    ],
)
def test_rejects_unsupported_click_family_timing(control: str, message: str) -> None:
    with pytest.raises(ProjectionError, match=message):
        MiCUAWebProjection().project("act", [control], (1280, 720))


def test_rejects_overflowing_pyautogui_numbers() -> None:
    huge = "9" * 500
    projection = MiCUAWebProjection(valid_actions=None)
    for control in (
        f"pyautogui.click({huge}, 360)",
        f"pyautogui.press('down', interval={huge})",
    ):
        with pytest.raises(ProjectionError):
            projection.project("act", [control], (1280, 720))


def test_drag_uses_native_pyautogui_parameter_order() -> None:
    projection = MiCUAWebProjection(valid_actions=None)

    with pytest.raises(ProjectionError, match="duration and tween are not supported"):
        projection.project(
            "act",
            ['pyautogui.dragTo(640, 360, 0, "right")'],
            (1280, 720),
        )

    projected = projection.project(
        "act",
        ['pyautogui.dragTo(640, 360, button="right")'],
        (1280, 720),
    )
    assert _functions(projected.calls[0]) == [
        {"action": "drag", "coordinate": [500, 500], "button": "right"}
    ]


def test_projects_extended_gui_calls() -> None:
    projected = MiCUAWebProjection(valid_actions=None).project(
        "act",
        [
            "pyautogui.moveTo(640, 360)",
            "pyautogui.mouseDown(button='left')",
            "pyautogui.mouseUp(button='left')",
            "pyautogui.keyDown('shift')",
            "pyautogui.keyUp('shift')",
        ],
        (1280, 720),
    )

    assert _functions(projected.calls[0]) == [
        {"action": "mouse_move", "coordinate": [500, 500]},
        {"action": "mouse_down"},
        {"action": "mouse_up"},
        {"action": "key_down", "keys": ["shift"]},
        {"action": "key_up", "keys": ["shift"]},
    ]


@pytest.mark.parametrize(
    ("control", "canonical_name"),
    [
        ("pyautogui.moveTo(10, 20)", "mouse_move"),
        ("pyautogui.dragTo(10, 20)", "drag"),
        ("pyautogui.keyDown('shift')", "key_down"),
    ],
)
def test_rejects_gui_actions_excluded_by_valid_actions(control: str, canonical_name: str) -> None:
    projection = MiCUAWebProjection(valid_actions=["click", "type", "key", "scroll", "wait"])

    with pytest.raises(ProjectionError, match=rf"inactive action '{canonical_name}'"):
        projection.project("act", [control], (1280, 720))


@pytest.mark.parametrize(
    ("controls", "message"),
    [
        (["CODE"], "must not return CODE"),
        (["pyautogui.click(x, 20)"], "literal values"),
        (["pyautogui.screenshot()"], "not supported"),
        (["browser.goto('https://example.com')"], "pyautogui directly"),
        ([], "user input"),
    ],
)
def test_rejects_controls_outside_micua_gui_contract(controls: list[str], message: str) -> None:
    with pytest.raises(ProjectionError, match=message):
        MiCUAWebProjection().project("response", controls, (1280, 720))


@pytest.mark.parametrize(
    "controls",
    [
        ["DONE", "pyautogui.click(10, 20)"],
        ["computer.response(text='done')", "pyautogui.click(10, 20)"],
        [
            "computer.terminate(status='success')",
            "pyautogui.click(10, 20)",
        ],
    ],
)
def test_rejects_actions_after_finish(controls: list[str]) -> None:
    projection = MiCUAWebProjection(
        LiteFinishToolSet.get_tool_schemas(include=["response", "terminate"])
    )
    with pytest.raises(ProjectionError, match="cannot follow"):
        projection.project("done", controls, (1280, 720))
