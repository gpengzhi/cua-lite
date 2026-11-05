"""Tests for the osworld_2 (OSWorld-V2) CUA-Lite gym environment.

Eval-in-container design: the host is a thin JSON-RPC client (no desktop_env). Unit tests
mock the in-container server RPC (`_rpc`) — no Docker / V2 dist / gated downloads needed.
Live Docker/VM lifecycle tests are `pytest.mark.live` (need install.sh's image build + provision_assets.sh's snapshot).

Run:
    uv run python -m pytest tests/gym/envs/osworld_2/test_osworld_2.py -v
"""

from __future__ import annotations

import base64
import json
import os
import runpy
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest

import lite.gym.envs.osworld_2.main as m
from lite.core.messages.final import make_no_tool_call_final_actions
from lite.core.tools import make_tool_call
from lite.core.tools.calls import tool_call_arguments, tool_call_name
from lite.core.tools.results import project_tool_result_text
from lite.gym.envs.osworld.main import CODE_EXEC_TIMEOUT_S
from lite.gym.errors import TrueInfraFailure

_PNG_B64 = base64.b64encode(b"screenshot").decode("ascii")
NO_BACKEND_LEAK_STRINGS = (
    "backend",
    "xdotool",
    "pyautogui",
    "pynput",
    "Playwright",
    "unsupported operand",
    "TypeError:",
    "ValueError:",
    "RuntimeError:",
    "NoneType",
)


def _assert_no_backend_leaks(text: str | None) -> None:
    assert text is not None
    for leak in NO_BACKEND_LEAK_STRINGS:
        assert leak not in text


class _FakeContainer:
    base_url = "http://localhost:12345"
    name = "lite-env-local-osworld_2-001-abc"


def _make_env(
    monkeypatch,
    *,
    max_steps=15,
    eval_ret=None,
    extra_tools=None,
    screenshot_b64=_PNG_B64,
):
    """An OSWorldV2Env whose container RPC is mocked; returns (env, calls)."""
    env = m.OSWorldV2Env.__new__(m.OSWorldV2Env)
    env._config = m.OSWorldV2Config(task_id="001")
    env._max_steps = max_steps
    env._post_action_delay = 0.0
    env._step_count = 0
    env._pending_cf_future = None
    env._container = _FakeContainer()
    env._valid_actions = None
    env._extra_tool_schemas = m.resolve_extra_tools(extra_tools, tools=m.OsworldTools)

    calls: list[tuple[str, dict]] = []

    def fake_rpc(base, path, body=None, timeout=None):
        calls.append((path, body or {}))
        if path == "/evaluate":
            return eval_ret if eval_ret is not None else {"reward": 1.0, "payload": None}
        if path == "/screenshot":
            return {"screenshot_b64": screenshot_b64}
        return {"ok": True}

    monkeypatch.setattr(m, "_rpc", fake_rpc)
    return env, calls


def _step_cmds(calls):
    return [b.get("cmd") for p, b in calls if p == "/step"]


def _tc(name: str, arguments: dict | None = None, *, call_id: str | None = None) -> dict:
    return make_tool_call(name, arguments, call_id=call_id)


def test_task_class_gate_requires_revision_stamp(tmp_path, monkeypatch):
    task_dir = tmp_path / "task_class"
    task_dir.mkdir()
    for task_id in m._TASK_IDS:
        (task_dir / f"task_{task_id}.py").write_text("# task\n")
    monkeypatch.setattr(m, "_TASK_CLASS_DIR", str(task_dir))
    with pytest.raises(Exception, match="gated task classes"):
        m._check_task_classes()

    (task_dir / ".task_class_revision").write_text(m._TASK_CLASS_IDENTITY + "\n")
    m._check_task_classes()

    (task_dir / f"task_{m._TASK_IDS[-1]}.py").unlink()
    with pytest.raises(Exception, match="required task files missing"):
        m._check_task_classes()


def test_release_manifest_matches_runtime_constants():
    release = json.loads((Path(m.ENV_DIR) / "data" / "release.json").read_text())
    assert int(release["qcow2"]["size"]) == m._QCOW2_SIZE
    assert release["qcow2"]["filename"] == "osworld-v2-ubuntu-x86.qcow2"
    assert release["qcow2"]["repo"] == "xlangai/v2-image"
    assert str(release["hf_revision"]) == m._HF_REVISION
    assert str(release["tasks"]["repo"]) == m._TASKS_REPO
    assert str(release["assets"]["repo"]) == m._ASSETS_REPO
    assert len(m._TASK_IDS) == 108
    assert m._TASK_CLASS_IDENTITY == (f"{m._TASKS_REPO}@{m._HF_REVISION}:{len(m._TASK_IDS)}")
    assert m._ASSETS_IDENTITY == f"{m._ASSETS_REPO}@{m._HF_REVISION}"


def test_qcow2_gate_checks_size(tmp_path, monkeypatch):
    qcow2 = tmp_path / "disk.qcow2"
    qcow2.write_bytes(b"tiny")
    monkeypatch.setattr(m, "_QCOW2", str(qcow2))
    monkeypatch.setattr(m, "_QCOW2_SIZE", 10)
    with pytest.raises(Exception, match="expected 10"):
        m._check_qcow2()


def test_assets_gate_requires_revision_stamp(tmp_path, monkeypatch):
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "task_001").mkdir()
    monkeypatch.setattr(m, "_ASSETS_DIR", str(assets))
    with pytest.raises(Exception, match="gated asset snapshot"):
        m._check_assets()

    (assets / ".assets_revision").write_text(m._ASSETS_IDENTITY + "\n")
    m._check_assets()

    (assets / ".assets_revision").write_text("stale@revision\n")
    with pytest.raises(Exception, match="gated asset snapshot"):
        m._check_assets()


@pytest.mark.asyncio
async def test_direct_reset_runs_full_dependency_gate(monkeypatch):
    env, _calls = _make_env(monkeypatch)
    checks: list[str] = []

    monkeypatch.setattr(m, "_check_kvm", lambda: checks.append("kvm"))
    monkeypatch.setattr(m, "_check_tun", lambda: checks.append("tun"))
    monkeypatch.setattr(m, "_check_image", lambda: checks.append("image"))
    monkeypatch.setattr(m, "_check_qcow2", lambda: checks.append("qcow2"))

    monkeypatch.setattr(m, "_check_task_classes", lambda: checks.append("task_classes"))

    def fail_assets():
        checks.append("assets")
        raise RuntimeError("assets gate")

    monkeypatch.setattr(m, "_check_assets", fail_assets)

    with pytest.raises(RuntimeError, match="assets gate"):
        await env.reset()
    assert checks == ["kvm", "tun", "image", "qcow2", "task_classes", "assets"]


@pytest.mark.asyncio
async def test_fail_forwarded_on_terminate_failure(monkeypatch):
    env, calls = _make_env(monkeypatch, extra_tools=["terminate"])
    r = await env.step([_tc("terminate", {"status": "failure"}, call_id="call_terminate")])
    assert ("/step", {"cmd": "FAIL", "pause": 0}) in calls
    assert any(p == "/evaluate" for p, _ in calls)
    assert r.terminated is True and r.reward == 1.0
    assert r.info["stop_reason"] == "terminate"


@pytest.mark.asyncio
async def test_no_fail_on_terminate_success(monkeypatch):
    env, calls = _make_env(monkeypatch, extra_tools=["terminate"])
    r = await env.step([_tc("terminate", {"status": "success"})])
    assert "FAIL" not in _step_cmds(calls)
    assert any(p == "/evaluate" for p, _ in calls)
    assert r.terminated is True and r.reward == 1.0


@pytest.mark.asyncio
async def test_no_fail_on_response(monkeypatch):
    env, calls = _make_env(monkeypatch, extra_tools=["response"])
    r = await env.step([_tc("response", {"text": "done"})])
    assert "FAIL" not in _step_cmds(calls)
    assert any(p == "/evaluate" for p, _ in calls)
    assert r.terminated is True and r.reward == 1.0


@pytest.mark.asyncio
async def test_report_infeasible_forwards_fail(monkeypatch):
    env, calls = _make_env(monkeypatch, extra_tools=["report_infeasible"])
    r = await env.step(
        [
            _tc(
                "report_infeasible",
                {"reason": "no app"},
                call_id="call_report_infeasible",
            )
        ]
    )
    assert ("/step", {"cmd": "FAIL", "pause": 0}) in calls
    assert r.terminated is True and r.reward == 1.0
    assert r.info["stop_reason"] == "report_infeasible"


@pytest.mark.asyncio
async def test_response_infeasible_text_forwards_fail(monkeypatch):
    env, calls = _make_env(monkeypatch, extra_tools=["response"])
    r = await env.step([_tc("response", {"text": "This is [INFEASIBLE]."})])
    assert ("/step", {"cmd": "FAIL", "pause": 0}) in calls
    assert r.terminated is True


@pytest.mark.asyncio
async def test_dict_evaluate_extracts_score_and_payload(monkeypatch):
    """A dict-returning evaluate() (server extracts ['score']) → reward + payload in info."""
    env, calls = _make_env(
        monkeypatch,
        eval_ret={"reward": 0.5, "payload": {"score": 0.5, "cp": [1, 0]}},
        extra_tools=["terminate"],
    )
    r = await env.step([_tc("terminate", {"status": "success"})])
    assert r.reward == 0.5
    assert r.info["evaluate_payload"] == {"score": 0.5, "cp": [1, 0]}


@pytest.mark.asyncio
async def test_pyautogui_action_translated_and_forwarded(monkeypatch):
    """A normal action → translated host-side via to_pyautogui and sent to /step."""
    env, calls = _make_env(monkeypatch)
    await env.step([_tc("click", {"coordinate": [500, 500]})])
    cmds = _step_cmds(calls)
    assert len(cmds) == 1 and cmds[0].startswith("pyautogui.click(")


def test_pyautogui_translation_accepts_canonical_key_glyphs():
    assert m.to_pyautogui("key", {"keys": ["ctrl", "+", "-", "="]}, 1920, 1080) == (
        "pyautogui.hotkey('ctrl', '+', '-', '=')"
    )


@pytest.mark.asyncio
async def test_gui_action_at_max_steps_truncates_and_evaluates(monkeypatch):
    env, calls = _make_env(
        monkeypatch,
        max_steps=1,
        eval_ret={"reward": 0.25, "payload": None},
    )

    result = await env.step([_tc("click", {"coordinate": [500, 500]}, call_id="call_click")])

    assert [p for p, _ in calls] == ["/step", "/screenshot", "/evaluate"]
    assert result.terminated is False
    assert result.truncated is True
    assert result.reward == 0.25
    assert result.info["stop_reason"] == "max_steps"
    assert result.results[0].tool_call_id == "call_click"
    assert result.results[0].images[-1] == b"screenshot"
    assert result.results[0].error is None
    assert result.info["executed_actions"][0]["call"].startswith("pyautogui.click(")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "arguments", "expected_error", "expect_current_image"),
    [
        ("response", {"text": "done"}, "response is not available in this task.", False),
        (
            "terminate",
            {"status": "success"},
            "terminate is not available in this task.",
            False,
        ),
        (
            "report_infeasible",
            {"reason": "blocked"},
            "report_infeasible is not available in this task.",
            False,
        ),
        ("frobnicate", {}, "unknown tool: frobnicate", False),
    ],
)
async def test_inactive_or_unknown_tool_returns_paired_feedback(
    monkeypatch,
    name,
    arguments,
    expected_error,
    expect_current_image,
):
    env, calls = _make_env(monkeypatch)

    result = await env.step([_tc(name, arguments, call_id=f"call_{name}")])

    assert not any(p == "/step" for p, _ in calls)
    assert not any(p == "/evaluate" for p, _ in calls)
    assert result.terminated is False
    assert result.truncated is False
    assert result.results[0].tool_call_id == f"call_{name}"
    assert (result.results[0].images[-1] if result.results[0].images else None) == (
        b"screenshot" if expect_current_image else None
    )
    assert result.results[0].text is None
    assert result.results[0].error == expected_error
    assert result.results[0].metadata == {"is_error": True}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "arguments", "expected_error", "expect_current_image"),
    [
        ("type", {"text": ""}, "unsupported action: type", False),
        (
            "type",
            {"text": 123},
            "invalid arguments for type: type.arguments.text must be a string",
            True,
        ),
        ("key", {"keys": []}, "invalid arguments for key: key.keys must not be empty", True),
        (
            "key",
            {"keys": ["plus"]},
            "invalid arguments for key: unknown key token 'plus'",
            True,
        ),
        (
            "key",
            {"keys": [" "]},
            "invalid arguments for key: unknown key token ' '",
            True,
        ),
        (
            "key",
            {"keys": ["Ctrl"]},
            "invalid arguments for key: keys must be lowercase tokens; "
            "split chords into separate keys; got 'Ctrl'",
            True,
        ),
    ],
)
async def test_route_known_gui_errors_return_expected_carrier(
    monkeypatch,
    name,
    arguments,
    expected_error,
    expect_current_image,
):
    env, calls = _make_env(monkeypatch)

    result = await env.step([_tc(name, arguments, call_id=f"call_{name}")])

    assert [p for p, _ in calls] == ["/screenshot"]
    assert env._step_count == 1
    assert result.reward is None
    assert result.terminated is False
    assert result.truncated is False
    assert result.results[0].tool_call_id == f"call_{name}"
    assert (result.results[0].images[-1] if result.results[0].images else None) == (
        b"screenshot" if expect_current_image else None
    )
    assert result.results[0].text is None
    assert expected_error in result.results[0].error
    assert result.results[0].metadata == {"is_error": True}


@pytest.mark.asyncio
async def test_route_known_gui_error_at_max_steps_truncates_and_evaluates(monkeypatch):
    env, calls = _make_env(
        monkeypatch,
        max_steps=1,
        eval_ret={"reward": 0.5, "payload": None},
    )

    result = await env.step([_tc("key", {"keys": ["Ctrl"]}, call_id="call_key")])

    assert [p for p, _ in calls] == ["/screenshot", "/evaluate"]
    assert env._step_count == 1
    assert result.reward == 0.5
    assert result.terminated is False
    assert result.truncated is True
    assert result.results[0].tool_call_id == "call_key"
    assert result.results[0].images[-1] == b"screenshot"
    assert (
        "invalid arguments for key: keys must be lowercase tokens; "
        "split chords into separate keys; got 'Ctrl'"
    ) in (result.results[0].error)
    assert result.results[0].metadata == {"is_error": True}


@pytest.mark.asyncio
async def test_backend_step_rpc_exception_returns_tool_result_error_with_screenshot(monkeypatch):
    env, _ = _make_env(monkeypatch)

    def fake_rpc(base, path, body=None, timeout=None):
        if path == "/step":
            raise RuntimeError("display pipe closed")
        if path == "/screenshot":
            return {"screenshot_b64": _PNG_B64}
        return {"ok": True}

    monkeypatch.setattr(m, "_rpc", fake_rpc)

    result = await env.step([_tc("click", {"coordinate": [500, 500]}, call_id="call_click")])

    assert result.terminated is False
    assert result.results[0].tool_call_id == "call_click"
    assert result.results[0].images[-1] == b"screenshot"
    assert result.results[0].error == "click failed: execution failed"
    assert "display pipe closed" not in result.results[0].error
    assert result.results[0].metadata == {"is_error": True}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend_detail",
    [
        "xdotool key failed",
        "pyautogui.click failed",
        "pynput controller failed",
        "Playwright TimeoutError: target closed",
        "RuntimeError: backend crashed",
    ],
)
async def test_backend_step_error_detail_is_not_model_visible(
    monkeypatch,
    backend_detail: str,
):
    env, _ = _make_env(monkeypatch)

    def fake_rpc(base, path, body=None, timeout=None):
        if path == "/step":
            raise RuntimeError(backend_detail)
        if path == "/screenshot":
            return {"screenshot_b64": _PNG_B64}
        return {"ok": True}

    monkeypatch.setattr(m, "_rpc", fake_rpc)

    result = await env.step([_tc("click", {"coordinate": [500, 500]}, call_id="call_click")])

    visible_error = result.results[0].error
    assert visible_error == "click failed: execution failed"
    _assert_no_backend_leaks(visible_error)
    _assert_no_backend_leaks(project_tool_result_text(result.results[0].text, visible_error))


@pytest.mark.asyncio
async def test_malformed_coordinate_returns_tool_result_error_with_screenshot(monkeypatch):
    env, calls = _make_env(monkeypatch)

    result = await env.step([_tc("click", {}, call_id="call_click")])

    assert not any(p == "/step" for p, _ in calls)
    assert result.terminated is False
    assert result.results[0].tool_call_id == "call_click"
    assert result.results[0].images[-1] == b"screenshot"
    assert result.results[0].error == (
        "invalid arguments for click: arguments could not be interpreted"
    )
    assert result.results[0].metadata == {"is_error": True}


@pytest.mark.asyncio
async def test_malformed_coordinate_internal_python_detail_is_not_model_visible(
    monkeypatch,
):
    env, calls = _make_env(monkeypatch)

    result = await env.step([_tc("click", {"coordinate": [None, None]}, call_id="call_click")])

    assert not any(p == "/step" for p, _ in calls)
    visible_error = result.results[0].error
    assert visible_error == ("invalid arguments for click: arguments could not be interpreted")
    _assert_no_backend_leaks(visible_error)
    _assert_no_backend_leaks(project_tool_result_text(result.results[0].text, visible_error))


@pytest.mark.asyncio
async def test_fail_rpc_exception_returns_tool_result_error_with_screenshot(monkeypatch):
    env, _ = _make_env(monkeypatch, extra_tools=["terminate"])

    def fake_rpc(base, path, body=None, timeout=None):
        if path == "/step":
            raise RuntimeError("fail command rejected")
        if path == "/screenshot":
            return {"screenshot_b64": _PNG_B64}
        if path == "/evaluate":
            return {"reward": 0.0, "payload": None}
        return {"ok": True}

    monkeypatch.setattr(m, "_rpc", fake_rpc)

    result = await env.step([_tc("terminate", {"status": "failure"}, call_id="call_fail")])

    assert result.terminated is True
    assert result.results[0].tool_call_id == "call_fail"
    assert result.results[0].images[-1] == b"screenshot"
    assert result.results[0].error == "terminate failed: execution failed"
    assert "fail command rejected" not in result.results[0].error
    assert result.results[0].metadata == {"is_error": True}


@pytest.mark.asyncio
async def test_release_rows_active_known_tool(monkeypatch):
    env, calls = _make_env(monkeypatch)

    result = await env.step([_tc("click", {"coordinate": [500, 500]}, call_id="active_known_tool")])

    assert [p for p, _ in calls] == ["/step", "/screenshot"]
    assert result.terminated is False
    assert result.truncated is False
    assert result.results[0].tool_call_id == "active_known_tool"
    assert result.results[0].images[-1] == b"screenshot"
    assert result.results[0].text is None
    assert result.results[0].error is None
    assert result.results[0].metadata is None


@pytest.mark.asyncio
async def test_t2_release_rows_malformed_known_action(monkeypatch):
    env, calls = _make_env(monkeypatch)

    result = await env.step(
        [
            _tc(
                "click",
                {"coordinate": [None, None]},
                call_id="malformed_known_action",
            )
        ]
    )

    assert [p for p, _ in calls] == ["/screenshot"]
    assert result.terminated is False
    assert result.truncated is False
    assert result.results[0].tool_call_id == "malformed_known_action"
    assert result.results[0].images[-1] == b"screenshot"
    assert result.results[0].text is None
    assert result.results[0].error == (
        "invalid arguments for click: arguments could not be interpreted"
    )
    assert result.results[0].metadata == {"is_error": True}


@pytest.mark.asyncio
async def test_t2_release_rows_literal_unknown_tool(monkeypatch):
    env, calls = _make_env(monkeypatch)

    result = await env.step([_tc("foo", {}, call_id="literal_unknown_tool")])

    assert [p for p, _ in calls] == ["/screenshot"]
    assert result.terminated is False
    assert result.truncated is False
    assert result.results[0].tool_call_id == "literal_unknown_tool"
    assert result.results[0].images == []
    assert result.results[0].text is None
    assert result.results[0].error == "unknown tool: foo"
    assert result.results[0].metadata == {"is_error": True}


@pytest.mark.asyncio
async def test_t2_release_rows_content_only_final_text(monkeypatch):
    env, calls = _make_env(monkeypatch, eval_ret={"reward": 0.75, "payload": None})

    actions = make_no_tool_call_final_actions("final text")
    result = await env.step(actions)

    assert tool_call_name(actions[0]) == "response"
    assert tool_call_arguments(actions[0]) == {"text": "final text"}
    assert "id" not in actions[0]
    assert "call_id" not in actions[0]
    assert [p for p, _ in calls] == ["/screenshot", "/evaluate"]
    assert result.terminated is True
    assert result.truncated is False
    assert result.reward == 0.75
    assert result.results == []


@pytest.mark.asyncio
async def test_t2_release_rows_image_data_binding(monkeypatch):
    bound_b64 = base64.b64encode(b"post-action-bound-frame").decode("ascii")
    env, calls = _make_env(monkeypatch, screenshot_b64=bound_b64)

    result = await env.step(
        [_tc("click", {"coordinate": [500, 500]}, call_id="image_data_binding")]
    )

    assert [p for p, _ in calls] == ["/step", "/screenshot"]
    assert result.results[0].tool_call_id == "image_data_binding"
    assert result.results[0].images[-1] == b"post-action-bound-frame"
    assert result.results[0].images[-1] != b"reset-frame"
    assert result.results[0].error is None
    assert result.results[0].metadata is None


@pytest.mark.asyncio
async def test_t2_release_rows_response_terminal_tool(monkeypatch):
    env, calls = _make_env(
        monkeypatch,
        extra_tools=["response"],
        eval_ret={"reward": 1.0, "payload": None},
    )

    result = await env.step([_tc("response", {"text": "done"}, call_id="response_terminal_tool")])

    assert [p for p, _ in calls] == ["/screenshot", "/evaluate"]
    assert result.terminated is True
    assert result.truncated is False
    assert result.reward == 1.0
    assert result.info["stop_reason"] == "response"
    # A terminal call gets NO tool result: it ended the episode, so there is no
    # next decision for an observation to inform, and
    # ``devs/migration/verify.py`` refuses a tool result for a terminal call.
    # Same shape the unstamped internal ``response`` already had.
    assert result.results == []


@pytest.mark.asyncio
async def test_action_batch_returns_one_distinct_frame_per_action(monkeypatch):
    """N executed actions → N frames, in action order, none a repeat of another.

    Distinct bytes are the point: a per-action frame list that repeats one cached
    frame satisfies the count while carrying no new information. The third action
    is ``screenshot``: read-only actions get a frame too, so the frame count never
    depends on what the actions were.
    """
    env, _ = _make_env(monkeypatch)
    calls: list[tuple[str, dict]] = []
    shots = iter([b"frame-1", b"frame-2", b"frame-3"])

    def fake_rpc(base, path, body=None, timeout=None):
        calls.append((path, body or {}))
        if path == "/screenshot":
            return {"screenshot_b64": base64.b64encode(next(shots)).decode("ascii")}
        return {"ok": True}

    monkeypatch.setattr(m, "_rpc", fake_rpc)

    result = await env.step(
        [
            _tc(
                "computer",
                {
                    "actions": [
                        {"action": "click", "coordinate": [100, 100]},
                        {"action": "type", "text": "hi"},
                        {"action": "screenshot"},
                    ],
                },
                call_id="call_batch",
            )
        ]
    )

    # Each frame is grabbed right after its own action, not once at the end.
    assert [p for p, _ in calls] == [
        "/step",
        "/screenshot",
        "/step",
        "/screenshot",
        "/screenshot",
    ]
    assert result.results[0].tool_call_id == "call_batch"
    assert result.results[0].images == [b"frame-1", b"frame-2", b"frame-3"]
    assert result.results[0].error is None


@pytest.mark.asyncio
async def test_a_rejected_child_earns_a_frame_and_costs_no_sibling(monkeypatch):
    """A slot the model got wrong owes a frame, and does not abort the batch.

    ``bogus`` is not a name the batch tool carries. Ingress rejects it and
    forwards it anyway, so this env answers it per slot: one frame repeating the
    screen it did not change, plus a model-visible reason. The valid sibling
    still reaches the guest -- a model fault costs the model its own slot, never
    the batch.
    """
    env, _ = _make_env(monkeypatch)
    calls: list[tuple[str, dict]] = []
    shots = iter([b"frame-1", b"frame-2"])

    def fake_rpc(base, path, body=None, timeout=None):
        calls.append((path, body or {}))
        if path == "/screenshot":
            return {"screenshot_b64": base64.b64encode(next(shots)).decode("ascii")}
        return {"ok": True}

    monkeypatch.setattr(m, "_rpc", fake_rpc)

    result = await env.step(
        [
            _tc(
                "computer",
                {
                    "actions": [
                        {"action": "click", "coordinate": [100, 100]},
                        {"action": "bogus"},
                    ],
                },
                call_id="call_batch",
            )
        ]
    )

    assert "/step" in [p for p, _ in calls]  # the sibling still ran
    assert len(result.results[0].images) == 2  # both slots, rejected included
    assert "bogus" in result.results[0].error


@pytest.mark.asyncio
async def test_turn_with_no_executed_action_still_returns_one_frame(monkeypatch):
    """Zero executed actions still owe the model one current observation."""
    env, calls = _make_env(monkeypatch)

    result = await env.step([_tc("click", {}, call_id="call_click")])

    assert [p for p, _ in calls] == ["/screenshot"]
    assert result.results[0].images == [b"screenshot"]


# ── Registration (Tier 1, no gated code / no container) ────────────────────
def test_registration_108_tasks_and_hitl_excluded():
    from lite.gym.registry import registry

    ids = registry.task_ids("osworld_2", split="eval")
    assert len(ids) == 108
    excl = {}
    for i in ids:
        r = registry.task_metadata("osworld_2", i).others.get("exclude_reason")
        if r:
            excl[r] = excl.get(r, 0) + 1
    # HITL (>=6) is always excluded (capability manifest). The install-time service scan
    # (_service_deps.json) additionally tags website/gitlab (provisionable), volume/multi_phase
    # (fidelity limits), and llm_judge (gated on host OPENAI_API_KEY — appears only when the key is
    # ABSENT). So the exact set is env-dependent, but HITL is the invariant and only these appear.
    assert excl.get("human_in_the_loop", 0) >= 6
    assert set(excl) <= {
        "human_in_the_loop",
        "website",
        "gitlab",
        "volume",
        "multi_phase",
        "llm_judge",
    }
    assert all(registry.task_metadata("osworld_2", i).others.get("capabilities") for i in ids)


def test_exclude_reason_precedence():
    """First-match-wins order: hitl > website > gitlab > llm_judge > multi_phase > volume.

    The gate config is injected and does not depend on module state or default.yaml/env.
    """
    from lite.gym.envs.osworld_2.main import _exclude_reason

    CLOSED = dict(user_sim_model=None, website_suffix=None, gitlab_ok=False, has_openai_key=False)
    assert _exclude_reason("t", {"t"}, {}, **CLOSED) == "human_in_the_loop"  # hitl via id
    assert (
        _exclude_reason("t", set(), {"user_sim": True}, **CLOSED) == "human_in_the_loop"
    )  # hitl via user_sim dep
    assert (
        _exclude_reason("t", set(), {"website": True, "multi_phase": True}, **CLOSED) == "website"
    )  # website > fidelity
    assert (
        _exclude_reason("t", set(), {"gitlab": True, "llm_judge": True}, **CLOSED) == "gitlab"
    )  # gitlab > llm_judge
    assert (
        _exclude_reason("t", set(), {"llm_judge": True, "volume": True}, **CLOSED) == "llm_judge"
    )  # llm_judge > volume
    assert (
        _exclude_reason("t", set(), {"multi_phase": True, "volume": True}, **CLOSED)
        == "multi_phase"
    )
    assert _exclude_reason("t", set(), {"volume": True}, **CLOSED) == "volume"
    assert _exclude_reason("t", set(), {}, **CLOSED) is None
    # gates OPEN: provisioned service / key present → NOT excluded
    OPEN = dict(
        user_sim_model="gpt-4", website_suffix="web.hku.icu", gitlab_ok=True, has_openai_key=True
    )
    for d in ({"website": True}, {"gitlab": True}, {"llm_judge": True}, {"user_sim": True}):
        assert _exclude_reason("t", set(), d, **OPEN) is None


def test_metadata_exposes_service_dep_flags():
    """Static dep flags are surfaced in others for filtering when true."""
    from lite.gym.registry import registry

    metas = [
        registry.task_metadata("osworld_2", i).others
        for i in registry.task_ids("osworld_2", split="eval")
    ]
    for flag in ("website", "llm_judge", "volume"):
        assert any(o.get(flag) is True for o in metas), f"no task carries {flag}"
        assert all(o.get(flag) in (True, None) for o in metas)  # never present-and-False


def test_service_env_only_carries_set_knobs():
    """_SERVICE_ENV drops unset knobs — no None/empty value can reach the container as an -e var."""
    import lite.gym.envs.osworld_2.main as m

    assert all(v for v in m._SERVICE_ENV.values())  # no None/"" values
    assert (
        "GITLAB_PRIVATE_TOKEN" not in m._SERVICE_ENV
    )  # gitlab null by default → dropped (V2's real var name)
    assert "GUEST_PIP_INDEX_URL" not in m._SERVICE_ENV  # pip_index_url null by default


def test_container_name_disjoint_from_v1_and_lite():
    from lite.gym.envs.osworld_2.container import OSWorldV2ContainerFactory

    f = OSWorldV2ContainerFactory(
        qcow2_path="/x.qcow2", task_class_dir="/tc", assets_path="/assets",
        session_id="s", task_id="001",
    )
    name = f._make_name("abc123")
    assert "-osworld_2-" in name
    assert "-osworld-" not in name
    assert ".osworld-" not in name


def test_container_serves_assets_as_a_file_uri(monkeypatch):
    """Tasks write some asset names URL-encoded; desktop_env decodes only a file:// base."""
    from lite.gym.envs.osworld_2 import container as c

    docker_run = Mock()
    monkeypatch.setattr(c, "allocate_ports", lambda **_: (23000,))
    monkeypatch.setattr(c.subprocess, "run", Mock())  # the factory's pre-reap
    monkeypatch.setattr(c, "docker_run_detached", docker_run)

    container = c.OSWorldV2ContainerFactory(
        qcow2_path="/x.qcow2",
        task_class_dir="/tc",
        assets_path="/assets",
        session_id="s",
        task_id="001",
    ).build()
    for boot_step in ("_register", "_launch_server", "_wait_ready"):
        monkeypatch.setattr(container, boot_step, Mock())
    container._start_locked()

    assert docker_run.call_args.kwargs["env"]["OSWORLD_FILE_BASE_URL"] == "file:///assets"


@pytest.fixture
def website(monkeypatch):
    """Stands in for desktop_env's website module, which the host venv does not have."""
    module = types.ModuleType("desktop_env.controllers.website")
    for parent in ("desktop_env", "desktop_env.controllers"):
        monkeypatch.setitem(sys.modules, parent, types.ModuleType(parent))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


HF_ASSET = "https://huggingface.co/datasets/xlangai/osworld_v2_assets/resolve/main/"


@pytest.fixture
def asset_server(monkeypatch, tmp_path):
    """The in-container server with a small snapshot: one state-named file, one gold file."""
    from lite.gym.envs.osworld_2.docker import server

    (tmp_path / "task_1").mkdir()
    (tmp_path / "task_1/a b.png").write_bytes(b"0123456789")
    (tmp_path / "task_1/gt.json").write_text("{}")
    monkeypatch.setattr(server, "_ASSET_DIR", str(tmp_path))
    monkeypatch.setattr(server, "_served_assets", set())
    return server


def test_local_assets_are_off_by_default():
    assert "GUEST_LOCAL_ASSETS" not in m._SERVICE_ENV


def test_state_rewrite_covers_only_what_the_snapshot_holds(asset_server):
    other = "https://huggingface.co/datasets/someone/else/resolve/main/x.png"
    state = {
        "avatar": HF_ASSET + "task_1/a%20b.png",
        "body": f'<img src="{HF_ASSET}task_1/a%20b.png">',
        "gone": HF_ASSET + "task_1/missing.png",
        "other": other,
    }
    assert asset_server._localize_state([state])[0] == {
        "avatar": "http://localhost:8765/task_1/a%20b.png",
        "body": '<img src="http://localhost:8765/task_1/a%20b.png">',
        "gone": HF_ASSET + "task_1/missing.png",
        "other": other,
    }
    assert asset_server._served_assets == {"task_1/a b.png"}


def test_asset_server_serves_only_files_a_state_named(asset_server):
    from starlette.testclient import TestClient

    asset_server._localize_state({"avatar": HF_ASSET + "task_1/a%20b.png"})
    client = TestClient(asset_server._asset_app)

    assert client.get("/task_1/gt.json").status_code == 404
    assert client.get("/task_1/").status_code == 404
    response = client.get("/task_1/a%20b.png", headers={"Range": "bytes=2-4", "Origin": "https://site"})
    assert (response.status_code, response.content) == (206, b"234")
    assert response.headers["access-control-allow-origin"] == "*"
    assert response.headers["content-disposition"].startswith("attachment")
    # An <img> sends no Origin, and Chrome reuses that cached copy for a later fetch() of the URL.
    cached = client.get("/task_1/a%20b.png")
    assert cached.headers["access-control-allow-origin"] == "*"
    assert client.head("/task_1/a%20b.png").status_code == 200


def test_slicer_url_goes_local_only_when_the_tarball_is_on_disk(asset_server, tmp_path):
    command = ["bash", "-lc", f"SLICER_URL='{asset_server._SLICER_URL}'; wget -qO- \"$SLICER_URL\""]

    assert asset_server._localize_command(command) == command
    assert asset_server._served_assets == set()

    path = asset_server._SLICER_ASSET
    (tmp_path / path).parent.mkdir()
    (tmp_path / path).touch()
    local = f"http://{asset_server._ASSET_GATEWAY}:{asset_server._ASSET_SERVER_PORT}/{path}"
    assert f"SLICER_URL='{local}'" in asset_server._localize_command(command)[2]
    assert asset_server._served_assets == {path}


@pytest.mark.parametrize(("socat", "returncode"), [("exit 1", 1), ("sleep 3", 0)])
def test_asset_forward_fails_unless_socat_stays_up(
    asset_server, monkeypatch, tmp_path, socat, returncode
):
    fake = tmp_path / "socat"
    fake.write_text(f"#!/bin/sh\n{socat}\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")

    # The temp path stands in for the port: pgrep must not find another test's fake socat.
    script = ["bash", "-c", asset_server._ASSET_FORWARD_SCRIPT, "forward", str(tmp_path), "target"]
    assert subprocess.run(script, capture_output=True).returncode == returncode


def test_state_call_starts_the_forward_only_when_a_url_went_local(
    asset_server, website, monkeypatch
):
    website.prepare_stateful_website_urls = prepare = Mock()
    forward = Mock()
    monkeypatch.setattr(asset_server, "_WEBSITE_HOST_SUFFIX", "stack.example")
    monkeypatch.setattr(asset_server, "_run_guest_reset_script", forward)
    monkeypatch.setattr(asset_server, "uvicorn", Mock())
    monkeypatch.setattr(asset_server, "threading", Mock())
    asset_server._serve_local_assets()

    website.prepare_stateful_website_urls("mailhub", {"a": "no asset"}, cache_dir="c")
    forward.assert_not_called()
    prepare.assert_called_with("mailhub", {"a": "no asset"}, cache_dir="c")

    website.prepare_stateful_website_urls("mailhub", {"a": HF_ASSET + "task_1/a%20b.png"})
    forward.assert_called_once()
    prepare.assert_called_with("mailhub", {"a": "http://localhost:8765/task_1/a%20b.png"})


def test_asset_server_starts_without_a_website_deployment(asset_server, monkeypatch):
    """The vendored website module raises on import when no suffix is set."""
    threads = Mock()
    monkeypatch.setitem(sys.modules, "desktop_env.controllers.website", None)
    monkeypatch.setattr(asset_server, "_WEBSITE_HOST_SUFFIX", "")
    monkeypatch.setattr(asset_server, "uvicorn", Mock())
    monkeypatch.setattr(asset_server, "threading", threads)

    asset_server._serve_local_assets()

    threads.Thread.return_value.start.assert_called_once()


def test_instruction_links_get_the_scheme_the_deployment_serves(website, monkeypatch):
    from lite.gym.envs.osworld_2.docker import server

    website.build_website_url = lambda app: f"http://{app}.stack.example"
    monkeypatch.setattr(server, "_WEBSITE_HOST_SUFFIX", "stack.example")
    text = "See `https://stream-view.stack.example/watch/1`, https://stackXexample and https://a.other.example/."

    assert server._links_with_served_scheme(text) == (
        "See `http://stream-view.stack.example/watch/1`, https://stackXexample and https://a.other.example/."
    )


def test_instruction_links_stay_put_without_a_website_deployment(monkeypatch):
    from lite.gym.envs.osworld_2.docker import server

    monkeypatch.setattr(server, "_WEBSITE_HOST_SUFFIX", "")
    assert server._links_with_served_scheme("https://a.b.example/") == "https://a.b.example/"


def test_server_puts_the_snapshot_programs_first_on_path(monkeypatch):
    """Evaluators run ffmpeg and ffprobe in the container, and the image has neither."""
    from lite.gym.envs.osworld_2.docker import server

    serve = Mock()
    monkeypatch.setattr("uvicorn.run", serve)
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.delenv("GUEST_LOCAL_ASSETS", raising=False)

    runpy.run_path(server.__file__, run_name="__main__")

    assert os.environ["PATH"] == "/assets/installers/bin:/usr/bin"
    serve.assert_called_once()


def test_reset_rpc_leaves_the_vm_boot_room_in_the_reset_budget():
    assert m._RESET_RPC_TIMEOUT < m.CFG.make_kwargs["reset_timeout"]


# ---------------------------------------------------------------------------
# code_exec — one whole program per call, run on the guest desktop
# ---------------------------------------------------------------------------
def test_code_exec_is_shared_v1_surface_not_transport_gated():
    """v2 declares the SAME env-owned tool v1 does, and with no ``executable``."""
    assert m.CODE_EXEC_TOOL_NAME == "code_exec"
    assert "code_exec" in m.OsworldTools.get_tool_names()
    assert "code_exec" in m._KNOWN_STANDALONE_TOOL_NAMES
    assert [
        s["function"]["name"] for s in m.resolve_extra_tools(["code_exec"], tools=m.OsworldTools)
    ] == ["code_exec"]


@pytest.mark.asyncio
async def test_code_exec_runs_on_guest_and_returns_its_output(monkeypatch):
    env, calls = _make_env(monkeypatch, extra_tools=["code_exec"])

    def fake_rpc(base, path, body=None, timeout=None):
        calls.append((path, body or {}))
        if path == "/code_exec":
            return {"output": "done\n", "returncode": 0}
        if path == "/screenshot":
            return {"screenshot_b64": _PNG_B64}
        return {"ok": True, "payload": None}

    monkeypatch.setattr(m, "_rpc", fake_rpc)
    result = await env.step([_tc("code_exec", {"code": "print('done')"}, call_id="call_code")])

    assert [p for p, _ in calls] == ["/code_exec", "/screenshot"]
    assert calls[0][1] == {"code": "print('done')", "timeout": CODE_EXEC_TIMEOUT_S}
    assert result.results[0].text == "done"
    assert result.results[0].metadata == {"returncode": 0, "timed_out": False}
    assert result.results[0].error is None
    # A program can drive the GUI, so its own result carries the frame it left
    # behind -- an explicit result never receives the end-of-step observation.
    assert result.results[0].images == [b"screenshot"]
    assert result.info["executed_actions"][0]["call"] == "code_exec.run"


@pytest.mark.asyncio
async def test_code_exec_settles_before_capturing_its_frame(monkeypatch):
    """The frame after a GUI-driving program is taken AFTER the settle delay."""
    env, calls = _make_env(monkeypatch, extra_tools=["code_exec"])
    env._post_action_delay = 2.0
    slept: list[float] = []

    async def fake_sleep(delay):
        # The capture must not have happened yet: settle first, then look.
        assert not any(p == "/screenshot" for p, _ in calls)
        slept.append(delay)

    monkeypatch.setattr(m.asyncio, "sleep", fake_sleep)

    def fake_rpc(base, path, body=None, timeout=None):
        calls.append((path, body or {}))
        if path == "/code_exec":
            return {"output": "", "returncode": 0}
        return {"screenshot_b64": _PNG_B64}

    monkeypatch.setattr(m, "_rpc", fake_rpc)
    result = await env.step([_tc("code_exec", {"code": "print(1)"}, call_id="call_code")])

    assert slept == [2.0]
    assert [p for p, _ in calls] == ["/code_exec", "/screenshot"]
    assert result.results[0].images == [b"screenshot"]


@pytest.mark.asyncio
async def test_code_exec_traceback_is_result_text_not_a_leak(monkeypatch):
    """The traceback is the MODEL's own program failing — text, not an error leak."""
    env, _ = _make_env(monkeypatch, extra_tools=["code_exec"])

    def fake_rpc(base, path, body=None, timeout=None):
        if path == "/code_exec":
            return {"output": "ValueError: boom\n", "returncode": 1}
        return {"screenshot_b64": _PNG_B64}

    monkeypatch.setattr(m, "_rpc", fake_rpc)
    result = await env.step([_tc("code_exec", {"code": "raise ValueError('boom')"}, call_id="c")])
    assert result.results[0].error is None
    assert result.results[0].text == "ValueError: boom\n[exit 1]"


@pytest.mark.asyncio
async def test_code_exec_with_bad_arguments_costs_only_that_call(monkeypatch):
    env, calls = _make_env(monkeypatch, extra_tools=["code_exec"])
    result = await env.step([_tc("code_exec", {"code": ""}, call_id="call_code")])
    assert not any(p == "/code_exec" for p, _ in calls)
    assert result.results[0].metadata == {"is_error": True}
    assert result.results[0].error.startswith(
        "invalid arguments for code_exec: code_exec.arguments.code"
    )


@pytest.mark.asyncio
async def test_code_exec_with_an_unknown_outcome_aborts_the_batch_tail(monkeypatch):
    env, calls = _make_env(monkeypatch, extra_tools=["code_exec"])

    def fake_rpc(base, path, body=None, timeout=None):
        calls.append((path, body or {}))
        if path == "/code_exec":
            raise RuntimeError("osworld_2 server /code_exec → HTTP 500: guest unreachable")
        return {"screenshot_b64": _PNG_B64}

    monkeypatch.setattr(m, "_rpc", fake_rpc)
    result = await env.step(
        [
            _tc("code_exec", {"code": "print(1)"}, call_id="call_code"),
            _tc("click", {"coordinate": [10, 10]}, call_id="call_click"),
        ]
    )
    assert not any(p == "/step" for p, _ in calls)
    assert result.results[0].error.startswith("code_exec failed: the program's result is unknown")
    _assert_no_backend_leaks(result.results[0].error)
    assert result.results[0].images == [b"screenshot"]
    assert "not executed" in result.results[1].error


@pytest.mark.asyncio
async def test_code_exec_on_a_dead_container_raises(monkeypatch):
    env, _ = _make_env(monkeypatch, extra_tools=["code_exec"])

    def dead_backend(base, path, body=None, timeout=None):
        raise ConnectionResetError("osworld_2 server /code_exec lost the connection")

    monkeypatch.setattr(m, "_rpc", dead_backend)
    with pytest.raises(TrueInfraFailure):
        await env.step([_tc("code_exec", {"code": "print(1)"}, call_id="call_code")])
