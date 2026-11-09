"""Offline tests for the ``webarena_verified.history`` protocol."""

from __future__ import annotations

from lite.agents.core.protocol import ProtocolRegistry
from lite.agents.extensions.webarena_verified.protocol import (
    OBS_STUB,
    WebArenaVerifiedHistoryProtocol,
)
from lite.core.tools.results import project_tool_result_text

TASK = "## Task Input\nFind the cheapest candle.\n\n## How to submit\nCall response."


def _obs(step: int, body: str = "page text") -> str:
    return (
        f"Step {step}/30\nOpen tabs: 0: http://localhost:8772/p{step}\n\n"
        f"URL: http://localhost:8772/p{step}\nTitle: Page {step}\n\n"
        f"Interactive elements:\n[0] a name=\"Home\"\n\nVisible page text (truncated):\n{body}"
    )


def _image() -> dict:
    return {"type": "image", "index": 0}


def _traj(steps: int, *, error_at: int | None = None) -> list[dict]:
    """System, task + Step 1 observation, then one assistant/tool pair per step."""
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": "## Action Protocol"}]},
        {"role": "user", "content": [{"type": "text", "text": f"{TASK}\n\n{_obs(1)}"}, _image()]},
    ]
    for i in range(1, steps + 1):
        call_id = f"call_{i}"
        msgs.append({
            "role": "assistant",
            "content": [],
            "tool_calls": [{"id": call_id, "name": "click", "arguments": {"target": i}}],
        })
        text = _obs(i + 1)
        if error_at == i:
            text = project_tool_result_text(text, "TimeoutError: Timeout 5000ms exceeded.")
        msgs.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": [{"type": "text", "text": text}, _image()],
        })
    return msgs


def _text(msg: dict) -> str:
    return "".join(p["text"] for p in msg["content"] if p.get("type") == "text")


def _n_images(msgs: list[dict]) -> int:
    return sum(1 for m in msgs for p in m.get("content") or [] if p.get("type") == "image")


def test_registered_under_its_key():
    assert ProtocolRegistry.contains("webarena_verified.history")


def test_keeps_every_step_and_only_the_newest_image():
    msgs = _traj(5)
    out = WebArenaVerifiedHistoryProtocol().process_messages(msgs)
    assert [m["role"] for m in out] == [m["role"] for m in msgs]
    assert _n_images(out) == 1
    assert any(p.get("type") == "image" for p in out[-1]["content"])


def test_collapses_observations_older_than_keep_full_obs():
    out = WebArenaVerifiedHistoryProtocol(keep_full_obs=3).process_messages(_traj(5))
    obs = [m for m in out if "Step " in _text(m)]
    assert len(obs) == 6
    for m in obs[:3]:
        assert OBS_STUB in _text(m) and "Interactive elements" not in _text(m)
    for m in obs[3:]:
        assert OBS_STUB not in _text(m) and "Interactive elements" in _text(m)

    # The collapsed first message keeps the task and the observation header.
    first = _text(obs[0])
    assert first.startswith(TASK)
    header = "Step 1/30\nOpen tabs: 0: http://localhost:8772/p1\nURL: http://localhost:8772/p1"
    assert header in first
    assert "Title: Page 1" in first


def test_collapsed_observation_keeps_its_error():
    out = WebArenaVerifiedHistoryProtocol(keep_full_obs=1).process_messages(_traj(4, error_at=1))
    collapsed = _text(out[3])
    assert OBS_STUB in collapsed
    error = "## Error from previous action:\nTimeoutError: Timeout 5000ms exceeded."
    assert collapsed.endswith(error)


def _pad_bodies(msgs: list[dict], n: int) -> None:
    for m in msgs[1:]:
        for p in m.get("content") or []:
            if p.get("type") == "text":
                p["text"] += " x" * n


def test_budget_first_shrinks_the_full_observations():
    msgs = _traj(6)
    _pad_bodies(msgs, 3000)  # ~2k tokens per full observation, gone once collapsed
    proto = WebArenaVerifiedHistoryProtocol(keep_full_obs=3, context_budget_tokens=4500)
    out = proto.process_messages(msgs)
    assert len(out) == len(msgs)  # collapsing was enough: no step dropped
    full = [m for m in out if "Step " in _text(m) and OBS_STUB not in _text(m)]
    assert full == [out[-1]]


def test_budget_then_drops_the_oldest_steps_keeping_pairs():
    msgs = _traj(6)
    for m in msgs:  # long tool-call arguments survive collapsing
        for call in m.get("tool_calls") or []:
            call["arguments"]["text"] = "y" * 9000
    proto = WebArenaVerifiedHistoryProtocol(keep_full_obs=3, context_budget_tokens=6000)
    out = proto.process_messages(msgs)

    assert len(out) < len(msgs)
    assert _text(out[1]).startswith(TASK)
    assert OBS_STUB not in _text(out[-1])
    for i, m in enumerate(out):
        if m["role"] == "tool":
            assert out[i - 1]["role"] == "assistant"
            assert out[i - 1]["tool_calls"][0]["id"] == m["tool_call_id"]


def test_does_not_mutate_the_input():
    msgs = _traj(5)
    before = repr(msgs)
    WebArenaVerifiedHistoryProtocol().process_messages(msgs)
    assert repr(msgs) == before


def test_past_turns_replay_without_reasoning():
    msgs = _traj(3)
    for m in msgs:
        if m["role"] == "assistant":
            m["reasoning_content"] = "long thoughts"
            m["raw_response"] = {"adapter_key": "k", "text": "<think>long thoughts</think>"}
            m["content"] = [{"type": "inline_reasoning", "text": "long thoughts"}]

    out = WebArenaVerifiedHistoryProtocol().process_messages(msgs)

    for m in out:
        if m["role"] == "assistant":
            assert not {"reasoning_content", "raw_response"} & set(m)
            assert m["content"] == []
            assert m["tool_calls"]


def test_nothing_collapses_while_observations_fit_in_keep():
    for steps in range(0, 3):  # 1, 2 and 3 observations with keep_full_obs=3
        out = WebArenaVerifiedHistoryProtocol(keep_full_obs=3).process_messages(_traj(steps))
        assert not any(OBS_STUB in _text(m) for m in out)


def test_latest_observation_without_image_keeps_no_older_frame():
    msgs = _traj(3)
    msgs[-1]["content"] = [p for p in msgs[-1]["content"] if p.get("type") != "image"]
    assert _n_images(WebArenaVerifiedHistoryProtocol().process_messages(msgs)) == 0


def test_an_error_only_result_keeps_the_newest_observation_frame():
    # [click, invalid call]: the click result carries the observation and its frame,
    # the invalid call an error with neither.
    msgs = _traj(3)
    msgs[-2]["tool_calls"].append({"id": "call_x", "name": "computer_use", "arguments": {}})
    error_only = project_tool_result_text(None, "computer_use is not available")
    msgs.append({
        "role": "tool",
        "tool_call_id": "call_x",
        "content": [{"type": "text", "text": error_only}],
    })
    out = WebArenaVerifiedHistoryProtocol().process_messages(msgs)
    assert _n_images(out) == 1
    assert any(p.get("type") == "image" for p in out[-2]["content"])


def test_an_assistant_quoting_a_page_does_not_take_the_frame():
    # The model quotes an observation header, then its only call fails error-only.
    msgs = _traj(3)
    msgs[-2]["content"] = [{"type": "text", "text": "Earlier I saw:\n" + _obs(4)}]
    msgs[-1]["content"] = [
        {"type": "text", "text": project_tool_result_text(None, "click is not available")}
    ]
    out = WebArenaVerifiedHistoryProtocol().process_messages(msgs)
    assert _n_images(out) == 1
    assert any(p.get("type") == "image" for p in out[-3]["content"])


def test_without_page_observations_the_newest_result_keeps_its_frame():
    # Not the dom wire format (e.g. screenshot-only results): still one frame.
    msgs = _traj(3)
    for m in msgs[1:]:
        for p in m.get("content") or []:
            if p.get("type") == "text":
                p["text"] = "Clicked."
    out = WebArenaVerifiedHistoryProtocol().process_messages(msgs)
    assert _n_images(out) == 1
    assert any(p.get("type") == "image" for p in out[-1]["content"])
