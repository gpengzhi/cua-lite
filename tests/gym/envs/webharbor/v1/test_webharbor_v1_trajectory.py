"""webharbor.v1 verifier run package (runtime/trajectory.py): capture -> trajectory.json.

Run:
    uv run pytest tests/gym/envs/webharbor/v1/test_webharbor_v1_trajectory.py
"""

from __future__ import annotations

import json

import pytest

from lite.gym.envs.webharbor.v1.runtime.trajectory import (
    AGENT_DONE,
    AGENT_TERMINATE,
    MAX_STEPS,
    Recorder,
    on_origin,
)

SITE = "http://localhost:40001"


def _recorder(tmp_path, typing_action="type"):
    rec = Recorder(
        run_dir=tmp_path / "run",
        port=40001,
        task="Find X",
        task_id="Amazon--5",
        start_url=f"{SITE}/",
        max_steps=50,
        typing_action=typing_action,
    )
    rec.start(url=f"{SITE}/", title="Home", text="welcome", png=b"png0")
    return rec


def test_on_origin_requires_mirror_host_and_port():
    assert on_origin(f"{SITE}/bag", 40001)
    assert on_origin("http://127.0.0.1:40001/", 40001)
    assert not on_origin("http://localhost:40002/", 40001)
    assert not on_origin("https://www.amazon.com/", 40001)
    assert not on_origin("about:blank", 40001)


def test_steps_carry_state_before_and_after_each_action(tmp_path):
    rec = _recorder(tmp_path)
    rec.record(
        name="type",
        arguments={"text": "iphone", "press_enter": True, "call_id": "c1"},
        error=None,
        url=f"{SITE}/s?k=iphone",
        title="Results",
        text="iphone 12 pro",
        png=b"png1",
    )
    rec.record(
        name="goto",
        arguments={"url": f"{SITE}/bag"},
        error=None,
        url=f"{SITE}/bag",
        title="Bag",
        text="1 item $699.00",
        png=b"png2",
    )
    steps = rec.trajectory()["steps"]

    first, second = steps
    assert first["action"] == "type" and first["params"] == {"text": "iphone", "press_enter": True}
    assert first["url"] == f"{SITE}/" and first["observed_text"] == "welcome"
    assert (
        first["url_after"] == f"{SITE}/s?k=iphone"
        and first["observed_text_after"] == "iphone 12 pro"
    )
    assert (first["screenshot_before"], first["screenshot_after"]) == (
        "step_000.png",
        "step_001.png",
    )
    assert first["action_result"] == {
        "success": True,
        "error": None,
        "extracted_content": "Typed 'iphone'",
    }
    assert second["action"] == "navigate" and second["url"] == f"{SITE}/s?k=iphone"
    assert second["observed_text_before"] == "iphone 12 pro"
    assert [s["step"] for s in steps] == [0, 1]


@pytest.mark.parametrize("typing_action", ["type", "input"])
def test_text_entry_is_recorded_under_the_tasks_typing_name(tmp_path, typing_action):
    """A task's own build_trajectory.py names typing ``type`` or ``input``, and
    its verifier reads typed text under that name only: every text-entry action
    takes the task's name."""
    rec = _recorder(tmp_path, typing_action=typing_action)
    for name, arguments in (
        ("type", {"text": "alice.j@test.com"}),
        ("input", {"index": 3, "text": "alice.j@test.com"}),
        ("fill", {"index": 3, "text": "alice.j@test.com"}),
    ):
        rec.record(
            name=name,
            arguments=arguments,
            error=None,
            url=f"{SITE}/login",
            title="Sign in",
            text="",
            png=b"p",
        )
    steps = rec.trajectory()["steps"]
    assert [s["action"] for s in steps] == [typing_action] * 3
    assert {s["params"]["text"] for s in steps} == {"alice.j@test.com"}
    assert {s["action_result"]["extracted_content"] for s in steps} == {"Typed 'alice.j@test.com'"}


def test_failed_action_keeps_error_and_maps_key_to_press(tmp_path):
    rec = _recorder(tmp_path)
    rec.record(
        name="key",
        arguments={"keys": [""]},
        error="no element",
        url=f"{SITE}/",
        title="Home",
        text="welcome",
        png=b"png1",
    )
    step = rec.trajectory()["steps"][0]
    assert step["action"] == "press"
    assert step["action_result"] == {
        "success": False,
        "error": "no element",
        "extracted_content": "",
    }


def test_answer_appends_done_step_and_terminates_agent_done(tmp_path):
    rec = _recorder(tmp_path)
    rec.record(
        name="click",
        arguments={"coordinate": [1, 2]},
        error=None,
        url=f"{SITE}/bag",
        title="Bag",
        text="iPhone 12 Pro 128GB $699.00",
        png=b"png1",
    )
    rec.finish(answer="Added the blue iPhone 12 Pro 128GB.", terminated=True)
    traj = rec.trajectory()
    done = traj["steps"][-1]
    assert done["action"] == "done" and done["step"] == 1
    assert done["params"] == {"text": "Added the blue iPhone 12 Pro 128GB.", "success": True}
    assert done["url"] == done["url_after"] == f"{SITE}/bag"
    assert done["observed_text"] == "iPhone 12 Pro 128GB $699.00"
    assert done["screenshot_before"] == done["screenshot_after"] == "step_001.png"
    assert traj["terminated"] is True and traj["termination_reason"] == AGENT_DONE
    assert (
        traj["final_answer"] == "Added the blue iPhone 12 Pro 128GB."
        and traj["success_self_report"] is True
    )
    assert (
        traj["task_id"] == "Amazon--5"
        and traj["task"] == "Find X"
        and traj["final_url"] == f"{SITE}/bag"
    )


def test_terminate_without_answer_and_running_out_of_steps(tmp_path):
    rec = _recorder(tmp_path)
    assert rec.trajectory()["termination_reason"] == MAX_STEPS
    assert rec.trajectory()["terminated"] is False
    rec.finish(answer=None, terminated=True)
    traj = rec.trajectory()
    assert traj["termination_reason"] == AGENT_TERMINATE and traj["terminated"] is True
    assert traj["final_answer"] == "" and all(s.get("action") != "done" for s in traj["steps"])


def test_off_origin_steps_are_dropped_and_titles_forward_filled(tmp_path):
    rec = _recorder(tmp_path)
    rec.record(
        name="click", arguments={}, error=None, url=f"{SITE}/a", title="", text="a", png=b"p1"
    )
    rec.record(
        name="click", arguments={}, error=None, url="about:blank", title="", text="", png=b"p2"
    )
    rec.record(
        name="click", arguments={}, error=None, url=f"{SITE}/b", title="B", text="b", png=b"p3"
    )
    steps = rec.trajectory()["steps"]
    # The third click was taken FROM about:blank: off-origin, dropped.
    assert [s["url"] for s in steps] == [f"{SITE}/", f"{SITE}/a"]
    assert [s["step"] for s in steps] == [0, 1]
    # /a had no title: it inherits the last known one.
    assert [s["title"] for s in steps] == ["Home", "Home"]


def test_no_on_origin_step_falls_back_to_start_url_with_the_reset_screenshot(tmp_path):
    """Like upstream's placeholder, the fallback step carries screenshots:
    verifiers' screenshot checks fail any step without them."""
    rec = Recorder(
        run_dir=tmp_path / "run",
        port=40001,
        task="t",
        task_id="X--0",
        start_url=f"{SITE}/",
        max_steps=5,
        typing_action="type",
    )
    rec.start(url="about:blank", title="", text="", png=None)
    rec.record(
        name="wait", arguments={}, error=None, url="about:blank", title="", text="", png=None
    )
    assert rec.trajectory()["steps"] == [
        {
            "url": f"{SITE}/",
            "params": {},
            "screenshot_before": "step_000.png",
            "screenshot_after": "step_000.png",
            "step": 0,
        }
    ]


def test_write_emits_trajectory_screenshots_and_browser_state(tmp_path):
    rec = _recorder(tmp_path)
    rec.record(
        name="scroll",
        arguments={"direction": "down"},
        error=None,
        url=f"{SITE}/",
        title="Home",
        text="more",
        png=b"png1",
    )
    cookies = [{"name": "session", "value": "eyJ1c2VyIjoxfQ.sig", "domain": "localhost"}]
    summary = rec.write(cookies=cookies)
    run_dir = tmp_path / "run"
    assert summary == {
        "run_dir": str(run_dir),
        "steps": 1,
        "termination_reason": MAX_STEPS,
        "answer_chars": 0,
    }
    assert json.loads((run_dir / "trajectory.json").read_text())["steps"][0]["action"] == "scroll"
    assert (run_dir / "screenshots" / "step_000.png").read_bytes() == b"png0"
    assert (run_dir / "screenshots" / "step_001.png").read_bytes() == b"png1"
    # The shape cvs verifiers read the signed session from.
    assert json.loads((run_dir / "browser-state.json").read_text()) == {"cookies": cookies}


def test_refresh_adopts_settled_state_for_final_fields(tmp_path):
    """The end-of-turn refresh replaces the pre-settle state the per-action
    capture read: the latest step's after-state and screenshot,
    final_url/final_observed_text and the next step's before-state all describe
    the settled page."""
    rec = _recorder(tmp_path)
    rec.record(
        name="click",
        arguments={},
        error=None,
        url=f"{SITE}/a",
        title="A",
        text="pre-settle",
        png=b"p1",
    )
    rec.refresh(
        url=f"{SITE}/a?loaded", title="A settled", text="settled content", png=b"p1 settled"
    )
    traj = rec.trajectory()
    assert traj["final_url"] == f"{SITE}/a?loaded"
    assert traj["final_observed_text"] == "settled content"
    click = traj["steps"][-1]
    assert click["url_after"] == f"{SITE}/a?loaded"
    assert click["observed_text_after"] == "settled content"
    shot = tmp_path / "run" / "screenshots" / click["screenshot_after"]
    assert shot.read_bytes() == b"p1 settled"
    # 下一个 step 的 before 状态也用沉降后的值
    rec.record(
        name="click",
        arguments={},
        error=None,
        url=f"{SITE}/b",
        title="B",
        text="b",
        png=b"p2",
    )
    steps = rec.trajectory()["steps"]
    assert steps[-1]["url"] == f"{SITE}/a?loaded"
    assert steps[-1]["observed_text"] == "settled content"
