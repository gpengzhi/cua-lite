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
    assert done["screenshot_before"] == "step_001.png"
    assert done["screenshot_after"] == "step_002.png"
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


def test_done_step_carries_a_successful_action_result(tmp_path):
    """y-combinator's and phet's run-package gates require
    action_result.success on EVERY step, the done step included; drugs-com
    checks every step but the done one."""
    rec = _recorder(tmp_path)
    rec.record(
        name="click", arguments={}, error=None, url=f"{SITE}/a", title="A", text="a", png=b"p1"
    )
    rec.finish(answer="done", terminated=True)
    done = rec.trajectory()["steps"][-1]
    assert done["action_result"] == {"success": True, "error": None, "extracted_content": ""}


def test_steps_carry_page_text_of_the_page_they_acted_on(tmp_path):
    """irs-refund's grader reads the observed page text from step.page_text
    only (without the key it looks for page_NNN.txt sidecars); the other
    page_text readers fall back to observed_text, which it copies."""
    rec = _recorder(tmp_path)
    rec.record(
        name="click", arguments={}, error=None, url=f"{SITE}/a", title="A", text="a text", png=b"p1"
    )
    rec.finish(answer="done", terminated=True)
    steps = rec.trajectory()["steps"]
    assert steps[0]["page_text"] == "welcome"  # the home page before the click
    assert steps[1]["page_text"] == "a text"  # the done step: the settled page


def test_off_mirror_landing_keeps_its_step_but_clamps_url_after(tmp_path):
    """A click can leave the mirror (the sidecar's guard only stops goto);
    the contract-engine sites check the origin of every url field, so the kept
    step reports the page it started from. The return click started off the
    mirror and is dropped like any off-origin step."""
    rec = _recorder(tmp_path)
    rec.record(
        name="click",
        arguments={},
        error=None,
        url="https://arxiv.org/html/1",
        title="",
        text="",
        png=b"off",
    )
    rec.record(
        name="click", arguments={}, error=None, url=f"{SITE}/b", title="B", text="b", png=b"p2"
    )
    rec.finish(answer="back home", terminated=True)
    traj = rec.trajectory()
    assert [s["url"] for s in traj["steps"]] == [f"{SITE}/", f"{SITE}/b"]
    assert traj["steps"][0]["url_after"] == f"{SITE}/"  # clamped from arxiv.org
    assert traj["final_url"] == f"{SITE}/b"


def test_finishing_off_mirror_falls_back_to_the_last_mirror_page(tmp_path):
    """arxiv's gate requires every step's url on the loopback, the done step's
    included: an episode that ends off the mirror reports its last mirror page
    as final_url (and the done step built from it), not the browser's URL."""
    rec = _recorder(tmp_path)
    rec.record(
        name="click", arguments={}, error=None, url=f"{SITE}/a", title="A", text="a", png=b"p1"
    )
    rec.record(
        name="click",
        arguments={},
        error=None,
        url="https://arxiv.org/html/1",
        title="",
        text="",
        png=b"off",
    )
    rec.finish(answer="answered off-site", terminated=True)
    traj = rec.trajectory()
    assert traj["final_url"] == f"{SITE}/a"
    assert [s["url"] for s in traj["steps"]] == [f"{SITE}/", f"{SITE}/a", f"{SITE}/a"]
    assert all(s["url_after"] == f"{SITE}/a" for s in traj["steps"])


def test_screenshot_refs_at_root_prefixes_refs_and_keeps_files_under_screenshots(
    tmp_path,
):
    """craigslist's grader resolves refs against the run-dir ROOT
    (run/<value>); every other site requires the bare name. The files,
    the done step's materialized after-shot included, stay under
    screenshots/."""
    rec = Recorder(
        run_dir=tmp_path / "run",
        port=40001,
        task="t",
        task_id="Craigslist--3",
        start_url=f"{SITE}/",
        max_steps=5,
        typing_action="type",
        screenshot_refs_at_root=True,
    )
    rec.start(url=f"{SITE}/", title="Home", text="home", png=b"png0")
    rec.record(
        name="click", arguments={}, error=None, url=f"{SITE}/a", title="A", text="a", png=b"p1"
    )
    rec.finish(answer="done", terminated=True)
    rec.write(cookies=[])
    traj = json.loads((tmp_path / "run" / "trajectory.json").read_text())
    refs = [s[field] for s in traj["steps"] for field in ("screenshot_before", "screenshot_after")]
    assert refs == [f"screenshots/step_00{i}.png" for i in (0, 1, 1, 2)]
    assert all((tmp_path / "run" / ref).is_file() for ref in refs)
    assert (tmp_path / "run" / refs[-1]).read_bytes() == b"p1"  # the done after-shot


def test_unique_screenshot_names_give_every_step_its_own_copies(tmp_path):
    """phet's gate requires the before/after names of ALL steps to be
    pairwise unique (drugs-com's continuity wants them chained, hence the
    per-site flag): write() gives every step its own copies of its two
    states, named the way phet's own builder names them."""
    rec = Recorder(
        run_dir=tmp_path / "run",
        port=40001,
        task="t",
        task_id="PhET Interactive Simulations--1",
        start_url=f"{SITE}/",
        max_steps=5,
        typing_action="type",
        unique_screenshot_names=True,
    )
    rec.start(url=f"{SITE}/", title="Home", text="home", png=b"png0")
    rec.record(
        name="click", arguments={}, error=None, url=f"{SITE}/a", title="A", text="a", png=b"p1"
    )
    rec.finish(answer="done", terminated=True)
    rec.write(cookies=[])
    traj = json.loads((tmp_path / "run" / "trajectory.json").read_text())
    shots = tmp_path / "run" / "screenshots"
    click, done = traj["steps"]
    assert (click["screenshot_before"], click["screenshot_after"]) == (
        "step_000_before.png",
        "step_000_after.png",
    )
    assert (done["screenshot_before"], done["screenshot_after"]) == (
        "step_001_before.png",
        "step_001_after.png",
    )
    assert (shots / click["screenshot_before"]).read_bytes() == b"png0"
    # The click's after, the done step's before and its materialized after all
    # carry the settled page's frame.
    assert (shots / click["screenshot_after"]).read_bytes() == b"p1"
    assert (shots / done["screenshot_before"]).read_bytes() == b"p1"
    assert (shots / done["screenshot_after"]).read_bytes() == b"p1"
    # The per-state files stay for the verifiers that walk screenshots/.
    assert (shots / "step_000.png").read_bytes() == b"png0"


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
            "url_before": f"{SITE}/",
            "params": {},
            "screenshot_before": "step_000.png",
            "screenshot_after": "step_000.png",
            "page_text": "",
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


def test_trajectory_carries_run_kind_and_per_step_url_before(tmp_path):
    """Upstream's run-package contract: a non-empty run_kind label and, on every
    step, url_before beside url/url_after (phet's run-package gate requires all
    three loopback; the contract-engine sites check their origin)."""
    rec = _recorder(tmp_path)
    rec.record(
        name="click", arguments={}, error=None, url=f"{SITE}/a", title="A", text="a", png=b"p1"
    )
    rec.finish(answer="done", terminated=True)
    traj = rec.trajectory()
    assert traj["run_kind"] == "browser"
    steps = traj["steps"]
    assert [s["url_before"] for s in steps] == [s["url"] for s in steps]
    assert steps[0]["url_before"] == f"{SITE}/"


def test_capture_downloads_moves_files_into_the_run_package(tmp_path):
    """Chromium leaves downloads in the instance's private dir, which dies with
    the browser; the run package carries the finished files (a .crdownload in
    flight is skipped) for the verifiers that check them."""
    rec = _recorder(tmp_path)
    dl = tmp_path / "chromium-downloads"
    dl.mkdir()
    (dl / "citation.bib").write_text("@article{x}")
    (dl / "growing.crdownload").write_bytes(b"\x00")
    assert rec.capture_downloads(dl) == ["citation.bib"]
    assert (tmp_path / "run" / "downloads" / "citation.bib").read_text() == "@article{x}"
    assert not (tmp_path / "run" / "downloads" / "growing.crdownload").exists()
    # No directory (a fresh instance's dir): nothing copied.
    assert rec.capture_downloads(tmp_path / "no-such-dir") == []


def test_done_step_closes_with_one_more_screenshot_state(tmp_path):
    """drugs-com's screenshot_sequence demands continuity AND
    len(unique_names) == len(steps) + 1: the done step must introduce the
    post-answer capture as a NEW state, which write() materializes from the
    settled last frame."""
    rec = _recorder(tmp_path)
    rec.record(
        name="click", arguments={}, error=None, url=f"{SITE}/a", title="A", text="a", png=b"p1"
    )
    rec.finish(answer="done", terminated=True)
    rec.write(cookies=[])
    traj = json.loads((tmp_path / "run" / "trajectory.json").read_text())
    steps = traj["steps"]
    names = {n for s in steps for n in (s["screenshot_before"], s["screenshot_after"])}
    assert len(names) == len(steps) + 1
    assert all(
        steps[i - 1]["screenshot_after"] == steps[i]["screenshot_before"]
        for i in range(1, len(steps))
    )
    final_shot = tmp_path / "run" / "screenshots" / steps[-1]["screenshot_after"]
    assert final_shot.read_bytes() == b"p1"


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


def test_action_vocabulary_drops_wait_and_rewrites_the_navigation_it_caused(tmp_path):
    """drugs-com's browser_action_protocol accepts only the browser-use-style
    vocabulary its own builder projects onto: a wait that left the URL
    unchanged is dropped, its after-state folding into the previous step's, a
    press that moved the page is recorded as the navigate it caused, and input
    steps stay."""
    rec = Recorder(
        run_dir=tmp_path / "run",
        port=40001,
        task="t",
        task_id="Drugs.com--10",
        start_url=f"{SITE}/",
        max_steps=5,
        typing_action="input",
        action_vocabulary=["click", "input", "scroll", "navigate", "go_back", "done"],
    )
    rec.start(url=f"{SITE}/", title="Home", text="home", png=b"png0")
    rec.record(
        name="click",
        arguments={},
        error=None,
        url=f"{SITE}/search",
        title="Search",
        text="search box",
        png=b"png1",
    )
    rec.record(
        name="type",
        arguments={"text": "ibuprofen"},
        error=None,
        url=f"{SITE}/search",
        title="Search",
        text="",
        png=b"png2",
    )
    rec.record(
        name="key",
        arguments={"keys": ["ENTER"]},
        error=None,
        url=f"{SITE}/search?q=ibuprofen",
        title="Results",
        text="results",
        png=b"png3",
    )
    rec.record(
        name="wait",
        arguments={"duration": 1.0},
        error=None,
        url=f"{SITE}/search?q=ibuprofen",
        title="Results",
        text="settled results",
        png=b"png4",
    )
    rec.finish(answer="The dosage is X", terminated=True)
    rec.write(cookies=[])
    traj = json.loads((tmp_path / "run" / "trajectory.json").read_text())
    steps = traj["steps"]
    assert [s["action"] for s in steps] == ["click", "input", "navigate", "done"]
    navigate = steps[2]
    assert navigate["params"] == {"url": f"{SITE}/search?q=ibuprofen"}
    assert navigate["url_after"] == f"{SITE}/search?q=ibuprofen"
    # screenshot_sequence over the surviving steps: continuity + one more state.
    names = [s[f] for s in steps for f in ("screenshot_before", "screenshot_after")]
    assert len(set(names)) == len(steps) + 1
    assert all(
        steps[i - 1]["screenshot_after"] == steps[i]["screenshot_before"]
        for i in range(1, len(steps))
    )
    # The dropped wait's after-state is the navigate's (like refresh() folds a
    # turn's settle), so the chain keeps the settled frame and text: the done
    # step starts from it, and its materialized after-shot repeats it.
    assert navigate["observed_text_after"] == "settled results"
    shots = tmp_path / "run" / "screenshots"
    assert navigate["screenshot_after"] == steps[-1]["screenshot_before"] == "step_004.png"
    assert (shots / steps[-1]["screenshot_after"]).read_bytes() == b"png4"
    # The press's unsettled frame stays on disk, unreferenced.
    assert (shots / "step_003.png").read_bytes() == b"png3"


def test_action_vocabulary_records_a_settling_wait_as_the_navigation(tmp_path):
    """A wait during whose settle the page moved (refresh adopts the settled
    URL as the step's after-state) is the navigation it caused, not a dropped
    no-op — the case every drugs-com turn with a trailing wait hits."""
    rec = Recorder(
        run_dir=tmp_path / "run",
        port=40001,
        task="t",
        task_id="Drugs.com--10",
        start_url=f"{SITE}/",
        max_steps=5,
        typing_action="input",
        action_vocabulary=["click", "input", "scroll", "navigate", "go_back", "done"],
    )
    rec.start(url=f"{SITE}/search", title="Search", text="box", png=b"png0")
    rec.record(
        name="wait",
        arguments={"duration": 1.0},
        error=None,
        url=f"{SITE}/search",
        title="Search",
        text="loading",
        png=b"png1",
    )
    rec.refresh(
        url=f"{SITE}/search?q=ibuprofen", title="Results", text="results", png=b"png1 settled"
    )
    rec.finish(answer="The dosage is X", terminated=True)
    steps = rec.trajectory()["steps"]
    assert [s["action"] for s in steps] == ["navigate", "done"]
    assert steps[0]["params"] == {"url": f"{SITE}/search?q=ibuprofen"}
    assert steps[0]["url_after"] == f"{SITE}/search?q=ibuprofen"
