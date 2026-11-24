"""webharbor.v1 browser sidecar (runtime/browser_server.py): one turn's frame
contract, its settled-state capture and the run package it finalizes.

The wrapped WebVoyager ``server`` module is baked into the browser image, so a
stand-in exposing the slice browser_server drives is installed under that name.

Run:
    uv run pytest tests/gym/envs/webharbor/v1/test_webharbor_v1_browser_server.py
"""

from __future__ import annotations

import base64
import importlib.util
import json
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest

from lite.gym.envs.webharbor.v1.runtime import trajectory

SITE_PORT = 40001
SITE = f"http://localhost:{SITE_PORT}"
IID = "inst-1"
BROWSER_SERVER = Path(trajectory.__file__).with_name("browser_server.py")


def _b64(label: str) -> str:
    return base64.b64encode(label.encode()).decode()


class _Driver:
    """The page as browser_server reads it off Selenium. An action may leave a
    change ``pending`` (an XHR re-render, client-side routing) that lands during
    the settle delay."""

    def __init__(self) -> None:
        self.path, self.text = "/", "home"
        self.pending: tuple[str, str] | None = None
        self.cookies: list[dict[str, Any]] = []

    @property
    def current_url(self) -> str:
        return SITE + self.path

    @property
    def title(self) -> str:
        return self.path

    def execute_script(self, _js: str) -> str:
        return self.text

    def get_cookies(self) -> list[dict[str, Any]]:
        return self.cookies

    def settle(self) -> None:
        if self.pending is not None:
            (self.path, self.text), self.pending = self.pending, None


class _Instance:
    """The per-episode browser instance fields browser_server touches."""

    def __init__(self, download_dir: Path) -> None:
        self.driver = _Driver()
        self.lock = threading.Lock()
        self.last_active = 0.0
        self.answer: str | None = None
        self.step_count = 0
        self.max_steps = 50
        self.download_dir = download_dir


def _frame(kind: str, inst: _Instance) -> str:
    """A frame labelled with what it shows: ``frame`` (plain) or ``obs``."""
    return _b64(f"{kind} {inst.driver.path} {inst.driver.text}")


def _execute_action(inst: _Instance, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """``fail`` misses like a vanished element; a ``to`` action (a click) shows
    ``to``/``text`` at once and ``settles`` lands during the settle delay; any
    other action (typing) leaves the page as it is."""
    if args.get("fail"):
        raise ValueError("no element at the point")
    if "to" in args:
        inst.driver.path, inst.driver.text = args["to"], args["text"]
        inst.driver.pending = args.get("settles")
    return {"call": name, "args": args}


def _stand_in_server(inst: _Instance) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        _instances={IID: inst},
        _instances_lock=threading.Lock(),
        _MODEL_ACTION_ERROR_TYPES=(ValueError,),
        _ACTION_ERROR_TYPES=(ValueError,),
        _POST_ACTION_DELAY_S=0.5,
        _coerce_cursor_bool=lambda value, *, default: default,
        _coerce_bounded_seconds=lambda value, *, label: float(value),
        _read_flat_action=lambda action: (action["name"], action["arguments"]),
        _execute_action=_execute_action,
        _capture_frame_b64=lambda inst, *, cursor: _frame("frame", inst),
        _screenshot_observation=lambda inst, *, cursor: {
            "screenshot_b64": _frame("obs", inst),
            "web_text": "",
            "url": inst.driver.current_url,
            "title": inst.driver.title,
        },
        _download_delta=lambda inst: [],
        _reset_sync=lambda body: {"instance_id": IID, "screenshot_b64": _frame("obs", inst)},
        _close_instance=lambda iid: True,
    )


@pytest.fixture()
def sidecar(tmp_path, monkeypatch):
    """browser_server mid-episode on the home page, its settle delay landing
    whatever the turn's last action left pending."""
    inst = _Instance(tmp_path / "chromium-downloads")  # left nonexistent: no downloads
    monkeypatch.setenv("WH_PORT", str(SITE_PORT))
    monkeypatch.setenv("WH_RUN_DIR", str(tmp_path / "run"))  # /reset clears it
    monkeypatch.setenv("WEBVOYAGER_SERVER_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "path", list(sys.path))  # it prepends the server dir
    monkeypatch.setitem(sys.modules, "server", _stand_in_server(inst))
    monkeypatch.setitem(sys.modules, "trajectory", trajectory)
    spec = importlib.util.spec_from_file_location("webharbor_v1_browser_server", BROWSER_SERVER)
    bs = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, bs)
    spec.loader.exec_module(bs)
    settle_on_sleep = types.SimpleNamespace(
        sleep=lambda _seconds: inst.driver.settle(), monotonic=time.monotonic
    )
    monkeypatch.setattr(bs, "time", settle_on_sleep)
    recorder = trajectory.Recorder(
        run_dir=tmp_path / "run",
        port=SITE_PORT,
        task="Add the item to the cart",
        task_id="amazon--5",
        start_url=f"{SITE}/",
        max_steps=50,
        typing_action="type",
    )
    recorder.start(url=f"{SITE}/", title="/", text="home", png=b"frame / home")
    bs._episode.update(iid=IID, recorder=recorder, last_frame_b64=_b64("frame / home"))
    return bs, recorder


def _turn(bs: types.ModuleType, actions: list[dict[str, Any]]) -> list[str]:
    """Run one ``/step`` turn; the labels of the frames it returned, in order."""
    resp = bs.step(
        {"instance_id": IID, "actions": actions, "step_count": 1, "post_action_delay": 0.5}
    )
    return [base64.b64decode(frame).decode() for frame in resp["screenshots_b64"]]


def _click(to: str, text: str, settles: tuple[str, str] | None = None) -> dict[str, Any]:
    return {"name": "click", "arguments": {"to": to, "text": text, "settles": settles}}


FAILED_CLICK = {"name": "click", "arguments": {"fail": True}}
OFF_SITE_GOTO = {"name": "goto", "arguments": {"url": "https://example.com/"}}
RESPONSE = {"name": "response", "arguments": {"text": "done"}}


@pytest.mark.parametrize(
    ("actions", "frames"),
    [
        pytest.param(
            [FAILED_CLICK, OFF_SITE_GOTO],
            ["frame / home", "obs / home"],
            id="all-failed",
        ),
        pytest.param(
            [_click("/a", "a"), FAILED_CLICK],
            ["frame /a a", "obs /a a"],
            id="executed-then-failed",
        ),
        pytest.param(
            [FAILED_CLICK, RESPONSE],
            ["frame / home", "obs / home"],
            id="finish",
        ),
    ],
)
def test_turn_returns_one_frame_per_processed_slot(sidecar, actions, frames):
    """The host pairs frames to sent slots one-for-one and shows the model the
    last one, so the observation takes the last slot (a finish action's own slot
    included) instead of trailing as an extra frame the host would drop."""
    bs, _recorder = sidecar
    assert _turn(bs, actions) == frames


def test_settled_page_reaches_the_latest_step_and_its_screenshot(sidecar):
    """What lands during the settle delay becomes the latest step's after-state,
    replacing the moment right after the click; its screenshot is the turn's
    observation frame, the one the model is shown."""
    bs, recorder = sidecar
    frames = _turn(bs, [_click("/cart", "loading", settles=("/cart?added=1", "Added to cart"))])
    assert frames == ["obs /cart?added=1 Added to cart"]
    step = recorder.steps[-1]
    assert step["url_after"] == f"{SITE}/cart?added=1"
    assert step["observed_text_after"] == "Added to cart"
    shot = recorder.run_dir / "screenshots" / step["screenshot_after"]
    assert shot.read_bytes() == b"obs /cart?added=1 Added to cart"
    assert recorder.current_url == f"{SITE}/cart?added=1"


def test_turn_that_records_nothing_leaves_the_last_step_alone(sidecar):
    """A turn whose calls never reach the browser does not re-read the page into
    the previous turn's step: a toast that has faded since stays recorded there."""
    bs, recorder = sidecar
    _turn(bs, [_click("/cart", "loading", settles=("/cart?added=1", "Added to cart"))])
    bs.wv._instances[IID].driver.pending = ("/cart?added=1", "cart")  # the toast fades
    _turn(bs, [OFF_SITE_GOTO])
    step = recorder.steps[-1]
    assert step["observed_text_after"] == "Added to cart"
    shot = recorder.run_dir / "screenshots" / step["screenshot_after"]
    assert shot.read_bytes() == b"obs /cart?added=1 Added to cart"


def test_finishing_turn_settles_before_the_final_state(sidecar):
    """[click, response] in one turn: the verifier's final page is the click's
    settled result, though the model sees no further observation."""
    bs, recorder = sidecar
    _turn(bs, [_click("/order", "submitting", settles=("/order/42", "Order placed")), RESPONSE])
    traj = recorder.trajectory()
    assert traj["final_url"] == f"{SITE}/order/42"
    assert traj["final_observed_text"] == "Order placed"


def test_reset_records_text_entry_under_the_tasks_typing_name(sidecar):
    """The host sends the task's typing name with /reset; the new episode's
    typing steps carry it (``input`` here, as on amtrak)."""
    bs, _recorder = sidecar
    bs.reset(
        {
            "start_url": f"{SITE}/",
            "task_ques": "Sign in as alice",
            "upstream_task_id": "Amtrak--5",
            "max_steps": 50,
            "typing_action": "input",
        }
    )
    _turn(bs, [{"name": "type", "arguments": {"text": "alice.j@test.com"}}])
    step = bs._episode["recorder"].steps[-1]
    assert step["action"] == "input" and step["params"] == {"text": "alice.j@test.com"}


def test_reset_hands_the_sites_run_package_layout_to_the_recorder(sidecar):
    """The host resolves the task site's run-package layout
    (configs/default.yaml ``run_package``) and /reset passes it to the
    recorder as keyword arguments; a layout key it leaves out keeps the
    recorder's default."""
    bs, _recorder = sidecar
    bs.reset(
        {
            "start_url": f"{SITE}/",
            "task_ques": "Find the dosage",
            "upstream_task_id": "Drugs.com--10",
            "max_steps": 50,
            "typing_action": "input",
            "run_package": {
                "screenshot_refs_at_root": True,
                "action_vocabulary": ["click", "input", "done"],
            },
        }
    )
    recorder = bs._episode["recorder"]
    assert recorder.screenshot_refs_at_root is True
    assert recorder.unique_screenshot_names is False
    assert recorder.action_vocabulary == frozenset({"click", "input", "done"})


def test_finalize_writes_the_browsers_cookies(sidecar):
    """cvs verifiers read the signed-in session from the run dir's
    browser-state.json, as upstream's harness dumps it."""
    bs, recorder = sidecar
    cookies = [{"name": "session", "value": "eyJfdXNlcl9pZCI6IjEifQ.sig", "path": "/"}]
    bs.wv._instances[IID].driver.cookies = cookies
    bs.finalize()
    state = json.loads((recorder.run_dir / "browser-state.json").read_text())
    assert state == {"cookies": cookies}


def test_finalize_copies_downloaded_files_into_the_run_package(sidecar, tmp_path):
    """Chromium leaves the episode's downloads in the instance's private dir,
    which dies with the browser; verifiers check them from run_dir/downloads
    (dblp matches *.bib against digests)."""
    bs, recorder = sidecar
    dl = tmp_path / "chromium-downloads"
    dl.mkdir()
    (dl / "citation.bib").write_text("@article{x}")
    (dl / "growing.crdownload").write_bytes(b"\x00")
    bs.wv._instances[IID].download_dir = dl
    summary = bs.finalize()
    assert summary["downloads"] == ["citation.bib"]
    assert (recorder.run_dir / "downloads" / "citation.bib").read_text() == "@article{x}"
    assert not (recorder.run_dir / "downloads" / "growing.crdownload").exists()
