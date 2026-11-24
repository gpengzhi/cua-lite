"""webharbor.v1 browser-container server: the WebVoyager Selenium server as a
library, plus single-site guards and the verifier capture.

Runs in the ``cua-lite/webharbor.webvoyager`` image (Python 3.10), sharing the
network namespace of the episode's site container, so the mirror is
``http://localhost:$WH_PORT``. Started by ``browser_entrypoint.sh``::

    uvicorn browser_server:app --app-dir /opt/cua-v1 --host 0.0.0.0 --port $WH_RPC_PORT

Endpoints (host client: ``lite/gym/envs/webharbor/v1/main.py``):

* ``GET /healthz``  -- ``ok`` once the site answers on ``$WH_PORT``.
* ``POST /reset``   -- WebVoyager reset on an on-origin ``start_url``; starts the capture.
* ``POST /step``    -- the WebVoyager ``/step`` response shape: the batch runs under
  one instance-lock hold (``_execute_action`` per action) with ONE observation after
  the loop, so SoM index actions resolve against the page the model saw.
* ``POST /finalize``-- write ``$WH_RUN_DIR`` (``trajectory.json``, ``screenshots/``,
  ``downloads/`` and the browser's cookies in ``browser-state.json``).
* ``POST /close``   -- end the Selenium session.
"""

from __future__ import annotations

import base64
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import urlopen

from fastapi import Body, FastAPI, HTTPException

sys.path.insert(0, os.environ.get("WEBVOYAGER_SERVER_DIR", "/usr/local/bin"))
import server as wv  # noqa: E402  (webharbor.webvoyager's docker/server.py)
import trajectory  # noqa: E402  (same directory)

SITE_PORT = int(os.environ["WH_PORT"])
RUN_DIR = Path(os.environ["WH_RUN_DIR"])
_PAGE_TEXT_JS = "return document.body ? document.body.innerText : '';"

app = FastAPI(title="cua-lite webharbor.v1 browser server")
_lock = threading.Lock()
_episode: dict[str, Any] = {"iid": None, "recorder": None, "last_frame_b64": None}


def _site_up() -> bool:
    try:
        with urlopen(f"http://127.0.0.1:{SITE_PORT}/", timeout=3):
            return True
    except HTTPError as e:
        return e.code < 500
    except OSError:
        return False


def _page_state(iid: str) -> tuple[str, str, str]:
    inst = wv._instances.get(iid)
    if inst is None:
        return "", "", ""
    state = []
    for read in (
        lambda: inst.driver.current_url,
        lambda: inst.driver.title,
        lambda: inst.driver.execute_script(_PAGE_TEXT_JS),
    ):
        try:
            state.append(str(read() or ""))
        except Exception:
            state.append("")
    return state[0], state[1], state[2]


def _png(frame_b64: str | None) -> bytes | None:
    return base64.b64decode(frame_b64) if frame_b64 else None


def _navigation_error(name: str, args: Any, current_url: str) -> str | None:
    """Why this call may not run here, or None. The agent must stay on the mirror."""
    if name == "google":
        return "google is not available here; use the site's own search"
    if name not in ("goto", "navigate") or not isinstance(args, dict):
        return None
    url = str(args.get("url", ""))
    target = urlsplit(urljoin(current_url, url))
    if target.scheme not in ("http", "https") or not trajectory.on_origin(
        target.geturl(), SITE_PORT
    ):
        return f"only pages of this site (http://localhost:{SITE_PORT}/) can be opened, not {url!r}"
    return None


def _absolute_navigation(action: dict[str, Any], current_url: str) -> dict[str, Any]:
    """Resolve a relative ``goto``/``navigate`` URL against the current page;
    Selenium's ``driver.get`` only accepts absolute URLs."""
    if action.get("name") not in ("goto", "navigate"):
        return action
    args = action["arguments"]
    return {**action, "arguments": {**args, "url": urljoin(current_url, str(args.get("url", "")))}}


def _close_current() -> bool:
    iid = _episode["iid"]
    _episode.update(iid=None, recorder=None, last_frame_b64=None)
    return bool(iid) and bool(wv._close_instance(iid))


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    return {"ok": _site_up(), "site_port": SITE_PORT, "instance": _episode["iid"]}


@app.post("/reset")
def reset(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    with _lock:
        _close_current()
        start_url = str(body.get("start_url") or "")
        if not trajectory.on_origin(start_url, SITE_PORT):
            raise HTTPException(
                status_code=400, detail=f"start_url {start_url!r} is not on port {SITE_PORT}"
            )
        try:
            resp = wv._reset_sync(body)
        except HTTPException:
            raise
        except Exception as e:
            # The wrapped server's own endpoint mapped this to a 500 with the
            # cause in the body; calling _reset_sync directly skips that, so
            # restore it — it is the only in-container diagnostic on the wire.
            raise HTTPException(status_code=500, detail=f"reset failed: {e}") from e
        iid = resp["instance_id"]
        shutil.rmtree(RUN_DIR, ignore_errors=True)
        recorder = trajectory.Recorder(
            run_dir=RUN_DIR,
            port=SITE_PORT,
            task=str(body.get("task_ques") or ""),
            task_id=str(body.get("upstream_task_id") or ""),
            start_url=start_url,
            max_steps=int(body.get("max_steps") or 0),
            typing_action=str(body["typing_action"]),
            # The task site's run-package layout, as the host resolved it.
            **(body.get("run_package") or {}),
        )
        url, title, text = _page_state(iid)
        recorder.start(url=url, title=title, text=text, png=_png(resp.get("screenshot_b64")))
        _episode.update(iid=iid, recorder=recorder, last_frame_b64=resp.get("screenshot_b64"))
        return resp


def _model_action_error(
    merged: dict[str, Any], index: int, action: Any, name: str, error: str
) -> None:
    record = {
        "index": index,
        "name": name,
        "error": error,
        "message": f"{name}: {error}",
        "kind": "model_action",
        "action": action,
    }
    if isinstance(action, dict) and action.get("call_id"):
        record["call_id"] = action["call_id"]
    merged["action_errors"].append(record)
    merged["errors"].append(record["message"])
    merged["screenshots_b64"].append(_episode["last_frame_b64"])


@app.post("/step")
def step(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    with _lock:
        iid = body.get("instance_id")
        recorder = _episode["recorder"]
        if recorder is None or iid != _episode["iid"]:
            raise HTTPException(status_code=404, detail=f"unknown instance {iid}")
        actions = body.get("actions")
        if not isinstance(actions, list):
            raise HTTPException(status_code=422, detail="actions must be a list")
        try:
            return _step_merged(body, iid, recorder, actions)
        except HTTPException:
            raise
        except Exception as e:
            # Same as /reset: keep the in-container cause in the 500 body.
            raise HTTPException(status_code=500, detail=f"step failed: {e}") from e


def _step_merged(
    body: dict[str, Any], iid: str, recorder: trajectory.Recorder, actions: list[Any]
) -> dict[str, Any]:
    """Run one turn's actions and take ONE observation after the loop.

    Driving the wrapped server's ``_step_sync`` per action would end every
    sub-call with a fresh ``_screenshot_observation``, re-annotating the SoM
    element list between actions (an ``index`` action mid-batch would resolve
    against the post-click page instead of the page the model saw) and paying a
    discarded observation capture plus one settle sleep per action. Instead the
    batch runs under one ``inst.lock`` hold via ``_execute_action``, exactly
    like the wrapped server's own batch loop, and the single post-loop
    observation is what the next turn's index actions resolve against.
    """
    inst = wv._instances.get(iid)
    if inst is None:
        raise HTTPException(status_code=404, detail=f"unknown instance {iid}")
    cursor = wv._coerce_cursor_bool(body.get("cursor"), default=True)
    # The per-slot lists the loop fills; the rest of the response follows the
    # turn's observation.
    merged: dict[str, Any] = {
        "screenshots_b64": [],
        "executed": [],
        "errors": [],
        "action_errors": [],
    }
    terminated = False
    recorded = False
    with inst.lock:
        # Re-check membership now that inst.lock is held, mirroring _step_sync.
        with wv._instances_lock:
            if wv._instances.get(iid) is not inst:
                raise HTTPException(status_code=404, detail=f"instance {iid} was reaped")
        inst.last_active = time.monotonic()

        for index, action in enumerate(actions):
            try:
                name, args = wv._read_flat_action(action)
            except wv._MODEL_ACTION_ERROR_TYPES as e:
                # Report the action's own name when it is still readable.
                fallback = str(action.get("name", "")) if isinstance(action, dict) else ""
                _model_action_error(merged, index, action, fallback or "<invalid>", str(e))
                continue

            # Guard: off-site navigation is a model-visible action error and
            # never reaches the browser; the page (and its frame) stay as they
            # were.
            guard = _navigation_error(name, args, recorder.current_url)
            if guard is not None:
                _model_action_error(merged, index, action, name, guard)
                continue
            action = _absolute_navigation(action, recorder.current_url)
            args = action["arguments"]

            if name == "terminate":
                terminated = True
                merged["executed"].append({"call": "terminate", "args": args})
                break
            if name == "response":
                inst.answer = str(args.get("text", ""))
                terminated = True
                merged["executed"].append({"call": "response", "args": args})
                break

            error: str | None = None
            try:
                out = wv._execute_action(inst, name, args)
            except wv._ACTION_ERROR_TYPES as e:
                # Same envelope _step_sync produced: model-action blame carries
                # the call id; the page is unchanged, so the slot repeats the
                # last frame.
                error = str(e)
                _model_action_error(merged, index, action, name, error)
            else:
                merged["executed"].append(out)
                frame = wv._capture_frame_b64(inst, cursor=cursor)
                merged["screenshots_b64"].append(frame)
                _episode["last_frame_b64"] = frame
            # Capture: the page this action left behind.
            url, title, text = _page_state(iid)
            recorder.record(
                name=name,
                arguments=args,
                error=error,
                url=url,
                title=title,
                text=text,
                png=_png(_episode["last_frame_b64"]),
            )
            recorded = True

        # Settle: before the observation the model sees next, and before the
        # recorder adopts what a finishing turn's actions left behind.
        if not terminated or recorded:
            raw_delay = body.get("post_action_delay", wv._POST_ACTION_DELAY_S)
            if raw_delay is None:
                raw_delay = 0.0
            delay = wv._coerce_bounded_seconds(raw_delay, label="post_action_delay")
            if delay > 0:
                time.sleep(delay)
        inst.step_count = int(body.get("step_count") or 0)
        truncated = not terminated and inst.step_count >= inst.max_steps
        # The turn's single observation supersedes the LAST slot's frame
        # (the host pairs frames to sent-action slots one-for-one, so an extra
        # appended frame would be dropped and the model left on a stale
        # screenshot). Only a finish-terminated turn appends: the finish action
        # owes a frame of its own, like _step_sync's finish_owes_frame.
        obs = wv._screenshot_observation(inst, cursor=cursor)
        if merged["screenshots_b64"] and not terminated:
            merged["screenshots_b64"][-1] = obs["screenshot_b64"]
        else:
            merged["screenshots_b64"].append(obs["screenshot_b64"])
        if recorded:
            # The per-action capture above read the page before XHR/client-side
            # routing settled: the turn's last step adopts the settled state and
            # the observation frame, so the run dir keeps the frames the model
            # was shown. A turn that recorded nothing leaves the previous turn's
            # step alone.
            url, title, text = _page_state(iid)
            recorder.refresh(url=url, title=title, text=text, png=_png(obs["screenshot_b64"]))
        # Rejected/failed slots in LATER turns repeat the current state, not a
        # stale pre-observation plain frame.
        _episode["last_frame_b64"] = obs["screenshot_b64"]
        merged.update(
            reward=None,
            terminated=terminated,
            truncated=truncated,
            downloads=wv._download_delta(inst),
            web_text=obs.get("web_text", ""),
            url=obs.get("url", ""),
            title=obs.get("title", ""),
            answer=inst.answer,
        )
        recorder.finish(answer=inst.answer, terminated=terminated)
        inst.last_active = time.monotonic()
        return merged


@app.post("/finalize")
def finalize() -> dict[str, Any]:
    with _lock:
        recorder = _episode["recorder"]
        if recorder is None:
            raise HTTPException(status_code=404, detail="no episode to finalize")
        try:
            inst = wv._instances[_episode["iid"]]
            cookies = inst.driver.get_cookies()
        except Exception as e:
            # Same as /reset: keep the in-container cause in the 500 body.
            raise HTTPException(status_code=500, detail=f"finalize failed: {e}") from e
        downloads = recorder.capture_downloads(inst.download_dir)
        summary = recorder.write(cookies=cookies)
        summary["downloads"] = downloads
        return summary


@app.post("/close")
def close() -> dict[str, Any]:
    with _lock:
        return {"ok": True, "closed": _close_current()}
