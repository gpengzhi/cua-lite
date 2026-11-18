"""WebHarbor verifier run package: per-action capture -> ``run_dir/trajectory.json``.

Runs inside the webharbor.v1 browser container (Python 3.10, stdlib only) and is
imported directly by host tests. The step schema is WebHarbor's verifier contract
(upstream ``agent_demo/agent.py``): one step per action, carrying the page state
before the action (``url``/``title``/``observed_text``/``screenshot_before``) and
after it (``url_after``/``observed_text_after``/``screenshot_after``). ``write``
then normalizes the steps the way upstream ``build_trajectory.py`` normalizes a
harness capture: off-origin steps are dropped (a start-page placeholder stands in
when none is left), steps are renumbered, a closing ``done`` step carries the
answer when the agent finished, and titles are forward-filled. Next to
``trajectory.json`` it writes ``browser-state.json``, the browser's cookies, which
some verifiers read the signed-in session from.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

#: Container actions that enter text. Each task's own ``build_trajectory.py``
#: names typing either ``type`` or ``input``, and its verifier finds typed text
#: (``params.text``) under that name only, so the name comes per task
#: (``Recorder.typing_action``, which the host reads from that builder at reset).
TEXT_ENTRY_ACTIONS = frozenset({"type", "input", "fill"})

#: Container action name -> WebHarbor trajectory action name, for every action
#: but text entry.
ACTION_NAMES = {
    "click": "click",
    "click_elem": "click",
    "scroll": "scroll",
    "key": "press",
    "key_down": "press",
    "key_up": "press",
    "wait": "wait",
    "screenshot": "screenshot",
    "back": "go_back",
    "goback": "go_back",
    "go_back": "go_back",
    "goto": "navigate",
    "navigate": "navigate",
    "drag": "drag",
    "mouse_move": "hover",
}

#: Termination reasons, as upstream writes them.
AGENT_DONE = "agent_done"
AGENT_TERMINATE = "agent_terminate"
MAX_STEPS = "max_steps"

#: Per-state page text cap, far above the largest measured mirror page (allrecipes
#: recipe pages ~8k, amazon ~4.5k chars): a cut fact would silently flip a
#: verifier's observed-text check to FAIL, while the bound keeps a runaway page
#: from blowing up trajectory.json.
OBSERVED_TEXT_LIMIT = 100_000


def on_origin(url: str, port: int) -> bool:
    """True for a URL on the site mirror (``localhost``/``127.0.0.1`` at ``port``)."""
    try:
        parts = urlsplit(url)
        return parts.hostname in ("localhost", "127.0.0.1") and parts.port == port
    except ValueError:
        return False


def shot_name(index: int) -> str:
    """Screenshot file name of browser state ``index`` (0 = after reset)."""
    return f"step_{index:03d}.png"


def action_summary(action: str, params: dict[str, Any]) -> str:
    """A browser-use style result line for ``action_result.extracted_content``."""
    if action in ("type", "input") and params.get("text") is not None:
        return f"Typed '{params['text']}'"
    if action == "navigate":
        return f"Navigated to {params.get('url', '')}"
    if action == "go_back":
        return "Navigated back"
    if action == "press":
        return f"Pressed {params.get('keys', '')}"
    if action == "scroll":
        return "Scrolled"
    return action.capitalize()


class Recorder:
    """One episode's capture. Screenshots are written as they arrive; the
    trajectory itself is assembled by :meth:`write` at episode end."""

    def __init__(
        self,
        *,
        run_dir: Path,
        port: int,
        task: str,
        task_id: str,
        start_url: str,
        max_steps: int,
        typing_action: str,
    ) -> None:
        self.run_dir = run_dir
        self.port = port
        self.task = task
        self.task_id = task_id
        self.start_url = start_url
        self.max_steps = max_steps
        self.typing_action = typing_action
        self.steps: list[dict[str, Any]] = []
        self.answer: str | None = None
        self.terminated = False
        self._state_index = 0
        self._url = ""
        self._title = ""
        self._text = ""
        (run_dir / "screenshots").mkdir(parents=True, exist_ok=True)

    def _save_state(self, url: str, title: str, text: str, png: bytes | None) -> None:
        self._url, self._title, self._text = url, title, text[:OBSERVED_TEXT_LIMIT]
        if png:
            (self.run_dir / "screenshots" / shot_name(self._state_index)).write_bytes(png)

    @property
    def current_url(self) -> str:
        """URL of the latest recorded browser state."""
        return self._url

    def start(self, *, url: str, title: str, text: str, png: bytes | None) -> None:
        """Record the browser state right after reset (state 0)."""
        self._save_state(url, title, text, png)

    def refresh(self, *, url: str, title: str, text: str, png: bytes | None) -> None:
        """Adopt the settled page state after a turn that recorded actions.

        The per-action capture reads the page immediately after each action,
        before XHR/client-side routing finishes. The settled read becomes the
        turn's last step's after-state (upstream's ``observed_text_after`` is the
        page the agent read after acting) and the current state, screenshot file
        included, which the final url/text, the closing ``done`` step and the
        next step's before-state read."""
        self._save_state(url, title, text, png)
        self.steps[-1]["url_after"] = self._url
        self.steps[-1]["observed_text_after"] = self._text

    def record(
        self,
        *,
        name: str,
        arguments: dict[str, Any],
        error: str | None,
        url: str,
        title: str,
        text: str,
        png: bytes | None,
    ) -> None:
        """Record one processed container action and the state it left behind."""
        if name in TEXT_ENTRY_ACTIONS:
            action = self.typing_action
        else:
            action = ACTION_NAMES.get(name, name)
        params = {k: v for k, v in arguments.items() if k != "call_id"}
        before = {
            "url": self._url,
            "title": self._title,
            "text": self._text,
            "shot": shot_name(self._state_index),
        }
        self._state_index += 1
        self._save_state(url, title, text, png)
        self.steps.append(
            {
                "url": before["url"],
                "title": before["title"],
                "thought": "",
                "action": action,
                "params": params,
                "observed_text": before["text"],
                "observed_text_before": before["text"],
                "screenshot_before": before["shot"],
                "screenshot_after": shot_name(self._state_index),
                "action_result": {
                    "success": error is None,
                    "error": error,
                    "extracted_content": action_summary(action, params) if error is None else "",
                },
                "observed_text_after": self._text,
                "url_after": self._url,
            }
        )

    def finish(self, *, answer: str | None, terminated: bool) -> None:
        """Note how the agent ended: ``answer`` set by ``response``, ``terminated``
        by ``response``/``terminate``."""
        if answer is not None:
            self.answer = answer
        self.terminated = self.terminated or terminated

    @property
    def termination_reason(self) -> str:
        if self.answer is not None:
            return AGENT_DONE
        return AGENT_TERMINATE if self.terminated else MAX_STEPS

    def trajectory(self) -> dict[str, Any]:
        """The normalized verifier trajectory (see module docstring)."""
        steps = [dict(s) for s in self.steps if on_origin(str(s["url"]), self.port)]
        if not steps and on_origin(self.start_url, self.port):
            # Like upstream's placeholder, it carries screenshots (the reset
            # frame): verifiers' screenshot checks fail any step without them.
            reset_shot = shot_name(0)
            steps = [
                {
                    "url": self.start_url,
                    "params": {},
                    "screenshot_before": reset_shot,
                    "screenshot_after": reset_shot,
                }
            ]
        final_url = self._url or self.start_url
        if self.termination_reason == AGENT_DONE:
            last_shot = shot_name(self._state_index)
            steps.append(
                {
                    "url": final_url,
                    "url_after": final_url,
                    "title": self._title,
                    "thought": "",
                    "action": "done",
                    "params": {"text": self.answer, "success": True},
                    "observed_text": self._text,
                    "observed_text_before": self._text,
                    "observed_text_after": self._text,
                    "screenshot_before": last_shot,
                    "screenshot_after": last_shot,
                }
            )
        last_title = ""
        for index, step in enumerate(steps):
            step["step"] = index
            if step.get("title"):
                last_title = step["title"]
            elif last_title:
                step["title"] = last_title
        return {
            "task": self.task,
            "task_id": self.task_id,
            "start_url": self.start_url,
            "model": "",
            "max_steps": self.max_steps,
            "steps": steps,
            "terminated": self.termination_reason == AGENT_DONE or self.terminated,
            "termination_reason": self.termination_reason,
            "success_self_report": self.answer is not None,
            "final_answer": self.answer or "",
            "final_url": final_url,
            "final_observed_text": self._text,
        }

    def write(self, *, cookies: list[dict[str, Any]]) -> dict[str, Any]:
        """Write ``trajectory.json`` and ``browser-state.json`` (the browser's
        ``cookies``, under the key the upstream harness's browser-state dump uses)
        next to ``screenshots/``; return a summary."""
        trajectory = self.trajectory()
        (self.run_dir / "trajectory.json").write_text(
            json.dumps(trajectory, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        (self.run_dir / "browser-state.json").write_text(
            json.dumps({"cookies": cookies}, ensure_ascii=False),
            encoding="utf-8",
        )
        return {
            "run_dir": str(self.run_dir),
            "steps": len(trajectory["steps"]),
            "termination_reason": trajectory["termination_reason"],
            "answer_chars": len(trajectory["final_answer"]),
        }
