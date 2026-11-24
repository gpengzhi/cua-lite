"""WebHarbor verifier run package: per-action capture -> ``run_dir/trajectory.json``.

Runs inside the webharbor.v1 browser container (Python 3.10, stdlib only) and is
imported directly by host tests. The step schema is WebHarbor's verifier contract
(upstream ``agent_demo/agent.py``): one step per action, carrying the page state
before the action (``url``/``title``/``observed_text``/``screenshot_before``) and
after it (``url_after``/``observed_text_after``/``screenshot_after``). ``write``
then normalizes the steps the way upstream ``build_trajectory.py`` normalizes a
harness capture:

* off-origin steps are dropped (a start-page placeholder stands in when none is
  left), and off-mirror pages stay out of the URL evidence: a step that landed
  off the mirror reports the page it acted on, an episode that ended there its
  last mirror page;
* a closing ``done`` step carries the answer, a successful ``action_result`` and
  one further screenshot state when the agent finished;
* steps are renumbered and titles forward-filled, and every step gains the
  contract's ``url_before`` beside ``url``/``url_after`` (upstream backfills it
  too; some verifiers check all three per step) and ``page_text``, the observed
  text under the name irs-refund reads. The trajectory also carries a non-empty
  ``run_kind`` label.

Three sites' verifiers want their own run-package layout, opted into per site
(see :class:`Recorder`). Next to ``trajectory.json``, ``write`` also writes
``browser-state.json``, the browser's cookies, which some verifiers read the
signed-in session from, and ``capture_downloads`` moves the episode's downloaded
files into ``downloads/`` for the verifiers that check them (dblp matches
``*.bib`` against sha256 digests).
"""

from __future__ import annotations

import json
import shutil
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
    trajectory itself is assembled by :meth:`write` at episode end.

    The keyword arguments after ``typing_action`` are the per-site run-package
    layouts (``configs/default.yaml`` ``run_package``):

    * ``screenshot_refs_at_root``: screenshot refs carry the ``screenshots/``
      prefix. craigslist resolves refs against the run-dir root; every other
      site requires the bare name.
    * ``unique_screenshot_names``: every step references its own copies of its
      two states. phet-simulations requires the before/after names of all steps
      to be pairwise unique (drugs-com requires them chained).
    * ``action_vocabulary``: the only step actions drugs-com's
      ``browser_action_protocol`` accepts; the steps are projected onto it the
      way its own ``build_trajectory.py`` does.
    """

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
        screenshot_refs_at_root: bool = False,
        unique_screenshot_names: bool = False,
        action_vocabulary: list[str] | None = None,
    ) -> None:
        self.run_dir = run_dir
        self.port = port
        self.task = task
        self.task_id = task_id
        self.start_url = start_url
        self.max_steps = max_steps
        self.typing_action = typing_action
        self.screenshot_refs_at_root = screenshot_refs_at_root
        self.unique_screenshot_names = unique_screenshot_names
        self.action_vocabulary = frozenset(action_vocabulary or ())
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
        # Off-mirror pages are not evidence (the contract-engine sites check the
        # origin of every url field, arxiv's and phet's gates the loopback of
        # every step): a kept step that landed off the mirror reports the page
        # it acted on, and an episode that ended off the mirror its last mirror
        # page, as upstream's final_url (its last on-origin step's url) does.
        for step in steps:
            if "url_after" in step and not on_origin(step["url_after"], self.port):
                step["url_after"] = step["url"]
        final_url = self._url
        if not on_origin(final_url, self.port):
            final_url = steps[-1]["url"] if steps else self.start_url
        if self.termination_reason == AGENT_DONE:
            # The done step closes with one MORE screenshot state than the
            # last action left (upstream's harness captures the settled page
            # after the answer); write() materializes it from the last state.
            steps.append(
                {
                    "url": final_url,
                    "url_after": final_url,
                    "title": self._title,
                    "thought": "",
                    "action": "done",
                    "params": {"text": self.answer, "success": True},
                    # y-combinator's and phet's gates require a successful
                    # action_result on every step, the done step included.
                    "action_result": {"success": True, "error": None, "extracted_content": ""},
                    "observed_text": self._text,
                    "observed_text_before": self._text,
                    "observed_text_after": self._text,
                    "screenshot_before": shot_name(self._state_index),
                    "screenshot_after": shot_name(self._state_index + 1),
                }
            )
        if self.action_vocabulary:
            # drugs-com's own builder rule: a step outside the vocabulary that
            # moved the page is recorded as the navigate it caused; one that did
            # not (a wait, a key press) is dropped, its after-state folding into
            # the previous step's the way refresh() folds a turn's settle. The
            # screenshot chain stays continuous over len(steps) + 1 states.
            kept: list[dict[str, Any]] = []
            for step in steps:
                if step.get("action") in self.action_vocabulary:
                    kept.append(step)
                elif step.get("url_after", step["url"]) != step["url"]:
                    kept.append(
                        {**step, "action": "navigate", "params": {"url": step["url_after"]}}
                    )
                elif kept:
                    kept[-1]["screenshot_after"] = step["screenshot_after"]
                    kept[-1]["observed_text_after"] = step["observed_text_after"]
            steps = kept
        last_title = ""
        for index, step in enumerate(steps):
            step["step"] = index
            # Upstream backfills url_before on every step (the loopback URL the
            # action started from); strict run-package checks read all three.
            step.setdefault("url_before", step["url"])
            # irs-refund reads the text of the page at step.url from page_text
            # only (without the key it looks for page_NNN.txt sidecars); the
            # other verifiers that read page_text fall back to observed_text.
            step["page_text"] = step.get("observed_text", "")
            if step.get("title"):
                last_title = step["title"]
            elif last_title:
                step["title"] = last_title
        return {
            "task": self.task,
            "task_id": self.task_id,
            "start_url": self.start_url,
            "run_kind": "browser",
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

    def capture_downloads(self, download_dir: Path) -> list[str]:
        """Copy the episode's downloaded files into ``run_dir/downloads/`` and
        return their names. Chromium leaves them in the instance's private
        download dir, which dies with the browser; verifiers read the files the
        task asked for from the run package (dblp matches ``*.bib`` against
        sha256 digests). Partial ``.crdownload`` files are skipped, like the
        server's download delta."""
        if not download_dir.is_dir():
            return []
        files = [
            p
            for p in sorted(download_dir.iterdir())
            if p.is_file() and not p.name.endswith(".crdownload")
        ]
        if not files:
            return []
        dest = self.run_dir / "downloads"
        dest.mkdir(parents=True, exist_ok=True)
        return [shutil.copy2(p, dest / p.name).name for p in files]

    def write(self, *, cookies: list[dict[str, Any]]) -> dict[str, Any]:
        """Write ``trajectory.json`` and ``browser-state.json`` (the browser's
        ``cookies``, under the key the upstream harness's browser-state dump uses)
        next to ``screenshots/``; return a summary."""
        trajectory = self.trajectory()
        steps = trajectory["steps"]
        shots = self.run_dir / "screenshots"
        if steps and steps[-1].get("action") == "done":
            # The done step's after-shot is the post-answer capture: the last
            # settled state written once more (same frame, new file), keeping
            # the screenshot count contract (len(steps) + 1 distinct states).
            if (shots / steps[-1]["screenshot_before"]).is_file():
                shutil.copy2(
                    shots / steps[-1]["screenshot_before"], shots / steps[-1]["screenshot_after"]
                )
        if self.unique_screenshot_names:
            # Per-step copies named like phet's own build_trajectory.py names
            # them; the per-state files stay for the verifiers that walk
            # screenshots/.
            for index, step in enumerate(steps):
                for side in ("before", "after"):
                    field, name = f"screenshot_{side}", f"step_{index:03d}_{side}.png"
                    if (shots / step[field]).is_file():
                        shutil.copy2(shots / step[field], shots / name)
                    step[field] = name
        if self.screenshot_refs_at_root:
            # craigslist reads run_dir / ref; the files stay under screenshots/.
            for step in steps:
                for field in ("screenshot_before", "screenshot_after"):
                    step[field] = f"screenshots/{step[field]}"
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
