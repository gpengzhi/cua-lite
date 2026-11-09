"""WebArena-Verified history protocol (model-side bridge).

The history shape of our in-house WebArena-Verified agent script
(``llm_agent.py``; not part of the upstream repo), on a cua-lite tool-calling
agent:

- every turn stays in the conversation, in order (task, then one
  assistant/tool pair per step);
- past assistant turns are replayed from their parsed tool calls and text, not
  their reasoning: ``raw_response`` (which embeds ``<think>``) and
  ``reasoning_content`` are dropped, as the script kept only the reply;
- the newest ``keep_full_obs`` page observations stay verbatim; older ones
  collapse to their header lines (``Step i/N``, ``Open tabs:``, ``URL:``,
  ``Title:``) plus the error of that step, if any;
- only the newest observation's own screenshot is kept (none when that
  observation has no image);
- past ``context_budget_tokens`` (estimated), fewer observations stay full,
  then the oldest steps are dropped whole.

Reads the env wire format only: an observation is the text block the
``webarena_verified`` env renders in ``observation_mode: dom``, starting with a
``Step i/N`` line followed by ``Open tabs:``. Auto-registers on import via the
``key=`` arg; ``lite.agents.bootstrap.register_all()`` owns the built-in import.

Usage::

    agent_kwargs:
      protocol_key: "webarena_verified.history"
      protocol_kwargs:
        keep_full_obs: 3
        context_budget_tokens: 50000
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
from typing import Any

from lite.agents.core.protocol import BaseProtocol
from lite.core import LiteMessage
from lite.core.messages import peel_system_message
from lite.core.messages.content import require_message_list
from lite.core.tools.results import (
    extract_projected_tool_result_error,
    project_tool_result_text,
)

#: Start of an env page observation: ``Step i/N`` then ``Open tabs:``.
_OBS_START = re.compile(r"(?m)^Step \d+/\d+\nOpen tabs:")
_HEADER_PREFIXES = ("Step ", "Open tabs:", "URL:", "Title:")
OBS_STUB = "[older observation elided]"


def _texts(message: LiteMessage) -> list[str]:
    return [
        p["text"] for p in message.get("content") or []
        if isinstance(p, dict) and p.get("type") == "text" and p.get("text")
    ]


def _has_observation(message: LiteMessage) -> bool:
    return any(_OBS_START.search(t) for t in _texts(message))


def _collapse_text(text: str) -> str:
    """Keep the text before the observation, its header lines, and its error."""
    match = _OBS_START.search(text)
    if match is None:
        return text
    obs = text[match.start():]
    if OBS_STUB in obs:
        return text
    head = [ln for ln in obs.splitlines()[:6] if ln.startswith(_HEADER_PREFIXES)]
    collapsed = "\n".join([*head, OBS_STUB])
    error = extract_projected_tool_result_error(obs)
    return text[: match.start()] + project_tool_result_text(collapsed, error)


def _collapse(message: LiteMessage) -> None:
    for part in message.get("content") or []:
        if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
            part["text"] = _collapse_text(part["text"])


def _drop_images(message: LiteMessage) -> None:
    message["content"] = [
        p for p in message.get("content") or []
        if not (isinstance(p, dict) and p.get("type") == "image")
    ]


def _drop_reasoning(message: LiteMessage) -> None:
    """Replay a past assistant turn without its reasoning."""
    message.pop("raw_response", None)
    message.pop("reasoning_content", None)
    message["content"] = [
        p for p in message.get("content") or []
        if not (isinstance(p, dict) and p.get("type") == "inline_reasoning")
    ]


def _estimate_tokens(messages: list[LiteMessage]) -> int:
    """Rough prompt size: ~3 chars/token for page text, +1500 per image."""
    total = 0
    for m in messages:
        total += sum(len(t) for t in _texts(m)) // 3
        total += len(json.dumps(m.get("tool_calls") or [])) // 3
        total += 1500 * sum(
            1 for p in m.get("content") or [] if isinstance(p, dict) and p.get("type") == "image"
        )
    return total


@dataclasses.dataclass
class WebArenaVerifiedHistoryProtocol(BaseProtocol, key="webarena_verified.history"):
    """In-house-script history: all steps, newest observations full, newest image only.

    Attributes:
        keep_full_obs: Newest page observations kept verbatim.
        context_budget_tokens: Estimated prompt budget; past it fewer
            observations stay full, then the oldest steps are dropped.
    """

    keep_full_obs: int = 3
    context_budget_tokens: int = 100_000

    def process_messages(self, messages: list[LiteMessage], **kwargs: Any) -> list[LiteMessage]:
        require_message_list(messages, where="process_messages")
        if not messages:
            return []
        system, content = peel_system_message(copy.deepcopy(messages))

        # Past turns replay without reasoning (they are all history at this call).
        for m in content:
            if m.get("role") == "assistant":
                _drop_reasoning(m)

        # Only the newest observation's own screenshot: an older frame would be
        # read as the current page when the latest capture failed. Error-only
        # results (after an invalid call) and assistant turns quoting a page are
        # not observations; without any (not the dom wire format), the newest
        # result keeps its frame.
        results = [i for i, m in enumerate(content) if m.get("role") != "assistant"]
        observed = [i for i in results if _has_observation(content[i])]
        newest = (observed or results or [None])[-1]
        for i, m in enumerate(content):
            if i != newest:
                _drop_images(m)

        # Collapse observations beyond the newest ``keep``; shrink ``keep`` to fit.
        keep = self.keep_full_obs
        self._collapse_older(content, keep)
        while keep > 1 and self._over_budget(system, content):
            keep -= 1
            self._collapse_older(content, keep)

        # Still over: drop the oldest steps (an assistant message and the results
        # that follow it) after the task message, keeping call/result pairs intact.
        while self._over_budget(system, content):
            starts = [i for i, m in enumerate(content) if m.get("role") == "assistant"]
            if len(starts) < 2:
                break
            del content[starts[0]:starts[1]]

        return [system, *content] if system else content

    def _collapse_older(self, content: list[LiteMessage], keep: int) -> None:
        obs_msgs = [i for i, m in enumerate(content) if _has_observation(m)]
        for i in obs_msgs[: max(0, len(obs_msgs) - keep)]:
            _collapse(content[i])

    def _over_budget(self, system: LiteMessage | None, content: list[LiteMessage]) -> bool:
        return _estimate_tokens(([system] if system else []) + content) > self.context_budget_tokens
