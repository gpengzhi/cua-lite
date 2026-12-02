"""Fara1.5 history protocol: the reference agent's observation format.

The reference ``Fara15Agent`` serves each step's observation as ONE
``role:"user"`` message — the post-action screenshot plus::

    Current URL: {url without query, capped at 100 chars}
    {per-call result text, when the env produced any}
    Here is the next screenshot. Think about what to do next.

and keeps only the newest ``max_n_images`` screenshots, DROPPING older
image-bearing observation messages entirely (the Fara-1.0 protocol keeps
their text; the reference does not — only the task message survives
image-less). Two consequences come along for free:

  * every history assistant turn precedes the newest user query, so the
    Qwen3.5 chat template renders it as plain content with the reasoning
    channel folded away — exactly the reference replay;
  * no empty per-call result shells remain in the rendered history.

``ask_user_question`` follows the reference eval mode (``auto_user_reply``):
the observation after such a turn carries :data:`AUTO_USER_REPLY` in place of
the boilerplate, and once its screenshot leaves the window the reply text
alone survives — the reference's handling of a user-response turn.

Use::

    from lite.agents.models.fara_15.protocol import Fara15HistoryProtocol
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

from lite.agents.core.protocol import BaseProtocol
from lite.core import LiteMessage
from lite.core.messages import (
    ASSISTANT_ROLE,
    IMAGE_PART,
    METADATA_PART,
    TEXT_PART,
    TOOL_ROLE,
    message_has_image,
    message_metadata,
    peel_system_message,
)

#: The reference ``Fara15Agent.USER_MESSAGE`` — the boilerplate that closes
#: every screenshot-bearing observation.
_USER_MESSAGE = "Here is the next screenshot. Think about what to do next."

#: The reference ``Fara15Agent.MAX_URL_LENGTH``.
_MAX_URL_LENGTH = 100

#: The fixed user answer the reference eval mode (``auto_user_reply``) gives
#: every ``ask_user_question``, so the episode keeps going.
AUTO_USER_REPLY = (
    "keep going so far as you don't make up information, you have my approval"
)

#: Assistant-turn metadata key :class:`Fara15BaseAdapter` sets on an
#: ``ask_user_question`` turn; the value is the model's question.
USER_QUESTION_KEY = "user_question"

#: Observation metadata key marking the user-reply turn for the window.
_USER_REPLY_KEY = "user_reply"


def _trimmed_url(url: str) -> str:
    """The reference ``get_trimmed_url``: query stripped, 100-char cap."""
    trimmed = url.split("?", 1)[0]
    if len(trimmed) > _MAX_URL_LENGTH:
        trimmed = trimmed[:_MAX_URL_LENGTH] + " ..."
    return trimmed


def _observation_user_message(
    run: list[LiteMessage],
    *,
    user_reply: str | None = None,
) -> LiteMessage | None:
    """One turn's ``role:"tool"`` results as the reference user observation.

    Screenshots ride first (in result order), then one text part: the
    trimmed current URL (read from the results' metadata — every shipped
    browser env attaches ``{"url": ...}``), the result texts, and then
    ``user_reply`` when the turn asked the user, else — only when a
    screenshot is present — the ``USER_MESSAGE`` boilerplate, which the
    reference pairs with the screenshot. The LAST non-empty URL in the run
    wins: it is the turn's final page state. A run with nothing to show
    yields ``None``.
    """
    image_parts: list[dict[str, Any]] = []
    texts: list[str] = []
    url = ""
    for message in run:
        for part in message.get("content") or []:
            if not isinstance(part, dict):
                continue
            if part.get("type") == IMAGE_PART:
                image_parts.append(part)
            elif part.get("type") == TEXT_PART and part.get("text"):
                texts.append(part["text"])
        meta_url = str(message_metadata(message).get("url") or "")
        if meta_url:
            url = meta_url
    if not (image_parts or texts or url or user_reply):
        return None
    lines = [f"Current URL: {_trimmed_url(url)}"] if url else []
    lines.extend(texts)
    if user_reply:
        lines.append(user_reply)
    elif image_parts:
        lines.append(_USER_MESSAGE)
    content = [*image_parts, {"type": TEXT_PART, "text": "\n".join(lines)}]
    if user_reply:
        # Model-invisible; tells the window to keep the reply text.
        content.append({"type": METADATA_PART, "data": {_USER_REPLY_KEY: user_reply}})
    return {"role": "user", "content": content}


def _convert_tool_runs_to_observations(
    messages: list[LiteMessage],
) -> list[LiteMessage]:
    """Replace each run of consecutive ``role:"tool"`` messages with one user message.

    The run after an ``ask_user_question`` turn (the adapter's
    :data:`USER_QUESTION_KEY` tag) carries :data:`AUTO_USER_REPLY`.
    """
    result: list[LiteMessage] = []
    run: list[LiteMessage] = []
    user_reply: str | None = None
    for message in messages:
        if message.get("role") == TOOL_ROLE:
            run.append(message)
            continue
        if run:
            observation = _observation_user_message(run, user_reply=user_reply)
            if observation is not None:
                result.append(observation)
            run = []
        if message.get("role") == ASSISTANT_ROLE:
            asked = USER_QUESTION_KEY in message_metadata(message)
            user_reply = AUTO_USER_REPLY if asked else None
        result.append(message)
    if run:
        observation = _observation_user_message(run, user_reply=user_reply)
        if observation is not None:
            result.append(observation)
    return result


def _apply_screenshot_window(
    messages: list[LiteMessage],
    max_n_images: int,
) -> list[LiteMessage]:
    """Keep the newest ``max_n_images`` screenshot-bearing messages.

    The reference ``maybe_remove_old_screenshots`` walk, newest-first: an
    image-bearing message over budget is DROPPED entirely, except position 0
    — the task message — which keeps its text with the screenshot stripped,
    and a user-reply turn, which keeps only the reply text. Text-only
    messages (assistant turns, feedback) always survive. Counts messages,
    not image parts: the reference serves one screenshot per step. Mutates
    ``messages`` in place and returns the survivors in order.
    """
    if max_n_images <= 0:
        return messages
    n_images = 0
    kept: list[LiteMessage] = []
    for idx in range(len(messages) - 1, -1, -1):
        message = messages[idx]
        if not message_has_image(message):
            kept.append(message)
            continue
        if n_images < max_n_images:
            kept.append(message)
            n_images += 1
        elif idx == 0:
            # The task message: text survives, the screenshot does not.
            message["content"] = [
                part for part in message["content"] if part.get("type") != IMAGE_PART
            ]
            kept.append(message)
        elif reply := message_metadata(message).get(_USER_REPLY_KEY):
            # The reference keeps a user-response turn's reply, nothing else.
            kept.append({"role": "user", "content": [{"type": TEXT_PART, "text": reply}]})
        # else: dropped entirely — the reference removes the old observation
        # turn, boilerplate and all.
    kept.reverse()
    return kept


@dataclasses.dataclass
class Fara15HistoryProtocol(BaseProtocol, key="fara_15.history"):
    """Reference-agent observation shape + screenshot window.

    Converts each turn's consecutive ``role:"tool"`` results into one
    ``role:"user"`` observation message (screenshots in order, then the
    reference text: trimmed current URL from the result metadata, the result
    texts, and the ``USER_MESSAGE`` boilerplate when a screenshot rides
    along — or :data:`AUTO_USER_REPLY` after an ``ask_user_question`` turn),
    then applies the window: image-bearing messages beyond the newest
    ``max_n_images`` are dropped entirely, except the task message (position
    0), which keeps its text, and a user-reply turn, which keeps the reply.
    Assistant messages pass through untouched.

    Attributes:
        max_n_images: Number of most-recent image-bearing observation
            messages to keep, counting MESSAGES (the unit the reference
            counts — one screenshot per step there). ``<= 0`` disables the
            window (all images kept), matching the reference's early return.
            Default 3 (the reference ``Fara15AgentConfig.max_n_images``).
    """

    max_n_images: int = 3

    def process_messages(
        self,
        messages: list[LiteMessage],
        **kwargs,
    ) -> list[LiteMessage]:
        """Reshape observations to the reference format, then window them."""
        if not messages:
            return []
        messages = copy.deepcopy(messages)

        system_message, content = peel_system_message(messages)
        converted = _convert_tool_runs_to_observations(content)
        converted = _apply_screenshot_window(converted, self.max_n_images)

        return ([system_message] + converted) if system_message else converted
