"""Tests for the Fara1.5 history protocol (reference observation format).

Covers:
  1. tool-run → user observation conversion: screenshots first, then the
     reference text (trimmed Current URL from result metadata, result
     texts, the USER_MESSAGE boilerplate only with a screenshot)
  2. URL trimming: query stripped, 100-char cap with " ..." suffix
  3. multi-result turns merge into ONE user message
  4. screenshot window: newest ``max_n_images`` kept, older observations
     dropped whole, the task message survives image-less
  5. eval-mode ``ask_user_question`` (the reference ``auto_user_reply``):
     the next observation carries the fixed user reply, which alone
     survives once its screenshot leaves the window
  6. end-to-end through the use adapter's ``unroll``

Run:
    uv run pytest tests/agents/models/fara_15/test_fara15_protocol.py -v
"""

from __future__ import annotations

from PIL import Image

from lite.agents.models.fara_15.adapter import Fara15DesktopUseAdapter
from lite.agents.models.fara_15.protocol import (
    AUTO_USER_REPLY,
    USER_QUESTION_KEY,
    Fara15HistoryProtocol,
)
from lite.core import LiteCUAMetadata, LiteSample
from lite.core.messages import (
    IMAGE_PART,
    METADATA_PART,
    TEXT_PART,
)
from lite.core.tools import make_tool_call

_USER_MESSAGE = "Here is the next screenshot. Think about what to do next."


def _tool_message(
    image_index: int | None = None,
    text: str | None = None,
    url: str | None = None,
    call_id: str = "c1",
) -> dict:
    """A canonical per-call result message as the rollout loop stores it."""
    content: list[dict] = []
    if image_index is not None:
        content.append({"type": IMAGE_PART, "index": image_index})
    if text:
        content.append({"type": TEXT_PART, "text": text})
    if url is not None:
        content.append({"type": METADATA_PART, "data": {"url": url}})
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _task(image_index: int = 0) -> dict:
    return {
        "role": "user",
        "content": [
            {"type": IMAGE_PART, "index": image_index},
            {"type": TEXT_PART, "text": "Find the price."},
        ],
    }


def _observation_text(message: dict) -> str:
    parts = message["content"]
    assert all(p["type"] != "text" or p is parts[-1] for p in parts), parts
    return parts[-1]["text"]


def _image_indices(message: dict) -> list[int]:
    return [p["index"] for p in message["content"] if p["type"] == IMAGE_PART]


# =============================================================================
# 1. Tool-run → user observation conversion
# =============================================================================


class TestObservationConversion:
    def test_basic_observation_shape(self):
        out = Fara15HistoryProtocol().process_messages([
            _task(),
            _tool_message(image_index=1, text="I clicked at (1, 2).",
                          url="https://example.com/page?utm=1"),
        ])
        assert [m["role"] for m in out] == ["user", "user"]
        assert _image_indices(out[1]) == [1]
        assert _observation_text(out[1]) == (
            "Current URL: https://example.com/page\n"
            "I clicked at (1, 2).\n"
            + _USER_MESSAGE
        )
        # no tool_call_id and no metadata leak into the user message
        assert set(out[1]) == {"role", "content"}

    def test_no_url_omits_the_line(self):
        out = Fara15HistoryProtocol().process_messages([
            _task(),
            _tool_message(image_index=1, text="done"),
        ])
        assert _observation_text(out[1]) == f"done\n{_USER_MESSAGE}"

    def test_no_screenshot_omits_the_boilerplate(self):
        # "Here is the next screenshot" pairs with a screenshot; an error-only
        # result shows its text alone.
        out = Fara15HistoryProtocol().process_messages([
            _task(),
            _tool_message(text="unknown tool: teleport"),
        ])
        assert _observation_text(out[1]) == "unknown tool: teleport"

    def test_empty_run_emits_no_message(self):
        out = Fara15HistoryProtocol().process_messages([
            _task(),
            _tool_message(),
        ])
        assert [m["role"] for m in out] == ["user"]

    def test_multi_result_turn_merges_into_one_user_message(self):
        out = Fara15HistoryProtocol().process_messages([
            _task(),
            _tool_message(image_index=1, text="r1", url="https://a.com/1",
                          call_id="c1"),
            _tool_message(image_index=2, text="r2", call_id="c2"),
        ])
        assert [m["role"] for m in out] == ["user", "user"]
        # screenshots in result order; texts joined; the LAST url wins
        assert _image_indices(out[1]) == [1, 2]
        assert _observation_text(out[1]) == (
            "Current URL: https://a.com/1\nr1\nr2\n" + _USER_MESSAGE
        )

    def test_separate_turns_stay_separate(self):
        out = Fara15HistoryProtocol().process_messages([
            _task(),
            _tool_message(image_index=1, call_id="c1"),
            {"role": "assistant", "content": [{"type": TEXT_PART, "text": "a"}]},
            _tool_message(image_index=2, call_id="c2"),
        ])
        assert [m["role"] for m in out] == ["user", "user", "assistant", "user"]

    def test_assistant_messages_pass_through_untouched(self):
        assistant = {
            "role": "assistant",
            "content": [{"type": TEXT_PART, "text": "thinking"}],
            "tool_calls": [make_tool_call("computer", {"actions": []},
                                          call_id="c1")],
        }
        out = Fara15HistoryProtocol().process_messages([_task(), assistant])
        assert out[1] == assistant

    def test_input_messages_are_not_mutated(self):
        messages = [_task(), _tool_message(image_index=1, url="https://a.com")]
        Fara15HistoryProtocol().process_messages(messages)
        assert messages[1]["role"] == "tool"
        assert messages[1]["content"][1] == {
            "type": METADATA_PART, "data": {"url": "https://a.com"},
        }


# =============================================================================
# 2. URL trimming (reference get_trimmed_url)
# =============================================================================


class TestUrlTrimming:
    def _obs_text(self, url: str) -> str:
        out = Fara15HistoryProtocol().process_messages(
            [_tool_message(image_index=1, url=url)]
        )
        return _observation_text(out[0]).split("\n", 1)[0]

    def test_query_is_stripped(self):
        assert self._obs_text("https://a.com/p?x=1&y=2") == "Current URL: https://a.com/p"

    def test_long_url_is_capped_at_100_with_suffix(self):
        url = "https://a.com/" + "x" * 120
        line = self._obs_text(url)
        assert line == "Current URL: https://a.com/" + "x" * 86 + " ..."
        assert len(line) == len("Current URL: ") + 100 + 4

    def test_short_url_passes_through(self):
        assert self._obs_text("https://a.com") == "Current URL: https://a.com"


# =============================================================================
# 3. Screenshot window (reference maybe_remove_old_screenshots)
# =============================================================================


def _history(n_obs: int) -> list[dict]:
    messages = [_task()]
    for i in range(1, n_obs + 1):
        messages.append({"role": "assistant", "content": [
            {"type": TEXT_PART, "text": f"turn {i}"}]})
        messages.append(_tool_message(image_index=i, call_id=f"c{i}"))
    return messages


class TestScreenshotWindow:
    def test_newest_three_kept_older_dropped_whole(self):
        out = Fara15HistoryProtocol(max_n_images=3).process_messages(_history(5))
        # Assistant turns ALWAYS survive (the reference keeps the full text
        # history); only the old observations drop. Newest obs: turns 3-5.
        assert [m["role"] for m in out] == [
            "user",                                   # task, image stripped
            "assistant", "assistant", "assistant",   # turns 1-3 (obs 1-2 gone)
            "user",                                   # obs 3
            "assistant", "user",                      # turn 4
            "assistant", "user",                      # turn 5
        ]
        assert _image_indices(out[0]) == []
        assert _observation_text(out[0]) == "Find the price."
        kept_images = [i for m in out for i in _image_indices(m)]
        assert kept_images == [3, 4, 5]

    def test_current_observation_is_never_dropped(self):
        out = Fara15HistoryProtocol(max_n_images=1).process_messages(_history(4))
        kept_images = [i for m in out for i in _image_indices(m)]
        assert kept_images == [4]

    def test_zero_disables_the_window(self):
        out = Fara15HistoryProtocol(max_n_images=0).process_messages(_history(5))
        kept_images = [i for m in out for i in _image_indices(m)]
        assert kept_images == [0, 1, 2, 3, 4, 5]

    def test_text_only_messages_always_survive(self):
        assistant = {"role": "assistant", "content": [{"type": TEXT_PART, "text": "a"}]}
        messages = [
            _task(),
            assistant,
            _tool_message(image_index=1, call_id="c1"),
            assistant,
            _tool_message(text="late feedback", call_id="c2"),
        ]
        out = Fara15HistoryProtocol(max_n_images=0).process_messages(messages)
        assert _observation_text(out[-1]) == "late feedback"


# =============================================================================
# 4. Eval-mode ask_user_question (the reference auto_user_reply)
# =============================================================================


def _ask_turn(question: str = "Which date?", call_id: str = "c1") -> dict:
    """An ``ask_user_question`` turn as the adapter stores it: a zero-second
    wait, the question tagged in metadata."""
    return {
        "role": "assistant",
        "content": [{"type": METADATA_PART, "data": {USER_QUESTION_KEY: question}}],
        "tool_calls": [make_tool_call(
            "computer", {"actions": [{"action": "wait", "duration": 0}]}, call_id=call_id,
        )],
    }


def _text(message: dict) -> str:
    (text,) = [p["text"] for p in message["content"] if p["type"] == TEXT_PART]
    return text


class TestAutoUserReply:
    def test_observation_after_an_ask_carries_the_reference_reply(self):
        # The reference user-response turn: URL line, then the reply in place
        # of the "Here is the next screenshot" boilerplate.
        out = Fara15HistoryProtocol().process_messages([
            _task(),
            _ask_turn(),
            _tool_message(image_index=1, url="https://a.com/p?x=1"),
        ])
        assert _image_indices(out[-1]) == [1]
        assert _text(out[-1]) == "Current URL: https://a.com/p\n" + AUTO_USER_REPLY

    def test_only_the_observation_after_the_ask_gets_the_reply(self):
        out = Fara15HistoryProtocol().process_messages([
            _task(),
            _ask_turn(),
            _tool_message(image_index=1, call_id="c1"),
            {"role": "assistant", "content": [{"type": TEXT_PART, "text": "a"}]},
            _tool_message(image_index=2, call_id="c2"),
        ])
        assert _text(out[2]) == AUTO_USER_REPLY
        assert _text(out[4]) == _USER_MESSAGE

    def test_aged_out_reply_turn_keeps_only_the_reply_text(self):
        # Reference maybe_remove_old_screenshots: a user-response turn over
        # budget keeps its reply (no URL, no screenshot) instead of dropping.
        messages = [_task(), _ask_turn(), _tool_message(image_index=1, url="https://a.com")]
        for i in range(2, 5):
            messages.append({"role": "assistant", "content": [
                {"type": TEXT_PART, "text": f"turn {i}"}]})
            messages.append(_tool_message(image_index=i, call_id=f"c{i}"))
        out = Fara15HistoryProtocol(max_n_images=3).process_messages(messages)
        assert out[2] == {"role": "user", "content": [{"type": TEXT_PART, "text": AUTO_USER_REPLY}]}
        assert [i for m in out for i in _image_indices(m)] == [2, 3, 4]


# =============================================================================
# 5. End-to-end through the use adapter
# =============================================================================


class TestUnroll:
    def _sample(self) -> LiteSample:
        images = [Image.new("RGB", (32, 32)) for _ in range(3)]
        messages = [
            _task(0),
            {
                "role": "assistant",
                "content": [{"type": TEXT_PART, "text": "Clicking the price."}],
                "tool_calls": [make_tool_call(
                    "computer",
                    {"actions": [{"action": "click", "coordinate": [5, 5]}]},
                    call_id="c1",
                )],
            },
            _tool_message(image_index=1, url="https://example.com/item"),
        ]
        return LiteSample(
            metadata=LiteCUAMetadata(dims=("browser", "use")),
            messages=messages,
            images=images,
        )

    def test_use_adapter_renders_the_reference_observation(self):
        adapter = Fara15DesktopUseAdapter(
            metadata=LiteCUAMetadata(dims=("browser", "use"))
        )
        step = adapter.unroll(self._sample()).steps[-1]
        assert [m["role"] for m in step] == ["system", "user", "assistant", "user"]
        observation = step[-1]
        assert _image_indices(observation) == [1]
        assert _observation_text(observation) == (
            "Current URL: https://example.com/item\n" + _USER_MESSAGE
        )

    def test_ask_user_question_turn_continues_with_the_reference_reply(self):
        # The model's native ask → adapter (wait + tag) → env result → render.
        adapter = Fara15DesktopUseAdapter(
            metadata=LiteCUAMetadata(dims=("browser", "use"))
        )
        ask = adapter.convert_message_from_agent({
            "role": "assistant",
            "content": [],
            "tool_calls": [{
                "name": "computer_use",
                "arguments": {"action": "ask_user_question", "question": "Which date?"},
            }],
        })
        ask["tool_calls"][0]["id"] = "c1"
        sample = LiteSample(
            metadata=LiteCUAMetadata(dims=("browser", "use")),
            messages=[_task(0), ask, _tool_message(image_index=1, url="https://example.com/item")],
            images=[Image.new("RGB", (32, 32)) for _ in range(2)],
        )
        observation = adapter.unroll(sample).steps[-1][-1]
        assert observation["role"] == "user"
        assert _image_indices(observation) == [1]
        assert _text(observation) == "Current URL: https://example.com/item\n" + AUTO_USER_REPLY

    def test_use_adapter_default_protocol(self):
        adapter = Fara15DesktopUseAdapter()
        assert isinstance(adapter.protocol, Fara15HistoryProtocol)
        assert adapter.protocol.max_n_images == 3
