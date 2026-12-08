from __future__ import annotations

import io

from PIL import Image

from internal.browser_use.recorder import MiCUAWebTrajectoryRecorder
from lite.core.metadata import LiteCUAMetadata
from lite.core.tools.results import make_tool_result
from lite.gym.types import LiteEnvStepResult


def _png(color: str) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (4, 3), color).save(output, format="PNG")
    return output.getvalue()


class _Logger:
    def __init__(self) -> None:
        self.steps = []

    def on_step(self, data) -> None:
        self.steps.append(data)


def test_recorder_keeps_micua_response_and_web_observation() -> None:
    logger = _Logger()
    recorder = MiCUAWebTrajectoryRecorder(
        LiteCUAMetadata(dims=("browser", "use")),
        "find it",
        _png("white"),
        logger,
    )
    result = LiteEnvStepResult(
        results=[make_tool_result("call_0", images=[_png("black")], text="next page")]
    )

    recorder.record(
        step_idx=0,
        prompt_messages=[{"role": "user", "content": "find it"}],
        response="<intent>Search.</intent><tool_call>pyautogui.click(10, 20)</tool_call>",
        actions=[],
        step_result=result,
        predict_duration=1.0,
        act_duration=2.0,
    )

    assistant = recorder.sample.messages[1]
    assert assistant["role"] == "assistant"
    assert "tool_calls" not in assistant
    assert "reasoning_content" not in assistant
    assert recorder.sample.messages[2]["role"] == "user"
    assert recorder.steps[0].image_indices == (0,)
    assert recorder.current_image_index == 1
    assert len(logger.steps) == 1


def test_recorder_persists_micua_reasoning() -> None:
    logger = _Logger()
    recorder = MiCUAWebTrajectoryRecorder(
        LiteCUAMetadata(dims=("browser", "use")),
        "find it",
        _png("white"),
        logger,
    )
    result = LiteEnvStepResult(
        results=[make_tool_result("call_0", images=[_png("black")], text="next page")]
    )

    recorder.record(
        step_idx=0,
        prompt_messages=[{"role": "user", "content": "find it"}],
        response="<tool_call>pyautogui.click(10, 20)</tool_call>",
        reasoning="The button is at (10, 20).",
        actions=[],
        step_result=result,
        predict_duration=1.0,
        act_duration=2.0,
    )

    assistant = recorder.sample.messages[1]
    assert assistant["reasoning_content"] == "The button is at (10, 20)."
    assert assistant["role"] == "assistant"
