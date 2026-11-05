from __future__ import annotations

import io

from PIL import Image

from internal.computer_use.recorder import MiCUATrajectoryRecorder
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


def test_recorder_keeps_internal_execution_as_user_observation() -> None:
    logger = _Logger()
    recorder = MiCUATrajectoryRecorder(
        LiteCUAMetadata(dims=("desktop", "use")),
        "do it",
        _png("white"),
        logger,
    )
    result = LiteEnvStepResult(
        results=[
            make_tool_result(
                "internal_bash",
                text="program output",
                metadata={"returncode": 0},
            ),
            make_tool_result("internal_screenshot", images=[_png("black")]),
        ]
    )

    recorder.record(
        step_idx=0,
        prompt_messages=[{"role": "user", "content": "do it"}],
        response="<intent>Inspect.</intent>\n<code>print('x')</code>",
        actions=[],
        step_result=result,
        predict_duration=1.0,
        act_duration=2.0,
        model_saw_image=True,
    )

    assistant = recorder.sample.messages[1]
    assert assistant["role"] == "assistant"
    assert "tool_calls" not in assistant
    observations = recorder.sample.messages[2:]
    assert [message["role"] for message in observations] == ["user", "user"]
    assert recorder.steps[0].image_indices == (0,)
    assert recorder.current_image_index == 1
    assert len(logger.steps) == 1


def test_recorder_marks_turn_without_attached_model_image() -> None:
    recorder = MiCUATrajectoryRecorder(
        LiteCUAMetadata(dims=("desktop", "use")),
        "do it",
        _png("white"),
        _Logger(),
    )

    recorder.record(
        step_idx=0,
        prompt_messages=[],
        response="<intent>Continue.</intent>\n<code>print('x')</code>",
        actions=[],
        step_result=LiteEnvStepResult(),
        predict_duration=1.0,
        act_duration=2.0,
        model_saw_image=False,
    )

    assert recorder.steps[0].image_indices == ()
