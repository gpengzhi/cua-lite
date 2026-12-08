"""Record a MiCUA web rollout in CUA-Lite's native trajectory shape."""

from __future__ import annotations

import io
import json
import re
from typing import Any

from PIL import Image

from lite.agents.core.agent.hooks import SampleStepData
from lite.agents.core.agent.utils.messages import (
    build_initial_user_message,
    build_tool_result_message,
)
from lite.agents.types import PredictResult
from lite.core.messages.content import make_assistant_content
from lite.core.samples import STATUS_TRUNCATED, LiteRLSample, LiteRLStep, LiteSample

_INTENT_RE = re.compile(r"<intent>(.*?)</intent>", re.IGNORECASE | re.DOTALL)


class MiCUAWebTrajectoryRecorder:
    def __init__(
        self,
        metadata: Any,
        instruction: str,
        image: bytes,
        trajectory_logger: Any,
    ) -> None:
        self.sample = LiteSample(metadata=metadata)
        self.steps: list[LiteRLStep] = []
        self.trajectory_logger = trajectory_logger
        self.current_image_index = self._append_image(image)
        self.sample.messages.append(build_initial_user_message(instruction, metadata=None))

    def _append_image(self, image: bytes) -> int:
        with Image.open(io.BytesIO(image)) as decoded:
            self.sample.images.append(decoded.convert("RGB"))
        return len(self.sample.images) - 1

    def record(
        self,
        *,
        step_idx: int,
        prompt_messages: list[dict[str, Any]],
        response: str,
        reasoning: str = "",
        actions: list[dict[str, Any]],
        step_result: Any,
        predict_duration: float,
        act_duration: float,
    ) -> None:
        match = _INTENT_RE.search(response)
        intent = match.group(1).strip() if match else ""
        assistant: dict[str, Any] = {
            "role": "assistant",
            "content": make_assistant_content(
                action_description=intent,
                text=response,
            ),
        }
        if reasoning:
            assistant["reasoning_content"] = reasoning
        self.sample.messages.append(assistant)
        rl_step = LiteRLStep(
            prompt=json.dumps(
                prompt_messages,
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            image_indices=(self.current_image_index,),
            response=response,
            reward=float(step_result.reward or 0.0),
        )
        if step_result.truncated:
            rl_step.status = STATUS_TRUNCATED
        self.steps.append(rl_step)

        latest_index = None
        for result in step_result.results:
            indices = []
            for image in result.images or []:
                latest_index = self._append_image(image)
                indices.append(latest_index)
            message = build_tool_result_message(
                None,
                indices,
                result.text,
                result.metadata,
                error=result.error,
            )
            if message is not None:
                self.sample.messages.append(message)
        screenshot = self.sample.images[self.current_image_index]
        self.trajectory_logger.on_step(
            SampleStepData(
                step_idx=step_idx,
                image=screenshot,
                predict_result=PredictResult(
                    lite_message=assistant,
                    agent_message=assistant,
                    step=rl_step,
                ),
                step_result=step_result,
                actions=actions,
                current_image_index=self.current_image_index,
                timings={"predict": predict_duration, "act": act_duration},
            )
        )
        if latest_index is not None:
            self.current_image_index = latest_index

    def finish(self, reward: float, terminated: bool, truncated: bool) -> LiteRLSample:
        if truncated and self.steps and self.steps[-1].status == "completed":
            self.steps[-1].status = STATUS_TRUNCATED
        return LiteRLSample(
            lite_sample=self.sample,
            processed_images=list(self.sample.images),
            steps=self.steps,
            episode_return=reward,
            terminated=terminated,
            truncated=truncated,
        )


__all__ = ["MiCUAWebTrajectoryRecorder"]
