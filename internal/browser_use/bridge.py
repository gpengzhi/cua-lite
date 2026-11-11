"""CUA-Lite execution bridge for the external MiCUA GUI agent loop."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import Any

from PIL import Image

from lite.core.tools.calls import stamp_message_tool_call_ids
from lite.gym.types import LiteEnvObservation, LiteEnvStepResult


@dataclass
class BridgeStep:
    result: LiteEnvStepResult
    actions: list[dict[str, Any]]
    duration: float


class CuaLiteWebUseBridge:
    """Execute projected MiCUA GUI calls through a CUA-Lite environment."""

    def __init__(self, env: Any, observation: LiteEnvObservation) -> None:
        self.env = env
        self.current_image: bytes | None = observation.image
        self.episode_return = 0.0
        self.terminated = False
        self.truncated = False
        self.error: str | None = None
        self.closed = False
        self._next_call_id = 0

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    @property
    def screen_size(self) -> tuple[int, int]:
        if self.current_image is None:
            raise RuntimeError("CUA-Lite returned no current screenshot")
        with Image.open(io.BytesIO(self.current_image)) as image:
            return image.size

    async def execute(self, calls: tuple[dict[str, Any], ...]) -> BridgeStep:
        if self.closed:
            raise RuntimeError("CUA-Lite environment is closed")
        if self.error is not None:
            raise RuntimeError(f"CUA-Lite bridge failed: {self.error}")
        if self.done:
            raise RuntimeError("CUA-Lite environment has already finished")
        actions = self._stamp_calls(list(calls))
        started = time.monotonic()
        try:
            result = await self.env.step(actions)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            raise
        duration = time.monotonic() - started
        self._apply_result(result)
        return BridgeStep(result=result, actions=actions, duration=duration)

    def _apply_result(self, result: LiteEnvStepResult) -> None:
        if result.reward is not None:
            self.episode_return += float(result.reward)
        self.terminated = result.terminated
        self.truncated = result.truncated
        for tool_result in result.results:
            if tool_result.images:
                self.current_image = tool_result.images[-1]

    def _stamp_calls(self, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        assistant = {"role": "assistant", "tool_calls": calls}
        stamp_message_tool_call_ids(
            assistant,
            start=self._next_call_id,
            preserve=False,
        )
        stamped = assistant["tool_calls"]
        self._next_call_id += len(stamped)
        return stamped

    def mark_truncated(self) -> None:
        if not self.done:
            self.truncated = True

    def close(self) -> None:
        self.closed = True


__all__ = ["BridgeStep", "CuaLiteWebUseBridge"]
