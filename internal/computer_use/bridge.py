"""CUA-Lite execution bridge for the external MiCUA hybrid agent loop."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
import time
from dataclasses import dataclass
from typing import Any

from lite.agents.core.action_space.base import LiteDesktopActionSpace
from lite.core.tools.calls import make_tool_call, stamp_message_tool_call_ids
from lite.gym.types import EXECUTED_ACTIONS_INFO_KEY, LiteEnvStepResult


@dataclass
class BridgeStep:
    result: LiteEnvStepResult
    actions: list[dict[str, Any]]
    duration: float


class CuaLiteMiCUABridge:
    """Run MiCUA programs through a CUA-Lite environment."""

    def __init__(
        self,
        env: Any,
        image: bytes,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self.env = env
        self.current_image: bytes | None = image
        self.episode_return = 0.0
        self.terminated = False
        self.truncated = False
        self.error: str | None = None
        self.closed = False
        self._loop = loop
        self._next_call_id = 0
        self._pending_step: BridgeStep | None = None
        self._pending_lock = threading.Lock()

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    def run_bash(self, script: str, timeout: int) -> dict[str, Any]:
        """Synchronous MiCUA callback backed by async ``env.step``."""
        if self.closed:
            raise RuntimeError("CUA-Lite environment is closed")
        cancelled = threading.Event()
        future = asyncio.run_coroutine_threadsafe(
            self._execute_program(script, timeout, cancelled),
            self._loop,
        )
        try:
            return future.result(timeout=max(1, timeout) + 120)
        except concurrent.futures.TimeoutError as exc:
            # Coordinate with result application so the coroutine cannot publish
            # bridge state after this synchronous callback has reported failure.
            with self._pending_lock:
                cancelled.set()
            future.cancel()
            raise TimeoutError(
                "CUA-Lite program execution did not return before the bridge timeout; "
                "the execution was cancelled and its outcome is unknown"
            ) from exc

    async def _execute_program(
        self,
        script: str,
        timeout: int,
        cancelled: threading.Event,
    ) -> dict[str, Any]:
        if self.done:
            raise RuntimeError("CUA-Lite environment has already finished")
        if self._pending_step is not None:
            raise RuntimeError("Previous MiCUA program result has not been consumed")

        program = (
            "import subprocess\n"
            f"raise SystemExit(subprocess.run(['bash', '-lc', {script!r}]).returncode)\n"
        )
        code_call = make_tool_call(
            "code_exec",
            {"code": program, "timeout": max(1, int(timeout))},
        )
        actions = self._stamp_calls([code_call])
        code_call_id = actions[0]["id"]
        step = await self._execute(actions, cancelled=cancelled)
        with self._pending_lock:
            if cancelled.is_set() or self.closed:
                raise asyncio.CancelledError
            self._pending_step = step

        code_result = next(
            (result for result in step.result.results if result.tool_call_id == code_call_id),
            None,
        )
        if code_result is None:
            return {
                "output": "",
                "error": "CUA-Lite returned no result for the MiCUA program",
                "returncode": None,
            }
        metadata = code_result.metadata or {}
        returncode = metadata.get("returncode")
        if not isinstance(returncode, int):
            returncode = None
        output = code_result.text or ""
        if returncode:
            suffix = f"\n[exit {returncode}]"
            if output.endswith(suffix):
                output = output[: -len(suffix)]
        return {
            "output": output,
            "error": code_result.error or "",
            "returncode": returncode,
        }

    async def complete_predict(self, calls: tuple[dict[str, Any], ...]) -> BridgeStep:
        """Consume the program step and execute any projected finish call."""
        pending = self._take_pending_step()
        if not calls:
            if pending is not None:
                return pending
            return await self._refresh()

        if len(calls) != 1:
            raise ValueError(f"Expected at most one projected finish call, got {len(calls)}")
        if self.done:
            if pending is None:
                raise RuntimeError("MiCUA finished after the CUA-Lite episode ended")
            return pending

        finish = await self._execute(list(calls))
        return self._merge_steps(pending, finish) if pending is not None else finish

    async def _refresh(self) -> BridgeStep:
        return await self._execute(self._stamp_calls([LiteDesktopActionSpace.screenshot()]))

    async def _execute(
        self,
        actions: list[dict[str, Any]],
        *,
        cancelled: threading.Event | None = None,
    ) -> BridgeStep:
        if self.closed:
            raise RuntimeError("CUA-Lite environment is closed")
        if self.error is not None:
            raise RuntimeError(f"CUA-Lite bridge failed: {self.error}")
        if self.done:
            raise RuntimeError("CUA-Lite environment has already finished")
        started = time.monotonic()
        try:
            result = await self.env.step(actions)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            raise
        duration = time.monotonic() - started
        with self._pending_lock:
            if (cancelled is not None and cancelled.is_set()) or self.closed:
                raise asyncio.CancelledError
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

    def _take_pending_step(self) -> BridgeStep | None:
        with self._pending_lock:
            pending = self._pending_step
            self._pending_step = None
        return pending

    @staticmethod
    def _merge_steps(first: BridgeStep, second: BridgeStep) -> BridgeStep:
        first_actions = first.result.info.get(EXECUTED_ACTIONS_INFO_KEY, [])
        second_actions = second.result.info.get(EXECUTED_ACTIONS_INFO_KEY, [])
        info = {**first.result.info, **second.result.info}
        info[EXECUTED_ACTIONS_INFO_KEY] = [*first_actions, *second_actions]
        reward = None
        if first.result.reward is not None or second.result.reward is not None:
            reward = float(first.result.reward or 0.0) + float(second.result.reward or 0.0)
        result = LiteEnvStepResult(
            results=[*first.result.results, *second.result.results],
            reward=reward,
            terminated=second.result.terminated,
            truncated=first.result.truncated or second.result.truncated,
            info=info,
        )
        return BridgeStep(
            result=result,
            actions=[*first.actions, *second.actions],
            duration=first.duration + second.duration,
        )

    def mark_truncated(self) -> None:
        if not self.done:
            self.truncated = True

    def close(self) -> None:
        with self._pending_lock:
            self.closed = True


__all__ = ["BridgeStep", "CuaLiteMiCUABridge"]
