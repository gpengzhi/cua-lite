from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from unittest.mock import patch

from internal.computer_use.bridge import CuaLiteMiCUABridge
from internal.computer_use.projection import MiCUAProjection
from lite.core.tools.results import make_tool_result
from lite.gym.types import LiteEnvStepResult

_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDAT\x08\xd7c\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82"
)


class _Env:
    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    async def step(self, actions: list[dict]) -> LiteEnvStepResult:
        self.calls.append(actions)
        results = []
        for action in actions:
            name = action["function"]["name"]
            if name == "code_exec":
                results.append(
                    make_tool_result(
                        action["id"],
                        text="program output",
                        metadata={"returncode": 0, "timed_out": False},
                        images=[_PNG],
                    )
                )
            elif name == "computer":
                results.append(make_tool_result(action["id"], images=[_PNG]))
        finish = actions[-1]["function"]["name"] in {"response", "terminate"}
        return LiteEnvStepResult(results=results, terminated=finish)


def test_program_execution_round_trips_through_lite_env() -> None:
    async def run() -> None:
        env = _Env()
        bridge = CuaLiteMiCUABridge(env, _PNG, asyncio.get_running_loop())
        holder: dict = {}

        def execute() -> None:
            holder.update(bridge.run_bash("printf test", 90))

        thread = threading.Thread(target=execute)
        thread.start()
        while thread.is_alive():
            await asyncio.sleep(0.001)
        thread.join()

        assert holder == {"output": "program output", "error": "", "returncode": 0}
        assert [call["function"]["name"] for call in env.calls[0]] == ["code_exec"]
        arguments = env.calls[0][0]["function"]["arguments"]
        assert arguments["timeout"] == 90
        assert arguments["code"] == (
            "import subprocess\n"
            "raise SystemExit(subprocess.run(['bash', '-lc', 'printf test']).returncode)\n"
        )
        step = await bridge.complete_predict(())
        assert step.result.results[-1].images == [_PNG]
        assert bridge.current_image == _PNG

    asyncio.run(run())


def test_timed_out_program_cannot_publish_late_bridge_state() -> None:
    class DelayedEnv:
        def __init__(self) -> None:
            self.started = threading.Event()
            self.release = asyncio.Event()
            self.cancelled = asyncio.Event()

        async def step(self, actions: list[dict]) -> LiteEnvStepResult:
            self.started.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled.set()
                raise
            return LiteEnvStepResult(
                results=[
                    make_tool_result(
                        actions[0]["id"],
                        text="late output",
                        metadata={"returncode": 0},
                        images=[b"late image"],
                    )
                ],
                reward=1.0,
                terminated=True,
            )

    async def run() -> None:
        env = DelayedEnv()
        bridge = CuaLiteMiCUABridge(env, _PNG, asyncio.get_running_loop())
        errors: list[BaseException] = []

        def execute() -> None:
            try:
                bridge.run_bash("printf late", 1)
            except BaseException as exc:
                errors.append(exc)

        def time_out_after_start(future, timeout=None):
            assert env.started.wait(timeout=1)
            raise concurrent.futures.TimeoutError

        with patch.object(
            concurrent.futures.Future,
            "result",
            autospec=True,
            side_effect=time_out_after_start,
        ):
            thread = threading.Thread(target=execute)
            thread.start()
            while thread.is_alive():
                await asyncio.sleep(0.001)
            thread.join()

        await asyncio.wait_for(env.cancelled.wait(), timeout=1)
        env.release.set()
        await asyncio.sleep(0)

        assert len(errors) == 1
        assert isinstance(errors[0], TimeoutError)
        assert bridge.episode_return == 0.0
        assert not bridge.done
        assert bridge.current_image == _PNG
        assert bridge._take_pending_step() is None

    asyncio.run(run())


def test_projected_answer_is_executed_by_lite_env() -> None:
    async def run() -> None:
        env = _Env()
        bridge = CuaLiteMiCUABridge(env, _PNG, asyncio.get_running_loop())
        projected = MiCUAProjection().project("[answer] 42", ["DONE"])

        step = await bridge.complete_predict(projected.calls)

        assert step.result.terminated
        assert env.calls[-1][0]["function"] == {
            "name": "response",
            "arguments": {"text": "42"},
        }

    asyncio.run(run())


def test_program_termination_executes_code_then_lite_finish_call() -> None:
    async def run() -> None:
        env = _Env()
        bridge = CuaLiteMiCUABridge(env, _PNG, asyncio.get_running_loop())

        thread = threading.Thread(target=bridge.run_bash, args=("printf terminate", 90))
        thread.start()
        while thread.is_alive():
            await asyncio.sleep(0.001)
        thread.join()

        projected = MiCUAProjection().project("<code>terminate()</code>", ["DONE"])
        step = await bridge.complete_predict(projected.calls)

        assert [[call["function"]["name"] for call in calls] for calls in env.calls] == [
            ["code_exec"],
            ["terminate"],
        ]
        assert step.result.terminated
        assert len(step.result.results) == 1
        assert step.actions[0]["function"]["name"] == "code_exec"
        assert step.actions[1]["function"] == {
            "name": "terminate",
            "arguments": {"status": "success"},
        }

    asyncio.run(run())
