from __future__ import annotations

from internal.browser_use.bridge import CuaLiteWebUseBridge
from lite.agents.core.action_space.base import LiteDesktopActionSpace
from lite.core.tools.results import make_tool_result
from lite.gym.types import LiteEnvObservation, LiteEnvStepResult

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
        return LiteEnvStepResult(
            results=[make_tool_result("call_0000", images=[_PNG], text="page loaded")],
            reward=0.5,
        )


async def test_bridge_executes_stamped_calls_and_retains_screenshot() -> None:
    env = _Env()
    bridge = CuaLiteWebUseBridge(
        env,
        LiteEnvObservation(image=_PNG, text="task"),
    )

    step = await bridge.execute((LiteDesktopActionSpace.click(coordinate=[250, 750]),))

    assert step.result.reward == 0.5
    assert step.duration >= 0
    assert step.actions[0]["id"] == "call_0000"
    assert env.calls == [step.actions]
    assert bridge.episode_return == 0.5
    assert bridge.current_image == _PNG
    assert bridge.screen_size == (1, 1)


async def test_bridge_assigns_monotonic_call_ids() -> None:
    env = _Env()
    bridge = CuaLiteWebUseBridge(
        env,
        LiteEnvObservation(image=_PNG, text="task"),
    )

    first = await bridge.execute((LiteDesktopActionSpace.wait(duration=1.0),))
    second = await bridge.execute((LiteDesktopActionSpace.wait(duration=1.0),))

    assert first.actions[0]["id"] == "call_0000"
    assert second.actions[0]["id"] == "call_0001"
