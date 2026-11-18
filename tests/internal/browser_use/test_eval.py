from __future__ import annotations

import argparse
import asyncio
import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from internal.browser_use import eval as browser_eval
from lite.core.metadata import LiteCUAMetadata
from lite.core.tools.extra_tools import LiteBrowserNavToolSet, LiteFinishToolSet
from lite.gym.types import LiteEnvObservation, LiteEnvStepResult


def _png() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (4, 3), "white").save(output, format="PNG")
    return output.getvalue()


class _CorrectionEnv:
    metadata = LiteCUAMetadata(
        dims=("browser", "use"),
        valid_actions=["click", "type", "key", "scroll", "wait"],
        extra_tool_schemas=[
            *LiteBrowserNavToolSet.get_tool_schemas(include=["back"]),
            *LiteFinishToolSet.get_tool_schemas(include=["response", "terminate"]),
        ],
    )

    def __init__(self) -> None:
        self.step_calls: list[list[dict]] = []

    async def reset(self) -> LiteEnvObservation:
        return LiteEnvObservation(image=_png(), text="Complete the task.")

    async def step(self, actions: list[dict]) -> LiteEnvStepResult:
        self.step_calls.append(actions)
        return LiteEnvStepResult(reward=1.0, terminated=True)

    async def close(self) -> None:
        pass


class _CorrectionGym:
    def __init__(self, env: _CorrectionEnv) -> None:
        self.env = env

    @staticmethod
    def finalize_env_kwargs(kwargs: dict) -> dict:
        return kwargs

    def make(self, env_key: str, **kwargs) -> _CorrectionEnv:
        return self.env


class _CorrectionAgent:
    instances: list[_CorrectionAgent] = []

    def __init__(self, **kwargs) -> None:
        self.init_kwargs = kwargs
        self.observations: list[dict] = []
        self.last_messages = []
        self.responses = [
            ("invalid", ["pyautogui.screenshot()"]),
            ("done\n[answer] corrected", ["DONE"]),
        ]
        self.__class__.instances.append(self)

    def reset(self, logger) -> None:
        pass

    def predict(self, instruction: str, observation: dict):
        self.observations.append(observation)
        return self.responses.pop(0)


class _WebArenaResponseAgent(_CorrectionAgent):
    instances: list[_WebArenaResponseAgent] = []

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.responses = [
            ("invalid", ["computer.response(text='00:54:00')"]),
            (
                "done",
                [
                    "computer.response("
                    "text='{\"task_type\":\"NAVIGATE\",\"status\":\"SUCCESS\","
                    "\"retrieved_data\":[\"00:54:00\"],\"error_details\":null}')"
                ],
            ),
        ]


class _TrajectoryLogger:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def on_step(self, data) -> None:
        pass

    def on_complete(self, sample) -> None:
        pass


def test_redacted_messages_copies_only_changed_image_paths() -> None:
    text_message = {
        "role": "system",
        "content": "instructions",
        "metadata": {"shared": True},
    }
    remote_part = {
        "type": "image_url",
        "image_url": {"url": "https://example.com/image.png", "detail": "high"},
    }
    data_part = {
        "type": "image_url",
        "image_url": {
            "url": "data:image/jpeg;base64,secret",
            "detail": "high",
        },
        "metadata": {"source": "current"},
    }
    image_message = {
        "role": "user",
        "content": [remote_part, data_part, {"type": "text", "text": "observe"}],
        "metadata": {"turn": 1},
    }
    messages = [text_message, image_message]

    redacted = browser_eval._redacted_messages(messages)

    assert redacted is not messages
    assert redacted[0] is text_message
    assert redacted[1] is not image_message
    assert redacted[1]["content"] is not image_message["content"]
    assert redacted[1]["content"][0] is remote_part
    assert redacted[1]["content"][1] is not data_part
    assert redacted[1]["content"][1]["image_url"] == {
        "url": "data:image/png;base64,[omitted]",
        "detail": "high",
    }
    assert redacted[1]["content"][1]["metadata"] is data_part["metadata"]
    assert redacted[1]["metadata"] is image_message["metadata"]
    assert data_part["image_url"]["url"] == "data:image/jpeg;base64,secret"


def test_load_summary_distinguishes_incomplete_from_unreadable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task_dir = tmp_path / "eval" / "task"
    task_dir.mkdir(parents=True)
    summary_path = task_dir / "summary.json"

    assert browser_eval._load_summary(tmp_path, "task", "eval") is None

    summary_path.write_text("{incomplete", encoding="utf-8")
    assert browser_eval._load_summary(tmp_path, "task", "eval") is None

    def unreadable(self: Path, *args, **kwargs) -> str:
        if self == summary_path:
            raise OSError("storage unavailable")
        return Path.read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", unreadable)
    with pytest.raises(OSError, match="storage unavailable"):
        browser_eval._pending_tasks(
            [("task", "eval")],
            SimpleNamespace(log_root=tmp_path),
        )
    assert task_dir.is_dir()
    assert summary_path.is_file()


@pytest.mark.asyncio
async def test_run_task_corrects_projection_error_in_same_episode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from lite.agents.core.agent import logger as logger_module

    env = _CorrectionEnv()
    _CorrectionAgent.instances.clear()
    monkeypatch.setattr(logger_module, "TrajectoryLogger", _TrajectoryLogger)
    args = SimpleNamespace(
        env_id="webharbor.webvoyager",
        env_kwargs={"max_steps": 1},
        max_steps=None,
        log_root=tmp_path,
        model_id="model",
        model_base_url="http://model",
        api_key="key",
        history_n=10,
        max_tokens=1024,
        top_p=0.95,
        temperature=1.0,
        enable_thinking=True,
        request_timeout=10.0,
        max_api_retries=1,
        retry_sleep_base=0.0,
        login_password="password",
        model_summary=False,
    )

    result = await browser_eval._run_task(
        args,
        "task",
        "eval",
        _CorrectionGym(env),
        _CorrectionAgent,
    )

    agent = _CorrectionAgent.instances[0]
    assert agent.init_kwargs["screen_size"] == (4, 3)
    assert agent.init_kwargs["valid_actions"] == [
        "click",
        "type",
        "key",
        "scroll",
        "wait",
    ]
    assert [
        schema["function"]["name"]
        for schema in agent.init_kwargs["extra_tool_schemas"]
    ] == ["back", "response", "terminate"]
    assert result["reward"] == 1.0
    assert result["error"] is None
    assert len(env.step_calls) == 1
    assert len(agent.observations) == 2
    assert "user_response" not in agent.observations[0]
    feedback = agent.observations[1]["user_response"]
    assert "was not executed" in feedback
    assert "pyautogui.screenshot is not supported" in feedback


@pytest.mark.asyncio
async def test_run_task_corrects_invalid_webarena_response_before_env_step(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from lite.agents.core.agent import logger as logger_module

    env = _CorrectionEnv()
    _WebArenaResponseAgent.instances.clear()
    monkeypatch.setattr(logger_module, "TrajectoryLogger", _TrajectoryLogger)
    args = SimpleNamespace(
        env_id="webarena_verified",
        env_kwargs={"max_steps": 1},
        max_steps=None,
        log_root=tmp_path,
        model_id="model",
        model_base_url="http://model",
        api_key="key",
        history_n=10,
        max_tokens=1024,
        top_p=0.95,
        temperature=1.0,
        enable_thinking=True,
        request_timeout=10.0,
        max_api_retries=1,
        retry_sleep_base=0.0,
        login_password="password",
        model_summary=False,
    )

    result = await browser_eval._run_task(
        args,
        "task",
        "eval",
        _CorrectionGym(env),
        _WebArenaResponseAgent,
    )

    agent = _WebArenaResponseAgent.instances[0]
    assert result["reward"] == 1.0
    assert result["error"] is None
    assert len(env.step_calls) == 1
    assert env.step_calls[0][0]["function"]["arguments"]["text"] == (
        '{"task_type":"NAVIGATE","status":"SUCCESS",'
        '"retrieved_data":["00:54:00"],"error_details":null}'
    )
    assert len(agent.observations) == 2
    assert "user_response" not in agent.observations[0]
    feedback = agent.observations[1]["user_response"]
    assert "was not executed" in feedback
    assert "WebArena response text must be valid JSON" in feedback


@pytest.mark.parametrize("env_id", ["webharbor.webvoyager", "webharbor.v1", "webarena_verified"])
def test_run_accepts_supported_environment(env_id: str) -> None:
    args = argparse.Namespace(
        env_id=env_id,
        max_attempts=0,
        head=None,
        sample=None,
    )

    with pytest.raises(ValueError, match="--max-attempts must be at least 1"):
        asyncio.run(browser_eval._run(args))


def test_run_rejects_unsupported_environment() -> None:
    args = argparse.Namespace(
        env_id="browsergym.webarena",
        max_attempts=1,
        head=None,
        sample=None,
    )

    with pytest.raises(
        ValueError,
        match=r"webarena_verified, webharbor\.v1, webharbor\.webvoyager",
    ):
        asyncio.run(browser_eval._run(args))
