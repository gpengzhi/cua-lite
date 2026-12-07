"""Guards for the Qwen4-35B-A3B entry that rides the qwen3_8 family.

Qwen4 has a new architecture and tokenizer but the same XML tool-call /
``<think>`` wire as Qwen3.8, so it intentionally reuses the qwen3_8 adapter
stack. These tests pin the two things that make that reuse safe:

  * the factory routes Qwen4 to qwen3_8, and the configs assume an external
    Qwen4-capable SGLang server (the build pinned in this repo cannot load
    ``qwen4_moe``);
  * every shipped Qwen4 config keeps thinking on and
    ``skip_special_tokens=false``. Qwen4 marks ``<tool_call>`` / ``<think>`` /
    ``</think>`` as special tokens, so SGLang's default would silently erase
    the tool-call markup.

Run:
    uv run pytest tests/agents/models/qwen3_8/test_qwen4_family.py -q
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import yaml

from lite.agents.factory import LOCAL_AGENTS, make
from lite.agents.models.qwen3_8.adapter import Qwen3_8DesktopUseAdapter
from lite.core import LiteCUAMetadata
from lite.utils.path import project_root

_QWEN4_DIR = project_root() / "scripts/configs/qwen4/default"


def test_qwen4_factory_entry_rides_qwen3_8() -> None:
    assert LOCAL_AGENTS["Qwen/Qwen4-35B-A3B"] == {
        "agent_id": "qwen3_8",
        "engine_kwargs": {"tp_size": 2},
    }


def test_qwen4_configs_keep_thinking_and_special_tokens() -> None:
    paths = sorted(_QWEN4_DIR.glob("*.yaml"))
    assert paths, f"no Qwen4 eval configs under {_QWEN4_DIR}"
    for path in paths:
        cfg = yaml.safe_load(path.read_text())
        assert cfg["agent_id"] == "qwen3_8", path
        agent_kwargs = cfg.get("agent_kwargs") or {}
        assert agent_kwargs.get("enable_thinking") is True, path
        sampling = agent_kwargs.get("sampling_kwargs") or {}
        assert sampling.get("skip_special_tokens") is False, path
        assert sampling.get("max_new_tokens", 0) >= 8192, path


def test_qwen4_makes_the_qwen3_8_desktop_adapter() -> None:
    env = SimpleNamespace(
        metadata=LiteCUAMetadata(
            dims=(
                LiteCUAMetadata.Platform.DESKTOP.value,
                LiteCUAMetadata.TaskType.USE.value,
            )
        )
    )

    agent = make(
        "Qwen/Qwen4-35B-A3B",
        env=env,
        processor=MagicMock(),
        generate_fn=lambda **_: None,
    )

    assert isinstance(agent.adapter, Qwen3_8DesktopUseAdapter)
