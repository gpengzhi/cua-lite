"""Guards for the Qwen4-35B-A3B family.

Qwen4 is a new architecture with its own tiktoken tokenizer, but it keeps the
Qwen3.8 XML tool-call / ``<think>`` wire. The ``qwen4`` family therefore
subclasses the ``qwen3_8`` classes and re-declares only the registry keys.
These tests pin the things that make that reuse safe:

  * the factory routes Qwen4 to ``qwen4`` and pins the four-card deployment;
  * every ``use`` row resolves a ``qwen4`` adapter that IS a ``qwen3_8``
    adapter (the inheritance is the contract, not a copy that can drift), and
    every adapter binds the Qwen4-owned action space of its grain;
  * every shipped Qwen4 config keeps thinking on and
    ``skip_special_tokens=false``. Qwen4 marks ``<tool_call>`` / ``<think>`` /
    ``</think>`` as special tokens, so SGLang's default would silently erase
    the tool-call markup.

Run:
    uv run pytest tests/agents/models/qwen4 -q
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from lite.agents.factory import LOCAL_AGENTS, make
from lite.agents.models.qwen3_8.adapter import (
    Qwen3_8DesktopUseAdapter,
    Qwen3_8MobileUseAdapter,
)
from lite.agents.models.qwen4.action_space import (
    Qwen4DesktopActionSpace,
    Qwen4DesktopGroundingPointActionSpace,
    Qwen4MobileActionSpace,
    Qwen4MobileGroundingPointActionSpace,
)
from lite.agents.models.qwen4.adapter import (
    Qwen4DesktopGroundingActionAdapter,
    Qwen4DesktopGroundingPointAdapter,
    Qwen4DesktopUseAdapter,
    Qwen4MobileGroundingActionAdapter,
    Qwen4MobileGroundingPointAdapter,
    Qwen4MobileUseAdapter,
)
from lite.core import LiteCUAMetadata
from lite.utils.path import project_root

_QWEN4_DIR = project_root() / "scripts/configs/qwen4/default"


def _make(platform: LiteCUAMetadata.Platform):
    env = SimpleNamespace(
        metadata=LiteCUAMetadata(dims=(platform.value, LiteCUAMetadata.TaskType.USE.value))
    )
    return make(
        "Qwen/Qwen4-35B-A3B",
        env=env,
        processor=MagicMock(),
        generate_fn=lambda **_: None,
    )


def test_qwen4_factory_entry_uses_the_qwen4_family() -> None:
    assert LOCAL_AGENTS["Qwen/Qwen4-35B-A3B"] == {
        "agent_id": "qwen4",
        "engine_kwargs": {"tp_size": 4},
    }


def test_qwen4_configs_keep_thinking_and_special_tokens() -> None:
    paths = sorted(_QWEN4_DIR.rglob("*.yaml"))
    assert paths, f"no Qwen4 eval configs under {_QWEN4_DIR}"
    for path in paths:
        cfg = yaml.safe_load(path.read_text())
        assert cfg["agent_id"] == "qwen4", path
        agent_kwargs = cfg.get("agent_kwargs") or {}
        assert agent_kwargs.get("enable_thinking") is True, path
        sampling = agent_kwargs.get("sampling_kwargs") or {}
        assert sampling.get("skip_special_tokens") is False, path
        assert sampling.get("max_new_tokens", 0) >= 8192, path


@pytest.mark.parametrize(
    ("platform", "expected"),
    [
        (LiteCUAMetadata.Platform.DESKTOP, Qwen4DesktopUseAdapter),
        (LiteCUAMetadata.Platform.BROWSER, Qwen4DesktopUseAdapter),
        (LiteCUAMetadata.Platform.MOBILE, Qwen4MobileUseAdapter),
    ],
)
def test_qwen4_use_rows_resolve_the_qwen4_adapter(platform, expected) -> None:
    agent = _make(platform)

    assert type(agent.adapter) is expected


@pytest.mark.parametrize(
    ("qwen4_cls", "qwen3_8_cls"),
    [
        (Qwen4DesktopUseAdapter, Qwen3_8DesktopUseAdapter),
        (Qwen4MobileUseAdapter, Qwen3_8MobileUseAdapter),
    ],
)
def test_qwen4_adapters_subclass_their_qwen3_8_counterpart(qwen4_cls, qwen3_8_cls) -> None:
    """The family renames keys; it must not fork the wire implementation."""
    assert issubclass(qwen4_cls, qwen3_8_cls)
    assert qwen4_cls is not qwen3_8_cls


@pytest.mark.parametrize(
    "adapter_cls,space_cls",
    [
        (Qwen4DesktopUseAdapter, Qwen4DesktopActionSpace),
        (Qwen4DesktopGroundingActionAdapter, Qwen4DesktopActionSpace),
        (Qwen4DesktopGroundingPointAdapter, Qwen4DesktopGroundingPointActionSpace),
        (Qwen4MobileUseAdapter, Qwen4MobileActionSpace),
        (Qwen4MobileGroundingActionAdapter, Qwen4MobileActionSpace),
        (Qwen4MobileGroundingPointAdapter, Qwen4MobileGroundingPointActionSpace),
    ],
    ids=lambda x: getattr(x, "__name__", x),
)
def test_qwen4_adapters_bind_the_qwen4_action_spaces(adapter_cls, space_cls) -> None:
    """A Qwen4 adapter must instantiate the Qwen4 space, not its parent's.

    Binding the inherited ``qwen3_8`` space would make
    :mod:`lite.agents.models.qwen4.action_space` a registry-only alias: a future
    Qwen4 action-space delta would not reach the rollout.
    """
    assert isinstance(adapter_cls().action_space, space_cls)
    assert type(adapter_cls().action_space) is space_cls
