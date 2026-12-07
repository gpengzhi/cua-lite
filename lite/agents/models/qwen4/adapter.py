"""Qwen4 adapters — the ``qwen3_8`` stack under the ``qwen4`` key.

Qwen4-35B-A3B is a different architecture (``model_type: "qwen4_moe"``) with its
own tiktoken tokenizer, but it renders and parses the same XML wire as Qwen3.8:
``<tool_call>`` / ``<function=...>`` / ``<parameter=...>``, a native ``<think>``
block, and the expanded desktop ``computer_use`` enum. Every class below is the
``qwen3_8`` adapter of the same surface with its registry key renamed, and the
family exists so ``--agent-id`` and the eval matrix name the checkpoint's own
family instead of its wire ancestor.

Each adapter binds the Qwen4-owned action space of its grain
(:mod:`lite.agents.models.qwen4.action_space`) rather than the ``qwen3_8``
instance it inherits, so a future Qwen4 action-space delta reaches the rollout
without touching these classes.

The one rollout fact this family owns lives at the config boundary, not here:
Qwen4 marks ``<tool_call>``, ``<think>`` and ``</think>`` as SPECIAL tokens, so
its eval configs must set ``sampling_kwargs.skip_special_tokens=false`` or
SGLang drops the tool-call markup. See `/lite/agents/models/README.md`.
"""

from __future__ import annotations

import dataclasses

from lite.agents.core.action_space import BaseActionSpace
from lite.agents.core.adapter import AgentAdapterRegistry, AsIsAdapter
from lite.agents.models.qwen3_8.adapter import (
    Qwen3_8BaseAdapter,
    Qwen3_8DesktopGroundingActionAdapter,
    Qwen3_8DesktopGroundingPointAdapter,
    Qwen3_8DesktopUseAdapter,
    Qwen3_8MobileGroundingActionAdapter,
    Qwen3_8MobileGroundingPointAdapter,
    Qwen3_8MobileUseAdapter,
)
from lite.agents.models.qwen4.action_space import (
    Qwen4DesktopActionSpace,
    Qwen4DesktopGroundingPointActionSpace,
    Qwen4MobileActionSpace,
    Qwen4MobileGroundingPointActionSpace,
)


@dataclasses.dataclass
class Qwen4BaseAdapter(
    Qwen3_8BaseAdapter,
    key=(
        r"qwen4\.base"
        r"(@(desktop|browser|mobile)"
        r"@(use|understanding|grounding\.action|grounding\.point|grounding\.bbox))?"
    ),
):
    """Workflow-agnostic Qwen4 adapter.

    Adds nothing to :class:`Qwen3_8BaseAdapter` but the registry key: the XML
    tools section, inline XML tool_call rendering, message order, and
    ``enable_thinking`` forwarding are all identical between the two releases.
    yaml-driven rollouts that set ``agent_id: "qwen4.base"`` resolve here.
    """


@dataclasses.dataclass
class Qwen4DesktopGroundingActionAdapter(
    Qwen3_8DesktopGroundingActionAdapter, key=r"qwen4@(desktop|browser)@grounding\.action"
):
    """Desktop+browser grounding/action: expanded enum, single turn. SFT replay only."""

    action_space: BaseActionSpace = dataclasses.field(default_factory=Qwen4DesktopActionSpace)


@dataclasses.dataclass
class Qwen4DesktopGroundingPointAdapter(
    Qwen3_8DesktopGroundingPointAdapter, key=r"qwen4@(desktop|browser)@grounding\.point"
):
    """Desktop+browser single-step point grounding."""

    action_space: BaseActionSpace = dataclasses.field(
        default_factory=Qwen4DesktopGroundingPointActionSpace
    )


@dataclasses.dataclass
class Qwen4DesktopUseAdapter(Qwen3_8DesktopUseAdapter, key=r"qwen4@(desktop|browser)@use"):
    """Desktop+browser ``use``: expanded action enum, Qwen3.5 history protocol."""

    action_space: BaseActionSpace = dataclasses.field(default_factory=Qwen4DesktopActionSpace)


@dataclasses.dataclass
class Qwen4MobileGroundingActionAdapter(
    Qwen3_8MobileGroundingActionAdapter, key="qwen4@mobile@grounding.action"
):
    """Mobile grounding/action: full mobile vocabulary. SFT replay only."""

    action_space: BaseActionSpace = dataclasses.field(default_factory=Qwen4MobileActionSpace)


@dataclasses.dataclass
class Qwen4MobileGroundingPointAdapter(
    Qwen3_8MobileGroundingPointAdapter, key="qwen4@mobile@grounding.point"
):
    """Mobile single-step point grounding."""

    action_space: BaseActionSpace = dataclasses.field(
        default_factory=Qwen4MobileGroundingPointActionSpace
    )


@dataclasses.dataclass
class Qwen4MobileUseAdapter(Qwen3_8MobileUseAdapter, key="qwen4@mobile@use"):
    """Mobile ``use``: Qwen3.5 mobile surface, no smart-resize."""

    action_space: BaseActionSpace = dataclasses.field(default_factory=Qwen4MobileActionSpace)


AgentAdapterRegistry.register(r"qwen4@(desktop|browser|mobile)@understanding", AsIsAdapter)
AgentAdapterRegistry.register(r"qwen4@(desktop|browser|mobile)@grounding\.bbox", AsIsAdapter)
