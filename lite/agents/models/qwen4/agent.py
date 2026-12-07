"""Qwen4 agents — the ``qwen3_8`` agent classes under the ``qwen4`` key.

Each class below is the ``qwen3_8`` agent of the same surface with its registry
key renamed, so ``build_generation_prompt`` (which forwards
``adapter.enable_thinking`` to ``processor.apply_chat_template``) and the
``<think>`` replay trimming are inherited unchanged.

Usage::

    agent = AgentRegistry.get(
        "qwen4@desktop@use",
        processor=processor,
        generate_fn=generate_fn,
        adapter_kwargs={"enable_thinking": True},
    )
"""

from __future__ import annotations

from dataclasses import dataclass

from lite.agents.models.qwen3_8.agent import (
    Qwen3_8BaseAgent,
    Qwen3_8DesktopGroundingActionAgent,
    Qwen3_8DesktopGroundingPointAgent,
    Qwen3_8DesktopUseAgent,
    Qwen3_8MobileGroundingActionAgent,
    Qwen3_8MobileGroundingPointAgent,
    Qwen3_8MobileUseAgent,
)


@dataclass
class Qwen4BaseAgent(
    Qwen3_8BaseAgent,
    key=(
        r"qwen4\.base"
        r"(@(desktop|browser|mobile)"
        r"@(use|understanding|grounding\.action|grounding\.point|grounding\.bbox))?"
    ),
):
    """Workflow-agnostic Qwen4 agent. yaml rows may set ``agent_id: "qwen4.base"``."""


@dataclass
class Qwen4DesktopUseAgent(Qwen3_8DesktopUseAgent, key=r"qwen4@(desktop|browser)@use"):
    """Desktop/browser GUI-use registry entry."""


@dataclass
class Qwen4DesktopGroundingActionAgent(
    Qwen3_8DesktopGroundingActionAgent, key=r"qwen4@(desktop|browser)@grounding\.action"
):
    """Desktop/browser action-grounding registry entry."""


@dataclass
class Qwen4DesktopGroundingPointAgent(
    Qwen3_8DesktopGroundingPointAgent, key=r"qwen4@(desktop|browser)@grounding\.point"
):
    """Desktop/browser point-grounding registry entry."""


@dataclass
class Qwen4MobileUseAgent(Qwen3_8MobileUseAgent, key="qwen4@mobile@use"):
    """Mobile GUI-use registry entry."""


@dataclass
class Qwen4MobileGroundingActionAgent(
    Qwen3_8MobileGroundingActionAgent, key="qwen4@mobile@grounding.action"
):
    """Mobile action-grounding registry entry."""


@dataclass
class Qwen4MobileGroundingPointAgent(
    Qwen3_8MobileGroundingPointAgent, key="qwen4@mobile@grounding.point"
):
    """Mobile point-grounding registry entry."""
