"""Fara1.5 agent — one-step creation via AgentRegistry.

Mirrors :class:`Qwen3_5BaseAgent` (Fara1.5 is a Qwen3.5 fine-tune; its
chat template is the Qwen3.5 one) so ``adapter.enable_thinking`` forwards to
``apply_chat_template``. Fara1.5's adapter defaults the flag to ``True``:
the reference client never sets ``enable_thinking``, so the template default
opens the ``<think>`` block at the start of the model's turn.

Usage::

    agent = AgentRegistry.get(
        "fara_15@browser@use",
        processor=processor,
        generate_fn=generate_fn,
    )
"""

from __future__ import annotations

from dataclasses import dataclass

from lite.agents.models.qwen3_5.agent import Qwen3_5BaseAgent


@dataclass
class Fara15BaseAgent(
    Qwen3_5BaseAgent,
    key=(
        r"fara_15\.base"
        r"(@(desktop|browser)@(use|grounding\.action|grounding\.point))?"
    ),
):
    """Base class for the Fara1.5 agent family.

    Registered under a platform/task wildcard key to pair with
    :class:`Fara15BaseAdapter`'s wildcard registration — yaml-driven
    rollouts that set ``agent_id: "fara_15.base"`` resolve here
    (workflow-agnostic). Concrete subclasses below carry the platform/task
    keys (``fara_15@desktop@use`` etc.).
    """


@dataclass
class Fara15DesktopGroundingActionAgent(
    Fara15BaseAgent, key=r"fara_15@(desktop|browser)@grounding\.action"
):
    """Desktop/browser action-grounding registry entry."""
    pass


@dataclass
class Fara15DesktopGroundingPointAgent(
    Fara15BaseAgent, key=r"fara_15@(desktop|browser)@grounding\.point"
):
    """Desktop/browser point-grounding registry entry."""
    pass


@dataclass
class Fara15DesktopUseAgent(
    Fara15BaseAgent, key=r"fara_15@(desktop|browser)@use"
):
    """Desktop/browser GUI-use registry entry."""
    pass
