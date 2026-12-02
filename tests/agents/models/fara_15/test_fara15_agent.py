"""
Tests for the Fara1.5 core agent + factory wiring.

Covers:
  1. Agent registry resolution (``fara_15@(desktop|browser)@...`` keys)
  2. Agent auto-resolves the matching Fara1.5 adapter
  3. ``LOCAL_AGENTS`` launch entries + ``compose_key`` composition

Run:
    uv run pytest tests/agents/models/fara_15/test_fara15_agent.py -v
"""

from __future__ import annotations

from lite.agents.core.agent import AgentRegistry
from lite.agents.factory import LOCAL_AGENTS
from lite.agents.models.fara_15.adapter import (
    _FARA15_CRITICAL_POINTS,
    _FARA15_IDENTITY,
    Fara15DesktopGroundingActionAdapter,
    Fara15DesktopGroundingPointAdapter,
    Fara15DesktopUseAdapter,
)
from lite.agents.models.fara_15.agent import (
    Fara15DesktopGroundingActionAgent,
    Fara15DesktopGroundingPointAgent,
    Fara15DesktopUseAgent,
)
from lite.utils.registry import compose_key


async def _dummy_generate(**kwargs):
    return {"response": ""}


# =============================================================================
# 1. Agent registry resolution
# =============================================================================


class TestAgentRegistry:
    def test_resolves_desktop_and_browser_use(self):
        for key in ("fara_15@desktop@use", "fara_15@browser@use"):
            agent = AgentRegistry.get(key, generate_fn=_dummy_generate)
            assert isinstance(agent, Fara15DesktopUseAgent)

    def test_resolves_grounding_action(self):
        agent = AgentRegistry.get("fara_15@browser@grounding.action", generate_fn=_dummy_generate)
        assert isinstance(agent, Fara15DesktopGroundingActionAgent)

    def test_resolves_grounding_point(self):
        agent = AgentRegistry.get("fara_15@desktop@grounding.point", generate_fn=_dummy_generate)
        assert isinstance(agent, Fara15DesktopGroundingPointAgent)
        assert isinstance(agent.adapter, Fara15DesktopGroundingPointAdapter)


# =============================================================================
# 2. Agent adapter auto-resolution
# =============================================================================


class TestAgentAdapterResolution:
    def test_use_adapter(self):
        agent = AgentRegistry.get("fara_15@browser@use", generate_fn=_dummy_generate)
        assert isinstance(agent.adapter, Fara15DesktopUseAdapter)
        # Identity + critical points; render_step appends the tools framing.
        assert agent.adapter.system_prompt == (
            f"{_FARA15_IDENTITY}\n\n{_FARA15_CRITICAL_POINTS}"
        )
        # The reference leaves the think channel open.
        assert agent.adapter.enable_thinking is True

    def test_grounding_action_adapter(self):
        agent = AgentRegistry.get("fara_15@browser@grounding.action", generate_fn=_dummy_generate)
        assert isinstance(agent.adapter, Fara15DesktopGroundingActionAdapter)


# =============================================================================
# 3. Factory launch entries
# =============================================================================


class TestFactoryEntry:
    def test_local_agents_has_fara_15_family(self):
        assert LOCAL_AGENTS["microsoft/Fara1.5-4B"] == {"agent_id": "fara_15"}
        assert LOCAL_AGENTS["microsoft/Fara1.5-9B"] == {"agent_id": "fara_15"}
        # 27B is the one scale that needs tensor parallelism.
        assert LOCAL_AGENTS["microsoft/Fara1.5-27B"] == {
            "agent_id": "fara_15", "engine_kwargs": {"tp_size": 2},
        }

    def test_compose_agent_key_browser_use(self):
        assert compose_key("fara_15", "browser", "use") == "fara_15@browser@use"

    def test_compose_agent_key_grounding_action(self):
        assert compose_key("fara_15", "desktop", "grounding.action") == \
            "fara_15@desktop@grounding.action"
