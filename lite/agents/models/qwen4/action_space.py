"""Qwen4 action spaces — the ``qwen3_8`` spaces under the ``qwen4`` key.

No action-space delta exists between the two releases: Qwen4 renders the same
expanded desktop ``computer_use`` enum (19 values, ``call_user`` replacing
``answer``) and keeps the Qwen3.5 mobile surface. Each class below is the
``qwen3_8`` space of the same grain with its registry key renamed.
"""

from __future__ import annotations

import dataclasses

from lite.agents.models.qwen3_8.action_space import (
    Qwen3_8DesktopActionSpace,
    Qwen3_8DesktopGroundingPointActionSpace,
    Qwen3_8MobileActionSpace,
    Qwen3_8MobileGroundingPointActionSpace,
)


@dataclasses.dataclass
class Qwen4DesktopActionSpace(Qwen3_8DesktopActionSpace, key=r"qwen4@(desktop|browser)"):
    """Desktop/browser ``use`` actions: the expanded 19-value enum."""


@dataclasses.dataclass
class Qwen4MobileActionSpace(Qwen3_8MobileActionSpace, key="qwen4@mobile"):
    """Mobile ``use`` actions: the Qwen3.5 mobile surface."""


@dataclasses.dataclass
class Qwen4DesktopGroundingPointActionSpace(
    Qwen3_8DesktopGroundingPointActionSpace, key=r"qwen4@(desktop|browser)@point"
):
    """Desktop/browser single-step point grounding."""


@dataclasses.dataclass
class Qwen4MobileGroundingPointActionSpace(
    Qwen3_8MobileGroundingPointActionSpace, key="qwen4@mobile@point"
):
    """Mobile single-step point grounding."""
