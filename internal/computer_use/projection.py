"""Project MiCUA hybrid control output to canonical CUA-Lite calls."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from lite.core.tools.extra_tools import LiteFinishToolSet

_ANSWER_RE = re.compile(r"(?:^|\n)\[answer\][ \t]*(.*)\Z", re.DOTALL)


@dataclass(frozen=True)
class ProjectedControl:
    control: str
    answer: str | None
    calls: tuple[dict[str, Any], ...]


def extract_final_answer(response: str) -> str | None:
    """Extract the answer MiCUA appends when ``terminate`` carries one."""
    match = _ANSWER_RE.search(response or "")
    if match is None:
        return None
    answer = match.group(1).strip()
    return answer or None


class MiCUAProjection:
    """Convert MiCUA rollout controls into canonical Lite finish calls."""

    def project(self, response: str, control_actions: list[str]) -> ProjectedControl:
        if control_actions == ["CODE"]:
            return ProjectedControl(control="CODE", answer=None, calls=())
        if control_actions == ["DONE"]:
            answer = extract_final_answer(response)
            call = (
                LiteFinishToolSet.response(text=answer)
                if answer is not None
                else LiteFinishToolSet.terminate(status="success")
            )
            return ProjectedControl(control="DONE", answer=answer, calls=(call,))
        if control_actions == ["FAIL"]:
            return ProjectedControl(
                control="FAIL",
                answer=None,
                calls=(
                    LiteFinishToolSet.terminate(
                        status="failure",
                        reason="MiCUA reported failure",
                    ),
                ),
            )
        if not control_actions:
            raise ValueError("MiCUA requested user input, but ask_user is disabled")
        raise ValueError(f"Unsupported MiCUA control actions: {control_actions!r}")


__all__ = [
    "MiCUAProjection",
    "ProjectedControl",
    "extract_final_answer",
]
