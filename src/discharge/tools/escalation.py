from __future__ import annotations

import logging

from livekit.agents import RunContext, function_tool

from discharge.models.call_state import CallState

logger = logging.getLogger("discharge.tools")


@function_tool()
async def escalate_to_nurse(
    context: RunContext,
    patient_id: str,
    reason: str,
    red_flags: list[str],
) -> dict:
    """Escalate to nurse triage. Use when red-flag symptoms are reported or when
    [POLICY: RED FLAG] or [POLICY: CLINICAL ESCALATION] is in context."""
    logger.info(
        "Mock escalate_to_nurse: patient_id=%s reason=%s red_flags=%s",
        patient_id,
        reason,
        red_flags,
    )
    state: CallState = context.session.userdata
    state.escalated = True
    state.next_best_action = "escalate_to_nurse"
    for flag in red_flags:
        if flag not in state.red_flags:
            state.red_flags.append(flag)
    return {"status": "escalated", "queue": "nurse_triage"}
