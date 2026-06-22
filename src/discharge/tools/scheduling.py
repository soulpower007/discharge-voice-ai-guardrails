from __future__ import annotations

import logging

from livekit.agents import RunContext, function_tool

from discharge.models.call_state import CallState

logger = logging.getLogger("discharge.tools")


@function_tool()
async def schedule_followup(
    context: RunContext,
    patient_id: str,
    specialty: str,
    preference: str,
) -> dict:
    """Request a PCP or specialist follow-up appointment for the patient."""
    logger.info(
        "Mock schedule_followup: patient_id=%s specialty=%s preference=%s",
        patient_id,
        specialty,
        preference,
    )
    state: CallState = context.session.userdata
    state.follow_up_status = "requested"
    return {
        "status": "requested",
        "specialty": specialty,
        "preference": preference,
    }
