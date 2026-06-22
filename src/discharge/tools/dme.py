from __future__ import annotations

import logging
import uuid

from livekit.agents import RunContext, function_tool

from discharge.models.call_state import CallState

logger = logging.getLogger("discharge.tools")


@function_tool()
async def create_dme_task(
    context: RunContext,
    patient_id: str,
    item: str,
    urgency: str,
) -> dict:
    """Create a coordination task for missing DME or homecare equipment."""
    task_id = f"DME-{uuid.uuid4().hex[:8]}"
    logger.info(
        "Mock create_dme_task: patient_id=%s item=%s urgency=%s task_id=%s",
        patient_id,
        item,
        urgency,
        task_id,
    )
    state: CallState = context.session.userdata
    if item not in state.dme_issues:
        state.dme_issues.append(item)
    return {"task_id": task_id, "item": item, "urgency": urgency}
