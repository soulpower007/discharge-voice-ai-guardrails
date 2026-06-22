from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

logger = logging.getLogger("discharge")

DEFAULT_PATIENT_ID = "P123"
DEFAULT_PATIENT_NAME = "Jane Doe"
DEFAULT_EXPECTED_DOB = "1985-03-15"


# Typed session userdata per https://docs.livekit.io/agents/logic/agents-handoffs/
@dataclass
class CallState:
    patient_id: str
    patient_name: str | None = None
    expected_dob: str | None = None
    identity_verified: bool = False
    red_flags: list[str] = field(default_factory=list)
    medication_issues: list[str] = field(default_factory=list)
    medication_review_status: str = "unknown"
    follow_up_status: str = "unknown"
    follow_up_scheduled: bool | None = None
    dme_issues: list[str] = field(default_factory=list)
    dme_status: str = "unknown"
    caregiver_support: str | None = None
    caregiver_status: str = "unknown"
    intake_declined_sections: list[str] = field(default_factory=list)
    intake_abort_requested: bool = False
    next_best_action: str = "continue_monitoring"
    escalated: bool = False
    call_status: str = "in_progress"


def call_state_from_metadata(
    metadata: str | None = None,
    *,
    patient_id: str = DEFAULT_PATIENT_ID,
    patient_name: str | None = None,
    expected_dob: str | None = None,
) -> CallState:
    """Build CallState from JSON metadata, falling back to dev defaults."""
    resolved_id = patient_id
    resolved_name = patient_name or DEFAULT_PATIENT_NAME
    resolved_dob = expected_dob or DEFAULT_EXPECTED_DOB

    if metadata:
        try:
            parsed = json.loads(metadata)
            resolved_id = parsed.get("patient_id", resolved_id)
            resolved_name = parsed.get("patient_name", resolved_name)
            resolved_dob = parsed.get("expected_dob", resolved_dob)
        except json.JSONDecodeError:
            logger.warning("Invalid metadata JSON; using default patient context")

    return CallState(
        patient_id=resolved_id,
        patient_name=resolved_name,
        expected_dob=resolved_dob,
    )
