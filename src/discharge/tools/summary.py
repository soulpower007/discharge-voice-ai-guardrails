from __future__ import annotations

import logging

from livekit.agents import RunContext, function_tool

from discharge.closing import DECLINED_SECTION_LABELS, decide_next_best_action
from discharge.models.call_state import CallState

logger = logging.getLogger("discharge.tools")

NURSE_SUMMARY_FIELDS = (
    "patient_id",
    "call_status",
    "red_flags",
    "medication_issues",
    "follow_up_status",
    "dme_issues",
    "caregiver_support",
    "next_best_action",
    "summary",
)


def _build_summary_text(state: CallState) -> str:
    parts: list[str] = []
    if state.call_status == "identity_failed":
        parts.append("Identity verification failed; intake not completed.")
    elif state.call_status == "partial" or state.intake_abort_requested:
        parts.append(
            "Partial intake; patient ended call before all sections were covered."
        )
    if state.intake_declined_sections:
        declined = ", ".join(
            DECLINED_SECTION_LABELS.get(section, section.replace("_", " "))
            for section in state.intake_declined_sections
        )
        parts.append(f"Patient declined: {declined}.")
    if state.red_flags:
        parts.append(f"Patient reports {', '.join(state.red_flags)}.")
    if state.medication_issues:
        parts.append(f"Medication issues: {'; '.join(state.medication_issues)}.")
    elif state.medication_review_status == "patient_declined":
        parts.append("Patient declined medication review.")
    if state.dme_issues:
        parts.append(f"DME issues: {'; '.join(state.dme_issues)}.")
    if state.caregiver_support:
        parts.append(f"Caregiver support: {state.caregiver_support}.")
    if state.escalated:
        parts.append("Escalated to nurse.")
    return " ".join(parts) or "Routine post-discharge check-in completed."


def build_nurse_summary(state: CallState, *, patient_id: str | None = None) -> dict:
    """Build nurse-facing summary JSON from CallState."""
    resolved_patient_id = patient_id or state.patient_id
    next_best_action = decide_next_best_action(state)

    return {
        "patient_id": resolved_patient_id,
        "call_status": state.call_status,
        "red_flags": list(state.red_flags),
        "medication_issues": list(state.medication_issues),
        "follow_up_status": state.follow_up_status,
        "dme_issues": list(state.dme_issues),
        "caregiver_support": state.caregiver_support,
        "next_best_action": next_best_action,
        "summary": _build_summary_text(state),
    }


@function_tool()
async def generate_nurse_summary(
    context: RunContext,
    patient_id: str,
) -> dict:
    """Generate a structured nurse-facing summary from the current call state."""
    state: CallState = context.session.userdata
    summary = build_nurse_summary(state, patient_id=patient_id)
    state.next_best_action = summary["next_best_action"]
    logger.info("Mock generate_nurse_summary: patient_id=%s", patient_id)
    return summary
