from __future__ import annotations

import textwrap

from discharge.models.call_state import CallState

DECLINED_SECTION_LABELS = {
    "medication_review": "medication review",
    "follow_up": "follow-up scheduling",
    "dme_homecare": "equipment and homecare",
    "caregiver_support": "caregiver support",
}


def decide_next_best_action(state: CallState) -> str:
    """Choose the nurse-facing next step from collected call state."""
    if state.red_flags or state.escalated:
        return "escalate_to_nurse"
    if state.call_status == "identity_failed":
        return "verify_identity_offline"
    if state.intake_abort_requested or state.call_status == "partial":
        return "follow_up_call"
    if state.medication_issues or state.dme_issues:
        return "care_team_review"
    if state.follow_up_status in {"not_scheduled", "declined", "requested"}:
        return "schedule_follow_up"
    return "continue_monitoring"


def finalize_call_state(state: CallState) -> None:
    """Mark the call complete unless a terminal status was already set."""
    if state.call_status in {"identity_failed", "partial"}:
        return
    state.call_status = "completed"


def patient_closing_instructions(state: CallState) -> str:
    """Voice-safe spoken summary guidance for the patient."""
    findings: list[str] = []
    if state.identity_verified:
        findings.append("identity was confirmed")
    if state.medication_issues:
        findings.append(
            f"medication concerns were noted ({'; '.join(state.medication_issues)})"
        )
    elif state.medication_review_status == "patient_declined":
        findings.append("medication review was declined")
    if state.follow_up_status == "scheduled":
        findings.append("follow-up is scheduled")
    elif state.follow_up_status == "requested":
        findings.append("a follow-up appointment was requested")
    if state.dme_issues:
        findings.append(f"equipment needs were noted ({', '.join(state.dme_issues)})")
    if state.caregiver_support:
        findings.append(f"home support includes {state.caregiver_support}")

    gaps: list[str] = []
    for section in state.intake_declined_sections:
        gaps.append(DECLINED_SECTION_LABELS.get(section, section.replace("_", " ")))
    if state.intake_abort_requested or state.call_status == "partial":
        gaps.append("the call ended before all topics were covered")

    findings_text = (
        "; ".join(findings) if findings else "the check-in topics we covered"
    )
    gap_note = ""
    if gaps:
        gap_note = (
            f" Briefly note for the patient that {' and '.join(gaps)} "
            "will be shared with the care team."
        )

    next_step = {
        "escalate_to_nurse": "a nurse will follow up with them",
        "follow_up_call": "the care team will call back to finish the review",
        "care_team_review": "the care team will review the items noted today",
        "schedule_follow_up": "someone will help with scheduling follow-up",
        "verify_identity_offline": "the care team will verify identity another way",
        "continue_monitoring": "they can call their care team with any new concerns",
    }[decide_next_best_action(state)]

    return textwrap.dedent(
        f"""\
        Give a brief plain-language recap of the call for the patient.
        Mention: {findings_text}.{gap_note}
        State next steps: {next_step}.
        Thank them and say goodbye warmly.
        Use one to three short sentences. No JSON, markdown, lists, or bullet points.
        Do not mention tools, nurse notes, or internal systems.
        """
    )
