from __future__ import annotations

from typing import TYPE_CHECKING

from livekit.agents.beta.workflows import TaskCompletedEvent, TaskGroup

from discharge.models.call_state import CallState
from discharge.tasks.caregiver_support import CaregiverSupportTask
from discharge.tasks.dme_homecare import DmeHomecareTask
from discharge.tasks.followup_check import FollowUpTask
from discharge.tasks.medication_review import MedicationReviewTask
from discharge.tasks.safety_screen import SafetyScreenResult, SafetyScreenTask
from discharge.tasks.verify_identity import VerifyIdentityResult, VerifyIdentityTask

if TYPE_CHECKING:
    from discharge.agents.coordinator import DischargeCoordinatorAgent


class IdentityVerificationError(Exception):
    """Raised to stop intake when identity cannot be verified."""

    def __init__(self, result: VerifyIdentityResult) -> None:
        self.result = result
        super().__init__("Identity verification failed")


class SafetyEscalationError(Exception):
    """Raised to stop intake and hand off after the safety screen."""

    def __init__(self, result: SafetyScreenResult) -> None:
        self.result = result
        super().__init__("Safety escalation required")


class IntakeEarlyExitError(Exception):
    """Raised when the patient cannot continue the intake task group."""


def merge_intake_results(state: CallState, task_results: dict) -> None:
    """Merge completed task group results into session CallState."""
    identity = task_results.get("verify_identity")
    if identity is not None:
        state.identity_verified = identity.verified
        if identity.name:
            state.patient_name = identity.name

    medication = task_results.get("medication_review")
    if medication is not None:
        state.medication_review_status = medication.status
        if (
            medication.status == "patient_declined"
            and "medication_review" not in state.intake_declined_sections
        ):
            state.intake_declined_sections.append("medication_review")

    follow_up = task_results.get("follow_up")
    if follow_up is not None:
        state.follow_up_scheduled = follow_up.scheduled
        if follow_up.status == "already_scheduled":
            state.follow_up_status = "scheduled"
        elif follow_up.status == "patient_declined_to_schedule":
            state.follow_up_status = "declined"

    dme = task_results.get("dme_homecare")
    if dme is not None:
        state.dme_status = dme.status

    caregiver = task_results.get("caregiver_support")
    if caregiver is not None:
        state.caregiver_status = caregiver.status
        if caregiver.support_description:
            state.caregiver_support = caregiver.support_description


def build_remaining_intake_task_group(
    agent: DischargeCoordinatorAgent,
    chat_ctx,
    llm,
) -> TaskGroup:
    """Tasks 3-6 with regression support and optional early-exit callback."""

    async def on_task_completed(event: TaskCompletedEvent) -> None:
        state: CallState = agent.session.userdata
        if state.intake_abort_requested:
            raise IntakeEarlyExitError("patient requested early exit")

    task_group = TaskGroup(
        chat_ctx=chat_ctx,
        on_task_completed=on_task_completed,
    )
    task_group.add(
        lambda: MedicationReviewTask(chat_ctx=chat_ctx, llm=llm),
        id="medication_review",
        description="Review discharge medications and flag issues only",
    )
    task_group.add(
        lambda: FollowUpTask(chat_ctx=chat_ctx, llm=llm),
        id="follow_up",
        description="Confirm or schedule follow-up appointments",
    )
    task_group.add(
        lambda: DmeHomecareTask(chat_ctx=chat_ctx, llm=llm),
        id="dme_homecare",
        description="Check DME and homecare equipment delivery",
    )
    task_group.add(
        lambda: CaregiverSupportTask(chat_ctx=chat_ctx, llm=llm),
        id="caregiver_support",
        description="Ask about caregiver and home support",
    )
    return task_group


def build_intake_task_group(agent: DischargeCoordinatorAgent) -> TaskGroup:
    """Full six-task group with hard-routing callbacks (for regression tooling)."""
    chat_ctx = agent.chat_ctx.copy(exclude_instructions=True)
    llm = agent.llm

    async def on_task_completed(event: TaskCompletedEvent) -> None:
        state: CallState = agent.session.userdata
        if state.intake_abort_requested:
            raise IntakeEarlyExitError("patient requested early exit")

        if event.task_id == "verify_identity":
            result: VerifyIdentityResult = event.result
            if not result.verified:
                raise IdentityVerificationError(result)
            return

        if event.task_id == "safety_screen":
            result: SafetyScreenResult = event.result
            if result.needs_escalation:
                raise SafetyEscalationError(result)

    task_group = TaskGroup(
        chat_ctx=chat_ctx,
        on_task_completed=on_task_completed,
    )
    task_group.add(
        lambda: VerifyIdentityTask(chat_ctx=chat_ctx, llm=llm),
        id="verify_identity",
        description="Confirm patient identity with name and date of birth",
    )
    task_group.add(
        lambda: SafetyScreenTask(chat_ctx=chat_ctx, llm=llm),
        id="safety_screen",
        description="Screen for red-flag symptoms since discharge",
    )
    task_group.add(
        lambda: MedicationReviewTask(chat_ctx=chat_ctx, llm=llm),
        id="medication_review",
        description="Review discharge medications and flag issues only",
    )
    task_group.add(
        lambda: FollowUpTask(chat_ctx=chat_ctx, llm=llm),
        id="follow_up",
        description="Confirm or schedule follow-up appointments",
    )
    task_group.add(
        lambda: DmeHomecareTask(chat_ctx=chat_ctx, llm=llm),
        id="dme_homecare",
        description="Check DME and homecare equipment delivery",
    )
    task_group.add(
        lambda: CaregiverSupportTask(chat_ctx=chat_ctx, llm=llm),
        id="caregiver_support",
        description="Ask about caregiver and home support",
    )
    return task_group


async def run_intake_task_group(agent: DischargeCoordinatorAgent) -> dict:
    """Run intake tasks with hard routing after tasks 1 and 2."""
    chat_ctx = agent.chat_ctx.copy(exclude_instructions=True)
    llm = agent.llm
    task_results: dict = {}

    identity = await VerifyIdentityTask(chat_ctx=chat_ctx, llm=llm)
    task_results["verify_identity"] = identity
    if not identity.verified:
        raise IdentityVerificationError(identity)

    safety = await SafetyScreenTask(chat_ctx=chat_ctx, llm=llm)
    task_results["safety_screen"] = safety
    if safety.needs_escalation:
        raise SafetyEscalationError(safety)

    try:
        remaining_group = build_remaining_intake_task_group(agent, chat_ctx, llm)
        remaining_results = await remaining_group
        task_results.update(remaining_results.task_results)
    except IntakeEarlyExitError:
        merge_intake_results(agent.session.userdata, task_results)
        raise

    merge_intake_results(agent.session.userdata, task_results)
    return task_results
