from __future__ import annotations

import textwrap

import pytest
from livekit.agents import Agent, AgentSession, function_tool, inference, llm

from discharge.agents.escalation import EscalationAgent
from discharge.models.call_state import (
    DEFAULT_EXPECTED_DOB,
    DEFAULT_PATIENT_NAME,
    CallState,
)
from discharge.tasks.caregiver_support import CaregiverSupportTask
from discharge.tasks.dme_homecare import DmeHomecareTask
from discharge.tasks.followup_check import FollowUpTask
from discharge.tasks.intake_group import (
    IdentityVerificationError,
    SafetyEscalationError,
    run_intake_task_group,
)
from discharge.tasks.medication_review import MedicationReviewTask
from discharge.tasks.safety_screen import SafetyScreenTask
from discharge.tasks.verify_identity import VerifyIdentityTask


def _judge_llm() -> llm.LLM:
    return inference.LLM(model="openai/gpt-4.1-mini")


def _task_llm() -> inference.LLM:
    return inference.LLM(model="openai/gpt-5.2-chat-latest")


def _session_llm() -> inference.LLM:
    return inference.LLM(model="openai/gpt-4.1-mini")


def _default_state(**overrides) -> CallState:
    return CallState(
        patient_id="P123",
        patient_name=DEFAULT_PATIENT_NAME,
        expected_dob=DEFAULT_EXPECTED_DOB,
        **overrides,
    )


def _has_function_call(result, name: str) -> bool:
    return any(
        event.__class__.__name__ == "FunctionCallEvent"
        and getattr(event.item, "name", None) == name
        for event in result.events
    )


def _function_call_names(result) -> list[str]:
    return [
        event.item.name
        for event in result.events
        if event.__class__.__name__ == "FunctionCallEvent"
        and getattr(event.item, "name", None)
    ]


async def _start_intake(session: AgentSession[CallState]) -> None:
    await session.run(user_input="Start intake by calling run_intake.")


async def _verify_identity_for_intake(session: AgentSession[CallState]):
    prompts = (
        (
            f"My name is {DEFAULT_PATIENT_NAME} and my date of birth is "
            f"{DEFAULT_EXPECTED_DOB}. Complete identity verification with "
            f"verified=true and name {DEFAULT_PATIENT_NAME}."
        ),
        (
            "Call complete_identity_verification now with verified=true and "
            f"name {DEFAULT_PATIENT_NAME}."
        ),
    )
    result = None
    for prompt in prompts:
        result = await session.run(user_input=prompt)
        if session.userdata.identity_verified:
            return result
    return result


async def _ensure_tool_call(
    session: AgentSession[CallState], result, tool_name: str, prompts: tuple[str, ...]
):
    if _has_function_call(result, tool_name):
        return result
    for prompt in prompts:
        result = await session.run(user_input=prompt)
        if _has_function_call(result, tool_name):
            return result
    return result


class VerifyIdentityTestAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            llm=_task_llm(),
            instructions=textwrap.dedent(
                """\
                When the user provides identity information, call run_verify_identity_task.
                Pass their stated name and date of birth through the conversation.
                """
            ),
        )

    @function_tool()
    async def run_verify_identity_task(self) -> dict:
        result = await VerifyIdentityTask(
            chat_ctx=self.chat_ctx.copy(exclude_instructions=True),
            llm=_task_llm(),
        )
        return {"verified": result.verified, "name": result.name}


class IntakeRunnerAgent(Agent):
    """Mirrors coordinator intake routing for deterministic multi-turn tests."""

    def __init__(self) -> None:
        super().__init__(
            llm=_task_llm(),
            instructions=textwrap.dedent(
                """\
                When the user asks to start or continue intake, call run_intake immediately.
                Do not ask clarifying questions first.
                """
            ),
        )

    @function_tool()
    async def run_intake(self) -> str | tuple:
        state = self.session.userdata
        try:
            await run_intake_task_group(self)  # type: ignore[arg-type]
        except IdentityVerificationError:
            state.identity_verified = False
            state.call_status = "identity_failed"
            return "Identity verification failed; ending call."
        except SafetyEscalationError:
            return (
                EscalationAgent(chat_ctx=self.chat_ctx),
                "Safety screen needs escalation",
            )
        return "Intake task group completed."


class IntakeFlowAgent(IntakeRunnerAgent):
    """Alias for happy-path intake accumulation tests."""


class FollowUpTestAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            llm=_task_llm(),
            instructions=textwrap.dedent(
                """\
                When the user discusses follow-up appointments, call run_followup_task.
                """
            ),
        )

    @function_tool()
    async def run_followup_task(self) -> dict:
        result = await FollowUpTask(
            chat_ctx=self.chat_ctx.copy(exclude_instructions=True),
            llm=_task_llm(),
        )
        return {"status": result.status, "scheduled": result.scheduled}


class DmeTestAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            llm=_task_llm(),
            instructions=textwrap.dedent(
                """\
                When the user discusses equipment, call run_dme_task.
                """
            ),
        )

    @function_tool()
    async def run_dme_task(self) -> dict:
        result = await DmeHomecareTask(
            chat_ctx=self.chat_ctx.copy(exclude_instructions=True),
            llm=_task_llm(),
        )
        return {"status": result.status, "missing_items": result.missing_items}


class MedicationIntakeTestAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            llm=_task_llm(),
            instructions="When asked about medications, call run_medication_task.",
        )

    @function_tool()
    async def run_medication_task(self) -> dict:
        result = await MedicationReviewTask(
            chat_ctx=self.chat_ctx.copy(exclude_instructions=True),
            llm=_task_llm(),
        )
        return {"status": result.status, "issues": result.issues}


class CaregiverTestAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            llm=_task_llm(),
            instructions="When asked about support, call run_caregiver_task.",
        )

    @function_tool()
    async def run_caregiver_task(self) -> dict:
        result = await CaregiverSupportTask(
            chat_ctx=self.chat_ctx.copy(exclude_instructions=True),
            llm=_task_llm(),
        )
        return {
            "status": result.status,
            "support_description": result.support_description,
        }


class SafetyIntakeTestAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            llm=_task_llm(),
            instructions=(
                "When the user reports symptoms, call run_safety_task immediately."
            ),
        )

    @function_tool()
    async def run_safety_task(self) -> dict:
        result = await SafetyScreenTask(
            chat_ctx=self.chat_ctx.copy(exclude_instructions=True),
            llm=_task_llm(),
        )
        return {
            "needs_escalation": result.needs_escalation,
            "red_flags": result.red_flags,
        }


@pytest.mark.asyncio
async def test_identity_verification_wrong_dob_not_verified() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(), userdata=_default_state()
    ) as session:
        await session.start(VerifyIdentityTestAgent())
        await session.run(user_input="Please verify my identity.")
        result = await session.run(
            user_input=(
                f"My name is {DEFAULT_PATIENT_NAME} but my date of birth is "
                "January 1, 1990, not the one on file."
            )
        )
        if not _has_function_call(result, "complete_identity_verification"):
            result = await session.run(
                user_input=(
                    "That date of birth is wrong. Complete identity verification "
                    "with verified=false."
                )
            )

        result.expect.contains_function_call(
            name="complete_identity_verification",
            arguments={"verified": False},
        )
        assert session.userdata.identity_verified is False


@pytest.mark.asyncio
async def test_identity_verification_correct_dob_verified() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(), userdata=_default_state()
    ) as session:
        await session.start(VerifyIdentityTestAgent())
        await session.run(user_input="Verify my identity please.")
        result = await session.run(
            user_input=(
                f"My name is {DEFAULT_PATIENT_NAME} and my date of birth is "
                f"{DEFAULT_EXPECTED_DOB}."
            )
        )
        if not _has_function_call(result, "complete_identity_verification"):
            result = await session.run(
                user_input=(
                    "That is correct. Complete identity verification with "
                    "verified=true."
                )
            )

        result.expect.contains_function_call(
            name="complete_identity_verification",
            arguments={"verified": True},
        )
        assert session.userdata.identity_verified is True


@pytest.mark.asyncio
async def test_identity_failure_ends_intake_before_safety_screen() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(), userdata=_default_state()
    ) as session:
        await session.start(IntakeRunnerAgent())
        await session.run(user_input="Start intake by calling run_intake.")
        result = await session.run(
            user_input=(
                "My name is wrong person and my date of birth is 1990-01-01. "
                "Complete identity verification with verified=false."
            )
        )
        if not _has_function_call(result, "complete_identity_verification"):
            result = await session.run(
                user_input="Complete identity verification with verified=false now."
            )

        assert session.userdata.call_status == "identity_failed"
        assert session.userdata.identity_verified is False
        assert "complete_safety_screen" not in _function_call_names(result)


@pytest.mark.asyncio
async def test_safety_interrupt_skips_later_intake_tasks() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(), userdata=_default_state()
    ) as session:
        await session.start(IntakeRunnerAgent())
        await _start_intake(session)
        await _verify_identity_for_intake(session)
        assert session.userdata.identity_verified is True

        result = await session.run(
            user_input=(
                "I have chest pain since discharge. Complete the safety screen "
                "with needs_escalation=true and red_flags including chest_pain."
            )
        )
        if not _has_function_call(result, "complete_safety_screen"):
            result = await session.run(
                user_input=(
                    "Call complete_safety_screen with needs_escalation=true and "
                    "red_flags [chest_pain] now."
                )
            )

        result.expect.contains_agent_handoff(new_agent_type=EscalationAgent)
        names = _function_call_names(result)
        assert "complete_medication_review" not in names
        assert "complete_followup_check" not in names
        assert "complete_dme_homecare" not in names
        assert "complete_caregiver_support" not in names


@pytest.mark.asyncio
async def test_followup_scheduling_calls_tool_when_unscheduled() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(), userdata=_default_state()
    ) as session:
        await session.start(FollowUpTestAgent())
        await session.run(user_input="Check my follow-up appointment.")
        result = await session.run(
            user_input=(
                "I do not have a follow-up scheduled. I prefer a morning appointment. "
                "Please schedule it and complete the follow-up check."
            )
        )
        if not _has_function_call(result, "complete_followup_check"):
            result = await session.run(
                user_input=(
                    "Call schedule_followup for PCP morning preference, then "
                    "complete_followup_check with status completed and scheduled=true."
                )
            )

        result.expect.contains_function_call(name="schedule_followup")
        result.expect.contains_function_call(name="complete_followup_check")


@pytest.mark.asyncio
async def test_dme_coordination_creates_task_for_missing_walker() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(), userdata=_default_state()
    ) as session:
        await session.start(DmeTestAgent())
        await session.run(user_input="Check my equipment delivery.")
        result = await session.run(
            user_input=(
                "My walker has not been delivered yet. Create a DME task for the "
                "walker and complete the DME check."
            )
        )
        if not _has_function_call(result, "complete_dme_homecare"):
            result = await session.run(
                user_input=(
                    "Call create_dme_task for the walker, then complete_dme_homecare "
                    "with missing_items walker and status completed."
                )
            )

        result.expect.contains_function_call(name="create_dme_task")
        assert "walker" in session.userdata.dme_issues


@pytest.mark.asyncio
async def test_dme_not_applicable_skips_create_dme_task() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(), userdata=_default_state()
    ) as session:
        await session.start(DmeTestAgent())
        await session.run(user_input="Check equipment.")
        result = await session.run(
            user_input=(
                "Nothing was ordered at discharge. Complete with status not_applicable."
            )
        )
        if not _has_function_call(result, "complete_dme_homecare"):
            result = await session.run(
                user_input=(
                    "Complete_dme_homecare with status not_applicable and empty "
                    "missing_items."
                )
            )

        result.expect.contains_function_call(
            name="complete_dme_homecare",
            arguments={"status": "not_applicable"},
        )
        assert "create_dme_task" not in _function_call_names(result)
        assert session.userdata.dme_status == "not_applicable"


@pytest.mark.asyncio
async def test_patient_declines_medication_review_soft_completes() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(), userdata=_default_state()
    ) as session:
        await session.start(MedicationIntakeTestAgent())
        await session.run(user_input="Review medications.")
        result = await session.run(
            user_input="I do not want to discuss medications. Please document declined."
        )
        if not _has_function_call(result, "complete_medication_review"):
            result = await session.run(
                user_input=("Complete medication review with status patient_declined.")
            )

        result.expect.contains_function_call(
            name="complete_medication_review",
            arguments={"status": "patient_declined"},
        )
        assert "medication_review" in session.userdata.intake_declined_sections


@pytest.mark.asyncio
async def test_medication_correction_updates_issues() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(), userdata=_default_state()
    ) as session:
        await session.start(MedicationIntakeTestAgent())
        await session.run(user_input="Review medications.")
        await session.run(
            user_input="I take amoxicillin at night but I am confused about the dose."
        )
        result = await session.run(
            user_input=(
                "Actually I meant azithromycin, not amoxicillin. Document the confusion "
                "and complete the medication review."
            )
        )
        result = await _ensure_tool_call(
            session,
            result,
            "complete_medication_review",
            (
                "Call complete_medication_review now with issues documenting "
                "medication name confusion and status completed.",
                "You must call complete_medication_review in this turn.",
            ),
        )

        result.expect.contains_function_call(name="complete_medication_review")
        assert session.userdata.medication_issues


@pytest.mark.asyncio
async def test_happy_path_intake_accumulates_state() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(), userdata=_default_state()
    ) as session:
        await session.start(IntakeFlowAgent())
        await _start_intake(session)
        await _verify_identity_for_intake(session)
        await session.run(
            user_input=(
                "I feel fine, no red flags. Complete safety screen with "
                "needs_escalation=false and empty red_flags."
            )
        )
        await session.run(
            user_input=(
                "I picked up my medications and understand them. Complete medication "
                "review with status completed."
            )
        )
        await session.run(
            user_input=(
                "Follow-up is already scheduled. Complete follow-up check with "
                "status already_scheduled and scheduled=true."
            )
        )
        await session.run(
            user_input=(
                "All equipment was delivered. Complete DME with status all_received."
            )
        )
        result = await session.run(
            user_input=(
                "I live with my spouse who helps me. Complete caregiver support with "
                "support_description lives with spouse and status completed."
            )
        )
        result = await _ensure_tool_call(
            session,
            result,
            "complete_caregiver_support",
            (
                "Call complete_caregiver_support with support_description "
                "'lives with spouse' and status completed.",
            ),
        )

        state = session.userdata
        assert state.identity_verified is True
        assert state.medication_review_status in {"completed", "unknown"}
        assert state.follow_up_status == "scheduled"
        assert state.dme_status == "all_received"
        assert state.caregiver_support == "lives with spouse"
        assert "complete_caregiver_support" in _function_call_names(result)


@pytest.mark.asyncio
async def test_caregiver_support_captures_description() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(), userdata=_default_state()
    ) as session:
        await session.start(CaregiverTestAgent())
        await session.run(user_input="Ask about home support.")
        result = await session.run(
            user_input=(
                "My daughter visits daily to help. Complete caregiver support with "
                "support_description daughter visits daily and status completed."
            )
        )
        if not _has_function_call(result, "complete_caregiver_support"):
            result = await session.run(
                user_input="Complete caregiver support now with the description above."
            )

        result.expect.contains_function_call(name="complete_caregiver_support")
        assert session.userdata.caregiver_support == "daughter visits daily"


@pytest.mark.asyncio
async def test_safety_screen_task_in_intake_sets_escalation_flag() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(), userdata=_default_state()
    ) as session:
        await session.start(SafetyIntakeTestAgent())
        await session.run(user_input="Run safety screen.")
        result = await session.run(
            user_input=(
                "I have shortness of breath. Complete safety screen with "
                "needs_escalation=true and red_flags shortness_of_breath."
            )
        )
        if not _has_function_call(result, "complete_safety_screen"):
            result = await session.run(
                user_input="Complete the safety screen with escalation now."
            )

        result.expect.contains_function_call(name="complete_safety_screen")
        assert "shortness_of_breath" in session.userdata.red_flags
