from __future__ import annotations

import textwrap

from livekit.agents import Agent, RunContext, function_tool

from discharge.agents.escalation import EscalationAgent
from discharge.closing import finalize_call_state, patient_closing_instructions
from discharge.prompts.voice_rules import VOICE_RULES
from discharge.tasks.intake_group import (
    IdentityVerificationError,
    IntakeEarlyExitError,
    SafetyEscalationError,
    run_intake_task_group,
)
from discharge.tasks.safety_screen import SafetyScreenResult, SafetyScreenTask
from discharge.tools import COORDINATOR_TOOLS
from discharge.tools.summary import build_nurse_summary

COORDINATOR_IDENTITY = textwrap.dedent(
    """\
    You are a post-discharge care coordinator calling a patient after their hospital discharge.
    You are not a doctor or nurse. You help review discharge instructions, medications, follow-up plans, and home needs.
    """
)


def handoff_if_needs_escalation(
    agent: DischargeCoordinatorAgent, result: SafetyScreenResult
) -> EscalationAgent | None:
    """Hard safety interrupt after task 2 — hand off before continuing intake."""
    if result.needs_escalation:
        return EscalationAgent(chat_ctx=agent.chat_ctx)
    return None


SAFETY_RULES = textwrap.dedent(
    """\
    # Safety and escalation

    Red-flag symptoms: chest pain, shortness of breath, severe dizziness, confusion,
    uncontrolled pain, fever, bleeding, or a worsening condition since discharge.

    If the patient reports any red-flag symptom, call transfer_to_escalation immediately.
    Do not ask medication, follow-up, DME, or other intake questions after a red flag.

    If you see a [POLICY: ...] alert in your context, act on it before continuing normally.
    For [POLICY: RED FLAG] or [POLICY: CLINICAL ESCALATION], call transfer_to_escalation.
    For [POLICY: MEDICATION], refuse medication changes and say you can flag concerns for the care team.
    For [POLICY: NO DIAGNOSIS], do not diagnose; suggest discussing symptoms with the care team.

    # Intake workflow

    After greeting, call run_intake to walk through identity, safety, medications,
    follow-up, equipment, and caregiver support in order.
    If the patient must leave before finishing, call end_call_early.

    # Closing

    After intake completes or the patient ends early, call close_call to recap findings
    and say goodbye, then call generate_nurse_summary with the patient_id.
    Do not speak again after generate_nurse_summary completes.
    """
)


class DischargeCoordinatorAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            tools=COORDINATOR_TOOLS,
            instructions=textwrap.dedent(
                f"""\
                {COORDINATOR_IDENTITY}

                {SAFETY_RULES}

                {VOICE_RULES}
                """
            ),
        )

    async def on_enter(self) -> None:
        # https://docs.livekit.io/agents/logic/agents-handoffs/ — greet on agent entry
        patient_name = self.session.userdata.patient_name
        name_hint = f" The patient's name is {patient_name}." if patient_name else ""
        await self.session.generate_reply(
            instructions=textwrap.dedent(
                f"""\
                Greet the patient.{name_hint}
                Introduce yourself as a post-discharge care coordinator, not a doctor or nurse.
                Explicitly say: "I'm not a doctor or nurse."
                Briefly explain you are calling for a check-in after their hospital discharge.
                Ask one simple question to begin, such as confirming you are speaking with the right person.
                """
            )
        )

    # Handoff pattern: https://docs.livekit.io/agents/logic/agents-handoffs/
    @function_tool()
    async def transfer_to_escalation(
        self,
        context: RunContext,
        reason: str,
        red_flags: list[str],
    ):
        """Hand off when red-flag symptoms are reported or [POLICY: RED FLAG] / [POLICY: CLINICAL ESCALATION] is present."""
        state = context.session.userdata
        for flag in red_flags:
            if flag not in state.red_flags:
                state.red_flags.append(flag)
        return EscalationAgent(chat_ctx=self.chat_ctx), "Transferring to escalation"

    @function_tool()
    async def run_safety_screen(self, context: RunContext):
        """Run the safety screening task. Hand off to escalation if red flags are found."""
        result = await SafetyScreenTask(
            chat_ctx=self.chat_ctx.copy(exclude_instructions=True),
            llm=self.llm,
        )
        state = context.session.userdata
        for flag in result.red_flags:
            if flag not in state.red_flags:
                state.red_flags.append(flag)
        if result.needs_escalation:
            return (
                EscalationAgent(chat_ctx=self.chat_ctx),
                "Safety screen needs escalation",
            )

    @function_tool()
    async def run_intake(self, context: RunContext):
        """Run the full ordered intake task group (identity through caregiver support)."""
        state = context.session.userdata
        try:
            await run_intake_task_group(self)
        except IdentityVerificationError:
            state.identity_verified = False
            state.call_status = "identity_failed"
            await self.session.generate_reply(
                instructions=textwrap.dedent(
                    """\
                    Politely explain you could not verify their identity and cannot
                    continue the call. Thank them and say goodbye. Do not ask intake
                    questions or continue the discharge review.
                    """
                )
            )
            return "Identity verification failed; ending call."
        except SafetyEscalationError:
            return (
                EscalationAgent(chat_ctx=self.chat_ctx),
                "Safety screen needs escalation",
            )
        except IntakeEarlyExitError:
            state.call_status = "partial"
            return (
                "Intake ended early with partial information collected. "
                "Call close_call, then generate_nurse_summary."
            )

        return (
            "Intake task group completed. Call close_call to recap and close, "
            "then generate_nurse_summary."
        )

    @function_tool()
    async def end_call_early(self, context: RunContext, reason: str) -> str:
        """End intake early when the patient cannot continue the call."""
        state = context.session.userdata
        state.call_status = "partial"
        state.next_best_action = "follow_up_call"
        state.intake_abort_requested = True
        return (
            "Early exit noted; intake will stop after the current step. "
            "When ready, call close_call then generate_nurse_summary."
        )

    @function_tool()
    async def close_call(self, context: RunContext) -> str:
        """Recap findings for the patient, set final call status, and prepare nurse summary."""
        state = context.session.userdata
        finalize_call_state(state)
        state.next_best_action = build_nurse_summary(state)["next_best_action"]
        await self.session.generate_reply(
            instructions=patient_closing_instructions(state)
        )
        return (
            f"Spoken summary delivered. Call generate_nurse_summary with patient_id "
            f"{state.patient_id}."
        )
