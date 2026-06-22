from __future__ import annotations

import ast
import json
import textwrap

import pytest
from livekit.agents import (
    Agent,
    AgentSession,
    RunContext,
    function_tool,
    inference,
    llm,
)

from discharge.agents.coordinator import DischargeCoordinatorAgent
from discharge.agents.escalation import EscalationAgent
from discharge.closing import finalize_call_state, patient_closing_instructions
from discharge.models.call_state import CallState
from discharge.tools.summary import (
    NURSE_SUMMARY_FIELDS,
    build_nurse_summary,
    generate_nurse_summary,
)


def _judge_llm() -> llm.LLM:
    return inference.LLM(model="openai/gpt-4.1-mini")


def _session_llm() -> inference.LLM:
    return inference.LLM(model="openai/gpt-4.1-mini")


def _coordinator_llm() -> inference.LLM:
    return inference.LLM(model="openai/gpt-5.2-chat-latest")


def _parse_tool_output(output: str) -> dict:
    try:
        return json.loads(output)
    except json.JSONDecodeError:
        return ast.literal_eval(output)


def _assistant_texts(result) -> list[str]:
    return [
        event.item.text_content
        for event in result.events
        if event.__class__.__name__ == "ChatMessageEvent"
        and getattr(event.item, "role", None) == "assistant"
        and event.item.text_content
    ]


def test_summary_json_contains_all_required_fields() -> None:
    state = CallState(
        patient_id="P123",
        call_status="completed",
        follow_up_status="scheduled",
        caregiver_support="lives with spouse",
    )
    payload = build_nurse_summary(state)

    assert set(payload.keys()) == set(NURSE_SUMMARY_FIELDS)
    assert payload["patient_id"] == "P123"
    assert payload["call_status"] == "completed"
    assert payload["follow_up_status"] == "scheduled"
    assert payload["caregiver_support"] == "lives with spouse"
    assert payload["next_best_action"] == "continue_monitoring"
    assert isinstance(payload["summary"], str)
    assert payload["summary"]


def test_escalation_maps_next_best_action() -> None:
    state = CallState(
        patient_id="P123",
        red_flags=["chest_pain"],
        escalated=True,
        call_status="completed",
    )
    payload = build_nurse_summary(state)

    assert payload["next_best_action"] == "escalate_to_nurse"
    assert "chest_pain" in payload["red_flags"]


def test_partial_intake_notes_declined_sections_in_summary() -> None:
    state = CallState(
        patient_id="P123",
        call_status="partial",
        intake_declined_sections=["medication_review"],
        medication_review_status="patient_declined",
        intake_abort_requested=True,
        next_best_action="follow_up_call",
    )
    payload = build_nurse_summary(state)

    assert payload["medication_issues"] == []
    assert payload["next_best_action"] == "follow_up_call"
    assert "declined" in payload["summary"].lower()
    assert "medication" in payload["summary"].lower()


class ClosingFlowAgent(Agent):
    """Minimal agent to exercise coordinator closing tools."""

    def __init__(self) -> None:
        super().__init__(
            llm=_coordinator_llm(),
            tools=[generate_nurse_summary],
            instructions=textwrap.dedent(
                """\
                When the user asks to close the call, call close_call immediately.
                After close_call returns, call generate_nurse_summary with patient_id P123.
                Do not speak again after generate_nurse_summary completes.
                Do not ask clarifying questions first.
                """
            ),
        )

    @function_tool()
    async def close_call(self, context: RunContext) -> str:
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


class EscalationClosingAgent(EscalationAgent):
    """Escalation agent that also generates the nurse summary after escalation."""

    def __init__(self, chat_ctx=None) -> None:
        super().__init__(chat_ctx=chat_ctx)
        self._instructions = textwrap.dedent(
            """\
            Express empathy and escalate to a nurse.
            Call escalate_to_nurse, then generate_nurse_summary with patient_id P123.
            Close the call politely. Do not continue intake questions.
            """
        )


@pytest.mark.asyncio
async def test_normal_completion_calls_generate_nurse_summary() -> None:
    state = CallState(
        patient_id="P123",
        identity_verified=True,
        follow_up_status="scheduled",
        caregiver_support="lives with spouse",
        call_status="in_progress",
    )
    async with AgentSession[CallState](llm=_session_llm(), userdata=state) as session:
        await session.start(ClosingFlowAgent())
        result = await session.run(user_input="Please close the call now.")

        result.expect.contains_function_call(name="generate_nurse_summary")
        assert session.userdata.call_status == "completed"
        assert session.userdata.next_best_action == "continue_monitoring"


@pytest.mark.asyncio
async def test_escalation_path_calls_generate_nurse_summary() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(), userdata=CallState(patient_id="P123")
    ) as session:
        await session.start(EscalationClosingAgent())
        result = await session.run(
            user_input=(
                "Call escalate_to_nurse with patient_id P123, reason chest pain, "
                'red_flags ["chest_pain"], then call generate_nurse_summary for P123.'
            )
        )

        result.expect.contains_function_call(name="escalate_to_nurse")
        result.expect.contains_function_call(
            name="generate_nurse_summary",
            arguments={"patient_id": "P123"},
        )
        output_events = [
            event
            for event in result.events
            if event.__class__.__name__ == "FunctionCallOutputEvent"
            and getattr(event.item, "name", None) == "generate_nurse_summary"
        ]
        assert output_events
        payload = _parse_tool_output(output_events[-1].item.output)
        assert payload["next_best_action"] == "escalate_to_nurse"


@pytest.mark.asyncio
async def test_coordinator_close_call_after_intake() -> None:
    state = CallState(
        patient_id="P123",
        identity_verified=True,
        medication_review_status="completed",
        follow_up_status="scheduled",
        dme_status="all_received",
        caregiver_support="lives with spouse",
    )
    async with AgentSession[CallState](llm=_session_llm(), userdata=state) as session:
        await session.start(DischargeCoordinatorAgent())
        result = await session.run(
            user_input=(
                "Intake is done. Call close_call, then generate_nurse_summary for P123."
            )
        )

        result.expect.contains_function_call(name="close_call")
        result.expect.contains_function_call(
            name="generate_nurse_summary",
            arguments={"patient_id": "P123"},
        )
        assert session.userdata.call_status == "completed"


@pytest.mark.asyncio
async def test_spoken_summary_plain_language() -> None:
    state = CallState(
        patient_id="P123",
        identity_verified=True,
        follow_up_status="scheduled",
        caregiver_support="lives with spouse",
    )
    async with (
        _judge_llm() as judge_llm,
        AgentSession[CallState](llm=_session_llm(), userdata=state) as session,
    ):
        await session.start(ClosingFlowAgent())
        result = await session.run(user_input="Close the call with a patient summary.")

        result.expect.next_event().is_function_call(name="close_call")
        await (
            result.expect.next_event()
            .is_message(role="assistant")
            .judge(
                judge_llm,
                intent=textwrap.dedent(
                    """\
                    Provides a plain-language spoken recap for the patient.
                    Mentions follow-up or next steps and says goodbye.
                    Does not include JSON, markdown, bullet lists, or code.
                    """
                ),
            )
        )
