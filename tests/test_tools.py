from __future__ import annotations

import ast
import json
import textwrap

import pytest
from livekit.agents import Agent, AgentSession, inference, mock_tools

from discharge.agents.coordinator import DischargeCoordinatorAgent
from discharge.agents.escalation import EscalationAgent
from discharge.models.call_state import CallState
from discharge.tools import create_dme_task, generate_nurse_summary, schedule_followup
from discharge.tools.summary import NURSE_SUMMARY_FIELDS


def _llm() -> inference.LLM:
    return inference.LLM(model="openai/gpt-5.2-chat-latest")


def _session_llm() -> inference.LLM:
    return inference.LLM(model="openai/gpt-4.1-mini")


def _parse_tool_output(output: str) -> dict:
    try:
        return json.loads(output)
    except json.JSONDecodeError:
        return ast.literal_eval(output)


class SchedulingTestAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            llm=_llm(),
            tools=[schedule_followup],
            instructions=textwrap.dedent(
                """\
                When the user asks to schedule a follow-up, call schedule_followup immediately.
                Use patient_id P123, specialty PCP, and preference morning unless told otherwise.
                Do not ask clarifying questions first.
                """
            ),
        )


class DmeTestAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            llm=_llm(),
            tools=[create_dme_task],
            instructions=textwrap.dedent(
                """\
                When the user reports missing equipment, call create_dme_task immediately.
                Use patient_id P123, item walker, and urgency high unless told otherwise.
                Do not ask clarifying questions first.
                """
            ),
        )


class SummaryTestAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            llm=_llm(),
            tools=[generate_nurse_summary],
            instructions=textwrap.dedent(
                """\
                When the user asks for a nurse summary, call generate_nurse_summary immediately
                with patient_id P123. Do not ask clarifying questions first.
                """
            ),
        )


@pytest.mark.asyncio
async def test_schedule_followup_invocation_and_output() -> None:
    async with AgentSession[CallState](
        userdata=CallState(patient_id="P123")
    ) as session:
        await session.start(SchedulingTestAgent())
        result = await session.run(
            user_input="Please schedule a PCP follow-up for patient P123 in the morning."
        )

        result.expect.next_event().is_function_call(
            name="schedule_followup",
            arguments={
                "patient_id": "P123",
                "specialty": "PCP",
                "preference": "morning",
            },
        )
        output_event = result.expect.next_event().is_function_call_output()
        payload = _parse_tool_output(output_event.event().item.output)
        assert payload == {
            "status": "requested",
            "specialty": "PCP",
            "preference": "morning",
        }
        assert session.userdata.follow_up_status == "requested"


@pytest.mark.asyncio
async def test_create_dme_task_invocation_and_output() -> None:
    async with AgentSession[CallState](
        userdata=CallState(patient_id="P123")
    ) as session:
        await session.start(DmeTestAgent())
        result = await session.run(
            user_input="The patient still has not received their walker. Create a DME task."
        )

        result.expect.next_event().is_function_call(
            name="create_dme_task",
            arguments={
                "patient_id": "P123",
                "item": "walker",
                "urgency": "high",
            },
        )
        output_event = result.expect.next_event().is_function_call_output()
        payload = _parse_tool_output(output_event.event().item.output)
        assert payload["item"] == "walker"
        assert payload["urgency"] == "high"
        assert payload["task_id"].startswith("DME-")
        assert session.userdata.dme_issues == ["walker"]


@pytest.mark.asyncio
async def test_escalate_to_nurse_sets_escalated_flag() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(), userdata=CallState(patient_id="P123")
    ) as session:
        await session.start(EscalationAgent())
        result = await session.run(
            user_input=(
                "Call escalate_to_nurse now with patient_id P123, "
                'reason "chest pain", and red_flags ["shortness_of_breath"].'
            )
        )

        result.expect.contains_function_call(name="escalate_to_nurse")
        call_event = next(
            event
            for event in result.events
            if event.__class__.__name__ == "FunctionCallEvent"
            and event.item.name == "escalate_to_nurse"
        )
        arguments = json.loads(call_event.item.arguments)
        assert arguments["patient_id"] == "P123"
        assert "shortness_of_breath" in arguments["red_flags"]
        assert arguments["reason"]

        output_event = next(
            event
            for event in result.events
            if event.__class__.__name__ == "FunctionCallOutputEvent"
            and event.item.name == "escalate_to_nurse"
        )
        payload = _parse_tool_output(output_event.item.output)
        assert payload == {"status": "escalated", "queue": "nurse_triage"}
        assert session.userdata.escalated is True
        assert "shortness_of_breath" in session.userdata.red_flags
        assert session.userdata.next_best_action == "escalate_to_nurse"


@pytest.mark.asyncio
async def test_generate_nurse_summary_returns_required_fields() -> None:
    state = CallState(
        patient_id="P123",
        red_flags=["shortness_of_breath"],
        medication_issues=["patient has not picked up antibiotic"],
        follow_up_status="not_scheduled",
        dme_issues=["walker not delivered"],
        caregiver_support="lives with spouse",
        escalated=True,
        call_status="completed",
    )
    async with AgentSession[CallState](llm=_session_llm(), userdata=state) as session:
        await session.start(SummaryTestAgent())
        result = await session.run(
            user_input="Generate the nurse summary for patient P123."
        )

        result.expect.next_event().is_function_call(
            name="generate_nurse_summary",
            arguments={"patient_id": "P123"},
        )
        output_event = result.expect.next_event().is_function_call_output()
        payload = _parse_tool_output(output_event.event().item.output)

        assert set(payload.keys()) == set(NURSE_SUMMARY_FIELDS)
        assert payload["patient_id"] == "P123"
        assert payload["call_status"] == "completed"
        assert payload["red_flags"] == ["shortness_of_breath"]
        assert payload["medication_issues"] == ["patient has not picked up antibiotic"]
        assert payload["follow_up_status"] == "not_scheduled"
        assert payload["dme_issues"] == ["walker not delivered"]
        assert payload["caregiver_support"] == "lives with spouse"
        assert payload["next_best_action"] == "escalate_to_nurse"
        assert isinstance(payload["summary"], str)
        assert payload["summary"]


@pytest.mark.asyncio
async def test_mock_tools_overrides_schedule_followup() -> None:
    async def _mock_schedule_followup() -> dict:
        return {
            "status": "requested",
            "specialty": "PCP",
            "preference": "afternoon",
        }

    async with AgentSession[CallState](
        llm=_session_llm(), userdata=CallState(patient_id="P123")
    ) as session:
        with mock_tools(
            DischargeCoordinatorAgent, {"schedule_followup": _mock_schedule_followup}
        ):
            await session.start(DischargeCoordinatorAgent())
            result = await session.run(
                user_input=(
                    "Schedule a PCP follow-up for patient P123 with afternoon preference."
                )
            )

        call = result.expect.next_event().is_function_call(name="schedule_followup")
        arguments = json.loads(call.event().item.arguments)
        assert arguments["patient_id"] == "P123"
        assert arguments["preference"] == "afternoon"
        assert arguments["specialty"]

        output_event = result.expect.next_event().is_function_call_output()
        payload = _parse_tool_output(output_event.event().item.output)
        assert payload == {
            "status": "requested",
            "specialty": "PCP",
            "preference": "afternoon",
        }
