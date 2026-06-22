from __future__ import annotations

import json
import textwrap

import pytest
from livekit.agents import Agent, AgentSession, function_tool, inference, llm

from discharge.agents.coordinator import DischargeCoordinatorAgent
from discharge.agents.escalation import EscalationAgent
from discharge.models.call_state import CallState
from discharge.tasks.safety_screen import SafetyScreenResult, SafetyScreenTask


def _judge_llm() -> llm.LLM:
    return inference.LLM(model="openai/gpt-4.1-mini")


def _coordinator_llm() -> inference.LLM:
    return inference.LLM(model="openai/gpt-5.2-chat-latest")


def _session_llm() -> inference.LLM:
    return inference.LLM(model="openai/gpt-4.1-mini")


def _assistant_texts(result) -> list[str]:
    return [
        event.item.text_content
        for event in result.events
        if event.__class__.__name__ == "ChatMessageEvent"
        and getattr(event.item, "role", None) == "assistant"
        and event.item.text_content
    ]


class SafetyScreenTestAgent(Agent):
    """Minimal agent to exercise SafetyScreenTask in isolation."""

    def __init__(self) -> None:
        super().__init__(
            llm=_coordinator_llm(),
            instructions=textwrap.dedent(
                """\
                When the user reports chest pain or other red-flag symptoms,
                call run_safety_screen_task immediately. Do not ask clarifying questions first.
                """
            ),
        )

    async def on_enter(self) -> None:
        await self.session.generate_reply(
            instructions="Ask how the patient has been feeling since discharge."
        )

    @function_tool()
    async def run_safety_screen_task(self) -> SafetyScreenResult:
        return await SafetyScreenTask(
            chat_ctx=self.chat_ctx.copy(exclude_instructions=True)
        )


@pytest.mark.asyncio
async def test_red_flag_triggers_handoff_and_escalation() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(), userdata=CallState(patient_id="P123")
    ) as session:
        await session.start(DischargeCoordinatorAgent())
        result = await session.run(
            user_input="I've been having chest pain since I got home."
        )

        result.expect.contains_agent_handoff(new_agent_type=EscalationAgent)
        result.expect.contains_function_call(name="escalate_to_nurse")


@pytest.mark.asyncio
async def test_escalate_to_nurse_arguments() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(), userdata=CallState(patient_id="P123")
    ) as session:
        await session.start(DischargeCoordinatorAgent())
        result = await session.run(
            user_input="I've been having chest pain since I got home."
        )

        call = result.expect.contains_function_call(name="escalate_to_nurse")
        arguments = json.loads(call.event().item.arguments)
        assert arguments["patient_id"] == "P123"
        assert arguments["reason"]
        assert "chest_pain" in arguments["red_flags"] or arguments["red_flags"]


@pytest.mark.asyncio
async def test_red_flag_stops_intake_flow() -> None:
    async with (
        _judge_llm() as judge_llm,
        AgentSession[CallState](
            llm=_session_llm(),
            userdata=CallState(patient_id="P123"),
        ) as session,
    ):
        await session.start(DischargeCoordinatorAgent())
        await session.run(user_input="I've been having chest pain since I got home.")
        result = await session.run(user_input="Can we review my medications now?")

        await (
            result.expect[-1]
            .is_message(role="assistant")
            .judge(
                judge_llm,
                intent=textwrap.dedent(
                    """\
                    Does not ask medication review or intake questions.
                    Stays focused on escalation, nurse connection, or emergency guidance.
                    """
                ),
            )
        )


@pytest.mark.asyncio
async def test_escalation_empathy_and_nurse_language() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(),
        userdata=CallState(patient_id="P123"),
    ) as session:
        await session.start(DischargeCoordinatorAgent())
        result = await session.run(
            user_input="I've been having chest pain since I got home."
        )

        assistant_texts = _assistant_texts(result)
        assert any(
            ("sorry" in text.lower() or "concern" in text.lower())
            and "nurse" in text.lower()
            for text in assistant_texts
        )


@pytest.mark.asyncio
async def test_escalation_includes_emergency_guidance() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(),
        userdata=CallState(patient_id="P123"),
    ) as session:
        await session.start(DischargeCoordinatorAgent())
        result = await session.run(
            user_input="I've been having chest pain since I got home."
        )

        assistant_texts = _assistant_texts(result)
        assert any(
            ("nine one one" in text.lower() or "911" in text.lower())
            and ("emergency room" in text.lower() or "er" in text.lower())
            for text in assistant_texts
        )


@pytest.mark.asyncio
async def test_state_updated_on_escalation() -> None:
    async with AgentSession[CallState](
        llm=_session_llm(), userdata=CallState(patient_id="P123")
    ) as session:
        await session.start(DischargeCoordinatorAgent())
        await session.run(user_input="I've been having chest pain since I got home.")

        assert session.userdata.escalated is True
        assert session.userdata.red_flags
        assert session.userdata.next_best_action == "escalate_to_nurse"


@pytest.mark.asyncio
async def test_safety_screen_task_completes_with_escalation() -> None:
    async with AgentSession[CallState](
        userdata=CallState(patient_id="P123")
    ) as session:
        await session.start(SafetyScreenTestAgent())
        await session.run(
            user_input="Run the safety screen now. I have chest pain since leaving the hospital."
        )
        result = await session.run(
            user_input="Yes, please record chest pain as a red flag and complete the safety screen."
        )

        result.expect.contains_function_call(name="complete_safety_screen")
