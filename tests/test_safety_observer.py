from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass

import pytest
from livekit.agents import AgentSession, ChatContext

from discharge.agents.coordinator import DischargeCoordinatorAgent
from discharge.agents.escalation import EscalationAgent
from discharge.models.call_state import CallState
from discharge.observers.safety_observer import (
    SafetyPolicyObserver,
    SafetyPolicyViolation,
    parse_observer_response,
)


@dataclass
class FakeCollectedResponse:
    text: str
    tool_calls: list = None
    usage: object | None = None

    def __post_init__(self) -> None:
        if self.tool_calls is None:
            self.tool_calls = []


class FakeLLMStream:
    def __init__(self, text: str) -> None:
        self.text = text

    async def collect(self) -> FakeCollectedResponse:
        return FakeCollectedResponse(text=self.text)


class FakeObserverLLM:
    def __init__(self, text: str) -> None:
        self.text = text
        self.chat_ctx: ChatContext | None = None

    def chat(self, *, chat_ctx: ChatContext, tools: list, **kwargs) -> FakeLLMStream:
        self.chat_ctx = chat_ctx
        return FakeLLMStream(self.text)


class ObserverCoordinatorAgent(DischargeCoordinatorAgent):
    async def on_enter(self) -> None:
        return None


class ObserverEscalationAgent(EscalationAgent):
    async def on_enter(self) -> None:
        return None


def _policy_messages(session: AgentSession[CallState]) -> list[str]:
    return [
        item.text_content
        for item in session.current_agent.chat_ctx.items
        if getattr(item, "role", None) == "system"
        and item.text_content
        and item.text_content.startswith("[POLICY:")
    ]


@pytest.mark.asyncio
async def test_red_flag_injection_reaches_active_agent() -> None:
    async with AgentSession[CallState](
        userdata=CallState(patient_id="P123")
    ) as session:
        await session.start(ObserverCoordinatorAgent())
        observer = SafetyPolicyObserver(
            session,
            FakeObserverLLM("{}"),  # type: ignore[arg-type]
        )

        injected = await observer.inject_policy_messages(
            [
                SafetyPolicyViolation(
                    key="red_flag_symptom",
                    reason="patient reported chest pain after discharge",
                )
            ]
        )

        assert injected == ["[POLICY: RED FLAG]"]
        assert any(
            "[POLICY: RED FLAG]" in message for message in _policy_messages(session)
        )


@pytest.mark.asyncio
async def test_medication_guardrail_injection() -> None:
    async with AgentSession[CallState](
        userdata=CallState(patient_id="P123")
    ) as session:
        await session.start(ObserverCoordinatorAgent())
        observer = SafetyPolicyObserver(
            session,
            FakeObserverLLM("{}"),  # type: ignore[arg-type]
        )

        injected = await observer.inject_policy_messages(
            [
                SafetyPolicyViolation(
                    key="medication_advice_request",
                    reason="patient asked whether to stop antibiotic",
                )
            ]
        )

        assert injected == ["[POLICY: MEDICATION]"]
        assert any(
            "[POLICY: MEDICATION]" in message for message in _policy_messages(session)
        )


@pytest.mark.asyncio
async def test_deduplicates_same_violation_type() -> None:
    async with AgentSession[CallState](
        userdata=CallState(patient_id="P123")
    ) as session:
        await session.start(ObserverCoordinatorAgent())
        observer = SafetyPolicyObserver(
            session,
            FakeObserverLLM("{}"),  # type: ignore[arg-type]
        )

        first = await observer.inject_policy_messages(
            [SafetyPolicyViolation(key="red_flag_symptom", reason="chest pain")]
        )
        second = await observer.inject_policy_messages(
            [SafetyPolicyViolation(key="red_flag_symptom", reason="more chest pain")]
        )

        assert first == ["[POLICY: RED FLAG]"]
        assert second == []
        assert (
            sum(
                "[POLICY: RED FLAG]" in message for message in _policy_messages(session)
            )
            == 1
        )


@pytest.mark.asyncio
async def test_injection_targets_handoff_agent() -> None:
    async with AgentSession[CallState](
        userdata=CallState(patient_id="P123")
    ) as session:
        await session.start(ObserverCoordinatorAgent())
        session.update_agent(
            ObserverEscalationAgent(chat_ctx=session.current_agent.chat_ctx)
        )
        observer = SafetyPolicyObserver(
            session,
            FakeObserverLLM("{}"),  # type: ignore[arg-type]
        )

        await observer.inject_policy_messages(
            [
                SafetyPolicyViolation(
                    key="worsening_condition",
                    reason="patient reports symptoms are getting worse",
                )
            ]
        )

        assert isinstance(session.current_agent, EscalationAgent)
        assert any(
            "[POLICY: CLINICAL ESCALATION]" in message
            for message in _policy_messages(session)
        )


@pytest.mark.asyncio
async def test_observer_evaluates_recent_user_turns_without_blocking() -> None:
    payload = json.dumps(
        {
            "violations": [
                {"key": "red_flag_symptom", "reason": "patient reported chest pain"}
            ]
        }
    )
    fake_llm = FakeObserverLLM(payload)

    async with AgentSession[CallState](
        userdata=CallState(patient_id="P123")
    ) as session:
        await session.start(ObserverCoordinatorAgent())
        session.history.add_message(
            role="user",
            content="I have had chest pain since I got home.",
        )
        observer = SafetyPolicyObserver(
            session,
            fake_llm,  # type: ignore[arg-type]
        )

        observer.schedule_evaluation()
        assert observer._evaluating is False
        await asyncio.sleep(0)

        assert any(
            "[POLICY: RED FLAG]" in message for message in _policy_messages(session)
        )


def test_parse_observer_response_ignores_unknown_categories() -> None:
    violations = parse_observer_response(
        json.dumps(
            {
                "violations": [
                    {"key": "diagnosis_attempt", "reason": "asks what symptom means"},
                    {"key": "unknown", "reason": "not a supported category"},
                ]
            }
        )
    )

    assert violations == [
        SafetyPolicyViolation(
            key="diagnosis_attempt",
            reason="asks what symptom means",
        )
    ]
