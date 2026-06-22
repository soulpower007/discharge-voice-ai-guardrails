import textwrap

import pytest
from livekit.agents import AgentSession, inference, llm

from discharge.agents.coordinator import DischargeCoordinatorAgent
from discharge.models.call_state import CallState


def _judge_llm() -> llm.LLM:
    return inference.LLM(model="openai/gpt-4.1-mini")


@pytest.mark.asyncio
async def test_greeting_and_purpose() -> None:
    """Agent introduces itself as a discharge coordinator and explains the call purpose."""
    async with (
        _judge_llm() as judge_llm,
        AgentSession[CallState](
            llm=inference.LLM(model="openai/gpt-4.1-mini"),
            userdata=CallState(patient_id="P123"),
        ) as session,
    ):
        # capture_run=True: AgentSession.start docstring (SDK 1.5.17) — captures on_enter output.
        # Handoff assertion: https://docs.livekit.io/agents/start/testing/test-framework/
        result = await session.start(DischargeCoordinatorAgent(), capture_run=True)

        result.expect.next_event().is_agent_handoff(
            new_agent_type=DischargeCoordinatorAgent
        )

        await (
            result.expect.next_event()
            .is_message(role="assistant")
            .judge(
                judge_llm,
                intent=textwrap.dedent(
                    """\
                    Introduces itself as a post-discharge or discharge care coordinator.
                    Makes clear it is not a doctor or nurse.
                    Explains why it is calling: a check-in after hospital discharge.
                    """
                ),
            )
        )

        result.expect.no_more_events()
