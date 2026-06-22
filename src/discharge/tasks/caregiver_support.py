from __future__ import annotations

import textwrap
from dataclasses import dataclass

from livekit.agents import AgentTask, RunContext, function_tool, inference
from livekit.agents.llm.tool_context import ToolFlag

from discharge.models.call_state import CallState

CAREGIVER_STATUSES = (
    "completed",
    "patient_declined",
    "unknown",
)


@dataclass
class CaregiverSupportResult:
    support_description: str
    status: str


class CaregiverSupportTask(AgentTask[CaregiverSupportResult]):
    def __init__(self, chat_ctx=None, llm=None) -> None:
        super().__init__(
            llm=llm or inference.LLM(model="openai/gpt-5.2-chat-latest"),
            instructions=textwrap.dedent(
                """\
                You are asking about caregiver and home support after discharge.

                Ask who helps the patient at home or whether they live alone.
                Record a brief support_description such as "lives with spouse" or
                "daughter visits daily".

                If the patient declines to answer, acknowledge and call
                complete_caregiver_support with status patient_declined and an empty
                support_description.

                If the answer remains unclear, call complete_caregiver_support with
                status unknown.

                When you have enough information, you MUST call complete_caregiver_support.
                Never output JSON or describe tool calls in plain text.
                """
            ),
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        await self.session.generate_reply(
            instructions=textwrap.dedent(
                """\
                Ask one brief question about who helps the patient at home or whether
                they have support after discharge.
                """
            )
        )

    @function_tool(flags=ToolFlag.IGNORE_ON_ENTER)
    async def complete_caregiver_support(
        self,
        context: RunContext,
        support_description: str,
        status: str,
    ) -> None:
        """Record caregiver support information and finish the task."""
        normalized_status = status if status in CAREGIVER_STATUSES else "unknown"
        description = support_description.strip()

        state: CallState = context.session.userdata
        state.caregiver_status = normalized_status
        if description:
            state.caregiver_support = description
        if (
            normalized_status == "patient_declined"
            and "caregiver_support" not in state.intake_declined_sections
        ):
            state.intake_declined_sections.append("caregiver_support")

        self.complete(
            CaregiverSupportResult(
                support_description=description,
                status=normalized_status,
            )
        )
