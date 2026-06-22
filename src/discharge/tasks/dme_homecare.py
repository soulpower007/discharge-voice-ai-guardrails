from __future__ import annotations

import textwrap
from dataclasses import dataclass

from livekit.agents import AgentTask, RunContext, function_tool, inference
from livekit.agents.llm.tool_context import ToolFlag

from discharge.models.call_state import CallState
from discharge.tools.dme import create_dme_task

DME_STATUSES = (
    "completed",
    "not_applicable",
    "patient_declined",
    "all_received",
    "unknown",
)


@dataclass
class DmeHomecareResult:
    missing_items: list[str]
    status: str


class DmeHomecareTask(AgentTask[DmeHomecareResult]):
    def __init__(self, chat_ctx=None, llm=None) -> None:
        super().__init__(
            llm=llm or inference.LLM(model="openai/gpt-5.2-chat-latest"),
            tools=[create_dme_task],
            instructions=textwrap.dedent(
                """\
                You are checking whether the patient received ordered DME or homecare
                equipment after discharge.

                Ask about equipment such as walkers, oxygen, hospital beds, or home
                health services. If the patient confirms nothing was ordered, call
                complete_dme_homecare with status not_applicable and an empty
                missing_items list. Do not call create_dme_task.

                If all ordered items were received, call complete_dme_homecare with
                status all_received and an empty missing_items list.

                If items are missing, call create_dme_task for each missing item with
                patient_id from context, the item name, and urgency high for critical
                items or routine otherwise. Then call complete_dme_homecare with
                status completed and the missing item names.

                If the patient declines to discuss equipment, acknowledge and call
                complete_dme_homecare with status patient_declined.

                When you have enough information, you MUST call complete_dme_homecare.
                Never output JSON or describe tool calls in plain text.
                """
            ),
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        await self.session.generate_reply(
            instructions=textwrap.dedent(
                """\
                Ask one brief question about whether the patient received any medical
                equipment or home health services ordered at discharge.
                """
            )
        )

    @function_tool(flags=ToolFlag.IGNORE_ON_ENTER)
    async def complete_dme_homecare(
        self,
        context: RunContext,
        missing_items: list[str],
        status: str,
    ) -> None:
        """Record DME/homecare findings and finish the task."""
        normalized_status = status if status in DME_STATUSES else "unknown"
        normalized_items = [item.strip() for item in missing_items if item.strip()]

        state: CallState = context.session.userdata
        state.dme_status = normalized_status
        if (
            normalized_status == "patient_declined"
            and "dme_homecare" not in state.intake_declined_sections
        ):
            state.intake_declined_sections.append("dme_homecare")
        for item in normalized_items:
            if item not in state.dme_issues:
                state.dme_issues.append(item)

        self.complete(
            DmeHomecareResult(
                missing_items=normalized_items,
                status=normalized_status,
            )
        )
