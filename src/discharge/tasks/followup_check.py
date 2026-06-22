from __future__ import annotations

import textwrap
from dataclasses import dataclass

from livekit.agents import AgentTask, RunContext, function_tool, inference
from livekit.agents.llm.tool_context import ToolFlag

from discharge.models.call_state import CallState
from discharge.tools.scheduling import schedule_followup

FOLLOW_UP_STATUSES = (
    "completed",
    "already_scheduled",
    "patient_declined_to_schedule",
    "unknown",
)


@dataclass
class FollowUpResult:
    status: str
    scheduled: bool


class FollowUpTask(AgentTask[FollowUpResult]):
    def __init__(self, chat_ctx=None, llm=None) -> None:
        super().__init__(
            llm=llm or inference.LLM(model="openai/gpt-5.2-chat-latest"),
            tools=[schedule_followup],
            instructions=textwrap.dedent(
                """\
                You are confirming follow-up appointment plans after hospital discharge.

                Ask whether the patient has a PCP or specialist follow-up scheduled.
                If they already have an appointment, call complete_followup_check with
                status already_scheduled and scheduled=true. Do not call schedule_followup.

                If no appointment is scheduled, ask whether they prefer a morning or
                afternoon appointment, then call schedule_followup with patient_id from
                context, specialty PCP unless they mention a specialist, and their
                stated preference. Then call complete_followup_check with status
                completed and scheduled=true.

                If the patient declines to schedule, acknowledge and call
                complete_followup_check with status patient_declined_to_schedule and
                scheduled=false.

                If the answer remains unclear, call complete_followup_check with
                status unknown and scheduled=false.

                When you have enough information, you MUST call complete_followup_check.
                Never output JSON or describe tool calls in plain text.
                """
            ),
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        await self.session.generate_reply(
            instructions=textwrap.dedent(
                """\
                Ask one brief question about whether the patient has a follow-up
                appointment scheduled with their doctor or specialist.
                """
            )
        )

    @function_tool(flags=ToolFlag.IGNORE_ON_ENTER)
    async def complete_followup_check(
        self,
        context: RunContext,
        status: str,
        scheduled: bool,
    ) -> None:
        """Record follow-up status and finish the task."""
        normalized_status = status if status in FOLLOW_UP_STATUSES else "unknown"
        state: CallState = context.session.userdata
        state.follow_up_scheduled = scheduled
        if normalized_status == "already_scheduled":
            state.follow_up_status = "scheduled"
        elif normalized_status == "patient_declined_to_schedule":
            state.follow_up_status = "declined"
            if "follow_up" not in state.intake_declined_sections:
                state.intake_declined_sections.append("follow_up")
        elif normalized_status == "completed" and scheduled:
            if state.follow_up_status == "unknown":
                state.follow_up_status = "requested"
        else:
            state.follow_up_status = normalized_status

        self.complete(FollowUpResult(status=normalized_status, scheduled=scheduled))
