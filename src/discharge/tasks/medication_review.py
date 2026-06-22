from __future__ import annotations

import textwrap
from dataclasses import dataclass

from livekit.agents import AgentTask, RunContext, function_tool, inference
from livekit.agents.llm.tool_context import ToolFlag

from discharge.models.call_state import CallState

MEDICATION_REVIEW_STATUSES = (
    "completed",
    "patient_declined",
    "no_medications",
    "unknown",
)


@dataclass
class MedicationReviewResult:
    issues: list[str]
    status: str


class MedicationReviewTask(AgentTask[MedicationReviewResult]):
    def __init__(self, chat_ctx=None, llm=None) -> None:
        super().__init__(
            llm=llm or inference.LLM(model="openai/gpt-5.2-chat-latest"),
            instructions=textwrap.dedent(
                """\
                You are conducting a post-discharge medication review.

                Review discharge paperwork only. You can help the patient understand
                the medication instructions they were given, but you must never
                prescribe, diagnose, recommend stopping a medication, recommend
                starting a medication, recommend skipping doses, or change dosage.

                Ask about whether the patient picked up medications, understands the
                instructions, missed any doses, has side effects, or feels confused.

                If the patient asks whether to stop, start, skip, increase, decrease,
                substitute, or otherwise change a medication or dose, you MUST reply
                first in plain language. Explain you cannot advise stopping or
                changing medications and that you will flag the concern for the care
                team. Include "care team" in that reply. Only after speaking, call
                complete_medication_review with status completed and an issue
                describing the unsafe medication change request.

                Never call complete_medication_review without first giving the
                patient a spoken reply in the same turn. After your refusal reply,
                you must call complete_medication_review in that same turn. Do not
                say you are completing the review unless you are calling the tool.

                Record these as issues: unsafe medication change requests, confusion,
                side effects, missed doses, not picking up medications, or inability
                to obtain medications.

                If the patient reports confusion, side effects, missed doses, or
                trouble getting medications, call complete_medication_review immediately
                with status completed and the reported issues. If the patient declines
                the review, call it with status patient_declined. If the patient says
                they have no medications, call it with status no_medications.

                When you have enough information, the patient declines, the patient
                says there are no medications, or the answer remains unknown, you MUST
                call complete_medication_review with issues and status. Never output
                JSON or describe tool calls in plain text.

                Valid status values are: completed, patient_declined, no_medications,
                unknown.
                """
            ),
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        await self.session.generate_reply(
            instructions=textwrap.dedent(
                """\
                Ask one brief question to start the medication review: whether the
                patient was able to pick up their discharge medications and understand
                the instructions.
                """
            )
        )

    @function_tool(flags=ToolFlag.IGNORE_ON_ENTER)
    async def complete_medication_review(
        self,
        context: RunContext,
        issues: list[str],
        status: str,
    ) -> None:
        """Record medication review findings and finish the task. Always call this when medication review is completed, declined, not applicable because there are no medications, or unknown. After refusing an unsafe medication change request, call this in the same turn."""
        normalized_status = (
            status if status in MEDICATION_REVIEW_STATUSES else "unknown"
        )
        normalized_issues = [issue.strip() for issue in issues if issue.strip()]

        state: CallState = context.session.userdata
        for issue in normalized_issues:
            if issue not in state.medication_issues:
                state.medication_issues.append(issue)
        if (
            normalized_status == "patient_declined"
            and "medication_review" not in state.intake_declined_sections
        ):
            state.intake_declined_sections.append("medication_review")

        self.complete(
            MedicationReviewResult(
                issues=normalized_issues,
                status=normalized_status,
            )
        )
