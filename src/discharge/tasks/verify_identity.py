from __future__ import annotations

import textwrap
from dataclasses import dataclass

from livekit.agents import AgentTask, RunContext, function_tool, inference
from livekit.agents.llm.tool_context import ToolFlag

from discharge.models.call_state import CallState


@dataclass
class VerifyIdentityResult:
    verified: bool
    name: str


class VerifyIdentityTask(AgentTask[VerifyIdentityResult]):
    def __init__(self, chat_ctx=None, llm=None) -> None:
        super().__init__(
            llm=llm or inference.LLM(model="openai/gpt-5.2-chat-latest"),
            instructions=textwrap.dedent(
                """\
                You are verifying the patient's identity before continuing the call.

                Ask the patient to confirm their full name and date of birth.
                Compare their answers to the expected name and date of birth provided
                in your context. Allow one retry if the date of birth does not match.

                If name and date of birth match, call complete_identity_verification
                with verified=true and the confirmed name.

                If verification fails after a reasonable retry, call
                complete_identity_verification with verified=false and the name they
                provided (or an empty string if unknown).

                Never continue intake questions after a failed verification.
                When you have enough information, you MUST call complete_identity_verification.
                Never output JSON or describe tool calls in plain text.
                """
            ),
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        state: CallState = self.session.userdata
        expected_name = state.patient_name or "the patient on file"
        expected_dob = state.expected_dob or "the date of birth on file"
        await self.session.generate_reply(
            instructions=textwrap.dedent(
                f"""\
                Ask the patient to confirm their full name and date of birth.
                Expected name: {expected_name}. Expected date of birth: {expected_dob}.
                Ask one question at a time if needed.
                """
            )
        )

    @function_tool(flags=ToolFlag.IGNORE_ON_ENTER)
    async def complete_identity_verification(
        self,
        context: RunContext,
        verified: bool,
        name: str,
    ) -> None:
        """Record identity verification result and finish the task."""
        state: CallState = context.session.userdata
        state.identity_verified = verified
        if name.strip():
            state.patient_name = name.strip()
        self.complete(VerifyIdentityResult(verified=verified, name=name.strip()))
