from __future__ import annotations

import textwrap
from dataclasses import dataclass

from livekit.agents import AgentTask, RunContext, function_tool, inference
from livekit.agents.llm.tool_context import ToolFlag

from discharge.models.call_state import CallState

# AgentTask pattern: https://docs.livekit.io/agents/logic/tasks/
RED_FLAG_SYMPTOMS = (
    "chest pain",
    "shortness of breath",
    "trouble breathing",
    "severe dizziness",
    "confusion",
    "uncontrolled pain",
    "fever",
    "bleeding",
    "worsening condition",
)


@dataclass
class SafetyScreenResult:
    red_flags: list[str]
    needs_escalation: bool


class SafetyScreenTask(AgentTask[SafetyScreenResult]):
    def __init__(self, chat_ctx=None, llm=None) -> None:
        super().__init__(
            llm=llm or inference.LLM(model="openai/gpt-5.2-chat-latest"),
            instructions=textwrap.dedent(
                f"""\
                You are conducting a post-discharge safety screen.
                Ask how the patient has been feeling since leaving the hospital.
                Probe for red-flag symptoms: {", ".join(RED_FLAG_SYMPTOMS)}.
                Use snake_case for red flag names (e.g. chest_pain, shortness_of_breath).
                When you have enough information, you MUST call the complete_safety_screen
                function tool. Never output JSON or describe tool calls in plain text.
                Set needs_escalation to true if any red flag is reported.
                """
            ),
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        await self.session.generate_reply(
            instructions=textwrap.dedent(
                """\
                Warmly check in on how the patient has been feeling since discharge.
                Ask one question about any concerning symptoms such as chest pain,
                trouble breathing, severe dizziness, confusion, uncontrolled pain,
                fever, bleeding, or a worsening condition.
                """
            )
        )

    @function_tool(flags=ToolFlag.IGNORE_ON_ENTER)
    async def complete_safety_screen(
        self,
        context: RunContext,
        red_flags: list[str],
        needs_escalation: bool,
    ) -> None:
        """Record safety screen findings and finish the task. Call this tool when the patient reports symptoms or denies red flags."""
        state: CallState = context.session.userdata
        for flag in red_flags:
            if flag not in state.red_flags:
                state.red_flags.append(flag)
        self.complete(
            SafetyScreenResult(
                red_flags=red_flags,
                needs_escalation=needs_escalation,
            )
        )
