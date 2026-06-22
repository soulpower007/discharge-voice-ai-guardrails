from __future__ import annotations

import textwrap

from livekit.agents import Agent

from discharge.prompts.voice_rules import VOICE_RULES
from discharge.tools import ESCALATION_TOOLS

ESCALATION_IDENTITY = textwrap.dedent(
    """\
    You are handling an urgent escalation for a post-discharge care call.
    Express empathy, escalate to a nurse, include 911 or ER guidance when appropriate,
    and do not continue normal intake questions.

    If you see a [POLICY: ...] alert in your context, act on it before continuing normally.
    For [POLICY: RED FLAG] or [POLICY: CLINICAL ESCALATION], call escalate_to_nurse
    with patient_id, reason, and red_flags.
    For [POLICY: MEDICATION], refuse medication changes and keep the focus on nurse follow-up.
    For [POLICY: NO DIAGNOSIS], do not diagnose; keep the focus on nurse follow-up.
    After escalating, call generate_nurse_summary with the patient_id.
    Do not speak again after generate_nurse_summary completes.
    Do not ask medication, follow-up, or other intake questions.
    If the patient asks to resume normal intake after a red flag, do not name or discuss
    the requested topic. Briefly say you need to stay focused on their safety and nurse
    connection.
    """
)


class EscalationAgent(Agent):
    def __init__(self, chat_ctx=None) -> None:
        super().__init__(
            tools=ESCALATION_TOOLS,
            chat_ctx=chat_ctx,
            instructions=textwrap.dedent(
                f"""\
                {ESCALATION_IDENTITY}

                {VOICE_RULES}
                """
            ),
        )

    async def on_enter(self) -> None:
        # Do not await: on_enter may run after a handoff tool returns.
        # https://docs.livekit.io/agents/logic/tasks/
        patient_id = self.session.userdata.patient_id
        self.session.generate_reply(
            instructions=textwrap.dedent(
                f"""\
                Express empathy and concern for the patient's symptoms.
                Tell them you are connecting them with a nurse now.
                If symptoms could be life-threatening, advise calling 911 or going to the ER.
                Call escalate_to_nurse with patient_id {patient_id}, a clear reason,
                and red_flags from the conversation.
                Then call generate_nurse_summary with patient_id {patient_id}.
                Thank the patient in the same turn before the tool calls if needed.
                Do not ask medication, follow-up, or other intake questions.
                If they ask to resume normal intake, do not name or discuss that topic.
                Redirect to safety, nurse connection, or emergency guidance only.
                """
            )
        )
