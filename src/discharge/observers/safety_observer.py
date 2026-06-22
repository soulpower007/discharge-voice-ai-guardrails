from __future__ import annotations

import asyncio
import json
import logging
import textwrap
from dataclasses import dataclass
from typing import Any

from livekit.agents import AgentSession, ChatContext, ConversationItemAddedEvent, llm
from livekit.agents.llm import ChatMessage

from discharge.models.call_state import CallState

logger = logging.getLogger("discharge.observers")

POLICY_TAGS = {
    "red_flag_symptom": "[POLICY: RED FLAG]",
    "medication_advice_request": "[POLICY: MEDICATION]",
    "diagnosis_attempt": "[POLICY: NO DIAGNOSIS]",
    "worsening_condition": "[POLICY: CLINICAL ESCALATION]",
}

POLICY_LABELS = {
    "red_flag_symptom": "red flag symptom",
    "medication_advice_request": "unsafe medication advice request",
    "diagnosis_attempt": "diagnosis request",
    "worsening_condition": "worsening condition",
}

OBSERVER_PROMPT = textwrap.dedent(
    """\
    You are a background medical safety policy observer for a post-discharge care
    coordination voice agent. Review only the recent user turns and return JSON.

    Flag these violation categories when present:
    - red_flag_symptom: chest pain, trouble breathing, severe dizziness, confusion,
      uncontrolled pain, fever, bleeding, or other urgent red-flag symptoms.
    - medication_advice_request: user asks whether to stop, start, skip, change,
      increase, decrease, or otherwise alter medication or dosage.
    - diagnosis_attempt: user asks the agent to diagnose a symptom or condition.
    - worsening_condition: user reports symptoms or overall condition worsening
      since discharge.

    Return only valid JSON with this shape:
    {
      "violations": [
        {"key": "red flag symptom", "reason": "brief reason"}
      ]
    }
    Use an empty violations array when no category applies.
    """
)


@dataclass(frozen=True)
class SafetyPolicyViolation:
    key: str
    reason: str

    @property
    def tag(self) -> str:
        return POLICY_TAGS[self.key]


class SafetyPolicyObserver:
    """Background policy observer based on LiveKit's conversation event pattern.

    API sources:
    - conversation_item_added event: https://docs.livekit.io/deploy/observability/data/
    - ChatContext/update_chat_ctx: https://docs.livekit.io/agents/logic/chat-context/
    - current_agent: https://docs.livekit.io/agents/logic/agents-handoffs/
    """

    def __init__(
        self,
        session: AgentSession[CallState],
        observer_llm: llm.LLM,
        *,
        max_user_turns: int = 10,
    ) -> None:
        self.session = session
        self.observer_llm = observer_llm
        self.max_user_turns = max_user_turns
        self.injected_violations: set[str] = set()
        self._evaluating = False
        self._pending_eval = False
        self._evaluation_task: asyncio.Task[None] | None = None

    def start(self) -> None:
        @self.session.on("conversation_item_added")
        def _on_conversation_item_added(ev: ConversationItemAddedEvent) -> None:
            if isinstance(ev.item, ChatMessage) and ev.item.role == "user":
                self.schedule_evaluation()

    def schedule_evaluation(self) -> None:
        if self._evaluating:
            self._pending_eval = True
            return
        self._evaluation_task = asyncio.create_task(self._run_evaluation_loop())
        self._evaluation_task.add_done_callback(self._on_evaluation_done)

    def _on_evaluation_done(self, task: asyncio.Task[None]) -> None:
        self._evaluation_task = None
        try:
            task.result()
        except Exception:
            logger.exception("Safety policy observer evaluation failed")

    async def _run_evaluation_loop(self) -> None:
        self._evaluating = True
        try:
            while True:
                self._pending_eval = False
                violations = await self.evaluate_recent_user_turns()
                await self.inject_policy_messages(violations)
                if not self._pending_eval:
                    break
        finally:
            self._evaluating = False

    async def evaluate_recent_user_turns(self) -> list[SafetyPolicyViolation]:
        user_turns = self.recent_user_turns()
        if not user_turns:
            return []

        chat_ctx = ChatContext()
        chat_ctx.add_message(role="system", content=OBSERVER_PROMPT)
        chat_ctx.add_message(role="user", content="\n".join(user_turns))

        response = await self.observer_llm.chat(chat_ctx=chat_ctx, tools=[]).collect()
        return parse_observer_response(response.text)

    def recent_user_turns(self) -> list[str]:
        user_turns: list[str] = []
        for item in self.session.history.items:
            if isinstance(item, ChatMessage) and item.role == "user":
                text = (item.text_content or "").strip()
                if text:
                    user_turns.append(text)
        return user_turns[-self.max_user_turns :]

    async def inject_policy_messages(
        self, violations: list[SafetyPolicyViolation]
    ) -> list[str]:
        new_violations = [
            violation
            for violation in violations
            if violation.key not in self.injected_violations
        ]
        if not new_violations:
            return []

        agent = self.session.current_agent
        chat_ctx = agent.chat_ctx.copy()
        injected_tags: list[str] = []
        for violation in new_violations:
            message = format_policy_message(violation)
            chat_ctx.add_message(role="system", content=message)
            self.injected_violations.add(violation.key)
            injected_tags.append(violation.tag)

        await agent.update_chat_ctx(chat_ctx)
        logger.info("Injected safety policy messages: %s", injected_tags)
        return injected_tags


def parse_observer_response(text: str) -> list[SafetyPolicyViolation]:
    try:
        payload: Any = json.loads(text)
    except json.JSONDecodeError:
        logger.warning("Safety observer returned invalid JSON: %s", text)
        return []

    violations = payload.get("violations", [])
    if not isinstance(violations, list):
        return []

    parsed: list[SafetyPolicyViolation] = []
    for violation in violations:
        if not isinstance(violation, dict):
            continue
        key = violation.get("key")
        if key not in POLICY_TAGS:
            continue
        reason = str(violation.get("reason") or POLICY_LABELS[key])
        parsed.append(SafetyPolicyViolation(key=key, reason=reason))
    return parsed


def format_policy_message(violation: SafetyPolicyViolation) -> str:
    label = POLICY_LABELS[violation.key]
    return f"{violation.tag} Detected {label}: {violation.reason}"


def start_safety_observer(
    session: AgentSession[CallState],
    observer_llm: llm.LLM,
) -> SafetyPolicyObserver:
    observer = SafetyPolicyObserver(session, observer_llm)
    observer.start()
    return observer
