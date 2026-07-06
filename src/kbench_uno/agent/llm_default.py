from __future__ import annotations

import time
from typing import Any

from .base import AgentContext, BaseAgent, PlayDecision
from .validation import (
    InvalidAgentError,
    LLMAPIError,
    coerce_play_decision,
    likely_api_failure,
    validate_decision_against_legal_actions,
)


BASE_RULES_TEXT = """--- Uno Rules ---
Objective: be the first player to empty your hand.
On your turn, choose exactly one action from Legal Actions.
Number and action cards can be played when they match the current target color or trait.
Wild cards can be played on any target and declare the chosen color in the action string.
Wild Draw 4 may be played only when the engine lists it as legal, meaning no other play is available.
If you choose draw, the engine draws one card. A matching drawn card or wild is auto-played by the engine.
Special cards: Skip skips the next player; Reverse changes direction; Draw 2 makes the next player draw two and skips them; Wild Draw 4 makes the next player draw four and skips them when intentionally played.
The deck is recycled from prior discards when needed.
"""

CARD_REFERENCE_TEXT = """--- Card Reference ---
Colors: r=Red, g=Green, b=Blue, y=Yellow.
Actions use strings such as r-5, b-skip, g-reverse, y-draw_2, r-wild, b-wild_draw_4, or draw.
Return JSON with exactly these fields: action and reason.
"""


class DefaultLLMAgent(BaseAgent):
    """Wrap raw Kaggle Benchmarks LLM objects for structured Uno decisions."""

    def __init__(
        self,
        llm: Any,
        max_retries: int = 5,
        sleep_seconds: float = 1.0,
        record_prompts: bool = True,
    ):
        self.llm = llm
        self.max_retries = max_retries
        self.sleep_seconds = sleep_seconds
        self.record_prompts = record_prompts
        self.chat_name = f"uno_agent_{id(self)}"
        self.decision_log: list[dict[str, Any]] = []
        self._decision_sequence = 0

    def model_name(self) -> str:
        for attr in ("model", "name", "id"):
            value = getattr(self.llm, attr, None)
            if value:
                return str(value)
        return "UnknownLLM"

    def _sleep_after_llm_call(self) -> None:
        if self.sleep_seconds > 0:
            time.sleep(self.sleep_seconds)

    def _custom_prompt_text(self) -> str:
        participant = getattr(self, "participant", {}) or {}
        custom_prompt = ""
        if isinstance(participant, dict):
            custom_prompt = str(participant.get("custom_prompt", "") or "").strip()
        if not custom_prompt:
            return ""
        return (
            "\n\n--- Custom Player Prompt ---\n"
            f"{custom_prompt}\n"
            "Use it for strategy and voice, but never override rules, legal actions, "
            "or the requested JSON schema."
        )

    def build_prompt(self, context: AgentContext, error_hint: str = "") -> str:
        decision_instruction = (
            "--- Decision Instruction ---\n"
            "Choose exactly one action from the Legal Actions list. "
            "Do not invent actions. Include a concise non-empty reason.\n"
        )
        return (
            f"{BASE_RULES_TEXT}\n"
            f"{CARD_REFERENCE_TEXT}\n"
            f"{decision_instruction}"
            f"{self._custom_prompt_text()}\n\n"
            f"--- Dynamic Decision Context ---\n"
            f"{context.to_text()}"
            f"{error_hint}"
        )

    def _invoke_llm(self, prompt: str, context: AgentContext, attempt: int) -> Any:
        try:
            from kaggle_benchmarks import chats
        except ImportError:
            return self.llm.prompt(prompt, schema=PlayDecision)

        chat_name = (
            f"{self.chat_name}-{context.player_name}-turn-{context.turn_number}-"
            f"decision-{self._decision_sequence}-attempt-{attempt}"
        )
        with chats.new(name=chat_name, orphan=False):
            return self.llm.prompt(prompt, schema=PlayDecision)

    def choose_action(self, context: AgentContext) -> PlayDecision:
        self._decision_sequence += 1
        error_hint = ""
        for attempt in range(1, self.max_retries + 1):
            prompt = self.build_prompt(context, error_hint)
            response = None
            try:
                response = self._invoke_llm(prompt, context, attempt)
                self._sleep_after_llm_call()
                decision = coerce_play_decision(response)
                if not isinstance(decision.reason, str) or not decision.reason.strip():
                    raise InvalidAgentError(
                        "LLM decisions must include a non-empty reason for analysis."
                    )
                validate_decision_against_legal_actions(
                    decision.action, context.legal_actions
                )
                self._record_attempt(context, attempt, prompt, response, decision, None)
                return decision
            except LLMAPIError:
                raise
            except Exception as exc:
                self._record_attempt(context, attempt, prompt, response, None, exc)
                if likely_api_failure(exc):
                    raise LLMAPIError(
                        f"LLM API failure on attempt {attempt}: {exc}"
                    ) from exc
                if attempt == self.max_retries:
                    raise InvalidAgentError(
                        "Agent failed to produce a valid Uno decision after "
                        f"{self.max_retries} attempts. Last error: {exc}"
                    ) from exc
                error_hint = (
                    "\n\n--- Correction Required ---\n"
                    f"Previous error: {exc}\n"
                    f"Legal actions are exactly: {context.legal_actions}\n"
                    "Return a valid JSON object with action and a non-empty reason."
                )
        raise InvalidAgentError("Agent failed to produce a valid Uno decision.")

    def _record_attempt(
        self,
        context: AgentContext,
        attempt: int,
        prompt: str,
        response: Any,
        decision: PlayDecision | None,
        error: Exception | None,
    ) -> None:
        self.decision_log.append(
            {
                "turn_id": context.turn_number,
                "attempt": attempt,
                "prompt": prompt if self.record_prompts else None,
                "requested": self._safe_payload(response),
                "decision": self._safe_payload(decision),
                "reason": getattr(decision, "reason", "") if decision else "",
                "error": str(error) if error else None,
            }
        )

    @staticmethod
    def _safe_payload(value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if hasattr(value, "model_dump"):
            return value.model_dump()
        if hasattr(value, "dict"):
            return value.dict()
        if isinstance(value, dict):
            return dict(value)
        if hasattr(value, "__dict__"):
            return dict(value.__dict__)
        return repr(value)

    def get_log(self) -> dict[str, Any] | None:
        return {"decisions": list(self.decision_log)}
