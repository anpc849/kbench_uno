from __future__ import annotations

from typing import Any

from .base import PlayDecision


class InvalidAgentError(Exception):
    """Raised when an agent violates the game interface."""


class LLMAPIError(Exception):
    """Raised when an LLM API failure should stop the benchmark."""


def is_raw_kbench_llm(obj: Any) -> bool:
    return hasattr(obj, "prompt") and not hasattr(obj, "choose_action")


def validate_agent_shape(agent: Any) -> None:
    for method in ("bind", "choose_action"):
        if not hasattr(agent, method) or not callable(getattr(agent, method)):
            raise InvalidAgentError(
                f"Agent {type(agent).__name__} is missing required method {method!r}."
            )


def bind_and_validate_agent(agent_instance: Any, participant, game) -> Any:
    validate_agent_shape(agent_instance)
    bound_agent = agent_instance.bind(participant, game)
    if bound_agent is None:
        bound_agent = agent_instance
    validate_agent_shape(bound_agent)
    if not hasattr(bound_agent, "participant") or bound_agent.participant is not participant:
        raise InvalidAgentError(
            f"Agent {type(bound_agent).__name__} failed to bind participant properly."
        )
    if hasattr(bound_agent, "setup") and callable(bound_agent.setup):
        bound_agent.setup()
    return bound_agent


def coerce_play_decision(obj: Any) -> PlayDecision:
    if isinstance(obj, PlayDecision):
        return obj
    if isinstance(obj, dict):
        return PlayDecision(**obj)
    return PlayDecision(
        action=getattr(obj, "action"),
        reason=getattr(obj, "reason", ""),
    )


def validate_decision_against_legal_actions(
    action: str, legal_actions: list[str]
) -> None:
    if action not in legal_actions:
        raise InvalidAgentError(
            f"Action {action!r} is not in legal actions: {legal_actions}"
        )


def coerce_and_validate_decision(obj: Any, context) -> PlayDecision:
    try:
        decision = coerce_play_decision(obj)
        validate_decision_against_legal_actions(decision.action, context.legal_actions)
        return decision
    except InvalidAgentError:
        raise
    except Exception as exc:
        raise InvalidAgentError(f"Agent returned a malformed decision: {exc}") from exc


def likely_api_failure(err: Exception) -> bool:
    text = str(err).lower()
    return any(
        term in text
        for term in (
            "api_key",
            "unauthorized",
            "rate limit",
            "quota",
            "connection",
            "timeout",
            "not found",
            "internal server error",
            "bad gateway",
            "googleapi",
            "openaierror",
        )
    )
