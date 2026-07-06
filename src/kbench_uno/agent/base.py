from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, StrictStr

from kbench_uno.card_data import action_display_name, card_display_name


class PlayDecision(BaseModel):
    """Agent decision for a turn in Uno."""

    action: StrictStr
    reason: StrictStr = ""


@dataclass
class AgentContext:
    """Private, structured Uno context for one player's decision."""

    player_name: str
    turn_number: int
    hand: list[str]
    hand_size: int
    target: str
    direction: int
    num_cards: list[dict[str, Any]]
    num_players: int
    legal_actions: list[str]
    play_order: list[str] = field(default_factory=list)
    public_history: list[dict[str, Any]] = field(default_factory=list)
    private_decision_history: list[dict[str, Any]] = field(default_factory=list)

    def hand_text(self) -> str:
        if not self.hand:
            return "- Empty hand."
        counts = Counter(self.hand)
        return "\n".join(
            f"- {card}: {card_display_name(card)} x{count}"
            for card, count in sorted(counts.items())
        )

    def legal_actions_text(self) -> str:
        return "\n".join(
            f"- {action}: {action_display_name(action)}" for action in self.legal_actions
        )

    def game_state_text(self) -> str:
        direction_text = "clockwise" if self.direction == 1 else "counter-clockwise"
        rows = [
            f"Current target: {self.target} ({card_display_name(self.target)})",
            f"Direction: {direction_text}",
            f"Current turn order from here: {self.play_order_text()}",
            "Player card counts:",
        ]
        for item in self.num_cards:
            marker = " (you)" if item["name"] == self.player_name else ""
            rows.append(f"- {item['name']}{marker}: {item['count']} cards")
        return "\n".join(rows)

    def play_order_text(self) -> str:
        if not self.play_order:
            return self.player_name
        return " -> ".join(
            f"{name} (you)" if name == self.player_name else name
            for name in self.play_order
        )

    def public_history_text(self) -> str:
        filtered = [
            item for item in self.public_history if item.get("type") != "turn_start"
        ]
        if not filtered:
            return "- No public actions yet."
        return "\n".join(f"- {item}" for item in filtered[-20:])

    def private_decision_history_text(self) -> str:
        if not self.private_decision_history:
            return "- No prior private decisions."
        rows = []
        for item in self.private_decision_history[-10:]:
            decision = item.get("decision", {})
            if isinstance(decision, dict):
                decision = {k: v for k, v in decision.items() if k != "reason"}
            rows.append(
                f"- Turn {item.get('turn_id')}: Action {decision}; "
                f"Reason: {item.get('reason', '')}"
            )
        return "\n".join(rows)

    def to_text(self) -> str:
        return (
            f"Player: {self.player_name}\n"
            f"Turn: {self.turn_number}\n\n"
            f"--- Your Hand ---\n{self.hand_text()}\n\n"
            f"--- Visible Game State ---\n{self.game_state_text()}\n\n"
            f"--- Legal Actions ---\n{self.legal_actions_text()}\n\n"
            f"--- Public History ---\n{self.public_history_text()}\n\n"
            f"--- Your Private Decision History ---\n"
            f"{self.private_decision_history_text()}"
        )


class BaseAgent:
    """Base class for Uno-compatible agents."""

    def bind(self, participant, game):
        self.participant = participant
        self.game = game
        return self

    def setup(self) -> None:
        return None

    def choose_action(self, context: AgentContext) -> PlayDecision:
        raise NotImplementedError

    def get_log(self) -> dict[str, Any] | None:
        return None

    def agent_name(self) -> str:
        return type(self).__name__

    def model_name(self) -> str:
        return ""
