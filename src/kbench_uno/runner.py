from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any

from .agent import AgentContext
from .agent.llm_default import DefaultLLMAgent
from .agent.validation import (
    bind_and_validate_agent,
    coerce_and_validate_decision,
    is_raw_kbench_llm,
)
from .card_data import (
    COLORS,
    WILD_ACTIONS,
    WILD_DRAW_4_ACTIONS,
    card_display_name,
    card_type_for_trait,
    init_deck,
    split_card,
)
from .config import GameConfig


@dataclass
class PlayerState:
    name: str
    agent: Any
    seat: int
    model_id: str
    evaluated: bool
    hand: list[str] = field(default_factory=list)
    alive: bool = True


@dataclass
class CardState:
    card_type: str
    color: str
    trait: str
    str: str


def parse_card(card: str) -> CardState:
    color, trait = split_card(card)
    return CardState(card_type_for_trait(trait), color, trait, card)


class UnoGame:
    def __init__(self, config: GameConfig, ui_observer=None):
        self.config = config
        self.ui = ui_observer
        self.rng = random.Random(config.seed)

        self.players: list[PlayerState] = []
        for index, pconf in enumerate(config.player_configs):
            agent = pconf["agent"]
            if is_raw_kbench_llm(agent):
                agent = DefaultLLMAgent(
                    agent,
                    max_retries=config.llm_max_attempts,
                    sleep_seconds=config.llm_pause_seconds,
                    record_prompts=config.record_llm_prompts,
                )
            agent = bind_and_validate_agent(agent, pconf, self)
            self.players.append(
                PlayerState(
                    name=pconf["name"],
                    agent=agent,
                    seat=index,
                    model_id=pconf.get("model_id", ""),
                    evaluated=bool(pconf.get("evaluated", False)),
                )
            )

        self.draw_pile = [card["str"] for card in init_deck()]
        self.rng.shuffle(self.draw_pile)
        self.discard_pile: list[str] = []
        self.target: str = ""
        self.direction = 1
        self.current_player_idx = 0
        self.turn_number = 1
        self.turns_completed = 0
        self.winner: str | None = None
        self.timeout = False
        self.end_reason: str | None = None

        self.public_history: list[dict[str, Any]] = []
        self.decision_log: list[dict[str, Any]] = []
        self.game_log: dict[str, Any] = {
            "schema_version": "uno-game-log-v1",
            "seed": config.seed,
            "events": [],
        }

        self._deal_initial_cards()
        self._flip_initial_target()
        self.current_player_idx = self.rng.randrange(len(self.players))
        self._log_event(
            "game_start",
            players=[p.name for p in self.players],
            starting_player=self.players[self.current_player_idx].name,
            starting_seat=self.current_player_idx,
            initial_target=self.target,
        )
        self._apply_initial_target_effect()

    def _deal_initial_cards(self) -> None:
        for _ in range(self.config.num_cards_per_player):
            for player in self.players:
                card = self._draw_raw_card()
                if card is not None:
                    player.hand.append(card)

    def _flip_initial_target(self) -> None:
        top = self._draw_raw_card()
        while top is not None and parse_card(top).trait == "wild_draw_4":
            self.draw_pile.append(top)
            self.rng.shuffle(self.draw_pile)
            top = self._draw_raw_card()
        if top is None:
            raise RuntimeError("Unable to start Uno: deck is empty.")
        state = parse_card(top)
        if state.trait == "wild":
            top = f"{self.rng.choice(COLORS)}-wild"
        self.target = top
        self.discard_pile.append(top)

    def _apply_initial_target_effect(self) -> None:
        state = parse_card(self.target)
        start = self.current_player_idx
        if state.trait == "skip":
            skipped = self.players[start].name
            self.current_player_idx = self._next_index(start)
            self._log_event(
                "initial_effect",
                card=self.target,
                effect_description=f"{skipped} was skipped by the initial card.",
            )
        elif state.trait == "reverse":
            self.direction *= -1
            self.current_player_idx = self._next_index(start)
            self._log_event(
                "initial_effect",
                card=self.target,
                effect_description="Play direction was reversed by the initial card.",
            )
            self._log_event("reverse", new_direction=self.direction)
        elif state.trait == "draw_2":
            drawn = self._draw_penalty_cards(self.players[start], 2)
            self._log_event(
                "initial_effect",
                card=self.target,
                effect_description=f"{self.players[start].name} drew {drawn} cards.",
            )
            self._log_event(
                "draw_penalty",
                player=self.players[start].name,
                count=drawn,
                source_card=self.target,
            )
        elif state.trait == "wild":
            self._log_event(
                "initial_effect",
                card=self.target,
                effect_description=(
                    f"Initial wild declared {card_display_name(self.target).split()[0]}."
                ),
            )

    def start(self) -> None:
        while True:
            self._check_stop()
            if self.winner is not None:
                break
            if self.turns_completed >= self.config.max_turns:
                self.timeout = True
                self.end_reason = "max_turns"
                self._log_event(
                    "game_end",
                    winner=None,
                    end_reason="max_turns",
                    rankings=self._card_count_rankings(),
                )
                break

            player = self.players[self.current_player_idx]
            self._play_turn(player)
            self.turns_completed += 1
            self.turn_number += 1

    def _play_turn(self, player: PlayerState) -> None:
        self._log_event("turn_start", player=player.name)
        context = self._build_context(player)
        decision = self._request_decision(player, context)
        self._execute_action(player, decision.action)
        if not player.hand:
            self.winner = player.name
            self.end_reason = "normal_win"
            self._log_event("game_end", winner=player.name, end_reason="normal_win")

    def _request_decision(self, player: PlayerState, context: AgentContext):
        try:
            raw = player.agent.choose_action(context)
            decision = coerce_and_validate_decision(raw, context)
        except Exception as exc:
            self._record_decision(player, context, None, error=str(exc))
            raise
        self._record_decision(player, context, decision, error=None)
        return decision

    def _record_decision(
        self,
        player: PlayerState,
        context: AgentContext,
        decision,
        error: str | None,
    ) -> None:
        if decision is None:
            payload = None
        elif hasattr(decision, "model_dump"):
            payload = decision.model_dump()
        elif hasattr(decision, "dict"):
            payload = decision.dict()
        elif hasattr(decision, "__dict__"):
            payload = dict(decision.__dict__)
        else:
            payload = repr(decision)
        event = {
            "player": player.name,
            "turn_id": self.turn_number,
            "decision": payload,
            "reason": getattr(decision, "reason", "") if decision is not None else "",
            "error": error,
            "private": True,
            "visible_to": [player.name],
        }
        self.decision_log.append(event)
        self.game_log["events"].append(
            {
                "event_id": len(self.game_log["events"]) + 1,
                "turn": self.turn_number,
                "type": "agent_decision",
                **copy.deepcopy(event),
            }
        )

    def _execute_action(self, player: PlayerState, action: str) -> None:
        if action == "draw":
            self._perform_draw(player)
            return

        card = self._remove_card_from_hand(player, action)
        self.target = card
        self.discard_pile.append(card)
        self._log_event(
            "play_card",
            player=player.name,
            card=card,
            target_after=self.target,
        )
        self._apply_card_effects(card, intentional=True)

    def _remove_card_from_hand(self, player: PlayerState, action: str) -> str:
        action_state = parse_card(action)
        if action_state.trait in {"wild", "wild_draw_4"}:
            for index, card in enumerate(player.hand):
                if parse_card(card).trait == action_state.trait:
                    player.hand.pop(index)
                    return action
        else:
            for index, card in enumerate(player.hand):
                if card == action:
                    player.hand.pop(index)
                    return action
        raise RuntimeError(
            f"{player.name} could not play {action!r}; card is not in hand."
        )

    def _perform_draw(self, player: PlayerState) -> None:
        drawn = self._draw_raw_card()
        if drawn is None:
            self._log_event("draw", player=player.name, drawn_card_played=False)
            self.current_player_idx = self._next_index(player.seat)
            return

        state = parse_card(drawn)
        played_card: str | None = None
        if state.card_type == "wild":
            played_card = f"{self.rng.choice(COLORS)}-{state.trait}"
            self.target = played_card
            self.discard_pile.append(played_card)
            self.current_player_idx = self._next_index(player.seat)
        elif state.color == parse_card(self.target).color:
            played_card = drawn
            self.target = played_card
            self.discard_pile.append(played_card)
            if state.card_type == "number":
                self.current_player_idx = self._next_index(player.seat)
            else:
                self._apply_card_effects(played_card, intentional=False)
        else:
            player.hand.append(drawn)
            self.current_player_idx = self._next_index(player.seat)

        self._log_event(
            "draw",
            player=player.name,
            drawn_card_played=played_card is not None,
            card_played=played_card,
        )

    def _apply_card_effects(self, card: str, *, intentional: bool) -> None:
        state = parse_card(card)
        current = self.current_player_idx
        if state.card_type == "number" or state.trait == "wild":
            self.current_player_idx = self._next_index(current)
            return
        if state.trait == "reverse":
            self.direction *= -1
            self._log_event("reverse", new_direction=self.direction)
            if len(self.players) == 2:
                skipped = self._next_index(current)
                self._log_event(
                    "skip",
                    player_skipped=self.players[skipped].name,
                    source_card=card,
                )
                self.current_player_idx = current
            else:
                self.current_player_idx = self._next_index(current)
            return
        if state.trait == "skip":
            skipped = self._next_index(current)
            self._log_event(
                "skip",
                player_skipped=self.players[skipped].name,
                source_card=card,
            )
            self.current_player_idx = self._next_index(skipped)
            return
        if state.trait == "draw_2":
            target_idx = self._next_index(current)
            drawn = self._draw_penalty_cards(self.players[target_idx], 2)
            self._log_event(
                "draw_penalty",
                player=self.players[target_idx].name,
                count=drawn,
                source_card=card,
            )
            self.current_player_idx = self._next_index(target_idx)
            return
        if state.trait == "wild_draw_4":
            if intentional:
                target_idx = self._next_index(current)
                drawn = self._draw_penalty_cards(self.players[target_idx], 4)
                self._log_event(
                    "draw_penalty",
                    player=self.players[target_idx].name,
                    count=drawn,
                    source_card=card,
                )
                self.current_player_idx = self._next_index(target_idx)
            else:
                self.current_player_idx = self._next_index(current)

    def _draw_penalty_cards(self, player: PlayerState, count: int) -> int:
        drawn = 0
        for _ in range(count):
            card = self._draw_raw_card()
            if card is None:
                break
            player.hand.append(card)
            drawn += 1
        return drawn

    def _draw_raw_card(self) -> str | None:
        if not self.draw_pile:
            self._replace_deck()
        if not self.draw_pile:
            return None
        return self.draw_pile.pop()

    def _replace_deck(self) -> None:
        if len(self.discard_pile) <= 1:
            return
        current_target = self.discard_pile[-1]
        recycled = self.discard_pile[:-1]
        self.discard_pile = [current_target]
        self.draw_pile.extend(recycled)
        self.rng.shuffle(self.draw_pile)
        self._log_event("deck_recycled", cards_reshuffled=len(recycled))

    def _next_index(self, index: int) -> int:
        return (index + self.direction) % len(self.players)

    def _get_legal_actions(self, player: PlayerState) -> list[str]:
        target = parse_card(self.target)
        legal_actions: list[str] = []
        wild_draw_4_actions: list[str] = []
        has_wild = False
        has_wild_draw_4 = False

        for card in player.hand:
            state = parse_card(card)
            if state.card_type == "wild":
                if state.trait == "wild_draw_4" and not has_wild_draw_4:
                    has_wild_draw_4 = True
                    wild_draw_4_actions.extend(WILD_DRAW_4_ACTIONS)
                elif state.trait == "wild" and not has_wild:
                    has_wild = True
                    legal_actions.extend(WILD_ACTIONS)
            elif target.card_type == "wild":
                if state.color == target.color:
                    legal_actions.append(card)
            elif state.color == target.color or state.trait == target.trait:
                legal_actions.append(card)

        if not legal_actions:
            legal_actions = wild_draw_4_actions
        if not legal_actions:
            legal_actions = ["draw"]
        return list(dict.fromkeys(legal_actions))

    def _build_context(self, player: PlayerState) -> AgentContext:
        return AgentContext(
            player_name=player.name,
            turn_number=self.turn_number,
            hand=list(player.hand),
            hand_size=len(player.hand),
            target=self.target,
            direction=self.direction,
            num_cards=[
                {"name": item.name, "count": len(item.hand), "seat": item.seat}
                for item in self.players
            ],
            num_players=len(self.players),
            legal_actions=self._get_legal_actions(player),
            play_order=[
                self.players[(player.seat + offset * self.direction) % len(self.players)].name
                for offset in range(len(self.players))
            ],
            public_history=copy.deepcopy(
                self.public_history[-self.config.context_public_history_limit :]
            ),
            private_decision_history=self._private_decision_history_for(player.name),
        )

    def _private_decision_history_for(self, player_name: str) -> list[dict[str, Any]]:
        return [
            copy.deepcopy(event)
            for event in self.decision_log
            if player_name in event.get("visible_to", [])
        ][-self.config.context_private_history_limit :]

    def _log_event(self, event_type: str, **kwargs) -> None:
        event = {"type": event_type, "turn": self.turn_number, **kwargs}
        self.public_history.append(event)
        self.game_log["events"].append(
            {
                "event_id": len(self.game_log["events"]) + 1,
                **copy.deepcopy(event),
            }
        )
        if self.ui:
            if callable(getattr(self.ui, "report", None)):
                self.ui.report(f"Event: {event}")
            if callable(getattr(self.ui, "draw_game", None)):
                self.ui.draw_game(self._build_snapshot())

    def _check_stop(self) -> None:
        if self.ui and callable(getattr(self.ui, "check_stop", None)):
            if self.ui.check_stop():
                raise InterruptedError("Game stopped by UI")

    def _build_snapshot(self) -> dict[str, Any]:
        return {
            "turn": self.turn_number,
            "turns_completed": self.turns_completed,
            "winner": self.winner,
            "timeout": self.timeout,
            "end_reason": self.end_reason,
            "target": self.target,
            "direction": self.direction,
            "current_player": self.players[self.current_player_idx].name,
            "draw_pile_count": len(self.draw_pile),
            "discard_pile_count": len(self.discard_pile),
            "players": [
                {
                    "name": p.name,
                    "seat": p.seat,
                    "model_id": p.model_id,
                    "evaluated": p.evaluated,
                    "card_count": len(p.hand),
                    "hand": list(p.hand),
                    "alive": p.alive,
                }
                for p in self.players
            ],
            "public_history": copy.deepcopy(self.public_history),
            "decision_log": copy.deepcopy(self.decision_log),
        }

    def validate_invariants(self, *, full_history: bool = False) -> None:
        all_cards = len(self.draw_pile) + len(self.discard_pile)
        all_cards += sum(len(player.hand) for player in self.players)
        assert all_cards == 108, "Uno card count drifted from 108"
        public_events = self.public_history if full_history else self.public_history[-1:]
        private_decisions = self.decision_log if full_history else self.decision_log[-1:]
        assert not any(
            event.get("type") == "agent_decision" for event in public_events
        ), "private agent decision leaked into public history"
        for decision in private_decisions:
            assert decision.get("visible_to") == [decision.get("player")]

    def _card_count_rankings(self) -> list[dict[str, Any]]:
        players_summary = [
            {
                "name": p.name,
                "seat": p.seat,
                "evaluated": p.evaluated,
                "cards_remaining": len(p.hand),
            }
            for p in self.players
        ]
        return _card_count_rankings(players_summary)


def _card_count_rankings(players_summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(players_summary, key=lambda item: (item["cards_remaining"], item["seat"]))
    rankings = []
    previous_count = None
    current_rank = 0
    for index, player in enumerate(ordered, start=1):
        if player["cards_remaining"] != previous_count:
            current_rank = index
            previous_count = player["cards_remaining"]
        rankings.append(
            {
                "rank": current_rank,
                "name": player["name"],
                "seat": player["seat"],
                "evaluated": player.get("evaluated", False),
                "cards_remaining": player["cards_remaining"],
            }
        )
    return rankings


def evaluated_player_ranked_first(result: dict[str, Any], player_name: str) -> bool:
    return any(
        row["name"] == player_name and row["rank"] == 1
        for row in result.get("final_rankings", [])
    )


def score_evaluated_player(result: dict[str, Any], player_name: str) -> bool:
    if result.get("timeout"):
        return evaluated_player_ranked_first(result, player_name)
    return result.get("winner") == player_name


def run_uno_game(game_config: GameConfig, ui=None) -> dict[str, Any]:
    game = UnoGame(game_config, ui_observer=ui)
    game.start()

    players_summary = [
        {
            "name": p.name,
            "seat": p.seat,
            "model_id": p.model_id,
            "evaluated": p.evaluated,
            "cards_remaining": len(p.hand),
            "hand": list(p.hand),
            "alive": p.alive,
        }
        for p in game.players
    ]
    final_rankings = _card_count_rankings(players_summary)
    final_state = {
        "turns_played": game.turns_completed,
        "end_reason": game.end_reason,
        "target": game.target,
        "direction": game.direction,
        "draw_pile_count": len(game.draw_pile),
        "discard_pile": list(game.discard_pile),
        "players": copy.deepcopy(players_summary),
        "rankings": copy.deepcopy(final_rankings),
    }

    game.game_log["winner"] = game.winner
    game.game_log["timeout"] = game.timeout
    game.game_log["end_reason"] = game.end_reason
    game.game_log["final_state"] = copy.deepcopy(final_state)

    agent_logs: dict[str, Any] = {}
    for player in game.players:
        if callable(getattr(player.agent, "get_log", None)):
            log = player.agent.get_log()
            if log is not None:
                agent_logs[player.name] = log

    return {
        "winner": game.winner,
        "timeout": game.timeout,
        "end_reason": game.end_reason,
        "turns_played": game.turns_completed,
        "players": players_summary,
        "final_rankings": final_rankings,
        "final_state": final_state,
        "public_history": game.public_history,
        "decision_log": game.decision_log,
        "agent_logs": agent_logs,
        "game_log": game.game_log,
    }
