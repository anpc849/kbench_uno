from __future__ import annotations

import kbench_uno as uno
from kbench_uno.agent import BaseAgent, PlayDecision


class RotatingLegalAgent(BaseAgent):
    def choose_action(self, context):
        action = context.legal_actions[(context.turn_number + len(context.hand)) % len(context.legal_actions)]
        return PlayDecision(action=action, reason="rotating legal action")


def test_seeded_stress_games_keep_invariants():
    for seed in range(8):
        config = uno.GameConfig(
            player_configs=[
                {"name": "A", "agent": RotatingLegalAgent(), "evaluated": True},
                {"name": "B", "agent": RotatingLegalAgent()},
                {"name": "C", "agent": RotatingLegalAgent()},
            ],
            seed=seed,
            max_turns=150,
        )
        result = uno.run_uno_game(config)
        assert result["end_reason"] in {"normal_win", "max_turns"}
        assert len(result["final_rankings"]) == 3
        total_cards = result["final_state"]["draw_pile_count"]
        total_cards += len(result["final_state"]["discard_pile"])
        total_cards += sum(player["cards_remaining"] for player in result["players"])
        assert total_cards == 108
