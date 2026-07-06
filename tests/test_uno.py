from __future__ import annotations

import sys
import types
from collections import Counter
from types import SimpleNamespace

import pytest

import kbench_uno as uno
from kbench_uno.agent import BaseAgent, DefaultLLMAgent, InvalidAgentError, PlayDecision
from kbench_uno.card_data import ACTION_LIST, ACTION_SPACE, init_deck


class FirstLegalAgent(BaseAgent):
    def choose_action(self, context):
        return PlayDecision(action=context.legal_actions[0], reason="first legal")


class BadAgent(BaseAgent):
    def choose_action(self, context):
        return PlayDecision(action="not-legal", reason="bad")


class MissingActionAgent(BaseAgent):
    def choose_action(self, context):
        return {"reason": "missing action"}


class RandomLegalAgent(BaseAgent):
    def choose_action(self, context):
        index = (context.turn_number + len(context.player_name)) % len(context.legal_actions)
        return PlayDecision(action=context.legal_actions[index], reason="seeded legal")


def make_config(*agents, seed=1, max_turns=100):
    return uno.GameConfig(
        player_configs=[
            {"name": f"P{index}", "agent": agent, "evaluated": index == 0}
            for index, agent in enumerate(agents)
        ],
        seed=seed,
        max_turns=max_turns,
    )


def test_card_data_integrity():
    deck = init_deck()
    assert len(deck) == 108
    assert len(ACTION_LIST) == 61
    assert ACTION_SPACE["draw"] == 60
    counts = Counter(card["str"] for card in deck)
    assert counts["r-0"] == 1
    assert counts["g-9"] == 2
    assert counts["b-skip"] == 2
    assert counts["y-wild"] == 1
    assert counts["r-wild_draw_4"] == 1


def test_config_validation_and_duplicate_model_ids_allowed():
    llm = object()
    kbench = SimpleNamespace(llms={"model/a": llm})
    config = uno.build_benchmark_config(
        kbench,
        llm,
        opponent_model_ids=["model/a", "model/a"],
        player_names=["Eval", "A", "B"],
        seed=5,
        max_turns=12,
        llm_max_attempts=2,
    )
    assert config.max_turns == 12
    assert [item["model_id"] for item in config.player_configs[1:]] == ["model/a", "model/a"]
    with pytest.raises(TypeError, match="Unknown GameConfig override"):
        uno.build_benchmark_config(kbench, llm, opponent_model_ids=["model/a"], bogus=True)
    with pytest.raises(RuntimeError, match="not available"):
        uno.build_benchmark_config(kbench, llm, opponent_model_ids=["missing"])


def test_invalid_agent_shape_is_rejected():
    with pytest.raises(InvalidAgentError, match="missing required method"):
        uno.UnoGame(make_config(object(), FirstLegalAgent()))


def test_game_runs_to_completion_and_scores_timeout_rank():
    result = uno.run_uno_game(make_config(FirstLegalAgent(), FirstLegalAgent(), seed=7))
    assert result["end_reason"] in {"normal_win", "max_turns"}
    assert result["game_log"]["events"]
    assert result["final_state"]["rankings"] == result["final_rankings"]

    timeout = uno.run_uno_game(make_config(FirstLegalAgent(), FirstLegalAgent(), seed=3, max_turns=1))
    assert timeout["timeout"] is True
    rank_one = timeout["final_rankings"][0]["name"]
    assert uno.evaluated_player_ranked_first(timeout, rank_one) is True


def test_result_contains_private_decisions_and_versioned_replay():
    result = uno.run_uno_game(make_config(FirstLegalAgent(), FirstLegalAgent(), seed=7, max_turns=3))
    assert result["decision_log"]
    assert result["game_log"]["schema_version"] == "uno-game-log-v1"
    assert result["final_state"] == result["game_log"]["final_state"]
    assert "rankings" in result["final_state"]
    assert any(event["type"] == "agent_decision" for event in result["game_log"]["events"])
    assert not any(event.get("type") == "agent_decision" for event in result["public_history"])


def test_legal_actions_match_color_trait_wild_and_draw4_restriction():
    game = uno.UnoGame(make_config(FirstLegalAgent(), FirstLegalAgent(), seed=10))
    player = game.players[0]

    game.target = "r-5"
    player.hand = ["r-9", "g-5", "b-wild", "y-wild_draw_4"]
    legal = game._get_legal_actions(player)
    assert "r-9" in legal
    assert "g-5" in legal
    assert {"r-wild", "g-wild", "b-wild", "y-wild"}.issubset(legal)
    assert "r-wild_draw_4" not in legal

    player.hand = ["y-wild_draw_4"]
    assert game._get_legal_actions(player) == [
        "r-wild_draw_4",
        "g-wild_draw_4",
        "b-wild_draw_4",
        "y-wild_draw_4",
    ]

    player.hand = ["g-1"]
    assert game._get_legal_actions(player) == ["draw"]

    game.target = "b-wild"
    player.hand = ["b-1", "r-wild", "g-wild_draw_4", "r-wild_draw_4"]
    legal = game._get_legal_actions(player)
    assert "b-1" in legal and "r-1" not in legal
    assert "r-wild_draw_4" not in legal


def test_draw_action_autoplays_matching_color_and_recycles_deck():
    game = uno.UnoGame(make_config(FirstLegalAgent(), FirstLegalAgent(), seed=11))
    player = game.players[0]
    game.current_player_idx = 0
    game.target = "r-4"
    game.discard_pile = ["g-2", "r-4"]
    game.draw_pile = ["r-skip"]
    player.hand = ["g-1"]

    game._perform_draw(player)

    assert game.target == "r-skip"
    assert "r-skip" not in player.hand
    assert game.current_player_idx == 0
    assert any(event["type"] == "draw" and event["drawn_card_played"] for event in game.public_history)

    game.draw_pile = []
    game.discard_pile = ["g-2", game.target]
    card = game._draw_raw_card()
    assert card == "g-2"
    assert game.discard_pile == [game.target]


def test_draw_action_autoplays_wild_with_engine_chosen_color():
    game = uno.UnoGame(make_config(FirstLegalAgent(), FirstLegalAgent(), seed=14))
    player = game.players[0]
    game.current_player_idx = 0
    game.target = "r-4"
    game.draw_pile = ["g-wild"]
    before_hand = list(player.hand)

    game._perform_draw(player)

    assert game.target.endswith("-wild")
    assert game.target.split("-", 1)[0] in {"r", "g", "b", "y"}
    assert player.hand == before_hand
    assert game.discard_pile[-1] == game.target


def test_special_card_effects_skip_draw_and_two_player_reverse():
    game = uno.UnoGame(make_config(FirstLegalAgent(), FirstLegalAgent(), seed=12))
    game.current_player_idx = 0
    game.direction = 1
    game._apply_card_effects("r-reverse", intentional=True)
    assert game.current_player_idx == 0

    game = uno.UnoGame(make_config(FirstLegalAgent(), FirstLegalAgent(), FirstLegalAgent(), seed=12))
    game.current_player_idx = 0
    game.direction = 1
    game._apply_card_effects("r-draw_2", intentional=True)
    assert len(game.players[1].hand) == game.config.num_cards_per_player + 2
    assert game.current_player_idx == 2


def test_invalid_agent_output_is_rejected_without_fallback():
    with pytest.raises(InvalidAgentError, match="not in legal actions"):
        uno.run_uno_game(make_config(BadAgent(), FirstLegalAgent(), seed=5))


def test_malformed_custom_agent_decision_is_rejected_without_draw_fallback():
    game = uno.UnoGame(make_config(MissingActionAgent(), FirstLegalAgent(), seed=5))
    player = game.players[0]
    before_hand = list(player.hand)
    with pytest.raises(InvalidAgentError, match="malformed decision"):
        game._play_turn(player)
    assert player.hand == before_hand


def test_hidden_information_is_not_in_context_or_public_history():
    game = uno.UnoGame(make_config(FirstLegalAgent(), FirstLegalAgent(), seed=13))
    game.players[0].hand = ["r-1"]
    game.players[1].hand = ["g-9", "b-2"]
    context = game._build_context(game.players[0])
    text = context.to_text()
    assert "g-9" not in text and "b-2" not in text
    assert not any(item.get("type") == "agent_decision" for item in game.public_history)


def test_context_includes_current_play_order_and_filters_turn_start_history():
    game = uno.UnoGame(
        make_config(
            FirstLegalAgent(),
            FirstLegalAgent(),
            FirstLegalAgent(),
            seed=16,
        )
    )
    game.direction = -1
    player = game.players[1]
    game.public_history = [
        {"type": "turn_start", "turn": 4, "player": "P1"},
        {"type": "play_card", "turn": 4, "player": "P1", "card": "b-0"},
        {"type": "turn_start", "turn": 5, "player": "P0"},
        {"type": "reverse", "turn": 5, "new_direction": -1},
    ]

    context = game._build_context(player)
    text = context.to_text()

    assert "Current turn order from here: P1 (you) -> P0 -> P2" in text
    assert "turn_start" not in context.public_history_text()
    assert "play_card" in context.public_history_text()
    assert "reverse" in context.public_history_text()
    assert any(event["type"] == "turn_start" for event in game.public_history)


def test_private_decision_history_contains_only_own_decisions():
    game = uno.UnoGame(make_config(FirstLegalAgent(), FirstLegalAgent(), seed=15))
    p1, p2 = game.players
    c1 = game._build_context(p1)
    game._request_decision(p1, c1)
    c2 = game._build_context(p2)
    assert c2.private_decision_history == []
    next_c1 = game._build_context(p1)
    assert len(next_c1.private_decision_history) == 1
    assert next_c1.private_decision_history[0]["visible_to"] == [p1.name]


def test_llm_custom_prompt_prompt_order_retries_and_chat_isolation(monkeypatch):
    calls = []
    chat_names = []

    class FakeLLM:
        model = "fake/model"

        def prompt(self, prompt, schema):
            calls.append(prompt)
            if len(calls) == 1:
                return {"action": "illegal", "reason": "trying"}
            return {"action": "draw", "reason": "only legal move"}

    class FakeChats:
        def new(self, name, orphan=False):
            chat_names.append((name, orphan))

            class Manager:
                def __enter__(self_inner):
                    return self_inner

                def __exit__(self_inner, exc_type, exc, tb):
                    return False

            return Manager()

    monkeypatch.setitem(
        sys.modules,
        "kaggle_benchmarks",
        types.SimpleNamespace(chats=FakeChats()),
    )
    agent = DefaultLLMAgent(FakeLLM(), max_retries=2, sleep_seconds=0)
    participant = {"name": "LLM", "custom_prompt": "Prefer low numbers."}
    agent.bind(participant, SimpleNamespace())
    context = SimpleNamespace(
        player_name="LLM",
        turn_number=3,
        legal_actions=["draw"],
        to_text=lambda: "Player: LLM\n--- Legal Actions ---\n- draw",
    )

    decision = agent.choose_action(context)

    assert decision.action == "draw"
    assert len(calls) == 2
    assert "Prefer low numbers." in calls[-1]
    assert calls[-1].index("--- Uno Rules ---") < calls[-1].index("--- Dynamic Decision Context ---")
    assert "Correction Required" in calls[-1]
    assert len(chat_names) == 2
    assert all(orphan is False for _, orphan in chat_names)


def test_llm_repeated_invalid_output_raises_without_fallback(monkeypatch):
    class FakeLLM:
        def __init__(self):
            self.calls = 0

        def prompt(self, prompt, schema):
            self.calls += 1
            return {"action": "illegal", "reason": "still illegal"}

    monkeypatch.setitem(sys.modules, "kaggle_benchmarks", types.SimpleNamespace(chats=SimpleNamespace(new=lambda **_: _null_context())))
    llm = FakeLLM()
    agent = DefaultLLMAgent(llm, max_retries=2, sleep_seconds=0)
    context = SimpleNamespace(
        player_name="LLM",
        turn_number=1,
        legal_actions=["draw"],
        to_text=lambda: "Player: LLM\n--- Legal Actions ---\n- draw",
    )
    with pytest.raises(InvalidAgentError, match="failed to produce"):
        agent.choose_action(context)
    assert llm.calls == 2
    assert all(item["decision"] is None for item in agent.decision_log)


def test_llm_empty_reason_and_non_string_reason_are_retried(monkeypatch):
    responses = [
        {"action": "draw", "reason": ""},
        {"action": "draw", "reason": 123},
        {"action": "draw", "reason": "valid research reason"},
    ]

    class FakeLLM:
        def prompt(self, prompt, schema):
            return responses.pop(0)

    monkeypatch.setitem(sys.modules, "kaggle_benchmarks", types.SimpleNamespace(chats=SimpleNamespace(new=lambda **_: _null_context())))
    agent = DefaultLLMAgent(FakeLLM(), max_retries=3, sleep_seconds=0)
    context = SimpleNamespace(
        player_name="LLM",
        turn_number=1,
        legal_actions=["draw"],
        to_text=lambda: "Player: LLM\n--- Legal Actions ---\n- draw",
    )
    decision = agent.choose_action(context)
    assert decision.reason == "valid research reason"
    assert len(agent.decision_log) == 3
    assert agent.decision_log[0]["error"]
    assert agent.decision_log[1]["error"]


def test_raw_llm_uses_game_config_retry_and_pause_settings():
    class RawLLM:
        def prompt(self, prompt, schema):
            return {"action": "draw", "reason": "valid"}

    game = uno.UnoGame(
        uno.GameConfig(
            player_configs=[
                {"name": "A", "agent": RawLLM(), "evaluated": True},
                {"name": "B", "agent": FirstLegalAgent()},
            ],
            seed=1,
            llm_max_attempts=2,
            llm_pause_seconds=0,
        )
    )
    assert isinstance(game.players[0].agent, DefaultLLMAgent)
    assert game.players[0].agent.max_retries == 2
    assert game.players[0].agent.sleep_seconds == 0


def _null_context():
    class Manager:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    return Manager()


def test_randomized_starting_player_is_seeded():
    starts = []
    for seed in range(10):
        game = uno.UnoGame(make_config(FirstLegalAgent(), FirstLegalAgent(), seed=seed))
        start_event = next(item for item in game.public_history if item["type"] == "game_start")
        starts.append(start_event["starting_seat"])
    assert set(starts) == {0, 1}


def test_random_seed_reproduces_public_game_history():
    first = uno.run_uno_game(make_config(FirstLegalAgent(), FirstLegalAgent(), seed=33, max_turns=12))
    second = uno.run_uno_game(make_config(FirstLegalAgent(), FirstLegalAgent(), seed=33, max_turns=12))
    assert first["public_history"] == second["public_history"]


def test_supported_player_counts_smoke():
    for count in (2, 3, 4, 6, 10):
        configs = [
            {"name": f"P{i}", "agent": FirstLegalAgent(), "evaluated": i == 0}
            for i in range(count)
        ]
        result = uno.run_uno_game(
            uno.GameConfig(player_configs=configs, seed=10, max_turns=5)
        )
        assert len(result["players"]) == count
        assert result["game_log"]["events"]


def test_initial_card_effects_are_explicit_and_deterministic():
    game = uno.UnoGame(make_config(FirstLegalAgent(), FirstLegalAgent(), FirstLegalAgent(), seed=44))
    game.public_history.clear()
    game.game_log["events"].clear()
    game.current_player_idx = 0
    game.direction = 1
    game.target = "r-skip"
    game._apply_initial_target_effect()
    assert game.current_player_idx == 1
    assert game.public_history[-1]["type"] == "initial_effect"

    game.current_player_idx = 0
    game.direction = 1
    game.target = "g-reverse"
    game._apply_initial_target_effect()
    assert game.direction == -1
    assert game.current_player_idx == 2
    assert any(event["type"] == "reverse" for event in game.public_history)
