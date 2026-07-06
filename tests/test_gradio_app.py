from __future__ import annotations

import queue
import threading
from types import SimpleNamespace

import gradio as gr
import pytest

from kbench_uno.agent import AgentContext
from kbench_uno.gradio_app import (
    HUMAN_MODEL_ID,
    RANDOM_MODEL_ID,
    RUN_HUMAN_INPUTS,
    RUN_HUMAN_PENDING,
    GameStopped,
    GradioGameUI,
    HumanGradioAgent,
    HumanRequest,
    build_app,
    collect_state,
    default_state,
    export_config_code,
    export_config_payload,
    game_config_from_export,
    make_game_config,
    model_choices,
    queue_human_submission,
    randomize_names,
    render_board,
    result_json_update,
    validate_state,
    card_html,
)


def test_model_choices_and_config_round_trip():
    choices = model_choices(SimpleNamespace(llms={"live/model": object()}))
    assert HUMAN_MODEL_ID in choices and RANDOM_MODEL_ID in choices
    state = default_state(choices)
    state["players"] = [
        {"name": "Ada", "model": RANDOM_MODEL_ID, "custom_prompt": ""},
        {"name": "Lin", "model": RANDOM_MODEL_ID, "custom_prompt": "short"},
    ]
    validate_state(state)
    config = make_game_config(SimpleNamespace(llms={}), state)
    assert config.seed is None
    assert config.player_configs[1]["custom_prompt"] == "short"
    assert config.llm_pause_seconds == 1.0
    payload = export_config_payload(state)
    assert payload["settings"]["llm_call_delay"] == 1.0
    assert game_config_from_export(payload, SimpleNamespace(llms={})).max_turns == state["max_turns"]
    assert "run_uno_game(game_config)" in export_config_code(state)


def test_collect_state_rejects_invalid_values():
    values = [2, 0, 20, 7, 0.5]
    values += [
        "Ada", RANDOM_MODEL_ID, "",
        "Lin", RANDOM_MODEL_ID, "",
    ]
    values += ["Unused", RANDOM_MODEL_ID, ""] * 8
    state = collect_state(*values)
    validate_state(state)
    assert state["llm_call_delay"] == 0.5
    state["players"][1]["name"] = "Ada"
    with pytest.raises(ValueError, match="distinct"):
        validate_state(state)


def test_randomize_names_returns_updates_for_all_seats():
    updates = randomize_names(2)
    assert len(updates) == 10
    assert all("value" in update for update in updates)


def test_gradio_state_has_no_seed_and_cards_use_compact_labels():
    state = default_state([RANDOM_MODEL_ID, HUMAN_MODEL_ID])
    assert "seed" not in state
    assert "↺" in card_html("r-reverse", small=True)
    assert "REVERSE" not in card_html("r-reverse", small=True)
    assert "GREEN" not in card_html("g-draw_2", small=False).upper()
    assert "+2" in card_html("g-draw_2", small=True)
    assert "corner" not in card_html("g-draw_2", small=False)
    assert card_html("g-draw_2", small=False).count("card-mark") == 1


def test_human_submission_rejects_stale_request_id():
    run_id = "stale-run"
    RUN_HUMAN_INPUTS[run_id] = queue.Queue()
    RUN_HUMAN_PENDING[run_id] = "new-request"
    state = {
        "run_id": run_id,
        "human_request": {
            "run_id": run_id,
            "request_id": "old-request",
            "player_name": "Ada",
            "legal_actions": ["draw"],
        },
    }
    try:
        _, message, update = queue_human_submission(state, "draw")
        assert "no longer active" in message
        assert RUN_HUMAN_INPUTS[run_id].empty()
        assert update["interactive"] is False
    finally:
        RUN_HUMAN_INPUTS.pop(run_id, None)
        RUN_HUMAN_PENDING.pop(run_id, None)


def test_human_agent_waits_for_matching_response():
    run_id = "human-agent"
    RUN_HUMAN_INPUTS[run_id] = queue.Queue()

    class FakeUI:
        def check_stop(self):
            return False

        def request_human_decision(self, request):
            RUN_HUMAN_INPUTS[run_id].put(
                {"request_id": "stale", "player_name": request.player_name, "action": "r-1"}
            )
            RUN_HUMAN_INPUTS[run_id].put(
                {"request_id": request.request_id, "player_name": request.player_name, "action": "draw"}
            )

    agent = HumanGradioAgent(run_id)
    agent.game = SimpleNamespace(ui=FakeUI())
    context = AgentContext(
        player_name="Human",
        turn_number=1,
        hand=["g-4"],
        hand_size=1,
        target="r-2",
        direction=1,
        num_cards=[{"name": "Human", "count": 1}],
        num_players=1,
        legal_actions=["draw"],
    )
    try:
        decision = agent.choose_action(context)
        assert decision.action == "draw"
    finally:
        RUN_HUMAN_INPUTS.pop(run_id, None)


def test_gradio_ui_emits_snapshots_and_builds_without_server():
    updates = queue.Queue()
    stop_event = threading.Event()
    ui = GradioGameUI(updates, stop_event)
    ui.report("hello")
    ui.draw_game({"target": "r-5"})
    snapshot = updates.get_nowait()
    assert snapshot.report_text == "hello"
    rendered = render_board(snapshot)
    assert "c-r" in rendered
    assert "card-mark'>5" in rendered

    request = HumanRequest("run", "request", "Ada", "choose", ["draw"])
    try:
        ui.request_human_decision(request)
        assert RUN_HUMAN_PENDING["run"] == "request"
    finally:
        RUN_HUMAN_PENDING.pop("run", None)
    stop_event.set()
    with pytest.raises(GameStopped):
        ui.check_stop()

    app = build_app()
    assert isinstance(app, gr.Blocks)
    assert len(app.blocks) >= 40


def test_live_board_and_json_hide_private_hands_until_game_end():
    live_result = {
        "target": "r-5",
        "direction": 1,
        "current_player": "Ada",
        "players": [
            {"name": "Ada", "model_id": "human", "card_count": 1, "hand": ["g-9"]},
            {"name": "Lin", "model_id": "bot", "card_count": 2, "hand": ["b-2", "y-skip"]},
        ],
        "public_history": [],
        "decision_log": [{"player": "Lin", "reason": "private hand clue"}],
    }
    live_html = render_board(SimpleNamespace(result=live_result))
    assert "Green 9" not in live_html
    assert "Blue 2" not in live_html
    assert live_html.count("UNO") >= 3

    live_json = result_json_update(live_result, has_human=True)
    assert live_json["players"][0]["hand"] == "<hidden until game end>"
    assert "decision_log" not in live_json

    ended_result = dict(live_result, end_reason="normal_win", winner="Ada")
    ended_html = render_board(SimpleNamespace(result=ended_result))
    assert "c-g" in ended_html and "card-mark'>9" in ended_html
    ended_json = result_json_update(ended_result, has_human=True)
    assert ended_json["players"][1]["hand"] == ["b-2", "y-skip"]


def test_live_llm_only_board_and_json_show_hands_for_observation():
    live_result = {
        "target": "r-5",
        "direction": 1,
        "current_player": "Ada",
        "players": [
            {"name": "Ada", "model_id": "model-a", "card_count": 1, "hand": ["g-9"]},
            {"name": "Lin", "model_id": "model-b", "card_count": 2, "hand": ["b-2", "y-skip"]},
        ],
        "public_history": [],
        "decision_log": [{"player": "Lin", "reason": "observable after all-LLM game"}],
    }
    live_html = render_board(SimpleNamespace(result=live_result))
    assert "c-g" in live_html and "card-mark'>9" in live_html
    assert "c-b" in live_html and "card-mark'>2" in live_html

    live_json = result_json_update(live_result, has_human=False)
    assert live_json["players"][0]["hand"] == ["g-9"]
    assert "decision_log" in live_json
