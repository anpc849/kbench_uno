from __future__ import annotations

import argparse
import html
import importlib
import json
import os
import queue
import sys
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr

from .agent import AgentContext, BaseAgent, PlayDecision
from .card_data import COLOR_NAMES, card_display_name
from .config import GameConfig, generate_player_names
from .runner import run_uno_game


MAX_PLAYERS = 10
HUMAN_MODEL_ID = "human"
RANDOM_MODEL_ID = "deterministic/random-legal"
DEFAULT_MODEL_IDS = [
    RANDOM_MODEL_ID,
    "google/gemini-3.1-flash-lite-preview",
    "qwen/qwen3-235b-a22b-instruct-2507",
]

RUN_STOP_EVENTS: dict[str, threading.Event] = {}
RUN_HUMAN_INPUTS: dict[str, queue.Queue] = {}
RUN_HUMAN_PENDING: dict[str, str] = {}


class GameStopped(Exception):
    """Raised at a safe game boundary after the user requests Stop."""


@dataclass
class GradioSnapshot:
    report_text: str
    result: dict[str, Any]


@dataclass
class HumanRequest:
    run_id: str
    request_id: str
    player_name: str
    prompt: str
    legal_actions: list[str]

    def to_payload(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "request_id": self.request_id,
            "player_name": self.player_name,
            "prompt": self.prompt,
            "legal_actions": list(self.legal_actions),
        }


class RandomLegalAgent(BaseAgent):
    def choose_action(self, context: AgentContext) -> PlayDecision:
        index = (context.turn_number + len(context.player_name)) % len(context.legal_actions)
        action = context.legal_actions[index]
        return PlayDecision(action=action, reason="Deterministic legal action.")

    def model_name(self) -> str:
        return RANDOM_MODEL_ID


class HumanGradioAgent(BaseAgent):
    """Human agent that waits for the active Gradio request id."""

    def __init__(self, run_id: str):
        self.run_id = str(run_id)

    def choose_action(self, context: AgentContext) -> PlayDecision:
        ui = getattr(getattr(self, "game", None), "ui", None)
        if ui is None or not callable(getattr(ui, "request_human_decision", None)):
            raise RuntimeError("Human players require the Gradio app.")
        request = HumanRequest(
            run_id=self.run_id,
            request_id=(
                f"{self.run_id}:{context.player_name}:{context.turn_number}:"
                f"{time.time_ns()}"
            ),
            player_name=context.player_name,
            prompt=context.to_text(),
            legal_actions=list(context.legal_actions),
        )
        ui.request_human_decision(request)
        inputs = RUN_HUMAN_INPUTS.setdefault(self.run_id, queue.Queue())
        while True:
            ui.check_stop()
            try:
                response = inputs.get(timeout=0.2)
            except queue.Empty:
                continue
            if (
                response.get("request_id") == request.request_id
                and response.get("player_name") == context.player_name
            ):
                return PlayDecision(
                    action=response["action"],
                    reason="Human decision submitted through Gradio.",
                )

    def model_name(self) -> str:
        return HUMAN_MODEL_ID

    def get_log(self) -> dict[str, Any] | None:
        return {"human": True}


class GradioGameUI:
    def __init__(self, updates: queue.Queue, stop_event: threading.Event):
        self.updates = updates
        self.stop_event = stop_event
        self.report_text = ""

    def check_stop(self):
        if self.stop_event.is_set():
            raise GameStopped("Game stopped by user.")
        return False

    def report(self, text: str):
        self.check_stop()
        self.report_text = str(text or "")

    def draw_game(self, snapshot: dict[str, Any]):
        self.check_stop()
        self.updates.put(GradioSnapshot(self.report_text, snapshot))

    def request_human_decision(self, request: HumanRequest):
        self.check_stop()
        RUN_HUMAN_PENDING[request.run_id] = request.request_id
        self.updates.put(request)


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def workspace_root() -> Path:
    return project_root().parent


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ[key.strip()] = value.strip().strip('"').strip("'")


def load_kbench():
    local_src = workspace_root() / "kaggle-benchmarks" / "src"
    if local_src.exists() and str(local_src) not in sys.path:
        sys.path.insert(0, str(local_src))
    import kaggle_benchmarks as kbench

    try:
        if len(list(kbench.llms.keys())) > 0:
            return kbench
    except Exception as exc:
        raise RuntimeError("Unable to inspect kbench.llms.") from exc
    load_env_file(workspace_root() / "kaggle-benchmarks" / ".env")
    kbench = importlib.reload(kbench)
    if len(list(kbench.llms.keys())) == 0:
        raise RuntimeError("kbench.llms is empty after loading the local .env file.")
    return kbench


def model_choices(kbench) -> list[str]:
    choices = list(getattr(kbench, "llms", {}).keys()) if kbench else []
    if not choices:
        choices = list(DEFAULT_MODEL_IDS)
    for extra in (HUMAN_MODEL_ID, RANDOM_MODEL_ID):
        if extra not in choices:
            choices.insert(0, extra)
    return choices


def default_state(choices: list[str]) -> dict[str, Any]:
    names = generate_player_names(MAX_PLAYERS)
    model = RANDOM_MODEL_ID if RANDOM_MODEL_ID in choices else choices[0]
    return {
        "player_count": 2,
        "evaluated_index": 0,
        "max_turns": 100,
        "num_cards_per_player": 7,
        "llm_call_delay": 1.0,
        "players": [
            {"name": names[index], "model": model, "custom_prompt": ""}
            for index in range(MAX_PLAYERS)
        ],
    }


def collect_state(*values) -> dict[str, Any]:
    state = {
        "player_count": int(values[0]),
        "evaluated_index": int(values[1]),
        "max_turns": int(values[2]),
        "num_cards_per_player": int(values[3]),
        "llm_call_delay": float(values[4] or 0),
        "players": [],
    }
    cursor = 5
    for _ in range(MAX_PLAYERS):
        state["players"].append(
            {
                "name": str(values[cursor] or "").strip(),
                "model": str(values[cursor + 1] or "").strip(),
                "custom_prompt": str(values[cursor + 2] or "").strip(),
            }
        )
        cursor += 3
    state["players"] = state["players"][: state["player_count"]]
    return state


def validate_state(state: dict[str, Any]) -> None:
    if not 2 <= int(state["player_count"]) <= MAX_PLAYERS:
        raise ValueError("Player count must be between 2 and 10.")
    if not 0 <= int(state["evaluated_index"]) < int(state["player_count"]):
        raise ValueError("Evaluated seat must be active.")
    if int(state["max_turns"]) < 1:
        raise ValueError("max_turns must be at least 1.")
    if int(state["num_cards_per_player"]) < 1:
        raise ValueError("num_cards_per_player must be at least 1.")
    if float(state.get("llm_call_delay", 0)) < 0:
        raise ValueError("LLM call delay must be zero or greater.")
    names = [player["name"] for player in state["players"]]
    if any(not name for name in names):
        raise ValueError("Every active player needs a name.")
    if len(set(names)) != len(names):
        raise ValueError("Active player names must be distinct.")
    if any(not player["model"] for player in state["players"]):
        raise ValueError("Every active player needs a model or human.")


def make_game_config(kbench, state: dict[str, Any]) -> GameConfig:
    validate_state(state)
    run_id = str(state.get("run_id") or "")
    player_configs = []
    for index, player in enumerate(state["players"]):
        model_id = player["model"]
        if model_id == HUMAN_MODEL_ID:
            agent = HumanGradioAgent(run_id)
        elif model_id == RANDOM_MODEL_ID:
            agent = RandomLegalAgent()
        else:
            if kbench is None or model_id not in kbench.llms:
                raise RuntimeError(f"Model {model_id!r} is not available in kbench.llms.")
            agent = kbench.llms[model_id]
        player_configs.append(
            {
                "name": player["name"],
                "agent": agent,
                "model_id": model_id,
                "evaluated": index == int(state["evaluated_index"]),
                "custom_prompt": player.get("custom_prompt", ""),
            }
        )
    return GameConfig(
        player_configs=player_configs,
        seed=None,
        max_turns=int(state["max_turns"]),
        num_cards_per_player=int(state["num_cards_per_player"]),
        llm_pause_seconds=float(state.get("llm_call_delay", 0) or 0),
        evaluated_player_name=state["players"][int(state["evaluated_index"])]["name"],
    )


def export_config_payload(state: dict[str, Any]) -> dict[str, Any]:
    validate_state(state)
    return {
        "settings": {
            key: state[key]
            for key in (
                "player_count",
                "evaluated_index",
                "max_turns",
                "num_cards_per_player",
                "llm_call_delay",
            )
        },
        "players": [dict(player) for player in state["players"]],
    }


def game_config_from_export(payload: dict[str, Any], kbench) -> GameConfig:
    settings = dict(payload["settings"])
    state = settings | {"players": [dict(player) for player in payload["players"]]}
    if any(player.get("model") == HUMAN_MODEL_ID for player in state["players"]):
        raise RuntimeError("Exported scripts cannot recreate interactive human seats.")
    return make_game_config(kbench, state)


def export_config_code(state: dict[str, Any]) -> str:
    payload = export_config_payload(state)
    return (
        "import kbench_uno as uno\n"
        "from kbench_uno.gradio_app import game_config_from_export, load_kbench\n\n"
        "kbench = load_kbench()\n"
        f"game_config_payload = {payload!r}\n"
        "game_config = game_config_from_export(game_config_payload, kbench)\n"
        "result = uno.run_uno_game(game_config)\n"
        "print(result['final_rankings'])\n"
    )


def empty_display(message: str = "Configure players and press Play.") -> str:
    return (
        "<section class='uno-board empty'>"
        f"<div class='uno-empty'>{html.escape(message)}</div>"
        "</section>"
    )


def short_model_name(model: str) -> str:
    value = str(model or "")
    if "/" in value:
        value = value.rsplit("/", 1)[-1]
    if "@" in value:
        value = value.split("@", 1)[0]
    return value[:28]


def randomize_names(_player_count: int):
    names = generate_player_names(MAX_PLAYERS, seed=time.time_ns() % 1_000_000)
    return [gr.update(value=name) for name in names]


def player_color(name: str) -> str:
    colors = ["#60a5fa", "#f59e0b", "#34d399", "#f472b6", "#a78bfa", "#fb7185"]
    return colors[sum(ord(char) for char in str(name)) % len(colors)]


def card_html(card: str, small: bool = False) -> str:
    if not card:
        return "<span class='uno-card back'><span>UNO</span></span>"
    color, trait = card.split("-", 1)
    labels = {
        "skip": "⊘",
        "reverse": "↺",
        "draw_2": "+2",
        "wild": "★",
        "wild_draw_4": "+4",
    }
    titles = {
        "skip": "Skip",
        "reverse": "Reverse",
        "draw_2": "Draw 2",
        "wild": "Wild",
        "wild_draw_4": "Wild Draw 4",
    }
    label = labels.get(trait, trait)
    wild_class = " wild" if trait in {"wild", "wild_draw_4"} else ""
    title = titles.get(trait, trait)
    return (
        f"<span class='uno-card {'small' if small else ''} c-{color}{wild_class}' "
        f"title='{html.escape(title)}'>"
        f"<span class='card-mark'>{html.escape(label)}</span>"
        "</span>"
    )


def hidden_hand_html(count: int) -> str:
    shown = min(max(int(count), 0), 12)
    cards = "".join("<span class='uno-card small back'><span>UNO</span></span>" for _ in range(shown))
    if count > shown:
        cards += f"<span class='more'>+{count - shown}</span>"
    return cards


def latest_event(result: dict[str, Any], event_type: str | None = None) -> dict[str, Any] | None:
    for event in reversed(result.get("public_history", [])):
        if event_type is None or event.get("type") == event_type:
            return event
    return None


def event_actor(event: dict[str, Any]) -> str:
    return str(
        event.get("player")
        or event.get("player_skipped")
        or event.get("starting_player")
        or "System"
    )


def event_message(event: dict[str, Any]) -> str:
    kind = event.get("type", "event")
    if kind == "game_start":
        return (
            f"{event.get('starting_player')} starts. Initial target is "
            f"{event.get('initial_target')}."
        )
    if kind == "turn_start":
        return f"{event.get('player')} is choosing an action."
    if kind == "play_card":
        return f"{event.get('player')} played {event.get('card')}."
    if kind == "draw":
        if event.get("drawn_card_played"):
            return f"{event.get('player')} drew and auto-played {event.get('card_played')}."
        return f"{event.get('player')} drew one card."
    if kind == "draw_penalty":
        return (
            f"{event.get('player')} drew {event.get('count')} card(s) from "
            f"{event.get('source_card')}."
        )
    if kind == "skip":
        return f"{event.get('player_skipped')} was skipped by {event.get('source_card')}."
    if kind == "reverse":
        direction = "clockwise" if int(event.get("new_direction", 1)) == 1 else "counter-clockwise"
        return f"Direction changed to {direction}."
    if kind == "deck_recycled":
        return f"Discard pile recycled: {event.get('cards_reshuffled')} cards reshuffled."
    if kind == "game_end":
        winner = event.get("winner") or "No winner"
        return f"Game ended: {winner} ({event.get('end_reason')})."
    if kind == "initial_effect":
        return str(event.get("effect_description") or event)
    return str(event)


def render_board(snapshot: GradioSnapshot | None) -> str:
    if snapshot is None or not snapshot.result:
        return empty_display()
    result = snapshot.result
    players = result.get("players", [])
    current = result.get("current_player")
    ended = bool(result.get("end_reason"))
    has_human = result_has_human(result)
    target = result.get("target") or (result.get("final_state") or {}).get("target", "")
    direction = "Clockwise" if int(result.get("direction", 1)) == 1 else "Counter-clockwise"
    winner = result.get("winner")
    latest = latest_event(result) or {}
    seats = []
    for index, player in enumerate(players):
        active = " active" if player.get("name") == current and not result.get("end_reason") else ""
        evaluated = " evaluated" if player.get("evaluated") else ""
        hand = player.get("hand") or []
        card_count = int(player.get("card_count", player.get("cards_remaining", len(hand))) or 0)
        if ended or not has_human:
            visible_hand = "<div class='uno-hand-stack face-up'>" + "".join(card_html(card, small=True) for card in hand[:12])
            if len(hand) > 12:
                visible_hand += f"<span class='more'>+{len(hand)-12}</span>"
            visible_hand += "</div>"
        else:
            visible_hand = f"<div class='uno-hand-stack'>{hidden_hand_html(card_count)}</div>"
        seat_class = f"seat-{len(players)}-{index + 1}"
        color = player_color(player.get("name", ""))
        seats.append(
            f"<article class='uno-player-seat {seat_class}{active}{evaluated}' style='--seat:{color}'>"
            f"{visible_hand}"
            f"<div class='uno-name'>{html.escape(player.get('name',''))}</div>"
            f"<div class='uno-model'>{html.escape(short_model_name(player.get('model_id','')))}</div>"
            "<div class='uno-seat-stats'>"
            f"<span title='Cards'>{card_count} cards</span>"
            f"<span title='Seat'>Seat {int(player.get('seat', index)) + 1}</span>"
            "</div>"
            "</article>"
        )
    winner_html = f"<div class='uno-winner'>{html.escape(winner)} wins</div>" if winner else ""
    draw_count = result.get("draw_pile_count", "?")
    discard_count = result.get("discard_pile_count", len((result.get("final_state") or {}).get("discard_pile", [])) or "?")
    return (
        "<section class='uno-board'>"
        "<div class='uno-table-wrap'>"
        "<div class='uno-table-felt'>"
        f"{''.join(seats)}"
        "<div class='uno-pot'>"
        f"<div class='uno-round'>Turn {html.escape(str(result.get('turn', '')))}</div>"
        f"<div class='uno-target'>{card_html(target)}<span>Discard</span></div>"
        f"<div class='uno-direction'>{html.escape(direction)}</div>"
        f"<p>{html.escape(event_message(latest))}</p>"
        f"{winner_html}"
        "</div>"
        "</div>"
        "</div>"
        "<footer class='uno-table-footer'>"
        f"<div><h2>{html.escape(getattr(snapshot, 'report_text', '') or (winner + ' wins' if winner else 'Game running'))}</h2>"
        f"<p>{html.escape(event_message(latest))}</p></div>"
        f"<div class='uno-counts'><span>T {html.escape(str(result.get('turn', '')))}</span>"
        f"<span>{html.escape(direction)}</span>"
        f"<span>Draw {html.escape(str(draw_count))}</span>"
        f"<span>Discard {html.escape(str(discard_count))}</span></div>"
        "</footer>"
        "</section>"
    )


def render_status(snapshot: GradioSnapshot | None) -> str:
    if snapshot is None:
        return "<div class='uno-side-card'><h3>Status</h3><p>No game has run yet.</p></div>"
    result = snapshot.result
    winner = result.get("winner") or "Pending"
    evaluated = next((p for p in result.get("players", []) if p.get("evaluated")), None)
    eval_status = "won" if evaluated and winner == evaluated.get("name") else "not won"
    rankings = result.get("final_rankings") or (result.get("final_state") or {}).get("rankings") or []
    ranking_rows = "".join(
        f"<li><b>#{row.get('rank')}</b> {html.escape(str(row.get('name')))} "
        f"<span>{html.escape(str(row.get('cards_remaining')))} cards</span></li>"
        for row in rankings[:6]
    )
    return (
        "<div class='uno-side-card'>"
        "<h3>Status</h3>"
        f"<p><b>Winner:</b> {html.escape(str(winner))}</p>"
        f"<p><b>Evaluated:</b> {html.escape(evaluated.get('name') if evaluated else 'None')} ({eval_status})</p>"
        f"<p><b>Report:</b> {html.escape(getattr(snapshot, 'report_text', '') or '')}</p>"
        f"<ol class='uno-rankings'>{ranking_rows}</ol>"
        "</div>"
    )


def result_has_human(result: dict[str, Any] | None) -> bool:
    if not result:
        return False
    return any(
        str(player.get("model_id", player.get("model", ""))).lower() == HUMAN_MODEL_ID
        for player in result.get("players", [])
    )


def render_conversation(snapshot: GradioSnapshot | None) -> str:
    if snapshot is None:
        return (
            "<div class='uno-conversation'>"
            "<div class='uno-conversation-title'>Game Feed</div>"
            "<div class='uno-empty-chat'>No public actions yet.</div>"
            "</div>"
        )
    bubbles = []
    for event in snapshot.result.get("public_history", [])[-80:]:
        actor = event_actor(event)
        is_system = actor == "System"
        color = "#94a3b8" if is_system else player_color(actor)
        system_class = " system" if is_system else ""
        bubbles.append(
            f"<div class='uno-chat-bubble{system_class}'>"
            f"<div class='uno-chat-dot' style='background:{html.escape(color)}'></div>"
            "<div class='uno-chat-body'>"
            "<div class='uno-chat-head'>"
            f"<span>{html.escape(actor)}</span>"
            f"<small>T{html.escape(str(event.get('turn', '')))}</small>"
            "</div>"
            f"<div class='uno-chat-message'>{html.escape(event_message(event))}</div>"
            "</div>"
            "</div>"
        )
    if not bubbles:
        bubbles.append("<div class='uno-empty-chat'>No public actions yet.</div>")
    return (
        "<div class='uno-conversation'>"
        "<div class='uno-conversation-title'>Game Feed</div>"
        + "".join(bubbles)
        + "</div>"
    )


def render_side(snapshot: GradioSnapshot | None) -> str:
    return render_conversation(snapshot) + render_status(snapshot)


def render_side_notice(snapshot: GradioSnapshot | None, title: str, message: str) -> str:
    decisions = []
    if snapshot and snapshot.result.get("end_reason"):
        for item in reversed(snapshot.result.get("decision_log", [])[-10:]):
            decisions.append(
                f"<div class='uno-decision'><b>{html.escape(item.get('player',''))}</b>"
                f"<span>{html.escape(str(item.get('decision')))}</span>"
                f"<p>{html.escape(item.get('reason',''))}</p></div>"
            )
    return (
        render_conversation(snapshot)
        + "<div class='uno-side-card'>"
        f"<h3>{html.escape(title)}</h3>"
        f"<p>{html.escape(message)}</p>"
        f"{''.join(decisions)}"
        "</div>"
    )


def public_rows(snapshot: GradioSnapshot | None):
    if snapshot is None:
        return []
    return [
        [event.get("turn"), event.get("type"), event.get("player", ""), str(event)]
        for event in snapshot.result.get("public_history", [])
    ]


def result_json_update(result: dict[str, Any] | None, has_human: bool = False):
    if not result:
        return {}
    payload = json.loads(json.dumps(result, default=str))
    live_human_game = has_human and not payload.get("end_reason")
    if live_human_game:
        for player in payload.get("players", []):
            if "hand" in player:
                player["hand"] = "<hidden until game end>"
        final_state = payload.get("final_state") or {}
        for player in final_state.get("players", []):
            if "hand" in player:
                player["hand"] = "<hidden until game end>"
    if live_human_game:
        payload.pop("agent_logs", None)
        payload.pop("decision_log", None)
    return payload


def state_has_human(state: dict[str, Any]) -> bool:
    return any(player.get("model") == HUMAN_MODEL_ID for player in state.get("players", []))


def hidden_human_controls():
    return (
        gr.update(visible=False),
        gr.update(value=""),
        gr.update(choices=[], value=None),
        gr.update(interactive=False),
        gr.update(value=""),
    )


def visible_human_controls(request: HumanRequest):
    return (
        gr.update(visible=True),
        gr.update(value=request.prompt),
        gr.update(choices=request.legal_actions, value=request.legal_actions[0] if request.legal_actions else None),
        gr.update(interactive=bool(request.legal_actions)),
        gr.update(value=""),
    )


def queue_human_submission(state_value, action):
    state_value = state_value or {}
    request = state_value.get("human_request") or {}
    run_id = str(request.get("run_id") or state_value.get("run_id") or "")
    inputs = RUN_HUMAN_INPUTS.get(run_id)
    if not request or inputs is None:
        return state_value, "No pending human decision.", gr.update(interactive=False)
    request_id = str(request.get("request_id") or "")
    if RUN_HUMAN_PENDING.get(run_id) != request_id:
        return (
            state_value,
            "This prompt is no longer active. Please use the latest human decision panel.",
            gr.update(interactive=False),
        )
    legal = set(request.get("legal_actions") or [])
    if action not in legal:
        return state_value, "Select a legal action.", gr.update(interactive=True)
    inputs.put(
        {
            "request_id": request_id,
            "player_name": request["player_name"],
            "action": action,
        }
    )
    RUN_HUMAN_PENDING.pop(run_id, None)
    state_value["human_request"] = None
    return state_value, "Submitted. Waiting for the game...", gr.update(interactive=False)


def build_app():
    try:
        kbench = load_kbench()
        choices = model_choices(kbench)
        load_status = f"Loaded {len(getattr(kbench, 'llms', {}))} benchmark models."
    except Exception as exc:
        kbench = None
        choices = model_choices(None)
        load_status = f"Models unavailable: {exc}"
    initial = default_state(choices)

    with gr.Blocks(title="Uno Kaggle Benchmark") as demo:
        state = gr.State(initial)
        latest_snapshot = gr.State(None)
        gr.HTML("<div class='title'><h1>UNO</h1><p>Kaggle Benchmark Arena</p></div>")
        with gr.Row():
            with gr.Column(scale=7):
                game_html = gr.HTML(render_board(None))
            with gr.Column(scale=3):
                with gr.Group(visible=False, elem_classes=["uno-human-panel"]) as human_panel:
                    human_prompt = gr.Textbox(label="Current request", lines=8, interactive=False)
                    human_action = gr.Dropdown(label="Legal action", choices=[])
                    human_submit = gr.Button("Submit Human Action", variant="primary", interactive=False)
                    human_error = gr.Markdown("")
                side_html = gr.HTML(render_side(None))

        with gr.Group() as config_scene:
            gr.Markdown(load_status)
            with gr.Row():
                player_count = gr.Slider(2, MAX_PLAYERS, value=2, step=1, label="Players")
                evaluated_index = gr.Number(value=0, precision=0, label="Evaluated seat")
                max_turns = gr.Number(value=100, precision=0, label="Max turns")
                num_cards = gr.Number(value=7, precision=0, label="Cards per player")
                llm_call_delay = gr.Number(
                    value=initial["llm_call_delay"],
                    precision=1,
                    label="LLM call delay (seconds)",
                )
                randomize_btn = gr.Button("Randomize Names")
            player_rows = []
            name_inputs = []
            model_inputs = []
            prompt_inputs = []
            for index in range(MAX_PLAYERS):
                with gr.Group(visible=index < 2) as row:
                    with gr.Row():
                        name = gr.Textbox(initial["players"][index]["name"], label=f"Seat {index + 1} name")
                        model = gr.Dropdown(choices, value=initial["players"][index]["model"], label=f"Seat {index + 1} model", allow_custom_value=True)
                    prompt = gr.Textbox(label=f"Seat {index + 1} custom prompt", lines=2)
                player_rows.append(row)
                name_inputs.append(name)
                model_inputs.append(model)
                prompt_inputs.append(prompt)
            validation = gr.Markdown("")
            with gr.Row():
                validate_btn = gr.Button("Validate Config")
                export_btn = gr.Button("Export Config")
                play_btn = gr.Button("Play", variant="primary")
            export_box = gr.Code(label="Copyable Python config", language="python", lines=14)

        with gr.Group(visible=False) as gameplay_scene:
            with gr.Row():
                stop_btn = gr.Button("Stop", variant="stop", interactive=False)
                restart_btn = gr.Button("Back to Config", interactive=False)
            public_log = gr.Dataframe(headers=["Turn", "Type", "Actor", "Summary"], label="Public Log")
            result_json = gr.JSON(label="Result JSON")

        collect_inputs = [player_count, evaluated_index, max_turns, num_cards, llm_call_delay]
        for index in range(MAX_PLAYERS):
            collect_inputs.extend([name_inputs[index], model_inputs[index], prompt_inputs[index]])

        def update_player_visibility(count):
            return [gr.update(visible=index < int(count)) for index in range(MAX_PLAYERS)]

        player_count.change(update_player_visibility, player_count, player_rows)
        randomize_btn.click(randomize_names, player_count, name_inputs)

        def validate_only(*values):
            new_state = collect_state(*values)
            try:
                validate_state(new_state)
                return new_state, "### Config valid"
            except Exception as exc:
                return new_state, f"### Validation failed\n```text\n{exc}\n```"

        validate_btn.click(validate_only, collect_inputs, [state, validation])

        def export_only(*values):
            new_state = collect_state(*values)
            try:
                return new_state, "### Export ready", export_config_code(new_state)
            except Exception as exc:
                return new_state, f"### Export failed\n```text\n{exc}\n```", ""

        export_btn.click(export_only, collect_inputs, [state, validation, export_box])

        def run_game_stream(*values):
            new_state = collect_state(*values)
            has_human = state_has_human(new_state)
            run_id = str(time.time_ns())
            new_state["run_id"] = run_id
            new_state["human_request"] = None
            stop_event = threading.Event()
            RUN_STOP_EVENTS[run_id] = stop_event
            if has_human:
                RUN_HUMAN_INPUTS[run_id] = queue.Queue()
            try:
                config = make_game_config(kbench, new_state)
            except Exception as exc:
                yield (new_state, None, gr.update(visible=True), gr.update(visible=False), empty_display("Validation failed."), render_side_notice(None, "Validation failed", str(exc)), [], {}, gr.update(interactive=False), gr.update(interactive=True), *hidden_human_controls())
                return

            updates: queue.Queue[Any] = queue.Queue()
            ui = GradioGameUI(updates, stop_event)
            result_box: dict[str, Any] = {}

            def target():
                try:
                    result_box["result"] = run_uno_game(config, ui=ui)
                except GameStopped:
                    result_box["stopped"] = True
                except Exception as exc:
                    result_box["error"] = exc
                finally:
                    updates.put(None)

            threading.Thread(target=target, daemon=True).start()
            last_snapshot = None
            yield (new_state, None, gr.update(visible=False), gr.update(visible=True), render_board(None), render_side(None), [], {}, gr.update(interactive=True), gr.update(interactive=False), *hidden_human_controls())
            while True:
                item = updates.get()
                if item is None:
                    break
                if isinstance(item, HumanRequest):
                    new_state["human_request"] = item.to_payload()
                    yield (new_state, last_snapshot, gr.update(visible=False), gr.update(visible=True), render_board(last_snapshot), render_side(last_snapshot), public_rows(last_snapshot), result_json_update(last_snapshot.result if last_snapshot else {}, has_human), gr.update(interactive=True), gr.update(interactive=False), *visible_human_controls(item))
                    continue
                last_snapshot = item
                yield (new_state, last_snapshot, gr.update(visible=False), gr.update(visible=True), render_board(last_snapshot), render_side(last_snapshot), public_rows(last_snapshot), result_json_update(last_snapshot.result, has_human), gr.update(interactive=not stop_event.is_set()), gr.update(interactive=False), *hidden_human_controls())

            RUN_STOP_EVENTS.pop(run_id, None)
            RUN_HUMAN_INPUTS.pop(run_id, None)
            RUN_HUMAN_PENDING.pop(run_id, None)
            if result_box.get("stopped"):
                text = "Game stopped at the latest safe boundary."
                yield (new_state, last_snapshot, gr.update(visible=False), gr.update(visible=True), render_board(last_snapshot), render_side_notice(last_snapshot, "Stopped", text), public_rows(last_snapshot), result_json_update(last_snapshot.result if last_snapshot else {}, has_human), gr.update(interactive=False), gr.update(interactive=True), *hidden_human_controls())
                return
            if "error" in result_box:
                text = f"Game failed: {result_box['error']}"
                yield (new_state, last_snapshot, gr.update(visible=False), gr.update(visible=True), render_board(last_snapshot), render_side_notice(last_snapshot, "Game failed", text), public_rows(last_snapshot), result_json_update(last_snapshot.result if last_snapshot else {}, has_human), gr.update(interactive=False), gr.update(interactive=True), *hidden_human_controls())
                return
            final_result = result_box.get("result", {})
            final_snapshot = GradioSnapshot(final_result.get("end_reason") or "Game ended", final_result)
            yield (new_state, final_snapshot, gr.update(visible=False), gr.update(visible=True), render_board(final_snapshot), render_side(final_snapshot), public_rows(final_snapshot), result_json_update(final_result, has_human), gr.update(interactive=False), gr.update(interactive=True), *hidden_human_controls())

        stream_outputs = [state, latest_snapshot, config_scene, gameplay_scene, game_html, side_html, public_log, result_json, stop_btn, restart_btn, human_panel, human_prompt, human_action, human_submit, human_error]
        play_btn.click(run_game_stream, collect_inputs, stream_outputs)

        def stop_game(state_value, snapshot_value):
            run_id = str((state_value or {}).get("run_id") or "")
            if run_id in RUN_STOP_EVENTS:
                RUN_STOP_EVENTS[run_id].set()
            RUN_HUMAN_PENDING.pop(run_id, None)
            return (state_value, snapshot_value, render_board(snapshot_value), render_side(snapshot_value), public_rows(snapshot_value), gr.update(interactive=False), gr.update(interactive=True), *hidden_human_controls())

        stop_btn.click(stop_game, [state, latest_snapshot], [state, latest_snapshot, game_html, side_html, public_log, stop_btn, restart_btn, human_panel, human_prompt, human_action, human_submit, human_error])

        def submit_human_action(state_value, action):
            return queue_human_submission(state_value, action)

        human_submit.click(submit_human_action, [state, human_action], [state, human_error, human_submit])

        def restart(state_value):
            run_id = str((state_value or {}).get("run_id") or "")
            if run_id in RUN_STOP_EVENTS:
                RUN_STOP_EVENTS[run_id].set()
            RUN_HUMAN_PENDING.pop(run_id, None)
            return (state_value or initial, None, gr.update(visible=True), gr.update(visible=False), render_board(None), render_side(None), [], {}, gr.update(interactive=False), gr.update(interactive=False), *hidden_human_controls())

        restart_btn.click(restart, state, stream_outputs)

    return demo


CSS = """
.title h1 {
  margin:0;
  font-size:48px;
  letter-spacing:0;
  color:#f8fafc;
}
.title p { margin:0 0 12px; color:#94a3b8; }
.uno-board {
  min-height:650px;
  background:#080706;
  border:1px solid #2f261f;
  border-radius:8px;
  padding:18px;
  color:#e5e7eb;
  overflow:hidden;
}
.uno-board.empty {
  display:flex;
  align-items:center;
  justify-content:center;
}
.uno-empty {
  color:#cbd5e1;
  font-size:18px;
  font-weight:800;
}
.uno-table-wrap {
  min-height:620px;
  position:relative;
  display:flex;
  align-items:center;
  justify-content:center;
  padding:160px 32px 150px;
  box-sizing:border-box;
  background:
    radial-gradient(circle at 16% 18%, rgba(239,68,68,.13), transparent 16%),
    radial-gradient(circle at 84% 72%, rgba(37,99,235,.16), transparent 18%),
    linear-gradient(120deg, rgba(255,255,255,.04), transparent 22% 76%, rgba(255,255,255,.03)),
    #0d0906;
  border-radius:8px;
}
.uno-table-felt {
  position:relative;
  width:min(91%, 980px);
  aspect-ratio:2.12 / 1;
  min-height:360px;
  border-radius:26px;
  background:
    linear-gradient(90deg, rgba(255,255,255,.035), transparent 16% 22%, rgba(255,255,255,.028) 28% 31%, transparent 38% 42%, rgba(255,255,255,.03) 54% 58%, transparent 70%),
    radial-gradient(circle at center, rgba(34,197,94,.16), transparent 54%),
    linear-gradient(135deg, #143421, #0d2218 46%, #08130f);
  border:12px solid #5a3925;
  box-shadow:
    0 0 0 5px #16100c,
    0 30px 52px rgba(0,0,0,.62),
    inset 0 0 0 1px rgba(250,204,21,.22),
    inset 0 0 68px rgba(0,0,0,.48);
  animation:uno-table-breathe 7s ease-in-out infinite;
}
.uno-table-felt::before {
  content:"";
  position:absolute;
  inset:24px;
  border:1px solid rgba(250,204,21,.23);
  border-radius:18px;
  pointer-events:none;
}
.uno-player-seat {
  position:absolute;
  width:178px;
  min-height:100px;
  transform:translate(-50%, -50%);
  background:#15110d;
  border:1px solid #493326;
  border-radius:8px;
  padding:34px 10px 10px;
  text-align:center;
  color:#e5e7eb;
  box-shadow:0 16px 28px rgba(0,0,0,.35);
  z-index:3;
}
.uno-player-seat::before {
  content:"";
  position:absolute;
  inset:0;
  border-radius:8px;
  border-top:4px solid var(--seat);
  pointer-events:none;
}
.uno-player-seat.evaluated {
  border-color:#d97706;
  box-shadow:0 0 0 2px rgba(217,119,6,.4) inset, 0 16px 28px rgba(0,0,0,.35);
}
.uno-player-seat.active {
  border-color:#facc15;
  box-shadow:0 0 0 2px rgba(250,204,21,.45) inset, 0 16px 28px rgba(0,0,0,.35);
  animation:uno-seat-pulse 1.6s ease-in-out infinite;
}
.seat-2-1 { left:50%; top:-10%; }
.seat-2-2 { left:50%; top:110%; }
.seat-3-1 { left:50%; top:0%; }
.seat-3-2 { left:7%; top:73%; }
.seat-3-3 { left:93%; top:73%; }
.seat-4-1 { left:50%; top:0%; }
.seat-4-2 { left:93%; top:50%; }
.seat-4-3 { left:50%; top:100%; }
.seat-4-4 { left:7%; top:50%; }
.seat-5-1 { left:50%; top:0%; }
.seat-5-2 { left:95%; top:34%; }
.seat-5-3 { left:78%; top:100%; }
.seat-5-4 { left:22%; top:100%; }
.seat-5-5 { left:5%; top:34%; }
.seat-6-1 { left:30%; top:0%; }
.seat-6-2 { left:70%; top:0%; }
.seat-6-3 { left:96%; top:50%; }
.seat-6-4 { left:70%; top:100%; }
.seat-6-5 { left:30%; top:100%; }
.seat-6-6 { left:4%; top:50%; }
.seat-7-1 { left:22%; top:0%; }
.seat-7-2 { left:50%; top:0%; }
.seat-7-3 { left:78%; top:0%; }
.seat-7-4 { left:96%; top:58%; }
.seat-7-5 { left:68%; top:100%; }
.seat-7-6 { left:32%; top:100%; }
.seat-7-7 { left:4%; top:58%; }
.seat-8-1 { left:18%; top:0%; }
.seat-8-2 { left:50%; top:0%; }
.seat-8-3 { left:82%; top:0%; }
.seat-8-4 { left:96%; top:40%; }
.seat-8-5 { left:82%; top:100%; }
.seat-8-6 { left:50%; top:100%; }
.seat-8-7 { left:18%; top:100%; }
.seat-8-8 { left:4%; top:40%; }
.seat-9-1 { left:14%; top:0%; }
.seat-9-2 { left:38%; top:0%; }
.seat-9-3 { left:62%; top:0%; }
.seat-9-4 { left:86%; top:0%; }
.seat-9-5 { left:96%; top:58%; }
.seat-9-6 { left:74%; top:100%; }
.seat-9-7 { left:50%; top:100%; }
.seat-9-8 { left:26%; top:100%; }
.seat-9-9 { left:4%; top:58%; }
.seat-10-1 { left:10%; top:0%; }
.seat-10-2 { left:30%; top:0%; }
.seat-10-3 { left:50%; top:0%; }
.seat-10-4 { left:70%; top:0%; }
.seat-10-5 { left:90%; top:0%; }
.seat-10-6 { left:96%; top:66%; }
.seat-10-7 { left:74%; top:100%; }
.seat-10-8 { left:50%; top:100%; }
.seat-10-9 { left:26%; top:100%; }
.seat-10-10 { left:4%; top:66%; }
.uno-name {
  font-size:18px;
  font-weight:850;
  color:#f8fafc;
  line-height:1.15;
  overflow-wrap:anywhere;
}
.uno-model {
  margin-top:3px;
  color:#c8a879;
  font-size:11px;
  line-height:1.2;
  overflow-wrap:anywhere;
}
.uno-seat-stats,
.uno-pile-stats,
.uno-counts {
  display:flex;
  justify-content:center;
  gap:6px;
  margin-top:8px;
  flex-wrap:wrap;
}
.uno-seat-stats span,
.uno-pile-stats span,
.uno-counts span {
  background:#241a13;
  border:1px solid #5a3925;
  border-radius:6px;
  padding:4px 7px;
  color:#f8fafc;
  font-size:12px;
  font-weight:800;
}
.uno-hand-stack {
  position:absolute;
  top:-44px;
  left:50%;
  transform:translateX(-50%);
  height:58px;
  display:flex;
  justify-content:center;
  min-width:92px;
}
.uno-hand-stack .uno-card { margin-left:-18px; }
.uno-hand-stack .uno-card:first-child { margin-left:0; }
.uno-hand-stack.face-up {
  top:-46px;
  gap:3px;
  min-width:150px;
}
.uno-hand-stack.face-up .uno-card { margin-left:0; }
.uno-card {
  display:inline-flex;
  align-items:center;
  justify-content:center;
  position:relative;
  overflow:hidden;
  width:98px;
  height:138px;
  border-radius:8px;
  border:4px solid #f8fafc;
  color:white;
  font-weight:950;
  box-shadow:0 14px 30px rgba(0,0,0,.36);
  line-height:1;
  text-align:center;
  animation:uno-card-pop .24s ease-out both;
}
.uno-card::after {
  content:"";
  position:absolute;
  inset:18px 14px;
  border-radius:50%;
  background:rgba(255,255,255,.9);
  transform:rotate(-18deg);
  opacity:.88;
}
.uno-card .card-mark {
  position:relative;
  z-index:1;
}
.uno-card .card-mark {
  font-size:38px;
  font-weight:950;
  color:#111827;
  text-shadow:none;
}
.uno-card.small {
  width:30px;
  height:44px;
  border-width:2px;
  border-radius:6px;
}
.uno-card.small::after { inset:7px 5px; }
.uno-card.small .card-mark { font-size:13px; }
.uno-card.c-r { background:#dc2626; }
.uno-card.c-g { background:#16a34a; }
.uno-card.c-b { background:#2563eb; }
.uno-card.c-y { background:#eab308; }
.uno-card.wild {
  background:
    conic-gradient(from 45deg, #dc2626 0 25%, #2563eb 0 50%, #eab308 0 75%, #16a34a 0 100%);
}
.uno-card.wild::after {
  background:rgba(255,255,255,.92);
}
.uno-card.back {
  background:
    linear-gradient(45deg, transparent 0 18%, rgba(255,255,255,.22) 18% 25%, transparent 25% 45%, rgba(0,0,0,.24) 45% 51%, transparent 51% 72%, rgba(255,255,255,.16) 72% 78%, transparent 78%),
    linear-gradient(-45deg, transparent 0 14%, rgba(0,0,0,.18) 14% 20%, transparent 20% 39%, rgba(255,255,255,.14) 39% 45%, transparent 45% 66%, rgba(0,0,0,.2) 66% 72%, transparent 72%),
    radial-gradient(circle at 38% 28%, rgba(255,255,255,.12), transparent 24%),
    #7f1d1d;
  background-size:17px 17px, 23px 23px, 100% 100%, 100% 100%;
  border-color:#f59e0b;
}
.uno-card.back::after {
  inset:10px 7px;
  background:#111827;
  border:2px solid #f59e0b;
  border-radius:50%;
  opacity:.95;
}
.uno-card.back span {
  position:relative;
  z-index:1;
  color:#f8fafc;
  font-size:10px;
  font-weight:950;
}
.uno-pot {
  position:absolute;
  left:50%;
  top:50%;
  transform:translate(-50%, -50%);
  width:min(58%, 410px);
  min-height:190px;
  display:flex;
  flex-direction:column;
  align-items:center;
  justify-content:center;
  gap:9px;
  text-align:center;
  color:#f8fafc;
  z-index:2;
}
.uno-round {
  color:#fef3c7;
  font-size:16px;
  font-weight:850;
  text-transform:uppercase;
}
.uno-target {
  display:flex;
  align-items:center;
  gap:10px;
}
.uno-target > span {
  color:#e5e7eb;
  font-size:13px;
  font-weight:850;
  text-transform:uppercase;
}
.uno-direction {
  color:#fbbf24;
  font-weight:900;
}
.uno-pot p {
  margin:0;
  color:#f8fafc;
  font-weight:750;
  line-height:1.22;
  font-size:13px;
  max-width:330px;
  overflow-wrap:anywhere;
}
.uno-winner {
  margin-top:4px;
  padding:10px 18px;
  border-radius:8px;
  background:#fbbf24;
  color:#111827;
  font-size:26px;
  font-weight:950;
  animation:uno-winner-in .34s ease-out both, uno-winner-glow 1.2s ease-in-out infinite alternate;
}
.uno-table-footer {
  display:flex;
  justify-content:space-between;
  gap:16px;
  align-items:flex-start;
  margin-top:14px;
  padding:14px 16px;
  border:1px solid #2f261f;
  border-radius:8px;
  background:#100d0a;
}
.uno-table-footer h2 {
  margin:0;
  color:#f8fafc;
  font-size:20px;
}
.uno-table-footer p {
  margin:3px 0 0;
  color:#cbd5e1;
  font-size:13px;
}
.uno-conversation,
.uno-side-card {
  background:#100d0a;
  border:1px solid #2f261f;
  border-radius:8px;
  color:#e5e7eb;
  padding:14px;
  margin-bottom:12px;
}
.uno-conversation {
  height:420px;
  overflow:auto;
}
.uno-conversation-title,
.uno-side-card h3 {
  color:#fef3c7;
  text-transform:uppercase;
  font-size:12px;
  font-weight:900;
  margin:0 0 10px;
  letter-spacing:0;
}
.uno-chat-bubble {
  display:grid;
  grid-template-columns:14px 1fr;
  gap:9px;
  padding:9px 0;
  border-bottom:1px solid #241a13;
}
.uno-chat-bubble.system .uno-chat-message { color:#d1d5db; }
.uno-chat-dot {
  width:10px;
  height:10px;
  border-radius:50%;
  margin-top:5px;
  box-shadow:0 0 0 3px rgba(255,255,255,.06);
}
.uno-chat-head {
  display:flex;
  justify-content:space-between;
  gap:8px;
}
.uno-chat-head span {
  color:#f8fafc;
  font-size:12px;
  font-weight:900;
  overflow-wrap:anywhere;
}
.uno-chat-head small {
  color:#c8a879;
  font-size:10px;
  white-space:nowrap;
}
.uno-chat-message {
  margin-top:2px;
  color:#cbd5e1;
  font-size:12px;
  line-height:1.38;
}
.uno-empty-chat {
  color:#94a3b8;
  font-size:13px;
  padding:10px 0;
}
.uno-side-card p {
  color:#cbd5e1;
  margin:6px 0;
  font-size:13px;
  line-height:1.35;
}
.uno-rankings {
  margin:10px 0 0;
  padding:0;
  list-style:none;
}
.uno-rankings li {
  display:flex;
  justify-content:space-between;
  gap:8px;
  padding:7px 0;
  border-bottom:1px solid #241a13;
  color:#f8fafc;
  font-size:12px;
}
.uno-rankings span { color:#c8a879; }
.uno-decision {
  padding:8px 0;
  border-top:1px solid #241a13;
}
.uno-decision b {
  color:#f8fafc;
  display:block;
}
.uno-decision span,
.uno-decision p {
  color:#cbd5e1;
  font-size:12px;
  margin:3px 0;
}
.more {
  align-self:center;
  color:#cbd5e1;
  font-weight:900;
  margin-left:4px;
}
.uno-human-panel,
.gradio-container .uno-human-panel {
  border:1px solid #5a3925;
  border-radius:8px;
  background:#100d0a;
  padding:12px;
}
@keyframes uno-table-breathe {
  0%, 100% { filter:brightness(1); }
  50% { filter:brightness(1.08); }
}
@keyframes uno-seat-pulse {
  0%, 100% { transform:translate(-50%, -50%) scale(1); }
  50% { transform:translate(-50%, -50%) scale(1.025); }
}
@keyframes uno-card-pop {
  from { opacity:0; transform:translateY(7px) rotate(-2deg); }
  to { opacity:1; transform:none; }
}
@keyframes uno-winner-in {
  from { opacity:0; transform:scale(.82); }
  to { opacity:1; transform:scale(1); }
}
@keyframes uno-winner-glow {
  to { box-shadow:0 0 28px rgba(251,191,36,.45); }
}
@media(max-width:1100px) {
  .uno-board { padding:10px; min-height:720px; }
  .uno-table-wrap { min-height:680px; padding:170px 16px 160px; }
  .uno-table-felt { width:100%; min-height:360px; }
  .uno-player-seat { width:150px; min-height:92px; }
  .uno-name { font-size:15px; }
  .uno-model { font-size:10px; }
  .uno-pot { width:62%; }
  .uno-card { width:80px; height:114px; }
  .uno-card .card-mark { font-size:27px; }
}
@media(max-width:720px) {
  .uno-board { overflow:auto; }
  .uno-table-wrap { min-width:720px; }
  .uno-table-footer { min-width:720px; }
}
"""


def main(argv: list[str] | None = None):
    warnings.filterwarnings(
        "ignore",
        message=".*HTTP_422_UNPROCESSABLE_ENTITY.*",
        module=r"gradio\\.routes",
    )
    parser = argparse.ArgumentParser(description="Launch the kbench_uno Gradio app.")
    parser.add_argument("--share", default=False)
    parser.add_argument("--server-name", default=None)
    parser.add_argument("--server-port", type=int, default=None)
    args = parser.parse_args(argv)
    share = str(args.share).lower() in {"1", "true", "yes", "y"}
    app = build_app()
    try:
        app.launch(
            share=share,
            server_name=args.server_name,
            server_port=args.server_port,
            css=CSS,
        )
    finally:
        for event in list(RUN_STOP_EVENTS.values()):
            event.set()


if __name__ == "__main__":
    main()
