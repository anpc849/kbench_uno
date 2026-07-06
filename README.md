# kbench_uno

Configurable **Uno** environment for Kaggle Benchmarks LLM agents.

The environment owns the game rules: deck construction, turn order, playable-card validation, draw actions, skip, reverse, draw-two, wild cards, wild draw-four, reshuffling, replay logs, and scoring. Agents only provide decisions.

## Installation

```bash
git clone https://github.com/anpc849/kbench_uno
cd kbench_uno
pip install -e .
```

## Gradio App

Launch the interactive Gradio app:

```bash
kbench_uno_gradio --share True
```

The Gradio app expects `kaggle_benchmarks` to be importable. In Kaggle notebooks, models are usually loaded automatically by the benchmark environment. For local desktop testing, the app falls back to a local `kaggle-benchmarks/.env` file and `kaggle-benchmarks/src` checkout when needed.

The UI supports:

- 2 to 10 players
- LLM players and optional local demo agents
- custom or randomized player names
- custom extra prompt per player
- configurable maximum turns and starting hand size
- configurable delay between LLM calls for quota management
- live Uno table visualization with hands, target card, draw pile, direction, and turn state
- public action feed, private decision audit, final result inspection, and exportable config code

## Basic Usage

```python
from kbench_uno import GameConfig, run_uno_game

config = GameConfig(
    player_configs=[
        {"name": "Mira", "agent": agent_1, "model_id": "model-a", "evaluated": True},
        {"name": "Theo", "agent": agent_2, "model_id": "model-b"},
    ],
    seed=None,
)

result = run_uno_game(game_config=config)
evaluated_won = result["winner"] == "Mira"
score = 1 if evaluated_won else 0
```

If the maximum-turn safety limit is reached before a player empties their hand, `score_evaluated_player()` scores the evaluated player by final rank. The evaluated player receives a winning score when they are ranked first by fewest cards remaining.

```python
from kbench_uno import score_evaluated_player

score = 1 if score_evaluated_player(result, config.evaluated_player_name) else 0
```

## Configuration

`GameConfig` controls one full game.

```python
GameConfig(
    player_configs=[...],
    seed=None,
    num_players=None,
    num_cards_per_player=7,
    max_turns=200,
    llm_max_attempts=5,
    llm_pause_seconds=1.0,
    context_public_history_limit=100,
    context_private_history_limit=50,
    record_llm_prompts=True,
    evaluated_player_name="Evaluated",
    opponent_model_ids=[],
)
```

### `player_configs`

Required. A list of 2 to 10 player specs.

Each player spec supports:

- `name`: public player name. Names must be distinct.
- `agent`: object that implements the Uno agent methods, or a Kaggle Benchmarks LLM that can be wrapped by the default agent.
- `model_id`: optional public model label for UI and logs.
- `evaluated`: optional boolean. Mark the benchmarked player with `True`.
- `custom_prompt`: optional extra instruction appended to the default LLM prompt. It does not replace the rules prompt.

Example:

```python
player_configs = [
    {
        "name": "Mira",
        "agent": evaluated_llm,
        "model_id": "openai/gpt-5-mini",
        "evaluated": True,
        "custom_prompt": "Keep your thoughts short.",
    },
    {
        "name": "Theo",
        "agent": opponent_llm,
        "model_id": "google/gemini-3.1-flash-lite-preview",
    },
]
```

### `seed`

Optional. Use an integer for deterministic games, or `None` for fresh randomization.

- `seed=123`: the same seed gives the same player names, deck order, initial hands, and draw sequence across runs when the same agents make the same decisions.
- `seed=None`: each run uses fresh randomness.

### `num_cards_per_player`

Starting hand size for each player. The default is the standard Uno hand size of 7 cards.

### `max_turns`

Safety limit. The game stops if this many turns are completed before a player empties their hand. When this happens, final card-count rank is used for benchmark scoring.

### `llm_max_attempts` and `llm_pause_seconds`

Controls retry behavior for malformed or invalid LLM decisions and the pause between LLM calls. The pause is useful for local Gradio runs against rate-limited providers.

### `context_public_history_limit` and `context_private_history_limit`

Limits how much public and private history is sent back to agents in each decision context. The stable rules remain in the prompt; only the rolling history window is truncated.

### `record_llm_prompts`

When `True`, raw LLM prompts and responses are recorded in `result["agent_logs"]` for inspection.

### `evaluated_player_name`

Name of the evaluated player. This is mainly used in result summaries and benchmark scoring.

### `opponent_model_ids`

Metadata used by `build_benchmark_config()` to record which configured Kaggle Benchmarks models were selected as opponents.

## Result Logs

Detailed end-of-game inspection is available through:

- `result["players"]`: final player state, hand, card count, model id, and evaluated flag
- `result["final_rankings"]`: stable final rank ordered by fewest cards remaining
- `result["final_state"]`: turns played, end reason, target card, direction, piles, players, and rankings
- `result["public_history"]`: public gameplay events
- `result["decision_log"]`: private validated agent decisions and visibility metadata
- `result["agent_logs"]`: raw LLM attempts, prompts, responses, retries, and errors
- `result["game_log"]`: versioned replay events plus the complete final state

## Kaggle Benchmark Usage

`build_benchmark_config()` creates a 2 to 10 player game where the evaluated LLM is the first player and the task author chooses 1 to 9 opponent models.

```python
import kaggle_benchmarks as kbench
import kbench_uno as uno

OPPONENT_MODEL_IDS = [
    "google/gemini-3.1-flash-lite-preview",
    "qwen/qwen3-235b-a22b-instruct-2507",
    "xai/grok-4.20-0309-non-reasoning",
]


@kbench.task(name="kbench-uno")
def kbench_uno(llm) -> bool:
    config = uno.build_benchmark_config(
        kbench,
        llm,
        opponent_model_ids=OPPONENT_MODEL_IDS,
        player_names=["Mira", "Theo", "Nora", "Caleb"],
        seed=2026,
        max_turns=100,
        llm_pause_seconds=1.25,
    )
    result = uno.run_uno_game(game_config=config)
    evaluated_rank = next(
        row["rank"]
        for row in result["final_rankings"]
        if row["name"] == config.evaluated_player_name
    )
    kbench.assertions.assert_equal(
        1,
        evaluated_rank,
        expectation=(
            "The evaluated player should finish the Uno game at rank 1; "
            f"actual rank was {evaluated_rank}."
        ),
    )
    return uno.score_evaluated_player(result, config.evaluated_player_name)
```

`opponent_model_ids` must contain 1 to 9 model entries. The game supports 2 to 10 total players, so an empty opponent list or more than 9 opponents raises a setup error.

## Custom Agents

Custom agents can subclass `BaseAgent` or implement the same methods. They must return `PlayDecision` and choose only actions from the provided context.

```python
from kbench_uno import BaseAgent, PlayDecision


class MyAgent(BaseAgent):
    def choose_action(self, context):
        return PlayDecision(
            action=context.legal_actions[0],
            reason="Use the first legal action.",
        )
```

Invalid custom-agent or LLM output raises an error after the configured retry attempts instead of falling back to a default action. This keeps behavior analysis faithful to the actual player.

## Local Development

```bash
python -m compileall -q src
python -m pytest
```

## Acknowledgements

This project reimplements Uno game mechanics for Kaggle Benchmarks.

This project is intended for research and benchmarking purposes only.
