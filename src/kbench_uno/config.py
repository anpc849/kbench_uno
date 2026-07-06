from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

try:
    from faker import Faker
except Exception:  # pragma: no cover - dependency is declared, fallback is defensive.
    Faker = None


@dataclass
class GameConfig:
    """Configuration for a complete Uno game."""

    player_configs: list[dict[str, Any]] = field(default_factory=list)
    seed: int | None = None
    num_players: int | None = None
    num_cards_per_player: int = 7
    max_turns: int = 200
    llm_max_attempts: int = 5
    llm_pause_seconds: float = 1.0
    context_public_history_limit: int = 100
    context_private_history_limit: int = 50
    record_llm_prompts: bool = True
    evaluated_player_name: str = "Evaluated"
    opponent_model_ids: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.num_players is None:
            self.num_players = len(self.player_configs)
        if self.num_players != len(self.player_configs):
            raise ValueError(
                "num_players must match the number of player configurations."
            )
        if not 2 <= len(self.player_configs) <= 10:
            raise ValueError("Uno requires 2 to 10 player configurations.")

        names: list[str] = []
        evaluated_names: list[str] = []
        for index, spec in enumerate(self.player_configs):
            if not isinstance(spec, dict):
                raise TypeError(f"player_configs[{index}] must be a dictionary.")
            name = str(spec.get("name", "")).strip()
            if not name:
                raise ValueError(
                    f"player_configs[{index}] must define a non-empty name."
                )
            if spec.get("agent") is None:
                raise ValueError(f"player_configs[{index}] must define an agent.")
            names.append(name)
            if spec.get("evaluated", False):
                evaluated_names.append(name)

        if len(set(names)) != len(names):
            raise ValueError("Player names must be distinct.")
        if len(evaluated_names) > 1:
            raise ValueError("At most one player may be marked as evaluated.")
        if evaluated_names and self.evaluated_player_name == "Evaluated":
            self.evaluated_player_name = evaluated_names[0]

        for field_name in (
            "num_cards_per_player",
            "max_turns",
            "llm_max_attempts",
            "context_public_history_limit",
            "context_private_history_limit",
        ):
            if int(getattr(self, field_name)) < 1:
                raise ValueError(f"{field_name} must be at least 1.")
        if self.llm_pause_seconds < 0:
            raise ValueError("llm_pause_seconds cannot be negative.")

    def with_updates(self, **updates) -> "GameConfig":
        data = {
            "player_configs": [dict(spec) for spec in self.player_configs],
            "seed": self.seed,
            "num_players": self.num_players,
            "num_cards_per_player": self.num_cards_per_player,
            "max_turns": self.max_turns,
            "llm_max_attempts": self.llm_max_attempts,
            "llm_pause_seconds": self.llm_pause_seconds,
            "context_public_history_limit": self.context_public_history_limit,
            "context_private_history_limit": self.context_private_history_limit,
            "record_llm_prompts": self.record_llm_prompts,
            "evaluated_player_name": self.evaluated_player_name,
            "opponent_model_ids": list(self.opponent_model_ids),
        }
        data.update(updates)
        return GameConfig(**data)


def build_benchmark_config(
    kbench,
    evaluated_llm,
    *,
    opponent_model_ids: list[str],
    seed: int | None = None,
    player_names: list[str] | None = None,
    **config_overrides: Any,
) -> GameConfig:
    allowed_overrides = {
        item.name
        for item in fields(GameConfig)
        if item.name
        not in {"player_configs", "seed", "num_players", "evaluated_player_name", "opponent_model_ids"}
    }
    unknown_overrides = sorted(set(config_overrides) - allowed_overrides)
    if unknown_overrides:
        raise TypeError(
            f"Unknown GameConfig override(s): {', '.join(unknown_overrides)}."
        )
    if not 1 <= len(opponent_model_ids) <= 9:
        raise ValueError(
            "Uno benchmark tasks must define 1 to 9 opponent models "
            f"for a 2- to 10-player game; got {len(opponent_model_ids)}."
        )

    available = dict(getattr(kbench, "llms", {}) or {})
    selected = []
    for model_id in opponent_model_ids:
        llm = available.get(model_id)
        if llm is None:
            raise RuntimeError(
                f"Opponent model {model_id!r} is not available in kbench.llms."
            )
        selected.append((model_id, llm))

    resolved_names = player_names or generate_player_names(len(selected) + 1, seed=seed)
    if len(resolved_names) != len(selected) + 1:
        raise ValueError(
            "player_names must contain exactly one name for the evaluated LLM "
            f"plus each opponent; expected {len(selected) + 1}, got "
            f"{len(resolved_names)}."
        )
    if len(set(resolved_names)) != len(resolved_names):
        raise ValueError("player_names must be distinct.")

    player_configs = [
        {
            "name": resolved_names[0],
            "agent": evaluated_llm,
            "model_id": _model_name(evaluated_llm),
            "evaluated": True,
        }
    ]
    for index, (model_id, llm) in enumerate(selected, start=1):
        player_configs.append(
            {
                "name": resolved_names[index],
                "agent": llm,
                "model_id": model_id,
                "evaluated": False,
            }
        )

    return GameConfig(
        player_configs=player_configs,
        seed=seed,
        num_players=len(player_configs),
        evaluated_player_name=resolved_names[0],
        opponent_model_ids=list(opponent_model_ids),
        **config_overrides,
    )


def _model_name(llm) -> str:
    for attr in ("model", "name", "id"):
        value = getattr(llm, attr, None)
        if value:
            return str(value)
    return type(llm).__name__


def generate_player_names(count: int, *, seed: int | None = None) -> list[str]:
    if not 2 <= count <= 10:
        raise ValueError("Uno player name generation expects 2 to 10 players.")
    fallback = [
        "Mira",
        "Theo",
        "Nora",
        "Iris",
        "Kai",
        "Lena",
        "Owen",
        "Rin",
        "Sage",
        "Uma",
    ]
    if Faker is None:
        return fallback[:count]
    faker = Faker()
    if seed is not None:
        faker.seed_instance(seed)
    names: list[str] = []
    attempts = 0
    while len(names) < count and attempts < 100:
        attempts += 1
        name = faker.first_name()
        if name not in names:
            names.append(name)
    for name in fallback:
        if len(names) == count:
            break
        if name not in names:
            names.append(name)
    return names
