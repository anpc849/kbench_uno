from __future__ import annotations

from collections import Counter
from typing import Any

COLORS = ["r", "g", "b", "y"]
COLOR_NAMES = {"r": "Red", "g": "Green", "b": "Blue", "y": "Yellow"}
TRAITS = [
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "skip",
    "reverse",
    "draw_2",
    "wild",
    "wild_draw_4",
]
TRAIT_NAMES = {
    "0": "0",
    "1": "1",
    "2": "2",
    "3": "3",
    "4": "4",
    "5": "5",
    "6": "6",
    "7": "7",
    "8": "8",
    "9": "9",
    "skip": "Skip",
    "reverse": "Reverse",
    "draw_2": "Draw 2",
    "wild": "Wild",
    "wild_draw_4": "Wild Draw 4",
}

ACTION_LIST = [f"{color}-{trait}" for color in COLORS for trait in TRAITS] + ["draw"]
ACTION_SPACE = {action: index for index, action in enumerate(ACTION_LIST)}
WILD_ACTIONS = [f"{color}-wild" for color in COLORS]
WILD_DRAW_4_ACTIONS = [f"{color}-wild_draw_4" for color in COLORS]


def card_type_for_trait(trait: str) -> str:
    if trait in {"wild", "wild_draw_4"}:
        return "wild"
    if trait in {"skip", "reverse", "draw_2"}:
        return "action"
    return "number"


def split_card(card: str) -> tuple[str, str]:
    color, trait = str(card).split("-", 1)
    if color not in COLORS:
        raise ValueError(f"Unknown Uno color: {color!r}")
    if trait not in TRAITS:
        raise ValueError(f"Unknown Uno trait: {trait!r}")
    return color, trait


def make_card(color: str, trait: str) -> dict[str, str]:
    return {
        "card_type": card_type_for_trait(trait),
        "type": card_type_for_trait(trait),
        "color": color,
        "trait": trait,
        "str": f"{color}-{trait}",
    }


def init_deck() -> list[dict[str, str]]:
    deck: list[dict[str, str]] = []
    for color in COLORS:
        for trait in TRAITS[:10]:
            deck.append(make_card(color, trait))
            if trait != "0":
                deck.append(make_card(color, trait))
        for trait in TRAITS[10:13]:
            deck.append(make_card(color, trait))
            deck.append(make_card(color, trait))
        deck.append(make_card(color, "wild"))
        deck.append(make_card(color, "wild_draw_4"))
    return deck


def card_display_name(card_str: str) -> str:
    if card_str == "draw":
        return "Draw"
    color, trait = split_card(card_str)
    if trait in {"wild", "wild_draw_4"}:
        return f"{COLOR_NAMES[color]} {TRAIT_NAMES[trait]}"
    return f"{COLOR_NAMES[color]} {TRAIT_NAMES[trait]}"


def action_display_name(action_str: str) -> str:
    return card_display_name(action_str)


def count_cards(cards: list[str]) -> dict[str, int]:
    return dict(Counter(cards))


def safe_card_payload(card: str | dict[str, Any]) -> dict[str, str]:
    if isinstance(card, dict):
        return {
            "card": str(card["str"]),
            "display": card_display_name(str(card["str"])),
            "color": str(card["color"]),
            "trait": str(card["trait"]),
            "type": str(
                card.get("card_type", card.get("type", card_type_for_trait(str(card["trait"]))))
            ),
        }
    color, trait = split_card(card)
    return {
        "card": card,
        "display": card_display_name(card),
        "color": color,
        "trait": trait,
        "type": card_type_for_trait(trait),
    }
