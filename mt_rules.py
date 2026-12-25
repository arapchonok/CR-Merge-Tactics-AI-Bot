"""Season-specific facts shared by the lobby, search, replay and reference combat."""
from __future__ import annotations

import json
from pathlib import Path
from mt_data import TROOPS, sell_refund, _normalize_id

VERSION = "s12-2026-12-08.1"
SOURCES = tuple("https://mergetactics.gg/" + p for p in (
    "troops", "traits", "equipment", "quest-orbs", "rulers", "modifiers",
    "guides/shop-pool", "guides/cycling", "updates/season-12-december-8",
    "updates/season-12-troops-rulers",
))
# Values that still require measurements, kept separate from published numbers.
ESTIMATES = ("skeleton stats", "movement and animation time", "simultaneous event ordering",
             "target ties", "hex projection of cones", "round damage", "timeout",
             "unseen upgrades and shops", "ronin tile placement")
POOL_COPIES_BY_COST = {2: 8, 3: 6, 4: 4, 5: 4}
COPY_COST_WEIGHTS = ({2: 100}, {2: 70, 3: 30}, {2: 45, 3: 35, 4: 15, 5: 5})
LEGENDARY_EQUIPMENT_IDS = ("legendary_shield", "legendary_lance", "legendary_axe", "dagger")
BUILDING_POOL_IDS = ("elixir_collector", "tesla", "x_bow", "mortar", "inferno_tower")
QUESTS = {
    "dagger_duchess": (1, 2, 4), "royale_king": (3, 6, 9), "barbarian_king": (3, 6, 9),
    "spirit_empress": (3, 20, 45), "goblin_queen": (2, 8, 20), "elixir_loong": (2, 3, 5),
    "battle_machine": (1, 5, 15), "echo_sage": (2, 4, 8), "tomb_queen": (3, 15, 50),
    "grand_warden": (2, 8, 16), "ronin": (1, 3, 5),
}
REFERENCE = json.loads((Path(__file__).parent / "assets/troop_stats_reference.json").read_text(encoding="utf-8"))
if set(REFERENCE) != set(TROOPS) or any(
    len(row["hp"]) != 4 or len(row["damage"]) != 4 or row["cost"] != TROOPS[tid].cost
    for tid, row in REFERENCE.items()
):
    raise ValueError(f"{VERSION}: incomplete or inconsistent troop reference")


def pool_capacity_for_troop(troop_id: str) -> int:
    spec = TROOPS.get(troop_id) or TROOPS.get(_normalize_id(troop_id))
    return POOL_COPIES_BY_COST[spec.cost] if spec else 0


def effective_sell_refund(troop_id: str | None, stars: int | None) -> int:
    base = sell_refund(troop_id, stars)
    if base and _normalize_id(troop_id) == "spear_goblin":
        base += 1 << (min(4, stars or 1) - 1)
    return base


def card_level_scale(level):
    """The S12 reference table is level 16. Unknowns keep the original reference stats."""
    return 1.02 ** (level - 16) if isinstance(level, int) and 1 <= level < 16 else 1.0


def cycle_has_followup(offers, cash, *, time_left, modifier="", sales=0):
    """Can a shop reroll still fund a 2-cost follow-up after returning the bought unit?

    Cash from Smart Trade arrives next round. It is an independent reason to cycle,
    never part of affordability for a purchase this round.
    """
    if cash is None:
        return False
    for offer in offers:
        tid = _normalize_id(offer.troop_id)
        cost = offer.cost if offer.cost is not None else (TROOPS[tid].cost if tid in TROOPS else None)
        if tid not in TROOPS or cost is None or cash < cost:
            continue
        direct = cash - cost >= 2
        # Trade Training only rewards selling a 2-star troop. A disposable
        # 1-star purchase cannot earn it. Visible merges are handled below.
        trade = modifier == "smart_trade"
        can_recover = cash - cost + effective_sell_refund(tid, 1) >= 2
        # Budget one second per buy and two per sale (popup and confirmation).
        seconds = 2 * sales + (2 if direct else 3 if trade else 4)
        if time_left is not None and time_left < seconds:
            continue
        if direct or can_recover or trade or offer.has_upgrade_arrow:
            return True
    return False


# Real fights last ~1.5x the simulator's (tools.fight_duration, 242 fights from battle keyframes:
# real 11.1 s vs sim 7.0 s, median ratio 1.57). Combat outcomes stay right on exact boards, but the
# Duchess "win in under 10 s" quest is judged on real time: sim said 88% of our wins were fast,
# keyframes show 47-70%.
# That is the tempo used until Dec 24. With the measured one the engine's seconds are real, and
# mt_combat.quest_seconds takes this factor out again.
SIM_TO_REAL_TIME = 1.5


def fast_win(win: bool, elapsed: float) -> bool:
    return win and 0 <= elapsed * SIM_TO_REAL_TIME < 10.0
