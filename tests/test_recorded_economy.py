"""Duchess, a recorded match, round 7, frames 1298–1312."""

import unittest
from dataclasses import replace

from contracts import (
    ActionKind, HexCoord, OpponentSlotReading, OwnedUnit, ScreenMode,
    ScreenObservation, ShopOffer, SlotReading,
)
from mt_actions import sell_evidence
from mt_brain import RoyaleKingBrain
from mt_rules import effective_sell_refund
from mt_state import ShadowStateTracker


class DuchessEconomyTests(unittest.TestCase):
    def test_self_slot_replaces_old_scout_and_unblocks_shop(self):
        tracker = ShadowStateTracker("dagger_duchess")
        # Reduced scout history. The same 3-star Spear Goblin was seen before
        # and after the two remaining players traded positions on the HP bar.
        tracker.reconcile(ScreenObservation(
            mode=ScreenMode.SCOUTING, scouted_opponent_slot=1,
            opponents=(OpponentSlotReading(0, is_self=True), OpponentSlotReading(1)),
            scouted_board_slots={HexCoord(3, 0): SlotReading(True, 3, "spear_goblin")},
        ))
        self.assertEqual(tracker.state.opponent_pool_taken["spear_goblin"], 4)
        players = (
            OpponentSlotReading(0, is_next_opponent=True, hp=7),
            OpponentSlotReading(1, is_self=True, hp=2),
            OpponentSlotReading(2, alive=False, hp=0),
            OpponentSlotReading(3, alive=False, hp=0),
        )
        # The remaining opponent's earlier scouts and purchase popups blocked
        # every other upgrade. Only Spear Goblin can still reach three stars.
        tracker.state.round_number = 7
        state = tracker.reconcile(ScreenObservation(
            mode=ScreenMode.SCOUTING, scouted_opponent_slot=0, opponents=players,
            scouted_board_slots={
                HexCoord(0, 0): SlotReading(True, 2, "goblin_machine"),
                HexCoord(0, 2): SlotReading(True, 2, "stab_goblin"),
                HexCoord(0, 4): SlotReading(True, 2, "giant"),
                HexCoord(3, 0): SlotReading(True, 3, "spear_goblin"),
                HexCoord(3, 2): SlotReading(True, 3, "archer"),
                HexCoord(3, 4): SlotReading(True, 3, "dart_goblin"),
            },
        ))
        self.assertEqual(state.opponent_pool_taken["spear_goblin"], 4)
        state.board = {
            HexCoord(0, 0): OwnedUnit("royal_ghost", 3),
            HexCoord(0, 2): OwnedUnit("goblin_machine", 2),
            HexCoord(0, 4): OwnedUnit("stab_goblin", 3),
            HexCoord(3, 0): OwnedUnit("archer", 3, "dagger"),
            HexCoord(3, 2): OwnedUnit("spear_goblin", 2),
            HexCoord(3, 4): OwnedUnit("dart_goblin", 2),
        }
        state.bench = [OwnedUnit(t) for t in ("firecracker", "valkyrie", "giant", "skeleton_king")] + [None]
        state.team_cap, state.player_hp, state.arena_modifier = 6, 2, "monster_drink"
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY, round_number=7, time_left=40, elixir=9, player_hp=2,
            team_cap=6, team_deployed=6, arena_modifier=state.arena_modifier, opponents=players,
            board_slots={h: SlotReading(True, u.stars, u.troop_id, bool(u.item_id))
                         for h, u in state.board.items()},
            bench_slots=tuple(SlotReading(True, 1, u.troop_id) if u else SlotReading() for u in state.bench),
            shop=(ShopOffer(0, "witch", 4, True), ShopOffer(1, "stab_goblin", 2, True),
                  ShopOffer(2, "mega_knight", 4, True)),
        )
        brain = RoyaleKingBrain(load_default_nnue=False, duchess_logic=True)
        action = brain.choose_action(obs, state)
        self.assertEqual(action.kind, ActionKind.SELL_BENCH)
        self.assertTrue(sell_evidence(state, obs, action.bench_slot))
        unit = state.bench[action.bench_slot]
        self.assertEqual(unit.stars, 1)

        # Model a confirmed sale and ensure we actually roll the shop.
        tracker.record_action(action, obs)
        slots = list(obs.bench_slots)
        slots[action.bench_slot] = SlotReading()
        after = replace(obs, bench_slots=tuple(slots),
                        elixir=obs.elixir + effective_sell_refund(unit.troop_id, unit.stars))
        buy = brain.choose_action(after, state)
        self.assertEqual(buy.kind, ActionKind.BUY_SHOP)
        self.assertTrue(after.shop[buy.shop_slot].affordable)
