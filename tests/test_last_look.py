"""The last look before a fight: the full combat engine picks the dagger carrier and the formation.

The gain is real, not a league artefact: over 833 recorded rounds the engine's view of our actual cells
(777 for the dagger) predicts the result beyond what the same team in other cells would give.
"""
from dataclasses import replace
import unittest
from unittest.mock import patch

import mt_brain
from contracts import (ActionKind as K, BotAction, HexCoord, MatchShadowState, OpponentSlotReading, OwnedUnit,
                       ScreenMode, ScreenObservation, SlotReading)
from mt_brain import RoyaleKingBrain
from mt_last_look import better_carrier, better_formation, chance
from mt_combat import Side
from mt_sim import SimUnit

SIDES = Side("dagger_duchess"), Side("")
TEAM = {HexCoord(0, 2): OwnedUnit("knight", 1, "dagger"), HexCoord(3, 2): OwnedUnit("musketeer", 3),
        HexCoord(1, 1): OwnedUnit("mega_knight", 2), HexCoord(3, 0): OwnedUnit("archer", 1)}
RIVAL = {HexCoord(0, 2): ("pekka", 2), HexCoord(0, 1): ("knight", 2), HexCoord(3, 2): ("musketeer", 2),
         HexCoord(3, 3): ("witch", 2)}


def scene(time_left=11):
    obs = ScreenObservation(
        mode=ScreenMode.DEPLOY, round_number=4, time_left=time_left, elixir=0, player_hp=8, team_cap=4,
        team_deployed=4, bench_slots=(SlotReading(),) * 5,
        board_slots={h: SlotReading(True, u.stars, u.troop_id, bool(u.item_id)) for h, u in TEAM.items()},
        opponents=(OpponentSlotReading(slot=1, hp=8, is_next_opponent=True),),
        scouted_opponent_slot=1, scout_age=.5,
        scouted_board_slots={h: SlotReading(True, s, t) for h, (t, s) in RIVAL.items()})
    state = MatchShadowState(ruler="dagger_duchess", round_number=4, player_hp=8, team_cap=4,
                             board=dict(TEAM), bench=[None] * 5)
    return obs, state


def sim(units):
    return [SimUnit(t, s, (h.row, h.col), items=(i,) if i else ()) for h, t, s, i in units]


OURS = sim((h, u.troop_id, u.stars, u.item_id) for h, u in TEAM.items())
THEIRS = sim((h, t, s, None) for h, (t, s) in RIVAL.items())


class Search(unittest.TestCase):
    def test_the_dagger_goes_to_a_unit_that_wins_more(self):
        found = better_carrier(OURS, THEIRS, None, SIDES)
        self.assertIsNotNone(found)
        a, b, gain = found
        self.assertEqual(a, (0, 2))
        self.assertGreaterEqual(gain, .05)
        moved = [replace(u, items=("dagger",) if u.coord == b else ()) for u in OURS]
        fresh = 5_000_000
        self.assertGreater(chance(moved, THEIRS, None, SIDES, fresh, 80), chance(OURS, THEIRS, None, SIDES, fresh, 80))

    def test_nothing_to_move(self):
        self.assertIsNone(better_carrier([replace(u, items=()) for u in OURS], THEIRS, None, SIDES))
        weak = sim([(HexCoord(0, 2), "knight", 1, None)])
        self.assertIsNone(better_carrier(OURS, weak, None, SIDES), "a won fight needs no moves")
        self.assertIsNone(better_formation(OURS, weak, None, SIDES))

    def test_formation_keeps_the_team_and_the_buildings(self):
        tomb = SimUnit("tombstone", 1, (2, 2), is_building=True)
        found = better_formation([*OURS, tomb], THEIRS, None, SIDES, min_gain=-1.)
        self.assertIsNotNone(found)
        cells = {HexCoord(*u.coord): u.troop_id for u in OURS}
        cells[HexCoord(2, 2)] = "tombstone"
        before = sorted(cells.values())
        self.assertLessEqual(len(found[0]), 2)
        for a, b in found[0]:
            self.assertIn(a, cells)
            self.assertNotIn(HexCoord(2, 2), (a, b))
            unit, other = cells.pop(a), cells.pop(b, None)
            cells[b] = unit
            if other:
                cells[a] = other
        self.assertEqual(sorted(cells.values()), before)


class InTheBrain(unittest.TestCase):
    def setUp(self):
        self.brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
        self.brain.last_look = True

    def ask(self, obs, state, action=BotAction(K.WAIT)):
        obs = self.brain._with_current_scout(obs, state)
        self.brain._remember_scouted_board(obs, state)
        enemy = self.brain._scout_memory[-1][1] if self.brain._scout_memory else None
        return self.brain._last_layout(obs, state, action, enemy)

    def test_dagger_first_then_drags_once_per_opponent(self):
        drags = [(HexCoord(3, 0), HexCoord(3, 4)), (HexCoord(3, 2), HexCoord(2, 0))]
        with patch("mt_last_look.better_carrier", return_value=((0, 2), (3, 2), .3)), \
                patch("mt_last_look.better_formation", return_value=(drags, .1)):
            obs, state = scene()
            a = self.ask(obs, state)
            self.assertEqual((a.kind, a.source_hex), (K.UNEQUIP_ITEM, HexCoord(0, 2)))
            self.assertEqual(self.brain._reequip_target, (4, HexCoord(3, 2), "musketeer"))
            got = [self.ask(obs, state) for _ in range(3)]
        self.assertEqual([(g.source_hex, g.target_hex) for g in got[:2]], drags)
        self.assertIsNone(got[2])

    def test_it_never_replaces_a_purchase_or_acts_without_a_scout_or_time(self):
        obs, state = scene()
        self.assertIsNone(self.ask(obs, state, BotAction(K.BUY_SHOP, shop_slot=0)))
        for change in (dict(time_left=2), dict(time_left=20), dict(has_inventory_item=True),
                       dict(scouted_opponent_slot=None, scouted_board_slots={}, scout_age=None)):
            with self.subTest(change):
                self.assertIsNone(self.ask(replace(obs, **change), state))
                self.brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)

    def test_live_switch(self):
        self.addCleanup(mt_brain.use_board_values, mt_brain._BOARD_VALUES is not None)
        self.assertFalse(RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False).last_look)
        for value, on in (("1", True), ("0", False)):
            with patch.dict("os.environ", MT_LAST_LOOK=value):
                self.brain.enable_match_planner()
                self.assertEqual(self.brain.last_look, on)


if __name__ == "__main__":
    unittest.main()
