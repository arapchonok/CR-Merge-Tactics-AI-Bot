"""Errors found in recorded matches: the cursed tile, the item card, lost rivals and exchanged own units."""
from dataclasses import replace
from itertools import repeat
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from contracts import (ActionKind as K, ArenaOrb, BotAction, HexCoord as H, MatchShadowState, OwnedUnit, ScreenMode,
                       ScreenObservation, SlotReading)
from mt_bot import MergeTacticsBot
from mt_brain import PG_FRONT_BRUISER, PG_MAIN_CARRY, PG_MAIN_TANK, _effective_special_tiles, _special_tile_hex_bonus
from mt_combat import CURSE_SHARE, CURSE_TICK, Combat, fight
from mt_layout import DEFAULT_LAYOUT
from mt_rules import REFERENCE, card_level_scale
from mt_sim import SimUnit
from mt_state import _EXCHANGE_STREAK, ShadowStateTracker
from mt_vision import ScreenReader, _glowing_tile, _item_card_open
from tests.test_v12_v13_state_bot import _FakeWindow, _ScriptedBrain, _ScriptedReader

FIXTURES = Path(__file__).parent / "fixtures"
CURSED = H(3, 2)


def frame(name, top):
    strip = cv2.imread(str(FIXTURES / name))[:, :, ::-1]
    full = np.zeros((1094, 608, 3), np.uint8)
    full[top : top + len(strip)] = strip
    return full


class Screens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = ScreenReader()
        cls.empty_tile, cls.unit_on_tile = frame("tile_empty.jpg", 480), frame("tile_unit.jpg", 480)
        cls.lost_rival, cls.rival_tile = frame("scout_bar.png", 365), frame("scout_tile.png", 365)
        cls.card = frame("card.jpg", 540)

    def scout(self, rgb, arena):
        tiles = {}
        with patch.object(self.reader, "_cached_arena_modifier", arena):
            board = self.reader._read_scouting_board_and_traits(rgb, out_special_tiles=tiles)[1]
        return {(h.row, h.col): (s.troop_id, s.stars) for h, s in board.items() if s.occupied}, tiles

    def test_a_rival_whose_bar_touches_another_red_thing_is_not_lost(self):
        board, tiles = self.scout(self.lost_rival, None)
        self.assertEqual(board, {(1, 0): ("mega_knight", 1), (2, 0): ("firecracker", 1), (2, 2): ("boss_bandit", 2),
                                 (2, 3): ("mortar", 2), (3, 1): ("x_bow", 1), (3, 4): ("bomber", 1)})
        self.assertEqual(tiles, {})

    def test_the_green_hex_is_the_cursed_tile_also_under_a_unit(self):
        self.assertEqual(_glowing_tile(self.empty_tile, self.reader._tile_px), H(3, 2))
        self.assertEqual(_glowing_tile(self.unit_on_tile, self.reader._tile_px), H(3, 1))
        self.assertIsNone(_glowing_tile(self.card, self.reader._tile_px))

    def test_the_rivals_tile_is_read_on_a_scout(self):
        self.assertEqual(self.scout(self.rival_tile, "cursed_tile")[1], {H(0, 0): "cursed"})

    def test_its_swirl_is_no_orb_in_this_arena_only(self):
        for arena, orbs in (("cursed_tile", []), ("bargain_bin", ["green"])):
            with self.subTest(arena), patch.object(self.reader, "_cached_arena_modifier", arena):
                self.assertEqual([o.color for o in self.reader._detect_arena_orbs(self.empty_tile)], orbs)

    def test_an_item_card_over_the_board_is_a_popup(self):
        self.assertTrue(_item_card_open(self.card))
        self.assertEqual(self.reader.read(self.card).mode, ScreenMode.UNIT_POPUP)
        for other in (self.empty_tile, self.unit_on_tile, self.lost_rival, self.rival_tile):
            self.assertFalse(_item_card_open(other))


class Curse(unittest.TestCase):
    def test_a_tick_is_the_number_on_the_screen(self):
        for tid, stars, level, shown in (("firecracker", 1, 14, 22), ("spear_goblin", 1, 14, 15), ("pekka", 2, 15, 89),
                                         ("magic_archer", 2, 13, 30), ("golden_knight", 2, 16, 70)):
            health = REFERENCE[tid]["hp"][stars - 1] * card_level_scale(level)
            self.assertAlmostEqual(CURSE_SHARE * health, shown, delta=.75, msg=tid)

    def test_a_unit_on_the_tile_loses_12_percent_a_second(self):
        c = Combat(([SimUnit("giant", 1, (3, 0), tile="cursed")], [SimUnit("knight", 1, (3, 4))]),
                   None, 0, None, (None, None), (None, None), None)
        u = c.sides[0][0]
        for _ in range(round(1 / CURSE_TICK)):
            c.event("curse", u, None)
        self.assertAlmostEqual(u.hp, .88 * u.maximum)

    def test_the_tile_loses_a_fight_that_is_otherwise_won(self):
        wins = {tile: sum(fight([SimUnit("archer", 2, (3, 2), tile=tile)], [SimUnit("archer", 1, (3, 2))], seed=s).win
                          for s in range(40)) for tile in (None, "cursed")}
        self.assertGreater(wins[None], wins["cursed"] + 10)


class Tiles(unittest.TestCase):
    def test_no_role_is_drawn_to_the_cursed_tile(self):
        for role in (PG_MAIN_TANK, PG_FRONT_BRUISER, PG_MAIN_CARRY):
            for row in range(4):
                self.assertLessEqual(_special_tile_hex_bonus(role, H(row, 2), "cursed"), 0)

    def look(self, tracker, tiles, arena):
        tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=3, arena_modifier=arena,
                                            special_tiles=tiles))
        return tracker.state.special_tiles

    def test_an_arena_without_tiles_has_none(self):
        tracker, seen = ShadowStateTracker(ruler="dagger_duchess"), {H(1, 3): "jump"}
        tracker.state.round_number = 3
        for _ in range(3):
            self.assertEqual(self.look(tracker, seen, "bargain_bin"), {})
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, special_tiles=seen)
        self.assertEqual(_effective_special_tiles(obs, tracker.state), {})
        self.assertEqual(_effective_special_tiles(obs, MatchShadowState(arena_modifier="tile_training")), seen)

    def test_a_covered_tile_is_remembered_until_the_round_ends(self):
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        tracker.state.round_number = 3
        self.look(tracker, {CURSED: "cursed"}, "cursed_tile")
        for _ in range(10):
            self.assertEqual(self.look(tracker, {}, "cursed_tile"), {CURSED: "cursed"})


def memory(cells, bench=(), ruler="dagger_duchess"):
    t = ShadowStateTracker(ruler=ruler)
    t.state = MatchShadowState(ruler=ruler, round_number=6, team_cap=6, player_hp=8,
                               board={H(*c): OwnedUnit(*u) for c, u in cells.items()},
                               bench=[OwnedUnit(*u) if u else None for u in bench] + [None] * (5 - len(bench)))
    return t


def screen(cells, bench=(), item=False):
    read = lambda u: SlotReading(True, u[1], u[0], len(u) > 2) if u else SlotReading()
    return ScreenObservation(mode=ScreenMode.DEPLOY, round_number=6, team_cap=6, team_deployed=len(cells), player_hp=8,
                             has_inventory_item=item, inventory_item_id="dagger" if item else None,
                             board_slots={H(*c): read(u) for c, u in cells.items()},
                             bench_slots=tuple(map(read, bench)) + (SlotReading(),) * (5 - len(bench)))


def names(t):
    return ({(c.row, c.col): (u.troop_id, u.stars) for c, u in t.state.board.items()},
            [(u.troop_id, u.stars) if u else None for u in t.state.bench])


class ExchangedUnits(unittest.TestCase):
    """The unit seen in one cell is recorded in another one, so no cell may be renamed on its own."""

    def test_board_and_bench(self):
        t = memory({(3, 4): ("firecracker", 2, "dagger"), (0, 2): ("pekka", 2)}, [("archer", 2)])
        seen = screen({(3, 4): ("archer", 2), (0, 2): ("pekka", 2)}, [("firecracker", 2)], item=True)
        for _ in range(_EXCHANGE_STREAK - 1):
            t.reconcile(seen)
        self.assertEqual(names(t)[1][0], ("archer", 2), "a glance is not enough")
        t.reconcile(seen)
        self.assertEqual(names(t), ({(3, 4): ("archer", 2), (0, 2): ("pekka", 2)}, [("firecracker", 2)] + [None] * 4))
        self.assertIsNone(t.state.bench[0].item_id)
        self.assertEqual(t.state.inventory_item_id, "dagger")

    def test_two_and_three_cells_keep_their_items(self):
        t = memory({(0, 1): ("valkyrie", 1), (3, 1): ("firecracker", 1, "dagger"), (0, 3): ("giant", 2)})
        for _ in range(_EXCHANGE_STREAK):
            t.reconcile(screen({(0, 1): ("firecracker", 1, True), (3, 1): ("giant", 2), (0, 3): ("valkyrie", 1)}))
        self.assertEqual(names(t)[0], {(0, 1): ("firecracker", 1), (3, 1): ("giant", 2), (0, 3): ("valkyrie", 1)})
        self.assertEqual({(c.row, c.col) for c, u in t.state.board.items() if u.item_id}, {(0, 1)})

    def test_two_bench_slots(self):
        t = memory({(0, 2): ("pekka", 2)}, [None, ("giant_skeleton", 1), ("archer", 1)])
        for _ in range(_EXCHANGE_STREAK):
            t.reconcile(screen({(0, 2): ("pekka", 2)}, [None, ("archer", 1), ("giant_skeleton", 1)]))
        self.assertEqual(names(t)[1], [None, ("archer", 1), ("giant_skeleton", 1), None, None])

    def test_a_forced_look_needs_one_picture(self):
        t = memory({(0, 1): ("pekka", 3), (0, 3): ("giant", 1)})
        t.reconcile(screen({(0, 1): ("giant", 1), (0, 3): ("pekka", 3)}), force=True)
        self.assertEqual(names(t)[0], {(0, 1): ("giant", 1), (0, 3): ("pekka", 3)})

    def test_half_of_an_exchange_or_a_flicker_proves_nothing(self):
        start = {(0, 1): ("pekka", 1), (0, 3): ("giant", 1)}
        t = memory(start)
        for _ in range(6):
            t.reconcile(screen({(0, 1): ("giant", 1), (0, 3): (None, 1)}))
        self.assertEqual(names(t)[0], start)
        t = memory(start)
        for i in range(12):
            t.reconcile(screen(start if i % 2 else {(0, 1): ("giant", 1), (0, 3): ("pekka", 1)}))
        self.assertEqual(names(t)[0], start)


class Presses(unittest.TestCase):
    def bot(self, board, bench, reads, **kw):
        t, w = memory(board, bench), _FakeWindow([np.ones((1094, 608, 3), np.uint8)])
        clock = [100.]
        bot = MergeTacticsBot(window=w, tracker=t, reader=Mock(read=Mock(side_effect=repeat(reads))), layout=DEFAULT_LAYOUT,
                              sleep_fn=lambda s: clock.__setitem__(0, clock[0] + max(0., float(s))),
                              time_fn=lambda: clock[0], **kw)
        return bot, w

    def test_the_press_keeps_away_from_the_item(self):
        bot, _ = self.bot({(0, 2): ("pekka", 2)}, [("archer", 2)], None)
        point = lambda slot: tuple(round(v * s) for v, s in zip(bot._bench_press_point(slot, None), (608, 1094)))
        usual = [point(i) for i in range(5)]
        bot.tracker.state.inventory_item_id = "dagger"
        beside = [point(i) for i in range(5)]
        self.assertEqual(usual[2:], beside[2:])
        for (x, y), left, right in zip(beside, (115, 177), (177, 240)):     # The icon: 145-200, 890-946; a press
            self.assertTrue(left + 5 <= x <= right - 5 and 850 + 8 <= y <= 890 - 18)        # scatters by 5 and 9 px.
            self.assertTrue(x <= 145 - 14 or x >= 200 + 12)

    def test_two_dead_drags_are_followed_by_a_tap_elsewhere(self):                               # 9 dead drags in M2 R6
        same = screen({(0, 2): ("pekka", 2)}, [("archer", 2)])
        bot, w = self.bot({(0, 2): ("pekka", 2)}, [("archer", 2)], same)
        drag = BotAction(K.BENCH_TO_BOARD, bench_slot=0, target_hex=H(3, 1), reason="Planner team")
        elsewhere = tuple(round(v, 4) for v in DEFAULT_LAYOUT.unit_popup_dismiss_point)
        with patch.object(bot, "_live_board_reader", return_value=True):
            for taps in ([], [elsewhere], [elsewhere], [elsewhere] * 2):
                self.assertFalse(bot.execute_action(drag, (0, 0, 608, 1094), same))
                self.assertEqual(w.taps, taps)
        self.assertEqual(len(w.drags), 4)

    def test_the_swirl_of_the_tile_is_not_tapped(self):
        point, other = DEFAULT_LAYOUT.hex_center(CURSED), DEFAULT_LAYOUT.hex_center(H(1, 4))
        obs = replace(screen({(0, 2): ("pekka", 2)}), arena_modifier="cursed_tile", special_tiles={CURSED: "cursed"},
                      arena_orbs=tuple(ArenaOrb("green", p, 14.) for p in (point, other)))
        brain = _ScriptedBrain(BotAction(K.WAIT))
        bot = MergeTacticsBot(window=_FakeWindow(), tracker=memory({(0, 2): ("pekka", 2)}), layout=DEFAULT_LAYOUT,
                              reader=_ScriptedReader([obs]), brain=brain, sleep_fn=lambda s: None)
        for _ in range(2):
            bot.step()
        self.assertEqual([o.center for o in brain.last_obs.arena_orbs], [other])


if __name__ == "__main__":
    unittest.main()
