"""The live loop between the brain and the game: whole matches on a fake screen, the tracker's bench
memory and the names of units that the reader used to leave unread.

From recorded matches: rounds stood still because the bot remembered a unit that was not there,
and in 5 of 12 matches a Goblin Demolisher or a Giant Skeleton lay unnamed on the bench.
"""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import mt_bot
import mt_brain
from contracts import (ActionKind as K, BotAction, HexCoord, MatchShadowState, OwnedUnit, ScreenMode,
                       QuestOption, ScreenObservation, ShopOffer, SlotReading)
from mt_brain import use_board_values
from mt_data import TROOPS
from mt_state import _CONTRADICTION_STREAK, ShadowStateTracker

FRAMES = Path(__file__).resolve().parents[1] / "runs/flight_recorder"
OPTIONS = dict(values=170, purchase_planner=1, planner_quests=1)


def bench(*units):
    slots = [SlotReading(True, u[1], u[0]) if u else SlotReading() for u in units]
    return tuple(slots + [SlotReading()] * (5 - len(slots)))


def deploy(bench_slots, elixir=6, shop=("witch", "archer", "pekka")):
    return ScreenObservation(
        mode=ScreenMode.DEPLOY, round_number=4, time_left=20, elixir=elixir, player_hp=8, team_cap=1,
        team_deployed=1, bench_slots=bench_slots, board_slots={HexCoord(0, 2): SlotReading(True, 2, "knight")},
        shop=tuple(ShopOffer(i, t, TROOPS[t].cost, TROOPS[t].cost <= elixir) for i, t in enumerate(shop)))


def tracker(*units):
    t = ShadowStateTracker(ruler="dagger_duchess")
    t.state = MatchShadowState(ruler="dagger_duchess", round_number=4, player_hp=8, team_cap=1,
                               board={HexCoord(0, 2): OwnedUnit("knight", 2)},
                               bench=[OwnedUnit(*u) if u else None for u in units] + [None] * (5 - len(units)))
    return t


def names(t):
    return [(u.troop_id, u.stars) if u else None for u in t.state.bench]


class BenchMemory(unittest.TestCase):
    def test_purchase_goes_behind_a_gift_that_is_only_visible_yet(self):
        t = tracker()
        t.record_action(BotAction(K.BUY_SHOP, shop_slot=1), deploy(bench(("spear_goblin", 1))))
        self.assertEqual(names(t)[:3], [None, ("archer", 1), None])

    def test_purchase_takes_the_first_slot_of_an_empty_bench(self):
        t = tracker()
        t.record_action(BotAction(K.BUY_SHOP, shop_slot=1), deploy(bench()))
        self.assertEqual(names(t)[:2], [("archer", 1), None])

    def test_wrong_3_star_entry_is_given_up(self):
        t, seen = tracker(("spear_goblin", 3)), deploy(bench(("archer", 1)))
        for _ in range(_CONTRADICTION_STREAK - 1):
            t.reconcile(seen)
        self.assertEqual(names(t)[0], ("spear_goblin", 3), "a few frames are not enough")
        t.reconcile(seen)
        self.assertEqual(names(t)[0], ("archer", 1))

    def test_flicker_does_not_replace_a_unit(self):
        t = tracker(("spear_goblin", 3))
        for _ in range(3 * _CONTRADICTION_STREAK):
            t.reconcile(deploy(bench(("unknown", 1))))
        self.assertEqual(names(t)[0], ("spear_goblin", 3), "an unread sprite proves nothing")
        t = tracker(("spear_goblin", 3))
        for i in range(3 * _CONTRADICTION_STREAK):   # Never the same picture for long.
            t.reconcile(deploy(bench(("archer", 1) if i % 6 else ("spear_goblin", 3))))
        self.assertEqual(names(t)[0], ("spear_goblin", 3))

    def test_an_unnamed_unit_takes_the_name_that_the_reader_finds(self):
        t = tracker(("unknown", 2))
        for _ in range(4):
            t.reconcile(deploy(bench(("goblin_demolisher", 2))))
        self.assertEqual(names(t)[0], ("goblin_demolisher", 2))


    def test_a_quest_recruit_is_not_counted_twice(self):
        """The quest screen hid a Spear Goblin that a fight had left in the first slot."""
        t = tracker()
        option = QuestOption(0, reward_id="giant_skeleton_2star")
        t.record_action(BotAction(K.CHOOSE_QUEST, quest_index=0),
                        replace(deploy(bench()), mode=ScreenMode.QUEST_CHOICE, quest_options=(option,)))
        self.assertEqual(names(t)[0], ("giant_skeleton", 2))
        t.reconcile(deploy(bench(("spear_goblin", 1), ("unknown", 2))))     # Still in the spawn flash.
        for _ in range(4):
            t.reconcile(deploy(bench(("spear_goblin", 1), ("giant_skeleton", 2))))
        self.assertEqual(names(t)[:3], [("spear_goblin", 1), ("giant_skeleton", 2), None])

    def test_a_quest_recruit_in_the_first_slot_stays(self):
        t = tracker()
        option = QuestOption(0, reward_id="giant_skeleton_2star")
        t.record_action(BotAction(K.CHOOSE_QUEST, quest_index=0),
                        replace(deploy(bench()), mode=ScreenMode.QUEST_CHOICE, quest_options=(option,)))
        for _ in range(4):
            t.reconcile(deploy(bench(("giant_skeleton", 2), ("spear_goblin", 1))))
        self.assertEqual(names(t)[:3], [("giant_skeleton", 2), ("spear_goblin", 1), None])


class TeamMemory(unittest.TestCase):
    """From recorded matches: a Spear Goblin 4* that was really a Musketeer 1*
    or a Princess 2* stayed in the bot's team for the rest of the round."""
    CELL = HexCoord(0, 2)

    def look(self, t, troop, stars):
        t.reconcile(replace(deploy(bench()), board_slots={self.CELL: SlotReading(True, stars, troop)}))

    def test_wrong_high_star_entry_is_given_up(self):
        t = tracker()
        t.state.board[self.CELL] = OwnedUnit("spear_goblin", 4)
        for _ in range(_CONTRADICTION_STREAK - 1):
            self.look(t, "princess", 2)
        self.assertEqual((t.state.board[self.CELL].troop_id, t.state.board[self.CELL].stars), ("spear_goblin", 4))
        self.look(t, "princess", 2)
        self.assertEqual((t.state.board[self.CELL].troop_id, t.state.board[self.CELL].stars), ("princess", 2))

    def test_a_unit_that_is_dragged_past_changes_nothing(self):
        t = tracker()
        t.state.board[self.CELL] = OwnedUnit("spear_goblin", 4)
        for i in range(4 * _CONTRADICTION_STREAK):
            self.look(t, *(("princess", 2) if i % (_CONTRADICTION_STREAK - 1) else ("spear_goblin", 4)))
        self.assertEqual((t.state.board[self.CELL].troop_id, t.state.board[self.CELL].stars), ("spear_goblin", 4))


class RoomForAnOrb(unittest.TestCase):
    def test_the_fourth_goblin_is_not_sold(self):
        """From recorded matches: three goblins fight, the fourth waits on a full bench."""
        board = {HexCoord(0, 0): OwnedUnit("stab_goblin", 3), HexCoord(3, 0): OwnedUnit("spear_goblin", 3),
                 HexCoord(3, 2): OwnedUnit("dart_goblin", 2)}
        units = [("stab_goblin", 2), ("knight", 2), ("mini_pekka", 1), ("stab_goblin", 1), ("goblin_demolisher", 1)]
        t = tracker(*units)
        t.state.board = dict(board)
        pick = mt_brain.RoyaleKingBrain._pick_safe_1star_sell_for_orb
        self.assertEqual(pick(deploy(bench(*units)), t.state)[0], 2)
        del t.state.board[HexCoord(3, 0)]      # Two goblins: the cheaper unit goes, as before.
        self.assertEqual(pick(deploy(bench(*units)), t.state)[0], 4)


class MatchOnAFakeScreen(unittest.TestCase):
    def setUp(self):
        self.addCleanup(use_board_values, mt_brain._BOARD_VALUES is not None)

    def play(self, seed):
        from tools.live_league import watch
        _, _, place, rounds, _ = watch((seed, "dev", 0., OPTIONS))
        self.assertIn(place, (1, 2, 3, 4))
        return rounds

    def test_the_bot_keeps_playing_and_knows_its_team(self):
        # You're Mine leaves a gift after a fight. In the last match a quest recruit stood behind a gift.
        for seed in (91_000_015, 94_000_083):
            rounds = self.play(seed)
            with self.subTest(seed=seed):
                self.assertGreater(len(rounds), 3)
                self.assertFalse([r["round"] for r in rounds if r["frozen"]])
                self.assertFalse([r["differs"] for r in rounds if "differs" in r])
                self.assertGreater(sum(r["buys"] for r in rounds), 2 * len(rounds))

    def test_a_refused_sale_does_not_stop_the_round(self):
        def refuse(bot, action, bounds, obs):
            bot._board_sale_cooldown[action.source_hex] = bot._time() + 2.
            return False
        normal = self.play(91_000_015)
        self.assertTrue(sum(r["board_sales"] for r in normal))
        with patch.object(mt_bot.MergeTacticsBot, "_sell_board_unit", refuse):
            rounds = self.play(91_000_015)
            self.assertFalse(sum(r["board_sales"] for r in rounds))
            self.assertGreater(min(r["buys"] for r in rounds[1:]), 2)


class ShopThatIsTurning(unittest.TestCase):
    """Live the cards after a purchase stay unreadable for 0.6-0.85 s.
    The league has to show that gap: without it the bot made 9.8 purchases in
    round 3 instead of 7.2 (6.6 live)."""

    def test_the_bot_sees_no_cards_right_after_a_purchase(self):
        import tools.live_league as league
        self.addCleanup(use_board_values, mt_brain._BOARD_VALUES is not None)
        shown, view = [], league.Table.view

        def watched(table):
            obs = view(table)
            if obs.mode == ScreenMode.DEPLOY:
                shown.append((table.clock < table.shop_read_at, any(o.troop_id for o in obs.shop)))
            return obs
        with patch.object(league.Table, "view", watched):
            _, _, _, rounds, _ = league.watch((91_000_015, "dev", 0., OPTIONS))
        self.assertGreaterEqual(shown.count((True, False)), sum(r["buys"] for r in rounds) // 2)
        self.assertNotIn((True, True), shown)
        self.assertIn((False, True), shown)


@unittest.skipUnless((FRAMES / "session_rec42/frames").is_dir(), "Local recordings missing")
class UnitsThatWereUnread(unittest.TestCase):
    BENCH = (("session_rec42/frames/f1438_*", 0, "goblin_demolisher", 1),
             ("session_rec42/frames/f1717_*", 0, "goblin_demolisher", 2),
             ("session_rec42/frames/f3120_*", 2, "giant_skeleton", 1),
             ("session_rec42/frames/f0205_*", 4, "giant_skeleton", 2),
             ("session_rec34/frames/f1032_*", 3, "executioner", 1),
             ("session_rec37/frames/f0318_*", 1, "magic_archer", 3),
             ("session_rec36/frames/f0831_*", 0, "firecracker", 3))
    BOARD = (("session_rec37/frames/f0632_*", HexCoord(0, 0), "goblin_demolisher", 2),
             ("session_rec27/frames/f2192_*", HexCoord(1, 1), "royal_giant", 3),
             ("session_rec42/frames/f1061_*", HexCoord(0, 3), "pekka", 2))

    def test_names_on_recorded_frames(self):
        import cv2
        from mt_vision import ScreenReader
        reader = ScreenReader()
        for name, where, troop, stars in self.BENCH + self.BOARD:
            path = next(FRAMES.glob(name), None)
            if path is None:
                continue
            obs = reader.read(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
            slot = obs.board_slots[where] if isinstance(where, HexCoord) else obs.bench_slots[where]
            with self.subTest(frame=path.name, troop=troop):
                self.assertEqual((slot.troop_id, slot.stars), (troop, stars))


if __name__ == "__main__":
    unittest.main()
