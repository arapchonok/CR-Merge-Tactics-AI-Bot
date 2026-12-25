"""The planner may sell fielded units with three stars or with equipment (Dec 24).

Its network learned in a match model where every unit is for sale. The bot kept these two kinds, so the
planner's best plans fell through and the lookahead counted on sales that never came."""
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import mt_planner
from contracts import ActionKind as K, BotAction, HexCoord, OwnedUnit, ScreenMode, SlotReading
from mt_actions import EMERGENCY_HIGH_STAR_SALE, Pending, board_sale_evidence, is_board_sale
from mt_brain import RoyaleKingBrain
from mt_data import sell_refund
from mt_field_env import FieldLobbyEnv
from mt_layout import DEFAULT_LAYOUT
from mt_planner import BUY_SECONDS, ITEM_SECONDS, RESERVE_SECONDS, SELL_SECONDS
from tests.test_board_sale import BOUNDS, make_bot
from tests.test_lookahead import Script
from tests.test_match_planner import scene

THREE, WORN, EMBLEM, FOUR = HexCoord(3, 1), HexCoord(0, 2), HexCoord(0, 1), HexCoord(3, 3)
TEAM = [((3, 1), "archer", 3, None), ((0, 2), "knight", 2, "dagger"), ((0, 1), "giant", 2, "clan_emblem"),
        ((3, 3), "bomber", 4, None)]
SHOP = ("mega_knight", "skeleton_king", "archer_queen")
MARK = EMERGENCY_HIGH_STAR_SALE


def round_(board=TEAM, elixir=1, bench=(), shop=SHOP, time_left=25):
    return scene(board, bench, shop, elixir=elixir, rnd=5, cap=len(board), time_left=time_left)


class Evidence(unittest.TestCase):
    def test_three_stars_need_a_marked_sale(self):
        obs, st = round_()
        self.assertFalse(board_sale_evidence(st, obs, THREE))
        self.assertFalse(board_sale_evidence(st, obs, THREE, "Planner"))
        self.assertTrue(board_sale_evidence(st, obs, THREE, f"{MARK}: planner"))
        self.assertFalse(board_sale_evidence(st, obs, FOUR, MARK))
        for seen in (SlotReading(True, 2, "archer"), SlotReading(True, 3, "bandit"), SlotReading(True, 3, None),
                     SlotReading(True, 3, "archer", True), SlotReading()):
            other = replace(obs, board_slots={**obs.board_slots, THREE: seen})
            self.assertFalse(board_sale_evidence(st, other, THREE, MARK), seen)

    def test_equipment_comes_off_into_an_empty_inventory(self):
        obs, st = round_()
        self.assertFalse(board_sale_evidence(st, obs, WORN, MARK))              # not while it is worn
        self.assertTrue(board_sale_evidence(st, obs, WORN, MARK, worn=True))
        self.assertFalse(board_sale_evidence(st, obs, EMBLEM, MARK, worn=True))
        self.assertFalse(board_sale_evidence(st, obs, THREE, MARK, worn=True))  # wears nothing
        self.assertFalse(board_sale_evidence(st, replace(obs, has_inventory_item=True), WORN, MARK, worn=True))
        self.assertFalse(board_sale_evidence(replace(st, inventory_item_id="mage_wand"), obs, WORN, MARK, worn=True))
        bare = replace(obs, board_slots={**obs.board_slots, WORN: SlotReading(True, 2, "knight")})
        self.assertFalse(board_sale_evidence(st, bare, WORN, MARK, worn=True))


class Decisions(unittest.TestCase):
    def setUp(self):
        self.p = mt_planner.load()

    def sold(self, wide, **scene_):
        """Every set of units whose sale is weighed for a purchase."""
        look = Script()
        obs, st = round_(**scene_)
        self.p.decide(obs, st, st.team_cap, "", (), look, wide)
        self.branches = look.branches
        return {tuple((self.p.names[x.troop], x.level + 1) for x in sold) for sold, _ in look.branches}

    def test_what_is_for_sale(self):
        self.assertEqual(self.sold(False), set())
        names = {x for option in self.sold(True) for x in option}
        self.assertEqual(names, {("archer", 3), ("knight", 2)})     # an emblem and four stars stay

    def test_time_for_the_item_is_counted(self):
        self.sold(True, shop=("musketeer", "witch", "bandit"))
        plain = 25 - RESERVE_SECONDS - BUY_SECONDS - SELL_SECONDS
        for sold, (after,) in self.branches:
            x, = sold
            self.assertAlmostEqual(after.time, plain - (ITEM_SECONDS if x.item else 0))
        late = RESERVE_SECONDS + BUY_SECONDS + SELL_SECONDS + ITEM_SECONDS
        for left, want in ((late + .1, True), (late - .1, False)):
            names = {x for option in self.sold(True, shop=("musketeer",), time_left=left) for x in option}
            self.assertEqual(("knight", 2) in names, want)
            self.assertIn(("archer", 3), names)

    def test_two_items_do_not_come_off_at_once(self):
        board = [((0, 2), "knight", 1, "dagger"), ((3, 1), "archer", 1, "mage_wand"), ((3, 2), "bomber", 1, None)]
        pairs = self.sold(True, board=board, elixir=1, shop=("barbarian", "musketeer", "witch"))
        self.assertTrue(pairs)
        self.assertFalse([x for x in pairs if {t for t, _ in x} == {"knight", "archer"}])

    def test_the_lookahead_hears_which_units_stay(self):
        for wide, seconds in ((False, dict(archer=None, knight=None, giant=None, bomber=None)),
                              (True, dict(archer=SELL_SECONDS, knight=SELL_SECONDS + ITEM_SECONDS, giant=None, bomber=None))):
            heard = {}
            look = Script()
            look.choose = lambda *a: heard.update(a[5])
            obs, st = round_(elixir=9)
            self.p.decide(obs, st, 4, "", (), look, wide)
            self.assertEqual({self.p.names[t]: s for (t, _), (_, s) in heard.items()}, seconds)

    def test_an_item_in_the_inventory_counts_like_a_worn_one(self):
        """The plan must not change because the item of the unit to be sold has just come off."""
        worn = self.p.read(*round_([((0, 2), "knight", 2, "mage_wand")]), 1)[2]["bonus"]
        obs, st = round_([((0, 2), "knight", 2, None)])
        self.assertGreater(worn, 0)
        self.assertEqual(self.p.read(obs, replace(st, inventory_item_id="mage_wand"), 1)[2]["bonus"], worn)
        self.assertEqual(self.p.read(obs, replace(st, inventory_item_id="dagger"), 1)[2]["bonus"], 0)


class Turns(unittest.TestCase):
    def setUp(self):
        self.brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
        self.brain.purchase_planner = self.brain.wide_sales = True

    def plan(self, want, obs, st):
        """The brain's action when the planner prefers the purchase paid by the sale of `want`."""
        p = mt_planner.load()
        look = Script()
        names = lambda sold: [p.names[x.troop] for x in sold]
        look.choose = lambda *a: dict(best=next((i for i, (sold, _) in enumerate(a[-1]) if names(sold) == [want]), -1),
                                      values=[1.] * len(a[-1]), samples=[256], seconds=0)
        self.brain.lookahead = True
        with patch("mt_lookahead.engine", return_value=look):
            return self.brain.choose_action(obs, st)

    def test_a_fielded_unit_with_three_stars(self):
        obs, st = round_()
        a = self.plan("archer", obs, st)
        self.assertTrue(is_board_sale(a) and a.reason.startswith(MARK), a)
        self.assertEqual(a.source_hex, THREE)

    def test_the_item_comes_off_and_the_unit_is_sold(self):
        obs, st = round_(shop=("musketeer", "witch", "bandit"))
        a = self.plan("knight", obs, st)
        self.assertEqual((a.kind, a.source_hex), (K.UNEQUIP_ITEM, WORN))
        obs, st = round_([(c, t, s, None if t == "knight" else i) for c, t, s, i in TEAM], shop=("musketeer", "witch", "bandit"))
        obs, st = replace(obs, has_inventory_item=True, inventory_item_id="dagger"), replace(st, inventory_item_id="dagger")
        a = self.plan("knight", obs, st)
        self.assertTrue(is_board_sale(a), a)
        self.assertEqual(a.source_hex, WORN)

    def test_off_by_default_and_by_a_switch(self):
        self.assertFalse(RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False).wide_sales)
        for value in ("0", "1"):
            with patch.dict("os.environ", MT_WIDE_SALES=value, MT_LOOKAHEAD="0", MT_BOARD_VALUES="0"):
                self.brain.enable_match_planner()
            self.assertEqual(self.brain.wide_sales, value == "1")


class LiveBot(unittest.TestCase):
    SALE = BotAction(K.SELL_BENCH, f"{MARK}: planner", source_hex=THREE)

    def sell(self, stars, action=SALE):
        obs, st = round_()
        bot = make_bot(st)
        bot.reader.read.return_value = replace(obs, unit_popup_open=True)
        bot._detect_unit_popup_stars = lambda _: stars
        bot._select_unit_sell_button = lambda *_, **__: (.7, .5)
        with patch("mt_bot.find_unequip_button", return_value=None):
            sold = bot.execute_action(action, BOUNDS, obs)
        return sold, bot, [c.args[1] for c in bot.window.tap.call_args_list]

    def test_the_window_must_show_three_stars(self):
        sold, bot, taps = self.sell(3)
        self.assertTrue(sold)
        self.assertEqual(taps, [DEFAULT_LAYOUT.hex_center(THREE), (.7, .5)])
        self.assertNotIn(THREE, bot.tracker.state.board)
        for stars in (1, 2, 4, None):
            sold, bot, taps = self.sell(stars)
            self.assertFalse(sold)
            self.assertEqual(taps[1:], [DEFAULT_LAYOUT.unit_popup_dismiss_point])
            self.assertIn(THREE, bot.tracker.state.board)

    def test_without_the_mark_it_is_not_even_opened(self):
        sold, _, taps = self.sell(3, BotAction(K.SELL_BENCH, "Planner", source_hex=THREE))
        self.assertFalse(sold)
        self.assertEqual(taps, [])

    def test_the_refund_of_three_stars_confirms_the_sale(self):
        obs, _ = round_()
        gone = {h: u for h, u in obs.board_slots.items() if h != THREE}
        sale, refund = Pending(1, self.SALE, obs, 100.), sell_refund("archer", 3)
        self.assertEqual(sale.outcome(replace(obs, elixir=1 + refund, board_slots=gone), 100.1), "confirmed")
        self.assertNotEqual(sale.outcome(replace(obs, elixir=refund, board_slots=gone), 100.6), "confirmed")

    def test_an_item_that_stays_on_leads_to_another_plan(self):
        obs, st = round_()
        bot = make_bot(st)
        bot._time = lambda: 100.
        with patch("mt_bot.find_unequip_button", return_value=None):
            self.assertFalse(bot.execute_action(BotAction(K.UNEQUIP_ITEM, "Planner", source_hex=WORN), BOUNDS, obs))
        bot.brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
        bot.brain.purchase_planner = bot.brain.wide_sales = True
        bot._share_refusals(5, 101.)
        self.assertIn(WORN, bot.brain.blocked_sales)
        look = Script()
        mt_planner.load().decide(obs, st, 4, "", bot.brain.blocked_sales, look, True)
        self.assertTrue(look.branches)
        self.assertFalse([x for sold, _ in look.branches for x in sold if x.hex == WORN])

    def test_a_lost_tap_on_unequip_is_not_repeated_at_once(self):
        for off in (True, False):
            obs, st = round_()
            bot = make_bot(st)
            clock = [100.]
            bot._time = lambda: clock[0]
            bot.brain.choose_action.return_value = BotAction(K.UNEQUIP_ITEM, "Planner", source_hex=WORN)
            bot.reader.read.return_value = obs
            with patch("mt_bot.find_unequip_button", return_value=(.8, .5)):
                self.assertTrue(bot.step()[2])
            bot.brain.choose_action.return_value = BotAction(K.WAIT)
            bare = {**obs.board_slots, WORN: SlotReading(True, 2, "knight")}
            bot.reader.read.return_value = replace(obs, board_slots=bare, has_inventory_item=True) if off else obs
            clock[0] = 103.
            bot.step()
            self.assertEqual(bot.tracker.state.board[WORN].item_id, None if off else "dagger")
            self.assertEqual(WORN in bot._board_sale_cooldown, not off)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "runs/flight_recorder").is_dir(), "Local recordings missing")
    def test_recorded_windows(self):
        import cv2
        from mt_bot import find_unequip_button
        frames = Path(__file__).resolve().parents[1] / "runs/flight_recorder"
        bot = make_bot(round_()[1])
        for name, stars, worn, on_sale in (("session_rec44/frames/f7488_*", 3, True, True),
                                           ("session_rec19/frames/f0473_*", 3, True, True),
                                           ("session_rec14/frames/f0350_*", 3, False, False)):  # the fight is on
            path = next(frames.glob(name), None)
            if path is None:
                continue
            frame = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            with self.subTest(frame=path.name):
                self.assertEqual(bot._detect_unit_popup_stars(frame), stars)
                self.assertEqual(find_unequip_button(frame) is not None, worn)
                self.assertEqual(bot._select_unit_sell_button(frame, -1) is not None, on_sale)


class League(unittest.TestCase):
    def test_units_with_items_and_three_stars_are_really_sold(self):
        from mt_brain import use_board_values
        import mt_brain
        self.addCleanup(use_board_values, mt_brain._BOARD_VALUES is not None)
        use_board_values(True)
        three = worn = 0
        for seed in range(79900000, 79900012):
            brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
            brain.purchase_planner = brain.wide_sales = True
            choose, last = brain.choose_action, []

            def watch(obs, state):
                nonlocal three, worn
                a = choose(obs, state)
                if last and last[0].kind == K.UNEQUIP_ITEM and " to sell it" in last[0].reason:
                    if is_board_sale(a) and a.source_hex == last[0].source_hex:
                        worn += 1
                if last and is_board_sale(last[0]) and last[0].reason.startswith(MARK) and obs.mode == ScreenMode.DEPLOY:
                    three += last[0].source_hex not in state.board and obs.elixir > last[1]
                last[:] = a, obs.elixir
                return a
            brain.choose_action = watch
            FieldLobbyEnv(brain, seed=seed, max_rounds=8).run_match()
            if three and worn:
                break
        self.assertGreater(three, 0)
        self.assertGreater(worn, 0)


if __name__ == "__main__":
    unittest.main()
