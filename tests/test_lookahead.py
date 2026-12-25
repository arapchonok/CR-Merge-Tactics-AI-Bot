"""The best purchases are played on to the end of the shopping phase before one is made (mt_lookahead)."""
import dataclasses
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import mt_lookahead
import mt_planner
from contracts import ActionKind, HexCoord, OwnedUnit
from mt_brain import RoyaleKingBrain
from mt_data import TROOPS
from mt_lookahead import PROGRAM, Lookahead
from mt_planner import HIDDEN
from tests.test_match_planner import scene

BOARD = [((0, 1), "pekka", 2, "dagger"), ((3, 3), "princess", 2, None), ((3, 4), "archer", 2, None),
         ((0, 3), "giant", 1, None)]
BENCH = [("knight", 1), ("witch", 1)]
SHOP = ("musketeer", "mega_knight", "bandit")


class Script:
    """Answers with the purchase it is told, by the name of the troop; None means that it fails."""
    keep, margin = 1000, 1e9

    def __init__(self, want=None, fails=False):
        self.want, self.fails, self.branches = want, fails, []

    def choose(self, planner, state, s, cap, modifier, where, stop, branches):
        self.branches, self.s, self.stop = branches, s, stop
        if self.fails:
            return None
        names = [planner.names[x[0].troop] for _, x in branches]
        best = names.index(self.want) if self.want else -1
        return dict(best=best, values=[float(i) for i in range(len(names))], samples=[512] * len(names), seconds=.01)


class Decisions(unittest.TestCase):
    def setUp(self):
        self.p = mt_planner.load()

    def decide(self, look, *, elixir=9, bench=BENCH, shop=SHOP, board=BOARD, modifier="", **state):
        obs, st = scene(board, bench, shop, elixir=elixir, rnd=5, cap=5)
        for k, v in state.items():
            setattr(st, k, v)
        return self.p.decide(obs, st, 5, modifier, (), look)

    def test_its_choice_replaces_the_networks(self):
        glance = self.decide(None).names[0]
        for want in SHOP:
            d = self.decide(Script(want))
            self.assertEqual((d.names[0], d.slot), (want, SHOP.index(want)))
            self.assertEqual(d.look["instead"], None if want == glance else glance)
        d = self.decide(Script())
        self.assertIsNone(d.slot)
        self.assertEqual(d.look["value"], d.stop_value)

    def test_without_an_answer_the_network_chooses(self):
        alone = self.decide(None)
        self.assertEqual(self.decide(Script(fails=True)), alone)
        self.assertIsNone(alone.look)

    def test_only_purchases_near_the_favourite_are_played_on(self):
        look = Script()
        look.keep, look.margin = 2, 1e9
        self.decide(look)
        self.assertEqual(len(look.branches), 2)
        look.keep, look.margin = 1000, 0
        self.decide(look)
        self.assertLessEqual(len(look.branches), 1)

    def test_a_third_star_is_still_taken(self):
        d = self.decide(Script("mega_knight"), bench=[("pekka", 1), ("knight", 1)], shop=("pekka", "mega_knight", "bandit"))
        self.assertEqual(d.names, ("pekka",))

    def test_what_a_purchase_leaves(self):
        look = Script()
        self.decide(look, elixir=4, bench=[("musketeer", 1), ("witch", 1)], merge_elixir_charges=3)
        i = self.p.index
        (x,), = [x for sold, x in look.branches if x[0].troop == i["musketeer"] and not sold]
        self.assertEqual((x.roster[i["musketeer"]], x.elixir, x.charges, x.merged), (0b10, 4 - 3 + 1 + 1, 2, 1))
        self.assertAlmostEqual(x.time, 25 - mt_planner.RESERVE_SECONDS - mt_planner.BUY_SECONDS)
        for sold, (y,) in look.branches:
            for sale in sold:
                self.assertFalse(y.roster[sale.troop] >> sale.level & 1)
                self.assertAlmostEqual(y.time, x.time - len(sold) * mt_planner.SELL_SECONDS)

    def test_a_hidden_card_goes_on_from_every_troop_it_can_be(self):
        obs, st = scene(BOARD, BENCH, SHOP[:2], elixir=9, rnd=5, cap=5)
        obs = dataclasses.replace(obs, shop=(*obs.shop, dataclasses.replace(obs.shop[0], slot=2, troop_id=None, cost=3)))
        look = Script()
        self.p.decide(obs, st, 5, "mystery_shop", (), look)
        many = [x for _, x in look.branches if len(x) > 1]
        self.assertTrue(many)
        want = {t for t, n in enumerate(self.p.names) if n not in SHOP[:2] and not TROOPS[n].quest_unlock}
        self.assertEqual({y.troop for y in many[0]}, want)

    def test_the_network_that_is_not_trusted_leaves_the_hidden_name(self):
        obs, st = scene(BOARD, BENCH, SHOP[:2], elixir=9, rnd=5, cap=5)
        obs = dataclasses.replace(obs, shop=(*obs.shop, dataclasses.replace(obs.shop[0], slot=2, troop_id=None, cost=3)))
        look = Script()
        look.choose = lambda *a: dict(best=[len(x) > 1 for _, x in a[-1]].index(True), values=[0.] * len(a[-1]),
                                      samples=[512] * len(a[-1]), seconds=0)
        self.assertEqual(self.p.decide(obs, st, 5, "mystery_shop", (), look).names[0], HIDDEN)


@unittest.skipUnless(PROGRAM.is_file(), "assets/planner.exe is not built")
class Program(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = mt_planner.load()
        cls.look = Lookahead(cls.p)
        cls.look.seconds = 20.

    @classmethod
    def tearDownClass(cls):
        cls.look.close()

    def setUp(self):
        self.look._last = None
        self.asked = []
        ask = Lookahead._ask

        def spy(look, message, *a):
            answer = ask(look, message, *a)
            self.asked.append((message, answer))
            return answer
        p = patch.object(Lookahead, "_ask", spy)
        p.start()
        self.addCleanup(p.stop)

    def decide(self, *, elixir=9, bench=BENCH, shop=SHOP, board=BOARD, modifier="", time_left=25, change=None):
        obs, st = scene(board, bench, shop, elixir=elixir, rnd=5, cap=5, time_left=time_left)
        if change:
            change(st)
        return self.p.decide(obs, st, 5, modifier, (), self.look)

    def test_it_agrees_with_the_network(self):
        self.assertTrue(self.look.agrees(self.p))
        self.asked.clear()
        self.decide()
        (question, answer), = self.asked
        for option, net in zip(question["options"], answer["net"]):
            x = option[0]
            row = mt_planner.np.zeros((1, self.p.A.shape[0]), mt_planner.np.float32)
            obs, st = scene(BOARD, BENCH, SHOP, elixir=9, rnd=5, cap=5)
            s = dict(self.p.read(obs, st, 5)[2], charges=x["charges"])
            self.p._row(row[0], tuple(x["m"]), s, elixir=x["elixir"], time=x["time"])
            self.assertAlmostEqual(net, float(self.p.values(row)[0]), places=4)

    def test_equal_questions_get_equal_answers(self):
        a = self.decide()
        self.look._last = None
        b = self.decide()
        self.assertEqual((a.slot, a.sales, a.look["value"]), (b.slot, b.sales, b.look["value"]))
        self.assertEqual(self.asked[0][0], self.asked[1][0])

    def test_a_waiting_purchase_is_not_judged_for_every_frame(self):
        self.decide(time_left=25)
        self.decide(time_left=24)
        self.assertEqual(len(self.asked), 1)
        self.decide(time_left=22)
        self.assertEqual(len(self.asked), 2)
        self.decide(time_left=22, elixir=8)
        self.assertEqual(len(self.asked), 3)

    def test_what_it_is_told(self):
        def change(st):
            st.opponent_pool_taken = {"musketeer": 4}
            st.unlocked_quest_troops = {next(t for t in self.p.names if TROOPS[t].quest_unlock)}
        self.decide(change=change, bench=[("knight", 1), ("witch", 1), ("pekka", 1)], shop=("musketeer", "pekka", "bandit"))
        i, q = self.p.index, self.asked[0][0]
        self.assertEqual((q["pool"][i["musketeer"]], q["pool"][i["knight"]], q["pool"][i["witch"]]), (2, 8, 4))
        self.assertEqual((q["cap"], q["room"]), (5, 10))
        locked = {t for t in self.p.names if TROOPS[t].quest_unlock}
        self.assertEqual(len(q["open"]), self.p.nt - len(locked) + 1)
        for option in q["options"]:
            x, = option
            for t, name in enumerate(self.p.names):
                self.assertLessEqual(x["mine"][t], q["pool"][t], name)

    def test_an_item_stays_with_the_unit_that_merges(self):
        board = [((0, 1), "pekka", 1, "dagger"), *BOARD[1:]]
        self.decide(board=board, shop=("pekka", "mega_knight", "bandit"))
        t = self.p.index["pekka"]
        for option in self.asked[0][0]["options"]:
            x, = option
            self.assertEqual(x["keep"][t], 0b10 if x["m"][t] == 0b10 else 0b01)
            self.assertEqual(sum(map(bool, x["keep"])), 1)

    def test_an_item_that_may_come_off(self):
        """With wide sales the unit is for sale, but the item takes time."""
        shop, t = ("pekka", "mega_knight", "bandit"), self.p.index["pekka"]
        for wide in (False, True):
            self.look._last = None
            self.asked.clear()
            obs, st = scene([((0, 1), "pekka", 1, "dagger"), *BOARD[1:]], BENCH, shop, elixir=2, rnd=5, cap=5)
            with patch.multiple(self.look, keep=1000, margin=1e9):
                self.p.decide(obs, st, 5, "", (), self.look, wide)
            left = {x["m"][t]: (x["worn"][t], x["keep"][t]) for x, in self.asked[0][0]["options"]}
            for units, marks in left.items():       # sold, kept, or merged with the one from the shop
                self.assertEqual(marks, (units, 0) if wide else (0, units))
            self.assertEqual(0 in left, wide)

    def test_too_few_rounds_are_no_answer(self):
        self.look.seconds = -1.         # Over before it starts.
        self.addCleanup(setattr, self.look, "seconds", 20.)
        self.assertIsNone(self.decide().look)
        self.assertTrue(self.asked[0][1]["late"])

    def test_every_arena_is_answered(self):
        for modifier in ("", "merge_training", "trade_training", "mystery_shop", "smart_trade", "first_free", "first_choice"):
            with self.subTest(modifier):
                self.look._last = None
                shop = SHOP
                obs, st = scene(BOARD, BENCH, shop, elixir=9, rnd=5, cap=5)
                if modifier == "mystery_shop":
                    obs = dataclasses.replace(obs, shop=(*obs.shop[:2], dataclasses.replace(obs.shop[2], troop_id=None, cost=3)))
                d = self.p.decide(obs, st, 5, modifier, (), self.look)
                self.assertGreater(d.look["samples"], 0)


@unittest.skipUnless(PROGRAM.is_file(), "assets/planner.exe is not built")
class Fallback(unittest.TestCase):
    def setUp(self):
        self.p = mt_planner.load()
        for known in (mt_lookahead._ENGINES, mt_lookahead._FAILED):
            p = patch.dict(known, clear=True)
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(lambda: [e.close() for e in mt_lookahead._ENGINES.values() if e])

    def test_off_by_a_switch_or_without_the_program(self):
        with patch.dict(os.environ, MT_LOOKAHEAD="0"):
            self.assertIsNone(Lookahead.open(self.p))
        with patch.object(mt_lookahead, "PROGRAM", Path("no/such/program.exe")):
            self.assertIsNone(Lookahead.open(self.p))

    def test_other_values_are_refused(self):
        with patch.object(self.p, "values", lambda rows: mt_planner.Planner.values(self.p, rows) + .001):
            self.assertIsNone(Lookahead.open(self.p))

    def test_the_bot_goes_on_when_the_program_dies(self):
        """Dec 24: one late answer switched the lookahead off for the rest of the session."""
        brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
        obs, st = scene(BOARD, BENCH, SHOP, elixir=9, rnd=5, cap=5)

        def plan():
            self.assertIn(brain.choose_action(obs, st).kind, (ActionKind.BUY_SHOP, ActionKind.SELL_BENCH))
            return brain.last_plan["look"]
        with patch.dict(os.environ, MT_LOOKAHEAD="1", MT_BOARD_VALUES="0"), patch("sys.stderr"):
            self.assertIn("with lookahead", brain.enable_match_planner())
            self.assertTrue(plan())
            for n in range(1, mt_lookahead.FAILURES + 1):
                engine = mt_lookahead._ENGINES[self.p]
                engine.close()
                engine._process.wait(5)
                engine._last = None
                self.assertIsNone(plan())           # The network alone, at once.
                self.assertEqual(bool(plan()), n < mt_lookahead.FAILURES)
        self.assertIsNone(mt_lookahead.engine(self.p))

    def test_the_switch_leaves_the_planner_alone(self):
        brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
        with patch.dict(os.environ, MT_LOOKAHEAD="0", MT_BOARD_VALUES="0"):
            text = brain.enable_match_planner()
        self.assertIn("match planner", text)
        self.assertNotIn("lookahead", text)
        self.assertFalse(brain.lookahead)


if __name__ == "__main__":
    unittest.main()
