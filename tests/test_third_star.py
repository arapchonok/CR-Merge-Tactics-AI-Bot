"""From recorded matches: a third star for two to four elixir was passed over."""
import unittest

import mt_planner
from contracts import ActionKind as K
from mt_brain import RoyaleKingBrain
from mt_data import TROOPS
from tests.test_match_planner import scene


class ThirdStar(unittest.TestCase):
    def setUp(self):
        self.p = mt_planner.load()

    def decide(self, board, bench, shop, *, elixir, rnd=5, cap=6, modifier="", first_choice=False, likes=None):
        """`likes`: the network values the purchase of this troop far above everything else."""
        obs, state = scene(board, bench, shop, elixir=elixir, rnd=rnd, cap=cap)
        state.first_choice_available = first_choice
        real = self.p.values
        if likes:
            own = {(t, s) for _, t, s, _ in board} | set(bench)
            col = [self.p.f_units + self.p.index[likes] * 4 + k for k in range(4) if (likes, k + 1) not in own]
            self.p.values = lambda rows: rows[:, col].sum(1)
        try:
            return self.p.decide(obs, state, cap, modifier)
        finally:
            self.p.values = real

    def test_the_skipped_ones(self):
        for name, board, bench, shop, elixir, rnd, cap, want in (
                ("M3 R4", [((0, 1), "mega_knight", 2, None), ((0, 4), "pekka", 1, None),
                                  ((3, 1), "princess", 2, None), ((3, 4), "musketeer", 1, "dagger")],
                 [("stab_goblin", 3), ("princess", 1), ("knight", 1)],
                 ("princess", "firecracker", "golden_knight"), 7, 4, 5, "princess"),
                ("M6 R4", [((0, 1), "pekka", 2, "dagger"), ((3, 1), "firecracker", 2, None),
                                  ((3, 2), "spear_goblin", 2, None), ((3, 3), "princess", 2, None)],
                 [("firecracker", 1), ("pekka", 1)], ("firecracker", "royal_ghost", "musketeer"), 8, 4, 5, "firecracker"),
                ("M6 R5", [((0, 1), "pekka", 2, None), ((0, 2), "archer", 1, None), ((0, 3), "dark_prince", 1, None),
                                  ((2, 0), "musketeer", 1, None), ((3, 3), "princess", 2, None),
                                  ((3, 4), "firecracker", 3, "dagger")],
                 [("firecracker", 2), ("pekka", 1), ("royal_ghost", 1)], ("giant", "royal_ghost", "pekka"), 3, 5, 6, "pekka"),
                ("M11 R6", [((1, 4), "pekka", 3, "dagger"), ((2, 3), "firecracker", 3, None),
                                   ((3, 1), "musketeer", 2, None), ((3, 4), "princess", 1, None)],
                 [("unknown", 1), ("princess", 2)], ("boss_bandit", "princess", "musketeer"), 10, 6, 6, "princess")):
            with self.subTest(name):
                d = self.decide(board, bench, shop, elixir=elixir, rnd=rnd, cap=cap)
                self.assertEqual((d.slot, d.names, d.sales), (shop.index(want), (want,), ()))

    BOARD = [((0, 1), "pekka", 2, None), ((3, 3), "princess", 2, None), ((3, 4), "archer", 2, None)]

    def test_it_beats_whatever_the_network_prefers(self):
        for stars in ([("pekka", 1)], [("pekka", 1), ("pekka", 3)]):               # Three stars, then four.
            with self.subTest(stars=stars):
                d = self.decide(self.BOARD, stars, ("giant", "pekka", "witch"), elixir=9, likes="giant")
                self.assertEqual(d.names, ("pekka",))
                self.assertLess(d.value, 1)
        self.assertEqual(self.decide(self.BOARD, [("knight", 1)], ("giant", "pekka", "witch"), elixir=9,
                                     likes="giant").names, ("giant",))

    def test_a_second_star_or_a_lone_unit_is_no_reason(self):
        for bench in ([("knight", 1)], [("knight", 1), ("pekka", 3)]):
            with self.subTest(bench=bench):
                self.assertEqual(self.decide(self.BOARD, bench, ("knight", "pekka", "witch"), elixir=9,
                                             likes="witch").names, ("witch",))

    def test_with_a_sale_the_network_decides(self):
        d = self.decide(self.BOARD, [("pekka", 1), ("knight", 2)], ("archer", "pekka", "giant"),
                        elixir=TROOPS["pekka"].cost - 1, likes="archer")
        self.assertEqual(d.names[0], "archer")

    def test_of_two_the_network_picks(self):
        for likes in ("pekka", "princess"):
            with self.subTest(likes):
                d = self.decide(self.BOARD, [("pekka", 1), ("princess", 1)], ("princess", "pekka", "giant"), elixir=9,
                                likes=likes)
                self.assertEqual(d.names, (likes,))

    def test_a_two_star_first_choice_needs_only_the_second_star(self):
        ask = lambda first: self.decide(self.BOARD, [("knight", 1)], ("giant", "pekka", "witch"), elixir=9,
                                        modifier="first_choice", first_choice=first, likes="giant").names
        self.assertEqual((ask(True), ask(False)), (("pekka",), ("giant",)))

    def test_the_brain_taps_it(self):
        brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
        brain.purchase_planner = True
        obs, state = scene(self.BOARD, [("pekka", 1)], ("giant", "pekka", "witch"), elixir=9, rnd=5, cap=6)
        a = brain.choose_action(obs, state)
        self.assertEqual((a.kind, a.shop_slot), (K.BUY_SHOP, 1), a)


if __name__ == "__main__":
    unittest.main()
