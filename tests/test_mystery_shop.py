"""Mystery Shop: the right-most card costs 3 and lies face down. Until Dec 24 the planner skipped it."""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import mt_brain
import mt_planner
from contracts import ActionKind as K, BotAction, HexCoord as H, ScreenMode, ShopOffer, SlotReading
from mt_brain import RoyaleKingBrain, use_board_values
from mt_data import TROOPS
from mt_vision import ScreenReader
from tests.test_board_tracking import frame, memory, names, screen
from tests.test_match_planner import scene

MOD = "mystery_shop"
FACE_DOWN = ShopOffer(slot=2, troop_id="unknown", cost=3, affordable=True)
BOARD = [((0, 1), "knight", 2, None), ((0, 2), "pekka", 2, "dagger"), ((3, 1), "archer", 2, None),
         ((3, 3), "bomber", 1, None), ((0, 3), "giant", 1, None)]


def shop(*known, hidden=FACE_DOWN, elixir=5):
    cards = [ShopOffer(slot=i, troop_id=t, cost=TROOPS[t].cost, affordable=TROOPS[t].cost <= elixir)
             for i, t in enumerate(known)]
    return (*cards, replace(hidden, affordable=elixir >= 3))


class Reading(unittest.TestCase):
    def test_the_card_is_an_unknown_troop_for_three_elixir(self):
        reader = ScreenReader()
        for name, known, bright in (("hidden_card.jpg", ["witch", "boss_bandit"], True),
                                    ("hidden_card_dim.jpg", ["stab_goblin", "dark_prince"], False)):
            with self.subTest(name):
                reader.reset_match_cache()
                obs = reader.read(frame(name, 930))
                self.assertEqual([o.troop_id for o in obs.shop], [*known, "unknown"])
                self.assertEqual((obs.shop[2].cost, obs.shop[2].affordable), (3, bright))
                self.assertEqual(obs.arena_modifier, MOD)


class Choice(unittest.TestCase):
    def setUp(self):
        self.p = mt_planner.load()

    def decide(self, cards, *, elixir=5, modifier=MOD, bench=(), board=BOARD, cap=5, unlocked=(), rnd=4, values=None):
        obs, state = scene(board, bench, elixir=elixir, rnd=rnd, cap=cap)
        state.unlocked_quest_troops.update(unlocked)
        seen = []
        real = self.p.values
        self.p.values = lambda rows: seen.append(rows.copy()) or (real(rows) if values is None else values(rows))
        try:
            return self.p.decide(replace(obs, shop=cards), state, cap, modifier), seen[0]
        finally:
            self.p.values = real

    def test_it_counts_as_the_mean_of_what_it_can_be(self):
        # Two cards out of reach and nothing to sell: stop or take the hidden card.
        board = [(c, t, s, "maidens_shield") for c, t, s, _ in BOARD]
        d, rows = self.decide(shop("archer_queen", "golden_knight", elixir=3), elixir=3, board=board)
        possible = [t for t, n in enumerate(self.p.names) if not TROOPS[n].quest_unlock
                    and n not in ("archer_queen", "golden_knight")]
        self.assertEqual(len(rows), 2 * len(possible))
        v = self.p.values(rows)
        self.assertAlmostEqual(d.stop_value, float(v[:len(possible)].mean()), places=5)
        bought = rows[len(possible):]
        units = bought[:, self.p.f_units:self.p.f_elixir].reshape(len(possible), self.p.nt, 4)
        elixir = bought[:, self.p.f_elixir:self.p.f_time].argmax(1)
        for t, u, e in zip(possible, units, elixir):
            own = {"knight": 2, "pekka": 2, "archer": 2, "bomber": 1, "giant": 1}.get(self.p.names[t])
            merged = own == 1
            self.assertEqual(int(u[t].argmax()) if own != 2 else int(u[t].sum()), 1 if merged else 0 if own is None else 2)
            self.assertEqual(e, 1 if merged else 0)                  # 3 paid, a merge gives one back.
        self.assertEqual((d.slot, d.names), (2, (mt_planner.HIDDEN,)))
        self.assertAlmostEqual(d.value, float(v[len(possible):].mean()), places=5)

    def test_only_unlocked_quest_troops_can_come_out(self):
        locked = [n for n in self.p.names if TROOPS[n].quest_unlock]
        self.assertTrue(locked)
        a = self.decide(shop("archer_queen", "golden_knight", elixir=3), elixir=3)[1]
        b = self.decide(shop("archer_queen", "golden_knight", elixir=3), elixir=3, unlocked=locked[:1])[1]
        self.assertGreater(len(b), len(a))

    def test_no_card_is_guessed_elsewhere(self):
        cards = shop("archer_queen", "golden_knight", elixir=3)
        for name, given, modifier in (
                ("another arena", cards, "orb_galore"),
                ("cost unread", (*cards[:2], replace(FACE_DOWN, cost=None)), MOD),
                ("the shop is turning", (ShopOffer(0, "unknown", None), ShopOffer(1, "unknown", None), FACE_DOWN), MOD),
                ("another slot", (replace(FACE_DOWN, slot=0), *cards[1:2], ShopOffer(2)), MOD)):
            with self.subTest(name):
                d, _ = self.decide(given, elixir=3, modifier=modifier)
                self.assertFalse(d.slot is not None and given[d.slot].troop_id == "unknown", d)

    def test_a_full_bench_needs_a_sale_from_the_bench(self):
        bench = (("witch", 1), ("musketeer", 1), ("princess", 1), ("valkyrie", 1), ("firecracker", 1))
        slots = lambda rows: rows[:, self.p.f_space:].argmax(1)
        d, rows = self.decide(shop("archer_queen", "golden_knight", elixir=3), elixir=3, bench=bench)
        self.assertLessEqual(int(slots(rows).max()), 10)
        if d.slot == 2:
            self.assertTrue(d.sales and all(x.bench_slot is not None for x in d.sales))

    def test_the_brain_taps_the_third_card(self):
        self.addCleanup(use_board_values, mt_brain._BOARD_VALUES is not None)
        brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
        brain.purchase_planner = True
        board = [(c, t, s, "maidens_shield") for c, t, s, _ in BOARD]
        obs, state = scene(board, elixir=3, rnd=4, cap=5)
        state.arena_modifier = MOD
        a = brain.choose_action(replace(obs, shop=shop("archer_queen", "golden_knight", elixir=3), arena_modifier=MOD), state)
        self.assertEqual((a.kind, a.shop_slot), (K.BUY_SHOP, 2), a)


class Naming(unittest.TestCase):
    """The purchase is booked without a name and gets one from the next frames."""

    def buy(self, board, bench=(), cap=6, visible=("pekka", "giant")):
        t = memory(board, bench)
        t.state.arena_modifier, t.state.team_cap = MOD, cap
        before = replace(screen(board, bench), shop=shop(*visible), elixir=5, team_cap=cap, arena_modifier=MOD)
        t.reconcile(before)
        t.record_action(BotAction(K.BUY_SHOP, shop_slot=2), before)
        return t

    def look(self, t, board, bench=(), times=2, elixir=2, visible=("witch", "bandit")):
        obs = replace(screen(board, bench), shop=shop(*visible, elixir=elixir), elixir=elixir,
                      team_cap=t.state.team_cap, arena_modifier=MOD)
        for _ in range(times):
            t.reconcile(obs)
        return names(t)

    def test_below_the_cap_it_lands_on_the_board(self):
        t = self.buy({(0, 2): ("knight", 1)}, cap=3)
        self.assertEqual(self.look(t, {(0, 2): ("knight", 1), (3, 2): ("dart_goblin", 1)}),
                         ({(0, 2): ("knight", 1), (3, 2): ("dart_goblin", 1)}, [None] * 5))
        self.assertIsNone(t._hidden_buy)

    def test_at_the_cap_it_lands_on_the_bench(self):
        t = self.buy({(0, 2): ("knight", 1)}, [("archer", 1)], cap=1)
        seen = self.look(t, {(0, 2): ("knight", 1)}, [("archer", 1), ("mega_knight", 1)])
        self.assertEqual(seen[1], [("archer", 1), ("mega_knight", 1), None, None, None])
        self.assertTrue(t._bench_buy_locked[1])

    def test_a_third_copy_climbs_to_three_stars(self):
        board = {(0, 2): ("knight", 2), (3, 2): ("archer", 1)}
        t = self.buy(board, [("knight", 1)], cap=2)
        t.state.merge_elixir_charges = 5
        self.assertEqual(self.look(t, {(0, 2): ("knight", 3), (3, 2): ("archer", 1)}),
                         ({(0, 2): ("knight", 3), (3, 2): ("archer", 1)}, [None] * 5))
        self.assertEqual(t.state.merge_elixir_charges, 3)          # Two merges.

    def test_one_frame_is_not_enough(self):
        t = self.buy({(0, 2): ("knight", 1)}, cap=1)
        self.look(t, {(0, 2): ("knight", 1)}, [("archer", 1)], times=1)
        self.assertEqual(names(t)[1][0], ("unknown", 1))
        self.assertEqual(self.look(t, {(0, 2): ("knight", 1)}, [("firecracker", 1)])[1][0], ("firecracker", 1))

    def test_an_unreadable_unit_is_not_named_after_a_visible_card(self):
        t = self.buy({(0, 2): ("knight", 1)}, cap=1)                # P.E.K.K.A. lay beside it for the same price.
        self.assertEqual(self.look(t, {(0, 2): ("knight", 1)}, [(None, 1)], times=4)[1][0], ("unknown", 1))
        self.assertEqual(self.look(t, {(0, 2): ("knight", 1)}, [("bomber", 1)], times=3)[1][0], ("bomber", 1))


class LiveLoop(unittest.TestCase):
    def match(self, seed, rounds):
        import tools.live_league as league
        from mt_field_env import split_sessions
        from tools.ab_field import make_brain
        self.addCleanup(use_board_values, mt_brain._BOARD_VALUES is not None)
        use_board_values(True, 170)
        return league.LiveLobbyEnv(make_brain(dict(values=170, purchase_planner=1, planner_quests=1)), seat=seed // 20 % 4,
                                   seed=seed, sessions=split_sessions()[0], arena_modifier=MOD, max_rounds=rounds)

    def test_a_second_look_at_the_rival_does_not_end_the_turn(self):
        env, asked = self.match(99_720_020, 1), []
        table = env.table

        def script(obs, state):
            table.round, table.deadline = obs.round_number, table.clock + 24
            asked.append(obs.round_number)
            rival = next(o.slot for o in obs.opponents if not o.is_self)
            return BotAction(K.SCOUT_OPPONENT, opponent_slot=rival) if len(asked) < 3 else BotAction(K.WAIT)

        table.choose_action = script
        env.run_match()
        self.assertEqual(asked, [1, 1, 1])

    def test_a_match_with_hidden_cards(self):
        env = self.match(99_700_000, 4)
        taken, act = [], env.table._act
        env.table._act = lambda a: (taken.append(a.shop_slot) if a.kind == K.BUY_SHOP else None, act(a))[1]
        env.run_match()
        self.assertGreater(taken.count(2), 3)
        self.assertGreater(len(taken) - taken.count(2), 3)
        self.assertFalse([r["differs"] for r in env.table.log if "differs" in r])
        self.assertTrue(all("board_known" in r for r in env.table.log))


if __name__ == "__main__":
    unittest.main()
