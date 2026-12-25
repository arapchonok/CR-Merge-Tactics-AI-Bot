"""Purchase planner, learned board values and the league of recorded opponents."""
from __future__ import annotations

import json
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

import mt_brain
import mt_planner
from contracts import (ActionKind, HexCoord, MatchShadowState, OpponentSlotReading, OwnedUnit,
                       ScreenMode, ScreenObservation, ShopOffer, SlotReading)
from mt_actions import EMERGENCY_HIGH_STAR_SALE
from mt_brain import RoyaleKingBrain, use_board_values
from mt_data import TROOPS
from mt_field_env import FieldLobbyEnv, field_sessions, load_field, split_sessions
from mt_league_env import FourPlayerLobbyEnv

ROOT = Path(__file__).resolve().parents[1]


def scene(board, bench=(), shop=(), *, elixir=5, rnd=4, time_left=25, hp=10, cap=None):
    cap = cap or min(6, rnd + 1)
    units = {HexCoord(*c): OwnedUnit(t, s, i) for c, t, s, i in board}
    slots = [OwnedUnit(*b) if b else None for b in (*bench, *[None] * (5 - len(bench)))]
    state = MatchShadowState(ruler="dagger_duchess", round_number=rnd, player_hp=hp, team_cap=cap,
                             board=units, bench=slots)
    see = lambda u: SlotReading(occupied=True, stars=u.stars, troop_id=u.troop_id,
                                has_item=bool(u.item_id)) if u else SlotReading()
    obs = ScreenObservation(
        mode=ScreenMode.DEPLOY, round_number=rnd, time_left=time_left, elixir=elixir, player_hp=hp,
        team_cap=cap, team_deployed=len(units), bench_slots=tuple(map(see, slots)),
        board_slots={h: see(u) for h, u in units.items()},
        shop=tuple(ShopOffer(slot=i, troop_id=t, cost=TROOPS[t].cost, affordable=TROOPS[t].cost <= elixir)
                   for i, t in enumerate(shop)),
        opponents=tuple(OpponentSlotReading(slot=i, hp=8) for i in range(1, 4)))
    return obs, state


class PlannerRules(unittest.TestCase):
    def setUp(self):
        self.p = mt_planner.load()
        self.assertIsNotNone(self.p)

    def roster(self, *units):
        r = (0,) * self.p.nt
        for t, s in units:
            r, _ = self.p.add(r, self.p.index[t], s - 1)
        return r

    def test_equal_units_merge_in_a_chain(self):
        k = self.p.index["knight"]
        r, merges = self.p.add(self.roster(("knight", 1), ("knight", 2)), k)
        self.assertEqual((r[k], merges), (0b100, 2))

    def test_refund_is_the_paid_cost_minus_one(self):
        p = self.p
        self.assertEqual([p.refund(p.index["knight"], s) for s in range(4)], [1, 3, 7, 15])
        self.assertEqual([p.refund(p.index["spear_goblin"], s) for s in range(3)], [2, 5, 11])

    def test_team_matches_exhaustive_search(self):
        import itertools
        rng = np.random.default_rng(3)
        for _ in range(25):
            own = rng.choice(self.p.nt, 9, replace=False)
            r = self.roster(*((self.p.names[t], int(rng.integers(1, 4))) for t in own))
            value, team = self.p.team(r, 5)
            best = max(self.p.strength([(t, r[t].bit_length() - 1) for t in c])
                       for c in itertools.combinations([int(t) for t in own], 5))
            self.assertAlmostEqual(value, best, places=3)
            self.assertEqual(len(team), 5)

    def test_network_agrees_with_the_trainer(self):
        rows = json.loads((ROOT / "tests/fixtures/planner_parity.json").read_text(encoding="utf8"))
        self.assertGreater(len(rows), 50)
        for x in rows:
            s = dict(round=x["Round"], hp=x["HP"][0], rivals=sorted(x["HP"][1:], reverse=True), fast=x["Fast"],
                     cap=x["Cap"], extra=x["Extra"], steady=x["Steady"], charges=x["MergeCharges"], bonus=x["Bonus"])
            row = np.zeros(self.p.A.shape[0], np.float32)
            self.p._row(row, tuple(x["R"]["M"]), s, elixir=x["Elixir"], time=None if x["Stop"] else x["Time"],
                        shop=[t for t in x["Shop"] if t >= 0])
            self.assertAlmostEqual(float(self.p.values(row[None])[0]), x["Value"], delta=.01)

    def test_costs_follow_the_game_data(self):
        self.assertEqual(dict(zip(self.p.names, self.p.cost)), {t: TROOPS[t].cost for t in self.p.names})


class PlannerDecisions(unittest.TestCase):
    BOARD = [((0, 1), "knight", 2, None), ((0, 2), "pekka", 2, "dagger"), ((3, 1), "archer", 2, None),
             ((3, 3), "bomber", 1, None), ((0, 3), "giant", 1, None)]

    def setUp(self):
        self.p = mt_planner.load()
        self.brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
        self.brain.purchase_planner = True

    def test_takes_an_affordable_merge(self):
        obs, state = scene(self.BOARD, shop=("giant", "stab_goblin", "barbarian"))
        a = self.brain.choose_action(obs, state)
        self.assertEqual((a.kind, a.shop_slot), (ActionKind.BUY_SHOP, 0))

    def test_never_buys_what_it_cannot_pay_for(self):
        obs, state = scene(self.BOARD, shop=("archer_queen", "giant", "witch"), elixir=0)
        d = self.p.decide(obs, state, 5)
        self.assertIsNone(d.slot)

    def test_no_purchase_without_time(self):
        obs, state = scene(self.BOARD, shop=("giant", "pekka", "archer"), time_left=5)
        self.assertIsNone(self.p.decide(obs, state, 5).slot)

    def test_sales_only_touch_confirmed_units_without_items(self):
        bench = (("knight", 1), ("witch", 1), ("musketeer", 1), ("princess", 1), ("valkyrie", 1, "maidens_shield"))
        obs, state = scene(self.BOARD, bench, ("golden_knight", "archer_queen", "boss_bandit"), elixir=4)
        blurred = list(obs.bench_slots)
        blurred[1] = SlotReading(occupied=True, stars=None, troop_id="unknown")
        import dataclasses
        obs = dataclasses.replace(obs, bench_slots=tuple(blurred))
        seen = []
        values = self.p.values
        self.p.values = lambda rows: np.arange(len(rows), dtype=float) * (seen.append(len(rows)) or 1)
        try:
            d = self.p.decide(obs, state, 5)
        finally:
            self.p.values = values
        self.assertIsNotNone(d.slot)
        for x in d.sales:
            self.assertNotIn(x.bench_slot, (1, 4))
            self.assertIsNotNone(x.bench_slot)       # the bench is full: a fielded unit cannot leave

    def test_high_star_sale_uses_the_guarded_path(self):
        from mt_planner import Decision, Sale
        bench = (("knight", 3),)
        obs, state = scene(self.BOARD[1:], bench, ("archer_queen", "witch", "giant"), elixir=0)
        t = self.p.index["knight"]
        decide = self.p.decide
        self.p.decide = lambda *a: Decision(0, (Sale(t, 2, 0),), 1., 0., ("archer_queen", "knight"))
        try:
            a = self.brain.choose_action(obs, state)
        finally:
            self.p.decide = decide
        self.assertEqual((a.kind, a.bench_slot), (ActionKind.SELL_BENCH, 0))
        self.assertTrue(a.reason.startswith(EMERGENCY_HIGH_STAR_SALE))

    def test_unread_unit_keeps_its_place_and_the_plan_goes_on(self):
        board = [*self.BOARD[:3], ((0, 3), "giant", 1, None), ((3, 3), "unknown", 1, None)]
        obs, state = scene(board, (("mega_knight", 2),), ("giant", "stab_goblin", "barbarian"))
        _, where, seen = self.p.read(obs, state, 5)
        self.assertEqual((seen["cap"], seen["opaque_board"], len(where)), (4, 1, 5))
        self.assertEqual(self.p.decide(obs, state, 5).slot, 0)
        obs, state = scene(board, (("mega_knight", 2),), elixir=0)
        a = self.brain.choose_action(obs, state)
        self.assertEqual(a.kind, ActionKind.BENCH_TO_BOARD)
        self.assertNotEqual(a.target_hex, HexCoord(3, 3))

    def test_unmerged_twin_is_not_sold_or_counted_twice(self):
        obs, state = scene(self.BOARD, (("giant", 1),), ("archer_queen", "witch", "golden_knight"), elixir=0)
        roster, _, seen = self.p.read(obs, state, 5)
        self.assertEqual((roster[self.p.index["giant"]], seen["opaque"]), (1, 1))
        self.assertNotIn(0, [x.bench_slot for x in self.p.decide(obs, state, 5).sales])

    def test_unread_elixir_buys_nothing(self):
        import dataclasses
        obs, state = scene(self.BOARD, shop=("giant", "stab_goblin", "barbarian"))
        a = self.brain.choose_action(dataclasses.replace(obs, elixir=None), state)
        self.assertNotIn(a.kind, (ActionKind.BUY_SHOP, ActionKind.SELL_BENCH))

    def test_stronger_bench_unit_replaces_the_weakest(self):
        board = [((0, 1), "stab_goblin", 1, None), *self.BOARD[1:]]
        obs, state = scene(board, (("mega_knight", 2),), elixir=0)
        a = self.brain.choose_action(obs, state)
        self.assertEqual((a.kind, a.bench_slot, a.target_hex), (ActionKind.BENCH_TO_BOARD, 0, HexCoord(0, 1)))

    def test_no_shopping_during_the_fight(self):
        import dataclasses
        obs, state = scene(self.BOARD, shop=("giant", "pekka", "archer"))
        a = self.brain.choose_action(dataclasses.replace(obs, mode=ScreenMode.BATTLE), state)
        self.assertNotIn(a.kind, (ActionKind.BUY_SHOP, ActionKind.SELL_BENCH))

    def test_other_rulers_keep_their_rules(self):
        obs, state = scene(self.BOARD, shop=("giant", "stab_goblin", "barbarian"))
        state.ruler = "royale_king"
        self.brain.choose_action(obs, state)
        self.assertIsNone(self.brain.last_plan)


class BoardValues(unittest.TestCase):
    def tearDown(self):
        use_board_values(False)

    def test_switch_changes_and_restores_the_evaluator(self):
        brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
        board = {HexCoord(0, 2): OwnedUnit("mega_knight", 2), HexCoord(3, 2): OwnedUnit("archer", 1)}
        weak = {HexCoord(0, 2): OwnedUnit("knight", 3), HexCoord(3, 2): OwnedUnit("archer", 1)}
        before = brain.evaluate_board(board), brain.evaluate_board(weak)
        self.assertLess(*before)                    # stars outweigh the card in the old table
        self.assertTrue(use_board_values(True))
        self.assertGreater(brain.evaluate_board(board), brain.evaluate_board(weak))
        use_board_values(False)
        self.assertEqual(before, (brain.evaluate_board(board), brain.evaluate_board(weak)))

    def test_every_troop_gains_from_stars(self):
        raw = json.loads(mt_brain.BOARD_VALUES_PATH.read_text(encoding="utf8"))
        self.assertEqual(set(raw["units"]), set(TROOPS))
        for v in raw["units"].values():
            self.assertTrue(0 < v[0] < v[1] < v[2] < v[3], v)


class FieldLeague(unittest.TestCase):
    def play(self, seed=11, **kw):
        brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
        brain.purchase_planner = True
        env = FieldLobbyEnv(brain, seat=1, seed=seed, max_rounds=4, **kw)
        return env, env.run_match()

    def test_same_seed_same_match(self):
        self.assertEqual(self.play()[1].seat_stats, self.play()[1].seat_stats)

    def test_splits_share_no_session(self):
        dev, check = split_sessions()
        self.assertFalse(dev & check)
        self.assertEqual(dev | check, set(field_sessions()))

    def test_sealed_session_is_not_a_rival(self):
        self.assertNotIn("session_rec23", field_sessions())
        self.assertFalse(any("rec23" in r["session"] for r in load_field()["rows"]))

    def test_shared_pool_never_goes_negative(self):
        env, _ = self.play(seed=5)
        self.assertGreaterEqual(min(env.pool.values()), 0)

    def test_our_purchases_do_not_change_the_rivals(self):
        def boards(planner):
            seen = {}

            class Env(FieldLobbyEnv):
                def _prepare_round(self, rnd):
                    super()._prepare_round(rnd)
                    for rt in self.seats:
                        if rt.seat != self.hero and rt.alive:
                            seen[rnd, rt.seat] = sorted((c.row, c.col, u.troop_id, u.stars)
                                                        for c, u in rt.state.board.items())
            brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
            brain.purchase_planner = planner
            Env(brain, seat=0, seed=21, max_rounds=3).run_match()
            return seen
        a, b = boards(True), boards(False)
        common = a.keys() & b.keys()
        self.assertGreater(len(common), 6)
        self.assertTrue(all(a[k] == b[k] for k in common))

    def test_base_league_hooks_do_nothing(self):
        env = FourPlayerLobbyEnv([RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)] * 4,
                                 rulers=("dagger_duchess",) * 4, seed=1)
        rt = env.seats[0]
        self.assertFalse(env._wait_continues(rt))
        self.assertTrue(env._action_lands(rt, None))
        self.assertGreater(env._deploy_time_left(rt, 0), 0)


if __name__ == "__main__":
    unittest.main()
