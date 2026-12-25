"""recordings (14 matches): shops of 4/5-cost cards froze elixir for whole rounds,
a Stab Goblin 3* sat unsold on the bench at 2 HP, and the Pandora's Bench loader dragged phantom units."""

from __future__ import annotations

import unittest
from dataclasses import replace

from contracts import (
    ActionKind,
    BotAction,
    HexCoord,
    MatchShadowState,
    OpponentSlotReading,
    OwnedUnit,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
from mt_actions import EMERGENCY_HIGH_STAR_SALE, emergency_sale_evidence
from mt_brain import BrainTuningConfig, RoyaleKingBrain
from tests.test_strategy_rules import _bench_readings, _board_readings


def _brain(*, stall: bool = True) -> RoyaleKingBrain:
    b = RoyaleKingBrain(tuning=BrainTuningConfig(), load_default_nnue=False, duchess_search=False,
                        merge_v2=True, search_budget_ms=0, econ_v2=True)
    b.stall_cycle = stall
    return b


def _force_forecast(brain: RoyaleKingBrain, p: float, loss_hp: float = 3.0) -> None:
    brain._econ_forecast = lambda state, rnd: {"p_win": p, "p_cal": p, "loss_hp": loss_hp}


def _scene(board, bench, *, rnd, hp, elixir, cap, shop, opponents=None):
    state = MatchShadowState(ruler="dagger_duchess", round_number=rnd, player_hp=hp, team_cap=cap,
                             board=dict(board), bench=list(bench), scouted_slots_this_round={0})
    obs = ScreenObservation(
        mode=ScreenMode.DEPLOY, round_number=rnd, time_left=20, elixir=elixir, player_hp=hp,
        team_deployed=len(board), team_cap=cap, board_slots=_board_readings(board),
        bench_slots=_bench_readings(bench), shop=shop,
        opponents=opponents or (OpponentSlotReading(0, alive=True, hp=9, is_next_opponent=True),
                                OpponentSlotReading(1, is_self=True, alive=True, hp=hp),
                                OpponentSlotReading(2, alive=True, hp=8),
                                OpponentSlotReading(3, alive=True, hp=7)),
    )
    return obs, state


EXPENSIVE_SHOP = (ShopOffer(0, "golden_knight", 5, True), ShopOffer(1, "goblin_machine", 4, True),
                  ShopOffer(2, "giant", 4, True))


class TestStallCycling(unittest.TestCase):
    """M0 R2: 6 elixir, full 3/3 board, empty bench, shop 5/4/4 -> the bot waited the whole round."""

    def _m0_r2(self, elixir=6):
        board = {HexCoord(0, 1): OwnedUnit("pekka", 1), HexCoord(3, 2): OwnedUnit("archer", 1, "dagger"),
                 HexCoord(3, 3): OwnedUnit("firecracker", 1)}
        return _scene(board, [None] * 5, rnd=2, hp=10, elixir=elixir, cap=3, shop=EXPENSIVE_SHOP)

    def test_rolls_through_a_4_cost_card_in_round_2(self) -> None:
        obs, state = self._m0_r2()
        brain = _brain(stall=True)
        _force_forecast(brain, 0.8)
        act = brain.choose_action(obs, state)
        self.assertEqual(act.kind, ActionKind.BUY_SHOP, act.reason)
        self.assertEqual(obs.shop[act.shop_slot].cost, 4, act.reason)

    def test_old_rule_froze_the_elixir(self) -> None:
        obs, state = self._m0_r2()
        brain = _brain(stall=False)
        _force_forecast(brain, 0.8)
        act = brain.choose_action(obs, state)
        self.assertNotEqual(act.kind, ActionKind.BUY_SHOP, act.reason)

    def test_keeps_a_round_2_reserve(self) -> None:
        obs, state = self._m0_r2(elixir=4)
        brain = _brain(stall=True)
        _force_forecast(brain, 0.8)
        act = brain.choose_action(obs, state)
        self.assertNotIn("Cycling shop", act.reason or "")


FINAL_DUEL = (OpponentSlotReading(0, alive=True, hp=6, is_next_opponent=True),
              OpponentSlotReading(1, is_self=True, alive=True, hp=2),
              OpponentSlotReading(2, alive=False, hp=0),
              OpponentSlotReading(3, alive=False, hp=0))
STRONG_BOARD = {
    HexCoord(0, 1): OwnedUnit("pekka", 3),
    HexCoord(0, 2): OwnedUnit("mega_knight", 2),  # live M1 R9: the roll target
    HexCoord(0, 3): OwnedUnit("dark_prince", 4),
    HexCoord(3, 1): OwnedUnit("musketeer", 3),
    HexCoord(3, 2): OwnedUnit("dart_goblin", 3, "dagger"),
    HexCoord(3, 3): OwnedUnit("spear_goblin", 4),
}
COSTLY_SHOP = (ShopOffer(0, "valkyrie", 3, False), ShopOffer(1, "witch", 4, False),
               ShopOffer(2, "boss_bandit", 5, False))


class TestEmergencyHighStarSale(unittest.TestCase):
    """M1 R9: Stab Goblin 3* off the board, 2 HP in the final duel, 1 elixir, nothing affordable."""

    def _m1_r9(self, *, hp=2, item=None, opponents=FINAL_DUEL):
        bench = [None, OwnedUnit("stab_goblin", 3, item), None, None, None]
        return _scene(STRONG_BOARD, bench, rnd=9, hp=hp, elixir=1, cap=6, shop=COSTLY_SHOP,
                      opponents=opponents)

    @staticmethod
    def _evaluated(obs):
        return [(o, 0.0, False, o.cost, False, 0.0, 0.0, 0, 1) for o in obs.shop]

    def test_sells_offboard_3star_when_the_run_is_on_the_line(self) -> None:
        obs, state = self._m1_r9()
        brain = _brain()
        brain.last_econ = {"round": 9, "urgency": 0.9}
        act = brain._econ_desperate_2star_refuel(obs, state, [], set(), self._evaluated(obs),
                                                 elixir=1, must_improve="critical HP")
        self.assertIsNotNone(act)
        self.assertEqual(act.kind, ActionKind.SELL_BENCH, act.reason)
        self.assertEqual(act.bench_slot, 1)
        self.assertTrue(act.reason.startswith(EMERGENCY_HIGH_STAR_SALE), act.reason)
        self.assertIn("(+7)", act.reason)  # Stab Goblin 3* refund

    def test_full_decision_loop_sells_once_the_board_is_placed(self) -> None:
        # A 3* that beats a board unit is deployed instead (Stab Goblin 3* > Mega Knight 2*), so the
        # loop uses a 3* the best team leaves out: Spear Goblin 3* next to the board's 4*.
        obs, state = self._m1_r9()
        state.bench[1] = OwnedUnit("spear_goblin", 3)
        obs = replace(obs, bench_slots=_bench_readings(state.bench))
        brain = _brain()
        _force_forecast(brain, 0.2, loss_hp=5.0)
        for _ in range(8):
            act = brain.choose_action(obs, state)
            if act.kind != ActionKind.MOVE_ON_BOARD:
                break
            unit = state.board.pop(act.source_hex)
            state.board[act.target_hex] = unit
            obs = replace(obs, board_slots=_board_readings(state.board))
        self.assertEqual(act.kind, ActionKind.SELL_BENCH, act.reason)
        self.assertEqual(act.bench_slot, 1)

    def test_not_in_the_best_team_only(self) -> None:
        obs, state = self._m1_r9()
        brain = _brain()
        brain.last_econ = {"round": 9, "urgency": 0.9}
        self.assertIsNone(brain._econ_desperate_2star_refuel(
            obs, state, [], {id(state.bench[1])}, self._evaluated(obs), elixir=1, must_improve="critical HP"))
        self.assertIsNone(brain._econ_desperate_2star_refuel(
            obs, state, [], set(), self._evaluated(obs), elixir=3, must_improve="critical HP"))  # affordable

    def test_never_when_safe(self) -> None:
        safe_opps = (OpponentSlotReading(0, alive=True, hp=6, is_next_opponent=True),
                     OpponentSlotReading(1, is_self=True, alive=True, hp=9),
                     OpponentSlotReading(2, alive=True, hp=8),
                     OpponentSlotReading(3, alive=True, hp=7))
        obs, state = self._m1_r9(hp=9, opponents=safe_opps)
        brain = _brain()
        _force_forecast(brain, 0.9, loss_hp=2.0)
        act = brain.choose_action(obs, state)
        self.assertNotEqual(act.kind, ActionKind.SELL_BENCH, act.reason)

    def test_never_an_item_carrier(self) -> None:
        obs, state = self._m1_r9(item="superstar_emblem")
        brain = _brain()
        _force_forecast(brain, 0.2, loss_hp=5.0)
        act = brain.choose_action(obs, state)
        self.assertNotEqual(act.kind, ActionKind.SELL_BENCH, act.reason)

    def test_invariant_still_blocks_unmarked_high_star_sales(self) -> None:
        obs, state = self._m1_r9()
        brain = _brain()
        plain = BotAction(ActionKind.SELL_BENCH, "Proactive bench cleanup", bench_slot=1)
        self.assertEqual(brain._enforce_action_safety_invariants(plain, obs, state).kind, ActionKind.WAIT)
        marked = replace(plain, reason=f"{EMERGENCY_HIGH_STAR_SALE}: off-board stab_goblin 3*")
        self.assertEqual(brain._enforce_action_safety_invariants(marked, obs, state).kind, ActionKind.SELL_BENCH)

    def test_evidence_needs_stars_on_screen_and_no_item(self) -> None:
        obs, state = self._m1_r9()
        reason = f"{EMERGENCY_HIGH_STAR_SALE}: x"
        self.assertTrue(emergency_sale_evidence(state, obs, 1, reason))
        self.assertFalse(emergency_sale_evidence(state, obs, 1, "Desperate refuel"))
        unread = list(obs.bench_slots)
        unread[1] = SlotReading(occupied=True, stars=None)
        self.assertFalse(emergency_sale_evidence(state, replace(obs, bench_slots=tuple(unread)), 1, reason))
        with_item = list(obs.bench_slots)
        with_item[1] = replace(with_item[1], has_item=True)
        self.assertFalse(emergency_sale_evidence(state, replace(obs, bench_slots=tuple(with_item)), 1, reason))
        two_star = list(state.bench)
        two_star[1] = OwnedUnit("stab_goblin", 2)
        self.assertFalse(emergency_sale_evidence(replace(state, bench=two_star), obs, 1, reason))


if __name__ == "__main__":
    unittest.main()
