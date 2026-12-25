"""recordings: weak round-1 picks (Royal Ghost / Stab Goblin / Knight), the player
selling bench junk by hand to roll merges, and the sim's fight clock vs real fights."""

from __future__ import annotations

import unittest

from contracts import (
    ActionKind,
    HexCoord,
    MatchShadowState,
    OpponentSlotReading,
    OwnedUnit,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
)
from mt_brain import BrainTuningConfig, RoyaleKingBrain, _early_strength_table
from mt_rules import SIM_TO_REAL_TIME, fast_win
from tests.test_strategy_rules import _bench_readings, _board_readings


def _brain(**attrs) -> RoyaleKingBrain:
    b = RoyaleKingBrain(tuning=BrainTuningConfig(), load_default_nnue=False, duchess_search=False,
                        merge_v2=True, search_budget_ms=0, econ_v2=True)
    for k, v in attrs.items():
        setattr(b, k, v)
    return b


def _r1(shop):
    state = MatchShadowState(ruler="dagger_duchess", round_number=1, player_hp=10, team_cap=2,
                             board={}, bench=[None] * 5)
    obs = ScreenObservation(
        mode=ScreenMode.DEPLOY, round_number=1, time_left=25, elixir=5, player_hp=10, team_deployed=0,
        team_cap=2, board_slots={}, bench_slots=_bench_readings(state.bench),
        shop=tuple(ShopOffer(i, t, c, True) for i, (t, c) in enumerate(shop)))
    return obs, state


def _bought(brain, shop) -> str:
    act = brain.choose_action(*_r1(shop))
    assert act.kind == ActionKind.BUY_SHOP, act.reason
    return shop[act.shop_slot][0]


class TestEarlyStrength(unittest.TestCase):
    def test_table_ranks_assassins_and_knight_below_pekka_and_mega_knight(self) -> None:
        t = _early_strength_table()
        for weak in ("stab_goblin", "royal_ghost", "knight", "mini_pekka"):
            for strong in ("pekka", "mega_knight", "musketeer", "dark_prince"):
                self.assertLess(t[weak], t[strong], (weak, strong))

    def test_round1_picks_follow_early_strength(self) -> None:
        brain = _brain(early_strength=12.0)
        self.assertEqual(_bought(brain, [("royal_ghost", 3), ("goblin_machine", 4), ("magic_archer", 3)]),
                         "magic_archer")
        self.assertEqual(_bought(brain, [("knight", 2), ("firecracker", 2), ("pekka", 3)]), "pekka")
        self.assertEqual(_bought(brain, [("witch", 4), ("skeleton_king", 5), ("mega_knight", 4)]),
                         "mega_knight")

    def test_off_and_later_rounds_unchanged(self) -> None:
        shop = [("royal_ghost", 3), ("goblin_machine", 4), ("magic_archer", 3)]
        self.assertEqual(_bought(_brain(early_strength=0.0), shop), "royal_ghost")
        brain = _brain(early_strength=12.0)
        obs, state = _r1(shop)
        self.assertEqual(brain._early_strength_adj(obs.shop[0], state, 4, False), 0.0)
        self.assertEqual(brain._early_strength_adj(obs.shop[0], state, 1, True), 0.0)  # merges keep value
        self.assertLess(brain._early_strength_adj(obs.shop[0], state, 1, False), 0.0)


def _force_forecast(brain: RoyaleKingBrain, p: float, loss_hp: float = 2.0) -> None:
    brain._econ_forecast = lambda state, rnd: {"p_win": p, "p_cal": p, "loss_hp": loss_hp}


class TestRollDown(unittest.TestCase):
    """M3 R6: 1 elixir, Boss Bandit 1* and Firecracker 1* idle on the bench, calm forecast; the
    player sold them and rolled Golden Knight 1->2."""

    def _m3_r6(self):
        board = {HexCoord(0, 1): OwnedUnit("pekka", 1), HexCoord(0, 2): OwnedUnit("dark_prince", 2),
                 HexCoord(0, 3): OwnedUnit("golden_knight", 1), HexCoord(3, 0): OwnedUnit("bomber", 3, "dagger"),
                 HexCoord(3, 2): OwnedUnit("archer", 2), HexCoord(3, 4): OwnedUnit("witch", 1)}
        bench = [OwnedUnit("boss_bandit", 1), OwnedUnit("firecracker", 1), None, None, None]
        state = MatchShadowState(ruler="dagger_duchess", round_number=6, player_hp=4, team_cap=6,
                                 board=dict(board), bench=list(bench), scouted_slots_this_round={0})
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY, round_number=6, time_left=20, elixir=1, player_hp=4, team_deployed=6,
            team_cap=6, board_slots=_board_readings(board), bench_slots=_bench_readings(bench),
            shop=(ShopOffer(0, "knight", 2, False), ShopOffer(1, "valkyrie", 3, False),
                  ShopOffer(2, "royal_ghost", 3, False)),
            opponents=(OpponentSlotReading(0, alive=True, hp=9, is_next_opponent=True),
                       OpponentSlotReading(1, is_self=True, alive=True, hp=4),
                       OpponentSlotReading(2, alive=True, hp=8), OpponentSlotReading(3, alive=True, hp=6)))
        return obs, state

    def test_calm_forecast_used_to_idle(self) -> None:
        brain = _brain(roll_down_round=0)
        _force_forecast(brain, 0.9)
        act = brain.choose_action(*self._m3_r6())
        self.assertEqual(act.kind, ActionKind.WAIT, act.reason)

    def test_roll_down_sells_bench_fodder_to_keep_rolling(self) -> None:
        brain = _brain(roll_down_round=5)
        _force_forecast(brain, 0.9)
        act = brain.choose_action(*self._m3_r6())
        self.assertEqual(act.kind, ActionKind.SELL_BENCH, act.reason)
        self.assertIn(act.bench_slot, (0, 1))


class TestFightClock(unittest.TestCase):
    def test_fast_win_uses_real_time(self) -> None:
        self.assertEqual(SIM_TO_REAL_TIME, 1.5)
        self.assertTrue(fast_win(True, 6.5))   # 9.75 real seconds
        self.assertFalse(fast_win(True, 7.0))  # 10.5 real seconds: the sim's average fight
        self.assertFalse(fast_win(False, 1.0))


if __name__ == "__main__":
    unittest.main()
