"""Stage 1 economy (econ v2): forecast-driven "must improve", rolling on any affordable card,
desperate sale of off-board 2* (recordings)."""

from __future__ import annotations

import unittest
from dataclasses import replace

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
from mt_brain import BrainTuningConfig, RoyaleKingBrain
from tests.test_strategy_rules import _bench_readings, _board_readings


def _brain(v2: bool) -> RoyaleKingBrain:
    return RoyaleKingBrain(tuning=BrainTuningConfig(), load_default_nnue=False, duchess_search=False,
                           merge_v2=True, search_budget_ms=0, econ_v2=v2)


BOARD = {
    HexCoord(0, 0): OwnedUnit("knight", 2),
    HexCoord(0, 1): OwnedUnit("pekka", 2, "dagger"),
    HexCoord(0, 2): OwnedUnit("giant", 1),
    HexCoord(0, 3): OwnedUnit("mini_pekka", 2),
    HexCoord(0, 4): OwnedUnit("dark_prince", 2),
    HexCoord(3, 0): OwnedUnit("archer", 2),
}


def _scene(*, rnd=6, hp=8, elixir=4, bench=None, shop=None, opponents=None):
    bench = list(bench if bench is not None else [OwnedUnit("bomber", 1), None, None, None, None])
    state = MatchShadowState(ruler="dagger_duchess", round_number=rnd, player_hp=hp, team_cap=6,
                             board=dict(BOARD), bench=bench, scouted_slots_this_round={0})
    obs = ScreenObservation(
        mode=ScreenMode.DEPLOY, round_number=rnd, time_left=20, elixir=elixir, player_hp=hp,
        team_deployed=6, team_cap=6, board_slots=_board_readings(BOARD), bench_slots=_bench_readings(bench),
        shop=shop or (ShopOffer(0, "mega_knight", 4, True), ShopOffer(1, "goblin_machine", 4, True),
                      ShopOffer(2, "bandit", 4, True)),
        opponents=opponents or (OpponentSlotReading(0, alive=True, hp=9, is_next_opponent=True),
                                OpponentSlotReading(1, is_self=True, alive=True, hp=hp),
                                OpponentSlotReading(2, alive=True, hp=7),
                                OpponentSlotReading(3, alive=True, hp=6)),
    )
    return obs, state


def _force_forecast(brain: RoyaleKingBrain, p: float, loss_hp: float = 4.0) -> None:
    brain._econ_forecast = lambda state, rnd: {"p_win": p, "p_cal": p, "loss_hp": loss_hp}


class TestEconUrgency(unittest.TestCase):
    def test_urgency_is_loss_chance_times_stake(self) -> None:
        brain = _brain(True)
        obs, state = _scene(hp=8)
        _force_forecast(brain, 0.3, loss_hp=4.0)
        u = brain._econ_urgency(obs, state, 8, 6)
        self.assertAlmostEqual(u["stake"], 0.5)
        self.assertAlmostEqual(u["urgency"], 0.35)
        self.assertFalse(u["final"])

    def test_final_duel_and_low_hp_raise_stakes(self) -> None:
        brain = _brain(True)
        final_opps = (OpponentSlotReading(0, alive=True, hp=9, is_next_opponent=True),
                      OpponentSlotReading(1, is_self=True, alive=True, hp=10),
                      OpponentSlotReading(2, alive=False, hp=0),
                      OpponentSlotReading(3, alive=False, hp=0))
        obs, state = _scene(hp=10, opponents=final_opps)
        _force_forecast(brain, 0.5, loss_hp=2.0)
        u = brain._econ_urgency(obs, state, 10, 7)
        self.assertTrue(u["final"])
        self.assertAlmostEqual(u["urgency"], 0.3)
        obs, state = _scene(hp=2)
        u = brain._econ_urgency(obs, state, 2, 3)
        self.assertAlmostEqual(u["stake"], 1.0)  # a loss at 2 HP costs the run

    def test_must_improve_follows_forecast_in_any_round(self) -> None:
        brain = _brain(True)
        obs, state = _scene(rnd=3, hp=10)
        _force_forecast(brain, 0.05, loss_hp=4.0)
        self.assertIn("forecast behind", brain._must_improve_reason(obs, state, 10, 3) or "")
        _force_forecast(brain, 0.9, loss_hp=4.0)
        self.assertIsNone(brain._must_improve_reason(obs, state, 10, 3))
        legacy = _brain(False)
        _force_forecast(legacy, 0.05, loss_hp=4.0)
        self.assertIsNone(legacy._must_improve_reason(obs, state, 10, 3))


class TestEconRolling(unittest.TestCase):
    def test_rolls_a_4_cost_card_with_4_elixir_when_behind(self) -> None:
        obs, state = _scene(elixir=4)
        legacy = _brain(False)
        act_legacy = legacy.choose_action(obs, state)
        self.assertNotIn("Cycling shop", act_legacy.reason or "")
        brain = _brain(True)
        _force_forecast(brain, 0.1, loss_hp=5.0)
        act = brain.choose_action(obs, state)
        self.assertEqual(act.kind, ActionKind.BUY_SHOP, act.reason)
        self.assertIn("Cycling shop", act.reason)

    def test_no_roll_when_forecast_is_safe(self) -> None:
        obs, state = _scene(elixir=4)
        brain = _brain(True)
        brain.roll_down_round = 0
        _force_forecast(brain, 0.95, loss_hp=2.0)
        act = brain.choose_action(obs, state)
        self.assertNotIn("Cycling shop", act.reason or "")
        # Roll-down from round 5 is gated (recordings): a calm forecast at full HP does not roll,
        # a forecast below 50% does.
        brain = _brain(True)
        brain.roll_down_round = 5
        _force_forecast(brain, 0.95, loss_hp=2.0)
        act = brain.choose_action(obs, state)
        self.assertNotIn("roll down", act.reason or "")
        brain = _brain(True)
        brain.roll_down_round = 5
        brain.ECON_URGENCY = 0.99  # keep "forecast behind" out so only the roll-down gate fires
        _force_forecast(brain, 0.4, loss_hp=2.0)
        act = brain.choose_action(obs, state)
        self.assertIn("[roll down (win 40%)]", act.reason or "")


class TestDesperate2StarRefuel(unittest.TestCase):
    def test_m4_r8_sells_offboard_2star_to_keep_rolling(self) -> None:
        bench = [OwnedUnit("firecracker", 2), None, None, None, None]
        final_opps = (OpponentSlotReading(0, alive=True, hp=9, is_next_opponent=True),
                      OpponentSlotReading(1, is_self=True, alive=True, hp=3),
                      OpponentSlotReading(2, alive=False, hp=0),
                      OpponentSlotReading(3, alive=False, hp=0))
        shop = (ShopOffer(0, "mega_knight", 4, False), ShopOffer(1, "valkyrie", 3, False),
                ShopOffer(2, "goblin_machine", 4, False))
        obs, state = _scene(rnd=8, hp=3, elixir=1, bench=bench, shop=shop, opponents=final_opps)
        brain = _brain(True)
        _force_forecast(brain, 0.1, loss_hp=5.0)
        act = brain.choose_action(obs, state)
        self.assertEqual(act.kind, ActionKind.SELL_BENCH, act.reason)
        self.assertEqual(act.bench_slot, 0)

    def test_refuel_never_sells_when_safe_or_affordable(self) -> None:
        brain = _brain(True)
        bench = [OwnedUnit("firecracker", 2), None, None, None, None]
        obs, state = _scene(rnd=8, hp=3, elixir=3, bench=bench)
        info = [(0, bench[0], 5.0, 3)]
        evaluated = [(o, 0.0, False, o.cost, True, 0.0, 0.0, 0, 1) for o in obs.shop]
        brain.last_econ = {"round": 8, "urgency": 0.9}
        self.assertIsNone(brain._econ_desperate_2star_refuel(
            obs, state, info, set(), evaluated, elixir=4, must_improve="critical HP"))  # 4 >= 4
        self.assertIsNotNone(brain._econ_desperate_2star_refuel(
            obs, state, info, set(), evaluated, elixir=1, must_improve="critical HP"))
        self.assertIsNone(brain._econ_desperate_2star_refuel(
            obs, state, info, {id(bench[0])}, evaluated, elixir=1, must_improve="critical HP"))
        brain.last_econ = {"round": 8, "urgency": 0.3}
        self.assertIsNone(brain._econ_desperate_2star_refuel(
            obs, state, info, set(), evaluated, elixir=1, must_improve="forecast behind"))


if __name__ == "__main__":
    unittest.main()
