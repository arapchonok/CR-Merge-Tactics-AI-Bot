"""Stages 2-4 (recordings): dagger re-equip hysteresis, phantom-star targets,
no resale of a same-round buy for another single, shop settle before a buy tap."""

from __future__ import annotations

import unittest

from contracts import ActionKind, BotAction, HexCoord, MatchShadowState, OwnedUnit, ScreenMode, ScreenObservation, ShopOffer, SlotReading
from mt_brain import RoyaleKingBrain


def _obs(**kw) -> ScreenObservation:
    base = dict(mode=ScreenMode.DEPLOY, round_number=4, time_left=15, elixir=0)
    base.update(kw)
    return ScreenObservation(**base)


def _state(board) -> MatchShadowState:
    return MatchShadowState(ruler="dagger_duchess", round_number=4, team_cap=3, board=board)


class TestReequipHysteresis(unittest.TestCase):
    def test_downward_move_needs_large_gain(self) -> None:
        brain = RoyaleKingBrain()
        st = _state({
            HexCoord(0, 1): OwnedUnit("mega_knight", 2, "dagger"),
            HexCoord(0, 2): OwnedUnit("pekka", 1),
            HexCoord(3, 2): OwnedUnit("archer", 1),
        })
        brain._dagger_carrier_key = lambda *a, **k: (lambda cu: (0.0 if cu[1].troop_id == "mega_knight" else 0.25, 1, 1.0))
        self.assertIsNone(brain._maybe_reequip_item(_obs(), st))  # 2* -> 1* for +0.25 (M1 R6)
        brain.hysteresis_v2 = False
        self.assertIsNotNone(RoyaleKingBrain._maybe_reequip_item(brain, _obs(), st))

    def test_phantom_higher_star_target_is_not_trusted(self) -> None:
        brain = RoyaleKingBrain()
        board = {
            HexCoord(3, 1): OwnedUnit("firecracker", 2, "dagger"),
            HexCoord(3, 2): OwnedUnit("spear_goblin", 4),
            HexCoord(3, 4): OwnedUnit("archer", 1),
        }
        st = _state(board)
        brain._dagger_carrier_key = lambda *a, **k: (lambda cu: (1.5 if cu[1].troop_id == "spear_goblin" else 0.0, 1, 1.0))
        unread = {c: SlotReading(True, None, u.troop_id) for c, u in board.items()}
        self.assertIsNone(brain._maybe_reequip_item(_obs(board_slots=unread), st))
        seen = dict(unread)
        seen[HexCoord(3, 2)] = SlotReading(True, 4, "spear_goblin")
        act = brain._maybe_reequip_item(_obs(board_slots=seen), st)
        self.assertIsNotNone(act)
        self.assertEqual(brain._reequip_target, (4, HexCoord(3, 2), "spear_goblin"))


class TestNoSameRoundResale(unittest.TestCase):
    def test_kept_buy_is_remembered_but_cycles_are_not(self) -> None:
        brain = RoyaleKingBrain()
        st = _state({})
        obs = _obs(shop=(ShopOffer(0, "dart_goblin", 3, True), ShopOffer(1, "valkyrie", 3, True)))
        brain._note_kept_buy(obs, st, BotAction(ActionKind.BUY_SHOP, "Buying dart_goblin", shop_slot=0))
        brain._note_kept_buy(obs, st, BotAction(ActionKind.BUY_SHOP, "Cycling shop (valkyrie)", shop_slot=1))
        self.assertTrue(brain._bought_this_round(OwnedUnit("dart_goblin", 1), 4))
        self.assertFalse(brain._bought_this_round(OwnedUnit("valkyrie", 1), 4))
        self.assertFalse(brain._bought_this_round(OwnedUnit("dart_goblin", 1), 5))


class _Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


class TestShopSettle(unittest.TestCase):
    def _bot(self, fresh_id):
        from mt_bot import MergeTacticsBot

        bot = MergeTacticsBot.__new__(MergeTacticsBot)
        clock = _Clock()
        bot._time = clock
        bot._sleep = lambda s: setattr(clock, "t", clock.t + s)
        bot._live_board_reader = lambda: True
        bot._fresh_deploy_read = lambda bounds: _obs(shop=(ShopOffer(0, fresh_id, 3, True),))
        bot._log_fn = lambda msg: None
        bot._last_buy_exec_ts = clock.t - 0.2
        return bot, clock

    def test_waits_after_a_buy_and_re_decides_when_the_card_changed(self) -> None:
        action = BotAction(ActionKind.BUY_SHOP, "x", shop_slot=0)
        obs = _obs(shop=(ShopOffer(0, "knight", None, True),))
        bot, clock = self._bot("knight")
        self.assertTrue(bot._settle_before_buy(action, None, obs))
        self.assertGreaterEqual(clock.t, 100.0 + 0.45 - 1e-9)
        bot, _ = self._bot("bomber")
        self.assertFalse(bot._settle_before_buy(action, None, obs))

    def test_no_wait_long_after_a_buy(self) -> None:
        bot, clock = self._bot("knight")
        bot._last_buy_exec_ts = clock.t - 5.0
        action = BotAction(ActionKind.BUY_SHOP, "x", shop_slot=0)
        self.assertTrue(bot._settle_before_buy(action, None, _obs(shop=(ShopOffer(0, "knight", 3, True),))))
        self.assertEqual(clock.t, 100.0)


if __name__ == "__main__":
    unittest.main()
