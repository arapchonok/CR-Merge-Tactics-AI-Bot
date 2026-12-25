"""recordings: purchases rerolled away a visible Dark Prince 3* step and a Pekka merge.

Every purchase refreshes all 3 cards and the shop carries over between rounds, so a 3* step ranks
above plain buys and an unaffordable merge is held instead of cycled away."""

from __future__ import annotations

import unittest

import mt_brain
from contracts import ActionKind, HexCoord, OwnedUnit, ShopOffer
from tests.test_shop_stall import _brain, _force_forecast, _scene


class ShopKeepTests(unittest.TestCase):
    def tearDown(self) -> None:
        mt_brain.SHOP_KEEP = True

    def _m7_r5(self):
        board = {HexCoord(0, 1): OwnedUnit("pekka", 1), HexCoord(0, 3): OwnedUnit("dark_prince", 2),
                 HexCoord(3, 0): OwnedUnit("archer", 2), HexCoord(3, 2): OwnedUnit("archer_queen", 1),
                 HexCoord(3, 4): OwnedUnit("dart_goblin", 3, "dagger")}
        shop = (ShopOffer(0, "goblin_machine", 4, True), ShopOffer(1, "knight", 2, True),
                ShopOffer(2, "dark_prince", 3, True))
        return _scene(board, [None] * 5, rnd=5, hp=10, elixir=8, cap=6, shop=shop)

    def _m2_r5(self):
        board = {HexCoord(0, 0): OwnedUnit("stab_goblin", 3, "dagger"), HexCoord(0, 3): OwnedUnit("valkyrie", 2),
                 HexCoord(0, 4): OwnedUnit("royal_ghost", 2), HexCoord(3, 0): OwnedUnit("archer", 3),
                 HexCoord(3, 2): OwnedUnit("dart_goblin", 3), HexCoord(3, 4): OwnedUnit("archer_queen", 1)}
        bench = [None, None, OwnedUnit("pekka", 1), None, None]
        shop = (ShopOffer(0, "stab_goblin", 2, True), ShopOffer(1, "pekka", 3, False),
                ShopOffer(2, "knight", 2, True))
        return _scene(board, bench, rnd=5, hp=10, elixir=2, cap=6, shop=shop)

    def test_buys_the_3star_step_before_a_body(self) -> None:
        obs, state = self._m7_r5()
        brain = _brain()
        _force_forecast(brain, 0.6)
        act = brain.choose_action(obs, state)
        self.assertEqual(act.kind, ActionKind.BUY_SHOP, act.reason)
        self.assertEqual(obs.shop[act.shop_slot].troop_id, "dark_prince", act.reason)

    def test_holds_an_unaffordable_merge_instead_of_cycling(self) -> None:
        obs, state = self._m2_r5()
        brain = _brain()
        _force_forecast(brain, 0.3)
        act = brain.choose_action(obs, state)
        self.assertNotEqual(act.kind, ActionKind.BUY_SHOP, act.reason)

    def test_old_rules_rerolled_both(self) -> None:
        mt_brain.SHOP_KEEP = False
        obs, state = self._m7_r5()
        brain = _brain()
        _force_forecast(brain, 0.6)
        act = brain.choose_action(obs, state)
        self.assertNotEqual(obs.shop[act.shop_slot].troop_id if act.shop_slot is not None else None,
                            "dark_prince", act.reason)


if __name__ == "__main__":
    unittest.main()
