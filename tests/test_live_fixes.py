"""Regressions from recorded matches.

1. Item badges on board units were never detected (purple-on-purple badges failed the old
   std >= 55 gate), so the tracker forgot every carrier and re-equip never fired.
2. The round-start VS splash read as DEPLOY and the bot dragged/sold on it.
3. Purchases made while the team is below cap are auto-deployed by the game; booking them on
   the bench swapped identities and dragged a tank into the back row.
4. Purchase popups of two assassins (kept on the bench) armed the anti-assassin bait.
5. (15:15 session) Lobby-wide assassin threat pulled Mega Knight into the back corner against
   assassin-free next opponents; a troop orb was re-tapped all round with a full bench.
"""

from __future__ import annotations

import os
import unittest
from dataclasses import replace

from contracts import (
    BENCH_SIZE,
    ActionKind,
    BotAction,
    HexCoord,
    OpponentSlotReading,
    OwnedUnit,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
from mt_state import ShadowStateTracker
from mt_brain import RoyaleKingBrain

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FR = os.path.join(ROOT, "runs", "flight_recorder")


def _frame(session: str, name: str) -> str:
    return os.path.join(FR, session, "frames", name)


def _read(path: str):
    import cv2

    from mt_vision import ScreenReader

    if not hasattr(_read, "reader"):
        _read.reader = ScreenReader()  # type: ignore[attr-defined]
    return _read.reader.read(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB))  # type: ignore[attr-defined]


def _items(obs) -> dict[tuple[int, int], bool]:
    return {(h.row, h.col): s.has_item for h, s in obs.board_slots.items() if s.occupied}


class LiveFrameVisionTests(unittest.TestCase):
    def _need(self, path: str) -> None:
        if not os.path.exists(path):
            self.skipTest(f"missing frame {path}")

    def test_dagger_badges_are_detected_on_board_units(self) -> None:
        cases = [
            ("session_rec16", "f0034_m0_r2_deploy.jpg",
             {(3, 2): True, (0, 1): False, (0, 2): False}),
            ("session_rec16", "f0313_m1_r2_deploy.jpg",
             {(0, 1): True, (0, 3): False, (3, 1): False}),
            # Orange-icon badge on Mega Knight and a dagger on Firecracker.
            ("session_rec14", "f0397_m1_r2_deploy.jpg",
             {(0, 2): True, (3, 2): True, (0, 1): False}),
        ]
        for session, name, expected in cases:
            path = _frame(session, name)
            self._need(path)
            got = _items(_read(path))
            for coord, has_item in expected.items():
                self.assertEqual(got.get(coord), has_item, f"{name} {coord}: {got}")

    def test_vs_splash_is_not_deploy(self) -> None:
        for name in ("f0331_m1_r2_deploy.jpg", "f0332_m1_r2_act_move_on_board.jpg"):
            path = _frame("session_rec16", name)
            self._need(path)
            self.assertEqual(_read(path).mode, ScreenMode.UNKNOWN, name)
        path = _frame("session_rec16", "f0310_m1_r2_deploy.jpg")
        self._need(path)
        self.assertEqual(_read(path).mode, ScreenMode.DEPLOY)


def _obs(
    *,
    deployed: int,
    cap: int,
    shop: tuple[ShopOffer, ShopOffer, ShopOffer],
    board: dict[HexCoord, SlotReading] | None = None,
    bench: dict[int, SlotReading] | None = None,
    elixir: int = 7,
) -> ScreenObservation:
    return ScreenObservation(
        mode=ScreenMode.DEPLOY,
        round_number=2,
        time_left=20,
        elixir=elixir,
        team_deployed=deployed,
        team_cap=cap,
        shop=shop,
        board_slots=dict(board or {}),
        bench_slots=tuple((bench or {}).get(i, SlotReading()) for i in range(BENCH_SIZE)),
    )


class AutoDeployPurchaseTests(unittest.TestCase):
    def _tracker(self) -> ShadowStateTracker:
        tr = ShadowStateTracker()
        tr.state.round_number = 2
        tr.state.team_cap = 3
        tr.state.board[HexCoord(3, 0)] = OwnedUnit("musketeer", 1)
        tr.state.board[HexCoord(3, 2)] = OwnedUnit("spear_goblin", 1)
        return tr

    def _base_board(self) -> dict[HexCoord, SlotReading]:
        return {
            HexCoord(3, 0): SlotReading(True, 1, "musketeer"),
            HexCoord(3, 2): SlotReading(True, 1, "spear_goblin"),
        }

    def test_purchase_below_cap_goes_to_board_and_next_buy_to_bench_slot_0(self) -> None:
        tr = self._tracker()
        shop = (
            ShopOffer(0, "golden_knight", 5, affordable=True),
            ShopOffer(1, "stab_goblin", 2, affordable=True),
            ShopOffer(2, None, None),
        )
        tr.record_action(
            BotAction(ActionKind.BUY_SHOP, shop_slot=0),
            _obs(deployed=2, cap=3, shop=shop, board=self._base_board()),
        )
        # Melee purchase lands front-row centre, never on the bench.
        self.assertEqual(tr.state.board.get(HexCoord(0, 2)), OwnedUnit("golden_knight", 1))
        self.assertTrue(all(u is None for u in tr.state.bench))

        board = self._base_board()
        board[HexCoord(0, 2)] = SlotReading(True, 1, None)
        tr.record_action(
            BotAction(ActionKind.BUY_SHOP, shop_slot=1),
            _obs(deployed=3, cap=3, shop=shop, board=board, elixir=2),
        )
        self.assertEqual(tr.state.bench[0], OwnedUnit("stab_goblin", 1))
        self.assertEqual(tr.state.board[HexCoord(0, 2)].troop_id, "golden_knight")

    def test_ranged_purchase_lands_on_back_row(self) -> None:
        tr = ShadowStateTracker()
        tr.state.board[HexCoord(3, 2)] = OwnedUnit("musketeer", 1)
        shop = (ShopOffer(0, "archer", 2, affordable=True), ShopOffer(1, None, None), ShopOffer(2, None, None))
        tr.record_action(
            BotAction(ActionKind.BUY_SHOP, shop_slot=0),
            _obs(deployed=1, cap=2, shop=shop, board={HexCoord(3, 2): SlotReading(True, 1, "musketeer")}),
        )
        self.assertEqual(tr.state.board.get(HexCoord(3, 1)), OwnedUnit("archer", 1))

    def test_wrong_hex_guess_is_repaired_by_board_reads(self) -> None:
        tr = self._tracker()
        shop = (ShopOffer(0, "golden_knight", 5, affordable=True), ShopOffer(1, None, None), ShopOffer(2, None, None))
        tr.record_action(
            BotAction(ActionKind.BUY_SHOP, shop_slot=0),
            _obs(deployed=2, cap=3, shop=shop, board=self._base_board()),
        )
        board = self._base_board()
        board[HexCoord(0, 1)] = SlotReading(True, 1, None)  # landed one hex left
        obs = _obs(deployed=3, cap=3, shop=shop, board=board, elixir=2)
        for _ in range(4):
            tr.reconcile(obs)
        self.assertNotIn(HexCoord(0, 2), tr.state.board)
        self.assertEqual(tr.state.board.get(HexCoord(0, 1)), OwnedUnit("golden_knight", 1))

    def test_full_team_purchase_still_goes_to_bench(self) -> None:
        tr = self._tracker()
        tr.state.board[HexCoord(0, 2)] = OwnedUnit("knight", 1)
        shop = (ShopOffer(0, "archer", 2, affordable=True), ShopOffer(1, None, None), ShopOffer(2, None, None))
        tr.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=0), _obs(deployed=3, cap=3, shop=shop))
        self.assertEqual(tr.state.bench[0], OwnedUnit("archer", 1))


class AssassinPopupTests(unittest.TestCase):
    @staticmethod
    def _popup_obs(**slot1) -> ScreenObservation:
        return ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            opponents=(
                OpponentSlotReading(slot=0, is_self=True, alive=True, hp=8),
                OpponentSlotReading(slot=1, alive=True, is_next_opponent=True, **slot1),
            ),
        )

    def test_assassin_purchase_popups_alone_do_not_arm_bait(self) -> None:
        tr = ShadowStateTracker()
        tr.reconcile(self._popup_obs(popup_troop_id="bandit", popup_stars=2))
        tr.reconcile(self._popup_obs(popup_troop_id="stab_goblin", popup_stars=2))
        self.assertFalse(tr.state.next_opponent_has_assassins)
        self.assertFalse(tr.state.lobby_has_assassins)
        # Purchases still count toward the shared pool.
        self.assertEqual(tr.state.opponent_pool_taken.get("bandit"), 2)

    def test_assassin_trait_popup_still_arms_bait(self) -> None:
        tr = ShadowStateTracker()
        tr.reconcile(self._popup_obs(popup_trait_id="assassin"))
        self.assertTrue(tr.state.next_opponent_has_assassins)
        self.assertTrue(RoyaleKingBrain._has_assassin_threat(tr.state))

    def test_bait_follows_the_next_opponent_not_the_lobby(self) -> None:
        tr = ShadowStateTracker()
        lobby = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            opponents=(
                OpponentSlotReading(slot=0, is_self=True, alive=True, hp=8),
                OpponentSlotReading(slot=1, alive=True, is_next_opponent=True),
                OpponentSlotReading(slot=2, alive=True, popup_trait_id="assassin"),
            ),
        )
        tr.reconcile(lobby)
        self.assertTrue(tr.state.lobby_has_assassins)
        self.assertFalse(tr.state.next_opponent_has_assassins)
        self.assertFalse(RoyaleKingBrain._has_assassin_threat(tr.state))
        # A frame without the pink highlight keeps the same matchup for this round.
        no_hl = replace(
            lobby,
            opponents=tuple(replace(o, is_next_opponent=False) for o in lobby.opponents),
        )
        tr.reconcile(no_hl)
        self.assertFalse(RoyaleKingBrain._has_assassin_threat(tr.state))
        # Next opponent unknown altogether -> lobby-wide caution.
        fresh = ShadowStateTracker()
        fresh.reconcile(no_hl)
        self.assertTrue(RoyaleKingBrain._has_assassin_threat(fresh.state))


class FullBenchOrbTests(unittest.TestCase):
    def _bot(self, bench_full: bool):
        from unittest.mock import Mock

        from mt_bot import MergeTacticsBot

        tr = ShadowStateTracker()
        for i in range(BENCH_SIZE if bench_full else BENCH_SIZE - 1):
            tr.state.bench[i] = OwnedUnit("knight", 1)
        bot = MergeTacticsBot(window=Mock(), tracker=tr, reader=Mock(), layout=Mock(),
                              sleep_fn=lambda s: None, time_fn=lambda: 100.0)
        return bot, tr

    def test_orb_dropped_after_two_taps_with_full_bench(self) -> None:
        bot, tr = self._bot(bench_full=True)
        pt = (0.637, 0.694)
        bot._note_orb_tap_full_bench(pt)
        self.assertFalse(bot._orb_blocked_by_full_bench(pt))
        bot._note_orb_tap_full_bench(pt)
        self.assertTrue(bot._orb_blocked_by_full_bench(pt))
        self.assertTrue(bot._orb_blocked_by_full_bench((0.640, 0.697)))  # jittered centre
        self.assertFalse(bot._orb_blocked_by_full_bench((0.30, 0.40)))
        tr.state.bench[0] = None  # a slot frees up -> collect again
        self.assertFalse(bot._orb_blocked_by_full_bench(pt))

    def test_orb_never_blocked_with_free_bench_slot(self) -> None:
        bot, _ = self._bot(bench_full=False)
        pt = (0.5, 0.6)
        for _ in range(4):
            bot._note_orb_tap_full_bench(pt)
        self.assertFalse(bot._orb_blocked_by_full_bench(pt))


if __name__ == "__main__":
    unittest.main()
