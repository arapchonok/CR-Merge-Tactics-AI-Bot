"""Re-equip (Unequip -> Equip), S12 items and post-match trophy tally."""

from __future__ import annotations

import os
import unittest

from contracts import ActionKind, BotAction, HexCoord, MatchShadowState, OwnedUnit, ScreenMode, ScreenObservation
from mt_brain import RoyaleKingBrain
from mt_results import TrophyLedger
from mt_sim import SimUnit, estimate_matchup
from tests.recordings import needs_sessions


def _deploy_obs(**kw: object) -> ScreenObservation:
    base: dict[str, object] = {"mode": ScreenMode.DEPLOY, "time_left": 15, "elixir": 0}
    base.update(kw)
    return ScreenObservation(**base)  # type: ignore[arg-type]


class ReequipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.brain = RoyaleKingBrain()

    def test_dagger_moves_from_weak_holder_to_better_carrier(self) -> None:
        st = MatchShadowState()
        st.ruler = "dagger_duchess"
        st.round_number = 4
        st.board = {
            HexCoord(0, 1): OwnedUnit("knight", 1, "dagger"),
            HexCoord(0, 2): OwnedUnit("valkyrie", 2, None),
            HexCoord(3, 2): OwnedUnit("archer", 1, None),
        }
        act = self.brain._maybe_reequip_item(_deploy_obs(), st)
        assert act is not None
        self.assertEqual(act.kind, ActionKind.UNEQUIP_ITEM)
        self.assertEqual(act.source_hex, HexCoord(0, 1))
        # Same round: no second move (no ping-pong).
        self.assertIsNone(self.brain._maybe_reequip_item(_deploy_obs(), st))

        st.board[HexCoord(0, 1)].item_id = None
        st.inventory_item_id = "dagger"
        eq = self.brain._equip_inventory_item(
            _deploy_obs(inventory_item_id="dagger", has_inventory_item=True), st
        )
        assert eq is not None
        self.assertEqual(eq.target_hex, HexCoord(0, 2))

    def test_good_holder_keeps_item(self) -> None:
        st = MatchShadowState()
        st.ruler = "dagger_duchess"
        st.round_number = 5
        st.board = {
            HexCoord(0, 1): OwnedUnit("knight", 1, None),
            HexCoord(0, 2): OwnedUnit("valkyrie", 2, "dagger"),
        }
        self.assertIsNone(self.brain._maybe_reequip_item(_deploy_obs(), st))

    def test_no_reequip_late_in_deploy_or_with_full_inventory(self) -> None:
        st = MatchShadowState()
        st.round_number = 6
        st.board = {
            HexCoord(3, 1): OwnedUnit("archer", 1, "pekkas_sword"),
            HexCoord(0, 2): OwnedUnit("pekka", 2, None),
        }
        self.assertIsNone(self.brain._maybe_reequip_item(_deploy_obs(time_left=4), st))
        self.assertIsNone(
            self.brain._maybe_reequip_item(_deploy_obs(has_inventory_item=True), st)
        )
        act = self.brain._maybe_reequip_item(_deploy_obs(), st)
        assert act is not None
        self.assertEqual(act.source_hex, HexCoord(3, 1))

    def test_tracker_moves_item_back_to_inventory(self) -> None:
        from mt_state import ShadowStateTracker

        tr = ShadowStateTracker()
        tr.state.board = {HexCoord(0, 1): OwnedUnit("knight", 1, "dagger")}
        tr.state.inventory_item_id = None
        tr.record_action(BotAction(kind=ActionKind.UNEQUIP_ITEM, source_hex=HexCoord(0, 1)), None)
        self.assertEqual(tr.state.inventory_item_id, "dagger")
        self.assertIsNone(tr.state.board[HexCoord(0, 1)].item_id)


class S12ItemTests(unittest.TestCase):
    def test_new_legendary_items_help_in_sim(self) -> None:
        enemy = [SimUnit("mega_knight", 2, (3, 1)), SimUnit("pekka", 2, (3, 3)), SimUnit("musketeer", 2, (0, 2))]

        def wp(items: tuple[str, ...]) -> float:
            mine = [
                SimUnit("knight", 2, (3, 1)),
                SimUnit("mega_knight", 2, (3, 3)),
                SimUnit("dark_prince", 2, (3, 2), items=items),
                SimUnit("archer", 2, (0, 2)),
            ]
            return estimate_matchup(mine, enemy, n_rollouts=96, seed=3).win_prob

        base = wp(())
        self.assertGreater(wp(("legendary_axe",)), base)
        self.assertGreater(wp(("dagger",)), base)


class TrophyLedgerTests(unittest.TestCase):
    def test_reads_and_estimates(self) -> None:
        old = os.environ.get("MT_TROPHY_LOSS")
        os.environ["MT_TROPHY_LOSS"] = "3:-6,4:-12"
        try:
            led = TrophyLedger()
        finally:
            if old is None:
                os.environ.pop("MT_TROPHY_LOSS", None)
            else:
                os.environ["MT_TROPHY_LOSS"] = old
        self.assertEqual(led.record(1, 30), 30)
        self.assertEqual(led.record(3, None), -6)
        self.assertEqual(led.record(4, None), -12)
        self.assertIsNone(led.record(None, None))
        self.assertEqual(led.total_delta, 12)
        self.assertEqual((led.known_deltas, led.estimated_deltas, led.unknown_deltas), (1, 2, 1))


if __name__ == "__main__":
    unittest.main()


class MustImproveTests(unittest.TestCase):
    def test_final_duel_after_lost_round_and_sim_behind(self) -> None:
        from contracts import OpponentSlotReading
        from mt_sim import SimUnit as _SU

        brain = RoyaleKingBrain()
        st = MatchShadowState()
        st.board = {
            HexCoord(3, 1): OwnedUnit("knight", 1),
            HexCoord(3, 2): OwnedUnit("archer", 1),
            HexCoord(0, 2): OwnedUnit("bomber", 1),
        }
        opps = (
            OpponentSlotReading(0, is_self=True, hp=5),
            OpponentSlotReading(1, alive=False, hp=0),
            OpponentSlotReading(2, alive=False, hp=0),
            OpponentSlotReading(3, hp=6, is_next_opponent=True),
        )
        o6 = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=6, player_hp=7, opponents=opps)
        o7 = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=7, player_hp=5, opponents=opps)
        self.assertIsNone(brain._must_improve_reason(o6, st, 7, 6))
        self.assertEqual(brain._must_improve_reason(o7, st, 5, 7), "final duel lost last round")

        brain2 = RoyaleKingBrain()
        brain2._scout_memory = [
            (7, (_SU("pekka", 2, (3, 2)), _SU("mega_knight", 2, (3, 1)), _SU("musketeer", 2, (0, 2))))
        ]
        reason = brain2._must_improve_reason(
            ScreenObservation(mode=ScreenMode.DEPLOY, round_number=7, player_hp=5), st, 5, 7
        )
        self.assertTrue(reason is not None and reason.startswith("sim behind"))
        self.assertEqual(brain2._must_improve_reason(o7, st, 2, 7), "critical HP")


class BoardToBenchItemReturnAndR1TimingTests(unittest.TestCase):
    def test_duchess_board_to_bench_and_swap_return_dagger_and_lance_to_inventory(self) -> None:
        from contracts import SlotReading
        from mt_state import ShadowStateTracker

        # 1. Round 1 BENCH_TO_BOARD swap displacing equipped Spear Goblin returns Dagger to inventory
        tr = ShadowStateTracker(ruler="dagger_duchess")
        h_back = HexCoord(3, 2)
        tr.state.round_number = 1
        tr.state.team_cap = 2
        tr.state.board = {h_back: OwnedUnit("spear_goblin", 1, "dagger")}
        tr.state.bench[0] = OwnedUnit("musketeer", 1, None)
        tr.state.inventory_item_id = None

        tr.record_action(BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=h_back), None)
        self.assertEqual(tr.state.inventory_item_id, "dagger")
        self.assertIsNotNone(tr.state.bench[0])
        self.assertEqual(tr.state.bench[0].troop_id, "spear_goblin")
        self.assertIsNone(tr.state.bench[0].item_id)
        self.assertEqual(tr.state.board[h_back].troop_id, "musketeer")
        self.assertIsNone(tr.state.board[h_back].item_id)

        # Survives Round 2+ reconcile even if vision reads inventory slot as "unknown_item" or "princes_lance"
        tr.state.round_number = 3
        for noisy_inv in ("unknown_item", "princes_lance"):
            tr.reconcile(
                ScreenObservation(
                    mode=ScreenMode.DEPLOY,
                    round_number=3,
                    team_deployed=1,
                    team_cap=4,
                    has_inventory_item=True,
                    inventory_item_id=noisy_inv,
                    bench_slots=(
                        SlotReading(occupied=True, stars=1, troop_id="spear_goblin", has_item=False),
                        SlotReading(),
                        SlotReading(),
                        SlotReading(),
                        SlotReading(),
                    ),
                    board_slots={h_back: SlotReading(occupied=True, stars=1, troop_id="musketeer")},
                )
            )
            self.assertEqual(tr.state.inventory_item_id, "dagger")
            self.assertIsNone(tr.state.bench[0].item_id)

        # Re-equipping transfers exact "dagger" (never "unknown_item") onto Musketeer
        tr.record_action(BotAction(ActionKind.EQUIP_ITEM, target_hex=h_back), None)
        self.assertEqual(tr.state.board[h_back].item_id, "dagger")
        self.assertIsNone(tr.state.inventory_item_id)

        # 2. BOARD_TO_BENCH moving equipped Firecracker (princes_lance) returns princes_lance to inventory
        h_fc = HexCoord(3, 1)
        tr.state.board[h_fc] = OwnedUnit("firecracker", 2, "princes_lance")
        tr.record_action(BotAction(ActionKind.BOARD_TO_BENCH, source_hex=h_fc, bench_slot=2), None)
        self.assertEqual(tr.state.inventory_item_id, "princes_lance")
        self.assertIsNotNone(tr.state.bench[2])
        self.assertIsNone(tr.state.bench[2].item_id)

    def test_royale_king_screen_confirmed_bench_pop_and_failed_drag_rollback(self) -> None:
        from contracts import SlotReading
        from mt_state import ShadowStateTracker

        # Screen-confirmed inventory pop on non-Duchess ruler preserves exact item_id
        tr = ShadowStateTracker(ruler="royale_king")
        h0 = HexCoord(0, 2)
        tr.state.round_number = 4
        tr.state.board = {h0: OwnedUnit("knight", 2, "pekkas_sword")}
        tr.state.bench[0] = OwnedUnit("pekka", 2, None)
        tr.record_action(BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=h0), None)
        tr.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=4,
                team_deployed=1,
                team_cap=4,
                has_inventory_item=True,
                inventory_item_id="unknown_item",
                bench_slots=(
                    SlotReading(occupied=True, stars=2, troop_id="knight", has_item=False),
                    SlotReading(),
                    SlotReading(),
                    SlotReading(),
                    SlotReading(),
                ),
                board_slots={h0: SlotReading(occupied=True, stars=2, troop_id="pekka")},
            )
        )
        self.assertEqual(tr.state.inventory_item_id, "pekkas_sword")
        self.assertIsNone(tr.state.bench[0].item_id)

        # Failed optimistic BOARD_TO_BENCH drag on Duchess rolls back item cleanly
        tr_d = ShadowStateTracker(ruler="dagger_duchess")
        tr_d.state.round_number = 1
        tr_d.state.inventory_item_id = None
        tr_d.state.board = {h0: OwnedUnit("knight", 1, "dagger")}
        tr_d.record_action(BotAction(ActionKind.BOARD_TO_BENCH, source_hex=h0, bench_slot=1), None)
        self.assertEqual(tr_d.state.inventory_item_id, "dagger")
        tr_d.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=1,
                team_deployed=1,
                team_cap=2,
                has_inventory_item=False,
                bench_slots=tuple(SlotReading() for _ in range(5)),
                board_slots={h0: SlotReading(occupied=True, stars=1, troop_id="knight", has_item=True)},
            ),
            force=True,
        )
        self.assertEqual(tr_d.state.board[h0].item_id, "dagger")
        self.assertIsNone(tr_d.state.inventory_item_id)

    def test_r1_equip_timing_defers_until_board_assembled_or_low_timer(self) -> None:
        from contracts import OpponentSlotReading, ShopOffer

        brain = RoyaleKingBrain()
        st = MatchShadowState()
        st.ruler = "dagger_duchess"
        st.round_number = 1
        st.team_cap = 2
        st.inventory_item_id = "dagger"
        st.board = {HexCoord(3, 2): OwnedUnit("spear_goblin", 1, None)}

        opps = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=10),
            OpponentSlotReading(1, is_self=False, alive=True, hp=10, is_next_opponent=True),
        )

        # 1. R1 mid-shopping (1/2 on board, elixir=3, affordable Musketeer in shop, time_left=18):
        # must BUY_SHOP first, NOT prematurely equip Dagger onto starter Spear Goblin!
        obs_shop = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            time_left=18,
            elixir=3,
            team_deployed=1,
            team_cap=2,
            has_inventory_item=True,
            inventory_item_id="dagger",
            shop=(
                ShopOffer(0, "musketeer", 3, affordable=True),
                ShopOffer(1, "giant", 4, affordable=False),
                ShopOffer(2),
            ),
            opponents=opps,
        )
        act_shop = brain.choose_action(obs_shop, st)
        self.assertEqual(act_shop.kind, ActionKind.BUY_SHOP)

        # 2. R1 low-timer emergency (time_left=5, no affordable shop card, 1/2 on board):
        # must equip Dagger before battle starts rather than expiring unequipped!
        obs_urgent = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            time_left=5,
            elixir=2,
            team_deployed=1,
            team_cap=2,
            has_inventory_item=True,
            inventory_item_id="dagger",
            shop=(
                ShopOffer(0, "giant", 4, affordable=False),
                ShopOffer(1, "witch", 4, affordable=False),
                ShopOffer(2),
            ),
            opponents=opps,
        )
        act_urgent = brain.choose_action(obs_urgent, st)
        self.assertEqual(act_urgent.kind, ActionKind.EQUIP_ITEM)

        # 3. R1 board assembled (2/2 deployed: Knight + Musketeer, elixir=0, unscouted opponent alive):
        # must EQUIP_ITEM before SCOUT_OPPONENT!
        st.board = {
            HexCoord(0, 2): OwnedUnit("knight", 1, None),
            HexCoord(3, 2): OwnedUnit("musketeer", 1, None),
        }
        obs_ready = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            time_left=14,
            elixir=0,
            team_deployed=2,
            team_cap=2,
            has_inventory_item=True,
            inventory_item_id="dagger",
            shop=(
                ShopOffer(0, "giant", 4, affordable=False),
                ShopOffer(1, "witch", 4, affordable=False),
                ShopOffer(2),
            ),
            opponents=opps,
        )
        act_ready = brain.choose_action(obs_ready, st)
        self.assertEqual(act_ready.kind, ActionKind.EQUIP_ITEM)
        self.assertEqual(act_ready.target_hex, HexCoord(3, 2))


class PostMatchPlaceAndSingleMatchEndTests(unittest.TestCase):
    @needs_sessions
    def test_real_post_match_frames_read_exact_place_1_to_4_and_reject_gameplay(self) -> None:
        from pathlib import Path
        import cv2
        from mt_results import read_post_match_place

        expected_samples = [
            ("runs/flight_recorder/session_rec09/frames/f0163_m0_r9_post_match.jpg", 1),
            ("runs/flight_recorder/session_rec06/frames/f0102_m0_r5_post_match.jpg", 2),
            ("runs/flight_recorder/session_rec12/frames/f0139_m1_r4_post_match.jpg", 3),
            ("runs/flight_recorder/session_rec12/frames/f0140_m2_r1_post_match.jpg", 3),
            ("runs/flight_recorder/session_rec03/frames/f0034_m0_r4_post_match.jpg", 4),
        ]
        checked = 0
        for rel_p, exp_place in expected_samples:
            p = Path(rel_p)
            if p.is_file():
                rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
                self.assertEqual(read_post_match_place(rgb), exp_place, f"Mismatch on {rel_p}")
                checked += 1
        self.assertEqual(checked, 5)

        gp = Path("runs/flight_recorder/session_rec13/frames/f0076_m0_r8_round_deploy_end.jpg")
        if gp.is_file():
            rgb_gp = cv2.cvtColor(cv2.imread(str(gp)), cv2.COLOR_BGR2RGB)
            self.assertIsNone(read_post_match_place(rgb_gp))

    def test_bot_emits_single_match_end_with_exact_place_across_leave_then_play_again(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        import cv2
        import numpy as np
        from mt_bot import FlightRecorder, MergeTacticsBot
        from mt_layout import DEFAULT_LAYOUT
        from mt_state import ShadowStateTracker
        from mt_vision import ScreenReader

        p_leave = Path("runs/flight_recorder/session_rec12/frames/f0139_m1_r4_post_match.jpg")
        p_board = Path("runs/flight_recorder/session_rec12/frames/f0140_m2_r1_post_match.jpg")
        if not (p_leave.is_file() and p_board.is_file()):
            self.skipTest("Recorded post-match fixtures not present on disk")

        rgb_leave = cv2.cvtColor(cv2.imread(str(p_leave)), cv2.COLOR_BGR2RGB)
        rgb_board = cv2.cvtColor(cv2.imread(str(p_board)), cv2.COLOR_BGR2RGB)
        reader = ScreenReader()

        class _SeqWin:
            def __init__(self, seq: list[np.ndarray]) -> None:
                self.seq = seq
                self.idx = 0
                self.taps: list[tuple[float, float]] = []

            def capture(self) -> tuple[np.ndarray, tuple[int, int, int, int]]:
                f = self.seq[min(self.idx, len(self.seq) - 1)]
                self.idx += 1
                return f, (0, 0, 608, 1094)

            def tap(self, bounds: object, pt: tuple[float, float]) -> None:
                self.taps.append(pt)

        # Case A: Normal 3rd-place Leave (Page 1 laurel=3) -> Play Again (Page 2 scoreboard=3)
        now = [100.0]

        def _clock() -> float:
            return now[0]

        def _sleep(dt: float) -> None:
            now[0] += dt

        with tempfile.TemporaryDirectory() as td:
            fr = FlightRecorder(session_dir=Path(td) / "s1")
            tr = ShadowStateTracker(ruler="dagger_duchess")
            tr.state.round_number = 6
            tr.state.player_hp = 0
            tr.state.board = {HexCoord(0, 2): OwnedUnit("knight", 2, "dagger")}
            win = _SeqWin([rgb_leave, rgb_leave, rgb_board, rgb_board])
            bot = MergeTacticsBot(
                win,
                reader,
                RoyaleKingBrain(),
                tr,
                DEFAULT_LAYOUT,
                time_fn=_clock,
                sleep_fn=_sleep,
                flight_recorder=fr,
            )
            bot.step()  # 1/2 leave confirm
            bot.step()  # 2/2 leave click -> emits single match_end
            now[0] += 2.5
            bot.step()  # 1/2 play_again confirm
            bot.step()  # 2/2 play_again click -> must NOT emit duplicate match_end!
            fr.stop()

            events = [
                json.loads(line)
                for line in (fr.session_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            match_ends = [e for e in events if e.get("event") == "match_end"]
            self.assertEqual(len(match_ends), 1)
            self.assertEqual(match_ends[0]["place"], 3)
            self.assertEqual(match_ends[0]["round"], 6)
            self.assertIn("0,2", match_ends[0]["board"])
            self.assertEqual(len(win.taps), 2)
            self.assertEqual(bot.trophy_ledger.places[3], 1)
            self.assertEqual(bot.trophy_ledger.matches, 1)

        # Case B: Occluded Page 1 Leave (laurel wiped) -> Page 2 Scoreboard recovers place=3 in ONE match_end!
        rgb_leave_occluded = rgb_leave.copy()
        rgb_leave_occluded[160:640, 140:470] = 30
        now[0] = 200.0
        with tempfile.TemporaryDirectory() as td2:
            fr2 = FlightRecorder(session_dir=Path(td2) / "s2")
            tr2 = ShadowStateTracker(ruler="dagger_duchess")
            tr2.state.round_number = 5
            tr2.state.board = {HexCoord(3, 2): OwnedUnit("musketeer", 2, "dagger")}
            win2 = _SeqWin([rgb_leave_occluded, rgb_leave_occluded, rgb_board, rgb_board])
            bot2 = MergeTacticsBot(
                win2,
                reader,
                RoyaleKingBrain(),
                tr2,
                DEFAULT_LAYOUT,
                time_fn=_clock,
                sleep_fn=_sleep,
                flight_recorder=fr2,
            )
            bot2.step()
            bot2.step()
            now[0] += 2.5
            bot2.step()
            bot2.step()
            fr2.stop()

            events2 = [
                json.loads(line)
                for line in (fr2.session_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            match_ends2 = [e for e in events2 if e.get("event") == "match_end"]
            self.assertEqual(len(match_ends2), 1)
            self.assertEqual(match_ends2[0]["place"], 3)
            self.assertEqual(match_ends2[0]["round"], 5)
            self.assertIn("3,2", match_ends2[0]["board"])


class LeftPanelTraitsTraitDummyAndBankTests(unittest.TestCase):
    def test_replenished_bank_items_bench_troops_left_traits_and_shop_pair_fallback(self) -> None:
        from pathlib import Path
        import cv2
        import numpy as np
        from mt_data import TRAITS, TROOPS
        from mt_vision import DEFAULT_BANK_PATH, ScreenReader, _TRAIT_PAIR_TO_TROOP

        self.assertEqual(len(_TRAIT_PAIR_TO_TROOP), len(TROOPS))
        with np.load(DEFAULT_BANK_PATH) as b:
            item_ids = set(str(x) for x in b["item_ids"].tolist())
            bench_ids = set(str(x) for x in b["bench_troop_ids"].tolist())
            left_tr_ids = set(str(x) for x in b["left_trait_ids"].tolist())

        self.assertEqual(left_tr_ids, set(TRAITS.keys()))
        for expected_item in (
            "battle_healers_blessing",
            "archer_queens_cape",
            "fishermans_hook",
            "legendary_lance",
            "princes_lance",
            "dagger",
        ):
            self.assertIn(expected_item, item_ids)
        for expected_bench in ("archer_queen", "princess", "witch"):
            self.assertIn(expected_bench, bench_ids)

        sr = ScreenReader()
        real_items = [
            ("runs/flight_recorder/session_rec08/frames/f0072_m1_r4_unknown_unit.jpg", "battle_healers_blessing"),
            ("runs/flight_recorder/session_rec08/frames/f0110_m2_r5_unknown_unit.jpg", "archer_queens_cape"),
            ("runs/flight_recorder/session_rec09/frames/f0482_m7_r2_unknown_unit.jpg", "fishermans_hook"),
            ("runs/flight_recorder/session_rec12/frames/f0250_m3_r6_unknown_unit.jpg", "princes_lance"),
        ]
        for rel_p, exp_iid in real_items:
            p = Path(rel_p)
            if p.is_file():
                rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
                has_i, got_iid = sr._read_inventory(rgb)
                self.assertTrue(has_i)
                self.assertEqual(got_iid, exp_iid)

        # Shop (trait_left, trait_right, cost) fallback identifies full shop cards even if portrait is occluded
        p_131 = Path("runs/flight_recorder/session_rec09/frames/f0131_m0_r1_unknown_unit.jpg")
        if p_131.is_file():
            rgb_131 = cv2.cvtColor(cv2.imread(str(p_131)), cv2.COLOR_BGR2RGB)
            obs_131 = sr.read(rgb_131)
            self.assertEqual(obs_131.bench_slots[4].troop_id, "princess")
            self.assertEqual(obs_131.active_trait_counts.get("blaster"), 2)
            self.assertEqual(obs_131.active_trait_counts.get("goblin"), 2)
            self.assertEqual(obs_131.active_trait_counts.get("clan"), 2)
            self.assertGreaterEqual(len(obs_131.active_trait_counts), 8)

            # Quest-unlocked shop card fallback: on f0076 shop[2] (cost 3), mask portrait and paste
            # (ace, blaster) trait icons (Executioner, cost 3, absent from portrait bank) -> resolves "executioner"!
            p_76 = Path("runs/flight_recorder/session_rec13/frames/f0076_m0_r8_round_deploy_end.jpg")
            if p_76.is_file():
                rgb_76 = cv2.cvtColor(cv2.imread(str(p_76)), cv2.COLOR_BGR2RGB)
                rgb_quest_card = rgb_76.copy()
                px0, py0, px1, py1 = sr._r_shop_portraits[2]
                rgb_quest_card[py0:py1, px0:px1] = 90
                tl2 = sr._r_shop_trait_left[2]
                tr2 = sr._r_shop_trait_right[2]
                ace_ic = rgb_76[806:830, 23:47]
                bls_r = sr._r_shop_trait_right[0]
                bls_ic = rgb_76[bls_r[1]:bls_r[3], bls_r[0]:bls_r[2]]
                rgb_quest_card[tl2[1]:tl2[3], tl2[0]:tl2[2]] = cv2.resize(ace_ic, (tl2[2] - tl2[0], tl2[3] - tl2[1]))
                rgb_quest_card[tr2[1]:tr2[3], tr2[0]:tr2[2]] = cv2.resize(bls_ic, (tr2[2] - tr2[0], tr2[3] - tr2[1]))
                obs_qc = sr.read(rgb_quest_card)
                self.assertEqual(obs_qc.shop[2].troop_id, "executioner")

    def test_f0076_reads_3_of_4_ace_infers_trait_dummy_and_deploys_pekka_for_4_ace(self) -> None:
        from pathlib import Path
        import cv2
        from mt_state import ShadowStateTracker
        from mt_vision import ScreenReader

        p_76 = Path("runs/flight_recorder/session_rec13/frames/f0076_m0_r8_round_deploy_end.jpg")
        if not p_76.is_file():
            self.skipTest("f0076 fixture not present on disk")

        sr = ScreenReader()
        rgb = cv2.cvtColor(cv2.imread(str(p_76)), cv2.COLOR_BGR2RGB)
        obs = sr.read(rgb)

        self.assertEqual(obs.mode, ScreenMode.DEPLOY)
        self.assertEqual(obs.active_trait_counts.get("ace"), 3)
        self.assertEqual(obs.active_trait_counts.get("assassin"), 3)
        self.assertEqual(obs.active_trait_counts.get("noble"), 2)
        self.assertEqual(obs.active_trait_counts.get("blaster"), 2)
        self.assertEqual(obs.active_trait_counts.get("forest"), 2)
        self.assertEqual(obs.active_trait_counts.get("ranger"), 1)
        self.assertEqual(obs.active_trait_counts.get("tank"), 1)

        tr = ShadowStateTracker(ruler="dagger_duchess")
        tr.state.round_number = 8
        tr.state.team_cap = 6
        tr.state.chosen_quests = ["trait_dummy"]
        tr.state.board = {
            HexCoord(0, 0): OwnedUnit("bandit", 1, None),
            HexCoord(0, 3): OwnedUnit("mega_knight", 2, None),
            HexCoord(0, 4): OwnedUnit("mini_pekka", 2, None),
            HexCoord(3, 0): OwnedUnit("firecracker", 2, None),
            HexCoord(3, 2): OwnedUnit("musketeer", 2, "dagger"),
            HexCoord(3, 3): OwnedUnit("princess", 2, None),
        }
        tr._board_modifiers[HexCoord(3, 4)] = OwnedUnit("trait_dummy", 1, None)
        tr.state.bench = [
            OwnedUnit("pekka", 1, None),
            OwnedUnit("musketeer", 1, None),
            None,
            None,
            OwnedUnit("magic_archer", 1, None),
        ]

        tr.reconcile(obs)
        tr.reconcile(obs)
        self.assertEqual(tr.state.dummy_traits, ("ace", "assassin"))

        brain = RoyaleKingBrain()
        act = brain.choose_action(obs, tr.state)
        self.assertEqual(act.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(act.bench_slot, 0)
        self.assertEqual(act.target_hex, HexCoord(0, 0))

    def test_scouting_left_column_reads_real_lattice_traits_on_f0029(self) -> None:
        from pathlib import Path
        import cv2
        from mt_vision import ScreenReader

        p_29 = Path("runs/flight_recorder/session_rec04/frames/f0029_m0_r5_scout_enemy_item.jpg")
        if not p_29.is_file():
            self.skipTest("f0029 fixture not present on disk")

        sr = ScreenReader()
        rgb = cv2.cvtColor(cv2.imread(str(p_29)), cv2.COLOR_BGR2RGB)
        obs = sr.read(rgb)
        self.assertEqual(obs.mode, ScreenMode.SCOUTING)
        for tr_name in ("tank", "warrior", "ace", "noble"):
            self.assertIn(tr_name, obs.scouted_active_traits)

    def test_league_env_returns_equipped_item_to_inventory_on_board_to_bench_and_swap(self) -> None:
        from mt_league_env import FourPlayerLobbyEnv

        scripted_actions = [
            BotAction(
                kind=ActionKind.BENCH_TO_BOARD,
                bench_slot=0,
                target_hex=HexCoord(3, 2),
                reason="swap pekka onto archer carrying dagger",
            ),
            BotAction(
                kind=ActionKind.EQUIP_ITEM,
                target_hex=HexCoord(3, 2),
                reason="re-equip returned dagger onto pekka",
            ),
            BotAction(
                kind=ActionKind.BOARD_TO_BENCH,
                source_hex=HexCoord(3, 2),
                bench_slot=1,
                reason="bench pekka -> dagger returns to inventory",
            ),
            BotAction(kind=ActionKind.WAIT, reason="done"),
        ]
        seen_after_each: list[tuple[str | None, str | None, str | None]] = []

        class _ScriptBrain:
            def __init__(self) -> None:
                self.i = 0

            def choose_action(self, obs: ScreenObservation, state: MatchShadowState) -> BotAction:
                if self.i > 0:
                    b0 = state.bench[0].item_id if state.bench[0] is not None else None
                    b1 = state.bench[1].item_id if state.bench[1] is not None else None
                    seen_after_each.append((state.inventory_item_id, b0, b1))
                act = scripted_actions[self.i]
                self.i += 1
                return act

        env = FourPlayerLobbyEnv(
            [_ScriptBrain(), RoyaleKingBrain(), RoyaleKingBrain(), RoyaleKingBrain()],
            rulers=("dagger_duchess", "royale_king", "royale_king", "royale_king"),
            arena_modifier="trait_dummy",
            seed=7,
        )
        rt = env.seats[0]
        rt.dummy_traits = ("ace", "assassin")
        rt.state.team_cap = 2
        rt.state.inventory_item_id = None
        dummy_entry = {
            c: u for c, u in rt.state.board.items() if u.troop_id == "trait_dummy"
        }
        rt.state.board = dict(dummy_entry)
        rt.state.board[HexCoord(3, 2)] = OwnedUnit("archer", 1, "dagger")
        rt.state.board[HexCoord(0, 2)] = OwnedUnit("knight", 1, None)
        rt.state.bench = [OwnedUnit("pekka", 2, None), None, None, None, None]

        env._execute_deploy_turn(rt, round_number=1, next_opp_seat=1)
        # After step 0 (swap): dagger returned to inventory, benched archer has None
        self.assertEqual(seen_after_each[0], ("dagger", None, None))
        # After step 1 (equip onto pekka): inventory cleared
        self.assertEqual(seen_after_each[1], (None, None, None))
        # After step 2 (board_to_bench pekka): dagger returned to inventory, benched pekka has None
        self.assertEqual(seen_after_each[2], ("dagger", None, None))

        obs0 = env._build_observation(rt, round_number=1, next_opp_seat=1, time_left=20)
        self.assertEqual(rt.state.dummy_traits, ("ace", "assassin"))
        # Auto-deploy put bench[0] archer back onto board alongside knight + trait_dummy('ace','assassin')
        self.assertGreaterEqual(obs0.active_trait_counts.get("ace", 0), 1)
        self.assertGreaterEqual(obs0.active_trait_counts.get("assassin", 0), 1)
        self.assertEqual(obs0.active_trait_counts.get("noble"), 1)
        self.assertEqual(obs0.active_trait_counts.get("tank"), 1)

