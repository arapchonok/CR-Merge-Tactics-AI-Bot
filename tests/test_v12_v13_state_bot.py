from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from contracts import (
    ActionKind,
    ArenaOrb,
    BotAction,
    HexCoord,
    OpponentSlotReading,
    OwnedUnit,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
from mt_bot import (
    RULER_CHOICES,
    FlightRecorder,
    MergeTacticsBot,
    build_parser,
    detect_post_match_action,
    detect_ruler_from_pedestal,
    detect_ruler_from_pedestal_with_strength,
)
from mt_layout import DEFAULT_LAYOUT, crop_video_to_client
from mt_state import NON_CAP_BUILDINGS, ShadowStateTracker


REPO_ROOT = Path(__file__).resolve().parents[1]
V1_RECORDING = REPO_ROOT / "video01.mp4"
V12_RECORDING = REPO_ROOT / "video12.mp4"
V13_RECORDING = REPO_ROOT / "video13.mp4"
ABAZ_RECORDING = REPO_ROOT / "abaz.mp4"


def _bench_readings(
    mapping: dict[int, SlotReading] | None = None,
) -> tuple[SlotReading, ...]:
    mapping = mapping or {}
    return tuple(mapping.get(i, SlotReading(occupied=False)) for i in range(5))


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self._t = start

    def now(self) -> float:
        return self._t

    def sleep(self, dt: float) -> None:
        self._t += max(0.0, float(dt))


class _FakeWindow:
    def __init__(
        self,
        frames: list[np.ndarray] | None = None,
        bounds: tuple[int, int, int, int] = (0, 0, 608, 1094),
    ) -> None:
        self._frames = list(frames) if frames else [
            np.zeros((1094, 608, 3), dtype=np.uint8)
        ]
        self._idx = 0
        self.bounds = bounds
        self.taps: list[tuple[float, float]] = []
        self.drags: list[tuple[tuple[float, float], tuple[float, float]]] = []

    def capture(self) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return frame, self.bounds

    def tap(
        self, bounds: tuple[int, int, int, int], norm_pt: tuple[float, float]
    ) -> None:
        self.taps.append((round(float(norm_pt[0]), 4), round(float(norm_pt[1]), 4)))

    def drag(
        self,
        bounds: tuple[int, int, int, int],
        start_pt: tuple[float, float],
        end_pt: tuple[float, float],
    ) -> None:
        self.drags.append(
            (
                (round(float(start_pt[0]), 4), round(float(start_pt[1]), 4)),
                (round(float(end_pt[0]), 4), round(float(end_pt[1]), 4)),
            )
        )

    def key_down(self, code: int) -> bool:
        return False


class _ScriptedReader:
    def __init__(self, observations: list[ScreenObservation]) -> None:
        self._obs = list(observations)
        self._idx = 0
        self.reset_calls = 0

    def read(self, frame: object) -> ScreenObservation:
        res = self._obs[min(self._idx, len(self._obs) - 1)]
        self._idx += 1
        return res

    def reset_match_cache(self) -> None:
        self.reset_calls += 1


class _ScriptedBrain:
    def __init__(self, actions: list[BotAction] | BotAction) -> None:
        if isinstance(actions, BotAction):
            self._actions = [actions]
        else:
            self._actions = list(actions)
        self._idx = 0
        self.last_obs: ScreenObservation | None = None
        self.reset_calls = 0

    def choose_action(
        self, obs: ScreenObservation, state: object
    ) -> BotAction:
        self.last_obs = obs
        act = self._actions[min(self._idx, len(self._actions) - 1)]
        self._idx += 1
        return act

    def reset_match_state(self) -> None:
        self.reset_calls += 1


def _make_synthetic_popup_frame(stars: int) -> np.ndarray:
    """Build a realistic 608x1094 dark-slate unit popup frame with 1..4 header stars and green Sell button."""
    frame = np.full((1094, 608, 3), (85, 130, 65), dtype=np.uint8)
    # Dark slate-grey right-hand popup panel (x=280..592, y=132..575)
    frame[132:575, 280:592] = (54, 62, 74)
    # Green Sell button matching unit_popup_sell_1btn_rect (x=368..511, y=476..527) with white "Sell" text
    frame[476:527, 368:511] = (52, 205, 78)
    frame[493:510, 415:465] = (245, 250, 245)

    # Render N stars in popup header band (y=169..183) starting near x=425 with 21px stride
    star_color = (250, 215, 75) if stars < 4 else (140, 245, 255)
    for idx in range(stars):
        cx = 432 + idx * 21
        x0 = max(419, cx - 7)
        x1 = min(512, cx + 8)
        frame[169:183, x0:x1] = star_color
    return frame


class TestV12V13BuildingAndCapAccounting(unittest.TestCase):
    def test_non_cap_buildings_routed_to_board_modifiers_never_state_board(self) -> None:
        expected_buildings = {
            "mortar",
            "cannon",
            "tesla",
            "inferno_tower",
            "x_bow",
            "xbow",
            "bomb_tower",
            "elixir_collector",
            "trait_dummy",
        }
        self.assertTrue(expected_buildings.issubset(NON_CAP_BUILDINGS))

        for b_id in sorted(expected_buildings):
            tracker = ShadowStateTracker()
            b_hex = HexCoord(3, 2)
            t_hex = HexCoord(0, 2)
            obs = ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=1,
                team_deployed=1,
                team_cap=2,
                arena_modifier="building_training",
                board_slots={
                    t_hex: SlotReading(True, 1, "knight"),
                    b_hex: SlotReading(True, 1, b_id),
                },
            )
            tracker.reconcile(obs)
            state = tracker.reconcile(obs)
            self.assertIn(t_hex, state.board)
            self.assertNotIn(b_hex, state.board, f"{b_id} leaked into state.board")
            self.assertEqual(len(state.board), 1)
            self.assertIn(b_hex, tracker.board_modifiers)
            self.assertEqual(tracker.board_modifiers[b_hex].troop_id, b_id)

        # Also verify BENCH_TO_BOARD with a building ID routes directly to board_modifiers
        tracker = ShadowStateTracker()
        tracker.state.bench[0] = OwnedUnit("mortar", 2)
        tracker.record_action(
            BotAction(
                kind=ActionKind.BENCH_TO_BOARD,
                bench_slot=0,
                target_hex=HexCoord(3, 2),
            )
        )
        self.assertNotIn(HexCoord(3, 2), tracker.state.board)
        self.assertIn(HexCoord(3, 2), tracker.board_modifiers)
        self.assertEqual(tracker.board_modifiers[HexCoord(3, 2)].troop_id, "mortar")
        self.assertIsNone(tracker.state.bench[0])

    def test_misclassified_mortar_isolated_to_board_modifiers_when_exceeding_team_deployed(
        self,
    ) -> None:
        """Under Building Training, if Mortar's 3D sprite is misclassified as 'pekka' or 'executioner'
        while HUD reads 2/3, isolate Mortar into board_modifiers after 2 DEPLOY frames so 3rd troop deploys."""
        tracker = ShadowStateTracker()
        h_k = HexCoord(0, 1)
        h_a = HexCoord(3, 0)
        h_m = HexCoord(3, 2)  # Passive Mortar misclassified as quest troop 'pekka'

        tracker.state.bench[0] = OwnedUnit("knight", 1)
        tracker.state.bench[1] = OwnedUnit("archer", 1)
        tracker.record_action(
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=h_k)
        )
        tracker.record_action(
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=1, target_hex=h_a)
        )

        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=2,
            team_cap=3,
            arena_modifier="building_training",
            board_slots={
                h_k: SlotReading(True, 1, "knight"),
                h_a: SlotReading(True, 1, "archer"),
                h_m: SlotReading(True, 1, "pekka"),
            },
        )
        tracker.reconcile(obs)
        state = tracker.reconcile(obs)

        self.assertEqual(len(state.board), 2)
        self.assertIn(h_k, state.board)
        self.assertIn(h_a, state.board)
        self.assertNotIn(h_m, state.board)
        self.assertIn(h_m, tracker.board_modifiers)
        self.assertEqual(tracker.board_modifiers[h_m].troop_id, "mortar")
        # False quest-troop unlock from misclassified Mortar must be pruned
        self.assertNotIn("pekka", state.unlocked_quest_troops)

        # Subsequent DEPLOY frames must keep h_m in board_modifiers (no flip-flop back to state.board)
        for _ in range(4):
            state = tracker.reconcile(obs)
            self.assertEqual(len(state.board), 2)
            self.assertNotIn(h_m, state.board)
            self.assertIn(h_m, tracker.board_modifiers)

    def test_v13_m1_mortar_deployed_as_unknown_isolated_over_confirmed_troops(
        self,
    ) -> None:
        tracker = ShadowStateTracker()
        h_m = HexCoord(0, 0)
        h_g = HexCoord(1, 1)
        h_b = HexCoord(0, 3)

        tracker.state.arena_modifier = "building_training"
        tracker.state.bench[0] = OwnedUnit("unknown", 1)
        tracker.state.bench[1] = OwnedUnit("goblin", 1)
        tracker.state.bench[2] = OwnedUnit("barbarian", 1)

        tracker.record_action(
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=h_m)
        )
        tracker.record_action(
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=1, target_hex=h_g)
        )
        tracker.record_action(
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=2, target_hex=h_b)
        )

        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=2,
            team_cap=3,
            arena_modifier="building_training",
            board_slots={
                h_m: SlotReading(True, 1, "executioner"),
                h_g: SlotReading(True, 1, "goblin"),
                h_b: SlotReading(True, 1, "barbarian"),
            },
        )
        tracker.reconcile(obs)
        state = tracker.reconcile(obs)

        self.assertEqual(len(state.board), 2)
        self.assertIn(h_g, state.board)
        self.assertIn(h_b, state.board)
        self.assertNotIn(h_m, state.board)
        self.assertIn(h_m, tracker.board_modifiers)

    def test_immovable_board_hex_board_to_bench_and_move_on_board_rolls_back_and_isolates(
        self,
    ) -> None:
        """Reproduces V13 f=8885..8940: failed BOARD_TO_BENCH / MOVE_ON_BOARD on an immovable or phantom
        board hex rolls back phantom bench/board mutations and isolates the hex after 2 attempts."""
        tracker = ShadowStateTracker()
        h_real = HexCoord(0, 0)
        h_phantom = HexCoord(1, 0)
        tracker.state.board = {
            h_real: OwnedUnit("mini_pekka", 3),
            h_phantom: OwnedUnit("unknown", 1),
        }
        tracker._confirmed_troop_hexes.add(h_real)

        obs_still_there = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            team_deployed=None,  # Even when HUD badge is unreadable!
            team_cap=5,
            bench_slots=_bench_readings(),
            board_slots={
                h_real: SlotReading(True, 3, "mini_pekka"),
                h_phantom: SlotReading(True, 1, None),
            },
        )

        # Attempt 1: BOARD_TO_BENCH h_phantom -> B4 fails on screen
        tracker.record_action(
            BotAction(ActionKind.BOARD_TO_BENCH, source_hex=h_phantom, bench_slot=4)
        )
        self.assertIsNotNone(tracker.state.bench[4])
        tracker.reconcile(obs_still_there)
        # Phantom B4 unit MUST be rolled back so bench never falsely fills to 5/5!
        self.assertIsNone(tracker.state.bench[4])
        self.assertIn(h_phantom, tracker.state.board)

        # Attempt 2: MOVE_ON_BOARD h_phantom -> (2, 0) also fails on screen -> marked immovable modifier!
        tracker.record_action(
            BotAction(
                ActionKind.MOVE_ON_BOARD,
                source_hex=h_phantom,
                target_hex=HexCoord(2, 0),
            )
        )
        tracker.reconcile(obs_still_there)
        self.assertNotIn(HexCoord(2, 0), tracker.state.board)
        self.assertNotIn(h_phantom, tracker.state.board)
        self.assertIn(h_phantom, tracker.board_modifiers)
        self.assertIn(h_phantom, tracker._immovable_board_hexes)

    def test_single_frame_hud_ocr_dip_under_force_does_not_demote_confirmed_troops(
        self,
    ) -> None:
        tracker = ShadowStateTracker()
        coords = [HexCoord(0, 1), HexCoord(0, 3), HexCoord(3, 2)]
        for idx, c in enumerate(coords):
            tid = ("knight", "valkyrie", "musketeer")[idx]
            tracker.state.bench[0] = OwnedUnit(tid, 2)
            tracker.record_action(
                BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=c)
            )

        obs_glitch = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=2,  # 1-frame OCR dip from 3/3 -> 2/3
            team_cap=3,
            arena_modifier="trade_training",
            board_slots={
                coords[0]: SlotReading(True, 2, "knight"),
                coords[1]: SlotReading(True, 2, "valkyrie"),
                coords[2]: SlotReading(True, 2, "musketeer"),
            },
        )
        tracker.reconcile(obs_glitch, force=True)
        self.assertEqual(len(tracker.state.board), 3)
        self.assertEqual(len(tracker.board_modifiers), 0)


class TestV12V13IroncladThreeAndFourStarProtection(unittest.TestCase):
    def test_three_star_plus_three_star_merges_to_four_star_and_stops_at_four(
        self,
    ) -> None:
        tracker = ShadowStateTracker()
        h0 = HexCoord(0, 1)
        tracker.state.board[h0] = OwnedUnit("dark_prince", 3, item_id="princes_lance")
        tracker.state.bench[0] = OwnedUnit("dark_prince", 3)
        merged = tracker._resolve_merges()
        self.assertTrue(merged)
        self.assertEqual(tracker.state.board[h0].stars, 4)
        self.assertEqual(tracker.state.board[h0].item_id, "princes_lance")
        self.assertIsNone(tracker.state.bench[0])

        # Two 4* units must never merge to 5*
        tracker.state.bench[0] = OwnedUnit("dark_prince", 4)
        self.assertFalse(tracker._resolve_merges())
        self.assertEqual(tracker.state.board[h0].stars, 4)
        self.assertEqual(tracker.state.bench[0].stars, 4)

    def test_passive_four_star_pancake_upgrade_and_ironclad_no_downgrade_on_board_and_bench(
        self,
    ) -> None:
        """Reproduces V13 f=8685..8950: Mini P.E.K.K.A pancake upgrades 3* Dark Prince -> 4* on board
        after 3 consistent DEPLOY frames (preventing 1-frame phantom spikes), resists transient / unlabeled
        1* noise on board and bench, and recovers only after 6 consistent matching-ID DEPLOY readings."""
        tracker = ShadowStateTracker()
        h_dp = HexCoord(0, 1)
        tracker.state.board[h_dp] = OwnedUnit("dark_prince", 3)
        tracker.state.bench[2] = OwnedUnit("goblin", 3)

        # Mini P.E.K.K.A pancake upgrades Dark Prince to 4* after 3 consistent DEPLOY readings
        obs_pancake = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            team_deployed=1,
            team_cap=5,
            bench_slots=_bench_readings({2: SlotReading(True, 3, "goblin")}),
            board_slots={h_dp: SlotReading(True, 4, "dark_prince")},
        )
        for _ in range(2):
            tracker.reconcile(obs_pancake)
            self.assertEqual(tracker.state.board[h_dp].stars, 3)
        tracker.reconcile(obs_pancake)
        self.assertEqual(tracker.state.board[h_dp].stars, 4)

        # 15 frames of unlabeled / occluded 1* noise NEVER downgrade 4* board or 3* bench
        obs_unlabeled_noisy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            team_deployed=1,
            team_cap=5,
            bench_slots=_bench_readings({2: SlotReading(True, 1, None)}),
            board_slots={h_dp: SlotReading(True, 1, None)},
        )
        for step_i in range(15):
            tracker.reconcile(obs_unlabeled_noisy, force=(step_i % 2 == 0))
            self.assertEqual(tracker.state.board[h_dp].stars, 4)
            self.assertEqual(tracker.state.bench[2].stars, 3)

        # Transient matching-ID noise (<6 frames) also does NOT downgrade 4* board
        obs_match_noisy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            team_deployed=1,
            team_cap=5,
            bench_slots=_bench_readings({2: SlotReading(True, 1, None)}),
            board_slots={h_dp: SlotReading(True, 1, "dark_prince")},
        )
        for step_i in range(5):
            tracker.reconcile(obs_match_noisy, force=(step_i % 2 == 0))
            self.assertEqual(tracker.state.board[h_dp].stars, 4)
            self.assertEqual(tracker.state.bench[2].stars, 3)

        # Swap 4* Dark Prince to bench B0 and subject bench B0 to 15 unlabeled 1* occlusion frames
        tracker.record_action(
            BotAction(ActionKind.BOARD_TO_BENCH, source_hex=h_dp, bench_slot=0)
        )
        obs_bench_unlabeled = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            team_deployed=0,
            team_cap=5,
            bench_slots=_bench_readings(
                {
                    0: SlotReading(True, 1, None),
                    2: SlotReading(True, 1, None),
                }
            ),
            board_slots={},
        )
        for step_i in range(15):
            tracker.reconcile(obs_bench_unlabeled, force=(step_i % 3 == 0))
            self.assertEqual(tracker.state.bench[0].stars, 4)
            self.assertEqual(tracker.state.bench[2].stars, 3)

    def test_bench_full_banner_in_deploy_and_battle_preserves_ge2_and_upgrades_ge3(
        self,
    ) -> None:
        for mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE):
            tracker = ShadowStateTracker()
            tracker.state.bench = [
                OwnedUnit("valkyrie", 2),
                OwnedUnit("dark_prince", 3),
                OwnedUnit("goblin", 1),
                None,
                None,
            ]
            obs_banner = ScreenObservation(
                mode=mode,
                round_number=4,
                bench_full_banner=True,
                bench_slots=_bench_readings(
                    {
                        0: SlotReading(False),  # Occluded 2* valkyrie must NOT become unknown 1*
                        1: SlotReading(True, 4, "dark_prince"),  # 4* requires 3 DEPLOY frames; blocked in BATTLE
                        2: SlotReading(True, 3, "goblin"),  # 3* requires 3 DEPLOY frames; blocked in BATTLE
                        3: SlotReading(True, 2, "archer"),
                        4: SlotReading(False),
                    }
                ),
            )
            state = tracker.reconcile(obs_banner)
            self.assertEqual(state.bench[0], OwnedUnit("valkyrie", 2))
            self.assertEqual(state.bench[1], OwnedUnit("dark_prince", 3))
            self.assertEqual(state.bench[2], OwnedUnit("goblin", 1))
            self.assertEqual(state.bench[3], OwnedUnit("archer", 2))
            self.assertIsNone(state.bench[4])
            # 2 more consistent frames: DEPLOY upgrades to 4*/3*, BATTLE stays protected
            tracker.reconcile(obs_banner)
            state = tracker.reconcile(obs_banner)
            if mode == ScreenMode.DEPLOY:
                self.assertEqual(state.bench[1], OwnedUnit("dark_prince", 4))
                self.assertEqual(state.bench[2], OwnedUnit("goblin", 3))
            else:
                self.assertEqual(state.bench[1], OwnedUnit("dark_prince", 3))
                self.assertEqual(state.bench[2], OwnedUnit("goblin", 1))

    def test_execute_action_sell_bench_hard_guard_refuses_pretap_for_3star_and_4star(
        self,
    ) -> None:
        clock = _FakeClock(200.0)

        # Case A: Tracked state.bench[idx] is 3* or 4* (even if obs read stars=1)
        for protected_stars in (3, 4):
            win = _FakeWindow()
            tracker = ShadowStateTracker()
            tracker.state.bench[2] = OwnedUnit("dark_prince", protected_stars)
            obs = ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=5,
                bench_slots=_bench_readings({2: SlotReading(True, 1, None)}),
            )
            logs: list[str] = []
            bot = MergeTacticsBot(
                win,
                _ScriptedReader([obs]),
                _ScriptedBrain(BotAction(ActionKind.SELL_BENCH, bench_slot=2)),
                tracker,
                DEFAULT_LAYOUT,
                sleep_fn=clock.sleep,
                time_fn=clock.now,
                log_fn=logs.append,
            )
            executed = bot.execute_action(
                BotAction(ActionKind.SELL_BENCH, bench_slot=2), win.bounds, obs
            )
            self.assertFalse(executed)
            self.assertEqual(len(win.taps), 0, "Pre-tap guard must make ZERO taps")
            self.assertEqual(
                tracker.state.bench[2], OwnedUnit("dark_prince", protected_stars)
            )
            self.assertGreater(bot._sell_cooldown_until.get(2, 0.0), clock.now())
            self.assertTrue(any("Refused SELL_BENCH" in msg for msg in logs))

        # Case B: Tracked state.bench[idx] is 'unknown' 1*, but obs.bench_slots[idx].stars >= 3
        win = _FakeWindow()
        tracker = ShadowStateTracker()
        tracker.state.bench[1] = OwnedUnit("unknown", 1)
        obs_3star = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            bench_slots=_bench_readings({1: SlotReading(True, 3, "mini_pekka")}),
        )
        bot = MergeTacticsBot(
            win,
            _ScriptedReader([obs_3star]),
            _ScriptedBrain(BotAction(ActionKind.SELL_BENCH, bench_slot=1)),
            tracker,
            DEFAULT_LAYOUT,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )
        executed = bot.execute_action(
            BotAction(ActionKind.SELL_BENCH, bench_slot=1), win.bounds, obs_3star
        )
        self.assertFalse(executed)
        self.assertEqual(len(win.taps), 0)
        self.assertEqual(tracker.state.bench[1].stars, 3)

    def test_execute_action_sell_bench_hard_guard_aborts_popup_on_synthetic_and_post_obs_ge3(
        self,
    ) -> None:
        clock = _FakeClock(300.0)
        dismiss_pt = (
            round(DEFAULT_LAYOUT.unit_popup_dismiss_point[0], 4),
            round(DEFAULT_LAYOUT.unit_popup_dismiss_point[1], 4),
        )
        bench2_pt = (
            round(DEFAULT_LAYOUT.bench_slot_centers[2][0], 4),
            round(DEFAULT_LAYOUT.bench_slot_centers[2][1], 4),
        )

        # Verify popup header star detector across 1*, 2*, 3*, 4* synthetic popup frames
        probe_bot = MergeTacticsBot(layout=DEFAULT_LAYOUT)
        for s in (1, 2, 3, 4):
            self.assertEqual(
                probe_bot._detect_unit_popup_stars(_make_synthetic_popup_frame(s)), s
            )

        # Case 1: Pre-tap state & obs say 1*, post-tap UNIT_POPUP frame reveals 3* or 4* header!
        for popup_stars in (3, 4):
            popup_frame = _make_synthetic_popup_frame(popup_stars)
            win = _FakeWindow(frames=[popup_frame])
            tracker = ShadowStateTracker()
            tracker.state.bench[2] = OwnedUnit("dark_prince", 1)
            pre_obs = ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=5,
                bench_slots=_bench_readings({2: SlotReading(True, 1, "dark_prince")}),
            )
            # ScreenReader returns empty bench_slots when mode == UNIT_POPUP
            popup_obs = ScreenObservation(
                mode=ScreenMode.UNIT_POPUP,
                unit_popup_open=True,
                bench_slots=_bench_readings(),
            )
            bot = MergeTacticsBot(
                win,
                _ScriptedReader([popup_obs]),
                _ScriptedBrain(BotAction(ActionKind.WAIT)),
                tracker,
                DEFAULT_LAYOUT,
                sleep_fn=clock.sleep,
                time_fn=clock.now,
            )
            executed = bot.execute_action(
                BotAction(ActionKind.SELL_BENCH, bench_slot=2), win.bounds, pre_obs
            )
            self.assertFalse(executed)
            # Must tap bench slot once to open, then tap neutral grass dismiss point — NEVER Sell!
            self.assertEqual(win.taps, [bench2_pt, dismiss_pt])
            self.assertEqual(tracker.state.bench[2].stars, popup_stars)

        # Case 2: Blank mock frame, but post_obs.bench_slots[2].stars == 3 -> still aborts & dismisses!
        win = _FakeWindow()
        tracker = ShadowStateTracker()
        tracker.state.bench[2] = OwnedUnit("pekka", 1)
        pre_obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            bench_slots=_bench_readings({2: SlotReading(True, 1, "pekka")}),
        )
        post_obs = ScreenObservation(
            mode=ScreenMode.UNIT_POPUP,
            unit_popup_open=True,
            bench_slots=_bench_readings({2: SlotReading(True, 3, "pekka")}),
        )
        bot = MergeTacticsBot(
            win,
            _ScriptedReader([post_obs]),
            _ScriptedBrain(BotAction(ActionKind.WAIT)),
            tracker,
            DEFAULT_LAYOUT,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )
        executed = bot.execute_action(
            BotAction(ActionKind.SELL_BENCH, bench_slot=2), win.bounds, pre_obs
        )
        self.assertFalse(executed)
        self.assertEqual(win.taps, [bench2_pt, dismiss_pt])
        self.assertEqual(tracker.state.bench[2].stars, 3)

        # Case 3: Genuine 1* popup still clicks Sell button normally!
        win_1s = _FakeWindow(frames=[_make_synthetic_popup_frame(1)])
        tracker_1s = ShadowStateTracker()
        tracker_1s.state.bench[2] = OwnedUnit("knight", 1)
        pre_obs_1s = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            bench_slots=_bench_readings({2: SlotReading(True, 1, "knight")}),
        )
        popup_obs_1s = ScreenObservation(
            mode=ScreenMode.UNIT_POPUP,
            unit_popup_open=True,
            bench_slots=_bench_readings(),
        )
        bot_1s = MergeTacticsBot(
            win_1s,
            _ScriptedReader([popup_obs_1s]),
            _ScriptedBrain(BotAction(ActionKind.WAIT)),
            tracker_1s,
            DEFAULT_LAYOUT,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )
        executed_1s = bot_1s.execute_action(
            BotAction(ActionKind.SELL_BENCH, bench_slot=2), win_1s.bounds, pre_obs_1s
        )
        self.assertTrue(executed_1s)
        self.assertEqual(len(win_1s.taps), 2)
        self.assertNotEqual(win_1s.taps[1], dismiss_pt)
        self.assertIsNone(tracker_1s.state.bench[2])

    @unittest.skipUnless(V13_RECORDING.exists(), "V13 recording mp4 not present locally")
    def test_real_v13_popup_frames_abort_4star_dark_prince_3star_mini_pekka_4star_goblin(
        self,
    ) -> None:
        import cv2

        cap = cv2.VideoCapture(str(V13_RECORDING))
        self.addCleanup(cap.release)

        def _grab_client_rgb(fidx: int) -> np.ndarray:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, bgr = cap.read()
            self.assertTrue(ok, f"Failed to read V13 frame {fidx}")
            client_bgr = crop_video_to_client(bgr)
            return cv2.cvtColor(client_bgr, cv2.COLOR_BGR2RGB)

        dismiss_pt = (
            round(DEFAULT_LAYOUT.unit_popup_dismiss_point[0], 4),
            round(DEFAULT_LAYOUT.unit_popup_dismiss_point[1], 4),
        )
        # f=8950: 4* Dark Prince, f=9420: 3* Mini P.E.K.K.A, f=10800: 4* Goblin
        for fidx, expected_min_stars in ((8950, 4), (9420, 3), (10800, 4)):
            v_frame = _grab_client_rgb(fidx)
            win = _FakeWindow(frames=[v_frame])
            tracker = ShadowStateTracker()
            tracker.state.bench[2] = OwnedUnit("knight", 1)
            pre_obs = ScreenObservation(
                mode=ScreenMode.DEPLOY,
                bench_slots=_bench_readings({2: SlotReading(True, 1, "knight")}),
            )
            popup_obs = ScreenObservation(
                mode=ScreenMode.UNIT_POPUP,
                unit_popup_open=True,
                bench_slots=_bench_readings(),
            )
            clock = _FakeClock(400.0)
            bot = MergeTacticsBot(
                win,
                _ScriptedReader([popup_obs]),
                _ScriptedBrain(BotAction(ActionKind.WAIT)),
                tracker,
                DEFAULT_LAYOUT,
                sleep_fn=clock.sleep,
                time_fn=clock.now,
            )
            detected = bot._detect_unit_popup_stars(v_frame)
            self.assertIsNotNone(detected, f"Frame {fidx} stars not detected")
            self.assertGreaterEqual(detected, expected_min_stars)
            executed = bot.execute_action(
                BotAction(ActionKind.SELL_BENCH, bench_slot=2), win.bounds, pre_obs
            )
            self.assertFalse(executed, f"V13 frame {fidx} MUST abort sell!")
            self.assertEqual(win.taps[-1], dismiss_pt)
            self.assertGreaterEqual(tracker.state.bench[2].stars, expected_min_stars)


class TestV12V13FullBenchBattleAndMultiMatchReset(unittest.TestCase):
    def test_battle_mode_preserves_tracked_bench_across_hidden_hp_bar_frames(
        self,
    ) -> None:
        tracker = ShadowStateTracker()
        expected_bench = [
            OwnedUnit("valkyrie", 2),
            OwnedUnit("dark_prince", 4),
            OwnedUnit("archer_queen", 1),
            OwnedUnit("goblin", 3),
            OwnedUnit("knight", 1),
        ]
        tracker.state.bench = [
            OwnedUnit(u.troop_id, u.stars, u.item_id) for u in expected_bench
        ]
        obs_battle = ScreenObservation(
            mode=ScreenMode.BATTLE,
            round_number=4,
            bench_slots=_bench_readings(),  # Clash Royale hides bench HP bars in BATTLE
            board_slots={},
        )
        for _ in range(20):
            state = tracker.reconcile(obs_battle)
            self.assertEqual(state.bench, expected_bench)

    def test_v13_match1_to_match2_reset_with_7_over_2_ocr_glitch_and_modifier_change(
        self,
    ) -> None:
        """Reproduces exact V13 f=4670 Match 1 -> Match 2 boundary where HUD read round=1, team_cap=2,
        player_hp=11, team_deployed=7 ('1/2'->'7/2') and modifier changed building_training -> trade_training."""
        clock = _FakeClock(500.0)
        win = _FakeWindow()
        tracker = ShadowStateTracker()
        # Populate stale Match 1 state (Round 2 Building Training with Mortar, bench units, quest unlock)
        tracker.state.round_number = 2
        tracker._max_confirmed_round = 2
        tracker.state.team_cap = 3
        tracker._seen_team_cap = True
        tracker.state.player_hp = 4
        tracker.state.arena_modifier = "building_training"
        tracker.state.board = {HexCoord(0, 1): OwnedUnit("barbarian", 2)}
        tracker._board_modifiers[HexCoord(3, 2)] = OwnedUnit("mortar", 2)
        tracker.state.bench[0] = OwnedUnit("goblin", 2)
        tracker.state.unlocked_quest_troops.add("pekka")

        obs_m2_r1 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            team_deployed=7,  # Exact V13 f=4670 '1/2' -> '7/2' OCR glitch!
            team_cap=2,
            player_hp=11,
            arena_modifier="trade_training",
            board_slots={HexCoord(1, 2): SlotReading(True, 1, "knight")},
        )
        reader = _ScriptedReader([obs_m2_r1])
        brain = _ScriptedBrain(BotAction(ActionKind.WAIT))
        bot = MergeTacticsBot(
            win,
            reader,
            brain,
            tracker,
            DEFAULT_LAYOUT,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )
        prev_gen = tracker.match_generation
        bot.step()

        self.assertEqual(tracker.match_generation, prev_gen + 1)
        self.assertEqual(tracker.state.round_number, 1)
        self.assertEqual(tracker.state.team_cap, 2)
        self.assertEqual(tracker.state.arena_modifier, "trade_training")
        self.assertEqual(len(tracker.board_modifiers), 0)
        self.assertTrue(all(slot is None for slot in tracker.state.bench))
        self.assertEqual(len(tracker.state.unlocked_quest_troops), 0)
        self.assertEqual(reader.reset_calls, 1)
        self.assertEqual(brain.reset_calls, 1)

    def test_bench_full_banner_masks_all_non_merging_shop_slots_but_allows_merge_offer(
        self,
    ) -> None:
        clock = _FakeClock(600.0)
        win = _FakeWindow()
        tracker = ShadowStateTracker()
        tracker.state.round_number = 3
        tracker.state.board[HexCoord(0, 2)] = OwnedUnit("knight", 1)
        tracker.state.bench = [
            OwnedUnit("archer", 1),
            OwnedUnit("bomber", 1),
            OwnedUnit("valkyrie", 1),
            OwnedUnit("giant", 1),
            OwnedUnit("musketeer", 1),
        ]
        obs_banner = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            elixir=5,
            team_deployed=1,
            team_cap=3,
            bench_full_banner=True,
            shop=(
                ShopOffer(0, "spear_goblin", 2, affordable=True),
                ShopOffer(1, "knight", 2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(2, "executioner", 3, affordable=True),
            ),
        )
        brain = _ScriptedBrain(BotAction(ActionKind.WAIT))
        bot = MergeTacticsBot(
            win,
            _ScriptedReader([obs_banner]),
            brain,
            tracker,
            DEFAULT_LAYOUT,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )
        bot.step()
        self.assertIsNotNone(brain.last_obs)
        # Non-merging slots 0 and 2 must be masked out; merging slot 1 (knight) remains available!
        self.assertIsNone(brain.last_obs.shop[0].troop_id)
        self.assertFalse(brain.last_obs.shop[0].affordable)
        self.assertEqual(brain.last_obs.shop[1].troop_id, "knight")
        self.assertTrue(brain.last_obs.shop[1].affordable)
        self.assertIsNone(brain.last_obs.shop[2].troop_id)
        self.assertFalse(brain.last_obs.shop[2].affordable)

    def test_orb_tap_opening_unit_popup_arms_extended_12s_orb_cooldown(self) -> None:
        clock = _FakeClock(700.0)
        win = _FakeWindow()
        tracker = ShadowStateTracker()
        orb_pt = (0.50, 0.58)
        obs_deploy_orb = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            arena_orbs=(ArenaOrb(color="blue", center=orb_pt, radius_px=14.0),),
        )
        obs_popup = ScreenObservation(
            mode=ScreenMode.UNIT_POPUP,
            unit_popup_open=True,
        )
        obs_deploy_after = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            arena_orbs=(ArenaOrb(color="blue", center=orb_pt, radius_px=14.0),),
        )
        brain = _ScriptedBrain(
            [
                BotAction(ActionKind.COLLECT_ORB, target_point=orb_pt),
                BotAction(ActionKind.CLOSE_UNIT_POPUP),
                BotAction(ActionKind.WAIT),
            ]
        )
        bot = MergeTacticsBot(
            win,
            _ScriptedReader([obs_deploy_orb, obs_popup, obs_deploy_after]),
            brain,
            tracker,
            DEFAULT_LAYOUT,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )
        bot.step()  # Taps orb
        t_popup = clock.now()
        bot.step()  # Sees UNIT_POPUP -> extends orb cell cooldown to >= 12s!
        cell = bot._orb_cell(orb_pt)
        self.assertGreaterEqual(bot._orb_cooldown_until.get(cell, 0.0), t_popup + 11.5)

        # Advance 5s (past normal 3.5s orb cooldown, still < 12s): orb must remain filtered out!
        clock.sleep(5.0)
        bot.step()
        self.assertEqual(len(brain.last_obs.arena_orbs), 0)

    def test_swap_loop_history_not_cleared_by_orb_elixir_gain_only_elixir_spend(
        self,
    ) -> None:
        bot = MergeTacticsBot(layout=DEFAULT_LAYOUT)
        bot._swap_loop_round = 3
        bot._swap_loop_elixir = 2
        bot._swap_loop_deployed = 3
        bot._swap_history = [(10.0, 0, HexCoord(0, 1))]

        # +1 passive/orb elixir gain (2 -> 3) must NOT wipe _swap_history
        bot._update_swap_loop_scope(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=3,
                elixir=3,
                team_deployed=3,
            )
        )
        self.assertEqual(len(bot._swap_history), 1)

        # Spending elixir on a purchase (3 -> 1) MUST clear _swap_history
        bot._update_swap_loop_scope(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=3,
                elixir=1,
                team_deployed=3,
            )
        )
        self.assertEqual(len(bot._swap_history), 0)

    def test_lazy_import_isolation_clean(self) -> None:
        code = (
            "import sys, mt_state, mt_bot; "
            "bad = [m for m in ('live_window', 'mt_layout', 'mt_vision', 'mt_data', 'mt_brain', 'cv2') if m in sys.modules]; "
            "assert not bad, f'Eagerly imported forbidden modules: {bad}'"
        )
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


def _make_synthetic_scouting_frame(
    *,
    y_top: int = 946,
    y_bot: int = 1008,
    x_left: int = 200,
    x_right: int = 406,
    hovered: bool = False,
) -> np.ndarray:
    """Build a 608x1094 scouting view frame with a cyan Back/Назад pill (supports shifted Y & hover glow)."""
    frame = np.full((1094, 608, 3), (62, 108, 52), dtype=np.uint8)
    # Normal cyan button RGB~(35, 195, 240); hovered brighter/desaturated cyan RGB~(115, 215, 245)
    pill_rgb = (115, 215, 245) if hovered else (35, 195, 240)
    frame[y_top:y_bot, x_left:x_right] = pill_rgb
    cy = (y_top + y_bot) // 2
    cx = (x_left + x_right) // 2
    # White label glyphs ("Back" / "Назад") inside the pill
    frame[cy - 8 : cy + 8, cx - 28 : cx + 28] = (248, 250, 252)
    return frame


class TestLiveScoutingFlashPeekAndWatchdog(unittest.TestCase):
    def test_atomic_flash_peek_scout_opponent_captures_intel_and_immediately_taps_dynamic_back(
        self,
    ) -> None:
        sleeps: list[float] = []
        clock = _FakeClock(800.0)

        def _track_sleep(dt: float) -> None:
            sleeps.append(dt)
            clock.sleep(dt)

        # Shifted + hovered cyan Back pill (y=944..1004 -> center y~974/1094 = 0.8903, NOT static 0.9241)
        peek_frame = _make_synthetic_scouting_frame(
            y_top=944, y_bot=1004, hovered=True
        )
        win = _FakeWindow(frames=[peek_frame])
        tracker = ShadowStateTracker()
        tracker.state.round_number = 3
        tracker.state.board[HexCoord(0, 2)] = OwnedUnit("giant", 2)
        tracker.state.bench[0] = OwnedUnit("archer_queen", 2)

        pre_obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            elixir=2,
            opponents=(
                OpponentSlotReading(slot=0, is_self=True, alive=True, hp=8),
                OpponentSlotReading(
                    slot=1, is_self=False, is_next_opponent=True, alive=True, hp=9
                ),
            ),
        )
        peek_obs = ScreenObservation(
            mode=ScreenMode.SCOUTING,
            scouting_back_visible=True,
            opponents=pre_obs.opponents,
            scouted_active_traits=("assassin", "ace"),
            scouted_bench_count=4,
            scouted_board_slots={
                HexCoord(0, 1): SlotReading(True, 2, "bandit"),
                HexCoord(0, 3): SlotReading(True, 2, "royal_ghost"),
            },
        )
        bot = MergeTacticsBot(
            win,
            _ScriptedReader([peek_obs]),
            _ScriptedBrain(BotAction(ActionKind.WAIT)),
            tracker,
            DEFAULT_LAYOUT,
            sleep_fn=_track_sleep,
            time_fn=clock.now,
        )

        ok = bot.execute_action(
            BotAction(ActionKind.SCOUT_OPPONENT, opponent_slot=1, reason="flash peek"),
            win.bounds,
            pre_obs,
        )
        self.assertTrue(ok)
        self.assertEqual(len(win.taps), 2)
        opp1_pt = (
            round(DEFAULT_LAYOUT.top_player_slot_points[1][0], 4),
            round(DEFAULT_LAYOUT.top_player_slot_points[1][1], 4),
        )
        self.assertEqual(win.taps[0], opp1_pt)
        # Second tap MUST hit shifted dynamic Back centroid (~0.498, ~0.890), NOT static 0.9241
        self.assertTrue(0.46 <= win.taps[1][0] <= 0.54, f"Unexpected x={win.taps[1][0]}")
        self.assertTrue(0.87 <= win.taps[1][1] <= 0.91, f"Unexpected y={win.taps[1][1]}")

        # Micro-flash timing: 0.14..0.18s peek + 0.06..0.10s return
        self.assertEqual(len(sleeps), 2)
        self.assertTrue(0.14 <= sleeps[0] <= 0.18)
        self.assertTrue(0.06 <= sleeps[1] <= 0.10)

        # Opponent scouting intel captured in 1 frame while our board & bench stay 100% intact
        self.assertEqual(tracker.state.scouted_slots_this_round, {1})
        self.assertEqual(tracker.state.opponent_bench_counts.get(1), 4)
        self.assertIn("assassin", tracker.state.opponent_traits_seen.get(1, set()))
        self.assertEqual(tracker.state.opponent_pool_taken.get("bandit"), 2)
        self.assertTrue(tracker.state.next_opponent_has_assassins)
        self.assertEqual(tracker.state.board[HexCoord(0, 2)], OwnedUnit("giant", 2))
        self.assertEqual(tracker.state.bench[0], OwnedUnit("archer_queen", 2))

    def test_atomic_flash_peek_returns_even_when_vision_misses_scouting_back_visible(
        self,
    ) -> None:
        """Simulates the live bug where ScreenReader missed scouting_back_visible (mode=UNKNOWN, elixir=None)
        on the opponent's board: flash-peek must STILL immediately tap Back instead of hanging!"""
        clock = _FakeClock(850.0)
        peek_frame = _make_synthetic_scouting_frame(y_top=995, y_bot=1055)
        win = _FakeWindow(frames=[peek_frame])
        tracker = ShadowStateTracker()
        pre_obs = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, elixir=3)
        missed_back_obs = ScreenObservation(
            mode=ScreenMode.UNKNOWN,
            scouting_back_visible=False,
            elixir=None,
        )
        bot = MergeTacticsBot(
            win,
            _ScriptedReader([missed_back_obs]),
            _ScriptedBrain(BotAction(ActionKind.WAIT)),
            tracker,
            DEFAULT_LAYOUT,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )
        ok = bot.execute_action(
            BotAction(ActionKind.SCOUT_OPPONENT, opponent_slot=2),
            win.bounds,
            pre_obs,
        )
        self.assertTrue(ok)
        self.assertEqual(len(win.taps), 2)
        # Shifted lower Back pill center y=(995+1055)/2/1094 ~= 0.9369
        self.assertTrue(0.92 <= win.taps[1][1] <= 0.955)

    def test_post_scout_watchdog_taps_back_once_then_uses_own_avatar(
        self,
    ) -> None:
        clock = _FakeClock(900.0)
        deploy_frame = np.zeros((1094, 608, 3), dtype=np.uint8)
        stuck_opp_frame = _make_synthetic_scouting_frame()

        opponents = (
            OpponentSlotReading(slot=0, is_self=False, alive=True, hp=8),
            OpponentSlotReading(slot=1, is_self=False, is_next_opponent=True, alive=True, hp=7),
            OpponentSlotReading(slot=2, is_self=True, alive=True, hp=10),
        )
        obs_deploy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            elixir=3,
            opponents=opponents,
        )
        # Delayed transition: during execute_action's 150ms peek, client was still showing DEPLOY,
        # and THEN entered opponent view (UNKNOWN, elixir=None) across the next 3 ticks!
        obs_stuck_unknown = ScreenObservation(
            mode=ScreenMode.UNKNOWN,
            scouting_back_visible=False,
            elixir=None,
            opponents=opponents,
        )

        win = _FakeWindow(
            frames=[
                deploy_frame,     # Step 1 main capture (DEPLOY -> SCOUT_OPPONENT(1))
                deploy_frame,     # Step 1 peek capture (still fading DEPLOY -> no immediate Back tap)
                stuck_opp_frame,  # Back visible to the centroid detector only
                stuck_opp_frame,  # stale image during transition
                stuck_opp_frame,  # still stuck after the return grace period
                deploy_frame,     # Step 5 main capture (DEPLOY -> Watchdog cleared, normal WAIT)
            ]
        )
        reader = _ScriptedReader(
            [
                obs_deploy,
                obs_deploy,
                obs_stuck_unknown,
                obs_stuck_unknown,
                obs_stuck_unknown,
                obs_deploy,
            ]
        )
        brain = _ScriptedBrain(
            [
                BotAction(ActionKind.SCOUT_OPPONENT, opponent_slot=1),
                BotAction(ActionKind.WAIT),
            ]
        )
        tracker = ShadowStateTracker()
        tracker.state.board[HexCoord(0, 1)] = OwnedUnit("knight", 2)
        bot = MergeTacticsBot(
            win,
            reader,
            brain,
            tracker,
            DEFAULT_LAYOUT,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )

        # Step 1: Executes SCOUT_OPPONENT(1)
        _, a1, e1 = bot.step()
        self.assertEqual((a1.kind, e1), (ActionKind.SCOUT_OPPONENT, True))

        # Step 2: The first Back is supported by a visible cyan button.
        _, a2, e2 = bot.step()
        self.assertEqual((a2.kind, e2), (ActionKind.RETURN_FROM_SCOUT, True))
        self.assertEqual(len(win.taps), 2)
        self.assertAlmostEqual(win.taps[1][0], 303 / 608, delta=1 / 608)
        self.assertAlmostEqual(win.taps[1][1], 977 / 1094, delta=1 / 1094)

        # Step 3: Repeating that tap during transition can buy the middle shop card.
        _, a3, e3 = bot.step()
        self.assertEqual((a3.kind, e3), (ActionKind.WAIT, False))
        self.assertEqual(len(win.taps), 2)

        # Step 4: Even a lingering cyan button must not receive another tap.
        clock.sleep(0.41)
        _, a4, e4 = bot.step()
        self.assertEqual((a4.kind, e4), (ActionKind.RETURN_FROM_SCOUT, True))
        self_slot2_pt = (
            round(DEFAULT_LAYOUT.top_player_slot_points[2][0], 4),
            round(DEFAULT_LAYOUT.top_player_slot_points[2][1], 4),
        )
        self.assertEqual(win.taps[2:], [self_slot2_pt])

        # Step 5: Back on DEPLOY -> Watchdog resets cleanly and our board state survived!
        _, a5, e5 = bot.step()
        self.assertEqual((a5.kind, e5), (ActionKind.WAIT, False))
        self.assertIsNone(bot._last_scout_tap_ts)
        self.assertIsNone(bot._scout_back_sent_at)
        self.assertEqual(len(win.taps), 3)
        self.assertEqual(tracker.state.board[HexCoord(0, 1)], OwnedUnit("knight", 2))

    def test_watchdog_without_back_never_guesses_a_shop_position(self) -> None:
        # A nonblank UNKNOWN frame is insufficient to identify Back. Only a known
        # self avatar is a safe fallback, even if the request was just sent.
        for known_self in (False, True):
            with self.subTest(known_self=known_self):
                clock = _FakeClock()
                win = _FakeWindow(frames=[np.full((1094, 608, 3), 60, dtype=np.uint8)])
                opponents = (OpponentSlotReading(slot=2, is_self=known_self),)
                obs = ScreenObservation(mode=ScreenMode.UNKNOWN, opponents=opponents)
                bot = MergeTacticsBot(
                    win, _ScriptedReader([obs]), _ScriptedBrain(BotAction(ActionKind.WAIT)),
                    ShadowStateTracker(), DEFAULT_LAYOUT, sleep_fn=clock.sleep, time_fn=clock.now,
                )
                bot._last_scout_tap_ts = clock.now()
                bot._last_scout_slot = 1
                _, action, sent = bot.step()
                self.assertEqual((action.kind, sent), (ActionKind.RETURN_FROM_SCOUT, known_self))
                own = tuple(round(v, 4) for v in DEFAULT_LAYOUT.top_player_slot_points[2])
                self.assertEqual(win.taps, [own] if known_self else [])

    @unittest.skipUnless(V1_RECORDING.exists(), "V1 recording mp4 not present locally")
    def test_real_v1_scouting_frame_4200_dynamic_back_centroid(self) -> None:
        import cv2

        cap = cv2.VideoCapture(str(V1_RECORDING))
        self.addCleanup(cap.release)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 4200)
        ok, bgr = cap.read()
        self.assertTrue(ok)
        rgb4200 = cv2.cvtColor(crop_video_to_client(bgr), cv2.COLOR_BGR2RGB)

        bot = MergeTacticsBot(layout=DEFAULT_LAYOUT)
        pt = bot._find_scouting_back_centroid(rgb4200)
        self.assertIsNotNone(pt)
        assert pt is not None
        self.assertTrue(0.46 <= pt[0] <= 0.53, f"Unexpected x={pt[0]}")
        self.assertTrue(0.90 <= pt[1] <= 0.95, f"Unexpected y={pt[1]}")


def _make_synthetic_ruler_pedestal_frame(ruler: str) -> np.ndarray:
    """Build a 608x1094 client frame with the right-hand grey stone pedestal and ruler cloak pixels."""
    frame = np.full((1094, 608, 3), (78, 128, 58), dtype=np.uint8)
    # Grey stone octagonal pedestal around [475..550, 788..882]
    frame[788:882, 475:550] = (165, 168, 172)
    if ruler == "spirit_empress":
        # Skin B: Royal violet-purple cape + hot magenta-pink hair tips inside [482..538, 798..870]
        frame[818:860, 496:530] = (145, 65, 205)
        frame[804:822, 498:528] = (230, 85, 195)
    elif ruler == "spirit_empress_base":
        # Skin A: Base/default Spirit Empress — blonde hair + vivid sky-blue/cerulean cape
        frame[804:820, 498:526] = (228, 196, 98)
        frame[820:858, 496:528] = (58, 124, 182)
    elif ruler == "dagger_duchess":
        # Vivid crimson-red & black striped gown
        frame[812:862, 494:532] = (198, 28, 36)
    else:
        # Royale King: cream/beige cloak with emerald/gold trim
        frame[812:860, 496:530] = (182, 174, 152)
    return frame


class TestSpiritEmpressRulerAndFastShopCycling(unittest.TestCase):
    def test_cli_ruler_option_choices_and_default_shadow_tracker_unchanged(
        self,
    ) -> None:
        # Default ShadowStateTracker() unit-test default MUST remain 'royale_king'
        self.assertEqual(ShadowStateTracker().state.ruler, "royale_king")
        self.assertEqual(
            RULER_CHOICES,
            ("auto", "royale_king", "spirit_empress", "dagger_duchess"),
        )

        parser = build_parser()
        args_default = parser.parse_args(["play", "--dry-run"])
        self.assertEqual(args_default.ruler, "auto")

        for r_choice in ("auto", "royale_king", "spirit_empress", "dagger_duchess"):
            a_play = parser.parse_args(["play", "--dry-run", "--ruler", r_choice])
            self.assertEqual(a_play.ruler, r_choice)
            a_obs = parser.parse_args(["observe", "--once", "--ruler", r_choice])
            self.assertEqual(a_obs.ruler, r_choice)
            a_aud = parser.parse_args(["audit-video", "dummy.mp4", "--ruler", r_choice])
            self.assertEqual(a_aud.ruler, r_choice)

    def test_ruler_pedestal_auto_detect_latches_on_deploy_and_resets_across_matches_while_pinned_persists(
        self,
    ) -> None:
        emp_frame = _make_synthetic_ruler_pedestal_frame("spirit_empress")
        rk_frame = _make_synthetic_ruler_pedestal_frame("royale_king")
        dd_frame = _make_synthetic_ruler_pedestal_frame("dagger_duchess")
        blank_frame = np.zeros((1094, 608, 3), dtype=np.uint8)

        self.assertEqual(detect_ruler_from_pedestal(emp_frame), "spirit_empress")
        self.assertEqual(detect_ruler_from_pedestal(rk_frame), "royale_king")
        self.assertEqual(detect_ruler_from_pedestal(dd_frame), "dagger_duchess")
        self.assertIsNone(detect_ruler_from_pedestal(blank_frame))

        # 1. --ruler auto latches strong 'spirit_empress' (se_pct >= 2.8%) on FRAME 1 immediately,
        # then resets on Match 2 and latches 'royale_king' after 2 DEPLOY frames!
        clock = _FakeClock(1000.0)
        obs_m1_r2 = ScreenObservation(
            mode=ScreenMode.DEPLOY, round_number=2, elixir=6, team_cap=3, player_hp=8
        )
        obs_m2_r1 = ScreenObservation(
            mode=ScreenMode.DEPLOY, round_number=1, elixir=4, team_cap=2, player_hp=10
        )
        seen_rulers_in_brain: list[str] = []

        class _RulerSpyBrain(_ScriptedBrain):
            def choose_action(self, obs: ScreenObservation, state: object) -> BotAction:
                seen_rulers_in_brain.append(getattr(state, "ruler", ""))
                return super().choose_action(obs, state)

        win = _FakeWindow(
            frames=[
                emp_frame,  # Frame 1: strong spirit_empress (se_pct >= 2.8%) -> INSTANT Frame-1 latch!
                rk_frame,   # Frame 2 (same match): latched -> stays spirit_empress!
                rk_frame,   # Frame 3 (new match M2 R1): reset -> pending royale_king (streak=1)
                rk_frame,   # Frame 4 (new match M2 R1): latched royale_king!
            ]
        )
        tracker = ShadowStateTracker()
        bot = MergeTacticsBot(
            win,
            _ScriptedReader([obs_m1_r2, obs_m1_r2, obs_m2_r1, obs_m2_r1]),
            _RulerSpyBrain(BotAction(ActionKind.WAIT)),
            tracker,
            DEFAULT_LAYOUT,
            ruler="auto",
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )
        bot.step()
        self.assertEqual(tracker.state.ruler, "spirit_empress")  # Instant Frame-1 latch!
        self.assertTrue(bot._ruler_auto_latched)
        self.assertEqual(seen_rulers_in_brain[0], "spirit_empress")  # Brain gets spirit_empress on Frame 1!
        bot.step()
        self.assertEqual(tracker.state.ruler, "spirit_empress")  # Stays latched in M1
        # Match 1 -> Match 2 reset!
        bot.step()
        self.assertFalse(bot._ruler_auto_latched)
        bot.step()
        self.assertEqual(tracker.state.ruler, "royale_king")
        self.assertTrue(bot._ruler_auto_latched)

        # 2. Explicit --ruler spirit_empress pins state.ruler deterministically across frames & match resets
        win_pin = _FakeWindow(frames=[rk_frame, rk_frame, rk_frame])
        tracker_pin = ShadowStateTracker()
        bot_pin = MergeTacticsBot(
            win_pin,
            _ScriptedReader([obs_m1_r2, obs_m2_r1, obs_m2_r1]),
            _ScriptedBrain(BotAction(ActionKind.WAIT)),
            tracker_pin,
            DEFAULT_LAYOUT,
            ruler="spirit_empress",
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )
        for _ in range(3):
            bot_pin.step()
            self.assertEqual(tracker_pin.state.ruler, "spirit_empress")

    def test_base_skyblue_and_violet_spirit_empress_skins_both_latch_frame1_vs_royale_king(
        self,
    ) -> None:
        base_emp_frame = _make_synthetic_ruler_pedestal_frame("spirit_empress_base")
        violet_emp_frame = _make_synthetic_ruler_pedestal_frame("spirit_empress")
        rk_frame = _make_synthetic_ruler_pedestal_frame("royale_king")

        det_base, str_base = detect_ruler_from_pedestal_with_strength(base_emp_frame)
        det_violet, str_violet = detect_ruler_from_pedestal_with_strength(violet_emp_frame)
        det_rk, _ = detect_ruler_from_pedestal_with_strength(rk_frame)
        self.assertEqual(det_base, "spirit_empress")
        self.assertGreaterEqual(str_base, 2.8)
        self.assertEqual(det_violet, "spirit_empress")
        self.assertGreaterEqual(str_violet, 2.8)
        self.assertEqual(det_rk, "royale_king")

        # Verify Frame-1 instant latch (--ruler auto) for the base sky-blue Spirit Empress skin!
        clock = _FakeClock(1500.0)
        obs_r1 = ScreenObservation(
            mode=ScreenMode.DEPLOY, round_number=1, elixir=4, team_cap=2, player_hp=10
        )
        seen_rulers: list[str] = []

        class _SpyBrain(_ScriptedBrain):
            def choose_action(self, obs: ScreenObservation, state: object) -> BotAction:
                seen_rulers.append(getattr(state, "ruler", ""))
                return super().choose_action(obs, state)

        tracker_base = ShadowStateTracker()
        bot_base = MergeTacticsBot(
            _FakeWindow(frames=[base_emp_frame]),
            _ScriptedReader([obs_r1]),
            _SpyBrain(BotAction(ActionKind.WAIT)),
            tracker_base,
            DEFAULT_LAYOUT,
            ruler="auto",
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )
        bot_base.step()
        self.assertEqual(tracker_base.state.ruler, "spirit_empress")
        self.assertTrue(bot_base._ruler_auto_latched)
        self.assertEqual(seen_rulers, ["spirit_empress"])

        # Also verify against the user's actual base-skin Spirit Empress screenshot if present locally
        user_screenshot = Path(
            r"local/media_1796758660770_de26377b.jpg"
        )
        if user_screenshot.is_file():
            import cv2

            bgr_u = cv2.imread(str(user_screenshot))
            self.assertIsNotNone(bgr_u)
            rgb_u = cv2.cvtColor(crop_video_to_client(bgr_u), cv2.COLOR_BGR2RGB)
            det_u, str_u = detect_ruler_from_pedestal_with_strength(rgb_u)
            self.assertEqual(det_u, "spirit_empress")
            self.assertGreaterEqual(str_u, 2.8)

            tracker_u = ShadowStateTracker()
            bot_u = MergeTacticsBot(
                _FakeWindow(frames=[rgb_u]),
                _ScriptedReader([obs_r1]),
                _ScriptedBrain(BotAction(ActionKind.WAIT)),
                tracker_u,
                DEFAULT_LAYOUT,
                ruler="auto",
                sleep_fn=clock.sleep,
                time_fn=clock.now,
            )
            bot_u.step()
            self.assertEqual(tracker_u.state.ruler, "spirit_empress")
            self.assertTrue(bot_u._ruler_auto_latched)

    @unittest.skipUnless(
        ABAZ_RECORDING.exists() and V13_RECORDING.exists(),
        "abaz.mp4 or V13 mp4 not present locally",
    )
    def test_real_abaz_mp4_and_v13_mp4_pedestal_auto_detection(self) -> None:
        import cv2

        # 1. Real V13 f=5000 -> royale_king
        cap13 = cv2.VideoCapture(str(V13_RECORDING))
        self.addCleanup(cap13.release)
        cap13.set(cv2.CAP_PROP_POS_FRAMES, 5000)
        ok13, bgr13 = cap13.read()
        self.assertTrue(ok13)
        rgb13 = cv2.cvtColor(crop_video_to_client(bgr13), cv2.COLOR_BGR2RGB)
        self.assertEqual(detect_ruler_from_pedestal(rgb13), "royale_king")

        # 2. Real abaz.mp4 f=300 & f=1500 (mapped from split OBS arena pane to 608x1094 client coords) -> spirit_empress
        cap_abz = cv2.VideoCapture(str(ABAZ_RECORDING))
        self.addCleanup(cap_abz.release)
        for fidx in (300, 1500):
            cap_abz.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok_a, bgr_a = cap_abz.read()
            self.assertTrue(ok_a)
            rgb_raw = cv2.cvtColor(bgr_a, cv2.COLOR_BGR2RGB)
            arena_box = rgb_raw[36:712, 20:716]
            scaled_arena = cv2.resize(
                arena_box,
                (608, int(round(676 * 608 / 696.0))),
                interpolation=cv2.INTER_AREA,
            )
            canvas = np.zeros((1094, 608, 3), dtype=np.uint8)
            y_off = 352
            y_end = min(1094, y_off + scaled_arena.shape[0])
            canvas[y_off:y_end, :] = scaled_arena[: y_end - y_off, :]
            self.assertEqual(
                detect_ruler_from_pedestal(canvas),
                "spirit_empress",
                f"abaz.mp4 frame {fidx} should detect spirit_empress",
            )

    def test_spirit_empress_unchanged_elixir_merge_and_buy_sell_buy_cycling_never_rollback_or_cooldown(
        self,
    ) -> None:
        sleeps: list[float] = []
        clock = _FakeClock(1200.0)

        def _track_sleep(dt: float) -> None:
            sleeps.append(dt)
            clock.sleep(dt)

        # Scenario A: Spirit Empress 2-step cascade merge (cost 2, +2 bonus elixir -> elixir stays 4!)
        # AND refreshed shop slot 0 rolls 'goblin' again!
        tracker = ShadowStateTracker(ruler="spirit_empress")
        h0 = HexCoord(0, 1)
        tracker.state.round_number = 2
        tracker.state.board[h0] = OwnedUnit("goblin", 2)
        tracker.state.bench[0] = OwnedUnit("goblin", 1)

        obs_pre = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=4,
            team_deployed=1,
            team_cap=3,
            shop=(
                ShopOffer(0, "goblin", 2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1, "archer", 2, affordable=True),
                ShopOffer(2, "knight", 2, affordable=True),
            ),
            bench_slots=_bench_readings({0: SlotReading(True, 1, "goblin")}),
            board_slots={h0: SlotReading(True, 2, "goblin")},
        )
        # Post-buy: 1*+1* -> 2*, 2*+2* -> 3* on board (+2 Empress elixir -> elixir STILL 4!),
        # and refreshed shop happened to roll another 'goblin' in slot 0!
        obs_post_merge = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=4,
            team_deployed=1,
            team_cap=3,
            shop=(
                ShopOffer(0, "goblin", 2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(1, "valkyrie", 3, affordable=True),
                ShopOffer(2, "bomber", 2, affordable=True),
            ),
            bench_slots=_bench_readings(),
            board_slots={h0: SlotReading(True, 3, "goblin")},
        )
        win = _FakeWindow()
        brain = _ScriptedBrain(
            [
                BotAction(ActionKind.BUY_SHOP, shop_slot=0, reason="empress merge"),
                BotAction(ActionKind.BUY_SHOP, shop_slot=0, reason="cycle new goblin"),
            ]
        )
        bot = MergeTacticsBot(
            win,
            _ScriptedReader([obs_pre, obs_post_merge]),
            brain,
            tracker,
            DEFAULT_LAYOUT,
            ruler="spirit_empress",
            sleep_fn=_track_sleep,
            time_fn=clock.now,
        )

        _, act1, exec1 = bot.step()
        self.assertEqual((act1.kind, exec1), (ActionKind.BUY_SHOP, True))
        self.assertEqual(tracker.state.board[h0].stars, 3)
        self.assertEqual(tracker.state.merges_this_round, 2)
        self.assertEqual(tracker.state.empress_bonus_elixir_this_round, 2)
        # Arbaz-speed Spirit Empress buy cadence (0.10..0.15s instead of 0.35..0.50s)
        self.assertTrue(0.10 <= sleeps[0] <= 0.15, f"Unexpected buy sleep={sleeps[0]}")

        # Step 2: Must NOT roll back 3* goblin to 2*, must NOT mask slot 0 on cooldown, and buys new goblin!
        _, act2, exec2 = bot.step()
        self.assertEqual((act2.kind, exec2), (ActionKind.BUY_SHOP, True))
        self.assertEqual(tracker.state.board[h0].stars, 3)
        # Team 1/3 has room, so the game auto-deploys the new copy onto the board.
        self.assertIn(
            OwnedUnit("goblin", 1),
            [u for c, u in tracker.state.board.items() if c != h0],
        )
        self.assertTrue(all(u is None for u in tracker.state.bench))
        self.assertEqual(len(bot._buy_cooldown_until), 0)

        # Scenario B: Rapid buy -> sell -> buy cycling at same elixir never hits stale repeat cooldown
        popup_1s = _make_synthetic_popup_frame(1)
        win_cyc = _FakeWindow(
            frames=[
                np.zeros((1094, 608, 3), dtype=np.uint8),  # Step 1 main capture (buy knight)
                np.zeros((1094, 608, 3), dtype=np.uint8),  # Step 2 main capture (sell B0)
                popup_1s,                                  # Step 2 SELL_BENCH popup capture
                np.zeros((1094, 608, 3), dtype=np.uint8),  # Step 3 main capture (buy knight again!)
            ]
        )
        tracker_cyc = ShadowStateTracker(ruler="spirit_empress")
        obs_cyc_buy1 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=4,
            shop=(
                ShopOffer(0, "knight", 2, affordable=True),
                ShopOffer(1, "archer", 2, affordable=True),
                ShopOffer(2, "bomber", 2, affordable=True),
            ),
        )
        obs_cyc_sell = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=2,
            shop=(
                ShopOffer(0, "musketeer", 3, affordable=False),
                ShopOffer(1, "giant", 3, affordable=False),
                ShopOffer(2, "valkyrie", 3, affordable=False),
            ),
            bench_slots=_bench_readings({0: SlotReading(True, 1, "knight")}),
        )
        obs_popup = ScreenObservation(
            mode=ScreenMode.UNIT_POPUP,
            unit_popup_open=True,
        )
        obs_cyc_buy2 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=4,  # Same elixir=4 and slot 0 rolled 'knight' again!
            shop=(
                ShopOffer(0, "knight", 2, affordable=True),
                ShopOffer(1, "spear_goblin", 2, affordable=True),
                ShopOffer(2, "barbarian", 2, affordable=True),
            ),
        )
        cyc_sleeps: list[float] = []

        def _track_cyc_sleep(dt: float) -> None:
            cyc_sleeps.append(dt)
            clock.sleep(dt)

        bot_cyc = MergeTacticsBot(
            win_cyc,
            _ScriptedReader([obs_cyc_buy1, obs_cyc_sell, obs_popup, obs_cyc_buy2]),
            _ScriptedBrain(
                [
                    BotAction(ActionKind.BUY_SHOP, shop_slot=0, reason="shop cycle"),
                    BotAction(ActionKind.SELL_BENCH, bench_slot=0, reason="shop cycle"),
                    BotAction(ActionKind.BUY_SHOP, shop_slot=0, reason="shop cycle"),
                ]
            ),
            tracker_cyc,
            DEFAULT_LAYOUT,
            ruler="spirit_empress",
            sleep_fn=_track_cyc_sleep,
            time_fn=clock.now,
        )
        t0_cyc = clock.now()
        bot_cyc.run_loop(max_steps=3, poll_interval=0.18, start_paused=False)
        elapsed_3_actions = clock.now() - t0_cyc
        # 3 actions (BUY + 2-tap SELL + BUY) with zero between-step idle delay complete in <= 0.65s!
        self.assertEqual(len(cyc_sleeps), 4)
        self.assertTrue(0.10 <= cyc_sleeps[0] <= 0.15)  # BUY 1
        self.assertTrue(0.17 <= cyc_sleeps[1] <= 0.22)  # SELL popup open (full fade-in guard)
        self.assertTrue(0.06 <= cyc_sleeps[2] <= 0.10)  # SELL post-tap
        self.assertTrue(0.10 <= cyc_sleeps[3] <= 0.15)  # BUY 2
        self.assertLessEqual(elapsed_3_actions, 0.65)
        self.assertEqual(len(bot_cyc._buy_cooldown_until), 0)


def _make_synthetic_post_match_frame(
    kind: str, *, bright_top: bool = False
) -> np.ndarray:
    """Build a 608x1094 post-match dual-pill RGB frame ('leave' vs 'play_again')."""
    bg_val = 96 if bright_top else 22
    frame = np.full((1094, 608, 3), (bg_val, bg_val, bg_val + 4), dtype=np.uint8)
    # Left yellow pill [93..294, 979..1040] -> RGB(248, 204, 38) (HSV H~23, S~216, V~248)
    frame[979:1040, 93:294] = (248, 204, 38)
    # White label inside left pill ("Spectate" or "Play Again")
    frame[1002:1018, 148:240] = (250, 250, 252)
    # Right cyan pill [317..521, 979..1040] -> RGB(42, 188, 245) (HSV H~98, S~211, V~245)
    frame[979:1040, 317:521] = (42, 188, 245)
    if kind == "leave":
        # Wide white glyph span (~76px >= 55px) for "Leave" / "Выйти"
        frame[1001:1018, 381:457] = (250, 252, 255)
    else:
        # Compact white glyph span (~34px <= 54px) for "OK" / "ОК"
        frame[1001:1018, 402:436] = (250, 252, 255)
    return frame


class TestContinuousAutoRematchAndPostMatchReset(unittest.TestCase):
    def test_cli_auto_play_again_and_flight_recorder_flags(self) -> None:
        parser = build_parser()
        a_def = parser.parse_args(["play", "--dry-run"])
        self.assertTrue(a_def.auto_play_again)
        self.assertTrue(a_def.flight_recorder)
        self.assertIsNone(a_def.record_dir)

        a_off = parser.parse_args(
            [
                "play",
                "--dry-run",
                "--no-auto-play-again",
                "--no-flight-recorder",
                "--record-dir",
                "runs/custom_rec",
            ]
        )
        self.assertFalse(a_off.auto_play_again)
        self.assertFalse(a_off.flight_recorder)
        self.assertEqual(a_off.record_dir, "runs/custom_rec")

    def test_synthetic_3rd_4th_leave_to_play_again_and_1st_2nd_victory_single_increment_reset(
        self,
    ) -> None:
        leave_frame = _make_synthetic_post_match_frame("leave")
        play_again_frame = _make_synthetic_post_match_frame("play_again")
        bright_top_false_alarm = _make_synthetic_post_match_frame(
            "leave", bright_top=True
        )
        scouting_frame = _make_synthetic_scouting_frame()
        blank_frame = np.zeros((1094, 608, 3), dtype=np.uint8)

        hit_leave = detect_post_match_action(leave_frame)
        hit_pa = detect_post_match_action(play_again_frame)
        self.assertIsNotNone(hit_leave)
        self.assertIsNotNone(hit_pa)
        assert hit_leave is not None and hit_pa is not None
        self.assertEqual(hit_leave[0], "leave")
        self.assertTrue(0.65 <= hit_leave[1][0] <= 0.72 and 0.90 <= hit_leave[1][1] <= 0.95)
        self.assertEqual(hit_pa[0], "play_again")
        self.assertTrue(0.28 <= hit_pa[1][0] <= 0.36 and 0.90 <= hit_pa[1][1] <= 0.95)
        self.assertIsNone(detect_post_match_action(bright_top_false_alarm))
        self.assertIsNone(detect_post_match_action(scouting_frame))
        self.assertIsNone(detect_post_match_action(blank_frame))

        clock = _FakeClock(2000.0)
        logs: list[str] = []
        reader_resets = 0
        brain_resets = 0

        class _ResetSpyReader(_ScriptedReader):
            def reset_match_cache(self) -> None:
                nonlocal reader_resets
                reader_resets += 1

        class _ResetSpyBrain(_ScriptedBrain):
            def reset_match_state(self) -> None:
                nonlocal brain_resets
                brain_resets += 1

        emp_ped = _make_synthetic_ruler_pedestal_frame("spirit_empress_base")
        rk_ped = _make_synthetic_ruler_pedestal_frame("royale_king")

        obs_m1_deploy = ScreenObservation(
            mode=ScreenMode.DEPLOY, round_number=4, elixir=3, team_cap=4, player_hp=2
        )
        obs_unknown = ScreenObservation(mode=ScreenMode.UNKNOWN, elixir=None)
        # V4/V7 case: post-match screen misread by ScreenReader as BATTLE with elixir=None!
        obs_v4_battle_post = ScreenObservation(mode=ScreenMode.BATTLE, elixir=None)
        obs_m2_r1 = ScreenObservation(
            mode=ScreenMode.DEPLOY, round_number=1, elixir=4, team_cap=2, player_hp=10
        )

        win = _FakeWindow(
            frames=[
                emp_ped,          # Step 1: Match 1 R4 DEPLOY (latches spirit_empress!)
                leave_frame,      # Step 2: 4th-place Leave frame 1/2 -> confirm wait
                leave_frame,      # Step 3: 4th-place Leave frame 2/2 -> CLICK Leave & RESET (gen 0 -> 1)!
                play_again_frame, # Step 4: 0.5s later (<1.8s cooldown) Play Again frame 1/2
                play_again_frame, # Step 5: 0.6s later (<1.8s cooldown) Play Again frame 2/2 -> blocked by cooldown!
                play_again_frame, # Step 6: after +2.0s sleep -> CLICK Play Again (gen MUST stay 1!)
                rk_ped,           # Step 7: Match 2 R1 DEPLOY frame 1 (royale_king pending)
                rk_ped,           # Step 8: Match 2 R1 DEPLOY frame 2 (royale_king latched, gen stays 1!)
                play_again_frame, # Step 9: Match 2 1st-place Victory Play Again 1/2
                play_again_frame, # Step 10: Match 2 1st-place Victory Play Again 2/2 -> CLICK & RESET (gen 1 -> 2)!
            ]
        )
        tracker = ShadowStateTracker()
        tracker.state.board[HexCoord(0, 1)] = OwnedUnit("pekka", 3)
        tracker.state.bench[0] = OwnedUnit("knight", 2)

        bot = MergeTacticsBot(
            win,
            _ResetSpyReader(
                [
                    obs_m1_deploy,
                    obs_unknown,
                    obs_v4_battle_post,
                    obs_unknown,
                    obs_unknown,
                    obs_v4_battle_post,
                    obs_m2_r1,
                    obs_m2_r1,
                    obs_unknown,
                    obs_unknown,
                ]
            ),
            _ResetSpyBrain(BotAction(ActionKind.WAIT)),
            tracker,
            DEFAULT_LAYOUT,
            ruler="auto",
            auto_play_again=True,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
            log_fn=logs.append,
        )

        # Step 1: M1 R4 DEPLOY latches base sky-blue Spirit Empress
        bot.step()
        self.assertEqual(tracker.state.ruler, "spirit_empress")
        self.assertEqual(tracker.match_generation, 0)

        # Step 2: Leave frame 1/2 -> no click yet
        _, _, ex2 = bot.step()
        self.assertFalse(ex2)
        self.assertEqual(len(win.taps), 0)

        # Step 3: Leave frame 2/2 -> clicks right cyan Leave & increments match_generation 0 -> 1!
        _, act3, ex3 = bot.step()
        self.assertTrue(ex3)
        self.assertEqual(len(win.taps), 1)
        self.assertGreater(win.taps[0][0], 0.60)  # Right pill ('Leave'), NEVER left 'Spectate'!
        self.assertEqual(tracker.match_generation, 1)
        self.assertEqual(len(tracker.state.board), 0)
        self.assertTrue(all(u is None for u in tracker.state.bench))
        self.assertFalse(bot._ruler_auto_latched)
        self.assertGreaterEqual(reader_resets, 1)
        self.assertGreaterEqual(brain_resets, 1)
        self.assertIn(
            ">>> EXEC: auto_rematch (clicking Leave/OK after match end)", logs
        )

        # Steps 4 & 5: Within 1.8s cooldown -> does NOT double-click yet
        clock.sleep(0.5)
        _, _, ex4 = bot.step()
        _, _, ex5 = bot.step()
        self.assertFalse(ex4)
        self.assertFalse(ex5)
        self.assertEqual(len(win.taps), 1)

        # Step 6: After 1.8s cooldown elapses -> clicks left yellow Play Again & keeps match_generation == 1!
        clock.sleep(1.5)
        _, _, ex6 = bot.step()
        self.assertTrue(ex6)
        self.assertEqual(len(win.taps), 2)
        self.assertLess(win.taps[1][0], 0.40)  # Left pill ('Play Again'), NEVER right 'OK'!
        self.assertEqual(tracker.match_generation, 1)  # Incremented EXACTLY ONCE for Match 1!
        self.assertIn(
            ">>> EXEC: auto_rematch (clicking Play Again to start next match)",
            logs,
        )

        # Steps 7 & 8: Match 2 R1 DEPLOY -> latches royale_king, match_generation stays 1!
        clock.sleep(2.0)
        bot.step()
        bot.step()
        self.assertEqual(tracker.state.ruler, "royale_king")
        self.assertTrue(bot._ruler_auto_latched)
        self.assertEqual(tracker.match_generation, 1)

        # Steps 9 & 10: Match 2 ends in 1st-place Victory (Play Again directly) -> increments match_generation 1 -> 2!
        clock.sleep(2.0)
        _, _, ex9 = bot.step()
        self.assertFalse(ex9)
        _, _, ex10 = bot.step()
        self.assertTrue(ex10)
        self.assertEqual(len(win.taps), 3)
        self.assertLess(win.taps[2][0], 0.40)
        self.assertEqual(tracker.match_generation, 2)

        # Verify auto_play_again=False (--no-auto-play-again) never clicks post-match screens
        win_off = _FakeWindow(frames=[leave_frame, leave_frame, play_again_frame, play_again_frame])
        bot_off = MergeTacticsBot(
            win_off,
            _ScriptedReader([obs_unknown] * 4),
            _ScriptedBrain(BotAction(ActionKind.WAIT)),
            ShadowStateTracker(),
            DEFAULT_LAYOUT,
            auto_play_again=False,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )
        for _ in range(4):
            _, _, ex_off = bot_off.step()
            self.assertFalse(ex_off)
        self.assertEqual(len(win_off.taps), 0)

    @unittest.skipUnless(
        V12_RECORDING.exists() and V13_RECORDING.exists(),
        "V12 or V13 recording mp4 not present locally",
    )
    def test_real_v12_and_v13_post_match_leave_play_again_and_negative_frames(
        self,
    ) -> None:
        import cv2

        def _read_client_rgb(video_path: Path, frame_idx: int) -> np.ndarray:
            cap = cv2.VideoCapture(str(video_path))
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, bgr = cap.read()
                self.assertTrue(ok, f"Failed reading {video_path.name} f={frame_idx}")
                return cv2.cvtColor(crop_video_to_client(bgr), cv2.COLOR_BGR2RGB)
            finally:
                cap.release()

        # 1. V12 3rd-place elimination ('Spectate | Leave') -> 'leave' (right cyan pill)
        for f12 in (11490, 11530):
            res12 = detect_post_match_action(_read_client_rgb(V12_RECORDING, f12))
            self.assertIsNotNone(res12, f"V12 f={f12} should detect post-match Leave")
            assert res12 is not None
            self.assertEqual(res12[0], "leave")
            self.assertGreater(res12[1][0], 0.60)

        # 2. V13 Match 1 4th-place elimination ('Spectate | Leave') -> 'leave'
        v13_leave_1 = _read_client_rgb(V13_RECORDING, 4020)
        v13_leave_2 = _read_client_rgb(V13_RECORDING, 4050)
        for f_rgb in (v13_leave_1, v13_leave_2):
            res_l = detect_post_match_action(f_rgb)
            self.assertIsNotNone(res_l)
            assert res_l is not None
            self.assertEqual(res_l[0], "leave")
            self.assertGreater(res_l[1][0], 0.60)

        # 3. V13 Match 1 post-Leave results ('Play Again | OK') -> 'play_again' (left yellow pill)
        v13_pa_1 = _read_client_rgb(V13_RECORDING, 4140)
        v13_pa_2 = _read_client_rgb(V13_RECORDING, 4165)
        for f_rgb in (v13_pa_1, v13_pa_2):
            res_p = detect_post_match_action(f_rgb)
            self.assertIsNotNone(res_p)
            assert res_p is not None
            self.assertEqual(res_p[0], "play_again")
            self.assertLess(res_p[1][0], 0.40)

        # 4. V13 Match 2 1st-place Victory Page 1 (f=15840) & Page 2 Standings (f=15900) -> 'play_again'
        for f_vic in (15840, 15900):
            res_v = detect_post_match_action(_read_client_rgb(V13_RECORDING, f_vic))
            self.assertIsNotNone(res_v, f"V13 f={f_vic} should detect Victory Play Again")
            assert res_v is not None
            self.assertEqual(res_v[0], "play_again")
            self.assertLess(res_v[1][0], 0.40)

        # 5. Strict negative frames: Searching/Cancel (f=4425), DEPLOY (f=4670, 5000), BATTLE (f=5400), POPUP (f=8950)
        for f_neg in (4425, 4670, 5000, 5400, 8950):
            self.assertIsNone(
                detect_post_match_action(_read_client_rgb(V13_RECORDING, f_neg)),
                f"V13 f={f_neg} must NOT false-trigger post-match detector",
            )
        if V1_RECORDING.exists():
            # V1 f=4200 SCOUTING & f=1950 QUEST_PICKER must NOT false-trigger
            for f_v1 in (1950, 4200):
                self.assertIsNone(
                    detect_post_match_action(_read_client_rgb(V1_RECORDING, f_v1)),
                    f"V1 f={f_v1} must NOT false-trigger post-match detector",
                )


class TestZeroLagAsyncFlightRecorder(unittest.TestCase):
    def test_flight_recorder_writes_telemetry_jsonl_and_ml_keyframes_and_stops_cleanly(
        self,
    ) -> None:
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            clock = _FakeClock(3000.0)
            rec = FlightRecorder(
                session_dir=tmpdir,
                max_frames=10,
                min_category_interval_s=2.5,
            )
            try:
                deploy_frame = _make_synthetic_ruler_pedestal_frame(
                    "spirit_empress_base"
                )
                peek_frame = _make_synthetic_scouting_frame()
                leave_frame = _make_synthetic_post_match_frame("leave")

                h0 = HexCoord(0, 2)
                obs_r1_unknown_and_end = ScreenObservation(
                    mode=ScreenMode.DEPLOY,
                    round_number=1,
                    time_left=2,
                    elixir=4,
                    player_hp=10,
                    team_deployed=1,
                    team_cap=2,
                    shop=(ShopOffer(0, "knight", 2, affordable=True), ShopOffer(1), ShopOffer(2)),
                    board_slots={h0: SlotReading(True, 1, None)},  # unknown_unit trigger!
                )
                obs_r1_scout = ScreenObservation(
                    mode=ScreenMode.DEPLOY,
                    round_number=1,
                    time_left=8,
                    elixir=2,
                    player_hp=10,
                    team_deployed=1,
                    team_cap=2,
                    opponents=(
                        OpponentSlotReading(slot=0, is_self=True, alive=True, hp=10),
                        OpponentSlotReading(
                            slot=1, is_self=False, is_next_opponent=True, alive=True, hp=10
                        ),
                    ),
                )
                obs_peek_enemy_item = ScreenObservation(
                    mode=ScreenMode.SCOUTING,
                    scouting_back_visible=True,
                    opponents=obs_r1_scout.opponents,
                    scouted_board_slots={
                        HexCoord(0, 1): SlotReading(
                            True, 2, "mega_knight", has_item=True
                        )
                    },
                )
                obs_r2_after_loss = ScreenObservation(
                    mode=ScreenMode.DEPLOY,
                    round_number=2,
                    time_left=15,
                    elixir=4,
                    player_hp=7,  # Lost 3 HP in Round 1 battle -> round_outcome hp_delta=-3!
                    team_deployed=1,
                    team_cap=3,
                    board_slots={h0: SlotReading(True, 1, "knight")},
                )
                obs_post_leave = ScreenObservation(mode=ScreenMode.UNKNOWN, elixir=None)

                win = _FakeWindow(
                    frames=[
                        deploy_frame,  # Step 1: BUY_SHOP + unknown_unit + round_deploy_end
                        deploy_frame,  # Step 2: SCOUT_OPPONENT main capture
                        peek_frame,    # Step 2: SCOUT_OPPONENT peek capture (scout_enemy_item!)
                        deploy_frame,  # Step 3: Round 2 DEPLOY (round_outcome!)
                        leave_frame,   # Step 4: Leave 1/2
                        leave_frame,   # Step 5: Leave 2/2 (match_end + post_match keyframe!)
                    ]
                )
                tracker = ShadowStateTracker()
                bot = MergeTacticsBot(
                    win,
                    _ScriptedReader(
                        [
                            obs_r1_unknown_and_end,
                            obs_r1_scout,
                            obs_peek_enemy_item,
                            obs_r2_after_loss,
                            obs_r2_after_loss,  # a drop is committed on its 2nd agreeing read
                            obs_post_leave,
                            obs_post_leave,
                        ]
                    ),
                    _ScriptedBrain(
                        [
                            BotAction(ActionKind.BUY_SHOP, shop_slot=0, reason="buy knight"),
                            BotAction(ActionKind.SCOUT_OPPONENT, opponent_slot=1, reason="peek"),
                            BotAction(ActionKind.WAIT),
                        ]
                    ),
                    tracker,
                    DEFAULT_LAYOUT,
                    ruler="auto",
                    auto_play_again=True,
                    flight_recorder=rec,
                    sleep_fn=clock.sleep,
                    time_fn=clock.now,
                )

                for _ in range(6):
                    bot.step()
                    clock.sleep(0.5)
            finally:
                rec.stop()

            self.assertFalse(rec._thread.is_alive())
            self.assertTrue(rec.telemetry_path.is_file())
            lines = [
                json.loads(line)
                for line in rec.telemetry_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            events = [row["event"] for row in lines]
            self.assertIn("round_start", events)
            self.assertIn("action", events)
            self.assertIn("round_outcome", events)
            self.assertIn("match_end", events)
            self.assertIn("keyframe", events)

            outcome_ev = next(r for r in lines if r["event"] == "round_outcome")
            self.assertEqual(outcome_ev["prev_round"], 1)
            self.assertEqual(outcome_ev["round"], 2)
            self.assertEqual(outcome_ev["hp_before"], 10)
            self.assertEqual(outcome_ev["hp_after"], 7)
            self.assertEqual(outcome_ev["hp_delta"], -3)
            self.assertIn("0,1", outcome_ev["scouted_enemy_board"])

            end_ev = next(r for r in lines if r["event"] == "match_end")
            self.assertEqual(end_ev["placement_signal"], "leave_3rd_4th")

            kf_cats = {r["category"] for r in lines if r["event"] == "keyframe"}
            self.assertEqual(
                kf_cats,
                {
                    "unknown_unit",
                    "round_deploy_end",
                    "scout_enemy_item",
                    "post_match",
                    "deploy",
                    "act_buy_shop",
                    "act_scout_opponent",
                },
            )
            jpg_files = list(rec.frames_dir.glob("*.jpg"))
            self.assertEqual(len(jpg_files), 8)  # incl. the 2nd R2 deploy frame that confirms the loss
            for jf in jpg_files:
                self.assertGreater(jf.stat().st_size, 500)

    def test_sell_bench_drag_down_to_shop_fallback_and_safe_dismiss_point(self) -> None:
        from contracts import HexCoord
        from mt_vision import ScreenReader

        # 1. Dismiss point must sit on top-left stone pedestal, far from (3,0) backline troop body!
        c30 = DEFAULT_LAYOUT.hex_center(HexCoord(3, 0))
        dp = DEFAULT_LAYOUT.unit_popup_dismiss_point
        self.assertLess(dp[1], 0.42, "Dismiss point must be well above board rows so (3,0) troop is never tapped")
        self.assertGreater(abs(dp[1] - c30[1]), 0.30)

        # 2. When live ScreenReader sees popup fail to close after Sell tap (or fail to open),
        # SELL_BENCH dismisses popup cleanly and drags bench slot down into shop sell tray!
        real_reader = ScreenReader(layout=DEFAULT_LAYOUT)
        non_blank = np.full((1094, 608, 3), 64, dtype=np.uint8)
        obs_deploy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            elixir=3,
            bench_slots=(
                SlotReading(),
                SlotReading(),
                SlotReading(occupied=True, stars=1, troop_id="spear_goblin"),
                SlotReading(),
                SlotReading(),
            ),
        )
        obs_popup = ScreenObservation(
            mode=ScreenMode.UNIT_POPUP,
            round_number=5,
            unit_popup_open=True,
            bench_slots=obs_deploy.bench_slots,
        )
        reads = iter([obs_deploy, obs_popup, obs_popup])
        real_reader.read = lambda _frame: next(reads)  # type: ignore[method-assign]

        win = _FakeWindow(frames=[non_blank, non_blank, non_blank])
        tracker = ShadowStateTracker(ruler="spirit_empress")
        tracker.state.bench[2] = OwnedUnit("spear_goblin", 1)
        bot = MergeTacticsBot(
            win,
            real_reader,
            _ScriptedBrain(BotAction(ActionKind.SELL_BENCH, bench_slot=2, reason="cycle sell")),
            tracker,
            DEFAULT_LAYOUT,
            ruler="spirit_empress",
            sleep_fn=lambda _s: None,
            time_fn=lambda: 10.0,
        )
        bot._select_unit_sell_button = lambda *_a, **_kw: DEFAULT_LAYOUT.unit_sell_button  # type: ignore[method-assign]
        _, act, executed = bot.step()
        self.assertEqual(act.kind, ActionKind.SELL_BENCH)
        self.assertTrue(executed)
        # A sent sell tap must never be followed by a blind fallback drag.
        self.assertEqual(win.drags, [])
        self.assertIsNone(tracker.state.bench[2])

        # 3. Pandora's Bench active B4 loader: when brain emits WAIT in DEPLOY and B4 is empty,
        # bot drags best non-board bench unit B1 -> B4 so Pandora's Bench transforms it next round!
        win_p = _FakeWindow(frames=[non_blank])
        tr_p = ShadowStateTracker(ruler="spirit_empress")
        tr_p.state.arena_modifier = "pandoras_bench"
        tr_p.state.round_number = 3
        tr_p.state.bench[0] = OwnedUnit("bomber", 1)  # paired with board bomber -> kept safe!
        tr_p.state.bench[1] = OwnedUnit("dark_prince", 1)  # off-board -> dragged to B4!
        tr_p.state.board[HexCoord(3, 2)] = OwnedUnit("bomber", 2)
        obs_p = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=6,
            elixir=1,
            arena_modifier="pandoras_bench",
            bench_slots=(
                SlotReading(True, 1, "bomber"),
                SlotReading(True, 1, "dark_prince"),
                SlotReading(),
                SlotReading(),
                SlotReading(),
            ),
        )
        bot_p = MergeTacticsBot(
            win_p,
            _ScriptedReader([obs_p]),
            _ScriptedBrain(BotAction(ActionKind.WAIT)),
            tr_p,
            DEFAULT_LAYOUT,
            ruler="spirit_empress",
            sleep_fn=lambda _s: None,
            time_fn=lambda: 20.0,
        )
        _, act_p, exec_p = bot_p.step()
        self.assertTrue(exec_p)
        self.assertEqual(len(win_p.drags), 1)
        p_src, p_dst = win_p.drags[0]
        self.assertAlmostEqual(p_src[0], DEFAULT_LAYOUT.bench_slot_centers[1][0], places=3)
        self.assertAlmostEqual(p_dst[0], DEFAULT_LAYOUT.bench_slot_centers[4][0], places=3)
        self.assertIsNone(tr_p.state.bench[1])
        self.assertIsNotNone(tr_p.state.bench[4])
        self.assertEqual(tr_p.state.bench[4].troop_id, "dark_prince")

    def test_session_purple_troop_glow_filter_2star_lock_shop_flip_wait_and_hex_pingpong_guard(
        self,
    ) -> None:
        from mt_vision import ScreenReader

        # 1. False purple Ace/buff glow directly on occupied hex (0,0) torso (0.319, 0.574) is filtered out in DEPLOY,
        # while a real green orb away from occupied hexes is still collected!
        tr_orb = ShadowStateTracker(ruler="spirit_empress")
        tr_orb.state.board[HexCoord(0, 0)] = OwnedUnit("pekka", 2)
        tr_orb.state.board[HexCoord(0, 2)] = OwnedUnit("mega_knight", 1)
        false_purple_00 = ArenaOrb(color="purple", center=(0.319, 0.574), radius_px=24.0)
        false_purple_02 = ArenaOrb(color="purple", center=(0.527, 0.573), radius_px=24.0)
        real_green_empty = ArenaOrb(color="green", center=(0.665, 0.566), radius_px=24.0)
        obs_glow = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=20,
            elixir=0,
            team_deployed=2,
            team_cap=2,
            board_slots={
                HexCoord(0, 0): SlotReading(True, 2, "pekka"),
                HexCoord(0, 2): SlotReading(True, 1, "mega_knight"),
            },
            arena_orbs=(false_purple_00, false_purple_02, real_green_empty),
        )
        seen_obs: list[ScreenObservation] = []

        class _CaptureObsBrain:
            def choose_action(self, obs_in: ScreenObservation, _st: Any) -> BotAction:
                seen_obs.append(obs_in)
                return BotAction(ActionKind.WAIT)

        bot_glow = MergeTacticsBot(
            _FakeWindow(),
            _ScriptedReader([obs_glow]),
            _CaptureObsBrain(),
            tr_orb,
            DEFAULT_LAYOUT,
            ruler="spirit_empress",
            sleep_fn=lambda _s: None,
            time_fn=lambda: 50.0,
        )
        bot_glow.step()
        self.assertEqual(seen_obs[0].arena_orbs, (real_green_empty,))

        # 2. 2* Magic Archer on (3,3) must NOT de-level to 1* across 5 noisy silver-star clipping frames,
        # and MOVE_ON_BOARD locks known troop_id against force=True 1-frame 3D-angle flips (pekka <-> bandit).
        tr_ma = ShadowStateTracker(ruler="spirit_empress")
        tr_ma.state.board[HexCoord(0, 1)] = OwnedUnit("magic_archer", 2)
        tr_ma.record_action(
            BotAction(
                ActionKind.MOVE_ON_BOARD,
                source_hex=HexCoord(0, 1),
                target_hex=HexCoord(3, 3),
            )
        )
        for _ in range(5):
            tr_ma.reconcile(
                ScreenObservation(
                    mode=ScreenMode.DEPLOY,
                    round_number=5,
                    team_deployed=1,
                    team_cap=6,
                    board_slots={
                        HexCoord(3, 3): SlotReading(True, 1, "magic_archer"),
                    },
                )
            )
        self.assertEqual(tr_ma.state.board[HexCoord(3, 3)].stars, 2)
        tr_ma.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=5,
                team_deployed=1,
                team_cap=6,
                board_slots={
                    HexCoord(3, 3): SlotReading(True, 2, "bandit"),
                },
            ),
            force=True,
        )
        self.assertEqual(tr_ma.state.board[HexCoord(3, 3)].troop_id, "magic_archer")

        # 3. Post-BUY_SHOP shop-flip animation micro-wait prevents phantom double-buy on stale [goblin_machine, dart_goblin, magic_archer]
        non_blank = np.full((1094, 608, 3), 80, dtype=np.uint8)
        live_sr = ScreenReader.__new__(ScreenReader)
        pre_shop = (
            ShopOffer(0, "goblin_machine", 4, True, False),
            ShopOffer(1, "dart_goblin", 3, True, False),
            ShopOffer(2, "magic_archer", 3, True, False),
        )
        fresh_shop = (
            ShopOffer(0, "musketeer", 3, True, False),
            ShopOffer(1, "witch", 4, True, False),
            ShopOffer(2, "boss_bandit", 5, False, False),
        )
        obs_b1 = ScreenObservation(
            mode=ScreenMode.DEPLOY, round_number=5, elixir=7, shop=pre_shop
        )
        # Stale mid-flip frame 120ms later: elixir already dropped 7 -> 4, but shop still shows pre_shop!
        obs_stale_flip = ScreenObservation(
            mode=ScreenMode.DEPLOY, round_number=5, elixir=4, shop=pre_shop
        )
        obs_fresh_after_wait = ScreenObservation(
            mode=ScreenMode.DEPLOY, round_number=5, elixir=4, shop=fresh_shop
        )
        sr_seq = iter([obs_b1, obs_stale_flip, obs_fresh_after_wait])
        live_sr.read = lambda _f: next(sr_seq)  # type: ignore[method-assign]
        clock_flip = _FakeClock(100.0)
        seen_step2_shops: list[tuple[str | None, ...]] = []

        class _InspectShopBrain:
            def __init__(self) -> None:
                self.calls = 0

            def choose_action(self, o_in: ScreenObservation, _st: Any) -> BotAction:
                self.calls += 1
                if self.calls == 1:
                    return BotAction(ActionKind.BUY_SHOP, shop_slot=2, reason="buy magic_archer")
                seen_step2_shops.append(tuple(s.troop_id for s in o_in.shop))
                return BotAction(ActionKind.WAIT)

        tr_flip = ShadowStateTracker(ruler="spirit_empress")
        tr_flip.state.board[HexCoord(3, 1)] = OwnedUnit("magic_archer", 2)
        bot_flip = MergeTacticsBot(
            _FakeWindow(frames=[non_blank, non_blank, non_blank]),
            live_sr,
            _InspectShopBrain(),
            tr_flip,
            DEFAULT_LAYOUT,
            ruler="spirit_empress",
            sleep_fn=clock_flip.sleep,
            time_fn=clock_flip.now,
        )
        bot_flip.step()
        bot_flip.step()
        self.assertEqual(seen_step2_shops, [("musketeer", "witch", "boss_bandit")])

        # 4. Bot-level reverse MOVE_ON_BOARD ping-pong firewall blocks (1,0)->(0,1) right after (0,1)->(1,0)
        tr_pp = ShadowStateTracker(ruler="spirit_empress")
        tr_pp.state.round_number = 5
        tr_pp.state.board[HexCoord(0, 1)] = OwnedUnit("pekka", 2)
        obs_pp = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=5, time_left=20, elixir=0)
        bot_pp = MergeTacticsBot(
            _FakeWindow(),
            _ScriptedReader([obs_pp, obs_pp]),
            _ScriptedBrain(
                [
                    BotAction(ActionKind.MOVE_ON_BOARD, source_hex=HexCoord(0, 1), target_hex=HexCoord(1, 0)),
                    BotAction(ActionKind.MOVE_ON_BOARD, source_hex=HexCoord(1, 0), target_hex=HexCoord(0, 1)),
                ]
            ),
            tr_pp,
            DEFAULT_LAYOUT,
            ruler="spirit_empress",
            sleep_fn=lambda _s: None,
            time_fn=lambda: 10.0,
        )
        _, m_act1, m_exec1 = bot_pp.step()
        _, m_act2, m_exec2 = bot_pp.step()
        self.assertEqual((m_act1.kind, m_exec1), (ActionKind.MOVE_ON_BOARD, True))
        self.assertEqual((m_act2.kind, m_exec2), (ActionKind.WAIT, False))


if __name__ == "__main__":
    unittest.main()
