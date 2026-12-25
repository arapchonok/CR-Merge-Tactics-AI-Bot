"""Regression tests for v5 audit (R1), Assassin >= 2 (R2), Arena Orbs (R3), and Spear Goblin (R4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock
import unittest

import cv2
import numpy as np

from contracts import (
    ActionKind,
    ArenaOrb,
    BotAction,
    HexCoord,
    MatchShadowState,
    OpponentSlotReading,
    OwnedUnit,
    QuestOption,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
from mt_bot import MergeTacticsBot
from mt_brain import RoyaleKingBrain
import mt_data
from mt_layout import CLIENT_HEIGHT, CLIENT_WIDTH, DEFAULT_LAYOUT, crop_video_to_client
import mt_state
from mt_state import ShadowStateTracker
from mt_vision import ScreenReader
from tests.recordings import needs_recordings

ROOT = Path(__file__).resolve().parent.parent
VIDEO5_PATH = ROOT / "video05.mp4"


def _load_video5_frames(frame_indices: tuple[int, ...]) -> dict[int, np.ndarray]:
    if not VIDEO5_PATH.is_file():
        raise FileNotFoundError(f"Missing reference video: {VIDEO5_PATH}")
    cap = cv2.VideoCapture(str(VIDEO5_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {VIDEO5_PATH}")
    frames: dict[int, np.ndarray] = {}
    try:
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"Failed to read frame {idx} from {VIDEO5_PATH}")
            frames[idx] = cv2.cvtColor(crop_video_to_client(bgr), cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    return frames


@dataclass
class _FakeBotLayout:
    damage_close_button: tuple[float, float] = (0.11, 0.21)
    scouting_back_button: tuple[float, float] = (0.50, 0.90)
    unit_sell_button: tuple[float, float] = (0.85, 0.62)
    unit_unequip_button: tuple[float, float] = (0.85, 0.70)
    unit_popup_dismiss_point: tuple[float, float] = (0.15, 0.50)
    inventory_item_slot: tuple[float, float] = (0.14, 0.78)
    quest_option_points: tuple[tuple[float, float], tuple[float, float]] = (
        (0.50, 0.42),
        (0.50, 0.58),
    )
    shop_slot_centers: tuple[
        tuple[float, float], tuple[float, float], tuple[float, float]
    ] = ((0.24, 0.89), (0.50, 0.89), (0.76, 0.89))
    bench_slot_centers: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ] = (
        (0.18, 0.72),
        (0.34, 0.72),
        (0.50, 0.72),
        (0.66, 0.72),
        (0.82, 0.72),
    )
    top_player_slot_points: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ] = (
        (0.16, 0.06),
        (0.39, 0.06),
        (0.61, 0.06),
        (0.84, 0.06),
    )

    def hex_center(self, coord: HexCoord) -> tuple[float, float]:
        return (0.20 + coord.col * 0.15, 0.35 + coord.row * 0.08)


class _FakeWindow:
    def __init__(self) -> None:
        self.taps: list[tuple[tuple[int, int, int, int], tuple[float, float]]] = []
        self.drags: list[
            tuple[tuple[int, int, int, int], tuple[float, float], tuple[float, float]]
        ] = []
        self.keys: dict[int, bool] = {}

    def find(self) -> int:
        return 101

    def focus(self) -> bool:
        return True

    def capture(self) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        return np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8), (
            0,
            0,
            CLIENT_WIDTH,
            CLIENT_HEIGHT,
        )

    def tap(
        self, bounds: tuple[int, int, int, int], point: tuple[float, float], **_kwargs
    ) -> None:
        self.taps.append((bounds, point))

    def drag(
        self,
        bounds: tuple[int, int, int, int],
        start: tuple[float, float],
        end: tuple[float, float],
        **_kwargs,
    ) -> None:
        self.drags.append((bounds, start, end))

    def key_down(self, code: int) -> bool:
        return bool(self.keys.get(code, False))


class TestR2AssassinsActivation(unittest.TestCase):
    def setUp(self) -> None:
        self.brain = RoyaleKingBrain()

    def test_own_single_assassin_or_emblem_stays_non_flank(self) -> None:
        # Each single assassin (1/2) should take frontline (0,1)/(0,3), NOT flank (0,0)/(0,4).
        for assassin_id in ("bandit", "stab_goblin", "royal_ghost"):
            units = [
                OwnedUnit("mega_knight", 2),
                OwnedUnit(assassin_id, 2),
                OwnedUnit("archer_queen", 2),
            ]
            board = self.brain._optimal_board_assignment(units, assassin_threat=False)
            pos_of = {u.troop_id: coord for coord, u in board.items()}
            self.assertIn(
                pos_of[assassin_id],
                (HexCoord(0, 1), HexCoord(0, 3)),
                f"Expected 1/2 {assassin_id} on frontline (0,1)/(0,3), got {pos_of[assassin_id]}",
            )

        # Single assassin_emblem on archer_queen (0 natural assassins -> 1/2) stays backline carry.
        board_emblem = self.brain._optimal_board_assignment(
            [
                OwnedUnit("mega_knight", 2),
                OwnedUnit("valkyrie", 2),
                OwnedUnit("archer_queen", 2, item_id="assassin_emblem"),
            ],
            assassin_threat=False,
        )
        pos_emblem = {u.troop_id: coord for coord, u in board_emblem.items()}
        self.assertEqual(pos_emblem["archer_queen"], HexCoord(3, 2))

        # Redundant assassin_emblem on an already-assassin (still 1/2) stays non-flank.
        board_redundant = self.brain._optimal_board_assignment(
            [
                OwnedUnit("mega_knight", 2),
                OwnedUnit("bandit", 2, item_id="assassin_emblem"),
                OwnedUnit("archer_queen", 2),
            ],
            assassin_threat=False,
        )
        pos_redundant = {u.troop_id: coord for coord, u in board_redundant.items()}
        self.assertIn(pos_redundant["bandit"], (HexCoord(0, 1), HexCoord(0, 3)))

    def test_own_two_assassins_or_emblem_combo_jumps_to_flanks(self) -> None:
        # 2/4 natural assassins: bandit + stab_goblin both jump to (0,0)/(0,4).
        board_two = self.brain._optimal_board_assignment(
            [
                OwnedUnit("mega_knight", 2),
                OwnedUnit("bandit", 2),
                OwnedUnit("stab_goblin", 2),
                OwnedUnit("archer_queen", 2),
            ],
            assassin_threat=False,
        )
        pos_two = {u.troop_id: coord for coord, u in board_two.items()}
        self.assertIn(pos_two["bandit"], (HexCoord(0, 0), HexCoord(0, 4)))
        self.assertIn(pos_two["stab_goblin"], (HexCoord(0, 0), HexCoord(0, 4)))
        self.assertNotEqual(pos_two["bandit"], pos_two["stab_goblin"])

        # 1 natural assassin + assassin_emblem on non-assassin valkyrie -> 2/4 active -> both flank!
        board_combo = self.brain._optimal_board_assignment(
            [
                OwnedUnit("mega_knight", 2),
                OwnedUnit("bandit", 2),
                OwnedUnit("valkyrie", 2, item_id="assassin_emblem"),
                OwnedUnit("archer_queen", 2),
            ],
            assassin_threat=False,
        )
        pos_combo = {u.troop_id: coord for coord, u in board_combo.items()}
        self.assertIn(pos_combo["bandit"], (HexCoord(0, 0), HexCoord(0, 4)))
        self.assertIn(pos_combo["valkyrie"], (HexCoord(0, 0), HexCoord(0, 4)))
        self.assertNotEqual(pos_combo["bandit"], pos_combo["valkyrie"])

    def test_enemy_single_assassin_does_not_trigger_anti_assassin_bait(self) -> None:
        tracker = ShadowStateTracker()
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=2,
                opponents=(
                    OpponentSlotReading(slot=0, is_self=True, alive=True, hp=10),
                    OpponentSlotReading(
                        slot=1,
                        alive=True,
                        is_next_opponent=True,
                        popup_troop_id="bandit",
                        popup_stars=2,
                    ),
                ),
            )
        )
        self.assertFalse(tracker.state.lobby_has_assassins)
        self.assertFalse(tracker.state.next_opponent_has_assassins)

        # Even after scouting a board with only 1 assassin and no "assassin" active trait:
        tracker.record_action(BotAction(ActionKind.SCOUT_OPPONENT, opponent_slot=1))
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.SCOUTING,
                scouting_back_visible=True,
                scouted_active_traits=("forest",),
                scouted_board_slots={
                    HexCoord(0, 0): SlotReading(occupied=True, stars=2, troop_id="bandit"),
                    HexCoord(0, 2): SlotReading(occupied=True, stars=2, troop_id="mega_knight"),
                },
            )
        )
        self.assertFalse(tracker.state.lobby_has_assassins)
        self.assertFalse(tracker.state.next_opponent_has_assassins)

        # With threat False, tanks stay on frontline row 0 (not pulled back as anti-assassin bait).
        state = MatchShadowState(
            round_number=3,
            team_cap=3,
            lobby_has_assassins=tracker.state.lobby_has_assassins,
            next_opponent_has_assassins=tracker.state.next_opponent_has_assassins,
            board={
                HexCoord(0, 2): OwnedUnit("giant", 2),
                HexCoord(0, 1): OwnedUnit("valkyrie", 2),
                HexCoord(3, 2): OwnedUnit("archer_queen", 2),
            },
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=15,
            elixir=0,
            team_deployed=3,
            team_cap=3,
        )
        action = self.brain.choose_action(obs, state)
        self.assertEqual(action.kind, ActionKind.WAIT)

    def test_enemy_active_two_assassins_activates_threat_and_anti_assassin(self) -> None:
        # Path A: popup_trait_id="assassin"
        t_popup = ShadowStateTracker()
        t_popup.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=3,
                opponents=(
                    OpponentSlotReading(slot=0, is_self=True, alive=True, hp=10),
                    OpponentSlotReading(
                        slot=1,
                        alive=True,
                        is_next_opponent=True,
                        popup_trait_id="assassin",
                    ),
                ),
            )
        )
        self.assertTrue(t_popup.state.lobby_has_assassins)
        self.assertTrue(t_popup.state.next_opponent_has_assassins)

        # Path B: "assassin" in scouted_active_traits
        t_scout_trait = ShadowStateTracker()
        t_scout_trait.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=3,
                opponents=(
                    OpponentSlotReading(slot=0, is_self=True, alive=True, hp=10),
                    OpponentSlotReading(slot=1, alive=True, is_next_opponent=True),
                ),
            )
        )
        t_scout_trait.record_action(BotAction(ActionKind.SCOUT_OPPONENT, opponent_slot=1))
        t_scout_trait.reconcile(
            ScreenObservation(
                mode=ScreenMode.SCOUTING,
                scouting_back_visible=True,
                scouted_active_traits=("assassin",),
            )
        )
        self.assertTrue(t_scout_trait.state.lobby_has_assassins)
        self.assertTrue(t_scout_trait.state.next_opponent_has_assassins)

        # Path C: 2 distinct ASSASSIN_TROOP_IDS on scouted board / popups
        t_two_ids = ShadowStateTracker()
        t_two_ids.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=3,
                opponents=(
                    OpponentSlotReading(slot=0, is_self=True, alive=True, hp=10),
                    OpponentSlotReading(slot=1, alive=True, is_next_opponent=True),
                ),
            )
        )
        t_two_ids.record_action(BotAction(ActionKind.SCOUT_OPPONENT, opponent_slot=1))
        t_two_ids.reconcile(
            ScreenObservation(
                mode=ScreenMode.SCOUTING,
                scouting_back_visible=True,
                scouted_board_slots={
                    HexCoord(0, 0): SlotReading(occupied=True, stars=2, troop_id="bandit"),
                    HexCoord(0, 4): SlotReading(occupied=True, stars=2, troop_id="stab_goblin"),
                },
            )
        )
        self.assertTrue(t_two_ids.state.lobby_has_assassins)
        self.assertTrue(t_two_ids.state.next_opponent_has_assassins)

        # Anti-assassin reaction triggers when threat is True (moves exposed corner carry).
        state = MatchShadowState(
            round_number=4,
            team_cap=3,
            next_opponent_has_assassins=t_two_ids.state.next_opponent_has_assassins,
            board={
                HexCoord(0, 2): OwnedUnit("giant", 2),
                HexCoord(0, 1): OwnedUnit("valkyrie", 2),
                HexCoord(3, 0): OwnedUnit("archer_queen", 2),
            },
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=15,
            elixir=0,
            team_deployed=3,
            team_cap=3,
        )
        action = self.brain.choose_action(obs, state)
        self.assertEqual(action.kind, ActionKind.MOVE_ON_BOARD)
        self.assertEqual(action.source_hex, HexCoord(3, 0))
        self.assertNotIn(action.target_hex, (HexCoord(3, 0), HexCoord(3, 4)))

    def test_anonymous_scout_does_not_accumulate_across_scouts_and_clears(self) -> None:
        # 1. Two consecutive anonymous scouts (target_slot=None) each with 1 distinct assassin
        # must NOT combine into lobby_has_assassins=True.
        tracker = ShadowStateTracker()
        tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2))
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.SCOUTING,
                scouting_back_visible=True,
                scouted_active_traits=("ace",),
                scouted_board_slots={
                    HexCoord(0, 0): SlotReading(occupied=True, stars=2, troop_id="bandit"),
                    HexCoord(0, 2): SlotReading(occupied=True, stars=2, troop_id="mega_knight"),
                },
            )
        )
        self.assertFalse(tracker.state.lobby_has_assassins)
        self.assertFalse(tracker.state.next_opponent_has_assassins)

        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.SCOUTING,
                scouting_back_visible=True,
                scouted_active_traits=("goblin",),
                scouted_board_slots={
                    HexCoord(0, 4): SlotReading(occupied=True, stars=2, troop_id="stab_goblin"),
                    HexCoord(0, 2): SlotReading(occupied=True, stars=2, troop_id="knight"),
                },
            )
        )
        self.assertFalse(tracker.state.lobby_has_assassins)
        self.assertFalse(tracker.state.next_opponent_has_assassins)

        # 2. Active anonymous ("ace", "assassin") clears on subsequent anonymous non-assassin scout.
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.SCOUTING,
                scouting_back_visible=True,
                scouted_active_traits=("ace", "assassin"),
                scouted_board_slots={
                    HexCoord(0, 0): SlotReading(occupied=True, stars=2, troop_id="bandit"),
                    HexCoord(0, 4): SlotReading(occupied=True, stars=2, troop_id="stab_goblin"),
                },
            )
        )
        self.assertTrue(tracker.state.lobby_has_assassins)

        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.SCOUTING,
                scouting_back_visible=True,
                scouted_active_traits=("noble",),
                scouted_board_slots={
                    HexCoord(0, 2): SlotReading(occupied=True, stars=2, troop_id="knight"),
                },
            )
        )
        self.assertFalse(tracker.state.lobby_has_assassins)

        # 3. Active anonymous ("ace", "assassin") also clears on round transition.
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.SCOUTING,
                scouting_back_visible=True,
                scouted_active_traits=("ace", "assassin"),
                scouted_board_slots={
                    HexCoord(0, 0): SlotReading(occupied=True, stars=2, troop_id="bandit"),
                    HexCoord(0, 4): SlotReading(occupied=True, stars=2, troop_id="stab_goblin"),
                },
            )
        )
        self.assertTrue(tracker.state.lobby_has_assassins)

        tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=3))
        self.assertFalse(tracker.state.lobby_has_assassins)


@needs_recordings
class TestR3ArenaOrbs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = ScreenReader()
        cls.frames = _load_video5_frames((1500, 2190, 2250, 2370, 2700, 4530, 4740))

    def test_real_video_orbs_green_blue_and_false_positive_rejection(self) -> None:
        for f_idx in (1500, 2700, 4530):
            obs = self.reader.read(self.frames[f_idx])
            colors = [o.color for o in obs.arena_orbs]
            self.assertIn("green", colors, f"Expected green orb at v5 f={f_idx}, got {obs.arena_orbs}")

        for f_idx in (2190, 2250):
            obs = self.reader.read(self.frames[f_idx])
            colors = [o.color for o in obs.arena_orbs]
            self.assertIn("blue", colors, f"Expected blue orb at v5 f={f_idx}, got {obs.arena_orbs}")
        colors_2250 = [o.color for o in self.reader.read(self.frames[2250]).arena_orbs]
        self.assertIn("green", colors_2250, f"Expected lingering green orb at v5 f=2250, got {colors_2250}")

        # f=2190 has a merge flash around (290, 780) -> normalized (0.477, 0.713) which must NOT be detected.
        obs_2190 = self.reader.read(self.frames[2190])
        for orb in obs_2190.arena_orbs:
            dist_flash = ((orb.center[0] - 290.0 / CLIENT_WIDTH) ** 2 + (orb.center[1] - 780.0 / CLIENT_HEIGHT) ** 2) ** 0.5
            self.assertGreater(dist_flash, 0.08, f"Merge flash false positive detected: {orb}")

        # f=2370 (drag hex outlines) and f=4740 (battle effects) must produce zero false orbs.
        self.assertEqual(self.reader.read(self.frames[2370]).arena_orbs, ())
        self.assertEqual(self.reader.read(self.frames[4740]).arena_orbs, ())

    def test_synthetic_purple_orb_positive_and_negative_filters(self) -> None:
        base = self.frames[2370]

        # Positive: circular purple orb inside arena_orb_rect at (300, 620).
        pos_frame = base.copy()
        cv2.circle(pos_frame, (300, 620), 26, (185, 65, 210), -1)
        obs_pos = self.reader.read(pos_frame)
        purple_orbs = [o for o in obs_pos.arena_orbs if o.color == "purple"]
        self.assertEqual(len(purple_orbs), 1, f"Expected 1 purple orb, got {obs_pos.arena_orbs}")
        self.assertAlmostEqual(purple_orbs[0].center[0], 300.0 / CLIENT_WIDTH, delta=0.03)
        self.assertAlmostEqual(purple_orbs[0].center[1], 620.0 / CLIENT_HEIGHT, delta=0.03)

        # Negative 1: non-circular purple streak on arena -> rejected.
        streak_frame = base.copy()
        cv2.line(streak_frame, (180, 560), (360, 575), (185, 65, 210), 6)
        obs_streak = self.reader.read(streak_frame)
        self.assertEqual(obs_streak.arena_orbs, (), f"Expected streak rejection, got {obs_streak.arena_orbs}")

        # Negative 2: bottom purple sell banner (y > 940) -> rejected.
        banner_frame = base.copy()
        banner_frame[950:1040, 120:490] = (185, 65, 210)
        obs_banner = self.reader.read(banner_frame)
        self.assertEqual(obs_banner.arena_orbs, (), f"Expected bottom banner rejection, got {obs_banner.arena_orbs}")

    def test_synthetic_corner_orbs_green_blue_purple_detected(self) -> None:
        base = self.frames[2370]
        cx, cy = 130, 450
        for color_name, rgb in (
            ("green", (148, 220, 99)),
            ("blue", (65, 179, 220)),
            ("purple", (186, 66, 210)),
        ):
            corner_frame = base.copy()
            cv2.circle(corner_frame, (cx, cy), 24, rgb, -1)
            obs = self.reader.read(corner_frame)
            matched = [o for o in obs.arena_orbs if o.color == color_name]
            self.assertEqual(
                len(matched),
                1,
                f"Expected 1 corner {color_name} orb at ({cx}, {cy}), got {obs.arena_orbs}",
            )
            self.assertAlmostEqual(matched[0].center[0], cx / float(CLIENT_WIDTH), delta=0.03)
            self.assertAlmostEqual(matched[0].center[1], cy / float(CLIENT_HEIGHT), delta=0.03)

    def test_brain_collect_orb_priority_and_under_cap_emergency_guard(self) -> None:
        brain = RoyaleKingBrain()
        orb = ArenaOrb(color="green", center=(0.25, 0.64), radius_px=24.0)
        state = MatchShadowState(
            round_number=2,
            team_cap=3,
            bench=[OwnedUnit("knight", 1), None, None, None, None],
            board={HexCoord(0, 2): OwnedUnit("giant", 1)},
        )

        # Normal DEPLOY & BATTLE both emit COLLECT_ORB at orb.center.
        for mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE):
            obs = ScreenObservation(
                mode=mode,
                round_number=2,
                time_left=15 if mode == ScreenMode.DEPLOY else None,
                elixir=4,
                team_deployed=1,
                team_cap=3,
                arena_orbs=(orb,),
            )
            act = brain.choose_action(obs, state)
            self.assertEqual(act.kind, ActionKind.COLLECT_ORB)
            self.assertEqual(act.target_point, (0.25, 0.64))

        # Emergency DEPLOY under-cap at time_left <= 1 deploys unit instead of tapping orb.
        obs_emerg = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            time_left=1,
            elixir=0,
            team_deployed=1,
            team_cap=3,
            arena_orbs=(orb,),
        )
        act_emerg = brain.choose_action(obs_emerg, state)
        self.assertEqual(act_emerg.kind, ActionKind.BENCH_TO_BOARD)

    def test_bot_live_tap_cooldown_no_state_mutation_and_dry_run_logging(self) -> None:
        orb = ArenaOrb(color="blue", center=(0.224, 0.680), radius_px=25.0)
        obs_with_orb = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=15,
            elixir=4,
            team_deployed=1,
            team_cap=3,
            bench_slots=(
                SlotReading(occupied=True, stars=1, troop_id="knight"),
                SlotReading(),
                SlotReading(),
                SlotReading(),
                SlotReading(),
            ),
            board_slots={HexCoord(0, 2): SlotReading(occupied=True, stars=1, troop_id="giant")},
            arena_orbs=(orb,),
        )

        # Live bot (dry_run=False)
        win_live = _FakeWindow()
        tracker_live = ShadowStateTracker()
        tracker_live.state.round_number = 3
        tracker_live.state.team_cap = 3
        tracker_live.state.bench[0] = OwnedUnit("knight", 1)
        tracker_live.state.board[HexCoord(0, 2)] = OwnedUnit("giant", 1)
        now_box = [100.0]

        reader_live = Mock()
        reader_live.read.return_value = obs_with_orb
        bot_live = MergeTacticsBot(
            win_live,
            reader_live,
            RoyaleKingBrain(),
            tracker_live,
            _FakeBotLayout(),
            dry_run=False,
            sleep_fn=lambda _s: None,
            time_fn=lambda: now_box[0],
        )

        _, act1, exec1 = bot_live.step()
        self.assertTrue(exec1)
        self.assertEqual(act1.kind, ActionKind.COLLECT_ORB)
        self.assertEqual(act1.target_point, (0.224, 0.680))
        self.assertEqual(len(win_live.taps), 1)
        self.assertEqual(win_live.taps[0][1], (0.224, 0.680))
        # Bench & board must NOT be mutated by orb collection.
        self.assertEqual(tracker_live.state.bench[0].troop_id, "knight")
        self.assertIn(HexCoord(0, 2), tracker_live.state.board)

        # Next frame (0.2s later) with same orb still visible: cooldown blocks spam-tap and allows deploy!
        now_box[0] = 100.2
        _, act2, exec2 = bot_live.step()
        self.assertTrue(exec2)
        self.assertEqual(act2.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(len(win_live.taps), 1)

        # After cooldown (> 2.5s) expires, orb can be tapped again.
        now_box[0] = 103.0
        _, act3, exec3 = bot_live.step()
        self.assertTrue(exec3)
        self.assertEqual(act3.kind, ActionKind.COLLECT_ORB)
        self.assertEqual(len(win_live.taps), 2)

        # Dry-run bot (dry_run=True): logs collect_orb cleanly without tapping window.
        win_dry = _FakeWindow()
        tracker_dry = ShadowStateTracker()
        tracker_dry.state.round_number = 3
        tracker_dry.state.team_cap = 3
        reader_dry = Mock()
        reader_dry.read.return_value = obs_with_orb
        logs: list[str] = []
        bot_dry = MergeTacticsBot(
            win_dry,
            reader_dry,
            RoyaleKingBrain(),
            tracker_dry,
            _FakeBotLayout(),
            dry_run=True,
            sleep_fn=lambda _s: None,
            time_fn=lambda: 200.0,
        )
        bot_dry.run_loop(max_steps=1, start_paused=False, log_fn=logs.append)
        self.assertEqual(win_dry.taps, [])
        self.assertEqual(win_dry.drags, [])
        self.assertTrue(
            any("DRY-RUN: collect_orb [blue]" in line for line in logs),
            f"Expected DRY-RUN collect_orb log, got {logs}",
        )


@needs_recordings
class TestR4SpearGoblinAndDebounce(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = ScreenReader()
        cls.frames = _load_video5_frames((3646, 3695, 3720, 3780, 4200))

    def test_video5_spear_goblin_replay_positions_backline_row_3(self) -> None:
        # 1. Vision verifies spear_goblin on B2 (not bandit) and shop spear_goblin at f=3720.
        for f_idx in (3646, 3695, 3720):
            obs = self.reader.read(self.frames[f_idx])
            self.assertEqual(obs.bench_slots[2].troop_id, "spear_goblin", f"f={f_idx}: {obs.bench_slots[2]}")
            self.assertEqual(obs.bench_slots[2].stars, 1)
        obs_3720 = self.reader.read(self.frames[3720])
        self.assertEqual(obs_3720.shop[1].troop_id, "spear_goblin")
        obs_4200 = self.reader.read(self.frames[4200])
        self.assertEqual(obs_4200.bench_slots[2].troop_id, "spear_goblin")
        self.assertEqual(obs_4200.bench_slots[2].stars, 2)

        # 2. Full state + brain replay of f=3646..4350: B2 spear_goblin + arrow buy -> 2* -> backline row 3.
        tracker = ShadowStateTracker()
        tracker.state.round_number = 4
        tracker.state.team_cap = 5
        tracker.state.board = {
            HexCoord(0, 2): OwnedUnit("knight", 2),
            HexCoord(0, 1): OwnedUnit("giant", 2),
            HexCoord(0, 3): OwnedUnit("valkyrie", 2),
            HexCoord(3, 1): OwnedUnit("archer", 2),
            HexCoord(3, 2): OwnedUnit("musketeer", 2),
        }
        tracker.state.bench = [
            OwnedUnit("firecracker", 1),
            None,
            OwnedUnit("spear_goblin", 1),
            None,
            None,
        ]
        obs_buy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=12,
            elixir=2,
            team_deployed=5,
            team_cap=5,
            shop=(
                ShopOffer(slot=0, troop_id="magic_archer", cost=3, affordable=False),
                ShopOffer(slot=1, troop_id="spear_goblin", cost=2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(slot=2, troop_id="princess", cost=4, affordable=False),
            ),
            bench_slots=(
                SlotReading(occupied=True, stars=1, troop_id="firecracker"),
                SlotReading(),
                SlotReading(occupied=True, stars=1, troop_id="spear_goblin"),
                SlotReading(),
                SlotReading(),
            ),
            board_slots={
                HexCoord(0, 2): SlotReading(occupied=True, stars=2, troop_id="knight"),
                HexCoord(0, 1): SlotReading(occupied=True, stars=2, troop_id="giant"),
                HexCoord(0, 3): SlotReading(occupied=True, stars=2, troop_id="valkyrie"),
                HexCoord(3, 1): SlotReading(occupied=True, stars=2, troop_id="archer"),
                HexCoord(3, 2): SlotReading(occupied=True, stars=2, troop_id="musketeer"),
            },
        )
        tracker.reconcile(obs_buy)
        brain = RoyaleKingBrain()
        buy_action = brain.choose_action(obs_buy, tracker.state)
        self.assertEqual(buy_action.kind, ActionKind.BUY_SHOP)
        self.assertEqual(buy_action.shop_slot, 1)
        tracker.record_action(buy_action, obs_buy)

        # Merged 2* unit stays spear_goblin on B2.
        self.assertIsNotNone(tracker.state.bench[2])
        self.assertEqual(tracker.state.bench[2].troop_id, "spear_goblin")
        self.assertEqual(tracker.state.bench[2].stars, 2)

        # Round 5 opens team_cap=6 (f=4350): 2* spear_goblin must deploy to backline row == 3 (NEVER row == 0).
        obs_deploy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=15,
            elixir=0,
            team_deployed=5,
            team_cap=6,
            bench_slots=(
                SlotReading(occupied=True, stars=1, troop_id="firecracker"),
                SlotReading(),
                SlotReading(occupied=True, stars=2, troop_id="spear_goblin"),
                SlotReading(),
                SlotReading(),
            ),
            board_slots={
                HexCoord(0, 2): SlotReading(occupied=True, stars=2, troop_id="knight"),
                HexCoord(0, 1): SlotReading(occupied=True, stars=2, troop_id="giant"),
                HexCoord(0, 3): SlotReading(occupied=True, stars=2, troop_id="valkyrie"),
                HexCoord(3, 1): SlotReading(occupied=True, stars=2, troop_id="archer"),
                HexCoord(3, 2): SlotReading(occupied=True, stars=2, troop_id="musketeer"),
            },
        )
        tracker.reconcile(obs_deploy)
        deploy_action = brain.choose_action(obs_deploy, tracker.state)
        self.assertEqual(deploy_action.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(deploy_action.bench_slot, 2)
        self.assertIsNotNone(deploy_action.target_hex)
        self.assertEqual(deploy_action.target_hex.row, 3)

    def test_arrow_buy_promotes_misread_bench_unit_and_bench_debounce_buy_lock(self) -> None:
        # Scenario A: Misread B2 ("bandit" 1* from stale vision) gets corrected on arrow BUY_SHOP("spear_goblin").
        tracker = ShadowStateTracker()
        tracker.state.round_number = 4
        tracker.state.bench[2] = OwnedUnit("bandit", 1)
        obs_arrow = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            elixir=4,
            shop=(
                ShopOffer(slot=0),
                ShopOffer(slot=1, troop_id="spear_goblin", cost=2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(slot=2),
            ),
            bench_slots=(
                SlotReading(),
                SlotReading(),
                SlotReading(occupied=True, stars=1, troop_id="bandit"),
                SlotReading(),
                SlotReading(),
            ),
        )
        tracker.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=1), obs_arrow)
        self.assertIsNotNone(tracker.state.bench[2])
        self.assertEqual(tracker.state.bench[2].troop_id, "spear_goblin")
        self.assertEqual(tracker.state.bench[2].stars, 2)

        # Scenario B: Bench debounce (known -> different_known requires 2 frames; buy_locked requires 6 frames).
        t_deb = ShadowStateTracker()
        obs_buy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            elixir=4,
            shop=(ShopOffer(slot=0, troop_id="spear_goblin", cost=2, affordable=True), ShopOffer(1), ShopOffer(2)),
        )
        t_deb.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=0), obs_buy)
        self.assertEqual(t_deb.state.bench[0].troop_id, "spear_goblin")
        self.assertTrue(t_deb._bench_buy_locked[0])

        flicker_obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            bench_slots=(
                SlotReading(occupied=True, stars=1, troop_id="bandit"),
                SlotReading(),
                SlotReading(),
                SlotReading(),
                SlotReading(),
            ),
        )
        for _ in range(5):
            t_deb.reconcile(flicker_obs)
            self.assertEqual(t_deb.state.bench[0].troop_id, "spear_goblin")
        # 6th consecutive differing observation updates buy-locked slot.
        t_deb.reconcile(flicker_obs)
        self.assertEqual(t_deb.state.bench[0].troop_id, "bandit")

        # Non-buy-locked slot requires 4 consecutive frames before overwriting a known ID.
        knight_obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            bench_slots=(
                SlotReading(occupied=True, stars=1, troop_id="knight"),
                SlotReading(),
                SlotReading(),
                SlotReading(),
                SlotReading(),
            ),
        )
        for _ in range(3):
            t_deb.reconcile(knight_obs)
            self.assertEqual(t_deb.state.bench[0].troop_id, "bandit")
        t_deb.reconcile(knight_obs)
        self.assertEqual(t_deb.state.bench[0].troop_id, "knight")


@needs_recordings
class TestR1AdditionalRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = ScreenReader()
        cls.frames = _load_video5_frames(
            (0, 585, 600, 615, 660, 722, 735, 754, 870, 1890, 2070, 2115, 2460, 3615, 3720, 3780, 4305, 4740)
        )

    def test_v5_opponent_topbar_hp_regressions(self) -> None:
        for f_idx in (0, 615):
            obs = self.reader.read(self.frames[f_idx])
            self.assertEqual(len(obs.opponents), 4, f"f={f_idx}: {obs.opponents}")
            self.assertTrue(obs.opponents[2].alive, f"f={f_idx}: {obs.opponents[2]}")
            self.assertEqual(obs.opponents[2].hp, 10, f"f={f_idx}: {obs.opponents[2]}")

        obs_600 = self.reader.read(self.frames[600])
        self.assertTrue(obs_600.opponents[0].alive)
        self.assertIsNone(obs_600.opponents[0].hp)

        obs_660 = self.reader.read(self.frames[660])
        self.assertTrue(obs_660.opponents[3].alive)
        self.assertIsNone(obs_660.opponents[3].hp)

    def test_royal_ghost_cost_is_3(self) -> None:
        self.assertEqual(mt_state._TROOP_COSTS["royal_ghost"], 3)
        self.assertEqual(mt_data.TROOPS["royal_ghost"].cost, 3)

    def test_step_2b_liquidation_does_not_churn_2_cost_for_non_merging_2_cost(self) -> None:
        brain = RoyaleKingBrain()
        state = MatchShadowState(
            round_number=3,
            team_cap=3,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 2),
                HexCoord(0, 1): OwnedUnit("giant", 1),
                HexCoord(3, 2): OwnedUnit("archer", 2),
            },
            bench=[
                OwnedUnit("bomber", 1),  # 2-cost bench unit (refund 1)
                None,
                None,
                None,
                None,
            ],
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=15,
            elixir=1,
            team_deployed=3,
            team_cap=3,
            shop=(
                ShopOffer(slot=0, troop_id="spear_goblin", cost=2, affordable=False),
                ShopOffer(slot=1),
                ShopOffer(slot=2),
            ),
        )
        action = brain.choose_action(obs, state)
        self.assertNotEqual(action.kind, ActionKind.SELL_BENCH)

    def test_v5_frame_regressions(self) -> None:
        # f=2460: unit_popup detected cleanly + bot sell-button helper resolves green button
        obs_2460 = self.reader.read(self.frames[2460])
        self.assertEqual(obs_2460.mode, ScreenMode.UNIT_POPUP)
        self.assertTrue(obs_2460.unit_popup_open)
        bot = MergeTacticsBot(_FakeWindow(), Mock(), Mock(), ShadowStateTracker(), DEFAULT_LAYOUT)
        sell_pt = bot._select_unit_sell_button(self.frames[2460], 0)
        self.assertIsNotNone(sell_pt)

        # f=585 hp=10; f=600 hp=None (not clipped '1')
        self.assertEqual(self.reader.read(self.frames[585]).player_hp, 10)
        self.assertIsNone(self.reader.read(self.frames[600]).player_hp)

        # f=1890 random_recruit quest recognition + time_left=1 all-unknown fade-in wait
        obs_1890 = self.reader.read(self.frames[1890])
        self.assertEqual(obs_1890.mode, ScreenMode.QUEST_CHOICE)
        self.assertIsNotNone(obs_1890.quest_options)
        self.assertEqual(obs_1890.quest_options[0].reward_id, "random_recruit")

        brain = RoyaleKingBrain()
        obs_q_wait = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=2,
            time_left=1,
            quest_options=(
                QuestOption(0, "unknown_quest", "?", confidence=0.1),
                QuestOption(1, "unknown_quest", "?", confidence=0.1),
            ),
        )
        q_state = MatchShadowState(round_number=2)
        self.assertEqual(brain.choose_action(obs_q_wait, q_state).kind, ActionKind.WAIT)
        # Second tick at tl=1 chooses instead of stalling forever; tl=0 never waits.
        self.assertEqual(brain.choose_action(obs_q_wait, q_state).kind, ActionKind.CHOOSE_QUEST)
        obs_q_tl0 = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=2,
            time_left=0,
            quest_options=(
                QuestOption(0, "unknown_quest", "?", confidence=0.1),
                QuestOption(1, "unknown_quest", "?", confidence=0.1),
            ),
        )
        self.assertEqual(brain.choose_action(obs_q_tl0, q_state).kind, ActionKind.CHOOSE_QUEST)

        # f=3720 shop costs=[3,2,4]; f=3780 shop[1]='witch'
        self.assertEqual([o.cost for o in self.reader.read(self.frames[3720]).shop], [3, 2, 4])
        self.assertEqual(self.reader.read(self.frames[3780]).shop[1].troop_id, "witch")

        # f=722..754 no false unknown_item (both read() and direct _read_inventory())
        for f_idx in (722, 735, 754):
            obs_inv = self.reader.read(self.frames[f_idx])
            self.assertFalse(obs_inv.has_inventory_item, f"f={f_idx}: {obs_inv.inventory_item_id}")
            self.assertIsNone(obs_inv.inventory_item_id)
            has_inv, inv_id = self.reader._read_inventory(self.frames[f_idx])
            self.assertFalse(has_inv, f"f={f_idx} _read_inventory returned ({has_inv}, {inv_id})")
            self.assertIsNone(inv_id)

        # f=2115 B1 stars=1; f=4305 B3 stars=1
        self.assertEqual(self.reader.read(self.frames[2115]).bench_slots[1].stars, 1)
        self.assertEqual(self.reader.read(self.frames[4305]).bench_slots[3].stars, 1)

        # f=4740 bench=[]
        obs_4740 = self.reader.read(self.frames[4740])
        self.assertTrue(all(not slot.occupied for slot in obs_4740.bench_slots))

        # f=870, 2070, 3615 scouting traits
        self.assertEqual(self.reader.read(self.frames[870]).scouted_active_traits, ("noble", "blaster"))
        self.assertEqual(self.reader.read(self.frames[2070]).scouted_active_traits, ("goblin", "blaster"))
        self.assertEqual(self.reader.read(self.frames[3615]).scouted_active_traits, ("noble", "blaster"))


if __name__ == "__main__":
    unittest.main()
