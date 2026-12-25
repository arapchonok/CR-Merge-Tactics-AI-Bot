"""Regression tests for Video 6 bug fixes, phone screenshot orbs, and multi-match reset (M1)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

import mt_data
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
from mt_bot import MergeTacticsBot, _format_action_detail
from mt_brain import RoyaleKingBrain, STAR_MULTIPLIERS
from mt_layout import DEFAULT_LAYOUT, crop_video_to_client
from mt_state import ShadowStateTracker
from mt_vision import ScreenReader
from tools import calibrate_video

ROOT = Path(__file__).resolve().parent.parent
VIDEO_V6_PATH = ROOT / "video06.mp4"
PHONE_SHOT_PATH = Path(
    "local/media_1796684534348_c15a3d80.png"
)


def _load_video_frames(path: Path, indices: tuple[int, ...]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    out: dict[int, np.ndarray] = {}
    try:
        for idx in sorted(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"Failed to read frame {idx} from {path}")
            out[idx] = cv2.cvtColor(crop_video_to_client(bgr), cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    return out


class _FakeClock:
    def __init__(self, t0: float = 100.0) -> None:
        self.t = t0

    def now(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt

    def sleep(self, dt: float) -> None:
        self.t += dt


class _ScriptedWindow:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = list(frames)
        self.idx = 0
        self.taps: list[tuple[float, float]] = []
        self.drags: list[tuple[tuple[float, float], tuple[float, float]]] = []
        self.stop_keys: tuple[int, ...] = ()

    def key_down(self, _code: int) -> bool:
        return False

    def capture(self) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        frame = self.frames[min(self.idx, len(self.frames) - 1)]
        self.idx += 1
        return frame, (0, 0, 608, 1094)

    def tap(self, _bounds: tuple[int, int, int, int], pt: tuple[float, float]) -> None:
        self.taps.append(pt)

    def drag(
        self,
        _bounds: tuple[int, int, int, int],
        src: tuple[float, float],
        dst: tuple[float, float],
    ) -> None:
        self.drags.append((src, dst))


class _ScriptedReader:
    def __init__(self, observations: list[ScreenObservation]) -> None:
        self.observations = list(observations)
        self.idx = 0

    def read(self, _frame: np.ndarray) -> ScreenObservation:
        obs = self.observations[min(self.idx, len(self.observations) - 1)]
        self.idx += 1
        return obs


class TestV6VisionAndLayoutRegressions(unittest.TestCase):
    @unittest.skipUnless(VIDEO_V6_PATH.is_file(), "Video 6 mp4 not present")
    def test_video6_crop_quests_hp4_orbs_and_no_phantom_hexes(self) -> None:
        cap = cv2.VideoCapture(str(VIDEO_V6_PATH))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 4800)
            ok, raw_4800 = cap.read()
            self.assertTrue(ok)
            self.assertEqual(raw_4800.shape, (870, 1546, 3))
            cropped_4800 = crop_video_to_client(raw_4800)
            self.assertEqual(cropped_4800.shape, (1094, 608, 3))
        finally:
            cap.release()

        frames = _load_video_frames(
            VIDEO_V6_PATH,
            (2850, 2895, 2940, 2970, 3360, 4320, 4365, 4380, 4485, 4800, 6240, 6330, 6450),
        )
        reader = ScreenReader()

        # Deploy/Battle stability on frames that previously flickered
        for fn in (2850, 2895, 6240):
            obs = reader.read(frames[fn])
            self.assertEqual(obs.mode, ScreenMode.DEPLOY, f"f={fn} mode={obs.mode}")

        # Round 3 & Round 4 quest modals open cleanly with zero false blue orbs (including f=2970)
        for fn in (2940, 2970, 4485):
            obs_q = reader.read(frames[fn])
            self.assertEqual(obs_q.mode, ScreenMode.QUEST_CHOICE, f"f={fn} mode={obs_q.mode}")
            self.assertIsNotNone(obs_q.quest_options)
            self.assertFalse(obs_q.quest_claim_ready, f"f={fn} claim_ready should be False")
            self.assertEqual(obs_q.arena_orbs, ())

        # Non-ready quest icon returns False
        for fn in (3360, 4800, 6330):
            obs_nr = reader.read(frames[fn])
            self.assertFalse(obs_nr.quest_claim_ready, f"f={fn} unexpectedly claim_ready")

        # Round 4 HP=4 OCR (never misread as 1)
        for fn in (4320, 4365, 4380, 4800, 6330, 6450):
            obs_hp = reader.read(frames[fn])
            self.assertEqual(obs_hp.player_hp, 4, f"f={fn} hp={obs_hp.player_hp}")

        # Gold '?' orb at f=4800 + action formatting
        obs_4800 = reader.read(frames[4800])
        gold_orbs = [o for o in obs_4800.arena_orbs if o.color == "gold"]
        self.assertTrue(gold_orbs, f"Expected gold orb at f=4800, got {obs_4800.arena_orbs}")
        self.assertAlmostEqual(gold_orbs[0].center[0], 0.307, delta=0.04)
        self.assertAlmostEqual(gold_orbs[0].center[1], 0.571, delta=0.04)
        detail = _format_action_detail(
            BotAction(
                kind=ActionKind.COLLECT_ORB,
                target_point=gold_orbs[0].center,
                reason="Collecting gold arena orb",
            ),
            obs_4800,
        )
        self.assertIn("collect_orb [gold]", detail)

        # No phantom hexes without cyan HP bar on Jump Tile (f=3360) or 3* Valkyrie (f=6450)
        obs_3360 = reader.read(frames[3360])
        self.assertFalse(obs_3360.board_slots.get(HexCoord(1, 2), SlotReading()).occupied)
        self.assertLessEqual(
            sum(1 for sr in obs_3360.board_slots.values() if sr.occupied),
            obs_3360.team_cap or 4,
        )
        obs_6450 = reader.read(frames[6450])
        self.assertLessEqual(
            sum(1 for sr in obs_6450.board_slots.values() if sr.occupied),
            (obs_6450.team_cap or 6) + 1,  # +1 for Trait Dummy modifier
        )

    @unittest.skipUnless(PHONE_SHOT_PATH.is_file(), "Phone screenshot not present")
    def test_phone_screenshot_gold_and_pastel_purple_orbs_and_max_quest_not_ready(self) -> None:
        raw = cv2.imread(str(PHONE_SHOT_PATH))
        self.assertIsNotNone(raw)
        rgb = cv2.cvtColor(crop_video_to_client(raw), cv2.COLOR_BGR2RGB)
        reader = ScreenReader()
        orbs = reader._detect_arena_orbs(rgb)
        colors = {o.color for o in orbs}
        self.assertIn("gold", colors, f"orbs={orbs}")
        self.assertIn("purple", colors, f"orbs={orbs}")
        self.assertFalse(reader._detect_quest_claim_ready(rgb))

    def test_data_building_modifiers_legendary_lance_and_calibrate_cli(self) -> None:
        self.assertEqual(mt_data.BOARD_MODIFIER_IDS, frozenset({"elixir_collector", "trait_dummy"}))
        self.assertEqual(mt_data.BUILDING_MODIFIER_IDS, frozenset({"mortar", "x_bow", "tesla", "cannon", "inferno_tower", "the_echo", "tombstone"}))
        for mod_id in ("elixir_collector", "trait_dummy", "mortar", "x_bow", "tesla", "cannon"):
            self.assertTrue(mt_data.is_board_modifier(mod_id), f"expected board modifier: {mod_id}")
        self.assertFalse(mt_data.is_board_modifier("knight"))
        self.assertEqual(mt_data.QUEST_REWARDS["legendary_lance"].granted_item_id, "legendary_lance")
        self.assertIn("legendary_lance", calibrate_video.CANONICAL_ITEM_IDS)

        parser = calibrate_video.build_parser()
        args = parser.parse_args(["add-bench-troop", "--id", "archer", "--image", "x.png", "--slot", "0"])
        self.assertEqual(args.command, "add-bench-troop")
        self.assertEqual(args.id, "archer")
        self.assertEqual(args.slot, 0)

    def test_crop_video_to_client_h_lt_1000_multi_window_lower_right_titlebar(self) -> None:
        h, w = 870, 1546
        for right_bg, right_tb in ((30, 235), (200, 240)):
            frame = np.full((h, w, 3), 20, dtype=np.uint8)
            # Left client pane (x=70..488, titlebar ry=14..32, interior y=33..778)
            frame[14:33, 70:488] = 242
            frame[33:778, 70:488] = (70, 90, 110)
            frame[120:180, 120:200] = (180, 40, 210)  # unique marker inside client pane
            frame[772:778, 70:488] = 85  # bright bar before bottom drop
            frame[778:840, 70:488] = 15  # dark bottom drop

            # Second right-side window with a LOWER white titlebar (ry=18..36)
            frame[18:37, 720:1150] = right_tb
            frame[37:800, 720:1150] = right_bg

            cropped = crop_video_to_client(frame)
            self.assertEqual(cropped.shape, (1094, 608, 3))
            # Marker at y=120..180, x=120..200 inside pane maps cleanly to client coordinates
            marker_patch = cropped[int((120 - 33) * 1094 / (778 - 33)) + 10 : int((180 - 33) * 1094 / (778 - 33)) - 10, 100:180]
            self.assertGreater(float(marker_patch[:, :, 2].mean()), 150.0)

        # Borderless light right console touching client right edge at titlebar
        borderless = np.full((h, w, 3), 235, dtype=np.uint8)
        borderless[14:33, 70:488] = 242
        borderless[33:778, 70:488] = (70, 90, 110)
        borderless[120:180, 120:200] = (180, 40, 210)
        borderless[772:778, 70:488] = 85
        borderless[778:840, 70:488] = 15
        cropped_b = crop_video_to_client(borderless)
        self.assertEqual(cropped_b.shape, (1094, 608, 3))
        marker_b = cropped_b[140:190, 100:180]
        self.assertGreater(float(marker_b[:, :, 2].mean()), 150.0)

    @unittest.skipUnless(VIDEO_V6_PATH.is_file(), "Video 6 mp4 not present")
    def test_video6_quest_modal_f2970_positive_and_adjacent_negatives(self) -> None:
        frames = _load_video_frames(VIDEO_V6_PATH, (2970, 3000, 4440, 4500))
        reader = ScreenReader()
        obs_pos = reader.read(frames[2970])
        self.assertEqual(obs_pos.mode, ScreenMode.QUEST_CHOICE)
        self.assertFalse(obs_pos.quest_claim_ready)
        for fn in (3000, 4440, 4500):
            obs_neg = reader.read(frames[fn])
            self.assertNotEqual(obs_neg.mode, ScreenMode.QUEST_CHOICE, f"f={fn} false quest")


class TestBug1QuestCooldownBackoffAndMultiMatchReset(unittest.TestCase):
    def test_brain_battle_quest_claim_contract_preserved(self) -> None:
        brain = RoyaleKingBrain()
        obs = ScreenObservation(mode=ScreenMode.BATTLE, round_number=3, quest_claim_ready=True)
        state = MatchShadowState(round_number=3, team_cap=3)
        action = brain.choose_action(obs, state)
        self.assertEqual(action.kind, ActionKind.CLAIM_QUEST_REWARD)

    def test_bot_quest_claim_cooldown_even_with_flickering_fingerprint(self) -> None:
        clock = _FakeClock()
        obs_list = [
            ScreenObservation(
                mode=ScreenMode.BATTLE,
                round_number=3,
                elixir=5,
                quest_claim_ready=True,
                opponents=(OpponentSlotReading(slot=0, is_self=True, alive=True, hp=6 + (i % 2)),),
                shop=(
                    ShopOffer(0, "archer", 2, affordable=True),
                    ShopOffer(1),
                    ShopOffer(2),
                ),
            )
            for i in range(6)
        ]
        win = _ScriptedWindow([np.zeros((1094, 608, 3), dtype=np.uint8)] * 6)
        reader = _ScriptedReader(obs_list)
        bot = MergeTacticsBot(
            win,
            reader,
            RoyaleKingBrain(),
            ShadowStateTracker(),
            DEFAULT_LAYOUT,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )
        actions = []
        for _ in range(4):
            _, act, _ = bot.step()
            actions.append(act.kind)
        self.assertEqual(
            actions,
            [
                ActionKind.CLAIM_QUEST_REWARD,
                ActionKind.CLAIM_QUEST_REWARD,
                ActionKind.BUY_SHOP,
                ActionKind.BUY_SHOP,
            ],
        )
        quest_taps = [pt for pt in win.taps if pt == DEFAULT_LAYOUT.quest_claim_button]
        self.assertEqual(len(quest_taps), 2)

    def test_stuck_guard_exponential_backoff(self) -> None:
        clock = _FakeClock()
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=None,
            team_cap=2,
            team_deployed=0,
            shop=(ShopOffer(0, "knight", 2, affordable=True), ShopOffer(1), ShopOffer(2)),
        )
        brain = Mock()
        brain.choose_action.return_value = BotAction(ActionKind.BUY_SHOP, shop_slot=0)
        win = _ScriptedWindow([np.zeros((1094, 608, 3), dtype=np.uint8)] * 10)
        reader = _ScriptedReader([obs] * 10)
        bot = MergeTacticsBot(
            win,
            reader,
            brain,
            ShadowStateTracker(),
            DEFAULT_LAYOUT,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )
        executed = [bot.step()[2] for _ in range(8)]
        self.assertEqual(executed, [True, True]+[False]*6)
        self.assertLessEqual(sum(1 for e in executed if e), 4)

    def test_multimatch_auto_reset_debounces_single_glitch_and_resets_tracker_and_bot(self) -> None:
        clock = _FakeClock()
        tracker = ShadowStateTracker()
        tracker.state.round_number = 6
        tracker.state.team_cap = 6
        tracker.state.player_hp = 4
        tracker.state.chosen_quests = ["steady_income", "team_size"]
        tracker.state.unlocked_quest_troops = {"barbarian"}
        tracker.state.board = {HexCoord(0, 2): OwnedUnit("knight", 2)}
        tracker.state.bench[0] = OwnedUnit("archer", 2)
        tracker._board_modifiers[HexCoord(0, 0)] = OwnedUnit("trait_dummy", 1)

        bot = MergeTacticsBot(
            _ScriptedWindow([np.zeros((1094, 608, 3), dtype=np.uint8)] * 10),
            _ScriptedReader([]),
            RoyaleKingBrain(),
            tracker,
            DEFAULT_LAYOUT,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )
        bot._quest_claim_cooldown_until = 999.0
        bot._stuck_count = 3
        bot._stuck_backoff_level = 2
        bot._sell_cooldown_until[0] = 999.0

        # 1-frame uncorroborated round=1 glitch must NOT reset Match 1
        glitch = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=1, player_hp=4, team_cap=6)
        tracker.reconcile(glitch)
        self.assertEqual(tracker.match_generation, 0)
        self.assertEqual(tracker.state.round_number, 6)
        self.assertEqual(tracker.state.chosen_quests, ["steady_income", "team_size"])

        # Returning to Round 6 clears glitch streak
        tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=6, player_hp=4, team_cap=6))
        self.assertEqual(tracker.match_generation, 0)

        # Now real Match 2 starts: Round 1 + team_cap=2 + player_hp=10
        m2_obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            player_hp=10,
            team_cap=2,
            team_deployed=0,
            elixir=4,
        )
        bot.reader = _ScriptedReader([m2_obs])
        bot.step()
        self.assertEqual(tracker.match_generation, 1)
        self.assertEqual(tracker.state.round_number, 1)
        self.assertEqual(tracker.state.team_cap, 2)
        self.assertEqual(tracker.state.player_hp, 10)
        self.assertEqual(tracker.state.chosen_quests, [])
        self.assertEqual(tracker.state.unlocked_quest_troops, set())
        self.assertEqual(tracker.state.board, {})
        self.assertEqual(tracker.board_modifiers, {})
        self.assertEqual(bot._quest_claim_cooldown_until, 0.0)
        self.assertEqual(bot._stuck_backoff_level, 0)
        self.assertEqual(bot._sell_cooldown_until, {})

    def test_hp_only_multimatch_reset_preserved_across_hold_frames(self) -> None:
        tracker = ShadowStateTracker()
        tracker.state.round_number = 6
        tracker.state.team_cap = 6
        tracker.state.player_hp = 4
        tracker.state.chosen_quests = ["steady_income"]
        tracker.state.unlocked_quest_troops = {"barbarian"}
        tracker.state.board = {HexCoord(0, 2): OwnedUnit("knight", 2)}

        hp_only_m2 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=None,
            team_cap=None,
            player_hp=10,
            board_slots={},
        )
        # Frame 1: held — state.player_hp must NOT be overwritten to 10
        tracker.reconcile(hp_only_m2)
        self.assertEqual(tracker.match_generation, 0)
        self.assertEqual(tracker.state.player_hp, 4)
        self.assertEqual(tracker.state.round_number, 6)
        self.assertEqual(tracker.state.chosen_quests, ["steady_income"])

        # Frame 2: corroborates HP-only reset and resets match cleanly
        tracker.reconcile(hp_only_m2)
        self.assertEqual(tracker.match_generation, 1)
        self.assertEqual(tracker.state.round_number, 1)
        self.assertEqual(tracker.state.player_hp, 10)
        self.assertEqual(tracker.state.chosen_quests, [])
        self.assertEqual(tracker.state.unlocked_quest_troops, set())
        self.assertEqual(tracker.state.board, {})

    def test_quest_claim_cooldown_survives_single_false_flicker_and_clears_on_two_or_modal(self) -> None:
        clock = _FakeClock()
        obs_ready = ScreenObservation(
            mode=ScreenMode.BATTLE,
            round_number=3,
            elixir=5,
            quest_claim_ready=True,
        )
        obs_flicker_false = ScreenObservation(
            mode=ScreenMode.BATTLE,
            round_number=3,
            elixir=5,
            quest_claim_ready=False,
        )
        obs_modal = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=3,
            quest_claim_ready=False,
            quest_options=(
                QuestOption(0, "steady_income", "Steady Income"),
                QuestOption(1, "extra_elixir", "Extra Elixir"),
            ),
        )
        win = _ScriptedWindow([np.zeros((1094, 608, 3), dtype=np.uint8)] * 10)
        reader = _ScriptedReader(
            [
                obs_ready,          # 0: tap 1
                obs_ready,          # 1: tap 2 -> enters 3.5s cooldown
                obs_flicker_false,  # 2: 1-frame False flicker -> must preserve cooldown
                obs_ready,          # 3: True again -> still suppressed by cooldown!
                obs_flicker_false,  # 4: False #1
                obs_flicker_false,  # 5: False #2 -> clears cooldown
                obs_ready,          # 6: True -> can tap again
                obs_ready,          # 7: tap 2 -> re-enters cooldown
                obs_modal,          # 8: QUEST_CHOICE -> clears cooldown immediately
            ]
        )
        bot = MergeTacticsBot(
            win,
            reader,
            RoyaleKingBrain(),
            ShadowStateTracker(),
            DEFAULT_LAYOUT,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )
        actions = []
        cooldowns = []
        for _ in range(9):
            actions.append(bot.step()[1].kind)
            cooldowns.append((bot._quest_claim_cooldown_until, clock.now()))
        self.assertEqual(actions[0], ActionKind.CLAIM_QUEST_REWARD)
        self.assertEqual(actions[1], ActionKind.CLAIM_QUEST_REWARD)
        self.assertGreater(cooldowns[1][0], cooldowns[1][1])
        self.assertEqual(actions[2], ActionKind.WAIT)
        self.assertGreater(cooldowns[2][0], cooldowns[2][1])  # preserved on 1-frame False flicker
        self.assertEqual(actions[3], ActionKind.WAIT)
        self.assertGreater(cooldowns[3][0], cooldowns[3][1])
        self.assertEqual(actions[4], ActionKind.WAIT)
        self.assertEqual(actions[5], ActionKind.WAIT)
        self.assertEqual(cooldowns[5][0], 0.0)  # cleared on 2 consecutive False frames
        self.assertEqual(actions[6], ActionKind.CLAIM_QUEST_REWARD)
        self.assertEqual(actions[7], ActionKind.CLAIM_QUEST_REWARD)
        self.assertGreater(cooldowns[7][0], cooldowns[7][1])
        self.assertEqual(actions[8], ActionKind.CHOOSE_QUEST)
        self.assertEqual(cooldowns[8][0], 0.0)  # cleared immediately on QUEST_CHOICE


class TestBug2SafeSellAndBenchBuyLock(unittest.TestCase):
    def test_step2a_and_step2b_never_sell_merge_partner_or_unknown(self) -> None:
        brain = RoyaleKingBrain()

        # Step 2B: state.bench[0] is "unknown" 2* (live obs shows spear_goblin) + offer spear_goblin w/ upgrade arrow
        state_2b = MatchShadowState(
            round_number=3,
            team_cap=3,
            board={
                HexCoord(0, 1): OwnedUnit("knight", 2),
                HexCoord(0, 2): OwnedUnit("giant", 1),
                HexCoord(3, 2): OwnedUnit("archer", 2),
            },
            bench=[
                OwnedUnit("unknown", 2),
                OwnedUnit("bomber", 1),
                None,
                None,
                None,
            ],
        )
        obs_2b = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=15,
            elixir=1,
            team_deployed=3,
            team_cap=3,
            bench_slots=(
                SlotReading(True, 2, "spear_goblin"),
                SlotReading(True, 1, "bomber"),
                SlotReading(),
                SlotReading(),
                SlotReading(),
            ),
            shop=(
                ShopOffer(0, "spear_goblin", 2, affordable=False, has_upgrade_arrow=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        act_2b = brain.choose_action(obs_2b, state_2b)
        if act_2b.kind == ActionKind.SELL_BENCH:
            self.assertNotEqual(act_2b.bench_slot, 0)

        # Step 2A: 5/5 full bench with state.bench[4] == "unknown" (merge partner for offer w/ arrow)
        state_2a = MatchShadowState(
            round_number=4,
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("giant", 2),
                HexCoord(3, 2): OwnedUnit("archer_queen", 2),
            },
            bench=[
                OwnedUnit("knight", 1),
                OwnedUnit("bomber", 1),
                OwnedUnit("goblin_machine", 1),
                OwnedUnit("dark_prince", 1),
                OwnedUnit("unknown", 1),
            ],
        )
        obs_2a = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=15,
            elixir=8,
            team_deployed=2,
            team_cap=2,
            bench_slots=(
                SlotReading(True, 1, "knight"),
                SlotReading(True, 1, "bomber"),
                SlotReading(True, 1, "goblin_machine"),
                SlotReading(True, 1, "dark_prince"),
                SlotReading(True, 1, None),
            ),
            shop=(
                ShopOffer(0, "golden_knight", 5, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        act_2a = brain.choose_action(obs_2a, state_2a)
        if act_2a.kind == ActionKind.SELL_BENCH:
            self.assertNotEqual(act_2a.bench_slot, 4)

        # Unknown 2* on board must NOT disable protection for stale 1* bench copy when offer has upgrade arrow
        state_unk2 = MatchShadowState(
            round_number=3,
            team_cap=2,
            board={HexCoord(0, 2): OwnedUnit("unknown", 2)},
            bench=[OwnedUnit("bandit", 1), None, None, None, None],
        )
        obs_unk2 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            bench_slots=(SlotReading(True, 1, "bandit"), SlotReading(), SlotReading(), SlotReading(), SlotReading()),
            shop=(ShopOffer(0, "spear_goblin", 2, affordable=False, has_upgrade_arrow=True), ShopOffer(1), ShopOffer(2)),
        )
        prot_unk2 = brain._protected_merge_bench_slots(obs_unk2.shop[0], state_unk2, obs_unk2, will_merge=False)
        self.assertIn(0, prot_unk2)

    def test_bench_buy_locked_fast_unlock_with_shop_arrow(self) -> None:
        tracker = ShadowStateTracker()
        tracker.state.round_number = 2
        tracker.state.bench[0] = OwnedUnit("spear_goblin", 1)
        tracker._bench_buy_locked[0] = True

        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            bench_slots=(
                SlotReading(True, 1, "bandit"),
                SlotReading(),
                SlotReading(),
                SlotReading(),
                SlotReading(),
            ),
            shop=(
                ShopOffer(0, "bandit", 4, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        tracker.reconcile(obs)
        self.assertEqual(tracker.state.bench[0].troop_id, "spear_goblin")
        tracker.reconcile(obs)
        self.assertEqual(tracker.state.bench[0].troop_id, "bandit")
        self.assertFalse(tracker._bench_buy_locked[0])


class TestBugs3And4StarAndRowInvariants(unittest.TestCase):
    def test_downward_star_flicker_protected_while_upward_upgrade_fast(self) -> None:
        tracker = ShadowStateTracker()
        tracker.state.round_number = 4
        tracker.state.team_cap = 4
        tracker.state.board[HexCoord(0, 2)] = OwnedUnit("valkyrie", 3)

        flicker = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            team_cap=4,
            team_deployed=1,
            board_slots={HexCoord(0, 2): SlotReading(True, 1, "valkyrie")},
        )
        for _ in range(5):
            tracker.reconcile(flicker)
        self.assertEqual(tracker.state.board[HexCoord(0, 2)].stars, 3)

        # Upward 1 -> 2 commits in 2 frames
        tracker.state.board[HexCoord(0, 1)] = OwnedUnit("knight", 1)
        up = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            team_cap=4,
            team_deployed=2,
            board_slots={
                HexCoord(0, 2): SlotReading(True, 3, "valkyrie"),
                HexCoord(0, 1): SlotReading(True, 2, "knight"),
            },
        )
        tracker.reconcile(up)
        tracker.reconcile(up)
        self.assertEqual(tracker.state.board[HexCoord(0, 1)].stars, 2)

    def test_vacated_board_transfer_never_cross_assigns_front_and_back_roles(self) -> None:
        tracker = ShadowStateTracker()
        tracker.state.round_number = 3
        tracker.state.team_cap = 2
        tracker.state.board = {
            HexCoord(0, 2): OwnedUnit("valkyrie", 2),
            HexCoord(3, 2): OwnedUnit("archer", 2),
        }
        # Simulate both vacating and re-appearing unlabeled on swapped rows? No,
        # if valkyrie (row 0) and archer (row 3) vacate, only archer can match row 3 and valkyrie row 0!
        empty_obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            team_cap=2,
            team_deployed=2,
            board_slots={
                HexCoord(0, 1): SlotReading(True, 2, None),
                HexCoord(3, 1): SlotReading(True, 2, None),
            },
        )
        tracker.reconcile(empty_obs)
        tracker.reconcile(empty_obs)
        self.assertEqual(tracker.state.board[HexCoord(0, 1)].troop_id, "valkyrie")
        self.assertEqual(tracker.state.board[HexCoord(3, 1)].troop_id, "archer")

        # Direct pool test: back_carry must NEVER match row <= 1 on board->board vacated pool
        pool = [[OwnedUnit("archer", 2), 4, False, HexCoord(3, 2)]]
        res = tracker._pop_matching_vacated_with_lock(
            pool,
            observed_tid="unknown",
            stars=2,
            reading_stars=2,
            has_item=False,
            target_coord=HexCoord(0, 2),
            enforce_row_roles=True,
        )
        self.assertIsNone(res)

    def test_3star_beats_2star_5cost_and_case3_blocks_live_3star_swap(self) -> None:
        brain = RoyaleKingBrain()
        self.assertEqual(STAR_MULTIPLIERS[3], 8.5)
        s3_knight = brain.evaluate_board({HexCoord(0, 2): OwnedUnit("knight", 3)})
        s2_gk = brain.evaluate_board({HexCoord(0, 2): OwnedUnit("golden_knight", 2)})
        self.assertGreater(s3_knight, s2_gk)

        # Even if state.board is stale 1*, obs.board_slots showing 3* blocks 2* mega_knight swap
        state = MatchShadowState(
            round_number=5,
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 1),
                HexCoord(3, 2): OwnedUnit("archer", 3),
            },
            bench=[OwnedUnit("mega_knight", 2), None, None, None, None],
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            team_cap=2,
            team_deployed=2,
            bench_slots=(
                SlotReading(True, 2, "mega_knight"),
                SlotReading(),
                SlotReading(),
                SlotReading(),
                SlotReading(),
            ),
            board_slots={
                HexCoord(0, 2): SlotReading(True, 3, "knight"),
                HexCoord(3, 2): SlotReading(True, 3, "archer"),
            },
        )
        action = brain.choose_action(obs, state)
        if action.kind == ActionKind.BENCH_TO_BOARD:
            self.assertNotEqual(action.target_hex, HexCoord(0, 2))

    def test_valkyrie_front_rows_archer_back_rows_and_corner_bait_preserved(self) -> None:
        brain = RoyaleKingBrain()
        # Under-cap deploy: valkyrie -> row <= 1, archer -> row >= 2
        obs_valk = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, team_cap=2, team_deployed=1)
        state_valk = MatchShadowState(
            round_number=2,
            team_cap=2,
            board={HexCoord(3, 2): OwnedUnit("archer", 2)},
            bench=[OwnedUnit("valkyrie", 2), None, None, None, None],
        )
        act_v = brain.choose_action(obs_valk, state_valk)
        self.assertEqual(act_v.kind, ActionKind.BENCH_TO_BOARD)
        self.assertLessEqual(act_v.target_hex.row, 1)

        obs_arch = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, team_cap=2, team_deployed=1)
        state_arch = MatchShadowState(
            round_number=2,
            team_cap=2,
            board={HexCoord(0, 2): OwnedUnit("valkyrie", 2)},
            bench=[OwnedUnit("archer", 2), None, None, None, None],
        )
        act_a = brain.choose_action(obs_arch, state_arch)
        self.assertEqual(act_a.kind, ActionKind.BENCH_TO_BOARD)
        self.assertGreaterEqual(act_a.target_hex.row, 2)

        # Anti-assassin corner bait still permitted when assassin_threat + melee>=2 + carry
        state_bait = MatchShadowState(
            round_number=4,
            team_cap=3,
            lobby_has_assassins=True,
            board={
                HexCoord(0, 2): OwnedUnit("giant", 2),
                HexCoord(1, 2): OwnedUnit("valkyrie", 2),
                HexCoord(3, 1): OwnedUnit("archer_queen", 2),
            },
        )
        obs_bait = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=4, team_cap=3, team_deployed=3, time_left=12)
        act_b = brain.choose_action(obs_bait, state_bait)
        self.assertEqual(act_b.kind, ActionKind.MOVE_ON_BOARD)
        self.assertIn(act_b.target_hex, (HexCoord(3, 0), HexCoord(3, 4)))


if __name__ == "__main__":
    unittest.main()
