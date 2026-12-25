"""Comprehensive unit & integration tests for M2 Stage 1 (Modifiers, Special Tiles, Board Vision & Policies)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from contracts import (
    ARENA_MODIFIER_IDS,
    ActionKind,
    ArenaOrb,
    BENCH_SIZE,
    BotAction,
    HexCoord,
    MatchShadowState,
    OpponentSlotReading,
    OwnedUnit,
    SPECIAL_TILE_TYPES,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
from mt_brain import RoyaleKingBrain, _special_tile_hex_bonus, PG_MAIN_CARRY, PG_MAIN_TANK, PG_FRONT_BRUISER, PG_FLANK_ASSASSIN
from mt_data import BUILDING_MODIFIER_IDS, BOARD_MODIFIER_IDS, TROOPS
from mt_layout import CLIENT_HEIGHT, CLIENT_WIDTH, DEFAULT_LAYOUT, crop_video_to_client
from mt_state import ShadowStateTracker
from mt_vision import DEFAULT_BANK_PATH, ScreenReader
from tests.recordings import needs_recordings

ROOT = Path(__file__).resolve().parent.parent
VIDEO2_PATH = ROOT / "video02.mp4"
VIDEO3_PATH = ROOT / "video03.mp4"
VIDEO4_PATH = ROOT / "video04.mp4"
VIDEO6_PATH = ROOT / "video06.mp4"


def _read_video_rgb(video_path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Failed to read frame {frame_idx} from {video_path}")
        return cv2.cvtColor(crop_video_to_client(bgr), cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def _make_grass_deploy_canvas() -> np.ndarray:
    rgb = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
    # Green grass over 4x5 battlefield
    rgb[500:780, 120:490] = (92, 168, 52)
    # Orange elixir drop at bottom-right
    ex0, ey0, ex1, ey1 = DEFAULT_LAYOUT.to_pixel_rect(DEFAULT_LAYOUT.elixir_drop_rect, CLIENT_WIDTH, CLIENT_HEIGHT)
    rgb[ey0:ey1, ex0:ex1] = (235, 130, 30)
    # Team cap badge
    tx0, ty0, tx1, ty1 = DEFAULT_LAYOUT.to_pixel_rect(DEFAULT_LAYOUT.team_cap_pawn_rect, CLIENT_WIDTH, CLIENT_HEIGHT)
    rgb[ty0:ty1, tx0:tx1] = (240, 240, 240)
    return rgb


class TestStage1ContractsLayoutBank(unittest.TestCase):
    def test_canonical_modifier_and_special_tile_constants(self) -> None:
        self.assertEqual(len(ARENA_MODIFIER_IDS), 20)
        self.assertEqual(SPECIAL_TILE_TYPES, frozenset({"jump", "cursed", "invisibility"}))
        for mid in ARENA_MODIFIER_IDS:
            self.assertRegex(mid, r"^[a-z0-9_]+$")

    def test_backward_compatible_positional_and_isolated_defaults(self) -> None:
        obs = ScreenObservation(ScreenMode.DEPLOY, 3, 12, 5)
        self.assertIsNone(obs.arena_modifier)
        self.assertEqual(obs.special_tiles, {})
        self.assertIsNone(obs.scouted_bench_count)
        self.assertEqual(obs.scouted_special_tiles, {})

        st1 = MatchShadowState("royale_king", 2, 9, 3)
        st2 = MatchShadowState()
        st1.special_tiles[HexCoord(0, 1)] = "jump"
        st1.opponent_bench_counts[1] = 2
        self.assertEqual(st2.special_tiles, {})
        self.assertEqual(st2.opponent_bench_counts, {})
        self.assertFalse(st2.first_free_available)
        self.assertFalse(st2.first_choice_available)

    def test_layout_and_bank_v4_schema(self) -> None:
        for rect in (DEFAULT_LAYOUT.arena_modifier_rect, DEFAULT_LAYOUT.arena_modifier_hex_rect):
            self.assertEqual(len(rect), 4)
            self.assertTrue(all(0.0 <= v <= 1.0 for v in rect))
        self.assertEqual(len(DEFAULT_LAYOUT.scouted_bench_slot_rects), BENCH_SIZE)
        for rect in DEFAULT_LAYOUT.scouted_bench_slot_rects:
            self.assertTrue(all(0.0 <= v <= 1.0 for v in rect))

        with np.load(DEFAULT_BANK_PATH, allow_pickle=False) as bank:
            self.assertGreaterEqual(int(bank["meta_version"][0]), 4)
            mod_ids = [str(x) for x in bank["modifier_ids"].tolist()]
            mod_vecs = np.asarray(bank["modifier_vecs"], dtype=np.float32)
            self.assertEqual(set(mod_ids), ARENA_MODIFIER_IDS)
            self.assertEqual(mod_vecs.shape[0], 20)
            self.assertTrue(np.allclose(np.linalg.norm(mod_vecs, axis=1), 1.0, atol=1e-3))

            b_ids = [str(x) for x in bank["board_troop_ids"].tolist()]
            b_vecs = np.asarray(bank["board_troop_vecs"], dtype=np.float32)
            self.assertEqual(len(b_ids), b_vecs.shape[0])
            self.assertGreaterEqual(len(set(b_ids)), 24)
            allowed = set(TROOPS.keys()) | set(BOARD_MODIFIER_IDS) | set(BUILDING_MODIFIER_IDS)
            self.assertTrue(set(b_ids).issubset(allowed))


class TestStage1VisionUnit(unittest.TestCase):
    def test_reset_match_cache_and_round_transition_auto_clear(self) -> None:
        reader = ScreenReader()
        reader._cached_arena_modifier = "tile_training"
        reader._last_seen_round = 5
        reader.reset_match_cache()
        self.assertIsNone(reader._cached_arena_modifier)
        self.assertIsNone(reader._last_seen_round)

    def test_special_tiles_rejects_thin_cyan_hp_bar_and_blocks_large_orb(self) -> None:
        reader = ScreenReader()
        rgb = _make_grass_deploy_canvas()
        # Draw thin cyan HP bar over (1, 1) grass — must NOT trigger invisibility tile
        cx, cy = DEFAULT_LAYOUT.to_pixel_point(DEFAULT_LAYOUT.hex_center(HexCoord(1, 1)), CLIENT_WIDTH, CLIENT_HEIGHT)
        cv2.rectangle(rgb, (cx - 18, cy - 3), (cx + 18, cy + 2), (60, 215, 250), -1)
        obs = reader.read(rgb)
        self.assertNotIn(HexCoord(1, 1), obs.special_tiles)

        # Verify large blue orb blocks false invisibility when centered over hex
        gx0, gy0, gx1, gy1 = reader._board_grass_rect
        grass_hsv_2x = cv2.cvtColor(np.ascontiguousarray(rgb[gy0:gy1:2, gx0:gx1:2]), cv2.COLOR_RGB2HSV)
        cx2, cy2 = DEFAULT_LAYOUT.to_pixel_point(DEFAULT_LAYOUT.hex_center(HexCoord(2, 2)), CLIENT_WIDTH, CLIENT_HEIGHT)
        cv2.circle(rgb, (cx2, cy2), 22, (115, 220, 245), -1)
        grass_hsv_2x = cv2.cvtColor(np.ascontiguousarray(rgb[gy0:gy1:2, gx0:gx1:2]), cv2.COLOR_RGB2HSV)
        tiles_no_orb = reader._detect_special_tiles(grass_hsv_2x)
        self.assertEqual(tiles_no_orb.get(HexCoord(2, 2)), "invisibility")

        big_blue_orb = ArenaOrb(
            color="blue",
            center=(cx2 / float(CLIENT_WIDTH), cy2 / float(CLIENT_HEIGHT)),
            radius_px=34.0,
        )
        tiles_with_orb = reader._detect_special_tiles(grass_hsv_2x, arena_orbs=(big_blue_orb,))
        self.assertNotIn(HexCoord(2, 2), tiles_with_orb)

    def test_scouting_bench_count_skips_s0_when_damage_panel_open(self) -> None:
        reader = ScreenReader()
        rgb = _make_grass_deploy_canvas()
        # Paint S0 and S3 purple '?' slots
        for idx in (0, 3):
            x0, y0, x1, y1 = DEFAULT_LAYOUT.to_pixel_rect(
                DEFAULT_LAYOUT.scouted_bench_slot_rects[idx], CLIENT_WIDTH, CLIENT_HEIGHT
            )
            cv2.rectangle(rgb, (x0 + 4, y0 + 4), (x1 - 4, y1 - 4), (170, 75, 210), -1)
        self.assertEqual(reader._read_scouting_bench_count(rgb, damage_panel_open=False), 2)
        self.assertEqual(reader._read_scouting_bench_count(rgb, damage_panel_open=True), 1)

    def test_detect_scouted_special_tiles(self) -> None:
        reader = ScreenReader()
        rgb = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        cx, cy = DEFAULT_LAYOUT.to_pixel_point(
            DEFAULT_LAYOUT.scouted_hex_center(HexCoord(1, 2)), CLIENT_WIDTH, CLIENT_HEIGHT
        )
        cv2.circle(rgb, (cx, cy), 22, (95, 235, 110), -1)
        sx0, sy0, sx1, sy1 = reader._r_scouting_board
        sb_hsv = cv2.cvtColor(rgb[sy0:sy1, sx0:sx1], cv2.COLOR_RGB2HSV)
        tiles = reader._detect_scouted_special_tiles(sb_hsv, sx0, sy0)
        self.assertEqual(tiles.get(HexCoord(1, 2)), "jump")


class TestStage1StateReconciliation(unittest.TestCase):
    def test_modifier_lock_debounce_and_new_match_reset(self) -> None:
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        obs1 = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=1, team_cap=2, arena_modifier="tile_training")
        st1 = tracker.reconcile(obs1)
        self.assertEqual(st1.arena_modifier, "tile_training")

        # Occluded None preserves cached modifier
        obs_occ = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, team_cap=3, arena_modifier=None)
        self.assertEqual(tracker.reconcile(obs_occ).arena_modifier, "tile_training")

        # Single glitch frame to different modifier does not flip immediately
        obs_gl = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, team_cap=3, arena_modifier="echo_bench")
        self.assertEqual(tracker.reconcile(obs_gl).arena_modifier, "tile_training")
        # Second consecutive frame switches
        self.assertEqual(tracker.reconcile(obs_gl).arena_modifier, "echo_bench")

        # New match reset (R7 -> R1, cap=2) clears modifier and tiles
        tracker.state.round_number = 7
        tracker.state.team_cap = 6
        tracker.state.special_tiles = {HexCoord(1, 2): "jump"}
        st_reset = tracker.reconcile(
            ScreenObservation(mode=ScreenMode.DEPLOY, round_number=1, player_hp=10, team_cap=2)
        )
        self.assertIsNone(st_reset.arena_modifier)
        self.assertEqual(st_reset.special_tiles, {})

    def test_special_tiles_occlusion_and_round_clear(self) -> None:
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tile_hex = HexCoord(1, 2)
        tracker.reconcile(
            ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, special_tiles={tile_hex: "jump"})
        )
        # Unit standing on tile hides tile color -> special_tiles must NOT clear
        st_occ = tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=2,
                special_tiles={},
                board_slots={tile_hex: SlotReading(True, 2, "valkyrie")},
            )
        )
        self.assertEqual(st_occ.special_tiles, {tile_hex: "jump"})
        # 2 empty DEPLOY frames without unit on hex clears tile
        tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, special_tiles={}))
        st_clr = tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, special_tiles={}))
        self.assertEqual(st_clr.special_tiles, {})

    def test_first_free_and_first_choice_passive_and_active(self) -> None:
        # Active First Choice spawns 2* and cascades with existing 2*
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.board[HexCoord(0, 1)] = OwnedUnit("knight", 2)
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=2,
            team_cap=3,
            arena_modifier="first_choice",
            shop=(
                ShopOffer(0, "knight", 2, True, False),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        st = tracker.reconcile(obs)
        self.assertTrue(st.first_choice_available)
        tracker.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=0), obs)
        self.assertFalse(tracker.state.first_choice_available)
        self.assertEqual(tracker.state.board[HexCoord(0, 1)].stars, 3)
        # Reactivates on next round
        st_r3 = tracker.reconcile(
            ScreenObservation(mode=ScreenMode.DEPLOY, round_number=3, elixir=4, arena_modifier="first_choice")
        )
        self.assertTrue(st_r3.first_choice_available)

        # Passive 0-cost shop buy inference under First Free
        t_ff = ShadowStateTracker()
        t_ff.reset("royale_king")
        obs_r2a = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=0,
            team_cap=3,
            arena_modifier="first_free",
            shop=(ShopOffer(0, "archer_queen", 5, True, False), ShopOffer(1), ShopOffer(2)),
        )
        t_ff.reconcile(obs_r2a)
        self.assertTrue(t_ff.state.first_free_available)
        obs_r2b = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=0,
            team_cap=3,
            arena_modifier="first_free",
            shop=(ShopOffer(0, "knight", 2, True, False), ShopOffer(1), ShopOffer(2)),
            bench_slots=(SlotReading(True, 1, "unknown"), SlotReading(), SlotReading(), SlotReading(), SlotReading()),
        )
        t_ff.reconcile(obs_r2b)
        self.assertEqual(t_ff.state.bench[0].troop_id, "archer_queen")
        self.assertFalse(t_ff.state.first_free_available)

    def test_opponent_bench_counts_and_elimination_cleanup(self) -> None:
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        opps = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=10),
            OpponentSlotReading(1, is_self=False, is_next_opponent=True, alive=True, hp=8),
            OpponentSlotReading(2, is_self=False, alive=True, hp=7),
            OpponentSlotReading(3, is_self=False, alive=True, hp=6),
        )
        obs_s = ScreenObservation(
            mode=ScreenMode.SCOUTING,
            round_number=3,
            scouting_back_visible=True,
            opponents=opps,
            scouted_bench_count=4,
        )
        st = tracker.reconcile(obs_s)
        self.assertEqual(st.opponent_bench_counts.get(1), 4)

        opps_dead = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=10),
            OpponentSlotReading(1, is_self=False, alive=False, hp=0),
            OpponentSlotReading(2, is_self=False, is_next_opponent=True, alive=True, hp=7),
            OpponentSlotReading(3, is_self=False, alive=True, hp=6),
        )
        st2 = tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=4, opponents=opps_dead))
        self.assertNotIn(1, st2.opponent_bench_counts)

    def test_board_troop_buy_lock_3star_flicker_guard_and_building_training(self) -> None:
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 4
        tracker.state.team_cap = 4
        tracker.state.arena_modifier = "building_training"
        hex_v = HexCoord(0, 1)
        tracker.state.board[hex_v] = OwnedUnit("valkyrie", 3)
        tracker._board_buy_locked.add(hex_v)

        # Single-frame star flicker 3*->1* with misread troop_id must NOT overwrite valkyrie
        obs_flicker = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            team_cap=4,
            team_deployed=1,
            arena_modifier="building_training",
            board_slots={
                hex_v: SlotReading(True, 1, "knight"),
                HexCoord(3, 1): SlotReading(True, 2, "mortar"),
            },
        )
        st = tracker.reconcile(obs_flicker)
        self.assertEqual(st.board[hex_v].troop_id, "valkyrie")
        self.assertEqual(st.board[hex_v].stars, 3)

        # Second frame confirms 2* mortar as non-cap board modifier
        st2 = tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=4,
                team_cap=4,
                team_deployed=1,
                arena_modifier="building_training",
                board_slots={
                    hex_v: SlotReading(True, 3, "valkyrie"),
                    HexCoord(3, 1): SlotReading(True, 2, "mortar"),
                },
            )
        )
        self.assertIn(HexCoord(3, 1), tracker.board_modifiers)
        self.assertEqual(tracker.board_modifiers[HexCoord(3, 1)].troop_id, "mortar")
        self.assertEqual(tracker.board_modifiers[HexCoord(3, 1)].stars, 2)
        self.assertNotIn(HexCoord(3, 1), st2.board)


class TestStage1BrainPoliciesAndTelemetry(unittest.TestCase):
    def test_baseline_evaluate_board_bit_identical_without_tiles(self) -> None:
        brain = RoyaleKingBrain()
        board = {
            HexCoord(0, 1): OwnedUnit("knight", 2),
            HexCoord(0, 2): OwnedUnit("giant", 2),
            HexCoord(3, 2): OwnedUnit("archer_queen", 2, item_id="ace_emblem"),
        }
        base = brain.evaluate_board(board, ruler="royale_king", assassin_threat=False)
        with_empty = brain.evaluate_board(board, ruler="royale_king", assassin_threat=False, special_tiles={})
        with_unknown = brain.evaluate_board(
            board, ruler="royale_king", assassin_threat=False, special_tiles={HexCoord(1, 1): "unknown_tile"}
        )
        self.assertEqual(base, with_empty)
        self.assertEqual(base, with_unknown)
        self.assertEqual(_special_tile_hex_bonus(PG_MAIN_TANK, HexCoord(0, 1), "unknown_tile"), 0.0)
        self.assertLess(_special_tile_hex_bonus(PG_MAIN_CARRY, HexCoord(2, 2), "jump"), 0.0)
        self.assertGreater(_special_tile_hex_bonus(PG_FRONT_BRUISER, HexCoord(2, 2), "jump"), 0.0)
        self.assertGreater(_special_tile_hex_bonus(PG_FLANK_ASSASSIN, HexCoord(3, 4), "invisibility"), 0.0)

    def test_step3b_moves_carry_onto_invisibility_and_bruiser_onto_jump_and_avoids_buildings(self) -> None:
        brain = RoyaleKingBrain()
        # Step 3B moves archer_queen onto backline invisibility tile (3, 4)
        board = {
            HexCoord(0, 2): OwnedUnit("knight", 2),
            HexCoord(3, 2): OwnedUnit("archer_queen", 2),
        }
        obs_inv = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=15,
            team_cap=2,
            team_deployed=2,
            special_tiles={HexCoord(3, 4): "invisibility"},
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in board.items()},
        )
        state_inv = MatchShadowState(
            round_number=4,
            team_cap=2,
            special_tiles={HexCoord(3, 4): "invisibility"},
            board=dict(board),
        )
        act_inv = brain.choose_action(obs_inv, state_inv)
        self.assertEqual(act_inv.kind, ActionKind.MOVE_ON_BOARD)
        self.assertEqual(act_inv.source_hex, HexCoord(3, 2))
        self.assertEqual(act_inv.target_hex, HexCoord(3, 4))

        # Case 2 must never deploy onto a live building hex present in obs.board_slots
        obs_bld = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            team_cap=2,
            team_deployed=1,
            arena_modifier="building_training",
            bench_slots=(SlotReading(True, 2, "archer"), SlotReading(), SlotReading(), SlotReading(), SlotReading()),
            board_slots={
                HexCoord(0, 2): SlotReading(True, 2, "knight"),
                HexCoord(3, 2): SlotReading(True, 2, "mortar"),
            },
        )
        state_bld = MatchShadowState(
            round_number=3,
            team_cap=2,
            arena_modifier="building_training",
            bench=[OwnedUnit("archer", 2), None, None, None, None],
            board={HexCoord(0, 2): OwnedUnit("knight", 2)},
        )
        act_bld = brain.choose_action(obs_bld, state_bld)
        self.assertEqual(act_bld.kind, ActionKind.BENCH_TO_BOARD)
        self.assertNotEqual(act_bld.target_hex, HexCoord(3, 2))

    def test_opt_in_telemetry_zero_disk_by_default_and_jsonl_when_enabled(self) -> None:
        brain_default = RoyaleKingBrain()
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, arena_modifier="tile_training")
        state = MatchShadowState(round_number=2, arena_modifier="tile_training")
        brain_default.choose_action(obs, state)
        summary = brain_default.get_telemetry_summary()
        self.assertEqual(summary["decisions"], 1)
        self.assertEqual(summary["modifiers_seen"].get("tile_training"), 1)
        brain_default.reset_telemetry()
        self.assertEqual(brain_default.get_telemetry_summary()["decisions"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp) / "telemetry.jsonl"
            brain_log = RoyaleKingBrain(telemetry_path=tpath)
            brain_log.choose_action(obs, state)
            self.assertTrue(tpath.is_file())
            lines = [json.loads(line) for line in tpath.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(lines), 1)
            self.assertEqual(lines[0]["modifier"], "tile_training")
            self.assertEqual(lines[0]["action"], "wait")


class TestM2Iter2ChallengerRegressions(unittest.TestCase):
    """Explicit regression tests for M2 Iteration 1 Challenger Findings #1, #2, #3, #5, #6."""

    @needs_recordings
    def test_challenge1_suppresses_r24_blue_orb_and_16x40_shield_bar_and_v3_v4_fps(self) -> None:
        # (a) Synthetic blue_orb_r24 on clean canvas (cached modifier is None)
        rgb_orb = _make_grass_deploy_canvas()
        cx, cy = DEFAULT_LAYOUT.to_pixel_point(DEFAULT_LAYOUT.hex_center(HexCoord(1, 2)), CLIENT_WIDTH, CLIENT_HEIGHT)
        cv2.circle(rgb_orb, (cx, cy), 24, (95, 210, 240), -1)
        obs_orb = ScreenReader().read(rgb_orb)
        self.assertTrue(any(o.color == "blue" for o in obs_orb.arena_orbs))
        self.assertEqual(obs_orb.special_tiles, {})

        # (b) Tall narrow 16x40 cyan shield bar on unoccupied hex (cached modifier is None)
        rgb_bar = _make_grass_deploy_canvas()
        cv2.rectangle(rgb_bar, (cx - 8, cy - 20), (cx + 8, cy + 20), (95, 210, 240), -1)
        obs_bar = ScreenReader().read(rgb_bar)
        self.assertEqual(obs_bar.special_tiles, {})

        # (c) Modifier gating when _cached_arena_modifier is non-None vs None
        reader = ScreenReader()
        rgb_tiles = _make_grass_deploy_canvas()
        cx_c, cy_c = DEFAULT_LAYOUT.to_pixel_point(DEFAULT_LAYOUT.hex_center(HexCoord(0, 2)), CLIENT_WIDTH, CLIENT_HEIGHT)
        cv2.circle(rgb_tiles, (cx_c, cy_c), 22, (165, 50, 225), -1)
        cx_i, cy_i = DEFAULT_LAYOUT.to_pixel_point(DEFAULT_LAYOUT.hex_center(HexCoord(3, 2)), CLIENT_WIDTH, CLIENT_HEIGHT)
        cv2.circle(rgb_tiles, (cx_i, cy_i), 22, (115, 220, 245), -1)
        obs_none = reader.read(rgb_tiles)
        self.assertEqual(obs_none.special_tiles.get(HexCoord(0, 2)), "cursed")
        self.assertEqual(obs_none.special_tiles.get(HexCoord(3, 2)), "invisibility")

        reader._cached_arena_modifier = "trade_training"
        self.assertEqual(reader.read(rgb_tiles).special_tiles, {})
        reader._cached_arena_modifier = "cursed_tile"
        self.assertEqual(reader.read(rgb_tiles).special_tiles, {HexCoord(0, 2): "cursed"})

        # (d) Real video false-positive frames V3:6845, V4:3836, V4:4262, V4:5540 -> {} and V6:3360 -> jump
        for vpath, f_idx in (
            (VIDEO3_PATH, 6845),
            (VIDEO4_PATH, 3836),
            (VIDEO4_PATH, 4262),
            (VIDEO4_PATH, 5540),
        ):
            obs_fp = ScreenReader().read(_read_video_rgb(vpath, f_idx))
            self.assertEqual(obs_fp.special_tiles, {}, msg=f"{vpath.name} f={f_idx} emitted {obs_fp.special_tiles}")
        obs_v6 = ScreenReader().read(_read_video_rgb(VIDEO6_PATH, 3360))
        self.assertEqual(obs_v6.special_tiles.get(HexCoord(1, 2)), "jump")

    def test_challenge2_first_choice_passive_2star_merge_consumes_flag(self) -> None:
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 2
        tracker.state.team_cap = 3
        tracker.state.arena_modifier = "first_choice"
        tracker.state.board[HexCoord(0, 1)] = OwnedUnit("knight", 2)

        obs1 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=4,
            team_cap=3,
            arena_modifier="first_choice",
            board_slots={HexCoord(0, 1): SlotReading(True, 2, "knight")},
            shop=(ShopOffer(0, "knight", 2, True, False), ShopOffer(1), ShopOffer(2)),
        )
        st1 = tracker.reconcile(obs1)
        self.assertTrue(st1.first_choice_available)

        obs2 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=2,
            team_cap=3,
            arena_modifier="first_choice",
            board_slots={HexCoord(0, 1): SlotReading(True, 3, "knight")},
            shop=(ShopOffer(0, "archer", 2, True, False), ShopOffer(1), ShopOffer(2)),
        )
        st2 = tracker.reconcile(obs2)
        self.assertFalse(st2.first_choice_available)
        self.assertEqual(st2.board[HexCoord(0, 1)].stars, 3)

    @needs_recordings
    def test_challenge3_trait_dummy_v2_6015_and_troop_building_team_deployed_guards(self) -> None:
        # (a) V2:6015 and V2:7200 (3, 2) classify as trait_dummy (not skeleton_king)
        for f_idx in (6015, 7200):
            obs_v2 = ScreenReader().read(_read_video_rgb(VIDEO2_PATH, f_idx))
            slot = obs_v2.board_slots.get(HexCoord(3, 2))
            self.assertIsNotNone(slot)
            self.assertEqual(slot.troop_id, "trait_dummy", msg=f"V2 f={f_idx} (3,2) got {slot}")

        # (b) Troop -> building guard: 2 frames misreading valkyrie@(0,1) as mortar at full team_deployed=3
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 4
        tracker.state.team_cap = 3
        tracker.state.arena_modifier = "building_training"
        tracker.state.board = {
            HexCoord(0, 1): OwnedUnit("valkyrie", 2),
            HexCoord(0, 2): OwnedUnit("knight", 2),
            HexCoord(3, 2): OwnedUnit("archer", 2),
        }
        obs_misread = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            team_cap=3,
            team_deployed=3,
            arena_modifier="building_training",
            board_slots={
                HexCoord(0, 1): SlotReading(True, 2, "mortar"),
                HexCoord(0, 2): SlotReading(True, 2, "knight"),
                HexCoord(3, 2): SlotReading(True, 2, "archer"),
            },
        )
        tracker.reconcile(obs_misread)
        st = tracker.reconcile(obs_misread)
        self.assertIn(HexCoord(0, 1), st.board)
        self.assertEqual(st.board[HexCoord(0, 1)].troop_id, "valkyrie")
        self.assertNotIn(HexCoord(0, 1), tracker.board_modifiers)

        # (c) Reverse guard: 2 frames misreading trait_dummy@(3,2) as skeleton_king at team_deployed=3
        tracker._board_modifiers[HexCoord(3, 1)] = OwnedUnit("trait_dummy", 1)
        obs_rev = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            team_cap=3,
            team_deployed=3,
            arena_modifier="trait_dummy",
            board_slots={
                HexCoord(0, 1): SlotReading(True, 2, "valkyrie"),
                HexCoord(0, 2): SlotReading(True, 2, "knight"),
                HexCoord(3, 2): SlotReading(True, 2, "archer"),
                HexCoord(3, 1): SlotReading(True, 1, "skeleton_king"),
            },
        )
        tracker.reconcile(obs_rev)
        st_rev = tracker.reconcile(obs_rev)
        self.assertIn(HexCoord(3, 1), tracker.board_modifiers)
        self.assertEqual(tracker.board_modifiers[HexCoord(3, 1)].troop_id, "trait_dummy")
        self.assertNotIn(HexCoord(3, 1), st_rev.board)

    def test_challenge5_mystery_shop_record_action_handles_none_troop_id(self) -> None:
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 3
        tracker.state.arena_modifier = "mystery_shop"
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            elixir=5,
            arena_modifier="mystery_shop",
            shop=(ShopOffer(0), ShopOffer(1), ShopOffer(2, None, 3, True, False)),
        )
        st = tracker.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=2), obs)
        self.assertIsNotNone(st.bench[0])
        self.assertEqual(st.bench[0].troop_id, "unknown")

    @needs_recordings
    def test_challenge6_early_match_cache_reset_on_round2_restart(self) -> None:
        rgb_r1 = _read_video_rgb(VIDEO2_PATH, 0)
        rx0, ry0, rx1, ry1 = DEFAULT_LAYOUT.to_pixel_rect(
            DEFAULT_LAYOUT.round_digit_rect, CLIENT_WIDTH, CLIENT_HEIGHT
        )
        rgb_r1[ry0:ry1, rx0:rx1] = 0

        # Restart after R2 (round_number=None, team_cap=2) resets stale tile_training cache -> building_training
        reader = ScreenReader()
        reader._cached_arena_modifier = "tile_training"
        reader._last_seen_round = 2
        obs_restart = reader.read(rgb_r1)
        self.assertIsNone(obs_restart.round_number)
        self.assertEqual(obs_restart.team_cap, 2)
        self.assertEqual(obs_restart.arena_modifier, "building_training")
        self.assertEqual(reader._last_seen_round, 1)

        # During Round 1 itself (_last_seen_round == 1), round_number=None must NOT wipe cache
        reader._cached_arena_modifier = "tile_training"
        reader._last_seen_round = 1
        obs_same_r1 = reader.read(rgb_r1)
        self.assertEqual(obs_same_r1.arena_modifier, "tile_training")


if __name__ == "__main__":
    unittest.main()
