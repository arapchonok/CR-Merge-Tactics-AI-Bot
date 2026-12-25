"""Regression & real-video tests for V12 and V13 vision fixes (4-star badges, Mortar, 5/5 bench, popups, HUD OCR)."""

from __future__ import annotations

import gc
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from contracts import BENCH_SIZE, HexCoord, ScreenMode
from mt_data import BOARD_MODIFIER_IDS, BUILDING_MODIFIER_IDS, TROOPS
from mt_layout import CLIENT_HEIGHT, CLIENT_WIDTH, DEFAULT_LAYOUT, crop_video_to_client
from mt_vision import DEFAULT_BANK_PATH, ScreenReader, _classify_stars

ROOT = Path(__file__).resolve().parent.parent
VIDEO12_PATH = ROOT / "video12.mp4"
VIDEO13_PATH = ROOT / "video13.mp4"
ALL_V12_V13_PRESENT = VIDEO12_PATH.is_file() and VIDEO13_PATH.is_file()


def _load_frames(video_path: Path, frame_indices: tuple[int, ...]) -> dict[int, np.ndarray]:
    """Read and crop target video frames sequentially via cap.grab()."""
    wanted = set(frame_indices)
    max_idx = max(wanted)
    out: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    try:
        idx = 0
        while idx <= max_idx:
            if not cap.grab():
                break
            if idx in wanted:
                ok, bgr = cap.retrieve()
                if not ok or bgr is None:
                    raise RuntimeError(f"Failed to retrieve frame {idx} from {video_path}")
                out[idx] = cv2.cvtColor(crop_video_to_client(bgr), cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()
    return out


def _make_deploy_canvas() -> np.ndarray:
    rgb = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
    rgb[440:815, 110:500] = (92, 168, 52)
    ex0, ey0, ex1, ey1 = DEFAULT_LAYOUT.to_pixel_rect(DEFAULT_LAYOUT.elixir_drop_rect, CLIENT_WIDTH, CLIENT_HEIGHT)
    rgb[ey0:ey1, ex0:ex1] = (235, 130, 30)
    tx0, ty0, tx1, ty1 = DEFAULT_LAYOUT.to_pixel_rect(DEFAULT_LAYOUT.team_cap_pawn_rect, CLIENT_WIDTH, CLIENT_HEIGHT)
    rgb[ty0:ty1, tx0:tx1] = (240, 240, 240)
    return rgb


class TestV12V13VisionUnitGuards(unittest.TestCase):
    """Deterministic unit tests for 4-star iridescent badges, tall bench HP bars, phantom horns, and popups."""

    def test_classify_stars_4star_iridescent_vs_1star_2star_3star(self) -> None:
        # 1* single copper/red-bronze star (must NEVER false-positive as 4*)
        sr_1 = np.zeros((15, 24, 3), dtype=np.uint8)
        sr_1[4:10, 14:22] = (7, 185, 200)
        self.assertEqual(_classify_stars(sr_1), 1)

        # 2* cool blue-grey silver stars (even slightly dimmed V=158..168 on upscaled window)
        sr_2 = np.zeros((15, 24, 3), dtype=np.uint8)
        sr_2[4:9, 9:22] = (96, 48, 162)
        self.assertEqual(_classify_stars(sr_2), 2)

        # 3* compact gold stars
        sr_3 = np.zeros((15, 24, 3), dtype=np.uint8)
        sr_3[3:8, 5:21] = (24, 195, 220)
        self.assertEqual(_classify_stars(sr_3), 3)

        # Real 4* iridescent diamond strip (★★★★: 16px wide pastel champagne + rose-magenta facets)
        sr_4 = np.zeros((15, 24, 3), dtype=np.uint8)
        sr_4[4:9, 5:18] = (22, 52, 182)   # warm champagne-pearl facets
        sr_4[6:9, 17:22] = (166, 54, 165)  # prismatic rose-magenta facets
        self.assertEqual(_classify_stars(sr_4), 4)

    def test_tall_bench_hp_bar_with_cyan_helmet_plume_and_4star_badge(self) -> None:
        reader = ScreenReader()
        rgb = _make_deploy_canvas()
        bx, _ = DEFAULT_LAYOUT.to_pixel_point(DEFAULT_LAYOUT.bench_slot_centers[2], CLIENT_WIDTH, CLIENT_HEIGHT)
        bar_x0 = bx - 12
        bar_y = 780
        # Paint 40x7 cyan HP bar at y=780..786 plus a 6px-wide cyan helmet plume at y=787..796
        rgb[bar_y : bar_y + 7, bar_x0 : bar_x0 + 40] = (35, 200, 245)
        rgb[bar_y + 7 : bar_y + 17, bar_x0 + 14 : bar_x0 + 20] = (35, 200, 245)

        # Paint 4* iridescent diamond badge immediately left of bar_x0
        badge_hsv = np.zeros((8, 18, 3), dtype=np.uint8)
        badge_hsv[1:6, 0:13] = (22, 52, 185)
        badge_hsv[3:6, 12:17] = (166, 55, 165)
        rgb[bar_y - 1 : bar_y + 7, bar_x0 - 19 : bar_x0 - 1] = cv2.cvtColor(badge_hsv, cv2.COLOR_HSV2RGB)

        obs = reader.read(rgb)
        self.assertTrue(obs.bench_slots[2].occupied)
        self.assertEqual(obs.bench_slots[2].stars, 4)

    def test_board_rejects_multi_gap_cyan_horns_and_narrow_armor_sliver(self) -> None:
        reader = ScreenReader()
        rgb = _make_deploy_canvas()
        cx, cy = DEFAULT_LAYOUT.to_pixel_point(DEFAULT_LAYOUT.hex_center(HexCoord(1, 0)), CLIENT_WIDTH, CLIENT_HEIGHT)
        by = cy - 64
        bx = cx - 18
        # 3-piece Mini P.E.K.K.A left horn (8px) + 11px gap + visor (5px) + 12px gap + right horn (8px)
        rgb[by : by + 8, bx : bx + 8] = (35, 195, 240)
        rgb[by + 3 : by + 6, bx + 19 : bx + 24] = (35, 195, 240)
        rgb[by : by + 8, bx + 36 : bx + 44] = (35, 195, 240)
        # Non-uniform pixels to left so std check alone wouldn't filter it
        rgb[by : by + 5, bx - 12 : bx - 4] = (210, 75, 45)

        # Narrow 21px cyan armor sliver over grass on (1, 2) (no dark HP track or white shield to its right)
        cx2, cy2 = DEFAULT_LAYOUT.to_pixel_point(DEFAULT_LAYOUT.hex_center(HexCoord(1, 2)), CLIENT_WIDTH, CLIENT_HEIGHT)
        by2 = cy2 - 64
        bx2 = cx2 - 12
        rgb[by2 : by2 + 4, bx2 : bx2 + 21] = (35, 195, 240)
        rgb[by2 : by2 + 5, bx2 - 12 : bx2 - 4] = (210, 75, 45)

        obs = reader.read(rgb)
        self.assertEqual(obs.board_slots, {})

    def test_zero_button_red_hp_popup_and_purple_ruler_quest_banner_suppression(self) -> None:
        reader = ScreenReader()
        # 1) 0-button red-HP enemy/building popup -> ScreenMode.UNIT_POPUP & bench_full_banner=False
        popup_rgb = _make_deploy_canvas()
        cv2.putText(
            popup_rgb, "Your Bench is full!", (162, 494), cv2.FONT_HERSHEY_DUPLEX, 0.85, (18, 18, 18), 4, cv2.LINE_AA
        )
        cv2.putText(
            popup_rgb, "Your Bench is full!", (162, 494), cv2.FONT_HERSHEY_DUPLEX, 0.85, (245, 245, 245), 2, cv2.LINE_AA
        )
        px0, py0, px1, py1 = DEFAULT_LAYOUT.to_pixel_rect(
            DEFAULT_LAYOUT.unit_popup_panel_rect, CLIENT_WIDTH, CLIENT_HEIGHT
        )
        hx0, hy0, hx1, hy1 = DEFAULT_LAYOUT.to_pixel_rect(
            DEFAULT_LAYOUT.unit_popup_header_rect, CLIENT_WIDTH, CLIENT_HEIGHT
        )
        ux0, uy0, ux1, uy1 = DEFAULT_LAYOUT.to_pixel_rect(
            DEFAULT_LAYOUT.unit_popup_hp_bar_rect, CLIENT_WIDTH, CLIENT_HEIGHT
        )
        popup_rgb[hy0:hy1, hx0:hx1] = (38, 42, 52)
        popup_rgb[py0:py1, px0:px1] = (54, 58, 68)
        popup_rgb[uy0:uy1, ux0:ux1] = (225, 48, 48)  # red enemy/building HP bar, 0 sell buttons
        obs_pop = reader.read(popup_rgb)
        self.assertEqual(obs_pop.mode, ScreenMode.UNIT_POPUP)
        self.assertTrue(obs_pop.unit_popup_open)
        self.assertFalse(obs_pop.bench_full_banner)

        # 2) Purple Ruler Quest tooltip over center arena -> bench_full_banner=False
        tooltip_rgb = _make_deploy_canvas()
        bx0, by0, bx1, by1 = DEFAULT_LAYOUT.to_pixel_rect(
            DEFAULT_LAYOUT.bench_full_banner_rect, CLIENT_WIDTH, CLIENT_HEIGHT
        )
        hsv_purp = np.full((by1 - by0 - 20, bx1 - bx0 - 40, 3), (138, 165, 165), dtype=np.uint8)
        tooltip_rgb[by0 + 10 : by1 - 10, bx0 + 20 : bx1 - 20] = cv2.cvtColor(hsv_purp, cv2.COLOR_HSV2RGB)
        cv2.putText(
            tooltip_rgb, "Ruler Quest: Deploy", (162, 494), cv2.FONT_HERSHEY_DUPLEX, 0.80, (18, 18, 18), 4, cv2.LINE_AA
        )
        cv2.putText(
            tooltip_rgb, "Ruler Quest: Deploy", (162, 494), cv2.FONT_HERSHEY_DUPLEX, 0.80, (245, 245, 245), 2, cv2.LINE_AA
        )
        self.assertFalse(reader._detect_bench_full_banner(tooltip_rgb))

    def test_bank_mortar_in_board_troop_ids_and_bench_troop_ids_clean(self) -> None:
        with np.load(DEFAULT_BANK_PATH, allow_pickle=False) as bank:
            bench_ids = {str(x) for x in bank["bench_troop_ids"].tolist()}
            board_ids = {str(x) for x in bank["board_troop_ids"].tolist()}
        self.assertTrue(bench_ids.issubset(set(TROOPS)))
        self.assertIn("mortar", board_ids)
        self.assertTrue(board_ids.issubset(set(TROOPS) | set(BOARD_MODIFIER_IDS) | set(BUILDING_MODIFIER_IDS)))

    def test_scouting_back_shifted_hovered_localized_and_negatives(self) -> None:
        reader = ScreenReader()

        def _make_stone_tray_canvas() -> np.ndarray:
            canvas = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
            # Indigo-blue stone rampart background matching real Merge Tactics scouting/HUD tray (H=108, S=118, V=165)
            tray_hsv = np.full((200, CLIENT_WIDTH, 3), (108, 118, 165), dtype=np.uint8)
            canvas[894:, :] = cv2.cvtColor(tray_hsv, cv2.COLOR_HSV2RGB)
            return canvas

        # A) Shifted UP by -26px (y=942..1006) AND mouse-hovered (low saturation S=82 < 135, bright V=248)
        up_hover = _make_stone_tray_canvas()
        pill_hsv = np.full((64, 204, 3), (101, 82, 248), dtype=np.uint8)
        up_hover[942:1006, 202:406] = cv2.cvtColor(pill_hsv, cv2.COLOR_HSV2RGB)
        cv2.rectangle(up_hover, (201, 941), (406, 1006), (22, 26, 34), 2)
        cv2.putText(up_hover, "Back", (272, 983), cv2.FONT_HERSHEY_DUPLEX, 0.9, (20, 20, 20), 4, cv2.LINE_AA)
        cv2.putText(up_hover, "Back", (272, 983), cv2.FONT_HERSHEY_DUPLEX, 0.9, (248, 250, 255), 2, cv2.LINE_AA)
        self.assertTrue(reader._detect_scouting_back(up_hover))
        self.assertEqual(reader.read(up_hover).mode, ScreenMode.SCOUTING)

        # B) Shifted DOWN by +28px (y=1002..1066) with centered/localized Cyrillic-width label ("Ha3ag" / "Назад" span)
        down_loc = _make_stone_tray_canvas()
        pill2_hsv = np.full((64, 206, 3), (103, 168, 232), dtype=np.uint8)
        down_loc[1002:1066, 200:406] = cv2.cvtColor(pill2_hsv, cv2.COLOR_HSV2RGB)
        cv2.rectangle(down_loc, (199, 1001), (406, 1066), (22, 26, 34), 2)
        # Render 5 Cyrillic-width white glyphs spanning x=236..352, y=1022..1046 (completely below legacy text rect y<=1030)
        for gx in (236, 260, 284, 308, 332):
            cv2.rectangle(down_loc, (gx - 1, 1021), (gx + 15, 1046), (20, 24, 30), -1)
            cv2.rectangle(down_loc, (gx + 1, 1023), (gx + 13, 1044), (246, 248, 252), -1)
        self.assertTrue(reader._detect_scouting_back(down_loc))
        self.assertEqual(reader.read(down_loc).mode, ScreenMode.SCOUTING)

        # C) Negative 1: 3 separate <=85px cyan/ice shop cards with white cost digits must NEVER trigger scouting_back
        shop_neg = _make_deploy_canvas()
        card_hsv = np.full((100, 82, 3), (102, 160, 230), dtype=np.uint8)
        card_rgb = cv2.cvtColor(card_hsv, cv2.COLOR_HSV2RGB)
        for sx in (144, 248, 352):
            shop_neg[960:1060, sx : sx + 82] = card_rgb
            cv2.putText(shop_neg, "3", (sx + 10, 995), cv2.FONT_HERSHEY_DUPLEX, 0.8, (250, 250, 250), 2)
        self.assertFalse(reader._detect_scouting_back(shop_neg))

        # D) Negative 2: Full-width royal-blue VS splash banner with white player text must NEVER trigger scouting_back
        vs_neg = _make_stone_tray_canvas()
        vs_hsv = np.full((110, CLIENT_WIDTH, 3), (111, 205, 205), dtype=np.uint8)
        vs_neg[950:1060, :] = cv2.cvtColor(vs_hsv, cv2.COLOR_HSV2RGB)
        cv2.putText(vs_neg, "PlayerOne", (235, 1015), cv2.FONT_HERSHEY_DUPLEX, 0.9, (250, 250, 250), 2)
        self.assertFalse(reader._detect_scouting_back(vs_neg))

        # E) Negative 3: Cyan pill without interior white label glyphs -> False
        no_text = _make_stone_tray_canvas()
        no_text[968:1032, 200:406] = cv2.cvtColor(pill2_hsv, cv2.COLOR_HSV2RGB)
        self.assertFalse(reader._detect_scouting_back(no_text))


@unittest.skipUnless(ALL_V12_V13_PRESENT, "V12/V13 reference videos not found")
class TestVisionRealVideosV12V13(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = ScreenReader()
        cls.v12 = _load_frames(
            VIDEO12_PATH,
            (450, 1815, 2340, 2550, 5010, 5124, 7920, 8400, 8580, 9570, 9720, 9750, 10440),
        )
        cls.v13 = _load_frames(
            VIDEO13_PATH,
            (
                540,
                600,
                1500,
                1545,
                1800,
                1950,
                2220,
                2400,
                2430,
                2565,
                2580,
                3000,
                4670,
                4675,
                5790,
                6300,
                6990,
                8820,
                8835,
                8895,
                8910,
                8940,
                9390,
                9405,
                9750,
                10320,
                10470,
                10680,
                10920,
                13800,
                14145,
            ),
        )

    def test_1_four_star_badges_on_bench_and_board_plus_1star_non_regression(self) -> None:
        self.reader.reset_match_cache()
        for fidx in (8835, 8895, 8910, 8940):
            obs = self.reader.read(self.v13[fidx])
            # Bench B2: 4* Dark Prince (confirmed by open popup at f=8946 "Dark Prince ★★★★")
            self.assertTrue(obs.bench_slots[2].occupied, f"V13 f={fidx} B2 not occupied")
            self.assertEqual(obs.bench_slots[2].stars, 4, f"V13 f={fidx} B2 expected 4*, got {obs.bench_slots[2].stars}")
            self.assertEqual(obs.bench_slots[2].troop_id, "dark_prince", f"V13 f={fidx} B2 troop_id")
            # Board (0, 4): 4* Stab Goblin (confirmed by open popup at f=8748 "Goblin ★★★★")
            self.assertIn(HexCoord(0, 4), obs.board_slots, f"V13 f={fidx} (0,4) missing")
            self.assertEqual(obs.board_slots[HexCoord(0, 4)].stars, 4, f"V13 f={fidx} (0,4) expected 4*")
            self.assertEqual(obs.board_slots[HexCoord(0, 4)].troop_id, "stab_goblin")
            # 1* bronze stars on B1 (spear_goblin) and B3 (pekka) must stay 1*, never 4*
            self.assertEqual(obs.bench_slots[1].stars, 1)
            self.assertEqual(obs.bench_slots[3].stars, 1)

        # Board (3, 4): 4* Archer (confirmed by open popup at f=13149/15126 "Archer ★★★★")
        for fidx in (13800, 14145):
            obs = self.reader.read(self.v13[fidx])
            self.assertIn(HexCoord(3, 4), obs.board_slots)
            self.assertEqual(obs.board_slots[HexCoord(3, 4)].stars, 4)
            self.assertEqual(obs.board_slots[HexCoord(3, 4)].troop_id, "archer")

    def test_2_mortar_building_and_v12_v13_3d_templates_and_quests(self) -> None:
        self.reader.reset_match_cache()
        # V13 Match 1 (building_training): Mortar on board across rounds & on bench B0 at f=1545
        mortar_board_cases = (
            (540, HexCoord(3, 2)),
            (600, HexCoord(3, 0)),
            (1800, HexCoord(0, 2)),
            (2565, HexCoord(0, 2)),
            (3000, HexCoord(0, 2)),
        )
        for fidx, coord in mortar_board_cases:
            obs = self.reader.read(self.v13[fidx])
            self.assertIn(coord, obs.board_slots, f"V13 f={fidx} missing Mortar at {coord}")
            self.assertEqual(obs.board_slots[coord].troop_id, "mortar", f"V13 f={fidx} {coord}")

        obs_1545 = self.reader.read(self.v13[1545])
        self.assertTrue(obs_1545.bench_slots[0].occupied)
        self.assertEqual(obs_1545.bench_slots[0].troop_id, "mortar")

        # 3D troop accuracy fixes (3* mini_pekka != mortar, 3* princess != musketeer, 3* dart_goblin, 2* golden_knight)
        self.reader.reset_match_cache()
        obs_8835 = self.reader.read(self.v13[8835])
        self.assertEqual(obs_8835.board_slots[HexCoord(0, 0)].troop_id, "mini_pekka")
        obs_13800 = self.reader.read(self.v13[13800])
        self.assertEqual(obs_13800.board_slots[HexCoord(0, 2)].troop_id, "mini_pekka")
        self.assertEqual(obs_13800.board_slots[HexCoord(3, 0)].troop_id, "princess")
        self.assertEqual(obs_13800.board_slots[HexCoord(3, 1)].troop_id, "dart_goblin")

        self.reader.reset_match_cache()
        obs_v12_7920 = self.reader.read(self.v12[7920])
        self.assertEqual(obs_v12_7920.board_slots[HexCoord(0, 3)].troop_id, "golden_knight")
        obs_v12_9570 = self.reader.read(self.v12[9570])
        self.assertEqual(obs_v12_9570.board_slots[HexCoord(3, 4)].troop_id, "princess")

        # Quests in V12 and V13
        q_v12_2340 = self.reader.read(self.v12[2340]).quest_options
        self.assertIsNotNone(q_v12_2340)
        self.assertEqual((q_v12_2340[0].reward_id, q_v12_2340[1].reward_id), ("extra_elixir", "fishermans_hook"))

        q_v13_1500 = self.reader.read(self.v13[1500]).quest_options
        self.assertIsNotNone(q_v13_1500)
        self.assertEqual((q_v13_1500[0].reward_id, q_v13_1500[1].reward_id), ("valkyries_axe", "random_recruit"))

        q_v13_2430 = self.reader.read(self.v13[2430]).quest_options
        self.assertIsNotNone(q_v13_2430)
        self.assertEqual((q_v13_2430[0].reward_id, q_v13_2430[1].reward_id), ("trait_dummy", "merge_more"))

    def test_3_full_bench_5_of_5_occupancy_banner_and_popup_suppression(self) -> None:
        self.reader.reset_match_cache()
        for fidx in (7920, 8400, 8580, 9720):
            obs = self.reader.read(self.v12[fidx])
            self.assertEqual(
                sum(1 for s in obs.bench_slots if s.occupied),
                BENCH_SIZE,
                f"V12 f={fidx} expected 5/5 bench occupied, got {obs.bench_slots}",
            )
            self.assertEqual((obs.bench_slots[3].troop_id, obs.bench_slots[3].stars), ("dark_prince", 2))

        for fidx in (9720, 9750):
            self.assertTrue(self.reader._detect_bench_full_banner(self.v12[fidx]))
            self.assertEqual(self.reader.read(self.v12[fidx]).bench_full_banner, fidx == 9720)

        self.reader.reset_match_cache()
        for fidx in (10320, 10470, 10920):
            obs = self.reader.read(self.v13[fidx])
            self.assertEqual(
                sum(1 for s in obs.bench_slots if s.occupied),
                BENCH_SIZE,
                f"V13 f={fidx} expected 5/5 bench occupied, got {obs.bench_slots}",
            )
        for fidx in (9750, 10470, 10680):
            self.assertTrue(self.reader._detect_bench_full_banner(self.v13[fidx]))
            self.assertEqual(self.reader.read(self.v13[fidx]).bench_full_banner, fidx in (9750, 10470))

        # Purple Ruler Quest tooltips must NOT trigger bench_full_banner
        self.assertFalse(self.reader.read(self.v12[2550]).bench_full_banner)
        for fidx in (2580, 5790, 6990):
            self.assertFalse(self.reader.read(self.v13[fidx]).bench_full_banner, f"V13 f={fidx} false banner")

        # 0-button red-HP enemy/building popups -> UNIT_POPUP & bench_full_banner=False
        for frame in (self.v12[5010], self.v13[2220]):
            obs_p = self.reader.read(frame)
            self.assertEqual(obs_p.mode, ScreenMode.UNIT_POPUP)
            self.assertTrue(obs_p.unit_popup_open)
            self.assertFalse(obs_p.bench_full_banner)

    def test_4_zero_phantom_board_bars_hud_ocr_and_combat_orbs(self) -> None:
        self.reader.reset_match_cache()
        # Zero phantom Mini P.E.K.K.A / P.E.K.K.A horn+visor bars on row 1
        for fidx in (8820, 8835, 8895, 8910, 8940):
            obs = self.reader.read(self.v13[fidx])
            self.assertEqual((obs.team_deployed, obs.team_cap), (5, 5))
            self.assertEqual(len(obs.board_slots), 5, f"V13 f={fidx} phantom board bars: {obs.board_slots}")

        # Match 2 start HUD: "10" HP (not 11) and "1/2" team cap (not 7/2)
        self.reader.reset_match_cache()
        self.assertEqual(self.reader.read(self.v12[450]).player_hp, 10)
        for fidx in (4670, 4675):
            obs_m2 = self.reader.read(self.v13[fidx])
            self.assertEqual(obs_m2.player_hp, 10)
            self.assertEqual((obs_m2.team_deployed, obs_m2.team_cap), (1, 2))

        # Battle-start bounced "Round 2" must read 2 (not 7)
        self.assertEqual(self.reader.read(self.v12[1815]).round_number, 2)
        self.assertEqual(self.reader.read(self.v13[2400]).round_number, 2)
        self.assertEqual(self.reader.read(self.v13[6300]).round_number, 2)

        # Small combat troop-body false orbs suppressed; genuine blue orb at V13 f=1545 preserved
        self.assertEqual(self.reader.read(self.v12[5124]).arena_orbs, ())
        self.assertEqual(self.reader.read(self.v13[9390]).arena_orbs, ())
        self.assertEqual(self.reader.read(self.v13[9405]).arena_orbs, ())
        self.assertEqual(len(self.reader.read(self.v13[1545]).arena_orbs), 1)
        self.assertEqual(self.reader.read(self.v13[1545]).arena_orbs[0].color, "blue")

    def test_5_sub_15ms_mean_latency_on_v12_v13_frames(self) -> None:
        sample_frames = list(self.v12.values()) + list(self.v13.values())
        # Warmup
        self.reader.read(sample_frames[0])
        gc.collect()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            t0 = time.perf_counter()
            for fr in sample_frames:
                self.reader.read(fr)
            mean_ms = ((time.perf_counter() - t0) * 1000.0) / float(len(sample_frames))
        finally:
            if gc_was_enabled:
                gc.enable()
        self.assertLess(mean_ms, 15.0, f"ScreenReader.read() mean latency {mean_ms:.2f}ms >= 15.0ms")


if __name__ == "__main__":
    unittest.main()
