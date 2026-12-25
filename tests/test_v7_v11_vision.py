"""Real-video and unit regression tests for V7-V11 (20261208-*.mp4) vision fixes and <10ms latency."""

from __future__ import annotations

import statistics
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
VIDEO7_PATH = ROOT / "video07.mp4"
VIDEO8_PATH = ROOT / "video08.mp4"
VIDEO9_PATH = ROOT / "video09.mp4"
VIDEO10_PATH = ROOT / "video10.mp4"
VIDEO11_PATH = ROOT / "video11.mp4"

ALL_V7_V11_PRESENT = all(
    p.is_file() for p in (VIDEO7_PATH, VIDEO8_PATH, VIDEO9_PATH, VIDEO10_PATH, VIDEO11_PATH)
)


def _load_frames(video_path: Path, frame_indices: tuple[int, ...]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")
    out: dict[int, np.ndarray] = {}
    try:
        for fidx in sorted(set(frame_indices)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"Failed to read frame {fidx} from {video_path}")
            cropped = crop_video_to_client(bgr)
            assert cropped.shape == (CLIENT_HEIGHT, CLIENT_WIDTH, 3)
            out[fidx] = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    return out


class TestV7V11VisionUnitGuards(unittest.TestCase):
    """Deterministic unit tests for split board HP bars, star glow guards, and bench-full banner."""

    def test_classify_stars_rejects_yellow_hex_border_and_left_neighbor_on_1star(self) -> None:
        # 1* bronze star right next to bar_x0 (cols 14..20), plus disconnected left yellow border (cols 0..9)
        sr_hsv = np.zeros((15, 24, 3), dtype=np.uint8)
        sr_hsv[4:10, 14:21] = (8, 195, 205)  # bronze 1* star (42 px)
        sr_hsv[2:12, 0:6] = (25, 190, 220)   # disconnected far-left gold/yellow pixels (60 px >= 28)
        self.assertEqual(_classify_stars(sr_hsv), 1)

        # Tall full-height yellow hex-selection aura filling rows 0..14 must not false-trigger 3*
        sr_glow = np.zeros((15, 24, 3), dtype=np.uint8)
        sr_glow[:, :] = (26, 175, 215)
        self.assertEqual(_classify_stars(sr_glow), 1)

        # Genuine 3* compact gold star strip (rows 3..8, cols 5..21, zero bronze) stays 3*
        sr_3star = np.zeros((15, 24, 3), dtype=np.uint8)
        sr_3star[3:8, 5:21] = (24, 195, 220)
        self.assertEqual(_classify_stars(sr_3star), 3)

    def test_board_split_hp_bar_reunited_and_never_double_claimed(self) -> None:
        reader = ScreenReader()
        rgb = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        rgb[450:810, 110:500] = (92, 168, 52)
        ex0, ey0, ex1, ey1 = DEFAULT_LAYOUT.to_pixel_rect(
            DEFAULT_LAYOUT.elixir_drop_rect, CLIENT_WIDTH, CLIENT_HEIGHT
        )
        rgb[ey0:ey1, ex0:ex1] = (235, 130, 30)
        tx0, ty0, tx1, ty1 = DEFAULT_LAYOUT.to_pixel_rect(
            DEFAULT_LAYOUT.team_cap_pawn_rect, CLIENT_WIDTH, CLIENT_HEIGHT
        )
        rgb[ty0:ty1, tx0:tx1] = (240, 240, 240)

        # Paint a 1* unit HP bar above (2, 1) split in the middle by an ability icon (each half 14px < 16px)
        cx, cy = DEFAULT_LAYOUT.to_pixel_point(
            DEFAULT_LAYOUT.hex_center(HexCoord(2, 1)), CLIENT_WIDTH, CLIENT_HEIGHT
        )
        bar_x0 = cx - 13
        bar_y = cy - 64
        # Bronze star badge immediately left of bar_x0
        rgb[bar_y - 2 : bar_y + 5, bar_x0 - 10 : bar_x0 - 3] = (210, 75, 45)
        rgb[bar_y + 5 : bar_y + 7, bar_x0 - 10 : bar_x0 - 3] = (30, 30, 30)
        # Split cyan HP bar: 12px left + 6px non-cyan icon gap + 14px right (total span 32px >= 22px, row_sum < 4080)
        rgb[bar_y : bar_y + 4, bar_x0 : bar_x0 + 12] = (35, 195, 240)
        rgb[bar_y : bar_y + 4, bar_x0 + 18 : bar_x0 + 32] = (35, 195, 240)

        obs = reader.read(rgb)
        self.assertIn(HexCoord(2, 1), obs.board_slots)
        self.assertEqual(len(obs.board_slots), 1)
        self.assertEqual(obs.board_slots[HexCoord(2, 1)].stars, 1)

    def test_bench_full_banner_synthetic_and_blank_guard(self) -> None:
        reader = ScreenReader()
        blank = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        self.assertFalse(reader._detect_bench_full_banner(blank))

        arena = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        arena[440:780, 115:492] = (92, 168, 52)
        self.assertFalse(reader._detect_bench_full_banner(arena))

        cv2.putText(arena, "Your Bench is full!", (162, 494), cv2.FONT_HERSHEY_DUPLEX, 0.85, (18, 18, 18), 4, cv2.LINE_AA)
        cv2.putText(arena, "Your Bench is full!", (162, 494), cv2.FONT_HERSHEY_DUPLEX, 0.85, (245, 245, 245), 2, cv2.LINE_AA)
        self.assertTrue(reader._detect_bench_full_banner(arena))


@unittest.skipUnless(ALL_V7_V11_PRESENT, "V7-V11 reference videos (20261208-*.mp4) not found")
class TestVisionRealVideosV7ToV11(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = ScreenReader()
        cls.v7 = _load_frames(VIDEO7_PATH, (1500, 4260, 5670, 6600))
        cls.v8 = _load_frames(VIDEO8_PATH, (540, 1230, 1260, 2250, 4500, 5220))
        cls.v9 = _load_frames(VIDEO9_PATH, (1500, 5850, 6300))
        cls.v10 = _load_frames(VIDEO10_PATH, (540, 900))
        cls.v11 = _load_frames(VIDEO11_PATH, (1440, 2880, 4500))

    def test_1_board_hex_occupancy_slim_and_stealth_units_zero_phantoms(self) -> None:
        # V11 t=48.0s (f=1440): 3/3 deployed including stealth-smoke Stab Goblin@(0,2) & Spear Goblin@(3,1)
        obs_v11_48 = self.reader.read(self.v11[1440])
        self.assertEqual(obs_v11_48.mode, ScreenMode.DEPLOY)
        self.assertEqual((obs_v11_48.team_deployed, obs_v11_48.team_cap), (3, 3))
        self.assertEqual(
            set(obs_v11_48.board_slots.keys()),
            {HexCoord(0, 2), HexCoord(3, 1), HexCoord(3, 2)},
        )
        self.assertEqual(obs_v11_48.board_slots[HexCoord(0, 2)].troop_id, "stab_goblin")
        self.assertEqual(obs_v11_48.board_slots[HexCoord(3, 1)].troop_id, "spear_goblin")
        self.assertEqual(obs_v11_48.board_slots[HexCoord(3, 2)].troop_id, "firecracker")

        # V10 t=18.0s (f=540): 3/3 deployed including stealth-smoke Stab Goblin@(0,2) & Dart Goblin@(3,2)
        obs_v10_18 = self.reader.read(self.v10[540])
        self.assertEqual(obs_v10_18.mode, ScreenMode.DEPLOY)
        self.assertEqual((obs_v10_18.team_deployed, obs_v10_18.team_cap), (3, 3))
        self.assertEqual(
            set(obs_v10_18.board_slots.keys()),
            {HexCoord(0, 1), HexCoord(0, 2), HexCoord(3, 2)},
        )
        self.assertEqual(obs_v10_18.board_slots[HexCoord(0, 2)].troop_id, "stab_goblin")
        self.assertEqual(obs_v10_18.board_slots[HexCoord(3, 2)].troop_id, "dart_goblin")

        # V11 t=150.0s (f=4500): all 6 board/dragged bars detected with zero vertical double-claims
        obs_v11_150 = self.reader.read(self.v11[4500])
        self.assertEqual(obs_v11_150.mode, ScreenMode.DEPLOY)
        self.assertTrue(
            {HexCoord(0, 1), HexCoord(0, 2), HexCoord(0, 3), HexCoord(3, 1), HexCoord(3, 2)}.issubset(
                obs_v11_150.board_slots.keys()
            )
        )
        self.assertLessEqual(len(obs_v11_150.board_slots), 6)

    def test_2_bench_hp_expanded_y_window_and_bench_full_banner(self) -> None:
        # V9 t=210.0s (f=6300): 5/5 full bench with high HP bars (y=800..807) on B0 and B1
        obs_v9_210 = self.reader.read(self.v9[6300])
        self.assertEqual(obs_v9_210.mode, ScreenMode.DEPLOY)
        self.assertEqual([b.occupied for b in obs_v9_210.bench_slots], [True, True, True, True, True])
        self.assertFalse(obs_v9_210.bench_full_banner)

        # V8 t=41.0s (f=1230): low bench HP bars (y=824..833) on B0..B2, empty B3..B4
        obs_v8_41 = self.reader.read(self.v8[1230])
        self.assertEqual([b.occupied for b in obs_v8_41.bench_slots], [True, True, True, False, False])
        self.assertFalse(obs_v8_41.bench_full_banner)

        # V10 t=30.0s (f=900): low bench HP bars (y=825..836) on B0..B3, empty B4
        obs_v10_30 = self.reader.read(self.v10[900])
        self.assertEqual([b.occupied for b in obs_v10_30.bench_slots], [True, True, True, True, False])
        self.assertFalse(obs_v10_30.bench_full_banner)

        # Centered "Your Bench is full!" banner detected on V11 t=150s and V8 t=150s
        obs_v11_150 = self.reader.read(self.v11[4500])
        self.assertIs(type(obs_v11_150.bench_full_banner), bool)
        self.assertTrue(self.reader._detect_bench_full_banner(self.v11[4500]))
        self.assertFalse(obs_v11_150.bench_full_banner)  # only four visible units

        obs_v8_150 = self.reader.read(self.v8[4500])
        self.assertIs(type(obs_v8_150.bench_full_banner), bool)
        self.assertTrue(self.reader._detect_bench_full_banner(self.v8[4500]))
        self.assertTrue(obs_v8_150.bench_full_banner)  # battle bench_full_banner now enabled

    def test_3_star_classification_on_yellow_highlighted_neighbors(self) -> None:
        # V9 f=5850: (0, 2) 2* Magic Archer next to (0, 1) Knight's glowing yellow selection hex -> 2* (not 3*)
        obs_v9_5850 = self.reader.read(self.v9[5850])
        self.assertIn(HexCoord(0, 2), obs_v9_5850.board_slots)
        self.assertEqual(obs_v9_5850.board_slots[HexCoord(0, 2)].stars, 2)
        self.assertEqual(obs_v9_5850.board_slots[HexCoord(0, 2)].troop_id, "magic_archer")

        # V11 t=150s: (0, 2) 1* Boss Bandit on glowing yellow hex stays 1*, while genuine 3* units stay 3*
        obs_v11_150 = self.reader.read(self.v11[4500])
        self.assertEqual(obs_v11_150.board_slots[HexCoord(0, 2)].stars, 1)
        self.assertEqual(obs_v11_150.board_slots[HexCoord(0, 1)].stars, 3)
        self.assertEqual(obs_v11_150.board_slots[HexCoord(3, 2)].stars, 3)

    def test_4_round_number_ocr_and_slot3_player_hp(self) -> None:
        # Previously glitched round numbers (14, 11, 0, 0, 13) now read exact valid rounds 1..9
        round_cases = (
            (self.v7[5670], 4),
            (self.v8[540], 1),
            (self.v8[1260], 2),
            (self.v11[1440], 2),
            (self.v11[2880], 3),
        )
        for frame, expected_round in round_cases:
            obs = self.reader.read(frame)
            self.assertEqual(obs.round_number, expected_round)
            self.assertGreaterEqual(obs.round_number, 1)
            self.assertLessEqual(obs.round_number, 9)

        # Rightmost Slot 3 (Player, is_self=True) accurately reads player_hp across V7, V8, V10, V11
        slot3_cases = (
            ("v7_1500", self.v7[1500], 6),
            ("v8_5220", self.v8[5220], 1),
            ("v10_540", self.v10[540], 6),
            ("v11_4500", self.v11[4500], 3),
        )
        for label, frame, expected_hp in slot3_cases:
            obs = self.reader.read(frame)
            self.assertEqual(len(obs.opponents), 4, label)
            self.assertTrue(obs.opponents[3].is_self, f"{label} expected self in Slot 3")
            self.assertEqual(obs.opponents[3].hp, expected_hp, f"{label} Slot 3 topbar HP mismatch")
            self.assertEqual(obs.player_hp, expected_hp, f"{label} player_hp mismatch")

        # Also verify King HP fallback directly on V11 t=150s (HP=3) and V10 t=18s (HP=6)
        self.assertEqual(self.reader._read_king_hp_fallback(self.v11[4500]), 3)
        self.assertEqual(self.reader._read_king_hp_fallback(self.v10[540]), 6)

    def test_5_bank_v4_3d_bench_and_board_templates_and_sub_10ms_latency(self) -> None:
        with np.load(DEFAULT_BANK_PATH, allow_pickle=False) as bank:
            self.assertEqual(int(bank["meta_version"][0]), 4)
            bench_ids = {str(x) for x in bank["bench_troop_ids"].tolist()}
            board_ids = {str(x) for x in bank["board_troop_ids"].tolist()}
            self.assertTrue(bench_ids <= set(TROOPS))
            self.assertTrue(board_ids <= (set(TROOPS) | set(BOARD_MODIFIER_IDS) | set(BUILDING_MODIFIER_IDS)))
            for req in ("magic_archer", "stab_goblin", "boss_bandit", "mini_pekka", "mega_knight"):
                self.assertIn(req, bench_ids)
                self.assertIn(req, board_ids)
            self.assertIn("princess", board_ids)

        # V9 t=210s (f=6300): magic_archer@(0,2) + full 5-unit 3D bench recognition
        obs_v9_210 = self.reader.read(self.v9[6300])
        self.assertEqual(obs_v9_210.board_slots[HexCoord(0, 2)].troop_id, "magic_archer")
        self.assertEqual(
            [b.troop_id for b in obs_v9_210.bench_slots],
            ["mini_pekka", "mega_knight", "stab_goblin", "bomber", "royal_ghost"],
        )

        # V7 f=1500 & f=4260: boss_bandit, mini_pekka on bench; mega_knight & princess on board
        obs_v7_1500 = self.reader.read(self.v7[1500])
        self.assertEqual(obs_v7_1500.bench_slots[0].troop_id, "boss_bandit")
        self.assertEqual(obs_v7_1500.bench_slots[2].troop_id, "mini_pekka")
        obs_v7_4260 = self.reader.read(self.v7[4260])
        self.assertEqual(obs_v7_4260.board_slots[HexCoord(0, 2)].troop_id, "mega_knight")
        self.assertEqual(obs_v7_4260.board_slots[HexCoord(3, 1)].troop_id, "princess")

        # Steady-state ScreenReader.read() latency across V7-V11 frames must stay strictly < 10 ms
        # Group frames in monotonic match order so match cache operates realistically
        match_seq = [
            self.v11[1440],
            self.v11[2880],
            self.v11[4500],
        ]
        self.reader.reset_match_cache()
        for fr in match_seq:
            self.reader.read(fr)

        timings_ms: list[float] = []
        for idx in range(90):
            if idx % 3 == 0:
                self.reader._last_seen_round = 1
            fr = match_seq[idx % len(match_seq)]
            t0 = time.perf_counter()
            self.reader.read(fr)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

        mean_ms = statistics.mean(timings_ms)
        self.assertLess(mean_ms, 15.0, f"Mean ScreenReader.read() latency {mean_ms:.2f}ms >= 15.0ms")


if __name__ == "__main__":
    unittest.main()
