"""Frame-based vision regression tests for BATTLE bench-full banner and arena orb filters."""
from pathlib import Path
import unittest

import cv2

from contracts import ScreenMode
from mt_vision import ScreenReader


RECORDINGS = Path(__file__).resolve().parents[1] / "runs" / "flight_recorder"


class VisionBannerAndOrbTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = ScreenReader()

    def recorded_frame(self, session: str, number: int):
        frames = RECORDINGS / session / "frames"
        if not frames.is_dir():
            self.skipTest(f"local {session} required")
        (path,) = frames.glob(f"f{number:04d}_*.jpg")
        return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)

    def test_battle_bench_full_banner_positives(self) -> None:
        cases = (
            ("session_rec26", 673),
            ("session_rec26", 663),
            ("session_rec26", 659),
            ("session_rec26", 205),
            ("session_rec22", 283),
            ("session_rec22", 2279),
        )
        for session, number in cases:
            with self.subTest(session=session, frame=number):
                obs = self.reader.read(self.recorded_frame(session, number))
                self.assertEqual(obs.mode, ScreenMode.BATTLE)
                self.assertTrue(obs.bench_full_banner)

    def test_battle_bench_full_banner_negatives_on_normal_combat(self) -> None:
        # Normal BATTLE frames including dense HP bars, star badges, spells, and "Start!" banners.
        cases = (
            ("session_rec26", 276),
            ("session_rec26", 386),
            ("session_rec25", 152),
            ("session_rec25", 210),
            ("session_rec25", 273),
            ("session_rec25", 633),
            ("session_rec25", 683),
            ("session_rec24", 211),
            ("session_rec24", 859),
            ("session_rec24", 1249),
            ("session_rec24", 1918),
            ("session_rec24", 2035),
            ("session_rec22", 109),
            ("session_rec22", 147),
            ("session_rec22", 359),
            ("session_rec22", 1146),
            ("session_rec22", 4108),
            ("session_rec22", 4202),
        )
        for session, number in cases:
            with self.subTest(session=session, frame=number):
                obs = self.reader.read(self.recorded_frame(session, number))
                self.assertEqual(obs.mode, ScreenMode.BATTLE)
                self.assertFalse(obs.bench_full_banner)

    def test_false_blue_and_purple_orbs_rejected(self) -> None:
        # DEPLOY unit glows (one tap opened Dart Goblin popup) and BATTLE trails/humanoid
        false_blue = (
            ("session_rec23", 228),
            ("session_rec23", 2616),
            ("session_rec22", 4981),
            ("session_rec22", 4525),
            ("session_rec22", 4206),
            ("session_rec26", 540),
            ("session_rec26", 544),
        )
        for session, number in false_blue:
            with self.subTest(false_blue=(session, number)):
                obs = self.reader.read(self.recorded_frame(session, number))
                self.assertEqual([o for o in obs.arena_orbs if o.color == "blue"], [])

        # BATTLE Ghost / PEKKA / purple aura false positives
        false_purple = (
            ("session_rec26", 663),
            ("session_rec26", 660),
            ("session_rec26", 527),
            ("session_rec22", 288),
            ("session_rec22", 231),
            ("session_rec22", 3197),
            ("session_rec23", 873),
            ("session_rec23", 1971),
            ("session_rec24", 247),
        )
        for session, number in false_purple:
            with self.subTest(false_purple=(session, number)):
                obs = self.reader.read(self.recorded_frame(session, number))
                self.assertEqual([o for o in obs.arena_orbs if o.color == "purple"], [])

    def test_real_orbs_preserved_and_occluded_green_recovered(self) -> None:
        # Genuine blue, purple, green, and gold orbs preserved
        expected = (
            ("session_rec22", 25, "blue"),
            ("session_rec22", 30, "blue"),
            ("session_rec22", 970, "blue"),
            ("session_rec22", 1773, "blue"),
            ("session_rec22", 4243, "blue"),
            ("session_rec22", 1335, "purple"),
            ("session_rec22", 1342, "purple"),
            ("session_rec22", 1487, "purple"),
            ("session_rec22", 3627, "purple"),
            ("session_rec22", 2511, "green"),
            ("session_rec22", 2515, "green"),
            ("session_rec22", 2521, "green"),
            ("session_rec22", 152, "gold"),
            ("session_rec22", 176, "gold"),
            ("session_rec22", 190, "gold"),
            ("session_rec22", 192, "gold"),
            # Partially HP-bar-occluded green orbs (radius_px ~ 18.1..19.8) recovered cleanly
            ("session_rec26", 661, "green"),
            ("session_rec26", 663, "green"),
            ("session_rec26", 673, "green"),
            ("session_rec26", 682, "green"),
        )
        for session, number, color in expected:
            with self.subTest(session=session, frame=number, color=color):
                obs = self.reader.read(self.recorded_frame(session, number))
                self.assertIn(color, [o.color for o in obs.arena_orbs], f"got {obs.arena_orbs}")


if __name__ == "__main__":
    unittest.main()
