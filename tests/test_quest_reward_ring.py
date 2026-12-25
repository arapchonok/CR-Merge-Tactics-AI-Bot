"""Quest reward detection when a previously chosen blue item overlaps the crop."""
from pathlib import Path
import unittest

import cv2
import numpy as np

from contracts import ScreenMode
from mt_layout import CLIENT_HEIGHT, CLIENT_WIDTH
from mt_vision import ScreenReader


RECORDINGS = Path(__file__).resolve().parents[1] / "runs" / "flight_recorder"


class QuestRingTests(unittest.TestCase):
    def setUp(self):
        self.reader = ScreenReader()

    def test_blue_reward_tile_and_gold_arc(self):
        frame = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        ring = self.reader._slice(frame, self.reader._r_quest_claim_ring)
        h, w = ring.shape[:2]
        cyan, gold, amber_elixir = (0, 159, 230), (255, 220, 20), (255, 185, 20)
        ring[:h // 2, :w // 2] = cyan
        # A gold glint on one side and a blue ring are both insufficient.
        ring[h // 2:, :w // 2] = gold
        self.assertFalse(self.reader._detect_quest_claim_ready(frame))
        ring[h // 2:, w // 2:] = cyan
        self.assertFalse(self.reader._detect_quest_claim_ready(frame))
        ring[h // 2:, w // 2:] = gold
        self.assertTrue(self.reader._detect_quest_claim_ready(frame))
        ring[h // 2:] = cyan
        self.assertFalse(self.reader._detect_quest_claim_ready(frame))
        # Amber-orange "+1" elixir droplet hue (H <= 23) must not pass.
        ring[:, :] = 0
        ring[h // 2:] = amber_elixir
        self.assertFalse(self.reader._detect_quest_claim_ready(frame))
        # Solid gold/orange loading or Lucky Drop screen (>90% gold) must not pass.
        ring[:, :] = gold
        self.assertFalse(self.reader._detect_quest_claim_ready(frame))

    def recorded_frame(self, session, number):
        frames = RECORDINGS / session / "frames"
        if not frames.is_dir():
            self.skipTest(f"local {session} required")
        (path,) = frames.glob(f"f{number:04d}_*.jpg")
        return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)

    def test_second_reward_between_battle_and_manual_open(self):
        # The gold arc starts at the end of round 2. Scouting and a white
        # flash hide it briefly. The modal and the claimed blue ring must
        # never ask the executor to tap again.
        session = "session_rec25"
        for number in range(336, 363):
            with self.subTest(frame=number):
                frame = self.recorded_frame(session, number)
                obs = self.reader.read(frame)
                visible = 342 <= number <= 358 and number not in (349, 351)
                if number != 359:
                    self.assertEqual(self.reader._detect_quest_claim_ready(frame), visible)
                if number in (342, 346, 358):
                    self.assertTrue(obs.quest_claim_ready)
                if number == 359:
                    self.assertEqual(obs.mode, ScreenMode.QUEST_CHOICE)
                self.assertEqual(obs.quest_claim_ready,
                                 visible and obs.mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE))

    def test_previous_evening_second_and_third_rewards(self):
        session = "session_rec24"
        positives = (
            list(range(669, 675))
            + [676, 677]
            + list(range(681, 689))
            + list(range(763, 771))
            + [772]
            + list(range(774, 780))
        )
        negatives = (
            list(range(655, 669))
            + [675, 678, 679, 680, 690, 691, 692, 771, 773, 781, 782]
            + [369, 370, 371]  # orange Lucky Drop screens
        )
        for number in positives:
            with self.subTest(session=session, pos=number):
                frame = self.recorded_frame(session, number)
                self.assertTrue(self.reader.read(frame).quest_claim_ready)
        for number in negatives:
            with self.subTest(session=session, neg=number):
                frame = self.recorded_frame(session, number)
                self.assertFalse(self.reader.read(frame).quest_claim_ready)

    def test_session_quest_ring_regression(self):
        # Regression check on known second-reward frames; f2255 is scouting and
        # f2258 is a white flash occluding the badge.
        session = "session_rec23"
        positives = [n for n in range(2248, 2271) if n not in (2255, 2258)]
        negatives = list(range(2242, 2248)) + [2255, 2258, 2272]
        for number in positives:
            with self.subTest(session=session, pos=number):
                frame = self.recorded_frame(session, number)
                self.assertTrue(self.reader.read(frame).quest_claim_ready)
        for number in negatives:
            with self.subTest(session=session, neg=number):
                frame = self.recorded_frame(session, number)
                self.assertFalse(self.reader.read(frame).quest_claim_ready)

    def test_loading_screens_and_elixir_popup_rejected(self):
        session = "session_rec22"
        # Orange loading / connection-lost / Lucky Drop screens (f5403-f5417)
        for number in range(5403, 5418):
            with self.subTest(loading=number):
                frame = self.recorded_frame(session, number)
                obs = self.reader.read(frame)
                self.assertFalse(obs.quest_claim_ready)
                self.assertFalse(self.reader._detect_quest_claim_ready(frame))
        # Amber "+1" elixir droplet popups directly over an unready cyan quest ring
        for number in (532, 2092, 2093):
            with self.subTest(elixir_pop=number):
                frame = self.recorded_frame(session, number)
                obs = self.reader.read(frame)
                self.assertFalse(obs.quest_claim_ready)
                self.assertFalse(self.reader._detect_quest_claim_ready(frame))


if __name__ == "__main__":
    unittest.main()
