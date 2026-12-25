"""Our HP per round from keyframes (tools/hp_frames) and the tracker's misread latch (Dec 15)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from contracts import ScreenMode, ScreenObservation
from mt_state import HP_DROP_READS, HP_RISE_READS, ShadowStateTracker
from tools import hp_frames


def _reads(match, rnd, deploy, battle):
    out, n = [], rnd * 100
    for hp in deploy:
        out.append([n, match, rnd, "deploy", hp]); n += 1
    for hp in battle:
        out.append([n, match, rnd, "battle", hp]); n += 1
    return out


class TestSettledHp(unittest.TestCase):
    def test_round_hp_is_the_dominant_read_and_the_drop_is_the_loss(self) -> None:
        reads = (_reads(2, 4, [8, 8, 8, 8], [8, 8, 8, 8])
                 # the round-5 opening shows the animating bar; its last battle frame the new drop
                 + _reads(2, 5, [4, 8, 8, 8], [8, 8, 8, 3])
                 + _reads(2, 6, [3, 3, 3, 3], [3, 3, 3]))
        hp = hp_frames.settled_hp(reads)
        self.assertEqual((hp[(2, 4)], hp[(2, 5)], hp[(2, 6)]), (8, 8, 3))
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / hp_frames.CACHE_NAME).write_text(
                json.dumps({"version": hp_frames.CACHE_VERSION, "reads": reads}), encoding="utf-8")
            fix = hp_frames.verified_transitions(d, allow_read=False)
        self.assertEqual(fix, {(2, 4): (8, 8), (2, 5): (8, 3)})
        # the tracker had logged 8 -> 4 and 4 -> 3: both rounds are corrected
        self.assertEqual(hp_frames.corrected(fix, 2, 4, 8, 4), (8, 8, True))
        self.assertEqual(hp_frames.corrected(fix, "2", "5", 4, 3), (8, 3, True))
        self.assertEqual(hp_frames.corrected(fix, 2, 5, 8, 3), (8, 3, False))
        self.assertEqual(hp_frames.corrected(fix, 2, 9, 7, 7), (7, 7, False))

    def test_split_or_rising_reads_are_not_verified(self) -> None:
        reads = (_reads(0, 1, [10, 10], [10, 1, 1, 1])  # "10" clipped to "1" mid-round
                 + _reads(0, 2, [10, 10, 10], [10, 10]))
        hp = hp_frames.settled_hp(reads)
        self.assertNotIn((0, 1), hp)  # no dominant value
        self.assertEqual(hp[(0, 2)], 10)
        reads = _reads(0, 1, [6, 6, 6], [6, 6]) + _reads(0, 2, [9, 9, 9], [9, 9])
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / hp_frames.CACHE_NAME).write_text(
                json.dumps({"version": hp_frames.CACHE_VERSION, "reads": reads}), encoding="utf-8")
            self.assertEqual(hp_frames.verified_transitions(d, allow_read=False), {})


class TestTrackerHpLatch(unittest.TestCase):
    def _tracker(self, hp: int) -> ShadowStateTracker:
        t = ShadowStateTracker(ruler="dagger_duchess")
        t.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=5, player_hp=hp, team_cap=6), force=True)
        return t

    def test_lone_misread_never_latches(self) -> None:
        t = self._tracker(8)
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=5, player_hp=8, team_cap=6)
        t.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=5, player_hp=4, team_cap=6))
        self.assertEqual(t.state.player_hp, 8)
        t.reconcile(obs)
        for _ in range(HP_DROP_READS):
            t.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=5, player_hp=4, team_cap=6))
            t.reconcile(obs)
        self.assertEqual(t.state.player_hp, 8)

    def test_latched_low_hp_recovers_through_scouting_and_unread_frames(self) -> None:
        t = self._tracker(8)
        t.state.player_hp = 4  # e.g. latched by an older build
        good = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=5, player_hp=8, team_cap=6)
        for i in range(HP_RISE_READS):
            t.reconcile(good)
            if i + 1 < HP_RISE_READS:
                self.assertEqual(t.state.player_hp, 4)
            t.reconcile(ScreenObservation(mode=ScreenMode.SCOUTING, round_number=5, player_hp=8))
            t.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=5, player_hp=None, team_cap=6))
        self.assertEqual(t.state.player_hp, 8)


if __name__ == "__main__":
    unittest.main()
