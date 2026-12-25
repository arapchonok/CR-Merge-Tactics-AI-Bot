"""Bench<->board drops land late (recordings): never retry a swap that is still animating."""
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from contracts import (ActionKind, BotAction, HexCoord, MatchShadowState, OwnedUnit, ScreenMode,
                       ScreenObservation, SlotReading)
from mt_bot import MergeTacticsBot
from mt_state import ShadowStateTracker

HEX = HexCoord(3, 4)
BOUNDS = (0, 0, 608, 1094)


def obs(board_tid, bench_tid, board_stars=1, bench_stars=1):
    return ScreenObservation(
        mode=ScreenMode.DEPLOY, round_number=2, team_cap=3, team_deployed=3, time_left=20,
        player_hp=6, elixir=0,
        board_slots={HexCoord(0, 2): SlotReading(True, 1, "knight"),
                     HexCoord(3, 1): SlotReading(True, 1, "dart_goblin"),
                     HEX: SlotReading(True, board_stars, board_tid)},
        bench_slots=(SlotReading(True, bench_stars, bench_tid),) + (SlotReading(),) * 4)


class Clock:
    def __init__(self):
        self.t = 100.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += max(0.0, float(s))


def make_bot(reads):
    tr = ShadowStateTracker(ruler="dagger_duchess")
    tr.state = MatchShadowState(
        ruler="dagger_duchess", round_number=2, team_cap=3, player_hp=6,
        board={HexCoord(0, 2): OwnedUnit("knight"), HexCoord(3, 1): OwnedUnit("dart_goblin"),
               HEX: OwnedUnit("archer")})
    tr.state.bench[0] = OwnedUnit("golden_knight")
    window, layout, reader = Mock(), Mock(), Mock()
    window.capture.return_value = (np.ones((2, 2, 3), dtype=np.uint8), BOUNDS)
    reader.read.side_effect = list(reads)
    layout.bench_slot_centers = [(0.2 + 0.1 * i, 0.8) for i in range(5)]
    layout.hex_center.return_value = (0.7, 0.7)
    clock = Clock()
    bot = MergeTacticsBot(window=window, tracker=tr, reader=reader, layout=layout,
                          sleep_fn=clock.sleep, time_fn=clock.time)
    return bot, tr, window, reader, clock


SWAP = BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=HEX, reason="Swapping stronger golden_knight")


class DragSettleTests(unittest.TestCase):
    def run_swap(self, bot, before):
        with patch.object(bot, "_live_board_reader", return_value=True):
            return bot.execute_action(SWAP, BOUNDS, before)

    def test_late_swap_is_confirmed_not_retried(self):
        before = obs("archer", "golden_knight")
        bot, tr, window, _, _ = make_bot([before, before, obs("golden_knight", "archer")])
        self.assertTrue(self.run_swap(bot, before))
        window.drag.assert_called_once()
        self.assertEqual(tr.state.board[HEX].troop_id, "golden_knight")
        self.assertEqual(tr.state.bench[0].troop_id, "archer")

    def test_animating_swap_is_committed(self):
        before = obs("archer", "golden_knight")
        flash = obs(None, None)
        bot, tr, window, _, _ = make_bot([flash] * 4)
        self.assertTrue(self.run_swap(bot, before))
        self.assertEqual(tr.state.board[HEX].troop_id, "golden_knight")
        self.assertEqual(bot._last_drag_outcome, "uncertain")

    def test_visibly_failed_swap_is_not_committed(self):
        before = obs("archer", "golden_knight")
        bot, tr, window, _, clock = make_bot([before] * 4)
        self.assertFalse(self.run_swap(bot, before))
        self.assertEqual(bot._last_drag_outcome, "failed")
        self.assertEqual(tr.state.board[HEX].troop_id, "archer")
        self.assertGreater(bot._drag_settle_until, clock.t)

    def test_retry_after_late_landing_resyncs_instead_of_swapping_back(self):
        before = obs("archer", "golden_knight")
        landed = obs("golden_knight", "archer")
        # 4 unchanged reads -> "failed"; then the drop lands before the retry.
        bot, tr, window, reader, _ = make_bot([before] * 4 + [landed])
        self.assertFalse(self.run_swap(bot, before))
        self.assertFalse(self.run_swap(bot, before))
        window.drag.assert_called_once()
        self.assertEqual(bot._last_drag_outcome, "resync")

    def test_drag_waits_for_bought_unit_to_arrive(self):
        before = obs("archer", "golden_knight")
        landed = obs("golden_knight", "archer")
        bot, tr, window, reader, clock = make_bot([before, landed])
        bot._last_buy_exec_ts = clock.t - 0.1
        drag_times = []
        window.drag.side_effect = lambda *a, **k: drag_times.append(clock.t)
        self.assertTrue(self.run_swap(bot, before))
        self.assertGreaterEqual(drag_times[0], bot._last_buy_exec_ts + bot.DRAG_SETTLE_AFTER_BUY_S - 1e-9)

    def test_deploy_into_empty_hex_unchanged_occupancy_fails(self):
        empty_hex = HexCoord(3, 0)
        act = BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=empty_hex)
        before = replace(obs("archer", "unknown"), team_deployed=2)
        bot, tr, window, _, _ = make_bot([before] * 4)
        with patch.object(bot, "_live_board_reader", return_value=True):
            self.assertFalse(bot.execute_action(act, BOUNDS, before))
        self.assertEqual(bot._last_drag_outcome, "failed")


SRC = HexCoord(3, 1)
MOVE = BotAction(ActionKind.MOVE_ON_BOARD, source_hex=SRC, target_hex=HEX, reason="Duchess formation")


def board(at_src, at_hex):
    o = obs("archer", "golden_knight")
    cells = dict(o.board_slots)
    cells[SRC], cells[HEX] = at_src, at_hex
    return replace(o, board_slots=cells)


BEFORE = board(SlotReading(True, 1, "dart_goblin"), SlotReading(True, 1, "archer"))
LANDED = board(SlotReading(True, 1, "archer"), SlotReading(True, 1, "dart_goblin"))
FLYING = board(SlotReading(True, 1, None), SlotReading(True, 1, None))


class BoardMoveSettleTests(unittest.TestCase):
    """recordings: board moves were judged 0.04 s after the drag (35/89 'unknown') and the next
    move was decided on a frame where the previous one was still landing."""

    def run_move(self, bot, before, action=MOVE):
        with patch.object(bot, "_live_board_reader", return_value=True):
            return bot.execute_action(action, BOUNDS, before)

    def test_move_confirmed_once_it_lands(self):
        bot, tr, window, _, clock = make_bot([FLYING, LANDED])
        self.assertTrue(self.run_move(bot, BEFORE))
        window.drag.assert_called_once()
        self.assertEqual(bot._last_drag_outcome, "ok")
        self.assertLessEqual(bot._drag_settle_until, clock.t)
        self.assertEqual(tr.state.board[HEX].troop_id, "dart_goblin")

    def test_unreadable_move_is_committed_and_settles(self):
        bot, tr, window, _, clock = make_bot([FLYING] * 4)
        self.assertTrue(self.run_move(bot, BEFORE))
        self.assertEqual(bot._last_drag_outcome, "uncertain")
        self.assertEqual(tr.state.board[HEX].troop_id, "dart_goblin")
        self.assertGreater(bot._drag_settle_until, clock.t)

    def test_next_move_resyncs_when_the_last_one_landed_late(self):
        # The next decision was made on BEFORE (stale); the late landing changes both cells.
        bot, tr, window, _, _ = make_bot([FLYING] * 4 + [LANDED])
        self.assertTrue(self.run_move(bot, BEFORE))
        self.assertFalse(self.run_move(bot, BEFORE))
        window.drag.assert_called_once()
        self.assertEqual(tr.state.board[HEX].troop_id, "dart_goblin")

    def test_next_move_proceeds_when_its_cells_are_unchanged(self):
        other = BotAction(ActionKind.MOVE_ON_BOARD, source_hex=HexCoord(0, 2), target_hex=HexCoord(0, 3))
        bot, tr, window, _, _ = make_bot([FLYING] * 4 + [LANDED] * 5)
        self.assertTrue(self.run_move(bot, BEFORE))
        self.assertTrue(self.run_move(bot, LANDED, other))
        self.assertEqual(window.drag.call_count, 2)


FRAMES = Path(__file__).resolve().parents[1] / "runs/flight_recorder/session_rec15/frames"


@unittest.skipUnless((FRAMES / "f0102_m0_r4_deploy.jpg").is_file(), "Local replay missing")
class SelfHpOneTests(unittest.TestCase):
    def test_self_one_hp_under_cyan_glow(self):
        import cv2
        from mt_vision import ScreenReader
        reader = ScreenReader()
        for name in ("f0102_m0_r4_deploy.jpg", "f0107_m0_r4_deploy.jpg", "f0121_m0_r4_deploy.jpg"):
            rgb = cv2.cvtColor(cv2.imread(str(FRAMES / name)), cv2.COLOR_BGR2RGB)
            self.assertEqual(reader.read(rgb).player_hp, 1, name)
        rgb = cv2.cvtColor(cv2.imread(str(FRAMES / "f0060_m0_r3_deploy.jpg")), cv2.COLOR_BGR2RGB)
        self.assertEqual(reader.read(rgb).player_hp, 3)


if __name__ == "__main__":
    unittest.main()
