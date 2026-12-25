"""Pandora's Bench B4 loader (recordings: 7 of 9 loads were "drop not confirmed")."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from contracts import (ActionKind, BotAction, HexCoord, MatchShadowState, OwnedUnit, ScreenMode,
                       ScreenObservation, SlotReading)
from mt_bot import MergeTacticsBot
from mt_state import ShadowStateTracker

BOUNDS = (0, 0, 608, 1094)
WAIT = BotAction(ActionKind.WAIT, "No beneficial action needed")


def obs(bench):
    """bench: list of (troop_id, stars) or None for the five slots."""
    slots = tuple(SlotReading(True, b[1], b[0]) if b else SlotReading() for b in bench)
    return ScreenObservation(
        mode=ScreenMode.DEPLOY, round_number=3, team_cap=4, team_deployed=4, time_left=20,
        player_hp=7, elixir=1, bench_slots=slots,
        board_slots={HexCoord(0, 2): SlotReading(True, 1, "mega_knight")})


class Clock:
    def __init__(self):
        self.t = 100.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += max(0.0, float(s))


def make_bot(tracked_bench, reads):
    tr = ShadowStateTracker(ruler="dagger_duchess")
    tr.state = MatchShadowState(ruler="dagger_duchess", round_number=3, team_cap=4, player_hp=7,
                                board={HexCoord(0, 2): OwnedUnit("mega_knight")},
                                arena_modifier="pandoras_bench")
    for i, u in enumerate(tracked_bench):
        tr.state.bench[i] = u
    window, layout, reader = Mock(), Mock(), Mock()
    window.capture.return_value = (np.ones((2, 2, 3), dtype=np.uint8), BOUNDS)
    reader.read.side_effect = list(reads)
    layout.bench_slot_centers = [(0.2 + 0.1 * i, 0.8) for i in range(5)]
    clock = Clock()
    bot = MergeTacticsBot(window=window, tracker=tr, reader=reader, layout=layout,
                          sleep_fn=clock.sleep, time_fn=clock.time)
    return bot, tr, window, clock


def load(bot, o):
    with patch.object(bot, "_live_board_reader", return_value=True), \
            patch.object(bot, "_record_flight_step"):
        return bot._maybe_load_b4(None, o, WAIT, BOUNDS, 3, bot._time())


class PandoraLoaderTests(unittest.TestCase):
    def test_phantom_source_is_never_dragged(self):
        # M13 R1: the tracker held "unknown" in B1 while the bench was empty on screen.
        bot, tr, window, _ = make_bot([None, OwnedUnit("spear_goblin")], [])
        self.assertIsNone(load(bot, obs([None] * 5)))
        window.drag.assert_not_called()

    def test_waits_for_a_bought_unit_to_land(self):
        # M11 R1: the drag left 0.1 s after buying Firecracker, before it reached B0.
        seen = obs([("spear_goblin", 1), None, None, None, None])
        loaded = obs([None, None, None, None, ("spear_goblin", 1)])
        bot, tr, window, clock = make_bot([OwnedUnit("spear_goblin")], [seen, loaded])
        bot._last_buy_exec_ts = clock.t - 0.1
        drag_at = []
        window.drag.side_effect = lambda *a, **k: drag_at.append(clock.t)
        res = load(bot, seen)
        self.assertIsNotNone(res)
        self.assertGreaterEqual(drag_at[0], bot._last_buy_exec_ts + bot.DRAG_SETTLE_AFTER_BUY_S - 1e-9)
        self.assertEqual(tr.state.bench[4].troop_id, "spear_goblin")
        self.assertIsNone(tr.state.bench[0])

    def test_late_drop_is_confirmed_and_a_failed_one_retried_once(self):
        seen = obs([("spear_goblin", 1), None, None, None, None])
        loaded = obs([None, None, None, None, ("spear_goblin", 1)])
        # Lands on the 2nd check (~0.55 s after the drop): confirmed, no second drag.
        bot, tr, window, _ = make_bot([OwnedUnit("spear_goblin")], [seen, loaded])
        res = load(bot, seen)
        self.assertNotIn("not confirmed", res[1].reason)
        window.drag.assert_called_once()
        # Never lands: two tries this round, then it stops.
        bot, tr, window, clock = make_bot([OwnedUnit("spear_goblin")], [seen] * 20)
        for _ in range(3):
            clock.t += 2.0
            load(bot, seen)
        self.assertEqual(window.drag.call_count, 2)
        self.assertEqual(tr.state.bench[0].troop_id, "spear_goblin")

    def test_unread_units_and_board_copies_stay(self):
        seen = obs([("knight", 1), (None, 2), None, None, None])
        bot, tr, window, _ = make_bot([OwnedUnit("mega_knight"), OwnedUnit("unknown", 2)], [])
        self.assertIsNone(load(bot, seen))
        window.drag.assert_not_called()


if __name__ == "__main__":
    unittest.main()
