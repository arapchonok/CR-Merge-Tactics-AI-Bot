import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from contracts import (ActionKind, BotAction, OpponentSlotReading, ScreenMode,
                       ScreenObservation)
from mt_bot import MergeTacticsBot
from mt_layout import DEFAULT_LAYOUT
from mt_state import ShadowStateTracker
from tools.duchess import audit


class AuditTests(unittest.TestCase):
    def report(self, *rows):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            events = [dict({"match_generation": 0, "round": 7}, **row) for row in rows]
            (path / "telemetry.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in events), encoding="utf-8")
            return audit(path)

    def test_idle_while_scouting_is_visible_without_counting_a_purchase_or_manual_pause(self):
        idle = dict(event="wait", elixir=9, mono_ts=10, screen_flags=dict(time_left=40,
                    raw_shop=["witch", "stab_goblin", "mega_knight"]))
        start = dict(event="keyframe", category="battle_start", mono_ts=53.81)
        scout = dict(event="action", action="scout_opponent")
        report = self.report(idle, scout, start)
        self.assertEqual(report["waits_until_battle"][0]["seconds"], 43.81)
        self.assertEqual(report["generations_without_end"], [0])
        for interruption in (dict(event="manual_input"), dict(event="action", action="buy_shop"),
                             dict(idle, elixir=0), dict(idle, manual=True)):
            self.assertFalse(self.report(idle, scout, interruption, start)["waits_until_battle"])
        self.assertFalse(self.report(idle, dict(start, round=8))["waits_until_battle"])

    def test_unknown_slot_and_empty_board_cannot_count_as_fresh_identified_scouts(self):
        scout = dict(event="keyframe", category="scout_enemy_item", mono_ts=1,
                     scouted_board={"0,0": {"troop_id": "knight"}})
        start = dict(event="keyframe", category="battle_start", mono_ts=2)
        report = self.report(
            scout, start, dict(scout, opponent_slot=2, scouted_board={}),
            dict(scout, opponent_slot=1, scouted_board={"0,0": {"troop_id": None}}),
            dict(start, next_opponent_slot=1), dict(start, next_opponent_slot=2))
        self.assertEqual(report["scouts"], dict(frames=3, cells=2, missing_ids=1,
                                                frames_without_missing_ids=1))
        self.assertEqual(report["scout_ages_s"], [1])

    def test_manual_control_and_later_resync_are_distinct(self):
        report = self.report(dict(event="manual_input", status="interrupted"),
                             dict(event="match_end", place=1),
                             dict(event="manual_input", status="resynced", match_generation=1),
                             dict(event="match_end", place=3, match_generation=1))
        self.assertEqual(report["assisted_generations"], [0])
        self.assertEqual(report["resync_only_generations"], [1])
        self.assertEqual(report["unassisted_candidates"], [3])

    def test_wait_records_snapshot_of_the_pool(self):
        tracker = ShadowStateTracker("dagger_duchess")
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, team_cap=3,
                                opponents=(OpponentSlotReading(0, is_self=True),
                                           OpponentSlotReading(1, popup_troop_id="giant", popup_stars=2)))
        tracker.reconcile(obs)
        recorder = Mock()
        bot = MergeTacticsBot(Mock(), Mock(), Mock(), tracker, DEFAULT_LAYOUT, flight_recorder=recorder)
        bot._record_flight_step(None, obs, BotAction(ActionKind.WAIT), False, 1.0)
        tracker.state.opponent_slot_holdings[1]["giant"] = 4
        wait = next(call.args[0] for call in recorder.record_event.call_args_list if call.args[0]["event"] == "wait")
        self.assertEqual(wait["self_slot"], 0)
        self.assertEqual(wait["opponent_slot_holdings"], {1: {"giant": 2}})
