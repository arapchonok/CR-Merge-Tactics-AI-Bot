"""E2E Tests for F8 (ShadowStateTracker), F9 (MergeTacticsBot & CLI), Tier 3 & Tier 4."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_E2E_DIR = Path(__file__).resolve().parent
_TESTS_DIR = _E2E_DIR.parent
_PROJECT_ROOT = _TESTS_DIR.parent
for _p in (str(_PROJECT_ROOT), str(_TESTS_DIR), str(_E2E_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from e2e import helpers
except ImportError:
    import helpers

from contracts import (  # noqa: E402
    ActionKind,
    BotAction,
    HexCoord,
    OwnedUnit,
    QuestOption,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
from tests.recordings import needs_recordings


class _ScriptedReader:
    """Deterministic ScreenReader test double returning a pre-scripted sequence."""

    def __init__(self, observations: list[ScreenObservation]) -> None:
        self._obs = list(observations)
        self._idx = 0
        self.calls = 0

    def read(self, _frame) -> ScreenObservation:
        self.calls += 1
        obs = self._obs[min(self._idx, len(self._obs) - 1)]
        if self._idx < len(self._obs) - 1:
            self._idx += 1
        return obs


class _ScriptedBrain:
    """Deterministic RoyaleKingBrain test double returning a pre-scripted action sequence."""

    def __init__(self, actions: list[BotAction]) -> None:
        self._actions = list(actions)
        self._idx = 0
        self.calls = 0

    def choose_action(self, _obs: ScreenObservation, _state) -> BotAction:
        self.calls += 1
        act = self._actions[min(self._idx, len(self._actions) - 1)]
        if self._idx < len(self._actions) - 1:
            self._idx += 1
        return act


def _extract_audit_records(payload) -> list[dict]:
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        for key in ("frames", "records", "timeline", "steps", "entries", "events"):
            val = payload.get(key)
            if isinstance(val, list):
                return [r for r in val if isinstance(r, dict)]
    return []


def _record_obs(rec: dict) -> dict:
    for key in ("observation", "obs", "screen"):
        if isinstance(rec.get(key), dict):
            return rec[key]
    return rec


def _record_action(rec: dict) -> dict:
    for key in ("action", "bot_action", "decision"):
        if isinstance(rec.get(key), dict):
            return rec[key]
    return {}


class TestF8StateTrackerTier1(unittest.TestCase):
    def test_T1_F8_01_cascade_merge_1_to_4_stars_bench_and_board(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")

        # Put 1★ knight on board with an item, then buy 1★ -> merges to 2★ on board preserving item
        tracker.state.board[HexCoord(0, 2)] = OwnedUnit("knight", 1, item_id="maidens_shield")
        obs_buy = helpers.make_obs(
            shop=helpers.make_shop([ShopOffer(0, "knight", 2, affordable=True)]),
        )
        tracker.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=0), obs_buy)
        self.assertEqual(tracker.state.board[HexCoord(0, 2)].stars, 2)
        self.assertEqual(tracker.state.board[HexCoord(0, 2)].item_id, "maidens_shield")
        self.assertTrue(all(u is None for u in tracker.state.bench))

        # Add 2★ + 1★ on bench, then buy 1★ -> cascades 1★+1★->2★ and 2★+2★->3★ onto board!
        tracker.state.bench[0] = OwnedUnit("knight", 1)
        tracker.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=0), obs_buy)
        self.assertEqual(tracker.state.board[HexCoord(0, 2)].stars, 3)
        self.assertEqual(tracker.state.board[HexCoord(0, 2)].item_id, "maidens_shield")
        self.assertTrue(all(u is None for u in tracker.state.bench))

        # Bench-only cascade up to 4★ (when no board unit exists): buy 8 copies of archer
        tracker2 = ShadowStateTracker()
        tracker2.reset("royale_king")
        # Full team: purchases go to the bench (below cap the game auto-deploys them instead).
        obs_archer = helpers.make_obs(
            team_deployed=2,
            team_cap=2,
            shop=helpers.make_shop([ShopOffer(0, "archer", 2, affordable=True)]),
        )
        for _ in range(8):
            tracker2.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=0), obs_archer)
        archers = [u for u in tracker2.state.bench if u is not None and u.troop_id == "archer"]
        self.assertEqual(len(archers), 1)
        self.assertEqual(archers[0].stars, 4)
        self.assertIsNotNone(tracker2.state.bench[0])
        self.assertEqual(tracker2.state.bench[0].stars, 4)

    def test_T1_F8_02_bench_to_board_deploy_and_swap(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset()
        tracker.state.bench[0] = OwnedUnit("valkyrie", 2, item_id="valkyries_axe")
        obs = helpers.make_obs()

        # Deploy to empty hex
        tracker.record_action(
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=HexCoord(0, 1)),
            obs,
        )
        self.assertIsNone(tracker.state.bench[0])
        self.assertEqual(tracker.state.board[HexCoord(0, 1)].troop_id, "valkyrie")
        self.assertEqual(tracker.state.board[HexCoord(0, 1)].stars, 2)
        self.assertEqual(tracker.state.board[HexCoord(0, 1)].item_id, "valkyries_axe")

        # Swap occupied hex with bench slot 1
        tracker.state.bench[1] = OwnedUnit("mega_knight", 1, item_id="dragon_scale")
        tracker.record_action(
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=1, target_hex=HexCoord(0, 1)),
            obs,
        )
        self.assertEqual(tracker.state.board[HexCoord(0, 1)].troop_id, "mega_knight")
        self.assertEqual(tracker.state.board[HexCoord(0, 1)].item_id, "dragon_scale")
        self.assertIsNotNone(tracker.state.bench[1])
        self.assertEqual(tracker.state.bench[1].troop_id, "valkyrie")
        self.assertEqual(tracker.state.bench[1].stars, 2)
        self.assertEqual(tracker.state.bench[1].item_id, "valkyries_axe")

    def test_T1_F8_03_board_to_bench_and_move_on_board_swap(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset()
        tracker.state.board[HexCoord(0, 0)] = OwnedUnit("knight", 2, item_id="maidens_shield")
        tracker.state.board[HexCoord(3, 4)] = OwnedUnit("archer", 2, item_id="dagger")
        obs = helpers.make_obs()

        tracker.record_action(
            BotAction(ActionKind.MOVE_ON_BOARD, source_hex=HexCoord(0, 0), target_hex=HexCoord(3, 4)),
            obs,
        )
        self.assertEqual(tracker.state.board[HexCoord(3, 4)].troop_id, "knight")
        self.assertEqual(tracker.state.board[HexCoord(3, 4)].item_id, "maidens_shield")
        self.assertEqual(tracker.state.board[HexCoord(0, 0)].troop_id, "archer")
        self.assertEqual(tracker.state.board[HexCoord(0, 0)].item_id, "dagger")

        tracker.record_action(
            BotAction(ActionKind.BOARD_TO_BENCH, source_hex=HexCoord(0, 0), bench_slot=2),
            obs,
        )
        self.assertNotIn(HexCoord(0, 0), tracker.state.board)
        self.assertIsNotNone(tracker.state.bench[2])
        self.assertEqual(tracker.state.bench[2].troop_id, "archer")

    def test_T1_F8_04_equip_item_and_sell_bench_mutations(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset()
        tracker.state.inventory_item_id = "ace_emblem"
        tracker.state.board[HexCoord(3, 0)] = OwnedUnit("archer_queen", 2)
        tracker.state.bench[0] = OwnedUnit("giant", 1)
        obs = helpers.make_obs()

        tracker.record_action(BotAction(ActionKind.EQUIP_ITEM, target_hex=HexCoord(3, 0)), obs)
        self.assertEqual(tracker.state.board[HexCoord(3, 0)].item_id, "ace_emblem")
        self.assertIsNone(tracker.state.inventory_item_id)

        tracker.record_action(BotAction(ActionKind.SELL_BENCH, bench_slot=0), obs)
        self.assertIsNone(tracker.state.bench[0])

    def test_T1_F8_05_reconcile_metadata_and_2frame_slot_debounce(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset()

        # Bench slot 0 starts empty; obs1 & obs2 confirm a 1★ bomber appeared (e.g., from quest)
        obs1 = helpers.make_obs(
            round_number=3,
            player_hp=6,
            team_cap=4,
            inventory_item_id="ace_emblem",
            has_inventory_item=True,
            bench_slots=helpers.make_bench([SlotReading(True, 1, "bomber")]),
        )
        tracker.reconcile(obs1)
        self.assertEqual(tracker.state.round_number, 3)
        self.assertEqual(tracker.state.player_hp, 6)
        self.assertEqual(tracker.state.team_cap, 4)
        self.assertEqual(tracker.state.inventory_item_id, "ace_emblem")
        # Not yet promoted on 1st frame
        self.assertIsNone(tracker.state.bench[0])

        # 2nd consecutive confirming frame synchronizes the slot
        tracker.reconcile(obs1)
        self.assertIsNotNone(tracker.state.bench[0])
        self.assertEqual(tracker.state.bench[0].troop_id, "bomber")
        self.assertEqual(tracker.state.bench[0].stars, 1)


class TestF8StateTrackerTier2(unittest.TestCase):
    def test_T2_F8_01_two_unknown_units_must_not_auto_merge(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset()
        tracker.state.bench[0] = OwnedUnit("unknown", 1)

        obs = helpers.make_obs(shop=helpers.make_shop([ShopOffer(0, "unknown", 2, affordable=True)]))
        tracker.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=0), obs)

        unknowns = [u for u in tracker.state.bench if u is not None and u.troop_id == "unknown"]
        self.assertEqual(len(unknowns), 2)
        self.assertTrue(all(u.stars == 1 for u in unknowns))

    def test_T2_F8_02_reconcile_prefers_visible_team_cap(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset()
        self.assertEqual(tracker.state.team_cap, 2)

        obs = helpers.make_obs(round_number=1, team_cap=5)
        tracker.reconcile(obs)
        self.assertEqual(tracker.state.team_cap, 5)

    def test_T2_F8_03_single_frame_glitch_ignored_by_debounce(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset()
        tracker.state.bench[0] = OwnedUnit("knight", 1)

        glitch_obs = helpers.make_obs(bench_slots=helpers.make_bench([SlotReading(occupied=False)]))
        recover_obs = helpers.make_obs(bench_slots=helpers.make_bench([SlotReading(occupied=True, stars=1, troop_id="knight")]))

        tracker.reconcile(glitch_obs)
        self.assertIsNotNone(tracker.state.bench[0])
        tracker.reconcile(recover_obs)
        self.assertIsNotNone(tracker.state.bench[0])
        self.assertEqual(tracker.state.bench[0].troop_id, "knight")

    def test_T2_F8_04_edge_record_action_payloads_safe_noop(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset()
        obs = helpers.make_obs()

        tracker.record_action(BotAction(ActionKind.SELL_BENCH, bench_slot=0), obs)
        tracker.record_action(BotAction(ActionKind.EQUIP_ITEM, target_hex=HexCoord(0, 0)), obs)
        tracker.record_action(BotAction(ActionKind.MOVE_ON_BOARD, source_hex=HexCoord(0, 0), target_hex=HexCoord(0, 1)), obs)
        tracker.record_action(BotAction(ActionKind.WAIT), obs)
        self.assertEqual(tracker.state.board, {})

    def test_T2_F8_05_cascade_merge_caps_at_4_stars(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset()
        obs = helpers.make_obs(shop=helpers.make_shop([ShopOffer(0, "knight", 2, affordable=True)]))
        for _ in range(10):
            tracker.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=0), obs)
        all_units = list(tracker.state.board.values()) + [u for u in tracker.state.bench if u is not None]
        self.assertTrue(all(1 <= u.stars <= 4 for u in all_units))


class TestF9BotAndCliTier1(unittest.TestCase):
    def test_T1_F9_01_bot_executes_all_tap_actions(self):
        import numpy as np

        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        actions = [
            BotAction(ActionKind.CLOSE_DAMAGE_PANEL),
            BotAction(ActionKind.RETURN_FROM_SCOUT),
            BotAction(ActionKind.RETURN_FROM_SCOUT),  # stale request after the shop has returned
            BotAction(ActionKind.CLOSE_UNIT_POPUP),
            BotAction(ActionKind.CHOOSE_QUEST, quest_index=1),
            BotAction(ActionKind.BUY_SHOP, shop_slot=2),
        ]
        obs_list = [helpers.make_obs(mode=ScreenMode.DEPLOY) for _ in actions]
        obs_list[1] = helpers.make_obs(mode=ScreenMode.SCOUTING, scouting_back_visible=True, elixir=None)
        obs_list[2] = helpers.make_obs(shop=helpers.make_shop([ShopOffer(1, "knight", 2, affordable=True)]))
        # A visible, shifted Back button is the only safe lower-screen target on this visit.
        neutral = np.zeros((1094, 608, 3), dtype=np.uint8)
        scout = neutral.copy()
        scout[946:1008, 200:406] = (35, 195, 240)
        fake_win = helpers.FakeGameWindow(frames=[neutral, scout, neutral])
        bot = MergeTacticsBot(
            window=fake_win,
            reader=_ScriptedReader(obs_list),
            brain=_ScriptedBrain(actions),
            tracker=ShadowStateTracker(),
            layout=layout,
            sleep_fn=lambda _: None,
        )
        with helpers.forbid_win32_calls():
            helpers.drive_bot_steps(bot, fake_win, len(actions))

        taps = [e["point"] for e in fake_win.action_log if e["op"] == "tap"]
        self.assertEqual(len(taps), 5)
        self.assertEqual(taps[0], tuple(layout.damage_close_button))
        self.assertAlmostEqual(taps[1][0], 303 / 608, delta=1 / 608)
        self.assertAlmostEqual(taps[1][1], 977 / 1094, delta=1 / 1094)
        self.assertEqual(taps[2:], [
            tuple(layout.unit_popup_dismiss_point),
            tuple(layout.quest_option_points[1]),
            tuple(layout.shop_slot_centers[2]),
        ])

    def test_T1_F9_02_bot_executes_two_step_sell_bench(self):
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        tracker = ShadowStateTracker()
        tracker.reset()
        tracker.state.bench[1] = OwnedUnit("giant", 1)

        obs1 = helpers.make_obs(mode=ScreenMode.DEPLOY, unit_popup_open=False,
            bench_slots=helpers.make_bench([SlotReading(), SlotReading(True, 1, "giant")]))
        obs2 = helpers.make_obs(mode=ScreenMode.UNIT_POPUP, unit_popup_open=True)
        fake_win = helpers.FakeGameWindow()
        bot = MergeTacticsBot(
            window=fake_win,
            reader=_ScriptedReader([obs1, obs2]),
            brain=_ScriptedBrain([BotAction(ActionKind.SELL_BENCH, bench_slot=1)]),
            tracker=tracker,
            layout=layout,
        )
        with helpers.forbid_win32_calls(), patch("time.sleep"):
            helpers.drive_bot_steps(bot, fake_win, 1)

        taps = [e["point"] for e in fake_win.action_log if e["op"] == "tap"]
        self.assertGreaterEqual(len(taps), 2)
        self.assertEqual(taps[0], tuple(layout.bench_slot_centers[1]))
        self.assertEqual(taps[1], tuple(layout.unit_sell_button))
        self.assertIsNone(tracker.state.bench[1])

    def test_T1_F9_03_bot_executes_all_drag_actions(self):
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        tracker = ShadowStateTracker()
        tracker.reset()
        tracker.state.bench[0] = OwnedUnit("knight", 1)
        tracker.state.inventory_item_id = "maidens_shield"

        actions = [
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=HexCoord(0, 2)),
            BotAction(ActionKind.MOVE_ON_BOARD, source_hex=HexCoord(0, 2), target_hex=HexCoord(0, 3)),
            BotAction(ActionKind.EQUIP_ITEM, target_hex=HexCoord(0, 3)),
            BotAction(ActionKind.BOARD_TO_BENCH, source_hex=HexCoord(0, 3), bench_slot=1),
        ]
        obs_list = [helpers.make_obs(mode=ScreenMode.DEPLOY) for _ in actions]
        fake_win = helpers.FakeGameWindow()
        bot = MergeTacticsBot(
            window=fake_win,
            reader=_ScriptedReader(obs_list),
            brain=_ScriptedBrain(actions),
            tracker=tracker,
            layout=layout,
        )
        with helpers.forbid_win32_calls(), patch("time.sleep"):
            helpers.drive_bot_steps(bot, fake_win, len(actions))

        drags = [(e["start"], e["end"]) for e in fake_win.action_log if e["op"] == "drag"]
        expected = [
            (tuple(layout.bench_slot_centers[0]), tuple(layout.hex_center(HexCoord(0, 2)))),
            (tuple(layout.hex_center(HexCoord(0, 2))), tuple(layout.hex_center(HexCoord(0, 3)))),
            (tuple(layout.inventory_item_slot), tuple(layout.hex_center(HexCoord(0, 3)))),
            (tuple(layout.hex_center(HexCoord(0, 3))), tuple(layout.bench_slot_centers[1])),
        ]
        self.assertEqual(drags[:4], expected)

    @needs_recordings
    def test_T1_F9_04_cli_check_window_and_observe_mocked_present(self):
        helpers.require_module("mt_bot")
        frame_rgb = helpers.load_video_client_frame(1.0)

        rc_chk, out_chk, err_chk, calls_chk = helpers.run_cli_with_mocked_window(
            "mt_bot.py",
            ["check-window"],
            present=True,
            title="Clash Royale - Mocked",
            bounds=(0, 0, 608, 1094),
            frame_rgb=frame_rgb,
        )
        self.assertEqual(rc_chk, 0, f"check-window failed: {out_chk}\n{err_chk}")
        self.assertTrue(len(out_chk.strip()) > 0)
        self.assertTrue({c["op"] for c in calls_chk}.isdisjoint({"tap", "drag", "mouse_event", "play_card"}))

        observe_args = helpers.discover_bot_observe_command()
        rc_obs, out_obs, err_obs, calls_obs = helpers.run_cli_with_mocked_window(
            "mt_bot.py",
            observe_args,
            present=True,
            title="Clash Royale - Mocked",
            bounds=(0, 0, 608, 1094),
            frame_rgb=frame_rgb,
        )
        self.assertEqual(rc_obs, 0, f"observe failed: {out_obs}\n{err_obs}")
        self.assertTrue(len(out_obs.strip()) > 0)
        self.assertTrue({c["op"] for c in calls_obs}.isdisjoint({"tap", "drag", "mouse_event", "play_card"}))

    def test_T1_F9_05_cli_audit_video_on_synthetic_mp4(self):
        helpers.require_module("mt_bot")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            vid = helpers.write_synthetic_mp4(tmp_dir / "mini.mp4", size=(616, 1130), fps=4.0, num_frames=4)
            out_json = tmp_dir / "audit.json"
            proc = helpers.run_python_cli(
                "mt_bot.py",
                ["audit-video", str(vid), "--fps", "2", "--out", str(out_json)],
            )
            self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
            self.assertTrue(out_json.is_file())
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            records = _extract_audit_records(payload)
            self.assertGreater(len(records), 0)


class TestF9BotAndCliTier2(unittest.TestCase):
    def test_T2_F9_01_sell_bench_aborts_when_popup_fails_to_open(self):
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        tracker = ShadowStateTracker()
        tracker.reset()
        tracker.state.bench[0] = OwnedUnit("knight", 1)

        obs_no_popup = helpers.make_obs(
            mode=ScreenMode.DEPLOY,
            unit_popup_open=False,
            bench_slots=helpers.make_bench([SlotReading(True, 1, "knight")]),
        )
        fake_win = helpers.FakeGameWindow()
        bot = MergeTacticsBot(
            window=fake_win,
            reader=_ScriptedReader([obs_no_popup, obs_no_popup]),
            brain=_ScriptedBrain([BotAction(ActionKind.SELL_BENCH, bench_slot=0)]),
            tracker=tracker,
            layout=layout,
        )
        with helpers.forbid_win32_calls(), patch("time.sleep"):
            helpers.drive_bot_steps(bot, fake_win, 1)

        taps = [e["point"] for e in fake_win.action_log if e["op"] == "tap"]
        self.assertNotIn(tuple(layout.unit_sell_button), taps)
        self.assertIsNotNone(tracker.state.bench[0])
        self.assertEqual(tracker.state.bench[0].troop_id, "knight")

    def test_T2_F9_02_anti_stuck_guard_breaks_repeated_identical_action(self):
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        stuck_obs = helpers.make_obs(
            mode=ScreenMode.DEPLOY,
            elixir=5,
            shop=helpers.make_shop([ShopOffer(0, "knight", 2, affordable=True)]),
        )
        tracker = ShadowStateTracker()
        orig_reconcile = tracker.reconcile
        reconcile_calls: list[dict] = []

        def _spy_reconcile(obs_arg, **kwargs):
            reconcile_calls.append(dict(kwargs))
            return orig_reconcile(obs_arg, **kwargs)

        tracker.reconcile = _spy_reconcile  # type: ignore[method-assign]
        fake_win = helpers.FakeGameWindow()
        bot = MergeTacticsBot(
            window=fake_win,
            reader=_ScriptedReader([stuck_obs] * 12),
            brain=_ScriptedBrain([BotAction(ActionKind.BUY_SHOP, shop_slot=0)] * 12),
            tracker=tracker,
            layout=layout,
        )
        with helpers.forbid_win32_calls(), patch("time.sleep"):
            helpers.drive_bot_steps(bot, fake_win, 4)

        shop0_taps_4 = [
            e for e in fake_win.action_log
            if e["op"] == "tap" and e["point"] == tuple(layout.shop_slot_centers[0])
        ]
        # PLAN.md §5: after >3 identical repeats without screen change, 4th is skipped/reset with forced reconcile
        self.assertLessEqual(len(shop0_taps_4), 3)
        self.assertGreater(len(reconcile_calls), 4)

        with helpers.forbid_win32_calls(), patch("time.sleep"):
            helpers.drive_bot_steps(bot, fake_win, 4)

        shop0_taps_8 = [
            e for e in fake_win.action_log
            if e["op"] == "tap" and e["point"] == tuple(layout.shop_slot_centers[0])
        ]
        self.assertLess(len(shop0_taps_8), 8)
        self.assertLessEqual(len(shop0_taps_8), 6)
        self.assertGreaterEqual(len(reconcile_calls), 10)

    def test_T2_F9_03_f9_emergency_key_stops_bot_immediately(self):
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        fake_win = helpers.FakeGameWindow()
        fake_win.key_states[0x78] = True  # F9 already pressed
        bot = MergeTacticsBot(
            window=fake_win,
            reader=_ScriptedReader([helpers.make_obs()]),
            brain=_ScriptedBrain([BotAction(ActionKind.BUY_SHOP, shop_slot=0)]),
            tracker=ShadowStateTracker(),
            layout=layout,
        )
        with helpers.forbid_win32_calls(), patch("time.sleep"):
            helpers.drive_bot_steps(bot, fake_win, 5)

        self.assertEqual(fake_win.action_log, [])

    def test_T2_F9_04_cli_check_window_and_observe_when_window_absent(self):
        helpers.require_module("mt_bot")
        observe_args = helpers.discover_bot_observe_command()
        for argv in (["check-window"], observe_args):
            rc, stdout, stderr, calls = helpers.run_cli_with_mocked_window(
                "mt_bot.py",
                argv,
                present=False,
            )
            self.assertNotEqual(rc, 0)
            self.assertNotIn("Traceback", stdout + stderr)
            self.assertTrue({c["op"] for c in calls}.isdisjoint({"tap", "drag", "mouse_event", "play_card"}))

    def test_T2_F9_05_cli_audit_video_missing_file_fails_cleanly(self):
        helpers.require_module("mt_bot")
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "out.json"
            proc = helpers.run_python_cli(
                "mt_bot.py",
                ["audit-video", str(Path(tmp) / "missing_video.mp4"), "--fps", "2", "--out", str(out_json)],
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(out_json.exists())
            self.assertNotIn("Traceback", proc.stderr)


class TestCrossFeaturePipelinesTier3(unittest.TestCase):
    @needs_recordings
    def test_T3_04_vision_tracker_brain_bot_damage_panel_pipeline(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        frame = helpers.load_video_client_frame(25.0)
        reader = ScreenReader(template_path=helpers.BANK_PATH, layout=layout)
        obs = reader.read(frame)
        self.assertTrue(obs.damage_panel_open)

        tracker = ShadowStateTracker()
        tracker.reset()
        tracker.reconcile(obs)
        brain = RoyaleKingBrain()
        fake_win = helpers.FakeGameWindow(frames=[frame])
        bot = MergeTacticsBot(
            window=fake_win,
            reader=reader,
            brain=brain,
            tracker=tracker,
            layout=layout,
        )
        with helpers.forbid_win32_calls(), patch("time.sleep"):
            helpers.drive_bot_steps(bot, fake_win, 1)

        taps = [e["point"] for e in fake_win.action_log if e["op"] == "tap"]
        self.assertIn(tuple(layout.damage_close_button), taps)

    def test_T3_05_data_brain_tracker_bot_liquidation_lookahead_pipeline(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 5
        tracker.state.player_hp = 1
        tracker.state.team_cap = 6
        tracker.state.board = {
            HexCoord(0, 1): OwnedUnit("mega_knight", 2),
            HexCoord(0, 2): OwnedUnit("pekka", 2),
            HexCoord(0, 3): OwnedUnit("dark_prince", 2),
            HexCoord(1, 0): OwnedUnit("mini_pekka", 1),
            HexCoord(3, 0): OwnedUnit("executioner", 2),
            HexCoord(3, 4): OwnedUnit("archer_queen", 2, item_id="ace_emblem"),
        }
        tracker.state.bench[0] = OwnedUnit("giant", 1)

        obs_sell_phase = helpers.make_obs(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            player_hp=1,
            elixir=2,
            team_deployed=6,
            team_cap=6,
            shop=helpers.make_shop([
                ShopOffer(0, "bomber", 2, affordable=True),
                ShopOffer(1, "mini_pekka", 4, affordable=False, has_upgrade_arrow=True),
                ShopOffer(2, "spear_goblin", 2, affordable=True),
            ]),
            bench_slots=helpers.make_bench([SlotReading(True, 1, "giant")]),
        )
        obs_popup = helpers.make_obs(
            mode=ScreenMode.UNIT_POPUP,
            round_number=5,
            player_hp=1,
            elixir=2,
            unit_popup_open=True,
        )
        obs_buy_phase = helpers.make_obs(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            player_hp=1,
            elixir=5,
            team_deployed=6,
            team_cap=6,
            shop=helpers.make_shop([
                ShopOffer(0, "bomber", 2, affordable=True),
                ShopOffer(1, "mini_pekka", 4, affordable=True, has_upgrade_arrow=True),
                ShopOffer(2, "spear_goblin", 2, affordable=True),
            ]),
        )

        fake_win = helpers.FakeGameWindow()
        bot = MergeTacticsBot(
            window=fake_win,
            reader=_ScriptedReader([obs_sell_phase, obs_popup, obs_buy_phase]),
            brain=RoyaleKingBrain(),
            tracker=tracker,
            layout=layout,
        )
        with helpers.forbid_win32_calls(), patch("time.sleep"):
            helpers.drive_bot_steps(bot, fake_win, 2)

        taps = [e["point"] for e in fake_win.action_log if e["op"] == "tap"]
        self.assertIn(tuple(layout.bench_slot_centers[0]), taps)
        self.assertIn(tuple(layout.unit_sell_button), taps)
        self.assertIn(tuple(layout.shop_slot_centers[1]), taps)
        self.assertIsNone(tracker.state.bench[0])
        self.assertEqual(tracker.state.board[HexCoord(1, 0)].stars, 2)

    def test_T3_07_debounce_brain_bot_anti_stuck_pipeline(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        obs = helpers.make_obs(
            mode=ScreenMode.BATTLE,
            round_number=1,
            elixir=5,
            team_deployed=2,
            team_cap=2,
            shop=helpers.make_shop([ShopOffer(0, "knight", 2, affordable=True, has_upgrade_arrow=True)]),
            board_slots={
                HexCoord(0, 1): SlotReading(True, 1, "knight"),
                HexCoord(3, 0): SlotReading(True, 1, "archer"),
            },
        )
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.board = {
            HexCoord(0, 1): OwnedUnit("knight", 1),
            HexCoord(3, 0): OwnedUnit("archer", 1),
        }
        orig_reconcile = tracker.reconcile
        reconcile_calls: list[dict] = []

        def _spy_reconcile(obs_arg, **kwargs):
            reconcile_calls.append(dict(kwargs))
            return orig_reconcile(obs_arg, **kwargs)

        tracker.reconcile = _spy_reconcile  # type: ignore[method-assign]
        fake_win = helpers.FakeGameWindow()
        bot = MergeTacticsBot(
            window=fake_win,
            reader=_ScriptedReader([obs] * 12),
            brain=RoyaleKingBrain(),
            tracker=tracker,
            layout=layout,
        )
        with helpers.forbid_win32_calls(), patch("time.sleep"):
            helpers.drive_bot_steps(bot, fake_win, 4)

        shop_taps_4 = [
            e for e in fake_win.action_log
            if e["op"] == "tap" and e["point"] == tuple(layout.shop_slot_centers[0])
        ]
        self.assertLessEqual(len(shop_taps_4), 3)
        self.assertGreater(len(reconcile_calls), 4)

        with helpers.forbid_win32_calls(), patch("time.sleep"):
            helpers.drive_bot_steps(bot, fake_win, 4)

        shop_taps_8 = [
            e for e in fake_win.action_log
            if e["op"] == "tap" and e["point"] == tuple(layout.shop_slot_centers[0])
        ]
        self.assertLess(len(shop_taps_8), 8)
        self.assertLessEqual(len(shop_taps_8), 6)
        self.assertGreaterEqual(len(reconcile_calls), 10)

    @needs_recordings
    def test_T3_08_darkened_shop_and_unknown_mix_pipeline(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")

        reader = ScreenReader(template_path=helpers.BANK_PATH)
        obs_real = reader.read(helpers.load_video_client_frame(50.0))
        self.assertIsInstance(obs_real, ScreenObservation)

        tracker = ShadowStateTracker()
        tracker.reset()
        tracker.state.bench[0] = OwnedUnit("unknown", 1)
        obs_mix = helpers.make_obs(
            mode=ScreenMode.DEPLOY,
            elixir=1,
            shop=helpers.make_shop([
                ShopOffer(0, "unknown", 2, affordable=False),
                obs_real.shop[1],
                obs_real.shop[2],
            ]),
        )
        tracker.reconcile(obs_mix)
        tracker.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=0), obs_mix)
        unknowns = [u for u in tracker.state.bench if u is not None and u.troop_id == "unknown"]
        self.assertTrue(all(u.stars == 1 for u in unknowns))

        act = RoyaleKingBrain().choose_action(obs_mix, tracker.state)
        helpers.assert_bot_action_valid(self, act)


class TestRealWorldMatchScenariosTier4(unittest.TestCase):
    @needs_recordings
    def test_T4_01_full_video_audit_on_real_match_recording(self):
        helpers.require_module("mt_bot")
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "video-audit.json"
            proc = helpers.run_python_cli(
                "mt_bot.py",
                ["audit-video", str(helpers.VIDEO_PATH), "--fps", "2", "--out", str(out_json)],
                timeout=240.0,
            )
            self.assertEqual(proc.returncode, 0, f"audit-video failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertTrue(out_json.is_file())
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and "errors" in payload:
                self.assertEqual(payload["errors"], [])
            records = _extract_audit_records(payload)
            self.assertGreaterEqual(len(records), 400, f"Expected ~466 frames at 2 fps, got {len(records)}")

            modes = set()
            action_kinds = set()
            saw_damage_close = False
            saw_quest_choice = False
            saw_equip = False
            saw_upgrade_arrow = False
            saw_buy_or_sell = False
            saw_has_inventory_item = False
            seen_items = set()
            team_caps = []

            for rec in records:
                obs = _record_obs(rec)
                act = _record_action(rec)
                mode = obs.get("mode")
                if mode:
                    modes.add(str(mode))
                if obs.get("team_cap") is not None:
                    team_caps.append(obs["team_cap"])
                if obs.get("has_inventory_item"):
                    saw_has_inventory_item = True
                if obs.get("inventory_item_id"):
                    seen_items.add(obs["inventory_item_id"])
                for offer in obs.get("shop", []) or []:
                    if isinstance(offer, dict) and offer.get("has_upgrade_arrow"):
                        saw_upgrade_arrow = True

                kind = act.get("kind")
                if kind:
                    action_kinds.add(str(kind))
                    if kind == ActionKind.CLOSE_DAMAGE_PANEL.value:
                        saw_damage_close = True
                    elif kind == ActionKind.CHOOSE_QUEST.value:
                        saw_quest_choice = True
                        self.assertIn(act.get("quest_index"), (0, 1))
                    elif kind == ActionKind.EQUIP_ITEM.value:
                        saw_equip = True
                        self.assertIsNotNone(act.get("target_hex"))
                    elif kind in {ActionKind.BUY_SHOP.value, ActionKind.SELL_BENCH.value}:
                        saw_buy_or_sell = True

            self.assertIn(ScreenMode.DEPLOY.value, modes)
            self.assertIn(ScreenMode.BATTLE.value, modes)
            self.assertTrue(saw_damage_close, f"Missing CLOSE_DAMAGE_PANEL in {action_kinds}")
            self.assertTrue(saw_quest_choice, f"Missing CHOOSE_QUEST in {action_kinds}")
            self.assertTrue(
                saw_equip or (saw_has_inventory_item and bool(seen_items & {"lumberjacks_jar", "ace_emblem"})),
                f"Expected EQUIP_ITEM proposal or calibrated inventory item detection; actions={action_kinds}, items={seen_items}",
            )
            self.assertTrue(saw_upgrade_arrow, "Expected at least one shop upgrade arrow observation")
            self.assertTrue(saw_buy_or_sell, f"Missing BUY_SHOP/SELL_BENCH in {action_kinds}")
            self.assertTrue(bool(seen_items & {"lumberjacks_jar", "ace_emblem"}), f"Seen items={seen_items}")
            self.assertTrue(any(c >= 5 for c in team_caps), f"Expected team_cap >= 5 in {set(team_caps)}")

    def test_T4_02_simulated_5_round_match_loop_with_fake_window(self):
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        # Script a 5-round progression through real Brain + Tracker + FakeGameWindow
        r1_buy = helpers.make_obs(
            mode=ScreenMode.DEPLOY, round_number=1, player_hp=10, elixir=5, team_deployed=0, team_cap=2,
            shop=helpers.make_shop([ShopOffer(0, "knight", 2, affordable=True), ShopOffer(1, "archer", 2, affordable=True)]),
        )
        r1_place = helpers.make_obs(
            mode=ScreenMode.DEPLOY, round_number=1, player_hp=10, elixir=3, team_deployed=0, team_cap=2,
            shop=helpers.make_shop([ShopOffer(0, "bomber", 2, affordable=True)]),
        )
        q1_obs = helpers.make_obs(
            mode=ScreenMode.QUEST_CHOICE, round_number=1, player_hp=7,
            quest_options=(QuestOption(0, "steady_income"), QuestOption(1, "extra_elixir")),
        )
        r2_dmg = helpers.make_obs(
            mode=ScreenMode.DEPLOY, round_number=2, player_hp=7, elixir=2, team_deployed=1, team_cap=3,
            damage_panel_open=True,
        )
        r2_equip = helpers.make_obs(
            mode=ScreenMode.DEPLOY, round_number=2, player_hp=7, elixir=0, team_deployed=1, team_cap=3,
            inventory_item_id="lumberjacks_jar", has_inventory_item=True,
        )
        r3_merge = helpers.make_obs(
            mode=ScreenMode.DEPLOY, round_number=3, player_hp=5, elixir=4, team_deployed=1, team_cap=4,
            shop=helpers.make_shop([ShopOffer(0, "knight", 2, affordable=True, has_upgrade_arrow=True)]),
        )
        r5_idle = helpers.make_obs(mode=ScreenMode.BATTLE, round_number=5, player_hp=1, elixir=0, team_cap=6)

        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        fake_win = helpers.FakeGameWindow()
        bot = MergeTacticsBot(
            window=fake_win,
            reader=_ScriptedReader([r1_buy, r1_place, q1_obs, r2_dmg, r2_equip, r3_merge, r5_idle]),
            brain=RoyaleKingBrain(),
            tracker=tracker,
            layout=layout,
        )
        with helpers.forbid_win32_calls(), patch("time.sleep"):
            helpers.drive_bot_steps(bot, fake_win, 7)

        self.assertGreaterEqual(len(fake_win.action_log), 5)
        self.assertEqual(tracker.state.round_number, 5)
        self.assertEqual(tracker.state.team_cap, 6)
        self.assertIn("steady_income", tracker.state.chosen_quests)
        all_units = list(tracker.state.board.values()) + [u for u in tracker.state.bench if u is not None]
        self.assertTrue(any(u.stars >= 2 for u in all_units), f"Expected merged >=2★ unit in {all_units}")

    @needs_recordings
    def test_T4_03_read_only_live_window_safety_check_and_observe(self):
        helpers.require_module("mt_bot")
        frame_rgb = helpers.load_video_client_frame(1.0)
        observe_args = helpers.discover_bot_observe_command()

        for argv in (["check-window"], observe_args):
            rc, stdout, stderr, calls = helpers.run_cli_with_mocked_window(
                "mt_bot.py",
                argv,
                present=True,
                title="Clash Royale - ReadOnlyTest",
                bounds=(0, 0, 608, 1094),
                frame_rgb=frame_rgb,
            )
            self.assertEqual(rc, 0, f"Mocked {argv} failed: {stdout}\n{stderr}")
            ops = {c["op"] for c in calls}
            self.assertTrue(ops.isdisjoint({"tap", "drag", "play_card", "mouse_event"}))

        # Safe real-host read-only check-window (NEVER play)
        host_chk = helpers.run_python_cli("mt_bot.py", ["check-window"])
        self.assertNotIn("Traceback", host_chk.stdout + host_chk.stderr)
        if host_chk.returncode == 0:
            host_obs = helpers.run_python_cli("mt_bot.py", observe_args)
            self.assertNotIn("Traceback", host_obs.stdout + host_obs.stderr)
            self.assertEqual(host_obs.returncode, 0)

    @needs_recordings
    def test_T4_04_multi_round_video_timeline_continuity(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")

        reader = ScreenReader(template_path=helpers.BANK_PATH)
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")

        timeline = (1.0, 11.8, 19.0, 25.0, 30.5, 39.0, 70.0, 81.0, 122.0, 182.0, 205.0, 207.5, 232.0)
        seen_caps = []
        seen_damage_r2plus = False
        for sec in timeline:
            obs = reader.read(helpers.load_video_client_frame(sec))
            tracker.reconcile(obs)
            if sec <= 12.0:
                self.assertFalse(obs.damage_panel_open)
            if 24.0 <= sec <= 210.0 and obs.damage_panel_open:
                seen_damage_r2plus = True
            if obs.team_cap is not None:
                seen_caps.append(obs.team_cap)

        self.assertTrue(seen_damage_r2plus)
        self.assertGreaterEqual(max(seen_caps), 5)
        self.assertLessEqual(min(seen_caps), 3)

    @needs_recordings
    def test_T4_05_cold_start_calibration_to_fresh_reader_audit(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        TROOPS = helpers.require_symbol("mt_data", "TROOPS")
        ITEMS = helpers.require_symbol("mt_data", "ITEMS")
        QUEST_REWARDS = helpers.require_symbol("mt_data", "QUEST_REWARDS")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bank_out = tmp_dir / "cold_bank.npz"
            preview_out = tmp_dir / "cold_preview.jpg"
            args = helpers.discover_calibrate_build_command(helpers.VIDEO_PATH, bank_out, preview_out)

            proc = helpers.run_python_cli("tools/calibrate_video.py", args)
            self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")

            reader = ScreenReader(template_path=bank_out)
            brain = RoyaleKingBrain()
            tracker = ShadowStateTracker()
            tracker.reset("royale_king")

            for sec in (1.0, 8.0, 24.0, 26.2, 81.0, 140.0, 182.0, 190.0, 207.5):
                obs = reader.read(helpers.load_video_client_frame(sec))
                tracker.reconcile(obs)
                for offer in obs.shop:
                    if offer.troop_id is not None:
                        self.assertTrue(offer.troop_id in TROOPS or offer.troop_id == "unknown")
                if obs.inventory_item_id is not None:
                    self.assertTrue(obs.inventory_item_id in ITEMS or obs.inventory_item_id == "unknown_item")
                if obs.quest_options is not None:
                    for opt in obs.quest_options:
                        if opt.reward_id is not None:
                            self.assertIn(opt.reward_id, QUEST_REWARDS)

                act = brain.choose_action(obs, tracker.state)
                helpers.assert_bot_action_valid(self, act)


class TestTier5AdversarialBotAndState(unittest.TestCase):
    @needs_recordings
    def test_T5_sell_bench_equipped_unit_uses_2btn_sell_button(self):
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")

        # Real f=900 (2-button equipped popup) and f=2400 (1-button unequipped popup)
        frame_900 = helpers.load_video_client_frame(30.0)  # 900 / 30fps = 30.0s
        frame_2400 = helpers.load_video_client_frame(80.0)  # 2400 / 30fps = 80.0s
        deploy_frame = helpers.load_video_client_frame(26.2)

        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.bench[0] = OwnedUnit("mega_knight", 1, item_id="lumberjacks_jar")

        fake_win = helpers.FakeGameWindow(frames=[deploy_frame, frame_900])
        reader = ScreenReader(template_path=helpers.BANK_PATH, layout=layout)
        # The video popup and pre-tap board were recorded at unrelated timestamps.
        # Supply positive pre-tap observations while keeping the real popup pixels.
        from dataclasses import replace
        pre = reader.read(deploy_frame)
        pre_900 = replace(pre, mode=ScreenMode.DEPLOY,
                          bench_slots=helpers.make_bench([SlotReading(True, 1, "mega_knight", True)]))
        pre_2400 = replace(pre, mode=ScreenMode.DEPLOY,
                           bench_slots=helpers.make_bench([SlotReading(), SlotReading(True, 1, "knight")]))
        bot = MergeTacticsBot(
            window=fake_win,
            reader=_ScriptedReader([pre_900, reader.read(frame_900)]),
            brain=_ScriptedBrain([BotAction(ActionKind.SELL_BENCH, bench_slot=0)]),
            tracker=tracker,
            layout=layout,
        )
        with helpers.forbid_win32_calls(), patch("time.sleep"):
            helpers.drive_bot_steps(bot, fake_win, 1)

        taps_900 = [e["point"] for e in fake_win.action_log if e["op"] == "tap"]
        self.assertEqual(taps_900[0], tuple(layout.bench_slot_centers[0]))
        self.assertEqual(taps_900[1], tuple(layout.unit_sell_button_equipped))
        self.assertIsNone(tracker.state.bench[0])

        # 1-button popup frame f=2400 taps standard unit_sell_button
        tracker2 = ShadowStateTracker()
        tracker2.reset("royale_king")
        tracker2.state.bench[1] = OwnedUnit("knight", 1, item_id=None)
        fake_win2 = helpers.FakeGameWindow(frames=[deploy_frame, frame_2400])
        bot2 = MergeTacticsBot(
            window=fake_win2,
            reader=_ScriptedReader([pre_2400, reader.read(frame_2400)]),
            brain=_ScriptedBrain([BotAction(ActionKind.SELL_BENCH, bench_slot=1)]),
            tracker=tracker2,
            layout=layout,
        )
        with helpers.forbid_win32_calls(), patch("time.sleep"):
            helpers.drive_bot_steps(bot2, fake_win2, 1)

        taps_2400 = [e["point"] for e in fake_win2.action_log if e["op"] == "tap"]
        self.assertEqual(taps_2400[0], tuple(layout.bench_slot_centers[1]))
        self.assertEqual(taps_2400[1], tuple(layout.unit_sell_button))
        self.assertIsNone(tracker2.state.bench[1])

    def test_T5_failed_equip_item_recovers_on_force_or_sustained_empty(self):
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        h = HexCoord(0, 2)
        obs_unchanged = helpers.make_obs(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            time_left=12,
            elixir=0,
            team_deployed=1,
            team_cap=2,
            inventory_item_id="lumberjacks_jar",
            has_inventory_item=True,
            board_slots={h: SlotReading(occupied=True, stars=2, troop_id="mega_knight", has_item=False)},
        )

        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.team_cap = 2
        tracker.state.board[h] = OwnedUnit("mega_knight", 2, item_id=None)
        tracker.state.inventory_item_id = "lumberjacks_jar"

        fake_win = helpers.FakeGameWindow()
        bot = MergeTacticsBot(
            window=fake_win,
            reader=_ScriptedReader([obs_unchanged]),
            brain=RoyaleKingBrain(),
            tracker=tracker,
            layout=layout,
        )
        with helpers.forbid_win32_calls(), patch("time.sleep"):
            helpers.drive_bot_steps(bot, fake_win, 1)

        self.assertEqual(tracker.state.board[h].item_id, "lumberjacks_jar")
        # Single non-empty frame does NOT wipe item_id yet
        tracker.reconcile(obs_unchanged)
        self.assertEqual(tracker.state.board[h].item_id, "lumberjacks_jar")
        # Second consecutive non-empty frame with has_item=False clears poisoned item_id
        tracker.reconcile(obs_unchanged)
        self.assertIsNone(tracker.state.board[h].item_id)
        self.assertEqual(tracker.state.inventory_item_id, "lumberjacks_jar")

        # Next step retries EQUIP_ITEM, and force=True clears immediately on single frame
        with helpers.forbid_win32_calls(), patch("time.sleep"):
            helpers.drive_bot_steps(bot, fake_win, 1)
        drags = [e for e in fake_win.action_log if e["op"] == "drag"]
        self.assertEqual(len(drags), 2)
        tracker.reconcile(obs_unchanged, force=True)
        self.assertIsNone(tracker.state.board[h].item_id)

    def test_T5_move_on_board_same_hex_noop(self):
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        h = HexCoord(0, 2)
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.board[h] = OwnedUnit("knight", 1)
        fake_win = helpers.FakeGameWindow()
        bot = MergeTacticsBot(
            window=fake_win,
            reader=_ScriptedReader([helpers.make_obs()]),
            brain=_ScriptedBrain([BotAction(ActionKind.MOVE_ON_BOARD, source_hex=h, target_hex=h)]),
            tracker=tracker,
            layout=layout,
        )
        with helpers.forbid_win32_calls(), patch("time.sleep"):
            helpers.drive_bot_steps(bot, fake_win, 1)
        self.assertEqual([e for e in fake_win.action_log if e["op"] == "drag"], [])


if __name__ == "__main__":
    unittest.main()
