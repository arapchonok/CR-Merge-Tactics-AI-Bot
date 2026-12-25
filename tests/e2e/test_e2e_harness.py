"""Wave 1 runnable self-check suite for the E2E test harness and frozen contracts."""

from __future__ import annotations

import ast
import ctypes
import sys
import unittest
from pathlib import Path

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

import contracts  # noqa: E402
from contracts import (  # noqa: E402
    ActionKind,
    BENCH_SIZE,
    BotAction,
    GRID_COLS,
    GRID_ROWS,
    HexCoord,
    MatchShadowState,
    OwnedUnit,
    SHOP_SIZE,
    ScreenMode,
    ScreenObservation,
)
from tests.recordings import needs_recordings


class TestE2EHarnessContracts(unittest.TestCase):
    def test_frozen_constants_and_enums(self):
        self.assertEqual(BENCH_SIZE, 5)
        self.assertEqual(SHOP_SIZE, 3)
        self.assertEqual(GRID_ROWS, 4)
        self.assertEqual(GRID_COLS, 5)

        self.assertEqual(
            set(ScreenMode),
            {
                ScreenMode.DEPLOY,
                ScreenMode.BATTLE,
                ScreenMode.QUEST_CHOICE,
                ScreenMode.UNIT_POPUP,
                ScreenMode.SCOUTING,
                ScreenMode.UNKNOWN,
            },
        )
        self.assertEqual(
            set(ActionKind),
            {
                ActionKind.WAIT,
                ActionKind.CLOSE_DAMAGE_PANEL,
                ActionKind.RETURN_FROM_SCOUT,
                ActionKind.CLOSE_UNIT_POPUP,
                ActionKind.CHOOSE_QUEST,
                ActionKind.BUY_SHOP,
                ActionKind.SELL_BENCH,
                ActionKind.BENCH_TO_BOARD,
                ActionKind.BOARD_TO_BENCH,
                ActionKind.MOVE_ON_BOARD,
                ActionKind.EQUIP_ITEM,
                ActionKind.UNEQUIP_ITEM,
                ActionKind.SCOUT_OPPONENT,
                ActionKind.CLAIM_QUEST_REWARD,
                ActionKind.COLLECT_ORB,
            },
        )

    def test_hex_coord_bounds_and_ordering(self):
        all_coords = [HexCoord(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)]
        self.assertEqual(len(set(all_coords)), 20)
        self.assertLess(HexCoord(0, 0), HexCoord(0, 1))
        self.assertLess(HexCoord(0, 4), HexCoord(1, 0))

        for bad_r, bad_c in ((-1, 0), (4, 0), (0, -1), (0, 5), (4, 5)):
            with self.assertRaises(ValueError):
                HexCoord(bad_r, bad_c)

    def test_observation_and_shadow_state_defaults(self):
        obs = ScreenObservation()
        self.assertEqual(obs.mode, ScreenMode.UNKNOWN)
        self.assertEqual(len(obs.shop), SHOP_SIZE)
        self.assertEqual(len(obs.bench_slots), BENCH_SIZE)
        self.assertEqual(obs.board_slots, {})
        self.assertIsNone(obs.quest_options)

        state = MatchShadowState()
        self.assertEqual(state.ruler, "royale_king")
        self.assertEqual(state.team_cap, 2)
        self.assertEqual(len(state.bench), BENCH_SIZE)
        self.assertTrue(all(slot is None for slot in state.bench))
        self.assertEqual(state.board, {})

        # Independent mutable defaults across instances
        state2 = MatchShadowState()
        state.bench[0] = OwnedUnit("archer", 1)
        state.board[HexCoord(0, 0)] = OwnedUnit("knight", 1)
        self.assertIsNone(state2.bench[0])
        self.assertEqual(state2.board, {})

        action = BotAction(ActionKind.WAIT, reason="idle")
        self.assertEqual(action.kind, ActionKind.WAIT)


class TestE2EHarnessInfrastructure(unittest.TestCase):
    def test_fake_game_window_and_win32_guard(self):
        with helpers.forbid_win32_calls():
            with self.assertRaises(AssertionError):
                ctypes.WinDLL("user32")

            win = helpers.FakeGameWindow()
            self.assertEqual(win.find(), 101)
            self.assertTrue(win.focused())
            self.assertEqual(win.bounds(), (0, 0, 608, 1094))
            self.assertTrue(win.owns((300, 500)))
            self.assertFalse(win.owns((-1, 0)))

            frame, bounds = win.capture()
            self.assertEqual(frame.shape, (1094, 608, 3))
            self.assertEqual(bounds, (0, 0, 608, 1094))

            win.tap(bounds, (0.5, 0.5))
            win.drag(bounds, (0.2, 0.8), (0.5, 0.5))
            self.assertEqual([a["op"] for a in win.action_log], ["tap", "drag"])

    @needs_recordings
    def test_video_fixture_geometry_and_key_windows(self):
        self.assertTrue(helpers.VIDEO_PATH.is_file(), f"Missing video: {helpers.VIDEO_PATH}")
        key_secs = (1.0, 30.5, 39.0, 50.0, 81.0, 182.0, 207.5, 232.0)
        frames = [helpers.load_video_client_frame(sec) for sec in key_secs]
        for sec, frame in zip(key_secs, frames):
            self.assertEqual(frame.shape, (1094, 608, 3), f"Unexpected shape at {sec}s")
            self.assertEqual(str(frame.dtype), "uint8")
            self.assertGreater(float(frame.std()), 5.0, f"Blank frame at {sec}s")

        # Verify distinct timeline frames actually differ visually
        self.assertGreater(float(abs(frames[0].astype("int16") - frames[1].astype("int16")).mean()), 5.0)
        self.assertGreater(float(abs(frames[0].astype("int16") - frames[-1].astype("int16")).mean()), 5.0)

        # Video 2 (1636x1116 side-by-side) fixture geometry across Phase A (y_top=26) and Phase C (y_top=28)
        self.assertTrue(helpers.VIDEO_V2_PATH.is_file(), f"Missing Video 2: {helpers.VIDEO_V2_PATH}")
        v2_secs = (1.0, 30.0, 75.0, 121.0, 177.6, 182.0, 250.0)
        v2_frames = [helpers.load_video_v2_client_frame(sec) for sec in v2_secs]
        for sec, frame in zip(v2_secs, v2_frames):
            self.assertEqual(frame.shape, (1094, 608, 3), f"Unexpected v2 shape at {sec}s")
            self.assertEqual(str(frame.dtype), "uint8")
            self.assertGreater(float(frame.std()), 5.0, f"Blank v2 frame at {sec}s")
        self.assertGreater(float(abs(v2_frames[0].astype("int16") - v2_frames[1].astype("int16")).mean()), 5.0)
        self.assertGreater(float(abs(v2_frames[1].astype("int16") - v2_frames[-1].astype("int16")).mean()), 5.0)

    def test_e2e_ast_discovery_safety_no_skips_and_full_count(self):
        forbidden_roots = {
            "live_window",
            "capture_cli",
            "mt_layout",
            "mt_vision",
            "tools",
            "mt_data",
            "mt_brain",
            "mt_state",
            "mt_bot",
        }
        e2e_files = [
            _E2E_DIR / "helpers.py",
            _E2E_DIR / "test_e2e_harness.py",
            _E2E_DIR / "test_e2e_window_and_cli.py",
            _E2E_DIR / "test_e2e_vision_and_layout.py",
            _E2E_DIR / "test_e2e_data_and_brain.py",
            _E2E_DIR / "test_e2e_bot_and_match.py",
            _E2E_DIR / "test_e2e_iter2_acceptance.py",
        ]

        test_methods_count = 0
        for file_path in e2e_files:
            self.assertTrue(file_path.is_file(), f"Missing E2E file: {file_path}")
            source = file_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(file_path))

            # Top-level statements only: check no direct imports of M1-M4 modules
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        self.assertNotIn(
                            root,
                            forbidden_roots,
                            f"Top-level import '{alias.name}' forbidden in {file_path.name}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    self.assertNotIn(
                        root,
                        forbidden_roots,
                        f"Top-level import from '{node.module}' forbidden in {file_path.name}",
                    )

            # Walk entire AST: forbid unittest.skip* and self.skipTest. The only exception is
            # tests/recordings.py: its marks skip tests whose recordings are not published.
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in {
                    "skip",
                    "skipIf",
                    "skipUnless",
                    "skipTest",
                }:
                    self.fail(f"Forbidden skip call '{node.attr}' found in {file_path.name}")
                if isinstance(node, ast.Name) and node.id in {"SkipTest", "skip", "skipIf", "skipUnless"}:
                    self.fail(f"Forbidden skip symbol '{node.id}' found in {file_path.name}")

            if file_path.name != "test_e2e_harness.py" and file_path.name.startswith("test_e2e_"):
                for node in tree.body:
                    if isinstance(node, ast.ClassDef):
                        for item in node.body:
                            if isinstance(item, ast.FunctionDef) and item.name.startswith("test_"):
                                test_methods_count += 1

        self.assertGreaterEqual(
            test_methods_count,
            161,
            f"Expected >= 161 E2E test methods across Tiers 1-4+, found {test_methods_count}",
        )


if __name__ == "__main__":
    unittest.main()
