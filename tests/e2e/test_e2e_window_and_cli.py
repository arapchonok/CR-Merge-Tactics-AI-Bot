"""E2E Tests for F1 (GameWindow Input) and F2 (capture_cli.py) — Tiers 1 & 2."""

from __future__ import annotations

import ctypes
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from tests.recordings import needs_recordings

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


class TestF1GameWindowTier1(unittest.TestCase):
    def test_T1_F1_01_tap_basic_click_within_bounds(self):
        with helpers.forbid_win32_calls():
            win = helpers.make_mocked_game_window(bounds=(100, 200, 608, 1080))
            with helpers.patch_window_sleep() as mock_sleep:
                win.tap((100, 200, 608, 1080), (0.5, 0.5), jitter=0.004, hold_s=0.035)

            state = win._test_state
            self.assertEqual(len(state["cursor_history"]), 1)
            px, py = state["cursor_history"][0]
            expected_x = 100 + round(0.5 * 607)
            expected_y = 200 + round(0.5 * 1079)
            self.assertLessEqual(abs(px - expected_x), round(0.004 * 607) + 1)
            self.assertLessEqual(abs(py - expected_y), round(0.004 * 1079) + 1)
            self.assertEqual(state["mouse_events"], [0x0002, 0x0004])
            self.assertEqual(mock_sleep.call_count, 1)
            self.assertAlmostEqual(mock_sleep.call_args_list[0].args[0], 0.035, delta=0.02)

    def test_T1_F1_02_tap_zero_jitter_and_restore_cursor(self):
        with helpers.forbid_win32_calls():
            win = helpers.make_mocked_game_window(
                bounds=(100, 200, 608, 1080),
                initial_cursor=(10, 20),
            )
            with helpers.patch_window_sleep():
                win.tap(
                    (100, 200, 608, 1080),
                    (0.25, 0.75),
                    jitter=0.0,
                    hold_s=0.02,
                    restore_cursor=True,
                )

            state = win._test_state
            expected = (100 + round(0.25 * 607), 200 + round(0.75 * 1079))
            self.assertEqual(state["cursor_history"][0], expected)
            self.assertEqual(state["cursor_history"][-1], (10, 20))
            self.assertEqual(state["cursor"], [10, 20])
            self.assertEqual(state["mouse_events"], [0x0002, 0x0004])

    def test_T1_F1_03_drag_smooth_step_interpolation_and_holds(self):
        with helpers.forbid_win32_calls():
            win = helpers.make_mocked_game_window(bounds=(100, 200, 608, 1080))
            with helpers.patch_window_sleep() as mock_sleep:
                win.drag(
                    (100, 200, 608, 1080),
                    (0.2, 0.8),
                    (0.5, 0.5),
                    duration_s=0.22,
                    steps=14,
                    jitter=0.0,
                    hold_start_s=0.05,
                    hold_end_s=0.06,
                    restore_cursor=False,
                )

            state = win._test_state
            pts = state["cursor_history"]
            self.assertGreaterEqual(len(pts), 15)
            expected_start = (100 + round(0.2 * 607), 200 + round(0.8 * 1079))
            expected_end = (100 + round(0.5 * 607), 200 + round(0.5 * 1079))
            self.assertEqual(pts[0], expected_start)
            self.assertEqual(pts[-1], expected_end)
            self.assertEqual(state["mouse_events"], [0x0002, 0x0004])

            # Overall trajectory progresses toward target
            self.assertLess(pts[-1][1], pts[0][1])
            self.assertGreater(pts[-1][0], pts[0][0])

            sleep_args = [c.args[0] for c in mock_sleep.call_args_list]
            self.assertGreaterEqual(len(sleep_args), 16)
            self.assertAlmostEqual(sleep_args[0], 0.05, delta=0.02)
            self.assertAlmostEqual(sleep_args[-1], 0.06, delta=0.02)
            self.assertAlmostEqual(sum(sleep_args), 0.05 + 0.22 + 0.06, delta=0.08)

    def test_T1_F1_04_drag_with_restore_cursor(self):
        with helpers.forbid_win32_calls():
            win = helpers.make_mocked_game_window(
                bounds=(100, 200, 608, 1080),
                initial_cursor=(50, 60),
            )
            with helpers.patch_window_sleep():
                win.drag(
                    (100, 200, 608, 1080),
                    (0.2, 0.8),
                    (0.6, 0.4),
                    steps=6,
                    jitter=0.0,
                    restore_cursor=True,
                )

            state = win._test_state
            self.assertEqual(state["mouse_events"], [0x0002, 0x0004])
            self.assertEqual(state["cursor"], [50, 60])
            self.assertEqual(state["cursor_history"][-1], (50, 60))

    def test_T1_F1_05_existing_baseline_methods_preserved(self):
        with helpers.forbid_win32_calls():
            win = helpers.make_mocked_game_window(bounds=(10, 20, 608, 1080))
            for attr in ("find", "focused", "focus", "bounds", "owns", "capture", "key_down", "play_card"):
                self.assertTrue(callable(getattr(win, attr, None)), f"Missing GameWindow.{attr}")

            self.assertEqual(win.find(), 11)
            self.assertTrue(win.focused())
            self.assertTrue(win.focus())
            self.assertEqual(win.bounds(), (10, 20, 608, 1080))
            self.assertTrue(win.owns((100, 100)))
            self.assertFalse(win.key_down(0x78))

            with helpers.patch_window_sleep():
                win.play_card((10, 20, 608, 1080), (0.3, 0.9), (0.5, 0.5))
            self.assertEqual(win._test_state["mouse_events"], [0x0002, 0x0004, 0x0002, 0x0004])


class TestF1GameWindowTier2(unittest.TestCase):
    def test_T2_F1_01_tap_clamps_out_of_range_with_jitter(self):
        with helpers.forbid_win32_calls():
            win = helpers.make_mocked_game_window(bounds=(100, 200, 608, 1080))
            min_x = 100 + round(0.01 * 607)
            max_x = 100 + round(0.99 * 607)
            min_y = 200 + round(0.01 * 1079)
            max_y = 200 + round(0.99 * 1079)
            with helpers.patch_window_sleep():
                for _ in range(10):
                    win.tap((100, 200, 608, 1080), (0.0, 1.0), jitter=0.05)

            for px, py in win._test_state["cursor_history"]:
                self.assertGreaterEqual(px, min_x)
                self.assertLessEqual(px, max_x)
                self.assertGreaterEqual(py, min_y)
                self.assertLessEqual(py, max_y)

    def test_T2_F1_02_tap_aborts_on_f9_focus_bounds_or_owns(self):
        WindowUnavailable = helpers.require_symbol("live_window", "WindowUnavailable")
        with helpers.forbid_win32_calls():
            bounds = (100, 200, 608, 1080)
            # 1. F9 pressed
            win = helpers.make_mocked_game_window(bounds=bounds, f9_pressed=True)
            with helpers.patch_window_sleep(), self.assertRaises(WindowUnavailable):
                win.tap(bounds, (0.5, 0.5), jitter=0.0)
            self.assertEqual(win._test_state["mouse_events"], [])

            # 2. Focus lost
            win = helpers.make_mocked_game_window(bounds=bounds, foreground=False)
            with helpers.patch_window_sleep(), self.assertRaises(WindowUnavailable):
                win.tap(bounds, (0.5, 0.5), jitter=0.0)
            self.assertEqual(win._test_state["mouse_events"], [])

            # 3. Not owned (occluded)
            win = helpers.make_mocked_game_window(bounds=bounds, owns=False)
            with helpers.patch_window_sleep(), self.assertRaises(WindowUnavailable):
                win.tap(bounds, (0.5, 0.5), jitter=0.0)
            self.assertEqual(win._test_state["mouse_events"], [])

            # 4. Bounds shifted
            win = helpers.make_mocked_game_window(bounds=(120, 200, 608, 1080))
            with helpers.patch_window_sleep(), self.assertRaises(WindowUnavailable):
                win.tap(bounds, (0.5, 0.5), jitter=0.0)
            self.assertEqual(win._test_state["mouse_events"], [])

    def test_T2_F1_03_drag_releases_lmb_in_finally_on_mid_drag_f9(self):
        WindowUnavailable = helpers.require_symbol("live_window", "WindowUnavailable")
        with helpers.forbid_win32_calls():
            win = helpers.make_mocked_game_window(bounds=(100, 200, 608, 1080))
            step_counter = {"n": 0}

            def _sleep_and_trigger(_delay):
                step_counter["n"] += 1
                if step_counter["n"] >= 5:
                    win._test_state["f9_pressed"] = True

            with helpers.patch_window_sleep(side_effect=_sleep_and_trigger):
                with self.assertRaises(WindowUnavailable):
                    win.drag((100, 200, 608, 1080), (0.2, 0.8), (0.7, 0.3), steps=14, jitter=0.0)

            self.assertEqual(win._test_state["mouse_events"], [0x0002, 0x0004])

    def test_T2_F1_04_drag_releases_lmb_in_finally_on_win32_exception(self):
        with helpers.forbid_win32_calls():
            win = helpers.make_mocked_game_window(bounds=(100, 200, 608, 1080))
            orig_set_cursor = win.user.SetCursorPos.side_effect
            calls = {"n": 0}

            def _fail_on_step_3(x, y):
                calls["n"] += 1
                if calls["n"] >= 4:
                    raise OSError("Injected SetCursorPos error")
                return orig_set_cursor(x, y)

            win.user.SetCursorPos.side_effect = _fail_on_step_3
            with helpers.patch_window_sleep(), self.assertRaises(OSError):
                win.drag((100, 200, 608, 1080), (0.2, 0.8), (0.7, 0.3), steps=14, jitter=0.0)

            self.assertEqual(win._test_state["mouse_events"], [0x0002, 0x0004])

    def test_T2_F1_05_bounds_rejects_too_small_client_rect(self):
        WindowUnavailable = helpers.require_symbol("live_window", "WindowUnavailable")
        with helpers.forbid_win32_calls():
            win = helpers.make_mocked_game_window(bounds=(0, 0, 100, 200))
            with self.assertRaises(WindowUnavailable):
                win.bounds()


class TestF2CaptureCliTier1(unittest.TestCase):
    def test_T1_F2_01_check_with_mocked_window_present(self):
        helpers.require_module("capture_cli")
        rc, stdout, stderr, calls = helpers.run_cli_with_mocked_window(
            "capture_cli.py",
            ["--check"],
            present=True,
            title="Clash Royale - test",
            bounds=(0, 0, 608, 1094),
        )
        self.assertEqual(rc, 0, f"stderr={stderr}")
        self.assertIn("Clash Royale - test", stdout)
        self.assertIn("608x1094", stdout)
        ops = {c["op"] for c in calls}
        self.assertTrue(ops.isdisjoint({"tap", "drag", "play_card", "mouse_event", "focus"}))

    def test_T1_F2_02_snap_saves_png(self):
        helpers.require_module("capture_cli")
        frame_rgb = np.full((1094, 608, 3), [210, 50, 30], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "snap.png"
            rc, stdout, stderr, _calls = helpers.run_cli_with_mocked_window(
                "capture_cli.py",
                ["--snap", str(out_png)],
                present=True,
                bounds=(0, 0, 608, 1094),
                frame_rgb=frame_rgb,
            )
            self.assertEqual(rc, 0, f"stdout={stdout}\nstderr={stderr}")
            self.assertTrue(out_png.is_file())
            loaded = cv2.imread(str(out_png))
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.shape, (1094, 608, 3))
            self.assertEqual(loaded[0, 0].tolist(), [30, 50, 210])

    @needs_recordings
    def test_T1_F2_03_extract_video_crops_616x1130_mp4(self):
        helpers.require_module("capture_cli")
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "frame.png"
            proc = helpers.run_python_cli(
                "capture_cli.py",
                ["--extract-video", str(helpers.VIDEO_PATH), "--time", "5.0", "--out", str(out_png)],
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
            self.assertTrue(out_png.is_file())
            img = cv2.imread(str(out_png))
            self.assertIsNotNone(img)
            self.assertEqual(img.shape, (1094, 608, 3))

    def test_T1_F2_04_extract_video_pads_1080_and_preserves_1094_without_stretch(self):
        helpers.require_module("capture_cli")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Build a 608x1080 synthetic frame with a sharp horizontal split at y=540
            # (top half green, bottom half red) to verify bottom-padding with zero stretching.
            split_frame = np.zeros((1080, 608, 3), dtype=np.uint8)
            split_frame[:540, :] = (20, 200, 30)
            split_frame[540:, :] = (30, 40, 220)
            vid_1080 = helpers.write_synthetic_mp4(
                tmp_dir / "legacy_1080.mp4",
                size=(608, 1080),
                fps=10.0,
                frames_bgr=[split_frame] * 8,
            )
            out_png = tmp_dir / "legacy_out.png"
            proc = helpers.run_python_cli(
                "capture_cli.py",
                ["--extract-video", str(vid_1080), "--time", "0.1", "--out", str(out_png)],
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
            img = cv2.imread(str(out_png))
            self.assertIsNotNone(img)
            self.assertEqual(img.shape, (1094, 608, 3))
            # Unstretched boundary stays at y=539 (green) -> y=540 (red)
            self.assertGreater(int(img[535, 300, 1]), int(img[535, 300, 2]) + 80)
            self.assertGreater(int(img[544, 300, 2]), int(img[544, 300, 1]) + 80)

            # Native 608x1094 video is preserved at (1094, 608, 3)
            vid_1094 = helpers.write_synthetic_mp4(tmp_dir / "clean_1094.mp4", size=(608, 1094), fps=10.0, num_frames=8)
            out_1094 = tmp_dir / "clean_1094.png"
            proc2 = helpers.run_python_cli(
                "capture_cli.py",
                ["--extract-video", str(vid_1094), "--time", "0.1", "--out", str(out_1094)],
            )
            self.assertEqual(proc2.returncode, 0, f"stderr={proc2.stderr}")
            img2 = cv2.imread(str(out_1094))
            self.assertIsNotNone(img2)
            self.assertEqual(img2.shape, (1094, 608, 3))

    def test_T1_F2_05_help_documents_required_flags(self):
        helpers.require_module("capture_cli")
        proc = helpers.run_python_cli("capture_cli.py", ["--help"])
        self.assertEqual(proc.returncode, 0)
        text = proc.stdout + "\n" + proc.stderr
        for flag in ("--check", "--snap", "--extract-video", "--time", "--out"):
            self.assertIn(flag, text)


class TestF2CaptureCliTier2(unittest.TestCase):
    def test_T2_F2_01_check_when_window_absent(self):
        helpers.require_module("capture_cli")
        rc, stdout, stderr, _calls = helpers.run_cli_with_mocked_window(
            "capture_cli.py",
            ["--check"],
            present=False,
        )
        self.assertNotEqual(rc, 0)
        combined = stdout + "\n" + stderr
        self.assertNotIn("Traceback", combined)
        self.assertTrue(len(combined.strip()) > 0)

    def test_T2_F2_02_snap_when_capture_unavailable(self):
        helpers.require_module("capture_cli")
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "snap.png"
            rc, stdout, stderr, _calls = helpers.run_cli_with_mocked_window(
                "capture_cli.py",
                ["--snap", str(out_png)],
                present=True,
                capture_error="Occluded by another window",
            )
            self.assertNotEqual(rc, 0)
            self.assertFalse(out_png.exists())
            self.assertNotIn("Traceback", stdout + stderr)

    def test_T2_F2_03_extract_video_missing_file(self):
        helpers.require_module("capture_cli")
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "out.png"
            proc = helpers.run_python_cli(
                "capture_cli.py",
                ["--extract-video", str(Path(tmp) / "missing_does_not_exist.mp4"), "--time", "1.0", "--out", str(out_png)],
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(out_png.exists())
            self.assertNotIn("Traceback", proc.stderr)

    def test_T2_F2_04_extract_video_negative_and_out_of_duration_time(self):
        helpers.require_module("capture_cli")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            vid = helpers.write_synthetic_mp4(tmp_dir / "short.mp4", size=(616, 1130), fps=10.0, num_frames=10)
            for bad_t in ("-5.0", "99999.0"):
                out_png = tmp_dir / f"out_{bad_t}.png"
                proc = helpers.run_python_cli(
                    "capture_cli.py",
                    ["--extract-video", str(vid), "--time", bad_t, "--out", str(out_png)],
                )
                self.assertNotEqual(proc.returncode, 0)
                if out_png.exists():
                    self.assertGreater(out_png.stat().st_size, 0)

    def test_T2_F2_05_extract_video_missing_out_and_nested_snap_dir(self):
        helpers.require_module("capture_cli")
        proc = helpers.run_python_cli(
            "capture_cli.py",
            ["--extract-video", str(helpers.VIDEO_PATH), "--time", "1.0"],
        )
        self.assertNotEqual(proc.returncode, 0)

        with tempfile.TemporaryDirectory() as tmp:
            nested_png = Path(tmp) / "nested" / "sub" / "snap.png"
            rc, _stdout, stderr, _calls = helpers.run_cli_with_mocked_window(
                "capture_cli.py",
                ["--snap", str(nested_png)],
                present=True,
                bounds=(0, 0, 608, 1094),
            )
            self.assertEqual(rc, 0, f"stderr={stderr}")
            self.assertTrue(nested_png.is_file())


if __name__ == "__main__":
    unittest.main()
