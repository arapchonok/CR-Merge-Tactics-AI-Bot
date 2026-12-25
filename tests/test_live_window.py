import contextlib
import ctypes as ct
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

import capture_cli
from live_window import (
    INPUT_MOUSE,
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MOVE_ABS,
    GameWindow,
    Input,
    WindowUnavailable,
)


class WindowFocusTests(unittest.TestCase):
    def setUp(self):
        self.window = GameWindow.__new__(GameWindow)
        self.window.handle = None
        self.window.user = Mock()
        self.window.enumerator = lambda callback: callback
        self.titles = {11: "Clash Royale - First", 22: "Clash Royale - Second", 33: "Other"}
        self.window.title = self.titles.__getitem__
        self.window.user.EnumWindows.side_effect = lambda callback, _: [callback(handle, 0) for handle in self.titles]
        self.window.user.IsWindow.side_effect = self.titles.__contains__
        self.window.user.IsWindowVisible.return_value = True
        self.window.user.IsIconic.return_value = False
        self.window.user.GetForegroundWindow.return_value = 33

    def test_multiple_windows_require_foreground_choice_and_pin_it(self):
        self.assertFalse(self.window.focus())
        self.window.user.keybd_event.assert_not_called()
        self.window.user.GetForegroundWindow.return_value = 22
        self.assertTrue(self.window.focus())
        self.window.user.SetForegroundWindow.assert_not_called()
        self.window.user.GetForegroundWindow.return_value = 11
        self.assertEqual(self.window.find(), 22)

    def test_a_hidden_cached_window_is_discarded(self):
        self.window.handle = 11
        self.window.user.IsWindowVisible.side_effect = lambda handle: handle != 11
        self.assertEqual(self.window.find(), 22)

    @patch("live_window.sleep")
    def test_restore_and_raise_the_only_game_window(self, sleep):
        del self.titles[22]
        self.window.user.IsIconic.return_value = True

        def raise_window(handle):
            self.window.user.GetForegroundWindow.return_value = handle
            self.window.user.IsIconic.return_value = False

        self.window.user.SetForegroundWindow.side_effect = raise_window
        self.assertTrue(self.window.focus())
        self.window.user.ShowWindow.assert_called_once_with(11, 9)
        self.window.user.BringWindowToTop.assert_called_once_with(11)
        sleep.assert_called_once_with(0.08)

    def test_foreground_lock_failure_releases_alt_and_blocks_capture(self):
        del self.titles[22]
        self.window.user.SetForegroundWindow.return_value = False
        self.assertFalse(self.window.focus())
        self.assertEqual(self.window.user.keybd_event.call_args_list,
                         [call(0x12, 0, 0, 0), call(0x12, 0, 2, 0)])
        with self.assertRaises(WindowUnavailable):
            self.window.capture()

    def test_focus_releases_alt_if_windows_call_raises(self):
        del self.titles[22]
        self.window.user.SetForegroundWindow.side_effect = OSError("foreground denied")
        with self.assertRaises(OSError):
            self.window.focus()
        self.window.user.keybd_event.assert_called_with(0x12, 0, 2, 0)


class WindowInputTests(unittest.TestCase):
    def setUp(self):
        self.window = GameWindow.__new__(GameWindow)
        self.window.handle = 11
        self.window.user = Mock()
        self.bounds = (100, 50, 608, 1080)
        self.cursor = [15, 25]

        self.window.user.GetForegroundWindow.return_value = 11
        self.window.user.IsIconic.return_value = False
        self.window.user.GetAsyncKeyState.return_value = 0
        self.window.user.WindowFromPoint.return_value = 111
        self.window.user.GetAncestor.return_value = 11

        def get_client_rect(_handle, rect_ptr):
            rect_ptr._obj.left = 0
            rect_ptr._obj.top = 0
            rect_ptr._obj.right = self.bounds[2]
            rect_ptr._obj.bottom = self.bounds[3]
            return True

        def client_to_screen(_handle, pt_ptr):
            pt_ptr._obj.x = self.bounds[0]
            pt_ptr._obj.y = self.bounds[1]
            return True

        def set_cursor_pos(x, y):
            self.cursor = [x, y]
            return True

        def get_cursor_pos(pt_ptr):
            pt_ptr._obj.x, pt_ptr._obj.y = self.cursor
            return True

        self.window.user.GetClientRect.side_effect = get_client_rect
        self.window.user.ClientToScreen.side_effect = client_to_screen
        self.window.user.SetCursorPos.side_effect = set_cursor_pos
        self.window.user.GetCursorPos.side_effect = get_cursor_pos

    @patch("live_window.sleep")
    def test_tap_clicks_expected_pixel_without_restoring_cursor(self, mock_sleep):
        self.window.tap(self.bounds, (0.5, 0.25), jitter=0.0, hold_s=0.035, restore_cursor=False)

        expected = (100 + round(0.5 * 607), 50 + round(0.25 * 1079))
        self.window.user.SetCursorPos.assert_called_once_with(*expected)
        self.assertEqual(
            self.window.user.mouse_event.call_args_list,
            [call(0x0002, 0, 0, 0, 0), call(0x0004, 0, 0, 0, 0)],
        )
        mock_sleep.assert_called_once_with(0.035)
        self.window.user.GetCursorPos.assert_not_called()

    @patch("live_window.sleep")
    @patch("live_window.random.uniform", side_effect=[-0.5, 0.5])
    def test_tap_clamps_jittered_coordinates_to_safe_bounds(self, _mock_uniform, _mock_sleep):
        self.window.tap(self.bounds, (0.0, 1.0), jitter=0.01)

        expected = (100 + round(0.01 * 607), 50 + round(0.99 * 1079))
        self.window.user.SetCursorPos.assert_called_once_with(*expected)

    @patch("live_window.sleep")
    def test_tap_restore_cursor_respects_external_movement(self, mock_sleep):
        self.window.tap(self.bounds, (0.5, 0.5), jitter=0.0, restore_cursor=True)
        self.assertEqual(self.cursor, [15, 25])

        def move_externally(_delay):
            self.cursor = [777, 888]

        mock_sleep.side_effect = move_externally
        self.window.tap(self.bounds, (0.5, 0.5), jitter=0.0, restore_cursor=True)
        self.assertEqual(self.cursor, [777, 888])

    @patch("live_window.sleep")
    def test_tap_aborts_before_click_on_f9_focus_bounds_or_occlusion(self, _mock_sleep):
        # F9 pressed
        self.window.user.GetAsyncKeyState.return_value = 0x8000
        with self.assertRaises(WindowUnavailable):
            self.window.tap(self.bounds, (0.5, 0.5), jitter=0.0)
        self.window.user.mouse_event.assert_not_called()

        # Focus lost
        self.window.user.GetAsyncKeyState.return_value = 0
        self.window.user.GetForegroundWindow.return_value = 99
        with self.assertRaises(WindowUnavailable):
            self.window.tap(self.bounds, (0.5, 0.5), jitter=0.0)
        self.window.user.mouse_event.assert_not_called()

        # Bounds shifted
        self.window.user.GetForegroundWindow.return_value = 11
        with self.assertRaises(WindowUnavailable):
            self.window.tap((120, 50, 608, 1080), (0.5, 0.5), jitter=0.0)
        self.window.user.mouse_event.assert_not_called()

        # Occluded (owns returns False)
        self.window.user.GetAncestor.return_value = 99
        with self.assertRaises(WindowUnavailable):
            self.window.tap(self.bounds, (0.5, 0.5), jitter=0.0)
        self.window.user.mouse_event.assert_not_called()

    @patch("live_window.sleep")
    def test_tap_releases_lmb_in_finally_on_exception_and_mid_hold_f9(self, mock_sleep):
        mock_sleep.side_effect = RuntimeError("sleep interrupted")
        with self.assertRaises(RuntimeError):
            self.window.tap(self.bounds, (0.5, 0.5), jitter=0.0)
        self.assertEqual(
            self.window.user.mouse_event.call_args_list,
            [call(0x0002, 0, 0, 0, 0), call(0x0004, 0, 0, 0, 0)],
        )

        self.window.user.mouse_event.reset_mock()
        mock_sleep.side_effect = lambda _d: setattr(self.window.user.GetAsyncKeyState, "return_value", 0x8000)
        with self.assertRaises(WindowUnavailable):
            self.window.tap(self.bounds, (0.5, 0.5), jitter=0.0)
        self.assertEqual(
            self.window.user.mouse_event.call_args_list,
            [call(0x0002, 0, 0, 0, 0), call(0x0004, 0, 0, 0, 0)],
        )

    @patch("live_window.sleep")
    def test_tap_setcursorpos_failure_does_not_click(self, _mock_sleep):
        self.window.user.SetCursorPos.side_effect = None
        self.window.user.SetCursorPos.return_value = False
        with self.assertRaises(WindowUnavailable):
            self.window.tap(self.bounds, (0.5, 0.5), jitter=0.0)
        self.window.user.mouse_event.assert_not_called()

    @patch("live_window.sleep")
    def test_drag_executes_eased_arc_trajectory_and_holds(self, mock_sleep):
        self.window.drag(
            self.bounds,
            (0.2, 0.8),
            (0.7, 0.3),
            duration_s=0.22,
            steps=14,
            jitter=0.0,
            hold_start_s=0.05,
            hold_end_s=0.06,
            restore_cursor=False,
        )

        pts = [c.args for c in self.window.user.SetCursorPos.call_args_list]
        self.assertEqual(len(pts), 15)  # start + 14 steps
        expected_start = (100 + round(0.2 * 607), 50 + round(0.8 * 1079))
        expected_end = (100 + round(0.7 * 607), 50 + round(0.3 * 1079))
        self.assertEqual(pts[0], expected_start)
        self.assertEqual(pts[-1], expected_end)

        x0, y0, w, h = self.bounds
        for px, py in pts:
            self.assertGreaterEqual(px, x0)
            self.assertLess(px, x0 + w)
            self.assertGreaterEqual(py, y0)
            self.assertLess(py, y0 + h)

        # Verify perpendicular arc produces non-collinear intermediate waypoints
        sx, sy = expected_start
        ex, ey = expected_end
        cross_products = [abs((px - sx) * (ey - sy) - (py - sy) * (ex - sx)) for px, py in pts[1:-1]]
        self.assertTrue(any(cp > 0 for cp in cross_products))

        self.assertEqual(
            self.window.user.mouse_event.call_args_list,
            [call(0x0002, 0, 0, 0, 0), call(0x0004, 0, 0, 0, 0)],
        )
        sleep_args = [c.args[0] for c in mock_sleep.call_args_list]
        self.assertEqual(len(sleep_args), 16)  # hold_start + 14 step delays + hold_end
        self.assertAlmostEqual(sleep_args[0], 0.05)
        self.assertAlmostEqual(sleep_args[-1], 0.06)
        for d in sleep_args[1:-1]:
            self.assertAlmostEqual(d, 0.22 / 14)

    @patch("live_window.sleep")
    def test_drag_releases_lmb_in_finally_on_mid_drag_f9(self, _mock_sleep):
        calls = {"n": 0}

        def f9_on_step_5(code):
            if code == 0x78:
                calls["n"] += 1
                return 0x8000 if calls["n"] >= 6 else 0
            return 0

        self.window.user.GetAsyncKeyState.side_effect = f9_on_step_5
        with self.assertRaises(WindowUnavailable):
            self.window.drag(self.bounds, (0.2, 0.8), (0.7, 0.3), steps=14, jitter=0.0)

        self.assertLess(self.window.user.SetCursorPos.call_count, 15)
        self.assertEqual(
            self.window.user.mouse_event.call_args_list,
            [call(0x0002, 0, 0, 0, 0), call(0x0004, 0, 0, 0, 0)],
        )

    @patch("live_window.sleep")
    def test_drag_releases_lmb_in_finally_on_mid_drag_exception(self, mock_sleep):
        count = {"n": 0}

        def fail_on_step_4(_delay):
            count["n"] += 1
            if count["n"] == 4:
                raise RuntimeError("injected drag failure")

        mock_sleep.side_effect = fail_on_step_4
        with self.assertRaises(RuntimeError):
            self.window.drag(self.bounds, (0.2, 0.8), (0.7, 0.3), steps=14, jitter=0.0)

        self.assertEqual(
            self.window.user.mouse_event.call_args_list,
            [call(0x0002, 0, 0, 0, 0), call(0x0004, 0, 0, 0, 0)],
        )

    @patch("live_window.sleep")
    def test_drag_releases_lmb_on_mid_drag_focus_bounds_or_owns_failure(self, _mock_sleep):
        # Focus loss on step 3
        fg_calls = {"n": 0}

        def lose_focus():
            fg_calls["n"] += 1
            return 99 if fg_calls["n"] >= 4 else 11

        self.window.user.GetForegroundWindow.side_effect = lose_focus
        with self.assertRaises(WindowUnavailable):
            self.window.drag(self.bounds, (0.2, 0.8), (0.7, 0.3), steps=14, jitter=0.0)
        self.assertEqual(
            self.window.user.mouse_event.call_args_list,
            [call(0x0002, 0, 0, 0, 0), call(0x0004, 0, 0, 0, 0)],
        )

        # Occlusion on step 3
        self.window.user.mouse_event.reset_mock()
        self.window.user.GetForegroundWindow.side_effect = None
        self.window.user.GetForegroundWindow.return_value = 11
        anc_calls = {"n": 0}

        def occlude(_child, _flag):
            anc_calls["n"] += 1
            return 99 if anc_calls["n"] >= 5 else 11

        self.window.user.GetAncestor.side_effect = occlude
        with self.assertRaises(WindowUnavailable):
            self.window.drag(self.bounds, (0.2, 0.8), (0.7, 0.3), steps=14, jitter=0.0)
        self.assertEqual(
            self.window.user.mouse_event.call_args_list,
            [call(0x0002, 0, 0, 0, 0), call(0x0004, 0, 0, 0, 0)],
        )

        # Bounds shift on step 3
        self.window.user.mouse_event.reset_mock()
        self.window.user.GetAncestor.side_effect = None
        self.window.user.GetAncestor.return_value = 11
        expected_bounds = self.bounds
        bounds_calls = {"n": 0}

        def shift_bounds_on_step_3(_delay):
            bounds_calls["n"] += 1
            if bounds_calls["n"] == 3:
                self.bounds = (120, 50, 608, 1080)

        _mock_sleep.side_effect = shift_bounds_on_step_3
        with self.assertRaises(WindowUnavailable):
            self.window.drag(expected_bounds, (0.2, 0.8), (0.7, 0.3), steps=14, jitter=0.0)
        self.bounds = expected_bounds
        self.assertEqual(
            self.window.user.mouse_event.call_args_list,
            [call(0x0002, 0, 0, 0, 0), call(0x0004, 0, 0, 0, 0)],
        )

    @patch("live_window.sleep")
    def test_drag_aborts_before_lmb_down_when_end_not_owned(self, _mock_sleep):
        end_px = (100 + round(0.7 * 607), 50 + round(0.3 * 1079))

        def window_from_point(pt):
            return 0 if (pt.x, pt.y) == end_px else 111

        self.window.user.WindowFromPoint.side_effect = window_from_point
        with self.assertRaises(WindowUnavailable):
            self.window.drag(self.bounds, (0.2, 0.8), (0.7, 0.3), jitter=0.0)
        self.window.user.mouse_event.assert_not_called()

    @patch("live_window.sleep")
    def test_drag_restore_cursor_restores_initial_position_after_release(self, _mock_sleep):
        events: list[str] = []
        orig_set_cursor = self.window.user.SetCursorPos.side_effect

        def track_mouse(flags, *_args):
            events.append(f"mouse:{flags}")

        def track_cursor(x, y):
            events.append(f"cursor:{x},{y}")
            return orig_set_cursor(x, y)

        self.window.user.mouse_event.side_effect = track_mouse
        self.window.user.SetCursorPos.side_effect = track_cursor

        self.window.drag(self.bounds, (0.2, 0.8), (0.7, 0.3), steps=4, jitter=0.0, restore_cursor=True)
        self.assertEqual(self.cursor, [15, 25])
        self.assertEqual(events[-2:], ["mouse:4", "cursor:15,25"])

    @patch("live_window.sleep")
    def test_tap_and_drag_reject_nonfinite_coordinates_and_jitter(self, _mock_sleep):
        bad_vals = (float("nan"), float("inf"), float("-inf"))
        for bad in bad_vals:
            with self.assertRaises(ValueError):
                self.window.tap(self.bounds, (bad, 0.5), jitter=0.0)
            with self.assertRaises(ValueError):
                self.window.tap(self.bounds, (0.5, bad), jitter=0.0)
            with self.assertRaises(ValueError):
                self.window.tap(self.bounds, (0.5, 0.5), jitter=bad)
            with self.assertRaises(ValueError):
                self.window.drag(self.bounds, (bad, 0.5), (0.5, 0.5), jitter=0.0)
            with self.assertRaises(ValueError):
                self.window.drag(self.bounds, (0.5, 0.5), (0.5, bad), jitter=0.0)
            with self.assertRaises(ValueError):
                self.window.drag(self.bounds, (0.2, 0.8), (0.7, 0.3), jitter=bad)

        self.window.user.SetCursorPos.assert_not_called()
        self.window.user.mouse_event.assert_not_called()

    @patch("live_window.sleep")
    def test_T5_drag_negative_multimonitor_bounds_and_mid_drag_setcursorpos_error(self, _mock_sleep):
        # Negative multi-monitor bounds + edge kwargs (steps=0, duration_s=0.0, jitter=-0.1, GetCursorPos=False)
        neg_bounds = (-1920, -100, 608, 1080)
        self.bounds = neg_bounds
        self.window.user.GetCursorPos.return_value = False
        self.window.user.GetCursorPos.side_effect = None

        self.window.drag(
            neg_bounds,
            (0.2, 0.8),
            (0.7, 0.3),
            duration_s=0.0,
            steps=0,
            jitter=-0.1,
            hold_start_s=0.0,
            hold_end_s=0.0,
            restore_cursor=True,
        )
        pts = [c.args for c in self.window.user.SetCursorPos.call_args_list]
        self.assertGreaterEqual(len(pts), 2)
        for px, py in pts:
            self.assertTrue(-1920 <= px < -1920 + 608)
            self.assertTrue(-100 <= py < -100 + 1080)
        self.assertEqual(
            self.window.user.mouse_event.call_args_list,
            [call(0x0002, 0, 0, 0, 0), call(0x0004, 0, 0, 0, 0)],
        )

        # Mid-drag SetCursorPos returning False must raise WindowUnavailable and STILL release LMB
        self.window.user.mouse_event.reset_mock()
        cursor_calls = {"n": 0}

        def fail_second_move(x, y):
            cursor_calls["n"] += 1
            return cursor_calls["n"] == 1

        self.window.user.SetCursorPos.side_effect = fail_second_move
        with self.assertRaises(WindowUnavailable):
            self.window.drag(neg_bounds, (0.2, 0.8), (0.7, 0.3), steps=5, jitter=0.0)
        self.assertEqual(
            self.window.user.mouse_event.call_args_list,
            [call(0x0002, 0, 0, 0, 0), call(0x0004, 0, 0, 0, 0)],
        )

    @patch("live_window.sleep")
    def test_drag_defaults_and_start_micro_shift_for_android_touch_slop(self, mock_sleep):
        self.window.drag(self.bounds, (0.2, 0.8), (0.7, 0.3), jitter=0.0)

        pts = [c.args for c in self.window.user.SetCursorPos.call_args_list]
        self.assertEqual(len(pts), 19)  # start + 18 default steps
        sleep_args = [c.args[0] for c in mock_sleep.call_args_list]
        self.assertEqual(len(sleep_args), 20)  # hold_start + 18 steps + hold_end
        self.assertAlmostEqual(sleep_args[0], 0.08)
        self.assertAlmostEqual(sleep_args[-1], 0.08)
        for d in sleep_args[1:-1]:
            self.assertAlmostEqual(d, 0.28 / 18)

        # First 2 steps perform short micro-shifts off start_px to transition tap -> drag
        d1_from_start = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
        d2_from_start = math.hypot(pts[2][0] - pts[0][0], pts[2][1] - pts[0][1])
        step_deltas = [
            math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
            for i in range(len(pts) - 1)
        ]
        self.assertGreaterEqual(d1_from_start, 2.0)
        self.assertLessEqual(d1_from_start, 9.0)
        self.assertGreaterEqual(d2_from_start, 10.0)
        self.assertLessEqual(d2_from_start, 20.0)
        self.assertLess(step_deltas[0], max(step_deltas))
        self.assertLess(step_deltas[1], max(step_deltas))

        # Short item-equip drag still moves off start_px immediately on step 1
        self.window.user.SetCursorPos.reset_mock()
        self.window.drag(self.bounds, (0.50, 0.50), (0.55, 0.46), jitter=0.0)
        short_pts = [c.args for c in self.window.user.SetCursorPos.call_args_list]
        self.assertNotEqual(short_pts[1], short_pts[0])
        self.assertNotEqual(short_pts[2], short_pts[1])

    @patch("live_window.sleep")
    def test_send_input_sends_hardware_move_on_every_drag_step_and_virtual_desktop_coords(self, _mock_sleep):
        vx, vy, vw, vh = -1920, -120, 3840, 1200
        metrics = {76: vx, 77: vy, 78: vw, 79: vh}
        self.window.user.GetSystemMetrics.side_effect = metrics.get
        sent_events: list[tuple[int, int, int, int, int]] = []

        def fake_send_input(count, input_ptr, cb_size):
            self.assertEqual(count, 1)
            self.assertEqual(cb_size, ct.sizeof(Input))
            inp = input_ptr._obj
            mi = inp.union.mi
            sent_events.append((int(inp.type), int(mi.dwFlags), int(mi.dx), int(mi.dy), int(cb_size)))
            return 1

        self.window.user.SendInput.side_effect = fake_send_input

        neg_bounds = (-900, 40, 608, 1080)
        self.bounds = neg_bounds
        self.window.drag(neg_bounds, (0.2, 0.8), (0.7, 0.3), steps=6, jitter=0.0)

        cursor_pts = [c.args for c in self.window.user.SetCursorPos.call_args_list]
        self.assertEqual(len(cursor_pts), 7)  # start + 6 steps
        # Expected SendInput sequence: MOVE(start), LEFTDOWN, 6x MOVE(step), LEFTUP = 9 events
        self.assertEqual(len(sent_events), 9)
        self.window.user.mouse_event.assert_not_called()

        for ev_type, *_ in sent_events:
            self.assertEqual(ev_type, INPUT_MOUSE)

        self.assertEqual(sent_events[0][1], MOUSEEVENTF_MOVE_ABS)
        self.assertEqual(sent_events[1][1], MOUSEEVENTF_LEFTDOWN)
        for idx in range(2, 8):
            self.assertEqual(sent_events[idx][1], MOUSEEVENTF_MOVE_ABS)
        self.assertEqual(sent_events[8][1], MOUSEEVENTF_LEFTUP)

        # Verify every MOVE event's normalized virtual-desktop coordinates invert back to exact pixel
        move_events = [sent_events[0], *sent_events[2:8]]
        for (px, py), (_t, _flags, ax, ay, _sz) in zip(cursor_pts, move_events):
            self.assertTrue(0 <= ax <= 65535)
            self.assertTrue(0 <= ay <= 65535)
            self.assertEqual(vx + (ax * vw) // 65536, px)
            self.assertEqual(vy + (ay * vh) // 65536, py)

        # Verify tap() also emits MOVE_ABS -> LEFTDOWN -> LEFTUP via SendInput
        sent_events.clear()
        self.window.tap(neg_bounds, (0.5, 0.5), jitter=0.0)
        self.assertEqual(
            [ev[1] for ev in sent_events],
            [MOUSEEVENTF_MOVE_ABS, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP],
        )
        self.window.user.mouse_event.assert_not_called()

    @patch("live_window.sleep")
    def test_send_input_drag_guarantees_leftup_in_finally_on_f9_error_and_zero_return(self, mock_sleep):
        self.window.user.GetSystemMetrics.side_effect = {76: 0, 77: 0, 78: 1920, 79: 1080}.get
        flags_sent: list[int] = []

        def record_send_input(_count, input_ptr, _cb_size):
            flags_sent.append(int(input_ptr._obj.union.mi.dwFlags))
            return 1

        self.window.user.SendInput.side_effect = record_send_input

        # 1. Mid-drag F9 abort still emits MOUSEEVENTF_LEFTUP via SendInput
        f9_calls = {"n": 0}

        def f9_mid_drag(code):
            if code == 0x78:
                f9_calls["n"] += 1
                return 0x8000 if f9_calls["n"] >= 5 else 0
            return 0

        self.window.user.GetAsyncKeyState.side_effect = f9_mid_drag
        with self.assertRaises(WindowUnavailable):
            self.window.drag(self.bounds, (0.2, 0.8), (0.7, 0.3), steps=10, jitter=0.0)
        self.assertIn(MOUSEEVENTF_LEFTDOWN, flags_sent)
        self.assertEqual(flags_sent[-1], MOUSEEVENTF_LEFTUP)

        # 2. Mid-drag exception still emits MOUSEEVENTF_LEFTUP via SendInput
        flags_sent.clear()
        self.window.user.GetAsyncKeyState.side_effect = None
        self.window.user.GetAsyncKeyState.return_value = 0
        slp = {"n": 0}

        def boom(_d):
            slp["n"] += 1
            if slp["n"] == 3:
                raise RuntimeError("mid-drag crash")

        mock_sleep.side_effect = boom
        with self.assertRaises(RuntimeError):
            self.window.drag(self.bounds, (0.2, 0.8), (0.7, 0.3), steps=10, jitter=0.0)
        self.assertIn(MOUSEEVENTF_LEFTDOWN, flags_sent)
        self.assertEqual(flags_sent[-1], MOUSEEVENTF_LEFTUP)

        # 3. If SendInput returns 0 on LEFTUP, falls back to mouse_event(LEFTUP) so button never sticks
        mock_sleep.side_effect = None

        def fail_on_up(_count, input_ptr, _cb_size):
            fl = int(input_ptr._obj.union.mi.dwFlags)
            flags_sent.append(fl)
            return 0 if fl == MOUSEEVENTF_LEFTUP else 1

        self.window.user.SendInput.side_effect = fail_on_up
        self.window.tap(self.bounds, (0.5, 0.5), jitter=0.0)
        self.window.user.mouse_event.assert_called_once_with(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)

    @patch("live_window.sleep")
    def test_humanized_drag_20_consecutive_calls_produce_20_unique_trajectories_and_fitts_scaling(
        self, mock_sleep
    ):
        x0, y0, w, h = self.bounds
        min_x = x0 + round(0.01 * (w - 1))
        max_x = x0 + round(0.99 * (w - 1))
        min_y = y0 + round(0.01 * (h - 1))
        max_y = y0 + round(0.99 * (h - 1))

        start_norm = (0.28, 0.80)
        end_norm = (0.62, 0.59)
        nom_start = (x0 + round(start_norm[0] * (w - 1)), y0 + round(start_norm[1] * (h - 1)))
        nom_end = (x0 + round(end_norm[0] * (w - 1)), y0 + round(end_norm[1] * (h - 1)))

        trajectories: list[tuple[tuple[int, int], ...]] = []
        step_counts: list[int] = []
        total_sleeps: list[float] = []
        hold_starts: list[float] = []
        hold_ends: list[float] = []
        start_end_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []

        for _ in range(20):
            self.window.user.SetCursorPos.reset_mock()
            self.window.user.mouse_event.reset_mock()
            mock_sleep.reset_mock()

            # Default live mode (jitter=0.007 > 0)
            self.window.drag(self.bounds, start_norm, end_norm)

            pts = tuple(c.args for c in self.window.user.SetCursorPos.call_args_list)
            sleeps = [float(c.args[0]) for c in mock_sleep.call_args_list]
            self.assertGreaterEqual(len(pts), 13)  # start + >=12 waypoints
            self.assertEqual(len(sleeps), len(pts) + 1)  # hold_start + steps + hold_end
            self.assertEqual(
                self.window.user.mouse_event.call_args_list,
                [call(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0), call(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)],
            )

            # All waypoints strictly within safe [0.01, 0.99] client bounds
            for px, py in pts:
                self.assertTrue(min_x <= px <= max_x, f"px={px} out of [{min_x}, {max_x}]")
                self.assertTrue(min_y <= py <= max_y, f"py={py} out of [{min_y}, {max_y}]")

            # Start/end stay strictly inside safe hex/bench hitbox around nominal centers
            self.assertLessEqual(abs(pts[0][0] - nom_start[0]), 8)
            self.assertLessEqual(abs(pts[0][1] - nom_start[1]), 12)
            self.assertLessEqual(abs(pts[-1][0] - nom_end[0]), 8)
            self.assertLessEqual(abs(pts[-1][1] - nom_end[1]), 12)

            # Non-uniform per-step sleep intervals within each swipe
            per_step_sleeps = sleeps[1:-1]
            self.assertGreater(len({round(d, 7) for d in per_step_sleeps}), 5)

            trajectories.append(pts)
            step_counts.append(len(pts) - 1)
            total_sleeps.append(round(sum(sleeps), 9))
            hold_starts.append(round(sleeps[0], 9))
            hold_ends.append(round(sleeps[-1], 9))
            start_end_pairs.append((pts[0], pts[-1]))

        # Every single trajectory and timing across 20 identical (start, end) drags is distinct
        self.assertEqual(len(set(trajectories)), 20)
        self.assertGreaterEqual(len(set(step_counts)), 4)
        self.assertEqual(len(set(total_sleeps)), 20)
        self.assertEqual(len(set(hold_starts)), 20)
        self.assertEqual(len(set(hold_ends)), 20)
        for idx in range(1, len(start_end_pairs)):
            self.assertNotEqual(start_end_pairs[idx], start_end_pairs[idx - 1])

        # Fitts's Law scaling: long drags take longer and use more steps on average than short drags
        short_durations: list[float] = []
        short_steps: list[int] = []
        long_durations: list[float] = []
        long_steps: list[int] = []
        for _ in range(20):
            mock_sleep.reset_mock()
            self.window.user.SetCursorPos.reset_mock()
            self.window.drag(self.bounds, (0.50, 0.72), (0.50, 0.66))
            s_sleeps = [float(c.args[0]) for c in mock_sleep.call_args_list]
            short_durations.append(sum(s_sleeps[1:-1]))
            short_steps.append(self.window.user.SetCursorPos.call_count - 1)

            mock_sleep.reset_mock()
            self.window.user.SetCursorPos.reset_mock()
            self.window.drag(self.bounds, (0.18, 0.88), (0.78, 0.36))
            l_sleeps = [float(c.args[0]) for c in mock_sleep.call_args_list]
            long_durations.append(sum(l_sleeps[1:-1]))
            long_steps.append(self.window.user.SetCursorPos.call_count - 1)

        self.assertGreater(sum(long_durations) / 20.0, sum(short_durations) / 20.0)
        self.assertGreater(sum(long_steps) / 20.0, sum(short_steps) / 20.0)

        # Humanized tap() never repeats consecutive exact pixels, varies hold, and guarantees LEFTUP
        tap_pts: list[tuple[int, int]] = []
        tap_holds: list[float] = []
        for _ in range(20):
            self.window.user.SetCursorPos.reset_mock()
            self.window.user.mouse_event.reset_mock()
            mock_sleep.reset_mock()
            self.window.tap(self.bounds, (0.5, 0.5))
            pt = self.window.user.SetCursorPos.call_args.args
            hold = float(mock_sleep.call_args.args[0])
            self.assertTrue(min_x <= pt[0] <= max_x and min_y <= pt[1] <= max_y)
            self.assertAlmostEqual(hold, 0.035, delta=0.02)
            self.assertEqual(
                self.window.user.mouse_event.call_args_list,
                [call(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0), call(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)],
            )
            tap_pts.append(pt)
            tap_holds.append(round(hold, 9))

        for idx in range(1, len(tap_pts)):
            self.assertNotEqual(tap_pts[idx], tap_pts[idx - 1])
        self.assertEqual(len(set(tap_holds)), 20)


class WindowCaptureTests(unittest.TestCase):
    def setUp(self):
        self.window = GameWindow.__new__(GameWindow)
        self.window.handle = 11
        self.window.user = Mock()
        self.window.gdi = Mock()
        self.bounds = (100, 50, 608, 1094)
        self.buf = None
        self.bitblt_bgra = (10, 20, 30, 255)
        self.print_bgra = (200, 100, 50, 255)

        self.window.user.IsWindow.return_value = True
        self.window.user.IsWindowVisible.return_value = True
        self.window.user.IsIconic.return_value = False
        self.window.user.GetForegroundWindow.return_value = 11
        self.window.user.WindowFromPoint.return_value = 111
        self.window.user.GetAncestor.return_value = 11
        self.window.user.GetDC.return_value = 111
        self.window.user.ReleaseDC.return_value = 1
        self.window.user.PrintWindow.return_value = True

        def get_client_rect(_handle, rect_ptr):
            rect_ptr._obj.left = 0
            rect_ptr._obj.top = 0
            rect_ptr._obj.right = self.bounds[2]
            rect_ptr._obj.bottom = self.bounds[3]
            return True

        def client_to_screen(_handle, pt_ptr):
            pt_ptr._obj.x = self.bounds[0]
            pt_ptr._obj.y = self.bounds[1]
            return True

        self.window.user.GetClientRect.side_effect = get_client_rect
        self.window.user.ClientToScreen.side_effect = client_to_screen

        self.window.gdi.CreateCompatibleDC.return_value = 222
        self.window.gdi.SelectObject.return_value = 999
        self.window.gdi.DeleteObject.return_value = True
        self.window.gdi.DeleteDC.return_value = True
        self.window.gdi.GdiFlush.return_value = True

        def create_dib(_dc, info_ptr, _usage, pixels_ptr, _section, _offset):
            w = int(info_ptr._obj.width)
            h = abs(int(info_ptr._obj.height))
            self.buf = (ct.c_ubyte * (w * h * 4))()
            pixels_ptr._obj.value = ct.addressof(self.buf)
            return 333

        def fill_buffer(bgra):
            arr = np.ctypeslib.as_array(self.buf).reshape(-1, 4)
            arr[:, 0] = bgra[0]
            arr[:, 1] = bgra[1]
            arr[:, 2] = bgra[2]
            arr[:, 3] = bgra[3]

        def bitblt(*_args):
            fill_buffer(self.bitblt_bgra)
            return True

        def print_window(_hwnd, _dest, _flags):
            fill_buffer(self.print_bgra)
            return True

        self.window.gdi.CreateDIBSection.side_effect = create_dib
        self.window.gdi.BitBlt.side_effect = bitblt
        self.window.user.PrintWindow.side_effect = print_window

    def test_capture_require_focus_false_unfocused_uncovered_uses_bitblt(self):
        self.window.user.GetForegroundWindow.return_value = 99
        frame, got_bounds = self.window.capture(require_focus=False)

        self.assertEqual(got_bounds, self.bounds)
        self.assertEqual(frame.shape, (1094, 608, 3))
        self.assertEqual(frame[0, 0].tolist(), [30, 20, 10])
        self.window.gdi.BitBlt.assert_called_once()
        self.window.user.PrintWindow.assert_not_called()
        self.window.gdi.GdiFlush.assert_called_once()
        expected_pts = GameWindow._capture_sample_points(*self.bounds)
        queried = [(c.args[0].x, c.args[0].y) for c in self.window.user.WindowFromPoint.call_args_list]
        self.assertEqual(queried, list(expected_pts))
        self.window.gdi.SelectObject.assert_any_call(222, 999)
        self.window.gdi.DeleteObject.assert_called_once_with(333)
        self.window.gdi.DeleteDC.assert_called_once_with(222)
        self.window.user.ReleaseDC.assert_called_once_with(None, 111)

    def test_capture_require_focus_false_corner_occluded_uses_print_window_0x3(self):
        self.window.user.GetForegroundWindow.return_value = 99
        pts = GameWindow._capture_sample_points(*self.bounds)
        top_left_corner = pts[3]

        def window_from_point(pt):
            return 999 if (pt.x, pt.y) == top_left_corner else 111

        def get_ancestor(child, _flag):
            return 99 if child == 999 else 11

        self.window.user.WindowFromPoint.side_effect = window_from_point
        self.window.user.GetAncestor.side_effect = get_ancestor

        frame, got_bounds = self.window.capture(require_focus=False)

        self.assertEqual(got_bounds, self.bounds)
        self.assertEqual(frame.shape, (1094, 608, 3))
        self.assertEqual(frame[0, 0].tolist(), [50, 100, 200])
        self.window.gdi.BitBlt.assert_not_called()
        self.window.user.PrintWindow.assert_called_once_with(11, 222, 0x00000003)
        self.window.gdi.GdiFlush.assert_called_once()

    def test_capture_require_focus_false_print_window_fallback_and_failure(self):
        self.window.user.GetForegroundWindow.return_value = 99
        self.window.user.GetAncestor.return_value = 99

        def fallback_success(_hwnd, _dest, flags):
            if flags == 0x00000003:
                return False
            arr = np.ctypeslib.as_array(self.buf).reshape(-1, 4)
            arr[:, :3] = (200, 100, 50)
            return True

        self.window.user.PrintWindow.side_effect = fallback_success
        frame, _ = self.window.capture(require_focus=False)
        self.assertEqual(frame[0, 0].tolist(), [50, 100, 200])
        self.assertEqual(
            self.window.user.PrintWindow.call_args_list,
            [call(11, 222, 0x00000003), call(11, 222, 0x00000002)],
        )

        # Both PrintWindow flags returning False raises WindowUnavailable and cleans up GDI
        self.window.gdi.SelectObject.reset_mock()
        self.window.gdi.DeleteObject.reset_mock()
        self.window.gdi.DeleteDC.reset_mock()
        self.window.user.ReleaseDC.reset_mock()
        self.window.user.PrintWindow.side_effect = None
        self.window.user.PrintWindow.return_value = False
        with self.assertRaises(WindowUnavailable):
            self.window.capture(require_focus=False)
        self.assertEqual(
            self.window.gdi.SelectObject.call_args_list,
            [call(222, 333), call(222, 999)],
        )
        self.window.gdi.DeleteObject.assert_called_once_with(333)
        self.window.gdi.DeleteDC.assert_called_once_with(222)
        self.window.user.ReleaseDC.assert_called_once_with(None, 111)

        # Missing PrintWindow attribute on self.user raises WindowUnavailable cleanly with GDI cleanup
        self.window.gdi.SelectObject.reset_mock()
        self.window.gdi.DeleteObject.reset_mock()
        self.window.gdi.DeleteDC.reset_mock()
        self.window.user = SimpleNamespace(
            IsWindow=lambda _h: True,
            IsWindowVisible=lambda _h: True,
            IsIconic=lambda _h: False,
            GetClientRect=self.window.user.GetClientRect,
            ClientToScreen=self.window.user.ClientToScreen,
            WindowFromPoint=lambda _pt: 111,
            GetAncestor=lambda _c, _f: 99,
            GetDC=Mock(return_value=111),
            ReleaseDC=Mock(return_value=1),
        )
        with self.assertRaises(WindowUnavailable):
            self.window.capture(require_focus=False)
        self.window.gdi.SelectObject.assert_any_call(222, 999)
        self.window.gdi.DeleteObject.assert_called_once_with(333)
        self.window.gdi.DeleteDC.assert_called_once_with(222)
        self.window.user.ReleaseDC.assert_called_once_with(None, 111)

    def test_capture_require_focus_false_rejects_minimized_or_invisible(self):
        self.window.user.IsIconic.return_value = True
        with self.assertRaises(WindowUnavailable):
            self.window.capture(require_focus=False)
        self.window.user.GetDC.assert_not_called()

        self.window.user.IsIconic.return_value = False
        self.window.user.IsWindowVisible.return_value = False
        with self.assertRaises(WindowUnavailable):
            self.window.capture(require_focus=False)
        self.window.user.GetDC.assert_not_called()

        self.window.user.IsWindowVisible.return_value = True
        self.window.user.IsWindow.return_value = False
        with self.assertRaises(WindowUnavailable):
            self.window.capture(require_focus=False)
        self.window.user.GetDC.assert_not_called()

    def test_capture_require_focus_false_mid_capture_bounds_change_fails_while_focus_change_allowed(self):
        orig_bitblt = self.window.gdi.BitBlt.side_effect

        def mutate_bounds(*args):
            self.bounds = (110, 50, 608, 1094)
            return orig_bitblt(*args)

        self.window.gdi.BitBlt.side_effect = mutate_bounds
        with self.assertRaises(WindowUnavailable):
            self.window.capture(require_focus=False)
        self.window.gdi.DeleteObject.assert_called_once_with(333)
        self.window.gdi.DeleteDC.assert_called_once_with(222)
        self.window.user.ReleaseDC.assert_called_once_with(None, 111)

        # Mid-capture focus change is allowed when require_focus=False
        self.bounds = (100, 50, 608, 1094)

        def lose_focus(*args):
            self.window.user.GetForegroundWindow.return_value = 99
            return orig_bitblt(*args)

        self.window.gdi.BitBlt.side_effect = lose_focus
        frame, got_bounds = self.window.capture(require_focus=False)
        self.assertEqual(got_bounds, (100, 50, 608, 1094))
        self.assertEqual(frame.shape, (1094, 608, 3))

    def test_capture_require_focus_true_regression_and_sample_point_clamping(self):
        # Unfocused blocks capture()
        self.window.user.GetForegroundWindow.return_value = 99
        with self.assertRaises(WindowUnavailable):
            self.window.capture()
        self.window.user.PrintWindow.assert_not_called()
        self.window.gdi.BitBlt.assert_not_called()

        # Occluded blocks capture(require_focus=True) without PrintWindow
        self.window.user.GetForegroundWindow.return_value = 11
        self.window.user.GetAncestor.return_value = 99
        with self.assertRaises(WindowUnavailable):
            self.window.capture(require_focus=True)
        self.window.user.PrintWindow.assert_not_called()
        self.window.gdi.BitBlt.assert_not_called()

        # Mid-capture focus loss fails when require_focus=True
        self.window.user.GetAncestor.return_value = 11
        orig_bitblt = self.window.gdi.BitBlt.side_effect

        def lose_focus_mid_bitblt(*args):
            self.window.user.GetForegroundWindow.return_value = 99
            return orig_bitblt(*args)

        self.window.gdi.BitBlt.side_effect = lose_focus_mid_bitblt
        with self.assertRaises(WindowUnavailable):
            self.window.capture(require_focus=True)
        self.window.user.PrintWindow.assert_not_called()

        # _capture_sample_points strictly clamped inside bounds for tiny and negative multi-monitor bounds
        for bx, by, bw, bh in ((0, 0, 1, 1), (0, 0, 10, 10), (-1920, -100, 608, 1094)):
            pts = GameWindow._capture_sample_points(bx, by, bw, bh)
            self.assertEqual(len(pts), 7)
            for px, py in pts:
                self.assertGreaterEqual(px, bx)
                self.assertLess(px, bx + bw)
                self.assertGreaterEqual(py, by)
                self.assertLess(py, by + bh)

    def test_capture_and_bounds_auto_find_when_handle_is_none_or_stale(self):
        titles = {11: "Clash Royale - lidzzyy", 33: "Terminal"}
        self.window.enumerator = lambda callback: callback
        self.window.title = lambda h: titles.get(h, "")
        self.window.user.EnumWindows.side_effect = lambda cb, _: [cb(h, 0) for h in list(titles)]
        self.window.user.IsWindow.side_effect = titles.__contains__
        self.window.user.IsWindowVisible.side_effect = titles.__contains__

        # 1. Fresh GameWindow (handle=None) + capture(require_focus=True) auto-discovers foreground game
        self.window.handle = None
        self.window.user.GetForegroundWindow.return_value = 11
        frame_fg, bounds_fg = self.window.capture(require_focus=True)
        self.assertEqual(self.window.handle, 11)
        self.assertEqual(bounds_fg, self.bounds)
        self.assertEqual(frame_fg.shape, (1094, 608, 3))

        # 2. Fresh GameWindow (handle=None) + capture(require_focus=False) auto-discovers background game
        self.window.handle = None
        self.window.user.GetForegroundWindow.return_value = 33
        frame_bg, bounds_bg = self.window.capture(require_focus=False)
        self.assertEqual(self.window.handle, 11)
        self.assertEqual(bounds_bg, self.bounds)
        self.assertEqual(frame_bg.shape, (1094, 608, 3))

        # 3. Fresh GameWindow (handle=None) + bounds() auto-discovers game window
        self.window.handle = None
        self.assertEqual(self.window.bounds(), self.bounds)
        self.assertEqual(self.window.handle, 11)

        # 4. Stale/closed cached handle (77) automatically re-runs find() and switches to valid handle (11)
        self.window.handle = 77
        self.window.user.GetForegroundWindow.return_value = 11
        frame_reopen, bounds_reopen = self.window.capture(require_focus=True)
        self.assertEqual(self.window.handle, 11)
        self.assertEqual(bounds_reopen, self.bounds)
        self.assertEqual(frame_reopen.shape, (1094, 608, 3))

        # 5. Mid-capture HWND invalidation raises WindowUnavailable even if another window appears
        orig_bitblt = self.window.gdi.BitBlt.side_effect

        def close_and_replace_mid_capture(*args):
            del titles[11]
            titles[22] = "Clash Royale - lidzzyy"
            self.window.user.GetForegroundWindow.return_value = 22
            self.window.user.GetAncestor.return_value = 22
            return orig_bitblt(*args)

        self.window.gdi.BitBlt.side_effect = close_and_replace_mid_capture
        with self.assertRaises(WindowUnavailable):
            self.window.capture(require_focus=True)


class CaptureCliCheckTests(unittest.TestCase):
    def test_check_reports_title_and_size_without_focus_or_input(self):
        fake_win = Mock()
        fake_win.find.return_value = 101
        fake_win.title.return_value = "Clash Royale - lidzzyy"
        fake_win.bounds.return_value = (10, 20, 608, 1080)
        fake_win.focused.return_value = False

        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            rc = capture_cli.main(["--check"], window_factory=lambda: fake_win)

        self.assertEqual(rc, 0)
        self.assertIn("Clash Royale - lidzzyy", stdout.getvalue())
        self.assertIn("608x1080", stdout.getvalue())
        self.assertEqual(stderr.getvalue(), "")
        fake_win.focus.assert_not_called()
        fake_win.capture.assert_not_called()
        fake_win.tap.assert_not_called()
        fake_win.drag.assert_not_called()
        fake_win.play_card.assert_not_called()

    def test_check_window_not_found_returns_1(self):
        fake_win = Mock()
        fake_win.find.return_value = None

        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            rc = capture_cli.main(["--check"], window_factory=lambda: fake_win)

        self.assertEqual(rc, 1)
        self.assertIn("not found", stderr.getvalue().lower())
        fake_win.bounds.assert_not_called()

    def test_check_bounds_and_init_unavailable_return_1(self):
        fake_win = Mock()
        fake_win.find.return_value = 101
        fake_win.title.return_value = "Clash Royale"
        fake_win.bounds.side_effect = WindowUnavailable("minimized")

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            rc = capture_cli.main(["--check"], window_factory=lambda: fake_win)
        self.assertEqual(rc, 1)
        self.assertIn("minimized", stderr.getvalue())

        def bad_factory():
            raise WindowUnavailable("Live mode requires Windows.")

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            rc = capture_cli.main(["--check", "--json"], window_factory=bad_factory)
        self.assertEqual(rc, 1)
        payload = json.loads(stdout.getvalue())
        self.assertFalse(payload["ok"])


class CaptureCliSnapTests(unittest.TestCase):
    def test_snap_converts_rgb_to_bgr_and_creates_parent_dirs(self):
        fake_win = Mock()
        fake_win.find.return_value = 101
        fake_win.focus.return_value = True
        frame_rgb = np.full((480, 270, 3), [220, 40, 15], dtype=np.uint8)
        fake_win.capture.return_value = (frame_rgb, (0, 0, 270, 480))

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "nested" / "dir" / "snap.png"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = capture_cli.main(["--snap", str(out_path)], window_factory=lambda: fake_win)
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.is_file())
            saved_bgr = cv2.imread(str(out_path))
            self.assertIsNotNone(saved_bgr)
            self.assertEqual(saved_bgr.shape, (480, 270, 3))
            self.assertEqual(saved_bgr[0, 0].tolist(), [15, 40, 220])

    def test_snap_missing_or_unfocusable_or_capture_error_returns_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "snap.png"

            fake_win = Mock()
            fake_win.find.return_value = None
            with contextlib.redirect_stderr(io.StringIO()):
                rc = capture_cli.main(["--snap", str(out_path)], window_factory=lambda: fake_win)
            self.assertEqual(rc, 1)
            fake_win.capture.assert_not_called()
            self.assertFalse(out_path.exists())

            fake_win.find.return_value = 101
            fake_win.focus.return_value = False
            with contextlib.redirect_stderr(io.StringIO()):
                rc = capture_cli.main(["--snap", str(out_path)], window_factory=lambda: fake_win)
            self.assertEqual(rc, 1)
            fake_win.capture.assert_not_called()

            fake_win.focus.return_value = True
            fake_win.capture.side_effect = WindowUnavailable("covered")
            with contextlib.redirect_stderr(io.StringIO()):
                rc = capture_cli.main(["--snap", str(out_path)], window_factory=lambda: fake_win)
            self.assertEqual(rc, 1)
            self.assertFalse(out_path.exists())

    def test_snap_invalid_extension_returns_1_with_json_error(self):
        fake_win = Mock()
        fake_win.find.return_value = 101
        fake_win.focus.return_value = True
        frame_rgb = np.full((120, 80, 3), [10, 20, 30], dtype=np.uint8)
        fake_win.capture.return_value = (frame_rgb, (0, 0, 80, 120))

        with tempfile.TemporaryDirectory() as tmp:
            bad_out = Path(tmp) / "snap.invalid_ext"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = capture_cli.main(
                    ["--snap", str(bad_out), "--json"],
                    window_factory=lambda: fake_win,
                )
            self.assertEqual(rc, 1)
            payload = json.loads(stdout.getvalue())
            self.assertFalse(payload["ok"])
            self.assertIn("Failed to write image", payload["error"])
            self.assertFalse(bad_out.exists())


class CaptureCliExtractVideoTests(unittest.TestCase):
    @staticmethod
    def _write_synthetic_mp4(path: Path, size: tuple[int, int] = (616, 1130), fps: float = 10.0, num_frames: int = 20) -> None:
        w, h = size
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError("Could not open VideoWriter")
        try:
            for idx in range(num_frames):
                frame = np.zeros((h, w, 3), dtype=np.uint8)
                # Distinct blue border outside (0, 36, 608, 1094) when 616x1130
                frame[:, :] = (255, 0, 0)
                inner_color = (0, 0, 220) if idx >= 10 else (0, 220, 0)
                if h == 1130 and w == 616:
                    frame[36:1130, 0:608] = inner_color
                elif h == 1116 and w == 1636:
                    frame[:, :1027] = (18, 18, 18)
                    frame[:28, 1027:1635] = (245, 245, 245)
                    frame[28:1116, 1027:1635] = inner_color
                    frame[28, 1027:1635] = (30, 0, 10)
                    frame[28 + 1080, 1027:1635] = (20, 20, 20)
                    frame[28 + 1081 : 1116, 1027:1635] = (240, 200, 40)
                elif h == 1108 and w == 1720:
                    frame[:, :1113] = (18, 18, 18)
                    frame[:, 1113] = (90, 90, 90)
                    frame[:15, 1113:1720] = (245, 242, 238)
                    frame[15:1108, 1114:1720] = inner_color
                    frame[15, 1114:1720] = (38, 36, 28)
                    frame[15 + 1080, 1114:1720] = (40, 30, 20)
                    frame[15 + 1081 : 1108, 1114:1720] = (240, 200, 40)
                else:
                    frame[:, :] = inner_color
                writer.write(frame)
        finally:
            writer.release()

    def test_video_client_crop_constants(self):
        self.assertEqual(capture_cli.CLIENT_WIDTH, 608)
        self.assertEqual(capture_cli.CLIENT_HEIGHT, 1094)
        self.assertEqual(capture_cli.VIDEO_CLIENT_CROP, (0, 36, 608, 1094))

    def test_extract_video_crops_616x1130_and_seeks_accurately(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            video_path = tmp_dir / "sample.mp4"
            out_path = tmp_dir / "sub" / "frame.png"
            self._write_synthetic_mp4(video_path, size=(616, 1130), fps=10.0, num_frames=20)

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = capture_cli.main(
                    ["--extract-video", str(video_path), "--time", "1.0", "--out", str(out_path)]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.is_file())
            img = cv2.imread(str(out_path))
            self.assertIsNotNone(img)
            self.assertEqual(img.shape, (1094, 608, 3))
            mean_bgr = img.mean(axis=(0, 1))
            # Frame 10 inner color is BGR (0, 0, 220) -> high R, low G/B (no blue border)
            self.assertLess(mean_bgr[0], 30.0)
            self.assertLess(mean_bgr[1], 30.0)
            self.assertGreater(mean_bgr[2], 180.0)

    def test_extract_video_leaves_non_616x1130_uncropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            video_path = tmp_dir / "client.mp4"
            out_path = tmp_dir / "frame.png"
            self._write_synthetic_mp4(video_path, size=(608, 1094), fps=10.0, num_frames=5)

            with contextlib.redirect_stdout(io.StringIO()):
                rc = capture_cli.main(
                    ["--extract-video", str(video_path), "--time", "0.0", "--out", str(out_path)]
                )
            self.assertEqual(rc, 0)
            img = cv2.imread(str(out_path))
            self.assertIsNotNone(img)
            self.assertEqual(img.shape, (1094, 608, 3))

            other_video = tmp_dir / "small.mp4"
            other_out = tmp_dir / "small.png"
            self._write_synthetic_mp4(other_video, size=(270, 480), fps=10.0, num_frames=5)
            with contextlib.redirect_stdout(io.StringIO()):
                rc2 = capture_cli.main(
                    ["--extract-video", str(other_video), "--time", "0.0", "--out", str(other_out)]
                )
            self.assertEqual(rc2, 0)
            img2 = cv2.imread(str(other_out))
            self.assertIsNotNone(img2)
            self.assertEqual(img2.shape, (480, 270, 3))

    def test_crop_client_frame_1094_passthrough_and_1080_bottom_padding(self):
        frame_1094 = np.full((1094, 608, 3), 77, dtype=np.uint8)
        self.assertIs(capture_cli.crop_client_frame(frame_1094), frame_1094)

        frame_1080 = np.zeros((1080, 608, 3), dtype=np.uint8)
        frame_1080[:540] = (15, 25, 35)
        frame_1080[540:] = (200, 150, 100)
        padded = capture_cli.crop_client_frame(frame_1080)
        self.assertEqual(padded.shape, (1094, 608, 3))
        self.assertTrue(np.array_equal(padded[:1080], frame_1080))
        self.assertTrue(np.all(padded[1080:] == 0))

    def test_crop_client_frame_v2_synthetic_fallback_and_aligned(self):
        # 1. Uniform 1636x1116 fallback -> (1027, 28, 608, 1088) + 6px zero bottom pad
        rng = np.random.default_rng(42)
        fallback_frame = rng.integers(80, 180, size=(1116, 1636, 3), dtype=np.uint8)
        out_fallback = capture_cli.crop_client_frame(fallback_frame)
        self.assertEqual(out_fallback.shape, (1094, 608, 3))
        self.assertTrue(np.array_equal(out_fallback[:1088], fallback_frame[28:1116, 1027:1635]))
        self.assertTrue(np.all(out_fallback[1088:] == 0))

        # 2. Titlebar + dark row 0 + cyan bar at y_top + 1081 for both y_top=26 and y_top=28
        for y_top in (26, 28):
            frame = np.zeros((1116, 1636, 3), dtype=np.uint8)
            frame[:, :1026] = (18, 18, 18)
            frame[:y_top, 1026:1636] = (249, 242, 239)
            frame[y_top:, 1026:1636] = (40, 120, 60)
            frame[y_top, 1026:1636] = (33, 0, 6)
            frame[y_top + 1080, 1026:1636] = (45, 23, 20)
            frame[y_top + 1081 :, 1026:1636] = (244, 244, 108)

            out = capture_cli.crop_client_frame(frame)
            self.assertEqual(out.shape, (1094, 608, 3))
            self.assertEqual(out[0, 300].tolist(), [33, 0, 6])
            self.assertEqual(out[500, 300].tolist(), [40, 120, 60])
            self.assertEqual(out[1081, 300].tolist(), [244, 244, 108])
            valid_rows = 1116 - y_top
            self.assertTrue(np.all(out[valid_rows:] == 0))

        # 3. Blue-bar-only (no white titlebar) -> aligns y_client=1081
        for y_blue, expected_rows in ((1107, 1090), (1109, 1088)):
            frame_bar_only = np.zeros((1116, 1636, 3), dtype=np.uint8)
            frame_bar_only[:, :1027] = (15, 15, 15)
            frame_bar_only[:, 1027:1635] = (55, 70, 90)
            frame_bar_only[y_blue - 1, 1027:1635] = (40, 30, 20)
            frame_bar_only[y_blue:, 1027:1635] = (250, 210, 45)
            out_bar = capture_cli.crop_client_frame(frame_bar_only)
            self.assertEqual(out_bar.shape, (1094, 608, 3))
            self.assertEqual(out_bar[1081, 300].tolist(), [250, 210, 45])
            self.assertTrue(np.all(out_bar[expected_rows:] == 0))

        # 4. CLI --extract-video on synthetic 1636x1116 MP4
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            v2_path = tmp_dir / "v2_synth.mp4"
            out_path = tmp_dir / "v2_frame.png"
            self._write_synthetic_mp4(v2_path, size=(1636, 1116), fps=10.0, num_frames=15)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = capture_cli.main(
                    ["--extract-video", str(v2_path), "--time", "1.1", "--out", str(out_path)]
                )
            self.assertEqual(rc, 0)
            img = cv2.imread(str(out_path))
            self.assertIsNotNone(img)
            self.assertEqual(img.shape, (1094, 608, 3))
            # Interior region has BGR (0, 0, 220)
            mid_bgr = img[100:1000, 50:550].mean(axis=(0, 1))
            self.assertLess(mid_bgr[0], 30.0)
            self.assertLess(mid_bgr[1], 30.0)
            self.assertGreater(mid_bgr[2], 180.0)

    def test_crop_client_frame_v2_ignores_bright_monochrome_console_and_dragged_pane(self):
        # 1. Bright monochrome console text (180) at x=985..1020 + dark gap 1021..1026
        frame_a = np.zeros((1116, 1636, 3), dtype=np.uint8)
        frame_a[:, :1027] = (18, 18, 18)
        frame_a[:, 985:1020] = (180, 180, 180)
        frame_a[:28, 1027:1635] = (245, 245, 245)
        frame_a[28:, 1027:1635] = (40, 120, 60)
        frame_a[28, 1027:1635] = (30, 5, 10)
        out_a = capture_cli.crop_client_frame(frame_a)
        self.assertEqual(out_a.shape, (1094, 608, 3))
        self.assertEqual(out_a[500, 0].tolist(), [40, 120, 60])
        self.assertEqual(out_a[0, 300].tolist(), [30, 5, 10])
        self.assertTrue(np.all(out_a[1088:] == 0))

        # 2. Bright monochrome console (120) at x=1000..1026 touching colorful game at 1027
        frame_b = np.zeros((1116, 1636, 3), dtype=np.uint8)
        frame_b[:, :1000] = (18, 18, 18)
        frame_b[:, 1000:1027] = (120, 120, 120)
        frame_b[:28, 1027:1635] = (245, 245, 245)
        frame_b[28:, 1027:1635] = (40, 120, 60)
        frame_b[28, 1027:1635] = (30, 5, 10)
        out_b = capture_cli.crop_client_frame(frame_b)
        self.assertEqual(out_b.shape, (1094, 608, 3))
        self.assertEqual(out_b[500, 0].tolist(), [40, 120, 60])

        # 3. Monochrome console (120) at x=1000..1025 + 1px neutral border (1026) + game at 1027
        frame_c = frame_b.copy()
        frame_c[:, 1026] = (115, 115, 115)
        out_c = capture_cli.crop_client_frame(frame_c)
        self.assertEqual(out_c.shape, (1094, 608, 3))
        self.assertEqual(out_c[500, 0].tolist(), [40, 120, 60])

        # 4. Transient 4px colorful console prompt spike at x=990..994 does not trigger x_edge
        frame_d = np.zeros((1116, 1636, 3), dtype=np.uint8)
        frame_d[:, :1027] = (18, 18, 18)
        frame_d[:, 990:994] = (30, 180, 40)
        frame_d[:28, 1027:1635] = (245, 245, 245)
        frame_d[28:, 1027:1635] = (40, 120, 60)
        frame_d[28, 1027:1635] = (30, 5, 10)
        out_d = capture_cli.crop_client_frame(frame_d)
        self.assertEqual(out_d.shape, (1094, 608, 3))
        self.assertEqual(out_d[500, 0].tolist(), [40, 120, 60])

        # 5. Dragged/shifted pane: monochrome grey step at x=976..1071, colorful pane at x>=1072
        frame_drag = np.zeros((1116, 1636, 3), dtype=np.uint8)
        frame_drag[:, :976] = (18, 18, 18)
        frame_drag[:, 976:1072] = (60, 60, 60)
        frame_drag[:26, 1072:1636] = (245, 245, 245)
        frame_drag[26:, 1072:1636] = (40, 120, 60)
        frame_drag[26, 1072:1636] = (30, 5, 10)
        out_drag = capture_cli.crop_client_frame(frame_drag)
        self.assertEqual(out_drag.shape, (1094, 608, 3))
        # Must fall back to x_left=1027 (never leak into x=976..1026)
        self.assertEqual(out_drag[500, 44].tolist(), [60, 60, 60])
        self.assertEqual(out_drag[500, 45].tolist(), [40, 120, 60])

    def test_crop_client_frame_handles_2d_and_validates_dimensions_and_channels(self):
        # 2D (1116, 1636) with white titlebar -> dark row 0 at y_top=26
        gray_v2 = np.full((1116, 1636), 50, dtype=np.uint8)
        gray_v2[:26, 1027:1635] = 240
        gray_v2[26, 1027:1635] = 10
        gray_v2[27:, 1027:1635] = 130
        out_gray_v2 = capture_cli.crop_client_frame(gray_v2)
        self.assertEqual(out_gray_v2.shape, (1094, 608))
        self.assertEqual(int(out_gray_v2[0, 300]), 10)
        self.assertEqual(int(out_gray_v2[500, 300]), 130)
        self.assertTrue(np.all(out_gray_v2[1090:] == 0))

        # 2D (1116, 1636) fallback without titlebar
        gray_v2_fb = np.full((1116, 1636), 90, dtype=np.uint8)
        gray_v2_fb[:, 1027:1635] = 140
        out_gray_v2_fb = capture_cli.crop_client_frame(gray_v2_fb)
        self.assertEqual(out_gray_v2_fb.shape, (1094, 608))
        self.assertTrue(np.array_equal(out_gray_v2_fb[:1088], gray_v2_fb[28:1116, 1027:1635]))
        self.assertTrue(np.all(out_gray_v2_fb[1088:] == 0))

        # 2D (1080, 608) bottom padding and (1094, 608) passthrough
        gray_1080 = np.full((1080, 608), 99, dtype=np.uint8)
        out_gray_1080 = capture_cli.crop_client_frame(gray_1080)
        self.assertEqual(out_gray_1080.shape, (1094, 608))
        self.assertTrue(np.array_equal(out_gray_1080[:1080], gray_1080))
        self.assertTrue(np.all(out_gray_1080[1080:] == 0))

        gray_1094 = np.full((1094, 608), 77, dtype=np.uint8)
        self.assertIs(capture_cli.crop_client_frame(gray_1094), gray_1094)

        # 2D v1 (1130, 616) crop
        gray_v1 = np.full((1130, 616), 25, dtype=np.uint8)
        gray_v1[36:1130, 0:608] = 175
        out_gray_v1 = capture_cli.crop_client_frame(gray_v1)
        self.assertEqual(out_gray_v1.shape, (1094, 608))
        self.assertTrue(np.all(out_gray_v1 == 175))

        # 4-channel (1116, 1636, 4) preserves 4 channels cleanly
        bgra_v2 = np.zeros((1116, 1636, 4), dtype=np.uint8)
        bgra_v2[:, :, 3] = 255
        bgra_v2[:, :1027, :3] = (18, 18, 18)
        bgra_v2[:28, 1027:1635, :3] = (245, 245, 245)
        bgra_v2[28:, 1027:1635, :3] = (40, 120, 60)
        bgra_v2[28, 1027:1635, :3] = (30, 5, 10)
        out_bgra = capture_cli.crop_client_frame(bgra_v2)
        self.assertEqual(out_bgra.shape, (1094, 608, 4))
        self.assertEqual(out_bgra[500, 0].tolist(), [40, 120, 60, 255])

        # Invalid dimensions / channel counts raise ValueError
        invalid_inputs = [
            None,
            np.array(42, dtype=np.uint8),
            np.zeros((608,), dtype=np.uint8),
            np.zeros((1, 1094, 608, 3), dtype=np.uint8),
            np.zeros((0, 608, 3), dtype=np.uint8),
            np.zeros((1094, 608, 2), dtype=np.uint8),
            np.zeros((1094, 608, 5), dtype=np.uint8),
        ]
        for bad in invalid_inputs:
            with self.assertRaises(ValueError):
                capture_cli.crop_client_frame(bad)  # type: ignore[arg-type]

    def test_extract_real_v1_and_v2_reference_videos(self):
        root = Path(__file__).resolve().parent.parent
        v1_path = root / "video01.mp4"
        v2_path = root / "video02.mp4"
        if not (v1_path.is_file() and v2_path.is_file()):
            self.skipTest("Reference MP4 videos not present")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            v1_out = tmp_dir / "v1_t5.png"
            v2_t2_out = tmp_dir / "v2_t2.png"
            v2_t15_out = tmp_dir / "v2_t15.png"

            w1, h1 = capture_cli.extract_video_frame(v1_path, 5.0, v1_out)
            self.assertEqual((w1, h1), (608, 1094))
            img_v1 = cv2.imread(str(v1_out))
            self.assertIsNotNone(img_v1)
            self.assertEqual(img_v1.shape, (1094, 608, 3))

            w2a, h2a = capture_cli.extract_video_frame(v2_path, 2.0, v2_t2_out)
            self.assertEqual((w2a, h2a), (608, 1094))
            img_v2_t2 = cv2.imread(str(v2_t2_out))
            self.assertIsNotNone(img_v2_t2)
            self.assertEqual(img_v2_t2.shape, (1094, 608, 3))
            self.assertLess(float(img_v2_t2[0, 100:500, 1].mean()), 30.0)

            w2b, h2b = capture_cli.extract_video_frame(v2_path, 15.0, v2_t15_out)
            self.assertEqual((w2b, h2b), (608, 1094))
            img_v2_t15 = cv2.imread(str(v2_t15_out))
            self.assertIsNotNone(img_v2_t15)
            self.assertEqual(img_v2_t15.shape, (1094, 608, 3))
            self.assertLess(float(img_v2_t15[0, 100:500, 1].mean()), 30.0)
            prev_row = img_v2_t15[1080, 20:588].astype(np.int16)
            bar_row = img_v2_t15[1081, 20:588].astype(np.int16)
            prev_blue_frac = ((prev_row[:, 0] >= 200) & ((prev_row[:, 0] - prev_row[:, 2]) >= 85)).mean()
            bar_blue_frac = ((bar_row[:, 0] >= 200) & ((bar_row[:, 0] - bar_row[:, 2]) >= 85)).mean()
            self.assertLess(float(prev_blue_frac), 0.1)
            self.assertGreater(float(bar_blue_frac), 0.5)
            self.assertGreater(float((bar_row[:, 0] - bar_row[:, 2]).mean()), 80.0)

            # Drag/reposition segment (t=5.5, 6.0, 7.5, 8.5, 9.5, 10.0) must never shift x_left < 1027
            cap = cv2.VideoCapture(str(v2_path))
            try:
                for t_drag in (5.5, 6.0, 7.5, 8.5, 9.5, 10.0):
                    cap.set(cv2.CAP_PROP_POS_MSEC, t_drag * 1000.0)
                    ok, raw_frame = cap.read()
                    self.assertTrue(ok and raw_frame is not None)
                    cropped_drag = capture_cli.crop_client_frame(raw_frame)
                    self.assertEqual(cropped_drag.shape, (1094, 608, 3))
                    # Verify column 0 matches raw_frame column >= 1027 (no shift into x=978..990)
                    col_slice = cropped_drag[500:550, 0]
                    matched_col = any(
                        np.array_equal(col_slice, raw_frame[ry : ry + 50, cx])
                        for cx in (1027, 1028)
                        for ry in range(500, 545)
                    )
                    self.assertTrue(matched_col, f"t={t_drag}: cropped col 0 did not come from x >= 1027")
            finally:
                cap.release()

    def test_crop_client_frame_v3_1720x1108_synthetic_and_extract_video(self):
        # 1. Uniform 1720x1108 fallback -> (1114, 15, 606, 1093) + 1px bottom / 2px right zero pad
        rng = np.random.default_rng(7)
        fb_frame = rng.integers(80, 180, size=(1108, 1720, 3), dtype=np.uint8)
        out_fb = capture_cli.crop_client_frame(fb_frame)
        self.assertEqual(out_fb.shape, (1094, 608, 3))
        self.assertTrue(np.array_equal(out_fb[:1093, :606], fb_frame[15:1108, 1114:1720]))
        self.assertTrue(np.all(out_fb[1093:] == 0))
        self.assertTrue(np.all(out_fb[:, 606:] == 0))

        # 2. Realistic 1720x1108 with 1px chroma-bleed border at x=1113 and odd-row H.264 cur_g=38 at y=15
        frame = np.zeros((1108, 1720, 3), dtype=np.uint8)
        frame[:, :1113] = (18, 18, 18)
        frame[:, 1113] = (114, 108, 103)  # spread=11 >= 10 border bleed at x=1113
        frame[:15, 1113:1720] = (247, 242, 238)
        frame[15:, 1114:1720] = (45, 130, 65)
        frame[15, 1114:1720] = (43, 38, 33)
        frame[15 + 1080, 1114:1720] = (45, 25, 20)
        frame[15 + 1081 :, 1114:1720] = (240, 205, 45)

        out = capture_cli.crop_client_frame(frame)
        self.assertEqual(out.shape, (1094, 608, 3))
        self.assertEqual(out[0, 300].tolist(), [43, 38, 33])
        self.assertEqual(out[500, 0].tolist(), [45, 130, 65])
        self.assertEqual(out[1081, 300].tolist(), [240, 205, 45])
        self.assertTrue(np.all(out[1093:] == 0))
        self.assertTrue(np.all(out[:, 606:] == 0))

        # 3. Full 608px unclipped pane placed at x=1112..1720 in 1720x1108
        full_pane = np.zeros((1108, 1720, 3), dtype=np.uint8)
        full_pane[:, :1112] = (18, 18, 18)
        full_pane[:15, 1112:1720] = (248, 243, 239)
        full_pane[15:, 1112:1720] = (35, 140, 75)
        full_pane[15, 1112:1720] = (30, 12, 10)
        out_full = capture_cli.crop_client_frame(full_pane)
        self.assertEqual(out_full.shape, (1094, 608, 3))
        self.assertEqual(out_full[500, 0].tolist(), [35, 140, 75])
        self.assertEqual(out_full[500, 607].tolist(), [35, 140, 75])

        # 4. CLI --extract-video on synthetic 1720x1108 MP4
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            v3_synth = tmp_dir / "v3_synth.mp4"
            out_png = tmp_dir / "v3_frame.png"
            self._write_synthetic_mp4(v3_synth, size=(1720, 1108), fps=10.0, num_frames=15)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = capture_cli.main(
                    ["--extract-video", str(v3_synth), "--time", "1.1", "--out", str(out_png)]
                )
            self.assertEqual(rc, 0)
            img = cv2.imread(str(out_png))
            self.assertIsNotNone(img)
            self.assertEqual(img.shape, (1094, 608, 3))
            mid_bgr = img[100:1000, 50:550].mean(axis=(0, 1))
            self.assertLess(mid_bgr[0], 30.0)
            self.assertLess(mid_bgr[1], 30.0)
            self.assertGreater(mid_bgr[2], 180.0)

    def test_extract_real_v3_reference_video(self):
        root = Path(__file__).resolve().parent.parent
        v3_path = root / "video03.mp4"
        if not v3_path.is_file():
            self.skipTest("Reference v3 MP4 video not present")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for idx, t_sec in enumerate((0.0, 15.0, 75.0, 120.0, 246.5)):
                out_png = tmp_dir / f"v3_{idx}.png"
                w, h = capture_cli.extract_video_frame(v3_path, t_sec, out_png)
                self.assertEqual((w, h), (608, 1094))
                img = cv2.imread(str(out_png))
                self.assertIsNotNone(img)
                self.assertEqual(img.shape, (1094, 608, 3))
                # White titlebar (G > 220) must be stripped; client row 0 has G < 45
                self.assertLess(float(img[0, 100:500, 1].mean()), 45.0)
                # Left console (mean ~18, spread ~0) must not leak into column 0 on active game frames
                if t_sec in (15.0, 75.0, 120.0):
                    col0_spread = float((img[100:900, 0].max(axis=1) - img[100:900, 0].min(axis=1)).mean())
                    self.assertGreater(col0_spread, 25.0)

    def test_extract_video_rejects_negative_and_nonfinite_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            video_path = tmp_dir / "sample.mp4"
            out_path = tmp_dir / "frame.png"
            self._write_synthetic_mp4(video_path, size=(616, 1130), fps=10.0, num_frames=5)

            for bad_t in ("-0.5", "nan", "inf"):
                with contextlib.redirect_stderr(io.StringIO()):
                    rc = capture_cli.main(
                        ["--extract-video", str(video_path), "--time", bad_t, "--out", str(out_path)]
                    )
                self.assertEqual(rc, 1)
                self.assertFalse(out_path.exists())

    def test_extract_video_rejects_eof_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            video_path = tmp_dir / "sample.mp4"
            out_path = tmp_dir / "frame.png"
            self._write_synthetic_mp4(video_path, size=(616, 1130), fps=10.0, num_frames=20)

            for eof_t in ("2.0", "50.0"):
                with contextlib.redirect_stderr(io.StringIO()):
                    rc = capture_cli.main(
                        ["--extract-video", str(video_path), "--time", eof_t, "--out", str(out_path)]
                    )
                self.assertEqual(rc, 1)
                self.assertFalse(out_path.exists())

    def test_extract_video_rejects_missing_and_corrupt_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_path = tmp_dir / "frame.png"
            missing = tmp_dir / "missing.mp4"
            corrupt = tmp_dir / "corrupt.mp4"
            corrupt.write_bytes(b"not a valid video file")

            for bad_video in (missing, corrupt):
                with contextlib.redirect_stderr(io.StringIO()):
                    rc = capture_cli.main(
                        ["--extract-video", str(bad_video), "--time", "0.0", "--out", str(out_path)]
                    )
                self.assertEqual(rc, 1)
                self.assertFalse(out_path.exists())

    def test_extract_video_requires_out_and_rejects_misplaced_flags(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                capture_cli.main(["--extract-video", "a.mp4", "--time", "1.0"])
            self.assertEqual(ctx.exception.code, 2)

            with self.assertRaises(SystemExit) as ctx2:
                capture_cli.main(["--check", "--out", "out.png"])
            self.assertEqual(ctx2.exception.code, 2)

            with self.assertRaises(SystemExit) as ctx3:
                capture_cli.main(["--check", "--time", "1.0"])
            self.assertEqual(ctx3.exception.code, 2)

    def test_extract_video_invalid_output_paths_return_1_with_json_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            video_path = tmp_dir / "sample.mp4"
            self._write_synthetic_mp4(video_path, size=(616, 1130), fps=10.0, num_frames=5)

            existing_dir = tmp_dir / "already_a_dir"
            existing_dir.mkdir()
            bad_targets = (
                tmp_dir / "bad.invalid_ext",
                tmp_dir / "no_extension",
                existing_dir,
            )

            for bad_out in bad_targets:
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    rc = capture_cli.main(
                        [
                            "--extract-video",
                            str(video_path),
                            "--time",
                            "0.0",
                            "--out",
                            str(bad_out),
                            "--json",
                        ]
                    )
                self.assertEqual(rc, 1)
                payload = json.loads(stdout.getvalue())
                self.assertFalse(payload["ok"])
                self.assertIn("Failed to write image", payload["error"])

    def test_extract_video_imwrite_returning_false_returns_1_with_json_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            video_path = tmp_dir / "sample.mp4"
            out_path = tmp_dir / "frame.png"
            self._write_synthetic_mp4(video_path, size=(616, 1130), fps=10.0, num_frames=5)

            stdout = io.StringIO()
            with patch("capture_cli.cv2.imwrite", return_value=False):
                with contextlib.redirect_stdout(stdout):
                    rc = capture_cli.main(
                        [
                            "--extract-video",
                            str(video_path),
                            "--time",
                            "0.0",
                            "--out",
                            str(out_path),
                            "--json",
                        ]
                    )
            self.assertEqual(rc, 1)
            payload = json.loads(stdout.getvalue())
            self.assertFalse(payload["ok"])
            self.assertIn("Failed to write image", payload["error"])
