"""Tier 5 white-box adversarial & boundary coverage tests across all 8 implementation modules."""

from __future__ import annotations

import ctypes as ct
import io
import json
import random
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

import capture_cli
import mt_bot
import mt_data
from contracts import (
    BENCH_SIZE,
    ActionKind,
    BotAction,
    HexCoord,
    MatchShadowState,
    OwnedUnit,
    QuestOption,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
from live_window import GameWindow, WindowUnavailable
from mt_brain import RoyaleKingBrain
from mt_layout import CLIENT_HEIGHT, CLIENT_WIDTH, DEFAULT_LAYOUT, UILayout, crop_video_to_client
from mt_state import ShadowStateTracker, _parse_recruit_quest_id
from mt_vision import ScreenReader, _classify_stars, _detect_board_item
from tests.recordings import needs_recordings

REPO_ROOT = Path(__file__).resolve().parent.parent
VIDEO_V1 = REPO_ROOT / "video01.mp4"
VIDEO_V2 = REPO_ROOT / "video02.mp4"


def _load_client_frame(video_path: Path, frame_idx: int) -> np.ndarray:
    assert video_path.is_file(), f"Missing reference video: {video_path}"
    cap = cv2.VideoCapture(str(video_path))
    try:
        assert cap.isOpened(), f"Failed to open video: {video_path}"
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        assert ok and bgr is not None, f"Failed to read frame {frame_idx} from {video_path}"
    finally:
        cap.release()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return crop_video_to_client(rgb)


def _make_mock_window(bounds: tuple[int, int, int, int] = (100, 50, 608, 1094)) -> GameWindow:
    win = GameWindow.__new__(GameWindow)
    win.handle = 11
    win.user = Mock()
    win.gdi = Mock()
    win.user.IsWindow.return_value = True
    win.user.IsWindowVisible.return_value = True
    win.user.IsIconic.return_value = False
    win.user.GetForegroundWindow.return_value = 11
    win.user.GetAsyncKeyState.return_value = 0
    win.user.WindowFromPoint.return_value = 111
    win.user.GetAncestor.return_value = 11

    def get_client_rect(_handle, rect_ptr):
        rect_ptr._obj.left = 0
        rect_ptr._obj.top = 0
        rect_ptr._obj.right = bounds[2]
        rect_ptr._obj.bottom = bounds[3]
        return True

    def client_to_screen(_handle, pt_ptr):
        pt_ptr._obj.x = bounds[0]
        pt_ptr._obj.y = bounds[1]
        return True

    win.user.GetClientRect.side_effect = get_client_rect
    win.user.ClientToScreen.side_effect = client_to_screen
    return win


class Tier5LiveWindowAdversarialTests(unittest.TestCase):
    """Group 1: live_window.py GDI failure cleanup, bounds failures, and play_card aborts."""

    def test_capture_gdi_getdc_zero_raises_without_leaks(self) -> None:
        win = _make_mock_window()
        win.user.GetDC.return_value = 0
        with self.assertRaises(WindowUnavailable):
            win.capture()
        win.user.ReleaseDC.assert_not_called()
        win.gdi.DeleteDC.assert_not_called()
        win.gdi.DeleteObject.assert_not_called()

    def test_capture_gdi_failure_cleanup_on_each_allocation_stage(self) -> None:
        # Stage A: CreateCompatibleDC fails (0), bitmap allocated -> DeleteObject + ReleaseDC
        win = _make_mock_window()
        win.user.GetDC.return_value = 101
        win.gdi.CreateCompatibleDC.return_value = 0
        win.gdi.CreateDIBSection.return_value = 303
        with self.assertRaises(WindowUnavailable):
            win.capture()
        win.gdi.DeleteObject.assert_called_once_with(303)
        win.gdi.DeleteDC.assert_not_called()
        win.user.ReleaseDC.assert_called_once_with(None, 101)

        # Stage B: CreateDIBSection fails (0) -> DeleteDC + ReleaseDC
        win = _make_mock_window()
        win.user.GetDC.return_value = 102
        win.gdi.CreateCompatibleDC.return_value = 202
        win.gdi.CreateDIBSection.return_value = 0
        with self.assertRaises(WindowUnavailable):
            win.capture()
        win.gdi.DeleteObject.assert_not_called()
        win.gdi.DeleteDC.assert_called_once_with(202)
        win.user.ReleaseDC.assert_called_once_with(None, 102)

        # Stage C: pixels pointer stays NULL even when CreateDIBSection returns handle
        win = _make_mock_window()
        win.user.GetDC.return_value = 103
        win.gdi.CreateCompatibleDC.return_value = 203
        win.gdi.CreateDIBSection.return_value = 304  # pixels_ptr.value stays None
        with self.assertRaises(WindowUnavailable):
            win.capture()
        win.gdi.DeleteObject.assert_called_once_with(304)
        win.gdi.DeleteDC.assert_called_once_with(203)
        win.user.ReleaseDC.assert_called_once_with(None, 103)

        # Stage D: SelectObject fails (0) -> DeleteObject + DeleteDC + ReleaseDC (no extra SelectObject)
        win = _make_mock_window()
        win.user.GetDC.return_value = 104
        win.gdi.CreateCompatibleDC.return_value = 204

        def alloc_dib(_hdc, _bmi, _usage, pixels_ptr, _sec, _off):
            pixels_ptr._obj.value = 0x1234
            return 305

        win.gdi.CreateDIBSection.side_effect = alloc_dib
        win.gdi.SelectObject.return_value = 0
        with self.assertRaises(WindowUnavailable):
            win.capture()
        win.gdi.SelectObject.assert_called_once_with(204, 305)
        win.gdi.DeleteObject.assert_called_once_with(305)
        win.gdi.DeleteDC.assert_called_once_with(204)
        win.user.ReleaseDC.assert_called_once_with(None, 104)

        # Stage E: BitBlt fails (False) -> restores SelectObject(dest, prev) + DeleteObject + DeleteDC + ReleaseDC
        win = _make_mock_window()
        win.user.GetDC.return_value = 105
        win.gdi.CreateCompatibleDC.return_value = 205
        win.gdi.CreateDIBSection.side_effect = alloc_dib
        win.gdi.SelectObject.return_value = 405
        win.gdi.BitBlt.return_value = False
        with self.assertRaises(WindowUnavailable):
            win.capture()
        self.assertEqual(
            win.gdi.SelectObject.call_args_list,
            [((205, 305), {}), ((205, 405), {})],
        )
        win.gdi.DeleteObject.assert_called_once_with(305)
        win.gdi.DeleteDC.assert_called_once_with(205)
        win.user.ReleaseDC.assert_called_once_with(None, 105)

        # Stage F: PrintWindow fails on both 0x3 and 0x2 when require_focus=False and occluded
        win = _make_mock_window()
        win.user.WindowFromPoint.return_value = 0  # occluded -> use_print_window=True
        win.user.GetDC.return_value = 106
        win.gdi.CreateCompatibleDC.return_value = 206
        win.gdi.CreateDIBSection.side_effect = alloc_dib
        win.gdi.SelectObject.return_value = 406
        win.user.PrintWindow.return_value = False
        with self.assertRaises(WindowUnavailable):
            win.capture(require_focus=False)
        self.assertEqual(win.user.PrintWindow.call_count, 2)
        win.gdi.DeleteObject.assert_called_once_with(306 if False else 305)
        win.gdi.DeleteDC.assert_called_once_with(206)
        win.user.ReleaseDC.assert_called_once_with(None, 106)

    def test_bounds_raises_when_win32_rect_or_client_to_screen_fails(self) -> None:
        win = _make_mock_window()
        win.user.GetClientRect.side_effect = None
        win.user.GetClientRect.return_value = False
        with self.assertRaises(WindowUnavailable):
            win.bounds()

        win = _make_mock_window()
        win.user.ClientToScreen.side_effect = None
        win.user.ClientToScreen.return_value = False
        with self.assertRaises(WindowUnavailable):
            win.bounds()

    @patch("live_window.sleep")
    def test_play_card_aborts_on_focus_loss_and_f9_and_restores_cursor(self, _mock_sleep) -> None:
        bounds = (100, 50, 608, 1094)

        # F9 pressed before card click
        win = _make_mock_window(bounds)
        win.user.GetCursorPos.return_value = False
        win.user.GetAsyncKeyState.return_value = 0x8000
        with self.assertRaises(WindowUnavailable):
            win.play_card(bounds, (0.2, 0.8), (0.5, 0.5))
        win.user.mouse_event.assert_not_called()

        # Focus lost before second click (tile)
        win = _make_mock_window(bounds)
        cursor = [10, 20]

        def get_cur(pt_ptr):
            pt_ptr._obj.x, pt_ptr._obj.y = cursor
            return True

        def set_cur(x, y):
            cursor[0], cursor[1] = x, y
            return True

        fg_seq = iter([11, 99, 99])
        win.user.GetForegroundWindow.side_effect = lambda: next(fg_seq, 99)
        win.user.GetCursorPos.side_effect = get_cur
        win.user.SetCursorPos.side_effect = set_cur
        with self.assertRaises(WindowUnavailable):
            win.play_card(bounds, (0.2, 0.8), (0.5, 0.5))
        # LMB down + up happened once for card click
        self.assertEqual(win.user.mouse_event.call_count, 2)

        # Successful play_card restores cursor when unchanged
        win2 = _make_mock_window(bounds)
        cursor2 = [10, 20]

        def get_cur2(pt_ptr):
            pt_ptr._obj.x, pt_ptr._obj.y = cursor2
            return True

        def set_cur2(x, y):
            cursor2[0], cursor2[1] = x, y
            return True

        win2.user.GetCursorPos.side_effect = get_cur2
        win2.user.SetCursorPos.side_effect = set_cur2
        win2.play_card(bounds, (0.2, 0.8), (0.5, 0.5))
        self.assertEqual(cursor2, [10, 20])
        self.assertEqual(win2.user.mouse_event.call_count, 4)


class Tier5CaptureCliAndLayoutAdversarialTests(unittest.TestCase):
    """Groups 2 & 3 + Finding 7: capture_cli.py and mt_layout.py boundaries."""

    def test_crop_client_frame_at_h1116_w640_boundary(self) -> None:
        raw = np.zeros((1116, 640, 3), dtype=np.uint8)
        raw[36:1116, 0:608] = (12, 34, 56)
        raw[:36, :] = (255, 255, 255)
        raw[:, 608:] = (200, 200, 200)
        out = capture_cli.crop_client_frame(raw)
        self.assertEqual(out.shape, (CLIENT_HEIGHT, CLIENT_WIDTH, 3))
        self.assertTrue(np.array_equal(out[0, 0], np.array([12, 34, 56], dtype=np.uint8)))
        # Missing 14 rows at bottom (1116 - 36 = 1080 -> 1094) are zero-padded
        self.assertTrue(np.array_equal(out[1080:, :], np.zeros((14, CLIENT_WIDTH, 3), dtype=np.uint8)))

    def test_capture_cli_check_json_when_bounds_raises_window_unavailable(self) -> None:
        fake_win = Mock()
        fake_win.find.return_value = 999
        fake_win.title.return_value = "Clash Royale"
        fake_win.bounds.side_effect = WindowUnavailable("The game window is too small or minimized.")

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = capture_cli.main(["--check", "--json"], window_factory=lambda: fake_win)
        self.assertEqual(rc, 1)
        payload = json.loads(buf.getvalue().strip())
        self.assertFalse(payload["ok"])
        self.assertIn("minimized", payload["error"])

    def test_finding7_crop_video_to_client_rejects_invalid_ndim_and_channels(self) -> None:
        for bad_shape in (
            (1, 1094, 608, 3),
            (1094,),
            (1094, 608, 2),
            (1094, 608, 5),
            (0, 608, 3),
        ):
            with self.subTest(bad_shape=bad_shape):
                with self.assertRaises(ValueError):
                    crop_video_to_client(np.zeros(bad_shape, dtype=np.uint8))

        # Valid 2D grayscale and 1/3/4-channel images still work
        self.assertEqual(crop_video_to_client(np.zeros((1094, 608), dtype=np.uint8)).shape, (1094, 608))
        self.assertEqual(crop_video_to_client(np.zeros((1094, 608, 1), dtype=np.uint8)).shape, (1094, 608, 1))
        self.assertEqual(crop_video_to_client(np.zeros((1094, 608, 4), dtype=np.uint8)).shape, (1094, 608, 4))

    def test_layout_to_pixel_point_and_rect_clamping_out_of_range_and_negative(self) -> None:
        self.assertEqual(UILayout.to_pixel_point((-0.5, -1.0), 608, 1094), (0, 0))
        self.assertEqual(UILayout.to_pixel_point((2.0, 1.5), 608, 1094), (607, 1093))

        r_neg = UILayout.to_pixel_rect((-0.2, -0.3, 0.01, 0.01), 608, 1094)
        self.assertEqual(r_neg[:2], (0, 0))
        self.assertGreaterEqual(r_neg[2], r_neg[0] + 1)
        self.assertGreaterEqual(r_neg[3], r_neg[1] + 1)

        r_over = UILayout.to_pixel_rect((1.5, 1.5, 0.2, 0.2), 608, 1094)
        self.assertEqual(r_over, (607, 1093, 608, 1094))


class Tier5VisionAdversarialTests(unittest.TestCase):
    """Group 4 + Findings 1, 2, 3: mt_vision.py white-box adversarial paths."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = ScreenReader(layout=DEFAULT_LAYOUT)

    @needs_recordings
    def test_finding1_read_team_cap_when_pawn_occluded_no_uint8_overflow(self) -> None:
        # Synthetic bright low-saturation pixel test (would overflow 150 * max_c in uint8)
        rgb = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        tx0, ty0, tx1, ty1 = self.reader._r_team_text
        # Put crisp "4/4" text from v2 f=2160 into tc_roi while leaving pawn zeroed
        f2160 = _load_client_frame(VIDEO_V2, 2160).copy()
        px0, py0, px1, py1 = self.reader._r_team_pawn
        f2160[py0:py1, px0:px1] = 0
        dep2, cap2, vis2 = self.reader._read_team_cap(f2160)
        self.assertEqual((dep2, cap2, vis2), (4, 4, True))

        f786 = _load_client_frame(VIDEO_V1, 786).copy()
        f786[py0:py1, px0:px1] = 0
        dep1, cap1, vis1 = self.reader._read_team_cap(f786)
        self.assertEqual((dep1, cap1, vis1), (3, 3, True))

        # Pure white-ish low-sat patch with max_c=200, min_c=150 (S/255=0.25 <= 150/255)
        rgb[ty0:ty1, tx0:tx1] = (200, 150, 175)
        # Should not fail the saturation check; falls through to glyph OCR cleanly
        res = self.reader._read_team_cap(rgb)
        self.assertEqual(len(res), 3)

    @needs_recordings
    def test_finding2_quest_line1_star_v2_3603_and_other_reference_frames(self) -> None:
        cases = (
            (VIDEO_V2, 3603, 0, 1),
            (VIDEO_V2, 3630, 0, 1),
            (VIDEO_V2, 5460, 1, 3),
            (VIDEO_V1, 5520, 1, 3),
            (VIDEO_V1, 5550, 1, 3),
        )
        for video, fi, card_idx, expected_star in cases:
            with self.subTest(video=video.name, frame=fi, card=card_idx):
                fr = _load_client_frame(video, fi)
                got_star = self.reader._read_quest_line1_star(
                    self.reader._slice(fr, self.reader._r_quest_descs[card_idx])
                )
                self.assertEqual(got_star, expected_star)

        # Full read on v2 f=3603 must NOT misread Knight 1-Star as knight_3star
        obs_3603 = self.reader.read(_load_client_frame(VIDEO_V2, 3603))
        self.assertEqual(obs_3603.mode, ScreenMode.QUEST_CHOICE)
        self.assertIsNotNone(obs_3603.quest_options)
        self.assertEqual(obs_3603.quest_options[0].reward_id, "knight")
        self.assertEqual(obs_3603.quest_options[1].reward_id, "extra_elixir")

        # Synthetic 1-Star, 2-Star, 3-Star descriptions
        for tier in (1, 2, 3):
            roi = np.full((50, 228, 3), (30, 40, 60), dtype=np.uint8)
            cv2.putText(
                roi,
                f"Get a {tier}-Star copy",
                (4, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            self.assertEqual(self.reader._read_quest_line1_star(roi), tier)

        # Adversarial narrow solid vertical bar '1' (3x11) immediately before 'S' of "Star"
        bar_roi = np.full((50, 228, 3), (25, 35, 55), dtype=np.uint8)
        bar_roi[3:14, 53:56] = 250  # solid 3x11 vertical bar -> constant 1.0 mask
        cv2.putText(bar_roi, "Star", (63, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        self.assertEqual(self.reader._read_quest_line1_star(bar_roi), 1)

    @needs_recordings
    def test_finding3_two_star_recruit_quests_and_template_suffix_override(self) -> None:
        # Case A: knight icon + "Get a 2-Star copy" -> knight_2star (not downgraded to knight)
        fr3630 = _load_client_frame(VIDEO_V2, 3630).copy()
        x0, y0, x1, y1 = self.reader._r_quest_descs[0]
        fr3630[y0:y1, x0:x1] = (30, 40, 60)
        cv2.putText(
            fr3630[y0:y1, x0:x1],
            "Get a 2-Star copy",
            (4, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        obs_knight_2 = self.reader.read(fr3630)
        self.assertEqual(obs_knight_2.quest_options[0].reward_id, "knight_2star")

        # Case B: giant_3star template icon in bank.npz + "Get a 2-Star copy" -> giant_2star
        fr5460 = _load_client_frame(VIDEO_V2, 5460).copy()
        gx0, gy0, gx1, gy1 = self.reader._r_quest_descs[1]
        fr5460[gy0:gy1, gx0:gx1] = (30, 40, 60)
        cv2.putText(
            fr5460[gy0:gy1, gx0:gx1],
            "Get a 2-Star copy",
            (4, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        obs_giant_2 = self.reader.read(fr5460)
        self.assertEqual(obs_giant_2.quest_options[1].reward_id, "giant_2star")

        # Case C: giant_3star template icon + "Get a 1-Star copy" -> giant (1-star)
        fr5460_1 = _load_client_frame(VIDEO_V2, 5460).copy()
        fr5460_1[gy0:gy1, gx0:gx1] = (30, 40, 60)
        cv2.putText(
            fr5460_1[gy0:gy1, gx0:gx1],
            "Get a 1-Star copy",
            (4, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        obs_giant_1 = self.reader.read(fr5460_1)
        self.assertEqual(obs_giant_1.quest_options[1].reward_id, "giant")

        # Case D: giant_3star template icon + unreadable line 1 (star_tier=None) -> giant_3star fallback
        fr5460_none = _load_client_frame(VIDEO_V2, 5460).copy()
        fr5460_none[gy0:gy1, gx0:gx1] = (30, 40, 60)
        obs_giant_fallback = self.reader.read(fr5460_none)
        self.assertEqual(obs_giant_fallback.quest_options[1].reward_id, "giant_3star")

    def test_read_shop_purple_sell_banner_occlusion_returns_empty_offers(self) -> None:
        rgb = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        x0, y0, x1, y1 = self.reader._r_shop_cards[1]
        # Purple banner in HSV (135, 180, 180)
        hsv_block = np.full((y1 - y0, x1 - x0, 3), (135, 180, 180), dtype=np.uint8)
        rgb[y0:y1, x0:x1] = cv2.cvtColor(hsv_block, cv2.COLOR_HSV2RGB)
        offers = self.reader._read_shop(rgb, elixir=5, elixir_visible=True, scouting=False)
        self.assertEqual(offers, (ShopOffer(0), ShopOffer(1), ShopOffer(2)))

    def test_classify_stars_tiers_and_detect_board_item_positive_and_negative(self) -> None:
        def hsv_patch(h: int, s: int, v: int) -> np.ndarray:
            return np.full((8, 8, 3), (h, s, v), dtype=np.uint8)

        self.assertEqual(_classify_stars(np.zeros((0, 0, 3), dtype=np.uint8)), 1)
        self.assertEqual(_classify_stars(hsv_patch(8, 200, 200)), 1)    # bronze
        self.assertEqual(_classify_stars(hsv_patch(0, 20, 210)), 2)     # silver
        self.assertEqual(_classify_stars(hsv_patch(24, 200, 220)), 3)   # gold
        self.assertEqual(_classify_stars(hsv_patch(145, 200, 200)), 4)  # purple
        self.assertEqual(_classify_stars(hsv_patch(45, 160, 160)), 1)   # grass negative -> 1

        # _detect_board_item: negative on uniform grass and too-small patch
        grass = np.full((120, 120, 3), (85, 150, 45), dtype=np.uint8)
        self.assertFalse(_detect_board_item(grass, 40, 40))
        self.assertFalse(_detect_board_item(grass, 40, 112))  # y1-y0 < 12

        # Positive: high-gradient purple/dark-bordered item badge below HP bar
        badge_img = grass.copy()
        badge_hsv = np.full((19, 20, 3), (135, 180, 130), dtype=np.uint8)
        badge_hsv[0::2, 0::2, 2] = 240  # strong checkerboard contrast -> >=40% gradient & high std
        badge_hsv[1::2, 1::2, 2] = 20
        badge_img[49:68, 38:58] = cv2.cvtColor(badge_hsv, cv2.COLOR_HSV2RGB)
        self.assertTrue(_detect_board_item(badge_img, 40, 40))


class Tier5BrainAdversarialTests(unittest.TestCase):
    """Group 5 + Findings 4, 5, 8: mt_brain.py white-box adversarial paths."""

    def setUp(self) -> None:
        self.brain = RoyaleKingBrain()

    def test_finding4_knight_1_star_not_promoted_by_raw_label(self) -> None:
        state = MatchShadowState(round_number=4, player_hp=5, team_cap=4)
        obs = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=4,
            player_hp=5,
            quest_options=(
                QuestOption(0, "knight_1_star", "Defeat 3-Star enemy -> 1-Star Knight"),
                QuestOption(1, "knight_2star", "Knight 2-Star"),
            ),
        )
        act = self.brain.choose_action(obs, state)
        self.assertEqual(act.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(act.quest_index, 1)

        obs2 = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=4,
            player_hp=5,
            quest_options=(
                QuestOption(0, "knight_1star", "Defeat 3-Star enemy"),
                QuestOption(1, "knight_2star", "Knight 2-Star"),
            ),
        )
        self.assertEqual(self.brain.choose_action(obs2, state).quest_index, 1)

    def test_finding5_unknown_quest_waits_two_polls_then_fallbacks_and_resets(self) -> None:
        state = MatchShadowState(round_number=3, player_hp=6, team_cap=4)
        unknown_obs = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            quest_options=(
                QuestOption(0, "unknown_quest", "Unknown", confidence=0.0),
                QuestOption(1, "unknown_quest", "Unknown", confidence=0.0),
            ),
        )

        # Two consecutive polls emit WAIT, third emits CHOOSE_QUEST(0)
        self.assertEqual(self.brain.choose_action(unknown_obs, state).kind, ActionKind.WAIT)
        self.assertEqual(self.brain.choose_action(unknown_obs, state).kind, ActionKind.WAIT)
        act3 = self.brain.choose_action(unknown_obs, state)
        self.assertEqual(act3.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(act3.quest_index, 0)

        # Leaving QUEST_CHOICE with quest_options=None resets the counter
        deploy_obs = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=3, player_hp=6, team_cap=4)
        self.brain.choose_action(deploy_obs, state)
        self.assertEqual(self.brain.choose_action(unknown_obs, state).kind, ActionKind.WAIT)
        self.assertEqual(self.brain.choose_action(unknown_obs, state).kind, ActionKind.WAIT)

        # Known option immediately resets and selects the known option without extra waits
        mixed_obs = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            quest_options=(
                QuestOption(0, "unknown_quest", "Unknown"),
                QuestOption(1, "legendary_lance", "Legendary Lance"),
            ),
        )
        act_mixed = self.brain.choose_action(mixed_obs, state)
        self.assertEqual(act_mixed.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(act_mixed.quest_index, 1)

        # After reset by known option, another empty/unknown modal waits up to 2 polls again
        empty_obs = ScreenObservation(mode=ScreenMode.QUEST_CHOICE, quest_options=None)
        self.assertEqual(self.brain.choose_action(empty_obs, state).kind, ActionKind.WAIT)
        self.assertEqual(self.brain.choose_action(empty_obs, state).kind, ActionKind.WAIT)
        act_empty3 = self.brain.choose_action(empty_obs, state)
        self.assertEqual(act_empty3.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(act_empty3.quest_index, 0)

    def test_finding8_forced_subset_truncates_large_group_instead_of_dropping(self) -> None:
        # 20 identical knights on board + forced archer with cap=4
        board_20 = {HexCoord(r, c): OwnedUnit("knight", 1) for r in range(4) for c in range(5)}
        state = MatchShadowState(team_cap=4, board=board_20)
        ctx = self.brain._prepare_subset_ctx(state)
        entries, _ = self.brain._find_best_subset_with_forced(ctx, 4, OwnedUnit("archer", 1))
        self.assertEqual(len(entries), 4)
        troops = sorted(e[2].troop_id for e in entries)
        self.assertEqual(troops, ["archer", "knight", "knight", "knight"])

        # Also test 21 distinct groups (>20 groups) + forced unit trims cleanly to 20 total
        distinct_troops = [t for t in mt_data.TROOPS.keys() if t != "archer"][:21]
        board_20_diff = {
            HexCoord(i // 5, i % 5): OwnedUnit(distinct_troops[i], 1) for i in range(20)
        }
        bench_extra = [OwnedUnit(distinct_troops[20], 1)] + [None] * (BENCH_SIZE - 1)
        state21 = MatchShadowState(team_cap=12, board=board_20_diff, bench=bench_extra)
        ctx21 = self.brain._prepare_subset_ctx(state21)
        entries21, _ = self.brain._find_best_subset_with_forced(ctx21, 12, OwnedUnit("archer", 3))
        self.assertEqual(len(entries21), 12)
        self.assertIn("archer", [e[2].troop_id for e in entries21])

    def test_bnb_exactness_target_n_gt_10_and_100_trial_fuzz_with_modifiers_and_4star(self) -> None:
        # Exactness vs brute-force for target_n > 10 (14 units at cap=12 -> C(14,12)=91)
        from itertools import combinations

        pool = list(mt_data.TROOPS.keys())
        rng = random.Random(20261207)
        hexes = [HexCoord(r, c) for r in range(4) for c in range(5)]

        board_14 = {hexes[i]: OwnedUnit(pool[i], 2 if i % 5 == 0 else 1) for i in range(10)}
        bench_4 = [OwnedUnit(pool[10 + i], 1) for i in range(4)] + [None]
        state_14 = MatchShadowState(team_cap=12, board=board_14, bench=bench_4)
        all_14 = list(board_14.values()) + [u for u in bench_4 if u is not None]
        bf_best = max(
            self.brain.evaluate_board(self.brain._optimal_board_assignment(comb), ruler=state_14.ruler)
            for comb in combinations(all_14, 12)
        )
        bnb_14, bnb_14_score = self.brain._find_best_subset(state_14, 12)
        self.assertEqual(len(bnb_14), 12)
        bnb_eval_14 = self.brain.evaluate_board(
            self.brain._optimal_board_assignment([e[2] for e in bnb_14]), ruler=state_14.ruler
        )
        self.assertAlmostEqual(bnb_14_score, bf_best, places=5)
        self.assertAlmostEqual(bnb_eval_14, bf_best, places=5)

        # 20+ unit state + cap=12 (target_n > 10)
        board_big = {hexes[i]: OwnedUnit(pool[i], 2 if i % 4 == 0 else 1) for i in range(16)}
        bench_big = [OwnedUnit(pool[16 + i], 4 if i == 0 else 1) for i in range(BENCH_SIZE)]
        state_big = MatchShadowState(team_cap=12, board=board_big, bench=bench_big)
        chosen_big, chosen_score = self.brain._find_best_subset(state_big, 12)
        self.assertEqual(len(chosen_big), 12)
        self.assertGreater(chosen_score, 0.0)

        # 100-trial BnB fuzz with BOARD_MODIFIER_IDS + 4-star units
        items = [k for k in mt_data.ITEMS.keys() if k != "unknown_item"]
        modifiers = sorted(mt_data.BOARD_MODIFIER_IDS)
        for trial in range(100):
            cap = rng.choice([2, 4, 6, 12])
            n_real = rng.randint(1, min(14, len(hexes) - 1))
            sampled_hexes = rng.sample(hexes, n_real + 1)
            board = {
                sampled_hexes[0]: OwnedUnit(rng.choice(modifiers), 1)
            }
            for hx in sampled_hexes[1:]:
                board[hx] = OwnedUnit(
                    rng.choice(pool),
                    rng.choice([1, 2, 3, 4]),
                    rng.choice(items) if rng.random() < 0.25 else None,
                )
            bench = [
                OwnedUnit(rng.choice(pool), rng.choice([1, 2, 3, 4]))
                if rng.random() < 0.5
                else None
                for _ in range(BENCH_SIZE)
            ]
            st = MatchShadowState(team_cap=cap, board=board, bench=bench)
            sub, sc = self.brain._find_best_subset(st, cap)
            real_count = sum(1 for u in board.values() if u.troop_id not in mt_data.BOARD_MODIFIER_IDS) + sum(
                1 for u in bench if u is not None
            )
            self.assertEqual(len(sub), min(cap, real_count), msg=f"trial={trial}")
            self.assertTrue(all(e[2].troop_id not in mt_data.BOARD_MODIFIER_IDS for e in sub))
            self.assertGreaterEqual(sc, 0.0)

    def test_step2a_full_bench_sell_and_step2b_multi_sell_liquidation(self) -> None:
        # Step 2A: Full 5/5 bench sells worst ballast for clearly stronger shop card when no merge
        board = {
            HexCoord(0, 1): OwnedUnit("mega_knight", 2),
            HexCoord(0, 2): OwnedUnit("pekka", 2),
        }
        bench_full = [
            OwnedUnit("knight", 1),
            OwnedUnit("archer", 1),
            OwnedUnit("bomber", 1),
            OwnedUnit("barbarian", 1),
            OwnedUnit("spear_goblin", 1),
        ]
        state_full = MatchShadowState(round_number=6, player_hp=8, team_cap=2, board=board, bench=bench_full)
        obs_full = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            time_left=15,
            elixir=6,
            player_hp=8,
            team_deployed=2,
            team_cap=2,
            shop=(
                ShopOffer(0, "archer_queen", 5, affordable=True, has_upgrade_arrow=False),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        act_full = self.brain.choose_action(obs_full, state_full)
        self.assertEqual(act_full.kind, ActionKind.SELL_BENCH)
        self.assertIsNotNone(act_full.bench_slot)

        # Step 2B: Multi-sell liquidation (2 cheap units each refund 1 elixir -> +2 to reach cost 5 from elixir 3)
        board_liq = {
            HexCoord(0, 1): OwnedUnit("mega_knight", 2),
            HexCoord(0, 2): OwnedUnit("archer_queen", 2),
        }
        bench_liq = [
            OwnedUnit("stab_goblin", 1),  # cost 2 -> refund 1
            OwnedUnit("firecracker", 1),  # cost 2 -> refund 1
            OwnedUnit("pekka", 1),
            None,
            None,
        ]
        state_liq = MatchShadowState(round_number=6, player_hp=2, team_cap=2, board=board_liq, bench=bench_liq)
        obs_liq = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            time_left=15,
            elixir=3,
            player_hp=2,
            team_deployed=2,
            team_cap=2,
            shop=(
                ShopOffer(0, "pekka", 5, affordable=False, has_upgrade_arrow=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        act_liq = self.brain.choose_action(obs_liq, state_liq)
        self.assertEqual(act_liq.kind, ActionKind.SELL_BENCH)
        self.assertIn("Multi-sell liquidation", act_liq.reason)
        self.assertIn(act_liq.bench_slot, (0, 1))


class Tier5StateAdversarialTests(unittest.TestCase):
    """Group 6 + Finding 6: mt_state.py raw_label star hints, modifier counts, and board wipe."""

    def test_finding6_choose_quest_raw_label_star_hint_and_parse_suffix(self) -> None:
        self.assertEqual(_parse_recruit_quest_id("knight_1_star"), ("knight", 1))
        self.assertEqual(_parse_recruit_quest_id("giant_3_star"), ("giant", 3))
        self.assertEqual(_parse_recruit_quest_id("giant_3star"), ("giant", 3))
        self.assertIsNone(_parse_recruit_quest_id("not_a_troop_3_star"))

        tracker = ShadowStateTracker()
        obs = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            quest_options=(
                QuestOption(0, "giant", "Get a 3-Star copy of this troop"),
                QuestOption(1, "steady_income", "Steady Income"),
            ),
        )
        tracker.record_action(BotAction(ActionKind.CHOOSE_QUEST, quest_index=0), obs)
        self.assertEqual(tracker.state.bench[0], OwnedUnit("giant", 3))

        # Multiple trait_dummy selections increment _pending_trait_dummy and OOB/None are ignored
        obs_td = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            quest_options=(QuestOption(0, "trait_dummy", "Trait Dummy"), QuestOption(1, "merge_more")),
        )
        tracker.record_action(BotAction(ActionKind.CHOOSE_QUEST, quest_index=0), obs_td)
        tracker.record_action(BotAction(ActionKind.CHOOSE_QUEST, quest_index=0), obs_td)
        self.assertEqual(tracker._pending_trait_dummy, 2)

        before_quests = list(tracker.state.chosen_quests)
        tracker.record_action(BotAction(ActionKind.CHOOSE_QUEST, quest_index=None), obs_td)
        tracker.record_action(BotAction(ActionKind.CHOOSE_QUEST, quest_index=5), obs_td)
        tracker.record_action(BotAction(ActionKind.CHOOSE_QUEST, quest_index=-1), obs_td)
        self.assertEqual(tracker.state.chosen_quests, before_quests)

    def test_two_frame_empty_board_wipe_clears_board_modifiers(self) -> None:
        tracker = ShadowStateTracker()
        mod_hex = HexCoord(3, 1)
        troop_hex = HexCoord(0, 2)

        # Seed a regular troop + excess unlabeled board modifier via 2-frame debounce
        tracker.state.board[troop_hex] = OwnedUnit("knight", 1)
        obs_present = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            team_deployed=1,
            team_cap=2,
            board_slots={
                troop_hex: SlotReading(occupied=True, stars=1),
                mod_hex: SlotReading(occupied=True, stars=1),
            },
        )
        tracker.reconcile(obs_present)
        tracker.reconcile(obs_present)
        self.assertIn(troop_hex, tracker.state.board)
        self.assertIn(mod_hex, tracker.board_modifiers)

        # Frame with team_deployed=1 and empty board_slots resets wipe streak and preserves modifiers
        tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, team_deployed=1, team_cap=2, board_slots={}))
        self.assertIn(mod_hex, tracker.board_modifiers)

        # 1st empty frame (team_deployed=0): preserves board and modifiers
        obs_empty = ScreenObservation(mode=ScreenMode.DEPLOY, team_deployed=0, team_cap=2, board_slots={})
        tracker.reconcile(obs_empty)
        self.assertIn(mod_hex, tracker.board_modifiers)
        self.assertIn(troop_hex, tracker.state.board)

        # 2nd consecutive empty frame (team_deployed=0): wipes both board and _board_modifiers
        tracker.reconcile(obs_empty)
        self.assertEqual(tracker.state.board, {})
        self.assertEqual(tracker.board_modifiers, {})


class Tier5BotAdversarialTests(unittest.TestCase):
    """Group 7: mt_bot.py run_loop retry/reraise, observe CLI, audit-video error exit, execute_action guards."""

    def test_run_loop_retries_window_unavailable_and_reraises_other_runtime_error(self) -> None:
        sleeps: list[float] = []
        win = types.SimpleNamespace(key_down=lambda _code: False)
        bot = mt_bot.MergeTacticsBot(
            window=win,
            reader=Mock(),
            brain=Mock(),
            layout=DEFAULT_LAYOUT,
            sleep_fn=sleeps.append,
        )

        class FakeWindowUnavailable(RuntimeError):
            pass

        FakeWindowUnavailable.__name__ = "WindowUnavailable"

        calls = {"n": 0}

        def flaky_step():
            calls["n"] += 1
            if calls["n"] == 1:
                raise FakeWindowUnavailable("temporarily occluded")
            return (
                ScreenObservation(mode=ScreenMode.DEPLOY),
                BotAction(kind=ActionKind.WAIT, reason="ok"),
                False,
            )

        bot.step = flaky_step  # type: ignore[method-assign]
        iters = bot.run_loop(max_steps=2, poll_interval=0.10)
        self.assertEqual(iters, 2)
        self.assertGreaterEqual(sleeps[0], 0.25)

        def boom_step():
            raise RuntimeError("unexpected fatal failure")

        bot.step = boom_step  # type: ignore[method-assign]
        with self.assertRaisesRegex(RuntimeError, "unexpected fatal failure"):
            bot.run_loop(max_steps=1, poll_interval=0.10)

    def test_cmd_observe_json_max_frames_and_f9_stop(self) -> None:
        dummy_frame = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        fake_live_window = types.ModuleType("live_window")

        class FakeWindowUnavailable(RuntimeError):
            pass

        class FakeWin:
            def __init__(self, f9_on_call: int | None = None) -> None:
                self.f9_calls = 0
                self.f9_on_call = f9_on_call

            def find(self) -> int:
                return 42

            def key_down(self, code: int) -> bool:
                if code == mt_bot.VK_F9:
                    self.f9_calls += 1
                    return self.f9_on_call is not None and self.f9_calls >= self.f9_on_call
                return False

            def capture(self, *, require_focus: bool = True):
                return dummy_frame, (0, 0, CLIENT_WIDTH, CLIENT_HEIGHT)

        fake_live_window.WindowUnavailable = FakeWindowUnavailable
        fake_live_window.GameWindow = lambda: FakeWin()

        obs = ScreenObservation(mode=ScreenMode.BATTLE, round_number=2, elixir=4, player_hp=9)
        fake_mt_layout = types.ModuleType("mt_layout")
        fake_mt_layout.DEFAULT_LAYOUT = DEFAULT_LAYOUT
        fake_mt_vision = types.ModuleType("mt_vision")
        fake_mt_vision.ScreenReader = lambda layout=None: types.SimpleNamespace(read=lambda _f: obs)
        fake_mt_brain = types.ModuleType("mt_brain")
        fake_mt_brain.RoyaleKingBrain = lambda: types.SimpleNamespace(
            choose_action=lambda _o, _s: BotAction(ActionKind.WAIT, reason="idle")
        )

        # --json --max-frames 2
        buf = io.StringIO()
        with patch.dict(
            sys.modules,
            {
                "live_window": fake_live_window,
                "mt_layout": fake_mt_layout,
                "mt_vision": fake_mt_vision,
                "mt_brain": fake_mt_brain,
            },
        ):
            with patch("mt_bot.time.sleep"):
                with redirect_stdout(buf):
                    rc = mt_bot.main(["observe", "--json", "--max-frames", "2", "--interval", "0"])
        self.assertEqual(rc, 0)
        lines = [json.loads(line) for line in buf.getvalue().strip().splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["observation"]["mode"], "battle")
        self.assertEqual(lines[1]["action"]["kind"], "wait")

        # F9 stop on second poll
        fake_live_window.GameWindow = lambda: FakeWin(f9_on_call=2)
        buf_f9 = io.StringIO()
        with patch.dict(
            sys.modules,
            {
                "live_window": fake_live_window,
                "mt_layout": fake_mt_layout,
                "mt_vision": fake_mt_vision,
                "mt_brain": fake_mt_brain,
            },
        ):
            with patch("mt_bot.time.sleep"):
                with redirect_stdout(buf_f9):
                    rc_f9 = mt_bot.main(["observe", "--interval", "0"])
        self.assertEqual(rc_f9, 0)
        self.assertIn("F9 pressed", buf_f9.getvalue())

    def test_cmd_audit_video_exits_1_on_frame_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "err_audit.json"
            with patch(
                "mt_bot.run_audit_video",
                return_value={
                    "summary": {
                        "sampled_frames": 1,
                        "modes_seen": {},
                        "errors": ["frame 0 (0.0s): simulated decode failure"],
                    },
                    "timeline": [],
                },
            ):
                rc = mt_bot.main(["audit-video", "dummy.mp4", "--out", str(out_json)])
            self.assertEqual(rc, 1)

    def test_execute_action_returns_false_for_invalid_missing_coords_and_dry_run(self) -> None:
        bounds = (0, 0, CLIENT_WIDTH, CLIENT_HEIGHT)
        win = types.SimpleNamespace(tap=Mock(), drag=Mock(), capture=Mock())
        bot = mt_bot.MergeTacticsBot(
            window=win,
            reader=Mock(),
            brain=Mock(),
            layout=DEFAULT_LAYOUT,
            sleep_fn=lambda _s: None,
            dry_run=False,
        )

        invalid_actions = [
            BotAction(ActionKind.WAIT),
            BotAction(ActionKind.CHOOSE_QUEST, quest_index=None),
            BotAction(ActionKind.CHOOSE_QUEST, quest_index=-1),
            BotAction(ActionKind.CHOOSE_QUEST, quest_index=2),
            BotAction(ActionKind.BUY_SHOP, shop_slot=None),
            BotAction(ActionKind.BUY_SHOP, shop_slot=-1),
            BotAction(ActionKind.BUY_SHOP, shop_slot=3),
            BotAction(ActionKind.SELL_BENCH, bench_slot=None),
            BotAction(ActionKind.SELL_BENCH, bench_slot=-1),
            BotAction(ActionKind.SELL_BENCH, bench_slot=BENCH_SIZE),
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=None, target_hex=HexCoord(0, 0)),
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=BENCH_SIZE, target_hex=HexCoord(0, 0)),
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=None),
            BotAction(ActionKind.BOARD_TO_BENCH, source_hex=None, bench_slot=0),
            BotAction(ActionKind.MOVE_ON_BOARD, source_hex=None, target_hex=HexCoord(0, 1)),
            BotAction(ActionKind.MOVE_ON_BOARD, source_hex=HexCoord(0, 0), target_hex=None),
            BotAction(ActionKind.MOVE_ON_BOARD, source_hex=HexCoord(0, 0), target_hex=HexCoord(0, 0)),
            BotAction(ActionKind.EQUIP_ITEM, target_hex=None),
        ]
        for act in invalid_actions:
            with self.subTest(action=act):
                self.assertFalse(bot.execute_action(act, bounds))

        # BOARD_TO_BENCH with bench_slot=None when bench is completely full -> False
        bot.tracker.state.bench = [OwnedUnit("knight", 1) for _ in range(BENCH_SIZE)]
        self.assertFalse(bot.execute_action(BotAction(ActionKind.BOARD_TO_BENCH, source_hex=HexCoord(0, 0)), bounds))

        # dry_run=True blocks even valid action
        bot.dry_run = True
        self.assertFalse(bot.execute_action(BotAction(ActionKind.BUY_SHOP, shop_slot=0), bounds))
        win.tap.assert_not_called()
        win.drag.assert_not_called()


if __name__ == "__main__":
    unittest.main()
