"""Shared opaque-box test infrastructure for the E2E suite.

CRITICAL (Wave 1 Discovery Safety):
This module MUST NOT import M1-M4 modules (`live_window`, `capture_cli`,
`mt_layout`, `mt_vision`, `tools`, `mt_data`, `mt_brain`, `mt_state`, `mt_bot`)
at module top-level. All M1-M4 imports happen lazily inside helper functions
called during test execution.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable
from unittest.mock import Mock, patch

import cv2
import numpy as np

E2E_DIR = Path(__file__).resolve().parent
TESTS_DIR = E2E_DIR.parent
PROJECT_ROOT = TESTS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import contracts  # noqa: E402
from contracts import (  # noqa: E402
    ActionKind,
    BENCH_SIZE,
    BotAction,
    GRID_COLS,
    GRID_ROWS,
    HexCoord,
    MatchShadowState,
    NormPoint,
    OwnedUnit,
    QuestOption,
    SHOP_SIZE,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)

VIDEO_PATH = PROJECT_ROOT / "video01.mp4"
VIDEO_V2_PATH = PROJECT_ROOT / "video02.mp4"
BANK_PATH = PROJECT_ROOT / "assets" / "templates" / "bank.npz"
LAYOUT_PREVIEW_PATH = PROJECT_ROOT / "assets" / "templates" / "layout_preview.jpg"

VIDEO_CLIENT_X = 0
VIDEO_CLIENT_Y = 36
VIDEO_CLIENT_W = 608
VIDEO_CLIENT_H = 1094

VIDEO_V2_CLIENT_X = 1027
VIDEO_V2_CLIENT_W = 608
VIDEO_V2_Y_TOP_EARLY = 26
VIDEO_V2_Y_TOP_MAIN = 28

M1_TO_M4_MODULES = frozenset({
    "live_window",
    "capture_cli",
    "mt_layout",
    "mt_vision",
    "tools",
    "tools.calibrate_video",
    "mt_data",
    "mt_brain",
    "mt_state",
    "mt_bot",
})

CANONICAL_ORIGINS = frozenset({"clan", "noble", "goblin", "undead", "forest", "ace"})
CANONICAL_ROLES = frozenset({"warrior", "tank", "ranger", "superstar", "assassin", "blaster"})
CANONICAL_TRAITS = CANONICAL_ORIGINS | CANONICAL_ROLES

CANONICAL_TROOPS = frozenset({
    # Clan
    "archer", "barbarian", "valkyrie", "giant", "archer_queen",
    # Noble
    "knight", "musketeer", "royal_giant", "princess", "golden_knight",
    # Goblin
    "stab_goblin", "spear_goblin", "dart_goblin", "goblin_demolisher", "goblin_machine",
    # Undead
    "bomber", "giant_skeleton", "royal_ghost", "witch", "skeleton_king",
    # Forest
    "firecracker", "magic_archer", "bandit", "boss_bandit",
    # Ace
    "pekka", "dark_prince", "executioner", "mini_pekka", "mega_knight",
})

CANONICAL_EQUIPMENT = frozenset({
    "lumberjacks_jar",
    "maidens_shield",
    "princes_lance",
    "valkyries_axe",
    "pekkas_sword",
    "archer_queens_cape",
    "dagger",
    "dragon_scale",
    "battle_healers_blessing",
    "mage_wand",
    "controllers_enchantment",
    "fishermans_hook",
    "legendary_lance",
    "legendary_shield",
    "legendary_axe",
})

CANONICAL_EMBLEMS = frozenset({
    "ace_emblem",
    "clan_emblem",
    "noble_emblem",
    "goblin_emblem",
    "undead_emblem",
    "forest_emblem",
    "ranger_emblem",
    "tank_emblem",
    "warrior_emblem",
    "superstar_emblem",
    "assassin_emblem",
    "blaster_emblem",
})

CANONICAL_ITEMS = CANONICAL_EQUIPMENT | CANONICAL_EMBLEMS | frozenset({"unknown_item"})
CANONICAL_CORE_QUESTS = frozenset({
    "steady_income",
    "extra_elixir",
    "random_recruit",
    "team_size",
    "merge_elixir",
})
CANONICAL_ITER2_QUESTS = frozenset({
    "trait_dummy",
    "merge_more",
    "legendary_lance",
})
CANONICAL_BOARD_MODIFIER_IDS = frozenset({
    "elixir_collector",
    "trait_dummy",
})
CANONICAL_RECRUIT_QUESTS = frozenset(
    f"{t}_{s}star" for t in CANONICAL_TROOPS for s in (1, 2, 3)
)

SNAKE_CASE_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def ensure_project_root_on_path() -> None:
    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def require_module(name: str) -> Any:
    """Import and return a target module lazily; never skip on missing modules."""
    ensure_project_root_on_path()
    return importlib.import_module(name)


def require_symbol(module_name: str, attr: str) -> Any:
    """Import module lazily and return contracted attribute."""
    mod = require_module(module_name)
    return getattr(mod, attr)


def load_video_client_frame(sec: float, video_path: Path | None = None) -> np.ndarray:
    """Read a frame at `sec` seconds, normalize v1/v2/1080 client crop to (1094, 608, 3) RGB uint8."""
    target = Path(video_path) if video_path is not None else VIDEO_PATH
    if not target.is_file():
        raise FileNotFoundError(f"Video file not found: {target}")
    cap = cv2.VideoCapture(str(target))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {target}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_idx = max(0, round(sec * fps))
        if total > 0:
            frame_idx = min(frame_idx, total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Failed to read frame {frame_idx} ({sec}s) from {target}")
    finally:
        cap.release()

    h, w = bgr.shape[:2]
    if (w, h) == (616, 1130):
        bgr = bgr[
            VIDEO_CLIENT_Y : VIDEO_CLIENT_Y + VIDEO_CLIENT_H,
            VIDEO_CLIENT_X : VIDEO_CLIENT_X + VIDEO_CLIENT_W,
        ]
    elif (w, h) == (1636, 1116):
        x0 = VIDEO_V2_CLIENT_X
        x1 = x0 + VIDEO_V2_CLIENT_W
        row25_mean = float(bgr[25, x0:x1].mean())
        row26_mean = float(bgr[26, x0:x1].mean())
        if row25_mean > 150.0 and row26_mean < 50.0:
            y_top = VIDEO_V2_Y_TOP_EARLY
        else:
            y_top = VIDEO_V2_Y_TOP_MAIN
        cropped = bgr[y_top:1116, x0:x1]
        pad_h = VIDEO_CLIENT_H - cropped.shape[0]
        if pad_h > 0:
            bgr = np.pad(cropped, ((0, pad_h), (0, 0), (0, 0)), mode="edge")
        else:
            bgr = cropped[:VIDEO_CLIENT_H, :VIDEO_V2_CLIENT_W]
    elif (w, h) == (608, 1080):
        bgr = np.pad(bgr, ((0, VIDEO_CLIENT_H - 1080), (0, 0), (0, 0)), mode="edge")

    rgb = bgr[:, :, ::-1].copy()
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def load_video_v2_client_frame(sec: float) -> np.ndarray:
    """Read a frame from Video 2 (1636x1116 side-by-side) cropped & padded to (1094, 608, 3) RGB uint8."""
    return load_video_client_frame(sec, video_path=VIDEO_V2_PATH)


def write_synthetic_mp4(
    path: Path,
    *,
    size: tuple[int, int] = (616, 1130),
    fps: float = 10.0,
    num_frames: int = 12,
    frames_bgr: list[np.ndarray] | None = None,
) -> Path:
    """Write a synthetic MP4 video for CLI and calibration tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {path}")
    try:
        if frames_bgr is not None:
            for frame in frames_bgr:
                writer.write(frame)
        else:
            for idx in range(num_frames):
                frame = np.zeros((h, w, 3), dtype=np.uint8)
                frame[:, :] = (240, 20, 20)
                inner = (20, 200, 40) if idx < num_frames // 2 else (30, 60, 220)
                if (w, h) == (616, 1130):
                    frame[36:1130, 0:608] = inner
                elif (w, h) == (1636, 1116):
                    frame[:, :VIDEO_V2_CLIENT_X] = (18, 18, 18)
                    frame[:VIDEO_V2_Y_TOP_MAIN, VIDEO_V2_CLIENT_X:] = (245, 242, 240)
                    frame[VIDEO_V2_Y_TOP_MAIN:1116, VIDEO_V2_CLIENT_X : VIDEO_V2_CLIENT_X + VIDEO_V2_CLIENT_W] = inner
                else:
                    frame[:, :] = inner
                writer.write(frame)
    finally:
        writer.release()
    return path


@contextlib.contextmanager
def patch_window_sleep(*, side_effect: Any = None):
    """Patch live_window.sleep (if bound directly) and time.sleep fallback."""
    lw = require_module("live_window")
    mock_obj = Mock(side_effect=side_effect)
    with contextlib.ExitStack() as stack:
        if hasattr(lw, "sleep"):
            stack.enter_context(patch.object(lw, "sleep", mock_obj))
        stack.enter_context(patch("time.sleep", mock_obj))
        yield mock_obj


@contextlib.contextmanager
def forbid_win32_calls():
    """Block any attempt to load real Win32 DLLs in E2E tests."""
    original_windll = ctypes.WinDLL
    original_oledll = getattr(ctypes, "OleDLL", None)

    def _blocked_dll(name, *args, **kwargs):
        raise AssertionError(f"Real Win32 DLL call forbidden in E2E tests: {name}")

    ctypes.WinDLL = _blocked_dll  # type: ignore[assignment]
    if original_oledll is not None:
        ctypes.OleDLL = _blocked_dll  # type: ignore[assignment]
    try:
        yield
    finally:
        ctypes.WinDLL = original_windll  # type: ignore[assignment]
        if original_oledll is not None:
            ctypes.OleDLL = original_oledll  # type: ignore[assignment]


def make_mocked_game_window(
    bounds: tuple[int, int, int, int] = (100, 200, 608, 1094),
    *,
    foreground: bool = True,
    owns: bool | Callable[[tuple[int, int]], bool] = True,
    owns_points: Callable[[int, int], bool] | None = None,
    print_window_ok: bool = True,
    f9_pressed: bool = False,
    initial_cursor: tuple[int, int] = (10, 20),
    handle: int = 11,
) -> Any:
    """Create a GameWindow instance via GameWindow.__new__ with mocked Win32 DLLs."""
    GameWindow = require_symbol("live_window", "GameWindow")
    win = GameWindow.__new__(GameWindow)
    win.handle = handle
    win.user = Mock()
    win.gdi = Mock()
    win.enumerator = lambda callback: callback

    owns_bool = bool(owns) if not callable(owns) else True
    state: dict[str, Any] = {
        "handle": handle,
        "bounds": bounds,
        "foreground_hwnd": handle if foreground else 999,
        "iconic": False,
        "owns_hwnd": handle if owns_bool else 999,
        "print_window_ok": bool(print_window_ok),
        "f9_pressed": f9_pressed,
        "cursor": [initial_cursor[0], initial_cursor[1]],
        "cursor_history": [],
        "mouse_events": [],
        "print_window_calls": [],
        "bitblt_calls": 0,
        "titles": {handle: "Clash Royale - Mocked"},
    }
    win._test_state = state
    win.title = lambda h: state["titles"].get(h, "")

    last_pt = [0, 0]

    def _window_from_point(pt):
        if hasattr(pt, "x") and hasattr(pt, "y"):
            last_pt[0], last_pt[1] = int(pt.x), int(pt.y)
        elif isinstance(pt, (tuple, list)) and len(pt) >= 2:
            last_pt[0], last_pt[1] = int(pt[0]), int(pt[1])
        return 111

    def _get_ancestor(_child, _flag):
        px, py = last_pt
        if owns_points is not None:
            return handle if owns_points(px, py) else 999
        if callable(owns):
            return handle if owns((px, py)) else 999
        return state["owns_hwnd"]

    def _print_window(hwnd, _hdc, flags=0):
        state["print_window_calls"].append((hwnd, int(flags)))
        return 1 if state["print_window_ok"] else 0

    def _bitblt(*_args):
        state["bitblt_calls"] += 1
        return 1

    def _get_dibits(_hdc, _hbmp, _start, lines, buf, _bmi, _usage):
        try:
            if isinstance(buf, ctypes.Array):
                ctypes.memset(buf, 42, ctypes.sizeof(buf))
            elif hasattr(buf, "_obj") and isinstance(buf._obj, ctypes.Array):
                ctypes.memset(buf._obj, 42, ctypes.sizeof(buf._obj))
        except Exception:
            pass
        return int(lines)

    dib_buf = (ctypes.c_ubyte * (2048 * 2048 * 4))()
    ctypes.memset(dib_buf, 42, ctypes.sizeof(dib_buf))
    state["_dib_buf"] = dib_buf

    def _create_dib_section(_hdc, _pbmi, _usage, ppv_bits, _hsection, _offset):
        addr = ctypes.addressof(dib_buf)
        if hasattr(ppv_bits, "_obj"):
            ppv_bits._obj.value = addr
        elif isinstance(ppv_bits, ctypes.c_void_p):
            ppv_bits.value = addr
        return 204

    win.user.IsWindow.side_effect = lambda h: h in state["titles"]
    win.user.IsWindowVisible.side_effect = lambda h: h in state["titles"]
    win.user.IsIconic.side_effect = lambda _h: state["iconic"]
    win.user.GetForegroundWindow.side_effect = lambda: state["foreground_hwnd"]
    win.user.WindowFromPoint.side_effect = _window_from_point
    win.user.GetAncestor.side_effect = _get_ancestor
    win.user.GetAsyncKeyState.side_effect = lambda code: (
        0x8000 if (code == 0x78 and state["f9_pressed"]) else 0
    )
    win.user.PrintWindow.side_effect = _print_window
    win.user.GetDC.return_value = 200
    win.user.ReleaseDC.return_value = 1

    win.gdi.CreateCompatibleDC.return_value = 201
    win.gdi.CreateCompatibleBitmap.return_value = 202
    win.gdi.CreateDIBSection.side_effect = _create_dib_section
    win.gdi.SelectObject.return_value = 203
    win.gdi.BitBlt.side_effect = _bitblt
    win.gdi.GetDIBits.side_effect = _get_dibits
    win.gdi.DeleteObject.return_value = 1
    win.gdi.DeleteDC.return_value = 1

    def _enum_windows(cb, _lparam):
        for h in list(state["titles"]):
            cb(h, 0)
        return True

    def _get_client_rect(_h, rect_ptr):
        _, _, w, h = state["bounds"]
        rect_ptr._obj.left = 0
        rect_ptr._obj.top = 0
        rect_ptr._obj.right = w
        rect_ptr._obj.bottom = h
        return True

    def _client_to_screen(_h, pt_ptr):
        x, y, _, _ = state["bounds"]
        pt_ptr._obj.x = x
        pt_ptr._obj.y = y
        return True

    def _set_cursor_pos(x, y):
        state["cursor"] = [int(x), int(y)]
        state["cursor_history"].append((int(x), int(y)))
        return True

    def _get_cursor_pos(pt_ptr):
        pt_ptr._obj.x, pt_ptr._obj.y = state["cursor"]
        return True

    def _mouse_event(flags, *args):
        state["mouse_events"].append(int(flags))

    win.user.EnumWindows.side_effect = _enum_windows
    win.user.GetClientRect.side_effect = _get_client_rect
    win.user.ClientToScreen.side_effect = _client_to_screen
    win.user.SetCursorPos.side_effect = _set_cursor_pos
    win.user.GetCursorPos.side_effect = _get_cursor_pos
    win.user.mouse_event.side_effect = _mouse_event
    return win


class FakeGameWindow:
    """In-memory duck-typed GameWindow for MergeTacticsBot tests (zero Win32)."""

    def __init__(
        self,
        *,
        window_title: str = "Clash Royale - Fake",
        bounds: tuple[int, int, int, int] = (0, 0, 608, 1094),
        frames: list[np.ndarray] | None = None,
        present: bool = True,
        focused: bool = True,
        accept_require_focus: bool = False,
        key_down_fn: Callable[[int], bool] | None = None,
    ) -> None:
        self.window_title = window_title
        self._bounds = bounds
        self.present = present
        self._focused = focused
        self.accept_require_focus = bool(accept_require_focus)
        self.handle: int | None = 101 if present else None
        self.frames = list(frames) if frames is not None else [np.zeros((1094, 608, 3), dtype=np.uint8)]
        self._frame_idx = 0
        self.key_states: dict[int, bool] = {}
        self.key_down_fn = key_down_fn
        self.action_log: list[dict[str, Any]] = []
        self.focus_calls = 0
        self.capture_calls = 0
        self.capture_require_focus_calls: list[bool] = []
        self.key_polls = 0
        if self.accept_require_focus:
            self.capture = self._capture_with_focus  # type: ignore[method-assign]

    def find(self) -> int | None:
        self.handle = 101 if self.present else None
        return self.handle

    def title(self, handle: int) -> str:
        return self.window_title if (self.present and handle == 101) else ""

    def focused(self) -> bool:
        return bool(self.present and self._focused)

    def focus(self) -> bool:
        self.focus_calls += 1
        if not self.present:
            return False
        self._focused = True
        return True

    def bounds(self) -> tuple[int, int, int, int]:
        if not self.present:
            WindowUnavailable = require_symbol("live_window", "WindowUnavailable")
            raise WindowUnavailable("Fake window unavailable")
        return self._bounds

    def owns(self, point: tuple[int, int]) -> bool:
        x, y, w, h = self._bounds
        return x <= point[0] < x + w and y <= point[1] < y + h

    def _next_frame(self) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        self.capture_calls += 1
        idx = min(self._frame_idx, len(self.frames) - 1)
        frame = self.frames[idx]
        if self._frame_idx < len(self.frames) - 1:
            self._frame_idx += 1
        return frame.copy(), self._bounds

    def capture(self) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        if not self.focused():
            WindowUnavailable = require_symbol("live_window", "WindowUnavailable")
            raise WindowUnavailable("Fake window not focused")
        return self._next_frame()

    def _capture_with_focus(self, *, require_focus: bool = True) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        self.capture_require_focus_calls.append(bool(require_focus))
        if not self.present:
            WindowUnavailable = require_symbol("live_window", "WindowUnavailable")
            raise WindowUnavailable("Fake window unavailable")
        if require_focus and not self.focused():
            WindowUnavailable = require_symbol("live_window", "WindowUnavailable")
            raise WindowUnavailable("Fake window not focused")
        return self._next_frame()

    def key_down(self, code: int) -> bool:
        self.key_polls += 1
        if self.key_down_fn is not None:
            return bool(self.key_down_fn(code))
        return bool(self.key_states.get(code, False))

    def tap(
        self,
        bounds: tuple[int, int, int, int],
        point: tuple[float, float],
        *,
        jitter: float = 0.004,
        hold_s: float = 0.035,
        restore_cursor: bool = False,
    ) -> None:
        if self.key_down(0x78):
            WindowUnavailable = require_symbol("live_window", "WindowUnavailable")
            raise WindowUnavailable("F9 pressed")
        self.action_log.append({
            "op": "tap",
            "bounds": bounds,
            "point": tuple(point),
            "jitter": jitter,
            "hold_s": hold_s,
            "restore_cursor": restore_cursor,
        })

    def drag(
        self,
        bounds: tuple[int, int, int, int],
        start: tuple[float, float],
        end: tuple[float, float],
        *,
        duration_s: float = 0.22,
        steps: int = 14,
        jitter: float = 0.003,
        hold_start_s: float = 0.05,
        hold_end_s: float = 0.06,
        restore_cursor: bool = False,
    ) -> None:
        if self.key_down(0x78):
            WindowUnavailable = require_symbol("live_window", "WindowUnavailable")
            raise WindowUnavailable("F9 pressed")
        self.action_log.append({
            "op": "drag",
            "bounds": bounds,
            "start": tuple(start),
            "end": tuple(end),
            "duration_s": duration_s,
            "steps": steps,
            "mouse_up_safe": True,
        })

    def play_card(self, bounds: tuple[int, int, int, int], card: tuple[float, float], tile: tuple[float, float]) -> None:
        self.action_log.append({"op": "play_card", "bounds": bounds, "card": card, "tile": tile})


def run_python_cli(
    script_rel: str,
    args: list[str],
    *,
    timeout: float = 180.0,
) -> subprocess.CompletedProcess[str]:
    """Run a repo CLI script in a fresh subprocess using the active .venv python."""
    script_path = PROJECT_ROOT / script_rel
    return subprocess.run(
        [sys.executable, "-B", str(script_path), *args],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def run_cli_with_mocked_window(
    script_rel: str,
    argv: list[str],
    *,
    present: bool = True,
    title: str = "Clash Royale - Mocked",
    bounds: tuple[int, int, int, int] = (0, 0, 608, 1094),
    focused: bool = True,
    focus_ok: bool = True,
    accept_require_focus: bool = False,
    capture_error: str | None = None,
    bounds_error: str | None = None,
    frame_rgb: np.ndarray | None = None,
    timeout: float = 60.0,
) -> tuple[int, str, str, list[dict[str, Any]]]:
    """Run a CLI script in an isolated subprocess with live_window.GameWindow mocked and Win32 blocked."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        log_path = tmp_dir / "calls.json"
        frame_path = tmp_dir / "frame.npy"
        if frame_rgb is None:
            frame_rgb = np.zeros((bounds[3], bounds[2], 3), dtype=np.uint8)
        np.save(frame_path, frame_rgb)

        if accept_require_focus:
            capture_method_code = f"""
    def capture(self, *, require_focus=True):
        calls.append({{"op": "capture", "require_focus": bool(require_focus)}})
        if require_focus and not self.focused():
            raise live_window.WindowUnavailable("Not focused")
        if {capture_error!r} is not None:
            raise live_window.WindowUnavailable({capture_error!r})
        return frame.copy(), {bounds!r}
"""
        else:
            capture_method_code = f"""
    def capture(self):
        calls.append({{"op": "capture"}})
        if {capture_error!r} is not None:
            raise live_window.WindowUnavailable({capture_error!r})
        return frame.copy(), {bounds!r}
"""

        runner_code = f"""
import ctypes, json, runpy, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, {str(PROJECT_ROOT)!r})

def _blocked_dll(name, *args, **kwargs):
    raise AssertionError(f"Real Win32 DLL forbidden: {{name}}")
ctypes.WinDLL = _blocked_dll
if hasattr(ctypes, "OleDLL"):
    ctypes.OleDLL = _blocked_dll

import live_window
calls = []
frame = np.load({str(frame_path)!r})

class _MockGameWindow:
    def __init__(self):
        self.handle = 101 if {present!r} else None
        self._focused = {focused!r}

    def find(self):
        calls.append({{"op": "find"}})
        self.handle = 101 if {present!r} else None
        return self.handle

    def title(self, handle):
        calls.append({{"op": "title", "handle": handle}})
        return {title!r} if self.handle else ""

    def focused(self):
        calls.append({{"op": "focused"}})
        return bool(self.handle and self._focused)

    def focus(self):
        calls.append({{"op": "focus"}})
        if not self.handle:
            return False
        self._focused = bool({focus_ok!r})
        return self._focused

    def bounds(self):
        calls.append({{"op": "bounds"}})
        if {bounds_error!r} is not None:
            raise live_window.WindowUnavailable({bounds_error!r})
        if not self.handle:
            raise live_window.WindowUnavailable("No window")
        return {bounds!r}

    def owns(self, pt):
        return True
{capture_method_code}
    def key_down(self, code):
        return False

    def tap(self, *args, **kwargs):
        calls.append({{"op": "tap"}})

    def drag(self, *args, **kwargs):
        calls.append({{"op": "drag"}})

    def play_card(self, *args, **kwargs):
        calls.append({{"op": "play_card"}})

    def mouse_event(self, *args, **kwargs):
        calls.append({{"op": "mouse_event"}})

live_window.GameWindow = _MockGameWindow
sys.argv = [{script_rel!r}, *{argv!r}]
rc = 0
try:
    runpy.run_path(str(Path({str(PROJECT_ROOT)!r}) / {script_rel!r}), run_name="__main__")
except SystemExit as exc:
    rc = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
finally:
    Path({str(log_path)!r}).write_text(json.dumps(calls), encoding="utf-8")
sys.exit(rc)
"""
        proc = subprocess.run(
            [sys.executable, "-B", "-c", runner_code],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        calls = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else []
        return proc.returncode, proc.stdout, proc.stderr, calls


def make_shop(offers: list[ShopOffer | dict[str, Any]] | None = None) -> tuple[ShopOffer, ShopOffer, ShopOffer]:
    base = [ShopOffer(0), ShopOffer(1), ShopOffer(2)]
    if offers:
        for idx, item in enumerate(offers[:SHOP_SIZE]):
            if isinstance(item, ShopOffer):
                base[idx] = item
            else:
                base[idx] = ShopOffer(slot=idx, **item)
    return (base[0], base[1], base[2])


def make_bench(units: list[SlotReading | None] | None = None) -> tuple[SlotReading, ...]:
    base = [SlotReading() for _ in range(BENCH_SIZE)]
    if units:
        for idx, u in enumerate(units[:BENCH_SIZE]):
            if u is not None:
                base[idx] = u
    return tuple(base)


def make_obs(
    *,
    mode: ScreenMode = ScreenMode.DEPLOY,
    round_number: int | None = 1,
    time_left: int | None = 15,
    elixir: int | None = 5,
    player_hp: int | None = 10,
    team_deployed: int | None = 0,
    team_cap: int | None = 2,
    damage_panel_open: bool = False,
    scouting_back_visible: bool = False,
    unit_popup_open: bool = False,
    shop: tuple[ShopOffer, ShopOffer, ShopOffer] | None = None,
    inventory_item_id: str | None = None,
    has_inventory_item: bool = False,
    bench_slots: tuple[SlotReading, ...] | None = None,
    board_slots: dict[HexCoord, SlotReading] | None = None,
    quest_options: tuple[QuestOption, QuestOption] | None = None,
) -> ScreenObservation:
    return ScreenObservation(
        mode=mode,
        round_number=round_number,
        time_left=time_left,
        elixir=elixir,
        player_hp=player_hp,
        team_deployed=team_deployed,
        team_cap=team_cap,
        damage_panel_open=damage_panel_open,
        scouting_back_visible=scouting_back_visible,
        unit_popup_open=unit_popup_open,
        shop=shop if shop is not None else make_shop(),
        inventory_item_id=inventory_item_id,
        has_inventory_item=has_inventory_item or (inventory_item_id is not None),
        bench_slots=bench_slots if bench_slots is not None else make_bench(),
        board_slots=dict(board_slots) if board_slots is not None else {},
        quest_options=quest_options,
    )


def make_state(
    *,
    ruler: str = "royale_king",
    round_number: int = 1,
    player_hp: int = 10,
    team_cap: int = 2,
    bench: list[OwnedUnit | None] | None = None,
    board: dict[HexCoord, OwnedUnit] | None = None,
    inventory_item_id: str | None = None,
    unlocked_quest_troops: set[str] | None = None,
    chosen_quests: list[str] | None = None,
) -> MatchShadowState:
    bench_list: list[OwnedUnit | None] = [None] * BENCH_SIZE
    if bench is not None:
        for idx, item in enumerate(bench[:BENCH_SIZE]):
            bench_list[idx] = item
    return MatchShadowState(
        ruler=ruler,
        round_number=round_number,
        player_hp=player_hp,
        team_cap=team_cap,
        bench=bench_list,
        board=dict(board) if board is not None else {},
        inventory_item_id=inventory_item_id,
        unlocked_quest_troops=set(unlocked_quest_troops) if unlocked_quest_troops else set(),
        chosen_quests=list(chosen_quests) if chosen_quests else [],
    )


def assert_bot_action_valid(test_case: Any, action: BotAction) -> None:
    """Assert contracted BotAction type and mandatory payload coupling invariants."""
    test_case.assertIsInstance(action, BotAction)
    test_case.assertIsInstance(action.kind, ActionKind)

    if action.kind == ActionKind.BOARD_TO_BENCH:
        test_case.assertIsInstance(action.source_hex, HexCoord)
        test_case.assertIsNotNone(action.bench_slot)
        test_case.assertTrue(0 <= action.bench_slot < BENCH_SIZE)
    elif action.kind == ActionKind.BENCH_TO_BOARD:
        test_case.assertIsNotNone(action.bench_slot)
        test_case.assertTrue(0 <= action.bench_slot < BENCH_SIZE)
        test_case.assertIsInstance(action.target_hex, HexCoord)
    elif action.kind == ActionKind.MOVE_ON_BOARD:
        test_case.assertIsInstance(action.source_hex, HexCoord)
        test_case.assertIsInstance(action.target_hex, HexCoord)
        test_case.assertNotEqual(action.source_hex, action.target_hex)
    elif action.kind == ActionKind.EQUIP_ITEM:
        test_case.assertIsInstance(action.target_hex, HexCoord)
    elif action.kind == ActionKind.BUY_SHOP:
        test_case.assertIsNotNone(action.shop_slot)
        test_case.assertTrue(0 <= action.shop_slot < SHOP_SIZE)
    elif action.kind == ActionKind.SELL_BENCH:
        test_case.assertIsNotNone(action.bench_slot)
        test_case.assertTrue(0 <= action.bench_slot < BENCH_SIZE)
    elif action.kind == ActionKind.CHOOSE_QUEST:
        test_case.assertIn(action.quest_index, (0, 1))


def spec_cost(spec: Any) -> int | None:
    """Safely inspect troop cost without assuming uncontracted TroopSpec attribute name."""
    for attr in ("cost", "elixir", "elixir_cost"):
        val = getattr(spec, attr, None)
        if isinstance(val, int):
            return val
    return None


def spec_traits(spec: Any) -> set[str]:
    """Safely inspect troop traits without assuming uncontracted TroopSpec attribute names."""
    found: set[str] = set()
    for attr in ("origin", "role", "role_trait", "class_trait"):
        val = getattr(spec, attr, None)
        if isinstance(val, str):
            found.add(val)
    for attr in ("traits",):
        vals = getattr(spec, attr, None)
        if isinstance(vals, (tuple, list, set, frozenset)):
            found.update(v for v in vals if isinstance(v, str))
    return found


def drive_bot_steps(bot: Any, fake_win: FakeGameWindow, max_steps: int) -> None:
    """Opaque-box helper to advance MergeTacticsBot for `max_steps` without Win32."""
    for method_name in ("step", "run_once", "tick"):
        fn = getattr(bot, method_name, None)
        if callable(fn):
            for _ in range(max_steps):
                if fake_win.key_down(0x78):
                    break
                fn()
            return

    for run_attr in ("run", "run_loop"):
        run_fn = getattr(bot, run_attr, None)
        if not callable(run_fn):
            continue
        sig = inspect.signature(run_fn)
        kwargs: dict[str, Any] = {}
        has_step_limit = False
        for param_name in ("max_steps", "max_iterations", "steps"):
            if param_name in sig.parameters:
                kwargs[param_name] = max_steps
                has_step_limit = True
                break
        if "start_paused" in sig.parameters:
            kwargs["start_paused"] = False
        if "poll_interval" in sig.parameters:
            kwargs["poll_interval"] = 0.0

        if not has_step_limit:
            # Arm F8 toggle if bot starts paused and F9 after max_steps captures
            orig_key_fn = fake_win.key_down_fn
            polls = {"n": 0}

            def _auto_key(code: int) -> bool:
                if orig_key_fn is not None and orig_key_fn(code):
                    return True
                polls["n"] += 1
                if code == 0x77 and fake_win.capture_calls == 0 and polls["n"] <= 3:
                    return True
                if code == 0x78 and fake_win.capture_calls >= max_steps:
                    return True
                return False

            fake_win.key_down_fn = _auto_key
        run_fn(**kwargs)
        return

    raise AssertionError("MergeTacticsBot exposes neither step/run_once/tick nor run/run_loop()")


def norm_point_tuple(pt: Any) -> tuple[float, float]:
    return (float(pt[0]), float(pt[1]))


def discover_calibrate_build_command(
    video_path: Path,
    bank_out: Path,
    preview_out: Path,
) -> list[str]:
    """Inspect `tools/calibrate_video.py --help` (and subcommand `--help`) for build CLI args."""
    help_proc = run_python_cli("tools/calibrate_video.py", ["--help"])
    if help_proc.returncode != 0:
        raise AssertionError(
            f"tools/calibrate_video.py --help failed (rc={help_proc.returncode}): {help_proc.stderr}"
        )
    help_text = help_proc.stdout + "\n" + help_proc.stderr

    subcmd: str | None = None
    for candidate in ("calibrate", "build"):
        if re.search(rf"(?<![a-z0-9_-]){re.escape(candidate)}(?![a-z0-9_-])", help_text):
            sub_help = run_python_cli("tools/calibrate_video.py", [candidate, "--help"])
            if sub_help.returncode == 0:
                subcmd = candidate
                help_text = sub_help.stdout + "\n" + sub_help.stderr
                break

    flags = set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", help_text))
    args: list[str] = [subcmd] if subcmd else []

    if "--video" in flags:
        args.extend(["--video", str(video_path)])
    if "--bank" in flags:
        args.extend(["--bank", str(bank_out)])
    elif "--out-bank" in flags:
        args.extend(["--out-bank", str(bank_out)])
    if "--preview" in flags:
        args.extend(["--preview", str(preview_out)])
    elif "--out-preview" in flags:
        args.extend(["--out-preview", str(preview_out)])
    if "--out-dir" in flags and "--bank" not in flags:
        args.extend(["--out-dir", str(bank_out.parent)])
    if "--video" not in flags:
        args.append(str(video_path))
    return args


def discover_calibrate_append_command(
    bank_path: Path,
    source_path: Path,
    label_id: str,
    *,
    is_video: bool = False,
    time_sec: float | None = None,
    slot: int = 0,
    append_variant: bool = False,
    overwrite: bool = False,
) -> list[str]:
    """Inspect `tools/calibrate_video.py --help` dynamically to build an append CLI invocation."""
    help_proc = run_python_cli("tools/calibrate_video.py", ["--help"])
    if help_proc.returncode != 0:
        raise AssertionError(
            f"tools/calibrate_video.py --help failed (rc={help_proc.returncode}): {help_proc.stderr}"
        )
    help_text = help_proc.stdout + "\n" + help_proc.stderr

    # Detect subcommands if argparse subparsers are used (match whole tokens only)
    subcmd: str | None = None
    for candidate in ("add-troop", "append-troop", "append", "add-template", "add", "update"):
        if re.search(rf"(?<![a-z0-9_-]){re.escape(candidate)}(?![a-z0-9_-])", help_text):
            sub_help = run_python_cli("tools/calibrate_video.py", [candidate, "--help"])
            if sub_help.returncode == 0:
                subcmd = candidate
                help_text = sub_help.stdout + "\n" + sub_help.stderr
                break

    flags = set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", help_text))

    def _pick(*candidates: str) -> str | None:
        for c in candidates:
            if c in flags:
                return c
        return None

    args: list[str] = [subcmd] if subcmd else []

    if is_video:
        src_flag = _pick("--append-video", "--add-video", "--video", "--source", "--input")
    else:
        src_flag = _pick("--append-image", "--add-image", "--add-template", "--image", "--screenshot", "--png", "--source", "--input")

    if not src_flag and not subcmd:
        raise AssertionError(
            "tools/calibrate_video.py --help does not advertise any template append/add CLI subcommand or flags; "
            f"saw flags={sorted(flags)}"
        )

    bank_flag = _pick("--bank", "--out", "--output", "--templates")
    id_flag = _pick("--id", "--label", "--name", "--troop", "--template-id")
    time_flag = _pick("--time", "--timestamp", "--sec")
    slot_flag = _pick("--slot", "--shop-slot")

    if bank_flag:
        args.extend([bank_flag, str(bank_path)])
    if id_flag:
        args.extend([id_flag, label_id])
    if slot_flag:
        args.extend([slot_flag, str(slot)])
    if src_flag:
        args.extend([src_flag, str(source_path)])
    else:
        args.append(str(source_path))
    if is_video and time_sec is not None and time_flag:
        args.extend([time_flag, str(time_sec)])
    if append_variant:
        if "--append-variant" in flags:
            args.append("--append-variant")
        elif "--overwrite" in flags:
            args.append("--overwrite")
    elif overwrite and "--overwrite" in flags:
        args.append("--overwrite")

    return args


def discover_bot_observe_command() -> list[str]:
    """Inspect `mt_bot.py observe --help` for bounded single-shot flags (`--once` / `--max-frames`)."""
    proc = run_python_cli("mt_bot.py", ["observe", "--help"])
    if proc.returncode != 0:
        return ["observe"]
    flags = set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", proc.stdout + "\n" + proc.stderr))
    if "--once" in flags:
        return ["observe", "--once"]
    if "--max-frames" in flags:
        return ["observe", "--max-frames", "1"]
    return ["observe"]
