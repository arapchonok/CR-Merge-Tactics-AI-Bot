"""Read the foreground game window and send normal Windows mouse input."""

import ctypes as ct
import math
import random
import sys
from ctypes import wintypes as wt
from time import sleep

import numpy as np


INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_MOVE_ABS = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK

SM_CXSCREEN = 0
SM_CYSCREEN = 1
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79


class WindowUnavailable(RuntimeError):
    pass


class BitmapInfo(ct.Structure):
    _fields_ = [
        ("size", wt.DWORD), ("width", wt.LONG), ("height", wt.LONG),
        ("planes", wt.WORD), ("bits", wt.WORD), ("compression", wt.DWORD),
        ("image_size", wt.DWORD), ("x_ppm", wt.LONG), ("y_ppm", wt.LONG),
        ("colors", wt.DWORD), ("important_colors", wt.DWORD),
    ]


class MouseInput(ct.Structure):
    _fields_ = [
        ("dx", wt.LONG),
        ("dy", wt.LONG),
        ("mouseData", wt.DWORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ct.c_size_t),
    ]


class KeybdInput(ct.Structure):
    _fields_ = [
        ("wVk", wt.WORD),
        ("wScan", wt.WORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ct.c_size_t),
    ]


class HardwareInput(ct.Structure):
    _fields_ = [
        ("uMsg", wt.DWORD),
        ("wParamL", wt.WORD),
        ("wParamH", wt.WORD),
    ]


class _InputUnion(ct.Union):
    _fields_ = [
        ("mi", MouseInput),
        ("ki", KeybdInput),
        ("hi", HardwareInput),
    ]


class Input(ct.Structure):
    _fields_ = [
        ("type", wt.DWORD),
        ("union", _InputUnion),
    ]


_HUMAN_RNG = random.Random()


class GameWindow:
    DEFAULT_STOP_KEYS: tuple[int, ...] = (0x78, 0xDD)  # F9 or ']' ('Ъ')

    def __init__(self):
        if sys.platform != "win32":
            raise WindowUnavailable("Live mode requires Windows.")
        self.user = ct.WinDLL("user32", use_last_error=True)
        self.gdi = ct.WinDLL("gdi32", use_last_error=True)
        handle = wt.HANDLE
        self.enumerator = ct.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        signatures = (
            (self.user, "SetProcessDpiAwarenessContext", wt.BOOL, (handle,)),
            (self.user, "EnumWindows", wt.BOOL, (self.enumerator, wt.LPARAM)),
            (self.user, "GetWindowTextW", ct.c_int, (wt.HWND, wt.LPWSTR, ct.c_int)),
            (self.user, "IsWindow", wt.BOOL, (wt.HWND,)),
            (self.user, "IsWindowVisible", wt.BOOL, (wt.HWND,)),
            (self.user, "IsIconic", wt.BOOL, (wt.HWND,)),
            (self.user, "GetForegroundWindow", wt.HWND, ()),
            (self.user, "ShowWindow", wt.BOOL, (wt.HWND, ct.c_int)),
            (self.user, "SetForegroundWindow", wt.BOOL, (wt.HWND,)),
            (self.user, "BringWindowToTop", wt.BOOL, (wt.HWND,)),
            (self.user, "keybd_event", None, (wt.BYTE, wt.BYTE, wt.DWORD, ct.c_size_t)),
            (self.user, "GetClientRect", wt.BOOL, (wt.HWND, ct.POINTER(wt.RECT))),
            (self.user, "ClientToScreen", wt.BOOL, (wt.HWND, ct.POINTER(wt.POINT))),
            (self.user, "GetAncestor", wt.HWND, (wt.HWND, wt.UINT)),
            (self.user, "WindowFromPoint", wt.HWND, (wt.POINT,)),
            (self.user, "GetCursorPos", wt.BOOL, (ct.POINTER(wt.POINT),)),
            (self.user, "SetCursorPos", wt.BOOL, (ct.c_int, ct.c_int)),
            (self.user, "mouse_event", None, (wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, ct.c_size_t)),
            (self.user, "GetSystemMetrics", ct.c_int, (ct.c_int,)),
            (self.user, "SendInput", wt.UINT, (wt.UINT, ct.POINTER(Input), ct.c_int)),
            (self.user, "GetAsyncKeyState", ct.c_short, (ct.c_int,)),
            (self.user, "GetDC", wt.HDC, (wt.HWND,)),
            (self.user, "ReleaseDC", ct.c_int, (wt.HWND, wt.HDC)),
            (self.user, "PrintWindow", wt.BOOL, (wt.HWND, wt.HDC, wt.UINT)),
            (self.gdi, "CreateCompatibleDC", wt.HDC, (wt.HDC,)),
            (self.gdi, "CreateDIBSection", handle, (wt.HDC, ct.POINTER(BitmapInfo), wt.UINT,
                                                     ct.POINTER(ct.c_void_p), handle, wt.DWORD)),
            (self.gdi, "SelectObject", handle, (wt.HDC, handle)),
            (self.gdi, "DeleteObject", wt.BOOL, (handle,)),
            (self.gdi, "DeleteDC", wt.BOOL, (wt.HDC,)),
            (self.gdi, "BitBlt", wt.BOOL, (wt.HDC, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                                            wt.HDC, ct.c_int, ct.c_int, wt.DWORD)),
            (self.gdi, "GdiFlush", wt.BOOL, ()),
        )
        for library, name, result, arguments in signatures:
            function = getattr(library, name)
            function.restype = result
            function.argtypes = arguments
        self.user.SetProcessDpiAwarenessContext(ct.c_void_p(-4))
        self.handle = None
        self.stop_keys: tuple[int, ...] = self.DEFAULT_STOP_KEYS

    def _has_user_func(self, name: str) -> bool:
        if hasattr(self.user, "_mock_children"):
            return name in vars(self.user) or name in self.user._mock_children
        return getattr(self.user, name, None) is not None

    def _is_valid_window(self, handle) -> bool:
        if not handle:
            return False
        if self._has_user_func("IsWindow") and not self.user.IsWindow(handle):
            return False
        if self._has_user_func("IsWindowVisible") and not self.user.IsWindowVisible(handle):
            return False
        return True

    def title(self, handle):
        title = ct.create_unicode_buffer(256)
        self.user.GetWindowTextW(handle, title, len(title))
        return title.value

    def find(self):
        if self._is_valid_window(self.handle):
            return self.handle
        windows = []
        if self._has_user_func("EnumWindows"):
            enumerator = getattr(self, "enumerator", None) or (lambda callback: callback)

            @enumerator
            def visit(handle, _):
                title = self.title(handle).casefold()
                if self.user.IsWindowVisible(handle) and (title == "clash royale" or title.startswith("clash royale -")):
                    windows.append(handle)
                return True

            self.user.EnumWindows(visit, 0)
        foreground = self.user.GetForegroundWindow() if self._has_user_func("GetForegroundWindow") else None
        if foreground in windows:
            self.handle = foreground
        elif len(windows) == 1:
            self.handle = windows[0]
        else:
            self.handle = None
        return self.handle

    def focused(self):
        return bool(self.handle and self.user.GetForegroundWindow() == self.handle
                    and not self.user.IsIconic(self.handle))

    def focus(self):
        """Restore and raise the game window, bypassing Windows' foreground lock."""
        handle = self.find()
        if not handle:
            return False
        if self.focused():
            return True
        restored = self.user.IsIconic(handle)
        if restored:
            self.user.ShowWindow(handle, 9)
        # A synthetic Alt tap lets a background process take the foreground.
        self.user.keybd_event(0x12, 0, 0, 0)
        try:
            self.user.SetForegroundWindow(handle)
            self.user.BringWindowToTop(handle)
        finally:
            self.user.keybd_event(0x12, 0, 2, 0)
        if restored:
            sleep(0.08)
        return self.focused()

    def bounds(self):
        if not self._is_valid_window(self.handle):
            self.find()
        rect = wt.RECT()
        point = wt.POINT()
        if not (self.handle and self.user.GetClientRect(self.handle, ct.byref(rect))
                and self.user.ClientToScreen(self.handle, ct.byref(point))):
            raise WindowUnavailable("Cannot locate the game client area.")
        if rect.right < 240 or rect.bottom < 440:
            raise WindowUnavailable("The game window is too small or minimized.")
        return point.x, point.y, rect.right, rect.bottom

    def owns(self, point):
        child = self.user.WindowFromPoint(wt.POINT(*point))
        return bool(child and self.user.GetAncestor(child, 2) == self.handle)

    @staticmethod
    def _capture_sample_points(x: int, y: int, width: int, height: int) -> tuple[tuple[int, int], ...]:
        ix = min(12, max(0, (width - 1) // 2))
        iy = min(12, max(0, (height - 1) // 2))
        cx, cy = x + width // 2, y + height // 2
        x0, x1 = x + ix, x + width - 1 - ix
        y0, y1 = y + iy, y + height - 1 - iy
        return ((cx, cy), (cx, y0), (cx, y1), (x0, y0), (x1, y0), (x0, y1), (x1, y1))

    def capture(self, *, require_focus: bool = True) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        if not self._is_valid_window(self.handle):
            self.find()
        captured_handle = self.handle
        if require_focus:
            if not self.focused():
                raise WindowUnavailable("Bring Clash Royale to the foreground.")
            x, y, width, height = self.bounds()
            if not (self.owns((x + width // 2, y + height // 2))
                    and self.owns((x + width // 2, y + height - 8))):
                raise WindowUnavailable("The arena or hand is covered by another window.")
            use_print_window = False
        else:
            if not self._is_valid_window(self.handle):
                raise WindowUnavailable("Clash Royale window is not visible.")
            if self.user.IsIconic(self.handle):
                raise WindowUnavailable("Clash Royale window is minimized.")
            x, y, width, height = self.bounds()
            use_print_window = not all(
                self.owns(pt) for pt in self._capture_sample_points(x, y, width, height)
            )

        screen = self.user.GetDC(None)
        if not screen:
            raise WindowUnavailable("Windows did not provide a screen device context.")
        dest = bitmap = previous = None
        try:
            dest = self.gdi.CreateCompatibleDC(screen)
            pixels = ct.c_void_p()
            info = BitmapInfo(ct.sizeof(BitmapInfo), width, -height, 1, 32)
            bitmap = self.gdi.CreateDIBSection(screen, ct.byref(info), 0, ct.byref(pixels), None, 0)
            if not (dest and bitmap and pixels):
                raise WindowUnavailable("Windows could not allocate a capture buffer.")
            previous = self.gdi.SelectObject(dest, bitmap)
            if not previous:
                raise WindowUnavailable("Windows could not prepare a capture buffer.")
            if use_print_window:
                print_window = getattr(self.user, "PrintWindow", None)
                if print_window is None:
                    raise WindowUnavailable("PrintWindow is unavailable on this system.")
                if not (print_window(self.handle, dest, 0x00000003)
                        or print_window(self.handle, dest, 0x00000002)):
                    raise WindowUnavailable("Windows could not capture the occluded game window.")
            elif not self.gdi.BitBlt(dest, 0, 0, width, height, screen, x, y, 0x40CC0020):
                raise WindowUnavailable("Windows could not capture the game window.")
            self.gdi.GdiFlush()
            data = (ct.c_ubyte * (width * height * 4)).from_address(pixels.value)
            frame = np.ctypeslib.as_array(data).reshape(height, width, 4)[:, :, 2::-1].copy()
            if self.handle != captured_handle or not self._is_valid_window(captured_handle):
                raise WindowUnavailable("The game window changed during capture.")
            if require_focus:
                if not self.focused() or self.bounds() != (x, y, width, height):
                    raise WindowUnavailable("The game window changed during capture.")
            else:
                if self.user.IsIconic(self.handle) or self.bounds() != (x, y, width, height):
                    raise WindowUnavailable("The game window changed during capture.")
            return frame, (x, y, width, height)
        finally:
            if previous:
                self.gdi.SelectObject(dest, previous)
            if bitmap:
                self.gdi.DeleteObject(bitmap)
            if dest:
                self.gdi.DeleteDC(dest)
            self.user.ReleaseDC(None, screen)

    def key_down(self, code):
        return bool(self.user.GetAsyncKeyState(code) & 0x8000)

    def stop_key_down(self) -> bool:
        keys = getattr(self, "stop_keys", self.DEFAULT_STOP_KEYS)
        return any(self.key_down(code) for code in keys)

    def _virtual_screen_rect(self) -> tuple[int, int, int, int]:
        if self._has_user_func("GetSystemMetrics"):
            vx = self.user.GetSystemMetrics(SM_XVIRTUALSCREEN)
            vy = self.user.GetSystemMetrics(SM_YVIRTUALSCREEN)
            vw = self.user.GetSystemMetrics(SM_CXVIRTUALSCREEN)
            vh = self.user.GetSystemMetrics(SM_CYVIRTUALSCREEN)
            if isinstance(vw, int) and isinstance(vh, int) and vw > 0 and vh > 0:
                vx_i = int(vx) if isinstance(vx, int) else 0
                vy_i = int(vy) if isinstance(vy, int) else 0
                return vx_i, vy_i, vw, vh
            sw = self.user.GetSystemMetrics(SM_CXSCREEN)
            sh = self.user.GetSystemMetrics(SM_CYSCREEN)
            if isinstance(sw, int) and isinstance(sh, int) and sw > 0 and sh > 0:
                return 0, 0, sw, sh
        return 0, 0, 1920, 1080

    def _to_virtual_abs(self, x: int, y: int) -> tuple[int, int]:
        vx, vy, vw, vh = self._virtual_screen_rect()
        ax = min(65535, max(0, math.ceil((x - vx) * 65535 / max(1, vw - 1))))
        ay = min(65535, max(0, math.ceil((y - vy) * 65535 / max(1, vh - 1))))
        return ax, ay

    def _send_mouse_input(self, flags: int, dx: int = 0, dy: int = 0) -> bool:
        if not self._has_user_func("SendInput"):
            return False
        inp = Input()
        inp.type = INPUT_MOUSE
        inp.union.mi = MouseInput(int(dx), int(dy), 0, int(flags), 0, 0)
        sent = self.user.SendInput(1, ct.byref(inp), ct.sizeof(Input))
        return bool(sent)

    def _move_cursor(self, x: int, y: int) -> None:
        if not self.user.SetCursorPos(x, y):
            raise WindowUnavailable("Could not move the mouse to the game.")
        if self._has_user_func("SendInput"):
            ax, ay = self._to_virtual_abs(x, y)
            self._send_mouse_input(MOUSEEVENTF_MOVE_ABS, ax, ay)

    def manual_input(self, bounds) -> bool:
        """Consume a local mouse press in the client. Never count our own held button."""
        if getattr(self, "_interrupt", False):
            self._interrupt = False
            return True
        if not self._has_user_func("GetAsyncKeyState") or not self._has_user_func("GetCursorPos"):
            return False
        left = self.user.GetAsyncKeyState(1) if not getattr(self, "_own_down", False) else 0
        right = self.user.GetAsyncKeyState(2)
        if not ((left | right) & 0x8001):
            return False
        p = wt.POINT()
        x, y, w, h = bounds
        return bool(self.user.GetCursorPos(ct.byref(p)) and x <= p.x < x+w and y <= p.y < y+h
                    and self.focused() and self.owns((p.x, p.y)))

    def _mouse_down(self) -> None:
        if not self._send_mouse_input(MOUSEEVENTF_LEFTDOWN):
            self.user.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        self._own_down = True

    def _mouse_up(self) -> None:
        try:
            if not self._send_mouse_input(MOUSEEVENTF_LEFTUP):
                self.user.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        finally:
            self._own_down = False
            if self._has_user_func("GetAsyncKeyState"):
                self.user.GetAsyncKeyState(1)  # consume injected down edge

    def play_card(self, bounds, card, tile):
        x, y, width, height = bounds
        points = [(x + round(px * (width - 1)), y + round(py * (height - 1))) for px, py in (card, tile)]
        cursor = wt.POINT()
        restore = self.user.GetCursorPos(ct.byref(cursor))
        last = None
        try:
            for point in points:
                if (self.stop_key_down() or not self.focused() or self.bounds() != bounds
                        or not all(self.owns(p) for p in points)):
                    raise WindowUnavailable("Input paused because the game window or focus changed.")
                self._move_cursor(*point)
                last = point
                self._mouse_down()
                try:
                    sleep(0.025)
                finally:
                    self._mouse_up()
                sleep(0.075)
        finally:
            current = wt.POINT()
            if (restore and last and self.user.GetCursorPos(ct.byref(current))
                    and (current.x, current.y) == last and self.focused()):
                self.user.SetCursorPos(cursor.x, cursor.y)

    @staticmethod
    def _clamp_norm(value: float) -> float:
        val = float(value)
        if not math.isfinite(val):
            raise ValueError(f"Normalized coordinate must be finite, got {value!r}")
        return min(0.99, max(0.01, val))

    @classmethod
    def _jitter_point(cls, point: tuple[float, float], jitter: float) -> tuple[float, float]:
        jitter_val = float(jitter)
        if not math.isfinite(jitter_val):
            raise ValueError(f"Jitter must be finite, got {jitter!r}")
        px, py = float(point[0]), float(point[1])
        if not (math.isfinite(px) and math.isfinite(py)):
            raise ValueError(f"Normalized coordinate must be finite, got {point!r}")
        if jitter_val > 0:
            px += random.uniform(-jitter_val, jitter_val)
            py += random.uniform(-jitter_val, jitter_val)
        return cls._clamp_norm(px), cls._clamp_norm(py)

    @staticmethod
    def _to_pixel(bounds: tuple[int, int, int, int], point: tuple[float, float]) -> tuple[int, int]:
        x, y, width, height = bounds
        return x + round(point[0] * (width - 1)), y + round(point[1] * (height - 1))

    def _ensure_ready(self, bounds: tuple[int, int, int, int], *pixels: tuple[int, int]) -> None:
        if self.manual_input(bounds):
            self._interrupt = True
            raise WindowUnavailable("Manual input in game window.")
        if (self.stop_key_down() or not self.focused() or self.bounds() != bounds
                or not all(self.owns(p) for p in pixels)):
            raise WindowUnavailable("Input paused because the game window or focus changed.")

    def _restore_cursor_if_unchanged(
        self, restore: bool, last: tuple[int, int] | None, initial_cursor: wt.POINT
    ) -> None:
        if restore and last is not None:
            current = wt.POINT()
            if (self.user.GetCursorPos(ct.byref(current))
                    and (current.x, current.y) == last and self.focused()):
                self.user.SetCursorPos(initial_cursor.x, initial_cursor.y)

    def tap(
        self,
        bounds: tuple[int, int, int, int],
        point: tuple[float, float],
        *,
        jitter: float = 0.008,
        hold_s: float = 0.035,
        restore_cursor: bool = False,
    ) -> None:
        target = self._to_pixel(bounds, self._jitter_point(point, jitter))
        eff_hold = float(hold_s)
        if jitter > 0:
            bx, by, bw, bh = bounds
            min_x = bx + round(0.01 * max(0, bw - 1))
            max_x = bx + round(0.99 * max(0, bw - 1))
            min_y = by + round(0.01 * max(0, bh - 1))
            max_y = by + round(0.99 * max(0, bh - 1))
            nom_x, nom_y = self._to_pixel(
                bounds,
                (self._clamp_norm(point[0]), self._clamp_norm(point[1])),
            )
            rad_x = max(1, round(float(jitter) * max(1, bw - 1)))
            rad_y = max(1, round(float(jitter) * max(1, bh - 1)))
            lo_x, hi_x = max(min_x, nom_x - rad_x), min(max_x, nom_x + rad_x)
            lo_y, hi_y = max(min_y, nom_y - rad_y), min(max_y, nom_y + rad_y)

            last_tap = getattr(self, "_last_tap_px", None)
            if last_tap == target:
                dx_opts = [d for d in (-2, -1, 1, 2) if lo_x <= target[0] + d <= hi_x]
                dy_opts = [d for d in (-2, -1, 1, 2) if lo_y <= target[1] + d <= hi_y]
                nx = target[0] + (_HUMAN_RNG.choice(dx_opts) if dx_opts else 0)
                ny = target[1] + (_HUMAN_RNG.choice(dy_opts) if dy_opts else 0)
                target = (nx, ny)
            self._last_tap_px = target
            if eff_hold > 0:
                # Skewed human click hold duration (~26ms..52ms when hold_s=0.035)
                eff_hold = eff_hold * _HUMAN_RNG.triangular(0.74, 1.48, 1.06)
        cursor = wt.POINT()
        restore = bool(restore_cursor and self.user.GetCursorPos(ct.byref(cursor)))
        last: tuple[int, int] | None = None
        pressed = False
        try:
            self._ensure_ready(bounds, target)
            self._move_cursor(*target)
            last = target
            self._mouse_down()
            pressed = True
            if eff_hold > 0:
                sleep(eff_hold)
            if self.stop_key_down():
                raise WindowUnavailable("Input paused because stop hotkey was pressed.")
        finally:
            if pressed:
                self._mouse_up()
            self._restore_cursor_if_unchanged(restore, last, cursor)

    def drag(
        self,
        bounds: tuple[int, int, int, int],
        start: tuple[float, float],
        end: tuple[float, float],
        *,
        duration_s: float = 0.28,
        steps: int = 18,
        jitter: float = 0.007,
        hold_start_s: float = 0.08,
        hold_end_s: float = 0.08,
        restore_cursor: bool = False,
    ) -> None:
        humanize = jitter > 0
        base_steps = max(1, int(steps))
        sx, sy = self._jitter_point(start, jitter)
        ex, ey = self._jitter_point(end, jitter)
        start_px = self._to_pixel(bounds, (sx, sy))
        end_px = self._to_pixel(bounds, (ex, ey))

        bx, by, bw, bh = bounds
        min_x = bx + round(0.01 * max(0, bw - 1))
        max_x = bx + round(0.99 * max(0, bw - 1))
        min_y = by + round(0.01 * max(0, bh - 1))
        max_y = by + round(0.99 * max(0, bh - 1))

        if humanize:
            recent_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = getattr(
                self, "_recent_drag_pairs", []
            )
            for _ in range(6):
                if (start_px, end_px) not in recent_pairs:
                    break
                step_nx = 2.0 / max(2, bw - 1)
                step_ny = 2.0 / max(2, bh - 1)
                sx = self._clamp_norm(
                    float(start[0]) + _HUMAN_RNG.uniform(-float(jitter), float(jitter)) + _HUMAN_RNG.choice((-step_nx, step_nx))
                )
                sy = self._clamp_norm(
                    float(start[1]) + _HUMAN_RNG.uniform(-float(jitter), float(jitter)) + _HUMAN_RNG.choice((-step_ny, step_ny))
                )
                ex = self._clamp_norm(
                    float(end[0]) + _HUMAN_RNG.uniform(-float(jitter), float(jitter)) + _HUMAN_RNG.choice((-step_nx, step_nx))
                )
                ey = self._clamp_norm(
                    float(end[1]) + _HUMAN_RNG.uniform(-float(jitter), float(jitter)) + _HUMAN_RNG.choice((-step_ny, step_ny))
                )
                start_px = self._to_pixel(bounds, (sx, sy))
                end_px = self._to_pixel(bounds, (ex, ey))
            recent_pairs = (recent_pairs + [(start_px, end_px)])[-12:]
            self._recent_drag_pairs = recent_pairs
            self._last_drag_pair = (start_px, end_px)

        dx = ex - sx
        dy = ey - sy
        dist = math.hypot(dx, dy)
        nx, ny = (-dy / dist, dx / dist) if dist > 1e-6 else (0.0, 0.0)

        if humanize and base_steps >= 6:
            # Logarithmic Fitts's Law duration & distance-aware step count scaling
            fitts_idx = math.log2(1.0 + dist / 0.055)
            dist_factor = 0.68 + 0.145 * min(3.6, fitts_idx)
            step_count = max(12, int(round(base_steps * dist_factor * _HUMAN_RNG.uniform(0.82, 1.28))))
            eff_duration = (
                float(duration_s) * dist_factor * _HUMAN_RNG.triangular(0.84, 1.28, 1.0)
                if duration_s > 0
                else 0.0
            )
            eff_hold_start = float(hold_start_s) * _HUMAN_RNG.triangular(0.75, 1.32, 0.98) if hold_start_s > 0 else 0.0
            eff_hold_end = float(hold_end_s) * _HUMAN_RNG.triangular(0.75, 1.38, 1.02) if hold_end_s > 0 else 0.0
        else:
            step_count = base_steps
            eff_duration = float(duration_s)
            eff_hold_start = float(hold_start_s)
            eff_hold_end = float(hold_end_s)

        px_dist = math.hypot(end_px[0] - start_px[0], end_px[1] - start_px[1])
        micro_eases: tuple[float, float] | None = None
        if step_count >= 4 and px_dist > 1e-6:
            e1 = min(min(6.0, max(1.5, 0.15 * px_dist)) / px_dist, 0.20)
            e2 = min(max(min(14.0, max(3.0, 0.30 * px_dist)) / px_dist, e1 * 1.5), 0.35)
            micro_eases = (e1, e2)

        waypoints: list[tuple[int, int]] = []
        if humanize and dist > 1e-6:
            last_traj = getattr(self, "_last_drag_traj", None)
            for _attempt in range(4):
                waypoints.clear()
                # Randomized asymmetric cubic Bezier trajectory + asymmetric ease-in / decelerate-out
                arc_sign = _HUMAN_RNG.choice((-1.0, 1.0))
                t1 = _HUMAN_RNG.uniform(0.20, 0.42)
                t2 = _HUMAN_RNG.uniform(0.58, 0.84)
                amp1 = min(0.032, _HUMAN_RNG.uniform(0.022, 0.085) * dist)
                if _HUMAN_RNG.random() < 0.72:
                    # Asymmetric C-curve bow
                    amp2 = min(0.032, amp1 * _HUMAN_RNG.uniform(0.42, 1.28))
                    lat1 = arc_sign * amp1
                    lat2 = arc_sign * amp2
                else:
                    # Gentle S-curve inflection
                    lat1 = arc_sign * amp1
                    lat2 = -arc_sign * amp1 * _HUMAN_RNG.uniform(0.25, 0.58)
                c1x = sx + dx * t1 + nx * lat1
                c1y = sy + dy * t1 + ny * lat1
                c2x = sx + dx * t2 + nx * lat2
                c2y = sy + dy * t2 + ny * lat2
                p_in = _HUMAN_RNG.uniform(1.28, 1.92)
                p_out = _HUMAN_RNG.uniform(1.55, 2.38)

                for i in range(1, step_count + 1):
                    if i == step_count:
                        waypoints.append(end_px)
                        continue
                    if micro_eases is not None:
                        if i == 1:
                            ease = micro_eases[0]
                        elif i == 2:
                            ease = micro_eases[1]
                        else:
                            u = (i - 2) / (step_count - 2)
                            ua = u ** p_in
                            ub = (1.0 - u) ** p_out
                            s_u = ua / (ua + ub) if (ua + ub) > 0 else u
                            ease = micro_eases[1] + (1.0 - micro_eases[1]) * s_u
                    else:
                        u = i / step_count
                        ua = u ** p_in
                        ub = (1.0 - u) ** p_out
                        ease = ua / (ua + ub) if (ua + ub) > 0 else u

                    om = 1.0 - ease
                    wx = self._clamp_norm(
                        (om ** 3) * sx
                        + 3.0 * (om ** 2) * ease * c1x
                        + 3.0 * om * (ease ** 2) * c2x
                        + (ease ** 3) * ex
                    )
                    wy = self._clamp_norm(
                        (om ** 3) * sy
                        + 3.0 * (om ** 2) * ease * c1y
                        + 3.0 * om * (ease ** 2) * c2y
                        + (ease ** 3) * ey
                    )
                    wpx, wpy = self._to_pixel(bounds, (wx, wy))
                    if 2 < i < step_count - 1 and px_dist >= 24.0:
                        wpx = min(max_x, max(min_x, wpx + _HUMAN_RNG.choice((-1, 0, 0, 1))))
                        wpy = min(max_y, max(min_y, wpy + _HUMAN_RNG.choice((-1, 0, 0, 1))))
                    waypoints.append((wpx, wpy))
                traj_sig = (start_px, tuple(waypoints))
                if traj_sig != last_traj:
                    self._last_drag_traj = traj_sig
                    break
        else:
            arc_amp = min(0.02, 0.05 * dist) if dist > 1e-6 else 0.0
            arc_sign = 1.0
            for i in range(1, step_count + 1):
                if i == step_count:
                    waypoints.append(end_px)
                    continue
                if micro_eases is not None:
                    if i == 1:
                        ease = micro_eases[0]
                    elif i == 2:
                        ease = micro_eases[1]
                    else:
                        u = (i - 2) / (step_count - 2)
                        ease = micro_eases[1] + (1.0 - micro_eases[1]) * 0.5 * (1.0 - math.cos(math.pi * u))
                else:
                    t = i / step_count
                    ease = 0.5 * (1.0 - math.cos(math.pi * t))
                arc = arc_sign * arc_amp * math.sin(math.pi * ease)
                wx = self._clamp_norm(sx + dx * ease + nx * arc)
                wy = self._clamp_norm(sy + dy * ease + ny * arc)
                waypoints.append(self._to_pixel(bounds, (wx, wy)))

        if eff_duration > 0:
            if humanize:
                weights = []
                for idx in range(step_count):
                    prog = idx / max(1, step_count - 1)
                    # Natural dwell envelope: slightly slower at touch-slop breakout & terminal homing
                    env = 0.90 + 0.28 * ((2.0 * prog - 1.0) ** 2)
                    weights.append(env * _HUMAN_RNG.uniform(0.76, 1.26))
                w_sum = sum(weights) or float(step_count)
                step_delays = [eff_duration * (w_i / w_sum) for w_i in weights]
            else:
                base_dt = eff_duration / step_count
                step_delays = [base_dt] * step_count
        else:
            step_delays = [0.0] * step_count

        cursor = wt.POINT()
        restore = bool(restore_cursor and self.user.GetCursorPos(ct.byref(cursor)))
        last: tuple[int, int] | None = None
        pressed = False
        try:
            self._ensure_ready(bounds, start_px, end_px)
            self._move_cursor(*start_px)
            last = start_px
            self._mouse_down()
            pressed = True
            if eff_hold_start > 0:
                sleep(eff_hold_start)
            for idx, step_pt in enumerate(waypoints):
                self._ensure_ready(bounds, step_pt)
                self._move_cursor(*step_pt)
                last = step_pt
                dt = step_delays[idx]
                if dt > 0:
                    sleep(dt)
            if eff_hold_end > 0:
                self._ensure_ready(bounds, end_px)
                sleep(eff_hold_end)
            if self.stop_key_down():
                raise WindowUnavailable("Input paused because stop hotkey was pressed.")
        finally:
            if pressed:
                self._mouse_up()
            self._restore_cursor_if_unchanged(restore, last, cursor)
