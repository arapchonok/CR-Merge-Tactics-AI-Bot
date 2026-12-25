"""Standalone CLI for window inspection, live snapshots, and video frame extraction."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from live_window import GameWindow, WindowUnavailable

CLIENT_WIDTH: int = 608
CLIENT_HEIGHT: int = 1094
# Raw v1 desktop recording dimensions (616x1130) -> client area (608x1094)
VIDEO_CLIENT_CROP: tuple[int, int, int, int] = (0, 36, CLIENT_WIDTH, CLIENT_HEIGHT)


def _pad_bottom_to_client(cropped: np.ndarray) -> np.ndarray:
    """Zero-pad missing bottom/right edges to exact (1094, 608, ...) without stretching."""
    h, w = cropped.shape[:2]
    if h == CLIENT_HEIGHT and w == CLIENT_WIDTH:
        return cropped
    if h > CLIENT_HEIGHT or w > CLIENT_WIDTH:
        cropped = cropped[:CLIENT_HEIGHT, :CLIENT_WIDTH]
        h, w = cropped.shape[:2]
    out = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, *cropped.shape[2:]), dtype=cropped.dtype)
    out[:h, :w] = cropped
    return out


def _crop_side_by_side_v2(frame: np.ndarray) -> np.ndarray:
    """Extract and align the right-hand game pane (608x1094) from a side-by-side v2/v3 frame."""
    h, w = frame.shape[:2]
    x_left = 1114 if w == 1720 else min(w - CLIENT_WIDTH, 1027)
    if frame.ndim == 3 and frame.shape[2] >= 3:
        xs0 = max(0, w - 660)
        xs1 = max(xs0 + 1, w - 600)
        xs1_probe = min(w, xs1 + 12)
        y_probe_end = min(h, 900)
        y_probe_start = min(100, max(0, y_probe_end - 1))
        band = frame[y_probe_start:y_probe_end, xs0:xs1_probe, :3]
        col_mean = band.mean(axis=(0, 2))
        col_spread = (band.max(axis=2) - band.min(axis=2)).mean(axis=0)
        scan_limit = min(xs1 - xs0, len(col_mean))
        x_edge: int | None = None
        for i in range(1, scan_limit):
            if not (col_mean[i - 1] < 32.0 or col_spread[i - 1] < 8.0):
                continue
            j = i
            if col_spread[j] < 10.0:
                if i + 1 < len(col_mean):
                    j = i + 1
                else:
                    continue
            j_end = min(len(col_mean), j + 12)
            win_spread = col_spread[j:j_end]
            win_mean = col_mean[j:j_end]
            if (
                col_mean[j] >= 35.0
                and col_spread[j] >= 10.0
                and float(win_mean.mean()) >= 35.0
                and float(win_spread.mean()) >= 12.0
                and float((win_spread >= 10.0).mean()) >= 0.75
            ):
                x_edge = xs0 + j
                break
        if x_edge is not None:
            if w == 1636 and x_edge == 1026:
                x_left = min(w - CLIENT_WIDTH, max(x_edge, 1027))
            elif w == 1720 and x_edge == 1113:
                x_left = 1114
            elif w == 1720:
                x_left = min(w - 1, x_edge)
            else:
                x_left = min(w - CLIENT_WIDTH, x_edge)

    pane = frame[:, x_left : min(w, x_left + CLIENT_WIDTH)]

    # Signal A: white window titlebar -> dark top client row 0 (channel-order invariant)
    y_top_title: int | None = None
    max_y = min(60, h - 100)
    if max_y > 1:
        title_slice = pane[:max_y, 100:min(pane.shape[1], 500)]
        if pane.ndim == 3 and pane.shape[2] >= 3:
            for y in range(1, max_y):
                prev_min = float(title_slice[y - 1, :, :3].mean(axis=0).min())
                cur_g = float(title_slice[y, :, :3].mean(axis=0)[1])
                if prev_min > 190.0 and cur_g < 45.0:
                    y_top_title = y
                    break
        else:
            title_gray = title_slice if title_slice.ndim == 2 else title_slice[:, :, 0]
            for y in range(1, max_y):
                prev_val = float(title_gray[y - 1].mean())
                cur_val = float(title_gray[y].mean())
                if prev_val > 190.0 and cur_val < 45.0:
                    y_top_title = y
                    break

    # Signal B: bottom cyan/blue bar at y_client = 1081 (BGR/RGB invariant)
    y_top_blue: int | None = None
    if pane.ndim == 3 and pane.shape[2] >= 3:
        y_start = max(1, h - 14)
        bar_band = pane[y_start:h, 20:min(pane.shape[1], 588), :3].astype(np.int16)
        if bar_band.shape[0] >= 2:
            ch0 = bar_band[:, :, 0]
            ch1 = bar_band[:, :, 1]
            ch2 = bar_band[:, :, 2]
            bar_frac = (
                (np.maximum(ch0, ch2) >= 200)
                & (ch1 >= 100)
                & (np.abs(ch0 - ch2) >= 85)
            ).mean(axis=1)
            pred_max = np.maximum(ch0.mean(axis=1), ch2.mean(axis=1))
            for idx in range(1, len(bar_frac)):
                if bar_frac[idx] >= 0.25 and bar_frac[idx - 1] < 0.15 and pred_max[idx - 1] < 150.0:
                    y_blue = y_start + idx
                    y_top_blue = max(0, y_blue - 1081)
                    break

    if y_top_title is not None:
        y_top = y_top_title
    elif y_top_blue is not None:
        y_top = y_top_blue
    elif w == 1720 and h == 1108:
        y_top = 15
    else:
        y_top = 28

    cropped = pane[y_top : min(h, y_top + CLIENT_HEIGHT), :CLIENT_WIDTH]
    return _pad_bottom_to_client(cropped)


def crop_client_frame(frame: np.ndarray) -> np.ndarray:
    """Crop a desktop recording frame (v1 616x1130, v2 1636x1116, or v3 1720x1108) to 608x1094."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim not in (2, 3):
        raise ValueError("Expected a valid 2D/3D image array.")
    if frame.shape[0] <= 0 or frame.shape[1] <= 0:
        raise ValueError("Expected a non-empty 2D/3D image array.")
    if frame.ndim == 3 and frame.shape[2] not in (1, 3, 4):
        raise ValueError(f"Unsupported channel count: {frame.shape[2]} (expected 1, 3, or 4).")
    h, w = frame.shape[:2]
    if h == CLIENT_HEIGHT and w == CLIENT_WIDTH:
        return frame
    if h == 1080 and w == CLIENT_WIDTH:
        return _pad_bottom_to_client(frame)
    if 1116 <= h <= 1160 and 608 <= w <= 640:
        x, y, cw, ch = VIDEO_CLIENT_CROP
        cropped = frame[y : min(h, y + ch), x : min(w, x + cw)]
        return _pad_bottom_to_client(cropped)
    if w >= 1600 and h >= 1100:
        return _crop_side_by_side_v2(frame)
    return frame


def check_window(window_factory: Callable[[], GameWindow] | None = None) -> dict[str, object]:
    """Perform a read-only check of the Clash Royale window without focusing or clicking."""
    factory = window_factory or GameWindow
    win = factory()
    handle = win.find()
    if not handle:
        raise WindowUnavailable("Clash Royale window not found.")
    title = win.title(handle)
    x, y, width, height = win.bounds()
    focused = bool(win.focused())
    return {
        "handle": handle,
        "title": title,
        "bounds": (x, y, width, height),
        "width": width,
        "height": height,
        "focused": focused,
    }


def _write_image(out_path: Path, image: np.ndarray) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        ok = cv2.imwrite(str(out_path), image)
    except cv2.error as exc:
        raise OSError(f"Failed to write image: {out_path} ({exc})") from exc
    if not ok:
        raise OSError(f"Failed to write image: {out_path}")


def snap_window(
    out_path: Path,
    window_factory: Callable[[], GameWindow] | None = None,
) -> tuple[int, int]:
    """Focus the Clash Royale window, capture a client frame, and save it as PNG."""
    factory = window_factory or GameWindow
    win = factory()
    if not win.find():
        raise WindowUnavailable("Clash Royale window not found.")
    if not win.focus():
        raise WindowUnavailable("Could not bring Clash Royale window to foreground.")
    frame_rgb, _bounds = win.capture()
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    _write_image(out_path, frame_bgr)
    return int(frame_bgr.shape[1]), int(frame_bgr.shape[0])


def extract_video_frame(
    video_path: Path,
    time_sec: float,
    out_path: Path,
) -> tuple[int, int]:
    """Extract a frame from an MP4 at time_sec, crop to 608x1094 client area, and save PNG."""
    if not math.isfinite(time_sec) or time_sec < 0.0:
        raise ValueError(f"Invalid --time value: {time_sec!r} (must be finite and >= 0)")
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        cap.set(cv2.CAP_PROP_POS_MSEC, float(time_sec) * 1000.0)
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            raise RuntimeError(f"Could not read frame at t={time_sec:.3f}s")
    finally:
        cap.release()

    cropped = crop_client_frame(frame_bgr)
    _write_image(out_path, cropped)
    return int(cropped.shape[1]), int(cropped.shape[0])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Clash Royale window check, live capture, and video frame extractor."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check",
        action="store_true",
        help="Read-only check for Clash Royale window availability, title, bounds, and focus.",
    )
    mode.add_argument(
        "--snap",
        type=Path,
        metavar="PATH",
        help="Focus Clash Royale window, capture client area, and save PNG.",
    )
    mode.add_argument(
        "--extract-video",
        type=Path,
        metavar="MP4",
        help="Extract a client-cropped frame from a video file.",
    )
    parser.add_argument(
        "--time",
        type=float,
        default=None,
        metavar="SEC",
        help="Timestamp in seconds for --extract-video (default: 0.0).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="PATH",
        help="Output PNG path for --extract-video.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON result to stdout.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    window_factory: Callable[[], GameWindow] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.extract_video is not None:
        if args.out is None:
            parser.error("--out is required when using --extract-video")
        time_sec = 0.0 if args.time is None else args.time
    else:
        if args.out is not None:
            parser.error("--out can only be used with --extract-video")
        if args.time is not None:
            parser.error("--time can only be used with --extract-video")
        time_sec = 0.0

    try:
        if args.check:
            info = check_window(window_factory=window_factory)
            if args.json:
                print(json.dumps({"ok": True, **info}))
            else:
                x, y, w, h = info["bounds"]  # type: ignore[misc]
                print(
                    f'Window: "{info["title"]}" | Client: {w}x{h} at ({x}, {y}) | Focused: {info["focused"]}'
                )
            return 0

        if args.snap is not None:
            w, h = snap_window(args.snap, window_factory=window_factory)
            if args.json:
                print(json.dumps({"ok": True, "path": str(args.snap), "width": w, "height": h}))
            else:
                print(f"Saved {args.snap} ({w}x{h})")
            return 0

        assert args.extract_video is not None and args.out is not None
        w, h = extract_video_frame(args.extract_video, time_sec, args.out)
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": True,
                        "path": str(args.out),
                        "width": w,
                        "height": h,
                        "time_sec": time_sec,
                    }
                )
            )
        else:
            print(f"Saved {args.out} ({w}x{h}) at t={time_sec:.3f}s")
        return 0
    except (WindowUnavailable, ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
