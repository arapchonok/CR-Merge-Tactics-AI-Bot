"""Marks for tests that read game recordings. The recordings show other players, so they are not published."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = tuple(ROOT / f"video{i:02d}.mp4" for i in range(1, 14))

needs_recordings = unittest.skipUnless(all(p.is_file() for p in VIDEOS), "game recordings are not published")
needs_sessions = unittest.skipUnless((ROOT / "runs/flight_recorder").is_dir(), "recorded sessions are not published")
