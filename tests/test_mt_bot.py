"""Standalone unit tests for mt_state.py and mt_bot.py using mocks/fakes."""

from __future__ import annotations

import io
import json
import random
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from contracts import (
    BENCH_SIZE,
    ActionKind,
    BotAction,
    HexCoord,
    OpponentSlotReading,
    OwnedUnit,
    QuestOption,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
import mt_bot
import mt_state
from mt_bot import EmergencyStop, MergeTacticsBot, VK_F8, VK_F9, run_audit_video
from mt_state import ShadowStateTracker


@dataclass
class FakeLayout:
    damage_close_button: tuple[float, float] = (0.11, 0.21)
    scouting_back_button: tuple[float, float] = (0.50, 0.90)
    unit_sell_button: tuple[float, float] = (0.85, 0.62)
    unit_unequip_button: tuple[float, float] = (0.85, 0.70)
    unit_popup_dismiss_point: tuple[float, float] = (0.15, 0.50)
    inventory_item_slot: tuple[float, float] = (0.14, 0.78)
    quest_option_points: tuple[tuple[float, float], tuple[float, float]] = (
        (0.50, 0.42),
        (0.50, 0.58),
    )
    shop_slot_centers: tuple[
        tuple[float, float], tuple[float, float], tuple[float, float]
    ] = ((0.24, 0.89), (0.50, 0.89), (0.76, 0.89))
    bench_slot_centers: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ] = (
        (0.18, 0.72),
        (0.34, 0.72),
        (0.50, 0.72),
        (0.66, 0.72),
        (0.82, 0.72),
    )
    top_player_slot_points: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ] = (
        (0.16, 0.06),
        (0.39, 0.06),
        (0.61, 0.06),
        (0.84, 0.06),
    )

    def hex_center(self, coord: HexCoord) -> tuple[float, float]:
        return (0.20 + coord.col * 0.15, 0.35 + coord.row * 0.08)


def _shop_obs(*troop_ids: str | None, mode: ScreenMode = ScreenMode.DEPLOY) -> ScreenObservation:
    offers = tuple(
        ShopOffer(slot=i, troop_id=troop_ids[i] if i < len(troop_ids) else None, cost=2, affordable=True)
        for i in range(3)
    )
    return ScreenObservation(mode=mode, shop=offers)


class FakeWindow:
    def __init__(self, frames: list[tuple[np.ndarray, tuple[int, int, int, int]]] | None = None) -> None:
        self.frames = list(frames or [])
        self.capture_calls = 0
        self.taps: list[tuple[tuple[int, int, int, int], tuple[float, float]]] = []
        self.drags: list[
            tuple[tuple[int, int, int, int], tuple[float, float], tuple[float, float]]
        ] = []
        self.keys: dict[int, bool] = {}
        self.key_sequence: dict[int, list[bool]] = {}

    def capture(self) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        self.capture_calls += 1
        if self.frames:
            if len(self.frames) > 1:
                return self.frames.pop(0)
            return self.frames[0]
        return np.zeros((10, 10, 3), dtype=np.uint8), (0, 0, 608, 1080)

    def tap(self, bounds: tuple[int, int, int, int], point: tuple[float, float], **_kwargs) -> None:
        self.taps.append((bounds, point))

    def drag(
        self,
        bounds: tuple[int, int, int, int],
        start: tuple[float, float],
        end: tuple[float, float],
        **_kwargs,
    ) -> None:
        self.drags.append((bounds, start, end))

    def key_down(self, code: int) -> bool:
        seq = self.key_sequence.get(code)
        if seq:
            return seq.pop(0)
        return self.keys.get(code, False)


class ShadowStateTrackerTests(unittest.TestCase):
    def test_cascade_merge_bench_1_to_2_to_3_leftmost_and_item(self) -> None:
        tracker = ShadowStateTracker()
        tracker.state.bench[0] = OwnedUnit("knight", stars=2)
        tracker.state.bench[2] = OwnedUnit("knight", stars=1, item_id="maidens_shield")

        tracker.record_action(
            BotAction(ActionKind.BUY_SHOP, shop_slot=0),
            _shop_obs("knight"),
        )

        self.assertIsNotNone(tracker.state.bench[0])
        self.assertEqual(tracker.state.bench[0].troop_id, "knight")
        self.assertEqual(tracker.state.bench[0].stars, 3)
        self.assertEqual(tracker.state.bench[0].item_id, "maidens_shield")
        self.assertTrue(all(tracker.state.bench[i] is None for i in range(1, BENCH_SIZE)))

    def test_cascade_merge_board_precedence_and_item_preservation(self) -> None:
        tracker = ShadowStateTracker()
        coord = HexCoord(0, 1)
        tracker.state.board[coord] = OwnedUnit("pekka", stars=2, item_id="pekkas_sword")
        tracker.state.bench[3] = OwnedUnit("pekka", stars=1, item_id="dagger")

        tracker.record_action(
            BotAction(ActionKind.BUY_SHOP, shop_slot=1),
            _shop_obs(None, "pekka"),
        )

        self.assertIn(coord, tracker.state.board)
        self.assertEqual(tracker.state.board[coord].stars, 3)
        self.assertEqual(tracker.state.board[coord].item_id, "pekkas_sword")
        self.assertTrue(all(slot is None for slot in tracker.state.bench))

    def test_cascade_merge_3_to_4_star_and_cap_at_4(self) -> None:
        tracker = ShadowStateTracker()
        coord = HexCoord(1, 2)
        tracker.state.board[coord] = OwnedUnit("archer", stars=3)
        tracker.state.bench[0] = OwnedUnit("archer", stars=2)
        tracker.state.bench[1] = OwnedUnit("archer", stars=1)

        tracker.record_action(
            BotAction(ActionKind.BUY_SHOP, shop_slot=0),
            _shop_obs("archer"),
        )
        self.assertEqual(tracker.state.board[coord].stars, 4)
        self.assertTrue(all(slot is None for slot in tracker.state.bench))

        # Adding another 4-star unit must NOT merge into 5-star.
        tracker.state.bench[0] = OwnedUnit("archer", stars=4)
        tracker._resolve_merges()
        self.assertEqual(tracker.state.board[coord].stars, 4)
        self.assertEqual(tracker.state.bench[0].stars, 4)

    def test_full_bench_merge_allowed_on_board_and_bench(self) -> None:
        # Case A: 5/5 bench full, matching 1* copy is on the board.
        tracker = ShadowStateTracker()
        board_hex = HexCoord(0, 2)
        tracker.state.board[board_hex] = OwnedUnit("valkyrie", stars=1, item_id="valkyries_axe")
        tracker.state.bench = [
            OwnedUnit("knight", 1),
            OwnedUnit("archer", 1),
            OwnedUnit("bomber", 1),
            OwnedUnit("musketeer", 1),
            OwnedUnit("firecracker", 1),
        ]

        tracker.record_action(
            BotAction(ActionKind.BUY_SHOP, shop_slot=0),
            _shop_obs("valkyrie"),
        )
        self.assertEqual(tracker.state.board[board_hex].stars, 2)
        self.assertEqual(tracker.state.board[board_hex].item_id, "valkyries_axe")

        # Case B: 5/5 bench full, matching 2* and 1* copies on bench cascade to 3*.
        tracker2 = ShadowStateTracker()
        tracker2.state.bench = [
            OwnedUnit("knight", 2),
            OwnedUnit("archer", 1),
            OwnedUnit("knight", 1),
            OwnedUnit("musketeer", 1),
            OwnedUnit("firecracker", 1),
        ]
        tracker2.record_action(
            BotAction(ActionKind.BUY_SHOP, shop_slot=0),
            _shop_obs("knight"),
        )
        self.assertIsNotNone(tracker2.state.bench[0])
        self.assertEqual(tracker2.state.bench[0].troop_id, "knight")
        self.assertEqual(tracker2.state.bench[0].stars, 3)
        self.assertIsNone(tracker2.state.bench[2])

    def test_unknown_units_never_auto_merge(self) -> None:
        tracker = ShadowStateTracker()
        obs = _shop_obs("unknown", "unknown")
        tracker.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=0), obs)
        tracker.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=1), obs)

        self.assertIsNotNone(tracker.state.bench[0])
        self.assertIsNotNone(tracker.state.bench[1])
        self.assertEqual(tracker.state.bench[0].troop_id, "unknown")
        self.assertEqual(tracker.state.bench[0].stars, 1)
        self.assertEqual(tracker.state.bench[1].troop_id, "unknown")
        self.assertEqual(tracker.state.bench[1].stars, 1)

    def test_sell_bench_and_swaps_with_defensive_board_to_bench(self) -> None:
        tracker = ShadowStateTracker()
        h1 = HexCoord(0, 1)
        h2 = HexCoord(3, 4)
        tracker.state.bench[0] = OwnedUnit("knight", 2)
        tracker.state.bench[1] = OwnedUnit("bomber", 1)
        tracker.state.board[h1] = OwnedUnit("pekka", 2, item_id="pekkas_sword")

        # BENCH_TO_BOARD swap on occupied hex
        tracker.record_action(
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=h1)
        )
        self.assertEqual(tracker.state.board[h1].troop_id, "knight")
        self.assertEqual(tracker.state.bench[0].troop_id, "pekka")

        # MOVE_ON_BOARD move + swap
        tracker.record_action(
            BotAction(ActionKind.MOVE_ON_BOARD, source_hex=h1, target_hex=h2)
        )
        self.assertNotIn(h1, tracker.state.board)
        self.assertEqual(tracker.state.board[h2].troop_id, "knight")

        tracker.record_action(
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=h1)
        )
        tracker.record_action(
            BotAction(ActionKind.MOVE_ON_BOARD, source_hex=h1, target_hex=h2)
        )
        self.assertEqual(tracker.state.board[h2].troop_id, "pekka")
        self.assertEqual(tracker.state.board[h1].troop_id, "knight")

        # BOARD_TO_BENCH swap on occupied bench slot
        tracker.record_action(
            BotAction(ActionKind.BOARD_TO_BENCH, source_hex=h1, bench_slot=1)
        )
        self.assertEqual(tracker.state.bench[1].troop_id, "knight")
        self.assertEqual(tracker.state.board[h1].troop_id, "bomber")

        # BOARD_TO_BENCH defensive fallback when bench_slot is None
        tracker.record_action(
            BotAction(ActionKind.BOARD_TO_BENCH, source_hex=h1, bench_slot=None)
        )
        self.assertNotIn(h1, tracker.state.board)
        self.assertEqual(tracker.state.bench[0].troop_id, "bomber")

        # SELL_BENCH clears slot
        tracker.record_action(BotAction(ActionKind.SELL_BENCH, bench_slot=0))
        self.assertIsNone(tracker.state.bench[0])

    def test_equip_item_and_unknown_item_safe(self) -> None:
        tracker = ShadowStateTracker()
        h = HexCoord(0, 2)
        tracker.state.board[h] = OwnedUnit("archer_queen", 2)

        # Reconcile unknown_item safely
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                inventory_item_id="unknown_item",
                has_inventory_item=True,
                board_slots={h: SlotReading(occupied=True, stars=2, troop_id="archer_queen")},
            )
        )
        self.assertEqual(tracker.state.inventory_item_id, "unknown_item")

        # Reconcile specific item + equip
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                inventory_item_id="ace_emblem",
                has_inventory_item=True,
                board_slots={h: SlotReading(occupied=True, stars=2, troop_id="archer_queen")},
            )
        )
        tracker.record_action(BotAction(ActionKind.EQUIP_ITEM, target_hex=h))
        self.assertEqual(tracker.state.board[h].item_id, "ace_emblem")
        self.assertIsNone(tracker.state.inventory_item_id)

        # Reconcile has_inventory_item=True with inventory_item_id=None
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                inventory_item_id=None,
                has_inventory_item=True,
                board_slots={h: SlotReading(occupied=True, stars=2, troop_id="archer_queen", has_item=True)},
            )
        )
        self.assertEqual(tracker.state.inventory_item_id, "unknown_item")

        # Reconcile "unknown" inventory_item_id when state has no item -> normalizes to "unknown_item"
        tracker2 = ShadowStateTracker()
        tracker2.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                inventory_item_id="unknown",
                has_inventory_item=True,
                board_slots={h: SlotReading(occupied=True, stars=2, troop_id="archer_queen", has_item=True)},
            )
        )
        self.assertEqual(tracker2.state.inventory_item_id, "unknown_item")

    def test_reconcile_preserves_known_inventory_item_on_noisy_unknown_frame(self) -> None:
        tracker = ShadowStateTracker()
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                inventory_item_id="ace_emblem",
                has_inventory_item=True,
            )
        )
        self.assertEqual(tracker.state.inventory_item_id, "ace_emblem")

        # Single empty frame advances clear streak to 1 without clearing
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                inventory_item_id=None,
                has_inventory_item=False,
            )
        )
        self.assertEqual(tracker.state.inventory_item_id, "ace_emblem")

        # Noisy "unknown_item" / "unknown" frames preserve "ace_emblem" and reset clear streak
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                inventory_item_id="unknown_item",
                has_inventory_item=True,
            )
        )
        self.assertEqual(tracker.state.inventory_item_id, "ace_emblem")

        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                inventory_item_id="unknown",
                has_inventory_item=True,
            )
        )
        self.assertEqual(tracker.state.inventory_item_id, "ace_emblem")

        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                inventory_item_id="unknown",
                has_inventory_item=False,
            )
        )
        self.assertEqual(tracker.state.inventory_item_id, "ace_emblem")

        # Because clear streak was reset, one empty frame still preserves "ace_emblem"
        empty_obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            inventory_item_id=None,
            has_inventory_item=False,
        )
        tracker.reconcile(empty_obs)
        self.assertEqual(tracker.state.inventory_item_id, "ace_emblem")

        # Second consecutive empty frame clears it
        tracker.reconcile(empty_obs)
        self.assertIsNone(tracker.state.inventory_item_id)

    def test_choose_quest_updates_cap_items_troops_and_history(self) -> None:
        tracker = ShadowStateTracker()
        obs_cap = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            quest_options=(
                QuestOption(0, reward_id="team_size"),
                QuestOption(1, reward_id="steady_income"),
            ),
        )
        tracker.record_action(BotAction(ActionKind.CHOOSE_QUEST, quest_index=0), obs_cap)
        self.assertEqual(tracker.state.team_cap, 3)
        self.assertEqual(tracker.state.chosen_quests, ["team_size"])

        obs_emblem = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            quest_options=(
                QuestOption(0, reward_id="random_recruit"),
                QuestOption(1, reward_id="ace_emblem"),
            ),
        )
        tracker.record_action(BotAction(ActionKind.CHOOSE_QUEST, quest_index=1), obs_emblem)
        self.assertEqual(tracker.state.inventory_item_id, "ace_emblem")
        self.assertEqual(tracker.state.chosen_quests, ["team_size", "ace_emblem"])

        obs_recruit = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            quest_options=(
                QuestOption(0, reward_id="executioner"),
                QuestOption(1, reward_id="extra_elixir"),
            ),
        )
        tracker.record_action(BotAction(ActionKind.CHOOSE_QUEST, quest_index=0), obs_recruit)
        self.assertIn("executioner", tracker.state.unlocked_quest_troops)
        self.assertIsNotNone(tracker.state.bench[0])
        self.assertEqual(tracker.state.bench[0].troop_id, "executioner")

    def test_reconcile_prefers_obs_team_cap_and_round_fallback(self) -> None:
        tracker = ShadowStateTracker()
        self.assertEqual(tracker.state.team_cap, 2)

        # Visible obs.team_cap overrides default 2
        tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=1, team_cap=3))
        self.assertEqual(tracker.state.team_cap, 3)

        # Fallback estimate min(6, round + 2) only when obs.team_cap not yet seen
        tracker2 = ShadowStateTracker()
        tracker2.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, team_cap=None))
        self.assertEqual(tracker2.state.team_cap, 4)
        tracker2.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=5, team_cap=None))
        self.assertEqual(tracker2.state.team_cap, 6)

    def test_reconcile_two_frame_debounce_bench_and_board(self) -> None:
        tracker = ShadowStateTracker()
        h = HexCoord(0, 0)
        tracker.state.bench[0] = OwnedUnit("knight", 1)
        tracker.state.board[h] = OwnedUnit("pekka", 1)

        empty_obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            bench_slots=tuple(SlotReading(occupied=False) for _ in range(BENCH_SIZE)),
            board_slots={h: SlotReading(occupied=False)},
        )
        # Frame 1 flicker -> ignored
        tracker.reconcile(empty_obs)
        self.assertIsNotNone(tracker.state.bench[0])
        self.assertIn(h, tracker.state.board)

        # Frame 2 consecutive -> applied
        tracker.reconcile(empty_obs)
        self.assertIsNone(tracker.state.bench[0])
        self.assertNotIn(h, tracker.state.board)

        # Appearance also requires 2 consecutive frames unless force=True
        appear_obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            bench_slots=(
                SlotReading(occupied=True, stars=2, troop_id="archer"),
                *(SlotReading() for _ in range(BENCH_SIZE - 1)),
            ),
            board_slots={h: SlotReading(occupied=True, stars=2, troop_id="mega_knight")},
        )
        tracker.reconcile(appear_obs)
        self.assertIsNone(tracker.state.bench[0])
        self.assertNotIn(h, tracker.state.board)

        tracker.reconcile(appear_obs)
        self.assertEqual(tracker.state.bench[0].troop_id, "archer")
        self.assertEqual(tracker.state.bench[0].stars, 2)
        self.assertEqual(tracker.state.board[h].troop_id, "mega_knight")
        self.assertEqual(tracker.state.board[h].stars, 2)

    def test_reconcile_mode_gating_scouting_quest_battle_and_omitted_board(self) -> None:
        tracker = ShadowStateTracker()
        h = HexCoord(1, 1)
        tracker.state.board[h] = OwnedUnit("pekka", 2, item_id="pekkas_sword")
        tracker.state.bench[0] = OwnedUnit("knight", 1)

        empty_board_and_bench = dict(
            bench_slots=tuple(SlotReading(occupied=False) for _ in range(BENCH_SIZE)),
            board_slots={},
        )

        # SCOUTING / QUEST_CHOICE / UNKNOWN must protect BOTH board and bench
        for mode, scout_flag in (
            (ScreenMode.SCOUTING, True),
            (ScreenMode.QUEST_CHOICE, False),
            (ScreenMode.UNKNOWN, False),
        ):
            for _ in range(3):
                tracker.reconcile(
                    ScreenObservation(
                        mode=mode,
                        scouting_back_visible=scout_flag,
                        team_deployed=0,
                        **empty_board_and_bench,
                    )
                )
            self.assertIn(h, tracker.state.board, f"Board cleared in {mode}")
            self.assertIsNotNone(tracker.state.bench[0], f"Bench cleared in {mode}")

        # BATTLE must NEVER clear board even when units walk off hexes
        for _ in range(3):
            tracker.reconcile(
                ScreenObservation(
                    mode=ScreenMode.BATTLE,
                    team_deployed=0,
                    board_slots={},
                    bench_slots=(SlotReading(occupied=True, stars=1, troop_id="knight"),)
                    + tuple(SlotReading() for _ in range(BENCH_SIZE - 1)),
                )
            )
        self.assertIn(h, tracker.state.board, "Board cleared in BATTLE")
        self.assertIsNotNone(tracker.state.bench[0])

        # DEPLOY with board_slots={} and team_deployed != 0 must NOT wipe board
        for _ in range(3):
            tracker.reconcile(
                ScreenObservation(
                    mode=ScreenMode.DEPLOY,
                    team_deployed=1,
                    board_slots={},
                    bench_slots=(SlotReading(occupied=True, stars=1, troop_id="knight"),)
                    + tuple(SlotReading() for _ in range(BENCH_SIZE - 1)),
                )
            )
        self.assertIn(h, tracker.state.board)

    def test_reconcile_player_hp_spike_debounce_and_round_inference_from_cap(self) -> None:
        tracker = ShadowStateTracker()
        tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=1, player_hp=7, team_cap=3))
        self.assertEqual(tracker.state.round_number, 1)
        self.assertEqual(tracker.state.player_hp, 7)

        # Single-frame sudden HP drop (7 -> 1 -> 7) is debounced
        tracker.reconcile(ScreenObservation(mode=ScreenMode.UNKNOWN, player_hp=1))
        self.assertEqual(tracker.state.player_hp, 7)
        tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, player_hp=7, team_cap=3))
        self.assertEqual(tracker.state.player_hp, 7)
        self.assertEqual(tracker.state.round_number, 1)

        # Two consecutive frames of HP=1 commit the drop
        tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, player_hp=1))
        self.assertEqual(tracker.state.player_hp, 7)
        tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, player_hp=1))
        self.assertEqual(tracker.state.player_hp, 1)

        # force=True commits immediately
        tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, player_hp=8))
        tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, player_hp=1), force=True)
        self.assertEqual(tracker.state.player_hp, 1)

        # Infer round lower bound from team_cap >= 4 when round_number is occluded (None)
        tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=None, team_cap=5))
        self.assertEqual(tracker.state.round_number, 4)
        tracker.state.chosen_quests.append("team_size")
        tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=None, team_cap=6))
        self.assertEqual(tracker.state.round_number, 4)
        tracker.state.chosen_quests.clear()
        tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=None, team_cap=6))
        self.assertEqual(tracker.state.round_number, 5)

        # unknown_quest must not be recorded in chosen_quests
        tracker.record_action(
            BotAction(ActionKind.CHOOSE_QUEST, quest_index=0),
            ScreenObservation(
                mode=ScreenMode.QUEST_CHOICE,
                quest_options=(QuestOption(0, "unknown_quest"), QuestOption(1, "ace_emblem")),
            ),
        )
        self.assertEqual(tracker.state.chosen_quests, [])

    def test_reconcile_rejects_hp_zero_in_active_modes_and_early_10_to_1_spike(self) -> None:
        # Active gameplay modes must reject obs.player_hp == 0 (even when state.player_hp <= 4 or force=True)
        for mode in (
            ScreenMode.DEPLOY,
            ScreenMode.BATTLE,
            ScreenMode.QUEST_CHOICE,
            ScreenMode.UNIT_POPUP,
        ):
            tracker = ShadowStateTracker()
            tracker.reconcile(
                ScreenObservation(mode=ScreenMode.DEPLOY, round_number=4, player_hp=3, team_cap=5),
                force=True,
            )
            self.assertEqual(tracker.state.player_hp, 3)
            for _ in range(3):
                tracker.reconcile(
                    ScreenObservation(mode=mode, round_number=4, player_hp=0, team_cap=5)
                )
            tracker.reconcile(
                ScreenObservation(mode=mode, round_number=4, player_hp=0, team_cap=5),
                force=True,
            )
            self.assertEqual(tracker.state.player_hp, 3, f"HP=0 leaked in {mode}")

        # Post-game UNKNOWN in round >= 4 may accept 0 after 2-frame debounce (even when hp <= 4)
        for start_hp in (1, 2, 3, 4):
            tracker_end = ShadowStateTracker()
            tracker_end.reconcile(
                ScreenObservation(mode=ScreenMode.DEPLOY, round_number=4, player_hp=start_hp, team_cap=5),
                force=True,
            )
            tracker_end.reconcile(ScreenObservation(mode=ScreenMode.UNKNOWN, player_hp=0))
            self.assertEqual(
                tracker_end.state.player_hp,
                start_hp,
                f"Single UNKNOWN HP=0 frame should debounce from hp={start_hp}",
            )
            tracker_end.reconcile(ScreenObservation(mode=ScreenMode.UNKNOWN, player_hp=0))
            self.assertEqual(tracker_end.state.player_hp, 0)

        # Normal damage (3 -> 1) in UNKNOWN commits on its 2nd agreeing frame (a lone read never latches)
        tracker_low_dmg = ShadowStateTracker()
        tracker_low_dmg.reconcile(
            ScreenObservation(mode=ScreenMode.DEPLOY, round_number=4, player_hp=3, team_cap=5),
            force=True,
        )
        tracker_low_dmg.reconcile(ScreenObservation(mode=ScreenMode.UNKNOWN, player_hp=1))
        self.assertEqual(tracker_low_dmg.state.player_hp, 3)
        tracker_low_dmg.reconcile(ScreenObservation(mode=ScreenMode.UNKNOWN, player_hp=1))
        self.assertEqual(tracker_low_dmg.state.player_hp, 1)

        # Early-round (round <= 3) 10 -> 1 or 10 -> 0 digit-clipping must be rejected even on 2 frames / force=True
        tracker_early = ShadowStateTracker()
        tracker_early.reconcile(
            ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, player_hp=10, team_cap=4)
        )
        for bad_hp in (1, 0):
            tracker_early.reconcile(
                ScreenObservation(mode=ScreenMode.DEPLOY, round_number=None, player_hp=bad_hp)
            )
            tracker_early.reconcile(
                ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, player_hp=bad_hp)
            )
            tracker_early.reconcile(
                ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, player_hp=bad_hp),
                force=True,
            )
            self.assertEqual(tracker_early.state.player_hp, 10)

        # Round >= 4 allows genuine 10 -> 1 drop after 2 consecutive frames
        tracker_late = ShadowStateTracker()
        tracker_late.reconcile(
            ScreenObservation(mode=ScreenMode.DEPLOY, round_number=4, player_hp=10, team_cap=6)
        )
        tracker_late.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=4, player_hp=1))
        self.assertEqual(tracker_late.state.player_hp, 10)
        tracker_late.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=4, player_hp=1))
        self.assertEqual(tracker_late.state.player_hp, 1)

    def test_modifier_buildings_excluded_from_merges_and_board_reconcile(self) -> None:
        for mod_id in ("elixir_collector", "trait_dummy", "unknown_quest", "unknown", "unknown_item"):
            self.assertFalse(mt_state._is_known_troop(mod_id))
        self.assertTrue(mt_state._is_known_troop("knight"))

        # Duplicate modifiers must never auto-merge on board or bench
        tracker = ShadowStateTracker()
        h_a = HexCoord(0, 1)
        h_b = HexCoord(3, 1)
        tracker.state.board[h_a] = OwnedUnit("elixir_collector", 1)
        tracker.state.board[h_b] = OwnedUnit("elixir_collector", 1)
        tracker.state.bench[0] = OwnedUnit("trait_dummy", 1)
        tracker.state.bench[1] = OwnedUnit("trait_dummy", 1)
        self.assertFalse(tracker._resolve_merges())
        self.assertEqual(tracker.state.bench[0].stars, 1)
        self.assertEqual(tracker.state.bench[1].stars, 1)

        # BUY_SHOP / BOARD_TO_BENCH must ignore modifiers
        tracker.record_action(
            BotAction(ActionKind.BUY_SHOP, shop_slot=0),
            _shop_obs("elixir_collector"),
        )
        self.assertIsNone(tracker.state.bench[2])
        tracker.record_action(BotAction(ActionKind.BOARD_TO_BENCH, source_hex=h_a))
        self.assertIsNone(tracker.state.bench[2])

        # Reconcile keeps explicit and unlabeled excess modifier hexes out of state.board
        tracker2 = ShadowStateTracker()
        collector_hex = HexCoord(3, 1)
        knight_hex = HexCoord(1, 2)
        obs_r1 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            team_deployed=0,
            team_cap=2,
            board_slots={collector_hex: SlotReading(occupied=True, stars=1, troop_id=None)},
        )
        tracker2.reconcile(obs_r1)
        tracker2.reconcile(obs_r1)
        self.assertEqual(len(tracker2.state.board), 0)
        self.assertIn(collector_hex, tracker2.board_modifiers)
        self.assertEqual(tracker2.board_modifiers[collector_hex].troop_id, "elixir_collector")

        # Explicit known troop still reconciles onto state.board even when team_deployed=0 (make_obs default)
        obs_explicit = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            team_deployed=0,
            team_cap=2,
            board_slots={
                collector_hex: SlotReading(occupied=True, stars=1, troop_id="elixir_collector"),
                knight_hex: SlotReading(occupied=True, stars=1, troop_id="knight"),
            },
        )
        tracker2.reconcile(obs_explicit)
        tracker2.reconcile(obs_explicit)
        self.assertIn(knight_hex, tracker2.state.board)
        self.assertNotIn(collector_hex, tracker2.state.board)
        self.assertEqual(len(tracker2.state.board), 1)

        # Excess unlabeled hex when len(board) >= team_deployed stays out of state.board
        dummy_hex = HexCoord(2, 4)
        obs_full_cap = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            team_deployed=1,
            team_cap=1,
            board_slots={
                collector_hex: SlotReading(occupied=True, stars=1, troop_id=None),
                knight_hex: SlotReading(occupied=True, stars=1, troop_id="knight"),
                dummy_hex: SlotReading(occupied=True, stars=1, troop_id=None),
            },
        )
        tracker2.reconcile(obs_full_cap)
        tracker2.reconcile(obs_full_cap)
        self.assertEqual(set(tracker2.state.board.keys()), {knight_hex})
        self.assertIn(dummy_hex, tracker2.board_modifiers)

        # Stale "unknown" on board when team_deployed=0 is reclassified to board_modifiers
        tracker3 = ShadowStateTracker()
        tracker3.state.board[collector_hex] = OwnedUnit("unknown", 1)
        obs_reclassify = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            team_deployed=0,
            team_cap=2,
            board_slots={collector_hex: SlotReading(occupied=True, stars=1, troop_id=None)},
        )
        tracker3.reconcile(obs_reclassify)
        tracker3.reconcile(obs_reclassify)
        self.assertNotIn(collector_hex, tracker3.state.board)
        self.assertIn(collector_hex, tracker3.board_modifiers)

    def test_choose_quest_2_0_rewards_and_star_recruits(self) -> None:
        tracker = ShadowStateTracker()
        tracker.record_action(
            BotAction(ActionKind.CHOOSE_QUEST, quest_index=0),
            ScreenObservation(
                mode=ScreenMode.QUEST_CHOICE,
                quest_options=(
                    QuestOption(0, "trait_dummy"),
                    QuestOption(1, "merge_more"),
                ),
            ),
        )
        self.assertEqual(tracker.state.chosen_quests, ["trait_dummy"])
        self.assertTrue(all(slot is None for slot in tracker.state.bench))

        # Pending trait_dummy labels the next modifier building on board
        dummy_hex = HexCoord(2, 1)
        obs_dummy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            team_deployed=0,
            team_cap=2,
            board_slots={dummy_hex: SlotReading(occupied=True, stars=1, troop_id=None)},
        )
        tracker.reconcile(obs_dummy)
        tracker.reconcile(obs_dummy)
        self.assertEqual(len(tracker.state.board), 0)
        self.assertEqual(tracker.board_modifiers[dummy_hex].troop_id, "trait_dummy")

        # merge_more and legendary_lance record cleanly
        for qid in ("merge_more", "legendary_lance"):
            tracker.record_action(
                BotAction(ActionKind.CHOOSE_QUEST, quest_index=0),
                ScreenObservation(
                    mode=ScreenMode.QUEST_CHOICE,
                    quest_options=(QuestOption(0, qid), QuestOption(1, "steady_income")),
                ),
            )
        self.assertEqual(
            tracker.state.chosen_quests, ["trait_dummy", "merge_more", "legendary_lance"]
        )

        # Star-qualified recruits place exact star tier and trigger merges
        tracker.state.bench[0] = OwnedUnit("knight", stars=1)
        tracker.record_action(
            BotAction(ActionKind.CHOOSE_QUEST, quest_index=0),
            ScreenObservation(
                mode=ScreenMode.QUEST_CHOICE,
                quest_options=(QuestOption(0, "knight_1star"), QuestOption(1, "giant_3star")),
            ),
        )
        self.assertEqual(tracker.state.bench[0].troop_id, "knight")
        self.assertEqual(tracker.state.bench[0].stars, 2)

        tracker.record_action(
            BotAction(ActionKind.CHOOSE_QUEST, quest_index=1),
            ScreenObservation(
                mode=ScreenMode.QUEST_CHOICE,
                quest_options=(QuestOption(0, "knight_1star"), QuestOption(1, "giant_3star")),
            ),
        )
        self.assertIsNotNone(tracker.state.bench[1])
        self.assertEqual(tracker.state.bench[1].troop_id, "giant")
        self.assertEqual(tracker.state.bench[1].stars, 3)

        # Lazy mt_data.QUEST_REWARDS integration when mt_data is loaded
        fake_mt_data = types.ModuleType("mt_data")
        fake_mt_data.BOARD_MODIFIER_IDS = frozenset({"elixir_collector", "trait_dummy"})
        fake_mt_data.TROOPS = {"archer": object()}
        fake_mt_data.QUEST_REWARDS = {
            "archer_2star": types.SimpleNamespace(
                category="recruit",
                granted_item_id=None,
                granted_troop_id="archer",
                granted_stars=2,
            ),
            "legendary_lance": types.SimpleNamespace(
                category="equipment",
                granted_item_id="princes_lance",
                granted_troop_id=None,
                granted_stars=1,
            ),
        }
        with patch.dict(sys.modules, {"mt_data": fake_mt_data}):
            tracker.record_action(
                BotAction(ActionKind.CHOOSE_QUEST, quest_index=0),
                ScreenObservation(
                    mode=ScreenMode.QUEST_CHOICE,
                    quest_options=(QuestOption(0, "archer_2star"), QuestOption(1, "legendary_lance")),
                ),
            )
            self.assertEqual(tracker.state.bench[2].troop_id, "archer")
            self.assertEqual(tracker.state.bench[2].stars, 2)
            tracker.record_action(
                BotAction(ActionKind.CHOOSE_QUEST, quest_index=1),
                ScreenObservation(
                    mode=ScreenMode.QUEST_CHOICE,
                    quest_options=(QuestOption(0, "archer_2star"), QuestOption(1, "legendary_lance")),
                ),
            )
            self.assertEqual(tracker.state.inventory_item_id, "princes_lance")

    def test_trait_dummy_during_team_deployed_none_recovers_when_deployed_returns(self) -> None:
        from mt_brain import RoyaleKingBrain

        knight_hex = HexCoord(0, 1)
        archer_hex = HexCoord(1, 2)
        dummy_hex = HexCoord(2, 3)

        tracker = ShadowStateTracker()
        tracker.state.round_number = 2
        tracker.state.team_cap = 3
        tracker.state.board[knight_hex] = OwnedUnit("knight", 1)
        tracker.state.board[archer_hex] = OwnedUnit("archer", 1)
        tracker.state.bench[0] = OwnedUnit("giant", 1)

        tracker.record_action(
            BotAction(ActionKind.CHOOSE_QUEST, quest_index=0),
            ScreenObservation(
                mode=ScreenMode.QUEST_CHOICE,
                quest_options=(QuestOption(0, "trait_dummy"), QuestOption(1, "steady_income")),
            ),
        )

        bench_with_giant = (
            SlotReading(occupied=True, stars=1, troop_id="giant"),
            SlotReading(),
            SlotReading(),
            SlotReading(),
            SlotReading(),
        )

        # Trait Dummy appears unlabeled while obs.team_deployed is temporarily None
        obs_gap = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=None,
            team_cap=3,
            bench_slots=bench_with_giant,
            board_slots={
                knight_hex: SlotReading(occupied=True, stars=1, troop_id="knight"),
                archer_hex: SlotReading(occupied=True, stars=1, troop_id="archer"),
                dummy_hex: SlotReading(occupied=True, stars=1, troop_id=None),
            },
        )
        tracker.reconcile(obs_gap)
        tracker.reconcile(obs_gap)
        self.assertEqual(len(tracker.state.board), 3)
        self.assertEqual(tracker.state.board[dummy_hex].troop_id, "unknown")

        # Once obs.team_deployed=2 returns, 2-frame debounce reclassifies "unknown" to board_modifiers
        obs_recovered = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=2,
            team_cap=3,
            bench_slots=bench_with_giant,
            board_slots={
                knight_hex: SlotReading(occupied=True, stars=1, troop_id="knight"),
                archer_hex: SlotReading(occupied=True, stars=1, troop_id="archer"),
                dummy_hex: SlotReading(occupied=True, stars=1, troop_id=None),
            },
        )
        tracker.reconcile(obs_recovered)
        self.assertEqual(len(tracker.state.board), 3)
        tracker.reconcile(obs_recovered)
        self.assertEqual(set(tracker.state.board.keys()), {knight_hex, archer_hex})
        self.assertEqual(len(tracker.state.board), 2)
        self.assertIn(dummy_hex, tracker.board_modifiers)
        self.assertEqual(tracker.board_modifiers[dummy_hex].troop_id, "trait_dummy")

        action = RoyaleKingBrain().choose_action(obs_recovered, tracker.state)
        self.assertEqual(action.kind, ActionKind.BENCH_TO_BOARD)
        self.assertNotEqual(action.target_hex, dummy_hex)

        # Multiple "unknown" entries never reduce len(state.board) below obs.team_deployed
        tracker_multi = ShadowStateTracker()
        tracker_multi.state.board[knight_hex] = OwnedUnit("knight", 1)
        tracker_multi.state.board[archer_hex] = OwnedUnit("unknown", 1)
        tracker_multi.state.board[dummy_hex] = OwnedUnit("unknown", 1)
        obs_multi = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=2,
            team_cap=3,
            board_slots={
                knight_hex: SlotReading(occupied=True, stars=1, troop_id="knight"),
                archer_hex: SlotReading(occupied=True, stars=1, troop_id=None),
                dummy_hex: SlotReading(occupied=True, stars=1, troop_id=None),
            },
        )
        tracker_multi.reconcile(obs_multi)
        tracker_multi.reconcile(obs_multi)
        self.assertEqual(len(tracker_multi.state.board), 2)
        self.assertEqual(len(tracker_multi.board_modifiers), 1)


class MergeTacticsBotTests(unittest.TestCase):
    def test_sell_bench_two_step_success_and_safe_abort(self) -> None:
        layout = FakeLayout()
        # Case 1: Popup opens -> sells and clears bench[1]
        tracker1 = ShadowStateTracker()
        tracker1.state.bench[1] = OwnedUnit("giant", 1)
        obs_deploy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            bench_slots=(
                SlotReading(),
                SlotReading(occupied=True, stars=1, troop_id="giant"),
                SlotReading(),
                SlotReading(),
                SlotReading(),
            ),
        )
        obs_popup = ScreenObservation(mode=ScreenMode.UNIT_POPUP, unit_popup_open=True)
        win1 = FakeWindow(
            frames=[
                (np.zeros((10, 10, 3), dtype=np.uint8), (0, 0, 608, 1080)),
                (np.zeros((10, 10, 3), dtype=np.uint8), (0, 0, 608, 1080)),
            ]
        )
        reader1 = Mock()
        reader1.read.side_effect = [obs_deploy, obs_popup]
        brain1 = Mock()
        brain1.choose_action.return_value = BotAction(ActionKind.SELL_BENCH, bench_slot=1)
        sleeps: list[float] = []

        bot1 = MergeTacticsBot(
            win1,
            reader1,
            brain1,
            tracker1,
            layout,
            rng=random.Random(42),
            sleep_fn=sleeps.append,
        )
        _, _, executed = bot1.step()
        self.assertTrue(executed)
        self.assertEqual(
            [p for _, p in win1.taps],
            [layout.bench_slot_centers[1], layout.unit_sell_button],
        )
        self.assertIsNone(tracker1.state.bench[1])
        self.assertTrue(any(0.22 <= s <= 0.32 for s in sleeps))

        # Case 2: Popup fails to open -> safe abort (no tap on sell button, state intact)
        tracker2 = ShadowStateTracker()
        tracker2.state.bench[1] = OwnedUnit("giant", 1)
        obs_no_popup = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            unit_popup_open=False,
            bench_slots=obs_deploy.bench_slots,
        )
        win2 = FakeWindow()
        reader2 = Mock()
        reader2.read.side_effect = [obs_deploy, obs_no_popup]
        brain2 = Mock()
        brain2.choose_action.return_value = BotAction(ActionKind.SELL_BENCH, bench_slot=1)

        bot2 = MergeTacticsBot(
            win2,
            reader2,
            brain2,
            tracker2,
            layout,
            rng=random.Random(7),
            sleep_fn=lambda _s: None,
        )
        _, _, executed2 = bot2.step()
        self.assertFalse(executed2)
        self.assertEqual([p for _, p in win2.taps], [layout.bench_slot_centers[1]])
        self.assertIsNotNone(tracker2.state.bench[1])

    def test_tap_and_drag_action_dispatch(self) -> None:
        layout = FakeLayout()
        bounds = (10, 20, 608, 1080)
        h1 = HexCoord(0, 1)
        h2 = HexCoord(3, 0)

        win = FakeWindow()
        tracker = ShadowStateTracker()
        tracker.state.bench[0] = OwnedUnit("knight", 1)
        tracker.state.board[h1] = OwnedUnit("pekka", 2)
        tracker.state.inventory_item_id = "pekkas_sword"

        sleeps: list[float] = []
        bot = MergeTacticsBot(
            win,
            Mock(),
            Mock(),
            tracker,
            layout,
            rng=random.Random(1),
            sleep_fn=sleeps.append,
        )

        # Tap actions
        self.assertTrue(
            bot.execute_action(BotAction(ActionKind.CLOSE_DAMAGE_PANEL), bounds)
        )
        # A coordinate-only caller can request Back explicitly. With a visible shop,
        # the same static point would buy the middle offer and must be rejected.
        self.assertFalse(
            bot.execute_action(BotAction(ActionKind.RETURN_FROM_SCOUT), bounds,
                               _shop_obs("giant", "knight", "archer"))
        )
        self.assertEqual(win.taps, [(bounds, layout.damage_close_button)])
        self.assertTrue(
            bot.execute_action(BotAction(ActionKind.RETURN_FROM_SCOUT), bounds)
        )
        self.assertTrue(
            bot.execute_action(BotAction(ActionKind.CLOSE_UNIT_POPUP), bounds)
        )
        self.assertTrue(
            bot.execute_action(
                BotAction(ActionKind.CHOOSE_QUEST, quest_index=1),
                bounds,
                ScreenObservation(
                    mode=ScreenMode.QUEST_CHOICE,
                    quest_options=(
                        QuestOption(0, "steady_income"),
                        QuestOption(1, "team_size"),
                    ),
                ),
            )
        )
        sleeps.clear()
        self.assertTrue(
            bot.execute_action(
                BotAction(ActionKind.BUY_SHOP, shop_slot=2),
                bounds,
                _shop_obs(None, None, "archer"),
            )
        )
        self.assertTrue(0.35 <= sleeps[0] <= 0.50)

        self.assertEqual(
            [p for _, p in win.taps],
            [
                layout.damage_close_button,
                layout.scouting_back_button,
                layout.unit_popup_dismiss_point,
                layout.quest_option_points[1],
                layout.shop_slot_centers[2],
            ],
        )

        # Drag actions
        self.assertTrue(
            bot.execute_action(
                BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=h2),
                bounds,
            )
        )
        self.assertTrue(
            bot.execute_action(
                BotAction(ActionKind.MOVE_ON_BOARD, source_hex=h1, target_hex=h2),
                bounds,
            )
        )
        self.assertTrue(
            bot.execute_action(
                BotAction(ActionKind.BOARD_TO_BENCH, source_hex=h1, bench_slot=None),
                bounds,
            )
        )
        self.assertTrue(
            bot.execute_action(
                BotAction(ActionKind.EQUIP_ITEM, target_hex=h2),
                bounds,
            )
        )

        self.assertEqual(
            [(s, e) for _, s, e in win.drags],
            [
                (layout.bench_slot_centers[0], layout.hex_center(h2)),
                (layout.hex_center(h1), layout.hex_center(h2)),
                (layout.hex_center(h1), layout.bench_slot_centers[0]),
                (layout.inventory_item_slot, layout.hex_center(h2)),
            ],
        )

    def test_anti_stuck_guard_stops_after_two_unchanged_attempts(self) -> None:
        layout = FakeLayout()
        win = FakeWindow()
        obs = _shop_obs("knight")
        reader = Mock()
        reader.read.return_value = obs
        brain = Mock()
        brain.choose_action.return_value = BotAction(ActionKind.BUY_SHOP, shop_slot=0)

        tracker = ShadowStateTracker()
        tracker.reconcile = Mock(wraps=tracker.reconcile)

        bot = MergeTacticsBot(
            win,
            reader,
            brain,
            tracker,
            layout,
            rng=random.Random(3),
            sleep_fn=lambda _s: None,
        )

        results = [bot.step()[2] for _ in range(4)]
        self.assertEqual(results, [True, True, False, False])
        self.assertEqual(len(win.taps), 2)
        # 4 normal reconciles + forced resync on repeat, without extra capture()
        self.assertEqual(win.capture_calls, 4)
        self.assertEqual(tracker.reconcile.call_args_list[-1].kwargs, {"force": True})

    def test_f9_emergency_stop_and_f8_pause_toggle(self) -> None:
        layout = FakeLayout()
        win = FakeWindow()
        reader = Mock()
        reader.read.return_value = ScreenObservation(mode=ScreenMode.DEPLOY)
        brain = Mock()
        brain.choose_action.return_value = BotAction(ActionKind.CLOSE_DAMAGE_PANEL)

        # F8 held across two polls toggles only once (rising-edge); release + press toggles again.
        win.key_sequence[VK_F8] = [True, True, False, True]
        bot = MergeTacticsBot(
            win, reader, brain, ShadowStateTracker(), layout, sleep_fn=lambda _s: None
        )
        bot.paused = True
        bot.run_loop(max_steps=4, poll_interval=0.0)
        # Poll 1: F8 True -> unpaused -> steps (1 tap)
        # Poll 2: F8 True (held) -> stays unpaused -> steps (2nd tap)
        # Poll 3: F8 False -> stays unpaused -> unpaused, same gesture blocked after two tries
        # Poll 4: F8 True (rising edge) -> pauses -> no tap
        self.assertEqual(len(win.taps), 2)
        self.assertTrue(bot.paused)

        # F9 aborts immediately before capturing or tapping
        win.taps.clear()
        win.capture_calls = 0
        win.keys[VK_F9] = True
        with self.assertRaises(EmergencyStop):
            bot.step()
        self.assertEqual(win.capture_calls, 0)
        self.assertEqual(len(win.taps), 0)

    def test_lazy_import_isolation(self) -> None:
        project_root = Path(__file__).resolve().parent.parent
        probe = (
            "import sys, mt_state, mt_bot; "
            "forbidden = ('live_window', 'mt_layout', 'mt_vision', 'mt_data', 'mt_brain', 'cv2'); "
            "leaked = [m for m in forbidden if m in sys.modules]; "
            "assert not leaked, f'Eagerly imported modules: {leaked}'"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.returncode, 0)

    def test_cmd_observe_handles_window_unavailable(self) -> None:
        fake_live_window = types.ModuleType("live_window")

        class FakeWindowUnavailable(RuntimeError):
            pass

        class FailingGameWindow:
            def __init__(self) -> None:
                raise FakeWindowUnavailable("Live mode requires Windows.")

        fake_live_window.WindowUnavailable = FakeWindowUnavailable
        fake_live_window.GameWindow = FailingGameWindow

        buf = io.StringIO()
        with patch.dict(sys.modules, {"live_window": fake_live_window}):
            with redirect_stdout(buf):
                rc = mt_bot.main(["observe", "--once"])

        self.assertEqual(rc, 1)
        self.assertIn("Window unavailable:", buf.getvalue())

    def test_audit_video_passive_pipeline_no_record_action(self) -> None:
        # Build 4 synthetic raw BGR frames (616x1130 -> cropped to 608x1080) with distinct channel values.
        raw_frames = []
        for idx in range(4):
            frame_bgr = np.zeros((1130, 616, 3), dtype=np.uint8)
            frame_bgr[:, :, 0] = 10 + idx  # Blue
            frame_bgr[:, :, 2] = 200 + idx  # Red
            raw_frames.append(frame_bgr)

        class FakeCap:
            def __init__(self) -> None:
                self.i = 0

            def isOpened(self) -> bool:
                return True

            def get(self, _prop: int) -> float:
                return 4.0  # native fps = 4 -> at --fps 2, sample_step = 2 -> 2 frames sampled

            def read(self) -> tuple[bool, np.ndarray | None]:
                if self.i >= len(raw_frames):
                    return False, None
                f = raw_frames[self.i]
                self.i += 1
                return True, f

            def release(self) -> None:
                pass

        fake_cv2 = Mock()
        fake_cv2.CAP_PROP_FPS = 5
        fake_cv2.COLOR_BGR2RGB = 4
        fake_cv2.VideoCapture.return_value = FakeCap()
        fake_cv2.cvtColor.side_effect = lambda img, _code: img[:, :, ::-1].copy()

        seen_rgb_frames: list[np.ndarray] = []

        class FakeReader:
            def read(self, rgb_frame: np.ndarray) -> ScreenObservation:
                seen_rgb_frames.append(rgb_frame)
                return ScreenObservation(
                    mode=ScreenMode.DEPLOY,
                    round_number=1,
                    elixir=5,
                    team_cap=3,
                    shop=(
                        ShopOffer(0, "knight", 2, True, has_upgrade_arrow=True),
                        ShopOffer(1, "archer", 2, True),
                        ShopOffer(2, "unknown", 3, True),
                    ),
                )

        class FakeBrain:
            def choose_action(self, obs: ScreenObservation, state) -> BotAction:
                return BotAction(ActionKind.BUY_SHOP, reason="test buy", shop_slot=0)

        tracker = ShadowStateTracker()
        tracker.record_action = Mock(side_effect=AssertionError("record_action must not be called"))
        tracker.reconcile = Mock(wraps=tracker.reconcile)

        def fake_crop(frame: np.ndarray) -> np.ndarray:
            return frame[36:1116, 0:608]

        scratch_dir = (
            Path(__file__).resolve().parent.parent / ".tmp_test_audit"
        )
        self.addCleanup(lambda: shutil.rmtree(scratch_dir, ignore_errors=True))
        out_json = scratch_dir / "video-audit.json"

        with patch.object(mt_bot, "ShadowStateTracker", return_value=tracker):
            report = run_audit_video(
                "dummy.mp4",
                fps=2.0,
                out_path=out_json,
                reader=FakeReader(),
                brain=FakeBrain(),
                tracker=tracker,
                crop_fn=fake_crop,
                cv2_mod=fake_cv2,
            )

        self.assertEqual(len(seen_rgb_frames), 2)
        self.assertEqual(seen_rgb_frames[0].shape, (1080, 608, 3))
        # Verify BGR -> RGB conversion (Red=200 became channel 0, Blue=10 became channel 2)
        self.assertEqual(int(seen_rgb_frames[0][0, 0, 0]), 200)
        self.assertEqual(int(seen_rgb_frames[0][0, 0, 2]), 10)
        self.assertEqual(tracker.reconcile.call_count, 2)
        tracker.record_action.assert_not_called()

        self.assertTrue(out_json.exists())
        loaded = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertIn("summary", loaded)
        self.assertIn("timeline", loaded)
        self.assertEqual(loaded["summary"]["sampled_frames"], 2)
        self.assertEqual(loaded["summary"]["errors"], [])
        self.assertEqual(loaded["timeline"][0]["shadow_state"]["team_cap"], 3)
        self.assertEqual(report["summary"]["upgrade_arrows_seen"], 2)

    def test_T5_sell_bench_equipped_unit_uses_2btn_sell_button(self) -> None:
        from mt_layout import DEFAULT_LAYOUT

        # Case 1: Synthetic 2-button popup frame (green button in unit_popup_sell_2btn_rect, grey in 1btn_rect)
        synth_2btn = np.full((1080, 608, 3), 85, dtype=np.uint8)
        x0, y0, x1, y1 = DEFAULT_LAYOUT.to_pixel_rect(DEFAULT_LAYOUT.unit_popup_sell_2btn_rect, 608, 1080)
        synth_2btn[y0:y1, x0:x1] = (40, 210, 60)

        tracker1 = ShadowStateTracker()
        tracker1.state.bench[0] = OwnedUnit("mega_knight", 1, item_id=None)  # even if stale item_id=None, pixels win
        def deploy(slot, tid):
            return ScreenObservation(mode=ScreenMode.DEPLOY, bench_slots=tuple(
                SlotReading(True, 1, tid) if slot==i else SlotReading() for i in range(5)))
        obs_popup = ScreenObservation(mode=ScreenMode.UNIT_POPUP, unit_popup_open=True)
        win1 = FakeWindow(
            frames=[
                (np.zeros((1080, 608, 3), dtype=np.uint8), (0, 0, 608, 1080)),
                (synth_2btn, (0, 0, 608, 1080)),
            ]
        )
        reader1 = Mock()
        reader1.read.side_effect = [deploy(0, "mega_knight"), obs_popup]
        brain1 = Mock()
        brain1.choose_action.return_value = BotAction(ActionKind.SELL_BENCH, bench_slot=0)

        bot1 = MergeTacticsBot(
            win1, reader1, brain1, tracker1, DEFAULT_LAYOUT, rng=random.Random(1), sleep_fn=lambda _s: None
        )
        _, _, executed1 = bot1.step()
        self.assertTrue(executed1)
        self.assertEqual(
            [p for _, p in win1.taps],
            [DEFAULT_LAYOUT.bench_slot_centers[0], DEFAULT_LAYOUT.unit_sell_button_equipped],
        )
        self.assertIsNone(tracker1.state.bench[0])

        # Case 2: Blank mock frame falls back to equipped bench metadata
        tracker2 = ShadowStateTracker()
        tracker2.state.bench[2] = OwnedUnit("pekka", 1, item_id="lumberjacks_jar")
        win2 = FakeWindow(
            frames=[
                (np.zeros((1080, 608, 3), dtype=np.uint8), (0, 0, 608, 1080)),
                (np.zeros((1080, 608, 3), dtype=np.uint8), (0, 0, 608, 1080)),
            ]
        )
        reader2 = Mock()
        reader2.read.side_effect = [deploy(2, "pekka"), obs_popup]
        brain2 = Mock()
        brain2.choose_action.return_value = BotAction(ActionKind.SELL_BENCH, bench_slot=2)
        bot2 = MergeTacticsBot(
            win2, reader2, brain2, tracker2, DEFAULT_LAYOUT, rng=random.Random(2), sleep_fn=lambda _s: None
        )
        _, _, executed2 = bot2.step()
        self.assertTrue(executed2)
        self.assertEqual(
            [p for _, p in win2.taps],
            [DEFAULT_LAYOUT.bench_slot_centers[2], DEFAULT_LAYOUT.unit_sell_button_equipped],
        )

        # Case 3: Synthetic 1-button popup frame taps standard unit_sell_button
        synth_1btn = np.full((1080, 608, 3), 85, dtype=np.uint8)
        ax0, ay0, ax1, ay1 = DEFAULT_LAYOUT.to_pixel_rect(DEFAULT_LAYOUT.unit_popup_sell_1btn_rect, 608, 1080)
        synth_1btn[ay0:ay1, ax0:ax1] = (40, 210, 60)
        tracker3 = ShadowStateTracker()
        tracker3.state.bench[1] = OwnedUnit("giant", 1, item_id="lumberjacks_jar")
        win3 = FakeWindow(
            frames=[
                (np.zeros((1080, 608, 3), dtype=np.uint8), (0, 0, 608, 1080)),
                (synth_1btn, (0, 0, 608, 1080)),
            ]
        )
        reader3 = Mock()
        reader3.read.side_effect = [deploy(1, "giant"), obs_popup]
        brain3 = Mock()
        brain3.choose_action.return_value = BotAction(ActionKind.SELL_BENCH, bench_slot=1)
        bot3 = MergeTacticsBot(
            win3, reader3, brain3, tracker3, DEFAULT_LAYOUT, rng=random.Random(3), sleep_fn=lambda _s: None
        )
        _, _, executed3 = bot3.step()
        self.assertTrue(executed3)
        self.assertEqual(
            [p for _, p in win3.taps],
            [DEFAULT_LAYOUT.bench_slot_centers[1], DEFAULT_LAYOUT.unit_sell_button],
        )

        # Case 4: Lightweight FakeLayout (no unit_sell_button_equipped) stays safe
        fake_layout = FakeLayout()
        tracker4 = ShadowStateTracker()
        tracker4.state.bench[0] = OwnedUnit("knight", 1, item_id="lumberjacks_jar")
        win4 = FakeWindow()
        reader4 = Mock()
        reader4.read.side_effect = [deploy(0, "knight"), obs_popup]
        brain4 = Mock()
        brain4.choose_action.return_value = BotAction(ActionKind.SELL_BENCH, bench_slot=0)
        bot4 = MergeTacticsBot(
            win4, reader4, brain4, tracker4, fake_layout, rng=random.Random(4), sleep_fn=lambda _s: None
        )
        _, _, executed4 = bot4.step()
        self.assertTrue(executed4)
        self.assertEqual(
            [p for _, p in win4.taps],
            [fake_layout.bench_slot_centers[0], fake_layout.unit_sell_button],
        )

    def test_T5_failed_equip_item_recovers_on_force_or_sustained_empty(self) -> None:
        from mt_brain import RoyaleKingBrain

        h = HexCoord(0, 2)
        obs_unchanged = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            time_left=12,
            team_deployed=1,
            team_cap=2,
            inventory_item_id="lumberjacks_jar",
            has_inventory_item=True,
            board_slots={h: SlotReading(occupied=True, stars=2, troop_id="mega_knight", has_item=False)},
        )

        # Part A: Single-frame flicker in DEPLOY or BATTLE must NOT wipe a valid equipped item
        tracker_flicker = ShadowStateTracker()
        tracker_flicker.state.board[h] = OwnedUnit("mega_knight", 2, item_id="lumberjacks_jar")
        tracker_flicker.reconcile(
            ScreenObservation(
                mode=ScreenMode.BATTLE,
                board_slots={h: SlotReading(occupied=True, stars=2, has_item=False)},
            )
        )
        self.assertEqual(tracker_flicker.state.board[h].item_id, "lumberjacks_jar")
        # 1 DEPLOY frame with has_item=False -> still preserved
        tracker_flicker.reconcile(obs_unchanged)
        self.assertEqual(tracker_flicker.state.board[h].item_id, "lumberjacks_jar")
        # Recovering frame resets clear streak
        tracker_flicker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                board_slots={h: SlotReading(occupied=True, stars=2, troop_id="mega_knight", has_item=True)},
            )
        )
        self.assertEqual(tracker_flicker.state.board[h].item_id, "lumberjacks_jar")

        # Part B: Failed EQUIP_ITEM recovers after force=True AND retries EQUIP_ITEM
        tracker_force = ShadowStateTracker()
        tracker_force.state.team_cap = 2
        tracker_force.state.board[h] = OwnedUnit("mega_knight", 2, item_id=None)
        tracker_force.state.inventory_item_id = "lumberjacks_jar"

        win = FakeWindow()
        reader = Mock()
        reader.read.return_value = obs_unchanged
        brain = RoyaleKingBrain()
        bot = MergeTacticsBot(
            win, reader, brain, tracker_force, FakeLayout(), rng=random.Random(9), sleep_fn=lambda _s: None
        )
        _, act1, ok1 = bot.step()
        self.assertEqual(act1.kind, ActionKind.EQUIP_ITEM)
        self.assertTrue(ok1)
        self.assertEqual(tracker_force.state.board[h].item_id, "lumberjacks_jar")

        tracker_force.reconcile(obs_unchanged, force=True)
        self.assertIsNone(tracker_force.state.board[h].item_id)
        self.assertEqual(tracker_force.state.inventory_item_id, "lumberjacks_jar")

        _, act2, ok2 = bot.step()
        self.assertEqual(act2.kind, ActionKind.EQUIP_ITEM)
        self.assertEqual(act2.target_hex, h)
        self.assertTrue(ok2)

        # Part C: Sustained 2-frame non-empty DEPLOY clear streak also clears poisoned item_id
        tracker_force.reconcile(obs_unchanged)
        self.assertEqual(tracker_force.state.board[h].item_id, "lumberjacks_jar")
        tracker_force.reconcile(obs_unchanged)
        self.assertIsNone(tracker_force.state.board[h].item_id)

    def test_T5_move_on_board_same_hex_is_noop(self) -> None:
        h = HexCoord(1, 2)
        win = FakeWindow()
        tracker = ShadowStateTracker()
        tracker.state.board[h] = OwnedUnit("knight", 1)
        bot = MergeTacticsBot(win, Mock(), Mock(), tracker, FakeLayout(), sleep_fn=lambda _s: None)

        ok = bot.execute_action(
            BotAction(ActionKind.MOVE_ON_BOARD, source_hex=h, target_hex=h),
            (0, 0, 608, 1080),
        )
        self.assertFalse(ok)
        self.assertEqual(win.drags, [])

    def test_cmd_observe_passes_require_focus_false_and_prints_shop(self) -> None:
        require_focus_calls: list[bool] = []
        dummy_frame = np.zeros((1094, 608, 3), dtype=np.uint8)

        fake_live_window = types.ModuleType("live_window")

        class FakeWindowUnavailable(RuntimeError):
            pass

        class FocusOptionalWindow:
            def find(self) -> int:
                return 12345

            def key_down(self, _code: int) -> bool:
                return False

            def capture(self, *, require_focus: bool = True):
                require_focus_calls.append(require_focus)
                return dummy_frame, (0, 0, 608, 1094)

        fake_live_window.WindowUnavailable = FakeWindowUnavailable
        fake_live_window.GameWindow = FocusOptionalWindow

        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=6,
            player_hp=10,
            team_deployed=3,
            team_cap=4,
            shop=(
                ShopOffer(0, "giant", 4, True),
                ShopOffer(1, "archer", 2, False, has_upgrade_arrow=True),
                ShopOffer(2),
            ),
            quest_options=(QuestOption(0, "trait_dummy"), QuestOption(1, "giant_3star")),
        )

        fake_mt_layout = types.ModuleType("mt_layout")
        fake_mt_layout.DEFAULT_LAYOUT = FakeLayout()

        fake_mt_vision = types.ModuleType("mt_vision")
        fake_mt_vision.ScreenReader = lambda layout=None: types.SimpleNamespace(
            read=lambda _frame: obs
        )

        fake_mt_brain = types.ModuleType("mt_brain")
        fake_mt_brain.RoyaleKingBrain = lambda: types.SimpleNamespace(
            choose_action=lambda _o, _s: BotAction(
                ActionKind.BUY_SHOP, reason="test buy", shop_slot=0
            )
        )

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
            with redirect_stdout(buf):
                rc = mt_bot.main(["observe", "--once"])

        self.assertEqual(rc, 0)
        self.assertEqual(require_focus_calls, [False])
        out = buf.getvalue()
        self.assertIn("Shop=[giant(4)$ | archer(2)^ | -]", out)
        self.assertIn("Quests=[trait_dummy | giant_3star]", out)

    def test_cmd_observe_fallback_on_zero_arg_capture_and_propagates_inner_typeerror(self) -> None:
        dummy_frame = np.zeros((1094, 608, 3), dtype=np.uint8)
        bounds = (0, 0, 608, 1094)

        class ZeroArgWin:
            def __init__(self) -> None:
                self.calls = 0

            def capture(self):
                self.calls += 1
                return dummy_frame, bounds

        win_zero = ZeroArgWin()
        f1, b1 = mt_bot._capture_for_observe(win_zero)
        self.assertIs(f1, dummy_frame)
        self.assertEqual(b1, bounds)
        self.assertEqual(win_zero.calls, 1)

        win_mock_zero = types.SimpleNamespace(
            capture=Mock(side_effect=lambda: (dummy_frame, bounds))
        )
        f2, b2 = mt_bot._capture_for_observe(win_mock_zero)
        self.assertIs(f2, dummy_frame)
        self.assertEqual(b2, bounds)

        win_inner_err = types.SimpleNamespace(capture=Mock(side_effect=TypeError("boom")))
        with self.assertRaisesRegex(TypeError, "boom"):
            mt_bot._capture_for_observe(win_inner_err)

        inner_kw_calls: list[bool] = []

        class InnerKwargErrorWin:
            def capture(self, *, require_focus: bool = True):
                inner_kw_calls.append(require_focus)
                raise TypeError("helper() got an unexpected keyword argument 'foo'")

        with self.assertRaisesRegex(TypeError, "unexpected keyword argument 'foo'"):
            mt_bot._capture_for_observe(InnerKwargErrorWin())
        self.assertEqual(inner_kw_calls, [False])

    def test_audit_video_iteration2_diagnostic_counters(self) -> None:
        raw_frames = [np.zeros((1094, 608, 3), dtype=np.uint8) for _ in range(3)]

        class FakeCap:
            def __init__(self) -> None:
                self.i = 0

            def isOpened(self) -> bool:
                return True

            def get(self, _prop: int) -> float:
                return 2.0

            def read(self) -> tuple[bool, np.ndarray | None]:
                if self.i >= len(raw_frames):
                    return False, None
                f = raw_frames[self.i]
                self.i += 1
                return True, f

            def release(self) -> None:
                pass

        fake_cv2 = Mock()
        fake_cv2.CAP_PROP_FPS = 5
        fake_cv2.COLOR_BGR2RGB = 4
        fake_cv2.VideoCapture.return_value = FakeCap()
        fake_cv2.cvtColor.side_effect = lambda img, _code: img[:, :, ::-1].copy()

        observations = [
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                elixir=5,
                player_hp=10,
                shop=(
                    ShopOffer(0, "knight", 2, True),
                    ShopOffer(1, "unknown", 3, False),
                    ShopOffer(2),
                ),
            ),
            ScreenObservation(
                mode=ScreenMode.UNIT_POPUP,
                elixir=None,
                player_hp=0,
                unit_popup_open=True,
                shop=(ShopOffer(0), ShopOffer(1), ShopOffer(2)),
            ),
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                elixir=7,
                player_hp=0,
                shop=(
                    ShopOffer(0, "giant", 4, True),
                    ShopOffer(1, None, 3, True),
                    ShopOffer(2, None, None, False, has_upgrade_arrow=True),
                ),
            ),
        ]
        actions = [
            BotAction(ActionKind.BOARD_TO_BENCH, source_hex=HexCoord(0, 0)),
            BotAction(ActionKind.CLOSE_UNIT_POPUP),
            BotAction(ActionKind.WAIT),
        ]

        obs_iter = iter(observations)
        act_iter = iter(actions)

        fake_reader = types.SimpleNamespace(read=lambda _frame: next(obs_iter))
        fake_brain = types.SimpleNamespace(choose_action=lambda _o, _s: next(act_iter))

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_json = Path(tmp_dir) / "audit.json"
            report = run_audit_video(
                "dummy.mp4",
                fps=2.0,
                out_path=out_json,
                reader=fake_reader,
                brain=fake_brain,
                tracker=ShadowStateTracker(),
                crop_fn=lambda f: f,
                cv2_mod=fake_cv2,
            )
            self.assertTrue(out_json.is_file())

        summary = report["summary"]
        for existing_key in (
            "video",
            "native_fps",
            "audit_fps",
            "sample_step",
            "total_frames",
            "sampled_frames",
            "modes_seen",
            "actions_proposed",
            "damage_panel_closes",
            "scouting_returns",
            "quests_detected",
            "inventory_items_seen",
            "upgrade_arrows_seen",
            "buy_sell_decisions",
            "max_identical_streak",
            "errors",
        ):
            self.assertIn(existing_key, summary)

        self.assertEqual(summary["elixir_known_frames"], 2)
        self.assertEqual(summary["elixir_none_frames"], 1)
        self.assertEqual(summary["shop_known_offers"], 2)
        self.assertEqual(summary["shop_unknown_offers"], 3)
        self.assertEqual(summary["upgrade_arrows_seen"], 1)
        self.assertEqual(summary["unit_popup_count"], 1)
        self.assertEqual(summary["hp_zero_frames"], 2)
        self.assertEqual(summary["board_to_bench_count"], 1)

    def test_scout_opponent_execution_and_state_recording(self) -> None:
        layout = FakeLayout()
        bounds = (0, 0, 608, 1094)
        win = FakeWindow()
        tracker = ShadowStateTracker()
        tracker.state.round_number = 3
        sleeps: list[float] = []

        bot = MergeTacticsBot(
            win,
            Mock(),
            Mock(),
            tracker,
            layout,
            rng=random.Random(11),
            sleep_fn=sleeps.append,
        )

        ok = bot.execute_action(
            BotAction(ActionKind.SCOUT_OPPONENT, opponent_slot=2, reason="scout slot 2"),
            bounds,
            ScreenObservation(mode=ScreenMode.DEPLOY, round_number=3),
        )
        self.assertTrue(ok)
        self.assertEqual(win.taps, [(bounds, layout.top_player_slot_points[2])])
        self.assertEqual(len(sleeps), 1)
        self.assertTrue(0.25 <= sleeps[0] <= 0.35)
        self.assertEqual(tracker.state.scouted_slots_this_round, {2})
        self.assertEqual(tracker.state.last_scouted_round, 3)

        # Out-of-bounds slot or missing top_player_slot_points returns False safely
        self.assertFalse(
            bot.execute_action(
                BotAction(ActionKind.SCOUT_OPPONENT, opponent_slot=9), bounds
            )
        )
        bare_layout = types.SimpleNamespace()
        bot_bare = MergeTacticsBot(
            win, Mock(), Mock(), tracker, bare_layout, sleep_fn=lambda _s: None
        )
        self.assertFalse(
            bot_bare.execute_action(
                BotAction(ActionKind.SCOUT_OPPONENT, opponent_slot=1), bounds
            )
        )

    def test_cmd_play_finds_window_logs_paused_telemetry_and_focuses_on_f8(self) -> None:
        dummy_frame = np.zeros((1094, 608, 3), dtype=np.uint8)
        events: list[str] = []

        fake_live_window = types.ModuleType("live_window")

        class FakeWindowUnavailable(RuntimeError):
            pass

        class PlayableFakeWindow:
            def __init__(self) -> None:
                self.handle: int | None = None
                self._focused = False
                # Poll 0: paused -> observe telemetry
                # Poll 1: F8 pressed -> active -> focus + execute action
                # Poll 2: F8 held -> active -> loses focus once -> logs reason
                # Poll 3: F8 released -> active -> executes action
                # Poll 4: F8 pressed again -> paused
                # Next F9 check -> stop
                self._f8_seq = [False, True, True, False, True]
                self._stop_now = False
                self._active_captures = 0

            def find(self) -> int | None:
                events.append("find")
                self.handle = 777
                return self.handle

            def title(self, _h: int) -> str:
                return "Clash Royale"

            def focused(self) -> bool:
                return self._focused

            def focus(self) -> bool:
                events.append("focus")
                self._focused = True
                return True

            def bounds(self) -> tuple[int, int, int, int]:
                if not self.handle:
                    raise FakeWindowUnavailable("No handle")
                return (10, 20, 608, 1094)

            def key_down(self, code: int) -> bool:
                if code == VK_F9:
                    return self._stop_now
                if code == VK_F8:
                    if self._f8_seq:
                        val = self._f8_seq.pop(0)
                        if not self._f8_seq:
                            # Stop at top of next loop iteration after Poll 4 completes
                            self._stop_now = True
                        return val
                    return False
                return False

            def capture(self, *, require_focus: bool = True):
                if not self.handle:
                    raise FakeWindowUnavailable("handle is None")
                if require_focus:
                    self._active_captures += 1
                    if self._active_captures == 2:
                        self._focused = False
                    elif self._active_captures == 3:
                        self._focused = True
                    if not self._focused:
                        raise FakeWindowUnavailable("Bring Clash Royale to the foreground.")
                    events.append("capture_active")
                else:
                    events.append("capture_observe")
                return dummy_frame, (10, 20, 608, 1094)

            def tap(self, _bounds, _pt, **_kw) -> None:
                events.append("tap")

            def drag(self, _bounds, _s, _e, **_kw) -> None:
                events.append("drag")

        fake_live_window.WindowUnavailable = FakeWindowUnavailable
        fake_live_window.GameWindow = PlayableFakeWindow

        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            elixir=4,
            player_hp=10,
            team_deployed=1,
            team_cap=2,
            shop=(ShopOffer(0), ShopOffer(1, "valkyrie", 3, True), ShopOffer(2)),
        )
        fake_mt_layout = types.ModuleType("mt_layout")
        fake_mt_layout.DEFAULT_LAYOUT = FakeLayout()
        fake_mt_vision = types.ModuleType("mt_vision")
        fake_mt_vision.ScreenReader = lambda layout=None: types.SimpleNamespace(
            read=lambda _f: obs
        )
        fake_mt_brain = types.ModuleType("mt_brain")
        fake_mt_brain.RoyaleKingBrain = lambda: types.SimpleNamespace(
            choose_action=lambda _o, _s: BotAction(
                ActionKind.BUY_SHOP, shop_slot=1, reason="buy valkyrie"
            )
        )

        buf = io.StringIO()
        with patch.dict(
            sys.modules,
            {
                "live_window": fake_live_window,
                "mt_layout": fake_mt_layout,
                "mt_vision": fake_mt_vision,
                "mt_brain": fake_mt_brain,
            },
        ), patch.object(mt_bot.time, "sleep", lambda _s: None):
            with redirect_stdout(buf):
                rc = mt_bot.main(["play", "--interval", "0.0", "--no-flight-recorder"])

        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertEqual(events[0], "find")
        self.assertIn("Found Clash Royale window: handle=777", out)
        self.assertIn("[PAUSED | F8=START]", out)
        self.assertIn(">>> [F8] AUTO-PLAY ACTIVE — focusing Clash Royale window...", out)
        self.assertIn(">>> EXEC: buy_shop slot=1 [valkyrie cost=3]", out)
        self.assertIn("Window unavailable (Bring Clash Royale to the foreground.)", out)
        self.assertIn(">>> [F8] AUTO-PLAY PAUSED", out)
        self.assertIn("focus", events)
        self.assertIn("tap", events)

    def test_throttled_refocus_every_1_second_on_focus_loss(self) -> None:
        class FakeWindowUnavailable(RuntimeError):
            pass

        now_val = [10.0]
        focus_calls: list[float] = []
        logs: list[str] = []

        class LostFocusWin(FakeWindow):
            def find(self) -> int:
                return 42

            def focus(self) -> bool:
                focus_calls.append(now_val[0])
                return False

            def capture(self):
                raise FakeWindowUnavailable("Lost foreground focus")

        win = LostFocusWin()
        bot = MergeTacticsBot(
            win,
            Mock(),
            Mock(),
            ShadowStateTracker(),
            FakeLayout(),
            sleep_fn=lambda dt: now_val.__setitem__(0, now_val[0] + 0.30),
            time_fn=lambda: now_val[0],
            log_fn=logs.append,
        )
        bot.paused = False
        # Initial active focus at t=10.0, then 4 failed steps at t=10.0, 10.3, 10.6, 10.9, 11.2
        bot.run_loop(max_steps=5, poll_interval=0.25, focus_retry_interval=1.0)
        # Focus attempted initially at t=10.0 and throttled until t=11.2 (>= 1.0s later)
        self.assertEqual([round(t, 3) for t in focus_calls], [10.0, 11.2])
        self.assertTrue(any("Window unavailable (Lost foreground focus)" in line for line in logs))

    def test_observe_f8_hint_readonly_safety_and_playable_flag(self) -> None:
        dummy_frame = np.zeros((1094, 608, 3), dtype=np.uint8)
        taps: list[tuple[float, float]] = []

        fake_live_window = types.ModuleType("live_window")

        class FakeWindowUnavailable(RuntimeError):
            pass

        class InteractiveObserveWindow:
            def __init__(self) -> None:
                self.f8_seq = [True, True, False]
                self.f9_seq = [False, False, True]

            def find(self) -> int:
                return 999

            def key_down(self, code: int) -> bool:
                if code == VK_F9:
                    return self.f9_seq.pop(0) if self.f9_seq else True
                if code == VK_F8:
                    return self.f8_seq.pop(0) if self.f8_seq else False
                return False

            def capture(self, *, require_focus: bool = True):
                return dummy_frame, (0, 0, 608, 1094)

            def tap(self, _b, pt, **_kw) -> None:
                taps.append(pt)

        fake_live_window.WindowUnavailable = FakeWindowUnavailable
        fake_live_window.GameWindow = InteractiveObserveWindow

        fake_mt_layout = types.ModuleType("mt_layout")
        fake_mt_layout.DEFAULT_LAYOUT = FakeLayout()
        fake_mt_vision = types.ModuleType("mt_vision")
        fake_mt_vision.ScreenReader = lambda layout=None: types.SimpleNamespace(
            read=lambda _f: ScreenObservation(mode=ScreenMode.DEPLOY, round_number=1)
        )
        fake_mt_brain = types.ModuleType("mt_brain")
        fake_mt_brain.RoyaleKingBrain = lambda: types.SimpleNamespace(
            choose_action=lambda _o, _s: BotAction(ActionKind.CLOSE_DAMAGE_PANEL)
        )

        # 1. Read-only interactive observe prints loud F8 guidance and NEVER taps
        buf_ro = io.StringIO()
        with patch.dict(
            sys.modules,
            {
                "live_window": fake_live_window,
                "mt_layout": fake_mt_layout,
                "mt_vision": fake_mt_vision,
                "mt_brain": fake_mt_brain,
            },
        ):
            with redirect_stdout(buf_ro):
                rc_ro = mt_bot.main(["observe", "--interval", "0.0"])
        self.assertEqual(rc_ro, 0)
        self.assertEqual(taps, [])
        self.assertEqual(
            buf_ro.getvalue().count("[F8 pressed in read-only observe mode]"), 1
        )
        self.assertIn("--playable", buf_ro.getvalue())

        # 2. Automated --once even with --playable remains 100% read-only (no taps)
        buf_once = io.StringIO()
        with patch.dict(
            sys.modules,
            {
                "live_window": fake_live_window,
                "mt_layout": fake_mt_layout,
                "mt_vision": fake_mt_vision,
                "mt_brain": fake_mt_brain,
            },
        ):
            with redirect_stdout(buf_once):
                rc_once = mt_bot.main(["observe", "--once", "--playable"])
        self.assertEqual(rc_once, 0)
        self.assertEqual(taps, [])

        # 3. Interactive observe --playable toggles auto-play on F8 and executes tap
        class PlayableObserveWindow(InteractiveObserveWindow):
            def __init__(self) -> None:
                super().__init__()
                self.focused_flag = False
                self._f8_polls = 0
                self._stop = False

            def focus(self) -> bool:
                self.focused_flag = True
                return True

            def key_down(self, code: int) -> bool:
                if code == VK_F9:
                    return self._stop
                if code == VK_F8:
                    self._f8_polls += 1
                    return self._f8_polls == 1
                return False

            def tap(self, _b, pt, **_kw) -> None:
                taps.append(pt)
                self._stop = True

        fake_live_window.GameWindow = PlayableObserveWindow
        buf_play = io.StringIO()
        with patch.dict(
            sys.modules,
            {
                "live_window": fake_live_window,
                "mt_layout": fake_mt_layout,
                "mt_vision": fake_mt_vision,
                "mt_brain": fake_mt_brain,
            },
        ), patch.object(mt_bot.time, "sleep", lambda _s: None):
            with redirect_stdout(buf_play):
                rc_play = mt_bot.main(["observe", "--playable", "--interval", "0.0"])
        self.assertEqual(rc_play, 0)
        self.assertEqual(len(taps), 1)
        self.assertIn(">>> [F8] AUTO-PLAY ACTIVE", buf_play.getvalue())


class ShadowStateIteration3Tests(unittest.TestCase):
    def test_quest_pekkas_sword_and_princes_lance_never_overwritten_by_unknown_item(self) -> None:
        # Active quest -> pekkas_sword survives BATTLE HUD minimization & unknown_item DEPLOY frames
        tracker = ShadowStateTracker()
        tracker.record_action(
            BotAction(ActionKind.CHOOSE_QUEST, quest_index=0),
            ScreenObservation(
                mode=ScreenMode.QUEST_CHOICE,
                quest_options=(
                    QuestOption(0, "pekkas_sword"),
                    QuestOption(1, "steady_income"),
                ),
            ),
        )
        self.assertEqual(tracker.state.inventory_item_id, "pekkas_sword")

        for _ in range(3):
            tracker.reconcile(
                ScreenObservation(
                    mode=ScreenMode.BATTLE,
                    has_inventory_item=False,
                    inventory_item_id=None,
                )
            )
        self.assertEqual(tracker.state.inventory_item_id, "pekkas_sword")

        for noisy_id in (None, "unknown_item", "unknown"):
            tracker.reconcile(
                ScreenObservation(
                    mode=ScreenMode.DEPLOY,
                    has_inventory_item=True,
                    inventory_item_id=noisy_id,
                )
            )
            self.assertEqual(tracker.state.inventory_item_id, "pekkas_sword")

        # Equip clears inventory and transfers pekkas_sword onto target board unit
        pekka_hex = HexCoord(0, 2)
        tracker.state.board[pekka_hex] = OwnedUnit("pekka", 2)
        tracker.record_action(BotAction(ActionKind.EQUIP_ITEM, target_hex=pekka_hex))
        self.assertIsNone(tracker.state.inventory_item_id)
        self.assertEqual(tracker.state.board[pekka_hex].item_id, "pekkas_sword")

        # Passive quest resolution (no record_action): princes_lance and legendary_lance
        for q_reward in ("princes_lance", "legendary_lance"):
            tracker_passive = ShadowStateTracker()
            tracker_passive.reconcile(
                ScreenObservation(
                    mode=ScreenMode.QUEST_CHOICE,
                    round_number=2,
                    quest_options=(
                        QuestOption(0, q_reward),
                        QuestOption(1, "steady_income"),
                    ),
                )
            )
            tracker_passive.reconcile(
                ScreenObservation(
                    mode=ScreenMode.DEPLOY,
                    round_number=2,
                    has_inventory_item=True,
                    inventory_item_id="unknown_item",
                )
            )
            self.assertEqual(tracker_passive.state.inventory_item_id, q_reward)
            self.assertIn(q_reward, tracker_passive.state.chosen_quests)

    def test_merge_elixir_charges_and_steady_income_rounds_active_and_passive(self) -> None:
        tracker = ShadowStateTracker()
        tracker.state.round_number = 2
        tracker.record_action(
            BotAction(ActionKind.CHOOSE_QUEST, quest_index=1),
            ScreenObservation(
                mode=ScreenMode.QUEST_CHOICE,
                round_number=2,
                quest_options=(
                    QuestOption(0, "valkyrie_2star"),
                    QuestOption(1, "merge_more"),
                ),
            ),
        )
        self.assertEqual(tracker.state.merge_elixir_charges, 10)

        # Valkyrie 2-star quest reward + cascade merge decrements merge_elixir_charges per merge
        tracker.state.bench[0] = OwnedUnit("valkyrie", 2)
        tracker.record_action(
            BotAction(ActionKind.CHOOSE_QUEST, quest_index=0),
            ScreenObservation(
                mode=ScreenMode.QUEST_CHOICE,
                round_number=2,
                quest_options=(
                    QuestOption(0, "valkyrie_2star"),
                    QuestOption(1, "steady_income"),
                ),
            ),
        )
        self.assertEqual(tracker.state.bench[0].troop_id, "valkyrie")
        self.assertEqual(tracker.state.bench[0].stars, 3)
        self.assertEqual(tracker.state.merge_elixir_charges, 9)

        # Two-step cascade (1*+1* -> 2*, 2*+2* -> 3*) consumes 2 charges (9 -> 7)
        tracker.state.bench[1] = OwnedUnit("knight", 2)
        tracker.state.bench[2] = OwnedUnit("knight", 1)
        tracker.record_action(
            BotAction(ActionKind.BUY_SHOP, shop_slot=0),
            _shop_obs("knight"),
        )
        self.assertEqual(tracker.state.bench[1].stars, 3)
        self.assertEqual(tracker.state.merge_elixir_charges, 7)

        # Passive quest choice of steady_income (via elimination against pekkas_sword when no item appeared)
        tracker_si = ShadowStateTracker()
        tracker_si.reconcile(
            ScreenObservation(
                mode=ScreenMode.QUEST_CHOICE,
                round_number=1,
                quest_options=(
                    QuestOption(0, "pekkas_sword"),
                    QuestOption(1, "steady_income"),
                ),
            )
        )
        tracker_si.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=1,
                has_inventory_item=False,
            )
        )
        self.assertEqual(tracker_si.state.steady_income_rounds, 5)
        self.assertEqual(tracker_si.state.chosen_quests, ["steady_income"])

        # Decrements by 1 on each round change
        for expected_rem, r_num in ((4, 2), (3, 3), (2, 4)):
            tracker_si.reconcile(
                ScreenObservation(mode=ScreenMode.DEPLOY, round_number=r_num)
            )
            self.assertEqual(tracker_si.state.steady_income_rounds, expected_rem)

    def test_shop_purchase_inference_immediate_bench_id_and_passive_bench_to_board_transfer(self) -> None:
        tracker = ShadowStateTracker()
        # Frame 1: Visible shop in DEPLOY with elixir=6, empty bench
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=1,
                elixir=6,
                shop=(
                    ShopOffer(0, "knight", 2, True),
                    ShopOffer(1, "valkyrie", 3, True),
                    ShopOffer(2, "giant", 4, True),
                ),
            )
        )

        # Frame 2: Player manually bought valkyrie (cost 3 -> elixir=3, shop refreshed)
        # and bench[0] appears with troop_id=None ("unknown" in raw vision)
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=1,
                elixir=3,
                shop=(
                    ShopOffer(0, "archer", 2, True),
                    ShopOffer(1, "bomber", 2, True),
                    ShopOffer(2, "pekka", 3, True),
                ),
                bench_slots=(
                    SlotReading(occupied=True, stars=1, troop_id=None),
                    SlotReading(),
                    SlotReading(),
                    SlotReading(),
                    SlotReading(),
                ),
            )
        )
        self.assertIsNotNone(tracker.state.bench[0])
        self.assertEqual(tracker.state.bench[0].troop_id, "valkyrie")
        self.assertEqual(tracker.state.bench[0].stars, 1)

        # Subsequent frame where bench[0].troop_id is None must NOT overwrite valkyrie with unknown
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=1,
                elixir=3,
                bench_slots=(
                    SlotReading(occupied=True, stars=1, troop_id=None),
                    SlotReading(),
                    SlotReading(),
                    SlotReading(),
                    SlotReading(),
                ),
            )
        )
        self.assertEqual(tracker.state.bench[0].troop_id, "valkyrie")

        # Unknown bench unit immediately upgrades in 1 frame once vision recognizes troop_id
        tracker.state.bench[1] = OwnedUnit("unknown", 2, item_id="pekkas_sword")
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=1,
                bench_slots=(
                    SlotReading(occupied=True, stars=1, troop_id=None),
                    SlotReading(occupied=True, stars=2, troop_id="executioner", has_item=True),
                    SlotReading(),
                    SlotReading(),
                    SlotReading(),
                ),
            )
        )
        self.assertEqual(tracker.state.bench[1].troop_id, "executioner")
        self.assertIn("executioner", tracker.state.unlocked_quest_troops)

        # Passive drag from bench[1] (executioner 2* with pekkas_sword) to board hex (1, 3)
        # even when board vision only sees occupied=True, stars=2, troop_id=None!
        target_hex = HexCoord(1, 3)
        moved_obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            team_deployed=1,
            team_cap=2,
            bench_slots=(
                SlotReading(occupied=True, stars=1, troop_id=None),
                SlotReading(occupied=False),
                SlotReading(),
                SlotReading(),
                SlotReading(),
            ),
            board_slots={
                target_hex: SlotReading(occupied=True, stars=2, troop_id=None, has_item=True)
            },
        )
        tracker.reconcile(moved_obs)
        tracker.reconcile(moved_obs)

        self.assertIsNone(tracker.state.bench[1])
        self.assertIn(target_hex, tracker.state.board)
        self.assertEqual(tracker.state.board[target_hex].troop_id, "executioner")
        self.assertEqual(tracker.state.board[target_hex].stars, 2)
        self.assertEqual(tracker.state.board[target_hex].item_id, "pekkas_sword")

    def test_opponent_pool_taken_death_refund_scouting_rounds_and_assassins(self) -> None:
        tracker = ShadowStateTracker()

        # Round 1: Scout opponent slot 1 and observe opponent popups in top bar
        tracker.record_action(BotAction(ActionKind.SCOUT_OPPONENT, opponent_slot=1))
        self.assertEqual(tracker.state.scouted_slots_this_round, {1})
        self.assertEqual(tracker.state.last_scouted_round, 1)

        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=1,
                opponents=(
                    OpponentSlotReading(slot=0, is_self=True, alive=True, hp=10),
                    OpponentSlotReading(
                        slot=1,
                        alive=True,
                        is_next_opponent=True,
                        popup_troop_id="bandit",
                        popup_stars=2,  # 2* = 2 copies, bandit is Assassin
                    ),
                    OpponentSlotReading(
                        slot=2,
                        alive=True,
                        is_next_opponent=False,
                        popup_troop_id="bandit",
                        popup_stars=3,  # 3* = 4 copies
                    ),
                    OpponentSlotReading(
                        slot=3,
                        alive=True,
                        is_next_opponent=False,
                        popup_troop_id="mega_knight",
                        popup_stars=2,  # 2* = 2 copies
                    ),
                ),
            )
        )
        self.assertEqual(tracker.state.opponent_pool_taken["bandit"], 6)
        self.assertEqual(tracker.state.opponent_pool_taken["mega_knight"], 2)
        # Single assassin per opponent (1/2) does NOT activate Assassin threat.
        self.assertFalse(tracker.state.lobby_has_assassins)
        self.assertFalse(tracker.state.next_opponent_has_assassins)

        # Activating Assassin trait via popup_trait_id="assassin" on slot 1 (next opponent)
        # and 2 distinct ASSASSIN_TROOP_IDS on slot 2 sets lobby & next-opponent threat.
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=1,
                opponents=(
                    OpponentSlotReading(slot=0, is_self=True, alive=True, hp=10),
                    OpponentSlotReading(
                        slot=1,
                        alive=True,
                        is_next_opponent=True,
                        popup_trait_id="assassin",
                    ),
                    OpponentSlotReading(
                        slot=2,
                        alive=True,
                        is_next_opponent=False,
                        popup_troop_id="stab_goblin",
                        popup_stars=1,
                    ),
                    OpponentSlotReading(slot=3, alive=True, is_next_opponent=False),
                ),
            )
        )
        self.assertTrue(tracker.state.lobby_has_assassins)
        self.assertTrue(tracker.state.next_opponent_has_assassins)

        # Round 2: scouted_slots_this_round clears, last_scouted_round stays 1 (< 2),
        # next opponent switches to slot 3 (Mega Knight, no assassins)
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=2,
                opponents=(
                    OpponentSlotReading(slot=0, is_self=True, alive=True, hp=10),
                    OpponentSlotReading(slot=1, alive=True, is_next_opponent=False),
                    OpponentSlotReading(slot=2, alive=True, is_next_opponent=False),
                    OpponentSlotReading(slot=3, alive=True, is_next_opponent=True),
                ),
            )
        )
        self.assertEqual(tracker.state.scouted_slots_this_round, set())
        self.assertEqual(tracker.state.last_scouted_round, 1)
        self.assertTrue(tracker.state.lobby_has_assassins)
        self.assertFalse(tracker.state.next_opponent_has_assassins)

        # Opponent 2 dies -> 4 copies of bandit return to shared pool (6 -> 2)
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=2,
                opponents=(
                    OpponentSlotReading(slot=0, is_self=True, alive=True, hp=10),
                    OpponentSlotReading(slot=1, alive=True, is_next_opponent=False),
                    OpponentSlotReading(slot=2, alive=False, hp=0),
                    OpponentSlotReading(slot=3, alive=True, is_next_opponent=True),
                ),
            )
        )
        self.assertEqual(tracker.state.opponent_pool_taken["bandit"], 2)
        self.assertTrue(tracker.state.lobby_has_assassins)

        # Opponent 1 also dies -> all bandit copies freed and lobby_has_assassins clears!
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=2,
                opponents=(
                    OpponentSlotReading(slot=0, is_self=True, alive=True, hp=10),
                    OpponentSlotReading(slot=1, alive=False, hp=0),
                    OpponentSlotReading(slot=2, alive=False, hp=0),
                    OpponentSlotReading(slot=3, alive=True, is_next_opponent=True),
                ),
            )
        )
        self.assertNotIn("bandit", tracker.state.opponent_pool_taken)
        self.assertEqual(tracker.state.opponent_pool_taken, {"mega_knight": 2})
        self.assertFalse(tracker.state.lobby_has_assassins)
        self.assertFalse(tracker.state.next_opponent_has_assassins)

        # Scouting opponent 3 reveals active "assassin" trait -> updates slot 3 & next_opponent_has_assassins
        tracker.record_action(BotAction(ActionKind.SCOUT_OPPONENT, opponent_slot=3))
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.SCOUTING,
                scouting_back_visible=True,
                scouted_active_traits=("ace", "assassin"),
                scouted_board_slots={
                    HexCoord(0, 4): SlotReading(occupied=True, stars=2, troop_id="mini_pekka")
                },
            )
        )
        self.assertEqual(tracker.state.scouted_slots_this_round, {3})
        self.assertEqual(tracker.state.last_scouted_round, 2)
        self.assertEqual(tracker.state.opponent_pool_taken["mini_pekka"], 2)
        self.assertTrue(tracker.state.lobby_has_assassins)
        self.assertTrue(tracker.state.next_opponent_has_assassins)

        # Re-scouting opponent 3 without active "assassin" (only 1 assassin on board) clears threat.
        tracker.record_action(BotAction(ActionKind.SCOUT_OPPONENT, opponent_slot=3))
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.SCOUTING,
                scouting_back_visible=True,
                scouted_active_traits=("ace",),
                scouted_board_slots={
                    HexCoord(0, 4): SlotReading(occupied=True, stars=2, troop_id="mini_pekka"),
                    HexCoord(0, 2): SlotReading(occupied=True, stars=2, troop_id="mega_knight"),
                },
            )
        )
        self.assertFalse(tracker.state.lobby_has_assassins)
        self.assertFalse(tracker.state.next_opponent_has_assassins)

    def test_laptop_safe_bracket_hotkeys_custom_rebind_and_auto_start(self) -> None:
        # 1. Default bracket hotkeys '[' (0xDB) and ']' (0xDD) work without touching F8/F9
        win = FakeWindow()
        bot = MergeTacticsBot(
            win,
            Mock(),
            Mock(),
            ShadowStateTracker(),
            FakeLayout(),
            sleep_fn=lambda _s: None,
        )
        bot.paused = True
        win.keys[mt_bot.VK_LBRACKET] = True
        self.assertTrue(bot.poll_f8_toggle())
        self.assertFalse(bot.paused)
        win.keys[mt_bot.VK_LBRACKET] = False
        self.assertFalse(bot.poll_f8_toggle())

        win.keys[mt_bot.VK_RBRACKET] = True
        self.assertTrue(bot.check_f9_abort())

        # 2. CLI --auto-start and custom --toggle-key / --stop-key parse cleanly
        parser = mt_bot.build_parser()
        args = parser.parse_args(
            ["play", "--auto-start", "--start-delay", "1.5", "--toggle-key", "p", "--stop-key", "backspace"]
        )
        self.assertTrue(args.start_active)
        self.assertAlmostEqual(args.start_delay, 1.5)
        t_keys, t_label, s_keys, s_label = mt_bot._resolve_hotkeys(args.toggle_key, args.stop_key)
        self.assertEqual(t_keys, (ord("P"),))
        self.assertEqual(t_label, "P")
        self.assertEqual(s_keys, (0x08,))
        self.assertEqual(s_label, "BACKSPACE")

    def test_claim_quest_reward_execution_and_formatting(self) -> None:
        from mt_layout import DEFAULT_LAYOUT

        bounds = (10, 20, 608, 1094)
        win = FakeWindow()
        tracker = ShadowStateTracker()
        tracker.state.bench[0] = OwnedUnit("knight", 2)
        sleeps: list[float] = []
        bot = MergeTacticsBot(
            win,
            Mock(),
            Mock(),
            tracker,
            DEFAULT_LAYOUT,
            rng=random.Random(21),
            sleep_fn=sleeps.append,
        )

        act = BotAction(ActionKind.CLAIM_QUEST_REWARD, reason="quest gauge 3/3 ready")
        self.assertEqual(
            mt_bot._format_action_detail(act),
            "claim_quest_reward (quest gauge 3/3 ready)",
        )
        ok = bot.execute_action(
            act,
            bounds,
            ScreenObservation(mode=ScreenMode.DEPLOY, quest_claim_ready=True),
        )
        self.assertTrue(ok)
        self.assertEqual(win.taps, [(bounds, DEFAULT_LAYOUT.quest_claim_button)])
        self.assertEqual(len(sleeps), 1)
        self.assertTrue(0.26 <= sleeps[0] <= 0.40)
        self.assertEqual(tracker.state.bench[0].troop_id, "knight")

    def test_dynamic_popup_sell_button_golden_knight_greyed_elixir_collector_and_short_popup(
        self,
    ) -> None:
        import cv2
        from mt_layout import DEFAULT_LAYOUT, crop_video_to_client

        root = Path(__file__).resolve().parent.parent

        # 1. Synthetic short 1-line popup (green Sell button at y=398..448) -> dynamic centroid
        short_popup = np.full((1094, 608, 3), (75, 155, 65), dtype=np.uint8)  # arena grass
        short_popup[140:472, 285:585] = (78, 74, 88)  # dark slate popup card
        short_popup[398:448, 372:514] = (55, 212, 65)  # green Sell button
        cv2.putText(
            short_popup,
            "Sell",
            (412, 433),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (250, 252, 250),
            2,
        )
        bot = MergeTacticsBot(layout=DEFAULT_LAYOUT, sleep_fn=lambda _s: None)
        short_pt = bot._select_unit_sell_button(short_popup, 0)
        self.assertIsNotNone(short_pt)
        assert short_pt is not None
        self.assertTrue(372 / 608 <= short_pt[0] <= 514 / 608)
        self.assertTrue(398 / 1094 <= short_pt[1] <= 448 / 1094)

        # 2. Synthetic greyed-out popup directly above bright green arena grass -> must return None!
        grey_over_grass = np.full((1094, 608, 3), (65, 195, 58), dtype=np.uint8)
        grey_over_grass[140:560, 285:585] = (78, 74, 88)  # dark slate popup card
        grey_over_grass[492:544, 372:514] = (146, 146, 150)  # greyed-out Sell button
        cv2.putText(
            grey_over_grass,
            "Sell",
            (412, 528),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (245, 245, 245),
            2,
        )
        # Even place a bright UI-green patch in the arena right below the popup at (0.736, 0.544)
        grey_over_grass[570:622, 372:514] = (45, 215, 62)
        self.assertIsNone(bot._select_unit_sell_button(grey_over_grass, 0))

        # 3. Real Video 1 (f=900 2-btn, f=2400 1-btn), Video 4 (f=5130 Golden Knight), Video 2 (Elixir Collector)
        v1_path = root / "video01.mp4"
        if v1_path.is_file():
            cap1 = cv2.VideoCapture(str(v1_path))
            try:
                cap1.set(cv2.CAP_PROP_POS_FRAMES, 900)
                ok900, bgr900 = cap1.read()
                cap1.set(cv2.CAP_PROP_POS_FRAMES, 2400)
                ok2400, bgr2400 = cap1.read()
            finally:
                cap1.release()
            self.assertTrue(ok900 and ok2400)
            rgb900 = cv2.cvtColor(crop_video_to_client(bgr900), cv2.COLOR_BGR2RGB)
            rgb2400 = cv2.cvtColor(crop_video_to_client(bgr2400), cv2.COLOR_BGR2RGB)
            self.assertEqual(
                bot._select_unit_sell_button(rgb900, 0),
                DEFAULT_LAYOUT.unit_sell_button_equipped,
            )
            self.assertEqual(
                bot._select_unit_sell_button(rgb2400, 0),
                DEFAULT_LAYOUT.unit_sell_button,
            )

        v4_path = root / "video04.mp4"
        if v4_path.is_file():
            cap4 = cv2.VideoCapture(str(v4_path))
            try:
                cap4.set(cv2.CAP_PROP_POS_FRAMES, 5130)
                ok5130, bgr5130 = cap4.read()
            finally:
                cap4.release()
            self.assertTrue(ok5130)
            rgb5130 = cv2.cvtColor(crop_video_to_client(bgr5130), cv2.COLOR_BGR2RGB)
            gk_pt = bot._select_unit_sell_button(rgb5130, 1)
            self.assertIsNotNone(gk_pt)
            assert gk_pt is not None
            # Must hit Golden Knight's green Sell button (y~0.415), never static y=502/1094 (~0.459)
            self.assertTrue(0.68 <= gk_pt[0] <= 0.80, f"Unexpected x={gk_pt[0]}")
            self.assertTrue(0.39 <= gk_pt[1] <= 0.44, f"Unexpected y={gk_pt[1]}")

        v2_path = root / "video02.mp4"
        popup_grey_frame = grey_over_grass
        if v2_path.is_file():
            cap2 = cv2.VideoCapture(str(v2_path))
            try:
                cap2.set(cv2.CAP_PROP_POS_FRAMES, 2700)
                ok2700, bgr2700 = cap2.read()
            finally:
                cap2.release()
            self.assertTrue(ok2700)
            popup_grey_frame = cv2.cvtColor(
                crop_video_to_client(bgr2700), cv2.COLOR_BGR2RGB
            )
            self.assertIsNone(bot._select_unit_sell_button(popup_grey_frame, 0))

        # 4. SELL_BENCH on greyed-out popup dismisses cleanly, puts slot on cooldown, preserves state
        now_box = [50.0]
        tracker = ShadowStateTracker()
        tracker.state.bench[1] = OwnedUnit("golden_knight", 1)
        tracker.record_action = Mock(wraps=tracker.record_action)
        obs_deploy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            bench_slots=(
                SlotReading(),
                SlotReading(occupied=True, stars=1, troop_id="golden_knight"),
                SlotReading(),
                SlotReading(),
                SlotReading(),
            ),
        )
        obs_popup = ScreenObservation(mode=ScreenMode.UNIT_POPUP, unit_popup_open=True)
        win = FakeWindow(
            frames=[
                (np.zeros((1094, 608, 3), dtype=np.uint8), (0, 0, 608, 1094)),
                (popup_grey_frame, (0, 0, 608, 1094)),
                (np.zeros((1094, 608, 3), dtype=np.uint8), (0, 0, 608, 1094)),
            ]
        )
        reader = Mock()
        reader.read.side_effect = [obs_deploy, obs_popup, obs_deploy]
        brain = Mock()
        brain.choose_action.return_value = BotAction(ActionKind.SELL_BENCH, bench_slot=1)
        bot_grey = MergeTacticsBot(
            win,
            reader,
            brain,
            tracker,
            DEFAULT_LAYOUT,
            rng=random.Random(5),
            sleep_fn=lambda _s: None,
            time_fn=lambda: now_box[0],
        )
        _, act1, exec1 = bot_grey.step()
        self.assertEqual(act1.kind, ActionKind.SELL_BENCH)
        self.assertFalse(exec1)
        self.assertEqual(
            [p for _, p in win.taps],
            [DEFAULT_LAYOUT.bench_slot_centers[1], DEFAULT_LAYOUT.unit_popup_dismiss_point],
        )
        tracker.record_action.assert_not_called()
        self.assertIsNotNone(tracker.state.bench[1])
        self.assertEqual(tracker.state.bench[1].troop_id, "golden_knight")

        # Next step while cooldown active converts SELL_BENCH(1) -> WAIT with zero taps
        win.taps.clear()
        _, act2, exec2 = bot_grey.step()
        self.assertEqual(act2.kind, ActionKind.WAIT)
        self.assertFalse(exec2)
        self.assertEqual(win.taps, [])

    def test_abab_sell_popup_loop_prevention_and_shop_buy_antispam_cooldown(self) -> None:
        layout = FakeLayout()
        now_box = [100.0]

        # Part A: A-B-A-B sell_bench -> close_unit_popup loop prevention & troop identity preservation
        tracker = ShadowStateTracker()
        tracker.state.bench[1] = OwnedUnit("golden_knight", 1)
        obs_deploy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            bench_slots=(
                SlotReading(),
                SlotReading(occupied=True, stars=1, troop_id="golden_knight"),
                SlotReading(),
                SlotReading(),
                SlotReading(),
            ),
        )
        obs_popup = ScreenObservation(
            mode=ScreenMode.UNIT_POPUP,
            round_number=4,
            unit_popup_open=True,
            bench_slots=obs_deploy.bench_slots,
        )
        win = FakeWindow()
        # Step 1: capture DEPLOY, SELL_BENCH captures UNIT_POPUP
        # Step 2: capture UNIT_POPUP (sell failed to close popup!) -> CLOSE_UNIT_POPUP
        # Step 3: capture DEPLOY, SELL_BENCH captures UNIT_POPUP
        # Step 4: capture UNIT_POPUP (2nd sell failure -> arms 5s cooldown!) -> CLOSE_UNIT_POPUP
        # Step 5: capture DEPLOY -> brain asks SELL_BENCH(1), bot intercepts with WAIT cooldown!
        reader = Mock()
        reader.read.side_effect = [
            obs_deploy,
            obs_popup,
            obs_popup,
            obs_deploy,
            obs_popup,
            obs_popup,
            obs_deploy,
        ]
        brain = Mock()
        brain.choose_action.side_effect = lambda o, _s: (
            BotAction(ActionKind.CLOSE_UNIT_POPUP)
            if o.unit_popup_open
            else BotAction(ActionKind.SELL_BENCH, bench_slot=1)
        )
        bot = MergeTacticsBot(
            win,
            reader,
            brain,
            tracker,
            layout,
            rng=random.Random(12),
            sleep_fn=lambda _s: None,
            time_fn=lambda: now_box[0],
        )

        _, a1, e1 = bot.step()
        self.assertEqual((a1.kind, e1), (ActionKind.SELL_BENCH, True))
        _, a2, e2 = bot.step()
        self.assertEqual((a2.kind, e2), (ActionKind.CLOSE_UNIT_POPUP, True))
        # Identity must be restored ("golden_knight", NOT wiped to None or "unknown")
        self.assertIsNotNone(tracker.state.bench[1])
        self.assertEqual(tracker.state.bench[1].troop_id, "golden_knight")

        _, a3, e3 = bot.step()
        self.assertEqual((a3.kind, e3), (ActionKind.SELL_BENCH, True))
        _, a4, e4 = bot.step()
        self.assertEqual((a4.kind, e4), (ActionKind.CLOSE_UNIT_POPUP, True))

        win.taps.clear()
        _, a5, e5 = bot.step()
        self.assertEqual(a5.kind, ActionKind.WAIT)
        self.assertFalse(e5)
        self.assertEqual(win.taps, [])
        self.assertEqual(tracker.state.bench[1].troop_id, "golden_knight")

        # Part B: Shop Buy Anti-Spam Cooldown (prevents phantom cascade merge spam on rejected buy)
        tracker_buy = ShadowStateTracker()
        obs_stuck_shop = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            elixir=4,
            shop=(
                ShopOffer(0, "knight", 2, affordable=True),
                ShopOffer(1, "archer_queen", 5, affordable=True),  # misread affordable, rejected in game
                ShopOffer(2),
            ),
        )
        win_buy = FakeWindow()
        reader_buy = Mock()
        reader_buy.read.return_value = obs_stuck_shop
        seen_affordable_flags: list[tuple[bool, bool]] = []

        def fake_choose(o: ScreenObservation, _st) -> BotAction:
            seen_affordable_flags.append((o.shop[0].affordable, o.shop[1].affordable))
            if o.shop[1].affordable:
                return BotAction(ActionKind.BUY_SHOP, shop_slot=1)
            if o.shop[0].affordable:
                return BotAction(ActionKind.BUY_SHOP, shop_slot=0)
            return BotAction(ActionKind.WAIT)

        brain_buy = Mock()
        brain_buy.choose_action.side_effect = fake_choose
        bot_buy = MergeTacticsBot(
            win_buy,
            reader_buy,
            brain_buy,
            tracker_buy,
            layout,
            rng=random.Random(19),
            sleep_fn=lambda _s: None,
            time_fn=lambda: now_box[0],
        )

        # Step 1: Taps slot 1 once
        _, b_act1, b_ok1 = bot_buy.step()
        self.assertEqual((b_act1.kind, b_act1.shop_slot, b_ok1), (ActionKind.BUY_SHOP, 1, True))

        # Step 2: obs unchanged -> taps slot 1 a 2nd time & arms cooldown.  The tracker never records
        # the 5-cost buy at elixir=4 (unaffordable tap is ignored by the game), so no phantom exists.
        _, b_act2, b_ok2 = bot_buy.step()
        self.assertEqual((b_act2.kind, b_act2.shop_slot, b_ok2), (ActionKind.BUY_SHOP, 1, True))
        aq_units = [u for u in tracker_buy.state.bench if u is not None and u.troop_id == "archer_queen"]
        self.assertEqual(len(aq_units), 0)

        # Step 3: obs still unchanged -> phantom archer_queen rolled back, slot 1 masked affordable=False -> buys slot 0 (knight)!
        _, b_act3, b_ok3 = bot_buy.step()
        self.assertEqual(seen_affordable_flags[-1], (True, False))
        self.assertEqual((b_act3.kind, b_act3.shop_slot, b_ok3), (ActionKind.BUY_SHOP, 0, True))
        self.assertFalse(
            any(u is not None and u.troop_id == "archer_queen" for u in tracker_buy.state.bench)
        )

        # Once elixir genuinely changes to 5, slot 1 is immediately unblocked
        reader_buy.read.return_value = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            elixir=5,
            shop=obs_stuck_shop.shop,
        )
        _, b_act4, b_ok4 = bot_buy.step()
        self.assertEqual(seen_affordable_flags[-1], (True, True))
        self.assertEqual((b_act4.kind, b_act4.shop_slot, b_ok4), (ActionKind.BUY_SHOP, 1, True))


if __name__ == "__main__":
    unittest.main()
