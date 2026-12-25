"""Iteration 4 unit tests for ShadowStateTracker (mt_state.py).

Covers:
1. Passive upgrade-arrow identity deduction in reconcile() for Round 1 "unknown" starters.
2. Multi-unknown / multi-arrow ambiguity safety during passive reconcile().
3. Active BUY_SHOP upgrade-arrow in-place merge resolution without phantom bench spawns,
   including item preservation, full-bench merges, cascade merges, and merge_elixir_charges.
4. ActionKind.CLAIM_QUEST_REWARD clean no-op handling in record_action().
5. Identity & item retention across BENCH_TO_BOARD, BOARD_TO_BENCH, MOVE_ON_BOARD, and
   passive transfers when SlotReading.troop_id is None or "unknown".
"""

from __future__ import annotations

import copy
import unittest

from contracts import (
    BENCH_SIZE,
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
from mt_state import ShadowStateTracker


def _empty_bench() -> tuple[SlotReading, ...]:
    return tuple(SlotReading() for _ in range(BENCH_SIZE))


def _bench_with(slots: dict[int, SlotReading]) -> tuple[SlotReading, ...]:
    return tuple(slots.get(i, SlotReading()) for i in range(BENCH_SIZE))


class ShadowStateIteration4Tests(unittest.TestCase):
    def test_round1_unknown_starter_resolved_passively_via_shop_upgrade_arrow(self) -> None:
        tracker = ShadowStateTracker()
        starter_hex = HexCoord(0, 2)

        # Round 1: 3D board sprite has troop_id=None -> debounces onto board as OwnedUnit("unknown", 1)
        obs_r1 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            elixir=4,
            team_deployed=1,
            team_cap=2,
            shop=(
                ShopOffer(0, "bomber", 2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(1, "archer", 2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(2, "giant", 4, affordable=True, has_upgrade_arrow=False),
            ),
            board_slots={starter_hex: SlotReading(occupied=True, stars=1, troop_id=None)},
        )
        tracker.reconcile(obs_r1)
        self.assertNotIn(starter_hex, tracker.state.board)
        tracker.reconcile(obs_r1)
        self.assertIn(starter_hex, tracker.state.board)
        self.assertEqual(tracker.state.board[starter_hex].troop_id, "unknown")
        self.assertEqual(tracker.state.board[starter_hex].stars, 1)

        # Equip an item on the starter before its troop identity is known
        tracker.state.inventory_item_id = "maidens_shield"
        tracker.record_action(BotAction(ActionKind.EQUIP_ITEM, target_hex=starter_hex), obs_r1)
        self.assertEqual(tracker.state.board[starter_hex].item_id, "maidens_shield")

        # Round 2: Shop shows Knight with has_upgrade_arrow=True -> resolves starter immediately!
        obs_r2 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=4,
            team_deployed=1,
            team_cap=3,
            shop=(
                ShopOffer(0, "spear_goblin", 2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(1, "knight", 2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(2, "valkyrie", 3, affordable=True, has_upgrade_arrow=False),
            ),
            board_slots={
                starter_hex: SlotReading(occupied=True, stars=1, troop_id=None, has_item=True)
            },
        )
        tracker.reconcile(obs_r2)
        self.assertEqual(tracker.state.board[starter_hex].troop_id, "knight")
        self.assertEqual(tracker.state.board[starter_hex].stars, 1)
        self.assertEqual(tracker.state.board[starter_hex].item_id, "maidens_shield")
        self.assertTrue(all(slot is None for slot in tracker.state.bench))

    def test_passive_arrow_deduction_handles_duplicate_offers_battle_mode_and_owned_filters(self) -> None:
        # Case A: Two shop cards of the SAME troop both have upgrade arrows + BATTLE mode + quest unlock troop
        tracker = ShadowStateTracker()
        starter_hex = HexCoord(1, 2)
        tracker.state.board[starter_hex] = OwnedUnit("unknown", 1)

        obs_dup_battle = ScreenObservation(
            mode=ScreenMode.BATTLE,
            round_number=2,
            shop=(
                ShopOffer(0, "executioner", 3, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1, "executioner", 3, affordable=True, has_upgrade_arrow=True),
                ShopOffer(2, "archer", 2, affordable=True, has_upgrade_arrow=False),
            ),
        )
        tracker.reconcile(obs_dup_battle)
        self.assertEqual(tracker.state.board[starter_hex].troop_id, "executioner")
        self.assertIn("executioner", tracker.state.unlocked_quest_troops)

        # Case B: Two different shop cards have arrows, one already owned as 1* and one unexplained -> deduces the unexplained one
        tracker2 = ShadowStateTracker()
        tracker2.state.board[starter_hex] = OwnedUnit("unknown", 1)
        tracker2.state.bench[0] = OwnedUnit("archer", 1)
        obs_two_arrows_one_owned = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=1,
            team_cap=3,
            shop=(
                ShopOffer(0, "archer", 2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1, "knight", 2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(2, "giant", 4, affordable=True, has_upgrade_arrow=False),
            ),
            bench_slots=_bench_with({0: SlotReading(occupied=True, stars=1, troop_id="archer")}),
            board_slots={starter_hex: SlotReading(occupied=True, stars=1, troop_id=None)},
        )
        tracker2.reconcile(obs_two_arrows_one_owned)
        self.assertEqual(tracker2.state.board[starter_hex].troop_id, "knight")
        self.assertEqual(tracker2.state.bench[0].troop_id, "archer")

        # Case C: Owning a single 2* copy does NOT explain a 1* shop upgrade arrow -> resolves 1* unknown on bench
        tracker3 = ShadowStateTracker()
        tracker3.state.board[HexCoord(0, 1)] = OwnedUnit("knight", 2)
        tracker3.state.bench[1] = OwnedUnit("unknown", 1)
        obs_2star_plus_unknown = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            team_deployed=1,
            team_cap=4,
            shop=(
                ShopOffer(0, "knight", 2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1, "bomber", 2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(2),
            ),
            bench_slots=_bench_with({1: SlotReading(occupied=True, stars=1, troop_id=None)}),
            board_slots={HexCoord(0, 1): SlotReading(occupied=True, stars=2, troop_id=None)},
        )
        tracker3.reconcile(obs_2star_plus_unknown)
        self.assertEqual(tracker3.state.bench[1].troop_id, "knight")
        self.assertEqual(tracker3.state.bench[1].stars, 1)
        self.assertEqual(tracker3.state.board[HexCoord(0, 1)].stars, 2)

    def test_multi_unknown_and_multi_arrow_ambiguity_safety_in_passive_reconcile(self) -> None:
        # 1. Two 1* unknowns (board + bench) with 1 upgrade arrow -> must NOT guess ambiguously
        tracker = ShadowStateTracker()
        h_a = HexCoord(0, 2)
        tracker.state.board[h_a] = OwnedUnit("unknown", 1)
        tracker.state.bench[0] = OwnedUnit("unknown", 1)

        obs_ambiguous_units = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=1,
            team_cap=3,
            shop=(
                ShopOffer(0, "knight", 2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1, "bomber", 2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(2, "archer", 2, affordable=True, has_upgrade_arrow=False),
            ),
            bench_slots=_bench_with({0: SlotReading(occupied=True, stars=1, troop_id=None)}),
            board_slots={h_a: SlotReading(occupied=True, stars=1, troop_id=None)},
        )
        tracker.reconcile(obs_ambiguous_units)
        self.assertEqual(tracker.state.board[h_a].troop_id, "unknown")
        self.assertEqual(tracker.state.bench[0].troop_id, "unknown")

        # 2. Two 1* unknowns both on board with 1 upgrade arrow -> must NOT guess
        tracker_two_board = ShadowStateTracker()
        h_b = HexCoord(1, 3)
        tracker_two_board.state.board[h_a] = OwnedUnit("unknown", 1)
        tracker_two_board.state.board[h_b] = OwnedUnit("unknown", 1)
        obs_two_board = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=2,
            team_cap=3,
            shop=obs_ambiguous_units.shop,
            board_slots={
                h_a: SlotReading(occupied=True, stars=1, troop_id=None),
                h_b: SlotReading(occupied=True, stars=1, troop_id=None),
            },
        )
        tracker_two_board.reconcile(obs_two_board)
        self.assertEqual(tracker_two_board.state.board[h_a].troop_id, "unknown")
        self.assertEqual(tracker_two_board.state.board[h_b].troop_id, "unknown")

        # 3. Single 1* unknown with 2 distinct unexplained upgrade arrows -> must NOT guess
        tracker_two_arrows = ShadowStateTracker()
        tracker_two_arrows.state.board[h_a] = OwnedUnit("unknown", 1)
        obs_two_arrows = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=1,
            team_cap=3,
            shop=(
                ShopOffer(0, "knight", 2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1, "bomber", 2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(2, "archer", 2, affordable=True, has_upgrade_arrow=False),
            ),
            board_slots={h_a: SlotReading(occupied=True, stars=1, troop_id=None)},
        )
        tracker_two_arrows.reconcile(obs_two_arrows)
        self.assertEqual(tracker_two_arrows.state.board[h_a].troop_id, "unknown")

        # 4. 2* unknown unit, known troops, and board modifiers are NEVER overwritten
        tracker_guards = ShadowStateTracker()
        tracker_guards.state.board[h_a] = OwnedUnit("unknown", 2)
        tracker_guards.state.board[h_b] = OwnedUnit("archer", 1)
        tracker_guards.state.board[HexCoord(3, 1)] = OwnedUnit("elixir_collector", 1)
        obs_guards = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            team_deployed=2,
            team_cap=4,
            shop=(
                ShopOffer(0, "knight", 2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1, "unknown", 2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(2),
            ),
            board_slots={
                h_a: SlotReading(occupied=True, stars=2, troop_id=None),
                h_b: SlotReading(occupied=True, stars=1, troop_id=None),
                HexCoord(3, 1): SlotReading(occupied=True, stars=1, troop_id="elixir_collector"),
            },
        )
        tracker_guards.reconcile(obs_guards)
        self.assertEqual(tracker_guards.state.board[h_a].troop_id, "unknown")
        self.assertEqual(tracker_guards.state.board[h_a].stars, 2)
        self.assertEqual(tracker_guards.state.board[h_b].troop_id, "archer")
        self.assertIn(HexCoord(3, 1), tracker_guards.board_modifiers)
        self.assertEqual(tracker_guards.board_modifiers[HexCoord(3, 1)].troop_id, "elixir_collector")

    def test_buy_shop_upgrade_arrow_merges_unknown_board_starter_in_place_without_phantom_bench(self) -> None:
        # Video 4 scenario: 1* starter on board as "unknown", 1* bomber on bench[0],
        # buying Knight (has_upgrade_arrow=True) must merge starter to 2* Knight on board
        # without spawning a phantom 1* Knight on bench or corrupting bench[0] Bomber.
        tracker = ShadowStateTracker()
        starter_hex = HexCoord(0, 2)
        tracker.state.board[starter_hex] = OwnedUnit("unknown", 1, item_id="maidens_shield")
        tracker.state.bench[0] = OwnedUnit("bomber", 1)
        tracker.state.merge_elixir_charges = 4

        obs_buy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=3,
            team_deployed=1,
            team_cap=3,
            shop=(
                ShopOffer(0, "knight", 2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1, "archer", 2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(2, "giant", 4, affordable=False, has_upgrade_arrow=False),
            ),
            bench_slots=_bench_with({0: SlotReading(occupied=True, stars=1, troop_id=None)}),
            board_slots={
                starter_hex: SlotReading(occupied=True, stars=1, troop_id=None, has_item=True)
            },
        )

        tracker.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=0), obs_buy)

        self.assertEqual(set(tracker.state.board.keys()), {starter_hex})
        self.assertEqual(tracker.state.board[starter_hex].troop_id, "knight")
        self.assertEqual(tracker.state.board[starter_hex].stars, 2)
        self.assertEqual(tracker.state.board[starter_hex].item_id, "maidens_shield")
        self.assertEqual(tracker.state.bench[0], OwnedUnit("bomber", 1))
        self.assertTrue(all(tracker.state.bench[i] is None for i in range(1, BENCH_SIZE)))
        self.assertEqual(tracker.state.merge_elixir_charges, 3)

    def test_buy_shop_upgrade_arrow_preference_full_bench_and_cascade(self) -> None:
        # 1. Multi-unknown active BUY_SHOP prefers occupied 1* board hex over vacating/2* board hex or bench unknown
        tracker = ShadowStateTracker()
        stale_hex = HexCoord(0, 0)
        live_hex = HexCoord(0, 2)
        tracker.state.board[stale_hex] = OwnedUnit("unknown", 1)
        tracker.state.board[live_hex] = OwnedUnit("unknown", 1, item_id="valkyries_axe")
        tracker.state.bench[0] = OwnedUnit("unknown", 1)

        obs_multi = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            shop=(
                ShopOffer(0, "valkyrie", 3, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
            bench_slots=_bench_with({0: SlotReading(occupied=True, stars=1, troop_id=None)}),
            board_slots={
                stale_hex: SlotReading(occupied=False),
                live_hex: SlotReading(occupied=True, stars=1, troop_id=None, has_item=True),
            },
        )
        tracker.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=0), obs_multi)
        self.assertEqual(tracker.state.board[live_hex], OwnedUnit("valkyrie", 2, item_id="valkyries_axe"))
        self.assertEqual(tracker.state.board[stale_hex], OwnedUnit("unknown", 1))
        self.assertEqual(tracker.state.bench[0], OwnedUnit("unknown", 1))

        # 2. Full 5/5 bench + "unknown" 1* board starter merges directly onto board
        tracker_full = ShadowStateTracker()
        tracker_full.state.board[live_hex] = OwnedUnit("unknown", 1, item_id="pekkas_sword")
        tracker_full.state.bench = [
            OwnedUnit("bomber", 1),
            OwnedUnit("archer", 1),
            OwnedUnit("spear_goblin", 1),
            OwnedUnit("giant", 1),
            OwnedUnit("musketeer", 1),
        ]
        tracker_full.state.merge_elixir_charges = 2
        obs_full = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            shop=(
                ShopOffer(0, "pekka", 3, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
            board_slots={live_hex: SlotReading(occupied=True, stars=1, troop_id=None, has_item=True)},
        )
        tracker_full.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=0), obs_full)
        self.assertEqual(tracker_full.state.board[live_hex], OwnedUnit("pekka", 2, item_id="pekkas_sword"))
        self.assertEqual(
            [u.troop_id for u in tracker_full.state.bench if u is not None],
            ["bomber", "archer", "spear_goblin", "giant", "musketeer"],
        )
        self.assertEqual(tracker_full.state.merge_elixir_charges, 1)

        # 3. Cascade merge (2* knight on board + 1* unknown on bench + BUY_SHOP knight^ -> 3* knight on board, 2 charges used)
        tracker_cascade = ShadowStateTracker()
        tracker_cascade.state.board[live_hex] = OwnedUnit("knight", 2, item_id="maidens_shield")
        tracker_cascade.state.bench[2] = OwnedUnit("unknown", 1)
        tracker_cascade.state.merge_elixir_charges = 5
        obs_cascade = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            shop=(
                ShopOffer(0, "knight", 2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
            bench_slots=_bench_with({2: SlotReading(occupied=True, stars=1, troop_id=None)}),
            board_slots={live_hex: SlotReading(occupied=True, stars=2, troop_id=None, has_item=True)},
        )
        tracker_cascade.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=0), obs_cascade)
        self.assertEqual(
            tracker_cascade.state.board[live_hex],
            OwnedUnit("knight", 3, item_id="maidens_shield"),
        )
        self.assertTrue(all(slot is None for slot in tracker_cascade.state.bench))
        self.assertEqual(tracker_cascade.state.merge_elixir_charges, 3)

    def test_claim_quest_reward_is_clean_noop(self) -> None:
        tracker = ShadowStateTracker()
        tracker.state.round_number = 3
        tracker.state.player_hp = 8
        tracker.state.team_cap = 4
        tracker.state.board[HexCoord(0, 2)] = OwnedUnit("knight", 2, item_id="maidens_shield")
        tracker.state.bench[0] = OwnedUnit("archer", 1)
        tracker.state.inventory_item_id = "ace_emblem"
        tracker.state.chosen_quests = ["steady_income"]
        tracker.state.merge_elixir_charges = 6
        tracker.state.steady_income_rounds = 3

        snapshot_before = copy.deepcopy(tracker.state)
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            quest_claim_ready=True,
            quest_options=(
                QuestOption(0, "team_size", "Team Size"),
                QuestOption(1, "extra_elixir", "Extra Elixir"),
            ),
        )
        returned = tracker.record_action(
            BotAction(ActionKind.CLAIM_QUEST_REWARD, reason="tap glowing quest ring"),
            obs,
        )
        self.assertIs(returned, tracker.state)
        self.assertEqual(tracker.state, snapshot_before)

        tracker.record_action(BotAction(ActionKind.CLAIM_QUEST_REWARD), None)
        self.assertEqual(tracker.state, snapshot_before)

    def test_swaps_and_moves_preserve_known_identity_under_unlabeled_reconcile(self) -> None:
        tracker = ShadowStateTracker()
        h1 = HexCoord(0, 1)
        h2 = HexCoord(2, 3)
        tracker.state.board[h1] = OwnedUnit("knight", 2, item_id="maidens_shield")
        tracker.state.bench[0] = OwnedUnit("bomber", 1)
        tracker.state.bench[1] = OwnedUnit("golden_knight", 1, item_id="dagger")

        # 1. BENCH_TO_BOARD swap on occupied h1 (golden_knight <-> knight)
        tracker.record_action(
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=1, target_hex=h1)
        )
        self.assertEqual(tracker.state.board[h1], OwnedUnit("golden_knight", 1, item_id="dagger"))
        self.assertEqual(tracker.state.bench[1], OwnedUnit("knight", 2, item_id="maidens_shield"))

        # Reconcile multiple frames with troop_id=None and troop_id="unknown"
        for unlabeled_tid in (None, "unknown", None):
            tracker.reconcile(
                ScreenObservation(
                    mode=ScreenMode.DEPLOY,
                    round_number=2,
                    team_deployed=1,
                    team_cap=3,
                    bench_slots=_bench_with(
                        {
                            0: SlotReading(occupied=True, stars=1, troop_id=unlabeled_tid),
                            1: SlotReading(occupied=True, stars=2, troop_id=unlabeled_tid),
                        }
                    ),
                    board_slots={
                        h1: SlotReading(occupied=True, stars=1, troop_id=unlabeled_tid, has_item=True)
                    },
                )
            )
        self.assertEqual(tracker.state.board[h1], OwnedUnit("golden_knight", 1, item_id="dagger"))
        self.assertEqual(tracker.state.bench[0], OwnedUnit("bomber", 1))
        self.assertEqual(tracker.state.bench[1], OwnedUnit("knight", 2, item_id="maidens_shield"))

        # 2. Deploy bench[0] (bomber) to empty h2, then MOVE_ON_BOARD swap h1 <-> h2
        tracker.record_action(
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=h2)
        )
        tracker.record_action(
            BotAction(ActionKind.MOVE_ON_BOARD, source_hex=h1, target_hex=h2)
        )
        for unlabeled_tid in (None, "unknown"):
            tracker.reconcile(
                ScreenObservation(
                    mode=ScreenMode.DEPLOY,
                    round_number=2,
                    team_deployed=2,
                    team_cap=3,
                    bench_slots=_bench_with(
                        {1: SlotReading(occupied=True, stars=2, troop_id=unlabeled_tid)}
                    ),
                    board_slots={
                        h1: SlotReading(occupied=True, stars=1, troop_id=unlabeled_tid),
                        h2: SlotReading(occupied=True, stars=1, troop_id=unlabeled_tid, has_item=True),
                    },
                )
            )
        self.assertEqual(tracker.state.board[h1], OwnedUnit("bomber", 1))
        self.assertEqual(tracker.state.board[h2], OwnedUnit("golden_knight", 1, item_id="dagger"))

        # 3. BOARD_TO_BENCH swap (h2 golden_knight <-> bench[1] knight) + unlabeled reconcile
        tracker.record_action(
            BotAction(ActionKind.BOARD_TO_BENCH, source_hex=h2, bench_slot=1)
        )
        for unlabeled_tid in (None, "unknown"):
            tracker.reconcile(
                ScreenObservation(
                    mode=ScreenMode.DEPLOY,
                    round_number=2,
                    team_deployed=2,
                    team_cap=3,
                    bench_slots=_bench_with(
                        {1: SlotReading(occupied=True, stars=1, troop_id=unlabeled_tid)}
                    ),
                    board_slots={
                        h1: SlotReading(occupied=True, stars=1, troop_id=unlabeled_tid),
                        h2: SlotReading(occupied=True, stars=2, troop_id=unlabeled_tid, has_item=True),
                    },
                )
            )
        self.assertEqual(tracker.state.bench[1], OwnedUnit("golden_knight", 1, item_id="dagger"))
        self.assertEqual(tracker.state.board[h2], OwnedUnit("knight", 2, item_id="maidens_shield"))

        # 4. Passive 2-frame board -> bench transfer preserves known troop_id and item_id
        obs_passive_board_to_bench = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=1,
            team_cap=3,
            bench_slots=_bench_with(
                {
                    0: SlotReading(occupied=True, stars=2, troop_id=None),
                    1: SlotReading(occupied=True, stars=1, troop_id=None),
                }
            ),
            board_slots={
                h1: SlotReading(occupied=True, stars=1, troop_id=None),
                h2: SlotReading(occupied=False),
            },
        )
        tracker.reconcile(obs_passive_board_to_bench)
        tracker.reconcile(obs_passive_board_to_bench)
        self.assertNotIn(h2, tracker.state.board)
        self.assertEqual(tracker.state.bench[0], OwnedUnit("knight", 2, item_id="maidens_shield"))


if __name__ == "__main__":
    unittest.main()
