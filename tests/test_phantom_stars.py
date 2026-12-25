"""Regression tests for phantom 3*/4* tracking, sustained downgrade recovery,
and vision-confirmed stars in Dagger carrier selection & troop pool maps."""

from __future__ import annotations

import unittest

from contracts import (
    ActionKind,
    BotAction,
    HexCoord,
    MatchShadowState,
    OwnedUnit,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
from mt_brain import RoyaleKingBrain
from mt_state import ShadowStateTracker


def _bench_readings(
    mapping: dict[int, SlotReading] | None = None,
) -> tuple[SlotReading, ...]:
    mapping = mapping or {}
    return tuple(mapping.get(i, SlotReading(occupied=False)) for i in range(5))


class TestPhantomStarsSession000002(unittest.TestCase):
    """Reconstructs two recorded cases."""

    def test_m1_r4_battle_bench_knight_spike_blocked_and_dagger_stays_on_dart_goblin(
        self,
    ) -> None:
        # Reproduce a recorded round (mono_ts 244848-244881):
        # dart_goblin 2* holds Dagger at (3, 4); knight 1* sits on bench[0].
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        tracker.state.round_number = 4
        tracker.state.team_cap = 5
        h_dg = HexCoord(3, 4)
        h_kn = HexCoord(0, 3)
        h_sg = HexCoord(0, 1)
        tracker.state.board = {
            h_dg: OwnedUnit("dart_goblin", 2, item_id="dagger"),
            h_sg: OwnedUnit("stab_goblin", 2),
        }
        tracker.state.bench[0] = OwnedUnit("knight", 1)

        # Confirm baseline in R4 DEPLOY
        obs_r4_deploy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=12,
            team_deployed=2,
            team_cap=5,
            bench_slots=_bench_readings({0: SlotReading(True, 1, "knight")}),
            board_slots={
                h_dg: SlotReading(True, 2, "dart_goblin", has_item=True),
                h_sg: SlotReading(True, 2, "stab_goblin"),
            },
        )
        tracker.reconcile(obs_r4_deploy)
        self.assertEqual(tracker.state.bench[0].stars, 1)

        # R4 BATTLE: noisy 4* spikes on bench[0] (including force=True and bench_full_banner=True)
        obs_r4_battle_spike = ScreenObservation(
            mode=ScreenMode.BATTLE,
            round_number=4,
            bench_full_banner=True,
            bench_slots=_bench_readings({0: SlotReading(True, 4, "knight")}),
            board_slots={},
        )
        for step in range(5):
            tracker.reconcile(obs_r4_battle_spike, force=(step == 0))
            self.assertEqual(
                tracker.state.bench[0].stars,
                1,
                "Bench unit stars must NEVER change from vision readings during BATTLE",
            )

        # R5 DEPLOY: deploy knight bench[0] -> (0, 3), then observe 24 frames of knight 1*
        tracker.state.round_number = 5
        tracker.state.team_cap = 6
        tracker.record_action(
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=h_kn)
        )
        self.assertEqual(tracker.state.board[h_kn].stars, 1)

        obs_r5 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=20,
            elixir=4,
            team_deployed=3,
            team_cap=6,
            bench_slots=_bench_readings(),
            board_slots={
                h_kn: SlotReading(True, 1, "knight"),
                h_dg: SlotReading(True, 2, "dart_goblin", has_item=True),
                h_sg: SlotReading(True, 2, "stab_goblin"),
            },
        )
        brain = RoyaleKingBrain()
        for _ in range(24):
            tracker.reconcile(obs_r5)
            self.assertEqual(tracker.state.board[h_kn].stars, 1)
        # Dagger must stay on dart_goblin 2* and NEVER move to knight 1*!
        reequip = brain._maybe_reequip_item(obs_r5, tracker.state)
        self.assertIsNone(reequip)

    def test_m1_brain_defense_and_tracker_recovery_if_phantom_4star_knight_present(
        self,
    ) -> None:
        # Defense-in-depth: even if state starts with a phantom knight 4* while live R5 DEPLOY
        # vision shows knight 1*, brain must NOT re-equip Dagger onto knight and must NOT
        # count knight as 4* (8 copies / pool_blocked) in _compute_pool_maps; and tracker
        # recovers knight 4* -> 1* cleanly after 6 consecutive DEPLOY readings.
        h_kn = HexCoord(0, 3)
        h_dg = HexCoord(3, 4)
        h_sg = HexCoord(0, 1)

        tracker = ShadowStateTracker(ruler="dagger_duchess")
        tracker.state.round_number = 5
        tracker.state.team_cap = 6
        tracker.state.board = {
            h_kn: OwnedUnit("knight", 4),
            h_dg: OwnedUnit("dart_goblin", 2, item_id="dagger"),
            h_sg: OwnedUnit("stab_goblin", 2),
        }
        obs_r5 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=20,
            elixir=4,
            team_deployed=3,
            team_cap=6,
            board_slots={
                h_kn: SlotReading(True, 1, "knight"),
                h_dg: SlotReading(True, 2, "dart_goblin", has_item=True),
                h_sg: SlotReading(True, 2, "stab_goblin"),
            },
        )
        brain = RoyaleKingBrain()

        # Even BEFORE tracker downgrade completes (frame 0..5), brain rejects phantom 4* knight!
        self.assertIsNone(brain._maybe_reequip_item(obs_r5, tracker.state))
        owned_obs, max_st_obs, _ = brain._compute_pool_maps(tracker.state, obs=obs_r5)
        self.assertEqual(owned_obs["knight"], 1)
        self.assertEqual(max_st_obs["knight"], 1)

        # Frame 1..5 of DEPLOY: tracker records vision contradiction -> even _compute_pool_maps(state)
        # without obs avoids phantom 4* pool exhaustion; tracker downgrades at frame 6.
        for f in range(1, 6):
            tracker.reconcile(obs_r5)
            self.assertEqual(tracker.state.board[h_kn].stars, 4, f"Too early at frame {f}")
            owned_no_obs, max_no_obs, _ = brain._compute_pool_maps(tracker.state)
            self.assertEqual(owned_no_obs["knight"], 1)
            self.assertEqual(max_no_obs["knight"], 1)
            self.assertIsNone(brain._maybe_reequip_item(obs_r5, tracker.state))

        # Frame 6..24: sustained downgrade commits knight 4* -> 1* and stays 1*!
        for _ in range(19):
            tracker.reconcile(obs_r5)
            self.assertEqual(tracker.state.board[h_kn].stars, 1)

        # Equipping a fresh Dagger from inventory also chooses dart_goblin 2*, not phantom knight 4*
        raw_state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=5,
            team_cap=6,
            inventory_item_id="dagger",
            board={
                h_kn: OwnedUnit("knight", 4),
                h_dg: OwnedUnit("dart_goblin", 2),
                h_sg: OwnedUnit("stab_goblin", 2),
            },
        )
        obs_inv = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=20,
            has_inventory_item=True,
            inventory_item_id="dagger",
            board_slots={
                h_kn: SlotReading(True, 1, "knight"),
                h_dg: SlotReading(True, 2, "dart_goblin"),
                h_sg: SlotReading(True, 2, "stab_goblin"),
            },
        )
        eq = brain._equip_inventory_item(obs_inv, raw_state)
        self.assertIsNotNone(eq)
        self.assertEqual(eq.target_hex, h_dg)

    def test_m0_stab_goblin_single_frame_4star_spike_rejected_and_dagger_protected(
        self,
    ) -> None:
        # Reproduce a recorded round: stab_goblin 3* at (1,4) sees a single noisy 4* reading
        # while shop has an unchanged 2-cost offer (must not leak via L3662 OR passive purchase).
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        tracker.state.round_number = 5
        tracker.state.team_cap = 6
        h_sg = HexCoord(1, 4)
        h_ar = HexCoord(3, 4)
        h_dg = HexCoord(3, 2)
        tracker.state.board = {
            h_sg: OwnedUnit("stab_goblin", 3),
            h_ar: OwnedUnit("archer", 2, item_id="dagger"),
            h_dg: OwnedUnit("dart_goblin", 2),
        }
        shop = (
            ShopOffer(0, "bomber", 2, True, False),
            ShopOffer(1, "pekka", 3, False, False),
            ShopOffer(2, "witch", 4, False, False),
        )
        obs_base = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=18,
            elixir=2,
            team_deployed=3,
            team_cap=6,
            shop=shop,
            board_slots={
                h_sg: SlotReading(True, 3, "stab_goblin"),
                h_ar: SlotReading(True, 2, "archer", has_item=True),
                h_dg: SlotReading(True, 2, "dart_goblin"),
            },
        )
        tracker.reconcile(obs_base)
        self.assertEqual(tracker.state.board[h_sg].stars, 3)

        # Single-frame unlabeled 4* spike AND 2-frame labeled 4* spike must NOT promote 3* -> 4*
        obs_spike_unlabeled = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=16,
            elixir=2,
            team_deployed=3,
            team_cap=6,
            shop=shop,
            board_slots={
                h_sg: SlotReading(True, 4, None),
                h_ar: SlotReading(True, 2, "archer", has_item=True),
                h_dg: SlotReading(True, 2, "dart_goblin"),
            },
        )
        tracker.reconcile(obs_spike_unlabeled, force=True)
        self.assertEqual(tracker.state.board[h_sg].stars, 3)

        obs_spike_labeled = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=15,
            elixir=2,
            team_deployed=3,
            team_cap=6,
            shop=shop,
            board_slots={
                h_sg: SlotReading(True, 4, "stab_goblin"),
                h_ar: SlotReading(True, 2, "archer", has_item=True),
                h_dg: SlotReading(True, 2, "dart_goblin"),
            },
        )
        tracker.reconcile(obs_spike_labeled, force=True)
        tracker.reconcile(obs_spike_labeled)
        self.assertEqual(tracker.state.board[h_sg].stars, 3)

        # Vision returns to 2* / 3* -> streak resets, stays 3*
        obs_r6 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            time_left=20,
            elixir=6,
            team_deployed=3,
            team_cap=6,
            board_slots={
                h_sg: SlotReading(True, 2, "stab_goblin"),
                h_ar: SlotReading(True, 2, "archer", has_item=True),
                h_dg: SlotReading(True, 2, "dart_goblin"),
            },
        )
        tracker.reconcile(obs_r6)
        self.assertEqual(tracker.state.board[h_sg].stars, 3)

        # Defense-in-depth: even if stab_goblin had phantom 4* while vision shows 2*,
        # brain must NOT apply the -1.25 two-tier penalty to archer 2* or mark stab_goblin max_stars=4!
        phantom_state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=6,
            team_cap=6,
            board={
                h_sg: OwnedUnit("stab_goblin", 4),
                h_ar: OwnedUnit("archer", 2, item_id="dagger"),
                h_dg: OwnedUnit("dart_goblin", 2),
            },
        )
        brain = RoyaleKingBrain()
        owned, max_st, opp = brain._compute_pool_maps(phantom_state, obs=obs_r6)
        self.assertEqual(max_st["stab_goblin"], 2)
        self.assertEqual(owned["stab_goblin"], 2)
        rem, needed, _ = brain._remaining_pool_and_needed("stab_goblin", owned, max_st, opp)
        self.assertGreater(rem, 0)
        self.assertLess(needed, 99)

        # Dagger carrier score for archer 2* must NOT suffer the -1.25 two-tier penalty from phantom 4* stab_goblin
        key = brain._dagger_carrier_key(phantom_state, strip_hex=h_ar, obs=obs_r6)
        ar_score = key((h_ar, phantom_state.board[h_ar]))
        sg_score = key((h_sg, phantom_state.board[h_sg]))
        self.assertEqual(sg_score[1], 2)
        self.assertGreater(ar_score[0], sg_score[0])


class TestPhantomStarsSession000002(unittest.TestCase):
    """Reconstructs recorded phantom cases:
    goblin_machine 3* vs 1*x12, valkyrie 3* vs 1*x5, firecracker 3* vs 2*x7."""

    def test_goblin_machine_3star_vs_1star_x12_recovers_and_pool_not_exhausted(
        self,
    ) -> None:
        h_gm = HexCoord(0, 2)
        # 1. Single-frame jump 1* -> 3* is rejected
        tr_jump = ShadowStateTracker(ruler="dagger_duchess")
        tr_jump.state.round_number = 5
        tr_jump.state.team_cap = 5
        tr_jump.state.board[h_gm] = OwnedUnit("goblin_machine", 1)
        tr_jump.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=5,
                team_deployed=1,
                team_cap=5,
                board_slots={h_gm: SlotReading(True, 3, "goblin_machine")},
            ),
            force=True,
        )
        self.assertEqual(tr_jump.state.board[h_gm].stars, 1)

        # 2. Stuck phantom 3* goblin_machine (cost 4, pool capacity=4!) vs 12 frames of 1*:
        #    Pool map must NOT falsely exhaust all 4/4 copies even during frames 1..5,
        #    and tracker downgrades 3* -> 1* at frame 6.
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        tracker.state.round_number = 5
        tracker.state.team_cap = 5
        tracker.state.board[h_gm] = OwnedUnit("goblin_machine", 3)
        obs_1s = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            team_deployed=1,
            team_cap=5,
            board_slots={h_gm: SlotReading(True, 1, "goblin_machine")},
        )
        brain = RoyaleKingBrain()
        for step in range(1, 13):
            tracker.reconcile(obs_1s)
            owned, max_st, opp = brain._compute_pool_maps(tracker.state)
            rem, needed, _ = brain._remaining_pool_and_needed(
                "goblin_machine", owned, max_st, opp
            )
            self.assertEqual(owned["goblin_machine"], 1, f"step={step}")
            self.assertEqual(max_st["goblin_machine"], 1, f"step={step}")
            self.assertEqual(rem, 3, f"goblin_machine pool falsely exhausted at step={step}")
            self.assertEqual(needed, 1, f"step={step}")
            if step < 6:
                self.assertEqual(tracker.state.board[h_gm].stars, 3)
            else:
                self.assertEqual(tracker.state.board[h_gm].stars, 1)

    def test_valkyrie_3star_vs_1star_x5_pool_safe_and_downgrades_on_frame_6(
        self,
    ) -> None:
        h_vk = HexCoord(0, 3)
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        tracker.state.round_number = 8
        tracker.state.team_cap = 6
        tracker.state.board[h_vk] = OwnedUnit("valkyrie", 3)
        obs_1s = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=8,
            team_deployed=1,
            team_cap=6,
            board_slots={h_vk: SlotReading(True, 1, "valkyrie")},
        )
        brain = RoyaleKingBrain()
        for step in range(1, 6):
            tracker.reconcile(obs_1s)
            self.assertEqual(tracker.state.board[h_vk].stars, 3)
            owned, max_st, opp = brain._compute_pool_maps(tracker.state)
            self.assertEqual(owned["valkyrie"], 1, f"step={step}")
            self.assertEqual(max_st["valkyrie"], 1, f"step={step}")
            rem, _, _ = brain._remaining_pool_and_needed("valkyrie", owned, max_st, opp)
            # 3-cost valkyrie has 6 pool copies; phantom 3* would leave 2 instead of 5.
            self.assertEqual(rem, 5)
            key = brain._dagger_carrier_key(tracker.state, obs=obs_1s)
            self.assertEqual(key((h_vk, tracker.state.board[h_vk]))[1], 1)

        # 6th consecutive DEPLOY frame completes downgrade to 1*
        tracker.reconcile(obs_1s)
        self.assertEqual(tracker.state.board[h_vk].stars, 1)

    def test_firecracker_3star_vs_2star_x7_recovers_at_frame_6_and_pool_accurate(
        self,
    ) -> None:
        h_fc = HexCoord(3, 2)
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        tracker.state.round_number = 3
        tracker.state.team_cap = 4
        tracker.state.board[h_fc] = OwnedUnit("firecracker", 3, item_id="dagger")
        obs_2s = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            team_deployed=1,
            team_cap=4,
            board_slots={h_fc: SlotReading(True, 2, "firecracker", has_item=True)},
        )
        brain = RoyaleKingBrain()
        for step in range(1, 8):
            tracker.reconcile(obs_2s)
            owned, max_st, _ = brain._compute_pool_maps(tracker.state)
            self.assertEqual(owned["firecracker"], 2, f"step={step}")
            self.assertEqual(max_st["firecracker"], 2, f"step={step}")
            if step < 6:
                self.assertEqual(tracker.state.board[h_fc].stars, 3)
            else:
                self.assertEqual(tracker.state.board[h_fc].stars, 2)


class TestPhantomStarsControls(unittest.TestCase):
    """Control tests ensuring genuine merges, valid 3-frame vision upgrades,
    transient flicker immunity, and synthetic/env compatibility all work."""

    def test_genuine_buy_shop_cascade_merge_2star_to_3star_is_immediate(self) -> None:
        h_kn = HexCoord(0, 1)
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        tracker.state.round_number = 4
        tracker.state.team_cap = 4
        tracker.state.board[h_kn] = OwnedUnit("knight", 2)
        tracker.state.bench[0] = OwnedUnit("knight", 1)

        obs_pre = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            elixir=4,
            team_deployed=1,
            team_cap=4,
            bench_slots=_bench_readings({0: SlotReading(True, 1, "knight")}),
            board_slots={h_kn: SlotReading(True, 2, "knight")},
            shop=(
                ShopOffer(0, "knight", 2, True, True),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        tracker.reconcile(obs_pre)
        tracker.record_action(BotAction(ActionKind.BUY_SHOP, shop_slot=0), obs_pre)

        # Cascade 1*+1* -> 2*, 2*+2* -> 3* is instant!
        self.assertEqual(tracker.state.board[h_kn].stars, 3)
        self.assertIsNone(tracker.state.bench[0])

        # Pool map immediately sees 3* (4 copies) without waiting for next frame
        brain = RoyaleKingBrain()
        owned, max_st, _ = brain._compute_pool_maps(tracker.state)
        self.assertEqual(owned["knight"], 4)
        self.assertEqual(max_st["knight"], 3)

        # Confirm via DEPLOY vision, then verify 1-2 noisy lower-star frames do NOT downgrade
        # and do NOT degrade confirmed stars in pool map or dagger scoring!
        obs_confirm = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            team_deployed=1,
            team_cap=4,
            board_slots={h_kn: SlotReading(True, 3, "knight")},
        )
        tracker.reconcile(obs_confirm)
        obs_flicker = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            team_deployed=1,
            team_cap=4,
            board_slots={h_kn: SlotReading(True, 1, "knight")},
        )
        for _ in range(2):
            tracker.reconcile(obs_flicker)
            self.assertEqual(tracker.state.board[h_kn].stars, 3)
            owned_f, max_f, _ = brain._compute_pool_maps(tracker.state, obs=obs_flicker)
            self.assertEqual(owned_f["knight"], 4)
            self.assertEqual(max_f["knight"], 3)

    def test_three_consecutive_deploy_readings_commit_genuine_3star_and_4star_upgrade(
        self,
    ) -> None:
        h_dp = HexCoord(0, 1)
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        tracker.state.round_number = 5
        tracker.state.team_cap = 5
        tracker.state.board[h_dp] = OwnedUnit("dark_prince", 2)
        tracker.state.bench[1] = OwnedUnit("archer", 2)

        obs_up3 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            team_deployed=1,
            team_cap=5,
            bench_slots=_bench_readings({1: SlotReading(True, 3, "archer")}),
            board_slots={h_dp: SlotReading(True, 3, "dark_prince")},
        )
        # Frames 1 & 2 (even with force=True) do NOT commit yet
        tracker.reconcile(obs_up3, force=True)
        self.assertEqual(tracker.state.board[h_dp].stars, 2)
        self.assertEqual(tracker.state.bench[1].stars, 2)
        tracker.reconcile(obs_up3)
        self.assertEqual(tracker.state.board[h_dp].stars, 2)
        self.assertEqual(tracker.state.bench[1].stars, 2)
        # Frame 3 commits both genuine 3* upgrades!
        tracker.reconcile(obs_up3)
        self.assertEqual(tracker.state.board[h_dp].stars, 3)
        self.assertEqual(tracker.state.bench[1].stars, 3)

        # Genuine 3* -> 4* (e.g. Mini P.E.K.K.A pancake) also requires 3 consecutive DEPLOY frames
        obs_up4 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            team_deployed=1,
            team_cap=5,
            bench_slots=_bench_readings({1: SlotReading(True, 3, "archer")}),
            board_slots={h_dp: SlotReading(True, 4, "dark_prince")},
        )
        tracker.reconcile(obs_up4)
        tracker.reconcile(obs_up4)
        self.assertEqual(tracker.state.board[h_dp].stars, 3)
        tracker.reconcile(obs_up4)
        self.assertEqual(tracker.state.board[h_dp].stars, 4)

    def test_transient_noise_and_unlabeled_occlusion_never_downgrade_genuine_high_stars(
        self,
    ) -> None:
        h_dp = HexCoord(0, 1)
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        tracker.state.round_number = 6
        tracker.state.team_cap = 5
        tracker.state.board[h_dp] = OwnedUnit("dark_prince", 4)
        tracker.state.bench[0] = OwnedUnit("archer", 3)

        # Confirm both units first
        obs_ok = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            team_deployed=1,
            team_cap=5,
            bench_slots=_bench_readings({0: SlotReading(True, 3, "archer")}),
            board_slots={h_dp: SlotReading(True, 4, "dark_prince")},
        )
        tracker.reconcile(obs_ok)

        # 1-2 noisy lower-star frames with matching ID must NOT downgrade
        obs_noise = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            team_deployed=1,
            team_cap=5,
            bench_slots=_bench_readings({0: SlotReading(True, 1, "archer")}),
            board_slots={h_dp: SlotReading(True, 1, "dark_prince")},
        )
        for _ in range(2):
            tracker.reconcile(obs_noise, force=True)
            self.assertEqual(tracker.state.board[h_dp].stars, 4)
            self.assertEqual(tracker.state.bench[0].stars, 3)

        # 15 unlabeled (troop_id=None) 1* occlusion frames must NEVER downgrade 4* or 3*!
        obs_unlabeled = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            team_deployed=1,
            team_cap=5,
            bench_slots=_bench_readings({0: SlotReading(True, 1, None)}),
            board_slots={h_dp: SlotReading(True, 1, None)},
        )
        for step in range(15):
            tracker.reconcile(obs_unlabeled, force=(step % 2 == 0))
            self.assertEqual(tracker.state.board[h_dp].stars, 4)
            self.assertEqual(tracker.state.bench[0].stars, 3)

        # 15 BATTLE frames showing bench archer 1* must NEVER downgrade bench archer 3*
        obs_battle = ScreenObservation(
            mode=ScreenMode.BATTLE,
            round_number=6,
            bench_slots=_bench_readings({0: SlotReading(True, 1, "archer")}),
            board_slots={},
        )
        for _ in range(15):
            tracker.reconcile(obs_battle)
            self.assertEqual(tracker.state.bench[0].stars, 3)

    def test_bench_sustained_6_frame_downgrade_recovery(self) -> None:
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        tracker.state.round_number = 5
        tracker.state.team_cap = 5
        tracker.state.bench[0] = OwnedUnit("knight", 4)

        obs_deploy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            team_deployed=0,
            team_cap=5,
            bench_slots=_bench_readings({0: SlotReading(True, 1, "knight")}),
            board_slots={},
        )
        for step in range(1, 6):
            tracker.reconcile(obs_deploy, force=(step == 1))
            self.assertEqual(tracker.state.bench[0].stars, 4)
        tracker.reconcile(obs_deploy)
        self.assertEqual(tracker.state.bench[0].stars, 1)

    def test_backward_compat_synthetic_state_without_obs_and_matching_obs(self) -> None:
        # Synthetic MatchShadowState with obs=None or empty board_slots or matching FourPlayerLobbyEnv obs
        brain = RoyaleKingBrain()
        st = MatchShadowState(
            ruler="dagger_duchess",
            round_number=5,
            team_cap=4,
            board={
                HexCoord(0, 1): OwnedUnit("knight", 1, item_id="dagger"),
                HexCoord(3, 2): OwnedUnit("dart_goblin", 3),
            },
        )
        # 1. obs=None / empty board_slots: trusts state.board stars (3*)
        owned, max_st, _ = brain._compute_pool_maps(st)
        self.assertEqual(owned["dart_goblin"], 4)
        self.assertEqual(max_st["dart_goblin"], 3)
        act_empty = brain._maybe_reequip_item(
            ScreenObservation(mode=ScreenMode.DEPLOY, round_number=5, time_left=15), st
        )
        self.assertIsNotNone(act_empty)
        self.assertEqual(act_empty.kind, ActionKind.UNEQUIP_ITEM)

        # 2. Matching synthetic obs (as produced by FourPlayerLobbyEnv): also moves Dagger to real 3*
        brain2 = RoyaleKingBrain()
        obs_match = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=15,
            board_slots={
                HexCoord(0, 1): SlotReading(True, 1, "knight", has_item=True),
                HexCoord(3, 2): SlotReading(True, 3, "dart_goblin"),
            },
        )
        act_match = brain2._maybe_reequip_item(obs_match, st)
        self.assertIsNotNone(act_match)
        self.assertEqual(act_match.kind, ActionKind.UNEQUIP_ITEM)


if __name__ == "__main__":
    unittest.main()
