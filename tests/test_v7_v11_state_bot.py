"""Targeted regression tests for V7-V11 ShadowStateTracker & MergeTacticsBot fixes."""

from __future__ import annotations

import unittest
from unittest.mock import Mock

import numpy as np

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
from mt_bot import MergeTacticsBot
from mt_brain import RoyaleKingBrain
from mt_layout import DEFAULT_LAYOUT
from mt_state import ShadowStateTracker


class _FakeClock:
    def __init__(self, t0: float = 100.0) -> None:
        self.t = t0

    def now(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt

    def sleep(self, dt: float) -> None:
        self.t += dt


class _FakeWindow:
    def __init__(self) -> None:
        self.taps: list[tuple[float, float]] = []
        self.drags: list[tuple[float, float, float, float]] = []
        self.stop_keys: tuple[int, ...] = ()
        self._blank = np.zeros((1094, 608, 3), dtype=np.uint8)

    def key_down(self, _code: int) -> bool:
        return False

    def capture(self) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        return self._blank, (0, 0, 608, 1094)

    def tap(self, _bounds: tuple[int, int, int, int], pt: tuple[float, float]) -> None:
        self.taps.append(pt)

    def drag(
        self,
        _bounds: tuple[int, int, int, int],
        src: tuple[float, float],
        dst: tuple[float, float],
    ) -> None:
        self.drags.append((src[0], src[1], dst[0], dst[1]))


class _ScriptedReader:
    def __init__(self, observations: list[ScreenObservation]) -> None:
        self._obs = list(observations)
        self._idx = 0

    def read(self, _frame: np.ndarray) -> ScreenObservation:
        obs = self._obs[min(self._idx, len(self._obs) - 1)]
        if self._idx < len(self._obs) - 1:
            self._idx += 1
        return obs


def _bench_readings(mapping: dict[int, SlotReading]) -> tuple[SlotReading, ...]:
    return tuple(mapping.get(i, SlotReading()) for i in range(BENCH_SIZE))


class TestFix1RoundSpikeAndMatchResetGuards(unittest.TestCase):
    """Fix 1: Reject OCR round spikes (1->11, 3->13, 4->14) & false mid-match resets."""

    def test_round1_to_11_to_1_ocr_spike_never_triggers_false_reset(self) -> None:
        tracker = ShadowStateTracker()
        r1_board = {HexCoord(0, 2): SlotReading(True, 1, "knight")}
        r1_bench = _bench_readings({0: SlotReading(True, 1, "archer")})

        obs_r1 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            player_hp=10,
            team_deployed=1,
            team_cap=2,
            bench_slots=r1_bench,
            board_slots=r1_board,
        )
        tracker.reconcile(obs_r1)
        tracker.reconcile(obs_r1)
        self.assertEqual(tracker.match_generation, 0)
        self.assertEqual(tracker.state.round_number, 1)
        self.assertIn(HexCoord(0, 2), tracker.state.board)
        self.assertIsNotNone(tracker.state.bench[0])

        # 1-2 frame OCR digit-doubling spike: round_number=11 during Round 1
        for cap_val in (2, None):
            spike_11 = ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=11,
                player_hp=10,
                team_deployed=1,
                team_cap=cap_val,
                bench_slots=r1_bench,
                board_slots=r1_board,
            )
            tracker.reconcile(spike_11)
            tracker.reconcile(spike_11)
            self.assertEqual(tracker.state.round_number, 1)
            self.assertEqual(tracker.match_generation, 0)

        # Returning to round_number=1 on next frame MUST NOT wipe board & bench memory
        tracker.reconcile(obs_r1)
        self.assertEqual(tracker.match_generation, 0)
        self.assertEqual(tracker.state.round_number, 1)
        self.assertEqual(tracker.state.board[HexCoord(0, 2)].troop_id, "knight")
        self.assertEqual(tracker.state.bench[0].troop_id, "archer")

    def test_mid_match_round_spikes_3_to_13_and_4_to_14_rejected_unless_6frame_confirmed_with_cap(
        self,
    ) -> None:
        tracker = ShadowStateTracker()
        tracker.reconcile(
            ScreenObservation(mode=ScreenMode.DEPLOY, round_number=1, player_hp=10, team_cap=2)
        )
        tracker.reconcile(
            ScreenObservation(mode=ScreenMode.DEPLOY, round_number=3, player_hp=8, team_cap=4)
        )
        self.assertEqual(tracker.state.round_number, 3)

        # Impossible 3 -> 13 spike rejected even across multiple frames or force=True
        for _ in range(3):
            tracker.reconcile(
                ScreenObservation(mode=ScreenMode.DEPLOY, round_number=13, player_hp=8, team_cap=4)
            )
        tracker.reconcile(
            ScreenObservation(mode=ScreenMode.DEPLOY, round_number=13, player_hp=8, team_cap=4),
            force=True,
        )
        self.assertEqual(tracker.state.round_number, 3)

        # Normal progression 3 -> 4 succeeds immediately, 4 -> 14 spike rejected
        tracker.reconcile(
            ScreenObservation(mode=ScreenMode.DEPLOY, round_number=4, player_hp=6, team_cap=5)
        )
        self.assertEqual(tracker.state.round_number, 4)
        for _ in range(3):
            tracker.reconcile(
                ScreenObservation(mode=ScreenMode.DEPLOY, round_number=14, player_hp=6, team_cap=5)
            )
        self.assertEqual(tracker.state.round_number, 4)

        # +3 jump (1 -> 4) WITH matching team_cap >= round_number requires >= 6 consistent frames
        t_confirm = ShadowStateTracker()
        t_confirm.reconcile(
            ScreenObservation(mode=ScreenMode.DEPLOY, round_number=1, player_hp=10, team_cap=2)
        )
        obs_jump_r4 = ScreenObservation(
            mode=ScreenMode.DEPLOY, round_number=4, player_hp=7, team_cap=5
        )
        for _ in range(5):
            t_confirm.reconcile(obs_jump_r4)
            self.assertEqual(t_confirm.state.round_number, 1)
        t_confirm.reconcile(obs_jump_r4)
        self.assertEqual(t_confirm.state.round_number, 4)

    def test_uncorroborated_spike_and_missing_cap_hp_r1_never_reset_while_real_multimatch_resets(
        self,
    ) -> None:
        # 1. Uncorroborated impossible state.round_number=11 during Round 1 heals without resetting
        t_spike = ShadowStateTracker()
        t_spike.state.board[HexCoord(0, 1)] = OwnedUnit("knight", 1)
        t_spike.state.bench[0] = OwnedUnit("bomber", 1)
        t_spike.state.round_number = 11  # uncorroborated spike (_max_confirmed_round == 1)
        t_spike.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=1,
                player_hp=10,
                team_cap=2,
                team_deployed=1,
                bench_slots=_bench_readings({0: SlotReading(True, 1, "bomber")}),
                board_slots={HexCoord(0, 1): SlotReading(True, 1, "knight")},
            )
        )
        self.assertEqual(t_spike.match_generation, 0)
        self.assertEqual(t_spike.state.round_number, 1)
        self.assertIn(HexCoord(0, 1), t_spike.state.board)
        self.assertIsNotNone(t_spike.state.bench[0])

        # 2. round_number=1 with team_cap=None and player_hp=None right after Round 1 never resets
        t_r2 = ShadowStateTracker()
        t_r2.reconcile(
            ScreenObservation(mode=ScreenMode.DEPLOY, round_number=1, player_hp=10, team_cap=2)
        )
        t_r2.state.board[HexCoord(0, 2)] = OwnedUnit("valkyrie", 1)
        t_r2.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=2,
                player_hp=9,
                team_cap=3,
                team_deployed=1,
                board_slots={HexCoord(0, 2): SlotReading(True, 1, "valkyrie")},
            )
        )
        self.assertEqual(t_r2.state.round_number, 2)
        noisy_r1_no_hud = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            team_cap=None,
            player_hp=None,
            team_deployed=1,
            board_slots={HexCoord(0, 2): SlotReading(True, 1, "valkyrie")},
        )
        for _ in range(4):
            t_r2.reconcile(noisy_r1_no_hud)
        t_r2.reconcile(noisy_r1_no_hud, force=True)
        self.assertEqual(t_r2.match_generation, 0)
        self.assertEqual(t_r2.state.round_number, 2)
        self.assertIn(HexCoord(0, 2), t_r2.state.board)

        # 3. Genuine multi-match transition: Round 4 / HP 3 / cap 5 -> Round 1 / HP 10 / cap 2 resets cleanly
        t_r2.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=4,
                player_hp=3,
                team_cap=5,
                team_deployed=1,
                board_slots={HexCoord(0, 2): SlotReading(True, 1, "valkyrie")},
            )
        )
        t_r2.state.chosen_quests.append("steady_income")
        t_r2.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=1,
                player_hp=10,
                team_cap=2,
                team_deployed=0,
                board_slots={},
            )
        )
        self.assertEqual(t_r2.match_generation, 1)
        self.assertEqual(t_r2.state.round_number, 1)
        self.assertEqual(t_r2.state.player_hp, 10)
        self.assertEqual(t_r2.state.team_cap, 2)
        self.assertEqual(t_r2.state.board, {})
        self.assertEqual(t_r2.state.chosen_quests, [])


class TestFix2TeamDeployedBadgeAndBenchFullBanner(unittest.TestCase):
    """Fix 2: Protect occluded board units via team_deployed badge & sync bench_full_banner."""

    def test_team_deployed_badge_protects_occluded_board_unit_for_5_frames_then_releases_at_6(
        self,
    ) -> None:
        tracker = ShadowStateTracker()
        coords = [
            HexCoord(0, 1),
            HexCoord(0, 2),
            HexCoord(0, 3),
            HexCoord(3, 1),
            HexCoord(3, 2),
        ]
        troops = ["knight", "giant", "valkyrie", "archer", "musketeer"]
        for c, tid in zip(coords, troops):
            tracker.state.board[c] = OwnedUnit(tid, 2)
        tracker.state.round_number = 4
        tracker.state.team_cap = 5

        # Vision misses HexCoord(0, 2)'s HP bar due to drag/icon occlusion while HUD says 5/5
        partial_slots = {
            c: SlotReading(True, 2, tid)
            for c, tid in zip(coords, troops)
            if c != HexCoord(0, 2)
        }
        obs_occluded = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            team_deployed=5,
            team_cap=5,
            board_slots=partial_slots,
        )
        for frame_i in range(5):
            tracker.reconcile(obs_occluded)
            self.assertIn(
                HexCoord(0, 2),
                tracker.state.board,
                f"Deleted occluded unit prematurely at frame {frame_i + 1}",
            )
            self.assertEqual(len(tracker.state.board), 5)

        # 6th consecutive frame finally removes the unit
        tracker.reconcile(obs_occluded)
        self.assertNotIn(HexCoord(0, 2), tracker.state.board)
        self.assertEqual(len(tracker.state.board), 4)

    def test_normal_2frame_board_delete_kept_when_deployed_matches_or_moved_to_new_hex(
        self,
    ) -> None:
        # Case A: BOARD_TO_BENCH / sell reduced team_deployed to 4 == len(obs.board_slots) -> 2 frames
        tracker = ShadowStateTracker()
        h1, h2 = HexCoord(0, 1), HexCoord(0, 2)
        tracker.state.board = {h1: OwnedUnit("knight", 1), h2: OwnedUnit("valkyrie", 1)}
        obs_dropped = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=1,
            team_cap=2,
            board_slots={h1: SlotReading(True, 1, "knight")},
        )
        tracker.reconcile(obs_dropped)
        self.assertIn(h2, tracker.state.board)
        tracker.reconcile(obs_dropped)
        self.assertNotIn(h2, tracker.state.board)

        # Case B: Unit moved to a newly occupied hex on board while another hex is occluded -> 2 frames
        tracker_move = ShadowStateTracker()
        h3 = HexCoord(3, 2)
        tracker_move.state.board = {h1: OwnedUnit("knight", 2), h3: OwnedUnit("archer", 2)}
        obs_moved = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=2,
            team_cap=2,
            board_slots={HexCoord(0, 3): SlotReading(True, 2, None)},
        )
        tracker_move.reconcile(obs_moved)
        tracker_move.reconcile(obs_moved)
        self.assertIn(HexCoord(0, 3), tracker_move.state.board)
        self.assertEqual(tracker_move.state.board[HexCoord(0, 3)].troop_id, "knight")

    def test_bench_full_banner_alone_does_not_invent_slots(self) -> None:
        tracker = ShadowStateTracker()
        tracker.state.round_number = 2
        tracker.state.team_cap = 2
        tracker.state.board = {
            HexCoord(0, 1): OwnedUnit("knight", 2),
            HexCoord(3, 2): OwnedUnit("archer", 2),
        }
        tracker.state.bench = [
            OwnedUnit("bomber", 1),
            None,
            OwnedUnit("spear_goblin", 1),
            None,
            OwnedUnit("firecracker", 1),
        ]

        obs_banner = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=4,
            team_deployed=2,
            team_cap=2,
            bench_full_banner=True,
            shop=(
                ShopOffer(0, "stab_goblin", 2, affordable=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        state = tracker.reconcile(obs_banner)
        self.assertEqual(sum(slot is not None for slot in state.bench), 3)
        self.assertEqual(state.bench[0].troop_id, "bomber")
        self.assertIsNone(state.bench[1])
        self.assertEqual(state.bench[2].troop_id, "spear_goblin")
        self.assertIsNone(state.bench[3])
        self.assertEqual(state.bench[4].troop_id, "firecracker")

        # Brain sees 5/5 full bench and does NOT emit a non-merging BUY_SHOP into full bench
        act = RoyaleKingBrain().choose_action(obs_banner, state)
        self.assertNotEqual(act.kind, ActionKind.BUY_SHOP)


class TestFix3DuplicateInvariantAnd3DIdStability(unittest.TestCase):
    """Fix 3: Block unmerged duplicate (troop_id, stars 1..3) & require >=4 frames for 3D ID overwrite."""

    def test_known_troop_id_overwrite_requires_4_frames_unless_arrow_proves_id(self) -> None:
        # Bench unlocked known -> different_known requires 4 frames
        tracker = ShadowStateTracker()
        tracker.state.bench[0] = OwnedUnit("spear_goblin", 1)
        tracker.state.board[HexCoord(0, 2)] = OwnedUnit("knight", 1)

        noisy_obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=1,
            team_cap=2,
            bench_slots=_bench_readings({0: SlotReading(True, 1, "archer")}),
            board_slots={HexCoord(0, 2): SlotReading(True, 1, "valkyrie")},
        )
        for _ in range(3):
            tracker.reconcile(noisy_obs)
            self.assertEqual(tracker.state.bench[0].troop_id, "spear_goblin")
            self.assertEqual(tracker.state.board[HexCoord(0, 2)].troop_id, "knight")

        # 4th consecutive frame commits both unlocked overwrites
        tracker.reconcile(noisy_obs)
        self.assertEqual(tracker.state.bench[0].troop_id, "archer")
        self.assertEqual(tracker.state.board[HexCoord(0, 2)].troop_id, "valkyrie")

        # Shop upgrade arrow still proves ID in 2 frames
        obs_arrow = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=1,
            team_cap=2,
            shop=(
                ShopOffer(0, "bandit", 4, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
            bench_slots=_bench_readings({0: SlotReading(True, 1, "bandit")}),
            board_slots={HexCoord(0, 2): SlotReading(True, 1, "valkyrie")},
        )
        tracker.reconcile(obs_arrow)
        self.assertEqual(tracker.state.bench[0].troop_id, "archer")
        tracker.reconcile(obs_arrow)
        self.assertEqual(tracker.state.bench[0].troop_id, "bandit")

    def test_passive_3d_vision_never_creates_unmerged_duplicate_troop_at_same_stars_1_to_3(
        self,
    ) -> None:
        # Case 1 (V8/V11 live bug): B0 holds stab_goblin 1*, noisy 3D vision reads B4 as stab_goblin 1*
        tracker = ShadowStateTracker()
        tracker.state.bench[0] = OwnedUnit("stab_goblin", 1)
        tracker.state.bench[2] = OwnedUnit("unknown", 1)
        tracker.state.bench[4] = OwnedUnit("spear_goblin", 1)
        tracker.state.board[HexCoord(0, 2)] = OwnedUnit("knight", 2)

        obs_dup = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=2,
            team_cap=3,
            bench_slots=_bench_readings(
                {
                    0: SlotReading(True, 1, "stab_goblin"),
                    1: SlotReading(True, 1, "stab_goblin"),  # newly appearing slot
                    2: SlotReading(True, 1, "stab_goblin"),  # unknown -> known attempt
                    4: SlotReading(True, 1, "stab_goblin"),  # known -> different_known attempt
                }
            ),
            board_slots={
                HexCoord(0, 2): SlotReading(True, 2, "knight"),
                HexCoord(0, 1): SlotReading(True, 2, "knight"),  # board duplicate 2* attempt
            },
        )
        for _ in range(6):
            tracker.reconcile(obs_dup)

        # B0 remains the ONLY stab_goblin 1*; B1 appeared as unknown 1*, B2 stayed unknown, B4 stayed spear_goblin
        stab_1star = [
            idx
            for idx, u in enumerate(tracker.state.bench)
            if u is not None and u.troop_id == "stab_goblin" and u.stars == 1
        ]
        self.assertEqual(stab_1star, [0])
        self.assertEqual(tracker.state.bench[1], OwnedUnit("unknown", 1))
        self.assertEqual(tracker.state.bench[2], OwnedUnit("unknown", 1))
        self.assertEqual(tracker.state.bench[4], OwnedUnit("spear_goblin", 1))

        # (0, 2) remains the ONLY knight 2*; (0, 1) appeared as unknown 2*
        knight_2star = [
            c
            for c, u in tracker.state.board.items()
            if u.troop_id == "knight" and u.stars == 2
        ]
        self.assertEqual(knight_2star, [HexCoord(0, 2)])
        self.assertEqual(tracker.state.board[HexCoord(0, 1)], OwnedUnit("unknown", 2))

        # Distinct star tiers (e.g. stab_goblin 2* alongside stab_goblin 1*) ARE legal and allowed
        obs_diff_stars = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=2,
            team_cap=3,
            bench_slots=_bench_readings(
                {
                    0: SlotReading(True, 1, "stab_goblin"),
                    2: SlotReading(True, 2, "stab_goblin"),
                }
            ),
        )
        tracker.reconcile(obs_diff_stars)
        tracker.reconcile(obs_diff_stars)
        self.assertEqual(tracker.state.bench[2], OwnedUnit("stab_goblin", 2))


class TestFix4BenchFullBuyRollbackAndSwapLoopBreaker(unittest.TestCase):
    """Fix 4: Roll back rejected buy on bench_full_banner & break BENCH_TO_BOARD swap ping-pong."""

    def test_bench_full_banner_rolls_back_pending_buy_sets_4s_cooldown_and_syncs_bench(
        self,
    ) -> None:
        clock = _FakeClock(200.0)
        win = _FakeWindow()
        tracker = ShadowStateTracker()
        tracker.state.round_number = 3
        tracker.state.team_cap = 2
        tracker.state.board = {
            HexCoord(0, 1): OwnedUnit("knight", 2),
            HexCoord(0, 2): OwnedUnit("giant", 2),
        }
        # Vision missed B4 earlier, so tracker thought 4/5 bench had 1 free slot
        tracker.state.bench = [
            OwnedUnit("archer", 1),
            OwnedUnit("bomber", 1),
            OwnedUnit("spear_goblin", 1),
            OwnedUnit("musketeer", 1),
            None,
        ]

        shop = (
            ShopOffer(0, "valkyrie", 3, affordable=True),
            ShopOffer(1, "firecracker", 2, affordable=True),
            ShopOffer(2),
        )
        obs_pre_buy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=20,
            elixir=4,
            player_hp=8,
            team_deployed=2,
            team_cap=2,
            shop=shop,
            bench_slots=_bench_readings(
                {
                    0: SlotReading(True, 1, "archer"),
                    1: SlotReading(True, 1, "bomber"),
                    2: SlotReading(True, 1, "spear_goblin"),
                    3: SlotReading(True, 1, "musketeer"),
                }
            ),
            board_slots={
                HexCoord(0, 1): SlotReading(True, 2, "knight"),
                HexCoord(0, 2): SlotReading(True, 2, "giant"),
            },
        )
        obs_banner = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=19,
            elixir=4,
            player_hp=8,
            team_deployed=2,
            team_cap=2,
            bench_full_banner=True,
            shop=shop,
            bench_slots=obs_pre_buy.bench_slots,
            board_slots=obs_pre_buy.board_slots,
        )

        reader = _ScriptedReader([obs_pre_buy, obs_banner, obs_banner])
        bot = MergeTacticsBot(
            win,
            reader,
            RoyaleKingBrain(),
            tracker,
            DEFAULT_LAYOUT,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )

        # Step 1: Buys slot 0 (valkyrie) optimistically into B4
        _, act1, exec1 = bot.step()
        self.assertEqual(act1.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act1.shop_slot, 0)
        self.assertTrue(exec1)
        self.assertIsNotNone(bot._pending_buy_key)
        self.assertEqual(tracker.state.bench[4].troop_id, "valkyrie")

        # Step 2: "YOUR BENCH IS FULL!" banner appears -> rolls back phantom valkyrie,
        # puts buy_key on cooldown without creating a fictitious B4.
        t_before_step2 = clock.now()
        _, act2, _ = bot.step()
        self.assertIsNone(bot._pending_buy_key)
        buy_key = (3, 0, "valkyrie", 4)
        self.assertGreaterEqual(bot._buy_cooldown_until.get(buy_key, 0.0), t_before_step2 + 4.0)
        self.assertIsNone(tracker.state.bench[4])
        self.assertNotEqual(act2.kind, ActionKind.BUY_SHOP)

        # Step 3: Still never spams BUY_SHOP into full bench
        _, act3, _ = bot.step()
        self.assertNotEqual(act3.kind, ActionKind.BUY_SHOP)

    def test_swap_loop_breaker_pivots_to_shop_buying_instead_of_starving_deploy_phase(
        self,
    ) -> None:
        clock = _FakeClock(50.0)
        win = _FakeWindow()
        tracker = ShadowStateTracker()
        tracker.state.round_number = 3
        tracker.state.team_cap = 2
        h_front = HexCoord(0, 2)
        h_back = HexCoord(3, 2)
        tracker.state.board = {
            h_front: OwnedUnit("bomber", 1),
            h_back: OwnedUnit("archer", 2),
        }
        tracker.state.bench = [
            OwnedUnit("mega_knight", 2),
            OwnedUnit("pekka", 2),
            None,
            None,
            None,
        ]

        # Simulate live V8/V11 swap ping-pong where drag bounces or noisy vision keeps triggering
        # swaps onto occupied h_front while elixir=5 and an upgrade/strong shop offer is waiting!
        observations: list[ScreenObservation] = []
        for step_i in range(6):
            observations.append(
                ScreenObservation(
                    mode=ScreenMode.DEPLOY,
                    round_number=3,
                    time_left=25 - step_i,
                    elixir=5,
                    player_hp=9,
                    team_deployed=2,
                    team_cap=2,
                    shop=(
                        ShopOffer(0, "archer", 2, affordable=True, has_upgrade_arrow=True),
                        ShopOffer(1, "valkyrie", 3, affordable=True),
                        ShopOffer(2),
                    ),
                    bench_slots=_bench_readings(
                        {
                            0: SlotReading(True, 2, "mega_knight"),
                            1: SlotReading(True, 2, "pekka"),
                        }
                    ),
                    board_slots={
                        h_front: SlotReading(True, 1, "bomber"),
                        h_back: SlotReading(True, 2, "archer"),
                    },
                )
            )

        bot = MergeTacticsBot(
            win,
            _ScriptedReader(observations),
            RoyaleKingBrain(),
            tracker,
            DEFAULT_LAYOUT,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )

        # Force 3 occupied BENCH_TO_BOARD swaps on h_front (alternating B0/B1 as state swaps)
        # Step 1: B0 (mega_knight 2*) -> h_front (bomber 1*)
        # Step 2: B1 (pekka 2*) -> h_front (mega_knight 2*)? To force ping-pong even with hysteresis,
        # revert state.board[h_front] to weak unit as if drag bounced back in-game:
        kinds: list[ActionKind] = []
        for i in range(5):
            if i in (1, 2, 3, 4):
                tracker.state.board[h_front] = OwnedUnit("bomber", 1)
                tracker.state.bench[0] = OwnedUnit("mega_knight", 2)
            _, act, executed = bot.step()
            kinds.append(act.kind)
            self.assertTrue(executed, f"Step {i + 1} expected execution, got {act}")

        # Upgrade-arrow slot 0 is tried first (2 taps before buy-cooldown masks stale slot 0),
        # then after 2 repeated swaps on h_front the shuffle/swap loop guard freezes reshuffling
        # and diverts step 5 to the non-swap shop purchase on slot 1 (valkyrie).
        self.assertEqual(
            kinds,
            [
                ActionKind.BUY_SHOP,
                ActionKind.BUY_SHOP,
                ActionKind.BENCH_TO_BOARD,
                ActionKind.BENCH_TO_BOARD,
                ActionKind.BUY_SHOP,
            ],
        )
        self.assertEqual(len(win.drags), 2)
        self.assertEqual(win.taps[0], DEFAULT_LAYOUT.shop_slot_centers[0])
        self.assertEqual(win.taps[-1], DEFAULT_LAYOUT.shop_slot_centers[1])

    def test_swap_loop_breaker_cycle_across_two_hexes_waits_when_no_shop_and_resets_on_new_round(
        self,
    ) -> None:
        clock = _FakeClock(10.0)
        win = _FakeWindow()
        tracker = ShadowStateTracker()
        h1, h2 = HexCoord(0, 1), HexCoord(3, 1)
        tracker.state.round_number = 4
        tracker.state.team_cap = 2
        tracker.state.board = {h1: OwnedUnit("knight", 2), h2: OwnedUnit("archer", 2)}
        tracker.state.bench = [OwnedUnit("giant", 2), OwnedUnit("musketeer", 2), None, None, None]

        # Varying observations with elixir=0 (no shop affordable)
        obs_seq = [
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=4,
                time_left=20 - i,
                elixir=0,
                player_hp=8 - (i % 2),  # vary fingerprint so generic stuck_count stays 1
                team_deployed=2,
                team_cap=2,
                board_slots={
                    h1: SlotReading(True, 2, "knight"),
                    h2: SlotReading(True, 2, "archer"),
                },
            )
            for i in range(6)
        ]
        # Cycle between (B0, h1) -> (B1, h2) -> (B0, h1) -> (B1, h2) ...
        cycle_actions = [
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=h1),
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=1, target_hex=h2),
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=h1),
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=1, target_hex=h2),
            BotAction(ActionKind.BENCH_TO_BOARD, bench_slot=0, target_hex=h1),
        ]
        brain = Mock()
        brain.choose_action.side_effect = cycle_actions

        bot = MergeTacticsBot(
            win,
            _ScriptedReader(obs_seq),
            brain,
            tracker,
            DEFAULT_LAYOUT,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
        )

        r1 = bot.step()
        r2 = bot.step()
        r3 = bot.step()
        self.assertTrue(r1[2] and r2[2] and r3[2])
        self.assertGreater(bot._swap_cooldown_until, clock.now())

        # Step 4 within 3.5s cooldown with elixir=0 converts swap into WAIT
        _, act4, exec4 = bot.step()
        self.assertEqual(act4.kind, ActionKind.WAIT)
        self.assertFalse(exec4)
        self.assertEqual(len(win.drags), 3)

        # Advancing to Round 5 immediately clears round-scoped swap cooldown
        bot.reader = _ScriptedReader(
            [
                ScreenObservation(
                    mode=ScreenMode.DEPLOY,
                    round_number=5,
                    time_left=25,
                    elixir=0,
                    player_hp=8,
                    team_deployed=2,
                    team_cap=2,
                    board_slots={
                        h1: SlotReading(True, 2, "knight"),
                        h2: SlotReading(True, 2, "archer"),
                    },
                )
            ]
        )
        _, act5, exec5 = bot.step()
        self.assertEqual(act5.kind, ActionKind.BENCH_TO_BOARD)
        self.assertTrue(exec5)
        self.assertEqual(len(win.drags), 4)


if __name__ == "__main__":
    unittest.main()
