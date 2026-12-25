from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from contracts import (
    ActionKind,
    ArenaOrb,
    BotAction,
    HexCoord,
    MatchShadowState,
    OwnedUnit,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
from mt_bot import MergeTacticsBot, detect_post_match_action
from mt_brain import BrainTuningConfig, RoyaleKingBrain, TUNING_PARAMETER_SPECS
from mt_layout import DEFAULT_LAYOUT
from mt_league_env import (
    FourPlayerLobbyEnv,
    POOL_COPIES_BY_COST,
    effective_sell_refund,
    pool_capacity_for_troop,
)
from mt_nnue import FEATURE_DIM, MergeNNUE, encode_board_features, train_merge_nnue
from mt_state import ShadowStateTracker
from tools.train_selfplay import SepCMAES, extract_flight_recorder_combats


class _ScriptedFakeWindow:
    def __init__(
        self,
        frames: list[np.ndarray],
        bounds: tuple[int, int, int, int] = (0, 0, 608, 1094),
    ) -> None:
        self._frames = list(frames)
        self._idx = 0
        self.bounds = bounds
        self.taps: list[tuple[float, float]] = []
        self.drags: list[tuple[tuple[float, float], tuple[float, float]]] = []

    def capture(self) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return frame, self.bounds

    def tap(
        self, _bounds: tuple[int, int, int, int], norm_pt: tuple[float, float]
    ) -> None:
        self.taps.append((round(float(norm_pt[0]), 4), round(float(norm_pt[1]), 4)))

    def drag(
        self,
        _bounds: tuple[int, int, int, int],
        start_pt: tuple[float, float],
        end_pt: tuple[float, float],
    ) -> None:
        self.drags.append(
            (
                (round(float(start_pt[0]), 4), round(float(start_pt[1]), 4)),
                (round(float(end_pt[0]), 4), round(float(end_pt[1]), 4)),
            )
        )


class _ScriptedFakeReader:
    def __init__(
        self,
        observations: list[ScreenObservation],
        back_centroid: tuple[float, float] | None = None,
    ) -> None:
        self._obs = list(observations)
        self._idx = 0
        self._back = back_centroid

    def read(self, _rgb: np.ndarray) -> ScreenObservation:
        obs = self._obs[min(self._idx, len(self._obs) - 1)]
        self._idx += 1
        return obs

    def find_scouting_back_centroid(self, _rgb: np.ndarray) -> tuple[float, float] | None:
        return self._back


class SelfPlayClusterAndLiveBugfixTests(unittest.TestCase):
    def test_brain_tuning_roundtrip_and_2ply_expectimax_ev(self) -> None:
        cfg = BrainTuningConfig(
            empress_merge_bonus_active=19.5,
            expectimax_2ply_weight=0.85,
            denial_bonus_scale=0.6,
            empress_denial_min_merges=48,
        )
        u_vec = cfg.to_unit_vector()
        self.assertEqual(len(u_vec), len(TUNING_PARAMETER_SPECS))
        rebuilt = BrainTuningConfig.from_unit_vector(u_vec)
        self.assertAlmostEqual(rebuilt.empress_merge_bonus_active, 19.5, places=4)
        self.assertAlmostEqual(rebuilt.expectimax_2ply_weight, 0.85, places=4)
        self.assertEqual(rebuilt.empress_denial_min_merges, 48)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "weights.json"
            cfg.save_json(p, metadata={"gen": 3})
            loaded = BrainTuningConfig.load_json(p)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertAlmostEqual(loaded.expectimax_2ply_weight, 0.85, places=4)

        brain = RoyaleKingBrain(tuning=cfg)
        state = MatchShadowState(
            ruler="spirit_empress",
            round_number=3,
            team_cap=3,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 2),
                HexCoord(3, 2): OwnedUnit("dart_goblin", 1),
            },
            bench=[OwnedUnit("knight", 1), OwnedUnit("goblins", 1), None, None, None],
        )
        pool_maps = brain._compute_pool_maps(state)
        ev = brain._compute_2ply_roll_ev(
            state,
            post_elixir=4,
            pool_maps=pool_maps,
            is_spirit_empress=True,
            empress_quest_rush=True,
        )
        self.assertGreater(ev, 0.5)

    def test_four_player_lobby_simulator_runs_cleanly(self) -> None:
        brains = [
            RoyaleKingBrain(),
            RoyaleKingBrain(tuning=BrainTuningConfig(expectimax_2ply_weight=0.45)),
            RoyaleKingBrain(),
            RoyaleKingBrain(),
        ]
        env = FourPlayerLobbyEnv(
            brains,
            rulers=("spirit_empress", "spirit_empress", "royale_king", "spirit_empress"),
            arena_modifier="merge_training",
            seed=20261209,
            max_rounds=10,
            record_combats=True,
        )
        res = env.run_match()
        self.assertEqual(sorted([s.placement for s in res.seat_stats]), [1, 2, 3, 4])
        self.assertGreaterEqual(res.rounds_played, 3)
        self.assertGreater(len(res.combat_samples), 0)
        self.assertGreaterEqual(sum(s.total_merges for s in res.seat_stats), 1)

    def test_merge_nnue_training_save_load_and_brain_hook(self) -> None:
        strong_dict = {
            HexCoord(0, 1): OwnedUnit("mega_knight", 2),
            HexCoord(0, 3): OwnedUnit("knight", 2),
            HexCoord(3, 2): OwnedUnit("musketeer", 2),
        }
        weak_dict = {
            HexCoord(0, 2): OwnedUnit("goblins", 1),
        }
        f_s = encode_board_features(strong_dict)
        f_w = encode_board_features(weak_dict)
        self.assertEqual(f_s.shape, (FEATURE_DIM,))
        self.assertEqual(f_w.shape, (FEATURE_DIM,))

        xa = np.repeat(f_s[None, :], 24, axis=0)
        xb = np.repeat(f_w[None, :], 24, axis=0)
        win_a = np.ones(24, dtype=np.float32)
        hp_delta_a = np.full(24, 3.0, dtype=np.float32)
        model, stats = train_merge_nnue(
            xa, xb, win_a, hp_delta_a, epochs=20, batch_size=12, lr=5e-3, seed=7
        )
        self.assertGreater(model.score_board(strong_dict), model.score_board(weak_dict))
        self.assertIn("backend", stats)

        with tempfile.TemporaryDirectory() as td:
            npz_path = Path(td) / "nnue.npz"
            model.save(npz_path)
            loaded = MergeNNUE.load(npz_path)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            p1 = model.score_board(strong_dict)
            p2 = loaded.score_board(strong_dict)
            self.assertAlmostEqual(p1, p2, places=5)

            tuned_brain = RoyaleKingBrain(
                tuning=BrainTuningConfig(nnue_blend_weight=1.0),
                nnue_model=loaded,
            )
            base_brain = RoyaleKingBrain()
            s_strong = tuned_brain.evaluate_board(strong_dict)
            s_weak = tuned_brain.evaluate_board(weak_dict)
            self.assertGreater(s_strong, s_weak)
            self.assertNotAlmostEqual(
                s_strong, base_brain.evaluate_board(strong_dict), places=3
            )

    def test_sep_cma_es_step_and_flight_recorder_extractor(self) -> None:
        opt = SepCMAES([0.2, 0.8], sigma=0.15, pop_size=6, seed=11)
        cands = opt.ask()
        self.assertEqual(len(cands), 6)
        fitnesses = [-((float(x[0]) - 0.5) ** 2 + (float(x[1]) - 0.5) ** 2) for x in cands]
        opt.tell(fitnesses)
        self.assertGreater(float(opt.mean[0]), 0.2)
        self.assertLess(float(opt.mean[1]), 0.8)

        fr_samples, audit = extract_flight_recorder_combats()
        self.assertIsInstance(fr_samples, list)
        self.assertIn("sim_agreement", audit)

    def test_post_match_leave_detects_through_slate_blue_fog_hover_and_scouting_mode(self) -> None:
        # Regression for pm_miss_1 / pm_miss_3 (608x1094):
        # Dark slate-blue bottom fog HSV=(109, 158, 154) across bottom bar including center gap [299..311],
        # left yellow 'Spectate' pill + right cyan 'Leave' pill with wide white text span (>= 55px).
        hsv = np.zeros((1094, 608, 3), dtype=np.uint8)
        hsv[:240, :, 2] = 28  # dark post-match top header
        hsv[880:1094, :, :] = (109, 158, 154)  # slate-blue gradient fog (V=154 < 178)
        hsv[960:1018, 112:288, :] = (20, 195, 240)   # Left yellow 'Spectate' pill
        hsv[960:1018, 320:496, :] = (100, 185, 232)  # Right cyan 'Leave' pill (V=232 >= 178)
        hsv[982:996, 368:446, :] = (0, 10, 248)      # White 'Leave' text (span = 78px >= 55px)
        rgb_leave = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

        pm_leave = detect_post_match_action(rgb_leave)
        self.assertIsNotNone(pm_leave)
        assert pm_leave is not None
        self.assertEqual(pm_leave[0], "leave")
        self.assertGreater(pm_leave[1][0], 0.55)

        # Desaturated cursor-hovered 'Play Again' yellow pill (S=52 >= 42) + right cyan 'OK' pill (narrow text <= 54px)
        hsv2 = np.zeros((1094, 608, 3), dtype=np.uint8)
        hsv2[:240, :, 2] = 48
        hsv2[880:1094, :, :] = (109, 150, 150)
        hsv2[960:1018, 112:288, :] = (22, 52, 245)   # Hovered pale-gold 'Play Again'
        hsv2[960:1018, 320:496, :] = (100, 175, 230) # Right cyan 'OK' pill
        hsv2[982:996, 394:422, :] = (0, 10, 248)     # White 'OK' text (span = 28px <= 54px)
        rgb_play_again = cv2.cvtColor(hsv2, cv2.COLOR_HSV2RGB)

        pm_pa = detect_post_match_action(rgb_play_again)
        self.assertIsNotNone(pm_pa)
        assert pm_pa is not None
        self.assertEqual(pm_pa[0], "play_again")
        self.assertLess(pm_pa[1][0], 0.45)

        # Bot step() must confirm (1/2) and click Play Again (2/2) even if ScreenReader
        # classified the cyan 'OK' button as SCOUTING (scouting_back_visible=True)!
        obs_false_scout = ScreenObservation(
            mode=ScreenMode.SCOUTING,
            elixir=None,
            scouting_back_visible=True,
        )
        win = _ScriptedFakeWindow([rgb_play_again, rgb_play_again])
        reader = _ScriptedFakeReader([obs_false_scout, obs_false_scout])
        bot = MergeTacticsBot(
            window=win,
            reader=reader,
            brain=RoyaleKingBrain(),
            tracker=ShadowStateTracker(),
            layout=DEFAULT_LAYOUT,
            sleep_fn=lambda _dt: None,
            log_fn=lambda _msg: None,
            dry_run=False,
        )
        _, act1, exec1 = bot.step()
        self.assertFalse(exec1)
        self.assertIn("Confirming post-match", act1.reason)
        _, act2, exec2 = bot.step()
        self.assertTrue(exec2)
        self.assertIn("auto_rematch", act2.reason)
        self.assertEqual(len(win.taps), 1)
        self.assertLess(win.taps[0][0], 0.45)
        self.assertGreater(win.taps[0][1], 0.85)

    def test_gold_troop_shimmer_filtered_on_occupied_deploy_hex_and_in_battle(self) -> None:
        from dataclasses import replace

        import cv2

        knight_hex = HexCoord(0, 2)
        hx, hy = DEFAULT_LAYOUT.hex_center(knight_hex)
        # Gold Noble shimmer right on Knight's 3D upper torso (hx, hy - 0.025) MUST be filtered,
        # whereas a real spherical glowing gold orb floating over an occupied hex IS collected.
        shimmer_orb = ArenaOrb("gold", (hx, hy - 0.025), 32.0)
        purple_shimmer = ArenaOrb("purple", (hx, hy - 0.025), 24.0)
        obs_deploy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=15,
            elixir=0,
            team_deployed=2,
            team_cap=2,
            arena_orbs=(shimmer_orb,),
            board_slots={knight_hex: SlotReading(True, 1, "knight")},
        )
        blank = np.zeros((1094, 608, 3), dtype=np.uint8)
        win = _ScriptedFakeWindow([blank])
        tracker = ShadowStateTracker(ruler="spirit_empress")
        tracker.state.board[knight_hex] = OwnedUnit("knight", 1)
        bot = MergeTacticsBot(
            window=win,
            reader=_ScriptedFakeReader([obs_deploy]),
            brain=RoyaleKingBrain(),
            tracker=tracker,
            layout=DEFAULT_LAYOUT,
            sleep_fn=lambda _dt: None,
            log_fn=lambda _msg: None,
            dry_run=False,
        )
        _, act_deploy, _ = bot.step()
        self.assertNotEqual(act_deploy.kind, ActionKind.COLLECT_ORB)

        # Real spherical gold orb (360-degree bright pale-gold rim) over occupied hex IS collected
        real_orb_frame = np.zeros((1094, 608, 3), dtype=np.uint8)
        ocx, ocy = int(round(hx * 608)), int(round((hy - 0.025) * 1094))
        cv2.circle(real_orb_frame, (ocx, ocy), 23, (250, 215, 95), thickness=5)
        bot_real_orb = MergeTacticsBot(
            window=_ScriptedFakeWindow([real_orb_frame]),
            reader=_ScriptedFakeReader([replace(obs_deploy, arena_orbs=(ArenaOrb("gold", (hx, hy - 0.025), 26.0),))]),
            brain=RoyaleKingBrain(),
            tracker=tracker,
            layout=DEFAULT_LAYOUT,
            sleep_fn=lambda _dt: None,
            log_fn=lambda _msg: None,
            dry_run=False,
        )
        _, act_real_orb, _ = bot_real_orb.step()
        self.assertEqual(act_real_orb.kind, ActionKind.COLLECT_ORB)

        obs_deploy_purple = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=15,
            elixir=0,
            team_deployed=2,
            team_cap=2,
            arena_orbs=(purple_shimmer,),
            board_slots={knight_hex: SlotReading(True, 1, "knight")},
        )
        bot_p = MergeTacticsBot(
            window=_ScriptedFakeWindow([blank]),
            reader=_ScriptedFakeReader([obs_deploy_purple]),
            brain=RoyaleKingBrain(),
            tracker=tracker,
            layout=DEFAULT_LAYOUT,
            sleep_fn=lambda _dt: None,
            log_fn=lambda _msg: None,
            dry_run=False,
        )
        _, act_deploy_purple, _ = bot_p.step()
        self.assertNotEqual(act_deploy_purple.kind, ActionKind.COLLECT_ORB)

        # In BATTLE, gold/purple hit flashes are ignored
        obs_battle_gold = ScreenObservation(
            mode=ScreenMode.BATTLE,
            round_number=3,
            elixir=1,
            arena_orbs=(ArenaOrb("gold", (0.50, 0.45), 30.0),),
        )
        win_b = _ScriptedFakeWindow([blank])
        bot_b = MergeTacticsBot(
            window=win_b,
            reader=_ScriptedFakeReader([obs_battle_gold]),
            brain=RoyaleKingBrain(),
            tracker=ShadowStateTracker(ruler="spirit_empress"),
            layout=DEFAULT_LAYOUT,
            sleep_fn=lambda _dt: None,
            log_fn=lambda _msg: None,
            dry_run=False,
        )
        _, act_battle, _ = bot_b.step()
        self.assertNotEqual(act_battle.kind, ActionKind.COLLECT_ORB)

    def test_scout_return_never_clicks_shop1_and_at_cap_green_arrow_buys_immediately(self) -> None:
        # 1. SCOUT_OPPONENT fallback when back_centroid is None on UNKNOWN frame must tap top self_slot (y < 0.12),
        # NEVER (0.50, 0.924) which hits shop[1]!
        non_blank = np.full((1094, 608, 3), 42, dtype=np.uint8)
        obs_deploy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=18,
            elixir=5,
        )
        obs_peek_unknown = ScreenObservation(
            mode=ScreenMode.UNKNOWN,
            elixir=None,
            scouting_back_visible=False,
        )
        win = _ScriptedFakeWindow([non_blank, non_blank, non_blank])
        reader = _ScriptedFakeReader([obs_peek_unknown, obs_deploy], back_centroid=None)
        tracker = ShadowStateTracker(ruler="spirit_empress")
        tracker.state.self_top_player_slot = 2
        bot = MergeTacticsBot(
            window=win,
            reader=reader,
            brain=RoyaleKingBrain(),
            tracker=tracker,
            layout=DEFAULT_LAYOUT,
            sleep_fn=lambda _dt: None,
            log_fn=lambda _msg: None,
            dry_run=False,
        )
        bot.execute_action(
            BotAction(kind=ActionKind.SCOUT_OPPONENT, opponent_slot=0, reason="test"),
            (0, 0, 608, 1094),
            obs_deploy,
        )
        self.assertGreaterEqual(len(win.taps), 2)
        return_tap = win.taps[1]
        self.assertLess(return_tap[1], 0.15, msg=f"Return tap {return_tap} clicked near shop bar!")

        # 2. At full cap 5/5 with elixir=5 and green-arrow Dart Goblin in shop[2],
        # RoyaleKingBrain immediately buys shop[2] instead of doing a minor 1* Case 3 swap or scouting!
        brain = RoyaleKingBrain()
        state = MatchShadowState(
            ruler="spirit_empress",
            round_number=4,
            team_cap=5,
            board={
                HexCoord(0, 1): OwnedUnit("knight", 2),
                HexCoord(0, 3): OwnedUnit("giant", 1),
                HexCoord(2, 1): OwnedUnit("valkyrie", 1),
                HexCoord(3, 1): OwnedUnit("dart_goblin", 1),
                HexCoord(3, 3): OwnedUnit("goblins", 1),
            },
            bench=[OwnedUnit("musketeer", 1), None, None, None, None],
        )
        state.total_merges_this_match = 3  # type: ignore[attr-defined]
        obs_shop = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=18,
            elixir=5,
            team_deployed=5,
            team_cap=5,
            shop=(
                ShopOffer(0, "archers", 2, False),
                ShopOffer(1, "royal_ghost", 3, False),
                ShopOffer(2, "dart_goblin", 3, True),
            ),
        )
        act = brain.choose_action(obs_shop, state)
        self.assertEqual(act.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act.shop_slot, 2)

    def test_mergetactics_gg_s12_dec8_rules_parity(self) -> None:
        # 1. Exact Shop Pool copy counts by cost (/guides/shop-pool Dec 8): 8 / 6 / 4 / 4
        self.assertEqual(POOL_COPIES_BY_COST, {2: 8, 3: 6, 4: 4, 5: 4})
        self.assertEqual(pool_capacity_for_troop("knight"), 8)
        self.assertEqual(pool_capacity_for_troop("musketeer"), 6)
        self.assertEqual(pool_capacity_for_troop("mega_knight"), 4)
        self.assertEqual(pool_capacity_for_troop("archer_queen"), 4)

        # 2. Spear Goblins +1/+2/+4/+8 bonus sell Elixir (/troops #4): 1*->2, 2*->5, 3*->11, 4*->23
        self.assertEqual(effective_sell_refund("spear_goblin", 1), 2)
        self.assertEqual(effective_sell_refund("spear_goblin", 2), 5)
        self.assertEqual(effective_sell_refund("spear_goblin", 3), 11)
        self.assertEqual(effective_sell_refund("spear_goblin", 4), 23)
        self.assertEqual(effective_sell_refund("knight", 1), 1)
        self.assertEqual(effective_sell_refund("knight", 2), 3)

        # 3. Base +1 merge Elixir + Spirit Empress Fusion Foresight (+1 extra capped at 5/round)
        brains = [RoyaleKingBrain() for _ in range(4)]
        env = FourPlayerLobbyEnv(
            brains,
            rulers=("spirit_empress", "royale_king", "goblin_queen", "barbarian_king"),
            arena_modifier="last_stand",
            seed=77,
        )
        rt_se = env.seats[0]
        rt_rk = env.seats[1]
        rt_gq = env.seats[2]
        self.assertEqual(rt_gq.state.player_hp, 12)  # Goblin Queen 12 HP (/rulers #3)

        elx_before = rt_se.elixir
        for _ in range(5):
            env._record_merge_event(rt_se)
        # 5 merges on Spirit Empress -> +5 base + +5 Fusion Foresight = +10 Elixir
        self.assertEqual(rt_se.elixir - elx_before, 10)
        # 6th merge in same round -> +1 base only (Fusion Foresight strictly capped at 5/round!)
        env._record_merge_event(rt_se)
        self.assertEqual(rt_se.elixir - elx_before, 11)

        # Royale King still gets +1 base merge Elixir on every merge
        rk_before = rt_rk.elixir
        env._record_merge_event(rt_rk)
        self.assertEqual(rt_rk.elixir - rk_before, 1)

        # 4. Goblin [2] spawns a free 2/3-Elixir Goblin Orb outside the shared pool (/traits #3)
        rt_se.state.board = {
            HexCoord(0, 1): OwnedUnit("stab_goblin", 1),
            HexCoord(3, 2): OwnedUnit("spear_goblin", 1),
        }
        rt_se.state.bench = [None] * 5
        pool_snapshot = dict(env.pool)
        env._spawn_goblin_trait_orbs(rt_se)
        self.assertEqual(env.pool, pool_snapshot)  # Outside pool!


if __name__ == "__main__":
    unittest.main()
