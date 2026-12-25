"""Tests for S12 combat calibration infrastructure (v3):

1. ``mt_combat`` parameterization: bit-for-bit identity at defaults + deterministic shifts.
2. ``tools.combat_data_v3``: HP cleaning (10->3->10, impossible R1/damage bounds, hp_raw),
   manual-match inclusion when labelled, dedup, and ``session_rec23`` holdout guard.
3. ``tools.fit_combat``: LOSO CV, holdout refusal, troop-count threshold, fast-sim calibrators,
   and end-to-end dry run on the existing 41 labels (writing only to a temp dir).
"""
from __future__ import annotations

import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mt_combat import (
    DEFAULT_COMBAT_PARAMS,
    DEFAULT_PARAMS_PATH,
    SPECIAL,
    USE_CALIBRATED_PARAMS,
    Side,
    Unit,
    default_combat_params,
    fight,
    load_combat_params,
)
from mt_data import ITEMS, TROOPS
from mt_league_env import TRAINING_ARENA_MODIFIERS
from mt_rules import QUESTS
from mt_sim import SimUnit, calibrate_win_prob, estimate_matchup, load_fast_sim_calibrator
from tools.combat_data_v3 import (
    DEFAULT_LABEL_PATHS,
    ROOT,
    SEALED_HOLDOUT_SESSION,
    build_dataset,
    clean_match_hp,
    collect_dataset,
)
from tools.fit_combat import (
    apply_isotonic_pava,
    apply_platt_scaler,
    build_params_artifact,
    fit_combat_params,
    fit_isotonic_pava,
    fit_platt_scaler,
    rows_to_examples,
    run_loso_cv,
)
from tests.recordings import needs_sessions


def _u(tid: str, stars: int = 1, r: int = 0, c: int = 2, item: str | None = None) -> SimUnit:
    return SimUnit(tid, stars, (r, c), (item,) if item else ())


class TestCombatParameterization(unittest.TestCase):
    def test_identity_params_bit_for_bit_identical_across_catalog(self):
        self.assertTrue(USE_CALIBRATED_PARAMS)
        rng = random.Random(2026)
        catalog = list(TROOPS) + list(SPECIAL)
        cal_dict = load_combat_params(DEFAULT_PARAMS_PATH, require_enabled=True)
        self.assertIsNotNone(cal_dict)
        for i, tid in enumerate(catalog):
            team = [_u(tid, i % 4 + 1, 0, 1, list(ITEMS)[i % len(ITEMS)]), _u("knight", 2, 0, 2)]
            other = [_u(rng.choice(list(TROOPS)), i % 3 + 1, 0, 2), _u("archer", 2, 0, 3)]
            ctx = (Side(list(QUESTS)[i % len(QUESTS)]), Side("grand_warden"))
            mod = TRAINING_ARENA_MODIFIERS[i % len(TRAINING_ARENA_MODIFIERS)]

            # params={} and params=DEFAULT_COMBAT_PARAMS and MT_CALIBRATED_COMBAT=0 are bit-for-bit identical nominal.
            tr_empty, tr_def, tr_env0 = [], [], []
            res_empty = fight(team, other, seed=i, context=ctx, modifier=mod, trace=tr_empty, params={})
            res_def = fight(
                team,
                other,
                seed=i,
                context=ctx,
                modifier=mod,
                trace=tr_def,
                params=DEFAULT_COMBAT_PARAMS,
            )
            with patch.dict(os.environ, {"MT_CALIBRATED_COMBAT": "0"}):
                res_env0 = fight(team, other, seed=i, context=ctx, modifier=mod, trace=tr_env0)
            self.assertEqual(res_empty, res_def)
            self.assertEqual(res_empty, res_env0)
            self.assertEqual(tr_empty, tr_def)
            self.assertEqual(tr_empty, tr_env0)

            # Default params=None loads calibrated assets/combat_params_s12.json bit-for-bit.
            tr_none, tr_cal = [], []
            res_none = fight(team, other, seed=i, context=ctx, modifier=mod, trace=tr_none)
            res_cal = fight(team, other, seed=i, context=ctx, modifier=mod, trace=tr_cal, params=cal_dict)
            self.assertEqual(res_none, res_cal)
            self.assertEqual(tr_none, tr_cal)

    def test_calibrated_default_loaded_and_shifts_from_nominal(self):
        active = default_combat_params(refresh=True)
        cal = load_combat_params(DEFAULT_PARAMS_PATH, require_enabled=True)
        self.assertIsNotNone(cal)
        self.assertAlmostEqual(active.hit_speed_mult, cal["hit_speed_mult"])
        self.assertAlmostEqual(active.fixed_timer_mult, cal["fixed_timer_mult"])

        # Knight cast time shifts from nominal 4.0s to 4.0 * fixed_timer_mult under params=None.
        target_pair = [_u("trait_dummy", 4, 0, 2), _u("mortar", 4, 0, 3)]
        tr_nom, tr_cal = [], []
        fight([_u("knight", 1, 0, 2)], target_pair, seed=1, traits=({"tank": 6}, {"tank": 6}), trace=tr_nom, params={})
        fight([_u("knight", 1, 0, 2)], target_pair, seed=1, traits=({"tank": 6}, {"tank": 6}), trace=tr_cal)
        t_nom = next(e[0] for e in tr_nom if e[2] == "knight" and e[3] == "cast")
        t_cal = next(e[0] for e in tr_cal if e[2] == "knight" and e[3] == "cast")
        self.assertAlmostEqual(t_nom, 4.0, places=4)
        self.assertAlmostEqual(t_cal, 4.0 * cal["fixed_timer_mult"], places=4)

    def test_fast_sim_calibrate_win_prob_and_estimate_matchup_hook(self):
        cal = load_fast_sim_calibrator(require_enabled=True)
        self.assertIsNotNone(cal)
        self.assertEqual(cal["target"], "lost_hp")

        grid = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
        cal_vals = [calibrate_win_prob(p) for p in grid]
        self.assertTrue(all(0.0 < v < 1.0 for v in cal_vals))
        self.assertTrue(all(cal_vals[i] < cal_vals[i + 1] for i in range(len(cal_vals) - 1)))

        # Verify MT_CALIBRATED_COMBAT=0 leaves probabilities untouched.
        with patch.dict(os.environ, {"MT_CALIBRATED_COMBAT": "0"}):
            for p in grid:
                self.assertAlmostEqual(calibrate_win_prob(p), p)

        # Verify estimate_matchup(..., calibrate=False) stays exact while calibrate=True applies Platt.
        team_2s = [_u("knight", 2, 0, 2), _u("archer", 2, 3, 1)]
        team_1s = [_u("knight", 1, 0, 2), _u("archer", 1, 3, 1)]
        raw_est = estimate_matchup(team_2s, team_1s, n_rollouts=16, seed=10)
        cal_est = estimate_matchup(team_2s, team_1s, n_rollouts=16, seed=10, calibrate=True)
        self.assertEqual(raw_est.win_prob, 1.0)
        self.assertAlmostEqual(cal_est.win_prob, calibrate_win_prob(raw_est.win_prob), places=9)
        self.assertEqual(cal_est.expected_hp_delta, raw_est.expected_hp_delta)
        self.assertAlmostEqual(cal_est.score, cal_est.win_prob + 0.1 * cal_est.expected_hp_delta, places=9)

    def test_stat_and_per_troop_multipliers_shift_deterministically(self):
        base = Unit(0, "knight", 1, 12)
        scaled = Unit(
            0,
            "knight",
            1,
            12,
            params={
                "hp_mult": 1.2,
                "damage_mult": 1.5,
                "hit_speed_mult": 2.0,
                "move_speed_mult": 2.0,
                "troop_hp_mult": {"knight": 1.5},
                "troop_damage_mult": {"knight": 2.0},
                "troop_hit_speed_mult": {"knight": 1.25},
                "troop_move_speed_mult": {"knight": 1.25},
            },
        )
        self.assertAlmostEqual(scaled.maximum, base.maximum * 1.2 * 1.5)
        self.assertAlmostEqual(scaled.power, base.power * 1.5 * 2.0)
        self.assertAlmostEqual(scaled.interval, base.interval / (2.0 * 1.25))
        self.assertAlmostEqual(scaled.move, base.move / (2.0 * 1.25))

        # Per-troop multiplier flips a 1v1 matchup deterministically.
        ours = [_u("knight", 1, 0, 2)]
        theirs = [_u("pekka", 1, 0, 2)]
        base_res = fight(ours, theirs, seed=7)
        buffed_res = fight(
            ours,
            theirs,
            seed=7,
            params={"troop_hp_mult": {"knight": 4.0}, "troop_damage_mult": {"knight": 4.0}},
        )
        self.assertFalse(base_res.win)
        self.assertTrue(buffed_res.win)

    def test_timing_shield_crit_threshold_and_ability_params(self):
        # Stationary target pair (trait_dummy + mortar in deadzone) keeps enemy side alive.
        target_pair = [_u("trait_dummy", 4, 0, 2), _u("mortar", 4, 0, 3)]

        # 1. first_attack_delay shifts opening attack timestamp.
        tr_def, tr_slow = [], []
        fight([_u("archer", 1, 0, 2)], target_pair, seed=1, trace=tr_def, params={})
        fight(
            [_u("archer", 1, 0, 2)],
            target_pair,
            seed=1,
            trace=tr_slow,
            params={"first_attack_delay": 0.55},
        )
        t0_def = next(e[0] for e in tr_def if e[2] == "archer" and e[3] == "damage")
        t0_slow = next(e[0] for e in tr_slow if e[2] == "archer" and e[3] == "damage")
        self.assertAlmostEqual(t0_def, 0.2, places=4)
        self.assertAlmostEqual(t0_slow, 0.55, places=4)

        # 2. fixed_timer_mult scales FIXED cast timers (Knight 4s -> 2s).
        tr_cast = []
        fight(
            [_u("knight", 1, 0, 2)],
            target_pair,
            seed=1,
            traits=({"tank": 6}, {"tank": 6}),
            trace=tr_cast,
            params={"fixed_timer_mult": 0.5},
        )
        cast_t = next(e[0] for e in tr_cast if e[2] == "knight" and e[3] == "cast")
        self.assertAlmostEqual(cast_t, 2.0, places=4)

        # 3. hit_threshold_scale scales HIT thresholds & clamps >= 1.
        tr_hit = []
        fight(
            [_u("stab_goblin", 1, 0, 2)],
            target_pair,
            seed=1,
            traits=({"tank": 6}, {"tank": 6}),
            trace=tr_hit,
            params={"hit_threshold_scale": 0.01},
        )
        ab_t = next(e[0] for e in tr_hit if e[2] == "stab_goblin" and e[3] == "ability")
        self.assertAlmostEqual(ab_t, 0.2, places=4)  # Clamped to 1st hit!

        # 4. crit_chance=1.0, crit_mult=2.0 vs crit_chance=0.0.
        tr_nocrit, tr_crit = [], []
        fight([_u("archer", 1, 0, 2)], target_pair, seed=1, trace=tr_nocrit, params={"crit_chance": 0.0})
        fight(
            [_u("archer", 1, 0, 2)],
            target_pair,
            seed=1,
            trace=tr_crit,
            params={"crit_chance": 1.0, "crit_mult": 2.0},
        )
        d_no = next(e[4] for e in tr_nocrit if e[2] == "archer" and e[3] == "damage")
        d_cr = next(e[4] for e in tr_crit if e[2] == "archer" and e[3] == "damage")
        self.assertAlmostEqual(d_cr, 2.0 * d_no, places=2)

        # 5. shield_mult scales tank shield; ability_damage_mult scales Dark Prince charge.
        tr_sh0, tr_sh2 = [], []
        fight(
            [_u("archer", 1, 0, 2)],
            [_u("knight", 1, 0, 2)],
            seed=1,
            traits=({}, {"tank": 2}),
            trace=tr_sh0,
            params={"shield_mult": 0.0, "crit_chance": 0.0},
        )
        fight(
            [_u("archer", 1, 0, 2)],
            [_u("knight", 1, 0, 2)],
            seed=1,
            traits=({}, {"tank": 2}),
            trace=tr_sh2,
            params={"shield_mult": 2.0, "crit_chance": 0.0},
        )
        self.assertGreater(
            next(e[4] for e in tr_sh0 if e[2] == "archer" and e[3] == "damage"),
            next(e[4] for e in tr_sh2 if e[2] == "archer" and e[3] == "damage"),
        )

        tr_ab1, tr_ab2 = [], []
        fight(
            [_u("dark_prince", 1, 0, 2)],
            target_pair,
            seed=1,
            trace=tr_ab1,
            params={"crit_chance": 0.0},
        )
        fight(
            [_u("dark_prince", 1, 0, 2)],
            target_pair,
            seed=1,
            trace=tr_ab2,
            params={"crit_chance": 0.0, "ability_damage_mult": 2.0},
        )
        c1 = next(e[4] for e in tr_ab1 if e[2] == "dark_prince" and e[3] == "damage" and e[0] == 0.0)
        c2 = next(e[4] for e in tr_ab2 if e[2] == "dark_prince" and e[3] == "damage" and e[0] == 0.0)
        self.assertAlmostEqual(c2, 2.0 * c1, places=2)

    def test_load_combat_params_helper(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "does_not_exist.json"
            self.assertIsNone(load_combat_params(missing))

            pfile = Path(td) / "params.json"
            pfile.write_text(
                json.dumps({"enabled": False, "params": {"hp_mult": 1.1, "troop_damage_mult": {"archer": 0.9}}}),
                encoding="utf-8",
            )
            self.assertIsNone(load_combat_params(pfile, require_enabled=True))
            loaded = load_combat_params(pfile, require_enabled=False)
            self.assertIsNotNone(loaded)
            self.assertAlmostEqual(loaded["hp_mult"], 1.1)
            self.assertAlmostEqual(loaded["troop_damage_mult"]["archer"], 0.9)


class TestCombatDataV3(unittest.TestCase):
    def test_hp_cleaning_10_3_10_and_raw_checks(self):
        # 1. Exact 10 -> 3 -> 10 sandwich (both R1: 10->3 and R2: 3->10) gets repaired to 10->10.
        outcomes = [
            {"prev_round": 1, "round": 2, "hp_before": 10, "hp_after": 3, "mono_ts": 10.0},
            {"prev_round": 2, "round": 3, "hp_before": 3, "hp_after": 10, "mono_ts": 20.0},
        ]
        cleaned = clean_match_hp(outcomes, {1: {"hp": 10, "hp_raw": 10}, 2: {"hp": 3, "hp_raw": 10}, 3: {"hp": 10, "hp_raw": 10}})
        self.assertIsNone(cleaned[1]["rejection"])
        self.assertEqual((cleaned[1]["hp_before"], cleaned[1]["hp_after"]), (10, 10))
        self.assertEqual(cleaned[1]["lost_hp"], 0)
        self.assertEqual(cleaned[1]["hp_loss"], 0)
        self.assertTrue(cleaned[1]["hp_cleaned"])
        self.assertEqual(cleaned[1]["hp_clean_reason"], "repaired_rebound_sandwich")
        self.assertIsNone(cleaned[2]["rejection"])
        self.assertEqual((cleaned[2]["hp_before"], cleaned[2]["hp_after"]), (10, 10))

        # When repair_sandwiches=False, 10 -> 3 -> 10 is rejected.
        rejected = clean_match_hp(outcomes, {}, repair_sandwiches=False)
        self.assertEqual(rejected[1]["rejection"], "hp_rebound_glitch")
        self.assertEqual(rejected[2]["rejection"], "invalid_hp")

        # 2. Ambiguous non-equal rebound 10 -> 3 -> 8 drops both transitions.
        ambig = clean_match_hp(
            [
                {"prev_round": 1, "round": 2, "hp_before": 10, "hp_after": 3},
                {"prev_round": 2, "round": 3, "hp_before": 3, "hp_after": 8},
            ],
            {},
        )
        self.assertEqual(ambig[1]["rejection"], "hp_sequence_inconsistent")
        self.assertEqual(ambig[2]["rejection"], "hp_sequence_inconsistent")

        # 3. Tracker latching vs steady hp_raw (10 -> 4 while raw stays 6) is rejected.
        latched = clean_match_hp(
            [{"prev_round": 2, "round": 3, "hp_before": 10, "hp_after": 4}],
            {2: {"hp": 10, "hp_raw": 10}, 3: {"hp": 4, "hp_raw": 6}},
            enemy_troop_counts={2: 3},
        )
        self.assertEqual(latched[2]["rejection"], "hp_raw_mismatch")

        # 4. 1-frame low R1 hp_raw truncation (raw=1 then raw=10) does NOT cause false rejection.
        trunc = clean_match_hp(
            [{"prev_round": 1, "round": 2, "hp_before": 10, "hp_after": 10}],
            {1: {"hp": 10, "hp_raw": 1}, 2: {"hp": 10, "hp_raw": 10}},
            enemy_troop_counts={1: 2},
        )
        self.assertIsNone(trunc[1]["rejection"])
        self.assertEqual(trunc[1]["lost_hp"], 0)

    def test_hp_cleaning_impossible_r1_and_damage_bounds(self):
        # R1 with 1 enemy troop -> max loss = 2; loss=3 is impossible.
        r1_one = clean_match_hp(
            [{"prev_round": 1, "round": 2, "hp_before": 10, "hp_after": 7}],
            {},
            enemy_troop_counts={1: 1},
        )
        self.assertEqual(r1_one[1]["rejection"], "impossible_hp_loss")

        # R1 with strict_r1_max_loss=2 rejects loss > 2 even with 2 enemy troops.
        r1_strict = clean_match_hp(
            [{"prev_round": 1, "round": 2, "hp_before": 10, "hp_after": 7}],
            {},
            enemy_troop_counts={1: 2},
            strict_r1_max_loss=2,
        )
        self.assertEqual(r1_strict[1]["rejection"], "impossible_hp_loss")

        # Real S12 physics: R1 with 2 enemy troops -> loss=3 valid; loss=4 impossible.
        r1_two_ok = clean_match_hp(
            [{"prev_round": 1, "round": 2, "hp_before": 10, "hp_after": 7}],
            {},
            enemy_troop_counts={1: 2},
        )
        self.assertIsNone(r1_two_ok[1]["rejection"])
        r1_two_bad = clean_match_hp(
            [{"prev_round": 1, "round": 2, "hp_before": 10, "hp_after": 6}],
            {},
            enemy_troop_counts={1: 2},
        )
        self.assertEqual(r1_two_bad[1]["rejection"], "impossible_hp_loss")

        # General rule: R3 with 3 enemy troops -> loss=5 > 1+3=4 rejected.
        r3_bad = clean_match_hp(
            [{"prev_round": 3, "round": 4, "hp_before": 10, "hp_after": 5}],
            {},
            enemy_troop_counts={3: 3},
        )
        self.assertEqual(r3_bad[3]["rejection"], "impossible_hp_loss")

    def test_manual_match_included_and_holdout_excluded_by_default(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "flight_recorder"
            labels_file = Path(td) / "labels.json"
            missing_l2 = Path(td) / "L2_missing.json"

            own_board = {"0,2": {"troop_id": "knight", "stars": 1, "item_id": "dagger"}}
            enemy_board = {"0,2": {"troop_id": "barbarian", "stars": 1}}

            def _write_session(sess_name: str, manual: bool, frame_bytes: bytes):
                sdir = root / sess_name
                (sdir / "frames").mkdir(parents=True)
                frame_rel = "frames/f0001_m0_r1_battle_start.jpg"
                (sdir / frame_rel).write_bytes(frame_bytes)
                evs = [
                    {"event": "round_start", "match_generation": 0, "round": 1, "hp": 10, "hp_raw": 10},
                    {"event": "keyframe", "category": "battle_start", "match_generation": 0, "round": 1, "file": frame_rel},
                    {"event": "round_start", "match_generation": 0, "round": 2, "hp": 8, "hp_raw": 8},
                    {
                        "event": "round_outcome",
                        "match_generation": 0,
                        "prev_round": 1,
                        "round": 2,
                        "hp_before": 10,
                        "hp_after": 8,
                        "hp_delta": -2,
                        "ruler": "dagger_duchess",
                        "arena_modifier": "last_stand",
                        "manual": manual,
                        "prev_round_board": own_board,
                    },
                ]
                if manual:
                    evs.insert(1, {"event": "manual_input", "match_generation": 0})
                (sdir / "telemetry.jsonl").write_text(
                    "".join(json.dumps(e) + "\n" for e in evs),
                    encoding="utf-8",
                )
                return frame_rel

            f_dev = _write_session("session_rec25", manual=True, frame_bytes=b"dev-frame-bytes")
            f_hold = _write_session(SEALED_HOLDOUT_SESSION, manual=False, frame_bytes=b"holdout-frame-bytes")

            labels_file.write_text(
                json.dumps(
                    {
                        "session_rec25/0/1": {"frame": f_dev, "board": enemy_board, "outcome": "loss"},
                        f"{SEALED_HOLDOUT_SESSION}/0/1": {"frame": f_hold, "board": enemy_board, "outcome": "loss"},
                    }
                ),
                encoding="utf-8",
            )

            # Default mode: includes manual/assisted dev match, strictly excludes the holdout, skips missing L2.
            rows, _rev, rep = collect_dataset(
                root=root,
                label_paths=[labels_file, missing_l2],
                include_sealed_holdout_only=False,
                outcomes_path=None,
            )
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["session"], "session_rec25")
            self.assertTrue(rows[0]["assisted"])
            self.assertEqual(rows[0]["lost_hp"], 1)
            self.assertEqual(rows[0]["hp_loss"], 2)
            self.assertEqual(rows[0]["outcome"], "loss")
            self.assertIn(SEALED_HOLDOUT_SESSION, rep["sessions_skipped_holdout"])
            self.assertIn(str(missing_l2), rep["labels"]["missing_files"])

            # Sealed holdout only mode: returns ONLY the holdout, never mixes with dev.
            hold_rows, _rev2, hold_rep = collect_dataset(
                root=root,
                label_paths=[labels_file],
                include_sealed_holdout_only=True,
                outcomes_path=None,
            )
            self.assertEqual(len(hold_rows), 1)
            self.assertEqual(hold_rows[0]["session"], SEALED_HOLDOUT_SESSION)
            self.assertEqual(hold_rep["mode"], "sealed_holdout_only")


class TestFitCombatPipeline(unittest.TestCase):
    def test_sealed_holdout_rejected_in_training_and_cv(self):
        fake_holdout_row = {
            "sample_id": f"{SEALED_HOLDOUT_SESSION}/0/1",
            "session": SEALED_HOLDOUT_SESSION,
            "match_generation": 0,
            "prev_round": 1,
            "round": 2,
            "hp_before": 10,
            "hp_after": 8,
            "hp_delta": -2,
            "hp_loss": 2,
            "lost_hp": 1,
            "outcome": "loss",
            "prev_round_board": {"0,2": {"troop_id": "knight", "stars": 1}},
            "battle_enemy_board": {"0,2": {"troop_id": "pekka", "stars": 1}},
        }
        with self.assertRaises(ValueError):
            rows_to_examples([fake_holdout_row], allow_sealed_holdout=False)

    def test_platt_and_isotonic_calibrators_monotone_and_bounded(self):
        raw = [0.0, 0.05, 0.2, 0.5, 0.8, 0.95, 1.0]
        y = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0]
        pl = fit_platt_scaler(raw, y)
        p_pl = apply_platt_scaler(raw, pl)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in p_pl))
        self.assertTrue(all(p_pl[i] <= p_pl[i + 1] + 1e-9 for i in range(len(p_pl) - 1)))

        iso = fit_isotonic_pava(raw, y)
        p_iso = apply_isotonic_pava(raw, iso)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in p_iso))
        self.assertTrue(all(p_iso[i] <= p_iso[i + 1] + 1e-9 for i in range(len(p_iso) - 1)))

    def test_min_troop_count_restricts_stage2(self):
        # Build 4 fights where no troop appears >= 10 times; Stage 2 eligible_troops must be empty.
        rows = [
            {
                "sample_id": f"session_a/0/{r}",
                "session": "session_a",
                "match_generation": 0,
                "prev_round": r,
                "round": r + 1,
                "hp_before": 10,
                "hp_after": 8 if r % 2 else 10,
                "prev_round_board": {"0,2": {"troop_id": "knight", "stars": 1}},
                "battle_enemy_board": {"0,2": {"troop_id": "barbarian", "stars": 1}},
            }
            for r in range(1, 5)
        ]
        exs = rows_to_examples(rows)
        fitted, info = fit_combat_params(
            exs,
            train_rollouts=4,
            min_troop_count=10,
            global_steps=(0.15,),
            troop_steps=(0.15,),
        )
        self.assertEqual(info["eligible_troops"], [])
        self.assertNotIn("troop_hp_mult", fitted)
        self.assertNotIn("troop_damage_mult", fitted)

    @needs_sessions
    def test_end_to_end_loso_dry_run_on_existing_41_labels(self):
        # Verify real corpus is present and default assets/combat_params_s12.json is NOT modified.
        existed_before = DEFAULT_PARAMS_PATH.exists()
        mtime_before = DEFAULT_PARAMS_PATH.stat().st_mtime if existed_before else None

        baseline_41_paths = (
            ROOT / "assets/dd2_battles.json",
            ROOT / "runs/dd2/replay_v1/dev.verified.jsonl",
            ROOT / "runs/dd2/replay_v2/dev.delta.jsonl",
        )

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "dataset_v3"
            data_report = build_dataset(
                root=ROOT / "runs/flight_recorder",
                out=out_dir,
                label_paths=baseline_41_paths,
                include_sealed_holdout_only=False,
            )
            self.assertEqual(data_report["accepted"], 41)
            self.assertTrue(data_report["holdout_excluded"])
            self.assertIn(SEALED_HOLDOUT_SESSION, data_report["sessions_skipped_holdout"])

            # Also verify DEFAULT_LABEL_PATHS (which includes upcoming/landed L1+L2) merges cleanly.
            all_rows, _all_rev, all_rep = collect_dataset(
                root=ROOT / "runs/flight_recorder",
                label_paths=DEFAULT_LABEL_PATHS,
                include_sealed_holdout_only=False,
            )
            self.assertGreaterEqual(all_rep["accepted"], 41)
            self.assertTrue(all_rep["holdout_excluded"])
            self.assertTrue(all(r["session"] != SEALED_HOLDOUT_SESSION for r in all_rows))

            verified_path = out_dir / "verified.jsonl"
            rows = [json.loads(line) for line in verified_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 41)
            self.assertTrue(all(r["session"] != SEALED_HOLDOUT_SESSION for r in rows))

            examples = rows_to_examples(rows, allow_sealed_holdout=False)
            report = run_loso_cv(
                examples,
                train_rollouts=4,
                eval_rollouts=12,
                global_steps=(0.15,),
                troop_steps=(0.15,),
                workers=1,
            )

            report_path = Path(td) / "fit_report.json"
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            self.assertTrue(report_path.is_file())

            self.assertEqual(report["n_fights"], 41)
            self.assertEqual(report["n_sessions"], 6)
            self.assertEqual(report["holdout_excluded"], SEALED_HOLDOUT_SESSION)
            self.assertLess(report["default_brier"], report["constant_brier"])
            self.assertLess(report["loso_brier"], report["constant_brier"])
            self.assertGreaterEqual(report["loso_acc"], 0.80)
            self.assertFalse(report["gate"]["n_ge_100"])
            self.assertFalse(report["gate"]["passed"])
            self.assertIn("fast_sim", report)
            self.assertIsNotNone(report["fast_sim"]["platt_loso"]["brier"])
            self.assertIsNotNone(report["fast_sim"]["isotonic_loso"]["brier"])

            # Verify artifact export + round-trip via load_combat_params in temp dir only.
            artifact_path = Path(td) / "combat_params_s12.json"
            artifact = build_params_artifact(report)
            artifact_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
            self.assertFalse(artifact["enabled"])
            self.assertIsNotNone(load_combat_params(artifact_path, require_enabled=False))

        # Ensure assets/combat_params_s12.json was NOT touched.
        self.assertEqual(DEFAULT_PARAMS_PATH.exists(), existed_before)
        if existed_before:
            self.assertEqual(DEFAULT_PARAMS_PATH.stat().st_mtime, mtime_before)


if __name__ == "__main__":
    unittest.main()
