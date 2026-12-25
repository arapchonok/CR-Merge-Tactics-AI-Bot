"""Regression cases for live action evidence, search scenarios and training data packaging."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from contracts import (ActionKind as K, BotAction, HexCoord as H, OwnedUnit, MatchShadowState,
                       OpponentSlotReading, QuestOption, ScreenMode, ScreenObservation, ShopOffer, SlotReading)
from dd2.training import _policy
from mt_actions import EMERGENCY_HIGH_STAR_SALE, Pending, _drop_seen, emergency_sale_evidence
from mt_brain import BrainTuningConfig, RoyaleKingBrain
from mt_search import _buy, _merge_income, _next_shop, proposals, refine, sampled_enemy, units
from mt_sim import SimUnit
from mt_state import ShadowStateTracker
from tools import pack_runpod, forecast_report
from tools.combat_data_v3 import SEALED_HOLDOUT_SESSION


class InputEvidence(unittest.TestCase):
    def test_only_confirmed_picks_give_duchess_progress(self):
        tracker = ShadowStateTracker("dagger_duchess")
        action = BotAction(K.CHOOSE_QUEST, quest_index=0)
        obs = ScreenObservation(mode=ScreenMode.QUEST_CHOICE, quest_options=(QuestOption(0, "extra_elixir"),))
        tracker.record_action(replace(action, quest_index=1), obs)
        tracker._apply_quest_reward("steady_income")  # passive inference
        self.assertEqual(tracker.state.fast_wins, 0)
        for expected in [1, 2, 4]:
            tracker.record_action(action, obs)
            self.assertEqual(tracker.state.fast_wins, expected)
        tracker.reset()
        self.assertEqual(tracker.state.fast_wins, 0)
        tracker.state.fast_wins = 3
        tracker.record_action(action, obs)
        self.assertEqual(tracker.state.fast_wins, 3)
        tracker.reset(ruler="royale_king")
        tracker.record_action(action, obs)
        self.assertEqual(tracker.state.fast_wins, 0)

    def test_emergency_high_star_needs_same_verified_unit(self):
        st = MatchShadowState(bench=[OwnedUnit("archer", 3)])
        for slot in [SlotReading(True, 4, "archer"), SlotReading(True, 3, "pekka"),
                     SlotReading(True, 3), SlotReading(True, 3, "archer", False, "dagger")]:
            obs = ScreenObservation(mode=ScreenMode.DEPLOY, bench_slots=(slot,))
            self.assertFalse(emergency_sale_evidence(st, obs, 0, EMERGENCY_HIGH_STAR_SALE))

    def test_extra_elixir_and_noisy_label_do_not_prove_a_sale(self):
        before = ScreenObservation(mode=ScreenMode.DEPLOY, elixir=1, bench_slots=(SlotReading(True, 1, "archer"),))
        tx = Pending(1, BotAction(K.SELL_BENCH, bench_slot=0), before, 0)
        after = replace(before, elixir=4, bench_slots=(SlotReading(True, 1, None),))
        self.assertEqual(tx.outcome(after, 1), "unknown")
        self.assertEqual(tx.outcome(replace(after, bench_slots=(SlotReading(),)), 1), "confirmed")

    def test_conflicting_stars_or_changed_round_cannot_confirm_a_drop(self):
        cell = H(3, 0)
        before = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=4,
                                   bench_slots=(SlotReading(True, 2, "archer"),))
        after = replace(before, bench_slots=(SlotReading(),),
                        board_slots={cell: SlotReading(True, 2, "archer")})
        act = BotAction(K.BENCH_TO_BOARD, target_hex=cell, bench_slot=0)
        self.assertTrue(_drop_seen(act, before, after))
        for bad in (replace(after, round_number=5), replace(after, bench_slots=()),
                    replace(after, board_slots={cell: SlotReading(True, 1, "archer")})):
            self.assertFalse(_drop_seen(act, before, bad))


class SearchEvidence(unittest.TestCase):
    def test_uniform_shop_distinct_and_unbought_copies_return(self):
        offers = [ShopOffer(0, "archer"), ShopOffer(1, "pekka")]
        for roll in range(25):
            shop = _next_shop({"knight": 8, "mega_knight": .7}, offers, 0, roll)
            self.assertEqual(sorted(shop), ["knight", "mega_knight", "pekka"])
            self.assertEqual(shop, _next_shop({"knight": 1, "mega_knight": 4}, offers, 0, roll))

    def test_troop_cap_excludes_extra_buildings(self):
        board = (SimUnit("archer", 1, (3, 2)), SimUnit("knight", 1, (0, 0)),
                 SimUnit("tombstone", 1, (2, 1), is_building=True))
        obs = ScreenObservation(scout_age=0)
        for ruler, count in (("tomb_queen", 3), ("elixir_loong", 4), ("battle_machine", 3)):
            generated = sampled_enemy(board, obs, MatchShadowState(), random.Random(12),
                                      {"barbarian": 1}, ruler=ruler)
            self.assertEqual(len(generated), count)

    def test_bundle_and_charges_paid_once_in_cascade(self):
        st = MatchShadowState(arena_modifier="merge_training", merge_elixir_charges=1)
        st.merges_this_round = 1
        bought = _buy((SimUnit("archer", 1, (1, 2), ("dagger",)),), "archer", 1,
                      Counter({("archer", 2): 1}), 0, st)
        self.assertEqual(bought, ((SimUnit("archer", 3, (1, 2), ("dagger",)),), 8, 2))
        self.assertEqual(_merge_income(st, 1, previous=2), 1)
        self.assertEqual(st.merge_elixir_charges, 1)

    def test_dagger_cannot_return_to_one_star_through_search(self):
        state = MatchShadowState(inventory_item_id="dagger", board={H(0, 3): OwnedUnit("pekka", 3),
                                 H(3, 0): OwnedUnit("archer"), H(3, 3): OwnedUnit("witch", 2)})
        act = BotAction(K.EQUIP_ITEM, target_hex=H(0, 3))
        plans = proposals(ScreenObservation(), state, act, units(state))
        self.assertEqual({p.action.target_hex for p in plans}, {H(0, 3), H(3, 3)})

    def test_stale_reequip_target_after_merge(self):
        state = MatchShadowState(ruler="dagger_duchess", round_number=5, inventory_item_id="dagger",
                                 board={H(0, 3): OwnedUnit("pekka", 3), H(3, 0): OwnedUnit("archer")})
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=5)
        brain = RoyaleKingBrain(duchess_logic=True)
        brain.hysteresis_v2 = True
        brain._reequip_target = (5, H(3, 0), "archer")
        brain._reequip_avoid_hex = (5, H(0, 3))
        act = brain._equip_inventory_item(obs, state)
        self.assertEqual(act.target_hex, H(0, 3))
        plans = proposals(obs, state, act, units(state), avoid_equip_hex=H(0, 3))
        self.assertEqual([p.action.target_hex for p in plans], [H(0, 3)])

    def test_do_not_override_unmodelled_buy_or_invent_ghost_reinforcements(self):
        state = MatchShadowState(ruler="dagger_duchess", round_number=5, team_cap=6, inventory_item_id="dagger",
                                 board={H(0, 2): OwnedUnit("knight"), H(3, 2): OwnedUnit("archer")})
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, time_left=8, scouted_opponent_slot=1, elixir=4,
                                opponents=(OpponentSlotReading(1, hp=0, alive=False, is_next_opponent=True),
                                           OpponentSlotReading(2, hp=5)),
                                shop=(ShopOffer(0, "knight", 2, True), ShopOffer(1, "archer", 2, True),
                                      ShopOffer(2, "giant", 4, True)))
        enemy = (SimUnit("pekka", 1, (0, 0)),)
        act = BotAction(K.BUY_SHOP, shop_slot=2)
        self.assertEqual(refine(obs, state, act, enemy, None, budget_ms=0), (act, None))
        with patch("mt_search.sampled_enemy", side_effect=AssertionError("ghost should stay frozen")):
            from mt_search import win_forecast
            self.assertTrue(win_forecast(units(state), enemy, round_number=5, ghost=True, samples=2))
            _, report = refine(obs, state, BotAction(K.EQUIP_ITEM, target_hex=H(3, 2)),
                               enemy, None, samples=2, budget_ms=0)
        self.assertEqual(report["samples"], 2)


class CalibrationEvidence(unittest.TestCase):
    def test_forecast_slot_takes_priority_over_secondary_scout(self):
        live = {"final": {"opponent_slot": 0, "p_win": .8}}
        row = dict(live=live, battle=None, session="test", round=3, y=1, target_slot=0)
        rows = forecast_report.evaluate([dict(row, next_ok=False),
                                         dict(row, next_ok=True, target_slot=1)])
        self.assertTrue(rows[0]["opponent_verified"])
        self.assertIsNotNone(rows[0]["fc"])
        self.assertFalse(rows[1]["opponent_verified"])
        self.assertIsNone(rows[1]["fc"])
        self.assertIn("non-loss", forecast_report.summarize(rows, "test"))
        with self.assertRaises(ValueError):
            forecast_report.fit_and_validate(rows + [dict(rows[0], y=0, opponent_verified=None),
                                                    dict(rows[0], y=0, session=SEALED_HOLDOUT_SESSION)])


class BundleEvidence(unittest.TestCase):
    def test_dd2_never_exports_untested_blend(self):
        cfg = BrainTuningConfig(nnue_blend_weight=1.5)
        self.assertEqual(_policy(cfg.to_unit_vector()).nnue_blend_weight, 0)

    def test_holdout_rejected_and_raw_log_excluded(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            data = root / pack_runpod.V3_DATASET
            data.parent.mkdir(parents=True)
            data.with_name("report.json").write_text(json.dumps(
                dict(mode="dev_excluding_holdout", holdout_excluded=True, accepted=1)))
            for session in [SEALED_HOLDOUT_SESSION, "dev"]:
                folder = root / "runs/flight_recorder" / session
                folder.mkdir(parents=True)
                (folder / "telemetry.jsonl").write_text("{}")
                data.write_text(json.dumps(dict(session=session, sample_id=session+"/0/1")))
                if session == SEALED_HOLDOUT_SESSION:
                    with self.assertRaises(ValueError):
                        pack_runpod.training_data_files(root)
            with patch.object(pack_runpod, "_REPO_ROOT", root), patch.object(pack_runpod, "CORE_FILES", ()):
                dest, _, count = pack_runpod.build_runpod_bundle()
                self.assertEqual(count, 1)
                with zipfile.ZipFile(dest) as z:
                    self.assertIn(pack_runpod.V3_DATASET, z.namelist())
                    self.assertFalse(any(SEALED_HOLDOUT_SESSION in n for n in z.namelist()))
