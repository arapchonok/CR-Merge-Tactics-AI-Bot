"""Regression checks for promotion, paired scenarios and the verified v3 export."""

import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mt_brain import BrainTuningConfig
from mt_nnue import FEATURE_DIM, MergeNNUE, train_merge_nnue
from tools import train_selfplay as trainer
from tools.combat_data_v3 import SEALED_HOLDOUT_SESSION


def verified(session="session_rec14", generation=0):
    return dict(sample_id=f"{session}/{generation}/2", session=session, match_generation=generation,
                prev_round=2, round=3, hp_before=8, hp_after=6, hp_delta=-2,
                real_win=0., outcome="loss", assisted=True, frame_sha256="b" * 64,
                ruler="dagger_duchess", enemy_ruler="goblin_queen",
                battle_frame=f"frames/f0094_m{generation}_r2_battle_start.jpg",
                prev_round_board={"0,1": dict(troop_id="knight", stars=2, item_id="dagger"),
                                  "0,2": dict(troop_id="tesla", stars=1)},
                battle_enemy_board={"3,1": dict(troop_id="archer", stars=1)})


def worker(task):
    idx, seeds = task[0], task[5]
    return dict(cand_idx=idx, fitness=.1, top2_rate=1., win1_rate=0., avg_merges=0.,
                avg_merges_r3=0., avg_merges_r5=0., avg_stars=0., q20_rate=0., q45_rate=0.,
                places=dict.fromkeys(seeds, 2), fitness_by_seed=dict.fromkeys(seeds, .1), combats=[])


class TrainingReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.policy = self.root / "weights.json"
        self.net = self.root / "weights.npz"

    def test_v3_known_outcomes_and_holdout_filter(self):
        row = verified()
        rows = [verified(SEALED_HOLDOUT_SESSION), dict(row, sample_id=SEALED_HOLDOUT_SESSION+"/0/2"),
                dict(row, real_win=1.), dict(row, hp_delta=0), dict(row, frame_sha256=None),
                dict(row, battle_frame="frames/f0094_m0_r1_battle_start.jpg"),
                row, verified(generation=1), row]
        path = self.root / "verified.jsonl"
        path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
        with patch.object(trainer, "simulate_example", return_value=SimpleNamespace(p_win=.1)) as simulate:
            samples, audit = trainer.extract_flight_recorder_combats(str(path))
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].board_a, [("knight", 2, (0, 1), "dagger")])
        self.assertEqual(samples[0].win_a, 0)
        self.assertIsNone(samples[0].hp_delta_a)
        self.assertEqual(audit["skipped_by_reason"], dict(sealed_holdout=2, invalid_v3_row=4,
                                                         duplicate_frame=1, duplicate=1))
        self.assertEqual(audit["assisted_pairs"], 1)
        self.assertEqual(audit["recorded_matches"], 0)
        self.assertEqual(simulate.call_count, 1)
        example = simulate.call_args.args[0]
        self.assertTrue(any(u.is_building for u in example.ours))
        self.assertEqual(example.enemy_ruler, "goblin_queen")

    def test_sealed_folder_skipped_before_opening_and_empty_user_dataset_rejected(self):
        sealed = self.root / SEALED_HOLDOUT_SESSION
        sealed.mkdir()
        path = sealed / "verified.jsonl"
        path.write_bytes(b"\xff")
        samples, stats = trainer.extract_flight_recorder_combats(str(path))
        self.assertFalse(samples)
        self.assertEqual(stats["skipped_by_reason"], {"sealed_holdout_file": 1})
        with self.assertRaisesRegex(ValueError, "No valid combat"):
            trainer.run_training_cluster(combat_dataset=str(path), out_path=self.policy, nnue_out_path=self.net)

    def test_four_seats_per_arena_and_distinct_gates(self):
        seeds = [set(trainer._gate_seeds(42, 1200, gen)) for gen in (0, 1, 2, 74)]
        self.assertEqual(len(set.union(*seeds)), 4800)
        self.assertTrue(all(min(batch) >= 500_000_000 for batch in seeds))
        games = trainer._gate_seeds(42, 1200, 1)
        counts = Counter((trainer.scenario_for_game(i)[0], trainer.seat_for_game(i)) for i in games)
        self.assertEqual(len(counts), 80)
        self.assertEqual(set(counts.values()), {15})
        self.assertFalse(trainer.placement_gate({"places": dict.fromkeys(games, 0)},
                                                 {"places": dict.fromkeys(games, 2)}))

    def test_candidate_network_ruler_and_score_follow_seat_across_shards(self):
        stats = [SimpleNamespace(placement=i+1, final_hp=0, total_merges=0, max_board_stars_sum=0,
                                 three_star_count=0, four_star_count=0, merges_by_r3=0,
                                 merges_by_r5=0) for i in range(4)]
        def run(seeds, index):
            return trainer._eval_candidate_worker((0, {}, {}, {}, {}, seeds, "candidate", False,
                                                   index, "deployed"))
        with patch.dict(os.environ, MT_TRAIN_RULER="royale_king"), \
                patch.object(trainer.MergeNNUE, "load", side_effect=lambda path: path), \
                patch.object(trainer, "RoyaleKingBrain", side_effect=lambda **kw: kw["nnue_model"]), \
                patch.object(trainer, "FourPlayerLobbyEnv") as lobby:
            lobby.return_value.run_match.return_value = SimpleNamespace(seat_stats=stats, combat_samples=[])
            all_games = run([100, 101, 102, 103], 0)
            pieces = [run([100, 101], 0), run([102, 103], 2)]
            self.assertEqual(all_games["places"], {100: 1, 101: 2, 102: 3, 103: 4})
            self.assertEqual(all_games["places"], trainer._aggregate_shards(pieces, 1)[0]["places"])
            for i, call in enumerate(lobby.call_args_list):
                self.assertEqual(call.args[0].index("candidate"), i % 4)
                self.assertEqual(call.kwargs["rulers"][i % 4], "royale_king")

    def trial(self, resume=False):
        audit = dict(combat_pairs=0, sim_agreement=None, recorded_matches=0, recorded_top2_rate=None)
        with patch.object(trainer, "_REPO_ROOT", self.root), \
                patch.object(trainer, "extract_flight_recorder_combats", return_value=([], audit)), \
                patch.object(trainer, "_eval_candidate_worker", side_effect=worker) as run, \
                patch("builtins.print"):
            report = trainer.run_training_cluster(
                workers=1, generations=1, games_per_cand=1, gate_games=2, pop_size=4,
                out_path=self.policy, nnue_out_path=self.net, nnue_every=0, resume_existing=resume)
        return report, [call.args[0] for call in run.call_args_list]

    def test_cold_restart_still_compares_to_deployed_weights(self):
        cfg = BrainTuningConfig(trait_synergy_weight=1.27)
        cfg.save_json(self.policy)
        before = self.policy.read_bytes()
        for resume in (False, True):
            report, tasks = self.trial(resume)
            self.assertEqual(tasks[0][1], cfg.to_dict())
            self.assertEqual(tasks[-1][1], cfg.to_dict())
            self.assertEqual(tasks[-1][5], tasks[-2][5])
            self.assertTrue(set(tasks[0][5]).isdisjoint(tasks[-1][5]))
            self.assertEqual(report["champions_promoted"], 0)
            self.assertEqual(self.policy.read_bytes(), before)

    def test_rejected_first_run_writes_no_policy_and_ignores_stale_candidate(self):
        MergeNNUE.create_random().save(self.net.with_suffix(".candidate.npz"))
        report, tasks = self.trial()
        self.assertTrue(all(t[1]["nnue_blend_weight"] == 0 for t in tasks))
        self.assertIsNone(report["weights_path"])
        self.assertIsNone(report["candidate_nnue_path"])
        self.assertFalse(self.policy.exists() or self.net.exists())

    def test_final_generation_preserves_reported_candidate(self):
        def distill(buffer, live, dest, **kwargs):
            MergeNNUE.create_random().save(dest)
            return {"backend": "test", "samples": len(buffer), "val_acc": .75}

        def simulated(task):
            return dict(worker(task), combats=[None] * 40)

        with patch.object(trainer, "_REPO_ROOT", self.root), patch("builtins.print"), \
                patch.object(trainer, "_eval_candidate_worker", side_effect=simulated), \
                patch.object(trainer, "_distill_nnue_from_buffer", side_effect=distill) as fit:
            report = trainer.run_training_cluster(workers=1, generations=1, games_per_cand=1,
                                                  gate_games=2, pop_size=4, nnue_every=1,
                                                  out_path=self.policy, nnue_out_path=self.net)
        self.assertEqual(fit.call_count, 1)
        self.assertEqual(report["nnue_metrics"]["val_acc"], .75)
        self.assertTrue(Path(report["candidate_nnue_path"]).is_file())
        self.assertFalse(self.net.exists())

    def test_default_v3_rejects_partial_or_wrong_split(self):
        path = self.root / "runs/combat_dataset_v3/verified.jsonl"
        path.parent.mkdir(parents=True)
        info = dict(holdout_excluded=True, mode="dev_excluding_holdout", accepted=1)
        with patch.object(trainer, "_REPO_ROOT", self.root), patch.object(trainer, "_eval_candidate_worker") as run:
            for rows, meta in (([], info), ([verified(), {}], info),
                               ([verified()], dict(info, accepted=2)),
                               ([verified()], dict(info, holdout_excluded=False))):
                path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
                path.with_name("report.json").write_text(json.dumps(meta))
                with self.assertRaises(ValueError):
                    trainer.run_training_cluster(workers=1, out_path=self.policy, nnue_out_path=self.net)
            run.assert_not_called()

    def test_successful_gate_with_no_network_cannot_leave_live_blend(self):
        def winner(task):
            result = worker(task)
            if task[1] != BrainTuningConfig().to_dict():
                result.update(fitness=1., win1_rate=1., places=dict.fromkeys(task[5], 1),
                              fitness_by_seed=dict.fromkeys(task[5], 1.))
            return result
        with patch.object(trainer, "_REPO_ROOT", self.root), \
                patch.object(trainer, "_eval_candidate_worker", side_effect=winner), patch("builtins.print"):
            stats = trainer.run_training_cluster(workers=1, generations=1, games_per_cand=1,
                                                 gate_games=1200, pop_size=4, nnue_every=0,
                                                 out_path=self.policy, nnue_out_path=self.net)
        self.assertEqual(stats["champions_promoted"], 1)
        self.assertEqual(json.loads(self.policy.read_text("utf-8"))["weights"]["nnue_blend_weight"], 0.)
        self.assertFalse(self.net.exists())

    def test_incomplete_and_corrupt_checkpoints_cannot_defend_the_gate(self):
        cfg = BrainTuningConfig(nnue_blend_weight=.25)
        cfg.save_json(self.policy)
        with self.assertRaisesRegex(ValueError, "missing NNUE"):
            self.trial()
        model = MergeNNUE.create_random()
        model.b3[0] = np.nan
        model.save(self.net)
        self.assertIsNone(MergeNNUE.load(self.net))
        with self.assertRaisesRegex(ValueError, "Invalid incumbent NNUE"):
            self.trial()
        model.b3 = np.zeros(2, dtype=np.float32)
        model.save(self.net)
        self.assertIsNone(MergeNNUE.load(self.net))

    def test_failed_json_publication_preserves_previous_network(self):
        cfg = BrainTuningConfig(nnue_blend_weight=.25)
        cfg.save_json(self.policy)
        MergeNNUE.create_random(seed=7).save(self.net)
        before = self.net.read_bytes()
        contender = MergeNNUE.create_random(seed=9).save(self.root / "candidate.npz")
        replace = Path.replace
        def fail_json(src, dst):
            if dst == self.policy:
                raise OSError("locked")
            return replace(src, dst)
        with patch.object(Path, "replace", fail_json), self.assertRaisesRegex(OSError, "locked"):
            trainer._write_champion(cfg, self.policy, self.net, contender, metadata={})
        self.assertEqual(self.net.read_bytes(), before)
        self.assertTrue(self.policy.is_file())

    def test_nnue_validation_ties_are_neutral(self):
        features = np.eye(20, FEATURE_DIM, dtype=np.float32)
        _, stats = train_merge_nnue(features, features, np.zeros(20), epochs=1, prefer_cuda=False)
        self.assertEqual(stats["val_decisive"], 2)
        self.assertEqual(stats["val_acc"], .5)
        self.assertEqual(stats["val_brier"], .25)
        self.assertEqual(stats["val_majority"], 1.)
