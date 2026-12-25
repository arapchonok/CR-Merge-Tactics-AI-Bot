"""Paired strategy experiments and NNUE score invariance."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from contracts import ActionKind, HexCoord, MatchShadowState, OwnedUnit, ScreenMode, ScreenObservation
from mt_brain import BrainTuningConfig, RoyaleKingBrain
from tools.nnue_trace import Trace, first_change
from tools.ab_late import load_strategy, paired_placements, play as run_pair
from tools import tune_strategy as tune


class ConstantModel:
    def score_board(self, board, **kwargs):
        return 100.


class SwapTest(unittest.TestCase):
    def test_constant_offset_cannot_veto_swap(self):
        def choose(mode):
            state = MatchShadowState(
                ruler="dagger_duchess", team_cap=2,
                board={HexCoord(0, 2): OwnedUnit("knight", 1), HexCoord(3, 0): OwnedUnit("bomber", 1)},
                bench=[OwnedUnit("archer", 2), None, None, None, None],
            )
            hero = Trace(mode, ConstantModel(), 1.)
            obs = ScreenObservation(mode=ScreenMode.DEPLOY, team_cap=2, elixir=0)
            hero.choose_action(obs, state)
            return hero

        plain, old, fixed = map(choose, ("base", "legacy", "fixed"))
        self.assertEqual(plain.actions[0]["move"][0], ActionKind.BENCH_TO_BOARD.value)
        self.assertEqual(old.actions[0]["move"][0], ActionKind.WAIT.value)
        self.assertTrue(first_change(plain, old)["swap"]["blocked"])
        self.assertIsNone(first_change(plain, fixed))
        self.assertEqual(fixed.swaps[0]["fixed"], plain.swaps[0]["fixed"])

    def test_custom_composition_weights_rescore_proposed_board(self):
        hero = RoyaleKingBrain(tuning=BrainTuningConfig(star_power_weight=1.5),
                                load_default_nnue=False)
        troops = [OwnedUnit("archer", 2), OwnedUnit("knight", 1)]
        kwargs = dict(ruler="dagger_duchess", assassin_threat=False, special_tiles={})
        score = hero.evaluate_board(hero._optimal_board_assignment(troops, assassin_threat=False), **kwargs)
        self.assertEqual(hero._swap_target_score(troops, -123., **kwargs), score)
        plain = RoyaleKingBrain(load_default_nnue=False)
        self.assertEqual(plain._swap_target_score(troops, -123., **kwargs), -123.)


class InlinePool:
    def imap_unordered(self, fn, jobs, chunksize):
        return map(fn, reversed(jobs))


class StrategyTest(unittest.TestCase):
    def test_frozen_parameters(self):
        for v in (0., .3, 1.):
            policy = tune.config([v] * len(tune.INDEX))
            self.assertEqual(policy["nnue_blend_weight"], 0.)
            for key, val in tune.BASE.items():
                if key not in tune.ACTIVE:
                    self.assertEqual(policy[key], val)
        with self.assertRaises(ValueError):
            tune.play((0, dict(tune.BASE, nnue_blend_weight=.1), 0, 0))

    def test_network_off_in_entire_lobby(self):
        class CapturedLobby(Exception):
            pass

        def inspect(brains, **kwargs):
            self.assertEqual(len(brains), 4)
            for brain in brains:
                self.assertIsNone(brain._nnue_model)
                self.assertEqual(brain.tuning.nnue_blend_weight, 0.)
            raise CapturedLobby

        with patch("tools.train_selfplay.FourPlayerLobbyEnv", side_effect=inspect), \
             patch("tools.train_selfplay.MergeNNUE.load", side_effect=AssertionError):
            with self.assertRaises(CapturedLobby):
                tune.play((0, tune.BASE, 33, 1))

    def test_sign_test_only_counts_discordant_seeds(self):
        rows = [dict(seed=i, old=dict(place=2), new=dict(place=1 if i < 5 else 2))
                for i in range(10)]
        stats = paired_placements(rows, "old", "new")
        self.assertEqual(stats["top1"], dict(gained=5, lost=0, unchanged=5, p_exact=.0625))
        self.assertEqual(stats["top2"]["p_exact"], 1.)
        with self.assertRaises(ValueError):
            paired_placements(rows + rows[:1], "old", "new")

    def test_pairing(self):
        left = [(1, 21, 0, 1, 1.), (1, 22, 1, 2, .5)]
        right = [(0, 22, 1, 3, 0.), (0, 21, 0, 1, 1.)]
        res = tune.compare(left, right)
        self.assertEqual(res["top2"]["diff"], .5)
        self.assertEqual(res["fitness"]["diff"], .25)
        self.assertFalse(res["placement_gate"])
        for bad in (right[:1], right + right, [(0, 22, 3, 3, 0.), right[1]]):
            with self.assertRaises(ValueError):
                tune.compare(left, bad)
        with self.assertRaises(ValueError):
            tune.compare(left + [(1, 21, 1, 1, 1.)], right + [(0, 21, 1, 1, 1.)])

    def test_offline_pipeline_separates_blocks_and_checks_resume(self):
        with tempfile.TemporaryDirectory() as td, patch.object(tune, "play") as play:
            play.side_effect = lambda job: (job[0], job[2], job[3], 2, .4)
            args = SimpleNamespace(out=Path(td), generations=2, games=2, screen=3, pairs=4,
                                   seed=42, sigma=.16, population=4, confirm=0)
            tune.check_protocol(args)
            tune.optimize(InlinePool(), args)
            self.assertEqual(play.call_count, 2 * 5 * 2 + 4 * 3 + 2 * 4)
            seeds = []
            for name in ("gen01", "gen02", "screen", "test"):
                rows = (args.out/(name+".jsonl")).read_text().splitlines()
                block = {json.loads(row)[1] for row in rows}
                self.assertTrue(all(block.isdisjoint(p) for p in seeds))
                seeds.append(block)
            file = args.out / "strategy.candidate.json"
            weights = load_strategy(file)
            self.assertEqual(weights["nnue_blend_weight"], 0.)
            self.assertEqual(json.loads(file.read_text())["metadata"]["status"], "unapproved")
            args.seed = 123
            with self.assertRaises(ValueError):
                tune.check_protocol(args)
            bad = json.loads(file.read_text())
            bad["weights"]["nnue_blend_weight"] = 1.
            file.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                load_strategy(file)

    def test_mixed_opponents_change_only_one_policy(self):
        strategy = dict(tune.BASE, merge_bonus_on_board=25.)
        for index in (0, 1):
            with patch("tools.ab_late.run_arm", return_value=SimpleNamespace(placement=1)) as arm:
                pair = run_pair((index, 2345, 0, None, 1., strategy))
            self.assertTrue(pair["old"]["late"] and pair["new"]["late"])
            heroes = [call.args[-1] for call in arm.call_args_list]
            self.assertTrue(all(h._nnue_model is None for h in heroes))
            self.assertEqual(heroes[index].tuning.to_dict(), tune.BASE)
            self.assertEqual(heroes[1-index].tuning.to_dict(), strategy)

    def test_resume_replays_only_unfinished_trials(self):
        with tempfile.TemporaryDirectory() as td, patch.object(tune, "play") as play:
            play.side_effect = lambda job: (job[0], job[2], job[3], 2, .4)
            args = (InlinePool(), Path(td), "sample", [tune.BASE, tune.BASE], 10, 2, 0)
            orig = tune.batch(*args)
            self.assertEqual(play.call_count, 4)
            path = Path(td)/"sample.jsonl"
            lines = path.read_text().splitlines()
            path.write_text("\n".join(lines[:3]))
            self.assertEqual(tune.batch(*args), orig)
            self.assertEqual(play.call_count, 5)
            self.assertEqual(tune.batch(*args), orig)
            self.assertEqual(play.call_count, 5)
            with self.assertRaises(ValueError):
                tune.batch(*args[:-1], 9)
            for bad in (lines[0], json.dumps([1, 11, 1, 0, .5]), "[0,10,0,2,NaN]"):
                path.write_text(lines[0]+"\n"+bad)
                with self.assertRaises(ValueError):
                    tune.batch(*args)
