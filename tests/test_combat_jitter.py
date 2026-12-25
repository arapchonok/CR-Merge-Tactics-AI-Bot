"""Timing noise in the combat engine (Dec 15): fit to real outcomes, kept out of live planning."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import mt_search
from mt_combat import default_combat_params, fight, parse_combat_params
from mt_sim import SimUnit

ROOT = Path(__file__).resolve().parents[1]
OURS = (SimUnit("knight", 2, (0, 2)), SimUnit("archer", 2, (3, 2)), SimUnit("valkyrie", 1, (0, 1)))
THEIRS = (SimUnit("pekka", 1, (0, 2)), SimUnit("musketeer", 1, (3, 1)), SimUnit("bomber", 1, (3, 3)))


def outcomes(params, n=40):
    return [(r.hp_delta, round(r.elapsed_seconds, 2)) for r in (fight(OURS, THEIRS, seed=s, params=params)
                                                                for s in range(n))]


class TestCombatJitter(unittest.TestCase):
    def test_zero_jitter_is_the_old_engine(self) -> None:
        base = default_combat_params().to_dict()
        old = {k: v for k, v in base.items() if k not in ("tempo_jitter", "start_jitter")}
        zero = dict(base, tempo_jitter=0.0, start_jitter=0.0)
        self.assertEqual(outcomes(parse_combat_params(old)), outcomes(parse_combat_params(zero)))

    def test_jitter_spreads_fights_and_round_trips(self) -> None:
        base = default_combat_params().to_dict()
        p = parse_combat_params(dict(base, tempo_jitter=0.5, start_jitter=0.3))
        self.assertEqual((p.to_dict()["tempo_jitter"], p.to_dict()["start_jitter"]), (0.5, 0.3))
        calm = outcomes(parse_combat_params(dict(base, tempo_jitter=0.0)))
        noisy = outcomes(p)
        self.assertGreater(len({t for _, t in noisy}), len({t for _, t in calm}))
        self.assertEqual(noisy, outcomes(p))  # still reproducible per seed

    def test_asset_enables_jitter_for_training_but_planning_drops_it(self) -> None:
        asset = json.loads((ROOT / "assets/combat_params_s12.json").read_text(encoding="utf-8"))
        self.assertEqual(asset["params"]["tempo_jitter"], 0.5)
        self.assertEqual(default_combat_params().tempo_jitter, 0.5)
        plan = mt_search.planning_params()
        self.assertEqual((plan.tempo_jitter, plan.start_jitter), (0.0, 0.0))
        self.assertEqual(plan.hit_speed_mult, default_combat_params().hit_speed_mult)
        seen = {}
        with patch.object(mt_search, "_fight", side_effect=lambda *a, **k: seen.update(k)):
            mt_search.fight(OURS, THEIRS, seed=1)
        self.assertIs(seen["params"], plan)


if __name__ == "__main__":
    unittest.main()
