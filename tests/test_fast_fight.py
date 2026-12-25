"""The Go twin of the combat engine must fight exactly like mt_combat, and may never stop the bot."""
import random
import unittest
from pathlib import Path
from unittest.mock import patch

import mt_fast_fight
import mt_last_look
from mt_combat import SPECIAL, Side, fight
from mt_data import ITEMS, TROOPS
from mt_fast_fight import PROGRAM, FastFight, same
from mt_sim import SimUnit
from mt_sim_data import MODIFIER_SIM_SPECS

BUILD = 'go build -C tools/fastfight -ldflags "-s -w" -o ../../assets/fastfight.exe .'
RULERS = ("", "dagger_duchess", "royale_king", "barbarian_king", "goblin_queen", "grand_warden", "ronin",
          "battle_machine", "tomb_queen", "elixir_loong", "spirit_empress", "echo_sage")
SHIELDS = ("rage", "star", "slow", "lava")


def board(rng):
    troops = list(TROOPS) if rng.random() < .5 else rng.sample(list(TROOPS), 5)
    placed = [s for s in SPECIAL if s not in ("queen", "skeleton")]
    items = [*ITEMS, "unknown_item", "dagger"]
    cells = rng.sample([(r, c) for r in range(4) for c in range(5)], rng.randint(1, 9))
    return [SimUnit(rng.choice(placed if rng.random() < .12 else troops), rng.choice((1, 1, 2, 2, 3, 3, 4)), c,
                    items=(rng.choice(items),) if rng.random() < .25 else (),
                    tile=rng.choice(("jump", "cursed", "invisibility")) if rng.random() < .08 else None,
                    card_level=rng.choice((None, 9, 12, 14, 15, 16))) for c in cells]


@unittest.skipUnless(PROGRAM.is_file(), f"build it first: {BUILD}")
class SameFights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = FastFight(threads=2)
        cls.addClassCleanup(cls.engine.close)

    def test_random_boards_fight_exactly_like_the_python_engine(self):
        rng = random.Random(23)
        for case in range(250):
            ours, theirs = board(rng), board(rng)
            sides = (Side(rng.choice(RULERS), rng.randint(0, 5), rng.choice((0., .03, .2)), rng.choice(SHIELDS)),
                     Side(rng.choice(RULERS), rng.randint(0, 5), rng.choice((0., .1)), rng.choice((*SHIELDS, None))))
            modifier, seed = rng.choice((None, None, *MODIFIER_SIM_SPECS)), rng.choice((0, 7717, 2 ** 33 + 7, -5))
            for k, row in enumerate(self.engine.fights(ours, theirs, modifier, sides, seed, 3)):
                result = fight(ours, theirs, seed=seed + k, modifier=modifier, context=sides)
                self.assertTrue(same(row, result), (case, k, ours, theirs, modifier, sides, row, result))

    def test_every_troop_and_building(self):
        for tid in (*TROOPS, *(s for s in SPECIAL if s not in ("queen", "skeleton"))):
            for stars in (1, 4):
                ours = [SimUnit(tid, stars, (1, 2)), SimUnit("archer", 2, (3, 1)), SimUnit("knight", 2, (0, 3))]
                theirs = [SimUnit("pekka", 2, (0, 2)), SimUnit("musketeer", 2, (3, 2)), SimUnit("bomber", 2, (3, 3))]
                for k, row in enumerate(self.engine.fights(ours, theirs, None, None, 11, 4)):
                    self.assertTrue(same(row, fight(ours, theirs, seed=11 + k)), (tid, stars, k))

    def test_chances_are_the_shares_of_the_same_fights(self):
        rng = random.Random(4)
        teams, enemy = [board(rng) for _ in range(5)], board(rng)
        win, swing = self.engine.results(teams, enemy, "last_stand", None, 90, 25)
        for team, w, d in zip(teams, win, swing):
            deltas = [fight(team, enemy, seed=90 + k, modifier="last_stand").hp_delta for k in range(25)]
            self.assertAlmostEqual(w, sum(1. if x > 0 else .5 if x == 0 else 0. for x in deltas) / 25)
            self.assertAlmostEqual(d, sum(deltas) / 25)
        self.assertEqual(self.engine.results([], enemy), ([], []))


class NeverInTheWay(unittest.TestCase):
    def test_no_program_or_switched_off(self):
        with patch.object(mt_fast_fight, "PROGRAM", Path("no/such/program.exe")):
            self.assertIsNone(FastFight.open())
        with patch.dict("os.environ", MT_FAST_FIGHT="0"):
            self.assertIsNone(FastFight.open())

    @unittest.skipUnless(PROGRAM.is_file(), f"build it first: {BUILD}")
    def test_an_engine_with_other_rules_is_refused(self):
        real = mt_fast_fight.fight
        with patch.object(mt_fast_fight, "fight", lambda *a, seed=0, **k: real(*a, seed=seed + 1, **k)):
            self.assertIsNone(FastFight.open())

    @unittest.skipUnless(PROGRAM.is_file(), f"build it first: {BUILD}")
    def test_a_dead_engine_raises_and_the_last_look_goes_on_without_it(self):
        ours = [SimUnit("knight", 1, (0, 2), items=("dagger",)), SimUnit("musketeer", 3, (3, 2)),
                SimUnit("mega_knight", 2, (1, 1)), SimUnit("archer", 1, (3, 0))]
        theirs = [SimUnit("pekka", 2, (0, 2)), SimUnit("knight", 2, (0, 1)), SimUnit("musketeer", 2, (3, 2)),
                  SimUnit("witch", 2, (3, 3))]
        engine = FastFight(threads=1)
        engine.close()
        engine._process.wait(5)
        with self.assertRaises(RuntimeError):
            engine.results([ours], theirs)
        with patch.object(mt_last_look, "_ENGINE", engine):
            found = mt_last_look.better_carrier(ours, theirs, fast=engine)
            self.assertIsNone(mt_last_look.engine(), "a broken engine must not be asked again")
        self.assertEqual(found, mt_last_look.better_carrier(ours, theirs))


if __name__ == "__main__":
    unittest.main()
