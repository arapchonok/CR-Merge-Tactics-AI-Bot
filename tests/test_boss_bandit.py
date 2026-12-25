"""Boss Bandit jumps back 3 hexes by herself: the Tank shield stops pushes, not her own jump."""
import random
import unittest

from mt_combat import DIST, Combat, Side, default_combat_params, fight
from mt_fast_fight import FastFight, same
from mt_sim import SimUnit


def scene():
    ours = [SimUnit("pekka", 3, (0, 2)), SimUnit("musketeer", 2, (3, 1))]
    theirs = [SimUnit("boss_bandit", 3, (0, 2)), SimUnit("knight", 2, (0, 4)), SimUnit("valkyrie", 2, (0, 0))]
    return Combat((ours, theirs), (Side(), Side()), 1, None, (None, None), (None, None), None,
                  params=default_combat_params())


class BossBanditTests(unittest.TestCase):
    def test_her_shield_does_not_stop_her_own_jump(self):
        c = scene()
        her, pekka = next(u for u in c.sides[1] if u.tid == "boss_bandit"), c.sides[0][0]
        her.shield, her.tiers["tank"], her.p = 500., 1, 17
        pekka.p = next(p for p in range(40) if DIST[17][p] == 1)
        c.attack(her, pekka, c.enemies(her), True)
        self.assertGreaterEqual(DIST[her.p][pekka.p], 2)

    def test_the_shield_still_stops_a_push(self):
        c = scene()
        her, pekka = next(u for u in c.sides[1] if u.tid == "boss_bandit"), c.sides[0][0]
        her.shield, her.tiers["tank"] = 500., 1
        at = her.p
        c.displace(pekka, her, 3)
        self.assertEqual(her.p, at)

    def test_both_engines_agree(self):
        fast = FastFight.open(threads=1)
        if fast is None:
            self.skipTest("no fast engine")
        self.addCleanup(fast.close)
        rng, sides = random.Random(5), (Side("dagger_duchess"), Side("royale_king"))
        others = ["knight", "valkyrie", "giant", "pekka", "musketeer", "firecracker", "archer", "mega_knight"]
        for _ in range(40):
            teams = []
            for _ in range(2):
                cells = rng.sample([(r, c) for r in range(4) for c in range(5)], 5)
                names = ["boss_bandit", *rng.sample(others, 4)]
                teams.append([SimUnit(t, rng.randint(1, 4), c) for t, c in zip(names, cells)])
            rows = fast.fights(*teams, None, sides, 0, 4)
            self.assertTrue(all(same(row, fight(*teams, seed=k, context=sides)) for k, row in enumerate(rows)))


if __name__ == "__main__":
    unittest.main()
