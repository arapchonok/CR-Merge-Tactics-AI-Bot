"""Fight tempo read off the health and ability bars of recorded fights (Dec 24)."""
import unittest
from unittest.mock import patch

import mt_combat
import mt_search
from mt_combat import ABILITY_TIME, FIXED, HIT, Combat, Side, default_combat_params, fight, parse_combat_params, quest_seconds
from mt_fast_fight import PROGRAM, FastFight, same
from mt_rules import fast_win
from mt_sim import SimUnit

CALM = dict(default_combat_params().to_dict(), tempo_jitter=0., start_jitter=0., projectile_base=0., projectile_per_hex=0.)
OLD = dict(CALM, windup=0., ability_time=0.)


def duel(unit, params, target=SimUnit("archer", 1, (0, 2))):
    """(time, special) of every attack of ``unit`` on a target that never dies and never acts."""
    battle = Combat(([unit], [target]), None, 5, None, (None, None), (None, None), None, params=parse_combat_params(params))
    (me,), (dummy,) = battle.sides
    dummy.power, dummy.hp, dummy.maximum = 0, 1e9, 1e9
    seen, attack = [], battle.attack

    def spy(u, v, targets, special=None):
        seen.append((battle.t, special))
        attack(u, v, targets, special)

    battle.attack = spy
    battle.run()
    return me, seen


class HitsTakeTheirTime(unittest.TestCase):
    def test_the_first_hit_lands_after_a_full_interval(self):
        me, seen = duel(SimUnit("knight", 1, (0, 2)), CALM)
        self.assertAlmostEqual(seen[0][0], me.interval, places=4)
        self.assertAlmostEqual(seen[1][0], 2 * me.interval, places=4)
        self.assertLess(duel(SimUnit("knight", 1, (0, 2)), OLD)[1][0][0], .2)

    def test_a_walk_starts_the_hit_over(self):
        far = SimUnit("archer", 1, (3, 2))
        params, trace = parse_combat_params(CALM), []
        battle = Combat(([SimUnit("mini_pekka", 1, (0, 2))], [far]), None, 5, None, (None, None), (None, None), trace, params=params)
        me, dummy = battle.sides[0][0], battle.sides[1][0]
        dummy.power, dummy.hp, dummy.maximum = 0, 1e9, 1e9
        battle.run()
        arrived = max(t for t, team, _, event, _ in trace if event == "move" and team == 0)
        first = min(t for t, team, _, event, _ in trace if event == "damage" and team == 0)
        self.assertGreater(first, arrived + me.interval)

    def test_the_bar_fills_with_n_hits_and_the_ability_comes_after_them(self):
        for tid in ("bomber", "princess", "goblin_machine", "archer_queen", "magic_archer", "boss_bandit"):
            for stars in (1, 3):
                me, seen = duel(SimUnit(tid, stars, (2, 2)), CALM)
                n = HIT[tid][stars - 1]
                shots = [special for _, special in seen]
                self.assertEqual(shots[:n + 2], [False] * n + [True, False], (tid, stars))
                pause = seen[n + 1][0] - seen[n][0]
                self.assertAlmostEqual(pause, max(me.interval, ABILITY_TIME[tid]), places=3, msg=(tid, stars))
                self.assertEqual({special for _, special in duel(SimUnit(tid, stars, (2, 2)), OLD)[1]}, {None})

    def test_an_effect_that_stays_costs_no_time(self):
        for tid in ("archer", "valkyrie", "dart_goblin", "barbarian", "stab_goblin"):
            me, seen = duel(SimUnit(tid, 2, (0, 2)), CALM)
            self.assertEqual({special for _, special in seen}, {None}, tid)

    def test_a_timed_ability_postpones_the_next_hit(self):
        me, seen = duel(SimUnit("pekka", 1, (0, 2)), CALM)
        due = FIXED["pekka"][0] * CALM["fixed_timer_mult"]
        after = min(t for t, _ in seen if t > due)
        hits = len([t for t, _ in seen if t < due])
        self.assertAlmostEqual(after, (hits + 1) * me.interval + ABILITY_TIME["pekka"], places=3)
        old = duel(SimUnit("pekka", 1, (0, 2)), OLD)[1]
        self.assertGreater(len(old), len(seen))
        gaps = [b[0] - a[0] for a, b in zip(old, old[1:])]
        self.assertAlmostEqual(max(gaps), min(gaps), places=3)

    def test_a_short_timer_still_leaves_time_for_hits(self):
        for tid in ("pekka", "mega_knight"):            # The giants throw their target away and walk after it.
            slow = duel(SimUnit(tid, 4, (0, 2)), dict(CALM, hit_speed_mult=1.4))[1]
            self.assertGreater(len(slow), 3, tid)       # Its interval is longer than its timer.

    def test_the_ghost_hits_on_while_invisible(self):
        me, seen = duel(SimUnit("royal_ghost", 4, (0, 2)), CALM)
        self.assertGreaterEqual(len(seen), int(29 / me.interval))


class TheOldTempo(unittest.TestCase):
    OURS = (SimUnit("pekka", 2, (0, 2)), SimUnit("bomber", 3, (2, 1)), SimUnit("knight", 2, (0, 1)), SimUnit("princess", 1, (3, 3)))
    THEIRS = (SimUnit("giant", 2, (0, 2)), SimUnit("archer_queen", 2, (3, 1)), SimUnit("witch", 2, (2, 3)), SimUnit("valkyrie", 3, (0, 3)))
    # The engine as it was on Dec 23, seeds 0-5: health points of the result and seconds.
    BEFORE = [(-2, 10.7), (4, 9.295), (2, 14.367), (4, 12.566), (-2, 13.967), (-2, 13.373)]

    def test_zeros_give_the_engine_of_dec_23(self):
        params = dict(default_combat_params().to_dict(), windup=0., ability_time=0.)
        got = [(r.hp_delta, round(r.elapsed_seconds, 3)) for r in (fight(self.OURS, self.THEIRS, seed=s, params=parse_combat_params(params)) for s in range(6))]
        self.assertEqual(got, self.BEFORE)

    def test_switch(self):
        self.assertEqual((default_combat_params().windup, default_combat_params().ability_time), (1., 1.))
        with patch.object(mt_combat, "_DEFAULT_CALIBRATED_CACHE", None), patch.dict("os.environ", MT_FIGHT_TEMPO="0"):
            self.assertEqual((default_combat_params().windup, default_combat_params().ability_time), (0., 0.))

    @unittest.skipUnless(PROGRAM.is_file(), "assets/fastfight.exe is not built")
    def test_the_go_engine_knows_both(self):
        for params in (dict(default_combat_params().to_dict()), dict(default_combat_params().to_dict(), windup=0., ability_time=0.)):
            engine = FastFight(threads=1, params=params)
            self.addCleanup(engine.close)
            for seed, row in enumerate(engine.fights(self.OURS, self.THEIRS, None, (Side(), Side()), 0, 25)):
                self.assertTrue(same(row, fight(self.OURS, self.THEIRS, seed=seed, context=(Side(), Side()), params=parse_combat_params(params))), seed)


class RealSeconds(unittest.TestCase):
    def test_the_ten_second_quest_counts_the_engines_seconds_as_real_ones(self):
        self.assertTrue(fast_win(True, quest_seconds(9.9)))
        self.assertFalse(fast_win(True, quest_seconds(10.1)))
        old = parse_combat_params(OLD)
        self.assertEqual(quest_seconds(7.0, old), 7.0)          # Stretched by mt_rules.SIM_TO_REAL_TIME, as before.
        self.assertIsNone(quest_seconds(None))

    def test_the_forecast_lets_fights_vary(self):
        seen = []
        real = mt_search._fight
        with patch.object(mt_search, "_fight", side_effect=lambda *a, **k: seen.append(k["params"]) or real(*a, **k)):
            mt_search.win_forecast(TheOldTempo.OURS, TheOldTempo.THEIRS, round_number=4, samples=6)
        self.assertGreaterEqual(len(seen), 10)
        self.assertTrue(all(p is default_combat_params() for p in seen))


if __name__ == "__main__":
    unittest.main()
