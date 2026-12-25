import unittest

from mt_combat import Combat, FIXED, HIT, SPECIAL, Side, Unit, fight
from mt_data import TRAITS, TROOPS
from mt_rules import REFERENCE, effective_sell_refund
from mt_sim import SimUnit


def u(tid, stars=1, r=0, c=2, item=None):
    return SimUnit(tid, stars, (r, c), (item,) if item else ())


class TroopReferenceAndEconomyTests(unittest.TestCase):
    def test_stats_match_reference_all_troops_all_stars(self):
        self.assertEqual(len(TROOPS), 29)
        for tid in TROOPS:
            ref = REFERENCE[tid]
            for idx in range(4):
                with self.subTest(troop=tid, stars=idx + 1):
                    unit = Unit(0, tid, idx, 12)
                    self.assertEqual(unit.maximum, ref["hp"][idx])
                    self.assertEqual(unit.power, ref["damage"][idx])
                    self.assertEqual(unit.interval, ref["hit_speed"])
                    self.assertEqual(unit.reach, ref["range"])

    def test_spear_goblin_sell_refund_all_stars(self):
        for stars, bonus in ((1, 1), (2, 2), (3, 4), (4, 8)):
            with self.subTest(stars=stars):
                self.assertEqual(
                    effective_sell_refund("spear_goblin", stars),
                    effective_sell_refund("knight", stars) + bonus,
                )


class FixedCastTroopAbilityTests(unittest.TestCase):
    def test_fixed_cast_troops_all_stars(self):
        for tid, timers in FIXED.items():
            if tid not in TROOPS:
                continue
            for idx, expected_t in enumerate(timers):
                stars = idx + 1
                with self.subTest(troop=tid, stars=stars):
                    trace = []
                    ours = [u(tid, stars, 0, 2)]
                    if tid == "mini_pekka":
                        ours.append(u("knight", 1, 0, 0))
                    # Stationary mortar at opp(0,2) (dist 1, inside mortar deadzone < 2) + trait_dummy
                    # keep the enemy side alive and non-lethal while our unit casts on schedule.
                    theirs = [u("trait_dummy", 4, 0, 2), u("mortar", 4, 0, 3)]
                    res = fight(
                        ours,
                        theirs,
                        seed=42,
                        traits=({"tank": 6}, {"tank": 6}),
                        trace=trace,
                        params={},
                    )
                    casts = [e for e in trace if e[1] == 0 and e[2] == tid and e[3] == "cast"]
                    self.assertTrue(casts, f"{tid} {stars}* did not cast")
                    self.assertAlmostEqual(casts[0][0], expected_t, places=4)
                    if tid == "witch":
                        summons = [e for e in trace if e[1] == 0 and e[2] == "witch" and e[3] == "summon" and abs(e[0] - expected_t) < 1e-4]
                        self.assertEqual(len(summons), (2, 3, 4, 8)[idx])
                    elif tid == "mini_pekka":
                        self.assertEqual(len(casts), 1)
                    self.assertLessEqual(res.elapsed_seconds, 30.0)


class HitTriggerTroopAbilityTests(unittest.TestCase):
    def test_hit_trigger_troops_all_stars(self):
        for tid, thresholds in HIT.items():
            for idx, req_hits in enumerate(thresholds):
                stars = idx + 1
                with self.subTest(troop=tid, stars=stars):
                    trace = []
                    ours = [u(tid, stars, 0, 2)]
                    # Stationary targets at dist 1 (within mortar deadzone < 2) so our 1* troops survive 6+ hits.
                    theirs = [u("trait_dummy", 4, 0, 2), u("mortar", 4, 0, 3)]
                    res = fight(
                        ours,
                        theirs,
                        seed=7,
                        traits=({"tank": 6}, {"tank": 6}),
                        trace=trace,
                        params={},
                    )
                    abilities = [e for e in trace if e[1] == 0 and e[2] == tid and e[3] == "ability"]
                    self.assertTrue(abilities, f"{tid} {stars}* did not trigger ability")
                    first_ab_t = abilities[0][0]
                    interval = REFERENCE[tid]["hit_speed"]
                    expected_t = 0.2 + (req_hits - 1) * interval
                    self.assertAlmostEqual(first_ab_t, expected_t, places=3)
                    if tid == "stab_goblin":
                        self.assertEqual(res.combat_elixir[0], 1 << idx)

    def test_valkyrie_dagger_accelerates_spin(self):
        for stars in range(1, 5):
            with self.subTest(stars=stars):
                trace_plain, trace_dag = [], []
                theirs = [u("trait_dummy", 4, 0, 2), u("mortar", 4, 0, 3)]
                fight([u("valkyrie", stars, 0, 2)], theirs, seed=1, traits=({"tank": 6}, {"tank": 6}), trace=trace_plain)
                fight([u("valkyrie", stars, 0, 2, "dagger")], theirs, seed=1, traits=({"tank": 6}, {"tank": 6}), trace=trace_dag)
                t_plain = next(e[0] for e in trace_plain if e[2] == "valkyrie" and e[3] == "ability")
                t_dag = next(e[0] for e in trace_dag if e[2] == "valkyrie" and e[3] == "ability")
                self.assertLess(t_dag, t_plain)
                spins_dag = [e for e in trace_dag if e[1] == 0 and e[2] == "valkyrie" and e[3] == "damage" and e[0] > t_dag]
                self.assertGreaterEqual(len(spins_dag), 4)

    def test_dart_goblin_poison_ticks_scale_with_stars(self):
        for idx, pct in enumerate((0.01, 0.02, 0.03, 0.05)):
            with self.subTest(stars=idx + 1):
                trace = []
                # Enemy trait_dummy is unshielded so true poison ticks appear directly in damage trace.
                theirs = [u("trait_dummy", 4, 0, 2), u("mortar", 4, 0, 3)]
                fight([u("dart_goblin", idx + 1, 0, 2)], theirs, seed=1, traits=({"tank": 6}, {}), trace=trace, params={})
                ab_t = next(e[0] for e in trace if e[2] == "dart_goblin" and e[3] == "ability")
                expected_tick = round(SPECIAL["trait_dummy"][0][3] * pct, 2)
                poison_ticks = [
                    e for e in trace
                    if e[2] == "dart_goblin" and e[3] == "damage"
                    and e[0] >= ab_t + 1.0 - 1e-4 and abs(e[4] - expected_tick) < 0.02
                ]
                self.assertTrue(poison_ticks, f"No poison tick of {expected_tick} for {idx + 1}* dart_goblin")


class DirectAndDeathTroopAbilityTests(unittest.TestCase):
    def test_musketeer_triple_snipe_all_stars(self):
        for idx in range(4):
            with self.subTest(stars=idx + 1):
                trace = []
                # Unshielded enemy at opp(2,2) within snipe range 6 so damage isn't absorbed by shield.
                theirs = [u("trait_dummy", 4, 2, 2), u("mortar", 4, 0, 2)]
                fight([u("musketeer", idx + 1, 0, 2)], theirs, seed=1, traits=({"tank": 6}, {}), trace=trace, params={})
                snipes = [e for e in trace if e[2] == "musketeer" and e[3] == "damage" and e[0] <= 0.61]
                self.assertEqual([round(e[0], 2) for e in snipes], [0.0, 0.3, 0.6])
                mult = 3 if idx == 3 else 2
                base = round(REFERENCE["musketeer"]["damage"][idx] * mult, 2)
                self.assertIn(snipes[0][4], (base, round(base * 1.5, 2)))

    def test_dark_prince_start_charge_all_stars(self):
        expected_dmg = (182, 273, 409, 613)
        for idx, dmg in enumerate(expected_dmg):
            with self.subTest(stars=idx + 1):
                trace = []
                theirs = [u("trait_dummy", 4, 0, 2), u("mortar", 4, 0, 3)]
                fight([u("dark_prince", idx + 1, 0, 2)], theirs, seed=1, traits=({"tank": 6}, {}), trace=trace, params={})
                charges = [e for e in trace if e[2] == "dark_prince" and e[3] == "damage" and e[0] == 0.0]
                self.assertTrue(charges)
                self.assertIn(charges[0][4], (dmg, round(dmg * 1.5, 2)))

    def test_giant_skeleton_death_bomb_all_stars(self):
        for idx in range(4):
            with self.subTest(stars=idx + 1):
                trace = []
                fight([u("giant_skeleton", idx + 1, 0, 2)], [u("pekka", 4, 0, 2)], seed=1, trace=trace, params={})
                ko_t = next(e[0] for e in trace if e[2] == "giant_skeleton" and e[3] == "ko")
                bombs = [e for e in trace if e[2] == "giant_skeleton" and e[3] == "damage" and e[0] > ko_t]
                self.assertTrue(bombs)
                self.assertAlmostEqual(bombs[0][0] - ko_t, 1.5, places=4)
                base = 200 * (1 << idx)
                self.assertIn(bombs[0][4], (base, round(base * 1.5, 2)))

    def test_firecracker_cone_splash_all_stars(self):
        for idx in range(4):
            with self.subTest(stars=idx + 1):
                trace = []
                # Stationary front target at opp(0,2) and stationary rear cone target at opp(2,2) + mortar at opp(0,1).
                theirs = [u("trait_dummy", 4, 0, 2), u("trait_dummy", 4, 2, 2), u("mortar", 4, 0, 3)]
                fight([u("firecracker", idx + 1, 0, 2)], theirs, seed=1, traits=({"tank": 6}, {}), trace=trace, params={})
                dmg_events = [e for e in trace if e[2] == "firecracker" and e[3] == "damage" and abs(e[0] - 0.2) < 1e-4]
                self.assertEqual(len(dmg_events), 2)

    def test_executioner_boomerang_return_all_stars(self):
        for idx in range(4):
            with self.subTest(stars=idx + 1):
                trace = []
                theirs = [u("trait_dummy", 4, 0, 2), u("mortar", 4, 0, 3)]
                fight([u("executioner", idx + 1, 0, 2)], theirs, seed=1, traits=({"tank": 6}, {}), trace=trace, params={})
                hits = [e for e in trace if e[2] == "executioner" and e[3] == "damage"]
                self.assertGreaterEqual(len(hits), 2)
                self.assertAlmostEqual(hits[0][0], 0.2, places=4)
                self.assertAlmostEqual(hits[1][0], 0.5, places=4)

    def test_goblin_demolisher_rush_and_self_destruct_all_stars(self):
        expected_dmg = (400, 600, 1200, 4000)
        for idx, dmg in enumerate(expected_dmg):
            with self.subTest(stars=idx + 1):
                trace = []
                ours = [u("goblin_demolisher", idx + 1, 0, 2)]
                theirs = [u("knight", 4, 0, 2), u("trait_dummy", 4, 0, 1)]
                fight(ours, theirs, seed=1, trace=trace, params={})
                self_ko = [e for e in trace if e[2] == "goblin_demolisher" and e[3] == "ko" and e[4] == "goblin_demolisher"]
                self.assertTrue(self_ko, f"Demolisher {idx + 1}* did not self-destruct")
                boom = [e for e in trace if e[2] == "goblin_demolisher" and e[3] == "damage" and abs(e[0] - self_ko[0][0]) < 1e-6]
                self.assertTrue(boom)
                self.assertIn(boom[0][4], (dmg, round(dmg * 1.5, 2)))

    def test_skeleton_king_marks_and_summons_on_kill_all_stars(self):
        for idx in range(4):
            with self.subTest(stars=idx + 1):
                trace = []
                ours = [u("skeleton_king", idx + 1, 0, 2)]
                theirs = [u("stab_goblin", 1, 0, 2), u("mortar", 4, 0, 3)]
                fight(ours, theirs, seed=1, traits=({"tank": 6}, {}), trace=trace)
                summons = [e for e in trace if e[2] == "skeleton_king" and e[3] == "summon" and e[4] == "skeleton"]
                self.assertTrue(summons, f"Skeleton King {idx + 1}* did not summon on marked kill")

    def test_golden_knight_chain_dash_on_kill_all_stars(self):
        mults = (2, 2.5, 3, 5)
        for idx, mult in enumerate(mults):
            with self.subTest(stars=idx + 1):
                trace = []
                ours = [u("golden_knight", idx + 1, 0, 2)]
                theirs = [u("stab_goblin", 1, 0, 2), u("trait_dummy", 4, 2, 4), u("mortar", 4, 0, 3)]
                fight(ours, theirs, seed=1, traits=({"tank": 6}, {}), trace=trace)
                ko_t = next(e[0] for e in trace if e[2] == "stab_goblin" and e[3] == "ko")
                dash_hits = [
                    e for e in trace
                    if e[2] == "golden_knight" and e[3] == "damage"
                    and abs(e[0] - ko_t) < 1e-6
                    and e[4] >= REFERENCE["golden_knight"]["damage"][idx] * mult * 0.9
                ]
                self.assertTrue(dash_hits, f"Golden Knight {idx + 1}* did not chain-dash on kill")


class SpecialEntitiesAndTraitsTests(unittest.TestCase):
    def test_all_special_entities(self):
        for tid in SPECIAL:
            with self.subTest(special=tid):
                trace = []
                stars = 4 if tid in ("elixir_collector", "the_echo") else 2
                ours = [u(tid, stars, 0, 2), u("knight", 2, 0, 0)]
                theirs = [u("trait_dummy", 4, 0, 2), u("mortar", 4, 0, 3)]
                res = fight(
                    ours,
                    theirs,
                    seed=3,
                    context=(Side("battle_machine"), Side()),
                    traits=({"tank": 6}, {"tank": 6}),
                    trace=trace,
                )
                self.assertLessEqual(res.elapsed_seconds, 30.0)
                if tid == "elixir_collector":
                    self.assertGreater(res.combat_elixir[0], 0)
                elif tid == "the_echo":
                    self.assertTrue(any(e[2] == "the_echo" and e[3] == "cast" for e in trace))
                elif tid == "tombstone":
                    self.assertTrue(any(e[2] == "tombstone" and e[3] == "summon" for e in trace))
                elif tid == "inferno_tower":
                    # Run unshielded so inferno ramp damage is logged directly.
                    tr_inf = []
                    fight([u("inferno_tower", 2, 0, 2)], [u("trait_dummy", 4, 0, 2), u("mortar", 4, 0, 3)], seed=3, trace=tr_inf)
                    dmgs = [e[4] for e in tr_inf if e[2] == "inferno_tower" and e[3] == "damage"]
                    self.assertGreater(max(dmgs), min(dmgs))

    def test_forest_and_ranger_six_thresholds_and_all_traits(self):
        for count, expected_interval, expected_haste in ((2, 4.5, 0.15), (4, 3.5, 0.30), (6, 2.5, 0.60)):
            with self.subTest(trait="forest", count=count):
                b = Combat(([u("firecracker", 2)], [u("knight", 2)]), None, 1, None, ({"forest": count}, {}), (None, None), None)
                self.assertAlmostEqual(b.sides[0][0].haste, expected_haste)
                forest_events = [ev for ev in b.queue if ev[2] == "forest" and ev[3] == 0]
                self.assertTrue(forest_events)
                self.assertAlmostEqual(forest_events[0][0], expected_interval)

        for count, per_hit in ((2, 0.05), (4, 0.08), (6, 0.12)):
            with self.subTest(trait="ranger", count=count):
                unit = Unit(0, "archer", 0, 12)
                unit.tiers["ranger"] = count // 2
                unit.attacks = 5
                self.assertAlmostEqual(unit.speed(0.0), 1.0 + 5 * per_hit)

        for tr in TRAITS:
            with self.subTest(trait=tr):
                res = fight(
                    [u("knight", 2, 0, 2), u("archer", 2, 2, 2)],
                    [u("knight", 2, 0, 2)],
                    seed=5,
                    traits=({tr: 4}, {tr: 2}),
                )
                self.assertLessEqual(res.elapsed_seconds, 30.0)


if __name__ == "__main__":
    unittest.main()
