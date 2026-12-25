"""Regression and fidelity tests for Dec 14 simulator fixes (mt_combat, mt_sim, mt_league_env, combat_data_v3)."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from contracts import HexCoord, OwnedUnit
from mt_brain import RoyaleKingBrain
from mt_combat import Combat, Side, Unit, fight
from mt_league_env import FourPlayerLobbyEnv
from mt_sim import SimUnit, _compile_setup, _run_compiled, _run_fast_core, simulate_round
from mt_sim_data import BUILDING_SIM_SPECS, TROOP_SIM_SPECS, get_troop_sim_spec
from tools.combat_data_v3 import DEFAULT_LABEL_PATHS, SEALED_HOLDOUT_SESSION, collect_dataset
from tests.recordings import needs_sessions


def _u(tid: str, stars: int = 1, r: int = 0, c: int = 2, item: str | None = None, is_building: bool = False) -> SimUnit:
    return SimUnit(tid, stars, (r, c), (item,) if item else (), is_building=is_building)


class TestDaggerChargesAndRulerTraits(unittest.TestCase):
    def test_fixed_timer_cast_does_not_consume_dagger_charges(self) -> None:
        battle = Combat(
            ([_u("knight", 2, 0, 2, "dagger")], [_u("trait_dummy", 4, 0, 2), _u("mortar", 4, 0, 3)]),
            None,
            1,
            None,
            (None, None),
            (None, None),
            None,
            params={},
        )
        knight = battle.sides[0][0]
        enemies = battle.enemies(knight)
        self.assertEqual(knight.uses, 0)
        self.assertAlmostEqual(knight.speed(0.0), 2.8)

        # Casting fixed-timer abilities (e.g. Knight taunt, PEKKA slash) must NOT burn dagger charges.
        for _ in range(10):
            battle.cast(knight, enemies)
        self.assertEqual(knight.uses, 0)
        self.assertAlmostEqual(knight.speed(0.0), 2.8)

        # Normal attacks DO consume the 8 dagger charges.
        for k in range(8):
            self.assertAlmostEqual(knight.speed(0.0), 2.8)
            battle.attack(knight, enemies[0], enemies)
            self.assertEqual(knight.uses, k + 1)
        self.assertAlmostEqual(knight.speed(0.0), 1.0)

    def test_pekka_cast_and_goblin_machine_rockets_do_not_consume_dagger_charges(self) -> None:
        battle = Combat(
            ([_u("pekka", 2, 0, 2, "dagger")], [_u("trait_dummy", 4, 0, 2), _u("mortar", 4, 0, 3)]),
            None,
            2,
            None,
            (None, None),
            (None, None),
            None,
            params={},
        )
        pekka = battle.sides[0][0]
        battle.cast(pekka, battle.enemies(pekka))
        self.assertEqual(pekka.uses, 0)

        gm_battle = Combat(
            ([_u("goblin_machine", 2, 0, 2, "dagger")], [_u("trait_dummy", 4, 0, 2), _u("mortar", 4, 0, 3)]),
            None,
            2,
            None,
            (None, None),
            (None, None),
            None,
            params={},
        )
        gm = gm_battle.sides[0][0]
        gm_battle.event("rocket", gm, None)
        self.assertEqual(gm.uses, 0)

    def test_ruler_trait_bonus_preserved_on_partial_override_and_not_double_counted(self) -> None:
        # Goblin Queen (+1 goblin) with 1 stab_goblin reaches 2-goblin even when partial dummy trait passed.
        b_partial = Combat(
            ([_u("stab_goblin", 1, 0, 2)], [_u("knight", 1, 0, 2)]),
            (Side("goblin_queen"), Side()),
            1,
            None,
            ({"forest": 2}, None),
            (None, None),
            None,
            params={},
        )
        self.assertEqual(b_partial.sides[0][0].tiers["goblin"], 1)

        # Full trait dict from league env already includes +1 goblin (total=3 for 2 goblins + ruler) -> tier 1, NOT tier 2!
        b_full = Combat(
            ([_u("stab_goblin", 1, 0, 2), _u("spear_goblin", 1, 3, 2)], [_u("knight", 1, 0, 2)]),
            (Side("goblin_queen"), Side()),
            1,
            None,
            ({"goblin": 3, "assassin": 1, "blaster": 1}, None),
            (None, None),
            None,
            params={},
        )
        self.assertEqual(b_full.sides[0][0].tiers["goblin"], 1)

        # Barbarian King (+1 clan) with 1 archer reaches 2-clan on partial override and does not double-count on full dict.
        b_bk = Combat(
            ([_u("archer", 1, 3, 2)], [_u("knight", 1, 0, 2)]),
            (Side("barbarian_king"), Side()),
            1,
            None,
            ({"tank": 2}, None),
            (None, None),
            None,
            params={},
        )
        self.assertEqual(b_bk.sides[0][0].tiers["clan"], 1)


class TestGrandWardenShieldTypes(unittest.TestCase):
    def test_warden_schedules_at_5s_and_15s_and_applies_all_shield_types(self) -> None:
        b0 = Combat(
            ([_u("knight", 2, 0, 2)], [_u("knight", 2, 0, 2)]),
            (Side("grand_warden", shield="rage"), Side()),
            1,
            None,
            (None, None),
            (None, None),
            None,
            params={},
        )
        warden_times = sorted(ev[0] for ev in b0.queue if ev[2] == "warden" and ev[3] == 0)
        self.assertEqual(warden_times, [5.0, 15.0])

        for shield_kind in ("rage", "slow", "star", "lava", None):
            with self.subTest(shield=shield_kind):
                b = Combat(
                    ([_u("knight", 1, 0, 2), _u("archer", 1, 1, 2)], [_u("pekka", 2, 0, 2)]),
                    (Side("grand_warden", shield=shield_kind), Side()),
                    1,
                    None,
                    (None, None),
                    (None, None),
                    None,
                    params={"crit_chance": 0.0},
                )
                k = b.sides[0][0]
                a = b.sides[0][1]
                en = b.sides[1][0]
                k.hp = k.maximum * 0.5  # lowest HP%
                b.t = 5.0
                b.event("warden", 0, None)
                self.assertTrue(k.warden)
                self.assertGreater(k.shield, 0.0)
                # Break the warden shield with lethal-to-shield hit
                sh_amt = k.shield
                b.hit(en, k, sh_amt + 1.0, true=True)
                self.assertFalse(k.warden)
                self.assertGreater(b.progress[0], 0)
                if shield_kind in ("rage", None):
                    self.assertGreater(k.rage, 5.0)
                    self.assertGreater(a.rage, 5.0)
                elif shield_kind == "star":
                    self.assertEqual(k.i, 1)  # upgraded 1* -> 2*
                    self.assertEqual(a.i, 1)
                elif shield_kind == "slow":
                    self.assertGreater(en.slow, 5.0)
                elif shield_kind == "lava":
                    self.assertEqual(en.lava, 1)
                    self.assertTrue(any(ev[2] == "lava" and ev[3] is en for ev in b.queue))


class TestTheEchoAndMagicArcher(unittest.TestCase):
    def test_the_echo_stays_alive_after_cast_and_deals_minus_one_hp(self) -> None:
        # Mirroring a recorded endgame: lone 2* the_echo casts at 8s against lone firecracker,
        # kills firecracker, stays alive (no self-suicide!), and deals -1 HP loss (0 enemy troops + 1 base).
        trace = []
        res = fight(
            [_u("firecracker", 1, 3, 0)],
            [_u("the_echo", 2, 3, 4, is_building=True)],
            seed=1,
            context=(Side("dagger_duchess"), Side("echo_sage")),
            trace=trace,
            params={},
        )
        self.assertFalse(res.win)
        self.assertEqual(res.hp_delta, -1)
        self.assertEqual(res.remaining_allies, 0)
        self.assertEqual(res.remaining_enemies, 0)
        self.assertEqual(res.ruler_progress[1], 1)
        self.assertFalse(any(e[2] == "the_echo" and e[3] == "ko" for e in trace))

    def test_the_echo_single_target_below_4star_and_aoe_at_4star(self) -> None:
        # 2* Echo hits only the single nearest enemy even when 2 enemies are adjacent.
        b2 = Combat(
            ([_u("knight", 2, 0, 2), _u("knight", 2, 0, 3)], [_u("the_echo", 2, 3, 4, is_building=True)]),
            (Side(), Side("echo_sage")),
            1,
            None,
            (None, None),
            (None, None),
            None,
            params={},
        )
        echo2 = b2.sides[1][0]
        b2.cast(echo2, b2.enemies(echo2))
        self.assertEqual(len(b2.sides[0]), 1)
        self.assertGreater(echo2.hp, 0)

        # 4* Echo wipes adjacent cluster (radius 1 around nearest enemy) and stays alive.
        b4 = Combat(
            ([_u("knight", 2, 0, 2), _u("knight", 2, 0, 3)], [_u("the_echo", 4, 3, 4, is_building=True)]),
            (Side(), Side("echo_sage")),
            1,
            None,
            (None, None),
            (None, None),
            None,
            params={},
        )
        echo4 = b4.sides[1][0]
        b4.cast(echo4, b4.enemies(echo4))
        self.assertEqual(len(b4.sides[0]), 0)
        self.assertGreater(echo4.hp, 0)
        self.assertEqual(b4.progress[1], 2)

    def test_magic_archer_and_bomber_bounce_distinct_targets_only(self) -> None:
        # 3* Magic Archer bounces up to 4 times, but with only 2 enemies present must hit each enemy ONCE (not ping-pong 5 times!).
        trace = []
        b = Combat(
            ([_u("magic_archer", 3, 3, 2)], [_u("trait_dummy", 4, 0, 2), _u("trait_dummy", 4, 0, 3)]),
            None,
            1,
            None,
            (None, None),
            (None, None),
            trace,
            params={"crit_chance": 0.0},
        )
        ma = b.sides[0][0]
        ma.hits = 2  # next hit triggers 3* Magic Archer ability (threshold 3)
        b.attack(ma, b.sides[1][0], b.enemies(ma))
        dmg_events = [e for e in trace if e[2] == "magic_archer" and e[3] == "damage"]
        self.assertEqual(len(dmg_events), 2)


class TestFastSimS12Alignment(unittest.TestCase):
    def test_mt_sim_has_the_echo_and_s12_knight_archer(self) -> None:
        self.assertIn("the_echo", BUILDING_SIM_SPECS)
        self.assertEqual(get_troop_sim_spec("the_echo").troop_id, "the_echo")
        self.assertEqual(get_troop_sim_spec("the_echo", is_building=True).ability_type, "echo_strike")

        # Knight no longer has fake S11 start_shield; Archer no longer has fake S11 split_shot.
        self.assertEqual(TROOP_SIM_SPECS["knight"].ability_type, "none")
        self.assertEqual(TROOP_SIM_SPECS["archer"].ability_type, "archer_focus")

        # Solo Knight without Tank trait starts with 0 shield in mt_sim!
        ar_k = _compile_setup([_u("knight", 1, 0, 2)], [_u("barbarian", 1, 0, 2)], None, None, None, None, None)
        self.assertEqual(ar_k.init_shield[0], 0.0)

        # Archer focus fast-core vs compiled parity holds bit-for-bit.
        ar_a = _compile_setup(
            [_u("archer", 2, 3, 2), _u("knight", 1, 0, 2)],
            [_u("giant", 1, 0, 2), _u("spear_goblin", 1, 3, 2)],
            None,
            None,
            None,
            None,
            None,
        )
        self.assertTrue(ar_a.use_fast_core)
        for s in range(10):
            rf = _run_fast_core(ar_a, s, False)
            rc = _run_compiled(ar_a, s, in_place=False)
            self.assertEqual((rf.win, rf.hp_delta, rf.remaining_allies, rf.remaining_enemies),
                             (rc.win, rc.hp_delta, rc.remaining_allies, rc.remaining_enemies))

    def test_mt_sim_the_echo_fires_on_schedule_and_wins_lone_echo_endgame(self) -> None:
        # 4* Echo at backline fires at 3s and kills lone opposing unit, staying alive.
        res = simulate_round(
            [_u("giant", 2, 0, 2)],
            [_u("the_echo", 4, 3, 4, is_building=True)],
            seed=1,
        )
        self.assertFalse(res.win)
        self.assertLess(res.hp_delta, 0)
        self.assertAlmostEqual(res.elapsed_seconds or 0.0, 3.0, delta=0.15)


class TestLeagueEnvGhostPairingAndWarden(unittest.TestCase):
    def test_three_player_ghost_pairs_against_eliminated_seat_frozen_board(self) -> None:
        env = FourPlayerLobbyEnv(
            [RoyaleKingBrain(load_default_nnue=False) for _ in range(4)],
            rulers=("dagger_duchess", "grand_warden", "echo_sage", "royale_king"),
            arena_modifier="last_stand",
            seed=101,
            max_rounds=1,
        )
        # Set up seat 3 as eliminated with a known frozen board, and verify pool return + ghost snapshot.
        dead = env.seats[3]
        dead.state.board = {
            HexCoord(0, 2): OwnedUnit("knight", 2, pool_copies=2),
            HexCoord(3, 2): OwnedUnit("archer", 2, pool_copies=2),
        }
        dead.pool_backed_copies = {"knight": 2, "archer": 2}
        dead.state.player_hp = 0
        dead.alive = False
        dead.elimination_order = 1
        env._release_eliminated_player_pool(dead)

        # Active board cleared after returning pool copies, while frozen ghost_board preserved.
        self.assertEqual(dead.state.board, {})
        self.assertEqual(len(dead.ghost_board), 2)
        self.assertEqual(dead.ghost_board[HexCoord(0, 2)].troop_id, "knight")
        self.assertEqual(dead.ghost_board[HexCoord(3, 2)].troop_id, "archer")

        # Run 1 round with 3 alive seats (0, 1, 2) and 1 eliminated seat (3).
        observed_next_opps: dict[int, list[tuple[int, bool, int]]] = {}
        orig_build = env._build_observation

        def _spy_build(rt, *, round_number, next_opp_seat, time_left, scouted_seat=None):
            obs = orig_build(
                rt,
                round_number=round_number,
                next_opp_seat=next_opp_seat,
                time_left=time_left,
                scouted_seat=scouted_seat,
            )
            nxt = [o for o in obs.opponents if o.is_next_opponent]
            observed_next_opps[rt.seat] = [(o.slot, o.alive, o.hp) for o in nxt]
            return obs

        sim_pairings = []
        orig_sim = simulate_round

        def _spy_sim(ua, ub, **kw):
            sim_pairings.append((ua, ub, kw.get("context")))
            return orig_sim(ua, ub, **kw)

        with patch.object(env, "_build_observation", side_effect=_spy_build), \
             patch("mt_league_env.simulate_round", side_effect=_spy_sim):
            env.run_match()

        # Exactly one alive seat was paired against dead seat 3 (alive=False, hp=0, is_next_opponent=True).
        ghost_targets = [
            seat for seat, nxt_list in observed_next_opps.items()
            if nxt_list == [(3, False, 0)]
        ]
        self.assertEqual(len(ghost_targets), 1)
        # And the ghost combat actually received the dead seat's 2 frozen ghost units!
        ghost_combats = [ub for _ua, ub, ctx in sim_pairings if ctx and ctx[1].ruler == "royale_king"]
        self.assertEqual(len(ghost_combats), 1)
        self.assertEqual({u.troop_id for u in ghost_combats[0]}, {"knight", "archer"})

        # Scouting the dead ghost seat returns its frozen ghost board without polluting alive pool counts.
        scout_seat = ghost_targets[0]
        env.seats[scout_seat].pending_quests.clear()
        env._sync_scout_intel(env.seats[scout_seat], 3, 2)
        obs_scout = orig_build(env.seats[scout_seat], round_number=2, next_opp_seat=3, time_left=20, scouted_seat=3)
        self.assertEqual({s.troop_id for s in obs_scout.scouted_board_slots.values()}, {"knight", "archer"})
        self.assertEqual({tid for tid, _ in env.seats[scout_seat].scouted[3]}, {"knight", "archer"})
        self.assertEqual(env.seats[scout_seat].state.opponent_pool_taken, {})

        # Grand Warden combat_side passes rt.shield and quest progress tracks shield breaks.
        gw = env.seats[1]
        self.assertIn(gw.shield, ("rage", "slow", "star", "lava"))
        self.assertEqual(gw.combat_side().shield, gw.shield)
        env._apply_combat_start_and_combat_elixir(
            gw, won=True, ticks=50, enemies_defeated=1, first_kill_tid="knight", ruler_progress=2
        )
        self.assertGreaterEqual(gw.ability_progress, 2)
        self.assertGreaterEqual(len(gw.pending_quests) + gw.quests_claimed, 1)


class TestCombatDataV3S1AndHoldoutExclusion(unittest.TestCase):
    @needs_sessions
    def test_default_dev_dataset_preserves_169_and_adds_reviewed_late_fights(self) -> None:
        rows, _rev, rep = collect_dataset(label_paths=DEFAULT_LABEL_PATHS, include_sealed_holdout_only=False)
        late = [r for r in rows if str(r["label_source"]).endswith("duchess_late_88.json")]
        self.assertEqual(rep["accepted"] - len(late), 169)
        self.assertEqual(len(late), 88)
        self.assertEqual(sum(r["outcome"] == "win" for r in late), 37)
        self.assertTrue(all(not r["assisted"] and r["prev_round"] >= 5 for r in late))
        self.assertEqual(len({r["frame_sha256"] for r in rows}), len(rows))
        self.assertEqual(len({r["session"] for r in late}), 7)
        self.assertTrue(rep["holdout_excluded"])
        self.assertIn(SEALED_HOLDOUT_SESSION, rep["sessions_skipped_holdout"])
        self.assertTrue(all(r["session"] != SEALED_HOLDOUT_SESSION for r in rows))
        self.assertEqual(rep["accepted_by_session"].get("session_rec27"), 31)
        self.assertEqual(rep["accepted_by_session"].get("session_rec28"), 20)


if __name__ == "__main__":
    unittest.main()
