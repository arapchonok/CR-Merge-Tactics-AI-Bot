"""Comprehensive unit and performance tests for ``mt_sim_data`` and ``mt_sim``."""

from __future__ import annotations

import gc
import random
import time
import unittest

from contracts import HexCoord
from mt_data import BOARD_MODIFIER_IDS, ITEMS, TRAITS, TROOPS
from mt_sim import (
    ARENA_CELLS,
    ARENA_COLS,
    ARENA_ROWS,
    DIST,
    NEIGHBORS,
    MatchupEstimate,
    SimResult,
    SimUnit,
    _compile_setup,
    _run_compiled,
    _run_fast_core,
    estimate_matchup,
    hex_distance,
    opp_to_global,
    player_to_global,
    simulate_round,
)
from mt_sim_data import (
    ALL_BUILDING_AND_DUMMY_IDS,
    BUILDING_SIM_SPECS,
    COMBAT_MODIFIER_IDS,
    ECONOMY_MODIFIER_IDS,
    ITEM_SIM_SPECS,
    MODIFIER_SIM_SPECS,
    TRAIT_SIM_SPECS,
    TROOP_SIM_SPECS,
    get_item_sim_spec,
    get_modifier_sim_spec,
    get_trait_sim_spec,
    get_troop_sim_spec,
    is_non_combatant_id,
    normalize_modifier_id,
    normalize_tile_id,
    sanity_check_catalog,
)


class TestCatalogCompleteness(unittest.TestCase):
    def test_sanity_check_catalog_passes(self) -> None:
        sanity_check_catalog()

    def test_all_troops_buildings_traits_items_modifiers_present(self) -> None:
        self.assertEqual(len(TROOPS), 29)
        for tid in TROOPS:
            self.assertIn(tid, TROOP_SIM_SPECS)
        self.assertIn("unknown", TROOP_SIM_SPECS)

        self.assertEqual(
            ALL_BUILDING_AND_DUMMY_IDS,
            frozenset({"mortar", "x_bow", "tesla", "cannon", "elixir_collector", "trait_dummy"}),
        )
        for bid in ALL_BUILDING_AND_DUMMY_IDS:
            self.assertIn(bid, BUILDING_SIM_SPECS)

        self.assertEqual(len(TRAITS), 12)
        for tr_id, tr_def in TRAITS.items():
            self.assertIn(tr_id, TRAIT_SIM_SPECS)
            self.assertEqual(TRAIT_SIM_SPECS[tr_id].thresholds, tr_def.thresholds)

        # 15 equipment (13 + S12 Legendary Shield / Legendary Axe) + 12 emblems + unknown_item
        eq_count = sum(1 for v in ITEM_SIM_SPECS.values() if v.kind == "equipment")
        emb_count = sum(1 for v in ITEM_SIM_SPECS.values() if v.kind == "emblem")
        self.assertEqual(eq_count, 15)
        self.assertEqual(emb_count, 12)
        for iid in ITEMS:
            if iid != "unknown":
                self.assertIn(iid, ITEM_SIM_SPECS)

        self.assertEqual(len(MODIFIER_SIM_SPECS), 20)
        self.assertEqual(len(COMBAT_MODIFIER_IDS) + len(ECONOMY_MODIFIER_IDS), 20)
        for mid in BOARD_MODIFIER_IDS:
            if mid not in ("unknown", "trait_dummy", "elixir_collector"):
                self.assertIn(normalize_modifier_id(mid), MODIFIER_SIM_SPECS)
        self.assertIn("trait_dummy", BUILDING_SIM_SPECS)
        self.assertIn("elixir_collector", BUILDING_SIM_SPECS)

    def test_unknown_fallbacks_never_raise(self) -> None:
        self.assertEqual(get_troop_sim_spec("nonexistent_troop").troop_id, "unknown")
        self.assertEqual(get_troop_sim_spec(None).troop_id, "unknown")
        self.assertEqual(get_troop_sim_spec("Mortar", is_building=True).troop_id, "mortar")
        self.assertEqual(get_item_sim_spec("Magic-Bogus-Item!").item_id, "unknown_item")
        self.assertIsNone(get_trait_sim_spec("no_such_trait"))
        self.assertIsNone(get_modifier_sim_spec("no_such_modifier"))
        self.assertEqual(normalize_modifier_id("Jump!"), "tile_training")
        self.assertEqual(normalize_tile_id("Invisibility"), "invisibility")
        self.assertTrue(is_non_combatant_id("elixir_collector"))
        self.assertTrue(is_non_combatant_id("trait_dummy"))
        self.assertFalse(is_non_combatant_id("mortar"))


class TestHexGeometryAndContracts(unittest.TestCase):
    def test_grid_dimensions_and_midline_continuity(self) -> None:
        self.assertEqual(ARENA_ROWS, 8)
        self.assertEqual(ARENA_COLS, 5)
        self.assertEqual(ARENA_CELLS, 40)

        # Player frontline (r=0) maps to R=3 (odd row, shifted +0.5);
        # Opponent frontline (r=0) maps to R=4 (even row).
        # Therefore our (0, c) is adjacent (dist == 1) to opp (0, c) and opp (0, c+1)!
        for c in range(ARENA_COLS):
            p_front = player_to_global(0, c)
            o_front_same = opp_to_global(0, c)
            self.assertEqual(hex_distance(p_front, o_front_same), 1)
            if c + 1 < ARENA_COLS:
                o_front_right = opp_to_global(0, c + 1)
                self.assertEqual(hex_distance(p_front, o_front_right), 1)
            if c > 0:
                o_front_left = opp_to_global(0, c - 1)
                self.assertEqual(hex_distance(p_front, o_front_left), 2)

        # Symmetry and triangle inequality on sample hexes
        for a in range(0, 40, 3):
            self.assertEqual(DIST[a][a], 0)
            for nb in NEIGHBORS[a]:
                self.assertEqual(DIST[a][nb], 1)
                self.assertEqual(DIST[nb][a], 1)

    def test_hexcoord_and_tuple_coords_match(self) -> None:
        r_tuple = simulate_round(
            [SimUnit("knight", 1, (0, 2)), SimUnit("archer", 1, (3, 1))],
            [SimUnit("barbarian", 1, (0, 2)), SimUnit("bomber", 1, (3, 3))],
            seed=7,
        )
        r_hex = simulate_round(
            [SimUnit("knight", 1, HexCoord(0, 2)), SimUnit("archer", 1, HexCoord(3, 1))],  # type: ignore[arg-type]
            [SimUnit("barbarian", 1, HexCoord(0, 2)), SimUnit("bomber", 1, HexCoord(3, 3))],  # type: ignore[arg-type]
            seed=7,
        )
        self.assertEqual(r_tuple, r_hex)

    def test_determinism_and_empty_boards(self) -> None:
        a = [SimUnit("valkyrie", 2, (0, 2)), SimUnit("musketeer", 1, (3, 0))]
        b = [SimUnit("pekka", 1, (0, 2)), SimUnit("firecracker", 2, (3, 4))]
        self.assertEqual(simulate_round(a, b, seed=123), simulate_round(a, b, seed=123))

        r_empty = simulate_round([], [], seed=0)
        self.assertFalse(r_empty.win)
        self.assertEqual(r_empty.hp_delta, 0)
        self.assertEqual(r_empty.ticks, 0)

        r_win = simulate_round([SimUnit("knight", 1, (0, 2)), SimUnit("archer", 1, (3, 1))], [], seed=0)
        self.assertTrue(r_win.win)
        self.assertEqual(r_win.hp_delta, 3)
        self.assertEqual(r_win.remaining_allies, 2)

        r_loss = simulate_round([], [SimUnit("barbarian", 1, (0, 2))], seed=0)
        self.assertFalse(r_loss.win)
        self.assertEqual(r_loss.hp_delta, -2)
        self.assertEqual(r_loss.remaining_enemies, 1)


class TestScalingAndPositioning(unittest.TestCase):
    def test_star_and_cost_scaling(self) -> None:
        r21 = estimate_matchup(
            [SimUnit("knight", 2, (0, 2)), SimUnit("archer", 2, (3, 1))],
            [SimUnit("knight", 1, (0, 2)), SimUnit("archer", 1, (3, 1))],
            n_rollouts=10,
            seed=1,
        )
        self.assertEqual(r21.win_prob, 1.0)

        r32 = estimate_matchup(
            [SimUnit("valkyrie", 3, (0, 2))],
            [SimUnit("valkyrie", 2, (0, 2))],
            n_rollouts=10,
            seed=2,
        )
        self.assertEqual(r32.win_prob, 1.0)

        r52 = estimate_matchup(
            [SimUnit("skeleton_king", 1, (0, 2))],
            [SimUnit("stab_goblin", 1, (0, 2))],
            n_rollouts=10,
            seed=3,
        )
        self.assertEqual(r52.win_prob, 1.0)

    def test_tank_front_carry_back_beats_inverted(self) -> None:
        good = [
            SimUnit("giant", 1, (0, 2)),
            SimUnit("knight", 1, (0, 1)),
            SimUnit("archer", 1, (3, 1)),
            SimUnit("musketeer", 1, (3, 3)),
        ]
        bad = [
            SimUnit("archer", 1, (0, 1)),
            SimUnit("musketeer", 1, (0, 3)),
            SimUnit("giant", 1, (3, 2)),
            SimUnit("knight", 1, (3, 1)),
        ]
        est = estimate_matchup(good, bad, n_rollouts=20, seed=5)
        self.assertGreater(est.win_prob, 0.8)


class TestAbilitiesTraitsAndItems(unittest.TestCase):
    def test_troop_abilities_cleave_pierce_death_bomb_summon(self) -> None:
        # Valkyrie cleave hits 2 adjacent melee enemies much faster than single-target
        r_valk = simulate_round(
            [SimUnit("valkyrie", 2, (0, 2))],
            [SimUnit("stab_goblin", 1, (0, 2)), SimUnit("stab_goblin", 1, (0, 3))],
            seed=1,
        )
        self.assertTrue(r_valk.win)

        # Magic Archer pierce line hits frontline + backline behind it
        r_ma = simulate_round(
            [SimUnit("knight", 2, (0, 2)), SimUnit("magic_archer", 2, (2, 2))],
            [SimUnit("knight", 1, (0, 2)), SimUnit("spear_goblin", 1, (1, 2))],
            seed=1,
        )
        self.assertTrue(r_ma.win)

        # Giant Skeleton death bomb damages & stuns nearby enemies
        r_gs = simulate_round(
            [SimUnit("giant_skeleton", 1, (0, 2)), SimUnit("archer", 1, (3, 2))],
            [SimUnit("stab_goblin", 1, (0, 2)), SimUnit("stab_goblin", 1, (0, 3))],
            seed=1,
        )
        self.assertTrue(r_gs.win)

        # Witch summons skeletons (which also don't populate first_kill_troop_id)
        r_witch = simulate_round(
            [SimUnit("knight", 2, (0, 2)), SimUnit("mini_pekka", 2, (0, 3))],
            [SimUnit("witch", 1, (3, 2)), SimUnit("stab_goblin", 1, (0, 2))],
            seed=1,
        )
        self.assertTrue(r_witch.win)
        self.assertIn(r_witch.first_kill_troop_id, ("stab_goblin", "witch"))

    def test_assassin_backline_jump_and_corner_bait(self) -> None:
        # With 2 assassins active (Royal Ghost + Bandit), both jump to enemy backline
        assn_win = simulate_round(
            [SimUnit("royal_ghost", 2, (0, 2)), SimUnit("bandit", 2, (0, 1))],
            [SimUnit("giant", 1, (0, 2)), SimUnit("spear_goblin", 1, (3, 1))],
            seed=3,
        )
        self.assertTrue(assn_win.win)
        self.assertEqual(assn_win.first_kill_troop_id, "spear_goblin")

        # Corner bait (Giant at enemy backline (3, 2) same col as Bandit) intercepts jump before carry at (3, 0)
        baited = simulate_round(
            [SimUnit("bandit", 1, (0, 2)), SimUnit("royal_ghost", 1, (0, 0))],
            [SimUnit("giant", 2, (3, 2)), SimUnit("spear_goblin", 2, (3, 4)), SimUnit("archer", 2, (3, 4))],
            seed=4,
        )
        self.assertFalse(baited.win)

    def test_traits_noble_ace_undead_tank_ranger_blaster(self) -> None:
        # Noble adjacency boosts stats (same unit rows, adjacent chain vs separated)
        noble_ours = [SimUnit("knight", 1, (0, 2)), SimUnit("royal_giant", 1, (2, 2)), SimUnit("musketeer", 1, (1, 2))]
        noble_opps = [SimUnit("knight", 1, (0, 0)), SimUnit("royal_giant", 1, (2, 4)), SimUnit("musketeer", 1, (1, 4))]
        noble_est = estimate_matchup(noble_ours, noble_opps, n_rollouts=50, seed=0)
        # Under Season 12 reference stats (adj_v == 0.0), Noble grants flat DR + damage to all
        # Nobles without adjacency scaling, so clustered vs spread Noble is a ~50/50 mirror;
        # under legacy stats (MT_SIM_REFERENCE_STATS=0), adjacency favors the clustered chain.
        self.assertGreater(noble_est.win_prob, 0.2)
        self.assertLess(noble_est.win_prob, 0.8)

        # Ace captain + Undead curse + Tank shield + Blaster + Ranger
        ace_team = [SimUnit("pekka", 2, (0, 2)), SimUnit("executioner", 1, (3, 2))]
        undead_team = [SimUnit("giant_skeleton", 1, (0, 2)), SimUnit("bomber", 1, (3, 2))]
        self.assertTrue(simulate_round(ace_team, undead_team, seed=2).win)

        tank_team = [SimUnit("giant", 1, (0, 2)), SimUnit("mega_knight", 1, (0, 3))]
        blaster_ranger = [
            SimUnit("musketeer", 1, (3, 0)),
            SimUnit("firecracker", 1, (3, 1)),
            SimUnit("archer", 1, (3, 3)),
            SimUnit("dart_goblin", 1, (3, 4)),
        ]
        res_tr = simulate_round(tank_team, blaster_ranger, seed=5)
        self.assertIsInstance(res_tr, SimResult)

    def test_items_and_emblem_trait_activation(self) -> None:
        # Fisherman's Hook pulls farthest enemy backliner to frontline
        r_hook = simulate_round(
            [SimUnit("knight", 2, (0, 2), items=("fishermans_hook",)), SimUnit("mini_pekka", 2, (0, 3))],
            [SimUnit("giant", 1, (0, 2)), SimUnit("spear_goblin", 1, (3, 4))],
            seed=1,
        )
        self.assertTrue(r_hook.win)
        self.assertEqual(r_hook.first_kill_troop_id, "spear_goblin")

        # Equipment items smoke cleanly and provide genuine combat advantage
        equipped = [
            SimUnit("knight", 1, (0, 2), items=("maidens_shield", "dragon_scale")),
            SimUnit("valkyrie", 1, (0, 3), items=("valkyries_axe", "battle_healers_blessing")),
            SimUnit("pekka", 1, (0, 1), items=("pekkas_sword",)),
            SimUnit("archer", 1, (3, 1), items=("archer_queens_cape",)),
        ]
        plain = [
            SimUnit("knight", 1, (0, 2)),
            SimUnit("valkyrie", 1, (0, 3)),
            SimUnit("pekka", 1, (0, 1)),
            SimUnit("archer", 1, (3, 1)),
        ]
        self.assertEqual(estimate_matchup(equipped, plain, n_rollouts=15, seed=10).win_prob, 1.0)

        # Undead emblem on 1 Undead + 1 non-Undead activates 2-Undead curse!
        r_emb = simulate_round(
            [SimUnit("knight", 1, (0, 2), items=("undead_emblem",)), SimUnit("bomber", 1, (3, 2))],
            [SimUnit("knight", 1, (0, 2)), SimUnit("bomber", 1, (3, 2))],
            seed=8,
        )
        self.assertTrue(r_emb.win)

    def test_all_29_troops_25_items_12_traits_combat_smoke(self) -> None:
        # Every one of the 29 troops fights cleanly on both fast and complex paths
        for tid in TROOPS:
            res = simulate_round(
                [SimUnit(tid, 2, (0, 2))],
                [SimUnit("knight", 1, (0, 2)), SimUnit("archer", 1, (3, 1))],
                seed=3,
            )
            self.assertIsInstance(res, SimResult)
            self.assertGreaterEqual(res.ticks, 0)

        # Every one of the 25 real items (13 equipment + 12 emblems) executes cleanly
        for iid, ispec in ITEM_SIM_SPECS.items():
            if iid == "unknown_item":
                continue
            res = simulate_round(
                [SimUnit("pekka", 1, (0, 2), items=(iid,)), SimUnit("archer", 1, (3, 1))],
                [SimUnit("knight", 1, (0, 2)), SimUnit("bomber", 1, (3, 1))],
                seed=5,
            )
            self.assertIsInstance(res, SimResult)
            self.assertIn(ispec.kind, ("equipment", "emblem"))

        # Every one of the 12 traits executes cleanly at max tier
        for tr_id, tr_spec in TRAIT_SIM_SPECS.items():
            res = simulate_round(
                [SimUnit("knight", 1, (0, 2)), SimUnit("archer", 1, (3, 1))],
                [SimUnit("barbarian", 1, (0, 2)), SimUnit("bomber", 1, (3, 3))],
                our_traits={tr_id: tr_spec.thresholds[-1]},
                opp_traits={tr_id: tr_spec.thresholds[0]},
                seed=7,
            )
            self.assertIsInstance(res, SimResult)

    def test_in_place_shield_and_last_stand_no_tuple_typeerror(self) -> None:
        # Regression: Giant/Boss Bandit shield abilities + explicit tiles/traits (in_place=True)
        # must never hit TypeError on tuple assignment, with or without last_stand.
        for tid in ("giant", "boss_bandit", "knight", "dark_prince"):
            r = simulate_round(
                [SimUnit(tid, 2, (0, 2)), SimUnit("archer", 1, (3, 1))],
                [SimUnit("pekka", 2, (0, 2)), SimUnit("valkyrie", 2, (0, 3))],
                modifier="last_stand",
                our_tiles={(3, 1): "invisibility"},
                our_traits={"clan": 2},
                seed=4,
            )
            self.assertIsInstance(r, SimResult)

    def test_list_cache_detects_in_place_list_mutation(self) -> None:
        ours = [SimUnit("knight", 1, (0, 2))]
        opps = [SimUnit("knight", 3, (0, 2))]
        r1 = simulate_round(ours, opps, seed=1)
        self.assertFalse(r1.win)
        ours[0] = SimUnit("skeleton_king", 4, (0, 2))
        r2 = simulate_round(ours, opps, seed=1)
        self.assertTrue(r2.win)


class TestBuildingsModifiersAndEstimates(unittest.TestCase):
    def test_buildings_mortar_min_range_tesla_xbow_cannon_and_non_combatants(self) -> None:
        # Mortar cannot hit distance-1 melee enemy directly in front, must hit distant enemy (dist >= 2)
        r_mortar_solo = simulate_round(
            [SimUnit("mortar", 1, (0, 2), is_building=True)],
            [SimUnit("stab_goblin", 1, (0, 2))],
            seed=1,
        )
        self.assertFalse(r_mortar_solo.win)

        # Mortar + frontline tank hits enemy backliner via AOE
        r_mortar_team = simulate_round(
            [SimUnit("giant", 2, (0, 2)), SimUnit("mortar", 2, (3, 2), is_building=True)],
            [SimUnit("knight", 1, (0, 2)), SimUnit("spear_goblin", 1, (3, 2))],
            seed=1,
        )
        self.assertTrue(r_mortar_team.win)

        # X-Bow, Tesla, Cannon all operate
        r_blds = simulate_round(
            [
                SimUnit("x_bow", 2, (3, 1), is_building=True),
                SimUnit("tesla", 2, (1, 2), is_building=True),
                SimUnit("cannon", 2, (2, 3), is_building=True),
            ],
            [SimUnit("barbarian", 1, (0, 2)), SimUnit("stab_goblin", 1, (0, 3))],
            seed=2,
        )
        self.assertTrue(r_blds.win)

        # Non-combatants (elixir_collector, trait_dummy) excluded from remaining_allies and hp_delta
        r_nc = simulate_round(
            [
                SimUnit("knight", 2, (0, 2)),
                SimUnit("elixir_collector", 1, (3, 0), is_building=True),
                SimUnit("trait_dummy", 1, (3, 4)),
            ],
            [SimUnit("stab_goblin", 1, (0, 2))],
            seed=1,
        )
        self.assertTrue(r_nc.win)
        self.assertEqual(r_nc.remaining_allies, 1)
        self.assertEqual(r_nc.hp_delta, 2)

    def test_combat_modifiers_special_tiles_and_economy_noops(self) -> None:
        ours = [SimUnit("knight", 1, (0, 2)), SimUnit("archer", 1, (3, 1))]
        opp = [SimUnit("barbarian", 1, (0, 2)), SimUnit("bomber", 1, (3, 3))]

        # last_stand must execute without TypeError and double final survivor dmg
        r_ls = simulate_round(ours, opp, modifier="last_stand", seed=1)
        self.assertIsInstance(r_ls, SimResult)

        # monster_drink buffs lowest HP ally
        r_md = simulate_round(ours, opp, modifier="monster_drink", seed=1)
        self.assertIsInstance(r_md, SimResult)

        # jump tile moves frontline unit to enemy backline
        r_jump = simulate_round(
            [SimUnit("pekka", 2, (0, 2), tile="jump")],
            [SimUnit("giant", 1, (0, 2)), SimUnit("spear_goblin", 1, (3, 2))],
            modifier="tile_training",
            seed=1,
        )
        self.assertTrue(r_jump.win)
        self.assertEqual(r_jump.first_kill_troop_id, "spear_goblin")

        # cursed tile drains HP & explodes on KO
        r_cursed = simulate_round(
            [SimUnit("knight", 1, (0, 2), tile="cursed"), SimUnit("valkyrie", 2, (0, 3))],
            [SimUnit("barbarian", 1, (0, 2))],
            modifier="cursed_tile",
            seed=1,
        )
        self.assertIsInstance(r_cursed, SimResult)

        # invisibility tile protects backliner for 5s (still valid via our_tiles mapping)
        r_invis = simulate_round(
            [SimUnit("archer", 2, (3, 2))],
            [SimUnit("barbarian", 1, (0, 2))],
            modifier="invisibility_tile",
            our_tiles={HexCoord(3, 2): "invisibility"},
            seed=1,
        )
        self.assertTrue(r_invis.win)

        # youre_mine reports first enemy kill cleanly
        r_ym = simulate_round(ours, opp, modifier="youre_mine", seed=1)
        self.assertIsNotNone(r_ym.first_kill_troop_id)

        # economy modifiers act as safe no-op (identical to None)
        base = simulate_round(ours, opp, modifier=None, seed=42)
        for econ_mod in sorted(ECONOMY_MODIFIER_IDS):
            self.assertEqual(simulate_round(ours, opp, modifier=econ_mod, seed=42), base)

    def test_estimate_matchup_contracts(self) -> None:
        est0 = estimate_matchup([], [], n_rollouts=0)
        self.assertEqual(est0, MatchupEstimate(0.0, 0.0, 0.0))

        ours = [SimUnit("knight", 1, (0, 2)), SimUnit("archer", 1, (3, 1))]
        opp = [SimUnit("barbarian", 1, (0, 2)), SimUnit("bomber", 1, (3, 3))]
        est = estimate_matchup(ours, opp, n_rollouts=10, win_weight=2.0, hp_weight=0.25, seed=7)
        self.assertGreaterEqual(est.win_prob, 0.0)
        self.assertLessEqual(est.win_prob, 1.0)
        self.assertAlmostEqual(est.score, 2.0 * est.win_prob + 0.25 * est.expected_hp_delta, places=9)

    def test_spawn_skeleton_compiled_without_shields_no_typeerror(self) -> None:
        cases = [
            (
                [SimUnit("witch", 3, (3, 0), items=("controllers_enchantment",))],
                [SimUnit("pekka", 4, (0, 2)), SimUnit("pekka", 4, (0, 3))],
                None,
            ),
            (
                [SimUnit("witch", 3, (3, 1))],
                [SimUnit("barbarian", 2, (0, 2)), SimUnit("giant", 2, (0, 3))],
                "last_stand",
            ),
            (
                [SimUnit("skeleton_king", 3, (0, 2), items=("valkyries_axe",))],
                [SimUnit("barbarian", 1, (0, 2)), SimUnit("archer", 1, (1, 2))],
                None,
            ),
            (
                [SimUnit("witch", 3, (3, 2), tile="invisibility")],
                [SimUnit("pekka", 2, (0, 2))],
                None,
            ),
        ]
        for ours, opps, mod in cases:
            ar = _compile_setup(ours, opps, mod, None, None, None, None)
            self.assertFalse(ar.use_fast_core)
            res = simulate_round(ours, opps, modifier=mod, seed=0)
            self.assertIsInstance(res, SimResult)
            self.assertGreaterEqual(res.ticks, 0)

    def test_recursive_ko_chain_trial_2477_and_siege_no_indexerror(self) -> None:
        # Exact Challenger Trial 2477 reproducer (multi-KO chain under cursed/orb_galore)
        res_2477 = simulate_round(
            [
                SimUnit("mortar", 4, (1, 3), ("superstar_emblem", "undead_emblem", "dragon_scale"), "invisibility", True),
                SimUnit("mini_pekka", 2, (0, 2), ("controllers_enchantment", "forest_emblem"), "cursed", False),
                SimUnit("bandit", 4, (1, 4), (), "invisibility", False),
                SimUnit("dark_prince", 2, (0, 1), ("clan_emblem", "lumberjacks_jar", "unknown_item"), "jump", False),
                SimUnit("witch", 1, (0, 1), ("maidens_shield", "controllers_enchantment"), "cursed", False),
            ],
            [
                SimUnit("x_bow", 2, (2, 2), ("noble_emblem", "bad_item"), "cursed", True),
                SimUnit("skeleton_king", 2, (2, 3), ("maidens_shield", "tank_emblem"), "cursed", False),
                SimUnit("unknown_bar", 3, (3, 2), ("warrior_emblem", "noble_emblem"), None, False),
                SimUnit("goblin_machine", 1, (2, 0), (), "cursed", False),
            ],
            modifier="orb_galore",
            our_tiles={(0, 0): "cursed"},
            opp_traits={"ranger": 1},
            seed=2477,
        )
        self.assertIsInstance(res_2477, SimResult)
        self.assertGreater(res_2477.ticks, 0)

        # AB_SIEGE_SPLASH hitting adjacent cursed + KO-bomb units in _run_compiled
        res_siege = simulate_round(
            [
                SimUnit("royal_giant", 4, (3, 2), items=("pekkas_sword",)),
                SimUnit("knight", 2, (0, 2), tile="cursed"),
            ],
            [
                SimUnit("goblin_demolisher", 1, (0, 2), tile="cursed"),
                SimUnit("giant_skeleton", 1, (0, 1), tile="cursed"),
                SimUnit("archer", 1, (0, 3), tile="cursed"),
                SimUnit("spear_goblin", 1, (1, 2), tile="cursed"),
            ],
            seed=19,
        )
        self.assertIsInstance(res_siege, SimResult)
        self.assertTrue(res_siege.win)

    def test_generator_iterables_do_not_poison_compile_cache(self) -> None:
        # Use unique star/coord combo unlikely to collide with prior cache entries
        ours_list = [SimUnit("golden_knight", 2, (1, 4)), SimUnit("firecracker", 3, (2, 0))]
        opp_list = [SimUnit("mega_knight", 1, (1, 0)), SimUnit("executioner", 2, (2, 4))]

        res_gen = simulate_round((u for u in ours_list), (u for u in opp_list), seed=17)
        res_list = simulate_round(ours_list, opp_list, seed=17)
        self.assertGreater(res_gen.ticks, 0)
        self.assertEqual(res_gen, res_list)

        est_gen = estimate_matchup((u for u in ours_list), (u for u in opp_list), n_rollouts=8, seed=23)
        est_list = estimate_matchup(ours_list, opp_list, n_rollouts=8, seed=23)
        self.assertEqual(est_gen, est_list)

    def test_fast_core_vs_compiled_target_lock_parity(self) -> None:
        gm_ours = [SimUnit("goblin_machine", 1, (1, 2)), SimUnit("bandit", 1, (2, 2))]
        gm_opps = [SimUnit("mega_knight", 1, (1, 2)), SimUnit("magic_archer", 1, (3, 0))]
        ar_gm = _compile_setup(gm_ours, gm_opps, None, None, None, None, None)
        self.assertTrue(ar_gm.use_fast_core)
        for s in range(30):
            rf = _run_fast_core(ar_gm, s, False)
            rc = _run_compiled(ar_gm, s, in_place=False)
            self.assertEqual(
                (rf.win, rf.hp_delta, rf.first_kill_troop_id, rf.remaining_allies, rf.remaining_enemies),
                (rc.win, rc.hp_delta, rc.first_kill_troop_id, rc.remaining_allies, rc.remaining_enemies),
                msg=f"Parity mismatch on gm+bandit seed={s}: fast={rf} comp={rc}",
            )
            self.assertLessEqual(abs(rf.ticks - rc.ticks), 1)

        rng = random.Random(12345)
        troops = [tid for tid in TROOP_SIM_SPECS if tid != "unknown"]
        checked = 0
        while checked < 25:
            o = [SimUnit(rng.choice(troops), rng.randint(1, 3), (rng.randint(0, 3), rng.randint(0, 4))) for _ in range(rng.randint(2, 4))]
            e = [SimUnit(rng.choice(troops), rng.randint(1, 3), (rng.randint(0, 3), rng.randint(0, 4))) for _ in range(rng.randint(2, 4))]
            ar = _compile_setup(o, e, None, None, None, None, None)
            if not ar.use_fast_core:
                continue
            rf = _run_fast_core(ar, checked, False)
            rc = _run_compiled(ar, checked, in_place=False)
            self.assertEqual(
                (rf.win, rf.hp_delta, rf.first_kill_troop_id, rf.remaining_allies, rf.remaining_enemies),
                (rc.win, rc.hp_delta, rc.first_kill_troop_id, rc.remaining_allies, rc.remaining_enemies),
                msg=f"Parity mismatch on random board #{checked}: fast={rf} comp={rc}",
            )
            self.assertLessEqual(abs(rf.ticks - rc.ticks), 1)
            checked += 1

    def test_knockback_ko_occupancy_and_soul_shield_cleave(self) -> None:
        # Lethal AB_KNOCKBACK_SHOT in _run_compiled must clear the post-knockback hex occupancy
        res_kb = simulate_round(
            [
                SimUnit("musketeer", 4, (0, 2), items=("mage_wand",)),
                SimUnit("knight", 1, (1, 2)),
            ],
            [
                SimUnit("spear_goblin", 1, (0, 2)),
                SimUnit("archer", 1, (3, 2)),
            ],
            seed=4,
        )
        self.assertTrue(res_kb.win)
        self.assertEqual(res_kb.remaining_enemies, 0)

        # AB_SHIELD_CLEAVE and AB_SOUL_CLEAVE in _run_compiled cleave neighbors of target hex pt
        res_dp = simulate_round(
            [SimUnit("dark_prince", 3, (0, 2), items=("mage_wand",))],
            [SimUnit("knight", 1, (0, 2)), SimUnit("archer", 1, (0, 1)), SimUnit("bomber", 1, (0, 3))],
            seed=5,
        )
        self.assertTrue(res_dp.win)
        self.assertEqual(res_dp.remaining_enemies, 0)

        res_sk = simulate_round(
            [SimUnit("skeleton_king", 3, (0, 2), items=("mage_wand",))],
            [SimUnit("barbarian", 1, (0, 2)), SimUnit("stab_goblin", 1, (0, 1)), SimUnit("spear_goblin", 1, (0, 3))],
            seed=6,
        )
        self.assertTrue(res_sk.win)
        self.assertEqual(res_sk.remaining_enemies, 0)

    def test_post_ko_lifesteal_healer_soul_cleave_and_dragon_scale_thorns(self) -> None:
        # 1. Regression for board #86: Ace Captain UF_LIFESTEAL attacker killed by _fast_ko_bomb
        # must not be resurrected by lifesteal or left on the fast-core heap.
        ours_86 = [
            SimUnit("archer", 2, (3, 1)),
            SimUnit("spear_goblin", 2, (3, 3)),
            SimUnit("dark_prince", 1, (0, 2)),
            SimUnit("bandit", 2, (1, 1)),
        ]
        opps_86 = [
            SimUnit("goblin_demolisher", 1, (0, 2)),
            SimUnit("mega_knight", 2, (0, 3)),
            SimUnit("knight", 1, (1, 2)),
        ]
        ar_86 = _compile_setup(ours_86, opps_86, None, None, None, None, None)
        self.assertTrue(ar_86.use_fast_core)
        for s in range(25):
            rf = _run_fast_core(ar_86, s, False)
            rc = _run_compiled(ar_86, s, in_place=False)
            self.assertEqual(
                (rf.win, rf.hp_delta, rf.first_kill_troop_id, rf.remaining_allies, rf.remaining_enemies),
                (rc.win, rc.hp_delta, rc.first_kill_troop_id, rc.remaining_allies, rc.remaining_enemies),
                msg=f"Board #86 parity mismatch seed={s}: fast={rf} comp={rc}",
            )

        # Direct Ace-Captain UF_LIFESTEAL + AB_KO_BOMB mutual-KO test in _run_fast_core
        res_ace_bomb = simulate_round(
            [
                SimUnit("dark_prince", 1, (0, 2)),
                SimUnit("pekka", 1, (0, 3)),
                SimUnit("knight", 1, (3, 0)),
            ],
            [
                SimUnit("goblin_demolisher", 3, (0, 2)),
                SimUnit("mega_knight", 2, (0, 3)),
            ],
            seed=0,
        )
        self.assertIsInstance(res_ace_bomb, SimResult)
        self.assertGreaterEqual(res_ace_bomb.ticks, 0)

        # 2. IT_BATTLE_HEALER + goblin_demolisher KO bomb: dead attacker must not self-resurrect on 3rd hit
        res_bh = simulate_round(
            [
                SimUnit("valkyrie", 1, (0, 2), items=("battle_healer_ring",)),
                SimUnit("archer", 1, (3, 0)),
            ],
            [
                SimUnit("goblin_demolisher", 4, (0, 2)),
                SimUnit("knight", 1, (0, 3)),
            ],
            seed=1,
        )
        self.assertIsInstance(res_bh, SimResult)
        self.assertGreaterEqual(res_bh.ticks, 0)

        # 3. IT_DRAGON_SCALE lethal thorns must route through _apply_damage_slow for full KO cleanup
        res_ds = simulate_round(
            [SimUnit("spear_goblin", 1, (0, 2))],
            [SimUnit("mega_knight", 4, (0, 2), items=("dragon_scale",))],
            seed=0,
        )
        self.assertFalse(res_ds.win)
        self.assertEqual(res_ds.remaining_allies, 0)
        self.assertGreaterEqual(res_ds.remaining_enemies, 1)


class TestPerformance(unittest.TestCase):
    def test_fast_simulation_throughput(self) -> None:
        o4 = [
            SimUnit("knight", 1, (0, 1)),
            SimUnit("valkyrie", 1, (0, 3)),
            SimUnit("archer", 1, (3, 0)),
            SimUnit("musketeer", 1, (3, 4)),
        ]
        e4 = [
            SimUnit("barbarian", 1, (0, 1)),
            SimUnit("giant", 1, (0, 3)),
            SimUnit("spear_goblin", 1, (3, 0)),
            SimUnit("firecracker", 1, (3, 4)),
        ]
        # Warmup (PEP 659 bytecode specialization for both simulate_round and _run_fast_sim)
        for wk in range(16):
            simulate_round(o4, e4, seed=wk)
        estimate_matchup(o4, e4, n_rollouts=25, seed=0)

        gc_was = gc.isenabled()
        gc.disable()
        try:
            best_us = 1e9
            best_ms = 1e9
            for t in range(5):
                t0 = time.perf_counter()
                for k in range(400):
                    simulate_round(o4, e4, seed=t * 1000 + k)
                best_us = min(best_us, (time.perf_counter() - t0) / 400 * 1e6)

                t1 = time.perf_counter()
                estimate_matchup(o4, e4, n_rollouts=150, seed=t * 1000)
                best_ms = min(best_ms, (time.perf_counter() - t1) * 1e3)
        finally:
            if gc_was:
                gc.enable()

        self.assertLess(best_us, 250.0, f"4v4 simulate_round too slow: {best_us:.1f} us/sim")
        self.assertLess(best_ms, 45.0, f"4v4 estimate_matchup(150) too slow: {best_ms:.2f} ms")

        o6 = [
            SimUnit("knight", 1, (0, 1)),
            SimUnit("valkyrie", 1, (0, 2)),
            SimUnit("giant", 1, (0, 3)),
            SimUnit("archer", 1, (3, 0)),
            SimUnit("musketeer", 1, (3, 2)),
            SimUnit("magic_archer", 1, (3, 4)),
        ]
        e6 = [
            SimUnit("barbarian", 1, (0, 1)),
            SimUnit("pekka", 1, (0, 2)),
            SimUnit("mega_knight", 1, (0, 3)),
            SimUnit("spear_goblin", 1, (3, 0)),
            SimUnit("firecracker", 1, (3, 2)),
            SimUnit("dart_goblin", 1, (3, 4)),
        ]
        for wk in range(16):
            simulate_round(o6, e6, seed=wk)
        estimate_matchup(o6, e6, n_rollouts=25, seed=0)
        gc_was = gc.isenabled()
        gc.disable()
        try:
            best6_us = 1e9
            best6_ms = 1e9
            for t in range(5):
                t0 = time.perf_counter()
                for k in range(300):
                    simulate_round(o6, e6, seed=t * 1000 + k)
                best6_us = min(best6_us, (time.perf_counter() - t0) / 300 * 1e6)

                t1 = time.perf_counter()
                estimate_matchup(o6, e6, n_rollouts=150, seed=t * 1000)
                best6_ms = min(best6_ms, (time.perf_counter() - t1) * 1e3)
        finally:
            if gc_was:
                gc.enable()
        # Reference stats (median ~14s simulated fight vs ~6s legacy) ~2x tick count for 6v6.
        self.assertLess(best6_us, 600.0, f"6v6 simulate_round too slow: {best6_us:.1f} us/sim")
        self.assertLess(best6_ms, 85.0, f"6v6 estimate_matchup(150) too slow: {best6_ms:.2f} ms")


if __name__ == "__main__":
    unittest.main()
