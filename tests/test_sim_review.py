"""Offline parity checks for combat margins, legal actions and scout information."""
import unittest
from unittest.mock import Mock

from contracts import ActionKind, BotAction, HexCoord, OwnedUnit
from mt_actions import EMERGENCY_HIGH_STAR_SALE
from mt_combat import fight
from mt_league_env import FourPlayerLobbyEnv
from mt_rules import SIM_TO_REAL_TIME, effective_sell_refund
from mt_sim import SimUnit, estimate_matchup, simulate_round


def _lobby():
    return FourPlayerLobbyEnv([Mock() for _ in range(4)], rulers=("dagger_duchess",) * 4,
                              arena_modifier="trait_gift", seed=17, max_rounds=1)


def _turn(env, seat, *actions):
    seat.brain.choose_action.side_effect = [*actions, BotAction(ActionKind.WAIT)]
    env._execute_deploy_turn(seat, seat.state.round_number, 1)


class CombatMargins(unittest.TestCase):
    def test_only_surviving_troops_add_player_damage(self):
        # A building can win combat by itself but deals only the base point of damage.
        echo = SimUnit("the_echo", 4, (3, 4), is_building=True)
        mortar = SimUnit("mortar", 2, (0, 2), is_building=True)
        knight = SimUnit("knight", 2, (0, 1))
        giant = SimUnit("giant", 1, (0, 1))
        for a, b, delta in (
            ([mortar], [], 1),
            ([], [mortar], -1),
            ([mortar, knight], [SimUnit("archer", 1, (2, 1))], 2),
            ([SimUnit("giant", 2, (0, 2))], [echo], -1),
            ([SimUnit("witch", 3, (3, 2))], [giant], 2),
        ):
            with self.subTest(a=a, b=b):
                ref = fight(a, b, seed=11, params={})
                self.assertEqual(ref.hp_delta, delta)
                approx = simulate_round(a, b, seed=11)
                self.assertEqual((approx.win, approx.hp_delta, approx.remaining_allies, approx.remaining_enemies),
                                 (ref.win, delta, ref.remaining_allies, ref.remaining_enemies))
                for n in (1, 4):
                    est = estimate_matchup(a, b, seed=11, n_rollouts=n)
                    self.assertEqual(est.expected_hp_delta, delta)
                    self.assertEqual(est.win_prob, float(delta > 0))


class LeagueParity(unittest.TestCase):
    def test_extra_elixir_reward_is_three(self):
        env = _lobby()
        seat = env.seats[0]
        start = seat.elixir
        env._apply_quest_reward(seat, "extra_elixir")
        self.assertEqual(seat.elixir - start, 3)

    def test_audit_distinguishes_simulated_time_from_duchess_progress(self):
        from tools.ab_duchess import _AuditedLobby
        env = _AuditedLobby([Mock() for _ in range(4)], rulers=("dagger_duchess",) * 4,
                            arena_modifier="trait_gift", seed=17)
        seat = env.seats[0]
        for rnd, (won, ticks, seconds) in enumerate((
            (True, 67, 6.66), (True, 67, 6.67), (False, 28, 2.8), (True, 66, None),
            (True, 67, 10.0 / SIM_TO_REAL_TIME), (True, 50, 5.), (True, 62, 6.2),
        ), 1):
            seat.state.round_number = rnd
            env._apply_combat_start_and_combat_elixir(
                seat, won=won, ticks=ticks, elapsed_seconds=seconds,
                enemies_defeated=0, first_kill_tid=None)
        combats = [e for e in env.events if e["event"] == "combat"]
        self.assertEqual([e["fast_win"] for e in combats], [True, False, False, True, False, True, True])
        self.assertEqual(sum(e["fast_win"] for e in combats), seat.fast_rounds_won)
        self.assertEqual([(e["tier"], e["fast_wins"]) for e in env.events if e["event"] == "offer"],
                         [(1, 1), (2, 2), (3, 4)])
        self.assertEqual((combats[0]["seconds"], combats[0]["ticks"]), (6.66, 67))
        self.assertAlmostEqual(combats[0]["seconds_real_estimate"], 6.66 * SIM_TO_REAL_TIME)
        self.assertIsNone(combats[3]["seconds"])
        self.assertAlmostEqual(combats[3]["seconds_real_estimate"], 6.6 * SIM_TO_REAL_TIME)

    def test_emergency_sale_can_fund_the_next_buy_without_ending_the_turn(self):
        for stars in (3, 4):
            with self.subTest(stars=stars):
                env = _lobby()
                seat = env.seats[0]
                seat.state.round_number, seat.state.player_hp = 9, 2
                seat.state.board = {HexCoord(0, 1): OwnedUnit("pekka", 3)}
                seat.state.bench[1] = OwnedUnit("stab_goblin", stars)
                seat.elixir = 1
                seat.shop_tids[0] = "archer"
                env.pool["archer"] -= 1
                _turn(env, seat, BotAction(ActionKind.SELL_BENCH, EMERGENCY_HIGH_STAR_SALE, bench_slot=1),
                      BotAction(ActionKind.BUY_SHOP, shop_slot=0))
                self.assertEqual(seat.elixir, 1 + effective_sell_refund("stab_goblin", stars) - 2)
                self.assertEqual({u.troop_id for u in seat.state.board.values()}, {"archer", "pekka"})
                self.assertEqual(seat.brain.choose_action.call_count, 3)

    def test_ordinary_high_star_and_equipped_emergency_sales_still_blocked(self):
        for reason, item in (("normal sale", None), (EMERGENCY_HIGH_STAR_SALE, "dagger")):
            env = _lobby()
            seat = env.seats[0]
            seat.state.team_cap = 1
            seat.state.bench[1] = unit = OwnedUnit("stab_goblin", 3, item)
            _turn(env, seat, BotAction(ActionKind.SELL_BENCH, reason, bench_slot=1))
            self.assertIs(seat.state.bench[1], unit)
            self.assertEqual(seat.elixir, 5)

    def test_merge_preserves_both_items_and_an_existing_inventory_reward(self):
        env = _lobby()
        seat = env.seats[0]
        a, b, c = HexCoord(0, 1), HexCoord(3, 2), HexCoord(0, 3)
        seat.state.board = {a: OwnedUnit("archer", 2, "pekkas_sword"),
                            b: OwnedUnit("archer", 1, "dagger"),
                            c: OwnedUnit("knight", 2)}
        seat.state.inventory_item_id = "legendary_axe"
        env._add_unit_with_cascade(seat, "archer")
        self.assertEqual(seat.state.board[a].stars, 3)
        self.assertEqual(seat.state.board[a].item_id, "pekkas_sword")
        self.assertEqual(seat.state.inventory_item_id, "dagger")
        _turn(env, seat, BotAction(ActionKind.EQUIP_ITEM, target_hex=c))
        self.assertEqual(seat.state.board[c].item_id, "dagger")
        self.assertEqual(seat.state.inventory_item_id, "legendary_axe")

    def test_reward_queued_when_inventory_and_all_unit_slots_are_occupied(self):
        env = _lobby()
        seat = env.seats[0]
        first, second = HexCoord(0, 1), HexCoord(0, 2)
        seat.state.board = {first: OwnedUnit("knight", 2, "pekkas_sword")}
        env._apply_quest_reward(seat, "legendary_axe")
        seat.state.board[second] = OwnedUnit("archer")
        _turn(env, seat, BotAction(ActionKind.EQUIP_ITEM, target_hex=second))
        self.assertEqual(seat.state.board[second].item_id, "dagger")
        self.assertEqual(seat.state.inventory_item_id, "legendary_axe")

    def test_no_hidden_opponent_card_leak_and_no_assassin_transfer(self):
        env = _lobby()
        us, target, other, _ = env.seats
        h, k = HexCoord(0, 0), HexCoord(0, 1)
        target.state.board = {h: OwnedUnit("knight", 3)}
        other.state.board = {h: OwnedUnit("bandit", 2), k: OwnedUnit("royal_ghost", 3)}
        obs = env._build_observation(us, round_number=1, next_opp_seat=1, time_left=25)
        self.assertTrue(all(o.popup_troop_id is None and o.popup_stars is None for o in obs.opponents))
        self.assertTrue(us.state.next_opponent_known)
        env._sync_scout_intel(us, 1, 1)
        env._sync_scout_intel(us, 2, 1)
        self.assertTrue(us.state.lobby_has_assassins)
        self.assertFalse(us.state.next_opponent_has_assassins)
        obs = env._build_observation(us, round_number=1, next_opp_seat=2, time_left=15)
        env._sync_scout_intel(us, 2, 1)
        env._sync_scout_intel(us, 1, 1)
        self.assertTrue(us.state.next_opponent_has_assassins)

    def test_scout_sees_jump_tile_and_emblem_activated_assassins(self):
        env = _lobby()
        us, target = env.seats[:2]
        h, k = HexCoord(0, 0), HexCoord(0, 1)
        target.state.board = {h: OwnedUnit("bandit"), k: OwnedUnit("archer", 1, "assassin_emblem")}
        target.state.special_tiles = {k: "jump"}
        env._build_observation(us, round_number=1, next_opp_seat=1, time_left=25)
        env._sync_scout_intel(us, 1, 1)
        obs = env._build_observation(us, round_number=1, next_opp_seat=1, time_left=24, scouted_seat=1)
        self.assertIn("assassin", obs.scouted_active_traits)
        self.assertEqual(obs.scouted_special_tiles, {k: "jump"})
        self.assertTrue(us.state.next_opponent_has_assassins)
