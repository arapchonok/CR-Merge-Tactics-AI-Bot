"""The deep last look: long chains of drags found with the Go engine."""
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from contracts import ActionKind as K, BotAction, HexCoord, OwnedUnit, ScreenMode, ScreenObservation, SlotReading
from mt_bot import MergeTacticsBot
from mt_brain import RoyaleKingBrain
from mt_data import TROOPS
from mt_fast_fight import PROGRAM, FastFight
from mt_combat import Side
from mt_last_look import better_carrier, better_formation, usual_row
from mt_layout import DEFAULT_LAYOUT
from mt_sim import SimUnit
from mt_state import ShadowStateTracker
from tests.test_last_look import OURS, SIDES, THEIRS, scene
from tests.test_v12_v13_state_bot import _FakeWindow, _ScriptedBrain, _ScriptedReader
from tools.live_league import LiveLobbyEnv


def play(team, drags, tiles=None):
    """The board after the drags, as the game does them: a drag onto a unit swaps the two."""
    at = {u.coord: u for u in team}
    for a, b in drags:
        a, b = (a.row, a.col), (b.row, b.col)
        unit, other = at.pop(a), at.pop(b, None)
        at[b] = replace(unit, coord=b, tile=(tiles or {}).get(b))
        if other:
            at[a] = replace(other, coord=a, tile=(tiles or {}).get(a))
    return list(at.values())


@unittest.skipUnless(PROGRAM.is_file(), "assets/fastfight.exe is not built")
class DeepSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = FastFight(threads=2)
        cls.addClassCleanup(cls.engine.close)

    def chance(self, team):
        return self.engine.results([team], THEIRS, None, SIDES, 9_000_000, 4000)[0][0]

    def test_it_beats_the_shallow_search_and_the_drags_give_the_promised_board(self):
        shallow, deep = better_formation(OURS, THEIRS, None, SIDES), \
            better_formation(OURS, THEIRS, None, SIDES, moves=4, fast=self.engine)
        start, after = self.chance(OURS), self.chance(play(OURS, deep[0]))
        self.assertLessEqual(len(deep[0]), 4)
        self.assertGreater(after, start + .03)
        self.assertAlmostEqual(after - start, deep[1], delta=.06)
        self.assertGreaterEqual(after, self.chance(play(OURS, shallow[0]) if shallow else OURS) - .01)

    def test_one_drag_when_time_is_short(self):
        found = better_formation(OURS, THEIRS, None, SIDES, moves=1, fast=self.engine)
        self.assertTrue(found is None or len(found[0]) == 1)

    def test_buildings_stay_and_a_won_fight_needs_no_moves(self):
        tomb = SimUnit("tombstone", 1, (2, 2), is_building=True)
        found = better_formation([*OURS, tomb], THEIRS, None, SIDES, moves=4, fast=self.engine, min_gain=-1.)
        self.assertNotIn(HexCoord(2, 2), [c for drag in found[0] for c in drag])
        weak = [SimUnit("knight", 1, (0, 2))]
        self.assertIsNone(better_formation(OURS, weak, None, SIDES, moves=4, fast=self.engine))
        self.assertIsNone(better_carrier(OURS, weak, None, SIDES, fast=self.engine))

    def test_shooters_stay_behind_and_fighters_in_front(self):
        """Dec 23, round 5: the 3-star Bomber with the dagger went from (3,4) to (0,2) and died in three seconds."""
        ours = [SimUnit(t, s, c, items=i, card_level=n) for t, s, c, i, n in (
            ("dark_prince", 1, (0, 1), (), 11), ("bomber", 3, (3, 4), ("dagger",), 12), ("pekka", 2, (0, 3), (), 12),
            ("firecracker", 1, (3, 1), (), 14), ("musketeer", 1, (3, 2), (), 12), ("bomber", 1, (3, 3), (), 12))]
        rival = [SimUnit(t, s, c) for t, s, c in (
            ("knight", 2, (0, 2)), ("goblin_demolisher", 1, (0, 3)), ("magic_archer", 1, (3, 0)),
            ("princess", 2, (3, 1)), ("dart_goblin", 3, (3, 2)), ("firecracker", 1, (3, 4)))]
        duel = Side("dagger_duchess"), Side("dagger_duchess")
        for fast, moves in ((self.engine, 1), (self.engine, 4), (None, 2)):
            for seed in range(3):
                found = better_formation(ours, rival, "pandoras_bench", duel, moves=moves, fast=fast, min_gain=-1.,
                                         seed=seed)
                for u in play(ours, found[0]):
                    self.assertEqual(u.coord[0] >= 2, u.troop_id not in ("dark_prince", "pekka"), (u, found))

    def test_a_shooter_in_front_may_be_pulled_back(self):
        self.assertFalse(usual_row("bomber", 0))
        self.assertTrue(usual_row("bomber", 2) and usual_row("pekka", 1) and usual_row("mini_pekka", 3))
        front = [replace(u, coord=(0, 0)) if u.troop_id == "musketeer" else u for u in OURS]
        found = better_formation(front, THEIRS, None, SIDES, moves=1, fast=self.engine, min_gain=-1.)
        self.assertTrue(found)

    def test_special_tiles_belong_to_the_cells(self):
        tiles, seen = {(0, 4): "cursed"}, []
        real = self.engine.results

        def spy(teams, *a, **k):
            seen.extend(teams)
            return real(teams, *a, **k)
        with patch.object(self.engine, "results", spy):
            better_formation(OURS, THEIRS, None, SIDES, moves=2, fast=self.engine, tiles=tiles)
        self.assertTrue(any(u.coord == (0, 4) for team in seen for u in team))
        for team in seen:
            for u in team:
                self.assertEqual(u.tile, tiles.get(u.coord))

    def test_the_better_carrier(self):
        a, b, gain = better_carrier(OURS, THEIRS, None, SIDES, fast=self.engine)
        self.assertEqual(a, (0, 2))
        moved = [replace(u, items=("dagger",) if u.coord == b else ()) for u in OURS]
        self.assertAlmostEqual(self.chance(moved) - self.chance(OURS), gain, delta=.06)


class InTheBrain(unittest.TestCase):
    def moves(self, left, engine):
        brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
        obs, state = scene(left)
        obs = brain._with_current_scout(obs, state)
        brain._remember_scouted_board(obs, state)
        with patch("mt_last_look.engine", return_value=engine), patch("mt_last_look.better_carrier", return_value=None), \
                patch("mt_last_look.better_formation", return_value=None) as search:
            brain._last_layout(obs, state, BotAction(K.WAIT), brain._scout_memory[-1][1])
        self.assertIs(search.call_args.kwargs["fast"], engine)
        return search.call_args.kwargs["moves"]

    def test_the_chain_fits_the_time_left(self):
        fast = object()
        self.assertEqual([self.moves(left, fast) for left in (12, 10, 8, 6, 5, 3)], [4, 4, 3, 2, 1, 1])
        self.assertEqual([self.moves(left, None) for left in (12, 6, 5)], [2, 2, 1])

    def broken_chain(self, engine):
        """How often the formation is searched when no drag ever lands."""
        brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
        obs, state = scene(11)
        obs = brain._with_current_scout(obs, state)
        brain._remember_scouted_board(obs, state)
        drags = [(HexCoord(0, 2), HexCoord(2, 4)), (HexCoord(2, 4), HexCoord(3, 3))]
        with patch("mt_last_look.engine", return_value=engine), patch("mt_last_look.better_carrier", return_value=None), \
                patch("mt_last_look.better_formation", return_value=(drags, .2)) as search:
            for _ in range(12):
                brain._last_layout(obs, state, BotAction(K.WAIT), brain._scout_memory[-1][1])
        return search.call_count

    def test_a_broken_chain_is_planned_again_but_not_for_ever(self):
        self.assertEqual(self.broken_chain(object()), 3)
        self.assertEqual(self.broken_chain(None), 1)

    def test_a_formation_that_did_not_arrive_is_planned_again(self):
        """The last drag of a chain has no drag after it that could notice the loss."""
        brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
        obs, state = scene(11)
        obs = brain._with_current_scout(obs, state)
        brain._remember_scouted_board(obs, state)
        ask = lambda: brain._last_layout(obs, state, BotAction(K.WAIT), brain._scout_memory[-1][1])
        a, b = HexCoord(3, 0), HexCoord(3, 4)
        with patch("mt_last_look.engine", return_value=object()), patch("mt_last_look.better_carrier", return_value=None), \
                patch("mt_last_look.better_formation", side_effect=[([(a, b)], .2), ([(a, b)], .2), None]) as search:
            self.assertEqual(ask().target_hex, b)
            self.assertIsNone(ask())                    # The Archer is still on (3,0).
            self.assertEqual(ask().target_hex, b)
            state.board[b] = state.board.pop(a)         # This time it arrives.
            for _ in range(4):
                self.assertIsNone(ask())
        self.assertEqual(search.call_count, 2)


class ByHand(unittest.TestCase):
    """Dec 23, round 5: the player pulled the Bomber back and the bot sent it to the front again."""

    def gate(self, before, after, round_number=5):
        now, units = [0.], lambda b: {HexCoord(*c): SlotReading(True, s, t) for c, (t, s) in b.items()}
        window = Mock()
        window.manual_input.side_effect = [True, False, False]
        bot = MergeTacticsBot(window=window, brain=RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False),
                              time_fn=lambda: now[0])
        bot.tracker.state.board = {c: OwnedUnit(u.troop_id, u.stars) for c, u in units(before).items()}
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=round_number, board_slots=units(after))
        bot._manual_gate(obs, None)
        now[0] = 2.1
        bot._manual_gate(obs, None)
        return bot.brain.formation_by_hand

    def test_a_moved_unit_is_noticed_and_a_click_or_a_sale_is_not(self):
        old = {(0, 2): ("bomber", 3), (0, 3): ("pekka", 2)}
        self.assertEqual(self.gate(old, {(1, 3): (None, 3), (0, 3): ("pekka", 2)}), 5)
        self.assertEqual(self.gate(old, {(0, 3): ("bomber", 3), (0, 2): ("pekka", 2)}), 5)
        self.assertIsNone(self.gate(old, old))
        self.assertIsNone(self.gate(old, {(0, 3): ("pekka", 2)}))
        self.assertIsNone(self.gate(old, {**old, (3, 1): ("archer", 1)}))

    def test_the_bot_leaves_the_formation_alone_for_the_round(self):
        brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
        brain.last_look = True
        obs, state = scene(11)
        move = BotAction(K.MOVE_ON_BOARD, "Row fix", source_hex=HexCoord(3, 0), target_hex=HexCoord(3, 4))
        with patch.object(brain, "_choose_action_impl", return_value=move), \
                patch.object(brain, "_last_layout", return_value=move) as look:
            self.assertEqual(brain.choose_action(obs, state).kind, K.MOVE_ON_BOARD)
            looks = look.call_count
            brain.formation_by_hand = 4
            self.assertEqual(brain.choose_action(obs, state).kind, K.WAIT)
            self.assertEqual(look.call_count, looks)
            brain.formation_by_hand = 3
            self.assertEqual(brain.choose_action(obs, state).kind, K.MOVE_ON_BOARD)
        brain.formation_by_hand = 4
        brain.reset_match_state()
        self.assertIsNone(brain.formation_by_hand)

    def test_the_rescue_of_a_front_shooter_does_not_stop_the_purchases(self):
        brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
        obs, state = scene(20)
        state.board = {HexCoord(0, 2): OwnedUnit("bomber", 3), HexCoord(0, 3): OwnedUnit("pekka", 2)}
        self.assertIsNotNone(brain._rescue_frontline_carry(obs, state))
        brain.formation_by_hand = 4
        self.assertIsNone(brain._rescue_frontline_carry(obs, state))


class InTheBot(unittest.TestCase):
    """League matches of Dec 23: 21 of 104 planned drags were refused by guards against loops."""

    def play(self, reason, moves):
        board = {HexCoord(0, 1): OwnedUnit("pekka", 2), HexCoord(3, 1): OwnedUnit("archer", 2)}
        tracker = ShadowStateTracker(ruler="spirit_empress")
        tracker.state.round_number, tracker.state.board = 5, board
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=5, time_left=10, elixir=0)
        bot = MergeTacticsBot(_FakeWindow(), _ScriptedReader([obs] * len(moves)),
                              _ScriptedBrain([BotAction(K.MOVE_ON_BOARD, reason, source_hex=a, target_hex=b)
                                              for a, b in moves]),
                              tracker, DEFAULT_LAYOUT, ruler="spirit_empress", sleep_fn=lambda _s: None,
                              time_fn=lambda: 10.0)
        return [bot.step()[2] for _ in moves]

    def test_a_planned_chain_passes_the_loop_guards_and_other_moves_do_not(self):
        cells = [HexCoord(0, 1), HexCoord(1, 0), HexCoord(2, 2), HexCoord(1, 3), HexCoord(0, 4), HexCoord(2, 0)]
        moves = [*zip(cells, cells[1:]), (HexCoord(2, 0), HexCoord(0, 4))]
        self.assertEqual(self.play("Last look: formation", moves), [True] * 6)
        self.assertEqual(self.play("Row fix", moves), [True] * 4 + [False] * 2)

    def test_the_league_shows_the_bot_its_card_levels(self):
        env = LiveLobbyEnv(RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False), seed=5, card_level=12,
                           max_rounds=2)
        env.run_match()
        state = env.table.bot.tracker.state
        known = {u.troop_id for u in state.board.values()} & set(TROOPS)
        self.assertTrue(known)
        self.assertEqual({state.card_levels.get(t) for t in known}, {12})


if __name__ == "__main__":
    unittest.main()
