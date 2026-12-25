"""Two units that changed places on the screen, and the last look that older rules used to undo.

From recorded matches: 21 of 82 swaps landed but were not believed, because one of the four names was unread
or misread. The bot then dragged the pair back (M8 R4) or sent the wrong unit to the front (M14 R2).
"""
from dataclasses import replace
import unittest
from unittest.mock import patch

from contracts import (ActionKind as K, BotAction, HexCoord as H, MatchShadowState, OpponentSlotReading, OwnedUnit,
                       ScreenMode, ScreenObservation, SlotReading)
from mt_actions import Pending, believed_ends
from mt_brain import RoyaleKingBrain

NONE = (None, None)


def cells(**units):
    return {H(int(k[1]), int(k[2])): SlotReading(True, stars, name, item) for k, (name, stars, item) in units.items()}


def verdict(action, before, after, believed, bench=((), ())):
    slots = [tuple(SlotReading(True, s, n) if n or s else SlotReading() for n, s in b) for b in bench]
    a = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=4, board_slots=before, bench_slots=slots[0])
    b = replace(a, board_slots=after, bench_slots=slots[1])
    return Pending(1, action, a, 0., False, believed).outcome(b, 1.)


def move(a, b):
    return BotAction(K.MOVE_ON_BOARD, source_hex=H(*a), target_hex=H(*b))


class RecordedSwaps(unittest.TestCase):
    """Readings of the session, one per way a name was lost."""

    def test_the_target_was_unread_before(self):
        before = cells(c03=("princess", 1, False), c23=(None, 3, True))
        after = cells(c03=("pekka", 3, True), c23=("princess", 1, False))
        a = move((0, 3), (2, 3))
        self.assertEqual(verdict(a, before, after, ("princess", "pekka")), "confirmed")
        self.assertEqual(verdict(a, before, after, NONE), "unknown")
        self.assertNotEqual(verdict(a, before, before, ("princess", "pekka")), "confirmed")

    def test_the_target_is_unread_after(self):
        before = cells(c30=("musketeer", 3, False), c04=("pekka", 3, False))
        after = cells(c30=("pekka", 3, False), c04=(None, 3, False))
        self.assertEqual(verdict(move((3, 0), (0, 4)), before, after, NONE), "confirmed")

    def test_the_target_was_misread_before(self):
        before = cells(c32=("bomber", 2, True), c01=("princess", 1, False))
        after = cells(c32=("pekka", 1, False), c01=("bomber", 2, True))
        self.assertEqual(verdict(move((3, 2), (0, 1)), before, after, ("bomber", "pekka")), "confirmed")

    def test_the_target_was_not_seen_before(self):
        before = cells(c31=("bomber", 1, False))
        after = cells(c31=("firecracker", 2, True), c32=("bomber", 1, False))
        self.assertEqual(verdict(move((3, 1), (3, 2)), before, after, ("bomber", "firecracker")), "confirmed")

    def test_misread_stars_on_the_way_to_an_empty_cell(self):
        before, after = cells(c13=(None, 1, True)), cells(c01=("golden_knight", 2, True))
        self.assertEqual(verdict(move((1, 3), (0, 1)), before, after, ("golden_knight", None)), "confirmed")

    def test_a_swap_with_the_bench(self):
        before, after = cells(c33=("princess", 1, False)), cells(c33=("bomber", 3, False))
        a = BotAction(K.BENCH_TO_BOARD, bench_slot=0, target_hex=H(3, 3))
        self.assertEqual(verdict(a, before, after, ("bomber", "princess"),
                                 (((None, 3),), (("princess", 1),))), "confirmed")
        hidden = cells(c33=(None, 1, False))
        self.assertEqual(verdict(a, hidden, hidden, ("bomber", "magic_archer"),
                                 ((("bomber", 1),), (("magic_archer", 1),))), "confirmed")


class NotASwap(unittest.TestCase):
    A = move((3, 0), (3, 2))

    def test_records_never_confirm_without_a_name_on_the_screen(self):
        before = cells(c30=("archer", 2, False), c32=(None, 1, False))
        for after in (cells(c30=(None, 2, False), c32=(None, 1, False)),
                      cells(c30=("archer", 2, False), c32=(None, 1, False)),
                      cells(c30=(None, 1, False), c32=("archer", 2, False)),
                      cells(c30=("archer", 2, False), c32=("archer", 2, False)),
                      cells(c30=("pekka", 1, False), c32=("archer", 2, False))):
            with self.subTest(after=after):
                self.assertNotEqual(verdict(self.A, before, after, ("archer", "princess")), "confirmed")

    def test_reversed_records_do_not_confirm_a_drag_that_failed(self):
        stands = cells(c30=("archer", 2, False), c32=("princess", 1, False))
        self.assertEqual(verdict(self.A, stands, stands, ("princess", "archer")), "unchanged")

    def test_records_of_both_ends(self):
        state = MatchShadowState(board={H(3, 0): OwnedUnit("archer", 2), H(3, 2): OwnedUnit("unknown", 1)},
                                 bench=[None, OwnedUnit("pekka", 1), None, None, None])
        self.assertEqual(believed_ends(self.A, state), ("archer", None))
        self.assertEqual(believed_ends(BotAction(K.BENCH_TO_BOARD, bench_slot=1, target_hex=H(3, 0)), state),
                         ("pekka", "archer"))
        self.assertEqual(believed_ends(BotAction(K.BENCH_TO_BOARD, bench_slot=0, target_hex=H(0, 0)), state), NONE)


class LastLookStays(unittest.TestCase):
    TEAM = {H(0, 3): OwnedUnit("pekka", 3, "dagger"), H(3, 0): OwnedUnit("princess", 1), H(3, 3): OwnedUnit("witch", 2)}

    RIVAL = {H(0, 1): "knight", H(0, 2): "pekka", H(3, 2): "musketeer", H(3, 3): "witch"}

    def setUp(self):
        self.brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
        self.brain.last_look = True

    def scene(self, team, item=None, left=11):
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY, round_number=4, time_left=left, elixir=0, player_hp=8, team_cap=len(team),
            team_deployed=len(team), bench_slots=(SlotReading(),) * 5, inventory_item_id=item,
            has_inventory_item=bool(item),
            board_slots={h: SlotReading(True, u.stars, u.troop_id, bool(u.item_id)) for h, u in team.items()},
            opponents=(OpponentSlotReading(slot=1, hp=8, is_next_opponent=True),), scouted_opponent_slot=1,
            scout_age=.5, scouted_board_slots={h: SlotReading(True, 2, n) for h, n in self.RIVAL.items()})
        state = MatchShadowState(ruler="dagger_duchess", round_number=4, player_hp=8, team_cap=len(team),
                                 board=dict(team), bench=[None] * 5, inventory_item_id=item)
        return obs, state

    def look(self, team, action=BotAction(K.WAIT), left=11):
        obs, state = self.scene(team, left=left)
        with patch.object(self.brain, "_choose_action_impl", return_value=action):
            return self.brain.choose_action(obs, state)

    def test_the_chosen_carrier_gets_the_dagger_despite_its_stars(self):
        with patch("mt_last_look.better_carrier", return_value=((0, 3), (3, 0), .07)):
            self.assertEqual(self.look(self.TEAM).kind, K.UNEQUIP_ITEM)
        bare = {h: replace(u, item_id=None) for h, u in self.TEAM.items()}
        obs, state = self.scene(bare, "dagger")
        a = self.brain.choose_action(obs, state)
        self.assertEqual((a.kind, a.target_hex), (K.EQUIP_ITEM, H(3, 0)))

    def test_older_rules_do_not_move_units_back(self):
        back = move((0, 3), (3, 4))
        with patch("mt_last_look.better_carrier", return_value=None), \
                patch("mt_last_look.better_formation", return_value=None):
            self.assertEqual(self.look(self.TEAM).kind, K.WAIT)
        for left in (9, 2):
            self.assertEqual(self.look(self.TEAM, back, left).reason, "Keep the last look")
        grown = {**self.TEAM, H(3, 0): OwnedUnit("princess", 2)}
        self.assertEqual(self.look(grown, back, 2).kind, K.MOVE_ON_BOARD, "another team, another formation")

    def test_a_drag_that_did_not_land_cancels_the_rest(self):
        drags = [(H(0, 3), H(3, 0)), (H(3, 0), H(1, 1))]    # The second one moves the Pekka on.
        with patch("mt_last_look.better_carrier", return_value=None), \
                patch("mt_last_look.better_formation", return_value=(drags, .2)):
            self.assertEqual(self.look(self.TEAM).target_hex, H(3, 0))
            self.assertEqual(self.look(self.TEAM).kind, K.WAIT, "the Princess is still on (3,0)")


if __name__ == "__main__":
    unittest.main()
