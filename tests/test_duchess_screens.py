"""Duchess execution, opening and economy regressions from the Dec 21 session."""
from dataclasses import replace
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import cv2
from contracts import (ActionKind as K, BotAction, HexCoord as H, MatchShadowState,
                       OpponentSlotReading, OwnedUnit, ScreenMode, ScreenObservation, ShopOffer,
                       SlotReading as Slot)
from mt_actions import Pending, bench_source_conflict
from mt_bot import MergeTacticsBot
from mt_brain import RoyaleKingBrain
from mt_combat import Unit
from mt_rules import card_level_scale, cycle_has_followup
from mt_search import sim_units_from_fr, units
from mt_state import ShadowStateTracker
from mt_vision import ScreenReader, _resolve_single_scout_trait_gap

SESSION = Path(__file__).resolve().parents[1] / "runs/flight_recorder/session_rec40/frames"


class Rules(TestCase):
    def test_collection_level_is_not_stars(self):
        ref = Unit(0, "pekka", 1, (0, 0), card_level=16)
        low = Unit(0, "pekka", 1, (0, 0), card_level=11)
        for _ in range(2):
            self.assertAlmostEqual(ref.maximum / low.maximum, 1.02**5)
            self.assertAlmostEqual(ref.power / low.power, 1.02**5)
            self.assertEqual(ref.interval, low.interval)
            ref.upgrade()
            low.upgrade()
        self.assertEqual(card_level_scale(None), 1.0)
        self.assertEqual(card_level_scale(999), 1.0)
        self.assertEqual(card_level_scale(16), 1.0)

    def test_level_propagation_and_reset(self):
        tr = ShadowStateTracker(ruler="dagger_duchess")
        tr.state.board[H(0, 2)] = OwnedUnit("knight")
        o = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=1, team_deployed=1, team_cap=2,
                              board_slots={H(0, 2): Slot(True, 1, "knight", card_level=12)})
        tr.reconcile(o)
        self.assertEqual(tr.state.card_levels, {})
        tr.reconcile(o)
        self.assertEqual(units(tr.state)[0].card_level, 12)
        u = sim_units_from_fr({"0,2": {"troop_id": "knight", "card_level": 12}})
        self.assertEqual(u[0].card_level, 12)
        other = replace(o, board_slots={H(0, 2): Slot(True, 1, "knight", card_level=15)})
        tr.reconcile(other)
        self.assertEqual(tr.state.card_levels["knight"], 12)
        tr.reconcile(other)
        self.assertNotIn("knight", tr.state.card_levels)
        tr.reconcile(other)
        self.assertEqual(tr.state.card_levels["knight"], 15)
        tr.reset()
        self.assertFalse(tr.state.card_levels)

    def test_trade_credit_is_deferred_and_useful_rolls_remain(self):
        archer = [ShopOffer(0, "archer", 2, True)]
        self.assertFalse(cycle_has_followup(archer, 2, time_left=8, sales=2))
        self.assertTrue(cycle_has_followup(archer, 2, time_left=8, sales=2, modifier="smart_trade"))
        self.assertFalse(cycle_has_followup(archer, 1, time_left=8, sales=2, modifier="smart_trade"))
        self.assertFalse(cycle_has_followup(archer, 2, time_left=8, sales=2, modifier="trade_training"))
        merge = [replace(archer[0], has_upgrade_arrow=True)]
        self.assertTrue(cycle_has_followup(merge, 2, time_left=8, sales=2, modifier="trade_training"))
        self.assertTrue(cycle_has_followup(archer, 3, time_left=6, sales=1))
        self.assertFalse(cycle_has_followup(archer, 3, time_left=3, sales=1))
        self.assertTrue(cycle_has_followup([ShopOffer(0, "spear_goblin", 2, True)], 2, time_left=5))

    def test_opening_uses_real_carrier_without_mutating_the_board(self):
        from mt_search import opening_choice
        st = MatchShadowState(ruler="dagger_duchess",round_number=1,team_cap=2,
                              board={H(3,2): OwnedUnit("spear_goblin")})
        offers = [ShopOffer(0,"archer",2,True),ShopOffer(1,"royal_ghost",3,True)]
        def holder(preview, candidates, modifier):
            return next((h,u) for h,u in candidates if u.troop_id != "spear_goblin")
        def duel(pair, *args, **kwargs):
            equipped = [u.troop_id for u in pair if u.items]
            self.assertEqual(len(equipped),1)
            self.assertNotIn("spear_goblin",equipped)
            win = "archer" in equipped
            return Mock(win=win, hp_delta=1 if win else -1)
        with patch("mt_search.fight",side_effect=duel):
            pick = opening_choice(st, offers, first_choice=False, choose_carrier=holder)
            self.assertEqual(pick.slot,0)
            merge = ShopOffer(0,"spear_goblin",2,True)
            self.assertIsNone(opening_choice(st,[merge,offers[1]],first_choice=False,choose_carrier=holder))
        self.assertEqual(list(st.board),[H(3,2)])
        self.assertIsNone(st.board[H(3,2)].item_id)

    def test_single_trait_is_not_enough(self):
        b = {H(0, 0): Slot(True, 3, "knight"), H(0, 1): Slot(True, 2, "goblin_machine"),
             H(3, 1): Slot(True, 2, None)}
        _resolve_single_scout_trait_gap(b, ("noble",))
        self.assertIsNone(b[H(3, 1)].troop_id)
        _resolve_single_scout_trait_gap(b, ("noble", "superstar"))
        self.assertEqual(b[H(3, 1)].troop_id, "royal_giant")

    def test_scout_refresh_once_and_not_for_ghost(self):
        for r in (1, 2):
            st = MatchShadowState(ruler="dagger_duchess",round_number=r,team_cap=r+1)
            st.scouted_slots_this_round.add(1)
            opp = OpponentSlotReading(1, is_next_opponent=True, alive=True, hp=10)
            o = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=r, time_left=7, scout_age=6,
                                  team_deployed=r+1, team_cap=r+1, opponents=(opp,),
                                  scouted_board_slots={H(0, 2): Slot(True, 1, "knight")})
            brain = RoyaleKingBrain(load_default_nnue=False)
            ghost = replace(o, opponents=(replace(opp,hp=0,alive=False),))
            self.assertIsNone(brain._duchess_scout(ghost,st,r+1,0))
            self.assertEqual(brain._duchess_scout(o,st,r+1,0).kind,K.SCOUT_OPPONENT)
            self.assertIsNone(brain._duchess_scout(o,st,r+1,0))

    def test_wrong_unit_is_not_dragged(self):
        tr = ShadowStateTracker(ruler="dagger_duchess")
        tr.state.bench[3] = OwnedUnit("pekka")
        o = ScreenObservation(mode=ScreenMode.DEPLOY,
                              bench_slots=(Slot(),)*3+(Slot(True,2,"stab_goblin"),Slot(True,1,"pekka")))
        a = BotAction(K.BENCH_TO_BOARD, bench_slot=3, target_hex=H(0,2),
                      expected_troop="pekka",expected_stars=1)
        self.assertTrue(bench_source_conflict(a,tr.state,o))
        win,layout = Mock(),Mock()
        layout.bench_slot_centers=[(.1,.8)]*5
        bot=MergeTacticsBot(window=win,layout=layout,reader=Mock(),tracker=tr)
        with patch.object(bot,"_live_board_reader",return_value=True):
            self.assertFalse(bot.execute_action(a,(0,0,608,1094),o))
        win.drag.assert_not_called()
        self.assertEqual(bot._last_drag_outcome,"resync")

    def test_unknown_drag_does_not_commit_when_live(self):
        tr=ShadowStateTracker(ruler="dagger_duchess")
        tr.state.bench[0]=OwnedUnit("barbarian")
        o=ScreenObservation(mode=ScreenMode.DEPLOY,bench_slots=(Slot(True,1,"barbarian"),)+(Slot(),)*4)
        a=BotAction(K.BENCH_TO_BOARD,bench_slot=0,target_hex=H(0,4))
        layout=Mock()
        layout.bench_slot_centers=[(.1,.8)]*5
        bot=MergeTacticsBot(window=Mock(),layout=layout,reader=Mock(),tracker=tr,sleep_fn=lambda _:None)
        bot._stage_inputs=True
        with patch.object(bot,"_bench_drag_outcome",return_value="uncertain"):
            self.assertTrue(bot.execute_action(a,(0,0,608,1094),o))
        self.assertEqual(tr.state.bench[0].troop_id,"barbarian")
        self.assertNotIn(H(0,4),tr.state.board)
        self.assertEqual(bot._deferred,(a,o))


@skipUnless((SESSION/"f0630_m3_r4_scout_enemy_item.jpg").exists(),"local Dec 21 keyframes")
class Replay(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = ScreenReader()

    def read(self,n):
        path=next(SESSION.glob(f"f{n:04d}_*.jpg"))
        return self.reader.read(cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB))

    def test_pandora_and_identification(self):
        before, after = self.read(629), self.read(631)
        self.assertEqual(before.bench_slots[4].troop_id,"barbarian")
        a = BotAction(K.BENCH_TO_BOARD, bench_slot=4, target_hex=H(0,4),
                      expected_troop="barbarian", expected_stars=1)
        self.assertFalse(bench_source_conflict(a, MatchShadowState(arena_modifier="pandoras_bench"), before))
        self.assertEqual(Pending(178, a, before, 0).outcome(after, .6), "confirmed")
        self.assertEqual(self.read(630).scouted_board_slots[H(3,1)].troop_id,"royal_giant")
        for n in (638,640,643,646):
            o=self.read(n)
            self.assertFalse(o.bench_slots[4].occupied)
            self.assertEqual(o.board_slots[H(0,4)].troop_id,"barbarian")
        self.assertEqual(self.read(649).bench_slots[1].troop_id,"barbarian")

    def test_merge_flash_does_not_invent_an_archer(self):
        for n,cell in ((130,H(0,4)),(267,H(0,0)),(337,H(1,0))):
            reading = self.read(n).board_slots[cell]
            self.assertTrue(reading.occupied)
            self.assertIsNone(reading.troop_id)
        self.assertEqual(self.read(510).bench_slots[0].troop_id, "archer")

    def test_result_banners(self):
        for n in (163,580):
            self.assertEqual(self.read(n).battle_result,"win")
        self.assertIsNone(self.read(221).battle_result)
        self.assertFalse(self.read(442).eliminated)
        self.assertTrue(self.read(224).eliminated)

    def test_first_choice_and_dead_roll(self):
        for n in (426,504):
            o=self.read(n)
            rnd=1 if n==426 else 3
            o=replace(o,round_number=rnd)
            st=MatchShadowState(ruler="dagger_duchess",team_cap=rnd+1,round_number=rnd,
                player_hp=o.player_hp,arena_modifier="first_choice",first_choice_available=n==426,
                board={c:OwnedUnit(u.troop_id,u.stars,"dagger" if u.has_item else None)
                       for c,u in o.board_slots.items() if u.occupied},
                bench=[OwnedUnit(u.troop_id,u.stars) if u.occupied else None for u in o.bench_slots])
            brain=RoyaleKingBrain(load_default_nnue=False,duchess_search=True,search_budget_ms=0)
            a=brain.choose_action(o,st)
            if n==426:
                self.assertEqual(a.kind,K.BUY_SHOP)
                self.assertEqual(o.shop[a.shop_slot].troop_id,"giant")
            else:
                self.assertNotEqual(a.kind,K.SELL_BENCH)
