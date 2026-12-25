"""Regression cases for Duchess from round five onward."""
from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np

from contracts import (ActionKind as K, BotAction, HexCoord as H, MatchShadowState, OwnedUnit as U,
                       OpponentSlotReading, QuestOption, ScreenMode, ScreenObservation, ShopOffer, SlotReading)
from mt_actions import EMERGENCY_HIGH_STAR_SALE, emergency_sale_evidence, sell_evidence
from mt_brain import RoyaleKingBrain
from mt_late import retrieve_id
from mt_league_env import FourPlayerLobbyEnv
from mt_search import _purchase, proposals, sampled_enemy, select, units
from mt_sim import SimUnit
from tools.combat_data_v3 import evidence_error
from tools.fit_combat import rows_to_examples, simulate_example, evaluate_predictions, _fight_nll


def team():
    return MatchShadowState(ruler="dagger_duchess", round_number=6, team_cap=6, player_hp=2,
                            board={H(i//3 * 3, i%3): U(t, 3 if i == 0 else 1)
                                   for i,t in enumerate(("pekka", "knight", "giant", "archer",
                                                         "magic_archer", "musketeer"))})


def offer(reward="hidden_recruit", **kw):
    return ScreenObservation(mode=ScreenMode.QUEST_CHOICE, quest_options=(
        QuestOption(0, "team_size", confidence=.86), QuestOption(1, reward, confidence=.9)), **kw)


class QuestTests(unittest.TestCase):
    def test_choose_immediate_power_or_keep_room(self):
        st = team()
        b = RoyaleKingBrain(late_game=True)
        self.assertEqual(b.choose_action(offer(elixir=0), st).quest_index, 1)
        self.assertEqual(b.choose_action(offer(elixir=4), st).quest_index, 0)
        self.assertEqual(b.choose_action(offer(elixir=4, team_deployed=6, time_left=3), st).quest_index, 1)
        self.assertEqual(b.choose_action(offer(elixir=4, time_left=3), st).quest_index, 0)
        st.bench[0] = U("unknown", 3)
        self.assertEqual(b.choose_action(offer(elixir=0), st).quest_index, 1)
        st.bench[0] = U("witch", 2)
        self.assertEqual(b.choose_action(offer(elixir=0), st).quest_index, 0)
        st.player_hp = 8
        self.assertEqual(b.choose_action(offer("pekka_3star"), st).quest_index, 1)
        self.assertEqual(b.choose_action(offer("pekka_3star", elixir=8), st).quest_index, 0)
        self.assertEqual(RoyaleKingBrain(late_game=False).choose_action(offer("pekka_3star"), st).quest_index, 0)

    def test_protect_last_reserve_from_both_sales(self):
        st = team()
        st.team_cap = 7
        st.chosen_quests.append("team_size")
        st.board[H(2, 1)] = U("trait_dummy")
        st.bench[0] = U("witch")
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, team_cap=7, team_deployed=6, round_number=6,
                                bench_slots=(SlotReading(True, 1, "witch"),))
        self.assertFalse(sell_evidence(st, obs, 0))
        self.assertFalse(sell_evidence(st, replace(obs, team_cap=1, team_deployed=2), 0))
        st.bench[1] = U("bomber")
        obs2 = replace(obs, bench_slots=obs.bench_slots+(SlotReading(True, 1, "bomber"),))
        self.assertTrue(sell_evidence(st, obs2, 0))
        st.bench[0] = U("witch", 3)
        self.assertFalse(emergency_sale_evidence(st, replace(obs, bench_slots=(SlotReading(True,3,"witch"),)),
                                                 0, EMERGENCY_HIGH_STAR_SALE))

    def test_round_five_growth_is_not_a_quest_or_an_eighth_slot(self):
        from mt_state import ShadowStateTracker
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        st = tracker.state
        st.team_cap, st.round_number = 5, 4
        tracker._capture_pending_quest_options(offer(), 4)
        tracker._try_resolve_passive_quest(ScreenObservation(mode=ScreenMode.DEPLOY, team_cap=6), 5)
        self.assertNotIn("team_size", st.chosen_quests)
        st.team_cap = 6
        self.assertTrue(tracker._apply_quest_reward("team_size"))
        self.assertFalse(tracker._apply_quest_reward("team_size"))
        self.assertEqual(st.team_cap, 7)
        st.team_cap, st.round_number = 6, 5
        for val in (1, 6, 8):
            obs = ScreenObservation(mode=ScreenMode.DEPLOY, team_cap=val, team_deployed=6)
            self.assertEqual(st.validated_team(obs).team_cap, 7)

    def test_actual_deploy_before_auto_fill(self):
        env = FourPlayerLobbyEnv([RoyaleKingBrain() for _ in range(4)], seed=191)
        seat = env.seats[0]
        seat.state = st = team()
        st.bench[0] = U("witch", 2)
        env._apply_quest_reward(seat, "team_size")
        seat.elixir = 0
        seat.shop_tids = [None]*3
        obs = env._build_observation(seat, round_number=6, next_opp_seat=1, time_left=10, scouted_seat=None)
        self.assertEqual((obs.team_deployed, obs.team_cap), (6,7))
        self.assertEqual(seat.brain.choose_action(obs, st).kind, K.BENCH_TO_BOARD)


class PlanningTests(unittest.TestCase):
    def test_sold_unit_not_in_next_shop_cascade(self):
        st = team()
        st.bench[:2] = [U("witch",2), U("archer",2)]
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, elixir=0, time_left=10,
                                shop=(ShopOffer(0,"archer",2,False),),
                                bench_slots=(SlotReading(True,2,"witch"),SlotReading(True,2,"archer")))
        p, = proposals(obs, st, BotAction(K.SELL_BENCH,bench_slot=0), units(st))
        self.assertEqual((p.merges,p.reserve,p.gestures), (2,(),2))
        self.assertEqual(st.bench[0].troop_id, "witch")
        self.assertEqual(st.bench[1].stars, 2)
        self.assertFalse(_purchase(p.board, "witch", 2, p.reserve, 0, st, previous=p.merges))

    def test_cascade_vacancy_and_items(self):
        st = team()
        st.board[H(0,0)] = U("archer",2,"dagger")
        reserve = (SimUnit("witch",2,(-1,0)),)
        b, cash, n, left, steps = _purchase(units(st),"archer",1,reserve,0,st,allow_fill=True)
        self.assertEqual((len(b),cash,n,left,steps), (6,2,2,(),1))
        self.assertEqual(next(u.items for u in b if u.troop_id=="archer"), ("dagger",))
        self.assertEqual(len({u.coord for u in b}),6)

    def test_first_free_fill_requires_a_slot_and_time(self):
        st = team()
        st.first_free_available = True
        st.team_cap = 7
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, team_cap=7, team_deployed=6, elixir=0, time_left=6,
                                shop=(ShopOffer(0, "witch", None, False),))
        act = BotAction(K.BUY_SHOP,shop_slot=0)
        p, = proposals(obs,st,act,units(st))
        self.assertEqual((len(p.board),p.money,p.gestures), (7,0,2))
        for bad in (replace(obs,time_left=2),replace(obs,team_deployed=None)):
            self.assertFalse(list(proposals(bad,st,act,units(st))))

    def test_bubble_limits_lethal_risk(self):
        a = dict(top2=.8, p=[.5], lethal=.5, hp=1, cash=4, win=.7, fast=.1)
        b = dict(a,top2=.79,p=[.49],lethal=.2)
        self.assertIs(select([a,b],bubble=True),b)
        self.assertIs(select([a,b],final=True,bubble=True),a)
        st = team()
        st.player_hp = 5
        obs = ScreenObservation(opponents=tuple(OpponentSlotReading(i,alive=i!=3,hp=0 if i==3 else 3)
                                                for i in (1,2,3)))
        brain = RoyaleKingBrain(late_game=True)
        brain._econ_forecast = lambda *_: dict(p_win=.85,loss_hp=3,margins=[-6,-1,2,2])
        self.assertEqual(brain._econ_urgency(obs,st,5,6)["urgency"], .25)

    def test_observed_only_no_upgrade_limit(self):
        st = team()
        enemy = units(st)
        self.assertEqual(sampled_enemy(enemy,ScreenObservation(scout_age=14),st,random.Random(1),
                                      {"knight":2}, changes=[[0]*5,[0]*5]),enemy)


class DataTests(unittest.TestCase):
    def test_hash_verification(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            dig = hashlib.sha256(b"a").hexdigest()
            for f in ("start","last"):
                (folder/f).write_bytes(b"a")
            label = dict(frame="start", frame_sha256=dig, evidence=dict(frame="start",last="last",
                         frame_hashes={"start":dig,"last":dig}))
            self.assertIsNone(evidence_error(folder,label,["start"]))
            self.assertTrue(evidence_error(folder,label,["wrong"]))
            (folder/"last").write_bytes(b"b")
            self.assertEqual(evidence_error(folder,label,["start"]),"evidence_hash_mismatch")

    def test_terminal_damage_censored(self):
        b = {"0,1":dict(troop_id="archer", stars=2, has_item=True)}
        ex, = rows_to_examples([dict(prev_round_board=b, battle_enemy_board=b, hp_before=1,
                                     hp_after=0, real_win=0., outcome="loss")])
        self.assertEqual(ex.enemy[0].items, ("unknown_item",))
        pred = simulate_example(ex,rollouts=1)
        self.assertEqual(_fight_nll(ex,pred), _fight_nll(ex,pred,hp_loss_weight=0))
        self.assertIsNone(evaluate_predictions([ex],[pred])["hp_mae"])

    def test_prototypes_require_two_sessions(self):
        x = np.array([1.,0.])
        bank = np.stack([x,x])
        ids = np.array(["archer","archer"])
        self.assertIsNone(retrieve_id(x,bank,ids,np.array(["a","a"])))
        self.assertEqual(retrieve_id(x,bank,ids,np.array(["a","b"])),"archer")
        self.assertIsNone(retrieve_id(x,bank,np.array(["archer","princess"]),np.array(["a","b"])))
