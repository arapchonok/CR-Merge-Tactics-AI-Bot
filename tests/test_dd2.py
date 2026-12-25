"""Dry, deterministic regression cases for the candidate and the fail-closed deployment path."""
import os
import random
import unittest
from dataclasses import replace
from unittest.mock import patch,Mock

from contracts import (ActionKind as K, BotAction, HexCoord as H, OwnedUnit, OpponentSlotReading as Opp,
                       ScreenObservation as Obs, ScreenMode as Mode, SlotReading as Slot, ShopOffer,MatchShadowState)
from mt_brain import RoyaleKingBrain
from mt_rules import SIM_TO_REAL_TIME,fast_win,pool_capacity_for_troop
from mt_sim import SimUnit
from mt_combat import fight
from dd2.audit import knowledge
from dd2.economy import Position,buy,deploy,offers,lines
from dd2.evaluation import portable,backend
from dd2.league import summarize
from dd2.opponents import Intelligence,threat_map
from dd2.release import validate_pairing,gates
from dd2.runtime import attach,Runtime
from dd2.scout_bank import group
from dd2.search import Search,budget,select
from dd2.training import allowance,SCHEDULE
from dd2.vision import VisionFusion
from dd2.vision_train import split_sessions


class Tactics(unittest.TestCase):
    def setUp(self):
        self.st=MatchShadowState(ruler="dagger_duchess",round_number=4,team_cap=3,player_hp=7,
                    board={H(0,2):OwnedUnit("knight",1),H(3,2):OwnedUnit("archer",2,"dagger"),
                           H(0,1):OwnedUnit("valkyrie",1)})
        self.obs=Obs(mode=Mode.DEPLOY,round_number=4,team_deployed=3,team_cap=3,time_left=13,
              player_hp=7,elixir=4,board_slots={h:Slot(True,u.stars,u.troop_id,bool(u.item_id)) for h,u in self.st.board.items()},
              opponents=(Opp(0,is_self=True),Opp(1,hp=5,is_next_opponent=True),Opp(2,hp=7,popup_trait_id="assassin"),Opp(3,hp=4)),
              scouted_board_slots={H(0,2):Slot(True,2,"bandit"),H(1,1):Slot(True,2,"royal_ghost")},
              scouted_opponent_slot=1,scout_age=.1,shop=(ShopOffer(0,"knight",2,True,True),
                 ShopOffer(1,"firecracker",3,True),ShopOffer(2,"musketeer",3,True)))
        self.root=BotAction(K.BUY_SHOP,shop_slot=0)

    def test_limit_and_cancellation(self):
        self.assertEqual([budget(x) for x in (2,3,4,7,8,15,16)],[25,25,75,75,150,150,250])
        for options in (dict(limit=.000001),dict(cancel=lambda:True)):
            self.assertEqual(Search().decide(self.obs,self.st,self.root,**options),(self.root,None))

    def test_merge_and_depth(self):
        search=Search(samples=2)
        chosen,report=search.decide(self.obs,self.st,self.root,limit=0)
        self.assertEqual(chosen,self.root)
        self.assertEqual(report["depth"],2)
        self.assertGreater(report["combats"],1)
        self.assertLessEqual(len(report["alternatives"]),3)
        self.assertTrue(all(abs(sum(r["p"])-1)<1e-8 for r in report["alternatives"]))
        self.assertEqual(self.st.board[H(0,2)].stars,1)
        self.assertEqual(search.decide(self.obs,self.st,self.root),(self.root,None))
        search.reset()
        self.assertFalse(search.intel.seats)
        self.assertFalse(search.searched)

    def test_avoid_blind_search(self):
        for obs in (replace(self.obs,scout_age=16),replace(self.obs,scouted_opponent_slot=3),
                    replace(self.obs,board_slots={}),replace(self.obs,mode=Mode.BATTLE)):
            self.assertEqual(Search().decide(obs,self.st,self.root),(self.root,None))

    def test_hidden_unit_consumes_only_permitted_pool(self):
        intel=Intelligence()
        peek=replace(self.obs,scouted_board_slots={H(1,1):Slot(True,2,None)})
        profile=intel.observe(peek,self.st)
        self.assertEqual(intel.sample(profile,{"knight":1},random.Random(1)),())
        pool={"knight":2}
        sim=intel.sample(profile,pool,random.Random(1))
        self.assertEqual(sim[0].coord,(1,1))
        self.assertEqual(pool,{"knight":0})
        self.assertEqual(Intelligence.pool(self.st,None,self.obs)["archer"],pool_capacity_for_troop("archer")-2)

    def test_telemetry_risk_limited_to_highlight(self):
        self.assertTrue(all(r["raw_hit"]>0 for r in threat_map(self.obs,self.st)))
        self.assertEqual(len({r["column"] for r in threat_map(self.obs,self.st)}),2)
        for obs in (replace(self.obs,scout_age=18),replace(self.obs,scouted_opponent_slot=2)):
            self.assertFalse(threat_map(obs,self.st))

    def test_no_sales_for_unknown_or_unseen_card(self):
        self.st.bench[0]=OwnedUnit("archer")
        root=BotAction(K.SELL_BENCH,bench_slot=0)
        for offers in (self.obs.shop,(ShopOffer(0,"unknown",3),)):
            plans=list(lines(replace(self.obs,elixir=1,shop=offers),self.st,root))
            self.assertFalse(any(p.steps[0].kind==K.SELL_BENCH for p in plans))

    def test_stale_board_and_manual_action(self):
        self.assertTrue(Runtime.stable(self.obs,self.obs,self.root))
        same=replace(self.obs,shop=tuple(replace(o,confidence=.874) for o in self.obs.shop))
        self.assertTrue(Runtime.stable(self.obs,same,self.root))
        different=replace(self.obs,shop=tuple(replace(o,cost=5) for o in self.obs.shop))
        self.assertFalse(Runtime.stable(self.obs,different,self.root))
        for obs in (replace(self.obs,elixir=3),replace(self.obs,mode=Mode.BATTLE),
                    replace(self.obs,opponents=()),replace(self.obs,time_left=0)):
            self.assertFalse(Runtime.stable(self.obs,obs,self.root))
        b=RoyaleKingBrain(load_default_nnue=False)
        b.dd2=Search()
        b.dd2.searched.add((4,1,K.WAIT))
        b.cancel_planned_actions()
        self.assertFalse(b.dd2.searched)

    def test_shadow_never_replaces_chosen_action(self):
        b=RoyaleKingBrain(load_default_nnue=False,duchess_search=False)
        with patch.dict(os.environ,MT_DD2="shadow"):
            self.assertEqual(attach(b).mode,"shadow")
        with patch.object(b,"_choose_action_impl",return_value=self.root),patch.object(
                b.dd2,"decide",return_value=(BotAction(K.WAIT),{"samples":2})):
            self.assertEqual(b.choose_action(self.obs,self.st),self.root)
            self.assertEqual(b.dd2_decisions,1)

    def test_no_direct_enable_or_unverified_live(self):
        for mode in ("candidate","on","off"):
            with patch.dict(os.environ,MT_DD2=mode):
                self.assertIsNone(attach(Mock()))

    def test_no_false_scout_identity(self):
        model=VisionFusion()
        model.memory[H(1,1)]=(Slot(True,2,"knight"),.1)
        obs=replace(self.obs,scouted_board_slots={H(1,1):Slot(True,2,None)})
        self.assertIsNone(model.observe(obs,[],2,.2).scouted_board_slots[H(1,1)].troop_id)
        self.assertFalse(model.memory)

    def test_extra_badge_does_not_change_building(self):
        model=VisionFusion()
        obs=replace(self.obs,scouted_board_slots={H(1,1):Slot(True,2,"tombstone")})
        self.assertEqual(model.observe(obs,[("scout",H(1,1),None,2,None)],1,1),obs)

    def test_move_after_animating_without_hallucinating_an_army(self):
        vision=VisionFusion()
        unit=Slot(True,2,"bandit")
        def see(t,h,u):
            obs=replace(self.obs,scouted_board_slots={h:u})
            return vision.observe(obs,[],1,t).scouted_board_slots[h]
        a,b=H(1,1),H(1,2)
        see(0,a,unit)
        self.assertIsNone(see(.1,a,Slot(True,2,None)).troop_id)
        self.assertEqual(vision.obscured,{a})
        see(.2,b,unit)
        self.assertEqual(vision.moves,[(a,b,"bandit")])
        see(.9,b,Slot(True,2,None))
        self.assertFalse(vision.memory)
        see(1,a,unit)
        vision.confirmed(self.root)
        self.assertFalse(vision.memory)


class Planning(unittest.TestCase):
    def test_strict_holdout(self):
        from dd2.certify import validate
        splits={"train":["session_rec01"],"val":[],"test":["session_rec02"]}
        fresh=["session_rec21","frames/f0001_m1_r1_scout_enemy_item.jpg","2,2","knight",2]
        old=[splits["test"][0],*fresh[1:]]
        self.assertTrue(validate([fresh],splits))
        self.assertFalse(validate([old],splits))
        for bad in ([],[old,fresh],[fresh,fresh],[[splits["train"][0],*fresh[1:]]],
                    [[fresh[0],"../bad",*fresh[2:]]]):
            with self.assertRaises(ValueError):
                validate(bad,splits)

    def test_paid_environment_requires_provider_control(self):
        from dd2.training import train
        with patch.dict(os.environ,RUNPOD_POD_ID="test"):
            with self.assertRaises(RuntimeError):
                train()

    def test_training_resume_keeps_scenarios(self):
        import json
        import tempfile
        from pathlib import Path
        from concurrent.futures import ThreadPoolExecutor
        from dd2 import training
        with tempfile.TemporaryDirectory() as work, patch.object(training,"ROOT",Path(work)), \
                patch.object(training,"training_id",return_value="fixture"), \
                patch.object(training,"ProcessPoolExecutor",ThreadPoolExecutor), \
                patch.object(training,"play",side_effect=lambda j:(j[1]%4+1,[])) as play, \
                patch.object(training,"_distill_nnue_from_buffer",return_value={}),patch("builtins.print"):
            training.train(generations=2)
            path=Path(work)/"training.json"
            original=json.loads(path.read_text())
            self.assertEqual(play.call_count,160)
            training.train(generations=2,resume=True)
            self.assertEqual(play.call_count,160)
            self.assertEqual(original["epochs"],json.loads(path.read_text())["epochs"])
            with self.assertRaises(ValueError):
                training.train(generations=2,pop=5,resume=True)

    def test_fourth_and_top_two(self):
        def row(p):
            return dict(p=p,top2=sum(p[:2]),hp=5,cash=3,prior=0)
        a,b,c=map(row,([.45,.44,.03,.08],[.48,.35,.15,.02],[.45,.44,.09,.02]))
        self.assertIs(select([a,b,c])[0],c)
        self.assertIs(select([a,b,c],True)[0],b)

    def test_purchase_cascades_and_charges(self):
        team=(SimUnit("knight",2,(0,1),("dagger",)),)
        pos=Position(team,(("knight",1),None),2,3,charges=1)
        after=buy(pos,"knight",2)
        self.assertEqual((after.team[0].stars,after.cash,after.charges),(3,3,0))
        self.assertEqual(after.team[0].items,("dagger",))
        self.assertEqual(pos.team[0].stars,2)

    def test_full_bench_and_first_choice(self):
        pos=Position((),(("archer",1),),0,2,True,True)
        self.assertIsNone(buy(pos,"knight",2))
        after=buy(replace(pos,bench=(None,)),"knight",2)
        self.assertEqual(after.bench,(("knight",2),))
        self.assertFalse(after.free or after.choice)
        self.assertIsNone(buy(after,"knight",2))

    def test_no_illegal_swap(self):
        p=Position((SimUnit("knight",1,(0,0),("dagger",)),),(("archer",1),),0,1)
        self.assertIsNone(deploy(p,0,(0,0),{}))
        self.assertIsNone(deploy(p,0,(0,1),{}))
        self.assertEqual(list(offers({"knight":1},random.Random(0))),["knight"])

    def test_trace_does_not_change_result(self):
        a=[SimUnit("royal_ghost",2,(0,1)),SimUnit("bandit",1,(1,2))]
        b=[SimUnit("archer",2,(3,1)),SimUnit("knight",1,(0,2))]
        trace=[]
        self.assertEqual(fight(a,b,seed=10),fight(a,b,seed=10,trace=trace))
        self.assertTrue({"jump","target","damage"}.issubset({t[3] for t in trace}))

    def test_rules_and_time_boundary(self):
        facts=knowledge()
        self.assertEqual(len(facts["troops"]),29)
        self.assertFalse(any(t["differences"] for t in facts["troops"].values()))
        lim = 10 / SIM_TO_REAL_TIME  # sim seconds that make 10 real seconds
        self.assertTrue(fast_win(True,lim-1e-3))
        self.assertFalse(fast_win(True,lim))

    def test_runtime_equality(self):
        batches=[([1,0],3500,3),([9,9,10,5],-132,0),([0,5,0],0,123)]
        self.assertEqual(backend()(batches,32),portable(batches,32))
        self.assertEqual(portable(batches[:1],32),[[32,0,0,0]])
        with self.assertRaises(ValueError):
            portable([([1],0,3)],1)

    def test_disjoint_data(self):
        parts=split_sessions([str(i) for i in range(42)])
        self.assertEqual([len(x) for x in parts.values()],[30,6,6])
        self.assertEqual(len(set().union(*parts.values())),42)
        s="session_rec20"
        self.assertEqual(group(s,"f1_m1_r1_"),group(s,"f2_m2_r2_"))

    def test_no_spending_outside_budget(self):
        self.assertLess(allowance(3),3*3600)
        self.assertEqual(allowance(3,8.99),0)
        for val in (0,-1,float("inf"),float("nan")):
            with self.assertRaises(ValueError):
                allowance(val)
        self.assertEqual([SCHEDULE.count(k) for k in ("champion","history","experiment","counter","random")],[6,5,4,3,2])

    def test_promotion_rejects_small_or_missing_reports(self):
        data=[dict(seed=i,baseline=2,candidate=1) for i in range(200)]
        self.assertFalse(summarize(data)["gate"])
        self.assertFalse(validate_pairing({"rows":data},list(range(200)),"bad","screen"))
        with patch("dd2.release.load",return_value={}):
            self.assertFalse(any(gates().values()))
