import random
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

from contracts import (ActionKind as K, BotAction, MatchShadowState, ScreenObservation, ScreenMode,
                       OwnedUnit, HexCoord, OpponentSlotReading, SlotReading, ShopOffer)
from mt_actions import Pending, sell_evidence
from mt_belief import BeliefPoolTracker
from mt_bot import MergeTacticsBot
from mt_brain import RoyaleKingBrain
from mt_combat import Combat, Side, SPECIAL, Unit, fight
from mt_data import TROOPS, ITEMS, TRAITS
from mt_layout import DEFAULT_LAYOUT
from mt_league_env import FourPlayerLobbyEnv, TRAINING_ARENA_MODIFIERS
from mt_rules import QUESTS, REFERENCE, SIM_TO_REAL_TIME, fast_win, pool_capacity_for_troop
from mt_search import refine, select
from mt_sim import SimUnit, simulate_round
from mt_state import ShadowStateTracker
from tools.combat_data import result_label
from tools.train_selfplay import placement_gate, lobby_rulers


def u(tid, stars=1, c=2, item=None):
    return SimUnit(tid, stars, (0,c), (item,) if item else ())


def env(mod="last_stand"):
    return FourPlayerLobbyEnv([RoyaleKingBrain(load_default_nnue=False) for _ in range(4)],
                              arena_modifier=mod, rulers=tuple(QUESTS)[:4], max_rounds=1)


class Rules(unittest.TestCase):
    def test_stats_and_costs_all_stars(self):
        self.assertEqual(len(TROOPS), 29)
        for tid, spec in TROOPS.items():
            for i in range(4):
                unit = Unit(0,tid,i,12)
                self.assertEqual(unit.maximum, REFERENCE[tid]["hp"][i])
                self.assertEqual(unit.power, REFERENCE[tid]["damage"][i])
            self.assertEqual(pool_capacity_for_troop(tid), {2:8,3:6,4:4,5:4}[spec.cost])
        self.assertEqual(len(QUESTS), 11)
        self.assertEqual(len(TRAINING_ARENA_MODIFIERS), 20)
        self.assertEqual({lobby_rulers(i)[1] for i in range(220)}, set(QUESTS))

    def test_combat_is_reproducible_across_catalog(self):
        rng = random.Random(2026)
        for i, tid in enumerate(list(TROOPS)+list(SPECIAL)):
            team = [u(tid,i%4+1,1,list(ITEMS)[i%len(ITEMS)]), u("knight",2)]
            other = [u(rng.choice(list(TROOPS)),i%3+1),u("archer",2,3)]
            ctx = (Side(list(QUESTS)[i%11]),Side("grand_warden"))
            result = fight(team,other,seed=i,context=ctx,modifier=TRAINING_ARENA_MODIFIERS[i%20])
            self.assertEqual(result, simulate_round(team,other,seed=i,context=ctx,modifier=TRAINING_ARENA_MODIFIERS[i%20]))
            self.assertLessEqual(result.elapsed_seconds,30)
            self.assertEqual(result.win, result.hp_delta>0)

    def test_goblin_and_collector_never_get_free_income(self):
        trace = []
        a = fight([u("stab_goblin",1,1),u("elixir_collector")], [u("pekka",4,item="legendary_lance")], trace=trace)
        self.assertEqual(a.combat_elixir,(0,0))
        b = fight([u("stab_goblin",4)], [u("knight",4,item="maidens_shield")])
        self.assertEqual(b.combat_elixir[0],8)
        lim = 10 / SIM_TO_REAL_TIME  # sim seconds that make 10 real seconds
        self.assertFalse(fast_win(True,lim))
        self.assertTrue(fast_win(True,lim-1e-3))

    def test_dagger_charges_shield_and_ranger(self):
        a = Unit(0,"archer",0,10,("dagger",))
        self.assertAlmostEqual(a.speed(0),2.8)
        a.uses = 8
        self.assertEqual(a.speed(0),1)
        a.tiers["ranger"] = 3
        a.attacks = 20
        self.assertAlmostEqual(a.speed(0),2.2)
        battle = Combat(([u("knight")],[u("archer",item="maidens_shield")]),None,1,None,(None,None),(None,None),None)
        x, y = battle.sides[0][0],battle.sides[1][0]
        for _ in range(5):
            self.assertFalse(battle.hit(x,y,100,2))
        self.assertEqual(y.stun,0)
        self.assertTrue(battle.hit(x,y,100,2))
        self.assertEqual(y.stun,2)

    def test_side_specific_kill_reward_and_bomb(self):
        trace=[]
        res = fight([u("giant_skeleton",4)],[u("archer",item="legendary_lance")],trace=trace)
        self.assertEqual(res.first_kills, ("archer","giant_skeleton"))
        deaths=[e for e in trace if e[3]=="ko"]
        self.assertAlmostEqual(deaths[1][0]-deaths[0][0],1.5)

    def test_pool_provenance_copy_and_dummy(self):
        game = env("trait_dummy")
        p = game.seats[0]
        self.assertEqual([TRAITS[t].category for t in p.dummy_traits], ["origin","role"])
        p.state.board.clear()
        p.state.bench = [None]*5
        self.assertIsNone(game._pick_board_or_cost_copy(p, 2))
        game._add_unit_with_cascade(p,"archer",stars=2,from_pool=False)
        self.assertEqual(game._pick_board_or_cost_copy(p,0),"archer_1star")
        game.pool["archer"] -= 1
        game._add_unit_with_cascade(p,"archer",from_pool=True)
        belief=BeliefPoolTracker()
        belief.update_from_state(p.state)
        self.assertEqual(belief.remaining_copies("archer",include_hidden=False),7)
        game._return_unit_to_pool(p,p.state.bench[0])
        self.assertEqual(game.pool["archer"],7)
        game._return_unit_to_pool(p,p.state.bench[1])
        self.assertEqual(game.pool["archer"],8)

    def test_scout_and_mystery_hide_private_cards(self):
        game = env("mystery_shop")
        a,b,c,_=game.seats
        b.state.board={HexCoord(1,1):OwnedUnit("giant",2)}
        b.state.bench[0]=OwnedUnit("valkyrie",3)
        c.state.board={HexCoord(0,1):OwnedUnit("archer_queen",3)}
        game._sync_scout_intel(a,1,1)
        self.assertEqual(a.state.opponent_pool_taken,{"giant":2})
        game._roll_shop(a)
        o=game._build_observation(a,round_number=1,next_opp_seat=1,time_left=25,scouted_seat=1)
        self.assertIsNone(o.shop[2].troop_id)
        self.assertEqual(o.shop[2].cost,3)


class LiveSafety(unittest.TestCase):
    def test_no_phantom_after_repeated_toast(self):
        tr=ShadowStateTracker()
        o=ScreenObservation(mode=ScreenMode.DEPLOY,round_number=2,bench_full_banner=True,
                            bench_slots=(SlotReading(True,1,"bomber"),)+(SlotReading(),)*4)
        for _ in range(4):
            tr.reconcile(o,force=True)
        self.assertEqual([v is not None for v in tr.state.bench],[True,False,False,False,False])
        self.assertTrue(sell_evidence(tr.state,o,0))
        self.assertFalse(sell_evidence(tr.state,o,1))
        tr.state.bench[0].troop_id="unknown"
        self.assertFalse(sell_evidence(tr.state,o,0))

    def test_sale_requires_both_evidence_signals(self):
        o=ScreenObservation(mode=ScreenMode.DEPLOY,elixir=2,
                            bench_slots=(SlotReading(True,1,"spear_goblin"),)+(SlotReading(),)*4)
        tx=Pending(1,BotAction(K.SELL_BENCH,bench_slot=0),o,0)
        after=replace(o,bench_slots=(SlotReading(),)*5)
        self.assertEqual(tx.outcome(after,.1),"pending")
        self.assertEqual(tx.outcome(after,1),"unknown")
        self.assertEqual(tx.outcome(replace(after,elixir=4),1),"confirmed")

    def test_manual_handoff_restores_after_two_quiet_seconds(self):
        now=[0.]
        window=Mock()
        window.manual_input.side_effect=[True,True,False,False,False]
        bot=MergeTacticsBot(window=window,time_fn=lambda:now[0])
        obs=ScreenObservation(mode=ScreenMode.DEPLOY,round_number=3,player_hp=7)
        bot._pending_buy_key=(3,0,"giant",5)
        for t in (0,1,2.9,3.01):
            now[0]=t
            self.assertTrue(bot._manual_gate(obs,(0,0,608,1094)))
        self.assertFalse(bot._manual_gate(obs,(0,0,608,1094)))
        self.assertEqual(bot.tracker.state.player_hp,7)
        self.assertIsNone(bot._pending_buy_key)
        window.tap.assert_not_called()
        window.drag.assert_not_called()

    def test_hp_and_unknown_labels(self):
        tr=ShadowStateTracker()
        for hp in (5,2,7):
            tr.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY,round_number=9,player_hp=hp),force=True)
        self.assertEqual(tr.state.player_hp,2)
        self.assertIsNone(result_label({"hp_before":2,"hp_after":2}))
        self.assertEqual(result_label({"hp_before":2,"hp_after":2,"outcome":"draw"}),.5)

    def test_last_session(self):
        import cv2
        from mt_vision import ScreenReader
        root=Path(__file__).resolve().parents[1]/"runs/flight_recorder/session_rec19/frames"
        if not root.is_dir():
            self.skipTest("local JPEG regression corpus unavailable")
        reader=ScreenReader()
        for n in (430,433,460,494,740,741):
            frame=cv2.imread(str(next(root.glob(f"f{n:04d}_*.jpg"))))
            o=reader.read(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            self.assertEqual(o.bench_full_banner,n==430)
            if n<500:
                self.assertEqual(o.player_hp,2)

    def _make_bot(self, frames_obs, actions, *, ruler="dagger_duchess", start=10.0, manual_seq=None):
        now = [start]
        window = Mock()
        window.key_down.return_value = False
        window.capture.return_value = (None, (0, 0, 608, 1094))
        window.manual_input.side_effect = manual_seq if manual_seq is not None else [False] * 30
        obs_iter = iter(frames_obs)
        reader = Mock()
        reader.read.side_effect = lambda _frame: next(obs_iter)
        act_iter = iter(actions)
        brain = Mock()
        brain.choose_action.side_effect = lambda _obs, _st: next(act_iter)
        tracker = ShadowStateTracker()
        tracker.state.ruler = ruler
        bot = MergeTacticsBot(
            window=window,
            reader=reader,
            brain=brain,
            tracker=tracker,
            layout=DEFAULT_LAYOUT,
            ruler=ruler,
            sleep_fn=lambda _dt: None,
            time_fn=lambda: now[0],
        )
        return bot, tracker, window, now

    def test_duchess_buy_shop_staged_until_confirmed(self):
        shop = (ShopOffer(0, "giant", 4, True), ShopOffer(1, "archer", 2, True), ShopOffer(2, "knight", 2, True))
        pre = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, elixir=6, team_cap=2, shop=shop)
        confirmed = replace(
            pre,
            elixir=2,
            bench_slots=(SlotReading(True, 1, "giant"),) + (SlotReading(),) * 4,
            shop=(ShopOffer(0, "bomber", 2, True),) + shop[1:],
        )
        buy = BotAction(K.BUY_SHOP, "buy giant", shop_slot=0)
        wait = BotAction(K.WAIT, "idle")
        bot, tracker, window, now = self._make_bot(
            [pre, pre, confirmed], [buy, wait, wait], ruler="dagger_duchess", start=10.0
        )
        orig_record = tracker.record_action
        recorded = []
        tracker.record_action = lambda a, o=None: (recorded.append((a.kind, a.shop_slot)), orig_record(a, o))[1]

        _, act1, exec1 = bot.step()
        self.assertTrue(exec1)
        self.assertEqual(act1.kind, K.BUY_SHOP)
        self.assertEqual(recorded, [])
        self.assertIsNotNone(bot._deferred)
        self.assertIsNone(tracker.state.bench[0])

        now[0] = 10.1
        _, act2, exec2 = bot.step()
        self.assertFalse(exec2)
        self.assertEqual(act2.reason, "Waiting for visual confirmation")
        self.assertEqual(recorded, [])
        self.assertIsNone(tracker.state.bench[0])

        now[0] = 10.2
        _, act3, _ = bot.step()
        self.assertEqual(act3.kind, K.WAIT)
        self.assertEqual(recorded, [(K.BUY_SHOP, 0)])
        self.assertIsNone(bot._deferred)
        self.assertIsNone(bot._pending_buy_key)
        self.assertEqual(tracker.state.bench[0].troop_id, "giant")

    def test_duchess_unconfirmed_sell_and_buy_timeout(self):
        # (b) unconfirmed SELL_BENCH after 0.45s -> no record, reconcile(force=True), sell cooldown set
        bench = (SlotReading(True, 1, "knight"),) + (SlotReading(),) * 4
        pre_sell = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, elixir=3, team_cap=2, bench_slots=bench)
        popup = ScreenObservation(mode=ScreenMode.UNIT_POPUP, round_number=2, unit_popup_open=True, bench_slots=bench)
        sell = BotAction(K.SELL_BENCH, "sell knight", bench_slot=0)
        wait = BotAction(K.WAIT, "idle")
        bot, tracker, _, now = self._make_bot(
            [pre_sell, popup, pre_sell], [sell, wait], ruler="dagger_duchess", start=20.0
        )
        tracker.state.bench[0] = OwnedUnit("knight", 1)
        orig_rec = tracker.record_action
        orig_reconcile = tracker.reconcile
        recorded = []
        forced = []
        tracker.record_action = lambda a, o=None: (recorded.append(a.kind), orig_rec(a, o))[1]
        tracker.reconcile = lambda o, force=False: (forced.append(force) if force else None, orig_reconcile(o, force=force))[1]

        _, _, exec1 = bot.step()
        self.assertTrue(exec1)
        self.assertEqual(recorded, [])
        self.assertIsNotNone(bot._deferred)

        now[0] = 20.6
        bot.step()
        self.assertEqual(recorded, [])
        self.assertTrue(any(forced))
        self.assertIsNotNone(tracker.state.bench[0])
        self.assertGreaterEqual(bot._sell_cooldown_until.get(0, 0.0), 22.0)

        # (b2) deferred BUY_SHOP left unconfirmed with no bench_full_banner -> clears _pending_buy_key, no repeated reconcile(force=True)
        shop = (ShopOffer(0, "giant", 4, True), ShopOffer(1, "archer", 2, True), ShopOffer(2, "knight", 2, True))
        pre_buy = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, elixir=6, team_cap=2, shop=shop)
        buy = BotAction(K.BUY_SHOP, "buy giant", shop_slot=0)
        bot2, tracker2, _, now2 = self._make_bot(
            [pre_buy, pre_buy, pre_buy], [buy, wait, wait], ruler="dagger_duchess", start=30.0
        )
        orig_rec2 = tracker2.record_action
        orig_reconcile2 = tracker2.reconcile
        recorded2 = []
        forced2 = []
        tracker2.record_action = lambda a, o=None: (recorded2.append(a.kind), orig_rec2(a, o))[1]
        tracker2.reconcile = lambda o, force=False: (forced2.append(force) if force else None, orig_reconcile2(o, force=force))[1]

        bot2.step()
        self.assertEqual(recorded2, [])
        self.assertIsNotNone(bot2._pending_buy_key)

        now2[0] = 30.6
        bot2.step()
        self.assertEqual(recorded2, [])
        self.assertIsNone(bot2._pending_buy_key)
        self.assertEqual(len(forced2), 1)

        now2[0] = 30.8
        bot2.step()
        self.assertEqual(len(forced2), 1)

    def test_non_duchess_records_immediately(self):
        shop = (ShopOffer(0, "giant", 4, True), ShopOffer(1, "archer", 2, True), ShopOffer(2, "knight", 2, True))
        pre = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, elixir=6, team_cap=2, shop=shop)
        buy = BotAction(K.BUY_SHOP, "buy giant", shop_slot=0)
        bot, tracker, _, _ = self._make_bot([pre], [buy], ruler="royale_king", start=10.0)
        recorded = []
        orig_rec = tracker.record_action
        tracker.record_action = lambda a, o=None: (recorded.append(a.kind), orig_rec(a, o))[1]

        _, _, exec1 = bot.step()
        self.assertTrue(exec1)
        self.assertEqual(recorded, [K.BUY_SHOP])
        self.assertIsNone(bot._deferred)

    def test_third_unchanged_attempt_returns_wait(self):
        pre = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=4,
            team_cap=2,
            has_inventory_item=True,
            inventory_item_id="dagger",
            board_slots={HexCoord(0, 0): SlotReading(True, 1, "knight", has_item=False)},
        )
        equip = BotAction(K.EQUIP_ITEM, "equip dagger", target_hex=HexCoord(0, 0))
        bot, tracker, window, now = self._make_bot(
            [pre, pre, pre], [equip, equip, equip], ruler="dagger_duchess", start=40.0
        )
        tracker.state.board[HexCoord(0, 0)] = OwnedUnit("knight", 1)
        tracker.state.inventory_item_id = "dagger"
        _, act1, exec1 = bot.step()
        self.assertTrue(exec1)
        self.assertEqual(act1.kind, K.EQUIP_ITEM)

        now[0] = 40.6
        _, act2, exec2 = bot.step()
        self.assertTrue(exec2)
        self.assertEqual(act2.kind, K.EQUIP_ITEM)

        now[0] = 41.2
        _, act3, exec3 = bot.step()
        self.assertFalse(exec3)
        self.assertEqual(act3.kind, K.WAIT)
        self.assertEqual(act3.reason, "Two unchanged attempts")
        self.assertEqual(window.drag.call_count, 2)

    def test_manual_input_clears_deferred(self):
        shop = (ShopOffer(0, "giant", 4, True), ShopOffer(1, "archer", 2, True), ShopOffer(2, "knight", 2, True))
        pre = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, elixir=6, team_cap=2, shop=shop)
        buy = BotAction(K.BUY_SHOP, "buy giant", shop_slot=0)
        bot, tracker, _, now = self._make_bot(
            [pre, pre], [buy], ruler="dagger_duchess", start=50.0, manual_seq=[False, False, True]
        )
        _, _, exec1 = bot.step()
        self.assertTrue(exec1)
        self.assertIsNotNone(bot._deferred)

        now[0] = 50.1
        _, act2, exec2 = bot.step()
        self.assertFalse(exec2)
        self.assertEqual(act2.kind, K.WAIT)
        self.assertIsNone(bot._deferred)
        self.assertIsNone(bot._pending_input)
        self.assertIsNone(tracker.state.bench[0])


class Strategy(unittest.TestCase):
    def test_search_respects_top_two_and_deadline(self):
        p=[dict(top2=.8,p=[.4]),dict(top2=.74,p=[.51]),dict(top2=.79,p=[.42])]
        for row in p:
            row.update(win=0.,fast=0.,hp=0.,cash=0.)
        self.assertIs(select(p),p[2])
        self.assertIs(select(p,True),p[1])
        state=MatchShadowState(ruler="dagger_duchess",round_number=3,inventory_item_id="dagger",
             board={HexCoord(0,0):OwnedUnit("knight"),HexCoord(3,0):OwnedUnit("archer")})
        obs=ScreenObservation(mode=ScreenMode.DEPLOY,time_left=8,scouted_opponent_slot=1,
                              opponents=(OpponentSlotReading(1,hp=4,is_next_opponent=True),))
        root=BotAction(K.EQUIP_ITEM,target_hex=HexCoord(3,0))
        enemy=(u("bandit"),u("knight",1,3))
        self.assertEqual(refine(obs,state,root,enemy,None,budget_ms=.0001),(root,None))
        chosen,report=refine(obs,state,root,enemy,None,budget_ms=0)
        self.assertEqual(chosen.kind,K.EQUIP_ITEM)
        self.assertEqual(len(report["alternatives"]),2)
        for row in report["alternatives"]:
            self.assertAlmostEqual(sum(row["p"]),1)

    def test_late_scout_once_and_only_next(self):
        brain=RoyaleKingBrain()
        st=MatchShadowState(ruler="dagger_duchess",round_number=5,team_cap=4,scouted_slots_this_round={1,2})
        obs=ScreenObservation(mode=ScreenMode.DEPLOY,round_number=5,time_left=8,team_deployed=4,
                              scout_age=23,opponents=(OpponentSlotReading(1,is_next_opponent=True),
                                                      OpponentSlotReading(2)))
        def peek(o):
            return brain._maybe_scout_opponent(o,st,effective_cap=4,effective_elixir=0)
        self.assertIsNone(peek(replace(obs,scout_age=1)))
        self.assertEqual(peek(obs).opponent_slot,1)
        self.assertIsNone(peek(obs))

    def test_promotion_requires_paired_first_and_top_two(self):
        base={"places":dict.fromkeys(range(1200),2)}
        self.assertFalse(placement_gate(base,base))
        self.assertFalse(placement_gate({"places":{1:1}},base))
        self.assertFalse(placement_gate({"places":{i:(1 if i%2 else 4) for i in range(1200)}},base))
        self.assertTrue(placement_gate({"places":dict.fromkeys(range(1200),1)},base))
