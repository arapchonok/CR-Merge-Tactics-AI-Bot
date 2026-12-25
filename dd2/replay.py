"""Frame-by-frame dry review of the last session. Never imports the live window."""
import argparse
import json
import re
import time
from dataclasses import replace,asdict
import cv2
from contracts import ActionKind as K, ScreenMode as M, HexCoord, OwnedUnit, MatchShadowState
from mt_brain import RoyaleKingBrain
from mt_position import complete_scout,matchup_slot
from mt_actions import sell_evidence
from mt_vision import ScreenReader
from tools.duchess import records, LOGS
from dd2.evaluation import ROOT
from dd2.vision import VisionFusion
from dd2.scout_bank import group
from dd2.league import revision
from dd2.search import Search
from dd2.release import signature


REFERENCE = "session_rec20"


def run(session):
    cv2.setNumThreads(1)
    reader = ScreenReader()
    fusion = VisionFusion(ROOT/"vision")
    records_seen = reads = peeks = before = after = errors = compared = changed = critical = 0
    timings = []
    checks = {}
    revision_id = revision()
    sig = signature()
    late = 0
    pause_until = -1
    interrupted = 0
    generation = None
    out = ROOT if session.name==REFERENCE else ROOT/"shadow"/session.name
    out.mkdir(exist_ok=True,parents=True)
    peeks_by_slot = {}
    with (out/"decisions.jsonl").open("w") as log:
        for e in records(session):
            if e.get("event")=="manual_input" or (e.get("event")=="action_result" and e.get("status")=="interrupted"):
                pause_until=e["mono_ts"]+2.
                interrupted+=1
                peeks_by_slot.clear()
                fusion.reset()
                if generation is not None:
                    brain.cancel_planned_actions()
                    engine.reset()
                last={}
                continue
            if e.get("ruler") not in (None,"dagger_duchess"):
                raise ValueError("Non-Duchess recording")
            if e.get("event") in ("action","wait","round_start"):
                last = e
                continue
            if e.get("event")!="keyframe":
                continue
            gen = e["match_generation"]
            if gen != generation and not (session.name==REFERENCE and gen==2 and generation==1):
                reader.reset_match_cache()
                fusion.reset()
                peeks_by_slot = {}
                last = {}
                brain = RoyaleKingBrain(load_default_nnue=False,duchess_search=True)
                engine = Search()
            generation = gen
            path = session/e["file"]
            n = int(path.name[1:5])
            bgr = cv2.imread(str(path))
            if bgr is None:
                errors+=1
                continue
            frame = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            reader.capture_unit_patches = e["category"]=="scout_enemy_item"
            start = time.perf_counter()
            obs = reader.read(frame)
            reads += 1
            if session.name==REFERENCE and n in (803,804,805,968,969,970):
                checks[n] = obs.mode==M.BATTLE
            if session.name==REFERENCE and n in (1191,2961):
                checks[n] = obs.player_hp==9
            if session.name==REFERENCE and n in (3265,3295):
                checks[n] = obs.round_number==10
            if e["category"]=="scout_enemy_item":
                peeks += 1
                slot = e.get("opponent_slot")
                before += bool(obs.scouted_board_slots and complete_scout(obs))
                obs = replace(obs,scouted_board_slots=fusion.correct_stars(
                    reader,frame,obs.scouted_board_slots,group(session.name,e["file"])))
                obs = fusion.observe(obs,reader.last_unit_patches,slot,e["mono_ts"],
                                     exclude=group(session.name,e["file"]))
                after += bool(obs.scouted_board_slots and complete_scout(obs))
                if slot is not None and e["mono_ts"]>=pause_until:
                    peeks_by_slot[slot] = e["round"],e["mono_ts"],obs
            timings.append(1000*(time.perf_counter()-start))
            if e["mono_ts"]<pause_until or obs.mode!=M.DEPLOY or obs.quest_options or obs.unit_popup_open:
                continue
            rnd = obs.round_number or e["round"]
            st = MatchShadowState(ruler="dagger_duchess",round_number=rnd,
                  team_cap=obs.team_cap or last.get("team_cap",2),player_hp=obs.player_hp or last.get("hp",10),
                  arena_modifier=obs.arena_modifier or last.get("arena_modifier"),special_tiles=obs.special_tiles,
                  inventory_item_id=obs.inventory_item_id)
            for h,u in obs.board_slots.items():
                if u.occupied:
                    old = last.get("board",{}).get(f"{h.row},{h.col}",{})
                    item = old.get("item_id") if u.has_item and old.get("troop_id")==u.troop_id else None
                    st.board[h] = OwnedUnit(u.troop_id or "unknown",u.stars or 1,item)
            for i,v in enumerate(obs.bench_slots):
                if v.occupied:
                    st.bench[i] = OwnedUnit(v.troop_id or "unknown",v.stars or 1)
            slot = matchup_slot(obs,st)
            if slot in peeks_by_slot:
                r,t,peek = peeks_by_slot[slot]
                age = e["mono_ts"]-t
                if r==rnd:
                    st.scouted_slots_this_round.add(slot)
                    if 0<=age<=15:
                        obs = replace(obs,scouted_board_slots=peek.scouted_board_slots,scout_age=age,
                                      scouted_opponent_slot=slot,scouted_active_traits=peek.scouted_active_traits,
                                      scouted_special_tiles=peek.scouted_special_tiles)
            if session.name==REFERENCE and n==1568:
                checks[n] = slot==3 and any(o.slot==1 and o.popup_trait_id=="assassin" for o in obs.opponents)
            if not (e["category"].startswith("act_") or e["category"]=="deploy"):
                continue
            # Reconstruct a single decision using only earlier evidence in recorded time.
            brain._scouts_by_slot.clear()
            brain._scout_times.clear()
            base = brain.choose_action(obs,st)
            act,info = engine.decide(obs,st,base)
            records_seen+=1
            compared += int(info is not None)
            late += int(bool(info) and info["elapsed_ms"]>info["budget_ms"])
            changed += int(replace(act,reason="")!=replace(base,reason=""))
            if info and ((act.kind==K.SELL_BENCH and not sell_evidence(st,obs,act.bench_slot))
                         or info["slot"]!=slot or act!=brain._enforce_action_safety_invariants(act,obs,st)):
                critical+=1
            log.write(json.dumps(dict(frame=n,round=rnd,baseline=asdict(base),
                                      candidate=asdict(act),report=info))+"\n")
            if records_seen%100==0:
                print(reads,records_seen,compared,flush=True)
    report = dict(session=session.name,interruptions=interrupted,rev=revision_id,signature=sig,late=late,frames=reads,errors=errors,
                  mean_read_ms=sum(timings)/max(1,reads),p95_read_ms=sorted(timings)[int(.95*reads)] if reads else None,
                  checks=checks,peeks=peeks,complete_before=before,complete_after=after,
                  shadow=records_seen,searches=compared,changed=changed,critical=critical)
    (out/"replay.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("sessions",nargs="*",default=[REFERENCE])
    for session in parser.parse_args().sessions:
        if not re.fullmatch("session_\\w+",session):
            parser.error("Expected a recorder session name")
        run(LOGS/session)
