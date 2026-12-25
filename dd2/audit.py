"""Audit published facts separately from approximations and recorded outcomes."""
from dataclasses import asdict
from collections import defaultdict
from statistics import mean
import json
from pathlib import Path
from mt_rules import VERSION, QUESTS, REFERENCE, ESTIMATES, POOL_COPIES_BY_COST
from mt_data import TROOPS
from mt_sim_data import ITEM_SIM_SPECS, TRAIT_SIM_SPECS, MODIFIER_SIM_SPECS,TROOP_SIM_SPECS
from mt_sim import simulate_round
from mt_combat import fight,Side,SPECIAL
from tools.sim_calibration import load_fights
from dd2.evaluation import ROOT


def knowledge():
    facts = json.loads((ROOT.parents[1]/"assets/dd2_observations.json").read_text())
    url = "https://mergetactics.gg/"
    def entry(part,status,**data):
        return dict(source=url+part,checked=facts["checked"],status=status,**data)
    cards = {}
    for tid,t in TROOPS.items():
        local = dict(REFERENCE[tid],traits=list(t.traits),quest_unlock=t.quest_unlock)
        diff = {k:v for k,v in facts["stats"][tid].items() if local.get(k)!=v}
        cards[tid] = entry("troops","conflict" if diff else "stats_verified",
                           data=local,differences=diff,ability=asdict(TROOP_SIM_SPECS[tid]),
                           ability_status="model_requires_replay_validation")
    traits = {k:entry("traits","thresholds_verified" if list(t.thresholds)==facts["traits"].get(k)
                      else "conflict",model=asdict(t)) for k,t in TRAIT_SIM_SPECS.items()}
    rulers = {k:entry("rulers","legacy_snapshot" if list(q)==facts["rulers"].get(k)
                      else "version_mismatch_or_missing",quest=q,legacy=facts["rulers"].get(k))
              for k,q in QUESTS.items()}
    rulers["dagger_duchess"] = entry("updates/season-12-troops-rulers","season_update",
                                    **facts["duchess_s12"],gear_source=url+"equipment",
                                    superseded_seconds_lt=9)
    return dict(rules=VERSION,checked=facts["checked"],troops=cards,traits=traits,rulers=rulers,
                items={k:entry("equipment","model",data=asdict(t)) for k,t in ITEM_SIM_SPECS.items()},
                modifiers={k:entry("modifiers","model",data=asdict(t)) for k,t in MODIFIER_SIM_SPECS.items()},
                summons_and_buildings=SPECIAL,estimates=ESTIMATES,
                pool=entry("guides/shop-pool","prior_unverified",copies=POOL_COPIES_BY_COST),
                economy=dict(source="https://support.clashroyale.com/hc/en-us/articles/59170853623195-Merge-Tactics",
                             checked=facts["checked"],round_elixir=4,merge_elixir=1,battle_merge="next_deploy"))


def calibrate(path,n=64):
    rows = {r["sample_id"]:r for r in map(json.loads,path.read_text(encoding="utf-8").splitlines())}
    games,skipped = load_fights(str(path))
    results = []
    trace_dir = ROOT/"traces"
    trace_dir.mkdir(exist_ok=True,parents=True)
    for game in games:
        row = rows[game.key]
        ctx = (Side(row.get("ruler") or ""),Side(row.get("enemy_ruler") or ""))
        trace = []
        detailed,quick = [],[]
        for j in range(n):
            args = dict(seed=4242+j,modifier=game.modifier)
            detailed.append(fight(game.ours,game.enemy,context=ctx,trace=trace if not j else None,**args))
            quick.append(simulate_round(game.ours,game.enemy,**args))
        (trace_dir/(game.key.replace("/","_")+".json")).write_text(json.dumps(trace))
        def score(outcomes):
            return mean(.5 if o.hp_delta==0 else float(o.win) for o in outcomes)
        duration = row.get("battle_duration_s")
        results.append(dict(id=game.key,arena=game.modifier,real=game.real_win,
                            p=score(detailed),fast_p=score(quick),
                            damage_error=abs(mean(min(0,o.hp_delta) for o in detailed)-game.real_hp_delta),
                            duration_error=abs(mean(o.elapsed_seconds for o in detailed)-duration) if duration else None,
                            composition="+".join(sorted(u.troop_id for u in game.enemy))))
    def metrics(group):
        if not group:
            return dict(n=0)
        base = mean(g["real"] for g in group)
        times = [g["duration_error"] for g in group if g["duration_error"] is not None]
        return dict(n=len(group),accuracy=mean((g["p"]>=.5)==(g["real"]>=.5) for g in group),
                    brier=mean((g["p"]-g["real"])**2 for g in group),
                    constant=mean((base-g["real"])**2 for g in group),
                    fast_brier=mean((g["fast_p"]-g["real"])**2 for g in group),
                    disagreement=mean(abs(g["p"]-g["fast_p"]) for g in group),
                    hp_mae=mean(g["damage_error"] for g in group),
                    duration_mae=mean(times) if times else None)
    def group_by(key):
        groups=defaultdict(list)
        for g in results:
            groups[g[key]].append(g)
        return {k:metrics(group) for k,group in groups.items()}
    from dd2.release import signature
    return dict(signature=signature(),rollouts=n,summary=metrics(results),arena=group_by("arena"),
                compositions=group_by("composition"),samples=results,skipped=skipped)


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    catalog = knowledge()
    (ROOT/"knowledge.json").write_text(json.dumps(catalog,indent=2,default=list))
    print("differences",[(k,v["differences"]) for k,v in catalog["troops"].items() if v["differences"]])
    result = calibrate(ROOT/"combats/verified.jsonl")
    print(result["summary"])
    (ROOT/"combat.json").write_text(json.dumps(result,indent=2))
