"""Evaluate without fitting. Include abstentions in coverage and incomplete boards."""
import argparse
import itertools
import re
import json
from dataclasses import replace
from pathlib import Path
import cv2
from mt_vision import ScreenReader
from mt_data import TROOPS,is_board_modifier
from contracts import HexCoord
from dd2.evaluation import ROOT
from dd2.release import signature,save
from dd2.vision import VisionFusion


def validate(records,sessions):
    seen=set()
    fresh=set()
    for s,file,cell,name,st in records:
        if (not re.fullmatch(r"session_\w+",s)
                or not re.fullmatch(r"frames/f\d+_m\d+_r\d+_scout_enemy_item\.jpg",file)
                or not re.fullmatch("[0-3],[0-4]",cell) or (s,file,cell) in seen):
            raise ValueError("Invalid or duplicate label")
        if name not in ("animation","occlusion") and (
                (name not in TROOPS and not is_board_modifier(name)) or st not in (1,2,3,4)):
            raise ValueError("Invalid unit")
        if s in sessions["train"] or s in sessions["val"]:
            raise ValueError("Training or validation session in evaluation")
        fresh.add(s not in sessions["test"])
        seen.add((s,file,cell))
    if len(fresh)!=1:
        raise ValueError("Provide either historical or fresh labels, never both")
    return fresh.pop()


def evaluate(labels_path=None):
    base=ROOT.parents[1]
    truth=json.loads((labels_path or base/"assets/dd2_validation.json").read_text(encoding="utf-8-sig"))
    sessions=json.loads((ROOT/"vision/splits.json").read_text())
    fresh=validate(truth["records"],sessions)
    v=VisionFusion(ROOT/"vision")
    reader=ScreenReader()
    reader.capture_unit_patches=True
    count=guesses=right=stars=scouts=complete=ocr=0
    mismatches=[]
    heldout=set()
    for (s,file),labels in itertools.groupby(sorted(truth["records"]),key=lambda x:tuple(x[:2])):
        labels=list(labels)
        heldout.add(s)
        path=base/"runs/flight_recorder"/s/file
        reader.reset_match_cache()
        v.reset()
        img=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        obs=reader.read(img)
        corrected=replace(obs,scouted_board_slots=v.correct_stars(reader,img,obs.scouted_board_slots))
        fused=v.observe(corrected,reader.last_unit_patches,0,0.)
        marked={HexCoord(*map(int,row[2].split(","))) for row in labels}
        extra=[u for h,u in fused.scouted_board_slots.items() if u.occupied and h not in marked]
        guesses+=sum(bool(u.troop_id) for u in extra)
        ok=not extra
        scouts+=1
        for _,_,cell,name,st in labels:
            h=HexCoord(*map(int,cell.split(",")))
            u=fused.scouted_board_slots.get(h)
            if name in ("animation","occlusion"):
                ok=False
                if u and u.troop_id:
                    guesses+=1
                continue
            count+=1
            old=obs.scouted_board_slots.get(h)
            ocr+=int(old is not None and old.troop_id==name)
            if u and u.troop_id:
                guesses+=1
                right+=int(u.troop_id==name)
            stars+=int(u is not None and u.stars==st)
            if u is None or u.troop_id!=name or u.stars!=st:
                ok=False
                mismatches.append([s,file,cell,name,st,u.troop_id if u else None,u.stars if u else None])
        complete+=int(ok)
    # The inherited OpenCV bank may contain legacy crops from these sessions.
    # Only a fresh post-training collection can certify the whole pipeline.
    report=dict(signature=signature(),independent=fresh and truth.get("source")=="visual_review",
                sessions=sorted(heldout),n=count,
                correct=right,baseline=ocr,precision=right/max(1,guesses),coverage=right/max(1,count),
                stars=stars/max(1,count),boards=scouts,complete=complete,scouts=complete/max(1,scouts),
                discrepancies=mismatches)
    save("vision/certification.json",report)
    print({k:v for k,v in report.items() if k!="discrepancies"})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--labels",type=Path)
    evaluate(parser.parse_args().labels)
