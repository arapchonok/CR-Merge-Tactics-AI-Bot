"""The active policy can only be promoted by the offline evaluation process."""
import json
import os
from dataclasses import asdict
from contracts import ActionKind as K, ScreenMode
from mt_actions import fingerprint
from dd2.evaluation import ROOT


class Runtime:
    def __init__(self,mode):
        self.mode = mode
        self.fusion = None

    def reset(self):
        if self.fusion:
            self.fusion.reset()

    def record(self,brain,obs,action):
        if not brain.dd2_report:
            return
        try:
            with (ROOT/"live.jsonl").open("a",encoding="utf-8") as f:
                f.write(json.dumps(dict(mode=self.mode,round=obs.round_number,
                                        sent_to_guard=asdict(action),report=brain.dd2_report))+"\n")
        except OSError:
            brain.dd2_mode = "off"

    def recheck(self,brain,action):
        return self.mode=="candidate" and (brain.dd2_report is not None or
            action.kind in (K.SELL_BENCH,K.MOVE_ON_BOARD,K.BENCH_TO_BOARD))

    @staticmethod
    def stable(obs,fresh,action):
        def contents(shop):
            return [(o.slot,o.troop_id,o.cost,o.affordable,o.has_upgrade_arrow) for o in shop]
        if action.kind in (K.SELL_BENCH,K.MOVE_ON_BOARD,K.BENCH_TO_BOARD):
            if any(u.occupied and (u.troop_id in (None,"","unknown") or not u.stars)
                   for u in (*fresh.board_slots.values(),*fresh.bench_slots)):
                return False
        return (fresh.mode==ScreenMode.DEPLOY and not fresh.quest_options and not fresh.unit_popup_open
                and not fresh.damage_panel_open and not fresh.bench_full_banner and (fresh.time_left or 0)>0
                and fingerprint(action,obs)==fingerprint(action,fresh)
                and contents(obs.shop)==contents(fresh.shop) and obs.special_tiles==fresh.special_tiles
                and [(o.slot,o.is_next_opponent,o.alive) for o in obs.opponents]==
                    [(o.slot,o.is_next_opponent,o.alive) for o in fresh.opponents])


def attach(brain,reader=None):
    setting = os.environ.get("MT_DD2","auto")
    if setting=="off":
        return None
    try:
        if setting=="shadow":
            mode = "shadow"
        elif setting=="auto" and (ROOT/"active.json").is_file():
            from dd2.release import approved
            if not approved():
                return None
            mode = "candidate"
        else:
            return None
        from dd2.search import Search
        brain.dd2 = Search()
        brain.dd2_mode = mode
        run = Runtime(mode)
        if mode=="candidate" and reader is not None:
            from dd2.vision import VisionFusion
            run.fusion = VisionFusion(ROOT/"vision")
            reader.capture_unit_patches = True
            if run.fusion.badge_bank:
                original=reader._read_scouting_board_and_traits
                def enhanced(rgb, **kwargs):
                    traits,cells=original(rgb,**kwargs)
                    if run.fusion is not None and brain.dd2_mode=="candidate":
                        try:
                            cells=run.fusion.correct_stars(reader,rgb,cells)
                        except Exception:
                            brain.dd2_mode="off"
                            run.fusion=None
                    return traits,cells
                reader._read_scouting_board_and_traits=enhanced
        return run
    except Exception:
        brain.dd2_mode = "off"
        return None
