"""Observational fusion. Never synthesize a vacancy, an item or a sale from a prediction."""
import json
import hashlib
from dataclasses import replace
from pathlib import Path
import numpy as np
from mt_data import TROOPS,is_board_modifier
from contracts import ActionKind as K


class VisionFusion:
    def __init__(self,root=None):
        self.reset()
        self.model = None
        self.bank = None
        self.scout_index = None
        self.badge_bank = None
        if root:
            import onnxruntime as ort
            root = Path(root)
            if (root/"scout_index.npz").is_file():
                from dd2.scout_index import ScoutIndex
                self.scout_index = ScoutIndex(root/"scout_index.npz")
            if (root/"badges.npz").is_file():
                from dd2.badges import BadgeBank
                self.badge_bank = BadgeBank(root/"badges.npz")
            if (root/"bank.npz").is_file():
                from dd2.scout_bank import Bank
                self.bank = Bank(root/"bank.npz")
            path = root/"candidate.onnx"
            info = json.loads((root/"model.json").read_text())
            if hashlib.sha256(path.read_bytes()).hexdigest()!=info["sha256"]:
                raise ValueError("model digest")
            self.labels = info["labels"]
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            self.model = ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])

    def reset(self):
        self.scope,self.memory,self.edits = None,{},0
        self.moves = []
        self.obscured = set()

    def confirmed(self,action):
        if action.kind in (K.BUY_SHOP,K.BENCH_TO_BOARD,K.SELL_BENCH,K.BOARD_TO_BENCH,K.MOVE_ON_BOARD):
            self.reset()

    def predict(self,patches):
        if not patches or self.model is None:
            return []
        from tools.build_unit_dataset import _norm_patch
        x = np.stack([_norm_patch(p) for p in patches]).transpose(0,3,1,2).astype("float32")/127.5-1
        logits = self.model.run(None,{"image":x})[0]
        heads = np.split(logits,np.cumsum(list(map(len,self.labels)))[:-1],axis=1)
        out = []
        for labels,scores in zip(self.labels,heads):
            ex = np.exp(scores-scores.max(1,keepdims=True))
            probs = ex/ex.sum(1,keepdims=True)
            out.append([(labels[i],float(p[i])) for p,i in zip(probs,probs.argmax(1))])
        return list(zip(*out))

    def correct_stars(self,reader,frame,cells,exclude=None):
        if self.badge_bank is None:
            return cells
        from dd2.badges import badges
        result=dict(cells)
        for h,patch in badges(reader,frame,cells).items():
            level=self.badge_bank.read(patch,exclude)
            if level:
                result[h]=replace(cells[h],stars=level)
        return result

    def observe(self,obs,caps,slot,now,*,exclude=None):
        scope = obs.round_number,slot,obs.mode
        if scope!=self.scope or slot is None:
            self.reset()
        self.scope = scope
        self.moves = []
        self.obscured = set()
        if slot is None:
            return obs
        cells = dict(obs.scouted_board_slots)
        missing = []
        for k,h,p,_,_ in caps:
            if k!="scout" or h not in cells or not cells[h].occupied:
                continue
            current = cells[h].troop_id
            if current in TROOPS or is_board_modifier(current):
                continue
            guess = self.bank.predict(p,exclude) if self.bank else None
            if guess:
                cells[h] = replace(cells[h],troop_id=guess)
                self.edits += 1
            else:
                missing.append((h,p))
        guesses = dict(zip([h for h,_ in missing],self.predict([p for _,p in missing])))
        keep = {}
        for h,s in cells.items():
            if not s.occupied:
                continue
            if s.troop_id in TROOPS:
                keep[h] = (s,now)
                continue
            old = self.memory.get(h)
            # Keep an uncertain track briefly, without exposing it as a confirmed unit.
            if old and not s.troop_id and 0<=now-old[1]<=.6 and s.stars in (None,old[0].stars):
                self.obscured.add(h)
                keep[h]=old
            if h not in guesses:
                continue
            (name,confidence),_,_,(presence,pc),(status,sc) = guesses[h]
            if name not in TROOPS or presence!="occupied" or pc<.98 or status!="visible" or sc<.9:
                continue
            consistent = (old and 0<=now-old[1]<=.6 and old[0].stars==s.stars and
                          old[0].has_item==s.has_item and old[0].troop_id==name)
            if confidence>=.98 or (consistent and confidence>=.90):
                cells[h] = replace(s,troop_id=name)
                self.edits += 1
                self.obscured.discard(h)
                keep[h] = old if consistent else (cells[h],now)
        if self.scout_index is not None:
            from tools.build_unit_dataset import _norm_patch
            samples = {h:_norm_patch(p) for k,h,p,_,_ in caps
                       if k=="scout" and h in cells and cells[h].occupied}
            votes = self.scout_index.classify(list(samples.values()),
                                              [cells[h].troop_id for h in samples],exclude)
            for h,name in zip(samples,votes):
                if name and name!=cells[h].troop_id:
                    cells[h] = replace(cells[h],troop_id=name)
                    self.edits += 1
                    self.obscured.discard(h)
                    keep[h] = cells[h],now
        def tracks(snapshot):
            ids = {}
            for h,(s,t) in snapshot.items():
                if 0<=now-t<=.6:
                    ids.setdefault((s.troop_id,s.stars,s.has_item),[]).append(h)
            return ids
        previous,current=tracks(self.memory),tracks(keep)
        for key,dst in current.items():
            src=previous.get(key,[])
            if len(src)==len(dst)==1 and src!=dst and dst[0] not in self.obscured:
                self.moves.append((src[0],dst[0],key[0]))
        self.memory = keep
        return replace(obs,scouted_board_slots=cells)
