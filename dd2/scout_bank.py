"""Train-only exemplars. Cross-match diagnostics never match a frame to its own game."""
import hashlib
import json
import re
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from mt_data import TROOPS,is_board_modifier
from dd2.evaluation import ROOT


def feature(patch,coarse=False):
    rgb=cv2.resize(patch,(10,12) if coarse else (12,16),interpolation=cv2.INTER_AREA).astype(np.float32)
    rgb-=rgb.mean(axis=(0,1))
    rgb[:2]*=.25 if coarse else .45
    return rgb.ravel()/max(1.,np.linalg.norm(rgb))


def group(session,file):
    # The second real game in the December 12 recording had a false reset.
    m=int(re.search(r"_m(\d+)_",file)[1])
    if session=="session_rec20" and m==2:
        m=1
    if session=="session_rec22" and m==15:
        m=14
    return str(session)+"/"+str(m)


class Bank:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as ds:
            self.vecs,self.labels,self.groups=ds["vecs"],ds["labels"],ds["groups"]
            self.coarse=ds["coarse"] if "coarse" in ds else None

    def predict(self,patch,exclude=None):
        from tools.build_unit_dataset import _norm_patch
        patch=_norm_patch(patch)
        scores=cv2.gemm(self.vecs,feature(patch).reshape(-1,1),1,None,0).ravel()
        if exclude:
            scores[self.groups==exclude]=-1
        i=int(scores.argmax())
        name=str(self.labels[i])
        margin=scores[i]-scores[self.labels!=name].max(initial=-1.)
        if scores[i]<.70 or margin<.06:
            return None
        if scores[i]<.82 or margin<.08:
            if self.coarse is None:
                return None
            coarse=cv2.gemm(self.coarse,feature(patch,True).reshape(-1,1),1,None,0).ravel()
            if exclude:
                coarse[self.groups==exclude]=-1
            if coarse[self.labels==name].max()-coarse[self.labels!=name].max(initial=-1.)<.04:
                return None
        return name if name in TROOPS or is_board_modifier(name) else None


def training_examples(root):
    review=json.loads((ROOT.parents[1]/"assets/dd2_scout_labels.json").read_text())
    splits=json.loads((root/"splits.json").read_text())
    if review["session"] not in splits["train"]:
        raise ValueError("Reviewed game must be in training")
    lookup={(review["session"],f,key,digest):tid for f,key,digest,tid in review["records"]}
    older=json.loads((ROOT.parents[1]/"assets/dd2_previous_labels.json").read_text())
    lookup.update({(s,f,key,digest):tid for s,f,key,digest,tid in older["records"]})
    with np.load(root/"dataset.npz") as ds:
        sessions,kinds,frames,keys,patches,preds=[ds[k] for k in
            ("sessions","kinds","frames","keys","patches","preds")]
    labels={int(i):s for i,s in json.loads((root/"manual_labels.json").read_text()).items() if s}
    new=[]
    for i in np.flatnonzero(kinds=="scout"):
        ref=(sessions[i],frames[i],keys[i],hashlib.sha256(patches[i].tobytes()).hexdigest())
        if ref in lookup:
            labels[i]=lookup[ref]
            new.append(i)
    if len(new)!=len(lookup):
        raise ValueError("Patch identity mismatch")
    ids=[i for i in labels if sessions[i] in splits["train"] and kinds[i]=="scout"]
    return patches,labels,ids,sessions,frames,new,review,splits,kinds


def build(root=ROOT/"vision"):
    patches,labels,ids,sessions,frames,new,review,splits,kinds=training_examples(root)
    np.savez_compressed(root/"bank.npz",vecs=np.stack([feature(patches[i]) for i in ids]),
                         coarse=np.stack([feature(patches[i],True) for i in ids]),
                         labels=[labels[i] for i in ids],groups=[group(sessions[i],frames[i]) for i in ids])
    bank=Bank(root/"bank.npz")
    def score(sub):
        correct=wrong=0
        counts=Counter()
        for i in sub:
            guess=bank.predict(patches[i],exclude=group(sessions[i],frames[i]))
            if guess is None:
                continue
            if guess==labels[i]:
                correct+=1
                counts[guess]+=1
            else:
                wrong+=1
        return dict(total=len(sub),right=correct,wrong=wrong,hits=counts)
    report=dict(training=len(ids),cross_match=score(ids),reviewed=score([i for i in new if sessions[i]==review["session"]]),
                new_test=score([i for i in new if sessions[i] in splits["test"]]),
                test=score([i for i in labels if sessions[i] in splits["test"] and kinds[i]=="scout"]))
    (root/"bank.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    build()
