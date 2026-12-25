"""An isolated enemy badge channel for VisionFusion. Only matches validated badge geometry."""
import json
import hashlib
import cv2
import numpy as np


def badges(reader,frame,slots):
    if not slots or frame.shape[:2]!=(1094,608):
        return {}
    x0,y0,x1,y1=reader._r_scouting_board
    hsv=cv2.cvtColor(frame[y0:y1,x0:x1],cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(hsv,(0,120,120),(12,255,255))|cv2.inRange(hsv,(162,120,120),(180,255,255))
    stats=cv2.connectedComponentsWithStats(mask,connectivity=8)[2][1:]
    out={}
    for x,y,w,h,area in sorted(stats,key=lambda a:(a[1],a[0])):
        if w<26 or not 4<=h<=14 or area<95 or w<2.2*h:
            continue
        x,y=int(x)+x0,int(y)+y0
        def dist(c):
            a,b=reader._scout_hex_px[c.row][c.col]
            return (a-x-.35*w)**2+(b-y-76)**2
        cell=min((c for c in slots if c not in out),key=dist,default=None)
        if cell is not None and dist(cell)<54**2 and x>=24:
            out[cell]=frame[y-4:y+12,x-24:x].copy()
    return out


def features(patch):
    # The rightmost star touches the bar. Normalize against local brightness.
    core=patch[1:14,3:].astype("float32")
    val=core/255
    return np.concatenate([val.ravel(),(val[:,:,0]-val[:,:,2]).ravel()])


class BadgeBank:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as ds:
            self.vecs,self.levels,self.groups=ds["vecs"],ds["levels"],ds["groups"]
    def read(self,patch,exclude=None):
        d=np.mean((self.vecs-features(patch))**2,axis=1)
        if exclude:
            d[self.groups==exclude]=np.inf
        i=d.argmin()
        if d[i]>.032 or d[self.levels!=self.levels[i]].min(initial=np.inf)<d[i]*1.3:
            return None
        return int(self.levels[i])


def build():
    from dd2.evaluation import ROOT
    from dd2.scout_bank import group
    from mt_vision import ScreenReader
    base=ROOT.parents[1]
    data=json.loads((base/"assets/dd2_badges.json").read_text())
    split=json.loads((ROOT/"vision/splits.json").read_text())
    reader=ScreenReader()
    frames={}
    matrix,labels,groups=[],[],[]
    for session,file,coord,digest,level in data["records"]:
        if session not in split["train"]:
            raise ValueError("Non-training session")
        if (session,file) not in frames:
            path=base/"runs/flight_recorder"/session/file
            rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
            obs=reader.read(rgb)
            frames[session,file]={f"{c.row},{c.col}":v for c,v in badges(reader,rgb,obs.scouted_board_slots).items()}
        patch=frames[session,file][coord]
        if hashlib.sha256(patch.tobytes()).hexdigest()!=digest:
            raise ValueError(file)
        matrix.append(features(patch))
        labels.append(level)
        groups.append(group(session,file))
    np.savez_compressed(ROOT/"vision/badges.npz",vecs=np.array(matrix),levels=labels,groups=groups)
    print(len(labels),"badges")


if __name__=="__main__":
    build()
