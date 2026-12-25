"""Session-disjoint training. Only hand labels can certify an identity."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import numpy as np
from mt_data import TROOPS, ITEMS

LABELS = [sorted(TROOPS) + ["unknown"], ["1","2","3","4"],
          ["none", "present"] + sorted(set(ITEMS) - {"none","present"}),
          ["empty","occupied"], ["visible","occlusion","animation"]]


def split_sessions(names, seed=33413):
    order = sorted(set(names))
    random.Random(seed).shuffle(order)
    n = len(order)
    if n < 3:
        raise ValueError("Need at least three sessions")
    k = max(1, round(.15*n))
    return {"train":order[2*k:], "val":order[k:2*k], "test":order[:k]}


def load(root):
    with np.load(root/"dataset.npz") as ds:
        patches, ids, sessions, stars, items, kinds, preds = [
            ds[k] for k in ("patches","labels","sessions","stars","items","kinds","preds")]
    ids = ids.astype("<U48")
    manual = np.zeros(len(ids), bool)
    for i, label in json.loads((root/"manual_labels.json").read_text()).items():
        ids[int(i)] = label
        manual[int(i)] = True
    splits = split_sessions(json.loads((root/"frames.json").read_text()))
    (root/"splits.json").write_text(json.dumps(splits, indent=2))
    target = np.full((len(ids),len(LABELS)), -100, dtype=np.int64)
    for i, name in enumerate(ids):
        if not name:
            continue
        if name == "empty":
            target[i,3] = 0
            continue
        if name in ("occlusion","animation"):
            target[i,4] = LABELS[4].index(name)
            continue
        if name not in LABELS[0]:
            continue
        target[i,0] = LABELS[0].index(name)
        target[i,3:] = [1,0]
        if 1 <= stars[i] <= 4:
            target[i,1] = stars[i]-1
        if items[i] in LABELS[2]:
            target[i,2] = LABELS[2].index(items[i])
    groups = {}
    for part, names in splits.items():
        valid = np.isin(sessions,names) & (target >= 0).any(1)
        if part == "train":
            valid &= manual | (preds == ids) | (preds == "")
        groups[part] = np.flatnonzero(valid)
        if not len(groups[part]):
            raise ValueError("Empty labelled partition " + part)
    return patches, target, groups, manual, kinds


def train(root, weights, epochs, threads):
    import torch
    import torchvision
    from torch import nn
    torch.manual_seed(184)
    torch.set_num_threads(threads)
    x,y,groups,human,kinds = load(root)
    print("Partition sizes", {k:len(v) for k,v in groups.items()}, flush=True)
    net = torchvision.models.mobilenet_v3_small(weights=None)
    if weights:
        if hashlib.sha256(weights.read_bytes()).hexdigest()!="047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f":
            raise ValueError("Wrong pretrained checkpoint")
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trunk = nn.Sequential(net.features, net.avgpool, nn.Flatten()).eval().to(device)
    head = nn.Sequential(nn.Linear(576,256),nn.Hardswish(),nn.Dropout(.15),
                         nn.Linear(256,sum(map(len,LABELS)))).to(device)
    def images(idx):
        return torch.as_tensor(x[idx],device=device).permute(0,3,1,2).float()/127.5-1
    # Compute frozen backbone once. Keep the independent test set sealed until selection.
    features = torch.zeros((len(x),576), device=device)
    def encode(ids):
        with torch.no_grad():
            for j in range(0,len(ids),128):
                sub = ids[j:j+128]
                features[sub] = trunk(images(sub))
    encode(np.concatenate((groups["train"], groups["val"])))
    targets = torch.tensor(y,device=device)
    def loss(idx):
        out = head(features[idx]).split(list(map(len,LABELS)),dim=1)
        return sum(nn.functional.cross_entropy(logit,targets[idx,j],ignore_index=-100)
                   for j,logit in enumerate(out) if (targets[idx,j]>=0).any())
    opt = torch.optim.AdamW(head.parameters(), lr=.003)
    best = float("inf")
    rng = np.random.default_rng(42)
    for epoch in range(epochs):
        head.train()
        order = rng.permutation(groups["train"])
        for j in range(0,len(order),128):
            opt.zero_grad()
            loss(order[j:j+128]).backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            val = float(loss(groups["val"]))
        if val < best:
            best = val
            torch.save(head.state_dict(),root/"head.pt")
        print(epoch, round(val,4), flush=True)
    head.load_state_dict(torch.load(root/"head.pt",weights_only=True))
    model = nn.Sequential(trunk,head).eval().cpu()
    sample = images(groups["val"][:2]).cpu()
    path = root/"candidate.onnx"
    torch.onnx.export(model,sample,str(path),input_names=["image"],output_names=["scores"],
                      opset_version=17,dynamo=False,dynamic_axes={"image":{0:"batch"},"scores":{0:"batch"}})
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    engine = ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])
    def infer(batch):
        return engine.run(None,{"image":batch.numpy()})[0]
    np.testing.assert_allclose(infer(sample),model(sample).detach().numpy(),atol=2e-4,rtol=1e-4)
    indices = groups["test"]
    out = np.concatenate([infer(images(indices[j:j+128]).cpu()) for j in range(0,len(indices),128)])
    parts = np.split(out,np.cumsum(list(map(len,LABELS)))[:-1],axis=1)
    def metrics(j, mask):
        sel = mask & (y[indices,j] >= 0)
        if not sel.any():
            return {"n":0}
        logits = torch.tensor(parts[j][sel])
        conf, pred = logits.softmax(1).max(1)
        ok = pred.numpy() == y[indices[sel],j]
        sure = conf.numpy() >= .98
        return dict(n=len(ok),accuracy=float(ok.mean()),coverage=float(sure.mean()),
                    precision=float(ok[sure].mean()) if sure.any() else None)
    report = dict(labels=LABELS,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  labelled={k:len(v) for k,v in groups.items()},
                  manual=metrics(0,human[indices]),manual_scout=metrics(0,human[indices] & (kinds[indices]=="scout")),
                  weak_inclusive=[metrics(j,np.ones(len(indices),bool)) for j in range(len(parts))],
                  independent_star_labels=0, certified=False)
    (root/"model.json").write_text(json.dumps(report,indent=2))
    print(report["manual"],flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("runs/dd2/vision"))
    p.add_argument("--weights",type=Path,default=Path("runs/dd2/mobilenet_v3_small-047dcff4.pth"))
    p.add_argument("--epochs",type=int,default=18)
    p.add_argument("--threads",type=int,default=4)
    train(**vars(p.parse_args()))
