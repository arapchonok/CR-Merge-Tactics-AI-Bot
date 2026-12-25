"""Scout-only template retrieval with small animation offsets and a colour check."""
import hashlib
import json

import cv2
import numpy as np

from dd2.evaluation import ROOT
from dd2.scout_bank import feature, group, training_examples
from mt_data import TROOPS, is_board_modifier


def histogram(patch):
    hsv = cv2.cvtColor(patch[10:61, 3:45], cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [18, 4, 5], [0, 180, 0, 256, 0, 256])
    hist[5:9] *= .15  # green arena
    return np.sqrt(hist.ravel())


def normalize(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), .0001)


def tiny(patch):
    return cv2.resize(patch, (12, 16), interpolation=cv2.INTER_AREA).astype(np.float32)


def overlaps(pixels, dy, dx):
    part = pixels[:, max(2, 2+dy):min(16, 16+dy), max(0, dx):min(12, 12+dx)]
    return normalize((part - part.mean(axis=(1, 2), keepdims=True)).reshape(len(part), -1))


def similarity(left, right):
    return np.einsum("ip,jp->ij", left, right)


class ScoutIndex:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as ds:
            self.labels, self.groups = ds["labels"], ds["groups"]
            self.vecs = np.stack([feature(p) for p in ds["patches"]])
            self.colors = np.stack([histogram(p) for p in ds["patches"]])
            pixels = np.stack([tiny(p) for p in ds["patches"]])
        self.aligned = {(y, x): overlaps(pixels, -y, -x)
                        for y in range(-4, 5) for x in (-1, 0, 1)}
        self.scope = object()

    def classify(self, patches, existing, exclude=None):
        """Return one vote per occupied cell. Abstain on ambiguous neighbours."""
        if not patches:
            return []
        if exclude != self.scope:
            self.mask = self.groups == exclude if exclude else np.zeros(len(self.groups), bool)
            if not self.mask.all():
                self.center = self.colors[~self.mask].mean(axis=0)
                self.reference = normalize(self.colors - self.center)
            self.scope = exclude
        if self.mask.all():
            return [None] * len(patches)
        color = normalize(np.stack([histogram(p) for p in patches]) - self.center)
        c = similarity(color, self.reference)
        m = similarity(np.stack([feature(p) for p in patches]), self.vecs)
        approx = c + m
        approx[:, self.mask] = -np.inf
        shortlist = np.argpartition(-approx, min(47, len(self.labels)-1), axis=1)[:, :48]
        pixels = np.stack([tiny(p) for p in patches])
        align = np.full(shortlist.shape, -2., np.float32)
        for (dy, dx), bank in self.aligned.items():
            score = np.einsum("ip,ijp->ij", overlaps(pixels, dy, dx), bank[shortlist])
            np.maximum(align, score - abs(dy)*.012 - abs(dx)*.02, out=align)
        scores = .52 * align + np.take_along_axis(.03 * m + .45 * c, shortlist, axis=1)
        scores[self.mask[shortlist]] = -np.inf
        output = []
        for row, old, ids in zip(scores, existing, shortlist):
            labels = self.labels[ids]
            i = row.argmax()
            name = str(labels[i])
            gap = row[i] - row[labels != name].max(initial=-1.)
            trusted = old in TROOPS or is_board_modifier(old)
            floor, margin = (.67, .065) if trusted else (.57, .055)
            valid = name in TROOPS or is_board_modifier(name)
            output.append(name if valid and row[i] >= floor and gap >= margin else None)
        return output


def reviewed(review_path):
    """Read labels tied to exact source pixels. Fail on missing or changed crops."""
    from mt_vision import ScreenReader
    from tools.build_unit_dataset import _norm_patch
    from tools.duchess import LOGS
    review = json.loads(review_path.read_text(encoding="utf-8"))
    session = review["session"]
    reader = ScreenReader()
    reader.capture_unit_patches = True
    prev = None
    for file, key, digest, name in review["records"]:
        if prev != file:
            frame = cv2.imread(str(LOGS/session/file))
            reader.reset_match_cache()
            reader.read(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            crops = {f"{h.row},{h.col}": _norm_patch(p)
                     for k,h,p,_,_ in reader.last_unit_patches if k == "scout"}
            prev = file
        patch = crops.pop(key)
        if hashlib.sha256(patch.tobytes()).hexdigest() != digest:
            raise ValueError(f"Changed scout crop {file} {key}")
        yield patch, name, group(session, file)


def build(root=ROOT/"vision"):
    cv2.setNumThreads(1)
    patches, labels, ids, sessions, frames, *_ = training_examples(root)
    rows = [(patches[i], labels[i], group(sessions[i], frames[i])) for i in ids]
    rows.extend(reviewed(ROOT.parents[1]/"assets/scouts.json"))
    x, y, groups = zip(*rows)
    if any(s.startswith("session_rec23/") for s in groups):
        raise ValueError("Held-out session in training data")
    np.savez_compressed(root/"scout_index.npz", patches=np.stack(x), labels=y, groups=groups)
    print(f"Built {len(rows)} exemplars from {len(set(groups))} game groups")


if __name__ == "__main__":
    build()
