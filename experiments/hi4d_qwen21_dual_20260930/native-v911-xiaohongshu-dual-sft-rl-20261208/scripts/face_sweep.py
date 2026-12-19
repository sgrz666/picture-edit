"""U100 face audit. Keep Global on and vary only final Hand and FaceID writes."""
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import split_global as sweep

ARMS = {"repeat":(1,1), "face-off":(1,0), "face-half":(1,.5), "hand-off":(0,1), "global-only":(0,0)}


@dataclass(frozen=True)
class FaceScale:
    gains: tuple

    def for_branch(self, name):
        hand, face = self.gains
        return dict(body=1,poselink=1,interaction=1,hand=hand,hand_prior=hand,face=face)[name]


class LocalTrace(sweep.Trace):
    def __init__(self):
        super().__init__()
        self.positions = {}

    def record(self, branch, layer, raw, actual, hidden, positions):
        if branch not in ("face","hand","hand_prior") or not raw.numel():
            return
        if branch not in self.positions:
            self.positions[branch] = set(positions.detach().reshape(-1).cpu().tolist())
        self.values[branch].append(torch.stack([v.float().square().mean() for v in (raw,actual,hidden)]))

    def finish(self, gains):
        result = {}
        for name, seq in self.values.items():
            raw, applied, hidden = torch.stack(seq).mean(0).sqrt().tolist()
            factor = FaceScale(gains).for_branch(name)
            sweep.check(abs(applied-raw*factor)<1e-5*max(1,raw),name)
            result[name]=dict(raw=raw,actual=applied,ratio=applied/max(hidden,1e-12),
                              calls=len(seq),first_roi_tokens=len(self.positions[name]))
        result["first_hand_face_overlap"]=len(self.positions.get("face",set()) &
                                              self.positions.get("hand",set()))
        return result


if __name__=="__main__":
    from unittest.mock import patch
    with patch.multiple(sweep, ARMS=ARMS, Split=FaceScale, Trace=LocalTrace):
        sweep.main(Path(sys.argv[1]),sys.argv[2:])
