"""Generate review-only action drafts. Never export unchecked hands as production prompts."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RISK = re.compile(r"\b(?:left hand|right hand|left arm|right arm|her|his|skirt|sleeve|pocket|fabric|pages|stems?|dress|shirt|hat|bag|flowers?|foreground|background|crops?)\b", re.I)


def draft(scene, face):
    flags = []
    for key in ("eyes", "lips", "teeth", "expression"):
        if scene[key] != face[key] or "unknown" in (scene[key], face[key]):
            flags.append(key)
    if scene["teeth"] == "visible" and scene["lips"] == "closed":
        flags.append("inconsistent_mouth")
    if scene["eyes"] == "closed" and scene["gaze"] != "unknown":
        flags.append("inconsistent_gaze")
    hands = scene["hands"].strip()
    if not hands or RISK.search(hands):
        flags.append("hand_wording")
    # A hand at the edge may belong to a bystander, even in a single-subject photo.
    if (
        re.search(r"\b(?:both|two) hands\b", hands, re.I) and re.search(r"\b(?:partial|another|third) hand\b", hands, re.I)
    ):
        flags.append("hand_count")
    common = {k: v for k, v in face.items() if v == scene[k] and v != "unknown"}
    return dict(status="review_required", flags=flags, agreed_face=common,
                head={k: scene[k] for k in ("turn","chin","gaze")},
                hand_candidate=hands if not any(x.startswith("hand_") for x in flags) else None)


def main():
    def load(name):
        rows = [json.loads(line) for line in (ROOT/"report"/name).read_text(encoding="utf8").splitlines()]
        if len({row["pair"] for row in rows}) != len(rows) or any(r["finish"] != "stop" for r in rows):
            raise ValueError(name)
        return {r["pair"]: json.loads(r["raw"]) for r in rows}
    scenes, faces = load("glimmer.jsonl"), load("face.jsonl")
    if not scenes or scenes.keys() != faces.keys():
        raise ValueError("Mismatched inputs")
    print(json.dumps({p: draft(s, faces[p]) for p,s in scenes.items()}, indent=2))


if __name__ == "__main__":
    main()
