"""Compile only grounded anatomical predicates into the shared workflow-v2 slot."""

from pathlib import Path
from ..config import sha256_bytes

VERSION = "workflow-v2-dual-2ref-v3"
SOURCE = Path(__file__).with_name("qwen_template.txt").read_text(encoding="utf8")
TEMPLATE_SHA = sha256_bytes(SOURCE.encode())
if TEMPLATE_SHA != "a55fced37afb730d717ada87c0d186e2b6431a31975f52e20e85c25f62c2d210":
    raise ValueError("Unrecognized shared template")
TEMPLATE = SOURCE.replace(
    "; (<image3> and <image4> provide high-resolution facial references for Person 1 and Person 2, respectively)",
    "",
).replace("Do not directly paste the facial reference images into the generated image. ", "")
FIELDS = ("person_mapping", "hand_interactions", "spatial_relations", "occlusion_relations", "uncertain_details")
RELATIONS = {
    "person_mapping": ("matches_target",),
    "hand_interactions": (
        "touches",
        "holds",
        "connects_to",
        "faces_up",
        "faces_down",
        "fingers_curled",
        "fingers_extended",
    ),
    "spatial_relations": ("above", "below", "in_front_of", "behind", "near"),
    "occlusion_relations": ("partly_occludes", "occludes"),
    "uncertain_details": (),
}
PARTS = ("body", "head", "torso") + tuple(
    f"{side}_{part}"
    for side in ("left", "right")
    for part in ("hand", "wrist", "palm", "fingers", "arm", "shoulder", "elbow", "leg", "foot")
)
UNARY = {
    "faces_up": "faces up",
    "faces_down": "faces down",
    "fingers_curled": "are curled",
    "fingers_extended": "are extended",
}
DEPTH = {"in_front_of", "behind", "partly_occludes", "occludes", *UNARY}
FOCUS = (
    "Keep each hand naturally connected to its own wrist.",
    "Follow the target limb layout and respect natural occlusion.",
    "Preserve both the intended hand interaction and the relative positions of the limbs.",
    "Keep wrists aligned with their own forearms throughout the interaction.",
    "Match the target distances between limbs and retain natural overlaps.",
    "Follow the target joint positions precisely while maintaining anatomically connected hands.",
)
FIXED = "Fully replace the original limb poses. Restore the natural background where the bodies moved away. Retain the original lighting style and photographic character."


def noun(person, part):
    if person not in ("p1", "p2") or part not in PARTS:
        raise ValueError("Invalid person or anatomical part")
    return f"Person {person[1]}'s {part.replace('_', ' ')}"


EXTRA_EVIDENCE = {
    "visual_contact": {"touches","holds"},
    "grasp_pose": {"holds"},
    "depth": {"in_front_of", "behind"},
    "visibility": {"partly_occludes", "occludes"},
    "pose3d": {"in_front_of", "behind", *UNARY},
}


def action_inputs(group):
    """Lock original clauses and inference-time facts, with no free-text model additions."""
    original = group["prompt"]
    constraints = group.get("immutable_constraints", [original])
    if (
        not isinstance(constraints, list)
        or not constraints
        or any(not isinstance(c, str) or not c.strip() or c not in original for c in constraints)
        or len(set(constraints)) != len(constraints)
    ):
        raise ValueError("Immutable constraints must be verbatim clauses of the original prompt")
    facts = group.get("action_evidence", [])
    if not isinstance(facts, list):
        raise ValueError("Expected structured inference evidence")
    for fact in facts:
        if set(fact) != {
            "kind",
            "source_sha256",
            "available_at_inference",
            "person",
            "part",
            "other",
            "other_part",
            "relation",
            "confidence",
        }:
            raise ValueError("Unexpected spatial evidence fields")
        kind, sha = fact["kind"], fact["source_sha256"]
        if (
            kind not in EXTRA_EVIDENCE
            or fact["relation"] not in EXTRA_EVIDENCE[kind]
            or fact["available_at_inference"] is not True
            or not isinstance(sha, str)
            or len(sha) != 64
            or any(ch not in "0123456789abcdef" for ch in sha)
            or sha == (group.get("target") or {}).get("sha256")
            or type(fact["confidence"]) not in (int, float)
            or not 0 <= fact["confidence"] <= 1
        ):
            raise ValueError("Invalid inference evidence or target RGB leakage")
        noun(fact["person"], fact["part"])
        if fact["relation"] in UNARY:
            if fact["other"] is not None or fact["other_part"] is not None:
                raise ValueError("Expected unary evidence")
        else:
            noun(fact["other"], fact["other_part"])
    return constraints, facts


def sentences(description, mode, facts=()):
    if set(description) != set(FIELDS):
        raise ValueError("Invalid action schema")
    result = {}
    mapping = {}
    seen = {}
    for field in FIELDS:
        rows = description[field]
        if type(rows) is not list or len(rows) > 12:
            raise ValueError("Invalid action list")
        output = []
        for row in rows:
            if set(row) != {"person", "part", "relation", "other", "other_part", "evidence", "confidence"}:
                raise ValueError("Unexpected action fields")
            p, a, r, q, b, e, c = (
                row[k] for k in ("person", "part", "relation", "other", "other_part", "evidence", "confidence")
            )
            subject = noun(p, a)
            obj = noun(q, b) if q is not None or b is not None else None
            if (
                type(c) not in (float, int)
                or not 0 <= c <= 1
                or e not in ("pose", "mapping", "target_rgb", "unknown", *EXTRA_EVIDENCE)
            ):
                raise ValueError("Invalid evidence")
            if e == "target_rgb" and mode != "oracle-reference":
                raise ValueError("Target RGB leakage")
            if r == "unknown":
                continue
            if r not in RELATIONS[field] or (r in UNARY) != (obj is None):
                raise ValueError("Unsupported relation")
            if (r == "matches_target") != (e == "mapping") or (
                field == "hand_interactions" and a.split("_")[-1] not in ("hand", "wrist", "palm", "fingers")
            ):
                raise ValueError("Invalid relation source or owner")
            if e == "unknown" or c < 0.8:
                continue
            if e in EXTRA_EVIDENCE:
                keys = ("person", "part", "relation", "other", "other_part")
                if not any(
                    f["kind"] == e and f["confidence"] >= 0.8 and all(f[k] == row[k] for k in keys) for f in facts
                ):
                    continue
            elif r in DEPTH and e != "target_rgb":
                continue
            if r == "matches_target":
                if p in mapping or q in mapping.values() or a != "body" or b != "body":
                    raise ValueError("Ambiguous mapping")
                mapping[p] = q
                output.append(f"Match Person {p[1]} in <image1> to Person {q[1]} in <image2>.")
                continue
            if subject == obj or (
                r == "connects_to"
                and (p != q or {a, b} != {a.split("_")[0] + "_hand", a.split("_")[0] + "_wrist"})
            ):
                raise ValueError("Invalid limb connection")
            if r in UNARY and not a.endswith("palm" if r.startswith("faces") else "fingers"):
                raise ValueError("Invalid hand detail")
            inverse = {
                "above": "below",
                "below": "above",
                "behind": "in_front_of",
                "in_front_of": "behind",
                "faces_up": "faces_down",
                "faces_down": "faces_up",
                "fingers_curled": "fingers_extended",
                "fingers_extended": "fingers_curled",
            }
            if (
                (obj, subject, r) in seen
                and r not in ("near", "touches", "holds", "connects_to")
                or (subject, obj, inverse.get(r)) in seen
            ):
                raise ValueError("Conflicting relations")
            seen[subject, obj, r] = True
            verb = UNARY.get(r) or (
                ("is " if field == "spatial_relations" else "") + r.replace("_", " ") + " " + obj
            )
            output.append(f"{subject} {verb}.")
        result[field] = " ".join(output)
    return result


def prompts(original, description, mode, *, constraints=None, facts=()):
    mapping, hand, space, occ, _ = sentences(description, mode, facts).values()
    if not (hand or space or occ):
        raise ValueError("No supported action evidence for prompt exploration")
    out = {"P0": original}
    for i, focus in enumerate(FOCUS):
        parts = (hand, space + " " + occ, hand + " " + space + " " + occ)[i % 3]
        slot = " ".join(" ".join([FIXED, mapping, focus, parts]).split())
        text = TEMPLATE.replace("{hand_interaction_description}", slot)
        for clause in constraints or [original]:
            if clause not in text:
                text += "\n" + clause
        out[f"P{i + 1}"] = text
    if len(set(out.values())) != 7:
        raise ValueError("Duplicate prompt variants")
    return out
