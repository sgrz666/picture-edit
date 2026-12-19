"""Source IDs and pose slots are independently ordered by horizontal box center."""
import re


_LEGACY_FACES = ("; (<image3> and <image4> provide high-resolution facial references "
                 "for Person 1 and Person 2, respectively)")
_LEGACY_PASTE = "Do not directly paste the facial reference images into the generated image."
HAND_SLOT = "{hand_interaction_description}"
REPLACE_POSE_V1 = (
    "Move both people from <image1> into the poses shown in <image2>.\n"
    "Show exactly the same two people from <image1>, each appearing once, with no additional people.\n"
    "Replace their original poses completely. Reconstruct the background wherever their original "
    "bodies, arms, hands, legs and feet have moved away. Each person has one head, two arms and two legs.\n"
    "Follow the skeleton for every shoulder, elbow, wrist, hip, knee and ankle. "
    "Preserve each person's face, hair, clothing, accessories, camera viewpoint and scene.\n"
    + HAND_SLOT + "\nKeep the skeleton invisible. Render a single natural photograph."
)


def dual_rl_prompt(text, version=None):
    """Replace only the exact workflow wrapper. Retain custom tasks and mappings."""
    clean = two_image_prompt(text)
    if version is None:
        return clean
    if version != "replace_pose_v1":
        raise ValueError("Unknown dual prompt version")
    from .prompt_exploration.templates import TEMPLATE
    prefix, suffix = TEMPLATE.strip().split(HAND_SLOT)
    candidate = clean.strip()
    if not candidate.startswith(prefix):
        if candidate.startswith(prefix.splitlines()[0]):
            raise ValueError("Unrecognized workflow prompt; cannot isolate the hand description")
        return clean
    if not candidate.endswith(suffix):
        raise ValueError("Incomplete workflow prompt or unexpected trailing constraints")
    hand = candidate[len(prefix):-len(suffix)]
    if not hand.strip() or HAND_SLOT in hand:
        raise ValueError("Expected a completed hand description")
    return REPLACE_POSE_V1.replace(HAND_SLOT, hand)


def two_image_prompt(text):
    """Remove only the known workflow-v2 face-reference clauses, never an unknown instruction."""
    clean = text.replace(_LEGACY_FACES, "").replace(_LEGACY_PASTE + " ", "").replace(_LEGACY_PASTE, "")
    if any(tag not in ("1", "2") for tag in re.findall(r"<\s*image\s*(\d+)\s*>", clean, re.I)):
        raise ValueError("Two-image conditioning only accepts <image1> and <image2>")
    if not clean.strip():
        raise ValueError("Empty two-image prompt")
    return clean


def mapping_pairs(pairs, count):
    if pairs == [] or pairs is None:
        return []
    ids = {f"p{i + 1}" for i in range(count)}
    if (
        count != 2
        or not isinstance(pairs, list)
        or len(pairs) != count
        or any(
            not isinstance(pair, list)
            or len(pair) != 2
            or any(not isinstance(v, str) or v not in ids for v in pair)
            for pair in pairs
        )
        or any({pair[i] for pair in pairs} != ids for i in (0, 1))
    ):
        raise ValueError("Explicit person_mapping must be a complete source-to-target bijection")
    return sorted(pairs)


def correspondence(group):
    return mapping_pairs(group.get("person_mapping"), len(group["target_people"]))


def target_identities(source_features, pairs):
    """Only identity features move. SDPose, judge ROIs and masks stay in target order."""
    pairs = mapping_pairs(pairs, len(source_features))
    if not pairs:
        return tuple(source_features)
    return tuple(source_features[int(source[1:]) - 1] for source, target in sorted(pairs, key=lambda p: p[1]))


def mapping_text(group):
    pairs = correspondence(group)
    if not pairs:
        return ""
    return (
        "Number people left to right separately in each image. All action and region IDs refer to target slots. "
        + " ".join(f"Match Person {p[1]} in <image1> to Person {q[1]} in <image2>." for p, q in pairs)
    )


def task_prompt(group):
    text = group["prompt"]
    instruction = mapping_text(group)
    return text if not instruction or instruction in text else text + "\n" + instruction
