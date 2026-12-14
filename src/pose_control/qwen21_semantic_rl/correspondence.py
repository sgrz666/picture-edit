"""Source IDs and pose slots are independently ordered by horizontal box center."""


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
