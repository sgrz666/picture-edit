"""Bilingual instructions shared by the dry-run and production judge."""

PROMPT_VERSION = "semantic-feedback-v1"
ANATOMY_VERSION = "semantic-feedback-separated-v2"
HAND_VERSION = "semantic-feedback-hand-attributes-v3"
HAND_PROMPT = """
Retain the independent integer severity score. For each evaluable visible or partially visible hand
also fill hand_attributes. Score each observable attribute on the same integer scale (4 normal,
0 broken), with short concrete evidence from that hand. Check digit count and topology (topology),
palm to wrist continuity (wrist), digit shape and fusion (shape), intended pose and contact
(pose_contact), and local texture clarity (texture). A naturally hidden digit is not missing.
Set an unverifiable attribute to null. Do not infer hidden anatomy or force a ranking.
Use null for the entire hand_attributes field on other body parts and unavailable or missing hands.
"""


def separated_version(judge):
    return HAND_VERSION if judge.hand_attributes else ANATOMY_VERSION

ANATOMY_PROMPT = """
Independently check each person's arms and legs from shoulder or hip to hand or foot. Count
visible feet and unattached remnants, including both image edges. For a severe body defect,
use its specific anatomical error type and tightly box ONLY the defect, never the person's
entire body. A normal body gets its full box. Distinguish a naturally occluded part from an
abnormal absence, and abstain on genuinely ambiguous or low-resolution evidence.
Score each face, hand, contact and preservation criterion independently. Do not reduce
other scores because of a structural defect. Identify merged hands separately from lost
contact. Give a positive correction for the precise person and body part, preserving identity.
"""

RUBRIC_PROMPT_V1 = """Write task-specific scoring criteria for a Qwen image edit.
Compare the requested edit, source appearance, target pose, and any interaction reference.
The person IDs and target-visible regions are fixed by the supplied anchors. Decide which
details must be preserved and which changes would be expected. Use concise, observable criteria.
Return one JSON object with criteria and preserve_constraints. No candidate has been shown.

为这次 Qwen 图像编辑编写可复用的评分标准。依据原图、目标骨架、原始指令和可选交互参考，
说明哪些变化符合目标，哪些外观、服饰和背景必须保持。遵守给定人物 ID 与目标可见区域。
仅返回 JSON。criteria 必须覆盖手部解剖、手部交互、脸部、空间关系、
姿态对齐、身份保持及背景保持七项。"""

CRITIQUE_PROMPT_V1 = """Score one generated image against the frozen rubric. Use exactly the
requested region IDs, persons and body parts. Use left/right from the subject's anatomy, not the
viewer. Preserve the given person assignment. Report one JSON object. Score 4 natural, 3 minor
defect, 2 obvious defect, 1 severe defect, 0 broken structure. Describe visible evidence before
the likely cause. State an actionable positive correction and preservation constraints.

Coordinates are integer [left, top, right, bottom] in 0–1000 on the entire generated image,
origin at the upper left. A crop is auxiliary evidence. Convert every crop observation back to
the supplied full-image coordinates. Never use the coordinates of the source, pose, or crop.

Use missing_abnormal for a target-visible part that is abnormally absent because of generation;
evaluable=true with score 0 or 1 and error_type=missing_abnormal. If it is naturally occluded,
use occluded_normal with error_type=normal_occlusion, evaluable=false and score=null. For
not_visible or low_resolution use error_type=unassessable, evaluable=false and score=null.
Visible or partially visible scored regions require a bbox. If a preservation reference is
absent, set that preservation score to null. Keep each description brief.

按冻结 Rubric 逐区域评分。左、右以人物自身为准，严格使用给定 region_id。4 自然，3 轻微，
2 明显，1 严重，0 结构崩坏。bbox 使用整张生成图左上原点的 0–1000 坐标，裁剪只能辅助观察。
目标要求可见却异常消失应低分，正常遮挡或分辨率不足应填 null。纠错写成明确、可执行的
正向视觉描述，并说明需要保持的内容。"""
