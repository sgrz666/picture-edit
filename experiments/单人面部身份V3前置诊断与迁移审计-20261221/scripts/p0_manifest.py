"""Fixed P0 diagnostic manifest: val_16 pairs, donor bijection, and all 22 ablation arms."""

from dataclasses import dataclass, asdict
from typing import Tuple

V2_CKPT_PATH = (
    "/data/shangguanrz/pic-edit-experiments/one/"
    "单人面部身份V2静态注入微调-20261219/20261219T1643Z/sft4000/update_04000.pt"
)
V2_CKPT_SHA256 = "32b9abca8ef5477074a1d3aae264fa69a9974244626826dda3f23561fc5712ff"
V2_TRAIN_V1_DIR = (
    "/data/shangguanrz/pic-edit-experiments/one/"
    "单人面部身份V2静态注入微调-20261219/20261219T1643Z/train_v1"
)
V2_SFT4000_VAL_DIR = (
    "/data/shangguanrz/pic-edit-experiments/one/"
    "单人面部身份V2静态注入微调-20261219/20261219T1643Z/sft4000/验证集"
)
V2_SFT4000_TEST_DIR = (
    "/data/shangguanrz/pic-edit-experiments/one/"
    "单人面部身份V2静态注入微调-20261219/20261219T1643Z/sft4000/测试集"
)

ALL_LAYERS: Tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31)

# Fixed 16 diagnostic samples from val_40 — one from each of the 16 distinct note_ids.
# Note: Visual & prompt audit of all 40 val_40 pairs confirmed 0 glasses pairs in val_40
# (glasses appear only in held-out test_64 note 6a99518c such as 504/106/946, which are
# strictly excluded from diagnostic selection and only reviewed as historical failure cases).
VAL16_SPECS = [
    {"pair_id": "pair_518_6acccb62", "donor_id": "pair_342_69e3542a", "tags": ["大脸", "正脸", "手部遮挡"]},
    {"pair_id": "pair_469_690609d1", "donor_id": "pair_1238_6ad4db27", "tags": ["大脸", "仰头", "张嘴笑"]},
    {"pair_id": "pair_1247_6ac6949b", "donor_id": "pair_845_6857cfaa", "tags": ["大脸", "侧脸", "仰头", "张嘴笑"]},
    {"pair_id": "pair_897_6911ecf8", "donor_id": "pair_1290_6789f52b", "tags": ["大脸", "低头", "仰头", "侧脸", "闭嘴笑"]},
    {"pair_id": "pair_1290_6789f52b", "donor_id": "pair_897_6911ecf8", "tags": ["中大脸", "帽檐遮挡", "侧脸"]},
    {"pair_id": "pair_228_6a61e37b", "donor_id": "pair_079_6aaf5958", "tags": ["中脸", "正脸", "手部遮挡", "闭嘴笑"]},
    {"pair_id": "pair_489_6a9956ea", "donor_id": "pair_847_690c877b", "tags": ["中脸", "侧脸", "正脸"]},
    {"pair_id": "pair_1238_6ad4db27", "donor_id": "pair_469_690609d1", "tags": ["中脸", "正脸", "闭嘴笑"]},
    {"pair_id": "pair_293_6846b316", "donor_id": "pair_349_6aec48bf", "tags": ["中小脸", "正脸", "张嘴笑"]},
    {"pair_id": "pair_1086_6833ee27", "donor_id": "pair_1122_6aa38162", "tags": ["中小脸", "正脸", "手部遮挡"]},
    {"pair_id": "pair_349_6aec48bf", "donor_id": "pair_293_6846b316", "tags": ["中小脸", "正脸", "手部遮挡", "闭嘴笑"]},
    {"pair_id": "pair_079_6aaf5958", "donor_id": "pair_228_6a61e37b", "tags": ["小脸", "侧脸"]},
    {"pair_id": "pair_1122_6aa38162", "donor_id": "pair_1086_6833ee27", "tags": ["小脸", "正脸", "张嘴笑", "闭嘴笑"]},
    {"pair_id": "pair_845_6857cfaa", "donor_id": "pair_1247_6ac6949b", "tags": ["小脸", "低头", "侧脸"]},
    {"pair_id": "pair_342_69e3542a", "donor_id": "pair_518_6acccb62", "tags": ["小脸", "侧脸", "手部遮挡"]},
    {"pair_id": "pair_847_690c877b", "donor_id": "pair_489_6a9956ea", "tags": ["小脸", "仰头", "张嘴笑"]},
]


@dataclass(frozen=True)
class ArmConfig:
    arm_id: str
    task: str          # "shared", "0.1", "0.2", "0.3"
    label: str
    global_mode: str   # "off", "correct", "zero", "donor"
    local_mode: str    # "off", "correct", "zero", "donor", "permute"
    strength: float
    step_start: int    # inclusive, 0..39
    step_end: int      # exclusive, 1..40
    active_layers: Tuple[int, ...] = ALL_LAYERS
    perm_seed: int = 20261221
    seed: int = 42
    steps: int = 40

    def to_dict(self):
        return asdict(self)


ARMS = [
    # --- Shared baseline & V2 default (used by 0.1, 0.2, 0.3) ---
    ArmConfig("01A_关闭Adapter", "shared", "A: Adapter OFF (原生Qwen)", "off", "off", 0.0, 0, 40, ALL_LAYERS),
    ArmConfig("01B_正确全局与局部", "shared", "B/02E/03全层: V2默认 (1.00全程全层)", "correct", "correct", 1.0, 0, 40, ALL_LAYERS),

    # --- Task 0.1: Identity usage & feature ablation ---
    ArmConfig("01C_正确全局_局部置零", "0.1", "C: 正确全局 + 局部置零", "correct", "zero", 1.0, 0, 40, ALL_LAYERS),
    ArmConfig("01D_全局置零_正确局部", "0.1", "D: 全局置零 + 正确局部", "zero", "correct", 1.0, 0, 40, ALL_LAYERS),
    ArmConfig("01E_他人全局与局部", "0.1", "E: 他人全局 + 他人局部", "donor", "donor", 1.0, 0, 40, ALL_LAYERS),
    ArmConfig("01F_正确全局_他人局部", "0.1", "F: 正确全局 + 他人局部", "correct", "donor", 1.0, 0, 40, ALL_LAYERS),
    ArmConfig("01G_他人全局_正确局部", "0.1", "G: 他人全局 + 正确局部", "donor", "correct", 1.0, 0, 40, ALL_LAYERS),
    ArmConfig("01H_正确全局_局部打乱", "0.1", "H: 正确全局 + 局部49格随机打乱", "correct", "permute", 1.0, 0, 40, ALL_LAYERS),

    # --- Task 0.2: Strength & time-window ablation (+ cumulative amplitude-matched controls) ---
    ArmConfig("02B_强度0.15全程", "0.2", "0.2-B: 强度0.15 全程40步 (累计6.0)", "correct", "correct", 0.15, 0, 40, ALL_LAYERS),
    ArmConfig("02M_强度0.25全程匹配", "0.2", "0.2-匹配10: 强度0.25 全程40步 (累计10.0)", "correct", "correct", 0.25, 0, 40, ALL_LAYERS),
    ArmConfig("02C_强度0.30全程", "0.2", "0.2-C: 强度0.30 全程40步 (累计12.0)", "correct", "correct", 0.30, 0, 40, ALL_LAYERS),
    ArmConfig("02D_强度0.50全程", "0.2", "0.2-D: 强度0.50 全程40步 (累计20.0)", "correct", "correct", 0.50, 0, 40, ALL_LAYERS),
    ArmConfig("02F_强度0.50前20步", "0.2", "0.2-F: 强度0.50 前20步[0..19] (累计10.0)", "correct", "correct", 0.50, 0, 20, ALL_LAYERS),
    ArmConfig("02G_强度0.50后20步", "0.2", "0.2-G: 强度0.50 后20步[20..39] (累计10.0)", "correct", "correct", 0.50, 20, 40, ALL_LAYERS),
    ArmConfig("02H_强度0.50中20步", "0.2", "0.2-H: 强度0.50 中20步[10..29] (累计10.0)", "correct", "correct", 0.50, 10, 30, ALL_LAYERS),
    ArmConfig("02F匹配_强度1.00前20步", "0.2", "0.2-F匹配20: 强度1.00 前20步[0..19] (累计20.0)", "correct", "correct", 1.00, 0, 20, ALL_LAYERS),
    ArmConfig("02G匹配_强度1.00后20步", "0.2", "0.2-G匹配20: 强度1.00 后20步[20..39] (累计20.0)", "correct", "correct", 1.00, 20, 40, ALL_LAYERS),
    ArmConfig("02H匹配_强度1.00中20步", "0.2", "0.2-H匹配20: 强度1.00 中20步[10..29] (累计20.0)", "correct", "correct", 1.00, 10, 30, ALL_LAYERS),

    # --- Task 0.3: Layer ablation ---
    ArmConfig("03A_浅层3_7", "0.3", "0.3-浅层: 层[3, 7] 强度1.00全程", "correct", "correct", 1.0, 0, 40, (3, 7)),
    ArmConfig("03B_中层11_15_19_23", "0.3", "0.3-中层: 层[11, 15, 19, 23] 强度1.00全程", "correct", "correct", 1.0, 0, 40, (11, 15, 19, 23)),
    ArmConfig("03C_深层27_31", "0.3", "0.3-深层: 层[27, 31] 强度1.00全程", "correct", "correct", 1.0, 0, 40, (27, 31)),
    ArmConfig("03D_浅深联合3_7_27_31", "0.3", "0.3-浅深联合: 层[3, 7, 27, 31] 强度1.00全程", "correct", "correct", 1.0, 0, 40, (3, 7, 27, 31)),
]

ARM_BY_ID = {a.arm_id: a for a in ARMS}
