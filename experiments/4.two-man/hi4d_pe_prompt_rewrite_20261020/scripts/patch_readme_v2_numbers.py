#!/usr/bin/env python3
"""Apply the corrected contamination numbers to the experiment README (exact replace, no overwrite)."""

from pathlib import Path

OLD = """**整改新引入的污染**：QC 数值被写进指令——字面像素数值 **2,480 条（37.6%）**、
回显自身 `min_keypoint_distance`（`at a distance of 3.3 pixels`）**288 条**、
硬否定 `no physical contact / no hug / remain separated` **2,820 条（42.7%）**，
其中 **1,270 条实测骨架最近点 ≤16 px 是接触的**（496 条 ≤5 px）。
另有 113 条 `matching the skeleton geometry exactly` 元断言；134 条交叉对子里
87 条说明正确、47 条未提及、0 条写反，另有 8 条未交叉却写 "crossed"。
"""

NEW = """**整改新引入的污染（QC 数值被写进指令）**：字面像素数值 **3,522 条（53.4%）**、
回显自身 `min_keypoint_distance`（`at a distance of 3.3 pixels`）**288 条**、
点名骨架颜色（`matching the blue skeleton in <image3>`）**1,295 条（19.6%）**、
硬否定 `no physical contact / no hug / remain separated` **2,820 条（42.7%）**。
最严重的是：流水线自己注入"直接接触（≤20px）"事实的 4,668 对里，
**1,391 对（29.8%，占全库 21.1%）最终文本反而否认接触**——新加的"别从 `<image1>` 抄接触"
护栏被模型过度执行。注入的距离数值本身没错（独立复算 6600/6600 一致，最大差 0.05 px）。
134 条交叉对子里 87 条说明正确、47 条未提及、**0 条写反**；另 8 条未交叉却写 "crossed"。
声明的 45–80 词约束实际只有 **41/6600** 达标。
"""


def main():
    p = Path('/home/shangguanrz/project/pic-edit/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020/README.md')
    text = p.read_text(encoding='utf-8')
    if NEW in text:
        print('already patched')
        return
    if OLD not in text:
        print('OLD BLOCK NOT FOUND -- refusing to write')
        return
    p.write_text(text.replace(OLD, NEW), encoding='utf-8')
    print('patched, lines now:', len(p.read_text(encoding='utf-8').splitlines()))


if __name__ == '__main__':
    main()
