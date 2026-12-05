# tiktok_v65_pure_inference/ —— V6.5 面部适配器 ON/OFF 纯推理对照

实验目的
- 不做训练，仅用已训 V6.5 面部适配器在 TikTok 00001（源 0014 / 目标 0074）上做纯推理，直观对比「开/关面部适配器」对生成图（尤其面部 ROI、全身、背景与服装）的影响。

里面有什么
- `condition_cache/`：推理所用的离线条件缓存。
- `input_source_0014.png`、`input_target_normal_0074.png`、`target_gt_reference_0074.png`：源图、目标法线图、目标参考图。
- `pure_inference_face_on.png` / `pure_inference_face_off.png`：面部区域开/关适配器对照。
- `genuine_inference_face_roi_zoom.png`、`genuine_inference_fullbody_comparison.png`：面部 ROI 放大与全身对比。
- `all_input_conditions_showcase.png`：全部输入条件可视化。

关键结论
- 纯推理视觉对照：开启 V6.5 面部适配器后，面部区域被局部改写，但背景与服装在去噪中晚期出现全局流退化（与 `tiktok_overfit_sanity_full` C6 FAIL 的根因一致）。本 run 为定性对照，无独立定量 summary，结论以 [../README.md](../README.md) 第 4.5 节为准。

与其他实验的关系
- DeepGen 技术线面部适配器推理验证（[../README.md](../README.md) 第 4.5 节），承接 `tiktok_v65_face_overfit_00001` 的权重。见 [../../README.md](../../README.md)。
