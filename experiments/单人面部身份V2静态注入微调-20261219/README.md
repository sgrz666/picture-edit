# 单人面部身份 V2 静态注入微调

验证只用源脸与固定目标脸区的 Adapter，能否在换姿态时让人更像本人。首轮按独立身份分选点，同时记录头部方向、表情、姿态和背景的变化。研究权重不自动替换生产配置。

## 训练输入和来源

- 服务器实验根目录为 `/data/shangguanrz/pic-edit-experiments/one/单人面部身份V2静态注入微调-20261219/20261219T1643Z`。源码底本是 `285e2348`，由 `base.tar` 固定。新增代码见本目录的 [scripts](scripts/)、[静态模块](../../src/pose_control/faceid_v2/README.md) 和[上游源码与许可证](../../third_party/faceid_v2/README.md)。运行快照放在数据盘，服务器项目目录的未提交代码不参与训练。
- [单人 10k 实验](../native-v911-single-faceid-xhs-10k/README.md)提供 single_2ref 缓存和严格 SFT 数据。训练 5,527 对，来自 921 个 note。验证 40 对，来自 16 个 note。测试 64 对，来自 20 个 note。三组 note 无交集，未证明所有人物互异。旧实验已报告过 test_64，首轮 V2 不用它调参。
- `assets.py` 绑定源图、姿态条件索引、训练与留出清单、脸特征和识别器。逐对校验引用的原图、目标图、Qwen 缓存和局部几何记录。三组均有 SDPose 条件和匹配五点。源脸和目标脸分别对齐，目标五点只用于监督。推理移除目标 latent。训练监督两侧使用同一个冻结的 TorchScript 识别器。
- 冻结基座 `/data/shangguanrz/pic-edit-models/Qwen-Image-2.1`，目录指纹 `ee1727122c0e8f0533199fc284224de93dda7db5362c4485c4ff9be6e2adfaa5`。V2 是新架构，29,656,064 个参数，种子 42，初始输出头的 up 权重全零。服务器 `init.pt` 的 SHA256 为 `211b00f7ccd5612d5005a2255364ac3d6cc386614ab0ce16d80ef460433bdb0d`。仅加载此状态，逐张量核对读回。开源移植使用算法和代码，未加载 SDXL 或 FLUX 权重。

上游审计核对了 Bilibili S3 U20000（`d1a655a86079194def922b13fdd39888f5c7f6db4ea6734e9c617d364f9db7f3`）和其 V7 双人迁移产物（`17b23faec7c39c1c8e0b99f4bd05b82bbfe646eb3695a9336459d44796c72331`）。旧单人 U7000（`ccc2557ae8cd8f0547546d3b89b81f734c3da2ae1a2ea1a19a87f277e71a2f0c`）从 V9.1.1 初始权重训练而来。本轮从上述三个产物迁移的张量均为 0，未继承 Body、PoseLink、Interaction、Hand 或旧 FaceID 的训练能力。

## 训练与验证

1. [gate.py](scripts/gate.py) 对照纯 Qwen、关闭 V2 和 V2 零初始化。要求同初始噪声下 40 步速度和最终像素完全相同。单独反传源脸身份损失，第一步检查输出投影，临时更新后检查融合、位置、注入梯度及冻结权重。临时更新不传给正式训练。
2. [train.py](scripts/train.py) 使用单 GPU，按 note 均衡采样，每次更新累积 4 对。前 500 次更新优化全图 FM + 0.5 × 脸区 FM。第 501 至 4,000 次更新每次选第一个微批在 σ=0.30 加入 0.1 × 源脸 ID 损失，其余微批随机 σ。FM 按 4 个微批平均，ID 按 1 个有效微批计算。AdamW 峰值学习率 1e-4，预热 200 步，余弦下降到 1e-5。每 250 步保存可恢复权重并严格读回。阶段前后差值包含训练时间的影响。
3. [evaluate.py](scripts/evaluate.py) 在第 500、1,000、2,000 和 4,000 次更新后使用同一验证集、seed 42 与 40 步 ODE。按目标框位置匹配，检测置信度至少 0.30，IoU 至少 0.10。w600k 原始余弦加一后除以二，漏检记零。先按 note 内平均，再对 note 等权平均，最高者入选，同分取较早者。GlintR100 和共同检出脸的原始余弦另报。选定后在测试集比较纯 Qwen、同配置复跑和入选权重。
4. [pose.py](scripts/pose.py) 用专用环境的 SDPose-Wholebody + YOLO11x，固定 geometry134、0.30 置信度、图内有效点。Body17、Hands42、头部五点报告相对画布对角线的 PCK@0.02，目标有效但输出漏检记失分。姿态未检出的目标单列。背景指标只在可对齐画布上排除源与目标人物框及 12 像素边界后计算，属于近似诊断。表情、抄源脸角度和衣服需要按 [review.py](scripts/review.py) 生成的匿名表人工复核，二维五点误差不能代替头部角度。

## 开训前实测

服务器的[数据审计](output/audit.json)覆盖 5,631 对。源图和目标图五点与图像 SHA 均匹配，条件标记全部为 SDPose。正式训练包 `train_v1.tar` 的 SHA256 为 `977f6d3c0420141c888567905f451e2573eaa30555fa94f432c62b67c50e433d`，14 份 Python 源文件与提交 `ea80ede9` 一致。

[真实反传记录](output/gate.json)使用训练样本 `pair_0001_6a694e44`。关闭 V2 和零初始化各有 40/40 步速度与纯 Qwen 完全相同，像素最大差均为 0。只回传身份损失，第一步输出投影梯度范数为 0.03672，融合层为 0。一次临时更新后融合层为 0.00974，位置编码为 0.00130。冻结检查覆盖 845 个参数张量，验证进程峰值显存 50.18 GiB。临时权重不作训练起点。

默认注意力的首次梯度重算相对差 1.61%，超过 0.1% 要求。复测同一路径也出现 1.55% 的差，切换检查点时为 1.52%。固定身份损失传回的梯度并使用数学 SDPA 后，开关检查点的梯度差为 0。数学 SDPA 配合确定性 cuDNN 的完整 ID 反传差也为 0。训练采用后一个组合，原生与 V2 推理保持默认注意力。该测试不单独归因于某个 CUDA 算子，也不能证明留出集身份改善。

## 查看和复跑

在 `ssh sg` 后使用下列命令查看已有结果。训练日志和报告均以服务器实物为准。

```bash
W='/data/shangguanrz/pic-edit-experiments/one/单人面部身份V2静态注入微调-20261219/20261219T1643Z'
tail -n 8 "$W/logs/sft4000.log"
tail -n 1 "$W/sft4000/training.jsonl"
ls -l "$W/sft4000/"*.json
```

`audit.json` 为数据核验，`gate.json` 通过后才可启动。每个验证点生成 `validation_步数.json`。选点后查看 `selected.json`，独立测试结束后查看 `complete.json`。在 `验证集/` 和 `测试集/` 下打开 `index.html` 使用盲评表。未产生的文件不代表已通过。人脸图片、缓存和权重只保留在受控存储中。

本地从仓库根目录执行 `python -m pytest tests/test_faceid_v2_static.py tests/test_faceid_v2_sft.py -q`。上游对照方法见源码清单。服务器可在相同锁定环境的新目录复跑，需使用上文绑定的原始初始化文件和已验证的数据盘清单。以下命令会新建目录并占用 GPU，先检查空闲显存。

```bash
set -eu
N="$(dirname "$W")/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$N" "$N/logs" "$N/train_v1"
cp "$W/init.pt" "$N/init.pt"
cd "$N/train_v1"
tar xf "$W/base.tar"
tar xf "$W/train_v1.tar"
cp "$W/train_v1/launch.sh" .
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONPATH="$PWD"
P="$HOME/nihaochen/envs/qwen21/bin/python"
"$P" -u assets.py "$N/audit.json"
"$P" -u gate.py "$N" "$N/gate.json"
bash launch.sh "$N" 1 sft4000
```

如需断点恢复，在原实验根目录对应的 `train_v1/` 中执行 `bash launch.sh "$W" 1 新运行英文标签 已核验的绝对路径.commit.json`，换成实际文件和全新标签。恢复会核验签名与 SHA，避免覆盖原组。训练过程中不得替换已锁定的脚本、条件和权重。
