# Glimmer 1.5 30B 单卡联合 LoRA 显存实测

## 原始 BF16 基座单卡实测（2027-01-01）

**单张 RTX 6000D 可以训练完整 Glimmer 1.5 30B 的联合 LoRA。** 基座的 29,776,626,688 个参数全为冻结的 BF16，量化线性层为 0。没有分片或卸载。视觉编码器、视觉 Adapter、Projection 和语言侧的 LoRA 都发生了更新。

| 阶段 | PyTorch 分配峰值 | PyTorch 预留峰值 |
|---|---:|---:|
| 加载基座及 LoRA | 55.588 GiB | 55.596 GiB |
| [382 token，连续 5 步](output/原始BF16与语言INT8单卡显存对照-20270101T0026/1_原始BF16基座/result.json) | 57.292 GiB | 58.066 GiB |
| [2,048 token，第 6 步](output/原始BF16与语言INT8单卡显存对照-20270101T0026/1_原始BF16基座/long.json) | **63.921 GiB** | **65.609 GiB** |

[独立 NVML 采样](output/原始BF16与语言INT8单卡显存对照-20270101T0026/1_原始BF16基座/nvml.json)从权重加载期间开始，覆盖全部更新，间隔约 0.1 秒。训练进程最高观测值为 66.20 GiB，含 CUDA 上下文等额外开销，瞬时峰值可能更高。预留峰值已经包含分配的显存，两列不能相加。

**LoRA 自身占多少？** [第 4 步的断点清点](output/原始BF16与语言INT8单卡显存对照-20270101T0026/1_原始BF16基座/storage.json)确认，1,438 个 LoRA 张量共 65,941,504 个参数，BF16 权重占 125.77 MiB。AdamW 一阶、二阶状态也各占 125.77 MiB。按同时持有完整 BF16 梯度再加 125.77 MiB，合计约 **503.09 MiB（0.49 GiB）**。这个估计只算上述四份张量，反向传播保存的激活、临时工作区和检查更新时的参数副本计入整机单进程峰值。

沿用下文的 Meta 发布权重和输入哈希、激活重算、SDPA、rank 8、alpha 16、微批量 1 和学习率 5e-5。PyTorch 分配上限从 52 调到 79 GiB。恢复第 4 步的适配器和优化器后，重放第 5 步的损失和全部适配器参数与连续执行一致。验证在同一进程内完成。两组输入都是合成噪声，长输入只跑了 1 步。真实手部数据的长程稳定性、识别效果和更大批量的显存仍需单独验证。

在仓库根目录复核上述短、长输入结果，不需要 GPU。

```powershell
$E = 'experiments/Glimmer手部缺陷识别INT8联合微调可行性验证-20261231'
python "$E/scripts/verify_results.py" "$E/output/原始BF16与语言INT8单卡显存对照-20270101T0026/1_原始BF16基座"
```

在 sg 复跑时，沿用下方“怎样复算”的环境变量和权重路径，将工作目录切到本次快照。保留空闲显存检查，输出使用新目录。原始运行要求 81 GiB 空闲，后续只调整了启动前的空闲量检查，未改变训练计算或显存上限。已跑版本保存在快照的 `output/1_原始BF16基座/single_30b.py`。本轮按最新范围仅报告 BF16，额外的 INT8 对照已在开训前停止。

```bash
cd /data/shangguanrz/pic-edit-experiments/RL/Glimmer手部缺陷识别INT8联合微调可行性验证-20261231/原始BF16与语言INT8单卡显存对照-20270101T0026
D="output/bf16-$(date -u +%Y%m%dT%H%M%SZ)"
"$P" scripts/single_30b.py "$M" "$D" --base-precision bf16 --cap-gib 79 --check-2048 &
pid=$!
"$P" scripts/sample_vram.py "$pid" "$CUDA_VISIBLE_DEVICES" "$D/nvml.json"
wait "$pid" && "$P" scripts/verify_results.py "$D" &&
"$P" scripts/inspect_lora_storage.py "$D" --save "$D/storage.json"
```

## 早期 INT8 试跑（2026-12-31）

**能。** 1 张 RTX 6000D 完成了 5 步短输入更新、1 步长输入更新及一次第 5 步重放。语言块的 416 个线性层使用冻结 INT8 权重，视觉侧基座冻结为 BF16。只更新 BF16 LoRA。30B 试跑没有启用多卡、CPU 卸载或磁盘卸载。

本轮检验能否训练、需要多少显存、断点能否恢复。使用完整 30B 发布权重和合成噪声输入，未用手部照片或人工标注训练。历史 0/7 严重漏检没有重测。用于这次验证的适配器只学习过“不可判”，不能交给 RL 使用。

## 单卡结果

| 阶段 | 输入 | PyTorch 分配峰值 | PyTorch 预留峰值 |
|---|---|---:|---:|
| 加载、量化和挂载 LoRA | 12 个原始分片 | 32.271 GiB | 32.297 GiB |
| [第 1 至 5 步](output/single30b-2011/result.json) | 448 × 336，192 个图像 token，序列 382 | 35.334 GiB | 35.996 GiB |
| [第 6 步](output/single30b-2011/long.json) | 1400 × 1036，1,850 个图像 token，序列 2,048 | 48.356 GiB | 49.906 GiB |

卡容量为 83.047 GiB，进程只看见一张卡。每步 1 个样本，rank 8、alpha 16，启用激活重算和 SDPA。长输入含 2,040 个有效 token 和 8 个 padding。显存统计来自本进程的 PyTorch 分配器，未包含其他进程和 CUDA 上下文。长输入只测一次。长输入执行完再重载时缓存仍在，表中短输入只取前 5 步。

短输入的训练损失依次为 3.190、3.023、2.496、1.730、1.093。第 2 至 6 步的 1,438 个 LoRA 张量全部有非零梯度且发生更新。基座无参数梯度，冻结参数的存储地址和版本计数保持不变。长输入这一步耗时 8.58 秒，包含逐张量检查，共享设备上的耗时不用于推算正式吞吐。

[第一次试跑](output/single30b-1957/result.json)能反传。恢复第 4 步后，第 5 步损失相同，LoRA 哈希却不同。复测启用 [PyTorch 确定性算法](https://docs.pytorch.org/docs/2.8/generated/torch.use_deterministic_algorithms.html)，设置 cuBLAS 工作区，禁用 cuDNN SDPA，重放前恢复 CPU 和 CUDA 随机状态并核对优化器参数顺序。多项设置一起调整，无法把差异归因到某一个算子。

复测在第 4 步保存适配器及 AdamW 状态。先正常完成第 5、6 步，再从同一进程驻留的冻结基座卸下适配器，重载第 4 步并重放第 5 步。损失完全相同，65,941,504 个参数中差异元素为 0，最大绝对差为 0。**验证范围限于同进程、固定输入**，跨进程恢复和真实数据流的续训尚未验证。

## 单卡实现

上游是 [Meta 的 BF16 权重](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa)。从 ModelScope 的同名仓库取 12 个分片，固定版本 `756e0962972550775cf5180e2cc2fe643945ec7e`。每片的 SHA256 和大小均与 Hugging Face 相符。按文件名升序把每行写成「SHA256、两个空格、文件名、LF」，12 行的 SHA256 为 `c535362e117c63fc398e453264ec58920a5d4165f0dfe604be3bde13f7068f02`。逐片值见 [bf16-files.json](data/bf16-files.json)。项目原有的两份 Q8_0 GGUF 保持不变，继续用于推理对照。

[Meta 官方配方](https://dev.meta.ai/docs/muse-glimmer/post-training)给出了联合 LoRA 覆盖范围。单卡用 [Transformers](https://huggingface.co/docs/transformers/main/model_doc/muse_glimmer) 的 Glimmer 图文模型和处理器，交给 [bitsandbytes](https://huggingface.co/docs/transformers/main/quantization/bitsandbytes) 边读边量化，再由 [PEFT](https://huggingface.co/docs/peft/developer_guides/lora) 插入 LoRA。量化算子、反传、注意力和交叉熵都沿用库实现。社区 [Unsloth 的 Glimmer 1.5 案例](https://github.com/unslothai/notebooks/pull/474)可参考图文处理和适配器回读，案例用的是 4 位权重。

| 部位 | 冻结权重 | LoRA 目标矩阵 | rank 8 的训练参数 |
|---|---|---:|---:|
| 52 层语言模型 | INT8 | 416 | 52,396,032 |
| 50 层视觉编码器 | BF16 | 300 | 13,312,000 |
| Vision Adapter | BF16 | 2 | 147,456 |
| Vision Projection | BF16 | 1 | 86,016 |
| 合计 |  | 719 | 65,941,504 |

[模型清单](output/inventory.json)按 HF 独立矩阵统计，TorchTitan 里有合并的 QKV 和门控投影。相同 rank 下各自的 LoRA 参数化有差别。词嵌入、输出头、视觉 patch 输入层及归一化参数保持冻结。INT8 仅指语言块内线性层的权重，bitsandbytes 在激活量化时会将输入临时转为 FP16。按参数量计算，冻结权重约占 32.03 GiB，未计量化尺度、激活或优化器。

### 代码改在哪里

1. [single_30b.py](scripts/single_30b.py) 的 `verify` 校验路径下的发布文件，`build` 只向一个 CUDA 设备加载权重。用 `llm_int8_skip_modules` 排除三个视觉模块和输出头，逐层检查 INT8 存储与 BF16 保留范围。加载失败或显存不足就退出。
2. [smoke.py](scripts/smoke.py) 的 `load_lora` 通过完整模块名选层，显式控制 LoRA dtype。静态冻结基座后启用非重入式激活重算。这里没有直接套用 PEFT 0.20.0 的 [prepare_model_for_kbit_training](https://github.com/huggingface/peft/blob/v0.20.0/src/peft/utils/other.py#L186-L208)，该版本会将非 INT8 的半精度参数上转 FP32。
3. `make_batch` 固定 `reasoning_effort=low`，保留图像输入和原生对话模板。只有 JSON 正文的 28 个 token 参与损失，图像、题面、回答头、结束符和 padding 都置为 -100。两个分辨率均是 28 的倍数，关闭自动 resize。针对 [1.5 位置编码的社区修正](https://github.com/huggingface/transformers/pull/52262)，[单独检验](scripts/check_positions.py)了当前安装版的图像位置表插值。两个非方形网格与 [TorchTitan 行优先采样](https://github.com/pytorch/torchtitan/blob/64072d2451213be0f2d3dffef586794509671327/torchtitan/models/muse_spark/vision_encoder.py#L256-L296)的 FP32 参考相比，[最大绝对误差](output/raster.json)低于 1e-5。这个检查只覆盖位置表插值。
4. `train_step` 用 PyTorch AdamW，学习率 5e-5，权重衰减 0，梯度裁剪上限 1。只向优化器传入 LoRA 参数。每步分模块检查梯度、更新数量和有限性。PEFT 默认将 B 初始化为零，第一步 A 梯度为零符合预期。

## 接到手部数据上还要改什么

[上轮公开数据核查和 0/7 漏检复算](../../docs/Glimmer手部缺陷识别与Q8微调调研_20261231.md)决定了下一步的样本选择。先从计划的 3,000 个训练手位中抽 300 个定标，另留验证集和至少 500 个独立测试手位。同人物、同任务及同手位候选组一起划分。首轮只做 SFT。

| 接口 | 正式训练时的改动 | 验收 |
|---|---|---|
| 数据与答案 | 将 `make_batch` 的合成输入换成逐手复核记录，绑定图片 SHA、人物、任务、手位、候选组、复核状态和标签版本。保留单手局部和遮挡上下文，使用官方模板 | 同一手位的不同视图对齐。缺指要有结构证据，无法数清可填 null。遮挡和正常并指单列 |
| 损失 | 按模板定位每条回答的 token 区间。保留 JSON 监督，明确是否给推理端预填回答头。把超长样本单列，禁止截断答案或静默降分辨率 | 批内逐条解码非 -100 标签，与复核 JSON 完全相同。比较训练和部署提示词 |
| 训练 | 沿用单卡加载和更新路径，从未微调基座重建 LoRA。先对照仅 Decoder 与视觉语言联合训练。每卡微批量 1，以梯度累积取得相同有效批量和答案 token 预算 | 先跑 20–50 步真实样本，覆盖最大图、双视图和最长答案。验证四处更新、损失有限、显存峰值及独立进程恢复 |
| 部署 | 保存适配器、优化器、学习率、采样位置与随机状态。需 GGUF 时先在同源 BF16 合并，再导出新的语言与视觉两份文件 | 独立比较原版 Q8、微调运行时和新 Q8。报告严重召回、正常误报、计数准确率、弃答率和同手排序。未通过前不接入 SpatialReward |

本次只验证训练机制。短程样本反复使用同一张噪声图和同一条“不可判”答案，不能用损失下降推断手部判断力。诊断用的适配器不作训练起点，也不参与评分。

## 怎样复算

在仓库根目录可离线核对单卡记录，不需要 CUDA。测试数据只含小型 JSON，权重和优化器状态保留在服务器。

```powershell
$E = 'experiments/Glimmer手部缺陷识别INT8联合微调可行性验证-20261231'
python "$E/scripts/verify_results.py" "$E/output/single30b-2011"
```

在 sg 上复跑单卡试验时，选一张有足够空闲显存的卡。以下命令固定到本次使用的 GPU 2。脚本要求空闲至少 56 GiB，给 PyTorch 分配器设置 52 GiB 上限，避免占满共享设备。这是试跑的资源限制。系统自带 NVML 版本和内核不匹配，沿用项目 Glimmer 推理工具自带的 580.178.04 库，只在本进程生效。

```bash
cd /data/shangguanrz/pic-edit-experiments/RL/Glimmer手部缺陷识别INT8联合微调可行性验证-20261231
P=/home/shangguanrz/nihaochen/envs/qwen21/bin/python
M=/data/shangguanrz/pic-edit-models/Muse-Glimmer-1.5-30B-BF16-4bc2b405-20261231T1921
export CUDA_HOME=/home/shangguanrz/nihaochen/envs/qwen21
export LD_LIBRARY_PATH=/data/shangguanrz/tools/glimmer-20261222/driver/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
export CUDA_VISIBLE_DEVICES=GPU-0201739f-3526-3e03-20da-8dc3872b56ec
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
D="output/single-$(date -u +%Y%m%dT%H%M%SZ)"
"$P" scripts/single_30b.py "$M" "$D" --check-2048 &&
"$P" scripts/verify_results.py "$D"
```

只检查输入可运行 `"$P" scripts/single_30b.py "$M" --inputs-only --check-2048`。权重通过 Hugging Face 的固定提交或同 SHA 的镜像取得，目录同时包含 [文件清单](data/bf16-files.json)列出的模板和处理器。服务器使用现有 Python 环境，未在 qwen21 内安装或升级软件。

## 早期的小模型对照

[prepare.py](scripts/prepare.py) 用 `inventory` 读取 30B 元数据，用 `fixture` 新建随机基座。随机基座只有 982,400 个参数，种子 20261231，无预训练父权重，SHA256 为 `5fa34fffa53d36d35e4f29aee9c6aa18cb14ee032f11f4f0e79885a2b5ba67f5`。在同一个合成样本上，[BF16](output/bf16/result.json)、[bitsandbytes INT8](output/bnb/result.json)、[TorchAO INT8](output/ao/result.json) 均完成 5 步，重载后 logits 最大差为 0，第 5 步重放一致。随机模型用 0.002 学习率，仅供接口测试。

早期对照还在两张卡上用 [FSDP2 和 DCP](scripts/two_gpu.py) 完成随机模型的两步更新，并从第 1 步断点重放第 2 步。[rank 0](output/fsdp2/rank0.json) 和 [rank 1](output/fsdp2/rank1.json) 均逐张量一致。TorchAO 0.13.0 与当前 PEFT 不兼容，另用独立目录的 0.16.0 Python 实现，未加载其 C++ 扩展。[TorchAO 量化处理器](https://github.com/pytorch/ao/blob/v0.16.0/torchao/prototype/quantized_training/int8.py)会把新建的权重设成可训练，代码在量化后重新冻结。

[三路切分检查](scripts/check_shards.py)使用 CPU 模拟最后一个分片，不涉及三卡实跑。[检查结果](output/placements3.json)显示，PyTorch 2.8 和该版 TorchAO 对 256、4096、6656 行的 INT8 矩阵触发 [FSDP2 补齐检查](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/fsdp/_fully_shard/_fsdp_param.py#L719-L734)。将不整除的冻结矩阵设为复制，可通过本地形状检查。30B 单卡方案无需这条分布式路径。
