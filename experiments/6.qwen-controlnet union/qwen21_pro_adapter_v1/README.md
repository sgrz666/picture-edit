# Qwen21 Pro：官方Union人物控制改造

## 实验目的

验证完整16个官方控制块加人物几何、source bank与接触端点，能否改善单/双人控制。主200步和各25步消融独立运行，不沿用旧B的失败权重。

## 里面有什么与复跑

本目录按远端既有`6.qwen-controlnet union`实验族归类。`code_task7b_20261018T161055/`为完整冻结代码副本，与`/data/shangguanrz/pic-edit-experiments/qwen21_pro_adapter_v1/code_task7b_20261018T161055/`同字节。源归档SHA为`bcfb00dd595fadd6e1fab9e845fedef510464f2552f2f3e5475d4fe1240f757e`；46个运行依赖的签名为`1be3083d0447b44b55e393586404190a98ccbac9fcca52daa4989fcf2bb2f05e`。缓存、模型、检查点和图像全部留在`/data/shangguanrz/`，未复制大权重。

主仓`src/pose_control/qwen21_pro`、`qwen21_union`和两个仓级CLI也已部署；已有`src/pose_edit/geometry.py`包含较新的torso实现，保持原样。pilot模型必须从上面的完整冻结根运行，严格签名会拒绝把不同版本依赖混用。

```bash
P=/data/shangguanrz/pic-edit-experiments/qwen21_pro_adapter_v1
B=/data/shangguanrz/pic-edit-experiments/qwen21_union_dataset_adaptation_v1
C="$P/code_task7b_20261018T161055"
PY="$B/env/bin/python"
cd "$C"
"$PY" scripts/run/qwen21_pro.py status --output-root "$P" --name pilot_main200_v4_20261018T161055
"$PY" scripts/train/qwen21_pro.py --help
```

模型加载、训练、精修命令的完整参数见冻结根内`experiments/qwen21_pro_adapter_v1/README.md`。复跑写命令必须换新`--name`；旧run不会覆盖。原始运行证据以`$P/runs/`为准，不能只凭README判断进程是否完成。

## 当前证据

完整回归550passed/9skip，完整模型工程门禁与单/双人coarse/768精修探针通过。六对样本200步主训练已完成：全局MSE为0.15983020→0.15076623，下降5.67%、未过20%效果门槛；global＋区域训练总loss下降24.39%。按用户最新要求已停止消融和后续排队图像，no_dense为0次更新，其余arm未启动。完整样本明细、训练次数与原始证据见 [改造与训练结果报告](report/RESULTS_20261018.zh-CN.md)。正式1536训练和val96/test1024未执行；工程通过不等于效果通过。

## 与其他实验的关系

上游是`qwen21_union_dataset_adaptation_v1`的数据锁与B环境，以及`qwen21_union_migration_v1`的固定官方源码/权重。旧B200步下降17.7868%仍保留失败；新Pro有独立缓存、代码、checkpoint和门禁。部署审计与原说明文件备份保存在`$P/deployments/shared_union_pro_20261018T161055/`。
