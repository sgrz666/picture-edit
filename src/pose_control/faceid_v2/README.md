# 单人静态身份注入

`StaticFaceID` 只接受一人的源脸全局特征 [1,512]、局部特征 [1,49,512]、目标脸软掩码 [1,H×W] 和目标 token 网格。输入不含 Qwen 的 Hidden、Query、去噪 latent 或其统计量。沿用仓内目标人脸可见区域，将有效格点归一化后编码成 10 维位置特征。位置 Query 读取 16 个 512 维身份 token。各层独立使用 4096→64→4096 的低秩头，最后一层投影的初值为零。

`StaticWriter` 给干净的 Qwen 2.1 第 3、7、11、15、19、23、27、31 层注意力输出注册加法 Hook。训练用 `model.enable_gradient_checkpointing(gradient_checkpointing_func=writer.checkpoint)`，从而在离开绑定上下文后仍可重算。按实际联合序列的目标索引写入，不能把条件图的 token 索引混进来。对未训练头只验证零扰动，非零头另测轨迹独立性。掩码外直接写入为零，后续层仍可能把变化传播到脸外。

在仓库根目录运行 `python -m pytest tests/test_faceid_v2_static.py tests/test_faceid_v2_sft.py -q`。测试使用小型随机 Qwen、模拟解码器和识别器。完整权重验证和训练见[单人实验](../../../experiments/单人面部身份V2静态注入微调-20261219/README.md)，上游来源见[源码清单](../../../third_party/faceid_v2/README.md)。
