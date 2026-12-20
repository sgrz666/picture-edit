# Face-ID V2 上游源码

[静态 Adapter](../../src/pose_control/faceid_v2/adapter.py) 使用三个项目的 PyTorch 代码。源码按 [Apache 2.0](LICENSE) 保留，模型与人脸数据不随仓库分发。上游仓库均未在本次固定的根目录中提供 NOTICE。

- [IP-Adapter 62e4af9](https://github.com/tencent-ailab/IP-Adapter/tree/62e4af9d0c1ac7d5f8dd386a0ccf2211346af1a2/ip_adapter) 的 `ip_adapter_faceid.py` 与 `resampler.py` 提供 `ProjPlusModel`、`FacePerceiverResampler`、`PerceiverAttention` 和前馈网络。合并到 `ip_face.py`，去掉 SD 和 CLIP 的导入，长度变量改名。调用方将第二路输入改成 49×512 的 GlintR100 局部特征，打开 shortcut。
- [PuLID 1aa2fc7](https://github.com/ToTheBeginning/PuLID/blob/1aa2fc7df4bf51080df39f355f9abdc1cbfefbaa/pulid/encoders_transformer.py) 的 `PerceiverAttentionCA` 和张量重排函数保留在 `pulid.py`。V2 用目标脸区坐标生成 Query，K/V 只来自源脸。
- [InfiniteYou aaa6ea5](https://github.com/bytedance/InfiniteYou/blob/aaa6ea5f75ba2ff58b9025fa7df45e4a139ed717/pipelines/pipeline_flux_infusenet.py#L508-L514) 的区间条件提取为 `schedule.keep_step`，仅保留单路起止步控制，加上范围检查。没有引入接收去噪 latent 的 FLUX ControlNet。

将这三个指定版本的仓库分别放在同一父目录下，子目录名为 `IP-Adapter`、`PuLID`、`InfiniteYou`。在本仓根目录把 `PYTHONPATH` 设为根目录，运行 `python experiments/单人面部身份V2静态注入微调-20261219/scripts/check_upstream.py 上游父目录`。脚本先验证原始 Git blob，再逐项比较 IP-Adapter 和 PuLID 的前向输出、输入及参数梯度。单路区间另用 40 个步骤的预期值测试。Windows 复核时须保留上游 LF 换行。
