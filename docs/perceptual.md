# 感知损失版：让训练多关心画面质感

`launch/train/perceptual.sh` 对应第四个训练版本中的感知损失方案。它保留基础 latent loss 和一模一样的代理到 RGB 生成架构，只在训练时增加两种 RGB 图像比较；推理时不加载感知网络，也不增加前向次数。

总损失为：

```text
L = L_latent + 0.1 × (L_LPIPS + L_gradient)
```

- **latent loss**：在 Wan latent 空间比较生成结果和真实视频，学习主要画面内容与运动。
- **LPIPS**：比较 VGG 感知特征，更关注纹理、形状和整体视觉相似度，不只逐像素对齐。
- **gradient loss**：比较横向和纵向相邻像素的变化，帮助模型学习边缘和局部明暗变化。

训练每条视频抽取最多 4 张真实非首帧做图像损失；VAE 与 LPIPS 特征网络冻结，但梯度会从图像损失传回 LoRA。因果 VAE 解码按时间块重计算，以降低视频反向传播占用的显存。VGG16 权重由 `launch/download/download.sh` 的 `DOWNLOAD_LPIPS=true` 从国内镜像下载并校验。

这个方案借鉴了 [RenderFlow 论文](https://arxiv.org/abs/2601.06928)提及的 LPIPS 与梯度损失方向。论文没有公布完整代码，也没有规定本仓库使用的权重和差分算子；这里的 `lambda=0.1`、VGG 特征以及有符号差分 L1 是本项目的实验选择，并非 RenderFlow 官方配置。

完整训练公式和实现细节见 [bridge 文档](bridge.md)。
