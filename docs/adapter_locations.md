# Adapter 插入位置梳理（SAM-Adapter-PyTorch）

本文档梳理该仓库中与“Adapter”机制相关的真实插入点（参数、结构、训练、保存）。

## 1) 结构插入点：`ImageEncoderViT` 内部的 `prompt_generator`

- 在 `ImageEncoderViT.__init__` 中固定设置 `self.adaptor = 'adaptor'`，并构建 `PromptGenerator`。这一步是适配器结构注册入口。
- 在 `ImageEncoderViT.forward` 中，先从输入图像提取：
  - `embedding_feature`（来自 token embedding）
  - `handcrafted_feature`（来自 FFT 高频分量）
  - 再由 `PromptGenerator.get_prompt` 生成每一层 prompt。
- 随后在每个 Transformer block 前执行：`x = prompt[i] + x`，实现“逐层注入”。

结论：Adapter 的核心注入发生在 **图像编码器每一层 ViT block 前**。

## 2) Adapter 子模块本体：`PromptGenerator`

`PromptGenerator` 内包含轻量可训练模块：

- `embedding_generator`: 将主干 embedding 降维；
- `prompt_generator` (`PatchEmbed2`): 将 handcrafted 输入编码成 prompt token；
- `lightweight_mlp_i`（每层一个）: 融合 handcrafted + embedding 两路特征；
- `shared_mlp`: 将融合后的低维 token 升维回 encoder 维度。

生成的 `prompts[i]` 与主干特征按层相加，因此 adapter 的参数主要集中在这些 MLP 与 prompt 生成器中。

## 3) 训练插入点：冻结主干，仅训练 Adapter 分支

在 `train.py` 中有显式参数冻结逻辑：

- 凡是参数名包含 `image_encoder` 但不包含 `prompt_generator` 的都被冻结（`requires_grad_(False)`）。

这意味着训练时主要更新：

- `image_encoder.prompt_generator.*`（adapter 相关参数）
- 以及编码器外的解码头/其他未冻结模块。

## 4) 配置入口：`configs/*.yaml` 的 `encoder_mode` 下 `adaptor: adaptor`

多个配置文件中，`encoder_mode` 均声明了 `adaptor: adaptor`。该字段与 `ImageEncoderViT` 中 adapter 相关开关语义对应，用于配置层面的启用与标识。

## 5) 保存策略相关位置

- 当前默认 `sam` 路径会保存整模型 `state_dict`。
- 对于部分 `evp` 路径，代码体现了可仅导出 `prompt_generator` + `decode_head` 的策略，说明仓库设计上把 prompt/adaptor 分支视为独立可迁移增量。

---

## 一句话总结

这个仓库里 Adapter 并不是单独替换 ViT block 的“瓶颈层”，而是以 `PromptGenerator` 形式在 `ImageEncoderViT` 的每个 block 前进行按层加和注入；训练时通过冻结非 `prompt_generator` 的 encoder 参数来实现参数高效微调。
