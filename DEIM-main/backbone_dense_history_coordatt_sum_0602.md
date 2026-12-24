# Dense Backbone / History / CoordAtt 对话总结

## 1. 最有价值的结论

### 1.1 原始 history 方案的核心问题

最早的 dense/history 方案，本质上是把整阶段的高维特征压到 `growth_channels` 这一类低维 summary，再把这个 summary 当成“历史”继续传递。这个设计的主要问题不是“能不能跑”，而是语义过于粗糙：

- 原始大通道特征里保留了丰富的空间与通道结构信息。
- 压到低维 summary 之后，历史分支只剩一种被强压缩的统计表示。
- 后续模块读到的并不是“过去的原始特征”，而是“过去特征的摘要”，这会让 history 更像一个弱提示，而不是一个真正可复用的记忆分支。

结论：如果目标是做可解释、可复用、真正参与后续表达建模的 history/memory，这种“全量特征先压成低维摘要”的路径不太合适。

### 1.2 语义边界比张量形状更重要

对话里反复澄清了一个关键点：

- “主干处理全部通道，memory 分支只处理部分通道”
- 和
- “主干先处理完，再把一部分输出拿去替换/改写 memory”

这两者即使最后张量形状一致，语义也不同。

真正的语义差异发生在模块接口层：

- 如果一开始就把某部分通道切出去旁路，这部分信息没有经过主干块，它代表的是“绕过 trunk 的旧特征”。
- 如果先让全部通道经过 trunk，再从 trunk 输出里抽一部分做 memory，那 memory 代表的是“已经被 trunk 改写过的新特征”。

结论：后面如果重新启用 history，必须先固定接口语义，再写实现。否则代码即使能跑，也不是用户原本要验证的机制。

### 1.3 做实验时要先回到最小扰动版本

在 history 语义还没有完全定稳之前，先把实验目标收缩到最基本的问题更合理：

- 先验证“只给 trunk 加一个轻量注意力/出口融合”，会不会明显伤害 backbone。
- 不要在同一轮实验里同时改 history、评分、写回、入口切分、出口融合、跨阶段堆叠方式。

这个判断直接推动了后续把 `DenseParallelMemoryBlock` 临时简化成以 trunk 为主的 baseline。

### 1.4 CoordAtt 最关键的经验结论

最重要的结论之一是：

如果把 CoordAtt 写成纯乘法形式：

```python
out = identity * a_w * a_h
```

并且它是接在残差块输出之后使用，那么它会破坏原本残差块的“恒等保底”性质。

原因是：

- 原始残差块的输出近似是 `m = x + F(x)`。
- 纯乘法门控后变成 `m * g`。
- 一旦 `g` 在初期整体偏小，整条主干特征幅值会被连续压缩。
- 当这种门控作用于多个 stage、多层 block 时，特征分布会系统性收缩，检测头很容易在早期几乎打不出有效框。

这也是“加 CoordAtt 后 epoch 1 指标几乎全 0”的最可信解释之一。


### 1.5 残差门控比纯乘法更安全

用户后来把 CoordAtt 改成：

```python
out = identity + (identity * a_w * a_h)
```

这个版本已经属于残差门控思路，明显比纯乘法更安全，因为它保留了未经门控破坏的主路径。

但它仍然不是“最接近原函数”的形式。原因是：

- 它不是严格的初始化恒等映射。
- 当 `a_w * a_h` 初始均值大于 0 时，输出会偏向 `identity` 的放大版，而不是原样通过，训练结果显示map有下降比不上原始未加CoordAtt的骨干，原因未知。
- 这能解释“现在能训练，但前几轮上升偏慢”的现象：它虽然不再塌，但仍然在初始阶段改变了特征统计。

### 1.6 最接近原函数的改法

如果目标是“尽量不破坏原 backbone 的初始行为，只让注意力在训练中逐步学出来”，最推荐的形式是：

```python
y = m + alpha * (m * g)
```

其中：

- `m` 是原残差块输出。
- `g` 是注意力门控。
- `alpha` 是可学习标量或逐通道系数。
- `alpha` 初始化为 0。

这样在训练开始时：

```python
y = m
```

即与原函数完全一致。之后模型再自己决定要不要逐步放大注意力分支的作用。

如果还希望门控可以既增强也抑制，可以再用零中心形式：

```python
y = m + alpha * m * (2g - 1)
```

其中 `alpha = 0` 初始化同样可以保证初始等价于原函数。

## 2. 当前代码状态

### 2.1 当前真正参与导入的 backbone 文件

当前训练路径中，backbone 的导入锚点是 [engine/backbone/__init__.py](engine/backbone/__init__.py)。该文件导入的是 [engine/backbone/PResNet_dense.py](engine/backbone/PResNet_dense.py)，因此近期讨论和实验的主战场实际上是这个文件。

结论：不要默认当前训练一定使用 [engine/backbone/presnet.py](engine/backbone/presnet.py)。这个文件在后期并没有再次完整同步验证，存在“历史上改过、但当前不一定是运行入口”的风险。

### 2.2 PResNet_dense.py 的近期有效状态

对话后段的有效代码状态可以概括为：

- `DenseParallelMemoryBlock` 被临时收缩为“先跑主干，再做轻量注意力”的 baseline。
- `self.main_block` 仍然承担主干残差块计算。
- `self.exit_attn = CoordAtt(...)` 被挂在主干输出之后。
- 最近一次确认时，`forward` 返回的是注意力调制后的 `fused`。

这意味着当前验证重点已经不是 history 写回机制，而是“主干后插一个 CoordAtt 是否稳定”。

### 2.3 历史设计清理情况

这轮对话里已经做过的重要清理包括：

- 删除或停用旧 DMA/DWA 风格遗留逻辑。
- 去掉 `anchor` 相关写法。
- 去掉 `stage_input_adapter` 相关路径。
- 去掉 `slot_bias`。
- 去掉 `dense_dwa_dilation`、`dense_dwa_period` 等旧配置项。
- 把一部分历史残留逻辑与当前运行时逻辑做了注释区分。

结论：代码已经从“多套机制混在一起”明显收缩到“保留较清楚的主路径 + 若干历史残留注释”的状态。

## 3. 实验与验证中最值得保留的信息

### 3.1 做过的有效验证

已完成过的有效验证包括：

- `PResNet_dense.py` 的静态正确性检查。
- `DenseParallelMemoryBlock` 的局部前向 shape 检查。
- `PResNet_dense` 整体 backbone 的 isolated forward smoke test。

当时得到的 backbone 输出特征形状是：

- `(1, 256, 160, 160)`
- `(1, 512, 80, 80)`
- `(1, 1024, 40, 40)`
- `(1, 2048, 20, 20)`

这说明至少在结构层面，当前骨干网络能正常闭合前向。

### 3.2 配置层面的关键混杂因素

后面分析训练异常时，发现了一个非常重要的实验混杂：

生成的配置文件 [configs/deim_rtdetrv2/deim_r50vd_coordatt_exitfuse_stage4.yml](configs/deim_rtdetrv2/deim_r50vd_coordatt_exitfuse_stage4.yml) 虽然文件名叫 `stage4`，但内容实际是：

- `dense_stages: [2, 3, 4, 5]`
- `pretrained: False`
- `freeze_norm: True`

这意味着那一轮实验并不是“只在 stage4 做最小扰动”，而是：

- 多 stage 同时改动
- 没有预训练初始化
- BN 还是冻结的

结论：那轮结果不能简单归因于“CoordAtt 本身好不好”，因为实验设置本身已经偏激进。

### 3.3 指标现象的解释

对话里有一个很关键的实证对比：

- 不加 CoordAtt 的 epoch 1，`coco_eval_bbox` 大约还有 `0.00195` 级别。
- 加入早期纯乘法 CoordAtt 的那版训练后，bbox / segm 基本全 0，`best_stat` 里 `coco_eval_bbox` 也是 0。

最合理的解释不是“代码报错”或者“shape 错了”，而是：

- 纯乘法 CoordAtt 让主干特征分布明显衰减。
- 同时这个门控又被应用在多个 stage。
- 还叠加了无预训练和冻结 norm 这些不利条件。
- 最终造成检测头在早期几乎无法产生有效预测。

### 3.4 现在为什么能训练但起步慢

最新的残差门控版本已经能训练，说明“主路径保留”这一修正方向是对的。

但前几轮抬升偏慢，也完全合理，因为当前形式：

```python
out = identity + identity * g
```

依然不是严格 identity init。它更接近“在原输出上额外叠一份正向门控项”，所以初始分布仍然被改动了，只是比纯乘法温和很多。

## 4. 设计层面的长期建议

### 4.1 如果继续验证注意力，不要和 history 绑在一起

建议把问题拆开：

1. 先验证 trunk 后插注意力是否稳定。
2. 再验证出口融合是否带来净收益。
3. 最后再把 history/memory 重新接回来。

如果三个改动同时上，实验几乎无法归因。

### 4.2 如果继续验证注意力，推荐更稳的起点

建议优先试下面这组更干净的 baseline：

1. 只改一个 stage，最好是真正的 stage4-only。
2. 尽量使用预训练权重。
3. 重新评估 `freeze_norm=True` 是否适合新插入的注意力模块。
4. 把注意力写成 zero-init residual gate，而不是直接乘法或固定正残差叠加，初始化全为0可能存在支路死掉的问题。

### 4.3 如果重新回到 history 方向，建议保留的原则

如果之后重新回到 dense/history 方案，最值得保留的原则有三条：

1. 不要再把整阶段原始特征先压成低维 summary 再充当 history。
2. 先确定语义边界，再决定是旁路旧特征还是重用 trunk 新特征。
3. 先做最小可解释版本，再逐步叠加评分、写回、跨层积累等复杂机制。

## 5. 当前最值得注意的未完成事项

### 5.1 仍未彻底完成的事项

以下事项在对话结束时仍然属于“待最终定稿”：

- 当前配置文件名与实际内容不一致，`stage4` 名称和 all-stage 内容存在偏差。
- [engine/backbone/presnet.py](engine/backbone/presnet.py) 并未在最后一轮里再次完整同步验证。
- 还没有针对“用户最新 residual-gated CoordAtt 代码”做一轮严格对照的端到端训练归因。没有验证为什么在主干加入坐标注意力模型效果为什么下降

### 5.2 下一步最自然的执行顺序

建议后续按下面顺序推进：

1. 先把 baseline 配置收缩成真正的单变量实验。
2. 再解释 CoordAtt 采用当前残差叠加，为什么效果不好。
3. 最后再回到 history 融合打分机制本身。

## 6. 关键文件索引

- 运行导入锚点：[engine/backbone/__init__.py](engine/backbone/__init__.py)
- 当前主要 backbone 实现：[engine/backbone/PResNet_dense.py](engine/backbone/PResNet_dense.py)
- 另一个历史 backbone 文件：[engine/backbone/presnet.py](engine/backbone/presnet.py)
- 当前讨论到的配置文件：[configs/deim_rtdetrv2/deim_r50vd_coordatt_exitfuse_stage4.yml](configs/deim_rtdetrv2/deim_r50vd_coordatt_exitfuse_stage4.yml)

## 7. 一句话结论

这轮对话最重要的沉淀是：先把语义讲清楚，再做最小扰动验证；对于 trunk 后注意力，纯乘法门控风险很高，残差注意力效果不好，未验证拼接之后坐标注意力是否有用，还未找出合适的历史融合方案。