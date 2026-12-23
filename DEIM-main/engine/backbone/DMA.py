import torch


class InPlaceSetSlice(torch.autograd.Function):#支持自动求导的原地切片赋值
#把历史特征逐步写进预分配的大张量里，
#同时返回一个到当前为止的前缀视图。这样做避免了每次都重新拼一个历史列表再做 concat。
  @staticmethod
  def forward(ctx, full_tensor, last_slice, x_idx, x_val):
    full_tensor[x_idx] = x_val
    ctx.x_idx = x_idx
    ret = torch.Tensor().to(full_tensor.device)
    ret.set_(full_tensor[:x_idx + 1])
    return ret

  @staticmethod
  def backward(ctx, grad_out):
    if ctx.x_idx == 0:
      return None, None, None, grad_out[ctx.x_idx]
    else:
      return None, grad_out[:ctx.x_idx], None, grad_out[ctx.x_idx]


def apply_inplace_set(x_acc, x_idx, x_val):
  full_tensor, last_slice = x_acc
  new_slice = InPlaceSetSlice.apply(full_tensor, last_slice, x_idx, x_val)
  return full_tensor, new_slice
''' DWAModules 负责管理每个 stage 内的历史特征，并在需要的时候根据 alpha 权重输出加权特征。'''


class DWAModules(torch.nn.Module):

  def __init__(self, n_blocks, dilation=1, period=1):
    super().__init__()
    self.n_blocks = n_blocks
    self.dilation = dilation
    self.period = period
    self.alphas = torch.nn.ModuleList([
      torch.nn.Linear((i + 1 + dilation) // dilation, 1, bias=False)
      if (i + 1) % period == 0 else None
      for i in range(n_blocks)
    ])#初始化时会为每个 block 准备一个 alpha 线性层 只有满足 period 条件的 block 才会真正建立 alpha。
    self.accumulators = None
    self._init_weights()

  def _init_weights(self):
    for module in self.alphas:
      if module is not None:
        module.weight.data.zero_()
        module.weight.data[0, -1] = 1.#只有最后一项权重为 1，其他为 0，
        #这样初始状态下 DWA 的输出就是当前输入本身，等价于没有 DWA。训练过程中 alpha 会逐渐学习到合适的权重分布。

  def init_accumulators(self, x):#先按 dilation 把历史缓存分成若干组，
    #每组负责存储和当前 block 落在同一 dilation 组的历史特征。每个组内的张量大小和输入 x 一样，第一维是该组需要缓存的历史数量。
    x_accs = []
    for i in range(self.dilation):
      current_group_size = (self.n_blocks + 1) // self.dilation
      if i < (self.n_blocks + 1) % self.dilation:
        current_group_size += 1
      x_accs.append((
        torch.zeros((current_group_size, *x.shape), device=x.device, dtype=x.dtype),
        None,
      ))
    x_accs[0] = apply_inplace_set(x_accs[0], 0, x)
    self.accumulators = x_accs

  def forward(self, x, block_idx):
    assert self.accumulators is not None, '`init_accumulators(x)` needs to be called first'
    expected_shape = tuple(self.accumulators[0][0].shape[1:])
    if tuple(x.shape) != expected_shape:
      raise ValueError(
        f'DWA history shape mismatch: expected {expected_shape}, got {tuple(x.shape)}. '
        'History inputs must be spatially aligned before entering DWAModules.'
      )
    self.accumulators[(block_idx + 1) % self.dilation] = apply_inplace_set(
      self.accumulators[(block_idx + 1) % self.dilation],
      (block_idx + 1) // self.dilation,
      x,
    )
    '''
当 dilation > 1 时，就不是“所有历史都参与”，而是只取和当前 block 落在同一个 dilation 组里的历史。
分组规则是：
组号是 (i+1) % d，组内位置是 ⌊(i+1)/d⌋。
这意味着 DMA 可以把长历史稀疏化成多条子序列，而不是让每个 block 都和全历史全连接。'''
    if (block_idx + 1) % self.period == 0:
      x = torch.tensordot(
        self.alphas[block_idx].weight.view(-1),
        self.accumulators[(block_idx + 1) % self.dilation][1],
        dims=1,
      )
    return x
class DWAModules_samply(torch.nn.Module):#无膨胀周期操作的版本，主要用于 ablation 对照实验，验证 dilation/period 设计的有效性。它的结构和 DWAModules 基本一样，只是 forward 时不区分 block_idx，直接把所有历史都送进 alpha 做加权输出。

  def __init__(self, n_blocks, dilation=1, period=1):
    super().__init__()
    self.n_blocks = n_blocks
    self.dilation = dilation
    self.period = period
    self.alphas = torch.nn.ModuleList([
      torch.nn.Linear((i + 1 + dilation) // dilation, 1, bias=False)
      if (i + 1) % period == 0 else None
      for i in range(n_blocks)
    ])#初始化时会为每个 block 准备一个 alpha 线性层 只有满足 period 条件的 block 才会真正建立 alpha。
    self.accumulators = None
    self._init_weights()

  def _init_weights(self):
    for module in self.alphas:
      if module is not None:
        module.weight.data.zero_()
        module.weight.data[0, -1] = 1.#只有最后一项权重为 1，其他为 0，
        #这样初始状态下 DWA 的输出就是当前输入本身，等价于没有 DWA。训练过程中 alpha 会逐渐学习到合适的权重分布。

  def init_accumulators(self, x):#先按 dilation 把历史缓存分成若干组，
    #每组负责存储和当前 block 落在同一 dilation 组的历史特征。每个组内的张量大小和输入 x 一样，第一维是该组需要缓存的历史数量。
    x_accs = []
    for i in range(self.dilation):
      current_group_size = (self.n_blocks + 1) // self.dilation
      if i < (self.n_blocks + 1) % self.dilation:
        current_group_size += 1
      x_accs.append((
        torch.zeros((current_group_size, *x.shape), device=x.device, dtype=x.dtype),
        None,
      ))
    x_accs[0] = apply_inplace_set(x_accs[0], 0, x)
    self.accumulators = x_accs

  def forward(self, x, block_idx):
    assert self.accumulators is not None, '`init_accumulators(x)` needs to be called first'
    expected_shape = tuple(self.accumulators[0][0].shape[1:])
    if tuple(x.shape) != expected_shape:
      raise ValueError(
        f'DWA history shape mismatch: expected {expected_shape}, got {tuple(x.shape)}. '
        'History inputs must be spatially aligned before entering DWAModules.'
      )
    self.accumulators[(block_idx + 1) % self.dilation] = apply_inplace_set(
      self.accumulators[(block_idx + 1) % self.dilation],
      (block_idx + 1) // self.dilation,
      x,
    )
    '''
当 dilation > 1 时，就不是“所有历史都参与”，而是只取和当前 block 落在同一个 dilation 组里的历史。
分组规则是：
组号是 (i+1) % d，组内位置是 ⌊(i+1)/d⌋。
这意味着 DMA 可以把长历史稀疏化成多条子序列，而不是让每个 block 都和全历史全连接。'''
    if (block_idx + 1) % self.period == 0:
      x = torch.tensordot(
        self.alphas[block_idx].weight.view(-1),
        self.accumulators[(block_idx + 1) % self.dilation][1],
        dims=1,
      )
    return x
'''
class DenseBlocks(nn.Module):
#把当前 stage 里的 block 数、dilation、period、history_detach 传给 DWAModules
    def __init__(
        self,
        block,
        ch_in,
        ch_out,
        count,
        stage_num,
        act='relu',
        variant='b',
        dense_fusion_mode='progressive_growth',
        dense_max_history=2,
        dense_min_history=1,
        dense_reduce_ratio=8,
        dense_growth_rate=32,
        dense_dwa_dilation=1,
        dense_dwa_period=1,
        dense_gate_init=0.0,
        dense_history_detach=False,
    ):
        super().__init__()

        if dense_fusion_mode not in {'progressive_growth', 'explicit_memory'}:
            raise ValueError(f'当前仅支持 progressive_growth/explicit_memory, 收到 {dense_fusion_mode}')

        self.blocks = nn.ModuleList()
        self.history_detach = dense_history_detach
        self.max_history = int(dense_max_history)
        self.min_history = max(0, int(dense_min_history))
        self.dwa_dilation = max(1, int(dense_dwa_dilation))
        self.dwa_period = max(1, int(dense_dwa_period))
        stage_out_channels = ch_out * block.expansion

        first_block_stride = 2 if stage_num != 2 else 1
        if first_block_stride == 2:
            if variant == 'd':
                self.stage_input_adapter = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(ch_in, stage_out_channels, 1, 1, act=act)),
                ]))
            else:
                self.stage_input_adapter = ConvNormLayer(
                    ch_in,
                    stage_out_channels,
                    1,
                    2,
                    act=act,
                )
        elif ch_in != stage_out_channels:
            self.stage_input_adapter = ConvNormLayer(ch_in, stage_out_channels, 1, 1, act=act)
        else:
            self.stage_input_adapter = nn.Identity()
        self.dwa_module = DenseStageDMA(
            n_blocks=count,
            dilation=self.dwa_dilation,
            period=self.dwa_period,
            history_detach=self.history_detach,
        )

        for i in range(count):
            block_input_channels = ch_in
            stride = 2 if i == 0 and stage_num != 2 else 1
            shortcut = False if i == 0 else True
            self.blocks.append(
                block(
                    block_input_channels,
                    ch_out,
                    stride=stride,
                    shortcut=shortcut,
                    variant=variant,
                    act=act,
                )
            )
            ch_in = stage_out_channels

    def _maybe_detach(self, x):
        return x.detach() if self.history_detach else x
#在 forward 时把当前 block 的输出交给 DWA 处理。它不负责卷积，
# 不负责下采样，不负责通道转换，只负责“历史管理 + 历史加权输出”
    def forward(self, x):
        out = x
        self.dwa_module.init_accumulators(self._maybe_detach(self.stage_input_adapter(x)))
        for idx, block in enumerate(self.blocks):
            out = block(out)#第一部分是标准 ResNet block 串
            out = self.dwa_module(out, idx)#第二部分是一个 DMA 包装器，
            #它根据 block idx 来决定是否启用历史融合，以及融合多少历史
        return out
        '''
'''
每一层接受历史信息做空间维度适配 在 stage 入口做一次，然后依赖 ResNet stage 内尺寸恒定这个结构事实
单个 stage 的 forward 数据流是这样的：
先令当前主流特征为 out = x。
然后把 stage_input_adapter(x) 写进 DWA 的历史缓存，作为历史第 0 项。
接着对每个 block 依次执行：
先做一次标准残差块计算，得到新的 block 输出。
再把这个输出送进 DWA。
如果当前 block 触发了 DMA 替换条件，就用 DMA 的加权结果覆盖当前 out；否则保留原始 block 输出。
最后，下一层 block 接收到的就是这个更新后的 out。
'''