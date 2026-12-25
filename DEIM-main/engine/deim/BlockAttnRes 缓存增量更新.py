from dataclasses import dataclass, field
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

#每次增长历史块，只处理新增块，单步成本接近常数或与新增数成正比。
@dataclass
class BlockStageCache:
    """缓存块级跨块表示与批量注意力得分，便于部署阶段复用。"""

    cross_block_values: torch.Tensor
    source_shape: tuple[int, int, int, int]
    residual_scores: torch.Tensor | None = None
    source_signature: tuple | None = None
    target_hw: tuple[int, int] | None = None
    base_signature: tuple | None = None
    completed_count: int = 0
    completed_signatures: tuple = field(default_factory=tuple)


@dataclass
class PipelineBlockCache:
    """模拟跨阶段缓存，仅保存已接收块的增量表示。"""

    stage_blocks: dict[int, list[torch.Tensor]] = field(default_factory=dict)

class RMSNorm(nn.Module):
    """RMSNorm模块，用于注意力键的归一化"""
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))  # 可学习缩放因子

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x / rms


class BlockAttnRes(nn.Module):
    """面向视觉骨干残差块的 Block Attention Residual 核心模块。"""

    def __init__(
        self,
        channels: int,
        num_layers: int,
        block_size: int,
        auto_spatial_align: bool = True,
        strict_spatial_check: bool = False,
        use_pos_embed: bool = True,
        pe_temperature: float = 10000.0,
        score_reduction: int = 4,
        performance_mode: bool = False,
        profile_interval: int = 50,
        profile_sync_cuda: bool = False,
        profile_tag: str | None = None,
    ):
        """
        Args:
            channels: 特征通道数
            num_layers: 参与 BlockAttnRes 的残差块数量
            block_size: 每个块包含的残差块数
            auto_spatial_align: 是否自动将不同历史块对齐到目标空间尺寸
            strict_spatial_check: 若为 True，遇到空间尺寸不一致时直接报错
            use_pos_embed: 是否在注意力打分时加入显式 2D sin-cos 位置编码
            pe_temperature: 2D sin-cos 位置编码的频率基数
            score_reduction: 注意力打分通道压缩比，>1 可显著减少 einsum 开销
            performance_mode: 训练期性能模式，启用后周期打印各阶段耗时占比
            profile_interval: 性能日志打印间隔（按 forward 次数）
            profile_sync_cuda: 计时前后是否做 CUDA 同步（更准但更慢）
            profile_tag: 性能日志标签（如 stage0），用于区分不同模块实例
        """
        super().__init__()
        if num_layers <= 0:
            raise ValueError("num_layers 必须大于 0")
        if block_size <= 0:
            raise ValueError("block_size 必须大于 0")

        self.channels = channels
        self.num_layers = num_layers
        self.block_size = block_size
        self.num_blocks = (num_layers + block_size - 1) // block_size  # 向上取整
        self.auto_spatial_align = auto_spatial_align
        self.strict_spatial_check = strict_spatial_check
        self.use_pos_embed = use_pos_embed
        self.pe_temperature = pe_temperature
        self.score_reduction = max(1, int(score_reduction))
        self.score_dim = max(1, (channels + self.score_reduction - 1) // self.score_reduction)
        self.performance_mode = bool(performance_mode)
        self.profile_interval = max(1, int(profile_interval))
        self.profile_sync_cuda = bool(profile_sync_cuda)
        self.profile_tag = profile_tag or "default"
        
        # 为每个残差块分配一个可学习伪查询向量 w_l
        self.residual_pseudo_queries = nn.Parameter(torch.zeros(num_layers, channels))
        
        # 打分分支可选通道压缩：使用无参数通道抽样，避免引入高成本线性投影。
        self.query_proj = None
        self.key_proj = None

        # RMSNorm用于键的归一化（作用于打分分支维度）
        self.key_norm = RMSNorm(self.score_dim)

        # 系统级缓存：块内批量跨块注意力得分 + 跨阶段块表示缓存
        self.block_stage_cache: dict[int, BlockStageCache] = {}
        self.pipeline_cache = PipelineBlockCache()
        self._pos_embed_cache: dict[tuple[int, int, str, str], torch.Tensor] = {}
        self._score_pos_embed_cache: dict[tuple[int, int, str, str], torch.Tensor] = {}
        self._profile_stats = {
            "forward_total": 0.0,
            "prepare_cache": 0.0,
            "partial_prepare": 0.0,
            "combine": 0.0,
            "build_values": 0.0,
            "score_einsum": 0.0,
            "align_pool": 0.0,
            "align_interp": 0.0,
        }
        self._profile_steps = 0

    def _profile_now(self) -> float:
        if self.profile_sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    def _profile_start(self) -> float | None:
        if not self.performance_mode:
            return None
        return self._profile_now()

    def _profile_add(self, key: str, start: float | None) -> None:
        if start is None:
            return
        self._profile_stats[key] += self._profile_now() - start

    def _profile_report_if_needed(self) -> None:
        if not self.performance_mode:
            return
        if self._profile_steps <= 0 or self._profile_steps % self.profile_interval != 0:
            return

        total = self._profile_stats["forward_total"]
        if total <= 0:
            return

        def _fmt(k: str) -> str:
            v = self._profile_stats.get(k, 0.0)
            pct = 100.0 * v / total
            ms = 1000.0 * v / self._profile_steps
            return f"{k}: {pct:5.1f}% ({ms:.3f} ms/iter)"

        msg = " | ".join([
            _fmt("prepare_cache"),
            _fmt("combine"),
            _fmt("partial_prepare"),
            _fmt("build_values"),
            _fmt("score_einsum"),
            _fmt("align_pool"),
            _fmt("align_interp"),
        ])
        print(f"[BlockAttnRes Profile::{self.profile_tag}] steps={self._profile_steps} | {msg}", flush=True)

    def _get_block_info(self, layer_idx: int) -> tuple[int, int]:
        """根据层索引获取所属块编号和块内索引"""
        block_idx = layer_idx // self.block_size
        intra_block_idx = layer_idx % self.block_size
        return block_idx, intra_block_idx

    def _get_block_bounds(self, block_idx: int) -> tuple[int, int]:
        """返回块在全局层索引上的左右边界。"""
        block_start = block_idx * self.block_size
        block_end = min(block_start + self.block_size, self.num_layers)
        return block_start, block_end

    def _get_query(self, layer_idx: int) -> torch.Tensor:
        query = self.residual_pseudo_queries[layer_idx]
        if self.score_reduction > 1:
            query = query[..., ::self.score_reduction]
        return query

    def _score_cache_key(self, target_hw: tuple[int, int], device: torch.device, dtype: torch.dtype) -> tuple[int, int, str, str]:
        target_h, target_w = target_hw
        return (target_h, target_w, str(device), str(dtype))

    def _project_for_score(self, x: torch.Tensor) -> torch.Tensor:
        """将 key/value 的打分分支降到低维通道，减少注意力打分计算量。"""
        if self.score_reduction <= 1:
            return x
        return x[..., ::self.score_reduction]

    def _flatten_feature_map(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
        """将 [B, C, H, W] 展平为 [B, HW, C] 以便统一做注意力计算。"""
        if x.dim() != 4:
            raise ValueError(f"BlockAttnRes 仅支持 4D 视觉特征图，收到形状 {tuple(x.shape)}")
        batch_size, channels, height, width = x.shape
        if channels != self.channels:
            raise ValueError(f"通道数不匹配，期望 {self.channels}，收到 {channels}")
        return x.flatten(2).transpose(1, 2), (batch_size, channels, height, width)

    def _restore_feature_map(self, x: torch.Tensor, shape: tuple[int, int, int, int]) -> torch.Tensor:
        batch_size, channels, height, width = shape
        return x.transpose(1, 2).unflatten(2, (height, width))

    def _check_spatial_shape(self, shape: tuple[int, int, int, int], other_shape: tuple[int, int, int, int]) -> None:
        if shape != other_shape:
            raise ValueError(f"候选源空间形状不一致: {shape} vs {other_shape}")

    @staticmethod
    def build_2d_sincos_position_embedding(
        w: int,
        h: int,
        embed_dim: int,
        temperature: float = 10000.0,
    ) -> torch.Tensor:
        """生成 2D sin-cos 位置编码，形状 [1, h*w, embed_dim]。"""
        if embed_dim % 4 != 0:
            raise ValueError("channels 必须能被 4 整除，才能使用 2D sin-cos 位置编码")

        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')

        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1.0 / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]
        return torch.cat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

    def _get_pos_embed(self, target_hw: tuple[int, int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """按目标尺寸获取/缓存位置编码。"""
        cache_key = self._score_cache_key(target_hw, device, dtype)
        cached = self._pos_embed_cache.get(cache_key)
        if cached is not None:
            return cached

        target_h, target_w = target_hw

        pos = self.build_2d_sincos_position_embedding(
            w=target_w,
            h=target_h,
            embed_dim=self.channels,
            temperature=self.pe_temperature,
        ).to(device=device, dtype=dtype)
        self._pos_embed_cache[cache_key] = pos
        return pos

    def _get_score_pos_embed(self, target_hw: tuple[int, int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """按打分维度获取/缓存位置编码，避免先加全通道 PE 再裁剪。"""
        cache_key = self._score_cache_key(target_hw, device, dtype)
        cached = self._score_pos_embed_cache.get(cache_key)
        if cached is not None:
            return cached

        pos = self._get_pos_embed(target_hw, device, dtype)
        if self.score_reduction > 1:
            pos = pos[..., ::self.score_reduction]
        self._score_pos_embed_cache[cache_key] = pos
        return pos

    def _add_pos_embed_to_sequence(
        self,
        x: torch.Tensor,
        target_hw: tuple[int, int],
    ) -> torch.Tensor:
        """给序列特征加显式位置编码。

        支持 [S, B, T, C] 或 [B, T, C]。
        """
        if not self.use_pos_embed:
            return x

        if x.dim() == 4:
            pos = self._get_pos_embed(target_hw, x.device, x.dtype).unsqueeze(0)
            return x + pos
        if x.dim() == 3:
            pos = self._get_pos_embed(target_hw, x.device, x.dtype)
            return x + pos
        raise ValueError(f"不支持的位置编码输入维度: {x.dim()}")

    def _add_pos_embed_to_score_sequence(
        self,
        x: torch.Tensor,
        target_hw: tuple[int, int],
    ) -> torch.Tensor:
        """给打分分支加位置编码，使用 score_dim 版本减少无效计算。"""
        if not self.use_pos_embed:
            return x

        if x.dim() == 4:
            pos = self._get_score_pos_embed(target_hw, x.device, x.dtype).unsqueeze(0)
            return x + pos
        if x.dim() == 3:
            pos = self._get_score_pos_embed(target_hw, x.device, x.dtype)
            return x + pos
        raise ValueError(f"不支持的位置编码输入维度: {x.dim()}")

    def _align_feature_map(
        self,
        x: torch.Tensor,
        target_hw: tuple[int, int],
    ) -> torch.Tensor:
        """将输入特征图对齐到目标空间尺寸。"""
        target_h, target_w = target_hw
        _, _, h, w = x.shape
        if (h, w) == (target_h, target_w):
            return x

        # 下采样优先用自适应平均池化；其余情况用双线性插值。
        if h >= target_h and w >= target_w:
            t = self._profile_start()#记录对齐操作的开始时间
            out = F.adaptive_avg_pool2d(x, output_size=(target_h, target_w))
            self._profile_add("align_pool", t)#记录对齐操作的结束时间
            return out
        t = self._profile_start()#记录对齐操作的开始时间
        out = F.interpolate(x, size=(target_h, target_w), mode="bilinear", align_corners=False)
        self._profile_add("align_interp", t)#记录对齐操作的结束时间
        return out

    def _prepare_feature_for_attention(
        self,
        x: torch.Tensor,
        target_hw: tuple[int, int],
    ) -> torch.Tensor:
        """在严格检查与自动对齐之间切换，以统一注意力输入空间尺寸。"""
        _, _, h, w = x.shape
        if (h, w) == target_hw:
            return x
        if self.strict_spatial_check:
            raise ValueError(f"候选源空间形状不一致: {(h, w)} vs {target_hw}")
        if self.auto_spatial_align:
            return self._align_feature_map(x, target_hw=target_hw)
        return x

    def reset_runtime_cache(self) -> None:
        """在新 batch 或块表征发生结构变化后清空运行时缓存。"""
        self.block_stage_cache.clear()
        self._score_pos_embed_cache.clear()

    def cache_received_blocks(self, stage_idx: int, block_representation: torch.Tensor) -> None:
        """模拟跨阶段缓存，仅追加新到达的块表示。"""
        self.pipeline_cache.stage_blocks.setdefault(stage_idx, []).append(block_representation)

    def get_cached_blocks(self, stage_idx: int) -> list[torch.Tensor]:
        """读取某个阶段已经缓存的块表示。"""
        return self.pipeline_cache.stage_blocks.get(stage_idx, [])

    def _build_cross_block_values(
        self,
        base_feature: torch.Tensor,
        completed_blocks: list[torch.Tensor],
        target_hw: tuple[int, int],
    ) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
        """构建跨块 K/V，始终显式包含当前 stage 的锚点特征 b0。"""
        cross_values = [base_feature]
        cross_values.extend(completed_blocks)

        sequence_values = []
        source_shape = None
        for value in cross_values:
            value = self._prepare_feature_for_attention(value, target_hw=target_hw)
            seq_value, value_shape = self._flatten_feature_map(value)
            if source_shape is None:
                source_shape = value_shape
            else:
                self._check_spatial_shape(source_shape, value_shape)#检查空间形状一致性
            sequence_values.append(seq_value)#将每个块的特征图对齐到目标空间尺寸后展平为序列，并检查空间形状一致性

        if source_shape is None:
            raise ValueError("跨块候选源不能为空")
        return torch.stack(sequence_values, dim=0), source_shape

    def _build_source_signature(
        self,
        base_feature: torch.Tensor,
        completed_blocks: list[torch.Tensor],
        target_hw: tuple[int, int],
    ) -> tuple:
        """构造轻量签名用于判断缓存是否过期，避免对大张量做逐元素比较。"""
        tensors = [base_feature, *completed_blocks]
        tensor_sigs = tuple(
            (
                int(t.data_ptr()),
                int(t._version),
                tuple(t.shape),
                str(t.device),
                str(t.dtype),
            )
            for t in tensors
        )
        return (
            target_hw,
            len(completed_blocks),
            tensor_sigs,#返回三个元素：目标空间尺寸、已完成块数量、以及每个相关张量的轻量签名（数据指针、版本号、形状、设备和数据类型）
        )

    @staticmethod
    def _tensor_signature(t: torch.Tensor) -> tuple:
        return (
            int(t.data_ptr()),
            int(t._version),
            tuple(t.shape),
            str(t.device),
            str(t.dtype),
        )

    def prepare_cross_block_cache(
        self,
        block_idx: int,
        base_feature: torch.Tensor,
        completed_blocks: list[torch.Tensor],
        target_hw: tuple[int, int],
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int, int, int]]:
        """阶段1：对当前块所有层批量计算跨块注意力得分。"""
        cache_entry = self.block_stage_cache.get(block_idx)
        base_signature = self._tensor_signature(base_feature)
        completed_signatures = tuple(self._tensor_signature(t) for t in completed_blocks)
        source_signature = self._build_source_signature(
            base_feature=base_feature,
            completed_blocks=completed_blocks,
            target_hw=target_hw,
        )
        values_changed = False

        if cache_entry is None:
            t_build = self._profile_start()#记录构建跨块表示的开始时间
            cross_block_values, source_shape = self._build_cross_block_values(
                base_feature,
                completed_blocks,
                target_hw=target_hw,
            )
            self._profile_add("build_values", t_build)#记录构建跨块表示的结束时间
            cache_entry = BlockStageCache(
                cross_block_values=cross_block_values,
                source_shape=source_shape,
                source_signature=source_signature,
                target_hw=target_hw,
                base_signature=base_signature,
                completed_count=len(completed_blocks),
                completed_signatures=completed_signatures,
            )#创建新的缓存条目，包含跨块表示、源空间形状和签名
            self.block_stage_cache[block_idx] = cache_entry
            values_changed = True
        else:
            can_incremental = (
                cache_entry.target_hw == target_hw
                and cache_entry.base_signature == base_signature
                and cache_entry.completed_count <= len(completed_blocks)
                and tuple(completed_signatures[:cache_entry.completed_count]) == cache_entry.completed_signatures
            )
            if can_incremental and cache_entry.completed_count < len(completed_blocks):
                t_build = self._profile_start()
                source_shape = cache_entry.source_shape
                new_sequence_values = []
                for value in completed_blocks[cache_entry.completed_count:]:
                    value = self._prepare_feature_for_attention(value, target_hw=target_hw)
                    seq_value, value_shape = self._flatten_feature_map(value)
                    self._check_spatial_shape(source_shape, value_shape)
                    new_sequence_values.append(seq_value)
                if new_sequence_values:
                    new_cross = torch.stack(new_sequence_values, dim=0)
                    cache_entry.cross_block_values = torch.cat([cache_entry.cross_block_values, new_cross], dim=0)
                    cache_entry.residual_scores = None
                    values_changed = True
                cache_entry.completed_count = len(completed_blocks)
                cache_entry.completed_signatures = completed_signatures
                cache_entry.source_signature = source_signature
                self._profile_add("build_values", t_build)
            elif cache_entry.source_signature != source_signature:
                t_build = self._profile_start()#记录构建跨块表示的开始时间
                cross_block_values, source_shape = self._build_cross_block_values(
                    base_feature,
                    completed_blocks,
                    target_hw=target_hw,
                )
                self._profile_add("build_values", t_build)#记录构建跨块表示的结束时间
                cache_entry.cross_block_values = cross_block_values
                cache_entry.source_shape = source_shape
                cache_entry.residual_scores = None
                cache_entry.source_signature = source_signature
                cache_entry.target_hw = target_hw
                cache_entry.base_signature = base_signature
                cache_entry.completed_count = len(completed_blocks)
                cache_entry.completed_signatures = completed_signatures
                values_changed = True

        cross_block_values = cache_entry.cross_block_values
        source_shape = cache_entry.source_shape

        cached_scores = cache_entry.residual_scores
        if cached_scores is None or not use_cache or values_changed:
            t_score = self._profile_start()
            block_start, block_end = self._get_block_bounds(block_idx)
            queries = self.residual_pseudo_queries[block_start:block_end]
            if self.score_reduction > 1:
                queries = queries[..., ::self.score_reduction]
            cross_for_score = cross_block_values
            cross_for_score = self._project_for_score(cross_for_score)
            cross_for_score = self._add_pos_embed_to_score_sequence(cross_for_score, target_hw=target_hw)
            norm_cross_values = self.key_norm(cross_for_score)
            cached_scores = torch.einsum(
                "l d, s b t d -> l s b t",
                queries,
                norm_cross_values,
            )
            cache_entry.residual_scores = cached_scores
            self._profile_add("score_einsum", t_score)#记录计算注意力得分的结束时间

        return cache_entry.cross_block_values, cached_scores, source_shape

    def _combine_with_online_softmax(
        self,
        query: torch.Tensor,
        cross_block_scores: torch.Tensor,
        cross_block_values: torch.Tensor,
        partial_block: torch.Tensor | None,
        target_hw: tuple[int, int],
    ) -> torch.Tensor:
        """阶段2：在线融合跨块与块内部分累积和，避免重复物化完整 K/V。"""
        if partial_block is None:
            cross_block_weights = F.softmax(cross_block_scores, dim=0)
            return self.aggregate_values(cross_block_weights, cross_block_values)

        partial_for_score = partial_block
        partial_for_score = self._project_for_score(partial_for_score)
        partial_for_score = self._add_pos_embed_to_score_sequence(partial_for_score, target_hw=target_hw)
        norm_partial = self.key_norm(partial_for_score.unsqueeze(0)).squeeze(0)
        partial_score = torch.einsum("d, b t d -> b t", query, norm_partial)

        max_cross_score = cross_block_scores.max(dim=0).values
        joint_max = torch.maximum(max_cross_score, partial_score)

        cross_exp = torch.exp(cross_block_scores - joint_max.unsqueeze(0))
        partial_exp = torch.exp(partial_score - joint_max)
        denom = cross_exp.sum(dim=0) + partial_exp

        cross_block_weights = cross_exp / denom.unsqueeze(0)
        partial_weight = partial_exp / denom
        aggregated_cross = self.aggregate_values(cross_block_weights, cross_block_values)
        aggregated_partial = partial_weight.unsqueeze(-1) * partial_block
        return aggregated_cross + aggregated_partial
    
    def aggregate_values(self, weights: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """根据注意力权重聚合值"""
        # weights: [num_sources, B, T]
        # values: [num_sources, B, T, d_model]
        aggregated = (weights.unsqueeze(-1) * values).sum(dim=0)  # [B, T, d_model]
        return aggregated
    
    def forward(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        completed_blocks: list[torch.Tensor],
        partial_block: torch.Tensor | None,
        base_feature: torch.Tensor,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """
        单个残差块的 Block AttnRes 前向传播。

        该函数仅负责聚合输入，块内累积与块完成逻辑由 update_block_state 在真实残差块输出之后更新。

        Args:
            layer_idx: 当前层索引（0-based）
            hidden_states: 当前残差块输入，[B, C, H, W]
            completed_blocks: 已完成块的表征列表，每个元素为 [B, C, H, W]
            partial_block: 当前块的部分累积和，[B, C, H, W] 或 None
            base_feature: 当前 stage 的锚点特征 b0
            use_cache: 是否复用阶段1批量计算得到的跨块得分

        Returns:
            聚合后的当前残差块输入，[B, C, H, W]
        """
        t_total = self._profile_start()
        block_idx, intra_block_idx = self._get_block_info(layer_idx)
        query = self._get_query(layer_idx)
        b, c, h, w = hidden_states.shape
        if c != self.channels:
            raise ValueError(f"通道数不匹配，期望 {self.channels}，收到 {c}")
        hidden_shape = (b, c, h, w)

        t_prepare = self._profile_start()
        cross_block_values, batched_scores, source_shape = self.prepare_cross_block_cache(
            block_idx=block_idx,
            base_feature=base_feature,
            completed_blocks=completed_blocks,
            target_hw=(hidden_shape[2], hidden_shape[3]),
            use_cache=use_cache,
        )
        self._profile_add("prepare_cache", t_prepare)
        cross_block_scores = batched_scores[intra_block_idx]

        intra_block_partial = None
        if intra_block_idx > 0 and partial_block is not None:
            t_partial = self._profile_start()
            partial_block = self._prepare_feature_for_attention(
                partial_block,
                target_hw=(hidden_shape[2], hidden_shape[3]),
            )
            intra_block_partial, partial_shape = self._flatten_feature_map(partial_block)
            self._check_spatial_shape(source_shape, partial_shape)
            self._profile_add("partial_prepare", t_partial)

        t_combine = self._profile_start()
        aggregated = self._combine_with_online_softmax(
            query=query,
            cross_block_scores=cross_block_scores,
            cross_block_values=cross_block_values,
            partial_block=intra_block_partial,
            target_hw=(hidden_shape[2], hidden_shape[3]),
        )
        self._profile_add("combine", t_combine)

        out = self._restore_feature_map(aggregated, hidden_shape)
        self._profile_add("forward_total", t_total)
        if self.performance_mode:
            self._profile_steps += 1
            self._profile_report_if_needed()
        return out

    def update_block_state(
        self,
        layer_idx: int,
        layer_output: torch.Tensor,
        completed_blocks: list[torch.Tensor],
        partial_block: torch.Tensor | None,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        """基于真实残差块输出更新块内累积和，并在块结束后产出块表示。"""
        _, intra_block_idx = self._get_block_info(layer_idx)

        updated_partial = layer_output if partial_block is None else partial_block + layer_output
        #更新当前块的部分累积和
        updated_completed_blocks = completed_blocks#当前已完成块列表

        is_last_layer_in_block = (intra_block_idx == self.block_size - 1) or (layer_idx == self.num_layers - 1)
        if is_last_layer_in_block:
            updated_completed_blocks.append(updated_partial)
            self.reset_runtime_cache()
            updated_partial = None

        return updated_completed_blocks, updated_partial


class ResNetStageWithBlockAttnRes(nn.Module):
    """将 BlockAttnRes 适配到 ResNet 单个 stage 中的后续残差块。"""

    def __init__(
        self,
        stage: nn.Module,
        stage_out_channels: int,
        stage_block_size: int | None = None,
        use_cache: bool = True,
        use_pos_embed: bool = True,
        pe_temperature: float = 10000.0,
        score_reduction: int = 4,
        performance_mode: bool = False,
        profile_interval: int = 50,
        profile_sync_cuda: bool = False,
        profile_tag: str | None = None,
    ):
        super().__init__()
        if not hasattr(stage, "blocks"):
            raise ValueError("传入的 stage 必须包含 blocks 属性")

        self.stage = stage
        self.blocks = stage.blocks
        self.use_cache = use_cache
        self.num_stage_blocks = len(self.blocks)
        self.stage_out_channels = stage_out_channels
        self.stage_block_size = stage_block_size or max(1, self.num_stage_blocks - 1)

        self.block_attn_res = None
        if self.num_stage_blocks > 1:
            self.block_attn_res = BlockAttnRes(
                channels=stage_out_channels,
                num_layers=self.num_stage_blocks - 1,
                block_size=min(self.stage_block_size, self.num_stage_blocks - 1),
                use_pos_embed=use_pos_embed,
                pe_temperature=pe_temperature,
                score_reduction=score_reduction,
                performance_mode=performance_mode,
                profile_interval=profile_interval,
                profile_sync_cuda=profile_sync_cuda,
                profile_tag=profile_tag,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_stage_blocks == 0:
            return x

        current = self.blocks[0](x)
        if self.block_attn_res is None:
            return current

        token_embedding = current
        completed_blocks: list[torch.Tensor] = []
        partial_block = None
        self.block_attn_res.reset_runtime_cache()

        for layer_idx, block in enumerate(self.blocks[1:]):
            aggregated_input = self.block_attn_res(
                layer_idx=layer_idx,
                hidden_states=current,
                completed_blocks=completed_blocks,
                partial_block=partial_block,
                base_feature=token_embedding,
                use_cache=self.use_cache,
            )
            current = block(aggregated_input)
            completed_blocks, partial_block = self.block_attn_res.update_block_state(
                layer_idx=layer_idx,
                layer_output=current,
                completed_blocks=completed_blocks,
                partial_block=partial_block,
            )

        return current

def demo_stage_forward() -> torch.Tensor:
    """最小视觉示例：对单个 ResNet stage 的后续残差块应用 BlockAttnRes。"""
    batch_size, channels, height, width = 2, 256, 56, 56
    num_blocks = 3
    block_attn_res = BlockAttnRes(channels=channels, num_layers=num_blocks - 1, block_size=2)

    base_feature = torch.randn(batch_size, channels, height, width)
    current = base_feature
    completed_blocks: list[torch.Tensor] = []
    partial_block = None

    for layer_idx in range(num_blocks - 1):
        aggregated = block_attn_res(
            layer_idx=layer_idx,
            hidden_states=current,
            completed_blocks=completed_blocks,
            partial_block=partial_block,
            base_feature=base_feature,
        )
        current = aggregated + 0.1 * torch.randn_like(aggregated)
        completed_blocks, partial_block = block_attn_res.update_block_state(
            layer_idx=layer_idx,
            layer_output=current,
            completed_blocks=completed_blocks,
            partial_block=partial_block,
        )

    return current


if __name__ == "__main__":
    output = demo_stage_forward()
    print(f"视觉特征输出形状: {output.shape}")