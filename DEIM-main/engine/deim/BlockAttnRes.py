from dataclasses import dataclass, field
import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def _scalar_stats(values: torch.Tensor) -> dict[str, float] | None:
    flat = values.detach().float().reshape(-1)
    if flat.numel() == 0:
        return None
    std = flat.std(unbiased=False) if flat.numel() > 1 else flat.new_zeros(())
    return {
        'mean': float(flat.mean()),
        'std': float(std),
        'min': float(flat.min()),
        'max': float(flat.max()),
    }


def _tensor_rms_stats(x: torch.Tensor) -> dict[str, float] | None:
    tensor = x.detach().float()
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)
    flat = tensor.flatten(1)
    rms = flat.pow(2).mean(dim=1).sqrt()
    return _scalar_stats(rms)


def _tensor_cosine_stats(x: torch.Tensor, y: torch.Tensor) -> dict[str, float] | None:
    x_tensor = x.detach().float()
    y_tensor = y.detach().float()
    if x_tensor.dim() == 1:
        x_tensor = x_tensor.unsqueeze(0)
    if y_tensor.dim() == 1:
        y_tensor = y_tensor.unsqueeze(0)
    x_flat = x_tensor.flatten(1)
    y_flat = y_tensor.flatten(1)
    if tuple(x_flat.shape) != tuple(y_flat.shape):
        return None
    cosine = F.cosine_similarity(x_flat, y_flat, dim=1, eps=1e-8)
    return _scalar_stats(cosine)


@dataclass
class BlockStageCache:
    """缓存 stage 级静态候选源与批量注意力得分。"""

    cross_block_values: torch.Tensor
    source_shape: tuple[int, int, int, int]
    residual_scores: torch.Tensor | None = None
    source_signature: tuple | None = None


@dataclass
class MemoryState:
    """单个记忆状态，保留可解释的阶段来源信息。"""

    feature: torch.Tensor
    source_stages: tuple[int, ...]
    label: str
    score_feature: torch.Tensor | None = None
    value_feature: torch.Tensor | None = None
    block_index: int | None = None
    diagnostic_payload: dict | None = None


@dataclass
class MemoryBank:
    """跨 stage 传递的逐级生长记忆库。"""

    channels: int | None = None
    states: list[MemoryState] = field(default_factory=list)

    def reset(self) -> None:
        self.states.clear()

    def append(self, state: MemoryState) -> None:
        if self.channels is not None and state.feature.shape[1] != self.channels:
            raise ValueError(
                f"MemoryBank 通道数不匹配，期望 {self.channels}，收到 {state.feature.shape[1]}"
            )
        self.states.append(state)

    def extend(self, states: list[MemoryState]) -> None:
        for state in states:
            self.append(state)

    def num_states(self) -> int:
        return len(self.states)

    def export_block_history(self) -> tuple[list[torch.Tensor], list[torch.Tensor], list[int], list[str], list[dict | None]]:
        score_features: list[torch.Tensor] = []
        value_features: list[torch.Tensor] = []
        block_indices: list[int] = []
        labels: list[str] = []
        diagnostics: list[dict | None] = []
        for state in self.states:
            if state.score_feature is None or state.value_feature is None or state.block_index is None:
                continue
            score_features.append(state.score_feature)
            value_features.append(state.value_feature)
            block_indices.append(state.block_index)
            labels.append(state.label)
            diagnostics.append(state.diagnostic_payload)
        return score_features, value_features, block_indices, labels, diagnostics

    def export_features_and_labels(self) -> tuple[list[torch.Tensor], list[str]]:
        return [state.feature for state in self.states], [state.label for state in self.states]


class RMSNorm(nn.Module):
    """RMSNorm模块，用于注意力键的归一化。"""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x / rms

class AttnResWeightLogger:
    """按 interval 将历史块权重以 JSONL 形式落盘。"""

    def __init__(
        self,
        enabled: bool = False,
        interval: int = 100,
        stage_name: str = 'stage',
        log_path: str | None = None,
    ):
        self.enabled = bool(enabled)
        self.interval = max(1, int(interval))
        self.stage_name = stage_name
        self.log_path = log_path or os.getenv('ATTNRES_WEIGHT_LOG_PATH')
        self.call_count = 0

    def _should_log(self) -> bool:
        if not self.enabled or not self.log_path:
            return False
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return False
        return True

    def log(
        self,
        block_index: int,
        history_block_indices: list[int],
        history_labels: list[str] | None,
        weights: torch.Tensor,
    ) -> None:
        self.call_count += 1
        if not self._should_log() or self.call_count % self.interval != 0:
            return

        weights_cpu = weights.detach().float().cpu()
        mean_weights = weights_cpu.mean(dim=1)
        std_weights = weights_cpu.std(dim=1, unbiased=False) if weights_cpu.shape[1] > 1 else torch.zeros_like(mean_weights)
        top_order = torch.argsort(mean_weights, descending=True)
        top_history = [
            {
                'history_block_index': int(history_block_indices[idx]),
                'history_label': history_labels[idx] if history_labels is not None else None,
                'mean_weight': float(mean_weights[idx]),
                'std_weight': float(std_weights[idx]),
            }
            for idx in top_order.tolist()
        ]
        payload = {
            'call_index': self.call_count,
            'stage_name': self.stage_name,
            'target_block_index': int(block_index),
            'num_history_blocks': len(history_block_indices),
            'history_weights': top_history,
        }

        log_path = Path(self.log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(payload, ensure_ascii=True) + '\n')


class AttnResDiagnosticLogger:
    """按 interval 落盘 adapter 与打分诊断。"""

    def __init__(
        self,
        enabled: bool = False,
        interval: int = 100,
        stage_name: str = 'stage',
        log_path: str | None = None,
    ):
        self.enabled = bool(enabled)
        self.interval = max(1, int(interval))
        self.stage_name = stage_name
        self.log_path = log_path or os.getenv('ATTNRES_DIAGNOSTIC_LOG_PATH')
        self.call_count = 0

    def _should_log(self) -> bool:
        if not self.enabled or not self.log_path:
            return False
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return False
        return True

    def log(
        self,
        block_index: int,
        history_block_indices: list[int],
        history_labels: list[str],
        query: torch.Tensor,
        projected_scores: list[torch.Tensor],
        normalized_scores: list[torch.Tensor],
        response_maps: list[torch.Tensor],
        raw_logits: torch.Tensor,
        weights: torch.Tensor,
        history_diagnostics: list[dict | None],
        pre_bias_raw_logits: torch.Tensor | None = None,
        logit_biases: torch.Tensor | None = None,
    ) -> None:
        self.call_count += 1
        if not self._should_log() or self.call_count % self.interval != 0:
            return

        items = []
        for idx, label in enumerate(history_labels):
            batch_query = query.detach().float().unsqueeze(0).expand(projected_scores[idx].shape[0], -1)
            items.append(
                {
                    'history_block_index': int(history_block_indices[idx]),
                    'history_label': label,
                    'memory_diagnostics': history_diagnostics[idx] if idx < len(history_diagnostics) else None,
                    'score_diagnostics': {
                        'projected_score_rms': _tensor_rms_stats(projected_scores[idx]),
                        'normalized_score_rms': _tensor_rms_stats(normalized_scores[idx]),
                        'response_rms': _tensor_rms_stats(response_maps[idx]),
                        'query_cosine': _tensor_cosine_stats(batch_query, normalized_scores[idx]),
                        'pre_bias_raw_logit': _scalar_stats(pre_bias_raw_logits[idx]) if pre_bias_raw_logits is not None else None,
                        'logit_bias': _scalar_stats(logit_biases[idx]) if logit_biases is not None else None,
                        'raw_logit': _scalar_stats(raw_logits[idx]),
                        'softmax_weight': _scalar_stats(weights[idx]),
                    },
                }
            )

        payload = {
            'call_index': self.call_count,
            'stage_name': self.stage_name,
            'target_block_index': int(block_index),
            'history_diagnostics': items,
        }

        log_path = Path(self.log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(payload, ensure_ascii=True) + '\n')


class BlockInputAttnRes(nn.Module):
    """首版 history-only 的 block 输入聚合器。"""

    def __init__(
        self,
        channels: int,
        num_blocks: int,
        score_reduction: int = 4,
        score_feature_adapter: str = 'none',
        score_adapter_hidden_ratio: float = 1.0,
        stage_name: str = 'stage',
        stage_index: int | None = None,
        log_weights: bool = False,
        log_interval: int = 100,
        log_path: str | None = None,
        log_diagnostics: bool = False,
        diagnostic_interval: int = 100,
        diagnostic_path: str | None = None,
        external_recent_stage_bias: float = 0.0,
        history_merge_mode: str = 'two_phase',
    ):
        super().__init__()
        if num_blocks <= 0:
            raise ValueError("num_blocks 必须大于 0")

        self.channels = channels
        self.num_blocks = num_blocks
        self.score_reduction = max(1, int(score_reduction))
        self.score_dim = max(1, (channels + self.score_reduction - 1) // self.score_reduction)
        self.score_feature_adapter = str(score_feature_adapter)
        if self.score_feature_adapter not in {'none', 'residual_mlp', 'sigmoid_gate', 'residual_mlp_gate'}:
            raise ValueError(f'不支持的 score_feature_adapter: {self.score_feature_adapter}')
        self.score_adapter_hidden_dim = max(1, int(round(self.score_dim * float(score_adapter_hidden_ratio))))
        self.stage_index = stage_index
        self.external_recent_stage_bias = float(external_recent_stage_bias)
        self.history_merge_mode = str(history_merge_mode)
        if self.history_merge_mode not in {'one_softmax', 'two_phase'}:
            raise ValueError(f'不支持的 history_merge_mode: {self.history_merge_mode}')
        self.block_queries = nn.Parameter(torch.zeros(num_blocks, self.score_dim))
        self.score_adapter_norm = RMSNorm(self.score_dim)
        if self.score_feature_adapter in {'residual_mlp', 'residual_mlp_gate'}:
            self.score_adapter_up = nn.Linear(self.score_dim, self.score_adapter_hidden_dim)
            self.score_adapter_down = nn.Linear(self.score_adapter_hidden_dim, self.score_dim)
            nn.init.zeros_(self.score_adapter_down.weight)
            nn.init.zeros_(self.score_adapter_down.bias)
        else:
            self.score_adapter_up = None
            self.score_adapter_down = None
        if self.score_feature_adapter in {'sigmoid_gate', 'residual_mlp_gate'}:
            self.score_adapter_gate = nn.Linear(self.score_dim, self.score_dim)
            nn.init.zeros_(self.score_adapter_gate.weight)
            nn.init.zeros_(self.score_adapter_gate.bias)
        else:
            self.score_adapter_gate = None
        self.score_norm = RMSNorm(self.score_dim)
        self.weight_logger = AttnResWeightLogger(
            enabled=log_weights,
            interval=log_interval,
            stage_name=stage_name,
            log_path=log_path,
        )
        self.diagnostic_logger = AttnResDiagnosticLogger(
            enabled=log_diagnostics,
            interval=diagnostic_interval,
            stage_name=stage_name,
            log_path=diagnostic_path,
        )

    def _project_for_score(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            if self.score_reduction <= 1:
                return x
            return x[:, ::self.score_reduction]
        if x.dim() == 4:
            if self.score_reduction <= 1:
                return x
            return x[:, ::self.score_reduction, :, :]
        raise ValueError(f'不支持的 score_feature 维度: shape={tuple(x.shape)}')

    @staticmethod
    def _score_feature_to_channel_last(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            return x
        if x.dim() == 4:
            return x.movedim(1, -1)
        raise ValueError(f'不支持的 score_feature 维度: shape={tuple(x.shape)}')

    @staticmethod
    def _score_feature_from_channel_last(x: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if reference.dim() == 2:
            return x
        if reference.dim() == 4:
            return x.movedim(-1, 1)
        raise ValueError(f'不支持的 score_feature 维度: shape={tuple(reference.shape)}')

    def _apply_channelwise_module(self, x: torch.Tensor, module: nn.Module) -> torch.Tensor:
        channel_last = self._score_feature_to_channel_last(x)
        applied = module(channel_last)
        return self._score_feature_from_channel_last(applied, x)

    def _normalize_score_feature(self, x: torch.Tensor) -> torch.Tensor:
        return self._apply_channelwise_module(x, self.score_norm)

    @staticmethod
    def _compute_query_response(query: torch.Tensor, score_feature: torch.Tensor) -> torch.Tensor:
        if score_feature.dim() == 2:
            return torch.einsum('d,bd->b', query, score_feature)
        if score_feature.dim() == 4:
            return torch.einsum('d,bdhw->bhw', query, score_feature)
        raise ValueError(f'不支持的 score_feature 维度: shape={tuple(score_feature.shape)}')

    @staticmethod
    def _pool_query_response(response_map: torch.Tensor) -> torch.Tensor:
        if response_map.dim() == 1:
            return response_map
        if response_map.dim() == 3:
            return response_map.flatten(1).mean(dim=1)
        raise ValueError(f'不支持的 response_map 维度: shape={tuple(response_map.shape)}')

    def _adapt_score_feature(self, x: torch.Tensor) -> torch.Tensor:
        if self.score_feature_adapter == 'none':
            return x

        normalized = self._apply_channelwise_module(x, self.score_adapter_norm)
        adapted = x
        if self.score_feature_adapter in {'residual_mlp', 'residual_mlp_gate'}:
            if self.score_adapter_up is None or self.score_adapter_down is None:
                raise RuntimeError('score residual adapter 未正确初始化')
            normalized_channel_last = self._score_feature_to_channel_last(normalized)
            residual_channel_last = self.score_adapter_down(
                F.silu(self.score_adapter_up(normalized_channel_last))
            )
            residual = self._score_feature_from_channel_last(residual_channel_last, x)
            adapted = adapted + residual
        if self.score_feature_adapter in {'sigmoid_gate', 'residual_mlp_gate'}:
            if self.score_adapter_gate is None:
                raise RuntimeError('score gate adapter 未正确初始化')
            normalized_channel_last = self._score_feature_to_channel_last(normalized)
            gate_channel_last = 2.0 * torch.sigmoid(self.score_adapter_gate(normalized_channel_last))
            gate = self._score_feature_from_channel_last(gate_channel_last, x)
            adapted = adapted * gate
        return adapted

    def _compute_history_logit_biases(
        self,
        history_diagnostics: list[dict | None],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if self.stage_index is None or abs(self.external_recent_stage_bias) < 1e-12 or not history_diagnostics:
            return None

        external_recentness: list[tuple[int, float]] = []
        for idx, diagnostic in enumerate(history_diagnostics):
            memory = diagnostic or {}
            if str(memory.get('memory_type') or '') != 'external':
                continue
            source_stage_index = memory.get('source_stage_index')
            if source_stage_index is None:
                continue
            external_recentness.append((idx, float(source_stage_index)))

        if not external_recentness:
            return None

        bias = torch.zeros((len(history_diagnostics), 1), device=device, dtype=dtype)
        if len(external_recentness) == 1:
            return bias

        mean_recentness = sum(value for _, value in external_recentness) / len(external_recentness)
        for idx, recentness in external_recentness:
            bias[idx, 0] = self.external_recent_stage_bias * (recentness - mean_recentness)
        return bias

    @staticmethod
    def _is_external_history(diagnostic: dict | None) -> bool:
        memory = diagnostic or {}
        return str(memory.get('memory_type') or '') == 'external'

    @staticmethod
    def _build_local_partial_label(
        history_label: str,
        history_block_index: int,
        history_diagnostic: dict | None,
    ) -> str:
        memory = history_diagnostic or {}
        source_stage_index = memory.get('source_stage_index')
        if source_stage_index is not None:
            return f'stage{int(source_stage_index)}_partial_block{int(history_block_index)}'
        if 'partial_block' in history_label:
            return history_label
        return f'partial_block{int(history_block_index)}'

    def _aggregate_one_softmax_history(
        self,
        query: torch.Tensor,
        history_score_features: list[torch.Tensor],
        history_value_features: list[torch.Tensor],
        history_diagnostics: list[dict | None],
    ) -> tuple[
        torch.Tensor,
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
    ]:
        projected_scores = [self._project_for_score(feature) for feature in history_score_features]
        normalized_scores: list[torch.Tensor] = []
        for projected_score in projected_scores:
            adapted_score = self._adapt_score_feature(projected_score)
            normalized_scores.append(self._normalize_score_feature(adapted_score))

        response_maps = [self._compute_query_response(query, feature) for feature in normalized_scores]

        pre_bias_score_stack = torch.stack(
            [self._pool_query_response(response_map) for response_map in response_maps],
            dim=0,
        )
        logit_bias = self._compute_history_logit_biases(
            history_diagnostics=history_diagnostics,
            device=pre_bias_score_stack.device,
            dtype=pre_bias_score_stack.dtype,
        )
        score_stack = pre_bias_score_stack if logit_bias is None else pre_bias_score_stack + logit_bias
        weights = F.softmax(score_stack, dim=0)

        reference_value = history_value_features[0]
        aggregated = torch.zeros_like(reference_value)
        for idx, value_feature in enumerate(history_value_features):
            if tuple(value_feature.shape) != tuple(reference_value.shape):
                raise ValueError('首版 history-only AttnRes 仅支持同形状历史特征')
            aggregated = aggregated + weights[idx].view(-1, 1, 1, 1) * value_feature

        return (
            aggregated,
            projected_scores,
            normalized_scores,
            response_maps,
            pre_bias_score_stack,
            logit_bias,
            score_stack,
            weights,
        )

    def _prepare_two_phase_history(
        self,
        query: torch.Tensor,
        history_score_features: list[torch.Tensor],
        history_value_features: list[torch.Tensor],
        history_block_indices: list[int],
        history_labels: list[str],
        history_diagnostics: list[dict | None],
    ) -> tuple[
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        torch.Tensor,
        list[int],
        list[str],
        list[dict | None],
        int,
    ]:
        phase_projected_scores: list[torch.Tensor] = []
        phase_normalized_scores: list[torch.Tensor] = []
        phase_value_features: list[torch.Tensor] = []
        phase_response_maps: list[torch.Tensor] = []
        phase_logits: list[torch.Tensor] = []
        phase_block_indices: list[int] = []
        phase_labels: list[str] = []
        phase_diagnostics: list[dict | None] = []
        external_candidate_count = 0

        local_partial_score: torch.Tensor | None = None
        local_partial_value: torch.Tensor | None = None

        for score_feature, value_feature, history_block_index, history_label, history_diagnostic in zip(
            history_score_features,
            history_value_features,
            history_block_indices,
            history_labels,
            history_diagnostics,
        ):
            if self._is_external_history(history_diagnostic):
                score_source = score_feature
                value_source = value_feature
                phase_label = history_label
                phase_diagnostic = history_diagnostic
                external_candidate_count += 1
            else:
                local_partial_score = (
                    score_feature if local_partial_score is None else local_partial_score + score_feature
                )
                local_partial_value = (
                    value_feature if local_partial_value is None else local_partial_value + value_feature
                )
                score_source = local_partial_score
                value_source = local_partial_value
                phase_label = self._build_local_partial_label(
                    history_label=history_label,
                    history_block_index=history_block_index,
                    history_diagnostic=history_diagnostic,
                )
                phase_diagnostic = dict(history_diagnostic or {})
                phase_diagnostic['memory_type'] = 'local_partial_summary'
                phase_diagnostic['partial_block_end_index'] = int(history_block_index)

            projected_score = self._project_for_score(score_source)
            adapted_score = self._adapt_score_feature(projected_score)
            normalized_score = self._normalize_score_feature(adapted_score)
            phase_response_map = self._compute_query_response(query, normalized_score)
            phase_logit = self._pool_query_response(phase_response_map)

            phase_projected_scores.append(projected_score)
            phase_normalized_scores.append(normalized_score)
            phase_value_features.append(value_source)
            phase_response_maps.append(phase_response_map)
            phase_logits.append(phase_logit)
            phase_block_indices.append(int(history_block_index))
            phase_labels.append(phase_label)
            phase_diagnostics.append(phase_diagnostic)

        if not phase_logits:
            raise ValueError('two-phase history 为空，无法执行 AttnRes 聚合')

        return (
            phase_projected_scores,
            phase_normalized_scores,
            phase_value_features,
            phase_response_maps,
            torch.stack(phase_logits, dim=0),
            phase_block_indices,
            phase_labels,
            phase_diagnostics,
            external_candidate_count,
        )

    def _aggregate_two_phase_history(
        self,
        phase_logits: torch.Tensor,
        phase_value_features: list[torch.Tensor],
        external_candidate_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not phase_value_features:
            raise ValueError('two-phase history values 为空，无法执行 AttnRes 聚合')

        reference_value = phase_value_features[0]
        effective_weights = torch.zeros_like(phase_logits)
        aggregate: torch.Tensor | None = None
        running_max: torch.Tensor | None = None
        running_exp_sum: torch.Tensor | None = None

        external_candidate_count = max(0, min(int(external_candidate_count), len(phase_value_features)))
        if external_candidate_count > 0:
            external_logits = phase_logits[:external_candidate_count]
            external_max = external_logits.max(dim=0, keepdim=True).values
            external_exp = torch.exp(external_logits - external_max)
            external_exp_sum = external_exp.sum(dim=0).clamp_min(1e-12)
            external_weights = external_exp / external_exp_sum
            aggregate = torch.zeros_like(reference_value)
            for idx in range(external_candidate_count):
                value_feature = phase_value_features[idx]
                if tuple(value_feature.shape) != tuple(reference_value.shape):
                    raise ValueError('首版 history-only AttnRes 仅支持同形状历史特征')
                aggregate = aggregate + external_weights[idx].view(-1, 1, 1, 1) * value_feature
            effective_weights[:external_candidate_count] = external_weights
            running_max = external_max.squeeze(0)
            running_exp_sum = external_exp_sum

        for idx in range(external_candidate_count, len(phase_value_features)):
            candidate_value = phase_value_features[idx]
            if tuple(candidate_value.shape) != tuple(reference_value.shape):
                raise ValueError('首版 history-only AttnRes 仅支持同形状历史特征')
            candidate_logit = phase_logits[idx]

            if aggregate is None or running_max is None or running_exp_sum is None:
                aggregate = candidate_value
                running_max = candidate_logit
                running_exp_sum = torch.ones_like(candidate_logit)
                effective_weights[idx] = torch.ones_like(candidate_logit)
                continue

            merged_max = torch.maximum(running_max, candidate_logit)
            scaled_existing = running_exp_sum * torch.exp(running_max - merged_max)
            scaled_candidate = torch.exp(candidate_logit - merged_max)
            merged_exp_sum = (scaled_existing + scaled_candidate).clamp_min(1e-12)
            existing_share = scaled_existing / merged_exp_sum
            candidate_share = scaled_candidate / merged_exp_sum

            effective_weights[:idx] = effective_weights[:idx] * existing_share.unsqueeze(0)
            effective_weights[idx] = candidate_share
            aggregate = (
                aggregate * existing_share.view(-1, 1, 1, 1)
                + candidate_value * candidate_share.view(-1, 1, 1, 1)
            )
            running_max = merged_max
            running_exp_sum = merged_exp_sum

        if aggregate is None:
            raise RuntimeError('two-phase AttnRes 聚合失败：aggregate 未初始化')
        return aggregate, effective_weights

    def forward(
        self,
        block_index: int,
        history_score_features: list[torch.Tensor],
        history_value_features: list[torch.Tensor],
        history_block_indices: list[int] | None = None,
        history_labels: list[str] | None = None,
        history_diagnostics: list[dict | None] | None = None,
    ) -> torch.Tensor:
        if not history_score_features or not history_value_features:
            raise ValueError("history-only AttnRes 至少需要一个历史块")
        if len(history_score_features) != len(history_value_features):
            raise ValueError("history score/value 数量不一致")
        if block_index < 0 or block_index >= self.num_blocks:
            raise ValueError(f"block_index 越界: {block_index}")

        query = self.block_queries[block_index]
        if history_block_indices is None:
            history_block_indices = list(range(len(history_score_features)))
        if history_labels is None:
            history_labels = [f'history_{idx}' for idx in history_block_indices]
        if history_diagnostics is None:
            history_diagnostics = [None] * len(history_labels)

        if self.history_merge_mode == 'one_softmax':
            (
                aggregated,
                projected_scores,
                normalized_scores,
                response_maps,
                pre_bias_score_stack,
                logit_bias,
                score_stack,
                weights,
            ) = self._aggregate_one_softmax_history(
                query=query,
                history_score_features=history_score_features,
                history_value_features=history_value_features,
                history_diagnostics=history_diagnostics,
            )
        else:
            (
                projected_scores,
                normalized_scores,
                phase_value_features,
                response_maps,
                pre_bias_score_stack,
                history_block_indices,
                history_labels,
                history_diagnostics,
                external_candidate_count,
            ) = self._prepare_two_phase_history(
                query=query,
                history_score_features=history_score_features,
                history_value_features=history_value_features,
                history_block_indices=history_block_indices,
                history_labels=history_labels,
                history_diagnostics=history_diagnostics,
            )

            logit_bias = self._compute_history_logit_biases(
                history_diagnostics=history_diagnostics,
                device=pre_bias_score_stack.device,
                dtype=pre_bias_score_stack.dtype,
            )
            score_stack = pre_bias_score_stack if logit_bias is None else pre_bias_score_stack + logit_bias
            aggregated, weights = self._aggregate_two_phase_history(
                phase_logits=score_stack,
                phase_value_features=phase_value_features,
                external_candidate_count=external_candidate_count,
            )
        self.weight_logger.log(
            block_index=block_index,
            history_block_indices=history_block_indices,
            history_labels=history_labels,
            weights=weights,
        )
        self.diagnostic_logger.log(
            block_index=block_index,
            history_block_indices=history_block_indices,
            history_labels=history_labels,
            query=query,
            projected_scores=projected_scores,
            normalized_scores=normalized_scores,
            response_maps=response_maps,
            raw_logits=score_stack,
            weights=weights,
            history_diagnostics=history_diagnostics,
            pre_bias_raw_logits=pre_bias_score_stack,
            logit_biases=logit_bias,
        )

        return aggregated


class BlockAttnRes(nn.Module):
    """面向视觉骨干残差块的 Block Attention Residual 核心模块。"""

    def __init__(
        self,
        channels: int,
        num_layers: int,
        block_size: int | None = None,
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
            block_size: 兼容旧接口保留，当前实现已不再使用块分组语义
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
        if block_size is not None and block_size <= 0:
            raise ValueError("block_size 必须大于 0")

        self.channels = channels
        self.num_layers = num_layers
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

        self.residual_pseudo_queries = nn.Parameter(torch.zeros(num_layers, channels))
        self.key_norm = RMSNorm(self.score_dim)

        self.stage_cache: BlockStageCache | None = None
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
        self._last_profile_source_summary = "memory=[] | partial=off"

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

        def _fmt(key: str) -> str:
            value = self._profile_stats.get(key, 0.0)
            pct = 100.0 * value / total
            ms = 1000.0 * value / self._profile_steps
            return f"{key}: {pct:5.1f}% ({ms:.3f} ms/iter)"

        msg = " | ".join([
            _fmt("prepare_cache"),
            _fmt("combine"),
            _fmt("partial_prepare"),
            _fmt("build_values"),
            _fmt("score_einsum"),
            _fmt("align_pool"),
            _fmt("align_interp"),
        ])
        print(
            f"[BlockAttnRes Profile::{self.profile_tag}] steps={self._profile_steps} | "
            f"{msg} | sources: {self._last_profile_source_summary}",
            flush=True,
        )

    def _set_profile_source_summary(
        self,
        external_memory_labels: list[str] | None,
        online_history_state: torch.Tensor | None,
        online_history_duplicates_static: bool,
    ) -> None:
        labels = external_memory_labels or []
        memory_summary = f"external_memory=[{', '.join(labels)}]" if labels else "external_memory=[]"
        if online_history_state is None:
            partial_summary = "online_history=off"
        elif online_history_duplicates_static:
            partial_summary = "online_history=shared-with-static"
        else:
            partial_summary = "online_history=active"
        self._last_profile_source_summary = f"static=stage-input | {memory_summary} | {partial_summary}"

    @staticmethod
    def _export_external_memory(external_memory_bank: MemoryBank | None) -> tuple[list[torch.Tensor], list[str]]:
        if external_memory_bank is None:
            return [], []
        return external_memory_bank.export_features_and_labels()

    def _get_query(self, layer_idx: int) -> torch.Tensor:
        query = self.residual_pseudo_queries[layer_idx]
        if self.score_reduction > 1:
            query = query[..., ::self.score_reduction]
        return query

    def _score_cache_key(
        self,
        target_hw: tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[int, int, str, str]:
        target_h, target_w = target_hw
        return (target_h, target_w, str(device), str(dtype))

    def _project_for_score(self, x: torch.Tensor) -> torch.Tensor:
        """将打分分支降到低维通道，减少注意力计算量。"""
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
        _batch_size, _channels, height, width = shape
        return x.transpose(1, 2).unflatten(2, (height, width))

    def _check_spatial_shape(
        self,
        shape: tuple[int, int, int, int],
        other_shape: tuple[int, int, int, int],
    ) -> None:
        if shape != other_shape:
            raise ValueError(f"候选源空间形状不一致: {shape} vs {other_shape}")

    @staticmethod
    def _is_same_feature_reference(x: torch.Tensor, y: torch.Tensor | None) -> bool:
        if y is None:
            return False
        return (
            tuple(x.shape) == tuple(y.shape)
            and x.data_ptr() == y.data_ptr()
            and x._version == y._version
        )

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

        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h, grid_w = torch.meshgrid(grid_h, grid_w, indexing="ij")

        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1.0 / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]
        return torch.cat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

    def _get_pos_embed(
        self,
        target_hw: tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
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

    def _get_score_pos_embed(
        self,
        target_hw: tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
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

        if h >= target_h and w >= target_w:
            t_start = self._profile_start()
            out = F.adaptive_avg_pool2d(x, (target_h, target_w))
            self._profile_add("align_pool", t_start)
            return out

        t_start = self._profile_start()
        out = F.interpolate(x, size=(target_h, target_w), mode="bilinear", align_corners=False)
        self._profile_add("align_interp", t_start)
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
        self.stage_cache = None
        self._score_pos_embed_cache.clear()

    def _build_cross_block_values(
        self,
        static_feature: torch.Tensor,
        external_memory_bank: MemoryBank | None,
        target_hw: tuple[int, int],
    ) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
        """构建固定静态源与外部历史源的 K/V。"""
        external_memory_states, _ = self._export_external_memory(external_memory_bank)
        cross_values = [static_feature]
        cross_values.extend(external_memory_states)

        sequence_values = []
        source_shape = None
        for value in cross_values:
            value = self._prepare_feature_for_attention(value, target_hw=target_hw)
            seq_value, value_shape = self._flatten_feature_map(value)
            if source_shape is None:
                source_shape = value_shape
            else:
                self._check_spatial_shape(source_shape, value_shape)
            sequence_values.append(seq_value)

        if source_shape is None:
            raise ValueError("跨块候选源不能为空")
        return torch.stack(sequence_values, dim=0), source_shape

    def _build_source_signature(
        self,
        static_feature: torch.Tensor,
        external_memory_bank: MemoryBank | None,
        target_hw: tuple[int, int],
    ) -> tuple:
        """构造轻量签名用于判断缓存是否过期。"""
        external_memory_states, _ = self._export_external_memory(external_memory_bank)
        tensors = [static_feature, *external_memory_states]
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
        return (target_hw, len(external_memory_states), tensor_sigs)

    def prepare_cross_block_cache(
        self,
        static_feature: torch.Tensor,
        external_memory_bank: MemoryBank | None,
        target_hw: tuple[int, int],
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int, int, int]]:
        """阶段1：对当前 stage 所有增强层批量计算固定静态源与外部历史源得分。"""
        cache_entry = self.stage_cache
        source_signature = self._build_source_signature(
            static_feature=static_feature,
            external_memory_bank=external_memory_bank,
            target_hw=target_hw,
        )
        values_changed = cache_entry is None or cache_entry.source_signature != source_signature

        if values_changed:
            t_build = self._profile_start()
            cross_block_values, source_shape = self._build_cross_block_values(
                static_feature,
                external_memory_bank,
                target_hw=target_hw,
            )
            self._profile_add("build_values", t_build)
            cache_entry = BlockStageCache(
                cross_block_values=cross_block_values,
                source_shape=source_shape,
                source_signature=source_signature,
            )
            self.stage_cache = cache_entry

        cross_block_values = cache_entry.cross_block_values
        source_shape = cache_entry.source_shape

        cached_scores = cache_entry.residual_scores
        if cached_scores is None or not use_cache or values_changed:
            t_score = self._profile_start()
            queries = self.residual_pseudo_queries
            if self.score_reduction > 1:
                queries = queries[..., ::self.score_reduction]
            cross_for_score = self._project_for_score(cross_block_values)
            cross_for_score = self._add_pos_embed_to_score_sequence(cross_for_score, target_hw=target_hw)
            norm_cross_values = self.key_norm(cross_for_score)
            cached_scores = torch.einsum(
                "l d, s b t d -> l s b t",
                queries,
                norm_cross_values,
            )
            cache_entry.residual_scores = cached_scores
            self._profile_add("score_einsum", t_score)

        return cache_entry.cross_block_values, cached_scores, source_shape

    def _combine_with_online_softmax(
        self,
        query: torch.Tensor,
        cross_block_scores: torch.Tensor,
        cross_block_values: torch.Tensor,
        online_history_state: torch.Tensor | None,
        target_hw: tuple[int, int],
    ) -> torch.Tensor:
        """阶段2：在线融合固定源、外部历史与当前 stage 的在线历史。"""
        if online_history_state is None:
            cross_block_weights = F.softmax(cross_block_scores, dim=0)
            return self.aggregate_values(cross_block_weights, cross_block_values)

        partial_for_score = self._project_for_score(online_history_state)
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
        aggregated_partial = partial_weight.unsqueeze(-1) * online_history_state
        return aggregated_cross + aggregated_partial

    def aggregate_values(self, weights: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """根据注意力权重聚合值。"""
        return (weights.unsqueeze(-1) * values).sum(dim=0)

    def forward(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        external_memory_bank: MemoryBank | None,
        online_history_state: torch.Tensor | None,
        static_feature: torch.Tensor,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """单个残差块的 Block AttnRes 前向传播。"""
        t_total = self._profile_start()
        query = self._get_query(layer_idx)
        batch_size, channels, height, width = hidden_states.shape
        if channels != self.channels:
            raise ValueError(f"通道数不匹配，期望 {self.channels}，收到 {channels}")
        hidden_shape = (batch_size, channels, height, width)
        external_memory_states, external_memory_labels = self._export_external_memory(external_memory_bank)

        online_history_duplicates_static = self._is_same_feature_reference(static_feature, online_history_state)
        self._set_profile_source_summary(external_memory_labels, online_history_state, online_history_duplicates_static)

        if not external_memory_states and (online_history_state is None or online_history_duplicates_static):
            out = self._prepare_feature_for_attention(static_feature, target_hw=(height, width))
            self._profile_add("forward_total", t_total)
            if self.performance_mode:
                self._profile_steps += 1
                self._profile_report_if_needed()
            return out

        t_prepare = self._profile_start()
        cross_block_values, batched_scores, source_shape = self.prepare_cross_block_cache(
            static_feature=static_feature,
            external_memory_bank=external_memory_bank,
            target_hw=(height, width),
            use_cache=use_cache,
        )
        self._profile_add("prepare_cache", t_prepare)
        cross_block_scores = batched_scores[layer_idx]

        online_history_sequence = None
        if online_history_state is not None and not online_history_duplicates_static:
            t_partial = self._profile_start()
            online_history_state = self._prepare_feature_for_attention(
                online_history_state,
                target_hw=(height, width),
            )
            online_history_sequence, partial_shape = self._flatten_feature_map(online_history_state)
            self._check_spatial_shape(source_shape, partial_shape)
            self._profile_add("partial_prepare", t_partial)

        t_combine = self._profile_start()
        aggregated = self._combine_with_online_softmax(
            query=query,
            cross_block_scores=cross_block_scores,
            cross_block_values=cross_block_values,
            online_history_state=online_history_sequence,
            target_hw=(height, width),
        )
        self._profile_add("combine", t_combine)

        out = self._restore_feature_map(aggregated, hidden_shape)
        self._profile_add("forward_total", t_total)
        if self.performance_mode:
            self._profile_steps += 1
            self._profile_report_if_needed()
        return out

    def update_online_history_state(
        self,
        layer_output: torch.Tensor,
        online_history_state: torch.Tensor | None,
        online_history_steps: int,
    ) -> tuple[torch.Tensor, int]:
        """用最近块优先的方式更新当前 stage 的在线历史。

        版本说明：上一个版本这里使用在线均值，目的是控制值分支尺度；
        当前版本将块内工作记忆切换为最近块优先，用于给后续 block 提供新鲜上下文。
        """
        if online_history_state is None or online_history_steps <= 0:
            return layer_output, 1

        new_count = online_history_steps + 1
        return layer_output, new_count

    def finalize_export_history_state(
        self,
        stage_anchor_feature: torch.Tensor,
        online_history_state: torch.Tensor | None,
        export_history_alpha: float,
    ) -> torch.Tensor | None:
        """在 stage 结束时固化导出给下一 stage 的稳定历史摘要。"""
        self.reset_runtime_cache()
        if online_history_state is None:
            return stage_anchor_feature
        return torch.lerp(stage_anchor_feature, online_history_state, float(export_history_alpha))


