import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register
from .common import FrozenBatchNorm2d


def _load_matching_state_dict(model, state_dict):
    model_state = model.state_dict()
    matched_state = {}
    for key, value in state_dict.items():
        if key in model_state and tuple(model_state[key].shape) == tuple(value.shape):
            matched_state[key] = value
    return model.load_state_dict(matched_state, strict=False)


class DenseLayer(nn.Module):
    """DenseNet basic bottleneck layer: BN-ReLU-Conv1x1-BN-ReLU-Conv3x3."""

    def __init__(self, in_channels, growth_rate, bn_size=4, drop_rate=0.0):
        super().__init__()
        inner_channels = bn_size * growth_rate
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, inner_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(inner_channels)
        self.conv2 = nn.Conv2d(inner_channels, growth_rate, kernel_size=3, padding=1, bias=False)
        self.drop_rate = float(drop_rate)

    def forward(self, x):
        new_features = self.conv1(F.relu(self.bn1(x), inplace=True))
        new_features = self.conv2(F.relu(self.bn2(new_features), inplace=True))
        if self.drop_rate > 0.0:
            new_features = F.dropout(new_features, p=self.drop_rate, training=self.training)
        return torch.cat([x, new_features], dim=1)


class DenseBlock(nn.Module):
    """Dense block with progressive feature concatenation."""

    def __init__(self, num_layers, in_channels, growth_rate, bn_size=4, drop_rate=0.0):
        super().__init__()
        self.layers = nn.ModuleList()
        current_channels = int(in_channels)
        for _ in range(int(num_layers)):
            self.layers.append(
                DenseLayer(
                    in_channels=current_channels,
                    growth_rate=growth_rate,
                    bn_size=bn_size,
                    drop_rate=drop_rate,
                )
            )
            current_channels += int(growth_rate)
        self.out_channels = current_channels

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class TransitionLayer(nn.Module):
    """DenseNet transition layer: BN-ReLU-Conv1x1-AvgPool2d."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.out_channels = int(out_channels)

    def forward(self, x):
        x = self.conv(F.relu(self.bn(x), inplace=True))
        x = self.pool(x)
        return x


@register()
class DenseNetBackbone(nn.Module):
    """Detection-friendly full DenseNet backbone.

    This keeps the original DenseNet stem, four dense blocks, and three transition layers,
    then exposes three detector features at strides 8/16/32.
    """

    def __init__(
        self,
        growth_rate=32,
        block_config=(6, 12, 24, 16),
        num_init_features=64,
        bn_size=4,
        compression=0.5,
        drop_rate=0.0,
        return_idx=(0, 1, 2),
        freeze_at=-1,
        freeze_norm=False,
        pretrained=False,
        local_model_dir='weights/densenet',
        **kwargs,
    ):
        super().__init__()
        del local_model_dir, kwargs
        if len(block_config) != 4:
            raise ValueError(f'DenseNetBackbone 当前仅支持 4 个 dense blocks，收到 {block_config}')

        self.return_idx = [int(index) for index in return_idx]
        if any(index < 0 or index > 2 for index in self.return_idx):
            raise ValueError(f'return_idx 越界，DenseNetBackbone 仅支持 [0, 1, 2]，收到 {self.return_idx}')

        self.stem = nn.Sequential(
            nn.Conv2d(3, num_init_features, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(num_init_features),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        num_features = int(num_init_features)
        self.denseblock1 = DenseBlock(block_config[0], num_features, growth_rate, bn_size, drop_rate)
        num_features = self.denseblock1.out_channels
        trans1_channels = max(1, int(num_features * float(compression)))
        self.transition1 = TransitionLayer(num_features, trans1_channels)

        num_features = trans1_channels
        self.denseblock2 = DenseBlock(block_config[1], num_features, growth_rate, bn_size, drop_rate)
        num_features = self.denseblock2.out_channels
        trans2_channels = max(1, int(num_features * float(compression)))
        self.transition2 = TransitionLayer(num_features, trans2_channels)

        num_features = trans2_channels
        self.denseblock3 = DenseBlock(block_config[2], num_features, growth_rate, bn_size, drop_rate)
        num_features = self.denseblock3.out_channels
        trans3_channels = max(1, int(num_features * float(compression)))
        self.transition3 = TransitionLayer(num_features, trans3_channels)

        num_features = trans3_channels
        self.denseblock4 = DenseBlock(block_config[3], num_features, growth_rate, bn_size, drop_rate)
        num_features = self.denseblock4.out_channels
        self.norm5 = nn.BatchNorm2d(num_features)
        self.relu5 = nn.ReLU(inplace=True)

        self.feature_channels = [trans1_channels, trans2_channels, num_features]
        self.feature_strides = [8, 16, 32]
        self.out_channels = [self.feature_channels[index] for index in self.return_idx]
        self.out_strides = [self.feature_strides[index] for index in self.return_idx]

        self.freeze_at = int(freeze_at)
        if self.freeze_at >= 0:
            self._freeze_parameters(self.stem)
            if self.freeze_at >= 1:
                self._freeze_parameters(self.denseblock1)
                self._freeze_parameters(self.transition1)
            if self.freeze_at >= 2:
                self._freeze_parameters(self.denseblock2)
                self._freeze_parameters(self.transition2)
            if self.freeze_at >= 3:
                self._freeze_parameters(self.denseblock3)
                self._freeze_parameters(self.transition3)
                self._freeze_parameters(self.denseblock4)
                self._freeze_parameters(self.norm5)

        if freeze_norm:
            self._freeze_norm(self)

        if pretrained:
            if isinstance(pretrained, str) and pretrained:
                state = torch.load(pretrained, map_location='cpu')
                _load_matching_state_dict(self, state)
            else:
                raise ValueError('DenseNetBackbone 当前仅支持通过 checkpoint 路径加载 pretrained 权重')

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def _freeze_parameters(self, module: nn.Module):
        for parameter in module.parameters():
            parameter.requires_grad = False

    def _freeze_norm(self, module: nn.Module):
        if isinstance(module, nn.BatchNorm2d):
            module = FrozenBatchNorm2d(module.num_features)
        else:
            for name, child in module.named_children():
                frozen_child = self._freeze_norm(child)
                if frozen_child is not child:
                    setattr(module, name, frozen_child)
        return module

    def forward(self, x):
        x = self.stem(x)

        x = self.denseblock1(x)
        c3 = self.transition1(x)

        x = self.denseblock2(c3)
        c4 = self.transition2(x)

        x = self.denseblock3(c4)
        x = self.transition3(x)
        x = self.denseblock4(x)
        c5 = self.relu5(self.norm5(x))

        features = [c3, c4, c5]
        return [features[index] for index in self.return_idx]


def densenet121(**kwargs):
    kwargs.pop('num_classes', None)
    return DenseNetBackbone(growth_rate=32, block_config=(6, 12, 24, 16), num_init_features=64, **kwargs)


def densenet169(**kwargs):
    kwargs.pop('num_classes', None)
    return DenseNetBackbone(growth_rate=32, block_config=(6, 12, 32, 32), num_init_features=64, **kwargs)


def densenet201(**kwargs):
    kwargs.pop('num_classes', None)
    return DenseNetBackbone(growth_rate=32, block_config=(6, 12, 48, 32), num_init_features=64, **kwargs)


def densenet264(**kwargs):
    kwargs.pop('num_classes', None)
    return DenseNetBackbone(growth_rate=32, block_config=(6, 12, 64, 48), num_init_features=64, **kwargs)


if __name__ == '__main__':
    model = densenet121(return_idx=(0, 1, 2))
    x = torch.randn(2, 3, 512, 512)
    feats = model(x)
    print([tuple(feature.shape) for feature in feats])