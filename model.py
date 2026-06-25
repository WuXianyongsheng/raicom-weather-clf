"""
model.py — 天气分类模型定义
功能: 支持 MobileNetV3-small / EfficientNet-B0 轻量级模型，支持 INT8 量化推理加速
"""
import torch
import torch.nn as nn
from torchvision.models import (
    mobilenet_v3_small, MobileNet_V3_Small_Weights,
    efficientnet_b0, EfficientNet_B0_Weights,
)


def build_model(num_classes=4, pretrained=True, model_type='efficientnet'):
    """
    构建分类模型
    - efficientnet: EfficientNet-B0 (~5.3M 参数)，精度更高
    - mobilenet: MobileNetV3-small (~1M 参数)，速度更快
    """
    if model_type == 'mobilenet':
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = mobilenet_v3_small(weights=weights)
        in_features = model.classifier[0].in_features
        model.classifier = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes),
        )
    else:
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes),
        )
    return model


def quantize_model(model):
    """对模型进行 INT8 动态量化，加速 CPU 推理"""
    model.eval()
    model.cpu()
    quantized_model = torch.quantization.quantize_dynamic(
        model,
        qconfig_spec={nn.Linear: torch.quantization.default_dynamic_qconfig},
        dtype=torch.qint8,
        inplace=False,
    )
    return quantized_model


def get_model_size(model):
    """估算模型参数量和大小"""
    param_count = sum(p.numel() for p in model.parameters())
    size_mb = param_count * 4 / (1024 * 1024)
    return param_count, size_mb


if __name__ == '__main__':
    for t in ['mobilenet', 'efficientnet']:
        model = build_model(num_classes=4, pretrained=False, model_type=t)
        param_count, size_mb = get_model_size(model)
        dummy = torch.randn(1, 3, 224, 224)
        out = model(dummy)
        print(f"[{t}] 参数量: {param_count:,} ({size_mb:.2f} MB) -> 输出: {out.shape}")
