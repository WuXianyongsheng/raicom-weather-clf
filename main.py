"""
main.py — 睿抗 CAIP 智海算法调优赛题推理接口
===== 必须包含 predict(img) 函数 =====
功能: 加载量化模型，实现极速单帧推理

设计要点:
1. 模型在【模块作用域】加载，避免 predict() 内重复 init
2. 使用 torch.no_grad() 禁用梯度计算
3. 使用 INT8 动态量化模型加速 CPU 推理
4. 图片预处理自动适应不同尺寸
"""
import os
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms

from model import build_model, quantize_model

# ---------- 全局配置 ----------
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 4
CLASS_NAMES = ['cloudy', 'rainy', 'snowy', 'sunny']

# ---------- 图片预处理 ----------
# 与训练时 val_transform 保持一致
_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _load_model():
    """
    加载最佳模型。
    优先尝试加载量化模型提高速度，回退到 FP32 模型。
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # 尝试加载经过验证的最佳模型
    model_paths = [
        os.path.join(script_dir, 'best_model_full.pth'),    # 完整 FP32 模型
        os.path.join(script_dir, 'best_model.pth'),         # 仅 state_dict
    ]

    model = None
    for path in model_paths:
        if os.path.exists(path):
            try:
                model = torch.load(path, map_location='cpu', weights_only=False)
                if isinstance(model, dict):  # 仅 state_dict
                    base_model = build_model(num_classes=NUM_CLASSES, pretrained=False)
                    base_model.load_state_dict(model)
                    model = base_model
                print(f"模型加载成功: {path}")
                break
            except Exception as e:
                print(f"加载 {path} 失败: {e}")

    if model is None:
        raise FileNotFoundError(
            f"未找到模型文件，请确保 best_model.pth 存在于 {script_dir} 中"
        )

    model.eval()
    model.to(DEVICE)

    # CPU 模式下应用 INT8 动态量化加速推理
    if DEVICE.type == 'cpu':
        try:
            model = quantize_model(model)
            print("已应用 INT8 动态量化 (CPU 推理加速)")
        except Exception as e:
            print(f"量化失败，使用 FP32 推理: {e}")

    return model


# ---------- 模块级模型加载 ----------
# 关键: 在模块作用域加载模型，避免 predict() 内重复初始化
_MODEL = _load_model()
print(f"推理设备: {DEVICE}, 类别数: {NUM_CLASSES}")


def predict(img):
    """
    官方评测接口 —— 单帧天气分类推理

    参数:
        img: PIL.Image 对象 或 图片文件路径 (str)

    返回:
        str: 预测的天气类别名称 (cloudy/rainy/snowy/sunny)

    优化说明:
        - torch.no_grad(): 禁用梯度图构建，减少内存和计算
        - 模型全程 eval 模式，禁用 Dropout/BatchNorm 训练行为
        - INT8 量化: 全连接层使用 int8 矩阵乘，CPU 推理提速约 2-3x
    """
    # 统一输入为 PIL Image
    if isinstance(img, str):
        img = Image.open(img).convert('RGB')
    elif not isinstance(img, Image.Image):
        raise TypeError("img 必须是 PIL.Image 或文件路径字符串")

    # 预处理
    tensor = _transform(img).unsqueeze(0).to(DEVICE)

    # 推理 (no_grad 禁用了梯度计算, AMP 半精度需 CUDA, CPU 下直接用 FP32)
    with torch.no_grad():
        outputs = _MODEL(tensor)
        pred_idx = torch.argmax(outputs, dim=1).item()

    return CLASS_NAMES[pred_idx]


# ---------- 简易自测 ----------
if __name__ == '__main__':
    import time

    # 在数据集目录中找一张测试图片
    test_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weather_dataset')
    test_images = []
    for root, _, files in os.walk(test_dir):
        for f in files:
            if f.lower().endswith(('.jpg', '.png')):
                test_images.append(os.path.join(root, f))
            if len(test_images) >= 5:
                break
        if len(test_images) >= 5:
            break

    if test_images:
        print("\n单帧推理测试:")
        for path in test_images:
            start = time.time()
            result = predict(path)
            elapsed = (time.time() - start) * 1000
            print(f"  {os.path.basename(path):20s} -> {result:8s} ({elapsed:.1f}ms)")
    else:
        print("未找到测试图片")
