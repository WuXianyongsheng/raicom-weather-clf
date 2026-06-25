"""
dataset.py — 天气分类数据集模块
功能: 数据加载、增强、85/15 划分、WeightedRandomSampler 处理类别不平衡
"""
import os
import random
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import RandAugment


# 类别名称到索引的映射（4 分类）
CLASS_NAMES = ['cloudy', 'rainy', 'snowy', 'sunny']
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}


def find_dataset_root():
    """自动探测数据集根目录"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, 'weather_dataset'),
        os.path.join(script_dir, 'dataset'),
        os.path.join(script_dir, 'data'),
    ]
    for c in candidates:
        if os.path.isdir(c) and any(
            os.path.isdir(os.path.join(c, cls)) for cls in CLASS_NAMES
        ):
            return c
    raise FileNotFoundError(
        f"未找到数据集目录，请在以下位置之一放置 weather_dataset 文件夹: {candidates}"
    )


class WeatherDataset(Dataset):
    """天气分类数据集，从按类别命名的文件夹加载图片"""

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []  # [(img_path, label), ...]

        for cls_name in CLASS_NAMES:
            cls_dir = os.path.join(root_dir, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            for fname in sorted(os.listdir(cls_dir)):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    self.samples.append((
                        os.path.join(cls_dir, fname),
                        CLASS_TO_IDX[cls_name]
                    ))

        if not self.samples:
            raise RuntimeError(
                f"在 {root_dir} 下未找到任何图片文件"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


# 训练集增强（含抗反光/色差增强 + RandAugment 自动增强）
# RandAugment: 随机选择 2 种增强操作，强度 9，大幅提升泛化性
# RandomErasing: 随机遮挡部分区域，抗过拟合
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    # 抗反光/色差增强: 调整亮度、对比度、饱和度、色相
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.15),
    transforms.RandomApply([transforms.GaussianBlur(3)], p=0.2),
    transforms.RandAugment(num_ops=2, magnitude=9),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.1),
])

# 验证/测试集变换（仅中心裁剪+归一化）
val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def split_dataset(dataset, val_ratio=0.15, seed=42):
    """按 85/15 划分训练集和验证集（分层采样保持类别比例）"""
    # 按标签分组
    label_to_indices = {}
    for idx, (_, label) in enumerate(dataset.samples):
        label_to_indices.setdefault(label, []).append(idx)

    train_indices, val_indices = [], []
    rng = random.Random(seed)
    for label, indices in label_to_indices.items():
        rng.shuffle(indices)
        split = int(len(indices) * val_ratio)
        val_indices.extend(indices[:split])
        train_indices.extend(indices[split:])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    # 保存索引映射供 WeightedSampler 使用
    train_dataset.dataset_full = dataset
    train_dataset.indices_for_sampler = train_indices

    return train_dataset, val_dataset


def build_dataloaders(batch_size=32, val_ratio=0.15, num_workers=0, seed=42):
    """
    构建训练/验证 DataLoader
    - 训练集使用 WeightedRandomSampler 缓解类别不平衡
    - num_workers: Windows 下默认 0（多进程会卡死），Linux/macOS 可设为 2-4

    Windows 兼容说明:
    Windows 下 DataLoader 多进程使用 spawn 模式会阻塞训练,
    故默认 num_workers=0。CPU 环境无需 pin_memory，设为 False 避免警告。
    """
    root = find_dataset_root()
    full_dataset = WeatherDataset(root, transform=train_transform)
    _ = WeatherDataset(root, transform=val_transform)  # 仅验证路径

    train_subset, val_subset = split_dataset(full_dataset, val_ratio, seed)

    # 计算权重用于 WeightedRandomSampler
    train_labels = [full_dataset.samples[i][1] for i in train_subset.indices]
    label_counts = torch.bincount(torch.tensor(train_labels), minlength=NUM_CLASSES)
    weights = 1.0 / label_counts.float()
    sample_weights = weights[train_labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=True,
    )

    # 验证集同样重建（用训练集的 transform 不匹配，需要单独加载）
    val_dataset = WeatherDataset(root, transform=val_transform)
    val_subset_final = Subset(val_dataset, val_subset.indices)
    val_loader = DataLoader(
        val_subset_final,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )

    print(f"数据集总样本数: {len(full_dataset)}")
    print(f"训练集: {len(train_subset)}  |  验证集: {len(val_subset)}")
    class_counts = torch.bincount(torch.tensor(train_labels), minlength=NUM_CLASSES)
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name}: train={int(class_counts[i])}")

    return train_loader, val_loader, NUM_CLASSES


if __name__ == '__main__':
    train_loader, val_loader, _ = build_dataloaders(batch_size=16)
    print("DataLoader 验证成功!")
    for images, labels in train_loader:
        print(f"Batch shape: {images.shape}, labels: {labels.shape}")
        break
