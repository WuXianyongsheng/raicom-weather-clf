"""
train.py — 天气分类模型训练脚本（优化版 v2）
功能: 支持 EfficientNet-B0 / MobileNetV3-small
      Warmup + CosineAnnealingWarmRestarts | MixUp | EMA | SWA | 早停
"""
import os
import time
import numpy as np
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from dataset import build_dataloaders, NUM_CLASSES
from model import build_model, quantize_model


def compute_macro_f1(labels, preds):
    return f1_score(labels, preds, average='macro', zero_division=0)


# ========== MixUp ==========
def mixup_data(x, y, alpha=0.2):
    """混合两张图片和标签"""
    lam = np.random.beta(alpha, alpha)
    index = torch.randperm(x.size(0))
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ========== EMA ==========
class ModelEMA:
    """指数移动平均 — 每个 step 平滑更新权重副本"""
    def __init__(self, model, decay=0.999):
        self.ema_model = deepcopy(model)
        self.decay = decay
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    def update(self, model):
        with torch.no_grad():
            for ema_p, p in zip(self.ema_model.parameters(), model.parameters()):
                ema_p.lerp_(p, 1 - self.decay)


class FocalLoss(nn.Module):
    """Focal Loss — 聚焦难样本，缓解类别不平衡"""
    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        return focal_loss.mean() if self.reduction == 'mean' else focal_loss.sum()


def train_one_epoch(model, loader, criterion, optimizer, device, ema=None, use_mixup=True, scaler=None):
    model.train()
    total_loss = 0
    all_labels, all_preds = [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        with torch.amp.autocast('cuda', enabled=scaler is not None):
            clean_images = images  # 保存原图用于后续 F1 评估
            if use_mixup:
                images, labels_a, labels_b, lam = mixup_data(images, labels)
                outputs = model(images)
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        # EMA: 每个 step 更新平滑权重
        if ema is not None:
            ema.update(model)

        total_loss += loss.item() * images.size(0)

        # F1 评估：MixUp 时用原图重新推理，避免混合图污染指标
        if use_mixup:
            with torch.no_grad():
                clean_outputs = model(clean_images)
                preds = torch.argmax(clean_outputs, dim=1)
        else:
            preds = torch.argmax(outputs, dim=1)
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    f1 = compute_macro_f1(all_labels, all_preds)
    return avg_loss, f1


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_labels, all_preds = [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, dim=1)
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    f1 = compute_macro_f1(all_labels, all_preds)
    return avg_loss, f1


def main():
    # ============ 超参数 ============
    BATCH_SIZE = 128
    EPOCHS = 80
    LR = 1e-3
    WEIGHT_DECAY = 1e-4
    NUM_WORKERS = 2
    MODEL_TYPE = 'efficientnet'  # 'efficientnet' 或 'mobilenet'
    USE_FOCAL_LOSS = True        # True=Focal Loss, False=LabelSmoothing
    USE_MIXUP = True             # 启用 MixUp
    USE_EMA = True               # 启用 EMA
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"设备: {DEVICE}")
    print(f"模型: {MODEL_TYPE}, Batch: {BATCH_SIZE}, Epochs: {EPOCHS}, LR: {LR}")
    print(f"MixUp: {USE_MIXUP}, EMA: {USE_EMA}, FocalLoss: {USE_FOCAL_LOSS}")

    # ============ 数据加载 ============
    print("\n[1/5] 加载数据...")
    train_loader, val_loader, _ = build_dataloaders(
        batch_size=BATCH_SIZE, val_ratio=0.15, num_workers=NUM_WORKERS
    )

    # 统计类别权重（用于 Focal Loss alpha 参数）
    train_labels = []
    for _, labels in train_loader:
        train_labels.extend(labels.numpy())
    class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)
    alpha_weights = 1.0 / class_counts
    alpha_weights = alpha_weights / alpha_weights.sum() * NUM_CLASSES
    alpha_tensor = torch.tensor(alpha_weights, dtype=torch.float).to(DEVICE)

    # ============ 模型构建 ============
    print("\n[2/5] 构建模型...")
    model = build_model(num_classes=NUM_CLASSES, pretrained=True, model_type=MODEL_TYPE)
    model = model.to(DEVICE)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {param_count:,}")

    # 两阶段训练: 冻结 backbone，只训练分类头
    for name, param in model.named_parameters():
        if 'classifier' not in name:
            param.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"两阶段训练: 分类头 {trainable:,} 参数可训练, backbone {frozen:,} 参数冻结 (epoch 6 解冻)")

    # ============ 损失函数与优化器 ============
    if USE_FOCAL_LOSS:
        criterion = FocalLoss(gamma=2.0, alpha=alpha_tensor)
        print("使用 Focal Loss (gamma=2.0)")
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        print("使用 CrossEntropy + LabelSmoothing(0.1)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # CosineAnnealingWarmRestarts: 每 T_0=10 epoch 重启 LR，周期逐渐加倍
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )

    # EMA 初始化（延迟到 backbone 解冻后）
    ema = None
    if USE_EMA:
        print("EMA 将在 backbone 解冻后初始化（epoch 6）")

    # AMP 混合精度 (仅 CUDA 有效)
    scaler = torch.amp.GradScaler('cuda') if DEVICE.type == 'cuda' else None
    if scaler:
        print("启用 AMP 混合精度训练")

    # ============ 训练循环 ============
    print(f"\n[3/5] 开始训练 ({EPOCHS} epochs)...")
    start_time = time.time()
    best_f1 = 0.0
    best_model_state = None
    no_improve_epochs = 0
    early_stop_patience = 12

    # SWA: 保存后 15 个 epoch 的权重用于平均
    swa_checkpoints = []
    swa_start_epoch = max(EPOCHS - 15, 1)

    for epoch in range(1, EPOCHS + 1):
        # Warmup: 前 3 个 epoch 线性升温
        warmup_epochs = 3
        if epoch <= warmup_epochs:
            lr_scale = epoch / warmup_epochs
            for pg in optimizer.param_groups:
                pg['lr'] = LR * lr_scale

        # epoch 6 解冻 backbone，重建优化器（分类头小学习率，backbone 更小学习率）
        if epoch == 6:
            for name, param in model.named_parameters():
                if 'classifier' not in name:
                    param.requires_grad = True
            optimizer = torch.optim.AdamW([
                {'params': model.classifier.parameters(), 'lr': LR * 0.5},
                {'params': [p for n, p in model.named_parameters() if 'classifier' not in n], 'lr': LR * 0.1},
            ], weight_decay=WEIGHT_DECAY)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=8, T_mult=2
            )
            print(f"  >>> epoch 6: 解冻 backbone（分类头 LR={LR*0.5}, backbone LR={LR*0.1}）")
            # EMA: backbone 解冻后才初始化，避免混合不同权重空间
            if USE_EMA and ema is None:
                ema = ModelEMA(model, decay=0.999)
                print(f"  >>> EMA 已初始化 (decay=0.999)")

        train_loss, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE,
            ema=ema, use_mixup=USE_MIXUP, scaler=scaler
        )
        val_loss, val_f1 = validate(model, val_loader, criterion, DEVICE)

        # WarmRestart: 每个 epoch 都 step（内部自动处理重启）
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        # 保存最佳模型
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_model_state = deepcopy(model.state_dict())
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        # SWA: 收集后期 checkpoints
        if epoch >= swa_start_epoch:
            swa_checkpoints.append(deepcopy(model.state_dict()))

        elapsed = time.time() - start_time
        print(
            f"Epoch {epoch:2d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} F1: {train_f1:.4f} | "
            f"Val Loss: {val_loss:.4f} F1: {val_f1:.4f} | "
            f"LR: {current_lr:.2e} | "
            f"Best: {best_f1:.4f} | "
            f"Time: {elapsed:.0f}s"
        )

        # 早停
        if no_improve_epochs >= early_stop_patience:
            print(f"\n早停触发: {early_stop_patience} 轮未提升")
            break

    total_time = time.time() - start_time
    print(f"\n[4/5] 训练完成! 总耗时: {total_time:.0f}s")
    print(f"最佳验证 Macro F1: {best_f1:.4f}")

    # ============ EMA 评估 ============
    if ema is not None:
        print("\n[EMA] 用 EMA 权重评估...")
        model.load_state_dict(ema.ema_model.state_dict())
        _, ema_f1 = validate(model, val_loader, criterion, DEVICE)
        print(f"EMA 权重的 Val F1: {ema_f1:.4f}  最佳 Val F1: {best_f1:.4f}")
        if ema_f1 > best_f1:
            best_f1 = ema_f1
            best_model_state = deepcopy(ema.ema_model.state_dict())
            print("EMA 权重胜出！")

    # ============ SWA 权值平均 ============
    if len(swa_checkpoints) >= 3:
        print(f"\n[SWA] 对后 {len(swa_checkpoints)} 个 epoch 的权重取平均...")
        swa_state = deepcopy(swa_checkpoints[-1])
        for key in swa_state:
            for ckpt in swa_checkpoints[-2::-1]:
                swa_state[key] += ckpt[key]
            swa_state[key] = swa_state[key] / len(swa_checkpoints)

        model.load_state_dict(swa_state)
        model.eval()
        _, swa_f1 = validate(model, val_loader, criterion, DEVICE)
        print(f"SWA 权重的 Val F1: {swa_f1:.4f}  最佳 Val F1: {best_f1:.4f}")
        if swa_f1 > best_f1:
            best_f1 = swa_f1
            best_model_state = swa_state
            print("SWA 权重胜出！")
        else:
            model.load_state_dict(best_model_state)
    else:
        model.load_state_dict(best_model_state)

    model.eval()
    model.cpu()

    torch.save(model.state_dict(), 'best_model.pth')
    print("已保存: best_model.pth (FP32 权重)")

    quantized = quantize_model(model)
    torch.save(quantized.state_dict(), 'best_model_quantized.pth')
    print("已保存: best_model_quantized.pth (INT8 动态量化权重)")

    torch.save(model, 'best_model_full.pth')
    print("已保存: best_model_full.pth (完整 FP32 模型)")

    print("\n训练完成！")


if __name__ == '__main__':
    main()
