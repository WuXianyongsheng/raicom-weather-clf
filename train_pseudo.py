"""
train_pseudo.py — 伪标签训练
先用 85% 数据训练，预测 15% 验证集作为伪标签，
合并后在 100% 数据上重新训练。
"""
import torch
from dataset import build_dataloaders, WeatherDataset, split_dataset, train_transform, val_transform, find_dataset_root, CLASS_NAMES
from train import train_one_epoch, validate, compute_macro_f1, FocalLoss
from model import build_model, quantize_model
from copy import deepcopy
import time
import numpy as np
from torch.utils.data import Subset, DataLoader


def main():
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    BATCH_SIZE = 32
    EPOCHS = 40
    LR = 1e-3
    MODEL_TYPE = 'efficientnet'
    NUM_WORKERS = 0
    print(f"设备: {DEVICE}, 模型: {MODEL_TYPE}")

    # 第 1 步: 正常训练 85% 数据
    print("\n[1/3] 第一阶段: 正常 85/15 训练...")
    train_loader, val_loader, _ = build_dataloaders(
        batch_size=BATCH_SIZE, val_ratio=0.15, num_workers=NUM_WORKERS
    )
    model = build_model(num_classes=4, pretrained=True, model_type=MODEL_TYPE).to(DEVICE)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

    best_f1 = 0.0
    best_state = None
    for epoch in range(1, 31):
        if epoch <= 3:
            for pg in optimizer.param_groups:
                pg['lr'] = LR * epoch / 3
        train_loss, train_f1 = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_f1 = validate(model, val_loader, criterion, DEVICE)
        if epoch > 3:
            scheduler.step()
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = deepcopy(model.state_dict())
        print(f"Epoch {epoch:2d}/30 | Train F1: {train_f1:.4f} | Val F1: {val_f1:.4f} | Best: {best_f1:.4f}")

    # 第 2 步: 为验证集打伪标签
    print(f"\n[2/3] 生成伪标签 (Val F1={best_f1:.4f})...")
    model.load_state_dict(best_state)
    model.eval()

    root = find_dataset_root()
    full_dataset = WeatherDataset(root, transform=train_transform)
    _, val_indices = split_dataset(full_dataset, val_ratio=0.15)
    val_dataset = WeatherDataset(root, transform=train_transform)

    pseudo_labels = []
    with torch.no_grad():
        for idx in val_indices:
            img, _ = val_dataset[idx]
            out = model(img.unsqueeze(0).to(DEVICE))
            pred = torch.argmax(out, dim=1).item()
            pseudo_labels.append(pred)

    # 第 3 步: 在 100% 数据上重新训练
    print(f"\n[3/3] 第二阶段: 在 100% 数据上重新训练...")
    all_indices = list(range(len(full_dataset)))
    for i in val_indices:
        full_dataset.samples[i] = (full_dataset.samples[i][0], pseudo_labels[val_indices.index(i)])

    full_loader = DataLoader(
        Subset(full_dataset, all_indices),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, drop_last=True
    )

    val_orig = WeatherDataset(root, transform=val_transform)
    val_full_loader = DataLoader(
        Subset(val_orig, val_indices),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
    )

    model2 = build_model(num_classes=4, pretrained=True, model_type=MODEL_TYPE).to(DEVICE)
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=LR * 0.5, weight_decay=1e-4)
    scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer2, T_max=EPOCHS)

    best_f2 = 0.0
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_f1 = train_one_epoch(model2, full_loader, criterion, optimizer2, DEVICE)
        val_loss, val_f2 = validate(model2, val_full_loader, criterion, DEVICE)
        scheduler2.step()
        if val_f2 > best_f2:
            best_f2 = val_f2
            torch.save(model2.state_dict(), 'best_model.pth')
        print(f"Fine-tune Epoch {epoch:2d}/{EPOCHS} | Train F1: {train_f1:.4f} | Val F1: {val_f2:.4f} | Best: {best_f2:.4f}")

    print(f"\n最终 F1: {best_f2:.4f} (第一阶段: {best_f1:.4f})")


if __name__ == '__main__':
    main()
