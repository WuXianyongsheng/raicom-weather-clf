====================================================================
 睿抗 CAIP 智海算法调优（天气分类）赛项 — 项目文档
====================================================================
最后更新: 2026-06-19

一、项目概述
============
端到端 PyTorch 天气四分类深度学习方案。
使用 EfficientNet-B0 / MobileNetV3-small 轻量级模型，
CPU 推理，满足竞赛 <100ms 延迟要求。

二、当前进度（100%）
=====================
[代码] 全部 6 个核心文件已完成并验证可运行
[训练] MobileNetV3-small 最佳 Val Macro F1 = 0.9472（30 epoch, CPU）
[推理] 平均延迟 34.67ms（INT8 量化），远低于 100ms 要求
[验证] 输出 100% 合法，P95 延迟 66.27ms

三、文件清单与职责
===================
dataset.py         数据加载/85-15分层划分/增强/RandAugment/WeightedSampler
model.py           模型定义（EfficientNet-B0 / MobileNetV3-small）/ INT8量化
train.py           训练主脚本（MixUp+EMA+SWA+WarmRestart+早停）/ 导出 best_model.pth
main.py            竞赛推理接口 / 模块级模型加载 / predict(img) 单帧推理
verify_solution.py 评测模拟器 / 50次推理 / 统计P95/平均/最大延迟
train_pseudo.py    伪标签训练脚本（可选优化，用100%数据训练）

四、数据集
===========
路径: ./weather_dataset/
类别: 4 类（实际数据无 foggy，已按 4 类处理）
总量: 2472 张
分布: cloudy=400 | rainy=741 | snowy=721 | sunny=610  ← 类别不平衡
划分: 训练集 2102 张（85%） | 验证集 370 张（15%）   ← 分层采样
尺寸: 不统一（600x400 ~ 1920x1080），统一缩放到 224x224

五、已实现的技术方案
=====================
[数据增强]
  - RandomResizedCrop(0.7~1.0) + RandomHorizontalFlip
  - ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.15)
  - GaussianBlur(p=0.2)  +  RandAugment(num_ops=2, magnitude=9)
  - RandomErasing(p=0.1)  +  MixUp(alpha=0.2)

[模型]
  - 主选: EfficientNet-B0（4.3M 参数，16.5MB）
  - 备选: MobileNetV3-small（1M 参数，3.8MB）
  - 推理: INT8 动态量化（全连接层 int8 矩阵乘，加速 2~3x）

[训练策略]
  - Warmup(3 epoch) + CosineAnnealingWarmRestarts(T_0=10, T_mult=2)
  - AdamW(lr=1e-3, weight_decay=1e-4) + LabelSmoothing(0.1) / Focal Loss
  - EMA 指数移动平均（decay=0.998，每个 step 更新）
  - SWA 后 15 epoch 权值平均
  - EarlyStopping(patience=8)
  - WeightedRandomSampler 缓解类别不平衡

六、使用方式
=============
  训练:  python train.py                   # 自动生成 best_model.pth
  验证:  python verify_solution.py          # 测延迟+合法性
  单图:  python -c "from main import predict; print(predict('图片路径'))"
  批量:  python -c "
           from main import predict
           import os
           for f in os.listdir('测试目录'):
               print(f, predict(f))
         "
  伪标签: python train_pseudo.py

七、环境依赖（CPU）
===================
  Python 3.13.5
  PyTorch 2.12.1+cpu
  torchvision 0.27.1+cpu
  scikit-learn 1.7.0
  Pillow 11.1.0
  numpy 2.2.1
  tqdm 4.67.1

八、可改进点（按性价比排序）
=============================
等级说明: ★★★ = 高收益低代价  |  ★★ = 中等  |  ★ = 低优先级

--- 可立即实施 ---

★★★ 两阶段训练
     先冻结 backbone 只训分类头 5 epoch，再解冻全网络微调。
     防止随机分类头初期破坏预训练特征。
     预期: +0.01~0.02 F1
     改法: 在 train.py optimizer 初始化后添加冻结代码，epoch 循环内 epoch=5 时解冻

★★★ LR Finder 学习率寻优
     用 torch-lr-finder 库扫描最佳学习率，替换当前固定 1e-3。
     预期: +0.005~0.015 F1
     命令: pip install torch-lr-finder && python -c "from torch_lr_finder import LRFinder; ..."

★★★ 增大训练轮数
     当前 50 epoch + 早停，平均约 35 epoch 触发。
     可尝试 100 epoch + 更强正则（增大 weight_decay 到 3e-4）。
     预期: +0~0.01 F1（取决于早停时机）

--- 条件允许时实施 ---

★★ 更换更大模型
     EfficientNet-B1/B2（精度更高，推理更慢）。
     需要验证 INT8 量化后推理延迟是否仍 < 100ms。
     预期: +0.01~0.02 F1

★★ TTA 测试时增强
     推理时对同一张图做多次增强取平均结果。
     注意: 延迟会乘以倍数（如 5 次增强 × 5 倍延迟），需优化。
     预期: +0.005~0.015 F1

★★ ONNX Runtime 加速
     导出 ONNX 格式 + onnxruntime 推理，可能比 PyTorch 快 20~50%。
     改法: torch.onnx.export() 导出，onnxruntime 加载推理。
     注意: 需安装 onnx 和 onnxruntime 包

--- 低优先级 / 硬件受限 ---

★ 模型集成
     多个不同初始化模型投票/平均。竞赛可能只接受单模型，需确认规则。
     预期: +0.01~0.03 F1

★ 检查数据质量
     数据集可能存在少量标注错误，人工抽检修正。
     预期: 取决于数据质量

★ AMP 混合精度训练
     只有 CUDA GPU 才有效，当前 CPU 环境无效。

★ 模型剪枝
     进一步减小模型体积和推理延迟，但当前 34ms 已远低于 100ms 要求。

九、性能基线（对比参考）
=========================
配置                               | Val F1  | 平均延迟
-----------------------------------|---------|----------
MobileNetV3-small + 基础增强       | 0.9472  | ~35ms
EfficientNet-B0 + 基础增强         | 待测    | ~50ms（预估）
EfficientNet-B0 + MixUp+EMA+WR     | 待测    | ~50ms（预估）
EfficientNet-B0 + 两阶段训练       | 待测    | ~50ms（预估）
EfficientNet-B1（如有.）            | 待测    | ~80ms（预估）

十、提交文件
=============
main.py         竞赛推理接口（必须）
best_model.pth  模型权重文件（必须）
