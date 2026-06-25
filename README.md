# RAICOM 天气分类 (Weather Classification)

睿抗 CAIP 智海算法调优赛项 — 天气四分类（cloudy / rainy / snowy / sunny）

## 数据集

- **类别**: 4 类（cloudy, rainy, snowy, sunny）
- **总量**: 2472 张图片
- **分布**: cloudy=400 | rainy=741 | snowy=721 | sunny=610
- **来源**: `weather_dataset/` 目录

## 快速使用

```python
from main import predict

result = predict('weather_dataset/sunny/xxx.jpg')
print(result)  # 'sunny'
```

## 训练

```bash
python train.py
```

会自动生成 `best_model.pth`（FP32）和 `best_model_quantized.pth`（INT8 量化）。

## 环境依赖

- Python 3.13+
- PyTorch 2.12+
- torchvision 0.27+
- scikit-learn 1.7+
- Pillow, numpy

## 项目结构

```
├── dataset.py           # 数据加载、增强、划分
├── model.py             # EfficientNet-B0 / MobileNetV3-small + INT8量化
├── train.py             # 训练脚本（MixUp + EMA + SWA + 早停）
├── main.py              # 推理接口 predict(img)
├── verify_solution.py   # 评测模拟器
├── train_pseudo.py      # 伪标签训练
├── weather_dataset/     # 数据集目录
└── README.md
```

## License

MIT
