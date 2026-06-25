"""
verify_solution.py — 官方评测机模拟器
功能: 生成 50 次单帧推理，评估最大/P95/平均延迟，验证输出合法性
"""
import os
import time
import random
import numpy as np
from PIL import Image

from main import predict, CLASS_NAMES


def collect_test_images(count=60):
    """从数据集目录收集测试图片"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    test_dir = os.path.join(script_dir, 'weather_dataset')

    images = []
    for root, _, files in os.walk(test_dir):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                images.append(os.path.join(root, f))
    random.shuffle(images)
    return images[:count]


def main():
    print("=" * 60)
    print("睿抗 CAIP 智海算法调优 — 评测模拟器")
    print("=" * 60)

    # 收集测试图片
    test_images = collect_test_images(60)
    if len(test_images) < 50:
        print(f"警告: 仅找到 {len(test_images)} 张测试图片，需要至少 50 张")
        return

    print(f"\n测试图片总数: {len(test_images)}")
    print(f"有效类别: {CLASS_NAMES}")

    # 预热: 首次推理包含模型初始化开销，不计入统计
    print("\n[预热] 执行 3 次推理...")
    for img_path in test_images[:3]:
        _ = predict(img_path)
    print("预热完成\n")

    # 正式测试 50 次单帧推理
    NUM_TRIALS = 50
    latencies = []
    predictions = []
    all_valid = True

    print(f"[测试] 执行 {NUM_TRIALS} 次单帧推理...")
    for i in range(NUM_TRIALS):
        img_path = test_images[i % len(test_images)]

        start = time.time()
        result = predict(img_path)
        elapsed = (time.time() - start) * 1000  # ms

        latencies.append(elapsed)
        predictions.append(result)

        # 验证输出是否在合法类别内
        if result not in CLASS_NAMES:
            print(f"  [{i+1}] 非法输出: '{result}' (路径: {img_path})")
            all_valid = False

    # 统计分析
    latencies = np.array(latencies)
    avg_lat = np.mean(latencies)
    max_lat = np.max(latencies)
    p95_lat = np.percentile(latencies, 95)
    min_lat = np.min(latencies)
    median_lat = np.median(latencies)

    # 统计预测分布
    from collections import Counter
    pred_dist = Counter(predictions)

    print("\n" + "=" * 60)
    print("评测结果")
    print("=" * 60)
    print(f"\n[延迟统计] (单位: ms)")
    print(f"  平均延迟:     {avg_lat:8.2f} ms")
    print(f"  中位数延迟:   {median_lat:8.2f} ms")
    print(f"  P95 延迟:     {p95_lat:8.2f} ms")
    print(f"  最大延迟:     {max_lat:8.2f} ms")
    print(f"  最小延迟:     {min_lat:8.2f} ms")
    print(f"  标准差:       {np.std(latencies):8.2f} ms")

    print(f"\n[预测分布]")
    for cls in CLASS_NAMES:
        count = pred_dist.get(cls, 0)
        pct = count / NUM_TRIALS * 100
        bar = "#" * count
        print(f"  {cls:10s}: {count:3d}/{NUM_TRIALS} ({pct:5.1f}%) {bar}")

    print(f"\n[合法性验证]")
    print(f"  所有输出合法: {'[通过]' if all_valid else '[失败]'}")

    print(f"\n[性能判定]")
    if avg_lat < 100:
        print(f"  平均延迟 {avg_lat:.1f}ms < 100ms [通过]")
    else:
        print(f"  平均延迟 {avg_lat:.1f}ms >= 100ms [需优化]")

    # 生成详细报告
    print(f"\n[延迟分布]")
    thresholds = [10, 20, 30, 50, 80, 100, 150, 200]
    for t in thresholds:
        count = int(np.sum(latencies <= t))
        bar = "#" * (count // 2)
        print(f"  <= {t:3d}ms: {count:3d}/{NUM_TRIALS} {bar}")

    print("\n" + "=" * 60)
    if avg_lat < 100 and all_valid:
        print("总体判定: 通过 [满足所有要求]")
    else:
        print("总体判定: 需要优化 [不满足要求]")
    print("=" * 60)


if __name__ == '__main__':
    main()
