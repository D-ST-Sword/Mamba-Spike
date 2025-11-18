#!/usr/bin/env python3
"""
Check current CIFAR10-DVS training status
检查CIFAR10-DVS训练状态
"""

import os
import glob
import json
from datetime import datetime
from pathlib import Path

def check_status():
    """Check the current status of training"""
    print("\n" + "="*70)
    print("CIFAR10-DVS 训练状态检查 / Training Status Check")
    print("="*70 + "\n")

    # 1. Check if results directory exists
    results_dirs = glob.glob("results/cifar10dvs_*")

    if not results_dirs:
        print("❌ 未找到训练目录 / No training directory found")
        print("\n提示: 训练可能还未开始或依赖正在安装")
        print("Hint: Training may not have started yet or dependencies are installing")
        return

    results_dir = max(results_dirs, key=os.path.getctime)
    dir_name = os.path.basename(results_dir)

    print(f"✓ 找到训练目录 / Training directory found:")
    print(f"   {dir_name}\n")

    # 2. Check config
    config_path = os.path.join(results_dir, 'config.json')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        print("📋 训练配置 / Training Configuration:")
        print(f"   Dataset: {config.get('dataset')}")
        print(f"   Batch Size: {config.get('batch_size')}")
        print(f"   Learning Rate: {config.get('lr')}")
        print(f"   Max Epochs: {config.get('max_epochs')}")
        print(f"   Target Accuracy: {config.get('target_accuracy')}%")
        print(f"   Device: {config.get('device')}")
        print()

    # 3. Check checkpoints
    best_path = os.path.join(results_dir, 'checkpoint_best.pth')
    latest_path = os.path.join(results_dir, 'checkpoint_latest.pth')

    print("📁 检查点 / Checkpoints:")
    if os.path.exists(best_path):
        size_mb = os.path.getsize(best_path) / 1e6
        mtime = datetime.fromtimestamp(os.path.getmtime(best_path))
        print(f"   ✓ Best model: {size_mb:.1f} MB (updated: {mtime.strftime('%H:%M:%S')})")
    else:
        print(f"   ⏳ Best model: Not yet saved")

    if os.path.exists(latest_path):
        size_mb = os.path.getsize(latest_path) / 1e6
        mtime = datetime.fromtimestamp(os.path.getmtime(latest_path))
        print(f"   ✓ Latest model: {size_mb:.1f} MB (updated: {mtime.strftime('%H:%M:%S')})")
    else:
        print(f"   ⏳ Latest model: Not yet saved")
    print()

    # 4. Check TensorBoard logs
    tensorboard_dir = os.path.join(results_dir, 'tensorboard')
    print("📊 TensorBoard 日志 / TensorBoard Logs:")
    if os.path.exists(tensorboard_dir):
        event_files = glob.glob(os.path.join(tensorboard_dir, 'events.out.tfevents*'))
        if event_files:
            latest_event = max(event_files, key=os.path.getctime)
            size_mb = os.path.getsize(latest_event) / 1e6
            print(f"   ✓ Event logs available: {size_mb:.1f} MB")
            print(f"   运行以下命令查看训练进度:")
            print(f"   tensorboard --logdir {tensorboard_dir}")
        else:
            print(f"   ⏳ TensorBoard logs not yet created")
    else:
        print(f"   ⏳ TensorBoard directory not yet created")
    print()

    # 5. Estimate training progress
    print("⏱️  预期训练时间 / Expected Training Timeline:")
    print("   - 依赖安装: 3-5 分钟")
    print("   - 数据集下载 (首次): 10-30 分钟 (~4GB)")
    print("   - 200个Epoch训练: 2-3 小时 (GPU) / 8+ 小时 (CPU)")
    print("   - 总时间: 2.5-3.5 小时 (GPU) / 8.5+ 小时 (CPU)")
    print()

    print("💡 下一步 / Next Steps:")
    print("   1. 查看实时进度:")
    print("      tensorboard --logdir results/cifar10dvs_*/tensorboard")
    print()
    print("   2. 再次检查状态:")
    print("      python check_training_status.py")
    print()
    print("   3. 10-15分钟后再次检查此脚本")
    print("\n" + "="*70 + "\n")

if __name__ == '__main__':
    check_status()
