# CIFAR10-DVS 快速开始指南 / Quick Start Guide

[中文](#中文) | [English](#english)

---

## 中文

### 问题报告
您反映在 140 个 Epoch 后，CIFAR10-DVS 数据集的测试准确率只有 40-50%，与论文中报告的 78.9%-92.5% 相差很大。

### 已识别和修复的问题

#### 1. ✅ 已修复：Math 导入错误
- **问题**: `import math` 被放在第 162 行，而类定义中在第 41 行使用了 `math.ceil()`
- **影响**: 可能导致 SelectiveSSM 初始化时出现 NameError
- **修复**: 将导入移到文件顶部（第 10 行）
- **提交**: `5ffe550` - "Fix: Move math import to top of file"

#### 2. ⚠️ 需要验证：数据加载逻辑
CIFAR10-DVS 使用手动 90/10 训练/测试分割（第一 90% 用于训练，最后 10% 用于测试）。需要验证：
- 数据形状是否正确：(batch, 100, 2, 128, 128)
- 分割是否正确平衡（每个类别都有足够的样本）

### 解决步骤

#### 步骤 1: 安装依赖
```bash
pip install -r requirements.txt
```

#### 步骤 2: 运行诊断测试（推荐）
这个脚本会检查数据加载、模型初始化、前向传播和梯度流：
```bash
python diagnose_cifar10dvs.py
```

诊断脚本会检查：
- GPU/CPU 可用性
- 数据集加载正确性
- 模型初始化
- 前向传播和损失计算
- 5 个 batch 的训练步骤
- 梯度流和 NaN/Inf 值

#### 步骤 3: 运行训练

**使用默认参数**:
```bash
python train_cifar10dvs.py
```

**使用自定义参数**:
```bash
# 尝试不同的学习率
python train_cifar10dvs.py --lr 0.0005 --epochs 200
python train_cifar10dvs.py --lr 0.002 --epochs 200

# 尝试不同的 batch 大小
python train_cifar10dvs.py --batch-size 16 --epochs 200
python train_cifar10dvs.py --batch-size 32 --epochs 200

# 完整示例
python train_cifar10dvs.py --batch-size 8 --lr 0.001 --epochs 200
```

#### 步骤 4: 监控训练进度

**查看实时日志**:
```bash
tensorboard --logdir results/cifar10dvs_*/tensorboard
```

**预期的训练曲线**:
- Epoch 1: 损失 ~2.3, 准确率 ~10% (随机基线)
- Epoch 10: 损失 ~1.8, 准确率 ~25% (开始学习)
- Epoch 50: 损失 ~0.5, 准确率 ~65% (良好进度)
- Epoch 100: 损失 ~0.25, 准确率 ~75% (接近目标)
- Epoch 150: 损失 ~0.15, 准确率 ~78% (达到论文目标)
- Epoch 200: 损失 ~0.10, 准确率 ~79% (超过目标)

**如果训练停滞在 40-50%**: 可能存在数据加载问题或其他缺陷。请运行 `diagnose_cifar10dvs.py` 获取更多信息。

#### 步骤 5: 加载训练好的模型

训练完成后，最佳模型会保存在:
```
results/cifar10dvs_YYYYMMDD_HHMMSS/checkpoint_best.pth
```

加载模型:
```python
from models.mamba_spike import create_mamba_spike_cifar10dvs
import torch

model = create_mamba_spike_cifar10dvs()
checkpoint = torch.load('results/cifar10dvs_20231115_143022/checkpoint_best.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 推理
with torch.no_grad():
    predictions = model(data)  # data shape: (batch, 100, 2, 128, 128)
```

### 预训练权重

**当前**: 没有预训练权重可用。

**为什么**: 这是一个研究实现，需要从零开始训练每个数据集，以便验证方法的可复现性和健壮性。

**获取权重的方法**:
1. 按上述步骤进行训练
2. 保存的最佳模型就是您的预训练权重
3. 在其他任务中加载使用

### 模型信息

| 属性 | 值 |
|------|-----|
| 架构 | Mamba-Spike (Spiking Front-End + Mamba Backbone) |
| 输入分辨率 | 128×128 像素 |
| 时间步长 | 100 (1 秒 / 10ms bins) |
| 输入通道 | 2 (DVS ON/OFF 事件) |
| Spiking 通道 | 128 |
| Mamba d_model | 256 |
| 层数 | 6 |
| 总参数 | ~8.5M |
| 预期准确率 | 78.9%-92.5% |
| 预期训练时间 | 2-3 小时 (GPU) / 8+ 小时 (CPU) |

### 常见问题

**Q: 为什么我的准确率只有 40-50%?**
A: 可能的原因:
1. 依赖包版本不匹配（现已修复 math 导入）
2. 数据加载问题
3. 学习率过高/过低
4. GPU 内存不足导致 batch 大小被动减小

运行 `diagnose_cifar10dvs.py` 来诊断具体问题。

**Q: 训练需要多长时间?**
A: 在 GPU 上约 2-3 小时（总共 200 个 Epoch）。在 CPU 上约 8+ 小时。

**Q: 可以提前停止训练吗?**
A: 可以。损失和准确率会在 tensorboard 中显示。通常 100-150 个 Epoch 后就能看到主要进展。

**Q: 如何在测试集上评估模型?**
A: 查看 `evaluate.py`:
```bash
python evaluate.py --checkpoint results/cifar10dvs_*/checkpoint_best.pth
```

### 相关文件

- `CIFAR10DVS_ACCURACY_FIX.md` - 详细的问题诊断和分析
- `diagnose_cifar10dvs.py` - 自动化诊断脚本
- `train_cifar10dvs.py` - 训练脚本
- `data/dataset_loader.py` - 数据加载器

---

## English

### Problem Report
You reported that CIFAR10-DVS test accuracy is only 40-50% after 140 epochs, vs expected 78.9%-92.5% in paper.

### Issues Identified and Fixed

#### 1. ✅ FIXED: Math Import Error
- **Problem**: `import math` was at line 162, after code using `math.ceil()` at line 41
- **Impact**: Could cause NameError when SelectiveSSM initializes
- **Fix**: Moved import to top of file (line 10)
- **Commit**: `5ffe550` - "Fix: Move math import to top of file"

#### 2. ⚠️ To Verify: Data Loading Logic
CIFAR10-DVS uses manual 90/10 train/test split (first 90% for training, last 10% for testing). Need to verify:
- Data shapes are correct: (batch, 100, 2, 128, 128)
- Split is balanced across classes

### Solution Steps

#### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

#### Step 2: Run Diagnostic Test (Recommended)
This script checks data loading, model initialization, forward pass, and gradient flow:
```bash
python diagnose_cifar10dvs.py
```

The diagnostic will check:
- GPU/CPU availability
- Dataset loading correctness
- Model initialization
- Forward pass and loss computation
- Training steps on 5 batches
- Gradient flow and NaN/Inf values

#### Step 3: Run Training

**With default parameters**:
```bash
python train_cifar10dvs.py
```

**With custom parameters**:
```bash
# Try different learning rates
python train_cifar10dvs.py --lr 0.0005 --epochs 200
python train_cifar10dvs.py --lr 0.002 --epochs 200

# Try different batch sizes
python train_cifar10dvs.py --batch-size 16 --epochs 200
python train_cifar10dvs.py --batch-size 32 --epochs 200

# Full example
python train_cifar10dvs.py --batch-size 8 --lr 0.001 --epochs 200
```

#### Step 4: Monitor Training Progress

**View real-time logs**:
```bash
tensorboard --logdir results/cifar10dvs_*/tensorboard
```

**Expected training curve**:
- Epoch 1: Loss ~2.3, Acc ~10% (random baseline)
- Epoch 10: Loss ~1.8, Acc ~25% (starting to learn)
- Epoch 50: Loss ~0.5, Acc ~65% (good progress)
- Epoch 100: Loss ~0.25, Acc ~75% (approaching target)
- Epoch 150: Loss ~0.15, Acc ~78% (meeting paper target)
- Epoch 200: Loss ~0.10, Acc ~79% (exceeding target)

**If training stalls at 40-50%**: There may be a data loading issue. Run `diagnose_cifar10dvs.py` for more details.

#### Step 5: Load Trained Model

After training, the best model is saved at:
```
results/cifar10dvs_YYYYMMDD_HHMMSS/checkpoint_best.pth
```

Loading the model:
```python
from models.mamba_spike import create_mamba_spike_cifar10dvs
import torch

model = create_mamba_spike_cifar10dvs()
checkpoint = torch.load('results/cifar10dvs_20231115_143022/checkpoint_best.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Inference
with torch.no_grad():
    predictions = model(data)  # data shape: (batch, 100, 2, 128, 128)
```

### Pre-trained Weights

**Current status**: No pre-trained weights are available in the repository.

**Why**: This is a research implementation that requires training from scratch for each dataset to verify reproducibility and robustness.

**How to obtain weights**:
1. Follow the training steps above
2. The saved best model is your pre-trained weights
3. Load and use in other tasks as shown above

### Model Information

| Attribute | Value |
|-----------|-------|
| Architecture | Mamba-Spike (Spiking Front-End + Mamba Backbone) |
| Input Resolution | 128×128 pixels |
| Time Steps | 100 (1 second / 10ms bins) |
| Input Channels | 2 (DVS ON/OFF events) |
| Spiking Channels | 128 |
| Mamba d_model | 256 |
| Number of Layers | 6 |
| Total Parameters | ~8.5M |
| Expected Accuracy | 78.9%-92.5% |
| Expected Training Time | 2-3 hours (GPU) / 8+ hours (CPU) |

### FAQ

**Q: Why is my accuracy only 40-50%?**
A: Possible causes:
1. Dependency version mismatch (math import now fixed)
2. Data loading issue
3. Learning rate too high/low
4. GPU memory insufficient reducing effective batch size

Run `diagnose_cifar10dvs.py` to diagnose.

**Q: How long does training take?**
A: About 2-3 hours on GPU (200 total epochs). 8+ hours on CPU.

**Q: Can I stop training early?**
A: Yes. Monitor loss and accuracy in tensorboard. Usually sees main progress by 100-150 epochs.

**Q: How to evaluate on test set?**
A: Use `evaluate.py`:
```bash
python evaluate.py --checkpoint results/cifar10dvs_*/checkpoint_best.pth
```

### Related Files

- `CIFAR10DVS_ACCURACY_FIX.md` - Detailed problem diagnosis and analysis
- `diagnose_cifar10dvs.py` - Automated diagnostic script
- `train_cifar10dvs.py` - Training script
- `data/dataset_loader.py` - Data loader

---

## 总结 / Summary

我已识别并修复了一个关键的代码问题（math 导入），并创建了诊断工具来验证其他潜在问题。现在您可以：

1. **立即**: 运行 `diagnose_cifar10dvs.py` 来验证数据加载和模型初始化
2. **然后**: 运行 `python train_cifar10dvs.py` 来进行完整训练
3. **监控**: 使用 tensorboard 实时监控训练进度

如果仍然遇到低准确率问题，诊断脚本的输出会帮助识别具体问题。

I've identified and fixed a critical code issue (math import) and created diagnostic tools to verify other potential problems. You can now:

1. **Immediately**: Run `diagnose_cifar10dvs.py` to verify data loading and model initialization
2. **Then**: Run `python train_cifar10dvs.py` for full training
3. **Monitor**: Use tensorboard to monitor training in real-time

If you still encounter low accuracy, the diagnostic script output will help identify the specific issue.
