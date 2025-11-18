#!/bin/bash
# 自动安装依赖并启动CIFAR10-DVS训练

echo "========================================================================"
echo "CIFAR10-DVS 完整训练脚本"
echo "========================================================================"
echo ""

# 步骤 1: 安装依赖
echo "[Step 1] Installing dependencies..."
pip install -q -r requirements.txt 2>/dev/null

if [ $? -ne 0 ]; then
    echo "❌ Failed to install dependencies"
    exit 1
fi

echo "✓ Dependencies installed"
echo ""

# 步骤 2: 验证导入
echo "[Step 2] Testing imports..."
python test_import.py

if [ $? -ne 0 ]; then
    echo "❌ Import test failed"
    exit 1
fi

echo ""

# 步骤 3: 启动训练
echo "[Step 3] Starting CIFAR10-DVS training (200 epochs)..."
echo "========================================================================"
echo ""

python train_cifar10dvs.py --batch-size 8 --lr 0.001 --epochs 200

echo ""
echo "========================================================================"
echo "✓ Training completed!"
echo "========================================================================"
