#!/usr/bin/env python3
"""
CIFAR10-DVS Diagnostic Script
Tests data loading, model initialization, and runs a quick training test
"""

import os
import sys
import torch
import torch.nn as nn
from tqdm import tqdm

print("="*70)
print("CIFAR10-DVS Diagnostic Script")
print("="*70)

# Test 1: Check GPU/CPU availability
print("\n[Test 1] Device Detection")
print("-" * 70)
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"✓ GPU detected: {torch.cuda.get_device_name(0)}")
    print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    device = torch.device("cpu")
    print("⚠ No GPU detected, using CPU")

# Test 2: Dataset loading
print("\n[Test 2] Dataset Loading")
print("-" * 70)
try:
    from data.dataset_loader import prepare_cifar10dvs_dataset

    print("Loading CIFAR10-DVS dataset (this may take 5-10 minutes on first run)...")
    train_loader, test_loader, num_classes = prepare_cifar10dvs_dataset(
        batch_size=4,
        num_workers=0,
        time_window=1000000,
        dt=10000
    )

    print(f"✓ Dataset loaded successfully!")
    print(f"  Num classes: {num_classes}")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Test batches: {len(test_loader)}")

    # Get one batch and check shapes
    print("\n  Checking data shape...")
    data, labels = next(iter(train_loader))
    print(f"  Data shape: {data.shape}")  # Expected: (4, 100, 2, 128, 128)
    print(f"  Labels shape: {labels.shape}")
    print(f"  Data dtype: {data.dtype}")
    print(f"  Data range: [{data.min():.4f}, {data.max():.4f}]")
    print(f"  Labels unique: {torch.unique(labels).tolist()}")

except Exception as e:
    print(f"✗ Error loading dataset: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: Model initialization
print("\n[Test 3] Model Initialization")
print("-" * 70)
try:
    from models.mamba_spike import create_mamba_spike_cifar10dvs

    print("Creating model...")
    model = create_mamba_spike_cifar10dvs().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ Model created successfully!")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Device: {device}")

except Exception as e:
    print(f"✗ Error creating model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Forward pass
print("\n[Test 4] Forward Pass Test")
print("-" * 70)
try:
    print("Running forward pass with batch of 4 samples...")
    model.eval()
    with torch.no_grad():
        output = model(data.to(device))

    print(f"✓ Forward pass successful!")
    print(f"  Output shape: {output.shape}")  # Expected: (4, 10)
    print(f"  Output range: [{output.min():.4f}, {output.max():.4f}]")

    # Check for NaN or Inf
    if torch.isnan(output).any():
        print("  ⚠ WARNING: Output contains NaN values!")
    if torch.isinf(output).any():
        print("  ⚠ WARNING: Output contains Inf values!")

except Exception as e:
    print(f"✗ Error in forward pass: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Loss computation
print("\n[Test 5] Loss Computation")
print("-" * 70)
try:
    criterion = nn.CrossEntropyLoss()
    loss = criterion(output, labels.to(device))

    print(f"✓ Loss computation successful!")
    print(f"  Loss value: {loss.item():.4f}")

    if torch.isnan(loss):
        print("  ⚠ WARNING: Loss is NaN!")
    if torch.isinf(loss):
        print("  ⚠ WARNING: Loss is Inf!")

except Exception as e:
    print(f"✗ Error computing loss: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 6: Quick training test (5 steps)
print("\n[Test 6] Quick Training Test (5 batches)")
print("-" * 70)
try:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    criterion = nn.CrossEntropyLoss()

    print("Running 5 training steps...")
    losses = []

    for batch_idx, (data_batch, labels_batch) in enumerate(train_loader):
        if batch_idx >= 5:
            break

        data_batch = data_batch.to(device)
        labels_batch = labels_batch.to(device)

        optimizer.zero_grad()
        output = model(data_batch)
        loss = criterion(output, labels_batch)
        loss.backward()

        # Check gradients
        total_grad_norm = 0
        for p in model.parameters():
            if p.grad is not None:
                total_grad_norm += p.grad.data.norm(2).item() ** 2
        total_grad_norm = total_grad_norm ** 0.5

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        losses.append(loss.item())
        print(f"  Batch {batch_idx+1}: Loss={loss.item():.4f}, Grad_norm={total_grad_norm:.4f}")

        if torch.isnan(loss):
            print("  ✗ Loss became NaN during training!")
            break

    print(f"\n✓ Training test successful!")
    print(f"  Average loss: {sum(losses)/len(losses):.4f}")
    print(f"  Loss trend: {[f'{l:.4f}' for l in losses]}")

except Exception as e:
    print(f"✗ Error during training: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 7: Gradient flow check
print("\n[Test 7] Gradient Flow Check")
print("-" * 70)
try:
    print("Checking gradient flow in model layers...")

    max_grad = 0
    min_grad = float('inf')
    zero_grad_count = 0
    nan_grad_count = 0
    inf_grad_count = 0

    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            if grad_norm > max_grad:
                max_grad = grad_norm
            if grad_norm < min_grad and grad_norm > 0:
                min_grad = grad_norm
            if grad_norm == 0:
                zero_grad_count += 1
            if torch.isnan(param.grad).any():
                nan_grad_count += 1
            if torch.isinf(param.grad).any():
                inf_grad_count += 1

    print(f"  Max gradient norm: {max_grad:.6f}")
    print(f"  Min gradient norm: {min_grad:.6f}")
    print(f"  Zero gradients: {zero_grad_count}")
    print(f"  NaN gradients: {nan_grad_count}")
    print(f"  Inf gradients: {inf_grad_count}")

    if zero_grad_count > len(list(model.parameters())) * 0.5:
        print("  ⚠ WARNING: More than 50% of gradients are zero (dead gradients)")
    if nan_grad_count > 0:
        print("  ✗ ERROR: NaN gradients detected!")
    if inf_grad_count > 0:
        print("  ✗ ERROR: Inf gradients detected!")

except Exception as e:
    print(f"✗ Error checking gradients: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*70)
print("Diagnostic Tests Complete")
print("="*70 + "\n")
