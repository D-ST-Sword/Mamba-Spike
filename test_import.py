#!/usr/bin/env python3
"""Quick import test to verify code is syntactically correct"""

print("Testing model imports...")

try:
    print("1. Importing models.mamba_spike...")
    from models.mamba_spike import (
        MambaSpike,
        SelectiveSSM,
        MambaBlock,
        SpikingFrontEnd,
        SpikeToActivation,
        create_mamba_spike_cifar10dvs
    )
    print("   ✓ Success")
except Exception as e:
    print(f"   ✗ Failed: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

try:
    print("2. Importing data loaders...")
    from data.dataset_loader import prepare_cifar10dvs_dataset
    print("   ✓ Success")
except Exception as e:
    print(f"   ✗ Failed: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

try:
    print("3. Creating model...")
    model = create_mamba_spike_cifar10dvs()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   ✓ Success - Model created with {total_params:,} parameters")
except Exception as e:
    print(f"   ✗ Failed: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print("\n✓ All imports successful!")
