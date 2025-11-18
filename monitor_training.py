#!/usr/bin/env python3
"""
Monitor CIFAR10-DVS training progress
显示实时训练进度
"""

import os
import json
import glob
from datetime import datetime
import time

def get_latest_results_dir():
    """Get the most recent training results directory"""
    results_dirs = glob.glob("results/cifar10dvs_*")
    if not results_dirs:
        return None
    return max(results_dirs, key=os.path.getctime)

def read_tensorboard_events(results_dir):
    """Try to read checkpoint info if available"""
    best_path = os.path.join(results_dir, 'checkpoint_best.pth')
    latest_path = os.path.join(results_dir, 'checkpoint_latest.pth')
    config_path = os.path.join(results_dir, 'config.json')

    info = {}

    # Read config
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r') as f:
                info['config'] = json.load(f)
        except:
            pass

    # Check checkpoint existence
    if os.path.exists(best_path):
        info['best_checkpoint_exists'] = True
        info['best_checkpoint_size'] = os.path.getsize(best_path) / 1e6  # MB

    if os.path.exists(latest_path):
        info['latest_checkpoint_size'] = os.path.getsize(latest_path) / 1e6  # MB

    return info

def monitor():
    """Monitor training progress"""
    print("\n" + "="*70)
    print("CIFAR10-DVS Training Monitor")
    print("="*70 + "\n")

    monitor_count = 0
    last_dir = None

    while True:
        results_dir = get_latest_results_dir()

        if not results_dir:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] ⏳ Waiting for training to start...")
            time.sleep(10)
            continue

        # New training directory detected
        if results_dir != last_dir:
            last_dir = results_dir
            print(f"\n✓ Training started: {os.path.basename(results_dir)}")
            print("-" * 70)

        monitor_count += 1

        # Get checkpoint info
        info = read_tensorboard_events(results_dir)

        print(f"\n[Monitor #{monitor_count}] {datetime.now().strftime('%H:%M:%S')}")
        print(f"  Training directory: {os.path.basename(results_dir)}")

        if 'config' in info:
            config = info['config']
            print(f"  Config:")
            print(f"    - Batch size: {config.get('batch_size', 'N/A')}")
            print(f"    - Learning rate: {config.get('lr', 'N/A')}")
            print(f"    - Max epochs: {config.get('max_epochs', 'N/A')}")
            print(f"    - Target accuracy: {config.get('target_accuracy', 'N/A')}%")

        if 'best_checkpoint_size' in info:
            print(f"  Checkpoints:")
            print(f"    - Best model size: {info['best_checkpoint_size']:.1f} MB")
            if 'latest_checkpoint_size' in info:
                print(f"    - Latest model size: {info['latest_checkpoint_size']:.1f} MB")
        else:
            print(f"  Status: Training in progress (checkpoints not yet saved)...")

        # Check tensorboard logs
        tensorboard_dir = os.path.join(results_dir, 'tensorboard')
        if os.path.exists(tensorboard_dir):
            event_files = glob.glob(os.path.join(tensorboard_dir, 'events.out.tfevents*'))
            if event_files:
                latest_event = max(event_files, key=os.path.getctime)
                event_size = os.path.getsize(latest_event) / 1e6  # MB
                print(f"  TensorBoard:")
                print(f"    - Event logs size: {event_size:.1f} MB")
                print(f"    - Logs available for real-time viewing")

        print("\n  💡 To view training in real-time:")
        print(f"     tensorboard --logdir {results_dir}/tensorboard")
        print("\n  📊 Expected training time: 2-3 hours on GPU, 8+ hours on CPU")
        print("  ⏱️  Check back in 10-15 minutes for progress update...\n")

        # Sleep before next check
        time.sleep(60)  # Check every 60 seconds

if __name__ == '__main__':
    try:
        monitor()
    except KeyboardInterrupt:
        print("\n\n✓ Monitoring stopped")
