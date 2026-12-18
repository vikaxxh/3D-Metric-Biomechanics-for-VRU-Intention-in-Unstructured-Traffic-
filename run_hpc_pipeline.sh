#!/bin/bash
set -euo pipefail

# ==============================================================================
# End-to-End Setup, Verification, and Training Launcher (HPC / Local GPU)
# ==============================================================================
# Usage:
#   ./run_hpc_pipeline.sh [auto|pbs|slurm|local] [queue_or_partition]
# Examples:
#   ./run_hpc_pipeline.sh                 # Auto-detect PBS/Slurm, default queue dgx
#   ./run_hpc_pipeline.sh pbs dgx         # Submit 4-stage PBS Pro chain
#   ./run_hpc_pipeline.sh slurm gpu       # Submit 4-stage Slurm chain
#   ./run_hpc_pipeline.sh local           # Run all stages sequentially in current shell
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

SCHEDULER="${1:-auto}"   # auto | pbs | slurm | local
QUEUE="${2:-dgx}"        # dgx | gpu | gpu_shared | short | etc.

# 1. Resolve Python environment
PYTHON_BIN="$HOME/.conda/envs/emit-har/bin/python"
if [ ! -f "$PYTHON_BIN" ]; then
    PYTHON_BIN="$(command -v python3)"
fi
echo "[Env] Working Dir : $(pwd)"
echo "[Env] Python      : $PYTHON_BIN"

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

mkdir -p checkpoints evaluation/results visualization/figures

# 2. Verify PyTorch & CUDA availability
$PYTHON_BIN -c "import torch; print(f'[Env] PyTorch={torch.__version__} | CUDA={torch.cuda.is_available()} | GPUs={torch.cuda.device_count()}')"

# 3. Ensure raw IDD-PeD repo is present, run audit, and ingest both splits
if [ ! -f "data/raw_idd_ped/data/IDDPedestrian/data_cache/iddp_database.pkl" ]; then
    echo "[Data] Cloning official IDD-PeD repository..."
    $PYTHON_BIN data/idd_ped_real_downloader.py
fi

$PYTHON_BIN tools/audit_real_idd_ped.py

if [ ! -d "data/real_data/idd_ped/train" ] || [ ! -d "data/real_data/idd_ped_full/test" ] || [ -z "$(ls -A data/real_data/idd_ped/train 2>/dev/null)" ]; then
    echo "[Data] Ingesting real IDD-PeD (pose-matched + full official split)..."
    $PYTHON_BIN tools/ingest_real_idd_ped.py --both
fi

if [ ! -d "data/benchmark_data/waymo/train" ] || [ -z "$(ls -A data/benchmark_data/waymo/train 2>/dev/null)" ]; then
    echo "[Data] Generating synthetic Waymo-format 3D Stage-1 prior dataset..."
    $PYTHON_BIN data/synthetic_benchmark_gen.py
fi

# 4. Model forward-pass smoke test
$PYTHON_BIN -c "
import torch
from models.vr_intention_classifier import VRUIntentionClassifier
m = VRUIntentionClassifier(embed_dim=128, num_fine_grained_classes=5)
out = m(domain='idd_ped', poses_2d=torch.randn(2, 16, 15, 2), bboxes=torch.randn(2, 16, 4))
assert out['logits_intention'].shape == (2, 2)
print('[Smoke Test] Forward pass OK:', out['logits_intention'].shape)
"

# 5. Launch pipeline (HPC scheduler or direct sequential execution)
if [ "$SCHEDULER" = "local" ]; then
    echo "[Run] Executing all stages sequentially in current session..."
    $PYTHON_BIN experiments/train_waymo_pretrain.py --config configs/waymo_pretrain.yaml
    $PYTHON_BIN experiments/train_idd_transfer.py --config configs/idd_ped_transfer.yaml --cv_fold all
    $PYTHON_BIN experiments/evaluate_reality_gap.py --config configs/ablation_lane_dropout.yaml
    $PYTHON_BIN experiments/evaluate_clothing_pothole_ablation.py --config configs/ablation_clothing_potholes.yaml
    $PYTHON_BIN evaluation/icra_benchmark_comparison.py
    $PYTHON_BIN visualization/plot_reality_gap_curves.py
    $PYTHON_BIN visualization/plot_biomech_skeletons.py
else
    chmod +x scripts_hpc/submit_hpc_pipeline.sh
    ./scripts_hpc/submit_hpc_pipeline.sh "$SCHEDULER" "$QUEUE"
fi
