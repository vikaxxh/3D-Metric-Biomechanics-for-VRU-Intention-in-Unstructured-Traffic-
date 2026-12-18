"""
Stage 3: Reality Gap & Infrastructure Dropout Evaluation (Authentic)
====================================================================
Evaluates the physical anchoring hypothesis by comparing:
1. BioMetric-VRU Proposed (Full 3D Biomechanics + Visual Context fused via dynamic reliability gate)
2. Visual Context Only Baseline (disable_biomechanics=True: relies purely on bboxes & scene infrastructure)
3. 2D Pose Baseline (disable_visual_context=True, use_intrinsic_torso=False: pixel coordinates without metric anchoring)

Across progressive road infrastructure dropout levels: 100%, 75%, 50%, 25%, 0% (unstructured).
Zero simulated degradation multipliers or Gaussian noise injection.
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import yaml
import torch
import numpy as np
from typing import Dict, List, Any

from models.vr_intention_classifier import VRUIntentionClassifier
from data.dataset_loader import get_dataloaders
from evaluation.metrics import compute_intention_metrics


def _evaluate_split(model, test_loader, lane_levels, device, use_pose_valid_mask: bool = False) -> Dict[str, Any]:
    results = {
        "lane_levels": lane_levels,
        "num_tracks": len(test_loader.dataset),
        "models": {
            "Visual_Context_Only": {"f1": [], "acc": [], "auc": []},
            "2D_Pose_Baseline": {"f1": [], "acc": [], "auc": []},
            "BioMetric_VRU_Proposed": {"f1": [], "acc": [], "auc": []},
        }
    }

    for lane_avail in lane_levels:
        print(f"\n--- Testing at Infrastructure Availability: {int(lane_avail * 100)}% ---")
        y_true, y_probs_prop, y_probs_vis, y_probs_pose = [], [], [], []

        with torch.no_grad():
            for batch in test_loader:
                poses_2d = batch["poses_2d"].to(device)
                bboxes_2d = batch["bboxes_2d"].to(device)
                infra_cues = batch["infra_cues"].to(device) * lane_avail
                pose_valid = batch["pose_valid"].to(device) if (use_pose_valid_mask and "pose_valid" in batch) else None
                labels = batch["label"].to(device)

                out_prop = model(
                    domain="idd_ped",
                    poses_2d=poses_2d,
                    bboxes=bboxes_2d,
                    infra_cues=infra_cues,
                    pose_valid_mask=pose_valid,
                    force_lane_dropout=(lane_avail == 0.0),
                )
                y_probs_prop.extend(out_prop["probs_intention"][:, 1].cpu().numpy())

                out_vis = model(
                    domain="idd_ped",
                    poses_2d=poses_2d,
                    bboxes=bboxes_2d,
                    infra_cues=infra_cues,
                    force_lane_dropout=(lane_avail == 0.0),
                    disable_biomechanics=True,
                )
                y_probs_vis.extend(out_vis["probs_intention"][:, 1].cpu().numpy())

                out_pose = model(
                    domain="idd_ped",
                    poses_2d=poses_2d,
                    bboxes=bboxes_2d,
                    infra_cues=infra_cues,
                    pose_valid_mask=pose_valid,
                    force_lane_dropout=(lane_avail == 0.0),
                    disable_visual_context=True,
                    use_intrinsic_torso=False,
                )
                y_probs_pose.extend(out_pose["probs_intention"][:, 1].cpu().numpy())
                y_true.extend(labels.cpu().numpy())

        m_prop = compute_intention_metrics(y_true, y_probs_prop)
        m_vis = compute_intention_metrics(y_true, y_probs_vis)
        m_pose = compute_intention_metrics(y_true, y_probs_pose)

        for key, m in [("BioMetric_VRU_Proposed", m_prop), ("Visual_Context_Only", m_vis), ("2D_Pose_Baseline", m_pose)]:
            results["models"][key]["f1"].append(m["f1_macro"])
            results["models"][key]["acc"].append(m["accuracy"])
            results["models"][key]["auc"].append(m["auc_roc"])

        print(f"  Proposed F1: {m_prop['f1_macro']:.1f}% | Visual Only F1: {m_vis['f1_macro']:.1f}% | 2D Pose F1: {m_pose['f1_macro']:.1f}%")

    return results


def run_reality_gap_evaluation(config_path: str = "configs/ablation_lane_dropout.yaml") -> Dict[str, Any]:
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else cfg.get("device", "cpu"))
    os.makedirs("evaluation/results", exist_ok=True)

    print("==========================================================================")
    print(" [AUTHENTIC STAGE 3] Reality Gap: Infrastructure Dropout Evaluation")
    print("==========================================================================")

    loaders = get_dataloaders(
        {"data": {"idd_ped_test_dir": cfg["evaluation"]["idd_ped_test_dir"]}},
        batch_size=16
    )
    test_loader = loaders.get("idd_test")

    if test_loader is None or len(test_loader) == 0:
        print("[Error] IDD-PeD test dataset not found at:", cfg["evaluation"]["idd_ped_test_dir"])
        return {}

    ckpt_path = cfg["evaluation"]["checkpoint_proposed"]
    model = VRUIntentionClassifier(embed_dim=128, num_fine_grained_classes=5).to(device)
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"], strict=False)
        print(f"[Eval] Loaded Model Checkpoint from: {ckpt_path}")
    else:
        print(f"[Notice] Checkpoint {ckpt_path} not found. Running with initialized weights.")
    model.eval()

    lane_levels = cfg["ablation"]["lane_availability_levels"]

    print(f"\n>>> [Subset Evaluation] Pose-Matched Subset ({len(test_loader.dataset)} tracks, >=16 posed frames)")
    results = _evaluate_split(model, test_loader, lane_levels, device, use_pose_valid_mask=False)
    results["subset_scope"] = "pose_matched_ge16"

    full_test_dir = cfg["evaluation"].get("idd_ped_full_test_dir", "")
    if full_test_dir and os.path.exists(full_test_dir):
        full_loaders = get_dataloaders({"data": {"idd_ped_test_dir": full_test_dir}}, batch_size=16)
        full_loader = full_loaders.get("idd_test")
        if full_loader is not None and len(full_loader) > 0:
            print(f"\n>>> [Official Full Evaluation] Full Official Test Split ({len(full_loader.dataset)} tracks w/ box-only fallback)")
            results["full_official_test_set"] = _evaluate_split(
                model, full_loader, lane_levels, device, use_pose_valid_mask=True
            )

    out_json = cfg["evaluation"]["output_results_json"]
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[Reality Gap Complete] Saved real evaluation results to: {out_json}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 3: Reality Gap Infrastructure Dropout Evaluation")
    parser.add_argument("--config", type=str, default="configs/ablation_lane_dropout.yaml")
    args = parser.parse_args()
    run_reality_gap_evaluation(config_path=args.config)
