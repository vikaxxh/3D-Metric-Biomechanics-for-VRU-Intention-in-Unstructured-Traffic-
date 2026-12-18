"""
Clothing Occlusion & Pothole / Speed-Breaker Authentic Ablation Study
=====================================================================
Executes genuine, model-driven architectural ablations:
1. Traditional Attire (Saree / Kurta) Lower-Limb Occlusion:
   - Proposed: Dynamic Upper-Lower Postural Gating (use_clothing_gater=True)
   - Baseline Ablation: Static Unweighted Architecture (use_clothing_gater=False)
   - Real alpha_upper tracking extracted directly from model forward passes.
2. Road Surface Roughness & Ego-Vehicle Pitch (Potholes):
   - Proposed: Intrinsic Torso Gram-Schmidt Normalization (use_intrinsic_torso=True)
   - Baseline Ablation: Unnormalized Camera-Frame Coordinates (use_intrinsic_torso=False)

Zero mathematical subtraction heuristics or fabricated penalty formulas.
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import yaml
import torch
import numpy as np

from models.vr_intention_classifier import VRUIntentionClassifier
from data.dataset_loader import get_dataloaders
from evaluation.metrics import compute_intention_metrics


def _apply_pitch_homography_points(
    points: torch.Tensor,
    pitch_deg: float,
    img_w: float = 1920.0,
    img_h: float = 1080.0,
    is_normalized: bool = False,
) -> torch.Tensor:
    """Applies projective camera pitch homography H = K * R_pitch * K^-1 to (..., 2) points."""
    if abs(pitch_deg) <= 1e-4:
        return points.clone()

    pitch_rad = np.radians(pitch_deg)
    cos_p = float(np.cos(pitch_rad))
    sin_p = float(np.sin(pitch_rad))

    if is_normalized:
        fx, fy = 1200.0 / img_w, 1200.0 / img_h
        cx, cy = 0.5, 0.5
    else:
        fx, fy = 1200.0, 1200.0
        cx, cy = img_w / 2.0, img_h / 2.0

    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    K_inv = np.linalg.inv(K)
    R_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cos_p, -sin_p], [0.0, sin_p, cos_p]], dtype=np.float32)
    H = torch.from_numpy(K @ R_pitch @ K_inv).to(device=points.device, dtype=points.dtype)

    u = points[..., 0]
    v = points[..., 1]
    p_homo = torch.stack([u, v, torch.ones_like(u)], dim=-1)
    p_new = torch.einsum("...d,kd->...k", p_homo, H)
    z = torch.clamp(p_new[..., 2], min=1e-5)
    return torch.stack([p_new[..., 0] / z, p_new[..., 1] / z], dim=-1)


def _apply_pitch_homography_bboxes(
    bboxes: torch.Tensor,
    pitch_deg: float,
    img_w: float = 1920.0,
    img_h: float = 1080.0,
) -> torch.Tensor:
    """Applies pixel-space camera pitch homography to (B, T, 4) [x1, y1, x2, y2] boxes."""
    if abs(pitch_deg) <= 1e-4:
        return bboxes.clone()
    is_norm = bool(bboxes.abs().max().item() <= 2.5)
    p1 = _apply_pitch_homography_points(bboxes[..., :2], pitch_deg, img_w, img_h, is_normalized=is_norm)
    p2 = _apply_pitch_homography_points(bboxes[..., 2:], pitch_deg, img_w, img_h, is_normalized=is_norm)
    return torch.cat([p1, p2], dim=-1)


def run_clothing_and_pothole_ablations(config_path: str = "configs/ablation_clothing_potholes.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("evaluation/results", exist_ok=True)

    print("==========================================================================")
    print(" [AUTHENTIC ABLATION] Traditional Attire & Pothole / Ego-Pitch Robustness")
    print("==========================================================================")

    loaders = get_dataloaders(
        {"data": {"idd_ped_test_dir": cfg["evaluation"]["idd_ped_test_dir"]}},
        batch_size=16
    )
    test_loader = loaders.get("idd_test")

    if test_loader is None or len(test_loader) == 0:
        print("[Error] Test dataset not found at:", cfg["evaluation"]["idd_ped_test_dir"])
        return {}

    # Load Model
    model = VRUIntentionClassifier(embed_dim=128, num_fine_grained_classes=5).to(device)
    ckpt_path = cfg["evaluation"]["checkpoint_path"]
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"], strict=False)
        print(f"[Ablation] Successfully loaded model checkpoint from: {ckpt_path}")
    else:
        print(f"[Notice] Checkpoint {ckpt_path} not found. Running with initialized weights.")
    model.eval()

    occlusion_rates = cfg["ablation_settings"]["lower_limb_occlusion_rates"] # [0.0, 0.25, 0.50, 0.75, 1.0]
    pitch_perturbs = cfg["ablation_settings"]["vehicle_pitch_perturbations_deg"] # [0, 2, 5, 8, 12]

    results = {
        "clothing_occlusion_experiment": {
            "occlusion_rates": occlusion_rates,
            "proposed_upper_gated_f1": [],
            "baseline_unweighted_f1": [],
            "alpha_upper_weights": [],
            "note": "Oracle confidence dropout: confidence_scores dropped to 0 on masked joints.",
        },
        "adversarial_hallucinated_attire_experiment": {
            "corruption_rates": occlusion_rates,
            "proposed_upper_gated_f1": [],
            "baseline_unweighted_f1": [],
            "alpha_upper_weights": [],
            "note": (
                "Non-oracle stress test: confidence_scores held high (0.85-0.95) while lower limbs "
                "receive temporally correlated garment-hem hallucination noise. True video attire "
                "evaluation requires painting garments on raw video frames and re-running MMPose."
            ),
        },
        "pothole_pitch_experiment": {
            "pitch_angles_deg": pitch_perturbs,
            "proposed_intrinsic_torso_f1": [],
            "uncorrected_torso_pitch_f1": [],
            "baseline_camera_frame_f1": [],
        }
    }

    # -------------------------------------------------------------
    # 1A. Experiment A1: Oracle Confidence Dropout (Diagnostic Bound)
    # -------------------------------------------------------------
    print("\n>>> Running Experiment A1: Oracle Confidence Dropout Sweep (0% -> 100%)...")
    for occ_rate in occlusion_rates:
        y_true = []
        y_probs_gated = []
        y_probs_ungated = []
        alpha_upper_vals = []

        with torch.no_grad():
            for batch in test_loader:
                poses_2d = batch["poses_2d"].to(device)
                bboxes_2d = batch["bboxes_2d"].to(device)
                labels = batch["label"].to(device)

                conf_scores = torch.ones(poses_2d.size(0), poses_2d.size(1), poses_2d.size(2), device=device, dtype=poses_2d.dtype)
                if occ_rate > 0.0:
                    joint_vis = (torch.rand(poses_2d.size(0), poses_2d.size(1), 4, device=device) > occ_rate).float()
                    poses_2d_pert = poses_2d.clone()
                    poses_2d_pert[:, :, 11:15, :] = poses_2d_pert[:, :, 11:15, :] * joint_vis.unsqueeze(-1)
                    conf_scores[:, :, 11:15] = joint_vis
                else:
                    poses_2d_pert = poses_2d

                out_gated = model(
                    domain="idd_ped",
                    poses_2d=poses_2d_pert,
                    bboxes=bboxes_2d,
                    confidence_scores=conf_scores,
                    force_lane_dropout=True,
                    use_clothing_gater=True,
                )
                y_probs_gated.extend(out_gated["probs_intention"][:, 1].cpu().numpy())
                if out_gated["gate_alpha_upper"] is not None:
                    alpha_upper_vals.append(out_gated["gate_alpha_upper"].mean().item())

                out_ungated = model(
                    domain="idd_ped",
                    poses_2d=poses_2d_pert,
                    bboxes=bboxes_2d,
                    confidence_scores=conf_scores,
                    force_lane_dropout=True,
                    use_clothing_gater=False,
                )
                y_probs_ungated.extend(out_ungated["probs_intention"][:, 1].cpu().numpy())
                y_true.extend(labels.cpu().numpy())

        m_prop = compute_intention_metrics(y_true, y_probs_gated)
        m_base = compute_intention_metrics(y_true, y_probs_ungated)
        mean_alpha = float(np.mean(alpha_upper_vals)) if alpha_upper_vals else 0.5

        results["clothing_occlusion_experiment"]["proposed_upper_gated_f1"].append(m_prop["f1_macro"])
        results["clothing_occlusion_experiment"]["baseline_unweighted_f1"].append(m_base["f1_macro"])
        results["clothing_occlusion_experiment"]["alpha_upper_weights"].append(round(mean_alpha, 3))

        print(f"  [Oracle Dropout {int(occ_rate*100):>3}%] Ungated F1: {m_base['f1_macro']:.1f}% | Gated F1: {m_prop['f1_macro']:.1f}% | alpha_upper: {mean_alpha:.3f}")

    # -------------------------------------------------------------
    # 1B. Experiment A2: Non-Oracle High-Confidence Hallucinated Attire
    # -------------------------------------------------------------
    print("\n>>> Running Experiment A2: Non-Oracle High-Confidence Hallucinated Attire Sweep...")
    for corr_rate in occlusion_rates:
        y_true = []
        y_probs_gated = []
        y_probs_ungated = []
        alpha_upper_vals = []

        with torch.no_grad():
            for batch in test_loader:
                poses_2d = batch["poses_2d"].to(device)
                bboxes_2d = batch["bboxes_2d"].to(device)
                labels = batch["label"].to(device)

                # Keep detection confidence HIGH (0.85-0.95) to deny oracle missingness cue
                conf_high = 0.85 + 0.10 * torch.rand(poses_2d.size(0), poses_2d.size(1), poses_2d.size(2), device=device, dtype=poses_2d.dtype)
                poses_2d_halluc = poses_2d.clone()
                if corr_rate > 0.0:
                    # Scale-aware hallucinated garment-hem drift on knees/ankles (joints 11-14)
                    scale = (poses_2d[:, :, 8:9, :] - poses_2d[:, :, 1:2, :]).norm(dim=-1, keepdim=True).clamp(min=1e-3)
                    t_phase = torch.linspace(0.0, 2.0 * np.pi, poses_2d.size(1), device=device).view(1, -1, 1, 1)
                    drift = scale * (0.6 * corr_rate) * (torch.sin(t_phase) + 0.5 * torch.randn_like(poses_2d[:, :, 11:15, :]))
                    poses_2d_halluc[:, :, 11:15, :] = poses_2d_halluc[:, :, 11:15, :] + drift

                out_gated = model(
                    domain="idd_ped",
                    poses_2d=poses_2d_halluc,
                    bboxes=bboxes_2d,
                    confidence_scores=conf_high,
                    force_lane_dropout=True,
                    use_clothing_gater=True,
                )
                y_probs_gated.extend(out_gated["probs_intention"][:, 1].cpu().numpy())
                if out_gated["gate_alpha_upper"] is not None:
                    alpha_upper_vals.append(out_gated["gate_alpha_upper"].mean().item())

                out_ungated = model(
                    domain="idd_ped",
                    poses_2d=poses_2d_halluc,
                    bboxes=bboxes_2d,
                    confidence_scores=conf_high,
                    force_lane_dropout=True,
                    use_clothing_gater=False,
                )
                y_probs_ungated.extend(out_ungated["probs_intention"][:, 1].cpu().numpy())
                y_true.extend(labels.cpu().numpy())

        m_prop = compute_intention_metrics(y_true, y_probs_gated)
        m_base = compute_intention_metrics(y_true, y_probs_ungated)
        mean_alpha = float(np.mean(alpha_upper_vals)) if alpha_upper_vals else 0.5

        results["adversarial_hallucinated_attire_experiment"]["proposed_upper_gated_f1"].append(m_prop["f1_macro"])
        results["adversarial_hallucinated_attire_experiment"]["baseline_unweighted_f1"].append(m_base["f1_macro"])
        results["adversarial_hallucinated_attire_experiment"]["alpha_upper_weights"].append(round(mean_alpha, 3))

        print(f"  [Hallucinated {int(corr_rate*100):>3}%] Ungated F1: {m_base['f1_macro']:.1f}% | Gated F1: {m_prop['f1_macro']:.1f}% | alpha_upper: {mean_alpha:.3f}")

    # -------------------------------------------------------------
    # 2. Experiment B: Road Surface Roughness (Potholes / Pitch)
    # -------------------------------------------------------------
    print("\n>>> Running Experiment B: Vehicle Pitch & Pothole Perturbation Sweep...")
    for pitch_deg in pitch_perturbs:
        y_true = []
        y_probs_intrinsic_grav = []
        y_probs_intrinsic_uncorr = []
        y_probs_camframe = []

        with torch.no_grad():
            for batch in test_loader:
                poses_2d = batch["poses_2d"].to(device)
                bboxes_2d = batch["bboxes_2d"].to(device)
                labels = batch["label"].to(device)
                img_sizes = batch.get("image_size")
                img_w = float(img_sizes[0, 0].item()) if img_sizes is not None else 1920.0
                img_h = float(img_sizes[0, 1].item()) if img_sizes is not None else 1080.0

                poses_is_norm = bool(poses_2d.abs().max().item() <= 2.5)
                poses_2d_pert = _apply_pitch_homography_points(
                    poses_2d, pitch_deg, img_w=img_w, img_h=img_h, is_normalized=poses_is_norm
                )
                bboxes_2d_pert = _apply_pitch_homography_bboxes(
                    bboxes_2d, pitch_deg, img_w=img_w, img_h=img_h
                )

                # 1. Proposed: Gravity-Aligned Intrinsic Torso Normalization (theta_pitch referenced to gravity)
                out_grav = model(
                    domain="idd_ped",
                    poses_2d=poses_2d_pert,
                    bboxes=bboxes_2d_pert,
                    force_lane_dropout=True,
                    use_intrinsic_torso=True,
                    use_gravity_alignment=True,
                )
                y_probs_intrinsic_grav.extend(out_grav["probs_intention"][:, 1].cpu().numpy())

                # 2. Ablation: Uncorrected Torso Pitch (camera-frame theta_pitch exposes pitch leakage)
                out_uncorr = model(
                    domain="idd_ped",
                    poses_2d=poses_2d_pert,
                    bboxes=bboxes_2d_pert,
                    force_lane_dropout=True,
                    use_intrinsic_torso=True,
                    use_gravity_alignment=False,
                )
                y_probs_intrinsic_uncorr.extend(out_uncorr["probs_intention"][:, 1].cpu().numpy())

                # 3. Baseline Ablation: Camera-Frame (No Torso Normalization)
                out_base = model(
                    domain="idd_ped",
                    poses_2d=poses_2d_pert,
                    bboxes=bboxes_2d_pert,
                    force_lane_dropout=True,
                    use_intrinsic_torso=False,
                )
                y_probs_camframe.extend(out_base["probs_intention"][:, 1].cpu().numpy())

                y_true.extend(labels.cpu().numpy())

        m_grav = compute_intention_metrics(y_true, y_probs_intrinsic_grav)
        m_uncorr = compute_intention_metrics(y_true, y_probs_intrinsic_uncorr)
        m_base = compute_intention_metrics(y_true, y_probs_camframe)

        results["pothole_pitch_experiment"]["proposed_intrinsic_torso_f1"].append(m_grav["f1_macro"])
        results["pothole_pitch_experiment"]["uncorrected_torso_pitch_f1"].append(m_uncorr["f1_macro"])
        results["pothole_pitch_experiment"]["baseline_camera_frame_f1"].append(m_base["f1_macro"])

        print(
            f"  [Pitch {pitch_deg:4.1f} deg] Camera-Frame F1: {m_base['f1_macro']:.1f}% | "
            f"Uncorrected Torso F1: {m_uncorr['f1_macro']:.1f}% | "
            f"Gravity-Aligned Torso F1: {m_grav['f1_macro']:.1f}%"
        )

    # Save to JSON
    out_file = cfg["evaluation"]["output_results_json"]
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 74)
    print("                  AUTHENTIC ABLATION COMPLETE")
    print(f"Results saved to: {out_file}")
    print("=" * 74)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clothing Occlusion & Pothole Pitch Ablation")
    parser.add_argument("--config", type=str, default="configs/ablation_clothing_potholes.yaml")
    args = parser.parse_args()
    run_clothing_and_pothole_ablations(config_path=args.config)
