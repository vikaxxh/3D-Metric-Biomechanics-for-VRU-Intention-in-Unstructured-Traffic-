"""
Stage 1: Waymo 3D Metric Biomechanics Pre-Training
=================================================
Pre-trains the Biomechanical STGNN Backbone on high-precision 3D LiDAR
skeletal sequences from the Waymo Open Dataset.
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from models.biomech_backbone import BiomechSTGNNBackbone
from models.ego_motion_compensator import IntrinsicTorsoFrameNormalizer, CameraGravityEstimator
from losses.biomech_physics_loss import BiomechPhysicsLoss
from data.dataset_loader import get_dataloaders
from evaluation.metrics import compute_intention_metrics


def _random_camera_pitch_roll(poses_3d: torch.Tensor, max_deg: float = 15.0) -> tuple:
    """Applies random camera pitch & roll rotations to 3D poses and returns ground-truth gravity up-vector."""
    B, T, _, _ = poses_3d.shape
    device, dtype = poses_3d.device, poses_3d.dtype
    max_rad = max_deg * (3.14159265 / 180.0)
    pitch = (torch.rand(B, device=device, dtype=dtype) * 2.0 - 1.0) * max_rad
    roll = (torch.rand(B, device=device, dtype=dtype) * 2.0 - 1.0) * (0.5 * max_rad)

    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cr, sr = torch.cos(roll), torch.sin(roll)

    # R_x(pitch) @ R_z(roll)
    R = torch.zeros(B, 3, 3, device=device, dtype=dtype)
    R[:, 0, 0] = cr
    R[:, 0, 1] = -sr
    R[:, 1, 0] = cp * sr
    R[:, 1, 1] = cp * cr
    R[:, 1, 2] = -sp
    R[:, 2, 0] = sp * sr
    R[:, 2, 1] = sp * cr
    R[:, 2, 2] = cp

    # Center around pelvis before rotating, then restore pelvis offset
    pelvis = poses_3d[:, :, 8:9, :]
    rel = poses_3d - pelvis
    rel_rot = torch.einsum("bij,btkj->btki", R, rel)
    poses_rot = rel_rot + pelvis

    # World gravity up [0, 1, 0] in camera frame: R[:, :, 1]
    g_cam = R[:, :, 1].unsqueeze(1).expand(B, T, 3)
    return poses_rot, g_cam


def train_waymo_stage1(config_path: str = "configs/waymo_pretrain.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else cfg.get("device", "cpu"))
    os.makedirs("checkpoints", exist_ok=True)

    waymo_dir = cfg.get("data", {}).get("waymo_train_dir", "")
    is_synthetic = "benchmark_data" in waymo_dir
    data_desc = "SYNTHETIC Waymo-format 3D Simulator (NOT real LiDAR)" if is_synthetic else f"Waymo 3D ({waymo_dir})"

    print(f"===============================================================")
    print(f" [STAGE 1] Pre-training 3D Biomechanics + Gravity Estimator")
    print(f" Source: {data_desc}")
    print(f" Device: {device} | Epochs: {cfg['training']['epochs']}")
    print(f"===============================================================")

    # Dataloaders
    loaders = get_dataloaders(cfg, batch_size=cfg["training"]["batch_size"])
    train_loader = loaders.get("waymo_train")
    val_loader = loaders.get("waymo_val")

    if train_loader is None or len(train_loader) == 0:
        print("[Error] No Waymo training data found. Please run data generator first.")
        return

    # Model: Gravity Estimator + Intrinsic Normalizer + Backbone + intention head
    gravity_estimator = CameraGravityEstimator().to(device)
    intrinsic_norm = IntrinsicTorsoFrameNormalizer().to(device)
    backbone = BiomechSTGNNBackbone(
        embed_dim=cfg["model"]["embed_dim"],
        num_temporal_layers=cfg["model"]["num_temporal_layers"],
        num_heads=cfg["model"]["num_heads"],
        dropout=cfg["model"]["dropout"]
    ).to(device)

    head = nn.Sequential(
        nn.LayerNorm(cfg["model"]["embed_dim"]),
        nn.Linear(cfg["model"]["embed_dim"], 2)
    ).to(device)

    physics_loss_fn = BiomechPhysicsLoss(
        weight_bone=cfg["biomechanics"]["weight_bone"],
        weight_bone_var=cfg["biomechanics"]["weight_bone_var"],
        weight_smooth=cfg["biomechanics"]["weight_smooth"],
        weight_ground=cfg["biomechanics"]["weight_ground"]
    )
    cls_criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(
        list(backbone.parameters()) + list(head.parameters()) + list(gravity_estimator.parameters()),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"]
    )

    best_val_f1 = 0.0
    save_path = cfg["training"]["save_checkpoint"]

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        backbone.train()
        head.train()
        gravity_estimator.train()
        total_loss = 0.0

        for batch in train_loader:
            poses_3d = batch["poses_3d"].to(device) # (B, T, 15, 3)
            labels = batch["label"].to(device)

            # Augment with random camera pitch/roll to train gravity estimator
            poses_rot, g_gt = _random_camera_pitch_roll(poses_3d, max_deg=15.0)

            optimizer.zero_grad()
            g_hat = gravity_estimator(poses_rot)
            loss_grav = (1.0 - F.cosine_similarity(g_hat, g_gt, dim=-1)).mean()

            poses_intrinsic = intrinsic_norm(poses_rot, gravity_vec=g_hat, use_gravity_alignment=True)["intrinsic_poses_3d"]
            z_bio = backbone(poses_intrinsic)
            logits = head(z_bio)

            loss_cls = cls_criterion(logits, labels)
            phys_losses = physics_loss_fn(pred_poses_3d=poses_3d)
            loss_phys = phys_losses["loss_bone_prior"] + phys_losses["loss_bone_var"] + phys_losses["loss_smoothness"]

            loss = loss_cls + 0.2 * loss_phys + 0.5 * loss_grav
            loss.backward()
            torch.nn.utils.clip_grad_norm_(backbone.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

        # Validation
        backbone.eval()
        head.eval()
        gravity_estimator.eval()
        val_preds, val_targets = [], []

        with torch.no_grad():
            for batch in val_loader:
                poses_3d = batch["poses_3d"].to(device)
                labels = batch["label"].to(device)

                g_hat = gravity_estimator(poses_3d)
                poses_intrinsic = intrinsic_norm(poses_3d, gravity_vec=g_hat, use_gravity_alignment=True)["intrinsic_poses_3d"]
                z_bio = backbone(poses_intrinsic)
                logits = head(z_bio)
                probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()

                val_preds.extend(probs)
                val_targets.extend(labels.cpu().numpy())

        metrics = compute_intention_metrics(val_targets, val_preds)
        val_f1 = metrics["f1_macro"]

        print(f"Epoch {epoch:02d}/{cfg['training']['epochs']:02d} | "
              f"Train Loss: {total_loss / len(train_loader):.4f} | "
              f"Val Acc: {metrics['accuracy']:.1f}% | "
              f"Val F1: {metrics['f1_macro']:.1f}% | "
              f"AUC: {metrics['auc_roc']:.3f}")

        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            torch.save({
                "backbone_state": backbone.state_dict(),
                "gravity_estimator_state": gravity_estimator.state_dict(),
                "head_state": head.state_dict(),
                "metrics": metrics,
                "is_synthetic_pretrain": is_synthetic,
                "epoch": epoch,
            }, save_path)

    print(f"\n[Stage 1 Complete] Best Biomechanics + Gravity checkpoint saved to: {save_path}")
    return save_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 1: Waymo 3D Biomechanics Pre-training")
    parser.add_argument("--config", type=str, default="configs/waymo_pretrain.yaml")
    args = parser.parse_args()
    train_waymo_stage1(config_path=args.config)
