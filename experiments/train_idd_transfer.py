"""
Stage 2: Cross-Domain Reality Gap Transfer & IDD-PeD Adaptation
==============================================================
Transfers the 3D metric biomechanical anchor from Waymo to IDD-PeD:
1. Initializes STGNN backbone with Waymo 3D metric pre-training
2. Trains BioLift-Former to lift monocular 2D keypoints to 3D metric space
3. Applies Physics-Informed losses (rigid bone invariance, kinematics)
4. Domain Alignment via MMD and Domain Adversarial Discriminator
5. Multi-task heads: Binary Intention, Fine-grained Behaviors (CU, CFU, WTT, LOS), TTC
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from models.vr_intention_classifier import VRUIntentionClassifier
from losses.biomech_physics_loss import BiomechPhysicsLoss
from losses.domain_alignment_loss import MultiKernelMMDLoss, DomainDiscriminator
from data.dataset_loader import get_dataloaders, get_logo_cv_splits
from evaluation.metrics import compute_intention_metrics, compute_bone_consistency_violation


def _build_stage2_components(cfg: dict, device: torch.device):
    """Initializes Stage 2 model, discriminator, losses, and optimizer."""
    model = VRUIntentionClassifier(
        embed_dim=cfg["model"]["embed_dim"],
        num_fine_grained_classes=cfg["model"]["num_fine_grained_classes"],
        dropout_prob=cfg["model"]["dropout"],
    ).to(device)

    pretrained_path = cfg["training"].get("pretrained_checkpoint", "checkpoints/waymo_pretrain_best.pt")
    if os.path.exists(pretrained_path):
        ckpt = torch.load(pretrained_path, map_location=device, weights_only=False)
        if "backbone_state" in ckpt:
            model.bridge.biomech_backbone.load_state_dict(ckpt["backbone_state"], strict=False)
        if "gravity_estimator_state" in ckpt:
            model.gravity_estimator.load_state_dict(ckpt["gravity_estimator_state"], strict=False)
        print(f"[Stage 2] Loaded Stage 1 Biomechanics & Gravity Estimator from: {pretrained_path}")

    physics_loss_fn = BiomechPhysicsLoss(
        weight_bone=0.8,
        weight_bone_var=0.4,
        weight_smooth=0.2,
        weight_ground=0.0,
    )
    mmd_loss_fn = MultiKernelMMDLoss()
    domain_disc = DomainDiscriminator(in_features=cfg["model"]["embed_dim"]).to(device)

    cls_weights = torch.tensor([1.0, 4.92], device=device)
    losses = {
        "physics": physics_loss_fn,
        "mmd": mmd_loss_fn,
        "cls": nn.CrossEntropyLoss(weight=cls_weights),
        "fine": nn.CrossEntropyLoss(),
        "ttc": nn.L1Loss(),
        "domain": nn.BCEWithLogitsLoss(),
    }
    optimizer = optim.AdamW(
        list(model.parameters()) + list(domain_disc.parameters()),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    return model, domain_disc, losses, optimizer


def _train_one_epoch(model, domain_disc, losses, optimizer, idd_train, waymo_train, waymo_iter, cfg, device):
    model.train()
    domain_disc.train()
    da_cfg = cfg.get("domain_adaptation", {})
    lambda_mmd = da_cfg.get("lambda_mmd", 0.15)
    lambda_adv = da_cfg.get("lambda_domain_adv", 0.10)
    lambda_phys = da_cfg.get("lambda_physics", 0.3)
    total_loss = 0.0

    for idd_batch in idd_train:
        poses_2d = idd_batch["poses_2d"].to(device)
        bboxes_2d = idd_batch["bboxes_2d"].to(device)
        infra_cues = idd_batch["infra_cues"].to(device)
        pose_valid = idd_batch["pose_valid"].to(device) if "pose_valid" in idd_batch else None
        labels = idd_batch["label"].to(device)
        fine_labels = idd_batch["fine_label"].to(device)
        ttc_gt = idd_batch["ttc"].to(device)

        optimizer.zero_grad()

        out = model(
            domain="idd_ped",
            poses_2d=poses_2d,
            bboxes=bboxes_2d,
            infra_cues=infra_cues,
            pose_valid_mask=pose_valid,
            p_train_mask_lower=0.20,
            p_train_hallucinate_lower=0.20,
            force_lane_dropout=False,
        )

        l_intent = losses["cls"](out["logits_intention"], labels)
        l_fine = losses["fine"](out["logits_fine_grained"], fine_labels)
        l_ttc = losses["ttc"](out["pred_ttc"], ttc_gt.view(-1))

        lifted_3d = out["lift_outputs"]["pred_poses_3d_global"]
        phys_loss = losses["physics"](pred_poses_3d=lifted_3d)
        l_phys = phys_loss["loss_bone_prior"] + phys_loss["loss_bone_var"] + phys_loss["loss_smoothness"]

        l_domain_total = torch.tensor(0.0, device=device)
        if waymo_iter is not None:
            try:
                w_batch = next(waymo_iter)
            except StopIteration:
                waymo_iter = iter(waymo_train)
                w_batch = next(waymo_iter)

            w_poses_3d = w_batch["poses_3d"].to(device)
            w_out = model(domain="waymo", poses_3d=w_poses_3d, disable_visual_context=True)
            z_waymo = w_out["z_bio"]
            z_idd = out["z_bio"]

            l_mmd = losses["mmd"](z_waymo, z_idd)
            disc_w = domain_disc(z_waymo, alpha=0.5)
            disc_i = domain_disc(z_idd, alpha=0.5)
            l_disc = losses["domain"](disc_w, torch.zeros_like(disc_w)) + \
                     losses["domain"](disc_i, torch.ones_like(disc_i))
            l_domain_total = lambda_mmd * l_mmd + lambda_adv * l_disc

        loss = l_intent + 0.3 * l_fine + 0.2 * l_ttc + lambda_phys * l_phys + l_domain_total
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / max(len(idd_train), 1), waymo_iter


def _evaluate_loader(model, loader, device):
    model.eval()
    val_preds, val_targets, val_lifted_all = [], [], []
    with torch.no_grad():
        for batch in loader:
            poses_2d = batch["poses_2d"].to(device)
            bboxes_2d = batch["bboxes_2d"].to(device)
            infra_cues = batch["infra_cues"].to(device)
            pose_valid = batch["pose_valid"].to(device) if "pose_valid" in batch else None
            labels = batch["label"].to(device)

            out = model(
                domain="idd_ped",
                poses_2d=poses_2d,
                bboxes=bboxes_2d,
                infra_cues=infra_cues,
                pose_valid_mask=pose_valid,
                force_lane_dropout=False,
            )
            val_preds.extend(out["probs_intention"][:, 1].cpu().numpy())
            val_targets.extend(labels.cpu().numpy())
            val_lifted_all.append(out["lift_outputs"]["pred_poses_3d_global"].cpu().numpy())

    metrics = compute_intention_metrics(val_targets, val_preds)
    all_lifted_np = np.concatenate(val_lifted_all, axis=0) if val_lifted_all else np.zeros((1, 15, 3))
    bone_viol_pct = compute_bone_consistency_violation(all_lifted_np)
    return metrics, bone_viol_pct, val_preds, val_targets


def train_idd_stage2(config_path: str = "configs/idd_ped_transfer.yaml", cv_fold: str = None):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else cfg.get("device", "cpu"))
    os.makedirs("checkpoints", exist_ok=True)

    epochs = cfg["training"]["epochs"]
    batch_size = cfg["training"]["batch_size"]
    save_path = cfg["training"]["save_checkpoint"]
    cv_mode = cfg["training"].get("cv_mode", "leave_one_group_set_out")
    fold_arg = cv_fold if cv_fold is not None else str(cfg["training"].get("cv_fold", "all"))

    print("==========================================================================")
    print(" [STAGE 2] Cross-Domain Reality Gap Transfer to IDD-PeD (LOGO-CV)")
    print(f" Device: {device} | Epochs: {epochs} | CV Mode: {cv_mode} ({fold_arg})")
    print("==========================================================================")

    # Validates config (raises ValueError if idd_ped_val_dir == idd_ped_test_dir)
    loaders = get_dataloaders(cfg, batch_size=batch_size)
    waymo_train = loaders.get("waymo_train")
    idd_train_full = loaders.get("idd_train")
    if idd_train_full is None or len(idd_train_full) == 0:
        print("[Error] No IDD-PeD training data found.")
        return None

    best_epoch = epochs
    cv_metrics = {}

    if cv_mode == "leave_one_group_set_out":
        folds = get_logo_cv_splits(cfg["data"]["idd_ped_train_dir"], batch_size=batch_size)
        if fold_arg != "all":
            folds = [folds[int(fold_arg)]]

        oof_preds_by_epoch = {e: [] for e in range(1, epochs + 1)}
        oof_targets_by_epoch = {e: [] for e in range(1, epochs + 1)}

        for f_info in folds:
            print(f"\n--- LOGO-CV Fold {f_info['fold_idx']} (Val Set: {f_info['val_group_set']}, "
                  f"Train={f_info['num_train']}, Val={f_info['num_val']}, Val Pos={f_info['val_positives']}) ---")
            model, domain_disc, losses, optimizer = _build_stage2_components(cfg, device)
            waymo_iter = iter(waymo_train) if waymo_train is not None else None

            for epoch in range(1, epochs + 1):
                tr_loss, waymo_iter = _train_one_epoch(
                    model, domain_disc, losses, optimizer,
                    f_info["train_loader"], waymo_train, waymo_iter, cfg, device,
                )
                m, bone_viol, preds, targets = _evaluate_loader(model, f_info["val_loader"], device)
                oof_preds_by_epoch[epoch].extend(preds)
                oof_targets_by_epoch[epoch].extend(targets)
                print(f"  Epoch {epoch:02d}/{epochs:02d} | Loss: {tr_loss:.4f} | "
                      f"Fold Val F1: {m['f1_macro']:.1f}% | AUC: {m['auc_roc']:.3f} | Bone Viol: {bone_viol:.1f}%")

        best_oof_f1 = -1.0
        for epoch in range(1, epochs + 1):
            oof_m = compute_intention_metrics(oof_targets_by_epoch[epoch], oof_preds_by_epoch[epoch])
            if oof_m["f1_macro"] >= best_oof_f1:
                best_oof_f1 = oof_m["f1_macro"]
                best_epoch = epoch
                cv_metrics = oof_m
        print(f"\n[LOGO-CV Summary] Best Aggregated Out-of-Fold Epoch: {best_epoch} | "
              f"OOF Acc: {cv_metrics['accuracy']:.1f}% | OOF F1: {cv_metrics['f1_macro']:.1f}% | "
              f"OOF AUC: {cv_metrics['auc_roc']:.3f}")

    # Train final model on full training group sets for best_epoch selected by LOGO-CV
    print(f"\n>>> Training Final Stage 2 Model on Full Training Split ({best_epoch} epochs)...")
    model, domain_disc, losses, optimizer = _build_stage2_components(cfg, device)
    waymo_iter = iter(waymo_train) if waymo_train is not None else None
    for epoch in range(1, best_epoch + 1):
        tr_loss, waymo_iter = _train_one_epoch(
            model, domain_disc, losses, optimizer,
            idd_train_full, waymo_train, waymo_iter, cfg, device,
        )
        print(f"  Final Train Epoch {epoch:02d}/{best_epoch:02d} | Loss: {tr_loss:.4f}")

    torch.save({
        "model_state": model.state_dict(),
        "domain_disc_state": domain_disc.state_dict(),
        "cv_metrics": cv_metrics,
        "selected_epoch": best_epoch,
    }, save_path)

    print(f"\n[Stage 2 Complete] Final IDD-PeD Transfer Model saved to: {save_path}")
    return save_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 2: Cross-Domain IDD-PeD Transfer (LOGO-CV)")
    parser.add_argument("--config", type=str, default="configs/idd_ped_transfer.yaml")
    parser.add_argument("--cv_fold", type=str, default=None, help="LOGO-CV fold index (0..3) or 'all'")
    args = parser.parse_args()
    train_idd_stage2(config_path=args.config, cv_fold=args.cv_fold)
