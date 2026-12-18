"""
VRU Intention and Biomechanical Behavior Classifier
===================================================
Multi-task prediction network:
1. Binary Crossing Intention (Crossing vs. Not Crossing)
2. Fine-Grained Behavioral Attributes (CU, CFU, WTT, LOS)
3. Time-to-Cross (TTC) Horizon Regression (seconds)
4. Dynamic Biomechanical Reliability Gating (Physical Anchor vs Context)
5. True Architectural Ablation Switches:
   - use_intrinsic_torso: Gram-Schmidt torso basis vs raw camera coordinates
   - use_clothing_gater: Dynamic upper/lower gating vs unweighted static baseline
   - disable_biomechanics: Visual Context Only ablation
   - disable_visual_context: Pose/Biomechanics Only ablation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.cross_domain_bridge import CrossDomainBridge
from models.context_encoder import VisualContextEncoder
from models.ego_motion_compensator import IntrinsicTorsoFrameNormalizer, CameraGravityEstimator
from models.clothing_occlusion_gater import ClothingOcclusionAwareGater


class VRUIntentionClassifier(nn.Module):
    def __init__(
        self,
        embed_dim: int = 128,
        num_fine_grained_classes: int = 5, # 0: None, 1: CU, 2: CFU, 3: WTT, 4: LOS
        dropout_prob: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        self.bridge = CrossDomainBridge(embed_dim=embed_dim)
        self.context_encoder = VisualContextEncoder(embed_dim=embed_dim)
        self.gravity_estimator = CameraGravityEstimator()
        self.intrinsic_norm = IntrinsicTorsoFrameNormalizer()
        self.clothing_gater = ClothingOcclusionAwareGater(embed_dim=embed_dim)

        # Dynamic Reliability Gating Network: computes alpha in [0, 1]
        # alpha -> 1: relies on 3D Biomechanics anchor; alpha -> 0: relies on visual context
        self.reliability_gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1),
            nn.Sigmoid()
        )

        # Fusion projection
        self.fusion_norm = nn.LayerNorm(embed_dim)

        # 1. Primary Binary Intention Head
        self.head_intention = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(embed_dim // 2, 2)
        )

        # 2. Fine-Grained Unstructured Behavior Head
        self.head_fine_grained = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(embed_dim // 2, num_fine_grained_classes)
        )

        # 3. Time-to-Cross (TTC) Regression Head (in seconds)
        self.head_ttc = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4),
            nn.GELU(),
            nn.Linear(embed_dim // 4, 1),
            nn.ReLU() # TTC is strictly non-negative
        )

    def _encode_biomech_stream(
        self,
        poses_3d: torch.Tensor,
        use_intrinsic_torso: bool,
        use_gravity_alignment: bool,
        use_clothing_gater: bool,
        confidence_scores: torch.Tensor = None,
        p_train_mask_lower: float = 0.0,
        p_train_hallucinate_lower: float = 0.0,
        simulate_clothing_occlusion: bool = False,
    ) -> tuple:
        """Shared biomechanical encoding (gravity-aligned intrinsic torso + STGNN + attire gater)."""
        pred_gravity = None
        if use_intrinsic_torso:
            if use_gravity_alignment:
                pred_gravity = self.gravity_estimator(poses_3d)
            norm_out = self.intrinsic_norm(
                poses_3d,
                gravity_vec=pred_gravity,
                use_gravity_alignment=use_gravity_alignment,
            )
            poses_in = norm_out["intrinsic_poses_3d"]
            torso_orient = norm_out["torso_orientation_features"]
        else:
            pelvis_pos = poses_3d[:, :, 8:9, :]
            poses_in = poses_3d - pelvis_pos
            torso_orient = torch.zeros(poses_in.size(0), poses_in.size(1), 6, device=poses_in.device, dtype=poses_in.dtype)

        z_backbone = self.bridge.biomech_backbone(poses_in) # (B, embed_dim)

        if use_clothing_gater:
            gate_out = self.clothing_gater(
                poses_in,
                torso_orientation_features=torso_orient,
                confidence_scores=confidence_scores,
                p_train_mask_lower=p_train_mask_lower,
                p_train_hallucinate_lower=p_train_hallucinate_lower,
                simulate_clothing_occlusion=simulate_clothing_occlusion,
            )
            z_gated_seq = gate_out["z_kinematic_fused"].mean(dim=1) # (B, embed_dim)
            z_bio = 0.5 * z_backbone + 0.5 * z_gated_seq
            gate_alpha_upper = gate_out["upper_weight"]
        else:
            # Ablation: static unweighted average without dynamic gating
            u_joints = poses_in[:, :, :8, :].reshape(poses_in.size(0), poses_in.size(1), -1)
            u_in = torch.cat([u_joints, torso_orient], dim=-1)
            l_joints = poses_in[:, :, 8:, :].reshape(poses_in.size(0), poses_in.size(1), -1)
            z_upper = self.clothing_gater.upper_encoder(u_in)
            z_lower = self.clothing_gater.lower_encoder(l_joints)
            z_unweighted = 0.5 * (z_upper + z_lower).mean(dim=1) # (B, embed_dim)
            z_bio = 0.5 * z_backbone + 0.5 * z_unweighted
            gate_alpha_upper = torch.full((poses_in.size(0), poses_in.size(1), 1), 0.5, device=poses_in.device, dtype=poses_in.dtype)

        return z_bio, gate_alpha_upper, pred_gravity

    def forward(
        self,
        domain: str = "idd_ped", # "waymo" or "idd_ped"
        poses_3d: torch.Tensor = None,
        poses_2d: torch.Tensor = None,
        bboxes: torch.Tensor = None,
        infra_cues: torch.Tensor = None,
        confidence_scores: torch.Tensor = None,
        pose_valid_mask: torch.Tensor = None, # (B,) bool: False triggers box-only fallback
        p_train_mask_lower: float = 0.0,
        p_train_hallucinate_lower: float = 0.0,
        simulate_clothing_occlusion: bool = False,
        force_lane_dropout: bool = False,
        use_intrinsic_torso: bool = True,
        use_gravity_alignment: bool = True,
        use_clothing_gater: bool = True,
        disable_biomechanics: bool = False,
        disable_visual_context: bool = False,
    ) -> dict:
        """
        Multi-stream forward pass with explicit ablation controls and box-only fallback.
        """
        lift_outputs = None

        # 1. Extract Biomechanical Stream
        if domain == "waymo":
            poses_3d_src = poses_3d
        else:
            # IDD-PeD: Lift 2D -> 3D
            lift_outputs = self.bridge.lifter(poses_2d)
            poses_3d_src = lift_outputs["pred_poses_3d_global"]

        z_bio, gate_alpha_upper, pred_gravity = self._encode_biomech_stream(
            poses_3d=poses_3d_src,
            use_intrinsic_torso=use_intrinsic_torso,
            use_gravity_alignment=use_gravity_alignment,
            use_clothing_gater=use_clothing_gater,
            confidence_scores=confidence_scores,
            p_train_mask_lower=p_train_mask_lower,
            p_train_hallucinate_lower=p_train_hallucinate_lower,
            simulate_clothing_occlusion=simulate_clothing_occlusion,
        )

        # 2. Extract Visual Context Stream
        if bboxes is not None and not disable_visual_context:
            z_ctx = self.context_encoder(bboxes, infra_cues, force_lane_dropout=force_lane_dropout)
        else:
            z_ctx = torch.zeros_like(z_bio)

        # 3. Dynamic Reliability Gating (with box-only fallback for unposed/short tracks)
        if disable_biomechanics:
            alpha = torch.zeros((z_bio.size(0), 1), device=z_bio.device)
            z_fused = z_ctx
        elif disable_visual_context or bboxes is None:
            alpha = torch.ones((z_bio.size(0), 1), device=z_bio.device)
            z_fused = z_bio
        else:
            gate_input = torch.cat([z_bio, z_ctx], dim=-1)
            alpha = self.reliability_gate(gate_input)
            if pose_valid_mask is not None:
                valid = pose_valid_mask.view(-1, 1).to(dtype=alpha.dtype, device=alpha.device)
                alpha = alpha * valid
            z_fused = alpha * z_bio + (1.0 - alpha) * z_ctx

        z_fused = self.fusion_norm(z_fused)

        # 4. Predictions
        logits_intention = self.head_intention(z_fused)
        logits_fine = self.head_fine_grained(z_fused)
        pred_ttc = self.head_ttc(z_fused).squeeze(-1)

        return {
            "logits_intention": logits_intention,
            "probs_intention": F.softmax(logits_intention, dim=-1),
            "logits_fine_grained": logits_fine,
            "pred_ttc": pred_ttc,
            "reliability_alpha": alpha,
            "gate_alpha_upper": gate_alpha_upper,
            "pred_gravity": pred_gravity,
            "z_bio": z_bio,
            "z_ctx": z_ctx,
            "z_fused": z_fused,
            "lift_outputs": lift_outputs,
        }
