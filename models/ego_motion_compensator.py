"""
Ego-Motion & Road Roughness Invariance Module (Gravity-Referenced)
=================================================================
1. Intrinsic Torso Basis [u_x, u_y, u_z]:
   Gram-Schmidt orthonormalization removes global camera rotation from limb articulation.
2. Gravity-Referenced Trunk APA Lean:
   Measuring theta_pitch in the raw camera frame absorbs vehicle pitch from potholes
   and reintroduces pitch corruption into the upper-body stream.
   To prevent pitch leakage, CameraGravityEstimator estimates the camera-frame gravity
   unit vector g_hat (trained on 3D sequences with known gravity/pitch), and
   IntrinsicTorsoFrameNormalizer rotates u_y and u_z into the gravity-aligned frame
   before extracting theta_pitch and theta_roll.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CameraGravityEstimator(nn.Module):
    """
    Estimates the gravity up-direction unit vector g_hat (B, T, 3) in camera coordinates
    from a 3D skeleton sequence (trained with pitch-augmented 3D ground-truth gravity).
    """
    def __init__(self, num_joints: int = 15, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_joints * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )
        # Initialize bias toward canonical camera vertical +Y [0, 1, 0]
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor([0.0, 1.0, 0.0]))

    def forward(self, poses_3d: torch.Tensor) -> torch.Tensor:
        """
        Args:
            poses_3d: (B, T, 15, 3) in camera coordinates
        Returns:
            g_hat: (B, T, 3) unit gravity up-vector in camera frame
        """
        B, T, J, _ = poses_3d.shape
        rel = poses_3d - poses_3d[:, :, 8:9, :]
        feat = rel.reshape(B, T, J * 3)
        g_raw = self.net(feat)
        return F.normalize(g_raw, dim=-1, eps=1e-6)


def compute_gravity_alignment_rotation(gravity_vec: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Builds rotation matrix R_grav (B, T, 3, 3) mapping camera-frame vectors into a
    gravity-aligned frame where +Y aligns with gravity_vec.
    """
    e_y = F.normalize(gravity_vec, dim=-1, eps=eps) # (B, T, 3)
    cam_x = torch.zeros_like(e_y)
    cam_x[..., 0] = 1.0
    # Fallback if e_y is nearly parallel to X
    near_x = (torch.abs(e_y[..., 0]) > 0.95).unsqueeze(-1)
    alt_x = torch.zeros_like(e_y)
    alt_x[..., 2] = 1.0
    ref_x = torch.where(near_x, alt_x, cam_x)

    proj = torch.sum(ref_x * e_y, dim=-1, keepdim=True) * e_y
    e_x = F.normalize(ref_x - proj, dim=-1, eps=eps)
    e_z = F.normalize(torch.cross(e_x, e_y, dim=-1), dim=-1, eps=eps)
    return torch.stack([e_x, e_y, e_z], dim=-2) # (B, T, 3, 3)


class IntrinsicTorsoFrameNormalizer(nn.Module):
    """
    Decouples pedestrian limb articulation from global camera coordinate rotations
    while extracting gravity-referenced trunk forward pitch (APA) when gravity_vec is supplied.
    """
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(
        self,
        poses_3d: torch.Tensor,
        gravity_vec: torch.Tensor = None,
        use_gravity_alignment: bool = True,
    ) -> dict:
        """
        Args:
            poses_3d: (B, T, 15, 3) in camera/metric coordinates
                      Assumes camera coordinates with Z = depth, Y = vertical, X = lateral
            gravity_vec: Optional (B, T, 3) estimated gravity up-vector in camera coordinates
            use_gravity_alignment: If True and gravity_vec is provided, rotate torso axes
                into the gravity-aligned frame before extracting theta_pitch / theta_roll.
        Returns:
            dict containing:
                'intrinsic_poses_3d': (B, T, 15, 3) intrinsic relative limb articulation
                'torso_orientation_features': (B, T, 6) [theta_pitch, theta_roll, u_y (3), u_z (1)]
                'torso_rotation': (B, T, 3, 3) rotation matrices
                'pelvis_trajectory': (B, T, 3) root translation path
        """
        B, T, J, _ = poses_3d.shape

        # 1. Pelvis Root Centering (Joint 8 = Pelvis)
        pelvis_pos = poses_3d[:, :, 8:9, :] # (B, T, 1, 3)
        rel_poses = poses_3d - pelvis_pos   # (B, T, 15, 3)

        # 2. Compute Orthonormal Torso Basis
        # Joint 1: Neck, Joint 8: Pelvis (Centered at origin)
        neck_pos = rel_poses[:, :, 1, :] # (B, T, 3)
        spine_vec = neck_pos # vector from pelvis to neck
        spine_norm = torch.clamp(torch.norm(spine_vec, dim=-1, keepdim=True), min=self.eps)
        u_y = spine_vec / spine_norm # (B, T, 3): unit spine axis

        # Joint 2: Left Shoulder, Joint 3: Right Shoulder
        l_sh = rel_poses[:, :, 2, :] # (B, T, 3)
        r_sh = rel_poses[:, :, 3, :] # (B, T, 3)
        lateral = l_sh - r_sh        # (B, T, 3)

        # Gram-Schmidt orthogonalization: ensure u_x is orthogonal to u_y
        proj = torch.sum(lateral * u_y, dim=-1, keepdim=True) * u_y
        u_x_raw = lateral - proj
        u_x = u_x_raw / torch.clamp(torch.norm(u_x_raw, dim=-1, keepdim=True), min=self.eps)

        # Forward chest normal u_z = u_x x u_y
        u_z = torch.cross(u_x, u_y, dim=-1)
        u_z = u_z / torch.clamp(torch.norm(u_z, dim=-1, keepdim=True), min=self.eps)

        # Construct Rotation Matrix R = [u_x, u_y, u_z]^T: shape (B, T, 3, 3)
        R_torso = torch.stack([u_x, u_y, u_z], dim=-2) # (B, T, 3, 3)

        # 3. Intrinsic Relative Articulation (Limb flexion, knee angles — strictly rotation-invariant)
        intrinsic_poses = torch.einsum("btjd,btkd->btjk", rel_poses, R_torso)

        # 4. Trunk Posture (APA Lean): gravity-referenced if gravity_vec is available
        if use_gravity_alignment and gravity_vec is not None:
            R_grav = compute_gravity_alignment_rotation(gravity_vec, eps=self.eps)
            u_y_ref = torch.einsum("btkd,btd->btk", R_grav, u_y)
            u_z_ref = torch.einsum("btkd,btd->btk", R_grav, u_z)
        else:
            u_y_ref = u_y
            u_z_ref = u_z

        theta_pitch = torch.asin(torch.clamp(u_y_ref[..., 2:3], -0.99, 0.99)) # (B, T, 1)
        theta_roll = torch.asin(torch.clamp(u_y_ref[..., 0:1], -0.99, 0.99))  # (B, T, 1)

        # [theta_pitch (1), theta_roll (1), u_y_ref (3), chest_forward_z (1)] = 6 dims
        torso_orientation_features = torch.cat([
            theta_pitch,
            theta_roll,
            u_y_ref,
            u_z_ref[..., 2:3]
        ], dim=-1) # (B, T, 6)

        return {
            "intrinsic_poses_3d": intrinsic_poses,
            "torso_orientation_features": torso_orientation_features,
            "torso_rotation": R_torso,
            "pelvis_trajectory": pelvis_pos.squeeze(2),
        }
