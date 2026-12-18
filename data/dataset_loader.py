"""
PyTorch Datasets and DataLoaders for Waymo 3D and IDD-PeD
=========================================================
Handles batch collation, tensor conversion, temporal standardization,
and robust handling of variable-length real-world tracking sequences.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Dict, List, Any, Optional
from data.waymo_adapter import Waymo3DKeypointAdapter
from data.idd_ped_adapter import IDDPeDAdapter


def pad_or_truncate_sequence(arr: np.ndarray, target_len: int = 16) -> np.ndarray:
    """Standardizes temporal dimension T to target_len via slicing or edge padding."""
    T = arr.shape[0]
    if T == target_len:
        return arr
    elif T > target_len:
        # Take the most recent target_len frames leading up to decision
        return arr[-target_len:]
    else:
        # Edge pad first frame to reach target_len
        pad_count = target_len - T
        pad_prefix = np.repeat(arr[:1], pad_count, axis=0)
        return np.concatenate([pad_prefix, arr], axis=0)


class Waymo3DPyTorchDataset(Dataset):
    def __init__(self, data_dir: str, fps: float = 10.0, seq_len: int = 16):
        self.adapter = Waymo3DKeypointAdapter(fps=fps)
        self.adapter.load_from_directory(data_dir)
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.adapter)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.adapter[idx]
        raw_poses_3d = sample["poses_3d"] # (T, 15, 3)
        features = sample["features"]

        poses_3d_np = pad_or_truncate_sequence(raw_poses_3d, self.seq_len)
        vel_np = pad_or_truncate_sequence(features["velocities"], self.seq_len)
        com_np = pad_or_truncate_sequence(features["com_velocity"], self.seq_len)

        poses_3d = torch.from_numpy(poses_3d_np).float()
        velocities = torch.from_numpy(vel_np).float()
        com_vel = torch.from_numpy(com_np).float()
        label = torch.tensor(sample["intention_label"], dtype=torch.long)

        return {
            "poses_3d": poses_3d,
            "velocities": velocities,
            "com_vel": com_vel,
            "label": label,
            "seq_id": sample["sequence_id"],
        }


class IDDPeDPyTorchDataset(Dataset):
    def __init__(self, data_dir: str, fps: float = 10.0, seq_len: int = 16, samples: Optional[List[Dict[str, Any]]] = None):
        self.fps = fps
        self.seq_len = seq_len
        if samples is not None:
            self.adapter = None
            self.samples = samples
        else:
            self.adapter = IDDPeDAdapter(fps=fps)
            self.adapter.load_from_directory(data_dir)
            self.samples = self.adapter.samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        raw_poses_2d = sample["poses_2d"] # (T, 15, 2)
        raw_bboxes_2d = sample["bboxes_2d"] # (T, 4)
        raw_frames = sample.get("frames", np.arange(len(raw_poses_2d), dtype=np.int64))
        raw_has_pose = sample.get("has_pose", np.ones(len(raw_poses_2d), dtype=bool))

        poses_2d_np = pad_or_truncate_sequence(raw_poses_2d, self.seq_len)
        bboxes_2d_np = pad_or_truncate_sequence(raw_bboxes_2d, self.seq_len)
        frames_np = pad_or_truncate_sequence(raw_frames, self.seq_len)
        has_pose_np = pad_or_truncate_sequence(raw_has_pose, self.seq_len)

        poses_2d = torch.from_numpy(poses_2d_np).float()
        bboxes_2d = torch.from_numpy(bboxes_2d_np).float()
        pose_valid = torch.tensor(bool(np.sum(has_pose_np) >= 8), dtype=torch.bool)
        label = torch.tensor(sample["intention_label"], dtype=torch.long)

        # Fine-grained attribute index
        attr_idx = 0
        if sample.get("crossing_attribute") == "CU":
            attr_idx = 1
        elif sample.get("crossing_attribute") == "CFU":
            attr_idx = 2
        if sample.get("is_weaving"):
            attr_idx = 3
        elif sample.get("is_looking_over_shoulder"):
            attr_idx = 4
        fine_label = torch.tensor(attr_idx, dtype=torch.long)

        lane_val = 1.0 if sample.get("lane_markings_present") else 0.0
        signal_val = 1.0 if sample.get("traffic_light_present") else 0.0

        infra_cues = torch.zeros((self.seq_len, 3), dtype=torch.float32)
        infra_cues[:, 0] = lane_val
        infra_cues[:, 1] = signal_val

        cross_pt = int(sample.get("crossing_point", -1))
        if sample["intention_label"] == 1 and cross_pt > 0:
            last_frame = int(frames_np[-1])
            # crossing_point in IDD-PeD is an absolute video frame index
            remaining_frames = max(0, cross_pt - last_frame)
            ttc_val = float(remaining_frames) / max(self.fps, 1e-6)
            ttc = torch.tensor([ttc_val], dtype=torch.float32)
        else:
            ttc = torch.tensor([0.0], dtype=torch.float32)

        img_w, img_h = sample.get("image_size", (1920.0, 1080.0))
        image_size = torch.tensor([img_w, img_h], dtype=torch.float32)

        return {
            "poses_2d": poses_2d,
            "bboxes_2d": bboxes_2d,
            "infra_cues": infra_cues,
            "pose_valid": pose_valid,
            "image_size": image_size,
            "label": label,
            "fine_label": fine_label,
            "ttc": ttc,
            "seq_id": sample["sequence_id"],
        }


def _group_set_key(seq_id: str) -> str:
    """Extracts group set identifier (e.g. gp_set_0002) from sequence_id."""
    parts = seq_id.split("_")
    if len(parts) >= 3 and parts[0] == "gp" and parts[1] == "set":
        return "_".join(parts[:3])
    return "default_set"


def get_logo_cv_splits(
    data_dir: str,
    seq_len: int = 16,
    batch_size: int = 16,
    num_workers: int = 0,
) -> List[Dict[str, Any]]:
    """
    Constructs Leave-One-Group-Set-Out (LOGO) cross-validation folds across
    the IDD-PeD training group sets (e.g., gp_set_0002, 0004, 0006, 0007).
    """
    ds_full = IDDPeDPyTorchDataset(data_dir, seq_len=seq_len)
    group_sets = sorted({_group_set_key(s["sequence_id"]) for s in ds_full.samples})
    if len(group_sets) < 2:
        raise ValueError(f"Leave-One-Group-Set-Out CV requires >= 2 group sets in {data_dir}, found: {group_sets}")

    folds = []
    for fold_idx, val_set in enumerate(group_sets):
        train_samples = [s for s in ds_full.samples if _group_set_key(s["sequence_id"]) != val_set]
        val_samples = [s for s in ds_full.samples if _group_set_key(s["sequence_id"]) == val_set]
        folds.append({
            "fold_idx": fold_idx,
            "val_group_set": val_set,
            "train_loader": DataLoader(IDDPeDPyTorchDataset(data_dir, seq_len=seq_len, samples=train_samples), batch_size=batch_size, shuffle=True, num_workers=num_workers),
            "val_loader": DataLoader(IDDPeDPyTorchDataset(data_dir, seq_len=seq_len, samples=val_samples), batch_size=batch_size, shuffle=False, num_workers=num_workers),
            "num_train": len(train_samples),
            "num_val": len(val_samples),
            "val_positives": sum(s["intention_label"] for s in val_samples),
        })
    return folds


def get_dataloaders(
    config: dict,
    batch_size: int = 16,
    num_workers: int = 0,
    seq_len: int = 16,
) -> Dict[str, DataLoader]:
    """Builds train and validation dataloaders for both Waymo and IDD-PeD."""
    data_cfg = config.get("data", {})

    loaders = {}
    if os.path.exists(data_cfg.get("waymo_train_dir", "")):
        ds_waymo_train = Waymo3DPyTorchDataset(data_cfg["waymo_train_dir"], seq_len=seq_len)
        loaders["waymo_train"] = DataLoader(ds_waymo_train, batch_size=batch_size, shuffle=True, num_workers=num_workers)

    if os.path.exists(data_cfg.get("waymo_val_dir", "")):
        ds_waymo_val = Waymo3DPyTorchDataset(data_cfg["waymo_val_dir"], seq_len=seq_len)
        loaders["waymo_val"] = DataLoader(ds_waymo_val, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    idd_train_dir = data_cfg.get("idd_ped_train_dir", "")
    idd_val_dir = data_cfg.get("idd_ped_val_dir", "")
    idd_test_dir = data_cfg.get("idd_ped_test_dir", "")

    if idd_val_dir and idd_test_dir and os.path.abspath(idd_val_dir) == os.path.abspath(idd_test_dir):
        raise ValueError(
            f"Data leakage error: idd_ped_val_dir ({idd_val_dir}) must not resolve to the same "
            f"directory as idd_ped_test_dir ({idd_test_dir}). Use Leave-One-Group-Set-Out CV on the "
            f"training sets instead."
        )

    if os.path.exists(idd_train_dir):
        ds_idd_train = IDDPeDPyTorchDataset(idd_train_dir, seq_len=seq_len)
        loaders["idd_train"] = DataLoader(ds_idd_train, batch_size=batch_size, shuffle=True, num_workers=num_workers)

    if idd_val_dir and os.path.exists(idd_val_dir):
        ds_idd_val = IDDPeDPyTorchDataset(idd_val_dir, seq_len=seq_len)
        loaders["idd_val"] = DataLoader(ds_idd_val, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    if idd_test_dir and os.path.exists(idd_test_dir):
        ds_idd_test = IDDPeDPyTorchDataset(idd_test_dir, seq_len=seq_len)
        loaders["idd_test"] = DataLoader(ds_idd_test, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return loaders
