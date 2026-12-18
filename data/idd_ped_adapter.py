"""
IDD-PeD (Indian Driving Dataset - Pedestrian) Adapter
====================================================
Parses IDD-PeD dataset files:
- 2D Keypoints from MMPose (17 COCO joints)
- Spatial bounding boxes and occlusion flags
- 6 Fine-Grained Behavioral Attributes:
    1. Crossing Behavior (CU, CFU, CD, CFD, CI, N/A)
    2. Traffic Interaction (WTT, HG, Other, N/A)
    3. Pedestrian Activity (Walking, Sprinting, N/A)
    4. Attention Indicators (LOS, FTT, NL, DB)
    5. Social Dynamics (GS, CFA, AWC, N/A)
    6. Stationary Behavior (Sitting, Standing, IWA, Other, N/A)
- Unstructured Scene Attributes: missing lane markings, absence of traffic lights
"""

import os
import json
import glob
import numpy as np
from typing import Dict, List, Any, Optional
from data.joint_taxonomy import coco_to_canonical

# Canonical Mapping for Crossing Intention
# Positive (Crossing = 1): CU, CFU, CD, CFD
# Negative (Not Crossing = 0): N/A, CI (Crossing Irrelevant to ego-vehicle)
CROSSING_LABELS_MAP = {
    "CU": 1,   # Crossing Undesignated
    "CFU": 1,  # Crossing Fast Undesignated
    "CD": 1,   # Crossing Designated
    "CFD": 1,  # Crossing Fast Designated
    "CI": 0,   # Crossing Irrelevant
    "N/A": 0,  # Not Crossing
}


class IDDPeDAdapter:
    """
    Adapter for IDD-PeD sequences.
    """

    def __init__(self, data_root: Optional[str] = None, fps: float = 10.0):
        self.data_root = data_root
        self.fps = fps
        self.samples: List[Dict[str, Any]] = []

    def load_from_directory(self, dir_path: str) -> int:
        """Loads all processed .json or .npz IDD-PeD files from dir_path."""
        if not os.path.exists(dir_path):
            return 0

        files = sorted(glob.glob(os.path.join(dir_path, "*.json")) + 
                       glob.glob(os.path.join(dir_path, "*.npz")))
        for fpath in files:
            sample = self.parse_file(fpath)
            if sample is not None:
                self.samples.append(sample)
        return len(self.samples)

    def parse_file(self, fpath: str) -> Optional[Dict[str, Any]]:
        """Parses a single IDD-PeD annotation file (.json or .npz)."""
        try:
            if fpath.endswith(".json"):
                with open(fpath, "r") as f:
                    raw = json.load(f)
                kpts_17 = np.array(raw["keypoints_2d"], dtype=np.float32)
                bboxes = np.array(raw.get("bboxes_2d", np.zeros((len(kpts_17), 4), dtype=np.float32)), dtype=np.float32)
                seq_id = str(raw.get("sequence_id", os.path.basename(fpath)))
                track_id = str(raw.get("track_id", 0))
                behaviors = raw.get("behavioral_attributes", {})
                lane_present = bool(raw.get("lane_markings_present", False))
                traffic_light = bool(raw.get("traffic_light_present", False))
                has_intention_label = "intention_label" in raw
                raw_intention_label = int(raw["intention_label"]) if has_intention_label else 0
                cross_pt = int(raw.get("crossing_point", -1))
                frames = np.array(raw.get("frames", np.arange(len(kpts_17))), dtype=np.int64)
                has_pose = np.array(raw.get("has_pose", np.ones(len(kpts_17), dtype=bool)), dtype=bool)
                num_posed = int(raw.get("num_posed_frames", int(has_pose.sum())))
                img_w = float(raw.get("width", 1920.0))
                img_h = float(raw.get("height", 1080.0))
            elif fpath.endswith(".npz"):
                data = np.load(fpath, allow_pickle=True)
                kpts_17 = data["keypoints_2d"].astype(np.float32)
                bboxes = data["bboxes_2d"].astype(np.float32) if "bboxes_2d" in data else np.zeros((len(kpts_17), 4), dtype=np.float32)
                seq_id = str(data["sequence_id"].item() if hasattr(data["sequence_id"], "item") else data["sequence_id"]) if "sequence_id" in data else os.path.basename(fpath)
                raw_tid = data["track_id"].item() if ("track_id" in data and hasattr(data["track_id"], "item")) else (data["track_id"] if "track_id" in data else 0)
                track_id = str(raw_tid)
                if "behavioral_attributes" in data:
                    beh_val = data["behavioral_attributes"]
                    behaviors = dict(beh_val.item()) if hasattr(beh_val, "item") else dict(beh_val)
                else:
                    behaviors = {}
                lane_present = bool(data["lane_markings_present"]) if "lane_markings_present" in data else False
                traffic_light = bool(data["traffic_light_present"]) if "traffic_light_present" in data else False
                has_intention_label = "intention_label" in data
                raw_intention_label = int(data["intention_label"]) if has_intention_label else 0
                cross_pt = int(data["crossing_point"]) if "crossing_point" in data else -1
                frames = data["frames"].astype(np.int64) if "frames" in data else np.arange(len(kpts_17), dtype=np.int64)
                has_pose = data["has_pose"].astype(bool) if "has_pose" in data else np.ones(len(kpts_17), dtype=bool)
                num_posed = int(data["num_posed_frames"]) if "num_posed_frames" in data else int(has_pose.sum())
                img_w = float(data["width"]) if "width" in data else 1920.0
                img_h = float(data["height"]) if "height" in data else 1080.0
            else:
                return None

            # Convert 17 COCO joints to 15 Canonical joints (2D pixels / normalized)
            canonical_2d = coco_to_canonical(kpts_17)

            cross_attr = behaviors.get("crossing_behavior", "N/A")
            # Determine binary intention label (prefer explicit human annotation)
            if has_intention_label:
                intention_label = raw_intention_label
            else:
                intention_label = CROSSING_LABELS_MAP.get(cross_attr, 0)

            # Fine-grained behavior flags
            is_weaving = behaviors.get("traffic_interaction") == "WTT"
            is_looking_over_shoulder = behaviors.get("attention_indicators") == "LOS"
            is_sprinting = behaviors.get("pedestrian_activity") in ("Sprinting", "MS")

            return {
                "dataset": "idd_ped",
                "sequence_id": seq_id,
                "track_id": track_id,
                "poses_2d": canonical_2d,
                "bboxes_2d": bboxes,
                "frames": frames,
                "has_pose": has_pose,
                "num_posed_frames": num_posed,
                "image_size": (img_w, img_h),
                "behaviors": behaviors,
                "crossing_attribute": cross_attr,
                "intention_label": intention_label,
                "crossing_point": cross_pt,
                "is_weaving": is_weaving,
                "is_looking_over_shoulder": is_looking_over_shoulder,
                "is_sprinting": is_sprinting,
                "lane_markings_present": lane_present,
                "traffic_light_present": traffic_light,
                "num_frames": canonical_2d.shape[0],
            }
        except Exception as e:
            print(f"[IDDPeDAdapter] Error parsing {fpath}: {e}")
            return None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]
