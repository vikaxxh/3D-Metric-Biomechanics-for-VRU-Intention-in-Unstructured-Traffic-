"""
Official IDD-PeD Real Dataset Extractor & Preprocessor
======================================================
Parses authentic IDD-PeD annotations and MMPose 2D body poses:
- Source DB: data/raw_idd_ped/data/IDDPedestrian/data_cache/iddp_database.pkl
- Source Poses: data/raw_idd_ped/Intention/data/features/iddp/poses/pose_gp_set_*_iddp_body2d.pkl
- Official Split Protocol (defined in data/raw_idd_ped/README.md lines 191-194 and
  data/raw_idd_ped/Intention/iddped_interface.py lines 82-85):
    Train: ['gp_set_0001', 'gp_set_0002', 'gp_set_0004', 'gp_set_0006', 'gp_set_0007'] (3,284 tracks)
    Test:  ['gp_set_0003', 'gp_set_0005', 'gp_set_0008', 'gp_set_0009'] (1,632 tracks)

Extracts:
1. Pose-matched subset (min_track_len >= 16 posed frames) -> data/real_data/idd_ped
2. Full official split (all 3,284 train + 1,632 test tracks, storing has_pose mask for
   box-only fallback on short/unposed tracks & gp_set_0001) -> data/real_data/idd_ped_full
"""

import os
import glob
import pickle
import argparse
from collections import Counter
import numpy as np


OFFICIAL_TRAIN_SETS = ['gp_set_0001', 'gp_set_0002', 'gp_set_0004', 'gp_set_0006', 'gp_set_0007']
OFFICIAL_TEST_SETS  = ['gp_set_0003', 'gp_set_0005', 'gp_set_0008', 'gp_set_0009']

# Official IDD-PeD scalar-to-label mappings from iddped_interface.py
BEHAVIOR_MAPS = {
    "CrossingBehavior": {0: "CU", 1: "CFU", 2: "CD", 3: "CFD", 4: "N/A", -1: "CI"},
    "TrafficInteraction": {0: "WTT", 1: "HG", 2: "Other", 3: "N/A"},
    "PedestrianActivity": {0: "Walking", 1: "MS", 2: "N/A"},
    "AttentionIndicators": {0: "LOS", 1: "FTT", 2: "NL", 3: "DB"},
}


def _summarize_behavior(seq_codes, mapping, default="N/A"):
    """Selects dominant non-trivial behavior label across matched frames."""
    labels = [mapping.get(int(c), default) for c in seq_codes]
    if not labels:
        return default
    active = [l for l in labels if l not in ("N/A", "CI")]
    pool = active if active else labels
    return Counter(pool).most_common(1)[0][0]


def _load_pose_pickle(pose_dir: str, set_id: str) -> tuple:
    """Loads pose pickle for set_id, explicitly reporting upstream corrupt/empty files."""
    pose_files = sorted(glob.glob(os.path.join(pose_dir, f"pose_{set_id}*.pkl")))
    if not pose_files:
        print(f"[{set_id}] No pose pickle found; all tracks will use box-only fallback.")
        return {}, "missing"

    pf_path = pose_files[0]
    fsize = os.path.getsize(pf_path)
    if fsize <= 16:
        print(
            f"[{set_id}] Pose file {os.path.basename(pf_path)} is an empty/placeholder file "
            f"({fsize} bytes in upstream Ruthvik9/IDD-PeD repo); tracks have 0 poses (box-only fallback)."
        )
        return {}, f"empty_placeholder_{fsize}B"

    try:
        with open(pf_path, "rb") as pf:
            pose_dict = pickle.load(pf)
        print(f"[{set_id}] Loaded pose file: {os.path.basename(pf_path)} ({len(pose_dict)} videos)")
        return pose_dict, "ok"
    except Exception as e:
        print(f"[{set_id}] Failed loading {os.path.basename(pf_path)} ({e}); tracks will use box-only fallback.")
        return {}, f"error:{e}"


def extract_real_idd_ped(
    db_path: str = "data/raw_idd_ped/data/IDDPedestrian/data_cache/iddp_database.pkl",
    pose_dir: str = "data/raw_idd_ped/Intention/data/features/iddp/poses",
    output_root: str = "data/real_data/idd_ped",
    min_track_len: int = 16,
    include_fallback_tracks: bool = False,
):
    mode_label = "FULL OFFICIAL SPLIT (WITH BOX FALLBACK)" if include_fallback_tracks else f"POSE-MATCHED SUBSET (MIN_POSED_FRAMES >= {min_track_len})"
    print("=" * 84)
    print(f"      INGESTING AUTHENTIC REAL IDD-PeD: {mode_label}")
    print("=" * 84)

    if not os.path.exists(db_path):
        raise FileNotFoundError(f"IDD-PeD database not found at: {db_path}")

    with open(db_path, "rb") as f:
        db = pickle.load(f)

    os.makedirs(os.path.join(output_root, "train"), exist_ok=True)
    os.makedirs(os.path.join(output_root, "test"), exist_ok=True)

    summary = {
        "train": {"saved": 0, "crossing": 0, "not_crossing": 0, "total_frames": 0, "posed_frames": 0, "fallback_tracks": 0},
        "test":  {"saved": 0, "crossing": 0, "not_crossing": 0, "total_frames": 0, "posed_frames": 0, "fallback_tracks": 0},
    }

    all_sets = OFFICIAL_TRAIN_SETS + OFFICIAL_TEST_SETS

    for set_id in all_sets:
        if set_id not in db:
            print(f"[Notice] {set_id} not in database keys, skipping.")
            continue

        split = "train" if set_id in OFFICIAL_TRAIN_SETS else "test"
        out_split_dir = os.path.join(output_root, split)
        pose_dict, pose_status = _load_pose_pickle(pose_dir, set_id)

        vids = db[set_id]

        for vid_name, vid_info in vids.items():
            peds = vid_info.get("pedestrian_annotations", {})
            vid_poses = pose_dict.get(vid_name, {})
            vid_w = int(vid_info.get("width", 1920))
            vid_h = int(vid_info.get("height", 1080))

            for ped_id, ped_data in peds.items():
                frames = ped_data.get("frames", [])
                bboxes = ped_data.get("bbox", [])
                attrs = ped_data.get("attributes", {})
                behavior = ped_data.get("behavior", {})

                if not include_fallback_tracks and len(frames) < min_track_len:
                    continue

                valid_frames = []
                matched_indices = []
                matched_kpts = []
                matched_bboxes = []
                has_pose_flags = []

                for i, fid in enumerate(frames):
                    pose_k = f"{fid:05d}_{ped_id}"
                    has_p = pose_k in vid_poses
                    if has_p:
                        raw_kpts = vid_poses[pose_k]
                        kpts_17 = np.array(raw_kpts, dtype=np.float32).reshape(17, 2)
                    elif include_fallback_tracks:
                        kpts_17 = np.zeros((17, 2), dtype=np.float32)
                    else:
                        continue

                    valid_frames.append(fid)
                    matched_indices.append(i)
                    matched_kpts.append(kpts_17)
                    has_pose_flags.append(has_p)
                    if i < len(bboxes):
                        matched_bboxes.append(bboxes[i])
                    else:
                        matched_bboxes.append([0.0, 0.0, 1.0, 1.0])

                num_posed = int(sum(has_pose_flags))
                if not include_fallback_tracks and num_posed < min_track_len:
                    continue
                if len(matched_kpts) == 0:
                    continue

                kpts_arr = np.stack(matched_kpts, axis=0) # (T, 17, 2)
                bbox_arr = np.array(matched_bboxes, dtype=np.float32) # (T, 4)
                has_pose_arr = np.array(has_pose_flags, dtype=bool)
                label = int(attrs.get("crossing", 0))
                cross_pt = int(attrs.get("crossing_point", -1))

                def _slice_beh(key):
                    seq = behavior.get(key, [])
                    return [seq[idx] for idx in matched_indices if idx < len(seq)]

                behavioral_attrs = {
                    "crossing_behavior": _summarize_behavior(_slice_beh("CrossingBehavior"), BEHAVIOR_MAPS["CrossingBehavior"], "N/A"),
                    "traffic_interaction": _summarize_behavior(_slice_beh("TrafficInteraction"), BEHAVIOR_MAPS["TrafficInteraction"], "N/A"),
                    "pedestrian_activity": _summarize_behavior(_slice_beh("PedestrianActivity"), BEHAVIOR_MAPS["PedestrianActivity"], "N/A"),
                    "attention_indicators": _summarize_behavior(_slice_beh("AttentionIndicators"), BEHAVIOR_MAPS["AttentionIndicators"], "FTT"),
                }
                lane_present = int(attrs.get("crosswalk_usage", 3)) in (0, 2)
                signal_present = int(attrs.get("signalized_type", 0)) != 0

                seq_id = f"{set_id}_{vid_name}_{ped_id}"
                out_path = os.path.join(out_split_dir, f"{seq_id}.npz")

                np.savez_compressed(
                    out_path,
                    sequence_id=seq_id,
                    track_id=ped_id,
                    frames=np.array(valid_frames),
                    keypoints_2d=kpts_arr,
                    bboxes_2d=bbox_arr,
                    has_pose=has_pose_arr,
                    num_posed_frames=num_posed,
                    behavioral_attributes=behavioral_attrs,
                    lane_markings_present=lane_present,
                    traffic_light_present=signal_present,
                    width=vid_w,
                    height=vid_h,
                    intention_label=label,
                    crossing_point=cross_pt,
                    is_real=True,
                    dataset_name="IDD-PeD",
                )

                summary[split]["saved"] += 1
                if num_posed < min_track_len:
                    summary[split]["fallback_tracks"] += 1
                if label == 1:
                    summary[split]["crossing"] += 1
                else:
                    summary[split]["not_crossing"] += 1
                summary[split]["total_frames"] += len(matched_kpts)
                summary[split]["posed_frames"] += num_posed

    print("\n" + "=" * 84)
    print(f"         REAL IDD-PeD INGESTION SUMMARY ({mode_label})")
    print("=" * 84)
    for sp in ["train", "test"]:
        s = summary[sp]
        cr_pct = (s['crossing'] / s['saved'] * 100) if s['saved'] > 0 else 0
        print(
            f"  {sp.upper():<6}: {s['saved']:>5} Tracks ({s['fallback_tracks']:>4} box-fallback) | "
            f"{s['total_frames']:>7} Frames ({s['posed_frames']:>6} posed) | "
            f"Crossing: {s['crossing']} ({cr_pct:.1f}%) | Not-Cross: {s['not_crossing']}"
        )
    print("=" * 84)
    print(f"Data saved to: {output_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest authentic IDD-PeD dataset (pose-matched and/or full official split).")
    parser.add_argument("--both", action="store_true", help="Ingest both pose-matched subset and full official split.")
    parser.add_argument("--full", action="store_true", help="Ingest full official split with box-only fallback.")
    args = parser.parse_args()

    if args.both:
        extract_real_idd_ped(output_root="data/real_data/idd_ped", min_track_len=16, include_fallback_tracks=False)
        extract_real_idd_ped(output_root="data/real_data/idd_ped_full", min_track_len=16, include_fallback_tracks=True)
    elif args.full:
        extract_real_idd_ped(output_root="data/real_data/idd_ped_full", min_track_len=16, include_fallback_tracks=True)
    else:
        extract_real_idd_ped(output_root="data/real_data/idd_ped", min_track_len=16, include_fallback_tracks=False)
