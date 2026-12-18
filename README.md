# Bridging the Reality Gap: 3D Metric Biomechanics for VRU Intention in Unstructured Traffic

Implementation and benchmark evaluation harness for pedestrian crossing intention prediction in unstructured urban environments (**IDD-PeD**), using 3D metric biomechanical priors transferred from 3D skeletal sequences (currently bundled with a **synthetic Waymo-format 3D kinematic prior** in `data/benchmark_data/waymo/`, replaceable with real Waymo Open Dataset / Waymo-3DSkelMo sequences via `data/waymo_adapter.py`).

---

## 1. Research Motivation & Core Contributions

Existing vision-centric models for Vulnerable Road User (VRU) intention (e.g., trained on PIE or JAAD) rely heavily on structured Western traffic assumptions: designated zebra crosswalks, painted lane markers, strict signal compliance, and rigid Western attire. 

When transferred to unstructured mixed traffic in the Global South (e.g., Indian traffic recorded in **IDD-PeD**), these models experience catastrophic failure modes:
1. **Infrastructure Dropout**: Absence of painted lanes and traffic lights; pedestrians cross undesignated at arbitrary points.
2. **Attire Occlusion**: Flowing traditional clothing (saris, kurtas, dhotis) obscures or induces hallucinated lower-limb keypoints (knees, ankles).
3. **Camera Pitch Shocks**: Road irregularities (potholes, speed bumps, unpaved surfaces) induce severe vehicle pitch and roll, corrupting 2D monocular joint trajectories with non-human vertical velocity spikes.
4. **Monocular Scale Ambiguity**: Lack of metric 3D depth leaves distances and approach speeds uncalibrated.

### Core Contributions
* **Cross-Modal 3D $\rightarrow$ Monocular Transfer**: Transfers 3D metric kinematic priors (currently pre-trained on the synthetic Waymo-format 3D simulator unless external real Waymo LiDAR skeletons are supplied) into uncalibrated monocular IDD-PeD sequences via Multi-Kernel Maximum Mean Discrepancy (MK-MMD) and anthropometric invariants.
* **Physiologically Grounded Postural Gating**: Decouples the human skeleton into an upper-body sub-graph (head, neck, torso) and lower-body sub-graph (pelvis, legs). Tested under both oracle confidence dropout and non-oracle high-confidence hallucinated lower-limb noise.
* **Gravity-Referenced Intrinsic Torso Normalization**: Gram-Schmidt orthonormalization of the pedestrian spine and shoulder vectors removes global camera rotation from limb articulation, while `CameraGravityEstimator` estimates the gravity up-vector so trunk APA lean (`theta_pitch`) is gravity-referenced rather than absorbing camera pothole pitch.
* **Unstructured Traffic Stress-Test Protocol**: Empirical robustness benchmarking under progressive lower-limb masking/hallucination (0% to 100%), projective camera pitch homographies ($0^\circ$ to $12^\circ$, comparing camera-frame vs. uncorrected torso pitch vs. gravity-aligned torso), and road infrastructure dropout on both the pose-matched subset (`1,132` tracks) and the full official split (`1,632` tracks with box-only fallback).

---

## 2. Directory Layout

```text
├── checkpoints/              # Model weights (waymo_pretrain_best.pt, idd_transfer_best.pt)
├── configs/                  # Experiment YAML configuration files
│   ├── default_config.yaml
│   ├── waymo_pretrain.yaml
│   ├── idd_ped_transfer.yaml
│   ├── ablation_clothing_potholes.yaml
│   └── ablation_lane_dropout.yaml
├── data/
│   ├── raw_idd_ped/          # Official cloned IDD-PeD repo (IIIT Hyderabad)
│   ├── real_data/
│   │   ├── idd_ped/          # Pose-matched subset (>=16 posed frames: 1,357 train / 1,132 test)
│   │   └── idd_ped_full/     # Full official split (3,284 train / 1,632 test w/ box fallback)
│   ├── benchmark_data/       # Synthetic Waymo-format 3D & synthetic IDD-PeD benchmarks
│   ├── joint_taxonomy.py     # Canonical 15-joint kinematic tree & Winter's bone lengths
│   ├── biomechanics_features.py # Metric velocity, CoM trajectory, acceleration features
│   ├── waymo_adapter.py      # Waymo 3D 14-joint -> Canonical 15-joint adapter
│   ├── idd_ped_adapter.py    # Real IDD-PeD parser (MMPose 17 COCO -> Canonical 15)
│   ├── idd_ped_real_downloader.py # Official IDD-PeD repo fetcher & split verifier
│   ├── synthetic_benchmark_gen.py # Physically consistent 3D/2D benchmark generator
│   └── dataset_loader.py     # PyTorch DataLoaders with temporal standardization & video-disjoint val split
├── models/
│   ├── biolift_former.py     # 2D-to-3D Spatio-temporal lifting transformer
│   ├── biomech_backbone.py   # Bio-STGNN spatio-temporal graph transformer backbone
│   ├── clothing_occlusion_gater.py # Confidence-conditioned upper vs. lower postural gater
│   ├── ego_motion_compensator.py   # Intrinsic torso Gram-Schmidt normalizer (preserves APA lean)
│   ├── cross_domain_bridge.py      # Teacher-student cross-domain coordination
│   ├── context_encoder.py    # Visual context and infrastructure dropout encoder
│   ├── kinematic_distillation_vae.py # Waymo LiDAR variational kinematic prior module
│   └── vr_intention_classifier.py # Multi-task classifier with architectural ablation switches
├── losses/
│   ├── biomech_physics_loss.py # Anthropometric bone prior, rigid invariance, smoothness
│   └── domain_alignment_loss.py # Multi-Kernel MMD and GRL domain discriminator
├── experiments/
│   ├── train_waymo_pretrain.py # Stage 1: Waymo 3D intrinsic-torso pre-training (--config)
│   ├── train_idd_transfer.py   # Stage 2: Cross-domain IDD-PeD adaptation (--config)
│   ├── evaluate_reality_gap.py # Stage 3: Infrastructure dropout evaluation (--config)
│   ├── evaluate_clothing_pothole_ablation.py # Stage 4: Attire occlusion & pitch homography ablations (--config)
│   └── run_all_benchmarks.py # End-to-end training, evaluation, tables, and plotting runner
├── evaluation/
│   ├── icra_benchmark_comparison.py # Head-to-head comparison vs. ICRA 2025 baselines (no heuristic extrapolation)
│   ├── statistical_significance.py  # Bootstrap CIs, paired t-test, Wilcoxon test
│   ├── metrics.py            # Accuracy, Macro F1, AUC-ROC, MPJPE, bone violation
│   └── results/              # Authentic JSON results and LaTeX tables
├── visualization/
│   ├── plot_reality_gap_curves.py # IEEE publication figures (PNG and vector PDF)
│   ├── plot_biomech_skeletons.py  # 3D metric skeleton & lifting comparison plots
│   └── figures/              # Generated publication figures
├── scripts_hpc/              # HPC PBS Pro (.pbs) and Slurm (.sbatch) submission pipeline
│   ├── submit_hpc_pipeline.sh # Master submitter with dependency chaining (-W depend=afterok / --dependency)
│   ├── pbs_waymo_pretrain_gpu.pbs / slurm_waymo_pretrain_gpu.sbatch
│   ├── pbs_idd_ped_transfer_gpu.pbs / slurm_idd_ped_transfer_gpu.sbatch
│   ├── pbs_reality_gap_ablation.pbs / slurm_reality_gap_ablation.sbatch
│   └── pbs_clothing_potholes_ablation.pbs / slurm_clothing_potholes_ablation.sbatch
└── tools/
    ├── audit_real_idd_ped.py # Forensic data auditor & split independence verifier
    └── ingest_real_idd_ped.py # Real data extractor (poses, bboxes, behaviors, infra flags, dimensions)
```

---

## 3. Dataset Audit, Official Split & Limitations

The official IDD-PeD train/test split is defined in [`data/raw_idd_ped/README.md`](file:///home/vikash/Desktop/sk/data/raw_idd_ped/README.md#L191-L194) and [`data/raw_idd_ped/Intention/iddped_interface.py`](file:///home/vikash/Desktop/sk/data/raw_idd_ped/Intention/iddped_interface.py#L82-L85):
* **Official Train Sets**: `['gp_set_0001', 'gp_set_0002', 'gp_set_0004', 'gp_set_0006', 'gp_set_0007']` (20 videos, 3,284 tracks, 352,435 frames, 430 crossing / 13.1%)
* **Official Test Sets**: `['gp_set_0003', 'gp_set_0005', 'gp_set_0008', 'gp_set_0009']` (13 videos, 1,632 tracks, 142,419 frames, 227 crossing / 13.9%)

**Important Data Caveats**:
1. **Upstream `pose_gp_set_0001.pkl` Failure**: In the cloned `Ruthvik9/IDD-PeD` repository, `data/raw_idd_ped/Intention/data/features/iddp/poses/pose_gp_set_0001.pkl` is a **2-byte empty placeholder (`b'\r\n'`)**, so `gp_set_0001` has zero MMPose detections.
2. **Filtered Pose-Matched Subset vs. Full Official Split**: Filtering for `>= 16` posed frames drops short, distant, or heavily occluded tracks (keeping **69%** of test tracks / **81%** of test crossings, removing 44 hard crossing tracks). Published ICRA 2025 baseline numbers are evaluated on the **full 1,632-track split**, so pose-filtered results (`1,132` tracks) are **not** directly comparable unless baselines are re-run on the exact `1,132`-track subset. `tools/ingest_real_idd_ped.py --both` therefore produces both splits:

| Dataset Variant | Split | Group Sets | Videos | Tracks | Crossing | Box-Fallback Tracks |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Pose-Matched** (`idd_ped/`) | Train | `0002, 0004, 0006, 0007` | 13 | 1,357 | 229 (16.9%) | 0 |
| **Pose-Matched** (`idd_ped/`) | Test | `0003, 0005, 0008, 0009` | 13 | 1,132 | 183 (16.2%) | 0 |
| **Full Official** (`idd_ped_full/`) | Train | `0001, 0002, 0004, 0006, 0007` | 20 | 3,284 | 430 (13.1%) | 1,927 |
| **Full Official** (`idd_ped_full/`) | Test | `0003, 0005, 0008, 0009` | 13 | 1,632 | 227 (13.9%) | 500 |

3. **Synthetic Stage 1 Source**: `data/benchmark_data/waymo/` is generated by [`data/synthetic_benchmark_gen.py`](file:///home/vikash/Desktop/sk/data/synthetic_benchmark_gen.py) (inverted-pendulum simulator), **not** real Waymo LiDAR annotations. Claims of real LiDAR distillation require substituting real Waymo Open Dataset / Waymo-3DSkelMo files.
4. **Leakage-Free Leave-One-Group-Set-Out (LOGO) CV**: `data/dataset_loader.py` raises `ValueError` if `idd_ped_val_dir == idd_ped_test_dir`. Stage 2 uses 4-fold LOGO cross-validation across `gp_set_0002`, `0004`, `0006`, and `0007` (`get_logo_cv_splits`) so all 1,357 training tracks (229 positives) participate in out-of-fold validation.

---

## 4. Pipeline Fixes & Implementation Notes

* **Gravity-Referenced Trunk Lean (`theta_pitch`)**: Raw camera-frame `theta_pitch` absorbs camera pitch from potholes. Stage 1 now trains `CameraGravityEstimator` on pitch/roll-augmented 3D poses, and `IntrinsicTorsoFrameNormalizer` projects `u_y` and `u_z` into the estimated gravity frame before computing `theta_pitch` (`use_gravity_alignment=True`). Experiment B in `evaluate_clothing_pothole_ablation.py` evaluates Camera-Frame, Uncorrected Torso Pitch, and Gravity-Aligned Torso side by side.
* **Non-Oracle Attire Stress Test**: Beyond the diagnostic `oracle_confidence_dropout` sweep, `evaluate_clothing_pothole_ablation.py` includes `adversarial_hallucinated_attire` where detection confidences are held high (`0.85–0.95`) while lower-limb joints receive garment-hem drift noise (`p_train_hallucinate_lower=0.20` during training). *Note: true visual attire testing requires painting garment regions over raw IDD-PeD video frames and re-running MMPose (raw video `.tar` archives are not bundled).*
* **Scale-Aware Camera Pitch Homography**: `evaluate_clothing_pothole_ablation.py` applies projective homographies (`H = K R_pitch K^-1`) using normalized intrinsics centered at `(0.5, 0.5)` for `[0, 1]` MMPose keypoints and pixel intrinsics (`width x height`) for bounding boxes.
* **Authentic TTC & Metrics**: Time-to-Cross targets are computed as `max(0, crossing_point - last_frame) / fps` from absolute video frame indices, and `evaluation/icra_benchmark_comparison.py` reports `--` for unmeasured horizons/sub-classes without heuristic multipliers.

---

## 5. How to Run

### Step 1: Verify & Ingest Both Dataset Variants
```bash
python3 tools/audit_real_idd_ped.py
python3 tools/ingest_real_idd_ped.py --both
```

### Step 2: Run Training & Evaluation Locally
```bash
# Stage 1 & Stage 2 training
python3 experiments/train_waymo_pretrain.py --config configs/waymo_pretrain.yaml
python3 experiments/train_idd_transfer.py --config configs/idd_ped_transfer.yaml

# Stage 3: Evaluate infrastructure dropout reality gap
python3 experiments/evaluate_reality_gap.py --config configs/ablation_lane_dropout.yaml

# Stage 4: Evaluate genuine clothing & pothole ablations
python3 experiments/evaluate_clothing_pothole_ablation.py --config configs/ablation_clothing_potholes.yaml

# Generate benchmark tables & IEEE publication figures
python3 evaluation/icra_benchmark_comparison.py
python3 visualization/plot_reality_gap_curves.py
```

### Step 3: Run Full Training on HPC Cluster (PBS Pro / Torque or Slurm)
```bash
# PBS Pro: submit all 4 stages sequentially with automatic dependency chaining
./scripts_hpc/submit_hpc_pipeline.sh pbs dgx

# Slurm: submit all 4 stages sequentially
./scripts_hpc/submit_hpc_pipeline.sh slurm gpu
```
