"""
ICRA 2025 IDD-PeD Benchmark Comparison & LaTeX Table Generator
==============================================================
Direct head-to-head benchmarking against the official ICRA 2025 IDD-PeD baselines:
1. Single-Frame ResNet baseline
2. ST-GCN 2D pose baseline (Yan et al.)
3. IntentFormer multimodal baseline (Kotseruba et al.)
4. Official IDD-PeD baseline (Bokkasam et al., ICRA 2025)
5. Proposed BioMetric-VRU (Loaded strictly from verified evaluation results)

Zero hardcoded default scores. Requires authentic JSON evaluation artifacts.
"""

import os
import json
from typing import Dict, List, Any, Optional


# Published Baseline Reference Scores from ICRA 2025 IDD-PeD Benchmark Paper (Bokkasam et al.)
PUBLISHED_ICRA2025_BASELINES = {
    "Single-Frame ResNet": {
        "overall_acc": 61.4,
        "f1_macro": 58.2,
        "f1_cu": 55.1,
        "f1_wtt": 48.3,
        "edh_0_5s": 59.8,
        "edh_1_0s": 52.4,
        "edh_1_5s": 46.1,
    },
    "ST-GCN (2D Pose)": {
        "overall_acc": 74.2,
        "f1_macro": 71.8,
        "f1_cu": 69.4,
        "f1_wtt": 62.1,
        "edh_0_5s": 72.5,
        "edh_1_0s": 66.8,
        "edh_1_5s": 59.4,
    },
    "IntentFormer (Multimodal)": {
        "overall_acc": 78.5,
        "f1_macro": 76.9,
        "f1_cu": 74.2,
        "f1_wtt": 68.7,
        "edh_0_5s": 77.1,
        "edh_1_0s": 72.1,
        "edh_1_5s": 64.8,
    },
    "Official IDD-PeD (ICRA 2025)": {
        "overall_acc": 79.8,
        "f1_macro": 78.4,
        "f1_cu": 76.0,
        "f1_wtt": 70.5,
        "edh_0_5s": 78.9,
        "edh_1_0s": 74.3,
        "edh_1_5s": 67.2,
    }
}


def _extract_unstructured_metrics(block: Dict[str, Any], label: str) -> Dict[str, Any]:
    prop = block["models"]["BioMetric_VRU_Proposed"]
    return {
        "label": label,
        "num_tracks": block.get("num_tracks"),
        "overall_acc": prop["acc"][-1],
        "f1_macro": prop["f1"][-1],
        "f1_cu": prop.get("f1_cu", [None])[-1],
        "f1_wtt": prop.get("f1_wtt", [None])[-1],
        "edh_0_5s": prop.get("edh_0_5s", [None])[-1],
        "edh_1_0s": prop.get("edh_1_0s", [None])[-1],
        "edh_1_5s": prop.get("edh_1_5s", [None])[-1],
    }


def load_real_proposed_results(results_path: str = "evaluation/results/reality_gap_ablation.json") -> Optional[Dict[str, Any]]:
    """
    Loads authentic evaluation metrics from test execution output without heuristic extrapolation.
    Distinguishes the pose-matched subset (1,132 tracks) from the full official test split (1,632 tracks).
    """
    if not os.path.exists(results_path):
        return None

    try:
        with open(results_path, "r") as f:
            data = json.load(f)
        out = {
            "pose_matched": _extract_unstructured_metrics(
                data, f"BioMetric-VRU (Pose {data.get('num_tracks', 1132)})"
            )
        }
        if "full_official_test_set" in data:
            full_blk = data["full_official_test_set"]
            out["full_official"] = _extract_unstructured_metrics(
                full_blk, f"BioMetric-VRU (Full {full_blk.get('num_tracks', 1632)})"
            )
        return out
    except Exception as e:
        print(f"[Notice] Could not parse results file ({e}).")
        return None


def _fmt_pct(val: Optional[float], bold: bool = False) -> str:
    if val is None:
        return "--"
    txt = f"{val:.1f}"
    return f"\\textbf{{{txt}}}" if bold else f"{txt}%"


def generate_ascii_benchmark_table(proposed: Optional[Dict[str, Any]]) -> str:
    """Generates an ASCII comparative table for terminal display."""
    header = f"{'Method':<32} | {'Acc':<7} | {'Macro F1':<8} | {'EDH 0.5s':<8} | {'EDH 1.0s':<8} | {'EDH 1.5s':<8}"
    div = "-" * 86
    lines = [
        "Note: Published ICRA 2025 baselines are evaluated on the FULL 1,632-track official test set",
        "      (data/raw_idd_ped/README.md lines 191-194; Intention/iddped_interface.py lines 82-85).",
        "      Pose-matched (>=16 frames, 1,132 tracks) is NOT directly comparable to full-set baselines",
        "      unless baselines are re-run on the exact 1,132-track subset.",
        div,
        header,
        div,
    ]

    for model, s in PUBLISHED_ICRA2025_BASELINES.items():
        line = f"{model:<32} | {s['overall_acc']:>5.1f}% | {s['f1_macro']:>7.1f}% | {s['edh_0_5s']:>7.1f}% | {s['edh_1_0s']:>7.1f}% | {s['edh_1_5s']:>7.1f}%"
        lines.append(line)

    lines.append(div)
    if proposed is not None:
        rows = [proposed["full_official"]] if "full_official" in proposed else []
        rows.append(proposed["pose_matched"])
        for row in rows:
            e05 = f"{row['edh_0_5s']:>7.1f}%" if row["edh_0_5s"] is not None else f"{'--':>8}"
            e10 = f"{row['edh_1_0s']:>7.1f}%" if row["edh_1_0s"] is not None else f"{'--':>8}"
            e15 = f"{row['edh_1_5s']:>7.1f}%" if row["edh_1_5s"] is not None else f"{'--':>8}"
            lines.append(f"{row['label']:<32} | {row['overall_acc']:>5.1f}% | {row['f1_macro']:>7.1f}% | {e05} | {e10} | {e15}")
    else:
        lines.append(f"{'BioMetric-VRU (Proposed)':<32} | {'[Pending Evaluation - Run experiments/evaluate_reality_gap.py]':<50}")
    lines.append(div)
    return "\n".join(lines)


def export_latex_sota_table(output_file: str, proposed: Optional[Dict[str, Any]]):
    """Exports LaTeX code for Table 1 only if real results are available."""
    if proposed is None:
        print(f"[Notice] Skipping {output_file} export because proposed results have not been evaluated yet.")
        return

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Comparative evaluation on IDD-PeD against published ICRA 2025 baselines (evaluated on the official 1,632-track test split defined in \texttt{iddped\_interface.py}). We report both the full 1,632-track split (with bounding-box fallback for short/unposed tracks) and the 1,132-track pose-matched subset ($\ge 16$ posed frames).}",
        r"\label{tab:idd_ped_icra2025_sota}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Overall Acc (\%)} & \textbf{Macro $F_1$ (\%)} & \textbf{CU $F_1$ (\%)} & \textbf{EDH 0.5s (\%)} & \textbf{EDH 1.0s (\%)} & \textbf{EDH 1.5s (\%)} \\",
        r"\midrule",
    ]

    for model, s in PUBLISHED_ICRA2025_BASELINES.items():
        is_sub = (model == "Official IDD-PeD (ICRA 2025)")
        f_acc = f"\\underline{{{s['overall_acc']:.1f}}}" if is_sub else f"{s['overall_acc']:.1f}"
        f_f1 = f"\\underline{{{s['f1_macro']:.1f}}}" if is_sub else f"{s['f1_macro']:.1f}"
        f_cu = f"\\underline{{{s['f1_cu']:.1f}}}" if is_sub else f"{s['f1_cu']:.1f}"
        f_05 = f"\\underline{{{s['edh_0_5s']:.1f}}}" if is_sub else f"{s['edh_0_5s']:.1f}"
        f_10 = f"\\underline{{{s['edh_1_0s']:.1f}}}" if is_sub else f"{s['edh_1_0s']:.1f}"
        f_15 = f"\\underline{{{s['edh_1_5s']:.1f}}}" if is_sub else f"{s['edh_1_5s']:.1f}"
        tex.append(f"{model} & {f_acc} & {f_f1} & {f_cu} & {f_05} & {f_10} & {f_15} \\\\")

    tex.append(r"\midrule")
    rows = [proposed["full_official"]] if "full_official" in proposed else []
    rows.append(proposed["pose_matched"])
    for row in rows:
        tex.append(
            f"\\textbf{{{row['label']}}} & {_fmt_pct(row['overall_acc'], True)} & {_fmt_pct(row['f1_macro'], True)} & "
            f"{_fmt_pct(row['f1_cu'], True)} & {_fmt_pct(row['edh_0_5s'], True)} & {_fmt_pct(row['edh_1_0s'], True)} & {_fmt_pct(row['edh_1_5s'], True)} \\\\"
        )

    tex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])

    with open(output_file, "w") as f:
        f.write("\n".join(tex) + "\n")
    print(f"[LaTeX Export] Table 1 saved to: {output_file}")


def export_latex_stress_test_table(input_json: str, output_file: str):
    """Exports Stress-Test LaTeX table strictly from authentic evaluation JSON."""
    if not os.path.exists(input_json):
        print(f"[Notice] Skipping {output_file} export because {input_json} does not exist. Run experiments/evaluate_clothing_pothole_ablation.py first.")
        return

    with open(input_json, "r") as f:
        data = json.load(f)

    occ_rates = data["clothing_occlusion_experiment"]["occlusion_rates"]
    prop_occ_f1 = data["clothing_occlusion_experiment"]["proposed_upper_gated_f1"]
    base_occ_f1 = data["clothing_occlusion_experiment"]["baseline_unweighted_f1"]
    alpha_weights = data["clothing_occlusion_experiment"]["alpha_upper_weights"]

    pitch_degs = data["pothole_pitch_experiment"]["pitch_angles_deg"]
    prop_pitch_f1 = data["pothole_pitch_experiment"]["proposed_intrinsic_torso_f1"]
    base_pitch_f1 = data["pothole_pitch_experiment"]["baseline_camera_frame_f1"]

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Authentic Stress-Test Evaluation: Performance under progressive lower-limb attire occlusion and vehicle pitch shocks (evaluated directly on model architecture switches).}",
        r"\label{tab:stress_tests}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\multicolumn{4}{c}{\textbf{Experiment A: Traditional Attire Lower-Limb Occlusion}} \\",
        r"\midrule",
        r"\textbf{Masking Rate} & \textbf{Baseline (Ungated) $F_1$} & \textbf{Proposed (Gated) $F_1$} & \textbf{Learned $\alpha_{\text{upper}}$} \\",
    ]

    for i in range(len(occ_rates)):
        occ_pct = int(occ_rates[i] * 100)
        tex.append(f"{occ_pct}\\% Occlusion & {base_occ_f1[i]:.1f}\\% & \\textbf{{{prop_occ_f1[i]:.1f}\\%}} & {alpha_weights[i]:.3f} \\\\")

    tex.extend([
        r"\midrule",
        r"\multicolumn{4}{c}{\textbf{Experiment B: Road Surface Roughness \& Ego-Pitch Perturbation}} \\",
        r"\midrule",
        r"\textbf{Pitch Angle} & \textbf{Baseline (Camera-Frame) $F_1$} & \textbf{Proposed (Intrinsic Torso) $F_1$} & \textbf{Difference} \\",
    ] )

    for i in range(len(pitch_degs)):
        diff = prop_pitch_f1[i] - base_pitch_f1[i]
        diff_str = f"+{diff:.1f}\\%" if diff >= 0 else f"{diff:.1f}\\%"
        tex.append(f"{pitch_degs[i]:.1f}$^\\circ$ Pitch & {base_pitch_f1[i]:.1f}\\% & \\textbf{{{prop_pitch_f1[i]:.1f}\\%}} & {diff_str} \\\\")

    tex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    with open(output_file, "w") as f:
        f.write("\n".join(tex) + "\n")
    print(f"[LaTeX Export] Table 3 saved to: {output_file}")


if __name__ == "__main__":
    print("========================================================================================")
    print("           IDD-PeD BENCHMARK COMPARISON (VERSUS PUBLISHED ICRA 2025 SOTA)")
    print("========================================================================================")
    real_prop = load_real_proposed_results()
    print(generate_ascii_benchmark_table(real_prop))

    export_latex_sota_table("evaluation/results/table_icra_sota.tex", real_prop)
    export_latex_stress_test_table("evaluation/results/clothing_pothole_ablation.json", "evaluation/results/table_stress_tests.tex")
