#!/usr/bin/env python3
"""Aggregate multi-composition campaign results into Table V format.

Usage:
    python scripts/aggregate_multicomp.py ../../experiments/results/campaign-05-multicomp/

Reads detection_results.json from each {algo}-{attack}-comp{i}/ subdirectory,
computes mean ± std over compositions per algorithm, and outputs:
  1. Console summary
  2. LaTeX table fragment matching Table V (tab:baseline) in a-sofctom.tex
  3. CSV for archival
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


# Map directory algo names to display names matching paper Table V
ALGO_DISPLAY = {
    "halfspace_trees": "HST",
    "micro_teda": "V7 (ours)",
    "variant_V0_original": "V0 (original)",
    "lof": "LOF",
}

# Attack scenarios used in Table V metrics (exclude benign for Recall/F1)
ATTACK_SCENARIOS = ["ddos", "syn", "tcp", "mirai", "recon"]


def load_results(base_dir: Path):
    """Load all detection_results.json, keyed by (algo, attack, comp_idx)."""
    results = {}
    for d in sorted(base_dir.iterdir()):
        if not d.is_dir():
            continue
        rfile = d / "detection_results.json"
        if not rfile.exists():
            continue
        # Parse directory name: {algo}-{attack}-comp{i}
        name = d.name
        # Find last -comp{i}
        parts = name.rsplit("-comp", 1)
        if len(parts) != 2:
            continue
        comp_idx = int(parts[1])
        # Find attack (last segment before -comp)
        prefix = parts[0]
        # Attack is the last segment after the algo name
        # Algo names can contain hyphens (variant_V0_original doesn't, but be safe)
        for attack in ATTACK_SCENARIOS + ["benign"]:
            if prefix.endswith(f"-{attack}"):
                algo = prefix[: -(len(attack) + 1)]
                break
        else:
            continue

        with open(rfile) as f:
            data = json.load(f)
        results[(algo, attack, comp_idx)] = data
    return results


def compute_table(results):
    """Compute per-algorithm aggregates matching Table V columns."""
    # Collect per-algo, per-attack metrics across compositions
    algo_attack_metrics = defaultdict(lambda: defaultdict(list))

    for (algo, attack, comp_idx), data in results.items():
        pm = data.get("prequential_metrics", {})
        entry = {
            "fpr": pm.get("fpr", 0) * 100,  # to percentage
            "recall": pm.get("recall", 0) * 100,
            "f1": pm.get("f1", 0) * 100,
            "throughput": data.get("flows_per_second", 0),
            "anomaly_rate": data.get("anomaly_rate", 0),
            "attack_pct": (
                data.get("attack_flows_by_ip", 0)
                / max(data.get("flows_processed", 1), 1)
                * 100
            ),
        }
        algo_attack_metrics[algo][attack].append(entry)

    # Aggregate: Table V shows
    #   FPR: from benign-only runs
    #   Recall, F1, Throughput: mean over 5 attack scenarios
    #   Calibration gap: mean |anomaly_rate - attack_pct| over all 6 scenarios
    table_rows = {}
    for algo in ALGO_DISPLAY:
        attacks = algo_attack_metrics.get(algo, {})

        # FPR from benign runs
        benign = attacks.get("benign", [])
        fprs = [e["fpr"] for e in benign]

        # Recall, F1, throughput from attack runs
        recalls, f1s, tputs = [], [], []
        cal_gaps = []
        for scenario in ATTACK_SCENARIOS + ["benign"]:
            entries = attacks.get(scenario, [])
            for e in entries:
                cal_gaps.append(abs(e["anomaly_rate"] - e["attack_pct"]))
            if scenario != "benign":
                for e in entries:
                    recalls.append(e["recall"])
                    f1s.append(e["f1"])
                    tputs.append(e["throughput"])

        table_rows[algo] = {
            "fpr_mean": np.mean(fprs) if fprs else 0,
            "fpr_std": np.std(fprs, ddof=1) if len(fprs) > 1 else 0,
            "rec_mean": np.mean(recalls) if recalls else 0,
            "rec_std": np.std(recalls, ddof=1) if len(recalls) > 1 else 0,
            "f1_mean": np.mean(f1s) if f1s else 0,
            "f1_std": np.std(f1s, ddof=1) if len(f1s) > 1 else 0,
            "tput_mean": np.mean(tputs) if tputs else 0,
            "tput_std": np.std(tputs, ddof=1) if len(tputs) > 1 else 0,
            "cal_mean": np.mean(cal_gaps) if cal_gaps else 0,
            "cal_std": np.std(cal_gaps, ddof=1) if len(cal_gaps) > 1 else 0,
            "n_benign": len(fprs),
            "n_attack": len(recalls) // len(ATTACK_SCENARIOS) if recalls else 0,
        }

    return table_rows


def print_console(table_rows):
    """Print readable summary."""
    print("\n" + "=" * 80)
    print("Multi-Composition Campaign — Aggregated Results")
    print("=" * 80)
    header = f"{'Algorithm':<18} {'FPR(%)':<14} {'Rec(%)':<14} {'F1(%)':<14} {'Tput(fl/s)':<14} {'Cal.gap(pp)':<14} {'N'}"
    print(header)
    print("-" * len(header))
    for algo, display in ALGO_DISPLAY.items():
        r = table_rows.get(algo)
        if not r:
            continue
        print(
            f"{display:<18} "
            f"{r['fpr_mean']:5.1f}±{r['fpr_std']:4.1f}  "
            f"{r['rec_mean']:5.1f}±{r['rec_std']:4.1f}  "
            f"{r['f1_mean']:5.1f}±{r['f1_std']:4.1f}  "
            f"{r['tput_mean']:6.1f}±{r['tput_std']:5.1f}  "
            f"{r['cal_mean']:5.1f}±{r['cal_std']:4.1f}  "
            f"{r['n_benign']}/{r['n_attack']}"
        )
    print("=" * 80)


def print_latex(table_rows):
    """Print LaTeX table fragment for Table V."""
    print("\n% --- LaTeX Table V replacement (paste into a-sofctom.tex) ---")
    print("\\begin{table}[!htbp]")
    print("\\caption{Baselines on CICIoT2023 ($d=17$, prequential, 10 compositions).}")
    print("\\label{tab:baseline}")
    print("\\centering")
    print("\\footnotesize")
    print("\\begin{tabular}{@{}lrrrrr@{}}")
    print("\\toprule")
    print("Algorithm & FPR & Rec. & F1 & Tput & Cal.\\ gap \\\\")
    print("          & (\\%)& (\\%) & (\\%)& (fl/s) & (pp)  \\\\")
    print("\\midrule")

    cite = {
        "halfspace_trees": "~\\cite{tan2011fast}",
        "lof": "~\\cite{breunig2000lof}",
        "micro_teda": "",
        "variant_V0_original": "",
    }
    fmt_name = {
        "halfspace_trees": "HST",
        "micro_teda": "\\textbf{V7 (ours)}",
        "variant_V0_original": "V0 (original)",
        "lof": "LOF",
    }

    for algo in ALGO_DISPLAY:
        r = table_rows.get(algo)
        if not r:
            continue
        name = fmt_name[algo] + cite[algo]
        # Format as mean±std
        def ms(m, s):
            if s < 0.05:
                return f"${m:.1f}$"
            return f"${m:.1f}{{\\pm}}{s:.1f}$"

        print(
            f"{name:<30} & {ms(r['fpr_mean'], r['fpr_std'])} "
            f"& {ms(r['rec_mean'], r['rec_std'])} "
            f"& {ms(r['f1_mean'], r['f1_std'])} "
            f"& {ms(r['tput_mean'], r['tput_std'])} "
            f"& {ms(r['cal_mean'], r['cal_std'])} \\\\"
        )

    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")


def save_csv(table_rows, outpath: Path):
    """Save CSV for archival."""
    with open(outpath, "w") as f:
        f.write("algorithm,fpr_mean,fpr_std,rec_mean,rec_std,f1_mean,f1_std,"
                "tput_mean,tput_std,cal_mean,cal_std,n_benign,n_attack\n")
        for algo, display in ALGO_DISPLAY.items():
            r = table_rows.get(algo)
            if not r:
                continue
            f.write(
                f"{display},{r['fpr_mean']:.2f},{r['fpr_std']:.2f},"
                f"{r['rec_mean']:.2f},{r['rec_std']:.2f},"
                f"{r['f1_mean']:.2f},{r['f1_std']:.2f},"
                f"{r['tput_mean']:.1f},{r['tput_std']:.1f},"
                f"{r['cal_mean']:.2f},{r['cal_std']:.2f},"
                f"{r['n_benign']},{r['n_attack']}\n"
            )
    print(f"\nCSV saved to: {outpath}")


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <results_dir>")
        sys.exit(1)

    base_dir = Path(sys.argv[1])
    if not base_dir.is_dir():
        print(f"ERROR: {base_dir} is not a directory")
        sys.exit(1)

    results = load_results(base_dir)
    if not results:
        print(f"ERROR: No detection_results.json found in {base_dir}")
        sys.exit(1)

    print(f"Loaded {len(results)} result files from {base_dir}")

    table_rows = compute_table(results)
    print_console(table_rows)
    print_latex(table_rows)
    save_csv(table_rows, base_dir / "table_v_aggregated.csv")


if __name__ == "__main__":
    main()
