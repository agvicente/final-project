#!/bin/bash
set -euo pipefail

# ============================================================
# Multi-composition baseline campaign for SoftCOM 2026 revision
#
# Addresses R2-M5 (single-seed concern): introduces variability
# via 10 PCAP compositions (different benign/attack packet counts)
# and per-composition HST seeds.
#
# Variability sources:
#   - TEDA/LOF: different flow sets from different PCAP prefixes
#   - HST: different flow sets + different random seed per composition
#
# Based on run_baseline_campaign.sh (Campaign-05) + gen_comp()
# from drift/run_matrix_v7.sh.
#
# IMPORTANT: Does NOT modify run_baseline_campaign.sh (preserves
# Campaign-05 reproducibility).
#
# Run from:
#   cd ~/mestrado/final-project/experiments/streaming
#   source venv/bin/activate
#   bash scripts/run_baseline_10comp.sh
#
# Total: 4 algos x 6 configs x 10 compositions = 240 runs
# Estimated time: ~12 hours
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_PYTHON="${SCRIPT_DIR}/../venv/bin/python"
RUN_SCRIPT="${SCRIPT_DIR}/run_experiment.py"
RESULTS_BASE="../../experiments/results/campaign-05-multicomp"

N_COMP=10  # Number of compositions (reduce for faster runs)

# PCAP paths
BENIGN_PCAP="../../data/pcaps/Benign_Final/BenignTraffic.pcap"

declare -A ATTACK_PCAPS
ATTACK_PCAPS[ddos]="../../data/pcaps/DDoS-ICMP_Flood/DDoS-ICMP_Flood.pcap"
ATTACK_PCAPS[syn]="../../data/pcaps/DDoS-SYN_Flood/DDoS-SYN_Flood.pcap"
ATTACK_PCAPS[tcp]="../../data/pcaps/DDoS-TCP_Flood/DDoS-TCP_Flood.pcap"
ATTACK_PCAPS[mirai]="../../data/pcaps/Mirai-greeth_flood/Mirai-greeth_flood.pcap"
ATTACK_PCAPS[recon]="../../data/pcaps/Recon-PortScan/Recon-PortScan.pcap"

# Algorithms: same as Campaign-05 Table V (minus variant_V4 to save time)
# HST, V7 (micro_teda), V0 (variant_V0_original), LOF
ALGOS=("halfspace_trees" "micro_teda" "variant_V0_original" "lof")

# Attack configs (5 attacks + benign-only)
ATTACKS=("benign" "ddos" "syn" "tcp" "mirai" "recon")

# Composition generator: deterministic grid of PCAP prefix sizes.
# Cycles of 6 (benign) and 5 (attack) => LCM=30 => all distinct.
# Byte-identical to gen_comp() in drift/run_matrix_v7.sh.
gen_comp() {
  local i=$1
  local b=$(( 25000 + (i % 6) * 3000 ))   # 25k..40k benign packets
  local a=$(( 15000 + (i % 5) * 2500 ))   # 15k..25k attack packets
  echo "${b}:${a}"
}

echo "============================================================"
echo "Multi-Composition Baseline Campaign (SoftCOM revision)"
echo "============================================================"
echo "Algorithms:   ${ALGOS[*]}"
echo "Attacks:      ${ATTACKS[*]}"
echo "Compositions: ${N_COMP}"
echo ""

# Pre-flight checks
if [ ! -f "$VENV_PYTHON" ]; then
    echo "ERROR: Python venv not found at $VENV_PYTHON"
    exit 1
fi

if [ ! -f "$RUN_SCRIPT" ]; then
    echo "ERROR: run_experiment.py not found at $RUN_SCRIPT"
    exit 1
fi

if [ ! -f "$BENIGN_PCAP" ]; then
    echo "ERROR: Benign PCAP not found at $BENIGN_PCAP"
    echo "       This script must run on the Linux machine with PCAPs"
    exit 1
fi

# Count total runs
total=$(( ${#ALGOS[@]} * ${#ATTACKS[@]} * N_COMP ))
echo "Total runs: $total"
echo "============================================================"
echo ""

done_count=0
skipped=0
failed=0
start_time=$(date +%s)

for comp_idx in $(seq 0 $((N_COMP - 1))); do
    comp=$(gen_comp $comp_idx)
    B=${comp%%:*}  # benign packets
    A=${comp##*:}  # attack packets

    for attack in "${ATTACKS[@]}"; do
        for algo in "${ALGOS[@]}"; do
            ((done_count++)) || true
            outdir="${RESULTS_BASE}/${algo}-${attack}-comp${comp_idx}"

            # Skip if already completed
            if [ -f "${outdir}/detection_results.json" ]; then
                echo "  [SKIP] ${algo}/${attack}/comp${comp_idx} (already exists)"
                ((skipped++)) || true
                continue
            fi

            echo "  [${done_count}/${total}] ${algo} / ${attack} / comp${comp_idx} (b=${B} a=${A})..."

            # Build command using --phases for composition-based variability
            cmd="${VENV_PYTHON} ${RUN_SCRIPT}"

            if [ "$attack" = "benign" ]; then
                # Benign-only: single phase with composition's benign packet count
                cmd+=" --phases ${BENIGN_PCAP}:benign:${B}"
            else
                # Attack scenario: two phases (benign warmup + attack)
                if [ -z "${ATTACK_PCAPS[$attack]+x}" ]; then
                    echo "  [WARN] Unknown attack type: ${attack}"
                    ((failed++)) || true
                    continue
                fi
                cmd+=" --phases ${BENIGN_PCAP}:benign:${B},${ATTACK_PCAPS[$attack]}:${attack}:${A}"
            fi

            # Handle algorithm name
            if [[ "$algo" == variant_* ]]; then
                variant_name="${algo#variant_}"
                cmd+=" --algorithm variant_micro_teda --variant-name ${variant_name}"
            else
                cmd+=" --algorithm ${algo}"
            fi

            cmd+=" --r0 0.10"
            cmd+=" --output ${outdir}"

            # HST: pass per-composition seed for genuine randomness
            if [ "$algo" = "halfspace_trees" ]; then
                cmd+=" --hst-seed $((comp_idx + 1))"
            fi

            # Run experiment
            if eval "$cmd" 2>&1 | tail -1; then
                echo "  [OK]   ${algo}/${attack}/comp${comp_idx}"
            else
                echo "  [FAIL] ${algo}/${attack}/comp${comp_idx}"
                ((failed++)) || true
            fi
        done
    done
done

end_time=$(date +%s)
elapsed=$((end_time - start_time))
hours=$((elapsed / 3600))
minutes=$(((elapsed % 3600) / 60))

echo ""
echo "============================================================"
echo "Multi-Composition Campaign Complete"
echo "============================================================"
echo "Total runs:   $total"
echo "Completed:    $((done_count - skipped - failed))"
echo "Skipped:      $skipped"
echo "Failed:       $failed"
echo "Elapsed time: ${hours}h ${minutes}m"
echo "Results in:   ${RESULTS_BASE}/"
echo ""
echo "Next step: python scripts/aggregate_multicomp.py ${RESULTS_BASE}/"
echo "============================================================"
