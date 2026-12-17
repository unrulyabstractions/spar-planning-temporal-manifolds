#!/usr/bin/env bash
# Reruns every finish-audit check on the local raw results ($0, CPU, ~5 min). Outputs go to outputs/.
# Inputs: ~/SPAR/results/{evalsn,evals2,evals,platoev,bridge,bridge19,bridgerev,xmodel}, the main run's readouts from
# the Hugging Face dataset (experiments/main_experiment/data/hf_main/... in the main checkout), and Alan's Qwen3-32B run
# (experiments/main_experiment/data/alan/gpu_qwen32b_L40 in the main checkout).
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p outputs
P=${PYTHON:-/home/Jared/miniconda3/envs/mp/bin/python}; R=${RESULTS:-/home/Jared/SPAR/results}; M=${MAIN_RUN:-/home/Jared/SPAR/spar-planning-temporal-manifolds/experiments/main_experiment/data/hf_main/steering/results/main_20261204}
A=${ALAN_DATA:-/home/Jared/SPAR/spar-planning-temporal-manifolds/experiments/main_experiment/data/alan}
$P rerun_diff.py $R/evalsn/evals/public_health $R/evals2/evals/public_health_unitfix > outputs/rerun_diff_public_health.txt
$P year_text_diff.py $R/evalsn/evals/public_health $R/evals2/evals/public_health_unitfix text > outputs/year_text_diff_public_health.txt
$P year_text_diff.py $R/evals/evals/city_values $R/evals2/evals/city_values_unitfix text > outputs/year_text_diff_city_values.txt
$P three_way.py $R/evalsn/evals/public_health $R/evals2/evals/public_health_unitfix $R/platoev/bridge_evals/public_health > outputs/three_way_public_health.txt
$P ph_a100_rescore.py $R/evalsn/evals/public_health $R/evals2/evals/public_health_unitfix $R/platoev/bridge_evals/public_health > outputs/ph_a100_rescore.txt
$P headroom.py $R/evals2/evals/city_values_unitfix $R/evals2/evals/public_health_unitfix $R/evals2/evals/role_fund_manager > outputs/headroom.txt
$P ph_towards_far.py $R/evals2/evals/public_health_unitfix > outputs/ph_towards_far.txt
$P bands_transfer.py $M:m1:20 $R/evals2/evals/city_values_unitfix:m1:20 $R/evals2/evals/public_health_unitfix:m1:20 $R/evals2/evals/role_fund_manager:m1:20 > outputs/bands_transfer.txt
$P patch_profile.py $M > outputs/patch_profile_main.txt
for m in phi-4:13 Qwen3-8B:12; do
  $P ../../../../experiments/main_experiment/report_card.py $R/bridgerev/bridge_rev/${m%%:*} --exp pk --layer ${m##*:} --subset all --out outputs/card_reverse_${m%%:*} > /dev/null
done
# curve vs line beyond Gemma (2026-12-10, exploratory): phi-4's main protocol, the relative shift arms of every
# own-centroid run, the Plato bridge by band, and the shape of each saved centroid curve
$P curve_vs_line.py $M:m1:20:all $R/xmodel/phi4/main:m1:12:all > outputs/curve_vs_line_xmodel.md
$P shift_arms.py $M:m1:20 $R/bridge/bridge/gemma:pk:20 $R/xmodel/phi4/main:m1:12 $R/bridgerev/bridge_rev/phi-4:pk:13 \
  $R/bridge/bridge/qwen:q8:12 $A/gpu_qwen32b_L40:9a:40 > outputs/shift_arms.txt
$P bands_transfer.py $R/bridge19/bridge/gemma:pk:20:replace,replace_q8,moveto,moveto_q8 > outputs/bands_bridge.txt
G=$R/bridge19/bridge/gemma; Q=$R/bridgerev/bridge_rev/Qwen3-8B; F=$R/bridgerev/bridge_rev/phi-4
{
  $P centroid_shape.py "Gemma 4 31B own, main m1 L20=$M/centroids_m1.npz:L20" \
    "Gemma 4 31B own, bridge pk L20=$G/centroids_pk.npz:L20" \
    "Qwen3-8B mapped into Gemma (bridge q8)=$G/mapped_q8.npz:mapped@$G/centroids_pk.npz:L20" \
    "Qwen3-8B own, q8 L12 (its source)=$R/bridge19/bridge/qwen/centroids_q8.npz:L12" \
    "Qwen3-8B own, rev pk L12=$Q/centroids_pk.npz:L12" \
    "Gemma mapped into Qwen3-8B (rev g4)=$Q/mapped_g4.npz:mapped@$Q/centroids_pk.npz:L12" \
    "phi-4 own, main m1 L12=$R/xmodel/phi4/main/centroids_m1.npz:L12" \
    "phi-4 own, rev pk L13=$F/centroids_pk.npz:L13" \
    "Gemma mapped into phi-4 (rev g4)=$F/mapped_g4.npz:mapped@$F/centroids_pk.npz:L13"
  $P centroid_shape.py --key $G/key_q8.npz $Q/key_g4.npz $F/key_g4.npz
} > outputs/centroid_shape.txt
echo done
