#!/usr/bin/env bash
# Reruns every finish-audit check on the local raw results ($0, CPU, ~1 min). Outputs go to outputs/.
# Inputs: ~/SPAR/results/{evalsn,evals2,evals,platoev,bridge,bridgerev}, and the main run's readouts from the
# Hugging Face dataset (main_experiment/data/hf_main/... in the main checkout).
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p outputs
P=${PYTHON:-/home/Jared/miniconda3/envs/mp/bin/python}; R=${RESULTS:-/home/Jared/SPAR/results}; M=${MAIN_RUN:-/home/Jared/SPAR/spar-planning-temporal-manifolds/main_experiment/data/hf_main/steering/results/main_20261204}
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
  $P ../../../main_experiment/report_card.py $R/bridgerev/bridge_rev/${m%%:*} --exp pk --layer ${m##*:} --subset all --out outputs/card_reverse_${m%%:*} > /dev/null
done
echo done
