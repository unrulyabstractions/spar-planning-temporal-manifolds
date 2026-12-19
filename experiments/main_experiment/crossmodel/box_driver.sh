#!/usr/bin/env bash
# The main run's protocol (RULES_DRAFT.md v3, main_20261204) on microsoft/phi-4, on one rented 80 GB GPU
# (CROSSMODEL_PLAN.md). Adapted from main_experiment/evaltype/box_driver.sh. Run by box_job.sh, which wraps it in
# `timeout` up to the GPU deadline (unix seconds, passed on here) and stops the box afterwards:
#   bash experiments/main_experiment/crossmodel/box_job.sh <instance> <gpu deadline> <hard stop>
# Steps leave markers in $RES/done, so a relaunch skips what finished. Exit 3: G1 failed on t0_s0 (no main stage);
# exit 4: the main stage's projected time does not fit before the deadline. DRY_RUN=1 prints the commands instead.
set -uo pipefail
DEADLINE=${1:?gpu deadline (unix seconds)}
REPO=$(cd "$(dirname "$0")/../.." && pwd)                 # experiments/ in the pushed checkout
RES=${XMODEL_RES:-/workspace/results/phi4}
MODEL=microsoft/phi-4
REVISION=2db69c1c3e91a05d2c64a3185acfbaf36f744e25          # Hugging Face's main on 2026-12-08
MAIN_PASSES=520000          # main_20261204: 537,766 prompt passes, less its dirto arms (no --directions here)
FALLBACK="--donor-fallback" # phi-4 writes digits in chunks: donors need it (steer/donors.py)
export HF_HOME=${HF_HOME:-/workspace/hf} HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=60
mkdir -p "$RES/done" "$RES/logs"

stamp() { echo "== $(date '+%m-%d %H:%M:%S') $*"; }
run() {     # run LOG CMD...: output into LOG; true if it exited 0
    local log=$1; shift
    if [ -n "${DRY_RUN:-}" ]; then echo "DRY: $* >> $log"; return 0; fi
    stamp "start: $*"; "$@" >> "$log" 2>&1; local rc=$?; stamp "exit $rc: $* (log $log)"; return $rc
}
done_or_run() {     # done_or_run MARKER LOG CMD...: skip if MARKER exists, else run and mark success
    local marker=$RES/done/$1; shift
    if [ -e "$marker" ]; then stamp "skip (done before): $(basename "$marker")"; return 0; fi
    run "$@" && touch "$marker"
}
steer() {           # steer LOG ARGS...: steer_horizon.py on phi-4 from steering/
    local log=$1; shift
    run "$log" bash -c "cd '$REPO/steering' && '$P' -u steer_horizon.py --model $MODEL $FALLBACK $*"
}

stamp "phi-4 run into $RES; GPU deadline $(date -d @"$DEADLINE" '+%m-%d %H:%M'); disk: $(df -h /workspace | tail -1)"

# 0. What code ran: sha256 of the pushed pipeline and banks (compared with git at home).
cd "$REPO"
sha256sum steering/steer_horizon.py steering/steer/*.py steering/tools/check_hook.py prompt_bank/pbank/*.py \
    main_experiment/*.py main_experiment/crossmodel/* prompt_bank/data/t0_s0/prompts.jsonl \
    prompt_bank/data/t0_eval_s1/prompts.jsonl > "$RES/code_sha256.txt"

# 1. Python: the main run's lockfile (steering/uv.lock: torch 2.11.0+cu128, transformers 5.22.2) if CUDA works there;
#    otherwise the image's python with the main run's transformers and accelerate pinned.
cuda_ok() { "$1" -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"; }
P=""
UV=$(command -v uv || true)
[ -n "$UV" ] || { /venv/main/bin/python -m pip install -q uv && UV=/venv/main/bin/uv; }
if [ -e "$RES/done/env_uv" ] || run "$RES/logs/env.log" bash -c "cd steering && '$UV' sync --frozen"; then
    cuda_ok steering/.venv/bin/python >> "$RES/logs/env.log" 2>&1 && P=$REPO/steering/.venv/bin/python && touch "$RES/done/env_uv"
fi
if [ -z "$P" ]; then
    stamp "uv environment unusable (see logs/env.log): the image's python with transformers 5.22.2"
    run "$RES/logs/env.log" /venv/main/bin/python -m pip install -q "transformers==5.22.2" "accelerate==1.15.0" \
        -e prompt_bank "torch==$(/venv/main/bin/python -c 'import torch; print(torch.__version__)')"
    cuda_ok /venv/main/bin/python >> "$RES/logs/env.log" 2>&1 && P=/venv/main/bin/python
fi
[ -n "$P" ] || { stamp "no python with CUDA: stopping"; exit 1; }
stamp "python: $P ($("$P" -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__)'))"

# 2. Weights at the pinned revision into the Hugging Face cache: Hugging Face itself (15 min allowed, i.e. >= 33 MB/s),
#    else ModelScope's copy, each weight file sha256-checked against Hugging Face's (fetch.py), placed as the cache
#    snapshot of the same revision. Then offline.
CACHE=$HF_HOME/hub/models--microsoft--phi-4
if [ ! -e "$RES/done/model" ]; then
    hf_rev=$("$P" -c "from huggingface_hub import HfApi; print(HfApi().model_info('$MODEL').sha)")
    [ "$hf_rev" = "$REVISION" ] || { stamp "Hugging Face's $MODEL moved to $hf_rev (pinned $REVISION): stopping"; exit 1; }
    if run "$RES/logs/download.log" timeout 900 "$P" -c "from huggingface_hub import snapshot_download; snapshot_download(
            '$MODEL', revision='$REVISION', allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja'])"; then
        touch "$RES/done/model"
    else
        stamp "Hugging Face download too slow or failed: ModelScope"
        rm -rf "$CACHE" /workspace/models/phi-4
        run "$RES/logs/download.log" timeout 3600 "$P" main_experiment/evaltype/fetch.py "$MODEL" /workspace/models/phi-4 \
            || { stamp "no weights: stopping"; exit 1; }
        mkdir -p "$CACHE/snapshots" "$CACHE/refs"
        mv /workspace/models/phi-4 "$CACHE/snapshots/$REVISION" && printf %s "$REVISION" > "$CACHE/refs/main"
        touch "$RES/done/model"
    fi
fi
# Offline, transformers resolves the name through refs/main, which a download by commit hash does not write.
mkdir -p "$CACHE/refs" && printf %s "$REVISION" > "$CACHE/refs/main"
export HF_HUB_OFFLINE=1
stamp "weights: $(du -shL "$CACHE" | cut -f1) (offline from here)"

# 3. Smoke: the hook gate (tools/check_hook.py, thinking off) and the whole main command shape on 20 t0_s0
#    verification prompts and 50 centroid prompts, small controls. Not the test bank.
done_or_run hook "$RES/logs/hook.log" bash -c "cd steering && '$P' -u tools/check_hook.py --model $MODEL --layer 20 \
    --bank ../prompt_bank/data/t0_s0 --no-thinking --n 8" || { stamp "hook gate FAILED: stopping"; exit 1; }
[ -e "$RES/done/smoke" ] || { steer "$RES/logs/smoke.log" --bank ../prompt_bank/data/t0_s0 \
    --centroid-bank ../prompt_bank/data/t0_s0 --centroid-split extraction --centroid-prompts 50 --out "$RES/smoke" \
    --stages patch centroids --site-layers 20 --tag m1 --absolute --extra-arms --controls 20 --n-controls 2 \
    --n-shuffles 2 --gen-check 10 --damage 6 --damage-batch 4 --meta-out meta_expm1.json --limit 20 \
    && touch "$RES/done/smoke"; } || { stamp "smoke FAILED: stopping"; exit 1; }

# 4. Layer selection on t0_s0's verification split: the patch stage (every layer; last-token patches every 2 layers),
#    then the rules of layer_rule.py, and G1 on t0_s0 (the plan's stop rule: no main stage if it fails).
[ -e "$RES/done/select" ] || { steer "$RES/logs/select.log" --bank ../prompt_bank/data/t0_s0 --out "$RES/select" \
    --stages patch --layer-step 2 && touch "$RES/done/select"; } || { stamp "selection run FAILED: stopping"; exit 1; }
run "$RES/logs/layers.log" "$P" main_experiment/crossmodel/layer_rule.py "$RES/select" --out "$RES/layers.json" \
    || { stamp "layer rule FAILED: stopping"; exit 1; }
cat "$RES/logs/layers.log"
read -r L G3 G1 RATE < <("$P" -c "
import json; r = json.load(open('$RES/layers.json')); m = json.load(open('$RES/select/meta.json'))
from datetime import datetime
t = lambda s: datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()
print(r['site_layer'], r['g3_layer'], int(r['G1']['pass']), m['n_prompt_passes'] / (t(m['finished_utc']) - t(m['started_utc'])))")
stamp "site layer $L, G3 layer $G3, G1 on t0_s0 pass=$G1, selection run $RATE prompt passes/s"
if [ "$G1" != 1 ]; then stamp "G1 FAILED on t0_s0: no main stage (plan's stop rule)"; touch "$RES/done/g1_failed"; exit 3; fi

# 5. The main stage, the main run's command with phi-4's layers, if it fits before the deadline.
if [ ! -e "$RES/done/main" ]; then
    need=$("$P" -c "print(int($MAIN_PASSES / $RATE * 1.15 + 600))")
    left=$(( DEADLINE - 600 - $(date +%s) ))
    stamp "main stage: projected $(( need / 60 )) min, $(( left / 60 )) min left before the deadline"
    [ "$need" -le "$left" ] || { stamp "not starting the main stage: it would not finish"; exit 4; }
    steer "$RES/main.log" --bank ../prompt_bank/data/t0_eval_s1 --centroid-bank ../prompt_bank/data/t0_s0 \
        --centroid-split extraction --out "$RES/main" --stages patch centroids --site-layers "$L" --tag m1 --absolute \
        --extra-arms --controls "$L" --n-controls 19 --n-shuffles 19 --gen-check 60 --damage 60 --damage-batch 4 \
        --meta-out meta_expm1.json && touch "$RES/done/main" || { stamp "main stage did NOT finish (see main.log)"; exit 1; }
fi

# 6. Report cards (scored again at home).
run "$RES/logs/card.log" "$P" main_experiment/report_card.py "$RES/main" --exp m1 --layer "$L" --g3-layer "$G3" \
    --subset all --out "$RES/main/card_m1_L$L" || stamp "report card FAILED (scored again at home)"
run "$RES/logs/card.log" "$P" main_experiment/report_card.py "$RES/main" --exp m1 --layer "$L" --g3-layer "$G3" \
    --subset all --drop-shared prompt_bank/data/t0_eval_s1 prompt_bank/data/t0_s0 --out "$RES/main/card_m1_L${L}_robust" \
    || stamp "robustness card FAILED (scored again at home)"
stamp "driver done"
