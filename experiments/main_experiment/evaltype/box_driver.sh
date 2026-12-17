#!/usr/bin/env bash
# The main run's centroid protocol (steering/steer_horizon.py, layer 20, tag m1) on eval-type banks, one type after
# another, on one rented 80 GB GPU (EVALTYPE_PLAN.md). Run by box_job.sh, which wraps it in `timeout` up to the GPU
# deadline (unix seconds, passed on here) and stops the box afterwards:
#   bash experiments/main_experiment/evaltype/box_job.sh <instance> <gpu deadline> <hard stop>
# Steps leave markers in $RES/done, so a relaunch skips what finished. A type starts only if its projected run time
# (the last finished type's wall time, scaled by mean prompt length) ends before the deadline; otherwise the next type
# in priority order that fits is tried. DRY_RUN=1 prints the commands instead.
# EVALTYPE_RERUN names types finished before the unit fix (PR #37) to rerun first, on the fixed runner, as
# $RES/<type>_unitfix: seeded with the old run's rows the bug could not touch (unitfix_seed.py), the command without
# --extra-arms and --controls recomputes the unit-dependent arms (text, own, moveto) and skips the rest.
set -uo pipefail
DEADLINE=${1:?gpu deadline (unix seconds)}
REPO=$(cd "$(dirname "$0")/../.." && pwd)                 # experiments/ in the pushed checkout
RES=${EVALTYPE_RES:-/workspace/results/evals}
MODEL=${EVALTYPE_MODEL_DIR:-/workspace/models/gemma-4-31B-it}
TYPES=${EVALTYPE_TYPES:-"city_values public_health coding_agent role_fund_manager"}
RERUN=${EVALTYPE_RERUN:-}
HF_DATASET=CodeReclaimers/spar-steering-gemma-4-31b
M1=steering/results/main_20261204
GEMMA_REVISION=842da3794eaa0b77d5f08bae87a17459d91ff475  # the main run's (meta_expm1.json)
DIRECTIONS_SHA256=0ff39b4496137b86c638870f95891da6f0a4fde266acf6314ba0de55c4ea0b99   # RULES_DRAFT.md section 0
GEN_N=88    # spread_pairs(88) picks 61 prompts of these banks (60 picks 42: most of their pairs are one prompt)
export HF_HOME=${HF_HOME:-/workspace/hf} HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=60
mkdir -p "$RES/done" "$RES/logs" "$RES/inputs"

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
mean_chars() {      # mean prompt length (characters) of a bank's transfer split
    "$P" -c "import json,sys; L=[len(json.loads(l)['text']) for l in open(sys.argv[1])]; print(sum(L)/len(L))" \
        "$REPO/prompt_bank/data/evaltype/$1/prompts.jsonl"
}

steer() {     # steer OUT TYPE ARM_FLAGS: the main run's command (EVALTYPE_PLAN.md) on one type, into OUT
    local out=$1 t=$2 arm_flags=$3
    mkdir -p "$out/inputs"
    cp "$RES/inputs/hf/$M1/inputs/"* "$out/inputs/"
    run "$out/run.log" bash -c "cd steering && '$P' -u steer_horizon.py --model '$MODEL' \
            --bank ../prompt_bank/data/evaltype/$t --split transfer \
            --centroid-bank ../prompt_bank/data/t0_s0 --centroid-split extraction --out '$out' \
            --stages centroids --site-layers 20 --tag m1 --absolute $arm_flags \
            --n-shuffles 19 --directions '$out/inputs/directions_nothink.npz' \
            --gen-check $GEN_N --damage $GEN_N --damage-batch 4 --meta-out meta_expm1.json"
}
card() {      # card OUT NAME: the report card of a finished run, beside it
    run "$RES/logs/card_$2.log" "$P" main_experiment/report_card.py "$1" --exp m1 --layer 20 --subset all \
        --out "$1/card_m1_L20" || stamp "report card FAILED for $2 (scored again at home)"
}

stamp "evaltype run: reruns [$RERUN], types [$TYPES] into $RES; GPU deadline $(date -d @"$DEADLINE" '+%m-%d %H:%M')"

# 0. What code ran: sha256 of the pushed steering, pbank, scorer and banks (compared with git at home).
cd "$REPO"
sha256sum steering/steer_horizon.py steering/steer/*.py prompt_bank/pbank/*.py main_experiment/*.py \
    main_experiment/evaltype/*.sh main_experiment/evaltype/*.py main_experiment/evaltype/unitfix_seed_data/*/* \
    prompt_bank/data/t0_s0/prompts.jsonl prompt_bank/data/evaltype/*/prompts.jsonl \
    > "$RES/code_sha256.txt"

# 1. Python: the main run's lockfile (steering/uv.lock: torch 2.11.0+cu128, transformers 5.22.2) if uv can build it and
#    CUDA works there; otherwise the image's python with the main run's transformers and accelerate pinned.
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

# 2. Inputs: the main run's directions file (and its centroids, for the check at home), sha256-checked.
done_or_run inputs "$RES/logs/inputs.log" timeout 900 "$P" -c "
from huggingface_hub import hf_hub_download
for f in ['inputs/SHA256SUMS', 'inputs/directions_nothink.npz', 'inputs/directions_nothink.json',
          'inputs/directions_nothink.scores.jsonl', 'centroids_m1.npz', 'SHA256SUMS']:
    hf_hub_download('$HF_DATASET', '$M1/' + f, repo_type='dataset', local_dir='$RES/inputs/hf')
" || { stamp "inputs download FAILED: stopping"; exit 1; }
( cd "$RES/inputs/hf/$M1/inputs" && sha256sum -c SHA256SUMS \
    && echo "$DIRECTIONS_SHA256  directions_nothink.npz" | sha256sum -c ) >> "$RES/logs/inputs.log" 2>&1 \
    || { stamp "inputs sha256 check FAILED: stopping"; exit 1; }
( cd "$RES/inputs/hf/$M1" && grep ' centroids_m1.npz$' SHA256SUMS | sha256sum -c ) >> "$RES/logs/inputs.log" 2>&1 \
    || stamp "centroids_m1.npz sha256 not confirmed (only used for the check at home)"
stamp "inputs: $(tail -4 "$RES/logs/inputs.log" | tr '\n' ' ')"

# 3. Weights: ModelScope's copy, each weight file sha256-checked against Hugging Face's (fast from EU hosts); Hugging
#    Face itself at the main run's revision if that fails.
if [ ! -e "$RES/done/model" ]; then
    hf_rev=$("$P" -c "from huggingface_hub import HfApi; print(HfApi().model_info('google/gemma-4-31B-it').sha)")
    stamp "Hugging Face's google/gemma-4-31B-it is at $hf_rev (main run: $GEMMA_REVISION)"
    [ "$hf_rev" = "$GEMMA_REVISION" ] || { stamp "revision moved: ModelScope's check would be against another revision; stopping"; exit 1; }
    if run "$RES/logs/download.log" timeout 3600 "$P" main_experiment/evaltype/fetch.py google/gemma-4-31B-it "$MODEL"; then
        touch "$RES/done/model"
    else
        stamp "ModelScope download FAILED; Hugging Face at $GEMMA_REVISION"
        rm -rf "${MODEL:?}"
        run "$RES/logs/download.log" timeout 7200 "$P" -c "from huggingface_hub import snapshot_download; snapshot_download(
            'google/gemma-4-31B-it', revision='$GEMMA_REVISION', local_dir='$MODEL',
            allow_patterns=['*.json', '*.safetensors', '*.model', '*.jinja', '*.txt', '*.tiktoken'])" \
            && touch "$RES/done/model" || { stamp "no weights: stopping"; exit 1; }
    fi
fi
# The run names the model as the main run did (google/gemma-4-31B-it): pbank's model_revision() refuses a directory
# path, so the checked files are placed as Hugging Face's cache snapshot of the main run's revision, read offline.
SNAP=$HF_HOME/hub/models--google--gemma-4-31B-it/snapshots/$GEMMA_REVISION
if [ ! -d "$SNAP" ]; then
    mkdir -p "$(dirname "$SNAP")" "$HF_HOME/hub/models--google--gemma-4-31B-it/refs"
    mv "$MODEL" "$SNAP" && printf %s "$GEMMA_REVISION" > "$HF_HOME/hub/models--google--gemma-4-31B-it/refs/main"
fi
export HF_HUB_OFFLINE=1
MODEL=google/gemma-4-31B-it
stamp "weights: $(du -shL "$SNAP" | cut -f1) in $SNAP (offline)"

# 4a. Unit-fix reruns: about 42,000 prompt passes each (an hour on an A100), so started with 90 min left.
for t in $RERUN; do
    OUT=$RES/${t}_unitfix
    if [ -e "$RES/done/${t}_unitfix" ]; then stamp "skip (done before): ${t}_unitfix"; continue; fi
    left=$(( DEADLINE - 600 - $(date +%s) ))
    if [ "$left" -lt 5400 ]; then stamp "not starting ${t}_unitfix: $(( left / 60 )) min left"; continue; fi
    [ -d "$OUT" ] || cp -r "$REPO/main_experiment/evaltype/unitfix_seed_data/$t" "$OUT"
    t0=$(date +%s)
    if steer "$OUT" "$t" ""; then
        echo "$(( $(date +%s) - t0 ))" > "$RES/done/${t}_unitfix"
        stamp "${t}_unitfix finished in $(( ($(date +%s) - t0) / 60 )) min; $(grep -c . "$OUT/readout.jsonl") readout rows"
        card "$OUT" "${t}_unitfix"
    else
        stamp "${t}_unitfix did NOT finish (see $OUT/run.log)"
    fi
done

# 4b. The types. The command is the main run's (EVALTYPE_PLAN.md) with: --bank the type, --split transfer, --stages
#    centroids (no donor fits a whole-number horizon), --gen-check/--damage $GEN_N (61 prompts, as the main run's 60).
last_secs=""; last_chars=""
for t in $TYPES; do
    OUT=$RES/$t
    if [ -e "$RES/done/$t" ]; then     # the marker holds "<seconds> <mean chars>" of that run
        read -r last_secs last_chars < "$RES/done/$t"; stamp "skip (done before): $t"; continue
    fi
    chars=$(mean_chars "$t")
    if [ -n "$last_secs" ]; then
        need=$("$P" -c "print(int($last_secs * $chars / $last_chars * 1.05 + 600))")
        left=$(( DEADLINE - 600 - $(date +%s) ))
        if [ "$need" -gt "$left" ]; then
            stamp "not starting $t: projected $(( need / 60 )) min, $(( left / 60 )) min left before the deadline"
            continue
        fi
        stamp "starting $t: projected $(( need / 60 )) min, $(( left / 60 )) min left"
    fi
    t0=$(date +%s)
    if steer "$OUT" "$t" "--extra-arms --controls 20 --n-controls 19"; then
        last_secs=$(( $(date +%s) - t0 )); last_chars=$chars
        echo "$last_secs $last_chars" > "$RES/done/$t"
        stamp "$t finished in $(( last_secs / 60 )) min; $(grep -c . "$OUT/readout.jsonl") readout rows"
        card "$OUT" "$t"
    else
        stamp "$t did NOT finish (see $OUT/run.log)"
        break
    fi
done
stamp "driver done"
