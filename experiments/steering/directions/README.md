# Fitted horizon directions (Gemma 4 31B, thinking off)

The `--directions` file of `steer_horizon.py` for the `dirto_*` arms: CAA, probe, choice and reward directions at
the horizon's tokens, every layer, fitted by `fit_site_directions.py` on `t0_s0`'s extraction prompts.

- `directions_nothink.json` (committed): per site and layer, `typical_norm`, `caa_raw_norm`, `sd_along`.
- `directions_nothink.npz` (23 MB, 1,062 arrays) and `.scores.jsonl`: **not committed**. They are kept with each
  run's outputs (the run folder's `inputs/`, copied to the bucket with the run). `SHA256SUMS` identifies all three;
  the runner records the `.npz`'s sha256 in its meta as `directions_sha256`.

Regenerate (CPU, about 3 min) and check:

```
cd experiments/steering
.venv/bin/python -u fit_site_directions.py --bank ../prompt_bank/data/t0_s0 \
  --horizon-acts activations/gemma-4-31B-it-nothink__t0_s0__horizon \
  --prompt-end-acts activations/gemma-4-31B-it__t0_s0_nothink \
  --responses ../prompt_bank/runs/gemma-4-31B-it__t0_s0_nothink/responses.jsonl \
  --out <dir>/directions_nothink
(cd <dir> && sha256sum -c <repo>/experiments/steering/directions/SHA256SUMS)
```

The inputs are not in git: 5.7 GB of activations under `steering/activations/` (git-ignored) and the thinking-off
responses (untracked). As of 2026-12-04 they are on Alan's machine; whether they are also in the bucket is not
confirmed.
