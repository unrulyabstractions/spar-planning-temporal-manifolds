# Final Sprint Plan & Claude Code Handoff (Dec 5 → Dec 14, 2026)

**Goal:** Deliver a rigorous, unified mechanistic interpretability result and writeup by **2026-12-14**.  
**Remaining GPU budget:** **$300** (`just burn` currently ~$112.19; target total spend for this plan: **$100–$140**, leaving >$150 buffer).  
**Parallelism:** Up to **3 vast.ai boxes simultaneously** (`MAX_BOXES=3` in `infra/vast.sh`).  
**Timeline:** Execute Wave 1 + Wave 2 on **Dec 5–8**, reserving **Dec 9–14** for analysis, figures, repo hygiene, and writing.

---

## 0. Context & Unified Mechanistic Thesis (Already Proven — Do Not Re-Explore)

### What is already complete and solid
1. **Team Main Experiment (`main_experiment/reports/main_20261204*.md`, `main_experiment/explainer/index.html`):**
   - `google/gemma-4-31B-it`, thinking **off**, L20 `" years"` token, evaluated on Jared's held-out `t0_eval_s1` (200 prompts / 70 high-return pairs), pre-registered rules v3 (`main_experiment/RULES_DRAFT.md`).
   - All gates G1–G4 pass. Centroid `replace` follows target **90.5%** vs unedited **51.8%** (**+38.6 pts**, beats 19/19 `randrep` & `shufrep` nulls); matches per-prompt donor `own` (**+0.0 pts**); passes low-return push (`+0.5 pts`) and same-side keep (`-0.8 pts`); **curve beats fitted line by +7.3 pts** (**+21.4 pts** within 0.2–0.4 decades of boundary); LOO interpolation matches `replace` (`+0.4 pts`). Probes fail (`+3.5–4.4 pts`), CAA is weak (`+14.2 pts`).
   - **Surprise (§09):** Token hand-off moves horizon from digit tokens (L12–16) onto `" years"` (L20) and out by L35. Because digits aren't edited, **63/69 flipped replies quote the original horizon** and rationalize around the flipped choice.
   - **Known limitations (§10):** One model (`Gemma 4 31B`), thinking off, one template (`bank`), unfaithful replies, no thinking-on confirmation.
2. **Jared's Thinking-On Mechanistic Track (`jared/13_evidence.md` §H, `Qwen3-8B`):**
   - **Additive steering fails with thinking on:** Fixed-CoT replay caps even text rewrites at `+0.52` logits vs `+4.28–6.10` with regenerated reasoning. Additive steering (CAA, curve, mean-delta, reasoning-span) on Gemma L38 (`p=0.30`) and Qwen3-8B (`p=0.19–0.71`) fails nulls or loops CoT.
   - **Low-rank source-free editing works via CoT calculation, not restated text:** Unit-rung token patches at L8/L16 transfer to `city_values` (+7.47), `public_health` (+3.47), `coding_agent` (+3.53). Four delta PCs (`dpc4`) carry **86%** (+3.87) vs **0%** (+0.02) in complement. Source-free L8 `dpc4` map (`precision_card/REPORT.md`) gets **+4.44** (`p=1/7`, `0.99×` donor `dpc4`), beating conflicting prompts (`+0.71` / `+1.58`), saturating at ±2.
   - **Causal mediation (`trace_reread/REPORT.md`):** 2×2 teacher forcing shows **74% [68, 78]** acts through regenerated reasoning (`D`), **20%** direct (`B`, **0%** at L24), and **only 5% [2, 8]** (`A`) from editing restated horizon strings in an unedited trace.
   - **Manifold = written-duration code, not horizon monitor (`curve_outside_toy/`, `implied_revealed/`):** Ages/past durations read identically (`ρ=0.98`); on 75 number-free cues, L16 readout predicts behavioral switch points *worse* than text baselines (`ρ=0.63` vs `0.76`/`0.73`, pre-registered kill K2).
3. **Cross-Model Universality (`jared/PlatoKeyResults.md`, `SPAR/results/plato4/` — completed Dec 5):**
   - **16 models across 8 developers:** Linear horizon readout `R² = 0.97–0.99` (16/16); **120/120 model pairs** share manifold geometry (`RSA ρ = 0.32–0.91`, median `0.67`, all `p ≤ 0.001`).
   - **Zero-shot Qwen3-8B → Gemma 4 31B transfer (B1):** State swap at horizon token transfers at **53%** (text key, `p<1e-20`) and **85%** (chat ridge key, `p=4e-4`) using *only* generic non-horizon anchors. Cross-family zero-shot probing (A3) and additive direction steering (B2–B4, 1/18 nominal) fail. Olmo-3.1-32B failed B1 because its own behavioral horizon accuracy is poor (`59.1%`).

### The Unified Narrative This Sprint Locks Down
> LLMs across 8 developers share a universal, curved **written-duration** manifold (not an internal planning-horizon monitor). Replacing activations along this curve steers choices as cleanly as text rewrites, beats straight lines near the boundary, replicates across model families and prose/domains, and transfers zero-shot across model families via generic anchors. **Crucially, the mechanism splits by reasoning mode:** with thinking off, editing the summary token (`" years"`) leaves digit tokens intact and produces **unfaithful rationalization**; with thinking on, additive steering fails on explicit numbers (digit anchoring), while early coordinate edits succeed by rewriting the CoT's **downstream calculations** (not the restated horizon text).

---

## 1. Hard Rules & Guardrails for Claude Code

1. **DO NOT modify `steering/`** (Alan's frozen pipeline) or `prompt_bank/` unless explicitly approved by Jared. All new harnesses go in `jared/` (or `evaluation/` only where adding reusable eval helpers) and import `steering/` read-only.
2. **Respect `SPAR/CLAUDE.md` strictly:**
   - Start Claude Code in `~/SPAR`.
   - Never run LLM generation locally in the sandbox (use `~/miniconda3/envs/mp/bin/python` for fast unit tests only).
   - Never read/cat/grep `.env`, never run bare `vastai`, never run `just url`. Always run bare `just ...` commands (`just status`, `just box=<name> up ...`, `just burn`).
   - Run every remote GPU job inside `tmux` with an on-box deadline, check `tmux ls; nvidia-smi` before `down`, and keep total new spend well under **$300** (target **$100–$140**).
3. **Preserve pre-registration integrity:** For `EvalsPreregPhraseSteer.md`, do **not** alter `trend_L16.npz` (`sha256: 0a4ebd079...`), `DURATION_YEARS`, `MARGIN = 1.25`, `TEMPLATE`, `x = 1.0`, `L16`, or `K = 9` nulls.
4. **Coordination check before Box 2 / Wave 2 Box A & C:** Ask Jared whether Alan or Augusto are already running Gemma `prose`, a second-model `main_experiment` replication, or Gemma thinking-on this weekend so we don't duplicate their GPU runs. (Wave 1 Box 1 & Box 3 and Wave 2 Box B are 100% Jared's with zero overlap risk.)

---

## 2. Step 0: Pre-Flight Housekeeping (~20 min, $0 GPU)

1. Run bare `just status` and `just burn` to verify no boxes are billing (`.state/boxes/gp2/` exists as a stale directory—confirm it's not active).
2. **Git hygiene on branch `jared`:**
   - Review and commit untracked `jared/plato/`, `jared/PlatoKey{Spec,Results}.md`, `jared/Steer8{NoHorizon,Patch}{Spec,Results}.md`, `jared/tests/test_{plato,steer8_*}.py`, and modified `jared/00_README.md`.
   - Check uncommitted `autoresearch` reports (`SPEC_think_steer*.md`, `REPORT_2026-11-29..12-02`) sitting in `.claude/worktrees/qwen8b-steering/jared/autoresearch/` and copy/commit any missing reports into `jared/autoresearch/` on branch `jared` (never edit inside another worktree—read-only copy).
   - Run fast tests: `~/miniconda3/envs/mp/bin/python -m pytest -q jared/tests --ignore=jared/tests/test_generation.py`.

---

## 3. Wave 1: Launch Immediately (3 Parallel Boxes, ~$50–65 total)

All three Wave 1 boxes require **zero edits to `steering/` and zero edits to `evaluation/`**.

### Box 1 (`box=prereg`): Pre-Registered Phrase Steer Confirmation (`EvalsPreregPhraseSteer.md`)
- **Model / Hardware:** `Qwen/Qwen3-8B` (thinking on, fp32 scoring, greedy regen), 1× A100 80GB (~$1.12/hr, ~14h total → **~$16–20**).
- **Scientific question:** Confirm whether `trend_L16` (fitted on explicit numbers) causally steers **life-event implied horizons** (H1) while failing on **explicit numbers** (H2) and test **vague horizons** (H3) across 76 held-out T0 verification pairs (152 items) vs `K = 9` covariance nulls.
- **Exact code prep (all inside `jared/autoresearch/`):**
  1. Verify sha256s match `EvalsPreregPhraseSteer.md`:
     - `jared/autoresearch/scratch/trend_L16.npz` = `0a4ebd079ae8e22c55d36ccd4f16957ba4af365d02d3ffa3f8c2f24feb0a87fa`
     - `jared/autoresearch/scratch/implied.py` = `bbc91bb6c92368719effb37397f5c96b094421049cb784f1cf06a323877c8c7a`
  2. Add a `--exclude-pairs` (or `--confirmatory`) flag to `implied.py`'s `cmd_banks` so it selects the exact 76 verification `pair_id`s in `prompt_bank/data/t0_s0/prompts.jsonl` **not** in `prompt_bank/data/t0_s0_nohorizon/manifest.json` (84 far, 68 near; assert count == 152 and zero overlap with offset 0). Keep default behavior unchanged; add a unit test.
  3. Locate `prompt_bank/runs/Qwen3-8B__t0_s0__think` (currently present in `.claude/worktrees/qwen8b-steering/prompt_bank/runs/Qwen3-8B__t0_s0__think`) and ensure the box setup has access to it (or copy into `jared/autoresearch/scratch/` / `prompt_bank/runs/` before `just box=prereg push`).
  4. Write `jared/autoresearch/box_prereg_phrase.sh` adapted from `box_think_steer5.sh`:
     - Runs setup (`extract.py` L16, `fit.py` nonone, `bundle.py` caa, `shared_direction.py bundle`, `shared_draws.py make` with `K >= 12`).
     - Builds the 76-pair confirmatory banks (`implied`, `vague`) locally or in stage 0.
     - Runs **no gate**; runs in priority order **H1 (`implied`) → H2 (`explicit`) → H3 (`vague`)**.
     - For each condition: runs fresh `none` (noop) + `trend@horizon_last=1.0` + `covariance[0..8]@horizon_last=1.0` (both signs), `--gen-pairs 76 --gen-pair-offset 0 --gen-greedy --replay-dtype float32 --tf32`.
     - Verify `replay_eval.py`'s pair selection matches the exact 76 confirmatory `pair_id`s (pass a filtered bank or `--gen-uids` / pair list so offset-0 pairs are excluded cleanly—double-check this before launching!).
  5. Write `jared/autoresearch/scratch/score_prereg_phrase.py` implementing the exact frozen rules from `EvalsPreregPhraseSteer.md`:
     - Primary statistic: `odd y = (y+ - y-)/2` over all traces (report natural-only as secondary column).
     - H1 pass iff **both**: (1) `nulls.prediction_interval_p(trend, 9 nulls) < 0.05` (one-sided, t with 8 df) AND (2) 95% pair bootstrap CI (2000 resamples via `shared_direction.pair_ci`) of `trend - mean(9 nulls)` has `lo > 0`.
     - Secondary H2 & H3 with Holm correction at α=0.05, plus paired H1−H2 contrast and damage check (paired `dy` per sign, forced rate per sign).
- **Done criteria:** Synced to `SPAR/results/prereg/`, scored report written to `jared/EvalsPreregPhraseSteerResults.md`.

### Box 2 (`box=rep`): `main_experiment` Multi-Model & Cross-Template Replication
- **Models / Hardware:** 1× H100 80GB (~$2.50–3.00/hr, ~8–10h total → **~$25–35**).
- **Scientific question:** Eliminate `main_experiment`'s "one model, one rigid template" limitation by replicating C1–C6 (`replace` vs `fitline`, `own`, `loo`, `randrep`/`shufrep` nulls, damage, AND §09 unfaithful-reply check) on:
  1. **`Qwen/Qwen3-14B`** (`t0_eval_s1`, `t0_s0` extraction centroids) — `plato4` shows **87.5% acc (+75 pt G1 gap)**, native `<|im_end|>`, **0 code changes**.
  2. **`microsoft/phi-4`** (`t0_eval_s1`, `t0_s0` extraction centroids) — `plato4` shows **88.6% acc (+78 pt G1 gap)**, completely distinct developer (Microsoft). *Pre-check first (5s on box):* verify `phi-4` tokenizer has `<|im_end|>` and passes `apply_chat_template(..., enable_thinking=False)` in `LocalChatModel`. If `phi-4` fails `local_model.py`, fall back to `Qwen3-8B` (or run `phi-4` via a 10-line wrapper in `jared/` without touching `steering/`).
  3. **`google/gemma-4-31B-it` with `--template prose`** (`t0_eval_s1`, `t0_s0` extraction centroids) — full controls (`--controls`, `--n-controls 19`, `--extra-arms`, `--gen-check 60`, `--damage`) which were never run on `prose`.
- **Exact command pattern (from `steering/progress-20261204.md` & `RULES_DRAFT.md`, 0 edits to `steering/`):**
  - First run `--stages patch` (fast, ~10–15 min) on `Qwen3-14B` and `phi-4` to identify the exact peak `" years"` last-token site layer (just like L20 on Gemma 4 31B and L40 on Qwen3-32B).
  - Then run `--stages centroids` at that single chosen layer with:
    ```bash
    python -u steering/steer_horizon.py \
      --model <MODEL> \
      --bank prompt_bank/data/t0_eval_s1 \
      --centroid-bank prompt_bank/data/t0_s0 --centroid-split extraction \
      --out /workspace/results/rep/<TAG> \
      --stages centroids --site-layers <L> --tag m1 --absolute \
      --extra-arms --controls <L> --n-controls 19 --n-shuffles 19 \
      --gen-check 60 --damage 60 --damage-batch 4 \
      --meta-out meta_m1.json [--template prose]
    ```
    *(For `Gemma 4 31B --template prose`, use `--site-layers 20 --controls 20` directly since Exp 9a already confirmed L20 on `prose`.)*
- **Scoring & Faithfulness Check (local CPU after sync):**
  - Score each run unmodified with `python main_experiment/report_card.py <DIR> --exp m1 --layer <L> --subset all`.
  - Run the exact regex/quote-consistency script from `main_experiment/explainer/make_figs.py` on each run's `generation.jsonl` to measure **whether `Qwen3-14B`, `phi-4`, and `Gemma prose` also show unfaithful rationalization on flipped replies**!

### Box 3 (`box=plato5`): `Plato's Key` Multi-Family B1 Zero-Shot Steering Expansion
- **Models / Hardware:** 1× A100 80GB or RTX 4090 (~$0.50–1.12/hr, ~3–4h total → **~$5–10**).
- **Scientific question:** Prove that zero-shot cross-family state-swap steering from `Qwen3-8B` (which got **85%** on Gemma 4 31B) generalizes across **5 distinct developers** once recipients actually have strong behavioral horizon contrast (unlike Olmo-3.1-32B's 59.1% acc).
- **Viable recipients already extracted in `SPAR/results/plato4/` (only missing `SD.npz`):**
  1. `microsoft/phi-4` (14B, `88.6%` acc, `+8.14` logits)
  2. `google/gemma-2-9b-it` (9B, `90.3%` acc, `+11.52` logits)
  3. `mistralai/Mistral-7B-Instruct-v0.3` (7B, `76.1%` acc, `+9.53` logits)
  4. `ibm-granite/granite-3.3-8b-instruct` (8B, `82.4%` acc, `+6.49` logits)
  5. `Qwen/Qwen3-14B` (14B, `87.5%` acc, `+21.98` logits — within-family upper bound)
- **Exact execution (0 code changes):**
  1. Upload existing `SPAR/results/plato4/{Qwen3-8B,phi-4,gemma-2-9b-it,Mistral-7B-Instruct-v0.3,granite-3.3-8b-instruct,Qwen3-14B}` to `/workspace/results/plato5/` on Box 3 (so `facts/text/chat/S/N/I` are reused, not re-extracted).
  2. For each of the 5 recipient models, run:
     ```bash
     # Back up meta.json first or note extract.py overwrites meta["sets"]
     python -m plato.extract --model <MODEL> --out /workspace/results/plato5 --sets SD
     python -m plato.steer --out /workspace/results/plato5 --source Qwen3-8B --recipient <MODEL> --key text
     python -m plato.steer --out /workspace/results/plato5 --source Qwen3-8B --recipient <MODEL> --key chat
     ```
     *(Tip: `plato/extract.py` overwrites `meta.json`'s `"sets"` key, though `steer.py` only checks `meta["layers"]` and `meta["n_layers"]`, which are identical. Keep a clean copy of `plato4` untouched and write into `plato5`.)*
  3. Sync back and run `python -m plato.analyze SPAR/results/plato5 --a3-nulls 100` locally; append Run 4 summary table to `jared/PlatoKeyResults.md`.

---

## 4. Wave 2: Mechanistic Centerpieces (Engineer While Wave 1 Runs, Dec 6–8, ~$50–70)

All three Wave 2 scripts live inside `jared/` and import `steering/` read-only (**0 edits to `steering/`**).

### Box A (`box=faith`): Same-Model Faithfulness & CoT-Mediation Dissection on `Gemma 4 31B`
- **Hardware / Cost:** 1× H100 80GB, ~6–8h → **~$20–30**.
- **Why it is the #1 mech-interp centerpiece:** Eliminates the "thinking-off unfaithfulness was Gemma 4 31B, thinking-on mediation was Qwen3-8B" confound by running both on **`Gemma 4 31B`** directly.
- **Part 1 — 2D Dissociation Grid (Choice-Follow vs. Verbalized-Horizon Faithfulness):**
  - On 60–100 high-return `t0_eval_s1` items with mirror donors:
  - Sweep **Token site** ∈ `{number tokens only, " years" last token only, all horizon tokens}` × **Layer** ∈ `{L13, L20, L26}` × **Mode** ∈ `{thinking OFF, thinking ON}` (note: Alan's Exp 13 already ran L13/L26 think-on on `t0_s0`, so running the unified grid on `t0_eval_s1` gives a single matched 2D heatmap).
  - Measure two numbers per cell:
    1. **Choice follows donor** (%).
    2. **Stated horizon matches donor vs. original** (% parsed from reply/CoT).
  - *Expected insight:* Cleanly shows the separation between **decision summary (`" years"` at L20 → high choice-follow, 0% faithful)** vs **digit encoding (`number` at L13/L26 → faithful in both thinking-off and thinking-on)**.
- **Part 2 — Gemma 4 31B Thinking-ON `trace_reread` (2×2 Teacher Forcing):**
  - Replicate `jared/autoresearch/trace_reread/` on `Gemma 4 31B` (thinking ON, all-token / number-token mirror patch at L13 & L26, n=48–60 items):
    - `C`: patched prompt + patched CoT (total effect)
    - `D`: unedited prompt + patched CoT (indirect via reasoning)
    - `B`: patched prompt + unedited CoT (direct residual shortcut)
    - `A`: unedited prompt + unedited CoT with restated `"N years"` text replaced by donor horizon (literal restatement check)
  - Implementation: standalone `jared/gemma_faithfulness/run_dissection.py` importing `LocalChatModel`, `PatchEdit`, `at_prompt` read-only from `prompt_bank/` & `steering/`. Add unit tests with a tiny dummy model before pushing.

### Box B (`box=plato_man`): Zero-Shot Cross-Model Continuous Manifold Steering (`Qwen3-8B` → `Gemma 4 31B`)
- **Hardware / Cost:** 1× H100 80GB, ~4–5h → **~$15–20**.
- **Why it could be a headline figure:** Unifies `plato4` and `main_experiment`. Can we fit `main_experiment`'s 25-target curved centroids **purely on Qwen3-8B** (4× smaller, different developer), map them zero-shot through the generic non-horizon **chat-anchor ridge key** (and text rotation key) into **Gemma 4 31B** (with *zero* Gemma horizon data!), and steer Gemma 4 31B continuously across all 25 targets on `t0_eval_s1`?
- **Exact design (`jared/plato/steer_centroids.py`, 0 edits to `steering/`):**
  1. Extract Qwen3-8B's 25-target centroids on `t0_s0` extraction split (`horizon_last` token) at the layer selected by the generic anchor key (e.g., depth `0.20` = L7 in Qwen3-8B → L12 in Gemma 4 31B, matching `chat_key.json`, plus L20 in Gemma 4 31B for direct comparison with `main_20261204`—report key-selected depth as primary and L20 as exploratory!).
  2. Fit the Qwen3-8B → Gemma 4 31B generic-anchor map (`plato.keys`) using `results/plato4/{Qwen3-8B,gemma-4-31B-it}/chat.npz` (and `text.npz`). **No Gemma horizon prompts touch the key or centroids.**
  3. Map Qwen3-8B's 25 centroids (and Qwen3-8B's straight-line `fitline` across those 25 targets!) into Gemma 4 31B space.
  4. Evaluate on Gemma 4 31B `t0_eval_s1` (200 items × 25 targets) with arms:
     - `replace` (mapped Qwen3-8B centroids)
     - `fitline` (mapped Qwen3-8B straight line — tests whether **curve > line transfers zero-shot across models!**)
     - `randkey0..18` & `shufkey0..18` (random & shuffled generic-anchor keys, `K=19`)
     - `none`, `text` (reference from `main_20261204`)
     - `--gen-check 60` (verify G2 agreement + check faithfulness of zero-shot steered replies!)
  5. Write outputs in `main_experiment`'s exact `readout.jsonl` + `meta.json` schema so `main_experiment/report_card.py` scores C1, C3, C4 unmodified!

### Box C (`box=domain`): Gemma 4 31B Cross-Domain Centroid Transfer (Midterm H1)
- **Hardware / Cost:** 1× H100 80GB, ~2–3h → **~$8–12**.
- **Why it matters:** Tests whether `main_20261204`'s exact `t0_s0` L20 `" years"` centroids transfer zero-shot to realistic domains (`city_values`, `public_health`, `coding_agent` from `jared/spar_horizon/eval_types/`), closing Midterm H1 on the headline 31B model.
- **Implementation (`jared/gemma_domain_transfer/run_transfer.py`, 0 edits to `steering/`):**
  - Download/load `main_20261204`'s saved `centroids_m1.npz` from HF (`CodeReclaimers/spar-steering-gemma-4-31b`) read-only.
  - Apply L20 `replace`, `fitline`, `own`, `text`, and `randrep0..18` / `shufrep0..18` at the `" years"` token of the domain eval prompts (thinking off).
  - Measure target-following, curve-vs-line margin, and verbalized faithfulness across domains.
- *(Optional add-on if time & budget remain and Alan/Augusto aren't running it: test multi-token / number+unit centroids on Gemma 4 31B thinking-on for `t0_eval_s1`.)*

---

## 5. Explicitly Out of Scope (Do NOT Run Before Dec 14)

- **E25 8-option fixed-digit rerun** (`Steer8PatchResults.md`) & **E24** (`Steer8NoHorizonResults.md`) — C4 across 25 targets already proves curved > linear steering more cleanly.
- **`EvalsBoundarySpec.md` S1/S2** and **E22 remaining runs** — superseded by `curve_outside_toy`, `implied_revealed`, `precision_card`, and `trace_reread`.
- **Full Gemma `evaluation/` label-site transfer** — already dead on L38/L24 and ~700 GPU-h.
- **More Plato model families beyond 16** — 16 models across 8 developers is already sufficient.
- **Nov 3 P1–P8** (`24_results_overnight_autoresearch.md`) and **code-refactor PRs into `steering/` / `evaluation/`** (`01_plan.md` §6) — defer until after Dec 14.

---

## 6. Dec 9–14: Synthesis, Figures & Writeup Checklist

1. **Update `jared/13_evidence.md`:** Add sections for `plato4` + `plato5`, `EvalsPreregPhraseSteer`, `main_experiment` replications, Gemma faithfulness/mediation dissection, and zero-shot manifold transfer—each tagged explicitly as **pre-registered** vs **exploratory**.
2. **Generate 5 core publication-grade figures:**
   - **Fig 1 (Manifold & Curve > Line across Models/Templates):** `main_experiment` psychometric curve vs. line across `Gemma 4 31B` (`bank` + `prose`), `Qwen3-14B`, and `phi-4` (+ cross-domain transfer).
   - **Fig 2 (Thinking-Off Unfaithfulness vs. Thinking-On CoT Mediation — Same Model):** Gemma 4 31B 2D Token × Layer × Mode heatmap (choice-follow vs. stated-number faithfulness) paired with 2×2 `trace_reread` mediation bars (Gemma 4 31B + Qwen3-8B).
   - **Fig 3 (Thinking-On Steering Mechanics):** `precision_card` (`dpc4` source-free vs. donor, nulls, prompts, text) + `EvalsPreregPhraseSteer` H1/H2/H3 (explicit vs. implied additive steering).
   - **Fig 4 (What the Manifold Is — Written-Duration Code, Not Horizon Monitor):** `curve_outside_toy` (ages/past = durations) + `implied_revealed` K2 kill (readout loses to text baseline).
   - **Fig 5 (Cross-Model Universality & Zero-Shot Transfer):** 16-model RSA matrix (120/120 pass) + 6-recipient B1 zero-shot swap bar chart + zero-shot Qwen3-8B → Gemma 4 31B continuous centroid steering curve.
3. **Writeup & Verification:** Draft final report / interp writeup with all numbers cross-checked directly against `report_card.py` / `analysis.json` / `score_prereg_phrase.py` outputs.

---

## 7. Kickoff Prompt for Claude Code

Paste this into Claude Code (started in `~/SPAR`):

> Read `spar-planning-temporal-manifolds/jared/FinalSprintPlan_2026-12-14.md`. Follow its rules strictly (zero edits to `steering/`, respect `SPAR/CLAUDE.md`, $300 remaining GPU budget, up to 3 parallel boxes). Start with Step 0 (check `just status`/`just burn`, git hygiene on branch `jared`), ask me for a quick yes/no on whether Alan/Augusto are already running any of Box 2, and begin prepping Wave 1 (Boxes 1, 2, 3) in parallel.
