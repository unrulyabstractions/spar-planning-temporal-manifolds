# Final stretch to 2026-12-14: fix and run the eval extras, then distill (merged plan, 2026-12-05, not approved)

This merges two drafts:
- Claude's checklist (CPU fixes and writing first);
- Neon's `FinalSprintPlan_2026-12-14.md` (two waves of GPU runs).

The exact box commands stay in Neon's file (§3-4), and this file refers to them. Where the two drafts disagree, the
disagreement is marked **[conflict]** and needs Jared's call.

Deadline: final report, poster and lightning talk, **2026-12-14 end of day AoE** (`../alan/CLAUDE.md`, from the
kickoff deck; the official outline from 2026-11-24 is not in the repo). Demo Day is 2026-12-19.

## 1. Rules (both drafts)

1. **No edits to `../steering/`** (Alan's) or `../prompt_bank/` without Jared's approval. New harnesses go in
   `jared/`, and import `steering/` read-only.
2. **`SPAR/CLAUDE.md` holds strictly:**
   - Bare `just` commands only; no bare `vastai`, no `just url`, never read `.env`.
   - No local LLM generation.
   - Every box job runs in tmux with an on-box deadline (a timeout plus a self-stop).
   - Before `down`, run `tmux ls; nvidia-smi`.
3. **Pre-registration integrity.** `EvalsPreregPhraseSteer.md`'s frozen inputs are not touched:
   - `trend_L16.npz` (sha256 `0a4ebd07…`);
   - `DURATION_YEARS`, `MARGIN = 1.25`, `TEMPLATE`, `x = 1.0`, L16, and K = 9 nulls.
4. **Every number that goes into the report** carries:
   - its source file;
   - n, with a CI where there is one;
   - the model and whether thinking was on;
   - whether it was pre-registered or exploratory;
   - the null and its sidedness.
5. **Agents** return findings as text (the session saves them), edit only the files their task names, and stay out
   of `alan/`, `relevance_aware_decoder/` and `main_experiment/`.

## 2. Where things stand

- **Team headline: the Gemma 4 31B main run** (`../main_experiment/`, `main_20261204`).
  - Thinking off, layer 20, at the " years" token, scored on `t0_eval_s1`.
  - All four gates pass. C1-C4 and C6 are supported; C4 (curve beats line) is +7.3 [5.5, 9.2].
  - In 63 of 69 flipped replies the model quotes the original number.
  - Open: one model, one template, thinking off only, no transfer to realistic prompts (midterm H1).
- **Jared's extras:**

  | Extra | Source | Bears on |
  |---|---|---|
  | X1 Plato's Key | `PlatoKeyResults.md` (run 3, 16 models), `plato/`, `~/SPAR/results/plato4/` | Second family; cross-model |
  | X2 Thinking on, H1-H8 | `13_evidence.md` §H, `autoresearch/{precision_card,trace_reread,implied_revealed,curve_outside_toy}/` | Thinking-on mechanism |
  | X3 E25: the edit rewrites the unit, not the number | `Steer8PatchResults.md` (E24, a negative result: `Steer8NoHorizonResults.md`) | The main run's "quotes the original number" |
  | X4 Eval types and domains | `EvalsPromptsV2.md` §5-11 (E19-E22), `EvalsRelatedQualities.md` (E23), H2's domains | Midterm H1 |

- **Known problems in the extras:**
  - **X1, A2's null is too weak** (`plato/analyze.py:115`). It shuffles one model's horizon labels: the null that
    got C1 struck on 2026-10-26. Every model decodes log-horizon at R² ≥ 0.97, so the one shared variable can produce
    "120 of 120 pairs share geometry" by itself.
  - **Leaky probe CV** (`spar_horizon/geometry.py:54`, `spar_horizon/probes.py:131`).
    - Used only by the stage-1 §A-D R² values.
    - Not by `evaluation/`, `steering/`, the main run, `plato/` or `implied_revealed`.
    - Fix only if one of those values is reported.
  - **Sidedness and multiple comparisons** are uneven across files. In the report, state both for every test.
- **Checked 2026-12-05:**
  - No boxes up. `just burn` shows $112.19, but that is cumulative spend, not a balance.
  - The jared tests pass 1430 of 1430 (9 min); `evaluation/` passes 290 of 290.

## 3. Decisions (Jared)

- [x] **D1.** All four extras go into the report. Main text or appendix is decided after the ledger (T5).
- [ ] **D2.** Gemma 4 31B thinking-on (OPEN-5, or Neon's Box A) may be run, but only after confirmation (Jared,
  2026-12-05; this reverses the earlier "no"). Nothing is prepared or rented for it until then.
- [ ] **D3.** Who writes which section (ask Alan and Augusto), plus the official outline and page limit. The draft
  is LaTeX in the midterm's class, `../midterm_report/latex/sparreport.cls`.
- [x] **D4.** Git hygiene on branch `jared` (Neon's Step 0). Approved 2026-12-05, together with merging every local
  branch and worktree into one integration branch.
  - Commit the untracked work: `plato/`, `PlatoKey*`, `Steer8*`, `box_steer8*` and the three test files, plus the
    modified `00_README.md`.
  - Copy (read-only) any reports that exist only in `.claude/worktrees/qwen8b-steering/jared/autoresearch/`.
  - Needs Jared's OK to commit.
- [ ] **D5. GPU budget for this sprint, as a hard cap.**
  - The ~$300 is the **team's** shared Vast balance as of Dec 2 (Alan, `steering/progress-20261202.md:225`), before
    the main run and Plato run 3 drew on it.
  - Spending from it needs Alan and Augusto's agreement, and a current balance from the console.
  - Proposed cap for Jared's runs: **$60**.
- [ ] **D6. Coordination for Box 2.** Is Alan or Augusto already running, or planning, a second-model replication
  or Gemma prose? Box 2 uses Alan's runner and Augusto's scorer, so it needs their yes either way.
- [ ] **D7. Which compute runs, if any** (§5). Jared, 2026-12-05:
  - A Plato run may go ahead as a test, alongside the port of `plato/` into `evaluation/`.
  - If it turns into a full run whose results belong in the report, the framework moves to `evaluation/` first and is
    tested there.
  - The other boxes are still undecided.

  The earlier positions, for reference: **[conflict]**
  - Claude's draft: no new compute.
  - Neon's: six boxes, $100-140, Dec 5-8.
  - Merged proposal: at most Boxes 2 and 3, with Box 1 optional; nothing from Wave 2.

## 4. Track A: CPU fixes and audits (start now; no boxes)

- [ ] **T1. X1: A2 baselines** (sonnet; edits `plato/analyze.py` and `tests/test_plato.py`).
  - Add three things to A2:
    - a within-unit permutation null (shuffle model b's labels only among horizons written with the same unit word);
    - each model's RSA with two reference matrices, |Δ log10 h| and same unit vs different unit;
    - the partial Spearman of each model pair, controlling for both matrices.
  - Test each on planted data: a pure log-h code must fail the partial test, and a shared extra dimension must pass.
  - Rerun `python -m plato.analyze ~/SPAR/results/plato4 --a3-nulls 100`.
  - Return the new A2 table, a supported rewording of answer 1, and the pytest result.
  - Must finish before any cross-model claim is drafted.
- [ ] **T2. X2 + X3: audit the thinking-on claims** (sonnet; read-only).
  - Recompute H1-H8 and E25's headline from the saved jsonl or npz.
  - Return one ledger row per claim:
    - the number as reported and as recomputed;
    - n and CI;
    - the model;
    - pre-registered or exploratory;
    - the null and its sidedness;
    - fp32 or bf16;
    - figure path;
    - verdict: holds, holds with a caveat, or does not reproduce.
- [ ] **T3. X4: audit the transfer evidence** (sonnet; read-only).
  - The same ledger for E19-E23 and H2's three domains.
  - Say how far they go toward midterm H1: which domains, which model, thinking on or off.
- [ ] **T4. Conditional: regroup the leaky CV.** Only for a §A-D R² that goes into the report.

## 5. Track B: bounded compute (only what D5-D7 approve)

Cutoffs:
- Everything is launched by **Dec 7 end of day** and synced by **Dec 8 end of day**.
- Anything not finished by then is reported as not run.
- Each box carries its own deadline.

| Run | Neon § | Cost (Neon's estimate) | Code to write | Value for the report | Merged verdict |
|---|---|---|---|---|---|
| **Box 2: replicate the main run** on Qwen3-14B, phi-4 and Gemma prose | §3 Box 2 | $25-35 | None claimed. Untested: phi-4 in `local_model.py`, layer choice from the patch stage | Highest: removes "one model, one template" | **Do, if D6 says yes.** Apply rules v3 unchanged. Choose the layer by a rule fixed before launch (the peak of the patch stage). Write both into a dated note before the first output is seen. |
| **Box 3: Plato B1** on 5 more recipients | §3 Box 3 | $5-10 | None | Medium: is the swap a one-model result (Gemma 4) or general? | **Do**, with run 3's B1 rule fixed beforehand. Report the results under T1's corrected framing. |
| **Box 1: pre-registered phrase steer** (H1 implied, H2 explicit, H3 vague) | §3 Box 1 | $16-20, about 14 h | A pair-selection flag plus a test, a box script and a scorer: about 1 day | Medium: closes an open pre-registration on additive steering with thinking on | **Optional.** Only if the code is tested by Dec 6 evening; otherwise report it as pre-registered and not run. |
| Box A: Gemma thinking-on dissection | §4 | $20-30 | A new harness and its tests | High, but contradicts D2 | **Defer** to after Dec 14 (the paper) |
| Box B: zero-shot Qwen→Gemma centroid steering | §4 | $15-20 | A new harness | Speculative: added directions already fail B2-B4 | **Defer** |
| Box C: Gemma domain transfer | §4 | $8-12 | A new harness | Would address midterm H1 on the headline model | **Defer.** T3 states what the existing domain results already show. |

Why Wave 2 is deferred:
- Each Wave 2 run needs a new harness, written and tested on Dec 6-8, while Wave 1 runs.
- Recent runs each lost time to the infrastructure: the Xet download hang on e25, the stalled downloads on plato3,
  and a $10.05 overrun of a $10 cap.
- A slip of one day eats the writing days. Neon's own figure list (Figs 1, 2 and 5) assumes every run succeeds.

## 6. The narrative: what each claim needs before it is written

Neon's "unified thesis" is the right shape, but several of its phrases are not yet supported. Each claim enters the
draft only at the strength the ledger (T5) gives it.

| Neon's phrase | Status | What would support it |
|---|---|---|
| "share a universal … manifold across 8 developers" | A1 holds: every model reads log-h. "Shared geometry" beyond log-h is untested. | T1's partial and within-unit tests |
| "curved" across models | Not tested: RSA says nothing about curvature. C4 is Gemma only. | Box 2 (C4 on Qwen3-14B and phi-4) |
| "replicates across model families and prose/domains" | Not yet | Box 2; T3 for domains |
| "transfers zero-shot across model families via generic anchors" | Only the B1 swap, on Gemma 4 (85%). A3 fails across families; B2-B4 fail; Olmo fails B1. | Box 3. Even then, state it as "the swap", not steering in general. |
| "written-duration code, not a horizon monitor" | Pre-registered (K2 killed); holds for Qwen3-8B | T2 confirms the numbers |
| "thinking on, the edit works through the CoT's downstream calculations" | H6: 74% through the trace, 5% through the restated text (pre-registered) | T2 |
| "thinking off, unfaithful rationalization" | Main run: 63 of 69 replies, post hoc | Box 2 checks it on other models |

## 7. Track C: distill (Dec 8-11)

- [ ] **T5. Merge the ledger** (the session) from T1-T3 and the synced Track B results. Exploratory results are
  labelled as such.
- [ ] **T6. Draft Jared's section(s)** in LaTeX (opus; writes `final/section_draft.tex`).
  - Inputs: the ledger, `../main_experiment/explainer/index.html` §10, and `../midterm_report/latex/report.tex`.
  - Return the draft, figure paths with captions, and every number it cites.
- [ ] **T7. Figures** (sonnet, dataviz skill; writes `final/figs/`). Candidates, from Neon §6, each kept only if its
  data exists:
  1. Curve vs line across models and templates: Gemma bank, plus Box 2's models if they ran.
  2. Thinking-off unfaithfulness next to thinking-on mediation: main run §8 and H6's route split (Qwen3-8B).
  3. Thinking-on steering: precision_card, plus Box 1 if it ran.
  4. What the code is: curve_outside_toy and implied_revealed K2.
  5. Cross-model: A2 with T1's baselines, and the B1 swap per recipient (with Box 3).
- [ ] **T8. Poster panel** (about 150 words, 2 figures) **and a 60-second talk script** (sonnet).
- [ ] Update `13_evidence.md` with a §I for X1, Box 1-3 and the ledger's verdicts.

## 8. Out of scope before Dec 14 (both drafts agree)

- E24 and E25 reruns.
- `EvalsBoundarySpec` S1/S2, and E22's remaining runs.
- Full Gemma label-site transfer in `evaluation/`.
- Plato families beyond 16.
- The Nov 3 proposals P1-P8.
- Refactor PRs into `steering/` and `evaluation/`, including the shared horizon-text parser and nulls via
  `evaluation/nulls.py`.
- Wave 2 (§5).

## 9. Timeline

| Dates | Work |
|---|---|
| Dec 5 | D3-D7; T1-T3 start (CPU) |
| Dec 6 | Box 2 and 3 prep and launch (if approved); Box 1 code and tests (if chosen) |
| Dec 7 | Last launch; T4 if needed |
| Dec 8 | Sync every box, `down`; score with `report_card.py` and `plato.analyze`; T5 ledger |
| Dec 9-10 | T6 draft, T7 figures |
| Dec 11 | T8; Jared's review |
| Dec 12-13 | Team merge and read-through, rehearse the talk |
| Dec 14 | Submit |
