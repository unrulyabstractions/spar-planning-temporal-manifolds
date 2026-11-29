# Branch `completion-plan-evidence`: what it contains and what could go to `main`

Written 2026-11-29 for the team (and for agents asked to review on a teammate's behalf). It is meant to be read
without any other file open. The question to answer: **which parts of this branch, if any, should be merged into
`main`?** Section 6 lists the options and section 7 gives the author's recommendation; sections 2 to 5 are what you
need to judge them.

If you are an agent: section 8 says how to check the claims here against the files, and what to report back.

## 1. The branch in one paragraph

Over 2026-11-27 and 2026-11-29 a set of 16 small experiments was run to test one proposal for finishing the
steering part of the project by the 2026-12-14 deadline: *make Gemma 4 31B with thinking switched off the main
steering experiment, edit activations at the prompt's horizon tokens, and compare every steering method against a
"donor patch" that is known to work*. Each experiment had a pass/fail rule written and committed before its data
existed. The branch adds the plans, the code, the raw results, the scoring output and two results summaries. It
changes **no existing file**.

## 2. State of the branch

| Fact | Value |
|---|---|
| Branch | `completion-plan-evidence`; 16 commits ahead of `origin/main`, the last one adding this file |
| Base | `origin/main` at `1c8e597`; 0 commits behind, so a merge is a fast-forward with no conflicts |
| Pushed? | **No.** It exists only in the author's clone until it is pushed |
| Files | All new. Everything is under `steering/evidence/`, plus `steering/progress-20261127.md` and `steering/progress-20261129.md` |
| Size | about 2,400 lines of Python in 7 files; 31 MB of tracked results (largest file 4.5 MB) |
| Existing code touched | None. The new scripts import from `steer` and `pbank` and do not modify them |
| Tests | None for the new scripts. They carry run-time checks instead (section 5) |
| Compute spent | about $20 of rented GPU time on the author's personal vast.ai account; all machines destroyed |

Not on the branch, by choice: uncommitted edits to `extraction_design/README.md` and
`extraction_design/explainer/index.html`, and the progress logs of 11-23 and 11-26. They are unrelated to this
review.

## 3. Terms

- **The task.** Each prompt offers a *near* option (smaller, sooner) and a *far* option (larger, later) and states a
  time horizon. The far option "fits" when its delay is inside the horizon.
- **l** = log10(stated horizon / far option's delay). The far option fits when l > 0.
- **High-return prompts.** The 130 of 200 verification prompts whose far option implies an annual return of 10% or
  more. On these Gemma picks far whenever it fits. Below about 7 to 8.5% it picks near regardless.
- **Readout.** With thinking off the reply starts with a fixed opening ("I choose:"). The readout is the logit of
  the far label minus the logit of the near label at the next token, from one forward pass, with no generation.
- **Horizon tokens.** The tokens of the horizon in the prompt, for example "14", ".", "0", " years". The *last
  horizon token* is " years".
- **Donor patch.** Take a second prompt identical except for the horizon number, and copy its activations at the
  horizon tokens, at one layer, into the first prompt. A *mirror* donor has its horizon on the other side of l = 0.
- **Follows.** The share of cases where the answer after an edit matches what the edited-in horizon implies.
- **Centroid.** The average activation at the last horizon token over many prompts rewritten to the same horizon.
  Twenty-five centroids, one per horizon from 0.6 to 160 years in equal log steps, trace a curve.
- **Selection half / report half.** Verification pairs with odd / even pair numbers. Choices such as "which layer"
  are made on the first and reported on the second (62 high-return prompts).

## 4. What was found

All numbers are from `steering/evidence/results/analysis_all.txt` (experiments 1 to 7) and
`steering/evidence/results/analysis2.txt` (8 to 16). Gemma 4 31B, thinking off, unless stated.

**Established by the pre-set rules**

1. **The donor patch changes the answer exactly as rewriting the text does, at layers 1 to 27 of 60.** It follows
   the donor on 100% of report-half prompts there, 68% at layer 30, 0% from layer 40. The midterm plan steered at
   layer 38, where nothing at these tokens has any effect.
2. **The cheap readout agrees with real generation**, on 98 to 100% of prompts, including under edits.
3. **The patch holds on two reworded prompt templates** (100% at layers 1 to 28 and 1 to 22).
4. **The patch survives the model's reasoning.** With thinking on, 60 prompts: the choice follows the donor on 59 of
   60 at layer 13 and 57 of 60 at layer 26, and all 60 replies state the donor's number.
5. **The directions fitted from the extraction data do not shift the horizon** when added at these tokens. They do
   nothing at small strengths and push toward one option at larger ones.

**Found, but not established by a rule**

6. **The patch changes the horizon and does not push toward "far".** On low-return prompts patched so that far
   fits, far is chosen 6.2% of the time (n = 16), the same as after rewriting the text. On high-return prompts it
   goes to 89.2% (n = 74). This check had no pass/fail rule.
7. **From about layer 20 the last horizon token carries the horizon, and the centroid curve can set it.** At layer
   20, replacing that token's activation by the centroid for a target horizon follows the target on 87.4%. The
   per-prompt donor patch gives 86.3%, a text rewrite 90.4%, no edit 53.5%. It works for horizons left out when the
   curve was built (86.2%). These experiments were designed after seeing earlier results; each had its own rule
   written before its own data.
8. **Whether a curve is needed, rather than a straight line, is undecided.** Adding the difference of two centroids
   follows on 87.2%; a straight step of the same size along the centroids' fitted line, 81.7%. The gap is 5.5
   points (95% interval 2.9 to 8.1); the rule required 10. Random steps of that size give 51 to 57%.

**Limits**

9. **With thinking on, an edit at the last horizon token alone does nothing** (0 of 60 follow). The reasoning
   re-reads the number tokens. So finding 7 is a thinking-off result and was not tested with thinking on.
10. **No second model passes the entry condition.** Qwen3-8B and Qwen3-32B follow the horizon too weakly with
    thinking off (gaps of 49.9 and 39.7 points against the 50 required). What they show matches Gemma, as
    description only.
11. **Every scored claim rests on one model family, one prompt bank and 62 report-half prompts.**

## 5. What is on the branch, piece by piece

| Piece | Path under `steering/evidence/` | What it is | Notes for a merge decision |
|---|---|---|---|
| Plans | `PLAN.md`, `PLAN2.md` | Rules for experiments 1 to 7 and 8 to 16, with dated amendments | `PLAN2.md` grew by six rounds in one day and reads as a lab notebook. The commit order is the proof that rules came before data |
| Summaries | `RESULTS.md`, `RESULTS2.md` | Verdict tables, caveats, costs | The most useful files for a report writer |
| Shared helpers | `common.py` (96 lines) | Bank facts, the switch-point fit, bootstrap over pairs | Hard-codes the bank path `prompt_bank/data/t0_s0` and three run names |
| CPU experiments | `exp1_directions.py`, `exp2_noise_floor.py` | Fit candidate directions; measure noise in the switch point | Need the saved activations under `steering/activations/`, which git ignores. Not runnable from a fresh clone |
| GPU runner | `gpu_run.py` (984 lines) | Experiments 3 to 5, 7 to 12, 14 to 16: patches, centroid edits, controls, templates | One long script with many options, grown experiment by experiment. Imports the private name `_per_row` from `steer.edits`. Needs a GPU with about 80 GB |
| Thinking-on runner | `exp6_thinking_on.py` | Experiments 6 and 13: generation with a patch in place | About 1 to 2 hours on an H100 for 60 prompts |
| Scoring | `analyze_gpu.py`, `analyze2.py` (899 lines) | Read the result files, apply the rules, print every reported number | CPU only, and need only tracked files. `analyze2.py` takes about 2 minutes |
| Results | `results/` (31 MB, 92 tracked files) | Per-prompt readouts, generated replies, run metadata, run logs, scoring output | Replies include full reasoning text for the thinking-on runs. Centroids and fitted directions (`*.npz`) are git-ignored and not included |
| Logs | `steering/progress-20261127.md`, `-20261129.md` | What was done, decided, checked and left out | Follow the repository's existing convention |

Checks built into the runs: a self-patch must change nothing; replacing by a centroid must equal adding the
difference (both gates read 0.0000 in every run); a batch of one must match a padded batch; every run log ends with
its exit code; copied-back files were compared to the machine's by checksum.

Known weaknesses of the code: no unit tests; the scripts are research scripts, not library code; two near-tie
readouts changed sign between machines, so later experiments are scored against their own process's unedited
readout; some rule labels in `analysis2.txt` are for rules that were later found to be badly designed, and the
flaw is stated in `PLAN2.md` beside the original verdict, not edited away. One regression was found while writing
this file: `analyze_gpu.py` had stopped running because later experiments appended rows to a file it reads. It was
fixed in the same commit as this file and its output is unchanged. Nothing guards against that kind of breakage.

## 6. Options

| Option | What goes to `main` | For | Against |
|---|---|---|---|
| A. Nothing | Branch is pushed and left as a reference | `main` stays as it is; zero review work | Numbers cited in the final report would point at a side branch; others cannot build on the runner without checking it out |
| B. Documents only | `PLAN*.md`, `RESULTS*.md`, the two progress logs, this file | Small; the findings become citable | Breaks the repository rule that reported numbers must be regenerable from committed code |
| C. Everything, as it is | The whole branch (fast-forward) | Numbers, code and raw data stay together; nothing existing changes, so nothing can break | 31 MB of results and 2,400 untested lines land on `main`; `gpu_run.py` is not something to maintain |
| D. Everything, plus a clean-up later | As C now; afterwards move the donor patch and the centroid edit into `steer/` with tests | As C, and the two edits others are most likely to reuse become proper code | The clean-up is real work before the deadline, and is only worth it if the team adopts the method |

## 7. Recommendation (the author's; this is the part to argue with)

**Option C if the team adopts thinking-off Gemma with the donor patch as the steering comparison for the final
report; option A otherwise.** Reasons:

- The decision that matters is the research one, not the git one. If the report cites these numbers, the code and
  data that produce them should be on `main` with them. If it does not, nothing here needs to be there.
- The merge cannot break anything: all files are new and under one directory.
- Option D's clean-up should wait until someone needs to reuse the edits. Until then it is cost without a user.

Before any merge, two things should happen: a teammate (or their agent) reruns the scoring and confirms the tables
(section 8), and the team agrees that reasoning text from model replies may sit in the repository.

## 8. For a reviewing agent

To check this document against the files, from the repository root with the branch checked out:

```
git log --oneline origin/main..completion-plan-evidence        # the commits; rules precede results
git diff --stat origin/main...completion-plan-evidence | tail -1
cd steering && uv sync                                         # or use the existing .venv
.venv/bin/python evidence/analyze_gpu.py > /tmp/a1.txt         # experiments 3 to 7, a few seconds
diff /tmp/a1.txt evidence/results/analysis_all.txt             # should be empty
.venv/bin/python evidence/analyze2.py   > /tmp/a2.txt          # experiments 8 to 16, about 2 minutes
diff /tmp/a2.txt evidence/results/analysis2.txt                # should be empty
```

Both diffs were empty when this file was written (2026-11-29). The scoring needs no GPU and no file outside git.
Experiments 1 and 2 (`exp1_directions.py`, `exp2_noise_floor.py`) cannot be rerun from a clone: they read saved
activations that git ignores.

Useful things to report back:

1. Do the numbers in section 4 match `analysis_all.txt` and `analysis2.txt`? Quote any that do not.
2. For each experiment in `PLAN.md` and `PLAN2.md`, does `git log` show the rule committed before the result files?
3. Does any conclusion in `RESULTS.md` or `RESULTS2.md` go beyond its rule's verdict? Finding 7 and the
   "horizon change, not a push" reading are the ones most worth attacking.
4. Read a sample of `evidence/results/think60_L26/replies.jsonl` by hand. Do the replies support limit 9?
5. Does this work overlap or disagree with other branches, in particular `origin/jared` (Qwen3-8B, thinking on)
   and `origin/within-regime-caa`?
6. Which option in section 6 would you choose, and what would have to be true for you to choose differently?

Do not push, merge, or edit files under `evaluation/`, `evaluation_design/` or `jared/` as part of a review.

## 9. Where to read more

- Rules and amendments: `steering/evidence/PLAN.md`, `steering/evidence/PLAN2.md`.
- Verdicts and caveats: `steering/evidence/RESULTS.md`, `steering/evidence/RESULTS2.md`.
- Day-by-day record, including mistakes: `steering/progress-20261127.md`, `steering/progress-20261129.md`.
