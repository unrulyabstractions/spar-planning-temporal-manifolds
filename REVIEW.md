# Repository review (2026-12-18, after the reorg)

Two independent reviews of this repository, read as a Demo Day judge would: cold, from the poster's link, in 10 to 30
minutes. Each reviewer was a fresh Claude agent with the same brief and no opinions from us. The second one ran after
the README fixes in commit `0e16602` and had not seen the first review. Neither ran a model.

## Scores (1-10)

| Dimension | Before `0e16602` | After |
|---|---|---|
| First impression / README | 8 | 8 |
| Organization and navigability | 6 | 7 |
| Claims traceable to evidence | 8 | 9 |
| Reproducibility | 6 | 8 |
| Main-experiment code quality | 6 | 6 |
| Overall | 7 | 8 |

The second reviewer traced five README numbers to the committed report cards. It also reran the scoring step from
the README on the published data and got a card identical to `experiments/main_experiment/reports/main_20261204.md`.

## Fixed in `0e16602`

- `experiments/main_experiment/README.md` still described the folder as unstarted prep work; it now describes the
  finished run, with the scoring commands.
- The pre-registration is cited as such, with its freeze commit (`6e094ab`), instead of as a "draft".
- The README now has a Reproduce section and gives the sample size behind the headline numbers.
- The README no longer claims that every folder has a README.

## Still to fix

1. **The final report cites repository paths in the pre-reorg layout.** About 20 paths in
   `report/final_report/latex/report.tex` (§ on the rules, data availability, the exploratory and eval-type sections)
   name folders at the top level. They are plain text, not links, so nothing breaks when clicked, but a reader looking
   one up has to add a prefix:

   | Cited as | Now at |
   |---|---|
   | `main_experiment/`, `steering/`, `prompt_bank/` | `experiments/main_experiment/`, `experiments/steering/`, `experiments/prompt_bank/` |
   | `jared/`, `alan/`, `phrasing_study/`, `relevance_aware_decoder/` | `exploratory/jared/`, `exploratory/alan/`, `exploratory/phrasing_study/`, `exploratory/relevance_aware_decoder/` |

   Fix: add this table to the README, or update the paths in `report.tex` and rebuild the PDF.
2. **The report never gives the repository's URL.** Its 24 links all go to outside sources. A reader with only the PDF
   cannot find the code. Fix: add the GitHub URL to the data-availability paragraph.
3. **Rerunning the model is only pointed to.** The run command lives in §0 of `RULES_DRAFT.md`, while
   `experiments/steering/README.md` documents a different pipeline (extract, fit, bundle, thinking on). Fix: give the
   main run's `steer_horizon.py` command in `experiments/main_experiment/README.md`, and mark `steer_horizon_think.py`
   and `fit_site_directions.py` as side paths.
4. **The steering tests need the uv environment.** In a plain environment `pytest tests` in `experiments/steering/`
   stops at `No module named 'pbank'`. Fix: state `uv sync --extra dev && uv run pytest tests` in its README.
   `tests/test_upload.py::test_gcs_upload_with_rclone_into_a_local_remote` also fails locally, before and after the
   reorg.
5. **Dead image links in `exploratory/jared/`.** 22 of the 29 relative links in its Markdown files do not resolve:
   16 point to `../../results/horizon/...`, a folder that was never committed (for example in `13_evidence.md`), and 6
   to a `figures/` folder that does not exist (`pipeline/s2_steering/docs/09_causal_tests_explained.md`). They were
   broken on GitHub before the reorg too. Fix: a
   note in `exploratory/jared/00_README.md` that the figures are not in the repository, or remove the links. That
   folder also has both `00_README.md` and `README.md`.
6. **Navigability clutter.** Eleven dated `progress-*.md` logs sit in `experiments/steering/` next to the code, and
   `steer_horizon.py` is a 932-line script. Sixteen subfolders have no README (for example `report/final_report/`,
   `experiments/main_experiment/reports/`). Fix: move the logs into a `history/` subfolder, and split
   `steer_horizon.py` into stages over time.
7. **The pre-registration cites two check notes that are not in the repository** (`bank-check-t0_eval_s1.md`,
   `runner-review-pr29.md`). Fix: add them, or say where they are.
8. **Some test suites fail on `main` and on this branch alike:** `exploratory/alan/tests` (9 errors),
   `exploratory/multiturn_planning/tests` (1), `exploratory/phrasing_study/tests` (2),
   `exploratory/relevance_aware_decoder/tests` (3) and `report/final_figs` (2 failed). Not investigated.

## Merge check for the reorg

The reorg fast-forwards from `main`. Every test suite gives the same result before and after the move: 290 passed in
`experiments/evaluation`, 27 in `experiments/main_experiment`, 74 in `experiments/prompt_bank`, and 165 in
`experiments/steering` (with the prompt bank on the path). Branches that still add files under the old top-level
folders will need those files moved when they are merged or rebased.
