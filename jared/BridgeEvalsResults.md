# Bridge on eval-type banks: results

> **What is on `main`:** this write-up, [`BridgeEvalsSpec.md`](BridgeEvalsSpec.md) and the run's summary tables,
> [`bridge_evals/table.md`](bridge_evals/table.md) and `bridge_evals/table.json` (copies of the `table.md`/`table.json`
> named below). The code (`plato/`, `tests/test_bridge.py`), the forward run's `BridgeSpec.md` and `BridgeResults.md`
> and the Plato key are not on `main`: paths below are relative to `jared/` on branch `bridge-evaltypes` at
> [`2e196ae`](https://github.com/unrulyabstractions/spar-planning-temporal-manifolds/tree/2e196aed2290a7fe1a2b81e83704a0dad5dd8a5b/jared).
> `table.md` labels every transfer share by its size; for public_health §5 says the share is not read (below).
> The unit caveat at the end was fixed after these runs, on branch `fix-horizon-units` (`dd05310`).

Spec: `BridgeEvalsSpec.md` (pre-registered 2026-12-07, before any output on these banks; §10 is an implementation
fix after a failed first launch, before any bridge arm ran). Code: `plato/bridge.py` (`--bank`, `--split`,
`--reuse`), `plato/box_driver_bridge_evals.sh`, `plato/bridge_evals_table.py`; tests `tests/test_bridge.py`.

**Data:** `~/SPAR/results/platoev/bridge_evals/` (one folder per type: card, `bridge_result.json`, readouts;
`table.md`/`table.json` from `bridge_evals_table.py`; `log.txt`). The failed first launch is in
`bridge_evals_try1/`. Box `platoev`, A100-SXM4 80 GB (US) at $1.295/h: 20:10-21:08 UTC 2026-12-07 (first launch,
self-stopped), resumed 21:31, destroyed 09:23 UTC 2026-12-08. 12.8 GPU-hours, **~$16.6 of the $20 cap**.

## Result: `replace_q8` transfers on 3 of 4 eval types (§5, K = 19 per family, p = 0.05 each)

| items | `replace_q8` follows | minus unedited (pts) | transfer share | Gemma `replace` | Gemma `replace` minus unedited (pts) | unedited | null max (map / key) | K | §5 | §6 valid |
|---|---|---|---|---|---|---|---|---|---|---|
| T0 (`t0_eval_s1`, forward run) | 72.6% [66.6, 78.3] | +20.6 [+14.3, +27.0] | 0.53 [0.40, 0.66] (strong) | 90.5% [86.8, 93.6] | +38.5 [+33.2, +43.7] | 52.1% | 58.3% / 53.8% | 9 | **pass** | yes |
| city_values | 93.6% [91.1, 95.9] | +22.9 [+16.6, +29.7] | 0.80 [0.70, 0.88] (strong) | 99.3% [98.8, 99.7] | +28.6 [+22.0, +35.4] | 70.7% | 81.8% / 74.0% | 19 | **pass** | yes |
| public_health | 70.8% [61.8, 79.1] | +6.0 [-2.0, +14.3] | 0.71 [-0.64, 1.10] (not read) | 73.2% [64.5, 81.6] | +8.5 [+0.7, +16.8] | 64.8% | 69.0% / 76.0% | 19 | **fail** | yes |
| coding_agent | 96.3% [95.1, 97.4] | +43.0 [+35.2, +51.4] | 0.96 [0.94, 0.98] (strong) | 98.1% [97.1, 98.9] | +44.8 [+36.8, +53.3] | 53.3% | 95.5% / 75.4% | 19 | **pass** | yes |
| role_fund_manager | 71.7% [64.7, 78.0] | +11.9 [+4.8, +19.6] | 0.63 [0.35, 0.82] (strong) | 78.5% [72.5, 84.0] | +18.8 [+12.4, +26.0] | 59.8% | 68.2% / 66.4% | 19 | **pass** | yes |

Follows over high-return prompts (r* ≥ 0.10) × 25 targets with |target − log10 far delay| ≥ 0.2; 95% pair-bootstrap
intervals. All four types ran to completion with K = 19 (the §6 rate check kept 19 each time). Wording fixed in §7:
**"the mapped centroids steer Gemma on 3 of 4 eval types."**

- **public_health fails** both parts of §5: below the shuffled-key null max (70.8% vs 76.0%) and the interval of
  (`replace_q8` − unedited) includes 0. Gemma's own `replace` barely steers there either (+8.5 [+0.7, +16.8] pts,
  73.2%), so the transfer share has a near-zero denominator and is not read (§5). This type is a failure of the
  edit itself on these prompts, not specifically of the bridge.
- `moveto_q8` (secondary) fails on every type (shares 0.00, 0.16, 0.06, −0.02), as on T0 (0.11); but see the unit
  caveat below, which breaks both moveto arms on non-year items.

## Validity (§8): all hold on every type

- Preflight in the Gemma 4 tokenizer: 15,775 rewrites per type (25 × (160 items + 471 centroid prompts)), 0 failures.
- Gemma's recomputed layer-20 centroids vs the main run's `centroids_m1.npz`: max relative error 0.00025 (city_values,
  public_health, coding_agent) and 0.0003 (role_fund_manager), threshold 0.02 (471/470 centroid prompts here vs 464).
- Key reuse: the forward run's files passed the sha256 check; reloading the key gives `mapped_q8.npz` back to a relative
  error of 1.3e-16 (not bit for bit on the box: §10). `replace_q8` wrote the saved vectors themselves.
- §6's "reproduces 90.5%" has no counterpart on these banks (not applied).

## Added analysis (not part of the rule)

**Twins vs eval-type prompts.** The T0-template twins (12-20 high-return prompts per type, so wide intervals) are the
within-run positive control:

| type | `replace_q8` base + swap / twins | Gemma `replace` base + swap / twins | unedited base + swap / twins |
|---|---|---|---|
| city_values | 93.7% / 92.8% | 99.4% / 98.6% | 69.3% / 81.8% |
| public_health | 67.9% / 90.6% | 70.2% / 94.6% | 62.3% / 82.0% |
| coding_agent | 96.2% / 97.7% | 98.3% / 97.0% | 52.9% / 56.7% |
| role_fund_manager | 70.6% / 79.4% | 76.5% / 93.4% | 59.5% / 62.0% |

On public_health the twins steer (Gemma `replace` 94.6%, `replace_q8` 90.6%) while the eval-type prompts do not
(70.2%, 67.9%): the failure comes from the public-health wording, not from the run. Full per-subset rows, with
transfer shares and intervals, are in `table.md`.

**Direction split: read the pooled share with care.** "Follows" pools pairs where the target makes the far option
fit (the answer should become far) and pairs where it makes it miss (should become near). On the eval types the
first kind dominates (coding_agent: 3,585 vs 166 pairs, because its far delays are weeks to months), so an edit
that pushes toward "far" for every target scores high. Per side, and their mean ("balanced"), with the largest
balanced share among the 19 draws of each null family:

| items | pairs (far fits / misses) | `replace_q8` far fits / misses | balanced | Gemma `replace` far fits / misses | balanced | unedited far fits / misses | null max balanced (map / key) |
|---|---|---|---|---|---|---|---|
| T0 (forward run) | 1630 / 1338 | 87.5% / 54.5% | 71.0% [65.2, 76.9] | 87.0% / 94.8% | 90.9% [87.5, 93.8] | 51.2% / 53.1% | 56.7% / 53.7% |
| city_values | 1977 / 551 | 99.3% / 73.1% | 86.2% [80.0, 91.6] | 99.5% / 98.5% | 99.0% [98.3, 99.5] | 71.6% / 67.7% | 70.3% / 71.4% |
| public_health | 1963 / 242 | 70.8% / 70.7% | 70.7% [61.3, 78.7] | 71.4% / 88.0% | 79.7% [73.4, 85.2] | 62.5% / 83.1% | 64.0% / 73.2% |
| coding_agent | 3585 / 166 | 99.6% / 26.5% | 63.0% [58.9, 67.3] | 99.5% / 68.7% | 84.1% [78.5, 89.1] | 52.0% / 81.9% | 56.5% / 73.1% |
| role_fund_manager | 1832 / 567 | 70.7% / 74.6% | 72.7% [67.1, 78.1] | 72.8% / 97.2% | 85.0% [80.5, 88.8] | 54.9% / 75.7% | 67.8% / 65.4% |

- **coding_agent's pass is mostly a push toward "far".** `replace_q8` follows 99.6% where far fits but only 26.5%
  where it should turn near (unedited 81.9%: the edit makes those worse). Balanced, it is 63.0%, below the largest
  shuffled-key null (73.1%). The shuffled-map nulls reach 95.5% pooled for the same reason. The §5 verdict stands as
  pre-registered (pass), but it should be reported with this split. On T0 `replace_q8` also leans far (87.5% /
  54.5%); there the pairs are balanced, so the pooled share was not inflated.
- **city_values** passes on the balanced reading too (86.2% vs null max 71.4%). **role_fund_manager** is marginal
  balanced (72.7% vs 67.8%).
- Exploratory, not tested: the mapped Qwen centroids carry "far" more reliably than "near" into Gemma, more on
  prompts whose options are short.

**Unit caveat, confirmed (§8).** Alan's stage writes absolute targets in the item's own unit and reads the item's
horizon number as years. On non-year items the text rewrite follows far less than on year items (city_values 62.2%
vs 99.8%; coding_agent 70.6% vs 97.3%), and both moveto arms sit at the unedited level (city_values `moveto_q8`
51.1% = unedited 51.1%). On year-unit items Gemma's `moveto` and the text rewrite are 97-99% on city_values and
coding_agent, as on T0. `replace_q8`, Gemma's `replace`, the nulls and unedited don't depend on it. The parallel run
of Gemma's own protocol on these types uses the same code and has the same issue for its text and moveto arms.

## Deviations from the forward run

- Items: eval-type banks, split `transfer`, 160 prompts each (forward run: t0_eval_s1 verification, 200).
- Key, mapped centroids and anchors reused, not refit (sha256-checked); no Qwen run. `replace_q8` writes the saved
  vectors; the reload matched to 1.3e-16 relative, not bit for bit (§10).
- K = 19 per family on every type (the forward run dropped to 9). Type i could run until GPU deadline − (3 − i) ×
  135 min (§6); no type hit its deadline.
- Gemma's centroids use 471 (470) t0_s0 prompts instead of 464 (the left-out set depends on the items); they still
  match m1 to 0.0003.
- First launch lost ~1 h of box time ($1.24): the bit-exact reload check failed on the box for all four types before
  any arm ran; fixed as in §10 and relaunched on the same box.
