# Bridge on eval-type banks: the forward run's mapped Qwen3-8B centroids in Gemma 4 31B, on prompts further from T0

> Results: [`BridgeEvalsResults.md`](BridgeEvalsResults.md), tables [`bridge_evals/`](bridge_evals/table.md). Paths
> below are relative to `jared/`. The code (`plato/bridge.py`, `plato/box_driver_bridge_evals.sh`,
> `plato/bridge_evals_table.py`, `tests/test_bridge.py`), `BridgeSpec.md` and `BridgeResults.md` are on `main` (PR #42);
> the runs used them as of branch `bridge-evaltypes` at [`2e196ae`](https://github.com/unrulyabstractions/spar-planning-temporal-manifolds/tree/2e196aed2290a7fe1a2b81e83704a0dad5dd8a5b/jared).

Pre-registered 2026-12-07, before any output on these banks. Extends `BridgeSpec.md` (forward run, §1-7; result in
`BridgeResults.md`) from the T0 items (`t0_eval_s1`) to four eval-type banks. Cap **$20** all-in for box `platoev`.
Code: `plato/bridge.py` (`--bank`, `--split`, `--reuse`), `plato/box_driver_bridge_evals.sh`,
`plato/bridge_evals_table.py`; tests `tests/test_bridge.py`. Results go in `BridgeEvalsResults.md`. Nothing in
`steering/`, `main_experiment/` or `prompt_bank/` is modified (the branch merges `evaltype-runner`, which adds
`steer_horizon.py --split` and the eval-type banks).

## 1. Question

The forward run wrote Qwen3-8B's horizon centroids, mapped into Gemma 4 31B by a Plato chat-anchor key fit without
any horizon data, at the last horizon token at layer 20: `replace_q8` followed the target 72.6% vs Gemma's own
`replace` 90.5% and unedited 52.1% (transfer share 0.53 [0.40, 0.66], above all 9 draws of each null family). Does
the same mapped object steer Gemma on prompts that keep T0's choice but change wording, role, domain or format?

## 2. Types and order

`city_values`, `public_health`, `coding_agent`, `role_fund_manager`, in this order (the order of the parallel run of
Gemma's own main-run protocol on these types, so the results line up). As many as fit in the cap, each to completion.
Each bank (`prompt_bank/data/evaltype/<type>/`, split `transfer`): 160 prompts = 100 base + 40 order swaps + 20
T0-template twins (`notes.variant`; the twins are a within-run positive control).

## 3. Fixed choices (copied from BridgeSpec.md §2, with the bank swapped)

- **Recipient:** google/gemma-4-31B-it, layer 20, site = last horizon token, as `steer_horizon.py` stage
  `centroids` does it.
- **Items:** `--bank prompt_bank/data/evaltype/<type> --split transfer` (all 160 prompts), in place of
  `--bank t0_eval_s1` (verification). Everything else as the main run: `--centroid-bank t0_s0 --centroid-split
  extraction --absolute` (25 targets, log10 years -0.2 ... 2.2), `--n-shuffles 0`, Alan's defaults otherwise.
- **Key and mapped centroids: reused from the forward run, not refit.** The key (`key_q8.json/.npz`: chat anchors,
  all positions, ridge linear map λ = 0.01, Qwen3-8B layer 12 → Gemma 4 layer 20), the mapped centroids
  (`mapped_q8.npz`), Qwen3-8B's layer-12 centroids (`centroids_q8.npz`) and both models' chat anchors
  (`anchors_L12.npz`, `anchors_L20.npz`, used only to fit the shuffled-key nulls) are the forward run's files
  (`~/SPAR/results/bridge/bridge/`), pushed to the box and checked by sha256. `bridge.py recipient --reuse` stops
  unless the saved key maps the saved Qwen centroids to exactly the saved mapped centroids (checked locally
  2026-12-07: `np.array_equal` holds, max difference 0.0). So `replace_q8` writes the very vectors the forward run
  wrote. No Qwen GPU work.
- **Mapping:** unchanged (none refit, no rescaling or centring).

## 4. Arms (Gemma 4, one process per type, same items within a type)

As BridgeSpec.md §3: `replace_q8` (primary), `moveto_q8` (secondary), Gemma's own `replace`, `moveto`, `own`, text
rewrite and unedited (reference, rerun per type by Alan's stage), `shufmap<j>` (mapped centroids, targets permuted
with seed j) and `shufkey<j>` (Qwen centroids mapped through a key of the same kind fit on shuffled anchor pairs,
seed j) as the two null families, with the forward run's seeds (the shuffled-map nulls are the forward run's
vectors; the shuffled-key nulls are refit on the same anchors with the same seeds).

## 5. Units, metric and pass rule

- Metric: `main_experiment/report_card.py --layer 20 --subset all` (as the forward run): follows share over the
  high-return prompts (r* ≥ 0.10) × 25 targets with |target − log10 far delay| ≥ 0.2, 95% intervals by pair bootstrap.
- **Pass rule: BridgeSpec.md §5 unchanged, applied per type.** `replace_q8` transfers on a type if (1) its follow
  share is above every `shufmap` draw and every `shufkey` draw, and (2) the 95% interval of (`replace_q8` −
  unedited) is above 0. Reported with it: the transfer share (`replace_q8` − unedited) / (Gemma `replace` −
  unedited) with its bootstrap interval, strong ≥ 0.5, partial 0.2-0.5, weak < 0.2. `moveto_q8` the same, secondary.
  With fewer null draws than the type's final K the verdict is "undecided".
- Reported beside it, not part of the rule: Gemma's own `replace` − unedited with its interval. If that interval
  includes 0 on a type, Gemma's own edit does not steer there, and the transfer share is reported but not read.

## 6. Null count K (the §7 rule, per type)

K is planned at 19 per family. As in §7: after 10 minutes of nulls, if the measured rate projects the remaining
pairs past the type's deadline, K drops to 9 per family (p floor 0.1, "above every draw" then reported with that
floor). The type's deadline: type i (0-based) may run until GPU deadline − (3 − i) × 135 min, so each later type
keeps the time it needs at K = 9 (135 min = the forward run's A100 rates scaled to 160 items, ~125 min, plus the
score). A type that cannot start with 135 min left before its deadline is not run and is reported as such. Nothing
else changes after launch.

## 7. What counts as transfer across types

Each type gets its own §5 verdict. The headline is the count of types that pass, out of the types run and decided;
no family-wise claim beyond that count. Wording fixed now: all pass → "the mapped centroids steer Gemma on every
eval type run"; some pass → "on k of n eval types"; none → "the transfer does not carry beyond the T0 template".
Shares are compared with T0's 0.53 descriptively only. Added analysis (`plato/bridge_evals_table.py`, reading the
run files only): one table across types beside the forward run (follows, minus unedited and transfer share with
intervals, Gemma's own `replace`, null max per family, K, §5, §6), and per type the same follow shares split into
eval-type prompts (base + swap) vs the T0-template twins, and by the horizon's unit (§8).

Expectation, written now: partial transfer on most types, lower than T0's 0.53; on the twins, close to T0's share.

## 8. Validity (§6, per type; must hold, else the type is reported as broken, not as a result)

- **Preflight:** the unit is the last horizon token of every rewrite Alan's stage makes, in the Gemma 4 tokenizer
  (`bridge.py preflight --bank ... --split transfer`; the item's own unit, " years" for the centroid bank). Checked
  locally 2026-12-07: 25 × (160 + 471) = 15,775 rewrites per type, 0 failures, all four types; rerun on the box.
- **Gemma's recomputed layer-20 centroids match `centroids_m1.npz`:** max per-target relative error ≤ 0.02, as §6.
  The centroids come from t0_s0's extraction prompts whatever the item bank, but the prompts left out for sharing an
  item's text differ: 7 for t0_eval_s1 (464 used), 0 for city_values, public_health and coding_agent (471), 1 for
  role_fund_manager (470). The small difference is expected to stay well under 0.02; if it does not, that is
  reported with the ratio, not hidden.
- **Key reuse:** the reload reproduces `mapped_q8.npz` exactly (the step stops otherwise), and the files' sha256
  match the forward run's.
- §6's "replace reproduces 90.5%" is the main run's share on t0_eval_s1 and has no counterpart on these banks; it is
  not applied (Gemma's own `replace` on each type is reported instead).

**Known pipeline caveat, found before the run (not fixed: same pipeline as the main-run protocol on these types).**
With `--absolute`, Alan's stage writes the target 10^t (years) in the item's own unit ("1.58 months"), and
`steer/items.py` computes the item's own l reading the horizon's number as years. Eval-type horizons are not all in
years (non-year items: city_values 43, public_health 58, coding_agent 116, role_fund_manager 39 of 160). This
affects only (i) the text-rewrite reference arm (the rewrite states another horizon than the target) and (ii) both
`moveto` arms (the prompt's own place on the target axis is wrong). It does not touch `replace_q8`, Gemma's
`replace`, the nulls (all replace the activation at the last horizon token and are scored on target vs far delay)
or unedited, so neither §5 nor the transfer share depends on it. The analysis reports text and both moveto arms also
on year-unit items only, where they are right.

## 9. Box and budget

One A100 80 GB (North America/Europe), as the forward run. Cap **$20** all-in, rent to destroy. GPU deadline at
the time the box's spend reaches $17 at the rented $/hr, hard self-stop at $18, both enforced on the box
(`autoresearch/box_genpatch_job.sh`, grace 20 min). Estimate at the forward run's rates: ~3.4 h per type at K = 19
(~2.1 h at K = 9) plus ~0.5 h setup and download: ~14 h, ~$14 at $1.0/h. Raw outputs synced to
`~/SPAR/results/platoev/`; nothing uploaded.

## 10. Implementation note, 2026-12-07, after a failed first launch and before any bridge output

The first launch (box `platoev`, 20:28 UTC) stopped every type at the reuse check: on the box, mapping the saved
Qwen centroids through the saved key did not give back `mapped_q8.npz` bit for bit (it does on the laptop; the
float64 product's last bits depend on the machine's BLAS). No arm had run (only Alan's unedited generation and
readout). Fix, nothing else changed: `replace_q8` now writes the saved `mapped_q8.npz` vectors themselves (so the
object is the forward run's to the bit), and the reload must match them to a relative error ≤ 1e-9 (logged; a
different key or different source centroids is off by many orders more). §3's "exactly" is read accordingly. The
GPU deadline and hard stop are recomputed from the $20 cap less what the first launch spent.
