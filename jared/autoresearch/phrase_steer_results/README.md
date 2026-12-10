# Phrase push: pre-registered run (2026-12-09)

Run of `jared/EvalsPreregPhraseSteer.md` with `box_phrase_steer.sh` (code fixed in the previous commit). Files:
`analysis.md` (table below) and `analysis.json` (every number, including the null draws). Raw traces stay on the box
and in `~/SPAR/results/phrase/`.

## Verdict

H1, H2 and H3 all fail. The discovery effect (+2.25 on implied-horizon items) does not replicate: on 60 pairs the push
beats the mean of its 9 nulls by +0.25 [-0.39, +0.88] in odd y (permutation-interval p 0.25; rank p 0.40).

| hypothesis | items (pairs) | push odd y | nulls' mean odd y | PI p (used) | rank p | push - mean null | pass |
|---|---|---|---|---|---|---|---|
| H1 implied | 120 (60) | +0.65 [+0.08, +1.22] | +0.40 | 0.250 (0.250) | 0.40 | +0.25 [-0.39, +0.88] | fail |
| H2 explicit | 111 (56) | -0.32 [-0.99, +0.40] | +0.02 | 1.000 (1.000) | 1.00 | -0.34 [-0.97, +0.35] | fail |
| H3 vague | 146 (74) | +0.14 [-0.37, +0.68] | +0.02 | 0.821 (1.000) | 0.80 | +0.12 [-0.41, +0.66] | fail |

H1 - H2 (push - mean null), paired by item: +0.77 [-0.27, +1.83], 95 items. `analysis.md` also has the natural/forced
splits and the nulls' individual values.

## Deviations from the pre-registration

- Fewer items than the 152 in each bank: a pair needs a readable baseline in both orders, which leaves 60 (H1), 56 (H2)
  and 74 (H3) pairs (120 / 111 / 146 items).
- Generation batches of up to 56 traces (`MAX_BATCH`), where rounds 1-5 ran 48.
- Items dropped by the analysis: `v094-near-first` (H2), `v031-near-first` and `v094-near-first` (H3); see `analysis.md`.
- Box `phrase`, one A100, 13.9 h, about $17.
