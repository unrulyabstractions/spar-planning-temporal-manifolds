# Sample size and cost for the main run (from gpu_nothink, experiment 9a, layer 20)

Today: 31 high-return report-half pairs; 65 of 100 pairs in Alan's bank are high-return (r* >= 0.1), so a fresh bank of P pairs gives about 0.65 P high-return pairs; low-return pairs (r* < 0.07) in one half: 14. Draws: 2000 per n. Values in points of 'follows' unless noted.

## moveto - size-matched line (H2, curve vs line)

Estimate today: +5.5

| high-return pairs scored | prompts to generate | half-width | P(lo > 0) | P(lo > 2) | P(lo > 3) | P(lo > 5) |
|---|---|---|---|---|---|---|
| 31 | 96 | +-2.5 | 99% | 79% | 50% | 6% |
| 60 | 186 | +-1.8 | 100% | 96% | 77% | 8% |
| 100 | 308 | +-1.4 | 100% | 100% | 93% | 10% |
| 150 | 462 | +-1.2 | 100% | 100% | 99% | 13% |
| 250 | 770 | +-0.9 | 100% | 100% | 100% | 18% |

## replace - fitted line (H2, replacement form)

Estimate today: +7.2

| high-return pairs scored | prompts to generate | half-width | P(lo > 0) | P(lo > 2) | P(lo > 3) | P(lo > 5) |
|---|---|---|---|---|---|---|
| 31 | 96 | +-3.3 | 99% | 88% | 72% | 27% |
| 60 | 186 | +-2.3 | 100% | 99% | 96% | 49% |
| 100 | 308 | +-1.7 | 100% | 100% | 100% | 72% |
| 150 | 462 | +-1.5 | 100% | 100% | 100% | 85% |
| 250 | 770 | +-1.2 | 100% | 100% | 100% | 97% |

## replace - per-prompt patch (non-inferiority)

Estimate today: +0.8

| high-return pairs scored | prompts to generate | half-width | P(lo > -5) | P(lo > -3) | P(lo > -2) | P(lo > 0) |
|---|---|---|---|---|---|---|
| 31 | 96 | +-1.0 | 100% | 100% | 100% | 40% |
| 60 | 186 | +-0.7 | 100% | 100% | 100% | 66% |
| 100 | 308 | +-0.5 | 100% | 100% | 100% | 88% |
| 150 | 462 | +-0.4 | 100% | 100% | 100% | 96% |
| 250 | 770 | +-0.3 | 100% | 100% | 100% | 100% |

## replace - no edit (does it steer at all)

Estimate today: +33.6

| high-return pairs scored | prompts to generate | half-width | P(lo > 0) | P(lo > 2) | P(lo > 3) | P(lo > 5) |
|---|---|---|---|---|---|---|
| 31 | 96 | +-9.4 | 100% | 100% | 100% | 100% |
| 60 | 186 | +-6.5 | 100% | 100% | 100% | 100% |
| 100 | 308 | +-5.1 | 100% | 100% | 100% | 100% |
| 150 | 462 | +-4.1 | 100% | 100% | 100% | 100% |
| 250 | 770 | +-3.2 | 100% | 100% | 100% | 100% |

## replace follows share

Estimate today: +87.1

| high-return pairs scored | prompts to generate | half-width | P(lo > 0) | P(lo > 2) | P(lo > 3) | P(lo > 5) |
|---|---|---|---|---|---|---|
| 31 | 96 | +-5.3 | 100% | 100% | 100% | 100% |
| 60 | 186 | +-3.7 | 100% | 100% | 100% | 100% |
| 100 | 308 | +-3.0 | 100% | 100% | 100% | 100% |
| 150 | 462 | +-2.4 | 100% | 100% | 100% | 100% |
| 250 | 770 | +-1.9 | 100% | 100% | 100% | 100% |

## low-return far share, replace - text (push check)

Estimate today: +3.3

| high-return pairs scored | prompts to generate | half-width | P(hi < 5) | P(hi < 10) | P(hi < 15) | P(hi < 20) |
|---|---|---|---|---|---|---|
| 31 | 96 | +-4.6 | 11% | 81% | 100% | 100% |
| 60 | 186 | +-3.1 | 19% | 99% | 100% | 100% |
| 100 | 308 | +-2.5 | 26% | 100% | 100% | 100% |
| 150 | 462 | +-2.0 | 38% | 100% | 100% | 100% |
| 250 | 770 | +-1.5 | 57% | 100% | 100% | 100% |

## Cost (thinking off, one H100)

Passes per prompt with 25 targets; 42 passes/s; $1.735/h; plus about 0.5 h per launch for weights download and load (Alan's setup logs), not included below.

| design | passes per prompt | 200 prompts | 400 prompts | 600 prompts |
|---|---|---|---|---|
| A. headline arms only (replace, moveto, own, text, line, fitted line; no nulls) | 150 | 0.2 h, $0.3 | 0.4 h, $0.7 | 0.6 h, $1.0 |
| B. A + K = 19 random + 19 shuffled curves | 1100 | 1.5 h, $2.5 | 2.9 h, $5.0 | 4.4 h, $7.6 |
| C. A + K = 99 random + 99 shuffled curves | 5100 | 6.7 h, $11.7 | 13.5 h, $23.4 | 20.2 h, $35.1 |
| D. B + all-token donor patch at 10 layers (positive-control profile) | 1110 | 1.5 h, $2.5 | 2.9 h, $5.1 | 4.4 h, $7.6 |

Readout passes only; the centroids (25 targets x ~100 fitting prompts, one capture each) add ~2,500 passes (~1 min). Thinking-on confirmation is generation, not a readout: Alan's 60-prompt runs took about 1-2 h each.
