# Figure style (report, poster, talk)

Jared's spec, 2026-12-08. `figstyle/__init__.py` implements it for matplotlib: call `figstyle.use()` before drawing,
`figstyle.save(fig, path)` to export. `main_experiment/explainer/make_figs.py` is the worked example.

## Fonts

- Text: **Inter**. Code and tokens: **JetBrains Mono**. Both are under the SIL Open Font Licence; the static TTFs are
  vendored in `fonts/` and registered by `use()`, so no install is needed. (Arch's `inter-font` ships only a `.ttc`
  and a variable font, and matplotlib reads only the Regular face from either, so bold would not render.)
- Base size 8.5 pt; ticks and legend 8 pt; small annotations 7.5 pt; axis labels bold.
- Figures are drawn at the size they print at: **6.5 in wide** for the main text, **5.5 in** for the appendix. Font
  sizes are real sizes on paper, so never scale a figure in LaTeX (`\includegraphics` without `width=`).

## Colours (3 main hues + greys)

| Role | Hex |
|---|---|
| Main method (replace / move-to / leave-one-out) | indigo `#4a2ac5` |
| Fitted line (main competitor) | red `#e64b4b` (size-matched line: same red, dashed bar, hollow marker) |
| Text rewrite (ceiling) | dark green `#265f0e` |
| Per-prompt patch | light green `#8fc45e` |
| CAA / probe, only where they show up | muted violet `#9a6fb0` |
| No edit | grey `#6e7781` |
| Nulls | light grey `#b9c0c8` |
| Text and axes | `#0d1117` |
| Secondary text | `#3b4450` |
| Gridlines | `#d5dae0` |
| Background | white |

The five series colours were checked against each other for colour blindness (the red and green are tuned for that).

**Horizon ramp** (anything coloured by horizon size, short → long), lightening steadily so it survives greyscale:
`#24135f → #4a2ac5 → #2f6fc0 → #00a4ac → #5cbf6a → #c9df5a → #f5ec8a`.

## Marks and axes

- Data lines 2.2 pt (main method 10% thicker, 2.42 pt); intervals 2.5 pt with round caps.
- Point estimates 7 pt with a thin white edge; line markers 5 pt.
- Only left and bottom axes; light horizontal gridlines.
- Legends without a frame, legend text in black (not in the series colour).
- **No plot titles**: the message goes in the caption. Multi-panel figures get bold (a), (b), (c).
- Export PDF (fonts embedded) for LaTeX and a 300-dpi PNG for the doc.
