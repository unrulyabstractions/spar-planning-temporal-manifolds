# Final report (LaTeX)

SPAR final report of the Planning Temporal Manifolds project, in the SPAR LaTeX template
(`sparreport.cls`, `\documentclass[final]{sparreport}`), set up like `midterm_report/latex/` on the
`midterm-report` branch.

## Where the content comes from

The text is a format port of the markdown draft of the report (`draft-v2.md`), which has the same
text as the team's Google Doc, as of **2026-12-07**. Wording and numbers were not changed. Edit the
wording in the Google Doc first, then carry the change over to `report.tex`.

Open items from the draft are shown in red in the PDF via the `\TODO{...}` macro (Figure 1 is a
placeholder box).

## Files

- `report.tex`: the report.
- `references.bib`: bibliography (the midterm entries plus the ones added for this report; each new
  entry says how it was checked).
- `sparreport.cls`, `LICENSE`, `.gitignore`: copied unchanged from the midterm.
- `figs/`: figures of the main experiment, from `main_experiment/explainer/figs/` on branch
  `main-exp-analysis`.
- `report.pdf`: compiled PDF.

## Compile

```
pdflatex report && bibtex report && pdflatex report && pdflatex report
```

or `latexmk -pdf report.tex` if latexmk is installed.

## Overleaf

Zip this folder (`report.tex`, `references.bib`, `sparreport.cls` and `figs/` are what is needed)
and use New Project > Upload Project. The compiler is pdfLaTeX (the default).
