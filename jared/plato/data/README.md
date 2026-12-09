# Anchor data for the Plato's Key runs

Both files are read by `plato/inputs.py` (`fact_rows`, `text_rows`). No build script was committed; the cuts below were
reconstructed by comparing the files with the sources (checked 2026-12-09).

| file | rows | sha256 |
|---|---|---|
| `counterfact_8k.jsonl` | 8000 | `9ff9c2fbe97f95a22e77ed27dfae1c8a4a7e05803c5af5c28791d2d0267bf519` |
| `wikitext2_val_lines.jsonl` | 1557 | `c22f54bd28c1c787e1b1bc11634007172e60a5cc0752af283e63302421b82800` |

## counterfact_8k.jsonl

- Source: CounterFact from ROME (Meng, Bau, Andonian, Belinkov, 2022, "Locating and Editing Factual Associations in
  GPT", https://rome.baulab.info/, `counterfact.json`, 21,919 cases).
- Cut: the first 8000 cases in file order, no sampling and no seed. Verified against a copy of `counterfact.json`
  (ARENA 3.0 `geometry-of-truth/datasets/counterfact.json`): the 8000 rows equal the first 8000 cases.
- Fields: `prompt` = `requested_rewrite.prompt` with the subject filled in, `subject`, `target_true` (with a leading
  space, as the next token), `relation_id`. The counterfactual rewrite targets and paraphrase prompts are dropped.
- Licence: the ROME repository (https://github.com/kmeng01/rome, which documents and serves CounterFact) is MIT
  ("Copyright (c) 2022 Kevin Meng", checked 2026-12-09). The dataset has no separate licence file; we take the
  repository's MIT licence to cover it.

## wikitext2_val_lines.jsonl

- Source: WikiText-2 (raw), Merity et al. 2016, validation split, as `Salesforce/wikitext`, config `wikitext-2-raw-v1`
  on the Hugging Face hub (local cache snapshot `b08601e04326c79dfdd32d625aee71d232d685c3`).
- Cut: one record `{"text": ...}` per line of the validation split. All 1557 texts occur verbatim (whitespace
  stripped) in that split. The selection rule (apparently the non-empty lines that are not `= heading =` lines, in
  order) is not documented and was not checked line by line. `text_rows` later cuts each text to its first 48 words.
- Licence, as stated by the Hugging Face dataset card: metadata `cc-by-sa-3.0` and `gfdl`; the card's text says
  Creative Commons Attribution-ShareAlike (one passage links CC BY-SA 4.0). Share-alike and attribution apply to
  Wikipedia-derived text.
