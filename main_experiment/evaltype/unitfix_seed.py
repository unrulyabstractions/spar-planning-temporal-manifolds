"""Seed a rerun of an eval type's finished run with the unit-fixed runner (PR #37): keep only the rows the unit bug
could not touch, so that steer_horizon.py, which skips rows already in its output, recomputes the rest.

    python unitfix_seed.py <old run dir> <new run dir>

The bug wrote the text rewrites of month/week prompts in the wrong unit and misread those prompts' own horizon
(own_l). Kept: the unedited rows (exp "0") and the m1 arms whose edit uses neither the rewrites nor own_l: replace,
sub1/2/4/8, loo, loo2, fitline, chord and shufrepJ (replace by a shuffled curve's centroid), and the generation check's
unedited and replace generations. Dropped, so recomputed by the rerun: text, own, moveto, curve, line, shuffleNN and
the text generations; dropped and not recomputed (box_driver.sh's rerun leaves out --extra-arms and --controls):
lineto, lineto_m, randtoJ, shuftoJ, randrepJ (its sign follows own_l) and dirto_*. damage.jsonl is dropped (each
measure is taken against the text rewrite); items, rewrites, centroids and the meta are written again by the rerun.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

UNTOUCHED_ARMS = r"replace|sub[1248]|loo2?|fitline|chord|shufrep\d+"
UNTOUCHED_GENERATIONS = r"unsteered|m1:replace:[+-]\d\.\d"


def keep_readout(row: dict) -> bool:
    return row["exp"] == "0" or (row["exp"] == "m1" and re.fullmatch(UNTOUCHED_ARMS, row["arm"]) is not None)


def keep_generation(row: dict) -> bool:
    return re.fullmatch(UNTOUCHED_GENERATIONS, row["arm"]) is not None


def seed(old: Path, new: Path) -> dict:
    """Write the kept rows of old's readout.jsonl and generation.jsonl into new (created); counts kept and dropped."""
    new.mkdir(parents=True, exist_ok=False)
    counts = {}
    for name, keep in (("readout.jsonl", keep_readout), ("generation.jsonl", keep_generation)):
        rows = [json.loads(line) for line in (old / name).read_text().splitlines() if line.strip()]
        kept = [r for r in rows if keep(r)]
        (new / name).write_text("".join(json.dumps(r) + "\n" for r in kept))
        counts[name] = {"kept": len(kept), "dropped": len(rows) - len(kept)}
    return counts


if __name__ == "__main__":
    print(json.dumps(seed(Path(sys.argv[1]), Path(sys.argv[2]))))
