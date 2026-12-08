"""No-horizon twins of verification prompts: the same options, labels and order with the CONSTRAINT line removed,
rendered by the generator's own make_record (as its extraction null twins), so a twin is its source minus that line.

A twin keeps its source's pair: pair_id "<source pair>-nh", so the order-swapped twins of a verification pair form a
pair again and the replay's order-balanced statistics work on them. split stays "verification"; regime is
"no_horizon".

    python tools/make_nohorizon_twins.py --bank data/t0_s0 --pairs v001 v004 ... --out data/t0_s0_nohorizon
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from pbank.durations import Duration
from pbank.records import load_prompts, prompts_sha256, record_to_dict, write_jsonl
from pbank.t0 import make_record


def without_constraint(text: str) -> str:
    lines = text.split("\n")
    kept = [ln for ln in lines if not ln.startswith("CONSTRAINT:")]
    if len(lines) - len(kept) != 1:
        raise ValueError(f"expected one CONSTRAINT line, found {len(lines) - len(kept)}")
    return "\n".join(kept)


def twin_of(src):
    twin = make_record(uid=f"{src.uid}-nh", split=src.split, near_delay=Duration.parse(src.near.delay),
                       far_delay=Duration.parse(src.far.delay), near_reward=src.near.reward,
                       multiplier=src.reward_multiplier, near_first=src.near_first, labels=tuple(src.labels),
                       horizon=None, grid_value=None, phrasing_id=None, pair_id=f"{src.pair_id}-nh",
                       notes={"twin_of": src.uid})
    if twin.text != without_constraint(src.text):
        raise ValueError(f"{src.uid}: the twin is not its source minus the CONSTRAINT line")
    return twin


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--pairs", nargs="+", required=True, help="verification pair ids to twin (both orders of each)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    wanted = set(a.pairs)
    sources = [r for r in load_prompts(a.bank) if r.split == "verification" and r.pair_id in wanted]
    found = {r.pair_id for r in sources}
    if found != wanted:
        raise SystemExit(f"pairs not in the bank's verification split: {sorted(wanted - found)}")
    twins = [twin_of(r) for r in sources]
    a.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(a.out / "prompts.jsonl", [record_to_dict(t) for t in twins])
    src_sha = hashlib.sha256((a.bank / "prompts.jsonl").read_bytes()).hexdigest()
    (a.out / "manifest.json").write_text(json.dumps(
        {"tier": "T0", "made_by": "tools/make_nohorizon_twins.py", "source_bank": str(a.bank),
         "source_prompts_file_sha256": src_sha, "pairs": sorted(wanted), "n_prompts": len(twins),
         "prompts_sha256": prompts_sha256(twins)}, indent=2) + "\n")
    print(f"{len(twins)} twins of {len(wanted)} pairs -> {a.out}")


if __name__ == "__main__":
    main()
