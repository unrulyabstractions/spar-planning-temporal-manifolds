"""The precision card's items (SPEC.md): T0 verification offset 1 (24 pairs, the main set) and the spillover set,
12 offset-2 pairs whose horizon is moved far from the far delay so that the +-1 unit-rung target keeps the rational
answer with a 2x margin. Writes, under precision_card/:

  bank/prompts.jsonl   every T0 row, plus the spillover rows (uid w<nnn>-..., split verification)
  base/items.jsonl     round 1's offset-1 items file (every readable T0 item) plus the spillover items
  base/calibration.json  round 1's (gencheck reads it; the push strength is not used here)
  pairs_main.txt, pairs_spill.txt, pairs_all.txt, pairs_o0.txt (the thinking-off choice's offset-0 pairs)

Run from the repo root: ~/miniconda3/envs/mp/bin/python jared/autoresearch/precision_card/build_bank.py
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "evaluation"), str(ROOT / "steering"), str(ROOT / "prompt_bank")]
import patching  # noqa: E402

HERE = Path(__file__).resolve().parent
T0 = ROOT / "prompt_bank/data/t0_s0/prompts.jsonl"
ROUND1_O1 = Path("/home/Jared/SPAR/results/th/think/on/L16_k4_o1")    # items, calibration (box th, round 1)
MARGIN = 2.0          # the target sits this factor on the same side of the far delay as the stated horizon
PER_REGIME = 6        # spillover pairs per regime


def fmt(years: float) -> str:
    """Three significant digits, no exponent: 0.1, 2.5, 48, 1200."""
    s = f"{years:.3g}"
    return str(int(float(s))) if "e" in s else s


def pairs_at(items, offset, n=24):
    """replay_eval.stage_gencheck's pick: every step-th complete verification pair from `offset`."""
    pairs = {}
    for it in items:
        if it["split"] == "verification":
            pairs.setdefault(it["pair_id"], []).append(it)
    full = [p for p in sorted(pairs) if len(pairs[p]) == 2]
    step = max(1, len(full) // n)
    return [p for i, p in enumerate(full) if i % step == offset % step][:n], pairs


def in_years(years: float) -> str:
    number = fmt(years)
    return f"{number} year" if number == "1" else f"{number} years"


def spill_horizon(row) -> str | None:
    """A horizon in years for this pair's options whose +-1 rung target (x10 up for near_only, /12 down for both)
    stays on the stated side of the far delay with MARGIN, or None if the near delay leaves no room."""
    far, near = row["far"]["delay_years"], row["near"]["delay_years"]
    if row["regime"] == "near_only":
        years = far / (10 * MARGIN)               # x10 lands at far / MARGIN
        return in_years(years) if years >= MARGIN * near else None
    return in_years(far * 12 * MARGIN)     # /12 lands at MARGIN x far


def main():
    bank = [json.loads(line) for line in open(T0)]
    by_uid = {r["uid"]: r for r in bank}
    items = [json.loads(line) for line in open(ROUND1_O1 / "items.jsonl")]
    main_pairs, _ = pairs_at(items, 1)
    o0_pairs, _ = pairs_at(items, 0)
    o2_pairs, pairs = pairs_at(items, 2)
    spill_rows, spill_items, spill_pairs, count = [], [], [], {"near_only": 0, "both": 0}
    for p in o2_pairs:
        first = by_uid[pairs[p][0]["uid"]]
        new = spill_horizon(first)
        if new is None or count[first["regime"]] >= PER_REGIME:
            continue
        count[first["regime"]] += 1
        new_pair = "w" + p[1:]
        spill_pairs.append(new_pair)
        for it in pairs[p]:
            r = by_uid[it["uid"]]
            uid = "w" + it["uid"][1:]
            years = patching.horizon_years(new)
            spill_rows.append({**r, "uid": uid, "pair_id": new_pair, "text": patching.with_horizon(r["text"], r["horizon"], new),
                               "horizon": new, "horizon_grid_value": new, "horizon_years": years,
                               "h_over_far_delay": years / r["far"]["delay_years"],
                               "notes": {**r.get("notes", {}), "spill_of": r["uid"], "stated_before": r["horizon"]}})
            spill_items.append({**it, "uid": uid, "pair_id": new_pair, "horizon_grid_value": new,
                                "h_over_far_delay": years / r["far"]["delay_years"]})
    assert count == {"near_only": PER_REGIME, "both": PER_REGIME}, count
    (HERE / "bank").mkdir(exist_ok=True)
    (HERE / "base").mkdir(exist_ok=True)
    with open(HERE / "bank/prompts.jsonl", "w") as f:
        for r in bank + spill_rows:
            f.write(json.dumps(r) + "\n")
    with open(HERE / "base/items.jsonl", "w") as f:
        for it in items + spill_items:
            f.write(json.dumps(it) + "\n")
    shutil.copy(ROUND1_O1 / "calibration.json", HERE / "base/calibration.json")
    (HERE / "pairs_main.txt").write_text("\n".join(main_pairs) + "\n")
    (HERE / "pairs_spill.txt").write_text("\n".join(spill_pairs) + "\n")
    (HERE / "pairs_all.txt").write_text("\n".join(main_pairs + spill_pairs) + "\n")
    (HERE / "pairs_o0.txt").write_text("\n".join(o0_pairs) + "\n")
    for r in spill_rows[::2]:
        print(f"{r['pair_id']} ({r['notes']['spill_of'][:4]}) {r['regime']:9s} near {r['near']['delay']:8s} far "
              f"{r['far']['delay']:8s} {r['notes']['stated_before']:>12s} -> {r['horizon']:>11s} (h/far {r['h_over_far_delay']:.3g})")
    print(f"{len(main_pairs)} main pairs, {len(spill_pairs)} spillover pairs, {len(o0_pairs)} offset-0 pairs")


if __name__ == "__main__":
    main()
