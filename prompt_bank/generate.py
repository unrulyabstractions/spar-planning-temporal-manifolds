"""Step 1 of 3: build a prompt bank, then have a checker model review every prompt.

    python generate.py --out data/t0_s0                                        # build + check (local Qwen3.5-27B)
    python generate.py --out data/t0_s0 --checker anthropic:claude-haiku-5-5   # Haiku, Anthropic API
    python generate.py --out data/t0_s0 --checker openrouter:anthropic/claude-haiku-5.5   # Haiku, OpenRouter
    python generate.py --out data/t0_s0 --checker none                         # build only (no GPU, no API)

    # the held-out eval bank: 100 scorable extraction-style + 100 verification items x 2, no item from t0_s0
    python generate.py --out data/t0_eval_s1 --seed 1 --n-with-horizon 100 --n-null 0 --scorable-only \
        --exclude-bank data/t0_s0 --checker none

What it writes (see README.md for every field):

    <out>/prompts.jsonl     the prompts: the extraction bank (500) and the verification grid (200)
    <out>/manifest.json     settings, counts, git commit, and the SHA-256 of the prompts
    <out>/checks/<checker>.jsonl  the checker's review of each prompt (+ .meta.json with its settings)

Building is deterministic: the same settings always give byte-identical prompts. Rerunning on an existing
bank directory is safe: if the prompts would be identical the build step is a no-op, and the check step resumes
where it stopped. If the prompts would differ (new code or new settings), the script refuses and asks for a
new --out directory, because the existing checks, runs and reviews describe the old prompts.

Only tier T0 exists. T1-T3 (realistic prompts) are deliberately not built until steering passes its gate on T0
(report, Appendix A.6, roadmap step 2).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from pbank.checker import checker_file_name, run_checker
from pbank.provenance import git_commit, utc_now
from pbank.records import load_prompts, prompts_sha256, record_to_dict, write_jsonl
from pbank.t0 import (ExtractionConfig, VerificationConfig, build_extraction_bank, build_verification_grid,
                      item_key)

DEFAULT_CHECKER = "local:Qwen/Qwen3.5-27B"


def counts(records) -> dict:
    """Composition of the bank, per split, for the manifest and the console."""
    out = {}
    for split in ("extraction", "verification"):
        rs = [r for r in records if r.split == split]
        out[split] = {
            "prompts": len(rs),
            "regime": dict(Counter(r.regime for r in rs)),
            "horizon_unit": dict(Counter(r.horizon_unit or "none" for r in rs)),
            "rewritten": sum(r.rewritten for r in rs),
            "horizon_equals_a_delay": sum(r.horizon_equals_a_delay for r in rs),
            "phrasing_id": dict(Counter(str(r.phrasing_id) for r in rs)),
            "labels": dict(Counter("/".join(r.labels) for r in rs)),
            "near_first": sum(r.near_first for r in rs),
        }
    return out


def require_no_overlap(records, excluded) -> None:
    """Stop if any prompt, or any item (`item_key`), of the new bank is already in the excluded bank."""
    texts, items = {r.text for r in excluded}, {item_key(r) for r in excluded}
    clashes = [r.uid for r in records if r.text in texts or item_key(r) in items]
    if clashes:
        sys.exit(f"{len(clashes)} prompts repeat an item of the excluded bank ({', '.join(clashes[:10])}); "
                 f"try another --seed")


def build(out: Path, extraction_cfg: ExtractionConfig, verification_cfg: VerificationConfig,
          exclude_bank: Path | None) -> list:
    """Build the T0 prompts into `out`, or confirm that identical prompts are already there. With `exclude_bank`,
    extraction draws that repeat one of its items are redrawn, and the build stops if anything still overlaps
    (the verification grid has no redraw: a clash there means choosing another seed)."""
    excluded = load_prompts(exclude_bank) if exclude_bank else []
    records = (build_extraction_bank(extraction_cfg, exclude_items=frozenset(item_key(r) for r in excluded))
               + build_verification_grid(verification_cfg))
    require_no_overlap(records, excluded)
    sha = prompts_sha256(records)

    prompts_path = out / "prompts.jsonl"
    if prompts_path.exists():
        existing = prompts_sha256(load_prompts(out))
        if existing != sha:
            sys.exit(f"{prompts_path} exists with different prompts (sha256 {existing[:12]} vs {sha[:12]} now).\n"
                     f"Its checks, runs and reviews describe those prompts; write the new bank to a new --out.")
        print(f"{prompts_path}: identical prompts already built (sha256 {sha[:12]}); not rewriting")
        return records

    write_jsonl(prompts_path, (record_to_dict(r) for r in records))
    manifest = {
        "tier": "T0",
        "prompts_sha256": sha,
        "created_utc": utc_now(),
        "code_commit": git_commit(),
        "extraction_config": asdict(extraction_cfg),
        "verification_config": asdict(verification_cfg),
        **({"excluded_bank": {"path": str(exclude_bank), "prompts_sha256": prompts_sha256(excluded)}}
           if exclude_bank else {}),
        "counts": counts(records),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(records)} prompts to {prompts_path} (sha256 {sha[:12]})")
    print(json.dumps(manifest["counts"], indent=2))
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="bank directory, e.g. data/t0_s0")
    p.add_argument("--tier", default="T0", choices=["T0"], help="only T0 exists until the T0 gate passes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-with-horizon", type=int, default=ExtractionConfig.n_with_horizon,
                   help="extraction-style prompts that state a horizon (default %(default)s)")
    p.add_argument("--n-null", type=int, default=ExtractionConfig.n_null,
                   help="null-control twins among them (default %(default)s)")
    p.add_argument("--scorable-only", action="store_true",
                   help="extraction-style prompts only in the near_only and both regimes (no 'none')")
    p.add_argument("--verification-items", type=int, default=VerificationConfig.n_items,
                   help="verification items, each in both option orders (default %(default)s)")
    p.add_argument("--exclude-bank", type=Path,
                   help="a bank directory whose prompts and items must not appear in this one, e.g. data/t0_s0")
    p.add_argument("--checker", default=DEFAULT_CHECKER,
                   help="'local:<Hugging Face id>', 'openrouter:<OpenRouter id>', 'anthropic:<Claude model id>', "
                        "or 'none' (default: %(default)s). Hosted keys come from the environment or a .env file.")
    p.add_argument("--checker-batch-size", type=int, default=8,
                   help="prompts per generate() call (local) or per round of concurrent requests (hosted)")
    p.add_argument("--checker-max-new-tokens", type=int, default=8192)
    p.add_argument("--checker-no-thinking", action="store_true", help="local checker: turn thinking mode off")
    p.add_argument("--reasoning-effort", default="medium",
                   help="hosted checker: reasoning effort, e.g. low | medium | high (default %(default)s)")
    p.add_argument("--limit", type=int, help="check only the first N prompts (smoke tests)")
    args = p.parse_args()

    extraction_cfg = ExtractionConfig(seed=args.seed, n_with_horizon=args.n_with_horizon, n_null=args.n_null,
                                      scorable_only=args.scorable_only)
    verification_cfg = VerificationConfig(seed=args.seed, n_items=args.verification_items)
    records = build(args.out, extraction_cfg, verification_cfg, args.exclude_bank)
    if args.checker == "none":
        return
    to_check = records[:args.limit] if args.limit else records
    rows = run_checker(to_check, args.checker, args.out / "checks" / checker_file_name(args.checker),
                       batch_size=args.checker_batch_size, max_new_tokens=args.checker_max_new_tokens,
                       thinking=not args.checker_no_thinking, reasoning_effort=args.reasoning_effort,
                       prompts_sha256=prompts_sha256(records))
    latest = {row["uid"]: row for row in rows}.values()
    print(f"checked {len(latest)}: agree {sum(r['agrees'] is True for r in latest)}, "
          f"disagree {sum(r['agrees'] is False for r in latest)}, unreadable {sum(r['agrees'] is None for r in latest)}, "
          f"flagged a problem {sum(r['verdict'] == 'problem' for r in latest)}")


if __name__ == "__main__":
    main()
