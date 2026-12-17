"""Complete a finished bridge recipient run's null draws to --nulls per family (BridgeResults.md, forward run: §7
dropped K from 19 to 9 during the run; this adds the missing draws afterwards, as a supplement to the K = 9 verdict).

    python -m plato.bridge_more_nulls --model DIR --run OUT/gemma --tag q8 --source-centroids OUT/qwen/centroids_q8.npz \
        --source-centroid-key L12 --source-anchors OUT/qwen/anchors_L12.npz --nulls 19 [--deadline UNIX] [--check]

It reuses what the run saved instead of recomputing it: the mapped centroids (mapped_<tag>.npz, the exact array the
first draws used), the chosen kind of key (key_<tag>.json) and both models' chat anchors (the shuffled-key nulls are
fit on their train pairs). It does not rerun Alan's centroid stage: its reference rows are in readout.jsonl already, and
rerunning it costs ~35 GPU minutes on Gemma 4 and overwrites centroids_<exp>.npz. Then bridge.run_bridge_arms, as
bridge.run_recipient calls it: rows already present are skipped, so only the missing draws run, with the same seeds.
run_bridge_arms keeps an earlier §7 reduction (k_reduced_to), so the run's own values are moved under "forward_run" in
bridge_<tag>.json first. Alan's meta file is not rewritten (this process did not run his stage).

--check needs no model: it prints which arms are present and which would run, and refits the real key from the
rebuilt anchor pairs to confirm they reproduce mapped_<tag>.npz. Exit 1 if a reference, primary or secondary arm is
missing or the refit does not match.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
from pathlib import Path

import numpy as np

from plato import bridge, keys
from plato.rotation import map_states

REFERENCE_TEXT_ROWS = [("0", "unsteered", None, 0.0, "")]    # the unedited readout, written by Alan's Session


def load_inputs(run: Path, tag: str, source_centroids, source_key: str, source_anchors, layer: int):
    """The targets, the source centroids, the saved mapped centroids, the key's choice and its train anchor pairs."""
    with np.load(source_centroids) as z:
        targets, points = z["targets"], z[source_key].astype(np.float64)
    with np.load(run / f"mapped_{tag}.npz") as z:
        if not (np.array_equal(z["targets"], targets) and np.array_equal(z["source"], points)):
            raise SystemExit(f"{run / f'mapped_{tag}.npz'} was not mapped from {source_centroids} ({source_key})")
        mapped = z["mapped"]
    choice = json.loads((run / f"key_{tag}.json").read_text())["choice"]
    src = {"chat": bridge.load_anchors(source_anchors)}
    rec = {"chat": bridge.load_anchors(run / f"anchors_L{layer}.npz")}
    za, zb = keys.chat_pairs(src, rec, bridge.KEY_FRAC, keys.SUBSETS[choice["positions"]], train=True)
    return targets, points, mapped, choice, za, zb


def readout_keys(run: Path) -> set:
    """The rows present, keyed as Alan's Session.done keys them."""
    return {(r["exp"], r["arm"], r["layer"], r["x"], r["where"]) for r in bridge.read_jsonl(run / "readout.jsonl")}


def arm_status(run: Path, exp: str, layer: int, tag: str, nulls: int, targets) -> dict:
    """Per arm, whether all its rows are present: the reference arms, the primary and secondary, and the nulls."""
    done = readout_keys(run)
    targets = [float(t) for t in targets]
    edited = lambda name: all((exp, name, layer, t, "last") in done for t in targets)
    status = {name: edited(name) for name in ("replace", "moveto", "own")}
    status["text"] = all((exp, "text", None, t, "") in done for t in targets)
    status["unsteered"] = all(key in done for key in REFERENCE_TEXT_ROWS)
    for name in (f"replace_{tag}", f"moveto_{tag}"):
        status[name] = edited(name)
    for j in range(nulls):
        for name in (f"shufmap{j}", f"shufkey{j}"):
            status[name] = edited(name)
    return status


def check(run: Path, tag: str, source_centroids, source_key: str, source_anchors, nulls: int) -> bool:
    record = json.loads((run / f"bridge_{tag}.json").read_text())
    exp, layer = record["exp"], record["layer"]
    targets, points, mapped, choice, za, zb = load_inputs(run, tag, source_centroids, source_key, source_anchors, layer)
    status = arm_status(run, exp, layer, tag, nulls, targets)
    present = [name for name, ok in status.items() if ok]
    to_run = [name for name, ok in status.items() if not ok]
    required = ("replace", "moveto", "own", "text", "unsteered", f"replace_{tag}", f"moveto_{tag}")
    refit = map_states(keys.fit(choice, za, zb), points)
    scale = np.abs(mapped).max()
    refit_gap = float(np.abs(refit - mapped).max() / scale)
    report = {"run": str(run), "exp": exp, "layer": layer, "n_train_pairs": len(za), "present": present,
              "to_run": to_run, "missing_required": [name for name in required if not status[name]],
              "record_k_final": record.get("k_final"), "record_k_reduced_to": record.get("k_reduced_to"),
              "refit_key_max_gap_over_max_abs": refit_gap}
    print(json.dumps(report, indent=1), flush=True)
    return not report["missing_required"] and refit_gap < 1e-3


def run(model, run_dir: Path, tag: str, source_centroids, source_key: str, source_anchors, nulls: int,
        deadline: float = math.inf, extra=()) -> bool:
    """Returns False if the deadline stopped it before every draw ran."""
    record_path = run_dir / f"bridge_{tag}.json"
    record = json.loads(record_path.read_text())
    exp, layer = record["exp"], record["layer"]
    if "forward_run" not in record:            # once: a resumed completion keeps its own later reduction, if any
        record["forward_run"] = {k: record.get(k) for k in ("k_planned", "k_final", "k_reduced_to", "rate_check",
                                                             "deadline", "finished_utc", "stopped_at_deadline")}
        record.pop("k_reduced_to", None)
        record.pop("rate_check", None)
    record["k_planned"] = nulls
    record["deadline"] = None if math.isinf(deadline) else deadline
    record["completed_by"] = "plato/bridge_more_nulls.py"
    save = lambda r: record_path.write_text(json.dumps(r, indent=1) + "\n")

    device = bridge.compute_device()
    targets, points, mapped, choice, za, zb = load_inputs(run_dir, tag, source_centroids, source_key,
                                                          source_anchors, layer)
    # the run's own items: a record from before --bank/--split is the forward run's (t0_eval_s1 verification)
    S = bridge.alan_session(model, run_dir, exp, layer, extra, record.get("bank", bridge.BANK),
                            record.get("split", "verification"))
    save(record)
    null_mapped = lambda j: map_states(bridge.shuffled_anchor_key(choice, za, zb, j, device), points)
    finished = bridge.run_bridge_arms(S, exp, layer, tag, targets, mapped, null_mapped, nulls, deadline, record, save)
    record["stopped_at_deadline"] = not finished
    record["finished_utc"] = bridge.utc_now()
    save(record)
    return finished


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="the recipient model (not needed with --check)")
    p.add_argument("--run", type=Path, required=True, help="the recipient's run directory")
    p.add_argument("--tag", required=True)
    p.add_argument("--source-centroids", type=Path, required=True)
    p.add_argument("--source-centroid-key", required=True, help="e.g. L12")
    p.add_argument("--source-anchors", type=Path, required=True)
    p.add_argument("--nulls", type=int, default=19)
    p.add_argument("--deadline", type=float, default=math.inf, help="unix time: no arm starts after it")
    p.add_argument("--steer-args", default="", help="more steer_horizon.py flags, one string (smoke tests)")
    p.add_argument("--check", action="store_true", help="no model: report what is present and what would run")
    a = p.parse_args(argv)
    if a.check:
        return 0 if check(a.run, a.tag, a.source_centroids, a.source_centroid_key, a.source_anchors, a.nulls) else 1
    if not a.model:
        p.error("--model is required without --check")
    finished = run(a.model, a.run, a.tag, a.source_centroids, a.source_centroid_key, a.source_anchors, a.nulls,
                   a.deadline, shlex.split(a.steer_args))
    return 0 if finished else 3


if __name__ == "__main__":
    sys.exit(main())
