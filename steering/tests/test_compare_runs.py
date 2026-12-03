"""tools/compare_runs.py tells identical steer_horizon.py outputs from ones that differ, and matches a subset by uid."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

TOOL = Path(__file__).resolve().parents[1] / "tools" / "compare_runs.py"


def write(d: Path, uids, y_scale=1.0, flip=None, extra_row=False, centroid_shift=0.0):
    d.mkdir()
    (d / "items.jsonl").write_text("".join(json.dumps({"uid": u, "l": 0.1 * int(u[1])}) + "\n" for u in uids))
    y = {u: (k - 1.5) * y_scale for k, u in enumerate(["p0", "p1", "p2", "p3"])}
    rows = [{"exp": "0", "arm": "unsteered", "layer": None, "x": 0.0, "where": "", "y": [y[u] for u in uids]},
            {"exp": "3", "arm": "mirror", "layer": 5, "x": 1.0, "where": "all",
             "y": [None if u == "p1" else -y[u] * (-1 if u == flip else 1) for u in uids]}]
    if extra_row:
        rows.append({"exp": "3", "arm": "same", "layer": 5, "x": 1.0, "where": "all", "y": [0.0] * len(uids)})
    (d / "readout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    gen = {"arm": "unsteered", "layer": None, "replies": [{"generated_ids": [1, 2, len(u)], "choice": "far"} for u in uids]}
    (d / "generation.jsonl").write_text(json.dumps(gen) + "\n")
    np.savez(d / "centroids.npz", targets=np.arange(3.0), L05=np.ones((3, 4)) + centroid_shift)
    (d / "meta.json").write_text(json.dumps({"started_utc": str(d), "args": {"out": str(d)}, "exp3": {"selected_layer": 5,
                                                                                                    "profile": [0.5, 1 / 3]}}))


def run(*args):
    r = subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True)
    print(r.stdout + r.stderr)
    return r.returncode, r.stdout


def test_identical_differing_and_subset(tmp_path):
    full = ["p0", "p1", "p2", "p3"]
    write(tmp_path / "a", full)
    write(tmp_path / "same", full)                                   # differs only in the fields that describe the run
    write(tmp_path / "noisy", full, y_scale=1.0 + 1e-6)
    write(tmp_path / "flipped", full, flip="p2", centroid_shift=1e-3)
    write(tmp_path / "more", full, extra_row=True)
    write(tmp_path / "subset", ["p3", "p1"])                         # fewer items, another order

    code, out = run(tmp_path / "a", tmp_path / "same")
    assert code == 0 and "IDENTICAL" in out and "0 signs differ" in out
    code, out = run(tmp_path / "a", tmp_path / "noisy")
    assert code == 1 and "2 of 2 rows differ" in out and "0 signs differ" in out
    code, out = run(tmp_path / "a", tmp_path / "flipped")
    assert code == 1 and "1 signs differ" in out and "centroids.npz differs" in out
    code, out = run(tmp_path / "a", tmp_path / "more")
    assert code == 1 and "1 rows only in B" in out
    assert run(tmp_path / "a", tmp_path / "more", "--only-common")[0] == 0
    assert run(tmp_path / "subset", tmp_path / "a")[0] != 0          # different items without --subset: refused
    code, out = run(tmp_path / "subset", tmp_path / "a", "--subset")
    assert code == 0 and "2 items in A, 4 in B" in out
