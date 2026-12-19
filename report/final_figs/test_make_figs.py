"""Each figure builds from the data, and the numbers it plots match the tables the cards print.

Run: ~/miniconda3/envs/mp/bin/python -m pytest -q report/final_figs/test_make_figs.py   (about a minute: the band
figure rescored from raw readouts, bootstrap B = 2000)
Needs the raw readouts that make_figs.py's docstring says how to download (or SPAR_MAIN_RUN / SPAR_EVALS).
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figs as mf  # noqa: E402

DATA = mf.DATA
INTERVAL = r"([+-]?\d+\.\d+)%? ?\[ *([+-]?\d+\.\d+), *([+-]?\d+\.\d+)\]"


def plotted(fig):
    """Every y and x coordinate drawn as a line or marker in the figure."""
    values = []
    for ax in fig.axes:
        for line in ax.lines:
            values += list(np.ravel(line.get_ydata())) + list(np.ravel(line.get_xdata()))
    return np.array(values, dtype=float)


def assert_plotted(fig, expected):
    drawn = plotted(fig)
    for value in expected:
        assert np.isclose(drawn, value, atol=1e-9).any(), f"{value} not drawn"


def as_text(triple, scale=100, sign=False, places=1):
    fmt = "{:%s.%df}" % ("+" if sign else "", places)
    return [fmt.format(scale * v) for v in triple]


def summary_headline_rows():
    """Rows of the summary's first table ('all prompts of each bank'), by bank name."""
    text = (DATA / "evaltype_summary.md").read_text()
    section = text.split("## Headline, all prompts")[1].split("## Headline, prompts")[0]
    return {row.split("|")[1].strip().split(" ")[0]: [c.strip() for c in row.split("|")[2:-1]]
            for row in section.splitlines() if row.startswith("| ") and "---" not in row and "type" not in row[:8]}


def test_transfer_matches_summary_table():
    data = mf.transfer_data()
    rows = summary_headline_rows()
    names = {"main": "main_20261204", "city": "city_values", "fund": "role_fund_manager", "health": "public_health"}
    for key, d in data.items():
        cells = rows[names[key]]
        # columns: prompts, high-return, replace, none, text, replace - none, replace - text, ..., nulls
        for arm, col in (("replace", 2), ("none", 3), ("text", 4)):
            assert re.findall(INTERVAL, cells[col])[0] == tuple(as_text(d[arm])), (key, arm)
        assert re.findall(INTERVAL, cells[6])[0] == tuple(as_text(d["replace_minus_text"], sign=True)), key
        assert f"max {100 * d['largest_null']:.1f}" in cells[9], key
    fig = mf.fig_transfer(data)
    assert_plotted(fig, [100 * v for d in data.values() for a in ("replace", "none", "text") for v in d[a]]
                   + [100 * d["largest_null"] for d in data.values()])


def test_summary_json_matches_cards():
    """The card JSONs used for the bars agree with the summary JSON's 'all' block."""
    summary = __import__("json").loads((DATA / "evaltype_summary.json").read_text())
    for key, name in (("city", "city_values"), ("health", "public_health"), ("fund", "role_fund_manager")):
        card = mf.card(key)
        for arm in ("none", "replace", "text"):
            assert card["arms"][arm]["follows"] == summary[name]["all"]["arms"][arm]["follows"]


def test_bands_match_bands_transfer_output():
    data = mf.bands_data()
    sections = (DATA / "bands_transfer.txt").read_text().split("=== ")[1:]
    by_run = {"main": "main_20261204", "city": "city_values_unitfix", "fund": "role_fund_manager",
              "health": "public_health_unitfix"}
    for key, d in data.items():
        section = next(s for s in sections if s.startswith(by_run[key]))
        line = next(l for l in section.splitlines() if l.strip().startswith("rep-fit"))
        table = re.findall(INTERVAL, line)
        assert len(table) == len(d["rows"]) == 5
        for cell, row in zip(table, d["rows"]):
            assert cell == tuple(as_text((row["est"], row["lo"], row["hi"]), sign=True)), (key, row["band"])
    assert data["main"]["rows"][0]["est"] == pytest.approx(0.205, abs=0.0005)
    fig = mf.fig_curve_line_bands(data)
    assert_plotted(fig, [100 * r[k] for d in data.values() for r in d["rows"] for k in ("est", "lo", "hi")])


def test_boundary_slope_matches_reported_values():
    d = mf.slope_data()
    assert f"{d['replace']['est']:.2f}" == "3.25" and f"{d['fitline']['est']:.2f}" == "2.41"
    assert [f"{d['ratio'][k]:.2f}" for k in ("est", "lo", "hi")] == ["1.35", "1.22", "1.53"]
    assert_plotted(mf.fig_boundary_slope(d), [d[a][k] for a in ("replace", "fitline") for k in ("est", "lo", "hi")])


def test_phrase_matches_analysis_table():
    data = mf.phrase_data()
    text = (DATA / "phrase_analysis.md").read_text()
    table_rows = [l for l in text.splitlines() if l.startswith("| H")]
    for (h, d), row in zip(data.items(), table_rows):
        cell = row.split("|")[3]
        assert re.findall(INTERVAL, cell)[0] == tuple(as_text(d["push"], scale=1, sign=True, places=2)), h
        listed = next(l for l in text.splitlines() if l.startswith(f"{h} nulls' odd y:"))
        listed = [float(x) for x in re.findall(r"[+-]\d+\.\d+", listed)]
        assert [round(v, 2) for v in d["null_odd_y"]] == listed, h
        assert len(listed) == 9
    fig = mf.fig_phrase_steer(data)
    assert_plotted(fig, [v for d in data.values() for v in (*d["push"], *d["null_odd_y"])])


def test_second_model_matches_cards():
    data = mf.second_model_data()
    phi = (DATA / "phi4_m1_L12.md").read_text()
    for arm in ("replace", "none", "text"):
        row = next(l for l in phi.splitlines() if l.startswith(f"| {arm} |"))
        assert re.findall(INTERVAL, row)[0] == tuple(as_text(data["phi-4"][arm])), arm
    main_row = summary_headline_rows()["main_20261204"]
    for arm, col in (("replace", 2), ("none", 3), ("text", 4)):
        assert re.findall(INTERVAL, main_row[col])[0] == tuple(as_text(data["Gemma 4 31B"][arm])), arm
    assert_plotted(mf.fig_second_model(data), [100 * v for d in data.values() for a in d.values() for v in a])
