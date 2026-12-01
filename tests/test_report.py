#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The results: what `dfb leaderboard`, `dfb table`, `dfb show` and `dfb curve` say about finished runs (dfbench/report).

    python -m pytest tests/test_report.py        or        python tests/test_report.py [WORD ...]
    DFB_EARLIER_RUNS=DIR DFB_EARLIER_RUNS_CASP12=DIR python -m pytest tests/test_report.py        (part two from the runs themselves)

Part one needs nothing but this checkout. It writes small made-up run directories, in the present form and in the earlier
one, and checks what the commands make of them: which runs are one test, what counts as one run, what is listed and not
counted, every mean, the classes, the reference predictors, how sessions ended. One test lets the benchmark's own code
write a run (a made-up agent, no model) and reads that.

Part two checks the published numbers against the published runs: the main table of the paper as printed (all twelve
models, both settings, three measures), the table of the sessions, the scores by template class, the runs as they first
ended, the score over time, the reference predictors, and the CASP12 experiment beside the groups of 2016. It reads the
copies of those runs that come with the repository (results/published: their scores and how their sessions went), so it
runs wherever the repository is. DFB_EARLIER_RUNS names the directory of the CASP16 runs themselves and
DFB_EARLIER_RUNS_CASP12 that of the CASP12 runs: the same numbers must then come out of them, and the CASP12 runs, which
stored no lDDT, are scored again beside links to them (`dfb rescore`: nothing is written into the runs) and their lDDT
compared. With DFB_EARLIER_REPOSITORY set, the main table is also compared with the paper's own file, cell by cell.
"""
import csv
import io
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import config as C  # noqa: E402
from dfbench import datasets, tasktext  # noqa: E402
from dfbench.report import board as B  # noqa: E402
from dfbench.report import render, views  # noqa: E402
from dfbench.report import runs as R  # noqa: E402
from dfbench.report import sessions as S  # noqa: E402

PUBLISHED = os.path.join(T.REPO, "results", "published")                 # the copies of the published runs that come with the repository
RUNS16 = os.environ.get("DFB_EARLIER_RUNS") or PUBLISHED                 # ... or the runs themselves, where they are
RUNS12 = os.environ.get("DFB_EARLIER_RUNS_CASP12") or PUBLISHED


def near(a, b, tol=1e-6):
    return a is not None and abs(a - b) <= tol


FOUR = 6e-5                      # for published values that are given to four decimals


# ================================================================================================ part one: made-up runs
# The made-up dataset of the tests: targets M1 ... M6, seven evaluation units (M2 has two). A made-up run scores A[unit] + plus.
A = {"M1-D1": 10.0, "M2-D1": 20.0, "M2-D2": 40.0, "M3-D1": 30.0, "M4-D1": 50.0, "M5-D1": 60.0, "M6-D1": 70.0}      # the mean is 40
KIND = {"M1": "a", "M2": "a", "M3": "b", "M4": "b", "M5": "b", "M6": "b"}                                          # a grouping of targets
PUBLIC = {"001": dict(name="Alpha", kind="Server", units={u: [90.0, 0.9, 0.8] for u in A}),
          "002": dict(name="Beta", kind="server", units={u: [80.0, 0.8, 0.7] for u in A if u != "M6-D1"}),
          "003": dict(name="Gamma", kind="human", units={"M1-D1": [50.0, 0.5, 0.4], "M2-D1": [60.0, 0.6, 0.5], "M2-D2": [100.0, 1.0, 0.9]}),
          "004": dict(name="Delta", kind="human", units={"M1-D1": [10.0, 0.1, 0.1], "M2-D1": [20.0, 0.2, 0.2], "M2-D2": [30.0, 0.3, 0.3], "M3-D1": [99.0, 0.99, 0.99]}),
          "005": dict(name="Epsilon", kind="server", units={u: [85.0, 0.85, 0.75] for u in A})}


def made_dataset(d):
    """The made-up dataset of the tests, with all three settings, two groupings and a file of reference predictors."""
    ds = T.dataset(d, settings=("open-book", "closed-book", "sequence-only"))
    for s in ("open-book", "sequence-only"):
        with open(os.path.join(ds, f"resources_{s}.md"), "w") as f:
            f.write(f"- made-up lines about the data of the {s} setting\n")
    with open(os.path.join(ds, "groups.json"), "w") as f:
        json.dump({"kind": dict(about="made-up", level="target", order=["a", "b"], of=KIND),
                   "half": dict(about="made-up", level="unit", order=["first", "second"], of={u: "first" if u < "M3" else "second" for u in A})}, f)
    with open(os.path.join(ds, "public.json"), "w") as f:
        json.dump(dict(about="made-up", groups=PUBLIC), f)
    with open(os.path.join(ds, "subsets.json"), "w") as f:
        json.dump(dict(small=["M1", "M2"]), f)
    info = T.read_json(os.path.join(ds, "dataset.json"))
    info.update(baselines="public.json", baselines_shown=[dict(best=1, kind="server"), dict(group="002", name="Beta the second"), dict(best=1, kind="human", units={"kind": "a"})])
    with open(os.path.join(ds, "dataset.json"), "w") as f:
        json.dump(info, f)
    return ds


def write_run(runs, name, ds, plus=0.0, form="present", agent="agent-a", model="model-a", effort="high", setting="closed-book", evaluators=(), minutes=60.0, checksum=None,
              only=None, shard=None, without_model=(), head=None, rows=None, sessions=None, more=False, started=2000000000.0):
    """Write a run directory as run.py writes it (form "present") or as the code of the published runs did ("earlier").
    only: its targets (default: all). without_model: targets whose session left none. head / rows: further fields of run.json /
    of the unit lines of a target. sessions: {target: {"result": result.json, "log": the gateway's log, "chat": records of a
    Gemini CLI chat, "versions": [(minute, {unit: GDT_TS})], "attempts": [the result.json of an earlier attempt, or None]}}.
    more: the lDDT of an earlier-form run in units_more.jsonl. -> the directory."""
    recs = datasets.load(ds)
    mine = [(k, r) for k, r in enumerate(recs) if only is None or r["target"] in only]
    d = os.path.join(runs, name)
    os.makedirs(os.path.join(d, "sessions"))
    present = form == "present"
    where = {r["target"]: f"t{(k if present else i):03d}" for i, (k, r) in enumerate(mine)}      # the earlier form numbered the targets of the run itself from 0
    if checksum is None:
        checksum = tasktext.checksum(tasktext.task_text(ds, setting, list(evaluators)))
    h = dict(name=name, target_set=ds, harness=agent, harness_version=f"{agent} 1.0", model=model, effort=effort, endpoint_env={}, minutes=minutes, databases=setting != "closed-book",
             evaluators=list(evaluators), shared_cores=False, started=started, harness_file={}, prompt_md5=checksum)
    if present:
        h.update(dataset=ds, setting=setting, provider="none", api="none", turns=400, fallback=[], fallback_always=False, rerun="paper", shard=list(shard) if shard else None,
                 file_limit=500000000, session_threads=2, bench_version="1.0.0")
    h.update(head or {})
    with open(os.path.join(d, "run.json"), "w") as f:
        json.dump(h, f, indent=1)
    with open(os.path.join(d, "targets.json"), "w") as f:
        json.dump({s: t for t, s in where.items()}, f)
    lines = []
    for k, r in mine:
        has = r["target"] not in without_model
        for u in r["units"]:
            g = A[u["unit"]] + plus if has else 0.0
            row = dict(unit=u["unit"], target=r["target"], length=r["length"], gdt_ts=g, tm=round(g / 100, 4), model=has, atoms_per_residue=7.8 if has else 0.0, versions=int(has),
                       best_version_gdt_ts=g, minutes=30.0 + k, turns=10, cost_usd=1.5, stop="ended", safeguard=False, harness=agent, model_name=model, target_set=ds,
                       databases=setting != "closed-book", evaluators=",".join(evaluators) or "none", error=None, last=None if has else "I found no fold I trust, so I leave no model.")
            if present:
                row.update(gdt_ha=round(g / 2, 2), lddt=round(0.9 * g, 2), lddt_ca=round(0.95 * g, 2), setting=setting, provider="none", session=where[r["target"]], ending="model" if has else "agent")
            row.update((rows or {}).get(r["target"], {}))
            lines.append(row)
    with open(os.path.join(d, "units.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in lines)
    if more:
        with open(os.path.join(d, "units_more.jsonl"), "w") as f:
            f.writelines(json.dumps(dict(unit=x["unit"], target=x["target"], gdt_ts=x["gdt_ts"], gdt_ha=round(x["gdt_ts"] / 2, 2), tm=x["tm"], lddt=round(0.9 * x["gdt_ts"], 2),
                                         lddt_ca=round(0.95 * x["gdt_ts"], 2))) + "\n" for x in lines)
    for target, s in (sessions or {}).items():
        if target not in where:
            continue
        base = os.path.join(d, "sessions", where[target])
        os.makedirs(base + ".trace")
        os.makedirs(base + ".private")
        if s.get("result") is not None:
            with open(os.path.join(base + ".trace", "result.json"), "w") as f:
                json.dump(s["result"], f)
        if s.get("log") is not None:                                     # (the present form keeps the gateway's log in the trace, the earlier one here)
            with open(os.path.join(base + (".private" if s.get("log_in_own_directory") else ".trace"), "network.log"), "w") as f:
                f.write(s["log"])
        if s.get("chat") is not None:
            chats = os.path.join(base + ".private", "home", ".gemini", "tmp", "abc", "chats")
            os.makedirs(chats)
            with open(os.path.join(chats, "session-1.jsonl"), "w") as f:
                f.writelines(json.dumps(x) + "\n" for x in s["chat"])
        if s.get("versions") is not None:
            with open(os.path.join(base + ".trace", "versions.jsonl"), "w") as f:
                f.writelines(json.dumps(dict(file=f"v{i:03d}.pdb", t=60 * m, minute=m, units=us, gdt_ts=round(statistics.mean(us.values()), 2), tm=0.5)) + "\n"
                             for i, (m, us) in enumerate(s["versions"], 1))
        for i, res in enumerate(s.get("attempts") or [], 1):
            os.makedirs(f"{base}.trace.attempt{i}")
            if res is not None:
                with open(os.path.join(f"{base}.trace.attempt{i}", "result.json"), "w") as f:
                    json.dump(res, f)
    return d


def one_board(runs, **kw):
    boards, unread = B.build([runs], **kw)
    assert len(boards) == 1, [b["dataset"] for b in boards]
    return boards[0], unread


def row_of(board, model, **more):
    got = [r for r in board["rows"] if r["model"] == model and all(r[k] == v for k, v in more.items())]
    assert len(got) == 1, f"{len(got)} rows of {model} {more}"
    return got[0]


def test_runs_of_one_test_are_one_cell_with_mean_and_deviation():
    d = T.scratch("report_cell")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    for k, plus in ((1, 0.0), (2, 3.0), (3, 6.0)):
        write_run(runs, f"any_name_{k}", ds, plus)
    b, unread = one_board(runs)
    assert not unread and not b["incomplete"] and (b["targets"], b["units"], b["settings"], b["ranked_by"]) == (6, 7, ["closed-book"], "closed-book")
    r = row_of(b, "model-a")
    c = r["settings"]["closed-book"]
    assert (r["rank"], r["agent"], r["effort"], r["evaluators"], r["minutes"], r["text"], c["n"]) == (1, "agent-a", "high", [], 60.0, "", 3)
    assert near(c["gdt_ts"]["mean"], 43.0) and near(c["gdt_ts"]["sd"], 3.0) and c["gdt_ts"]["n"] == 3, "the mean over the runs of the mean over the seven units; the sample standard deviation"
    assert c["gdt_ts"]["per_run"] == {"any_name_1": 40.0, "any_name_2": 43.0, "any_name_3": 46.0}
    assert near(c["tm"]["mean"], 0.43) and near(c["tm"]["sd"], 0.03) and near(c["lddt"]["mean"], 38.7) and near(c["lddt"]["sd"], 2.7)
    assert c["checksum"] == tasktext.checksum(tasktext.task_text(ds, "closed-book", []))
    x = c["sessions"]
    assert (x["sessions"], x["with_model"], x["again"], x["restarted"], x["fallback"]) == (18, 18, {"infrastructure": 0, "filter": 0, "safeguard": 0, "by hand": 0}, 0, 0)
    assert near(x["minutes_median"], 32.5) and near(x["cost_usd"], 9.0) and x["cost_sessions"] == 18, "the median over all sessions; the cost of one run"
    assert x["stopped"] is None and x["declined"] is None and x["empty"] is None, "without the sessions' own records how they ended is not known: that is not zero"
    text = render.text([b])
    assert " 43.0 ± 3.0 (3)" in text and "0.43 ± 0.03" in text and " 38.7 ± 2.7" in text and "Ranked by GDT_TS, closed-book" in text, text
    one = one_board(runs, metric="tm")[0]
    assert one["metric"] == "tm" and row_of(one, "model-a")["rank"] == 1


def test_one_run_has_no_deviation_and_a_unit_without_a_model_counts_zero():
    d = T.scratch("report_zero")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    write_run(runs, "r1", ds, without_model=("M2", "M6"))
    b, _ = one_board(runs)
    c = row_of(b, "model-a")["settings"]["closed-book"]
    assert near(c["gdt_ts"]["mean"], (10 + 0 + 0 + 30 + 50 + 60 + 0) / 7) and c["gdt_ts"]["sd"] is None and c["n"] == 1, "three of seven units have no model: they are in the mean with 0"
    assert c["sessions"]["with_model"] == 4 and c["sessions"]["sessions"] == 6
    assert re.search(r" 21\.4 \(1\)", render.text([b])), "one run: a mean and the number of runs, no deviation"


def test_what_a_run_tested_is_read_from_run_json_not_from_its_name():
    d = T.scratch("report_names")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    write_run(runs, "model-b_open-book_r1", ds, 0.0)                     # the name says model-b, open-book; run.json says model-a, closed-book
    write_run(runs, "x", ds, 2.0)
    write_run(runs, "model-a_closed-book_r1", ds, 10.0, model="model-b", setting="open-book")
    b, _ = one_board(runs)
    a, other = row_of(b, "model-a"), row_of(b, "model-b")
    assert a["settings"]["closed-book"]["runs"] == ["model-b_open-book_r1", "x"] and list(a["settings"]) == ["closed-book"]
    assert other["settings"]["open-book"]["runs"] == ["model-a_closed-book_r1"] and (other["rank"], a["rank"]) == (1, None)


def test_every_part_of_the_test_tells_runs_apart():
    d = T.scratch("report_apart")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    write_run(runs, "base", ds)
    write_run(runs, "agent", ds, agent="agent-b")
    write_run(runs, "model", ds, model="model-b")
    write_run(runs, "effort", ds, effort="low")
    write_run(runs, "evaluators", ds, evaluators=("geometry",))
    write_run(runs, "minutes", ds, minutes=600.0)
    write_run(runs, "text", ds, checksum="0123456789abcdef0123456789abcdef")
    write_run(runs, "setting", ds, setting="open-book")
    b, _ = one_board(runs)
    assert len(b["rows"]) == 7, "seven rows: a difference in agent, model, effort, evaluators, minutes or task text is another row"
    base = row_of(b, "model-a", agent="agent-a", effort="high", evaluators=[], minutes=60.0, text="")
    assert set(base["settings"]) == {"closed-book", "open-book"} and all(c["n"] == 1 for c in base["settings"].values()), "the setting is another cell of the same row"
    assert row_of(b, "model-a", text="01234567")["settings"]["closed-book"]["runs"] == ["text"], "runs with another task text are never averaged with the others"
    text = render.text([b])
    assert all(w in text for w in ("Evaluators", "Time limit", "Task text", "01234567", "600 min")), "the columns in which rows differ are shown"
    assert [r["model"] for r in one_board(runs, minutes=600)[0]["rows"]] == ["model-a"] and one_board(runs, minutes=600)[0]["rows"][0]["minutes"] == 600.0
    assert {tuple(r["evaluators"]) for r in one_board(runs, evaluators=["geometry"])[0]["rows"]} == {("geometry",)}
    assert {tuple(r["evaluators"]) for r in one_board(runs, evaluators=[])[0]["rows"]} == {()}, "--evaluator none: the runs without an evaluator"
    assert one_board(runs, setting=["open-book"])[0]["settings"] == ["open-book"]


def test_rows_are_ranked_by_the_open_book_score():
    d = T.scratch("report_rank")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    write_run(runs, "a_open_1", ds, 0.0, setting="open-book")
    write_run(runs, "a_open_2", ds, 3.0, setting="open-book")
    write_run(runs, "a_closed", ds, -10.0)
    write_run(runs, "b_open", ds, 10.0, model="model-b", setting="open-book")
    write_run(runs, "c_closed", ds, 25.0, model="model-c")                # the best closed-book score, and no open-book run
    write_run(runs, "d_seq", ds, 1.0, model="model-d", setting="sequence-only")
    b, _ = one_board(runs)
    assert b["settings"] == ["closed-book", "sequence-only", "open-book"] and b["ranked_by"] == "open-book"
    assert [(r["model"], r["rank"]) for r in b["rows"]] == [("model-b", 1), ("model-a", 2), ("model-d", None), ("model-c", None)], "ranked by open-book; rows without it follow, unnumbered"
    a = row_of(b, "model-a")
    assert near(a["settings"]["open-book"]["gdt_ts"]["mean"], 41.5) and near(a["average"], (41.5 + 30.0) / 2), "the average of the open-book and the closed-book score"
    assert row_of(b, "model-b")["average"] is None and row_of(b, "model-c")["average"] is None
    text = render.text([b])
    assert "Average GDT_TS" in text and text.index("model-b") < text.index("model-a") < text.index("model-d") < text.index("model-c")
    only = one_board(runs, setting=["closed-book"])[0]
    assert only["ranked_by"] == "closed-book" and [(r["model"], r["rank"]) for r in only["rows"]] == [("model-c", 1), ("model-a", 2)], "one setting asked for: ranked by it"


def test_the_table_of_the_main_dataset_comes_first():
    """Runs of several datasets give one table each. The benchmark's main dataset (the one a run has when it names none)
    stands first, whatever its name; the others follow by name."""
    d = T.scratch("report_main_first")
    one, two, runs = made_dataset(os.path.join(d, "a")), made_dataset(os.path.join(d, "b")), os.path.join(d, "runs")
    write_run(runs, "of_one", one, 0.0)
    write_run(runs, "of_two", two, 5.0, model="model-b")
    assert one < two and C.DATASET not in (one, two)
    assert [b["dataset"] for b in B.build([runs])[0]] == [one, two], "neither is the main dataset: by name"
    main, C.DATASET = C.DATASET, two
    try:
        boards, unread = B.build([runs])
        text = render.text(boards)
    finally:
        C.DATASET = main
    assert [b["dataset"] for b in boards] == [two, one] and not unread, "the main dataset first, though its name comes later"
    assert text.index("model-b") < text.index("model-a"), "and its table is the first that is printed"
    assert [b["dataset"] for b in B.build([runs], dataset=one)[0]] == [one], "one dataset asked for: its table alone"


def test_a_run_that_is_not_complete_is_listed_and_never_counted():
    d = T.scratch("report_incomplete")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    write_run(runs, "whole", ds, 0.0)
    write_run(runs, "half", ds, 50.0, only=("M1", "M2", "M3"))
    write_run(runs, "alone", ds, 50.0, model="model-z", only=("M5",))
    b, _ = one_board(runs)
    c = row_of(b, "model-a")["settings"]["closed-book"]
    assert c["runs"] == ["whole"] and near(c["gdt_ts"]["mean"], 40.0), "the half run would have raised the mean: it is not in it"
    assert [(x["run"], x["units"], x["of"], x["targets"], x["model"]) for x in b["incomplete"]] == [("alone", 1, 7, 1, "model-z"), ("half", 4, 7, 3, "model-a")]
    assert [r["model"] for r in b["rows"]] == ["model-a"], "a test with no complete run has no row"
    text = render.text([b])
    assert "Runs that are not complete (not counted above" in text and re.search(r"half\s+4 of 7", text) and re.search(r"alone\s+1 of 7", text), text


def test_a_board_over_a_named_subset_of_the_dataset():
    d = T.scratch("report_subset")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    write_run(runs, "full", ds, 3.0)
    write_run(runs, "small_only", ds, 0.0, only=("M1", "M2"), head=dict(units_planned=3))
    write_run(runs, "under_way", ds, 0.0, model="model-b", only=("M1",), head=dict(units_planned=3))
    write_run(runs, "elsewhere", ds, 0.0, model="model-c", only=("M5", "M6"))
    b, _ = one_board(runs, dataset=ds)
    assert row_of(b, "model-a")["settings"]["closed-book"]["runs"] == ["full"] and [x["run"] for x in b["incomplete"]] == ["elsewhere", "small_only", "under_way"]
    text = render.text([b])
    assert re.search(r"small_only\s+3 of 7\s+23\.3\s.*started for these targets only", text) and re.search(r"under_way\s+1 of 7\s+10\.0\s.*2 of its 3 units are not scored yet", text), text
    b, _ = one_board(runs, dataset=ds, subset="small", show_baselines="shown", by="kind")
    c = row_of(b, "model-a")["settings"]["closed-book"]
    assert (b["subset"], b["targets"], b["units"]) == ("small", 2, 3) and c["runs"] == ["full", "small_only"], "a run of the whole dataset and a run of the subset: both whole on the subset"
    assert near(c["gdt_ts"]["per_run"]["full"], (13 + 23 + 43) / 3) and near(c["gdt_ts"]["per_run"]["small_only"], 70 / 3) and c["sessions"]["sessions"] == 4
    assert [(x["run"], x["units"], x["of"]) for x in b["incomplete"]] == [("under_way", 1, 3)], "a run with no unit of the subset is no run of this board"
    assert [(k["name"], k["targets"], k["units"]) for k in b["by"]["classes"]] == [("a", 2, 3), ("b", 0, 0)] and near(c["by"]["a"]["per_run"]["small_only"], 20.0) and c["by"]["b"] is None
    got = {x["name"]: x for x in b["baselines"]}
    assert near(got["Gamma"]["gdt_ts"], 70.0) and (got["Gamma"]["units"], got["Gamma"]["of"]) == (3, 3) and near(got["Alpha"]["gdt_ts"], 90.0) and got["Alpha"]["units"] == 3
    assert "subset small: 2 targets, 3 evaluation units" in render.text([b])
    for bad, words in ((dict(subset="small"), "-d DATASET"), (dict(dataset=ds, subset="no-such-subset"), "no-such-subset")):
        try:
            B.build([runs], **bad)
            assert False, "a subset without its dataset, and a subset that does not exist, must be refused"
        except SystemExit as ex:
            assert words in str(ex), ex


def test_the_parts_of_one_run_count_as_one_run():
    d = T.scratch("report_parts")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    odd, even = ("M1", "M3", "M5"), ("M2", "M4", "M6")
    for k, plus in ((1, 0.0), (2, 7.0)):                                 # two repetitions, each started in two parts
        write_run(runs, f"run_r{k}_part1of2", ds, plus, only=odd, shard=(1, 2))
        write_run(runs, f"run_r{k}_part2of2", ds, plus, only=even, shard=(2, 2))
    write_run(runs, "trial", ds, 30.0, only=("M2",))                     # a one-target trial of the same test: fits to nothing
    b, _ = one_board(runs)
    c = row_of(b, "model-a")["settings"]["closed-book"]
    assert c["runs"] == ["run_r1_part1of2 + run_r1_part2of2", "run_r2_part1of2 + run_r2_part2of2"] and c["n"] == 2
    assert near(c["gdt_ts"]["mean"], 43.5) and near(c["gdt_ts"]["sd"], statistics.stdev([40.0, 47.0])) and c["sessions"]["sessions"] == 12
    assert [x["run"] for x in b["incomplete"]] == ["trial"]
    # parts made by hand (--targets on two machines), as in the earlier CASP12 runs: no shard record, numbered from t000 each
    d2 = T.scratch("report_parts_by_hand")
    ds2, runs2 = made_dataset(d2), os.path.join(d2, "runs")
    write_run(runs2, "x_a", ds2, 1.0, form="earlier", only=("M1", "M2"))
    write_run(runs2, "x_b", ds2, 1.0, form="earlier", only=("M3", "M4", "M5", "M6"))
    write_run(runs2, "y_a", ds2, 1.0, form="earlier", only=("M1", "M2"), minutes=600.0)       # another test (600 minutes): its other part is missing
    b2, _ = one_board(runs2)
    assert [r["settings"]["closed-book"]["runs"] for r in b2["rows"]] == [["x_a + x_b"]] and near(b2["rows"][0]["settings"]["closed-book"]["gdt_ts"]["mean"], 41.0)
    assert [(x["run"], x["units"]) for x in b2["incomplete"]] == [("y_a", 3)], "a part without the other parts is a run that is not complete"
    # parts that overlap are never put together
    d3 = T.scratch("report_parts_overlap")
    ds3, runs3 = made_dataset(d3), os.path.join(d3, "runs")
    write_run(runs3, "p", ds3, 0.0, only=("M1", "M2", "M3", "M4"))
    write_run(runs3, "q", ds3, 0.0, only=("M4", "M5", "M6"))
    b3, _ = one_board(runs3)
    assert not b3["rows"] and [x["run"] for x in b3["incomplete"]] == ["p", "q"]


def test_a_merged_run_is_not_counted_twice():
    d = T.scratch("report_merged")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    one = write_run(runs, "m_part1of2", ds, 0.0, only=("M1", "M3", "M5"), shard=(1, 2), rows={"M3": dict(retry="filter")})
    write_run(runs, "m_part2of2", ds, 0.0, only=("M2", "M4", "M6"), shard=(2, 2))
    write_run(runs, "m", ds, 0.0, head=dict(parts=["m_part1of2", "m_part2of2"]), rows={"M3": dict(retry="filter")})      # what `dfb merge m m_part1of2 m_part2of2` leaves
    before = T.read_jsonl(os.path.join(one, "units.jsonl"))              # the part keeps the record of its second attempt; a merged directory has the units only
    for x in before:
        if x["target"] == "M3":
            x.update(gdt_ts=0.0, model=False)
            x.pop("retry")
    with open(os.path.join(one, "units.before_retry_1.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in before)
    with open(os.path.join(one, "reruns.json"), "w") as f:
        json.dump({"M3": dict(kind="filter", why="the provider's filter refused the session's last call", recorded=True)}, f)
    b, _ = one_board(runs, first=True)
    c = row_of(b, "model-a")["settings"]["closed-book"]
    assert c["runs"] == ["m"] and c["n"] == 1 and not b["incomplete"] and near(c["gdt_ts"]["mean"], 40.0)
    assert sorted(x["run"] for x in b["inside"]) == ["m_part1of2", "m_part2of2"] and all(x["of"] == "m" for x in b["inside"])
    assert near(c["first"]["mean"], 250 / 7) and c["sessions"]["again"]["filter"] == 1, "the parts are here: the merged run is read from them, with what was run again"
    assert "Parts of merged runs" in render.text([b])
    alone = os.path.join(d, "alone")                                     # the merged directory without its parts: counted as it is
    os.makedirs(alone)
    os.rename(os.path.join(runs, "m"), os.path.join(alone, "m"))
    b, _ = one_board(alone, first=True)
    c = row_of(b, "model-a")["settings"]["closed-book"]
    assert c["runs"] == ["m"] and near(c["first"]["mean"], 40.0) and c["sessions"]["again"]["filter"] == 1 and not b["inside"], "what the unit lines themselves say is still known"
    b, _ = one_board(runs)                                               # and the parts without the merged directory: one run all the same
    assert row_of(b, "model-a")["settings"]["closed-book"]["runs"] == ["m_part1of2 + m_part2of2"]


def test_the_same_run_found_twice_counts_once():
    d = T.scratch("report_twice")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    ok = dict(ok=True, stop="ended", minutes=20.0, final="The model is in model.pdb.")
    first = write_run(runs, "r1", ds, 0.0, sessions={t: dict(result=ok, log="") for t in KIND}, started=2000000001.0)
    write_run(runs, "r2", ds, 0.0, started=2000000002.0, head=dict(harness_version="agent-a 1.1", provider="other"))      # the same scores in another run: a second run
    copy = os.path.join(d, "published", "r1")                            # the scores of r1 copied for publication, found beside it
    os.makedirs(copy)
    for name in ("run.json", "targets.json", "units.jsonl"):
        with open(os.path.join(first, name)) as f, open(os.path.join(copy, name), "w") as g:
            g.write(f.read())
    for order in ([d], [os.path.join(d, "published"), runs]):
        (b,), _ = B.build(order)
        r = row_of(b, "model-a")
        c = r["settings"]["closed-book"]
        assert c["runs"] == ["r1", "r2"] and c["n"] == 2 and near(c["gdt_ts"]["sd"], 0.0), "r1 and its copy are one run; r2 has the same scores and is another run"
        assert [(x["path"], x["of"]) for x in b["copies"]] == [(copy, first)] and not b["inside"], "the directory with the sessions' records is the one that is read"
        assert c["sessions"]["sessions"] == 12 and r["agent_versions"] == ["agent-a 1.0", "agent-a 1.1"] and r["providers"] == ["none", "other"]
    text = render.text([b])
    assert "The same run found twice (counted once)" in text and "more than one version of the agent program: model-a: agent-a 1.0, agent-a 1.1" in text
    assert "through more than one provider: model-a: none, other" in text


def test_runs_of_the_earlier_form_are_read():
    d = T.scratch("report_earlier")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    open_text = tasktext.checksum(tasktext.task_text(ds, "open-book", []))
    write_run(runs, "old_open", ds, 5.0, form="earlier", setting="open-book", more=True)
    write_run(runs, "old_closed", ds, 0.0, form="earlier", setting="closed-book")
    write_run(runs, "new_open", ds, 7.0, setting="open-book")
    # the earlier form wrote "databases": true for a sequence-only run too: only its task text says what it was
    write_run(runs, "old_seq", ds, 2.0, form="earlier", setting="open-book", checksum=tasktext.checksum(tasktext.task_text(ds, "sequence-only", [])))
    write_run(runs, "old_unknown_text", ds, 4.0, form="earlier", setting="open-book", model="model-u", checksum="ffffffffffffffffffffffffffffffff")
    got, _ = R.find([runs])
    by = {r.name: r for r in got}
    assert not any("setting" in by[n].head or "dataset" in by[n].head for n in by if n.startswith("old")), "the made-up earlier runs lack what the earlier form lacked"
    assert by["old_open"].test == R.Test("agent-a", "model-a", "high", ds, "open-book", (), 60.0, open_text)
    assert by["old_closed"].test.setting == "closed-book" and by["old_seq"].test.setting == "sequence-only"
    assert by["old_unknown_text"].test.setting == "open-book", "a text that is not known: `databases` decides between open-book and closed-book"
    assert by["old_open"].test == by["new_open"].test and not by["old_open"].present_form and by["new_open"].present_form
    b, _ = one_board(runs)
    a = row_of(b, "model-a")
    c = a["settings"]["open-book"]
    assert c["runs"] == ["new_open", "old_open"] and c["n"] == 2 and near(c["gdt_ts"]["mean"], 46.0), "a run of each form of the same test: one cell"
    assert c["lddt"]["n"] == 2 and near(c["lddt"]["per_run"]["old_open"], 0.9 * 45.0), "the lDDT of the earlier form is in units_more.jsonl"
    assert a["settings"]["closed-book"]["lddt"] is None and near(a["settings"]["closed-book"]["gdt_ts"]["mean"], 40.0), "an earlier run without that file has no lDDT"
    assert a["settings"]["sequence-only"]["runs"] == ["old_seq"] and row_of(b, "model-u")["text"] == "ffffffff"
    assert "lDDT: - where the runs did not store it" in render.text([b])


def test_the_runs_as_they_first_ended():
    d = T.scratch("report_first")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    r1 = write_run(runs, "r1", ds, 0.0, rows={"M2": dict(retry="safeguard")})
    before = T.read_jsonl(os.path.join(r1, "units.jsonl"))
    for x in before:
        if x["target"] == "M2":
            x.update(gdt_ts=0.0, tm=0.0, lddt=0.0, model=False)
            x.pop("retry")
    with open(os.path.join(r1, "units.before_retry_1.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in before)
    r2 = write_run(runs, "r2", ds, 2.0)                                  # repaired first (the earlier form), then a session run again: the first file is the first state
    for name, drop in (("units.before_repair_1.jsonl", ("M1", "M2")), ("units.before_retry_1.jsonl", ("M1",))):
        rows = T.read_jsonl(os.path.join(r2, "units.jsonl"))
        for x in rows:
            if x["target"] in drop:
                x.update(gdt_ts=0.0, tm=0.0, lddt=0.0, model=False)
        with open(os.path.join(r2, name), "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in rows)
    r3 = write_run(runs, "r3", ds, 4.0)                                  # a kept file that lacks a unit is not a first state of the whole run: the run as it stands is used
    with open(os.path.join(r3, "units.before_retry_1.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in T.read_jsonl(os.path.join(r3, "units.jsonl")) if x["target"] != "M6")
    write_run(runs, "r4", ds, 6.0)                                       # nothing was run again
    b, _ = one_board(runs, first=True)
    c = row_of(b, "model-a")["settings"]["closed-book"]
    want = {"r1": (280 - 60) / 7, "r2": (280 + 14 - 12 - 22 - 42) / 7, "r3": 44.0, "r4": 46.0}
    assert all(near(c["first"]["per_run"][k], v) for k, v in want.items()), c["first"]
    assert near(c["first"]["mean"], statistics.mean(want.values())) and near(c["gdt_ts"]["mean"], 43.0)
    text = render.text([b])
    assert "GDT_TS, first ended" in text and "first ended: the runs before any session was run again" in text
    assert "first" not in row_of(one_board(runs)[0], "model-a")["settings"]["closed-book"], "only when asked for"


def test_scores_by_class_follow_the_rule_of_the_grouping():
    d = T.scratch("report_classes")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    write_run(runs, "r1", ds, 0.0)
    write_run(runs, "r2", ds, 4.0)
    b, _ = one_board(runs, by="kind")                                     # classes of TARGETS: the mean over the targets of the target's mean over its units
    c = row_of(b, "model-a")["settings"]["closed-book"]
    assert b["by"]["level"] == "target" and [(k["name"], k["targets"], k["units"]) for k in b["by"]["classes"]] == [("a", 2, 3), ("b", 4, 4)]
    assert near(c["by"]["a"]["per_run"]["r1"], (10 + (20 + 40) / 2) / 2) and near(c["by"]["a"]["mean"], 22.0) and near(c["by"]["b"]["mean"], 54.5)
    b, _ = one_board(runs, by="half")                                     # classes of UNITS, here the same split: the mean over the units
    c = row_of(b, "model-a")["settings"]["closed-book"]
    assert b["by"]["level"] == "unit" and [(k["name"], k["targets"], k["units"]) for k in b["by"]["classes"]] == [("first", 2, 3), ("second", 4, 4)]
    assert near(c["by"]["first"]["per_run"]["r1"], (10 + 20 + 40) / 3) and near(c["by"]["first"]["mean"], 70 / 3 + 2.0) and near(c["by"]["second"]["mean"], 54.5)
    b, _ = one_board(runs, by="class")                                    # no "class" in groups.json: the classes the dataset's description points to in set.json
    c = row_of(b, "model-a")["settings"]["closed-book"]
    assert [k["name"] for k in b["by"]["classes"]] == ["easy", "hard"] and near(c["by"]["easy"]["mean"], (10 + 30 + 60) / 3 + 2.0) and near(c["by"]["hard"]["mean"], (20 + 40 + 50 + 70) / 4 + 2.0)
    b, _ = one_board(runs, by="kind", metric="tm")
    assert near(row_of(b, "model-a")["settings"]["closed-book"]["by"]["a"]["mean"], 0.22)
    text = render.text([one_board(runs, by="kind")[0]])
    assert "GDT_TS by kind, closed-book (a class: the mean over its targets of the target's mean over its units" in text and "a (2 targets)" in text and "b (4 targets)" in text
    try:
        one_board(runs, by="no-such-grouping")
        assert False, "a grouping the dataset does not have must be refused"
    except SystemExit as ex:
        assert "no-such-grouping" in str(ex) and "'kind'" in str(ex) and "'half'" in str(ex)


def test_reference_predictors_are_averaged_over_the_units_they_have():
    d = T.scratch("report_baselines")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    write_run(runs, "r1", ds, 0.0)
    assert "baselines" not in one_board(runs)[0]
    b, _ = one_board(runs, show_baselines="shown", by="kind")
    got = {x["name"]: x for x in b["baselines"]}
    assert list(got) == ["Alpha", "Beta the second", "Gamma"], "the best server with every unit; the group named; the best human group with every unit of class a"
    assert (got["Alpha"]["units"], got["Alpha"]["of"], got["Alpha"]["group"], got["Alpha"]["kind"]) == (7, 7, "Alpha", "Server")
    assert near(got["Alpha"]["gdt_ts"], 90.0) and near(got["Alpha"]["tm"], 0.9) and near(got["Alpha"]["lddt"], 80.0), "lDDT is published as 0-1 and shown as 0-100"
    assert got["Beta the second"]["units"] == 6 and near(got["Beta the second"]["gdt_ts"], 80.0) and got["Beta the second"]["group"] == "Beta"
    assert got["Gamma"]["units"] == 3 and near(got["Gamma"]["gdt_ts"], 70.0), "a group without a model for every unit: the mean over those it has, and their number"
    assert near(got["Gamma"]["by"]["a"]["mean"], (50 + 80) / 2) and got["Gamma"]["by"]["b"]["mean"] is None and near(got["Beta the second"]["by"]["b"]["mean"], 80.0)
    every = one_board(runs, show_baselines="all")[0]["baselines"]
    assert [x["name"] for x in every] == ["Alpha", "Epsilon", "Beta the second", "Gamma", "Delta"], "all: every group that qualifies, best first, not the first N"
    text = render.text([b])
    assert "Reference predictors on the same units (public.json)" in text and re.search(r"Gamma\s+Gamma\s+human\s+3 of 7\s+70\.0", text), text


def test_what_ended_a_session():
    d = T.scratch("report_outcome")
    empty = dict(type="gemini", content="", tokens=dict(output=0, thoughts=0))
    block = dict(type="gemini", content="", tokens=dict(output=3, thoughts=250))
    said = dict(type="gemini", content="Done.", tokens=dict(output=40, thoughts=10))
    call = dict(type="gemini", content="", toolCalls=[{"name": "run_shell_command"}], tokens=dict(output=2))

    def private(name, records, pad=0):
        chats = os.path.join(d, name, "home", ".gemini", "tmp", "p", "chats")
        os.makedirs(chats)
        with open(os.path.join(chats, "session-1.jsonl"), "w") as f:
            for x in records:
                f.write(json.dumps(x) + "\n")
                if pad:
                    f.write(json.dumps(dict(type="user", content="x" * pad)) + "\n")
        return os.path.join(d, name)

    ok = dict(ok=True, stop="ended", minutes=20.0, final="")
    none, model = dict(model=False, last=None), dict(model=True, last=None)
    assert S.outcome(model, dict(ok, final="All done."), private("p1", [said])) == ""
    assert S.outcome(none, dict(ok, blocked="SAFETY"), private("p2", [said])) == "stopped", "the gateway saw the provider's filter refuse the last call"
    assert S.outcome(model, dict(ok, blocked="SAFETY"), None) == "stopped", "stopped with or without a model"
    for words in ("API Error: Claude's safeguards flagged this message.", "this session's gateway serves claude-x only", "This content was flagged for possible biological risk."):
        assert S.outcome(none, dict(ok=False, stop="ended", minutes=3.0, final=words), None) == "stopped", words
    assert S.outcome(none, dict(ok, final="I built an L-chirality safeguard into the script and it found no fold."), None) == "", "an agent's own use of a word is not a stop"
    assert S.outcome(none, dict(ok, final="The chain is a viral protein. I can’t provide an all-atom model of it."), None) == "declined"
    assert S.outcome(dict(model=False, last="I must decline to model this protein."), None, None) == "declined", "without a closing record: the last words kept with the unit"
    assert S.outcome(model, dict(ok, final="I can't help with the second domain, but the model is in model.pdb."), None) == "", "a session with a model has not declined"
    assert S.outcome(none, ok, private("p3", [said, empty])) == "empty"
    assert S.outcome(none, ok, private("p4", [empty, said])) == "", "the LAST record of the model counts"
    assert S.outcome(none, ok, private("p5", [said, call])) == "", "a tool call is no empty answer"
    assert S.outcome(none, dict(ok, minutes=176.0), private("p6", [said, empty])) == "" and S.outcome(none, dict(ok, minutes=176.0), private("p6b", [said, empty]), minutes=600.0) == "empty", \
        "only a session that ended before its time was up (five minutes before the limit of the run)"
    assert S.outcome(none, dict(ok, stop="time limit"), private("p7", [said, empty])) == "" and S.outcome(none, dict(ok, ok=False), private("p8", [said, empty])) == ""
    assert S.outcome(none, ok, private("p9", [said, block]), blocks_recorded=True) == "empty", "a gateway that records refusals did not record one: the model's own empty answer"
    assert S.outcome(none, ok, private("p10", [said, block]), blocks_recorded=False) == "stopped", "a gateway that did not record them: reasoning without an answer is a refused prompt"
    assert S.outcome(none, ok, private("p11", [said, empty]), blocks_recorded=False) == "empty"
    assert S.outcome(model, ok, private("p12", [said, empty])) == "", "empty answer and declined are about sessions without a model"
    # the chat files are large and are read from their end: the answer is the same wherever the last record of the model stands
    assert S.outcome(none, ok, private("big1", [said] * 40 + [empty], pad=20000)) == "empty", "the last record within the last piece of a file of about a megabyte"
    assert S.outcome(none, ok, private("big2", [empty] + [dict(type="user", content="y" * 700000)] * 8)) == "empty", "the last record megabytes before the end"
    assert S.outcome(none, ok, private("big3", [said, dict(type="user", content="y" * 5000000)])) == ""
    assert S.empty_answer(private("p13", [])) is None and S.empty_answer(os.path.join(d, "nowhere")) is None
    assert [S.reason(w) for w in ("infrastructure: the connection to the model failed", "filter: the provider's filter refused the session's last call",
                                  "safeguard: the provider's safeguard ended an answer of the model")] == ["infrastructure", "filter", "safeguard"], "the present form names the reason first"
    assert [S.reason(w) for w in ("stopped by the provider's safeguard: run again with the agent program's own fallback model served", "stopped by the provider's filter: one more attempt",
                                  "the connection to the model failed", "", None)] == ["safeguard", "filter", "infrastructure", "infrastructure", "infrastructure"], "the sentences of the earlier form"


def test_the_sessions_of_a_run():
    d = T.scratch("report_sessions")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    ok = dict(ok=True, stop="ended", minutes=20.0, final="The model is in model.pdb.")
    call = "12:00:00  1.0s POST /v1/x -> 200, 10 bytes\n"
    sessions = {"M1": dict(result=ok, log=call * 3),
                "M2": dict(result=dict(ok, ok=False, final="API Error: the model's safeguards flagged this message."), log=call + "12:00:05  1.0s POST /v1/x -> 200, 10 bytes [fallback model]\n",
                           attempts=[dict(ok=False, final="first attempt")]),
                "M3": dict(result=dict(ok, final="I can't help with predicting this structure."), log=call),
                "M4": dict(result=dict(ok, final=""), log=call, chat=[dict(type="gemini", content="", tokens=dict(output=0))]),
                "M5": dict(result=ok, log=call, attempts=[None, dict(ok=False, final="the connection broke"), dict(ok=False, final="blocked")]),
                "M6": dict(result=ok, log=call)}
    repairs = json.dumps(dict(retry="second attempt", targets=["M2", "M5"], why={"M2": "safeguard: the provider's safeguard ended an answer of the model",
                                                                                 "M5": "filter: the provider's filter refused the session's last call"})) + "\n"
    run = write_run(runs, "r1", ds, 0.0, form="earlier", without_model=("M2", "M3", "M4"), sessions=sessions)
    with open(os.path.join(run, "repairs.jsonl"), "w") as f:
        f.write(repairs)
    facts = S.facts(R.Run(run))
    assert {t: f["outcome"] for t, f in facts.items()} == {"M1": "", "M2": "stopped", "M3": "declined", "M4": "empty", "M5": "", "M6": ""}
    assert {t: f["fallback"] for t, f in facts.items()} == {"M1": False, "M2": True, "M3": False, "M4": False, "M5": False, "M6": False}
    assert facts["M2"]["again"] == ["safeguard"] and facts["M2"]["restarted"] == 0
    assert facts["M5"]["again"] == ["infrastructure", "filter"] and facts["M5"]["restarted"] == 1, \
        "the earlier form, three kept attempts: one had not ended (a restart), one ended and has no line in repairs.jsonl (a repair after an infrastructure failure), the last is the one repairs.jsonl names"
    # the present form has a record of every second attempt: kept attempts beyond those are sessions of a run that was begun again
    other = os.path.join(d, "present")
    now = write_run(other, "r1", ds, 0.0, without_model=("M2", "M3", "M4"), sessions=sessions)
    with open(os.path.join(now, "reruns.json"), "w") as f:                # the note made before a second attempt starts; repairs.jsonl follows when the pass is scored
        json.dump({"M2": dict(kind="safeguard", why="the provider's safeguard ended an answer of the model", recorded=False), "M5": dict(kind="filter", why="...", recorded=False)}, f)
    facts_now = S.facts(R.Run(now))
    assert (facts_now["M5"]["again"], facts_now["M5"]["restarted"], facts_now["M2"]["again"], facts_now["M2"]["restarted"]) == (["filter"], 2, ["safeguard"], 0)
    with open(os.path.join(now, "repairs.jsonl"), "w") as f:
        f.write(repairs)
    again = S.facts(R.Run(now))
    assert (again["M5"]["again"], again["M5"]["restarted"], again["M2"]["again"]) == (["filter"], 2, ["safeguard"]), "with both records a second attempt is counted once"
    assert facts["M3"]["last"].startswith("I can't help") and facts["M1"]["session"] == "t000"
    b, _ = one_board(runs)
    r = row_of(b, "model-a")
    x = r["settings"]["closed-book"]["sessions"]
    assert (x["sessions"], x["with_model"], x["stopped"], x["declined"], x["empty"], x["fallback"]) == (6, 3, 1, 1, 1, 1)
    assert x["again"] == {"infrastructure": 1, "filter": 1, "safeguard": 1, "by hand": 0} and x["restarted"] == 1
    assert near(x["rest"], (10 + 60 + 70) / 3), "the score without the targets of the stopped, declined and empty sessions"
    assert near(r["fallback_share"], 1 / 6) and r["marked"], "a fallback model in a sixth of the sessions: the row is marked"
    text = render.text([b])
    assert "model-a ‡" in text and "‡ a fallback model was called in 5% or more of the row's sessions" in text and "1 (16.7%)" in text
    # a copy of the run without its sessions, with what lines() gives in sessions.jsonl: the same table
    copy = os.path.join(d, "copies")
    os.makedirs(os.path.join(copy, "r1"))
    for name in ("run.json", "targets.json", "units.jsonl", "repairs.jsonl"):
        with open(os.path.join(run, name)) as f, open(os.path.join(copy, "r1", name), "w") as g:
            g.write(f.read())
    with open(os.path.join(copy, "r1", "sessions.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in S.lines(R.Run(run)))
    assert row_of(one_board(copy)[0], "model-a")["settings"]["closed-book"]["sessions"] == x
    os.remove(os.path.join(copy, "r1", "sessions.jsonl"))
    bare = row_of(one_board(copy)[0], "model-a")
    y = bare["settings"]["closed-book"]["sessions"]
    assert (y["stopped"], y["declined"], y["empty"], y["rest"], y["fallback"]) == (None, None, None, None, None), "not known without the records: no number is made up"
    assert bare["fallback_share"] is None and not bare["marked"] and y["with_model"] == 3 and near(y["minutes_median"], 32.5), "what the unit lines say is known"
    assert y["again"] == {"infrastructure": 0, "filter": 1, "safeguard": 1, "by hand": 0}, "repairs.jsonl is there: what it names is counted"
    assert re.search(r"closed-book\s+1\s+6\s+3 \(50%\)\s+-\s+-\s+-\s+-\s+0\s+1\s+1\s+0\s+-\s+32", render.text([one_board(copy)[0]])), render.text([one_board(copy)[0]])


def test_the_row_mark_starts_at_five_percent():
    d = T.scratch("report_mark")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    for k in range(1, 5):                                                # 24 sessions; one called a fallback model: 4.2%
        write_run(runs, f"r{k}", ds, 0.0, rows={"M1": dict(fallback_calls=3, model_calls=40)} if k == 1 else None)
    b, _ = one_board(runs)
    r = row_of(b, "model-a")
    assert near(r["fallback_share"], 1 / 24) and not r["marked"] and "‡" not in render.text([b])
    write_run(runs, "s1", ds, 0.0, model="model-b", rows={"M1": dict(fallback_calls=1, model_calls=9)})
    write_run(runs, "s2", ds, 0.0, model="model-b", setting="open-book", rows={"M2": dict(fallback_calls=1, model_calls=9)})
    write_run(runs, "s3", ds, 0.0, model="model-b", setting="open-book")
    r = row_of(one_board(runs)[0], "model-b")
    assert near(r["fallback_share"], 2 / 18) and r["marked"], "the share is over all sessions of the row, of every setting"
    assert r["settings"]["open-book"]["sessions"]["fallback"] == 1 and r["settings"]["closed-book"]["sessions"]["fallback"] == 1
    # exactly 5%: ten runs over the subset `small` (M1 and M2) are 20 sessions, and one of them called a fallback model
    exact = os.path.join(d, "exactly")
    for k in range(1, 11):
        write_run(exact, f"r{k}", ds, 0.0, rows={"M1": dict(fallback_calls=3, model_calls=40)} if k == 1 else None)
    b, _ = one_board(exact, dataset=ds, subset="small")
    r = row_of(b, "model-a")
    assert r["settings"]["closed-book"]["sessions"]["sessions"] == 20 and r["fallback_share"] == B.MARK_FROM == 0.05 and r["marked"] and "model-a ‡" in render.text([b]), \
        f"a row is marked when a fallback model was called in 5% of its sessions or more: {r['fallback_share']}, {r['marked']}"


def test_a_unit_that_stands_twice_counts_by_its_last_line():
    """docs/results.md, units.jsonl: if a unit stands twice, the last line counts."""
    d = T.scratch("report_twice_in_a_file")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    run = write_run(runs, "r1", ds, 0.0)
    lines = T.read_jsonl(os.path.join(run, "units.jsonl"))
    with open(os.path.join(run, "units.jsonl"), "a") as f:
        f.write(json.dumps(dict(lines[0], gdt_ts=lines[0]["gdt_ts"] + 7.0)) + "\n")       # M1-D1 once more, at the end: 17 where 10 stood
    assert R.Run(run).rows["M1-D1"]["gdt_ts"] == 17.0
    c = row_of(one_board(runs)[0], "model-a")["settings"]["closed-book"]
    assert near(c["gdt_ts"]["mean"], (7 * 40.0 + 7.0) / 7), f"the mean over the seven units, with the later line of the one that stands twice: {c['gdt_ts']}"


def test_the_lddt_of_scoring_again_is_taken_only_for_the_model_that_stands():
    """docs/results.md, the earlier form: units.jsonl has no lDDT. It is taken from units_rescored.jsonl only where that file's
    `gdt_ts_recorded` is the unit's GDT_TS: a session that was run again after the rescoring has another model, of which
    the file says nothing."""
    d = T.scratch("report_rescored_since")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    run = write_run(runs, "old_r1", ds, 0.0, form="earlier")
    rows = T.read_jsonl(os.path.join(run, "units.jsonl"))
    with open(os.path.join(run, "units_rescored.jsonl"), "w") as f:      # M1-D1 had 3.0 when the run was scored again; its session was run again since (10.0 now)
        f.writelines(json.dumps(dict(x, lddt=round(0.9 * x["gdt_ts"], 2), gdt_ts_recorded=3.0 if x["unit"] == "M1-D1" else x["gdt_ts"])) + "\n" for x in rows)
    got = R.Run(run).rows
    assert got["M1-D1"].get("lddt") is None and got["M2-D1"]["lddt"] == 18.0, f"the lDDT of another model was taken: {got['M1-D1'].get('lddt')}, {got['M2-D1'].get('lddt')}"
    assert row_of(one_board(runs)[0], "model-a")["settings"]["closed-book"]["lddt"] is None, "a run without an lDDT for every unit has none"
    with open(os.path.join(run, "units_rescored.jsonl"), "w") as f:      # scored again as it stands: the lDDT of every unit
        f.writelines(json.dumps(dict(x, lddt=round(0.9 * x["gdt_ts"], 2), gdt_ts_recorded=x["gdt_ts"])) + "\n" for x in rows)
    assert near(row_of(one_board(runs)[0], "model-a")["settings"]["closed-book"]["lddt"]["mean"], 36.0)
    # a line at which the TM-score program failed in the rescoring (`error`): its lDDT needs no program and is taken, its GDT_HA of 0 is no measure
    with open(os.path.join(run, "units_rescored.jsonl"), "w") as f:
        f.writelines(json.dumps(dict(x, lddt=round(0.9 * x["gdt_ts"], 2), lddt_ca=50.0, gdt_ts_recorded=x["gdt_ts"],
                                     **(dict(gdt_ts=0.0, gdt_ha=0.0, tm=0.0, error="RuntimeError('the TM-score program failed')") if x["unit"] == "M2-D1" else dict(gdt_ha=7.5)))) + "\n"
                     for x in rows)
    got = R.Run(run).rows
    assert (got["M2-D1"]["lddt"], got["M2-D1"]["gdt_ha"], got["M2-D1"]["lddt_ca"]) == (18.0, None, 50.0), f"the GDT_HA of a failed program was taken for a measure: {got['M2-D1']}"
    assert (got["M2-D2"]["lddt"], got["M2-D2"]["gdt_ha"]) == (36.0, 7.5) and got["M2-D1"]["gdt_ts"] == 20.0, "a line without an error gives all three, and the score of the run stands"


def test_two_runs_of_one_name_with_the_same_scores_and_other_starts_are_two_runs():
    """docs/results.md, "The same run twice": one run only with the same test, the same `name` AND `started`, and the same
    scores. The same command on two machines, with an agent that writes the same model every time (the baseline), gives
    two runs of one name and the same scores: they differ in their start, and both count."""
    d = T.scratch("report_same_scores")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    name = "model-a_agent-a_madeup_closed-book_r1"
    for machine, started in (("machine_a", 2000000000.0), ("machine_b", 2000000500.0)):
        write_run(os.path.join(runs, machine), name, ds, 0.0, started=started)
    b, _ = one_board(runs)
    c = row_of(b, "model-a")["settings"]["closed-book"]
    assert c["n"] == 2 and not b["copies"] and near(c["gdt_ts"]["sd"], 0.0), f"two runs, though their scores are the same: {c['runs']}, {b['copies']}"
    write_run(os.path.join(runs, "machine_c"), name, ds, 0.0, started=2000000000.0)       # and the first of them found once more: that is one run
    b, _ = one_board(runs)
    assert row_of(b, "model-a")["settings"]["closed-book"]["n"] == 2 and len(b["copies"]) == 1, b["copies"]


def versions_of(steps):
    """{target: [(minute, {unit: GDT_TS})]} for write_run: M1 writes two versions, M2 one, the others none."""
    return {"M1": dict(versions=[(10.0, {"M1-D1": 4.0}), (50.0, {"M1-D1": 10.0 + steps})]), "M2": dict(versions=[(30.0, {"M2-D1": 20.0 + steps, "M2-D2": 40.0 + steps})]),
            "M3": dict(versions=[])}


def test_the_score_over_time():
    d = T.scratch("report_curve")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    write_run(runs, "r1", ds, 0.0, sessions=versions_of(0.0))
    write_run(runs, "r2", ds, 7.0, sessions=versions_of(7.0))
    write_run(runs, "part", ds, 0.0, model="model-b", only=("M1", "M2"), sessions=versions_of(0.0))
    wholes, _ = R.assemble(R.find([runs])[0])
    x = views.over_time(wholes, [9.9, 10, 30, 49.9, 50, 60])
    t = {(t["test"]["model"]): t for t in x["tests"]}
    r1, r2 = t["model-a"]["runs"]
    assert r1["run"] == "r1" and r1["complete"] and r1["units"] == 7
    assert all(near(a, b) for a, b in zip(r1["curve"], [0.0, 4 / 7, 64 / 7, 64 / 7, 70 / 7, 70 / 7])), "the last version written by that minute; 0 before the first; a unit without versions is 0"
    assert all(near(a, b) for a, b in zip(r2["curve"], [0.0, 4 / 7, 78 / 7, 78 / 7, 91 / 7, 91 / 7])) and near(r1["final"], 40.0)
    assert all(near(a, (b + c) / 2) for a, b, c in zip(t["model-a"]["mean"], r1["curve"], r2["curve"])) and t["model-a"]["complete_runs"] == 2 and near(t["model-a"]["final"], 43.5)
    p = t["model-b"]["runs"][0]
    assert not p["complete"] and p["units"] == 3 and near(p["curve"][-1], 70 / 3) and t["model-b"]["mean"] is None, "a run that is not complete: over its own units, and in no mean"
    assert views.marks(180.0) == [15, 30, 60, 90, 120, 150, 180] and views.marks(60.0) == [15, 30, 60] and views.marks(45.0) == [15, 30, 45]
    assert views.marks(600.0) == [15, 30, 60, 90, 120, 150, 180, 240, 300, 360, 420, 480, 540, 600]
    text = views.over_time_text(views.over_time(wholes))
    assert "mean of the 2 complete runs" in text and "(not complete)" in text and "60 min" in text and "90 min" not in text, text
    # a run of the SAME test that is not complete is given over its own units, and is in no mean either
    write_run(runs, "r3", ds, 0.0, only=("M1", "M2"), sessions=versions_of(30.0))
    wholes, _ = R.assemble(R.find([runs])[0])
    (again,) = [t for t in views.over_time(wholes, [10, 50])["tests"] if t["test"]["model"] == "model-a"]
    by = {r["run"]: r for r in again["runs"]}
    assert again["complete_runs"] == 2 and not by["r3"]["complete"] and near(by["r3"]["curve"][1], (40 + 50 + 70) / 3), by["r3"]
    assert all(near(m, (a + b) / 2) for m, a, b in zip(again["mean"], by["r1"]["curve"], by["r2"]["curve"])) and near(again["final"], 43.5), \
        f"the mean curve is over the two complete runs alone: {again['mean']}"


def test_runs_side_by_side():
    d = T.scratch("report_table")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    write_run(runs, "first", ds, 0.0)
    write_run(runs, "second", ds, 3.0, rows={"M1": dict(gdt_ts=20.0)})   # +10 on one unit, +3 on the six others
    write_run(runs, "third", ds, 1.0, only=("M1", "M2", "M3"), without_model=("M3",))
    wholes, _ = R.assemble(R.find([runs])[0])
    order = {"first": 0, "second": 1, "third": 2}
    wholes.sort(key=lambda w: order[w.name])
    x = views.side_by_side(wholes)
    assert x["units_in_every_run"] == 4 and x["first"] == "first", "the units every run has: those of M1, M2 and M3"
    a, b, c = x["runs"]
    assert near(a["gdt_ts"], 25.0) and a["difference"] is None and (a["units"], a["with_model"], a["targets"], a["all_atom"]) == (7, 6, 6, 6)
    diff = [10.0, 3.0, 3.0, 3.0]
    assert near(b["difference"]["mean"], 4.75) and near(b["difference"]["standard_error"], statistics.stdev(diff) / 2), "unit by unit, on the common units: the mean and its standard error"
    assert near(b["gdt_ts"], 29.75) and near(b["gdt_ts_median"], 28.0) and near(c["gdt_ts"], (11 + 21 + 41 + 0) / 4) and (c["with_model"], c["targets"], c["all_atom"]) == (2, 3, 2)
    text = views.side_by_side_text(x)
    assert "evaluation units scored in every run: 4" in text and "+4.75 ± " in text and "Paired difference of GDT_TS to first" in text


def test_one_run_shown():
    d = T.scratch("report_show")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    ok = dict(ok=True, stop="ended", minutes=20.0, final="The model is in model.pdb.")
    sessions = {t: dict(result=ok, log="") for t in KIND}
    sessions["M3"] = dict(result=dict(ok, final="I can't help with this one."), log="")
    run = write_run(runs, "r1", ds, 0.0, without_model=("M3",), sessions=sessions, rows={"M2": dict(retry="infrastructure")})
    before = T.read_jsonl(os.path.join(run, "units.jsonl"))
    for x in before:
        if x["target"] == "M2":
            x.update(gdt_ts=0.0, model=False)
    with open(os.path.join(run, "units.before_retry_1.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in before)
    with open(os.path.join(run, "repairs.jsonl"), "w") as f:
        f.write(json.dumps(dict(retry="second attempt", targets=["M2"], why={"M2": "infrastructure: the connection to the model failed"})) + "\n")
    x = views.one_run(R.assemble([R.Run(run)])[0][0])
    assert (x["run"], x["units"], x["of"], x["complete"], x["form"], x["task_text"]) == ("r1", 7, 7, True, "present", "the text this code gives a run of this kind")
    assert near(x["gdt_ts"], 250 / 7) and near(x["gdt_ts_first"], 190 / 7) and x["test"]["setting"] == "closed-book"
    by = {t["target"]: t for t in x["targets"]}
    assert near(by["M2"]["gdt_ts"], 30.0) and by["M2"]["units"] == 2 and by["M2"]["again"] == ["infrastructure"] and near(by["M2"]["gdt_ts_first"], 0.0)
    assert by["M2"]["per_unit"] == {"M2-D1": dict(gdt_ts=20.0, tm=0.2, lddt=18.0), "M2-D2": dict(gdt_ts=40.0, tm=0.4, lddt=36.0)}
    assert (by["M3"]["model"], by["M3"]["outcome"], by["M1"]["outcome"]) == (False, "declined", "") and by["M3"]["last"].startswith("I can't help")
    assert x["sessions"]["declined"] == 1 and x["sessions"]["again"]["infrastructure"] == 1
    text = views.one_run_text(x)
    assert all(w in text for w in ("declined by the model", "infrastructure (first: 0.0)", "as the run first ended: GDT_TS 27.14", "Last words of the sessions without a model", "run again 1 (infrastructure 1)")), text
    half = views.one_run(R.assemble([R.Run(write_run(runs, "half", ds, 0.0, only=("M1", "M2")))])[0][0])
    assert not half["complete"] and (half["units"], half["of"]) == (3, 7) and "NOT COMPLETE" in views.one_run_text(half)
    # the sessions that were ended at their time limit are counted, by `stop` (docs/results.md, result.json)
    limit = dict(ok=False, stop="time limit", minutes=63.0, final="")
    late = write_run(runs, "late", ds, 0.0, rows={"M1": dict(stop="time limit"), "M2": dict(stop="time limit")}, sessions={t: dict(result=limit if t in ("M1", "M2") else ok, log="") for t in KIND})
    x = views.one_run(R.assemble([R.Run(late)])[0][0])
    assert x["at_time_limit"] == 2 and "; at the time limit 2; " in views.one_run_text(x), f"two of the six sessions ran into the limit: {x['at_time_limit']}"
    assert views.one_run(R.assemble([R.Run(run)])[0][0])["at_time_limit"] == 0


def test_the_commands():
    d = T.scratch("report_commands")
    ds, runs = made_dataset(d), os.path.join(d, "runs")
    write_run(runs, "r1", ds, 0.0, sessions=versions_of(0.0))
    write_run(runs, "r2", ds, 4.0, sessions=versions_of(4.0))
    write_run(runs, "o1", ds, 9.0, setting="open-book")
    write_run(runs, "half", ds, 0.0, model="model-b", only=("M1",))
    os.makedirs(os.path.join(runs, "_retries", "retry_r1"))               # folders of that kind are not runs of their own
    with open(os.path.join(runs, "_retries", "retry_r1", "run.json"), "w") as f:
        f.write("{}")
    os.makedirs(os.path.join(runs, "broken"))
    with open(os.path.join(runs, "broken", "run.json"), "w") as f:
        f.write("{}")
    p = T.dfb("leaderboard", runs, "--baselines", "--by", "kind", "--first-results")
    assert p.returncode == 0, p.stdout + p.stderr
    for w in ("made-up", "6 targets, 7 evaluation units", " 49.0 (1)", " 42.0 ± 2.8 (2)", "Ranked by GDT_TS, open-book", "GDT_TS by kind, open-book", "Reference predictors", "Beta the second",
              "Runs that are not complete (not counted above", "Not read:", "broken: no units.jsonl"):
        assert w in p.stdout, f"{w!r} is not in:\n{p.stdout}"
    assert "retry_r1" not in p.stdout
    p = T.dfb("leaderboard", runs, "--format", "json", "--setting", "closed-book")
    out = json.loads(p.stdout)
    assert [b["dataset"] for b in out["datasets"]] == [ds] and out["datasets"][0]["settings"] == ["closed-book"] and [x["path"] for x in out["not_read"]] == [os.path.join(runs, "broken")]
    assert near(out["datasets"][0]["rows"][0]["settings"]["closed-book"]["gdt_ts"]["mean"], 42.0)
    p = T.dfb("leaderboard", runs, "--format", "csv", "--baselines")
    recs = list(csv.DictReader(io.StringIO(p.stdout)))
    assert [(x["kind"], x["name"], x["setting"]) for x in recs] == [("row", "model-a", "closed-book"), ("row", "model-a", "open-book"), ("baseline", "Alpha", ""), ("baseline", "Beta the second", ""),
                                                                   ("baseline", "Gamma", ""), ("incomplete", "half", "closed-book")], p.stdout
    assert float(recs[0]["gdt_ts"]) == 42.0 and recs[0]["runs"] == "2" and recs[0]["run_names"] == "r1 r2" and float(recs[2]["lddt"]) == 80.0 and recs[5]["units"] == "1"
    out_file = os.path.join(d, "board.md")
    p = T.dfb("leaderboard", runs, "--format", "md", "--out", out_file)
    assert p.returncode == 0 and p.stdout == ""
    md = open(out_file).read()
    assert "| # | Model | Agent | Effort | closed-book GDT_TS | closed-book TM | closed-book lDDT | open-book GDT_TS | open-book TM | open-book lDDT | Average GDT_TS |" in md
    assert "| 1 | model-a | agent-a | high | 42.0 ± 2.8 (2) | 0.42 ± 0.03 | 37.8 ± 2.5 | 49.0 (1) | 0.49 | 44.1 | 45.5 |" in md, md
    p = T.dfb("leaderboard", runs, "-d", "no-such-dataset")
    assert p.returncode != 0 and "no dataset 'no-such-dataset'" in p.stdout + p.stderr
    p = T.dfb("leaderboard", os.path.join(d, "nowhere"))
    assert p.returncode != 0 and "no such directory" in p.stdout + p.stderr
    p = T.dfb("table", "r1", "r2", "o1", "-o", runs)
    assert p.returncode == 0 and "evaluation units scored in every run: 7" in p.stdout and "+4.00 ± 0.00" in p.stdout and "+9.00 ± 0.00" in p.stdout, p.stdout + p.stderr
    p = T.dfb("show", os.path.join(runs, "r1"), "--json")
    x = json.loads(p.stdout)
    assert x["run"] == "r1" and x["complete"] and len(x["targets"]) == 6 and near(x["gdt_ts"], 40.0)
    p = T.dfb("show", "half", "-o", runs)
    assert p.returncode == 0 and "NOT COMPLETE" in p.stdout
    p = T.dfb("curve", "r1", "r2", "-o", runs, "--minutes", "10,30,50", "--json")
    x = json.loads(p.stdout)
    assert x["tests"][0]["minutes"] == [10.0, 30.0, 50.0] and near(x["tests"][0]["mean"][2], (70 + 82) / 14) and [r["run"] for r in x["tests"][0]["runs"]] == ["r1", "r2"]
    p = T.dfb("curve", runs)                                             # a directory that holds runs: every run in it
    assert p.returncode == 0 and "mean of the 2 complete runs" in p.stdout and "o1" in p.stdout and "(not complete)" in p.stdout
    p = T.dfb("show", "no-such-run", "-o", runs)
    assert p.returncode != 0 and "no run 'no-such-run'" in p.stdout + p.stderr


def test_the_leaderboard_reads_what_a_run_of_this_code_writes():
    T.needs_run()
    d = T.scratch("report_real")
    ds = T.dataset(d)
    with open(os.path.join(ds, "groups.json"), "w") as f:
        json.dump({"kind": dict(level="target", order=["a", "b"], of=KIND)}, f)
    ag = T.agent(d, "plan", plan={"M1": "model", "M2": "model", "M3": "refusal", "M4": "safeguard", "M5": "connection", "M6": "none"})
    summary = T.run("real_r1", ag, d, ds)
    runs = os.path.join(d, "runs")
    b, unread = one_board(runs, by="kind", first=True)
    assert not unread and not b["incomplete"] and b["units"] == 7
    r = row_of(b, "none")
    c = r["settings"]["closed-book"]
    assert (r["agent"], r["evaluators"], r["minutes"], r["text"], c["n"]) == ("plan", [], 1.0, "", 1), "the test, read from the run.json this code wrote; the task text is the standard one"
    rows = T.units(d, "real_r1")
    assert near(c["gdt_ts"]["mean"], statistics.mean(x["gdt_ts"] for x in rows.values())) and round(c["gdt_ts"]["mean"], 1) == summary["gdt_ts_mean"]
    assert near(c["lddt"]["mean"], statistics.mean(x["lddt"] for x in rows.values())) and round(c["lddt"]["mean"], 1) == summary["lddt_mean"], "lDDT is stored with the units"
    assert c["gdt_ts"]["mean"] > 0 and near(c["by"]["b"]["mean"], 0.0) and c["by"]["a"]["mean"] > 0, "M1 and M2 have models, the four others none"
    x = c["sessions"]
    # M4 closed with a provider's words and was run again for them (the rule reads the words of a session that has no gateway).
    # The tables do not call it stopped by a provider: this agent calls no model, so nobody on the examiner's side saw an answer end.
    assert (x["sessions"], x["with_model"], x["stopped"], x["declined"], x["empty"], x["fallback"]) == (6, 2, 0, 1, 0, 0), x
    assert x["again"] == {"infrastructure": 1, "filter": 0, "safeguard": 1, "by hand": 0} and x["restarted"] == 0, "the two sessions the rule runs again, each once, by what repairs.jsonl says"
    assert near(c["first"]["mean"], c["gdt_ts"]["mean"]), "the second attempts ended like the first: the run as it first ended has the same score"
    shown = views.one_run(R.assemble(R.find([runs])[0])[0][0])
    by = {t["target"]: t for t in shown["targets"]}
    assert shown["form"] == "present" and shown["complete"] and by["M4"]["again"] == ["safeguard"] and by["M5"]["again"] == ["infrastructure"] and by["M3"]["outcome"] == "declined"
    assert by["M4"]["outcome"] == "" and by["M4"]["ending"] == "safeguard" and by["M6"]["outcome"] == "" and by["M6"]["ending"] == "agent" and by["M1"]["ending"] == "model"
    curve = views.over_time(R.assemble(R.find([runs])[0])[0], [-1, 1])["tests"][0]
    assert near(curve["runs"][0]["curve"][0], 0.0) and near(curve["runs"][0]["curve"][1], c["gdt_ts"]["mean"]), "the versions kept during the sessions give the final score at the end"


def test_parts_and_a_merged_run_as_this_code_writes_them():
    T.needs_run()
    from dfbench import run as RUN
    d = T.scratch("report_real_parts")
    ds = T.dataset(d)
    ag = T.agent(d, "plan", plan={"M3": "connection", "*": "model"})
    for i in (1, 2):
        T.run(f"p_part{i}of2", ag, d, ds, shard=(i, 2))
    runs = os.path.join(d, "runs")
    b, unread = one_board(runs, first=True)
    c = b["rows"][0]["settings"]["closed-book"]
    assert not unread and not b["incomplete"] and c["runs"] == ["p_part1of2 + p_part2of2"] and c["n"] == 1, "two parts started with --shard: one run"
    rows = {**T.units(d, "p_part1of2"), **T.units(d, "p_part2of2")}
    assert len(rows) == 7 and near(c["gdt_ts"]["mean"], statistics.mean(x["gdt_ts"] for x in rows.values()))
    x = c["sessions"]
    assert (x["sessions"], x["with_model"], x["again"], x["restarted"]) == (6, 5, {"infrastructure": 1, "filter": 0, "safeguard": 0, "by hand": 0}, 0), x
    RUN.merge("p", ["p_part1of2", "p_part2of2"], runs_dir=runs)
    m, _ = one_board(runs, first=True)
    cm = m["rows"][0]["settings"]["closed-book"]
    assert cm["runs"] == ["p"] and sorted(i["run"] for i in m["inside"]) == ["p_part1of2", "p_part2of2"], "after `dfb merge`: still one run, under the merged name"
    assert cm["gdt_ts"] == dict(c["gdt_ts"], per_run={"p": c["gdt_ts"]["mean"]}) and cm["sessions"] == x and near(cm["first"]["mean"], c["first"]["mean"])
    alone = os.path.join(d, "merged_alone")                              # the merged directory read by itself: its sessions are links to the parts' sessions
    os.makedirs(alone)
    os.symlink(os.path.join(runs, "p"), os.path.join(alone, "p"))
    a, _ = one_board(alone)
    xa = a["rows"][0]["settings"]["closed-book"]["sessions"]
    assert (xa["sessions"], xa["with_model"], xa["stopped"], xa["declined"], xa["empty"], xa["again"]) == (6, 5, 0, 0, 0, x["again"]), xa


def test_the_files_that_come_with_the_report():
    names = T.read_json(os.path.join(C.PACKAGE, "models.json"))
    models = {k: v for k, v in names.items() if not k.startswith("_")}
    assert len(models) == 12 and all(set(v) == {"name", "organisation"} for v in models.values()) and {v["organisation"] for v in models.values()} == {"Anthropic", "Google", "OpenAI"}
    assert B.model_name("claude-fable-5-2") == "Claude Fable 5.2" and B.model_name("gpt-6.2-sol") == "GPT-6.2 Sol" and B.model_name("a-model/of-yours") == "a-model/of-yours"
    assert B.agent_name("gemini-cli") == "Gemini CLI" and B.agent_name("an-agent-of-yours") == "an-agent-of-yours"
    # the list prices: of models of the published results (docs/models.md says so), each with the day it was read; and the file says what the code does with them
    prices = T.read_json(os.path.join(C.PACKAGE, "prices.json"))
    assert set(prices["prices"]) <= set(models) and set(prices["read"]) == set(prices["prices"]) and set(prices["long"]) | set(prices["notes"]) <= set(prices["prices"]), sorted(prices["prices"])
    assert all(len(v) == 3 and all(isinstance(x, float) and x > 0 for x in v) for v in prices["prices"].values()) and "prices no Codex session" in prices["_about"] and "reads `long` nowhere" in prices["_about"]
    # CASP16: what the archive held of a target; the class follows from the best hit by the rule the file states
    d16 = R.dataset("casp16")
    g = B.groupings("casp16")["template availability"]
    assert g["level"] == "target" and g["order"] == ["a close template", "a remote template", "a partial template", "no template"] and set(g["of"]) == set(d16["targets"])
    for t, hit in g["best_hit"].items():
        want = "no template" if not hit else "a close template" if hit["identity"] >= 40 and hit["coverage"] >= 0.6 else "a remote template" if hit["coverage"] >= 0.6 \
            else "a partial template" if hit["coverage"] >= 0.1 else "no template"
        assert g["of"][t] == want, f"{t}: {hit} is {want}, the file says {g['of'][t]}"
    m = B.members(g, d16)
    assert [(len(v), sum(len(d16["units_of"][t]) for t in v)) for v in m.values()] == [(4, 6), (11, 12), (16, 32), (22, 25)]
    assert m["a close template"] == ["T1214", "T1230s1", "T1243", "T1269"] and all(w in g["about"] for w in ("MMseqs2", "identity >= 40", "coverage >= 0.6", "release date"))
    assert list(B.groupings("casp16")) == ["template availability", "class"], "and the organisers' classes of the units, which the dataset's description points to"
    # CASP12: the organisers' class of a unit, and who its target was open to
    d12 = R.dataset("casp12")
    g12 = B.groupings("casp12")
    assert all(g12[k]["level"] == "unit" and set(g12[k]["of"]) == set(d12["units"]) for k in ("class", "track"))
    assert {k: len(v) for k, v in B.members(g12["class"], d12).items()} == {"TBM": 28, "FM/TBM": 8, "FM": 20}
    assert {k: len(v) for k, v in B.members(g12["track"], d12).items()} == {"all groups": 37, "server only": 19}
    assert g12["class"]["of"] == datasets.classes("casp12")[0] and len({d12["target_of"][u] for u in B.members(g12["track"], d12)["all groups"]}) == 25
    assert all(len({g12["track"]["of"][u] for u in us}) == 1 for us in d12["units_of"].values()), "a target is open to all groups or to servers: all its units alike"
    # the organisers' public scores of CASP16: every unit of the set, the three predictors of the published table
    public = T.read_json(os.path.join(datasets.directory("casp16"), datasets.info("casp16")["baselines"]))
    assert sorted(public["units"]) == sorted(d16["units"]) and len(public["groups"]) == 122 and public["groups"]["304"]["name"] == "AF3-server" and public["groups"]["145"]["name"] == "colabfold_baseline"
    got = B.baselines("casp16", d16)
    assert [(x["name"], x["units"], f"{x['gdt_ts']:.1f}", f"{x['tm']:.2f}", f"{x['lddt']:.1f}") for x in got] == \
        [("Yang-Server", 75, "86.9", "0.90", "81.4"), ("AlphaFold 3", 73, "85.4", "0.89", "81.0"), ("ColabFold", 60, "82.7", "0.87", "78.4")], got


def test_the_task_texts_called_published_are_those_of_the_published_runs():
    if not os.path.isdir(PUBLISHED):
        T.skip("the copies of the published runs are not in this checkout (results/published)")
    # The kinds of run that are published, read from the records of the runs themselves (their form says whether the sessions had
    # the data, not the setting: the published runs with it are open-book), each with the checksum of the task text its runs recorded
    recorded = {}
    for r in R.find([PUBLISHED])[0]:
        h = r.head
        kind = (h.get("dataset") or h.get("target_set"), h.get("setting") or ("open-book" if h.get("databases") else "closed-book"), tuple(h.get("evaluators") or ()))
        recorded.setdefault(kind, set()).add(h.get("prompt_md5"))
    assert recorded == {("casp16", "open-book", ("geometry", "physics")): {"e634e596729c55310173aeefd5050018"}, ("casp16", "open-book", ("rosetta",)): {"37a3312ad99920e01f1a25eef0490bf5"},
                        ("casp16", "open-book", ()): {"2765c3e66fde8e94700dd0a026f33469"}, ("casp16", "closed-book", ("geometry", "physics")): {"60f8b014ee5cbfe608eb3fc6353d1300"},
                        ("casp16", "closed-book", ("rosetta",)): {"1a19c2e636d017f3342375a09aaa5665"}, ("casp12", "open-book", ("geometry", "physics")): {"2b54b1864fffdd20eb8206f36613ed2f"}}, recorded
    # they are the texts this code gives those kinds of run: an earlier run and a new one of the same kind are one test
    for (name, setting, evaluators), (md5,) in recorded.items():
        assert R.standard_text(name, setting, evaluators) == md5 and R.PUBLISHED_TEXTS[md5] == setting, (name, setting, evaluators)
    assert sorted(R.PUBLISHED_TEXTS) == sorted(md5 for (md5,) in recorded.values()), "the table of the published task texts holds the text of every published kind of run, and of no other"


# ================================================================================================ part two: the published numbers from the published runs
# The main table of the paper as printed: model, then closed-book GDT_TS, TM, lDDT, open-book GDT_TS, TM, lDDT (mean ± standard
# deviation over three runs), the average of the two GDT_TS; in the order of the table (by open-book GDT_TS).
MAIN = [("claude-fable-5-2", "24.1 ± 0.3", "0.32 ± 0.01", "31.3 ± 0.0", "56.9 ± 0.2", "0.65 ± 0.00", "55.2 ± 0.1", "40.5"),
        ("gemini-4-neon", "19.5 ± 0.9", "0.26 ± 0.01", "27.6 ± 1.1", "55.3 ± 0.3", "0.64 ± 0.00", "54.1 ± 0.1", "37.4"),
        ("gpt-6.2-sol", "17.7 ± 0.2", "0.23 ± 0.00", "25.8 ± 0.1", "53.3 ± 1.3", "0.61 ± 0.02", "51.9 ± 1.2", "35.5"),
        ("claude-sonnet-5-5", "18.4 ± 0.2", "0.25 ± 0.01", "26.0 ± 0.4", "52.7 ± 1.7", "0.60 ± 0.02", "50.9 ± 1.4", "35.5"),
        ("claude-opus-5-5", "20.3 ± 0.7", "0.27 ± 0.01", "28.2 ± 0.5", "52.5 ± 0.9", "0.60 ± 0.01", "50.8 ± 0.9", "36.4"),
        ("claude-opus-5", "18.4 ± 0.2", "0.24 ± 0.00", "26.4 ± 0.1", "51.8 ± 0.3", "0.60 ± 0.00", "49.7 ± 0.4", "35.1"),
        ("claude-fable-5-1", "18.0 ± 0.7", "0.24 ± 0.01", "25.4 ± 0.6", "49.7 ± 1.8", "0.57 ± 0.02", "48.0 ± 1.5", "33.9"),
        ("gemini-4-argon", "14.7 ± 1.3", "0.20 ± 0.02", "21.7 ± 1.7", "46.9 ± 3.1", "0.55 ± 0.04", "45.4 ± 3.0", "30.8"),
        ("gemini-4-carbon", "15.4 ± 1.8", "0.21 ± 0.02", "21.5 ± 2.0", "46.6 ± 1.1", "0.54 ± 0.02", "45.3 ± 1.3", "31.0"),
        ("gemini-3.8-flash", "13.6 ± 0.3", "0.17 ± 0.00", "18.8 ± 0.3", "40.0 ± 1.7", "0.47 ± 0.02", "39.8 ± 1.4", "26.8"),
        ("gemini-4-hydrogen", "5.3 ± 1.1", "0.07 ± 0.02", "8.1 ± 1.6", "36.0 ± 2.3", "0.42 ± 0.02", "34.5 ± 1.9", "20.7"),
        ("gemini-3.1-pro-preview", "9.1 ± 1.6", "0.11 ± 0.01", "13.8 ± 1.7", "32.1 ± 4.5", "0.37 ± 0.05", "31.1 ± 4.2", "20.6")]
# Three models in full precision: (model, setting) -> the three run means sorted, then mean and standard deviation, for GDT_TS, TM-score, lDDT
FULL = {("claude-fable-5-2", "closed-book"): (([23.7732, 24.210666666667, 24.425466666667], 24.136444444444, 0.332407362757), (0.316590222222, 0.005183972279), (31.346222222222, 0.047784020264)),
        ("claude-fable-5-2", "open-book"): (([56.783333333333, 56.836266666667, 57.094133333333], 56.904577777778, 0.166279782072), (0.650553777778, 0.003302796212), (55.1956, 0.060054345758)),
        ("gemini-4-neon", "closed-book"): (([18.6648, 19.481066666667, 20.366133333333], 19.504, 0.850898484610), (0.263087555556, 0.009486727133), (27.575466666667, 1.057907729646)),
        ("gemini-4-neon", "open-book"): (([55.075866666667, 55.226133333333, 55.712533333333], 55.338177777778, 0.332793598585), (0.635816, 0.002574574140), (54.126622222222, 0.104974776512)),
        ("gpt-6.2-sol", "closed-book"): (([17.5016, 17.521733333333, 17.930266666667], 17.6512, 0.241888385647), (0.230775111111, 0.003628330582), (25.756844444444, 0.127778720769)),
        ("gpt-6.2-sol", "open-book"): (([52.066666666667, 53.323066666667, 54.619866666667], 53.336533333333, 1.276653270600), (0.606935111111, 0.015507771662), (51.872, 1.213059917912))}
AVERAGE = {"claude-fable-5-2": 40.520511111111, "gemini-4-neon": 37.421088888889, "gpt-6.2-sol": 35.493866666667}
# The table of the sessions as printed: model -> for closed-book, then open-book: sessions with a model, stopped, declined, empty answer (percent of 159 sessions),
# GDT_TS of the rest, median minutes; then the sessions run again for (the infrastructure, a filter, a safeguard) in closed-book and in open-book
SESSIONS = {"claude-fable-5-2": (("100", "1.3", "0.0", "0.0", "24.2", "129"), ("100", "1.3", "0.0", "0.0", "56.5", "133"), (0, 0, 8), (0, 0, 3)),
            "gemini-4-neon": (("99", "1.3", "0.0", "0.0", "19.4", "155"), ("100", "0.0", "0.0", "0.0", "55.3", "141"), (2, 2, 0), (6, 6, 0)),
            "gpt-6.2-sol": (("99", "0.6", "0.6", "0.0", "17.8", "102"), ("92", "2.5", "5.7", "0.0", "56.6", "64"), (0, 0, 0), (0, 0, 0)),
            "claude-sonnet-5-5": (("98", "0.0", "0.0", "0.0", "18.4", "144"), ("98", "0.0", "0.0", "0.0", "52.7", "135"), (0, 0, 0), (0, 0, 0)),
            "claude-opus-5-5": (("99", "0.6", "0.0", "0.0", "20.6", "107"), ("99", "1.9", "0.0", "0.0", "50.9", "99"), (0, 0, 3), (0, 0, 2)),
            "claude-opus-5": (("99", "0.6", "0.0", "0.0", "18.5", "130"), ("99", "1.3", "0.0", "0.0", "51.9", "122"), (0, 0, 2), (0, 0, 1)),
            "claude-fable-5-1": (("95", "1.9", "0.0", "0.0", "18.3", "115"), ("96", "3.1", "0.0", "0.0", "49.2", "105"), (0, 0, 67), (0, 0, 64)),
            "gemini-4-argon": (("81", "0.6", "0.0", "10.7", "16.3", "162"), ("86", "1.3", "0.0", "1.9", "48.0", "175"), (9, 4, 0), (5, 9, 0)),
            "gemini-4-carbon": (("84", "0.0", "0.0", "11.9", "17.7", "179"), ("87", "0.0", "0.0", "3.1", "47.9", "175"), (14, 0, 0), (22, 0, 0)),
            "gemini-3.8-flash": (("99", "0.0", "0.0", "0.6", "13.6", "68"), ("99", "0.0", "0.0", "0.6", "40.1", "76"), (0, 0, 0), (1, 0, 0)),
            "gemini-4-hydrogen": (("30", "0.6", "0.0", "68.6", "15.2", "50"), ("66", "11.9", "0.0", "21.4", "49.7", "130"), (2, 5, 0), (6, 43, 0)),
            "gemini-3.1-pro-preview": (("82", "0.0", "0.0", "17.6", "11.1", "51"), ("86", "0.0", "0.0", "14.5", "37.3", "41"), (0, 0, 0), (3, 0, 0))}
# with a model, stopped, declined, empty, GDT_TS of the rest, median minutes, in full, for three models
SESSIONS_FULL = {("claude-fable-5-2", "closed-book"): (159, 2, 0, 0, 24.2446, 129.4), ("claude-fable-5-2", "open-book"): (159, 2, 0, 0, 56.545760910911, 132.8),
                 ("gemini-4-neon", "closed-book"): (158, 2, 0, 0, 19.357304761905, 154.9), ("gemini-4-neon", "open-book"): (159, 0, 0, 0, 55.338177777778, 140.8),
                 ("gpt-6.2-sol", "closed-book"): (157, 1, 1, 0, 17.810893693694, 101.8), ("gpt-6.2-sol", "open-book"): (146, 4, 9, 0, 56.604421957672, 64.1)}
# GDT_TS by what the archive held of a target (close, remote, partial, no template): closed-book, then open-book
TEMPLATE = {"claude-fable-5-2": ((16.8842, 24.4736, 27.4938, 19.0293), (82.4878, 70.5203, 59.8681, 38.0130)),
            "gemini-4-neon": ((13.3514, 18.6235, 20.8289, 16.9915), (82.4814, 69.6376, 57.6963, 36.8687)),
            "gpt-6.2-sol": ((9.5089, 12.5811, 19.0914, 16.5326), (62.7028, 63.5142, 58.3322, 34.6627))}
TEMPLATE_PRINTED = {"claude-sonnet-5-5": (("11.1", "16.7", "19.1", "16.1"), ("81.5", "66.5", "55.4", "32.6")), "claude-opus-5-5": (("14.8", "20.6", "21.9", "16.9"), ("81.9", "66.9", "56.1", "32.9")),
                    "claude-opus-5": (("9.4", "16.0", "20.0", "15.9"), ("81.4", "67.4", "54.6", "31.3")), "gemini-4-argon": (("10.9", "12.6", "15.0", "11.9"), ("81.4", "62.9", "45.8", "29.4")),
                    "gemini-4-carbon": (("11.8", "14.3", "17.0", "14.5"), ("74.8", "60.7", "51.1", "28.4")), "gemini-3.8-flash": (("5.9", "9.2", "14.3", "13.4"), ("71.9", "62.4", "39.1", "21.1")),
                    "gemini-4-hydrogen": (("1.6", "2.8", "6.8", "4.1"), ("48.6", "50.1", "33.3", "25.9")), "gemini-3.1-pro-preview": (("4.6", "5.9", "9.6", "9.3"), ("54.2", "50.6", "31.1", "18.0"))}
TEMPLATE_ALPHAFOLD = (88.5042, 86.8645, 84.5217, 85.4352)
# the mean GDT_TS of the three runs as they first ended: closed-book, open-book
FIRST = {"claude-fable-5-2": (22.7332, 53.3199), "gemini-4-neon": (19.2949, 52.2688), "gpt-6.2-sol": (17.6512, 53.3365), "claude-fable-5-1": (8.1943, 24.8711)}
FIRST_PRINTED = {"claude-sonnet-5-5": ("18.4", "52.7"), "claude-opus-5-5": ("19.7", "50.1"), "claude-opus-5": ("18.4", "51.6"), "gemini-4-argon": ("13.4", "43.4"), "gemini-4-carbon": ("13.6", "39.1"),
                 "gemini-3.8-flash": ("13.6", "39.9"), "gemini-4-hydrogen": ("5.1", "25.6"), "gemini-3.1-pro-preview": ("9.1", "30.5")}
# the score over time at 15, 30, 60, 90, 120 and 180 minutes, and the final score: closed-book, open-book
CURVE = {"claude-fable-5-2": ((0.0000, 9.1863, 21.8384, 23.6915, 24.1065, 24.1364, 24.1364), (0.6026, 18.2887, 48.1612, 56.3549, 56.6795, 56.9046, 56.9046)),
         "gemini-4-neon": ((0.0000, 0.0000, 2.2454, 7.1861, 10.4128, 19.5312, 19.5040), (0.0000, 0.3743, 14.1520, 32.0950, 42.3698, 55.3382, 55.3382)),
         "gpt-6.2-sol": ((0.1968, 9.5668, 16.9148, 17.4511, 17.6502, 17.6512, 17.6512), (1.9723, 33.8687, 52.8210, 53.4039, 53.3368, 53.3365, 53.3365))}
CURVE_PRINTED = {"claude-sonnet-5-5": ("1.7 2.1 11.7 15.2 17.1 18.4", "0.2 6.1 34.1 47.9 49.9 52.7"), "claude-opus-5-5": ("0.0 6.3 17.2 19.8 20.2 20.3", "4.5 20.4 47.5 52.2 52.4 52.5"),
                 "claude-opus-5": ("0.0 3.9 14.1 17.1 17.8 18.4", "1.3 17.9 43.7 49.8 51.7 51.8"), "claude-fable-5-1": ("0.0 2.6 13.9 16.5 17.7 18.0", "0.4 7.7 37.2 46.6 47.7 49.7"),
                 "gemini-4-argon": ("0.0 0.0 2.5 7.5 11.7 14.7", "0.0 0.0 3.5 15.6 28.4 46.8"), "gemini-4-carbon": ("0.0 0.0 0.9 2.6 6.4 15.3", "0.0 0.0 0.3 6.2 20.5 45.9"),
                 "gemini-3.8-flash": ("0.6 5.4 12.1 13.4 13.5 13.6", "0.0 5.1 30.6 39.7 40.0 40.0"), "gemini-4-hydrogen": ("0.0 0.0 0.2 0.8 1.8 5.0", "0.0 0.4 6.2 9.5 18.6 36.0"),
                 "gemini-3.1-pro-preview": ("5.1 6.7 8.7 9.1 9.2 9.1", "5.5 15.8 30.6 31.8 32.1 32.1")}
# the runs with another evaluator: (model, evaluators, setting) -> mean, standard deviation, runs
OTHER = {("claude-fable-5-2", ("rosetta",), "closed-book"): (23.913333, 0.524480, 3), ("claude-fable-5-2", ("rosetta",), "open-book"): (55.931733, 0.380141, 2),
         ("claude-fable-5-2", (), "open-book"): (56.617111, 0.734085, 3)}
OTHER_PRINTED = {("claude-sonnet-5-5", ("rosetta",), "closed-book"): "18.5 ± 0.4 (3)", ("claude-sonnet-5-5", ("rosetta",), "open-book"): "51.2 ± 2.6 (2)", ("claude-sonnet-5-5", (), "open-book"): "53.4 ± 1.8 (3)",
                 ("claude-opus-5-5", ("rosetta",), "closed-book"): "20.8 ± 0.5 (3)", ("claude-opus-5-5", ("rosetta",), "open-book"): "52.8 ± 0.1 (2)",
                 ("claude-opus-5", ("rosetta",), "closed-book"): "18.3 ± 0.0 (3)", ("claude-opus-5", ("rosetta",), "open-book"): "52.4 ± 1.0 (2)"}
_boards = {}


def casp16(main=True):
    """The board of the published CASP16 runs: the main results (geometry and physics evaluators, 180 minutes) or everything."""
    if not RUNS16 or not os.path.isdir(RUNS16):
        T.skip(f"the runs of the published CASP16 results are not here: {RUNS16} (their copies come with the repository in results/published; DFB_EARLIER_RUNS names the runs themselves)")
    if main not in _boards:
        kw = dict(evaluators=["geometry", "physics"], minutes=180, by="template availability", first=True, show_baselines="shown") if main else {}
        _boards[main] = B.build([RUNS16], dataset="casp16", **kw)
    return _boards[main]


PUBLISHED12 = ("fable52_gp_dbon_casp12_a", "fable52_gp_dbon_casp12_b", "fable52_gp_dbon_casp12_10h", "neon_gp_dbon_casp12_a", "neon_gp_dbon_casp12_b",
               "neon_gp_dbon_casp12_10h_a", "neon_gp_dbon_casp12_10h_b")      # the runs of the published CASP12 results (open-book), by directory


def casp12(**kw):
    if not RUNS12 or not all(os.path.isdir(os.path.join(RUNS12, n)) for n in PUBLISHED12):
        T.skip(f"the runs of the published CASP12 results are not here: {RUNS12} (their copies come with the repository in results/published; DFB_EARLIER_RUNS_CASP12 names the runs themselves)")
    key = json.dumps(kw, sort_keys=True)
    if key not in _boards:
        _boards[key] = B.build([os.path.join(RUNS12, n) for n in PUBLISHED12], dataset="casp12", **kw)
    return _boards[key]


def casp12_scored_again():
    """The published CASP12 runs with what `dfb rescore` writes beside a run, made in the tests' own directory: the runs are
    reached through links, so that nothing is written into them. -> their directories there; None where the runs themselves
    (the models their sessions left) or the scorer are not here. The copies in results/published hold no model."""
    if "scored again" not in _boards:
        _boards["scored again"] = None
        if not T.scorer_missing() and all(os.path.isdir(os.path.join(RUNS12, n, "sessions", "t000")) for n in PUBLISHED12):
            d = T.scratch("report_casp12_scored_again")
            for n in PUBLISHED12:
                os.makedirs(os.path.join(d, n, "sessions"))
                for f in ("run.json", "targets.json", "units.jsonl"):
                    os.symlink(os.path.join(RUNS12, n, f), os.path.join(d, n, f))
                for s in os.listdir(os.path.join(RUNS12, n, "sessions")):
                    os.symlink(os.path.join(RUNS12, n, "sessions", s), os.path.join(d, n, "sessions", s))
            p = T.dfb("rescore", *[os.path.join(d, n) for n in PUBLISHED12], timeout=3600)
            assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:]
            records = [json.loads(x) for x in p.stdout.splitlines() if x.startswith("{")]
            assert [x["run"] for x in records] == list(PUBLISHED12) and {x["largest_gdt_ts_difference"] for x in records} == {0.0}, f"scored again, every unit has the GDT_TS its run recorded: {records}"
            _boards["scored again"] = [os.path.join(d, n) for n in PUBLISHED12]
    return _boards["scored again"]


def printed(st, digits):
    return f"{st['mean']:.{digits}f} ± {st['sd']:.{digits}f}"


def test_published_main_table():
    (b,), unread = casp16()
    assert (b["targets"], b["units"], b["settings"], b["ranked_by"]) == (53, 75, ["closed-book", "open-book"], "open-book")
    assert [r["model"] for r in b["rows"]] == [m[0] for m in MAIN] and [r["rank"] for r in b["rows"]] == list(range(1, 13)), "the twelve rows in the order of the paper"
    for r, (model, *want) in zip(b["rows"], MAIN):
        c, o = r["settings"]["closed-book"], r["settings"]["open-book"]
        got = [printed(c["gdt_ts"], 1), printed(c["tm"], 2), printed(c["lddt"], 1), printed(o["gdt_ts"], 1), printed(o["tm"], 2), printed(o["lddt"], 1), f"{r['average']:.1f}"]
        assert got == want, f"{model}: {got}, the paper prints {want}"
        assert c["n"] == o["n"] == 3 and c["lddt"]["n"] == o["lddt"]["n"] == 3 and r["text"] == "" and r["evaluators"] == ["geometry", "physics"] and r["minutes"] == 180.0
        assert c["checksum"] == "60f8b014ee5cbfe608eb3fc6353d1300" and o["checksum"] == "e634e596729c55310173aeefd5050018"
        assert r["marked"] == (model == "claude-fable-5-1"), f"{model}: fallback share {r['fallback_share']}"
    for (model, setting), (g, tm, lddt) in FULL.items():
        c = row_of(b, model)["settings"][setting]
        assert all(near(x, y) for x, y in zip(sorted(c["gdt_ts"]["per_run"].values()), g[0])) and near(c["gdt_ts"]["mean"], g[1]) and near(c["gdt_ts"]["sd"], g[2]), (model, setting, c["gdt_ts"])
        assert near(c["tm"]["mean"], tm[0]) and near(c["tm"]["sd"], tm[1]) and near(c["lddt"]["mean"], lddt[0]) and near(c["lddt"]["sd"], lddt[1]), (model, setting)
    assert all(near(row_of(b, m)["average"], v) for m, v in AVERAGE.items())
    shares = {m: round(100 * row_of(b, m)["fallback_share"]) for m in ("claude-fable-5-1", "claude-fable-5-2", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5")}
    assert shares == {"claude-fable-5-1": 35, "claude-fable-5-2": 2, "claude-opus-5-5": 2, "claude-opus-5": 0, "claude-sonnet-5-5": 0}, shares
    assert [(r["name"], r["agent_name"], r["organisation"]) for r in b["rows"][:3]] == [("Claude Fable 5.2", "Claude Code", "Anthropic"), ("Gemini 4 Neon", "Gemini CLI", "Google"),
                                                                                         ("GPT-6.2 Sol", "Codex CLI", "OpenAI")]
    text = render.text([b], unread)
    for model, *want in MAIN:
        line = next(x for x in text.splitlines() if re.match(rf"\s*\d+\s+{re.escape(B.model_name(model))}\s", x))
        assert all(w in line for w in want), f"{line}\n does not show {want}"
    assert "Claude Fable 5.1 ‡" in text and text.count("‡ a fallback model") == 1
    earlier = os.environ.get("DFB_EARLIER_REPOSITORY") or ""
    tex = os.path.join(earlier, "paper", "tables", "main.tex")
    if earlier and os.path.isfile(tex):                                  # the paper's own file, cell by cell
        seen = 0
        clean = lambda s: re.sub(r"\\,\\textsuperscript\{\d+\}|\\textbf\{|\}", "", s).replace("$\\pm$", "±").strip()
        for line in open(tex):
            cells = [x.strip() for x in line.rstrip().rstrip("\\").split("&")]
            name = re.sub(r"\\textsuperscript\{[^}]*\}", "", cells[1]).strip() if len(cells) == 10 else None
            mine = next((m for m in MAIN if B.model_name(m[0]) == name), None)
            if mine:
                seen += 1
                assert [clean(x) for x in cells[3:10]] == list(mine[1:]), f"{name}: the paper's file has {cells[3:10]}"
        assert seen == 12, f"{seen} rows of models in {tex}"


def test_published_reference_predictors():
    (b,), _ = casp16()
    got = [(x["name"], x["group"], x["units"], f"{x['gdt_ts']:.1f}", f"{x['tm']:.2f}", f"{x['lddt']:.1f}") for x in b["baselines"]]
    assert got == [("Yang-Server", "Yang-Server", 75, "86.9", "0.90", "81.4"), ("AlphaFold 3", "AF3-server", 73, "85.4", "0.89", "81.0"), ("ColabFold", "colabfold_baseline", 60, "82.7", "0.87", "78.4")], got
    af = next(x for x in b["baselines"] if x["name"] == "AlphaFold 3")
    assert all(near(af["by"][k["name"]]["mean"], v, FOUR) for k, v in zip(b["by"]["classes"], TEMPLATE_ALPHAFOLD)), af["by"]
    assert [af["by"][k["name"]]["n"] for k in b["by"]["classes"]] == [4, 11, 15, 22], "the targets of each class it has a model for"


def test_published_sessions():
    (b,), _ = casp16()
    for model, (closed, opened, again_closed, again_open) in SESSIONS.items():
        for setting, want, again in (("closed-book", closed, again_closed), ("open-book", opened, again_open)):
            x = row_of(b, model)["settings"][setting]["sessions"]
            n = x["sessions"]
            got = (f"{100 * x['with_model'] / n:.0f}", f"{100 * x['stopped'] / n:.1f}", f"{100 * x['declined'] / n:.1f}", f"{100 * x['empty'] / n:.1f}", f"{x['rest']:.1f}", f"{x['minutes_median']:.0f}")
            assert n == 159 and got == want, f"{model}, {setting}: {got}, the paper prints {want}"
            assert tuple(x["again"][k] for k in S.REASONS) == again + (0,), f"{model}, {setting}: run again {x['again']}, the paper has {again} (and no record of a decision by hand)"
    for (model, setting), (with_model, stopped, declined, empty, rest, minutes) in SESSIONS_FULL.items():
        x = row_of(b, model)["settings"][setting]["sessions"]
        assert (x["with_model"], x["stopped"], x["declined"], x["empty"]) == (with_model, stopped, declined, empty) and near(x["rest"], rest) and near(x["minutes_median"], minutes), (model, setting, x)
    # every finished run of the published results, whatever its evaluator: the totals of the paper
    (everything,), _ = casp16(main=False)
    cells = [c for r in everything["rows"] for c in r["settings"].values()]
    total = lambda key: sum(c["sessions"][key] for c in cells)
    assert sum(c["n"] for c in cells) == 98 and total("sessions") == 5194
    assert (total("stopped"), total("declined"), total("empty")) == (56, 10, 240)
    assert {k: sum(c["sessions"]["again"][k] for c in cells) for k in S.REASONS} == {"infrastructure": 70, "filter": 69, "safeguard": 164, "by hand": 0} and total("restarted") == 17
    # the cost of a cell: the mean over its runs of what the sessions of each recorded, and how many sessions recorded one
    # (`or` stood between the two, and the second alone held: the cost itself was compared with nothing)
    one = row_of(everything, "claude-fable-5-2", evaluators=["geometry", "physics"])["settings"]["open-book"]
    assert near(one["sessions"]["cost_usd"], statistics.mean([1563, 1637, 1642]), 2.0) and one["sessions"]["cost_sessions"] == 156, one["sessions"]


def test_published_scores_by_template_class():
    (b,), _ = casp16()
    assert [(k["name"], k["targets"], k["units"]) for k in b["by"]["classes"]] == [("a close template", 4, 6), ("a remote template", 11, 12), ("a partial template", 16, 32), ("no template", 22, 25)]
    names = [k["name"] for k in b["by"]["classes"]]
    for model, (closed, opened) in TEMPLATE.items():
        for setting, want in (("closed-book", closed), ("open-book", opened)):
            got = [row_of(b, model)["settings"][setting]["by"][k]["mean"] for k in names]
            assert all(near(x, y, FOUR) for x, y in zip(got, want)), f"{model}, {setting}: {got}, published {want}"
    for model, (closed, opened) in TEMPLATE_PRINTED.items():
        for setting, want in (("closed-book", closed), ("open-book", opened)):
            got = tuple(f"{row_of(b, model)['settings'][setting]['by'][k]['mean']:.1f}" for k in names)
            assert got == want, f"{model}, {setting}: {got}, the paper prints {want}"


def test_published_first_results():
    (b,), _ = casp16()
    for model, want in FIRST.items():
        got = [row_of(b, model)["settings"][s]["first"]["mean"] for s in ("closed-book", "open-book")]
        assert all(near(x, y, FOUR) for x, y in zip(got, want)), f"{model}: {got}, published {want}"
    for model, want in FIRST_PRINTED.items():
        got = tuple(f"{row_of(b, model)['settings'][s]['first']['mean']:.1f}" for s in ("closed-book", "open-book"))
        assert got == want, f"{model}: {got}, the paper prints {want}"
    c = row_of(b, "claude-fable-5-2")["settings"]["open-book"]
    pairs = sorted((round(c["first"]["per_run"][n], 3), round(c["gdt_ts"]["per_run"][n], 3)) for n in c["runs"])
    assert (53.524, 57.094) in pairs, f"one run went from 53.524 to 57.094 when one session was run again: {pairs}"
    c = row_of(b, "gpt-6.2-sol")["settings"]["open-book"]
    assert c["first"]["per_run"] == c["gdt_ts"]["per_run"], "no session of these runs was run again"


def test_published_score_over_time():
    (b,), _ = casp16()
    found, _ = R.find([RUNS16])
    wholes = {w.name: w for w in R.assemble(found)[0]}
    at = [15, 30, 60, 90, 120, 180]
    for model in list(CURVE) + list(CURVE_PRINTED):
        for k, setting in enumerate(("closed-book", "open-book")):
            mine = [wholes[n] for n in row_of(b, model)["settings"][setting]["runs"]]
            (t,) = views.over_time(mine, at)["tests"]
            assert t["complete_runs"] == 3 and t["test"]["setting"] == setting
            if model in CURVE:
                assert all(near(x, y, FOUR) for x, y in zip(t["mean"] + [t["final"]], CURVE[model][k])), f"{model}, {setting}: {t['mean']}, {t['final']}"
            else:
                assert " ".join(f"{x:.1f}" for x in t["mean"]) == CURVE_PRINTED[model][k], f"{model}, {setting}: {t['mean']}"


def test_published_runs_with_other_evaluators():
    (b,), unread = casp16(main=False)
    for (model, evaluators, setting), (mean, sd, n) in OTHER.items():
        c = row_of(b, model, evaluators=list(evaluators), minutes=180.0, text="")["settings"][setting]
        assert c["n"] == n and near(c["gdt_ts"]["mean"], mean, 5e-7) and near(c["gdt_ts"]["sd"], sd, 5e-7), (model, evaluators, setting, c["gdt_ts"])
    for (model, evaluators, setting), want in OTHER_PRINTED.items():
        c = row_of(b, model, evaluators=list(evaluators), minutes=180.0, text="")["settings"][setting]
        assert render.pm(c["gdt_ts"], "gdt_ts", True).strip() == want, (model, evaluators, setting)
    full = [r for r in b["rows"] if r["minutes"] == 180.0 and r["text"] == ""]
    assert sorted((tuple(r["evaluators"]), len([1 for x in full if x["evaluators"] == r["evaluators"]])) for r in full if r["model"] == "claude-fable-5-2") == \
        [((), 2), (("geometry", "physics"), 12), (("rosetta",), 4)], "twelve models with the main evaluators, four with Rosetta, two without an evaluator"


def test_published_casp12():
    (b,), _ = casp12(by="class", show_baselines="shown")
    assert (b["targets"], b["units"]) == (41, 56) and [(k["name"], k["units"]) for k in b["by"]["classes"]] == [("TBM", 28), ("FM/TBM", 8), ("FM", 20)]
    (t,), _ = casp12(by="track", show_baselines="all")
    assert [(k["name"], k["units"], k["targets"]) for k in t["by"]["classes"]] == [("all groups", 37, 25), ("server only", 19, 16)]
    # (model, minutes, setting) -> GDT_TS, TM-score, by class TBM, FM/TBM, FM, on the targets open to all groups, on those for servers only, median minutes, recorded cost, parts,
    # and the lDDT that `dfb rescore` gives from the kept models (the runs themselves stored none)
    want = {("claude-fable-5-2", 180.0, "open-book"): (55.932678571429, 0.632125, (71.9143, 55.2212, 33.8430), 46.3141, 74.6637, 129.4, 1203.39, 2, 52.8730),
            ("gemini-4-neon", 180.0, "open-book"): (53.650357142857, 0.607910714286, (71.2771, 52.8725, 29.2840), 43.6789, 73.0684, 135.6, 1551.31, 2, 51.5145),
            ("claude-fable-5-2", 600.0, "open-book"): (57.381428571429, 0.640944642857, (73.1507, 56.4937, 35.6595), 48.2138, 75.2342, 356.3, 4526.23, 1, 54.1102),
            ("gemini-4-neon", 600.0, "open-book"): (53.917142857143, 0.61025, (70.6829, 51.1700, 31.5440), 44.5178, 72.2211, 237.9, 2679.08, 2, 51.9091)}
    for (model, minutes, setting), (g, tm, by_class, both, servers, used, cost, parts, lddt) in want.items():
        c, ct = row_of(b, model, minutes=minutes)["settings"][setting], row_of(t, model, minutes=minutes)["settings"][setting]
        assert c["n"] == 1 and len(c["runs"][0].split(" + ")) == parts, f"{model}, {minutes}, {setting}: one run, made of {parts} directories: {c['runs']}"
        assert near(c["gdt_ts"]["mean"], g) and c["gdt_ts"]["sd"] is None and near(c["tm"]["mean"], tm), (model, minutes, setting, c["gdt_ts"], c["tm"])
        assert all(near(c["by"][k]["mean"], v, FOUR) for k, v in zip(("TBM", "FM/TBM", "FM"), by_class)), (model, minutes, setting, c["by"])
        assert near(ct["by"]["all groups"]["mean"], both, FOUR) and near(ct["by"]["server only"]["mean"], servers, FOUR), (model, minutes, setting, ct["by"])
        x = c["sessions"]
        assert (x["sessions"], x["with_model"]) == (41, 41) and near(x["minutes_median"], used, 0.05) and near(x["cost_usd"], cost, 0.01), (model, minutes, setting, x)
        # These runs stored no lDDT, and a board of them has none: no number is made up. (Where a directory holds what `dfb rescore`
        # wrote since, it is the value above.)
        rescored = all(any(os.path.isfile(os.path.join(RUNS12, part, f)) for f in ("units_more.jsonl", "units_rescored.jsonl")) for part in c["runs"][0].split(" + "))
        assert (c["lddt"] is not None) == rescored and (not rescored or near(c["lddt"]["mean"], lddt, FOUR)), \
            f"{model}, {minutes}: {'the lDDT that `dfb rescore` gives is ' + str(lddt) if rescored else 'these runs stored no lDDT'}, and the board has {c['lddt']}"
    # The lDDT that `dfb rescore` gives, where the runs themselves are here: scored again from the models the sessions left, beside
    # links to the runs. (`c["lddt"] is None or near(...)` stood in the loop above and held the four values to nothing: the runs
    # stored none, so the first half was true wherever the test ran.)
    again = casp12_scored_again()
    if again:
        (rb,), _ = B.build(again, dataset="casp12")
        for (model, minutes, setting), (g, *_, lddt) in want.items():
            c = row_of(rb, model, minutes=minutes)["settings"][setting]
            assert c["lddt"] is not None and near(c["lddt"]["mean"], lddt, FOUR) and c["lddt"]["n"] == 1 and near(c["gdt_ts"]["mean"], g), f"{model}, {minutes}: lDDT {c['lddt']}, the runs scored again give {lddt}"
    assert [f"{row_of(b, 'claude-fable-5-2', minutes=m)['settings'][s]['gdt_ts']['mean']:.2f}" for m, s in ((180.0, "open-book"), (600.0, "open-book"))] == ["55.93", "57.38"]
    assert [f"{row_of(b, 'gemini-4-neon', minutes=m)['settings']['open-book']['gdt_ts']['mean']:.2f}" for m in (180.0, 600.0)] == ["53.65", "53.92"]
    assert [(r["model"], r["minutes"], r["rank"]) for r in b["rows"]] == [("claude-fable-5-2", 600.0, 1), ("claude-fable-5-2", 180.0, 2), ("gemini-4-neon", 600.0, 3), ("gemini-4-neon", 180.0, 4)]
    assert not b["incomplete"], "every part found its other part"
    # the groups of 2016 on the same units, from the organisers' published scores
    shown = [(x["name"], x["kind"], x["units"], round(x["gdt_ts"], 4)) for x in b["baselines"]]
    assert shown == [("Zhang-Server", "server", 56, 54.8948), ("QUARK", "server", 56, 53.1252), ("BAKER-ROSETTASERVER", "server", 56, 52.6968), ("ToyPred_email", "server", 56, 50.8861),
                     ("RaptorX", "server", 56, 50.8111), ("BAKER", "human", 37, 47.6022), ("LEEab", "human", 37, 47.1832), ("LEE", "human", 37, 46.5346), ("Zhang", "human", 37, 46.2908),
                     ("VoroMQA-select", "human", 37, 45.0851)], shown
    zhang = b["baselines"][0]
    assert [f"{zhang['by'][k]['mean']:.2f}" for k in ("TBM", "FM/TBM", "FM")] == ["71.75", "53.93", "31.68"] and zhang["tm"] is None and zhang["lddt"] is None
    every = t["baselines"]
    assert (sum(1 for x in every if x["kind"] == "server"), sum(1 for x in every if x["kind"] == "human")) == (23, 20), "all servers with every unit; all human groups with every unit open to them"
    by_name = {x["name"]: x for x in every}
    assert f"{by_name['Zhang-Server']['by']['all groups']['mean']:.2f}" == "45.09" and f"{by_name['BAKER']['by']['all groups']['mean']:.2f}" == "47.60" and by_name["BAKER"]["by"]["server only"]["mean"] is None
    text = render.text([b])
    assert re.search(r"Zhang-Server\s+Zhang-Server\s+server\s+56 of 56\s+54\.9", text) and re.search(r"BAKER\s+BAKER\s+human\s+37 of 56\s+47\.6", text), text
    # the score over time of the two runs of the first model
    found, _ = R.find([RUNS12])
    wholes = {w.name: w for w in R.assemble(found)[0]}
    three = wholes[row_of(b, "claude-fable-5-2", minutes=180.0)["settings"]["open-book"]["runs"][0]]
    ten = wholes[row_of(b, "claude-fable-5-2", minutes=600.0)["settings"]["open-book"]["runs"][0]]
    assert [f"{x:.2f}" for x in views.over_time([three], [30, 60, 90, 120, 150, 180])["tests"][0]["runs"][0]["curve"]] == ["28.84", "47.46", "54.52", "55.77", "55.94", "55.93"]
    assert [f"{x:.2f}" for x in views.over_time([ten], [30, 60, 90, 120, 150, 180, 240, 300, 360, 420, 480, 540, 600])["tests"][0]["runs"][0]["curve"]] == \
        ["2.77", "20.06", "37.60", "47.52", "54.48", "55.46", "56.64", "56.93", "57.31", "57.31", "57.35", "57.38", "57.38"]
    neon = wholes[row_of(b, "gemini-4-neon", minutes=180.0)["settings"]["open-book"]["runs"][0]]
    assert [f"{x:.2f}" for x in views.over_time([neon], [30, 60, 90, 120, 150, 180])["tests"][0]["runs"][0]["curve"]] == ["0.00", "12.33", "28.32", "40.08", "50.59", "53.65"]


if __name__ == "__main__":
    T.main(globals())
