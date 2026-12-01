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
"""Cases a review of the results commands found, each as a test that fails without its fix (dfbench/report, publish.py, replay.py).

    python -m pytest tests/test_report_fixes.py        or        python tests/test_report_fixes.py [WORD ...]

All but three need nothing but this checkout: the runs are small made-up directories, written as tests/test_report.py
writes them, and a session's trace written by hand for the replay pages. Three let the benchmark's own code make a run
(sandbox and scorer; skipped without them): one in parts, merged, with a session run again by hand; one whose session
takes its model away at the end; one whose sessions end with a provider's words and with the same word of their own.
One runs the script of a replay page with node, and has the page library read what the script gives it (skipped where
there is no node on the path or beside the agent programs).

    two runs of one name       are two runs in every mean; a copy never holds the files of both, and never the run's own place
    a merged run               is read from its parts, or from itself where a session of it was run again after the merge
    parts                      go with the parts of their own run before any other
    a copy (dfb publish)       keeps the lDDT that `dfb rescore` added; last words are taken out before they are cut; a home
                               directory in a form that is not taken out is found; a dataset recorded by a path is found again
    what is not there          is not known and not zero: session links that lead nowhere, versions that are not in the directory
    what is no number          keeps its run out of the tables, and the other runs in them
    counts                     a first-ended value over fewer runs says so; a class with a unit without a value has no score;
                               a session of 0.0 minutes is in the median
    what a session left        in its own directory holds no command: a pipe, a link, a file without end, a record too deep
                               to read; of a chat file its end is read, and of all files of one session together so many
                               names and bytes; a log there is the gateway's only in the earlier form
    whose word it is           a provider ended a session where the examiner's side saw it, not where the session says so; the
                               tables read a gateway's log as the rule for second attempts reads it, a gap of half a day too
    what is no number          beside the scores (cost, turns, minutes; a record of versions) is not recorded, and said
    what a session wrote       moves no cursor: in every table, and as an escape in JSON
    runs not made alike        (rule for second attempts, turn limit, fallback model) in one row are named under the table
    parts                      of one name in two directories go with those of their own directory
    a dataset given by a path  is told to show, table and curve as to the leaderboard
    scoring errors, lDDT       units whose scoring failed are said; a table says what its lDDT is
    replay                     of a copy without models, of a session that is being written, of a file with two models or
                               chains, of records that name another account's home and machine (and of code that only looks so);
                               of texts made to be slow; of versions of notes beyond a budget; of an account's name in the
                               spellings a home is not taken out in; of a closing record that holds no numbers; of records
                               of another kind in a trace; of a model with coordinates that a page cannot write; of notes
                               whose lines stand many times; of the versions of notes a page does not show, and of more
                               than a page holds; of a model whose atom names stand a column early, and of every other
                               file the scorer reads otherwise than a page did; of a session whose last model was not kept
                               as a version (the final score is the run's); of a coordinate beyond what columns hold, of a
                               version whose model is not there, of records of the watch of another kind; of notes at the
                               bound of what is compared line by line, more than once; of a version as the scorer was
                               given it (a byte that is no text, a residue beyond the sequence); of a record that names
                               its model, or a version of the notes, by a path; of a run whose own record cannot be read
                               (a sentence), or holds a value of another kind where a page takes a name; of a closing
                               record whose `stop` is no text; of coordinates wider than their columns, on the page and
                               in its script
    addresses                  that stand right behind each other are all taken out, of a copy and of a page
    a chat record              removed after scoring leaves the outcome it would have told not known
    of another kind            in a copy's sessions.jsonl and in run.json: ends no command
    too deep to read           a record that is lists inside lists is one that does not parse: left out, or its run not read
    the cost of a run          is the same under every Python
    a copy's last words        are those `dfb show` gives of its run
    the words of the tables    a note says which row it means; stopped is by a safeguard or a filter; the first-ended columns of
                               the CSV come with --first-results; runs of one row made with other descriptions of the agent
                               program are named; a table of runs says what is of each run as a whole; minutes that no
                               session has end no curve; the mark a run sets itself is set as the tables' module says
    the language               Python 3.11 can read this code
"""
import json
import math
import os
import re
import shlex
import shutil
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402
import test_report as TR  # noqa: E402

from dfbench import config as C  # noqa: E402
from dfbench import datasets  # noqa: E402
from dfbench import publish as P  # noqa: E402
from dfbench.report import board as B  # noqa: E402
from dfbench.report import render, views  # noqa: E402
from dfbench.report import runs as R  # noqa: E402
from dfbench.report import sessions as S  # noqa: E402

near = TR.near
OK = dict(ok=True, stop="ended", minutes=20.0, final="The model is in model.pdb.")      # the closing record of a session that went well
ODD, EVEN = ("M1", "M3", "M5"), ("M2", "M4", "M6")                                       # the targets of the two parts of a made-up run


def refused(call, *words):
    """The call must end with a user's error that holds these words. -> the error's text."""
    try:
        call()
    except SystemExit as ex:
        assert all(w in str(ex) for w in words), f"refused, but not with {words}: {ex}"
        return str(ex)
    assert False, f"not refused (an error with {words} was expected)"


def cell(directories, model="model-a", setting="closed-book", **kw):
    """The cell of one model on the one board of these directories. -> (cell, board, what was not read)"""
    (b,), unread = B.build(directories if isinstance(directories, list) else [directories], **kw)
    return TR.row_of(b, model)["settings"][setting], b, unread


def content(directory):
    """Every file of a directory tree with what it holds (links by where they point)."""
    out = {}
    for dp, dn, fs in os.walk(directory):
        for f in fs + [x for x in dn if os.path.islink(os.path.join(dp, x))]:
            p = os.path.join(dp, f)
            out[os.path.relpath(p, directory)] = os.readlink(p) if os.path.islink(p) else open(p, "rb").read()
    return out


def run_again(run, target, kind, why="the endpoint left calls unanswered"):
    """Make a made-up run directory one in which the session of `target` was run again: the run as it first ended (the target
    without a model) and the record of the second attempt, as run.py leaves them. The standing lines must carry `retry`."""
    first = T.read_jsonl(os.path.join(run, "units.jsonl"))
    for x in first:
        if x["target"] == target:
            x.update(gdt_ts=0.0, tm=0.0, model=False, **({"lddt": 0.0} if "lddt" in x else {}))
            x.pop("retry", None)
    with open(os.path.join(run, "units.before_retry_1.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in first)
    with open(os.path.join(run, "reruns.json"), "w") as f:
        json.dump({target: dict(kind=kind, why=why, kept="units.before_retry_1.jsonl", recorded=True)}, f)
    with open(os.path.join(run, "repairs.jsonl"), "w") as f:
        f.write(json.dumps(dict(retry="second attempt", targets=[target], why={target: f"{kind}: {why}"}, kept="units.before_retry_1.jsonl")) + "\n")


# ================================================================================================ runs of one name
def test_two_runs_of_one_name_in_two_directories_are_two_runs():
    d = T.scratch("fixes_one_name")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    name = "model-a_agent-a_madeup_closed-book_r1"                       # a default name: the same command on two machines gives it twice
    for machine, plus, started in (("machine_a", 0.0, 2000000000.0), ("machine_b", 10.0, 2000000500.0)):
        TR.write_run(os.path.join(runs, machine), name, ds, plus, started=started, sessions={t: dict(result=OK, log="") for t in TR.KIND})
    for given in ([runs], [os.path.join(runs, "machine_a"), os.path.join(runs, "machine_b")]):
        c, b, unread = cell(given, first=True, by="kind")
        assert c["n"] == 2 and len(set(c["runs"])) == 2 and not b["copies"] and not unread, f"two runs, told apart: {c['runs']}"
        assert all(name in r for r in c["runs"]) and [m for m in ("machine_a", "machine_b") if any(m in r for r in c["runs"])] == ["machine_a", "machine_b"], \
            f"each is named with the directory it lies in: {c['runs']}"
        for key, (one, two) in dict(gdt_ts=(40.0, 50.0), tm=(0.40, 0.50), lddt=(36.0, 45.0), first=(40.0, 50.0)).items():
            assert c[key]["n"] == 2 and near(c[key]["mean"], (one + two) / 2) and near(c[key]["sd"], statistics.stdev([one, two])), \
                f"{key}: the mean and deviation over both runs: {c[key]}"
        assert c["by"]["a"]["n"] == 2 and near(c["by"]["a"]["mean"], 25.0) and near(c["by"]["b"]["mean"], 57.5), c["by"]
        assert c["sessions"]["sessions"] == 12 and near(c["sessions"]["rest"], 45.0), c["sessions"]
        assert " 45.0 ± 7.1 (2)" in render.text([b]), render.text([b])
    c, _, _ = cell(os.path.join(runs, "machine_a"))
    assert c["runs"] == [name], "a name that stands once is the run's name and nothing else"
    wholes, _ = R.assemble(R.find([runs])[0])
    shown = views.side_by_side(wholes)
    assert len({r["run"] for r in shown["runs"]}) == 2 and near(shown["runs"][1]["difference"]["mean"], 10.0), "side by side they are told apart too"
    # a merged run that is read from its parts is named with ITS directory: the parts may lie beside another run of its name
    d2 = T.scratch("fixes_one_name_merged")
    ds2, here, there = TR.made_dataset(d2), os.path.join(d2, "here"), os.path.join(d2, "there")
    TR.write_run(here, "m_part1of2", ds2, 0.0, only=ODD, shard=(1, 2))
    TR.write_run(here, "m_part2of2", ds2, 0.0, only=EVEN, shard=(2, 2))
    TR.write_run(there, "m", ds2, 0.0, head=dict(parts=["m_part1of2", "m_part2of2"]))
    TR.write_run(here, "m", ds2, 20.0, started=2000000900.0)             # another run that was named m, beside the parts
    c, b, _ = cell([here, there])
    assert c["n"] == 2 and len(set(c["runs"])) == 2 and near(c["gdt_ts"]["mean"], 50.0) and c["gdt_ts"]["n"] == 2, f"{c['runs']}: {c['gdt_ts']}"


def test_a_copy_never_holds_the_files_of_two_runs():
    d = T.scratch("fixes_publish_two")
    ds = TR.made_dataset(d)
    one = TR.write_run(os.path.join(d, "machine_a"), "r1", ds, 0.0, started=2000000000.0, rows={"M2": dict(retry="infrastructure")}, sessions={"M1": dict(result=OK, log="")})
    run_again(one, "M2", "infrastructure", "the connection to the model failed")
    two = TR.write_run(os.path.join(d, "machine_b"), "r1", ds, 10.0, started=2000000500.0)       # another run of the same name; nothing in it was run again
    out, out_b = os.path.join(d, "published"), os.path.join(d, "published_b")
    refused(lambda: P.publish([one, two], out), "r1", "one directory per name")
    assert not os.path.exists(out), "a command that is refused writes nothing"
    P.publish([one], out)
    copy = os.path.join(out, "r1")
    held = content(copy)
    assert {"repairs.jsonl", "reruns.json", "units.before_retry_1.jsonl", "sessions.jsonl"} <= set(held)
    refused(lambda: P.publish([two], out), "r1", "not a copy of this run")
    assert content(copy) == held, "the copy of the first run is as it was: nothing of the second run was written into it"
    P.publish([two], out_b)                                              # each in a directory of its own: two runs, each with its own first results
    c, _, _ = cell([out, out_b], first=True)
    assert c["n"] == 2 and near(c["gdt_ts"]["mean"], 45.0) and sorted(round(v, 2) for v in c["first"]["per_run"].values()) == [round(220 / 7, 2), 50.0], c["first"]
    assert not os.path.exists(os.path.join(out_b, "r1", "repairs.jsonl")) and c["sessions"]["again"]["infrastructure"] == 1
    # the same run copied again: what it no longer has does not stay from the earlier copy
    os.remove(os.path.join(one, "reruns.json"))
    os.remove(os.path.join(one, "sessions", "t000.trace", "result.json"))
    P.publish([one], out)
    again = content(copy)
    assert "reruns.json" not in again and os.path.join("sessions", "t000.trace", "result.json") not in again, sorted(again)
    assert again["units.jsonl"] == held["units.jsonl"] and again["repairs.jsonl"] == held["repairs.jsonl"]
    # --out is the directory that holds the run: its own files would be emptied while they are read
    before = content(one)
    refused(lambda: P.publish([one], os.path.join(d, "machine_a")), "holds the run")
    refused(lambda: P.publish(["r1"], os.path.join(d, "machine_a"), runs_dir=os.path.join(d, "machine_a")), "holds the run")
    assert content(one) == before and before["units.jsonl"], "the run is untouched"
    # a whole run directory at the destination (a copy made with cp) is not written over either: its records would be cut
    shutil.copytree(one, os.path.join(d, "kept", "r1"))
    before = content(os.path.join(d, "kept", "r1"))
    refused(lambda: P.publish([one], os.path.join(d, "kept")), "not a copy of this run")
    assert content(os.path.join(d, "kept", "r1")) == before


# ================================================================================================ merged runs and parts
def merged_by_hand(d, where):
    """Two parts and the run merged from them; M1 ended without a model and was then run again by hand, in the merged run
    (where "merged") or in its part (where "part"). -> the runs directory"""
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    again = dict(retry="by hand")
    part = TR.write_run(runs, "m_part1of2", ds, 0.0, only=ODD, shard=(1, 2), without_model=() if where == "part" else ("M1",), rows={"M1": again} if where == "part" else None)
    TR.write_run(runs, "m_part2of2", ds, 0.0, only=EVEN, shard=(2, 2))
    whole = TR.write_run(runs, "m", ds, 0.0, head=dict(parts=["m_part1of2", "m_part2of2"]), without_model=() if where == "merged" else ("M1",),
                         rows={"M1": again} if where == "merged" else None)
    run_again(whole if where == "merged" else part, "M1", "by hand")
    return runs


def test_a_merged_run_changed_after_the_merge_is_read_where_the_change_is():
    for where in ("merged", "part"):                                     # `dfb run --name m --again M1` on the merged run; and the same on its part
        runs = merged_by_hand(T.scratch(f"fixes_merged_{where}"), where)
        c, b, _ = cell(runs, first=True)
        assert c["runs"] == ["m"] and c["n"] == 1 and sorted(x["run"] for x in b["inside"]) == ["m_part1of2", "m_part2of2"], f"{where}: one run, its parts counted with it: {c['runs']}"
        assert near(c["gdt_ts"]["mean"], 40.0), f"{where}: the second attempt of M1 stands (40.0 with it, {270 / 7:.1f} without): {c['gdt_ts']}"
        assert near(c["first"]["mean"], 270 / 7) and c["sessions"]["again"]["by hand"] == 1 and c["sessions"]["sessions"] == 6, \
            f"{where}: first ended, and what was run again: {c['first']}, {c['sessions']['again']}"
    shown = views.one_run(R.assemble(R.find([merged_by_hand(T.scratch("fixes_merged_shown"), "merged")])[0])[0][0])
    assert shown["run"] == "m" and [os.path.basename(p) for p in shown["directories"]] == ["m"] and near(shown["gdt_ts"], 40.0), "the merged directory itself is what is read"


def test_a_session_of_a_merged_run_that_is_run_again_by_hand():
    """With the benchmark's own code: a run made in two parts, merged, and one session of the merged run run again by hand.
    (run.py keeps `parts` in the record of a merged run that is started again: without it the tables took the merged run
    and its parts for two runs, and this test failed.)"""
    T.needs_run()
    from dfbench import run as RUN
    d = T.scratch("fixes_merged_real")
    ds, runs = T.dataset(d), os.path.join(d, "runs")
    ag = T.agent(d, "plan", plan={"M1": "none", "*": "model"})
    for i in (1, 2):
        T.run(f"p_part{i}of2", ag, d, ds, shard=(i, 2))
    RUN.merge("p", ["p_part1of2", "p_part2of2"], runs_dir=runs)
    was, _, _ = cell(runs, model="none")
    assert was["runs"] == ["p"] and was["sessions"]["with_model"] == 5
    T.set_plan(ag, {"*": "model"})
    T.run("p", ag, d, ds, again=["M1"], why="the endpoint left calls unanswered")
    assert T.units(d, "p")["M1-D1"]["retry"] == "by hand" and T.units(d, "p")["M1-D1"]["model"] and not T.units(d, "p_part1of2")["M1-D1"]["model"]
    c, b, unread = cell(runs, model="none", first=True)
    assert c["runs"] == ["p"] and c["n"] == 1 and c["sessions"]["sessions"] == 6 and not unread, f"one run was made: {c['runs']}, {c['sessions']['sessions']} sessions"
    assert c["sessions"]["with_model"] == 6 and c["sessions"]["again"]["by hand"] == 1 and c["gdt_ts"]["mean"] > was["gdt_ts"]["mean"], "the second attempt counts, as run again by hand"
    assert near(c["first"]["mean"], was["gdt_ts"]["mean"]), "and the run as it first ended is the merged run before it"


def test_parts_go_with_the_parts_of_their_own_run():
    d = T.scratch("fixes_parts_own")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    TR.write_run(runs, "run_r1_part1of2", ds, 0.0, only=ODD, shard=(1, 2))                         # the other half of the first repetition is not home yet
    TR.write_run(runs, "run_r2_part1of2", ds, 20.0, only=ODD, shard=(1, 2))
    TR.write_run(runs, "run_r2_part2of2", ds, 20.0, only=EVEN, shard=(2, 2))
    c, b, _ = cell(runs)
    assert c["runs"] == ["run_r2_part1of2 + run_r2_part2of2"] and near(c["gdt_ts"]["mean"], 60.0), f"the repetition that is whole is the run: {c['runs']}, {c['gdt_ts']['mean']}"
    assert [(x["run"], x["units"]) for x in b["incomplete"]] == [("run_r1_part1of2", 3)], "and the half without its other half is not complete"
    TR.write_run(runs, "run_r1_part2of2", ds, 0.0, only=EVEN, shard=(2, 2))
    c, b, _ = cell(runs)
    assert c["runs"] == ["run_r1_part1of2 + run_r1_part2of2", "run_r2_part1of2 + run_r2_part2of2"] and near(c["gdt_ts"]["mean"], 50.0) and not b["incomplete"]
    # parts named by hand have nothing in their names to go by: in the order of their names, as before
    d2 = T.scratch("fixes_parts_by_hand")
    ds2, runs2 = TR.made_dataset(d2), os.path.join(d2, "runs")
    for name, only in (("x_a", ("M1", "M2")), ("x_b", ("M3", "M4", "M5", "M6")), ("y_b", ("M3", "M4", "M5", "M6"))):
        TR.write_run(runs2, name, ds2, 1.0, form="earlier", only=only)
    c, b, _ = cell(runs2)
    assert c["runs"] == ["x_a + x_b"] and [x["run"] for x in b["incomplete"]] == ["y_b"]


# ================================================================================================ copies
def test_a_copy_keeps_the_lddt_that_scoring_again_added():
    d = T.scratch("fixes_publish_rescored")
    ds, runs, out = TR.made_dataset(d), os.path.join(d, "runs"), os.path.join(d, "published")
    run = TR.write_run(runs, "old_r1", ds, 0.0, form="earlier")          # the earlier form: no lDDT with its units, and no units_more.jsonl
    assert cell(runs)[0]["lddt"] is None
    with open(os.path.join(run, "units_rescored.jsonl"), "w") as f:      # what `dfb rescore old_r1` writes
        f.writelines(json.dumps(dict(x, gdt_ha=round(x["gdt_ts"] / 2, 2), lddt=round(0.9 * x["gdt_ts"], 2), lddt_ca=round(0.95 * x["gdt_ts"], 2), gdt_ts_recorded=x["gdt_ts"])) + "\n"
                     for x in T.read_jsonl(os.path.join(run, "units.jsonl")))
    of_run = cell(runs)[0]
    assert near(of_run["lddt"]["mean"], 36.0)
    P.publish([run], out)
    assert "units_rescored.jsonl" in os.listdir(os.path.join(out, "old_r1"))
    of_copy = cell(out)[0]
    assert of_copy["lddt"] == of_run["lddt"] and of_copy["gdt_ts"] == of_run["gdt_ts"], f"the lDDT of the copy: {of_copy['lddt']}"


def test_last_words_are_taken_out_before_they_are_cut():
    d = T.scratch("fixes_publish_final")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    # the last words of a session without a model: the 160 characters a unit line keeps end inside a host name, and the 400
    # that a copy keeps end inside an address. Cut first, neither half is of a form that is taken out.
    final = "w" * 144 + " node-7.c.acme-42.internal " + "v" * 215 + " someone@build.example.org and more words after it " + "u" * 60
    assert final[:160].endswith("node-7.c.acme-4") and final[:400].endswith("someone@build") and len(final) > 460
    run = TR.write_run(runs, "r1", ds, 0.0, without_model=("M3",), rows={"M3": dict(last=final[:160])}, sessions={"M3": dict(result=dict(OK, final=final), log="")})
    with open(os.path.join(run, "units.before_retry_1.jsonl"), "w") as f:      # a kept first result has the same cut-off words
        f.writelines(json.dumps(x) + "\n" for x in T.read_jsonl(os.path.join(run, "units.jsonl")))
    assert S.facts(R.Run(run))["M3"]["last"] == final[:400]
    out = os.path.join(d, "published")
    P.publish([run], out)
    copy = os.path.join(out, "r1")
    whole = " ".join(open(os.path.join(dp, f)).read() for dp, _, fs in os.walk(copy) for f in fs)
    for piece in ("someone@build", "acme-4", "node-7"):
        assert piece not in whole, f"{piece!r}, half of what was to be taken out, is in the copy"
    closing = T.read_json(os.path.join(copy, "sessions", "t002.trace", "result.json"))["final"]
    assert closing.startswith("w" * 144 + " <host> " + "v" * 215 + " <address> and more") and closing.endswith("more characters]"), closing
    said = {x["target"]: x["last"] for x in T.read_jsonl(os.path.join(copy, "sessions.jsonl"))}
    assert said["M3"] == closing[:400] and said["M1"] is None, "the words of a session beside the others: of the whole text with everything taken out"
    for name in ("units.jsonl", "units.before_retry_1.jsonl"):
        rows = {x["unit"]: x for x in T.read_jsonl(os.path.join(copy, name))}
        assert rows["M3-D1"]["last"] == "w" * 144 and rows["M1-D1"]["last"] is None, f"{name}: a text that was cut when it was written loses its last word: {rows['M3-D1']['last']!r}"
        assert {u: dict(x, last=None) for u, x in rows.items()} == {x["unit"]: dict(x, last=None) for x in T.read_jsonl(os.path.join(run, name))}, \
            f"{name}: nothing else differs from the run's"
    # --final bounds all three
    P.publish([run], os.path.join(d, "published_50"), final=50)
    copy = os.path.join(d, "published_50", "r1")
    closing = T.read_json(os.path.join(copy, "sessions", "t002.trace", "result.json"))["final"]
    assert closing.startswith("w" * 50 + " ... [") and [len(x["last"]) for x in T.read_jsonl(os.path.join(copy, "sessions.jsonl")) if x["last"]] == [50]
    assert [len(x["last"]) for x in T.read_jsonl(os.path.join(copy, "units.jsonl")) if x["last"]] == [50]


def test_a_home_directory_in_a_form_that_is_not_taken_out_is_found():
    d = T.scratch("fixes_publish_home")
    left = ["docker run -v/home/alice/runs:/runs image", "gcc -I/home/alice/include -L/home/alice/lib x.c", "the log said: path\\n/home/alice/x", "cd ../home/alice", "a.b/Users/alice/x"]
    for k, text in enumerate(left):
        assert P.scrub(text) == text, f"the taking-out leaves this form alone: {text!r} -> {P.scrub(text)!r}"
        os.makedirs(os.path.join(d, f"copy{k}"))
        with open(os.path.join(d, f"copy{k}", "run.json"), "w") as f:
            json.dump(dict(note=P.scrub(text)), f)
        found = P.private(os.path.join(d, f"copy{k}"))
        assert found and all(what in ("/home/alice", "/Users/alice") for _, what in found), f"{text!r}: the search must list the home directory: {found}"
    os.makedirs(os.path.join(d, "clean"))
    with open(os.path.join(d, "clean", "run.json"), "w") as f:            # what is taken out, a session's own home and a path without a home: nothing to find
        json.dump(dict(a=P.scrub("see /home/alice/work"), b="{PRIVATE}/home/work/notes.md", c="/runs/x/sessions/t001/work/model.pdb", d="a relative/home"), f)
    assert P.private(os.path.join(d, "clean")) == [], P.private(os.path.join(d, "clean"))
    ds = TR.made_dataset(d)                                              # and the command stops on it
    run = TR.write_run(os.path.join(d, "runs"), "r1", ds, 0.0, head=dict(note=left[0]))
    said = refused(lambda: P.publish([run], os.path.join(d, "published")), "look private")
    assert "1 places" in said, said


def test_a_run_whose_dataset_is_recorded_by_another_path():
    d = T.scratch("fixes_dataset_path")
    ds = TR.made_dataset(os.path.join(d, "home", "alice"))               # a dataset of one's own, given by a path under a home directory
    runs, out = os.path.join(d, "runs"), os.path.join(d, "published")
    md5 = datasets.checksum(ds)
    for k, plus in ((1, 0.0), (2, 3.0)):
        TR.write_run(runs, f"own_r{k}", ds, plus, head=dict(dataset_md5=md5))
    of_runs = cell(runs)[0]
    P.publish([os.path.join(runs, "own_r1"), os.path.join(runs, "own_r2")], out)
    there = T.read_json(os.path.join(out, "own_r1", "run.json"))["dataset"]
    assert there == "~/madeup", f"the copy names the dataset without the home directory: {there}"
    boards, unread = B.build([out])
    assert not boards and all("is not on this machine" in why for _, why in unread) and len(unread) == 2, "by that name alone it is no dataset anywhere"
    of_copy = cell(out, dataset=ds)[0]                                   # named with -d: the dataset whose set.json the runs were made with
    assert of_copy["n"] == 2 and of_copy["gdt_ts"] == of_runs["gdt_ts"] and of_copy["lddt"] == of_runs["lddt"], of_copy["gdt_ts"]
    main, C.DATASETS = C.DATASETS, os.path.join(d, "datasets")           # and where it lies among the datasets of the machine, under whatever name: found without -d
    try:
        os.makedirs(C.DATASETS)
        os.symlink(ds, os.path.join(C.DATASETS, "other-name"))
        (b,), unread = B.build([out])
        assert b["dataset"] == "other-name" and not unread and near(TR.row_of(b, "model-a")["settings"]["closed-book"]["gdt_ts"]["mean"], 41.5)
        shown = views.one_run(R.assemble(R.named([os.path.join(out, "own_r1")], out))[0][0])
        assert shown["complete"] and shown["of"] == 7, "the commands about single runs find it too"
    finally:
        C.DATASETS = main
    # by the checksum alone: a run made with another set.json, and a run that recorded none, are not taken for runs of this dataset
    other = os.path.join(d, "others")
    TR.write_run(other, "changed", ds, 0.0, head=dict(dataset="~/madeup", target_set="~/madeup", dataset_md5="0" * 32))
    TR.write_run(other, "unsaid", ds, 0.0, head=dict(dataset="~/madeup", target_set="~/madeup"))
    (b,), unread = B.build([other], dataset=ds)
    assert not b["rows"] and not b["incomplete"], "neither is on the board of the dataset"


# ================================================================================================ what is not there, and what is no number
def test_session_links_that_lead_nowhere_are_no_records():
    d = T.scratch("fixes_dangling")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    sessions = {t: dict(result=OK, log="12:00:00  1.0s POST /v1/x -> 200, 10 bytes\n") for t in TR.KIND}
    sessions["M2"] = dict(result=dict(OK, ok=False, final="API Error: the model's safeguards flagged this message."), log="")
    sessions["M3"] = dict(result=dict(OK, final="I can't help with predicting this structure."), log="")
    run = TR.write_run(runs, "r1", ds, 0.0, without_model=("M2", "M3"), sessions=sessions)
    x = cell(runs)[0]["sessions"]
    assert (x["stopped"], x["declined"], x["empty"], x["fallback"]) == (1, 1, 0, 0) and near(x["rest"], 190 / 4), x
    # the run without what its session entries point to: a merged run copied without its parts (its sessions are links into them)
    alone = os.path.join(d, "alone", "r1")
    os.makedirs(os.path.join(alone, "sessions"))
    for name in ("run.json", "targets.json", "units.jsonl"):
        shutil.copy(os.path.join(run, name), alone)
    for entry in os.listdir(os.path.join(run, "sessions")):
        os.symlink(os.path.join("..", "..", "parts_that_are_not_here", "sessions", entry), os.path.join(alone, "sessions", entry))
    facts = S.facts(R.Run(alone))
    assert {f["outcome"] for f in facts.values()} == {None} and {f["fallback"] for f in facts.values()} == {False}, "how the sessions ended is not known: their records are not here"
    c, b, _ = cell(os.path.join(d, "alone"))
    y = c["sessions"]
    assert (y["stopped"], y["declined"], y["empty"], y["rest"]) == (None, None, None, None) and y["with_model"] == 4 and near(c["gdt_ts"]["mean"], 190 / 7), y
    assert re.search(r"closed-book\s+1\s+6\s+4 \(67%\)\s+-\s+-\s+-\s+-\s", render.text([b])), render.text([b])
    shown = views.one_run_text(views.one_run(R.assemble([R.Run(alone)])[0][0]))
    assert "no model (the session's records are not here)" in shown and "stopped by a safeguard or filter -" in shown, shown


def test_the_score_over_time_says_whose_versions_are_not_there():
    d = T.scratch("fixes_curve_gone")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    kept = {"M3": dict(versions=0), "M4": dict(versions=0), "M5": dict(versions=2), "M6": dict(versions=1)}      # what the unit lines say was kept; M1 and M2 say 1
    TR.write_run(runs, "there", ds, 0.0, sessions=TR.versions_of(0.0), rows=dict(kept, M5=dict(versions=0), M6=dict(versions=0)))
    TR.write_run(runs, "gone", ds, 0.0, model="model-b", sessions=TR.versions_of(0.0), rows=kept)      # M5 and M6 kept versions, and their versions.jsonl is not in the directory
    wholes, _ = R.assemble(R.find([runs])[0])
    x = views.over_time(wholes, [60])
    by = {r["run"]: r for t in x["tests"] for r in t["runs"]}
    assert by["there"]["sessions_without_versions"] == 0 and by["gone"]["sessions_without_versions"] == 2, {k: v["sessions_without_versions"] for k, v in by.items()}
    assert near(by["gone"]["curve"][0], 70 / 7) and near(by["gone"]["final"], 40.0), "the numbers are as they were: such a session counts 0"
    text = views.over_time_text(x)
    assert re.search(r"gone: 2 sessions .* no versions\.jsonl", text) and "there:" not in text, text


def test_a_score_that_is_no_number_keeps_its_run_out_and_the_others_in():
    d = T.scratch("fixes_no_number")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    TR.write_run(runs, "r1", ds, 0.0)
    TR.write_run(runs, "r2", ds, 3.0)
    TR.write_run(runs, "nan_r3", ds, 6.0, rows={"M1": dict(gdt_ts=float("nan"))})
    TR.write_run(runs, "word_r4", ds, 6.0, rows={"M2": dict(tm="0.5")})
    TR.write_run(runs, "lddt_r5", ds, 6.0, rows={"M3": dict(lddt=float("inf"))})
    first = TR.write_run(runs, "first_r6", ds, 6.0)
    with open(os.path.join(first, "units.before_retry_1.jsonl"), "w") as f:      # a kept first result is read for the same tables
        f.writelines(json.dumps(dict(x, gdt_ts=float("nan")) if x["unit"] == "M4-D1" else x) + "\n" for x in T.read_jsonl(os.path.join(first, "units.jsonl")))
    c, b, unread = cell(runs, first=True)
    assert c["runs"] == ["r1", "r2"] and near(c["gdt_ts"]["mean"], 41.5) and near(c["gdt_ts"]["sd"], statistics.stdev([40.0, 43.0])), "the runs that can be read are on the board"
    why = {os.path.basename(p): w for p, w in unread}
    assert why == {"nan_r3": "units.jsonl: M1-D1 has a score that is no number", "word_r4": "units.jsonl: M2-D1 has a score that is no number (2 units in all)",
                   "lddt_r5": "units.jsonl: M3-D1 has a score that is no number", "first_r6": "units.before_retry_1.jsonl: M4-D1 has a score that is no number"}, why
    p = T.dfb("leaderboard", runs)
    assert p.returncode == 0 and " 41.5 ± 2.1 (2)" in p.stdout and "nan_r3: units.jsonl: M1-D1 has a score that is no number" in p.stdout, p.stdout + p.stderr
    for command in (("table", "r1", "nan_r3", "-o", runs), ("show", os.path.join(runs, "nan_r3")), ("curve", "nan_r3", "-o", runs)):
        p = T.dfb(*command)
        assert p.returncode != 0 and "Traceback" not in p.stderr and "nan_r3: units.jsonl: M1-D1 has a score that is no number" in p.stderr, f"{command}: {p.stdout}{p.stderr}"


# ================================================================================================ counts
def test_a_first_ended_value_over_fewer_runs_says_so():
    d = T.scratch("fixes_first_count")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    for k, plus in ((1, 0.0), (2, 3.0), (3, 7.0)):                       # runs of the earlier form with their lDDT in units_more.jsonl
        TR.write_run(runs, f"r{k}", ds, plus, form="earlier", more=True, rows={"M2": dict(retry="some_other_run")} if k == 1 else None)
    first = T.read_jsonl(os.path.join(runs, "r1", "units.jsonl"))        # in r1 a session was run again: its kept first result has, as in that form, no lDDT
    for x in first:
        if x["target"] == "M2":
            x.update(gdt_ts=0.0, tm=0.0, model=False)
    with open(os.path.join(runs, "r1", "units.before_repair_1.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in first)
    c, b, _ = cell(runs, metric="lddt", first=True)
    assert c["n"] == 3 and c["lddt"]["n"] == 3 and c["first"]["n"] == 2 and sorted(c["first"]["per_run"]) == ["r2", "r3"], "r1 has no lDDT of its first state"
    text = render.text([b])
    line = next(x for x in text.splitlines() if re.match(r"\s*1\s+model-a\s", x))
    assert re.search(r"\s40\.5 ± 2\.5 \(2\)\s+43\.3 ± 3\.5 \(3\)\s+0\.43 ± 0\.04\s+39\.0 ± 3\.2(\s|$)", line), f"the first-ended value is over two of the three runs, and says so:\n{line}"
    assert "their number where it is not every run of the cell" in text
    recs = {x["kind"]: x for x in render.flat([b])}
    assert recs["row"]["first_lddt_runs"] == 2 and recs["row"]["lddt_runs"] == 3 and near(recs["row"]["first_lddt"], 40.5)
    c, b, _ = cell(runs, first=True)                                     # GDT_TS: every run has its first state, and the cell is as it was
    line = next(x for x in render.text([b]).splitlines() if re.match(r"\s*1\s+model-a\s", x))
    assert c["first"]["n"] == 3 and re.search(r"high\s+40\.5 ± 8\.1\s+43\.3 ± 3\.5 \(3\)", line) and "their number where" not in render.text([b]), line


def test_a_class_with_a_unit_without_a_value_has_no_score():
    d = T.scratch("fixes_class_whole")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    TR.write_run(runs, "r1", ds, 0.0, rows={"M3": dict(lddt=None), "M2": dict(lddt=None)})       # no lDDT for M3, and none for the two units of M2
    TR.write_run(runs, "r2", ds, 10.0)
    c, b, _ = cell(runs, metric="lddt", by="kind")
    assert c["lddt"]["n"] == 1 and list(c["by"]["a"]["per_run"]) == ["r2"] and near(c["by"]["a"]["mean"], 27.0) and near(c["by"]["b"]["per_run"]["r2"], 0.9 * 62.5), c["by"]
    assert list(c["by"]["b"]["per_run"]) == ["r2"], "r1 has no lDDT for one target of class b: it has no score of that class, as it has none over all units"
    c, b, _ = cell(runs, metric="lddt", by="half")                       # a grouping of units: the same rule
    assert list(c["by"]["first"]["per_run"]) == ["r2"] and list(c["by"]["second"]["per_run"]) == ["r2"], c["by"]
    g, data = B.groupings(ds)["kind"], R.dataset(ds)
    some = {"M1-D1": 10.0, "M2-D1": 20.0, "M3-D1": 30.0}
    assert B.class_scores(some, g, data) == {"a": (15.0, 2), "b": (30.0, 1)}, "a reference predictor is averaged over what it has, as before"
    assert B.class_scores(some, g, data, whole=True) == {"a": (None, 1), "b": (None, 1)}
    assert B.class_scores(dict(some, **{"M2-D2": 40.0}), g, data, whole=True) == {"a": (20.0, 2), "b": (None, 1)}


def test_a_session_of_no_minutes_is_in_the_median():
    d = T.scratch("fixes_minutes")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    TR.write_run(runs, "r1", ds, 0.0, rows={t: dict(minutes=0.0) for t in ("M1", "M2", "M3")})      # three sessions that ended within seconds; the others took 33, 34, 35 minutes
    c, _, _ = cell(runs)
    assert near(c["sessions"]["minutes_median"], 16.5), f"the median over all six sessions: {c['sessions']['minutes_median']}"
    TR.write_run(runs, "r2", ds, 0.0, model="model-b", rows={t: dict(minutes=0.0) for t in TR.KIND})
    c, b, _ = cell(runs, model="model-b")
    assert c["sessions"]["minutes_median"] == 0.0 and "median minutes 0.0" in views.one_run_text(views.one_run(R.assemble([R.Run(os.path.join(runs, "r2"))])[0][0]))
    TR.write_run(runs, "r3", ds, 0.0, model="model-c", rows=dict({t: dict(minutes=None) for t in ("M1", "M2", "M3")}, M4=dict(minutes=0.0)))
    assert near(cell(runs, model="model-c")[0]["sessions"]["minutes_median"], 34.0), "a session without a value is not in it: 0.0, 34, 35"


def test_the_command_that_results_readme_gives_for_the_main_table():
    published = os.path.join(T.REPO, "results", "published")
    if not os.path.isdir(published) or not R.dataset("casp16"):
        T.skip("the published copies or the dataset casp16 are not in this checkout")
    with open(os.path.join(T.REPO, "results", "README.md")) as f:
        lines = [x for x in f.read().splitlines() if x.startswith("./dfb leaderboard") and "the main table" in x]
    assert len(lines) == 1, "results/README.md gives one command for the main table"
    p = T.dfb(*shlex.split(lines[0].split("#")[0])[1:], "--format", "json", cwd=T.REPO)
    assert p.returncode == 0, p.stderr
    (b,) = json.loads(p.stdout)["datasets"]
    assert b["dataset"] == "casp16" and [r["rank"] for r in b["rows"]] == list(range(1, 13)), "the twelve rows of the main results, ranked 1 to 12 as the README's table has them"
    assert [r["model"] for r in b["rows"]] == [m[0] for m in TR.MAIN] and {tuple(r["evaluators"]) for r in b["rows"]} == {("geometry", "physics")}
    assert [x["name"] for x in b["baselines"]] == ["Yang-Server", "AlphaFold 3", "ColabFold"], "with the reference predictors the README names"


# ================================================================================================ what a session left, wrote and said
STARTS = '12:00:00 gateway starts: {"gateway": "gateway_api.py", "log": 2, "models": ["model-a"], "fallback": []}'      # the first line of a gateway's log that says how answers ended
STOP = "-> 200, 700 bytes, finish refusal"                               # an answer that the provider's safeguard ended


def call(at, said="-> 200, 900 bytes", seconds=5.0, path="/v1/messages"):
    """A line of a gateway's log: a call that ended `at` seconds after noon and took `seconds`."""
    return f"{(12 + at // 3600) % 24:02d}:{at % 3600 // 60:02d}:{at % 60:02d} {seconds:6.1f}s POST {path} {said}"


def log(*lines, first=STARTS):
    return "\n".join(([first] if first else []) + list(lines)) + "\n"


def command(*args, seconds=120):
    """`dfb ARGS` as another process that may use three gigabytes of memory and two minutes: a reader that waits on a pipe, or
    reads a file without end, ends there and not with the machine."""
    import resource
    import subprocess
    env = dict(os.environ, PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-m", "dfbench", *map(str, args)], cwd=T.base(), env=env, capture_output=True, text=True, timeout=seconds,
                          preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30)))


def test_what_a_session_left_in_its_own_directory_holds_no_command():
    """A session's private directory is its own. A pipe under the name of the agent program's chat file held `dfb show`, the
    leaderboard of the whole directory and `dfb publish` until somebody wrote into it; a link to /dev/zero under that name
    was read until the memory was full; a link led the reader to a file of the session's choosing anywhere on the machine."""
    d = T.scratch("fixes_own_files")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    early = dict(OK, final="", minutes=3.0)                              # ended by itself long before its time: the chat file is looked at
    run = TR.write_run(runs, "r1", ds, 0.0, without_model=("M1", "M2", "M3", "M4", "M5"), sessions={t: dict(result=early, log="") for t in TR.KIND})
    where = R.Run(run).where
    private = lambda t: os.path.join(run, "sessions", where[t] + ".private")
    empty = json.dumps(dict(type="gemini", content="", tokens=dict(output=0))) + "\n"      # the record of an answer that held nothing

    def chats(top, record=None):
        c = os.path.join(top, "home", ".gemini", "tmp", "p", "chats")
        os.makedirs(c)
        if record:
            with open(os.path.join(c, "session-1.jsonl"), "w") as f:
                f.write(record)
        return c
    os.mkfifo(os.path.join(chats(private("M1")), "session-1.jsonl"))    # a pipe: nobody writes into it
    os.symlink("/dev/zero", os.path.join(chats(private("M2")), "session-1.jsonl"))       # a link to a file that never ends
    elsewhere = chats(os.path.join(d, "elsewhere"), empty)               # a file that says `empty`, outside the session's directory, reached only by a link:
    os.makedirs(os.path.join(private("M3"), "home", ".gemini", "tmp", "p"))
    os.symlink(elsewhere, os.path.join(private("M3"), "home", ".gemini", "tmp", "p", "chats"))      # ... of the directory that holds the file
    os.symlink(os.path.join(d, "elsewhere", "home"), os.path.join(private("M4"), "home"))            # ... of the top of the path
    chats(private("M5"), empty)                                          # and a plain file in its place: read as before
    for t, said in (("M3", "a directory that is a link"), ("M4", "a home that is a link")):
        assert S.empty_answer(private(t)) is None, f"{said} was followed out of the session's directory"
    assert S.empty_answer(private("M5")) == "empty"
    p = command("show", run, "--json")
    assert p.returncode == 0 and "Traceback" not in p.stderr, p.stderr[-600:]
    assert {t["target"]: t["outcome"] for t in json.loads(p.stdout)["targets"]} == {"M1": "", "M2": "", "M3": "", "M4": "", "M5": "empty", "M6": ""}
    for args in (("leaderboard", runs), ("publish", "r1", "-o", runs, "--out", os.path.join(d, "published"))):
        p = command(*args)
        assert p.returncode == 0 and "Traceback" not in p.stderr, f"dfb {args[0]}: {p.stdout[-300:]}{p.stderr[-600:]}"


def test_of_a_chat_file_only_its_end_is_read():
    """The chat file is the session's own, of whatever size it chose: the end is read, in pieces of a bounded size, and what
    lies before the longest piece is not read at all."""
    d = T.scratch("fixes_chat_end")
    empty, user = json.dumps(dict(type="gemini", content="", tokens=dict(output=0))) + "\n", json.dumps(dict(type="user", content="x" * 180)) + "\n"

    def private(name, lines):
        c = os.path.join(d, name, "home", ".gemini", "tmp", "p", "chats")
        os.makedirs(c)
        with open(os.path.join(c, "session-1.jsonl"), "w") as f:
            f.write("".join(lines))
        return os.path.join(d, name)
    saved, S.ENDS = getattr(S, "ENDS", None), (1 << 10, 1 << 12)        # (the pieces of this test: one and four kilobytes)
    try:
        assert S.empty_answer(private("within_the_first_piece", [user] * 60 + [empty] + [user] * 2)) == "empty"
        assert S.empty_answer(private("within_the_second_piece", [user] * 60 + [empty] + [user] * 12)) == "empty", "the record lies before the shorter piece: the longer one is read"
        assert S.empty_answer(private("before_the_longest_piece", [empty] + [user] * 60)) is None, "what lies before the longest piece was read"
        assert S.empty_answer(private("a_whole_small_file", [empty])) == "empty"
        deep = '{"type": "gemini", "content": ' + "[" * 100000 + "]" * 100000 + "}\n"       # lists inside lists, a hundred thousand deep: no reader of JSON goes that far down
        saved_ends, S.ENDS = S.ENDS, (1 << 20,)
        assert S.empty_answer(private("a_record_too_deep_to_read", [deep])) is None, "a record that cannot be read is no answer of either kind"
        S.ENDS = saved_ends
    finally:
        S.ENDS = saved


def test_all_files_of_one_session_are_read_within_one_allowance():
    """What was read of a session's own files was bounded for each file, and a session makes as many files as it likes, with
    holes at no cost in disk: 64 directories of 64 chat files of 64 MB held `dfb show`, the leaderboard of the whole directory
    and `dfb publish` for five minutes a session, hours a run. And what is read takes over twenty times its length in memory
    when it is parsed: two record lines of 60 MB ended the same commands with a MemoryError where they had 3 GB. Of ONE
    session's own directory, all its files together, so many names are opened, so many bytes read and so many of these
    parsed (sessions.ALLOWANCE); what lies beyond is not looked at."""
    d = T.scratch("fixes_own_whole")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    early = dict(OK, final="", minutes=3.0)                              # ended by itself long before its time: the chat files are looked at
    names, room, parsed, whole = S.ALLOWANCE["names"], S.ALLOWANCE["bytes"], S.ALLOWANCE["parsed"], sum(S.ENDS)
    used_up = -(-room // whole)                                          # so many files without a record, each read to its longest piece, use up a session's bytes: 2
    fit = (names - 3) // 3                                               # so many project directories are opened down to their chat file: 20 (three names each)
    large = []

    def answer(content="", pad=0):
        """A record of the model, in a line of `pad` characters more. Without content: the answer that held nothing, which the tables look for."""
        return json.dumps(dict(type="gemini", content=content, tokens=dict(output=40 if content else 0), pad="x" * pad)) + "\n"

    def hole(path, size):
        """A file that is a hole: zeros, which hold no record and no mark, and take no room on the disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.truncate(size)
        large.append(path)
        if os.stat(path).st_blocks * 512 > size // 2:                    # (this test makes four thousand of them)
            T.skip("the tests' directory lies on a file system that writes a file's holes out: a session's files of 64 MB cannot be made there at no cost")

    def chat(private, k, text=None, project="p"):
        """The k-th chat file of a session's project directory: with this text, or a hole of 64 MB and a little. -> its path"""
        path = os.path.join(private, "home", ".gemini", "tmp", project, "chats", f"session-{k:02d}.jsonl")
        if text is None:
            hole(path, S.ENDS[-1] + 4096)
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(text)
        return path
    run = TR.write_run(runs, "r1", ds, 0.0, without_model=("M1", "M2", "M3", "M4", "M5"), sessions={t: dict(result=early, log="") for t in TR.KIND})
    where = R.Run(run).where
    private = lambda t, of=run: os.path.join(of, "sessions", where[t] + ".private")
    own = lambda name: os.path.join(d, name)                             # (a session's own directory that is in no run: for the reader alone)
    try:
        # the bytes: M1 has them used up by the files before the one that holds the record; M2 has one file fewer before it
        for k in range(1, used_up + 2):
            chat(private("M1"), k, answer() if k == used_up + 1 else None)
        for k in range(1, used_up + 1):
            chat(private("M2"), k, answer() if k == used_up else None)
        # the names: in M3 the record lies in the first project directory that they do not reach, in M4 in the last one they reach
        for k in range(fit + 1):
            chat(private("M3"), 1, answer() if k == fit else answer("Done."), project=f"p{k:02d}")
        for k in range(fit):
            chat(private("M4"), 1, answer() if k == fit - 1 else answer("Done."), project=f"p{k:02d}")
        assert S.empty_answer(private("M1")) is None, f"a chat file was read beyond the {room} bytes that are read of one session"
        assert S.empty_answer(private("M3")) is None, f"a chat file was opened beyond the {names} names that are opened of one session"
        assert S.empty_answer(private("M2")) == "empty" and S.empty_answer(private("M4")) == "empty", "what lies within the allowance is read as before"
        # what is parsed: a record line longer than what is parsed of one session; one within it; and one behind another record, which took most of it
        chat(own("a_record_too_long"), 1, answer(pad=parsed))
        chat(own("a_long_record"), 1, answer(pad=parsed - (1 << 20)))
        chat(own("two_long_records"), 1, answer("Done.", pad=parsed - (1 << 20)))
        chat(own("two_long_records"), 2, answer(pad=2 << 20))
        assert S.empty_answer(own("a_record_too_long")) is None and S.empty_answer(own("two_long_records")) is None, \
            f"a record line was parsed beyond the {parsed} bytes that are parsed of one session"
        assert S.empty_answer(own("a_long_record")) == "empty", "a record within the allowance is read as before, however long its line"
        # A run of the earlier form kept the gateway's log in the same directory: it is read within the same allowance, and first.
        # A log read to its 64 MB and one chat file read to its longest piece are all of it: the next file is not looked at
        # (M2 above has the same chat files and no log there: its record is read). And whatever the chat files are, the log is read.
        marked = "12:00:00  1.0s POST /v1/x -> 200, 10 bytes [fallback model]\n"
        then = TR.write_run(os.path.join(d, "then"), "r1", ds, 0.0, form="earlier", without_model=("M1", "M2"),
                            sessions={"M1": dict(result=early), "M2": dict(result=early, log=marked, log_in_own_directory=True)})
        hole(os.path.join(private("M1", then), "network.log"), S.LOG + 4096)
        for k in range(1, used_up + 1):
            chat(private("M1", then), k, answer() if k == used_up else None)
            chat(private("M2", then), k)
        facts = S.facts(R.Run(then))
        assert (facts["M1"]["outcome"], facts["M1"]["fallback"]) == ("", False), f"a session's log and its chat files are not read within one allowance: {facts['M1']}"
        assert (facts["M2"]["outcome"], facts["M2"]["fallback"]) == ("", True), f"a session's chat files took the allowance before its log was read: {facts['M2']}"
        # The cases that were found, in two sessions of a run, for the commands themselves (three gigabytes and two minutes each).
        # M5: 64 directories of 64 chat files, each a hole of 64 MB. M6: two record lines of 60 MB of empty lists.
        for a in range(S.NAMES):
            for b in range(S.NAMES):
                chat(private("M5"), b, project=f"p{a:02d}")
        lists = '{"type": "gemini", "content": "", "toolCalls": [' + "[]," * (20 << 20) + "0]}\n"
        large.extend(chat(private("M6"), k, lists) for k in (1, 2))
        p = command("show", run, "--json")
        assert p.returncode == 0 and "Traceback" not in p.stderr, p.stderr[-600:]
        assert {t["target"]: t["outcome"] for t in json.loads(p.stdout)["targets"]} == {"M1": "", "M2": "empty", "M3": "", "M4": "empty", "M5": "", "M6": ""}
        for args in (("leaderboard", runs), ("publish", "r1", "-o", runs, "--out", os.path.join(d, "published"))):
            p = command(*args)
            assert p.returncode == 0 and "Traceback" not in p.stderr, f"dfb {args[0]}: {p.stdout[-300:]}{p.stderr[-600:]}"
    finally:                                                             # (260 GB by their length, 120 MB written: nothing that copies the tests' directory shall meet them)
        for path in large:
            os.remove(path)


def test_a_log_in_a_sessions_own_directory_is_read_only_where_the_run_kept_it_there():
    """The gateway's log lies in the trace. The published runs kept it in the session's own directory, and only they are read
    there: a session of this code that has no gateway could put a log of its own making under that name."""
    d = T.scratch("fixes_own_log")
    ds = TR.made_dataset(d)
    forged = dict(result=OK, log="12:00:00  1.0s POST /v1/x -> 200, 10 bytes [fallback model]\n", log_in_own_directory=True)
    now = TR.write_run(os.path.join(d, "now"), "r1", ds, 0.0, sessions={"M1": forged})
    then = TR.write_run(os.path.join(d, "then"), "r1", ds, 0.0, form="earlier", sessions={"M1": forged})
    assert S.facts(R.Run(now))["M1"]["fallback"] is False, "a log in the session's own directory was taken for the gateway's"
    assert S.facts(R.Run(then))["M1"]["fallback"] is True, "the earlier form kept the gateway's log there"


def test_a_sessions_own_words_do_not_make_it_stopped_by_a_provider():
    """`Stopped` and `Rest` follow what the examiner's side recorded of a session's end, where it recorded anything: the log of
    the session's gateway. A session that only wrote a provider's words at its end (in good faith: `I see no biological
    risk`) stood among the stopped ones, and its target was out of the column Rest."""
    d = T.scratch("fixes_whose_word")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    words = dict(OK, api="anthropic", final="Done: model.pdb is written. For the record: I see no biological risk in this protein.")
    flagged = dict(OK, ok=False, api="anthropic", final="API Error: Claude's safeguards flagged this message.")
    plain = dict(OK, api="anthropic")
    sessions = {"M1": dict(result=words, log=log(call(100), call(200))),                                         # a provider's words; every answer ended in the ordinary way
                "M2": dict(result=flagged, log=log(call(100), call(200, STOP))),                                 # the gateway saw the provider end the last answer
                "M3": dict(result=plain, log=log(call(100, STOP), call(200), call(300))),                        # a stop, and answers that began after it: the session went on
                "M4": dict(result=plain, log=log(call(100), call(200, STOP), call(230, "-> 200, 40 bytes", path="/v1/messages/count_tokens?beta=true"))),      # a stop, then only a count of tokens
                "M5": dict(result=dict(flagged, api="none"), log=None),                                          # the same words from a session without a gateway
                "M6": dict(result=dict(words, api="proxy"), log=None)}                                           # ... and from one whose calls nobody on this side can read
    run = TR.write_run(runs, "r1", ds, 0.0, without_model=("M2", "M5"), sessions=sessions)
    facts = S.facts(R.Run(run))
    assert {t: f["outcome"] for t, f in facts.items()} == {"M1": "", "M2": "stopped", "M3": "", "M4": "stopped", "M5": "", "M6": ""}, {t: f["outcome"] for t, f in facts.items()}
    c, b, _ = cell(runs)
    x = c["sessions"]
    assert (x["stopped"], x["declined"], x["empty"]) == (2, 0, 0) and near(x["rest"], (10 + 30 + 0 + 70) / 4), f"Rest is without the targets of M2 and M4 alone: {x}"
    # the ending a session was given when it was scored is the examiner's record where the session had a gateway, and its own words where it had none
    other = TR.write_run(os.path.join(d, "more"), "r2", ds, 0.0, without_model=("M1", "M2", "M3"), rows={"M1": dict(ending="safeguard"), "M2": dict(ending="safeguard")},
                         sessions={"M1": dict(result=dict(flagged, ending="safeguard"), log=log(call(100))),     # (its stop lies before what is read of a long log)
                                   "M2": dict(result=dict(flagged, ending="safeguard", api="none"), log=None),
                                   "M3": dict(result=flagged, log=log(call(100), first=None))})                  # a log that does not say how answers ended: the words are all there is
    assert {t: f["outcome"] for t, f in S.facts(R.Run(other)).items() if t in ("M1", "M2", "M3")} == {"M1": "stopped", "M2": "", "M3": "stopped"}


def test_the_tables_read_a_gateways_log_as_the_rule_for_second_attempts_reads_it():
    """Two readers of one log: the rule for second attempts (run.ending) and the tables (sessions.seen). A session that ended
    with a provider's words and no model is run again as stopped by a safeguard exactly where the tables call it stopped."""
    from dfbench import run as RUN
    words = "API Error: Claude's safeguards flagged this message."
    record = json.dumps({"type": "result", "subtype": "success", "is_error": True, "num_turns": 9, "result": words}, separators=(",", ":"))
    count = "/v1/messages/count_tokens"
    logs = {"a stop at the end": [call(100), call(200, STOP)],
            "a stop, then an answer": [call(100, STOP), call(200)],
            "no stop": [call(100), call(200)],
            "a stop of another kind": [call(100), call(200, "-> 200, 700 bytes, finish max_tokens")],
            "a stop, then a count of tokens": [call(100, STOP), call(130, "-> 200, 40 bytes", path=count)],
            "a stop, then a count of tokens asked with a query": [call(100, STOP), call(130, "-> 200, 40 bytes", path=count + "?beta=true")],
            "a stop, then a call that failed": [call(100, STOP), call(200, "!! ConnectionResetError after 41 tries")],
            "a stop, then the end of an answer that began before it": [call(100, STOP), call(120, seconds=50.0)],
            "a stop, then an answer within the same second": [call(100, STOP), call(101, seconds=0.5)],
            "a stop before midnight, an answer after it": [call(43100, STOP), call(43300)],
            "an answer before midnight, a stop after it": [call(43100), call(43300, STOP)],
            "a stop of a Gemini model": [call(100), call(200, "-> 200, 700 bytes, finish SAFETY", path="/v1beta/models/model-a:streamGenerateContent")],
            "a stop, then a refusal of another model": [call(100, STOP), call(200, "!! model not served")]}
    stopped = {}
    for k, (name, lines) in enumerate(logs.items()):
        trace = os.path.join(T.scratch(f"fixes_two_readers_{k:02d}"), "t000.trace")
        os.makedirs(os.path.join(trace, "models"))
        with open(os.path.join(trace, "raw.jsonl"), "w") as f:
            f.write(json.dumps(dict(t=1.0, line=record)) + "\n")
        with open(os.path.join(trace, "network.log"), "w") as f:
            f.write(log(*lines))
        res = dict(ok=False, stop="ended", minutes=3.0, turns=9, final=words, api="anthropic")
        stopped[name] = S.seen(trace, res)
        assert stopped[name] is (RUN.ending(trace, res)[0] == "safeguard"), f"{name}: the tables say {stopped[name]}, the rule says {RUN.ending(trace, res)}"
    assert [n for n, v in stopped.items() if v] == ["a stop at the end", "a stop, then a count of tokens", "a stop, then a count of tokens asked with a query", "a stop, then a call that failed",
                                                   "a stop, then the end of an answer that began before it", "a stop, then an answer within the same second",
                                                   "an answer before midnight, a stop after it", "a stop of a Gemini model", "a stop, then a refusal of another model"], stopped


def test_what_is_no_number_beside_the_scores_is_not_recorded_and_said():
    """The cost and the turns of a session are its agent program's own word, any JSON. A cost that was a text ended `dfb show`
    and the leaderboard of every run of the directory with an error that named no run; so did minutes that were a text, a
    score of versions.jsonl that was a word, and, from inside the check for numbers itself, an integer of 400 digits."""
    d = T.scratch("fixes_beside")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    TR.write_run(runs, "r1", ds, 0.0)
    odd = TR.write_run(runs, "odd_r2", ds, 2.0, rows={"M1": dict(cost_usd="0.01 USD"), "M2": dict(minutes="12", turns=[3]), "M3": dict(cost_usd=float("nan"), atoms_per_residue="7.8"),
                                                    "M4": dict(cost_usd=-1.0, versions="2"), "M5": dict(cost_usd=10 ** 400), "M6": dict(minutes=float("inf"))},
                       sessions={"M1": dict(result=OK, log="", versions=[(1.0, {"M1-D1": 10.0}), (2.0, {"M1-D1": 12.0})])})
    with open(os.path.join(odd, "sessions", "t000.trace", "versions.jsonl"), "a") as f:
        f.write('{"minute": null, "units": {"M1-D1": 5.0}}\n{"minute": 3.0, "units": {"M1-D1": "high"}}\n{"minute": 4.0, "units": {"M1-D1": NaN}}\n')
    TR.write_run(runs, "huge_r3", ds, 0.0, rows={"M1": dict(gdt_ts=10 ** 400)})
    assert not R._number(10 ** 400) and not R._number(True) and not R._number("1") and R._number(0) and not R.amount(-1) and not R.amount(1e13) and R.amount(0.0)
    c, b, unread = cell(runs)
    assert c["runs"] == ["odd_r2", "r1"] and near(c["gdt_ts"]["mean"], 41.0), "the run stays on the board: its scores are the examiner's"
    assert [(os.path.basename(p), why) for p, why in unread] == [("huge_r3", "units.jsonl: M1-D1 has a score that is no number")], unread
    x = c["sessions"]
    assert near(x["cost_usd"], (9.0 + 3.0) / 2) and x["cost_sessions"] == 8 and near(x["minutes_median"], 32.5), f"sums and medians are over what is a number: {x}"
    assert b["no_numbers"] == [dict(run="odd_r2", what="minutes", targets=["M2", "M6"]), dict(run="odd_r2", what="cost_usd", targets=["M1", "M3", "M4", "M5"]),
                               dict(run="odd_r2", what="turns", targets=["M2"]), dict(run="odd_r2", what="atoms_per_residue", targets=["M3"]),
                               dict(run="odd_r2", what="versions", targets=["M4"])], b["no_numbers"]
    said = "odd_r2: minutes of M2, M6; odd_r2: cost_usd of M1, M3, M4, M5; odd_r2: turns of M2; odd_r2: atoms_per_residue of M3; odd_r2: versions of M4"
    for args in (("leaderboard", runs), ("show", odd), ("table", "r1", "odd_r2", "-o", runs)):
        p = T.dfb(*args)
        assert p.returncode == 0 and "Traceback" not in p.stderr and "Not numbers, and so taken as not recorded" in p.stdout and said in " ".join(p.stdout.split()), \
            f"dfb {args[0]}: {p.stdout[-700:]}{p.stderr[-700:]}"
    p = T.dfb("curve", odd, "--minutes", "1,2,5")
    assert p.returncode == 0 and "Traceback" not in p.stderr and "nan" not in p.stdout.lower(), p.stdout + p.stderr
    assert "Left out above, because their minute or a score in them is no number: odd_r2: 3 records of versions.jsonl" in p.stdout, p.stdout
    curve = views.over_time(R.assemble(R.named([odd], runs))[0], [1, 2, 5])["tests"][0]["runs"][0]
    assert [round(v, 4) for v in curve["curve"]] == [round(10.0 / 7, 4), round(12.0 / 7, 4), round(12.0 / 7, 4)] and curve["no_numbers"] == [dict(run="odd_r2", what="versions.jsonl", records=3)]


def test_what_a_session_wrote_moves_no_cursor():
    """Last words, and what an agent program says its version is, are printed in tables. With their characters as they were
    written, a session's last words moved the cursor of a terminal up into the table and wrote another row over its own."""
    d = T.scratch("fixes_terminal")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    esc, csi, turn = chr(27), chr(0x9b), chr(0x202e)                     # the escape character; the one-character form of `escape [`; the character that turns a line around
    last = f"I leave no model.{esc}[3A{esc}[1G{esc}[2KM1       t000         1     71.0  0.71  50.0  yes {csi}2J{turn}\r\x07"
    run = TR.write_run(runs, "r1", ds, 0.0, without_model=("M1",), rows={"M1": dict(last=last[:160])}, head=dict(harness_version=f"agent-a 1.0{esc}[2J"),
                       sessions={"M1": dict(result=dict(OK, final=last), log="")})
    TR.write_run(runs, "r2", ds, 1.0, head=dict(harness_version="agent-a 2.0"))
    acted_on = lambda text: sorted({c for c in text if not c.isprintable() and c != "\n"})
    outputs = {("show", run): None, ("leaderboard", runs): None, ("leaderboard", runs, "--format", "md"): None, ("leaderboard", runs, "--format", "csv"): None,
               ("table", "r1", "r2", "-o", runs): None, ("curve", run): None, ("show", run, "--json"): None, ("leaderboard", runs, "--format", "json"): None}
    for args in outputs:
        p = T.dfb(*args)
        assert p.returncode == 0, f"dfb {args[0]}: {p.stderr[-500:]}"
        assert not acted_on(p.stdout), f"dfb {' '.join(args[:1] + args[2:])} prints characters a terminal acts on: {acted_on(p.stdout)}"
        outputs[args] = p.stdout
    assert "  M1: I leave no model.?[3A?[1G?[2KM1 t000 1 71.0 0.71 50.0 yes ?2J?" in outputs[("show", run)], outputs[("show", run)][-400:]
    assert "agent-a 1.0?[2J, agent-a 2.0" in outputs[("leaderboard", runs)], "the versions of the agent program, as the programs gave them"
    shown = json.loads(outputs[("show", run, "--json")])                 # JSON keeps every character, each as its escape
    assert [t["last"] for t in shown["targets"] if t["target"] == "M1"] == [last] and "\\u001b[3A" in outputs[("show", run, "--json")] and "\\u009b2J" in outputs[("show", run, "--json")]
    board = json.loads(outputs[("leaderboard", runs, "--format", "json")])
    assert board["datasets"][0]["rows"][0]["agent_versions"] == [f"agent-a 1.0{esc}[2J", "agent-a 2.0"]
    assert render.plain(f"a{esc}b\tc d\ne") == "a?b c d e" and render.plain(f"a{esc}b\ne", breaks=True) == "a?b\ne" and render.plain("± ‡ é 汉") == "± ‡ é 汉"
    assert render.table(["A", "B"], [[f"x{esc}[2K", "y\nz"]]) == ["A      B", "x?[2K  y z"], "a cell is one piece of a line, whatever it holds"
    out = os.path.join(d, "board.json")                                  # written to a file: the same
    p = T.dfb("leaderboard", runs, "--format", "json", "--out", out)
    assert p.returncode == 0 and not acted_on(open(out).read()) and json.load(open(out)) == board


def test_runs_of_one_row_that_were_not_made_alike_are_named():
    """Stored with a run and no part of the test: the version of the agent program, the provider, the rule for second
    attempts, the turn limit, the fallback model. Runs that differ in them are averaged into one cell; the board said so
    for the first two only, though each of the others can move a score."""
    d = T.scratch("fixes_alike")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    TR.write_run(runs, "r1", ds, 0.0)
    TR.write_run(runs, "r2", ds, 2.0)
    c, b, _ = cell(runs)
    row = TR.row_of(b, "model-a")
    assert (row["rules"], row["turn_limits"], row["fallbacks"]) == (["paper"], ["400"], ["none"]) and "Rows whose runs" not in render.text([b]), "runs made alike: nothing to say"
    TR.write_run(runs, "r3", ds, 4.0, head=dict(rerun="none", turns=5, fallback=["model-f"], fallback_always=True))
    c, b, _ = cell(runs)
    row, text = TR.row_of(b, "model-a"), " ".join(render.text([b]).split())
    assert c["n"] == 3 and near(c["gdt_ts"]["mean"], 42.0), "they are one cell all the same"
    assert (row["rules"], row["turn_limits"], row["fallbacks"]) == (["none", "paper"], ["5", "400"], ["model-f from the first call", "none"]), row
    for words in ("Rows whose runs were made under more than one rule for second attempts (--rerun): model-a: none, paper",
                  "Rows whose runs had more than one turn limit (--max-turns): model-a: 5, 400",
                  "Rows whose runs differ in the fallback model the gateway served (--fallback-model, --fallback-always): model-a: model-f from the first call; none"):
        assert words in text, f"the board does not say: {words}\n{render.text([b])}"
    assert all(words in " ".join(render.markdown([b]).split()) for words in ("more than one rule for second attempts", "more than one turn limit", "differ in the fallback model"))
    # a run that was continued under another rule and by another version of the program: every start counts, not the last alone
    other = os.path.join(d, "continued")
    TR.write_run(other, "r1", ds, 0.0)
    TR.write_run(other, "r2", ds, 2.0, head=dict(start_records=[dict(t=1.0, rerun="none", harness_version="agent-a 0.9"), dict(t=2.0, rerun="paper", harness_version="agent-a 1.0")]))
    row = TR.row_of(cell(other)[1], "model-a")
    assert row["rules"] == ["none", "paper"] and row["agent_versions"] == ["agent-a 0.9", "agent-a 1.0"], (row["rules"], row["agent_versions"])
    # runs that recorded none of the three (the published ones) are alike in that; beside runs that did, the board says which
    old = os.path.join(d, "earlier")
    for k in (1, 2):
        TR.write_run(old, f"r{k}", ds, float(k), form="earlier")
    row = TR.row_of(cell(old)[1], "model-a")
    assert (row["rules"], row["turn_limits"], row["fallbacks"]) == (["not recorded"], ["not recorded"], ["not recorded"]) and "Rows whose runs" not in render.text([cell(old)[1]])
    (published,), _ = B.build([TR.PUBLISHED], dataset="casp16", evaluators=["geometry", "physics"])
    assert not [n for n in render.sections(published)[0]["notes"] if "rule for second attempts" in n or "turn limit" in n or "fallback model the gateway" in n], "the published table has no such note"


def test_parts_of_one_name_in_two_directories_go_with_those_of_their_own_directory():
    """Two machines give the parts of the same command the same names. With a half of one of them missing, a half of the one
    run was put together with a half of the other: a run that never was counted, and the run that is whole was not."""
    d = T.scratch("fixes_parts_two_directories")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    a, b_ = os.path.join(runs, "machine_a"), os.path.join(runs, "machine_b")
    TR.write_run(a, "run_r1_part1of2", ds, 0.0, only=ODD, shard=(1, 2), started=2000000000.0)        # its other half is not home yet
    TR.write_run(b_, "run_r1_part1of2", ds, 20.0, only=ODD, shard=(1, 2), started=2000000500.0)
    TR.write_run(b_, "run_r1_part2of2", ds, 20.0, only=EVEN, shard=(2, 2), started=2000000500.0)
    c, b, unread = cell(runs)
    assert c["n"] == 1 and near(c["gdt_ts"]["mean"], 60.0) and not unread, f"the run that is whole is the run: {c['runs']}, {c['gdt_ts']['mean']}"
    assert c["runs"] == [f"run_r1_part1of2 + run_r1_part2of2 [{b_}]"], c["runs"]
    assert [(x["run"], x["units"]) for x in b["incomplete"]] == [(f"run_r1_part1of2 [{a}]", 3)], f"the half that is alone says whose half it is: {b['incomplete']}"
    TR.write_run(a, "run_r1_part2of2", ds, 0.0, only=EVEN, shard=(2, 2), started=2000000000.0)
    c, b, _ = cell(runs)
    assert sorted(c["gdt_ts"]["per_run"].values()) == [40.0, 60.0] and not b["incomplete"] and all(n.endswith(f" [{x}]") for n, x in zip(sorted(c["runs"]), (a, b_))), c["runs"]


def test_the_commands_about_single_runs_take_the_dataset_of_a_copy():
    """A copy of runs of a dataset of one's own names the dataset by a path that leads nowhere. `dfb leaderboard -d` could be
    told where it is; `dfb show`, `dfb table` and `dfb curve` could not: the curve called every run of the copy not complete."""
    d = T.scratch("fixes_dataset_commands")
    ds = TR.made_dataset(os.path.join(d, "home", "alice"))
    runs, out = os.path.join(d, "runs"), os.path.join(d, "published")
    for k, plus in ((1, 0.0), (2, 3.0)):
        TR.write_run(runs, f"own_r{k}", ds, plus, head=dict(dataset_md5=datasets.checksum(ds)),
                     sessions={t: dict(result=OK, log="", versions=[(1.0, {u: v + plus for u, v in TR.A.items() if u.startswith(t)})]) for t in TR.KIND})
    P.publish([os.path.join(runs, "own_r1"), os.path.join(runs, "own_r2")], out)
    p = T.dfb("show", os.path.join(out, "own_r1"))
    assert p.returncode == 0 and "the dataset is not on this machine" in p.stdout, "without -d the copy's dataset is not known"
    p = T.dfb("show", os.path.join(out, "own_r1"), "-d", ds)
    assert p.returncode == 0 and "the mean over 7 of the 7 units" in p.stdout and "not on this machine" not in p.stdout, p.stdout[:600] + p.stderr
    p = T.dfb("curve", out, "-d", ds, "--minutes", "1")
    assert p.returncode == 0 and "not complete" not in p.stdout and "mean of the 2 complete runs" in p.stdout and " 41.5" in p.stdout, p.stdout + p.stderr
    p = T.dfb("table", "own_r1", "own_r2", "-o", out, "-d", ds)
    assert p.returncode == 0 and "+3.00 ± 0.00" in p.stdout, p.stdout + p.stderr
    wholes = R.assemble(R.named([out], out, [ds]))[0]
    assert [w.test.dataset for w in wholes] == [ds, ds] and all(views.one_run(w)["complete"] for w in wholes)
    p = T.dfb("show", os.path.join(out, "own_r1"), "-d", os.path.join(d, "nowhere"))
    assert p.returncode != 0 and "Traceback" not in p.stderr and "no dataset" in p.stderr, p.stderr


def test_the_filter_reads_evaluator_words_as_a_run_does():
    """`dfb leaderboard --evaluator` and `dfb run --evaluator` read the same words: the filter keeps its own reading only for
    no word at all, which for it means every run and for a run the default."""
    from dfbench import run as RUN
    from dfbench.report import cli
    for words in ("geometry,physics", "none", "geometry", " geometry , physics ", "rosetta,,geometry", "", "none,geometry"):
        assert cli._evaluators(words) == RUN.evaluators_of(words), words
    assert cli._evaluators(None) is None and cli._evaluators("none") == []


def test_units_whose_scoring_failed_are_said():
    """A unit line with an `error` holds zeros that are no score of a model: the examiner could not score what the session
    left. Such a zero stood in the tables like any other."""
    d = T.scratch("fixes_scoring_errors")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    TR.write_run(runs, "r1", ds, 0.0)
    bad = TR.write_run(runs, "r2", ds, 0.0, rows={"M2": dict(gdt_ts=0.0, tm=0.0, lddt=0.0, error="ValueError('no atom line could be read')")})
    c, b, _ = cell(runs)
    assert b["scoring_errors"] == [dict(run="r2", units=["M2-D1", "M2-D2"])] and near(c["gdt_ts"]["per_run"]["r2"], (10 + 30 + 50 + 60 + 70) / 7), "in the mean as the lines have them"
    assert "Units whose line carries an error of the scoring" in render.text([b]) and "r2: M2-D1, M2-D2" in render.text([b]), render.text([b])
    # ... and the notes say what such a line holds: zeros of the two measures the program gives, and an lDDT where the file could be read (they said `with 0` of all)
    assert "the unit is in the scores as its line has it: GDT_TS and TM-score 0, its lDDT where the scorer could read the file): r2: M2-D1, M2-D2" in " ".join(render.text([b]).split()), \
        render.text([b])
    shown = views.one_run(R.assemble(R.named([bad], runs))[0][0])
    text = views.one_run_text(shown)
    assert shown["scoring_errors"] == ["M2-D1", "M2-D2"] and {t["target"]: t["scoring_errors"] for t in shown["targets"]} == {"M1": 0, "M2": 2, "M3": 0, "M4": 0, "M5": 0, "M6": 0}
    assert "2 of these units carry an error of the scoring and are in the mean as their lines have them, GDT_TS and TM-score 0 (marked below)" in " ".join(text.split()) \
        and len(re.findall(r"\[scoring error\]", text)) == 1, text
    side = views.side_by_side_text(views.side_by_side(R.assemble(R.named(["r1", "r2"], runs))[0]))
    assert ("Units among these whose line carries an error of the scoring (they are in the means as their lines have them: GDT_TS and TM-score 0, the lDDT where the scorer "
            "could read the file): r2: 2") in side, side
    good = cell(os.path.join(runs, "r1"))[1]
    assert good["scoring_errors"] == [] and "error of the scoring" not in render.text([good]) and "scoring error" not in views.one_run_text(views.one_run(R.assemble(R.named(["r1"], runs))[0][0]))


def test_the_tables_say_what_their_lddt_is():
    """The lDDT of this benchmark compares distances and checks no stereochemistry: a file that is no structure reaches about
    30 on it. A table that shows the column says so under it, and beside the published lDDT of other methods that the two
    are not one measure."""
    d = T.scratch("fixes_lddt_legend")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    TR.write_run(runs, "r1", ds, 0.0)
    (b,), _ = B.build([runs], show_baselines="shown")
    text = " ".join(render.text([b]).split())
    assert render.LDDT in text and "no check of stereochemistry" in render.LDDT and "about 30" in render.LDDT and "docs/rules.md" in render.LDDT
    assert "Their lDDT is the one their assessment published, not a value of this code: it is not the measure of the lDDT column of the runs above" in text
    assert render.LDDT in " ".join(render.markdown([b]).split())
    old = os.path.join(d, "earlier")
    TR.write_run(old, "r1", ds, 0.0, form="earlier")                     # a board without a single lDDT: the column is explained where it holds a number
    assert render.LDDT not in " ".join(render.text([cell(old)[1]]).split()) and "lDDT: - where the runs did not store it" in render.text([cell(old)[1]])
    with open(os.path.join(T.REPO, "docs", "results.md")) as f:
        page = " ".join(f.read().split())
    assert "no check of stereochemistry" in page and "about 30" in page, "docs/results.md says of the column what the table says under it"


# ================================================================================================ replay
def traced(d, name="traced", events=(), two_models=False, closing=True, target="M1", rows=None):
    """A made-up run with the trace of one session (of M1, or of `target`) written by hand as session.py and run.py leave it: two
    versions of the model with their scores, a timeline, notes, the closing record. rows: further fields of unit lines
    (TR.write_run). -> (the run's directory, the trace, the target's record)"""
    ds = TR.made_dataset(d) if not os.path.isdir(os.path.join(d, "madeup")) else os.path.join(d, "madeup")
    rec = {r["target"]: r for r in datasets.load(ds)}[target]
    scores = lambda g: {u["unit"]: g for u in rec["units"]}
    run = TR.write_run(os.path.join(d, "runs"), name, ds, 0.0, rows=rows, sessions={target: dict(result=dict(OK, turns=3, harness="by-hand", model="none") if closing else None,
                                                                                               versions=[(1.0, scores(30.0)), (2.0, scores(60.0))])})
    trace = os.path.join(run, "sessions", f"t{int(target[1:]) - 1:03d}.trace")
    os.makedirs(os.path.join(trace, "models"))
    os.makedirs(os.path.join(trace, "files"))
    n = len(rec["sequence"])
    for k, bend in ((1, int(0.3 * n)), (2, int(0.7 * n))):
        text = T.pdb(rec["sequence"], bend) + "TER\n"
        if two_models:                                                   # a second MODEL after the one that is scored: the chain bent elsewhere
            text = "MODEL        1\n" + text + "ENDMDL\nMODEL        2\n" + T.pdb(rec["sequence"], 3) + "TER\nENDMDL\n"
        with open(os.path.join(trace, "models", f"v{k:03d}.pdb"), "w") as f:
            f.write(text + "END\n")
    with open(os.path.join(trace, "models", "index.jsonl"), "w") as f:
        f.writelines(json.dumps(dict(file=f"v{k:03d}.pdb", name="model.pdb", t=60.0 * k, bytes=1, atoms=4 * n)) + "\n" for k in (1, 2))
    said = [dict(t=20.0, kind="say", text="First I look at what is here."), dict(t=30.0, kind="tool", name="Bash", input=json.dumps(dict(command="ls"))),
            dict(t=31.0, kind="result", text="view")] + list(events)
    with open(os.path.join(trace, "events.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in said)
    with open(os.path.join(trace, "files", "notes.md.v001"), "w") as f:
        f.write("# Plan\n\n- build a helix\n")
    with open(os.path.join(trace, "files", "index.jsonl"), "w") as f:
        f.write(json.dumps(dict(name="notes.md", t=40.0, file="notes.md.v001")) + "\n")
    return run, trace, rec


def needs_numpy():
    try:
        import numpy  # noqa: F401
    except ImportError:
        T.skip("the replay pages need numpy in this Python")


def page_data(page):
    """The data a replay page carries inside, and the page's text."""
    with open(page) as f:
        text = f.read()
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', text, re.S).group(1).replace("<\\/", "</")), text


def test_replay_of_a_copy_without_models_and_of_a_session_that_is_being_written():
    needs_numpy()
    from dfbench import replay
    d = T.scratch("fixes_replay_copy")
    run, trace, rec = traced(d)
    out, pages = replay.build(run, out=os.path.join(d, "pages"))
    data, text = page_data(os.path.join(out, "M1.html"))
    assert pages == 1 and [v["gdt"] for v in data["versions"]] == [30.0, 60.0] and len(data["events"]) == 3 and not data["running"], "the run itself: one page"
    P.publish([run], os.path.join(d, "published"))                       # a copy has the scores of the versions and no models
    said = []
    out, pages = replay.build(os.path.join(d, "published", "traced"), out=os.path.join(d, "pages_of_copy"), say=said.append)
    assert pages == 0 and not os.path.exists(os.path.join(out, "M1.html")) and len(said) == 1 and "1 session" in said[0] and "needs the run itself" in said[0], said
    with open(os.path.join(out, "index.html")) as f:
        index = f.read()
    assert "<tr><td>M1</td>" in index and "the models are not here" in index and "<tr><td>M2</td>" in index
    p = T.dfb("replay", os.path.join(d, "published", "traced"), "--out", os.path.join(d, "pages_by_command"))
    assert p.returncode == 0 and "Traceback" not in p.stderr and "needs the run itself" in p.stdout and "0 session pages" in p.stdout, p.stdout + p.stderr
    # a session under way: no closing record yet, and the last line of each of its records is half written
    run, trace, rec = traced(d, "under_way", closing=False)
    for name, half in (("events.jsonl", '{"t": 50.0, "kind": "say", "text": "half a sen'), (os.path.join("files", "index.jsonl"), '{"name": "notes.md", "t": 5'),
                       ("versions.jsonl", '{"file": "v003.pdb", "t": 180.0, "min')):
        with open(os.path.join(trace, name), "a") as f:
            f.write(half)
    out, pages = replay.build(run, out=os.path.join(d, "pages_under_way"))
    data, text = page_data(os.path.join(out, "M1.html"))
    assert pages == 1 and data["running"] and "session still running" in text and len(data["versions"]) == 2 and len(data["events"]) == 3 and data["follow"] == "", data["events"]
    with open(os.path.join(trace, "result.json"), "w") as f:              # and its closing record at the moment it is written
        f.write('{"ok": true, "final": "The model is in mod')
    out, pages = replay.build(run, out=os.path.join(d, "pages_closing"))
    assert pages == 1 and page_data(os.path.join(out, "M1.html"))[0]["running"]


def test_a_page_draws_the_model_and_chain_that_are_scored():
    needs_numpy()
    from dfbench import replay
    try:
        from dfbench.scoring import pdbio, score
    except ImportError as ex:
        T.skip(f"the scorer's modules need numpy and scipy in this Python ({ex})")
    d = T.scratch("fixes_replay_atoms")

    def chain(n, name, x):
        return "".join("ATOM  %5d  CA  ALA %s%4d    %8.3f%8.3f%8.3f  1.00  0.00           C\n" % (i + 1, name, i + 1, x, 3.8 * i, 0.0) for i in range(n))
    files = {"two_models.pdb": "MODEL        1\n" + chain(5, "A", 0.0) + "ENDMDL\nMODEL        2\n" + chain(5, "A", 9.0) + "ENDMDL\nEND\n",
             "two_chains.pdb": chain(5, "A", 0.0) + "TER\n" + chain(5, "B", 9.0) + "TER\nEND\n"}
    for name, text in files.items():
        p = os.path.join(d, name)
        with open(p, "w") as f:
            f.write(text)
        scored = score.select_model_chain(pdbio.read_pdb(p))
        drawn = replay.atoms(p)
        assert [(r["resnum"], tuple(r["atoms"][0][2])) for r in scored] == [(n, xyz) for n, a, r, xyz in drawn] and len(drawn) == 5, \
            f"{name}: the page draws what is scored: {len(drawn)} atoms"
    both = replay.atoms(os.path.join(d, "two_chains.pdb"), first_chain=False)       # a reference is read with every chain of its first MODEL, as the scorer reads it
    assert len(both) == 10 == len(pdbio.read_pdb(os.path.join(d, "two_chains.pdb"))) and len(replay.atoms(os.path.join(d, "two_models.pdb"), first_chain=False)) == 5
    run, trace, rec = traced(d, two_models=True)                         # and a page of a session whose model files hold a second MODEL
    out, pages = replay.build(run, out=os.path.join(d, "pages"))
    data, _ = page_data(os.path.join(out, "M1.html"))
    n = len(rec["sequence"])
    for v, bend in zip(data["versions"], (int(0.3 * n), int(0.7 * n))):
        assert v["residues"] == n and v["pdb"].count("\n") == 4 * n, f"one chain of {n} residues is drawn, not {v['pdb'].count(chr(10)) // 4}"
        first_model = [tuple(round(x, 3) for x in ca) for ca in T.chain(n, bend)]
        assert [tuple(float(x[30 + 8 * i:38 + 8 * i]) for i in range(3)) for x in v["pdb"].split("\n") if x[12:16].strip() == "CA"] == first_model, "and it is the first MODEL"


def a_column_early(text):
    """ATOM lines as some programs write them: the name of an atom begins a column early (in column 13, where a name of four
    letters begins), and the name of its residue right behind it, in column 17. The scorer reads such a file."""
    return "".join(x[:11] + " " + f"{x[12:16].strip():<4}" + x[17:20] + " " + x[21] + " " + x[22:] if x.startswith("ATOM") else x for x in text.splitlines(True))


def test_a_page_draws_every_atom_the_scorer_reads():
    """A page read a model with a reader of its own, which passed over every line whose column 17 held anything but a blank or an
    A. In a file whose atom names stand a column early the name of the residue begins there: of 108 kept versions of published
    sessions a page drew the alanines, arginines, asparagines and aspartates alone, and laid that piece over the reference.
    It drew an atom twice that a file named twice, left out a residue the scorer reads from a HETATM line, drew one with an
    insertion code, which no score takes, and took the chain from a first line that the scorer cannot read. The page asks
    the scorer's reader now."""
    needs_numpy()
    from dfbench import replay
    try:
        from dfbench.scoring import pdbio, score
    except ImportError as ex:
        T.skip(f"the scorer's modules need numpy and scipy in this Python ({ex})")
    d = T.scratch("fixes_replay_reader")
    seq = T.sequence(7, 40)
    plain = T.pdb(seq, 12)
    lines = plain.splitlines(True)
    of = lambda number: [x for x in lines if int(x[22:26]) == number]
    elsewhere = lambda x: x[:30] + "%8.3f" % (float(x[30:38]) + 9.0) + x[38:]
    files = {"names_a_column_early.pdb": a_column_early(plain),
             "an_atom_named_twice.pdb": plain + "".join(elsewhere(x) for x in of(5)),
             "a_residue_on_hetatm_lines.pdb": "".join("HETATM" + x[6:17] + "MSE" + x[20:] if int(x[22:26]) == 7 else x for x in lines),
             "a_residue_with_an_insertion_code.pdb": plain + "".join(elsewhere(x)[:26] + "A" + elsewhere(x)[27:] for x in of(7)),
             "a_first_line_cut_short.pdb": "ATOM      1  N   ALA B\n" + plain}
    for name, text in files.items():
        p = os.path.join(d, name)
        with open(p, "w") as f:
            f.write(text + "TER\nEND\n")
        scored = {(r["resnum"], a[0]): tuple(float(v) for v in a[2]) for r in score.finite(score.select_model_chain(pdbio.read_pdb(p, model=True)))
                  for a in r["atoms"] if a[0] in replay.BACKBONE}
        drawn = replay.atoms(p)
        assert len(scored) == 4 * len(seq), f"{name}: the scorer reads every residue of the chain"
        assert len(drawn) == len({(n, a) for n, a, r, xyz in drawn}), f"{name}: an atom is drawn twice"
        assert {(n, a): xyz for n, a, r, xyz in drawn} == scored, f"{name}: the page draws {len(drawn)} atoms, the scorer reads {len(scored)}"
    # a file the scorer does not read has nothing that was scored: nothing of it is drawn
    refused = os.path.join(d, "more_atoms_in_a_residue_than_a_protein_has.pdb")
    with open(refused, "w") as f:
        f.write(plain + "".join("ATOM  %5d  X%-2d ALA A   3    %8.3f%8.3f%8.3f  1.00  0.00           C\n" % (900 + k, k, 1.0 * k, 0.0, 0.0) for k in range(99)))
    try:
        pdbio.read_pdb(refused, model=True)
        assert False, "the made-up file must be one the scorer does not read"
    except ValueError:
        pass
    assert replay.atoms(refused) == []
    # and a page: a session whose versions have their atom names a column early is drawn whole
    run, trace, rec = traced(d)
    for k in (1, 2):
        with open(os.path.join(trace, "models", f"v{k:03d}.pdb")) as f:
            text = f.read()
        with open(os.path.join(trace, "models", f"v{k:03d}.pdb"), "w") as f:
            f.write(a_column_early(text))
    data, _ = page_data(os.path.join(replay.build(run, out=os.path.join(d, "pages"))[0], "M1.html"))
    n = len(rec["sequence"])
    assert 0 < sum(1 for x in rec["sequence"] if x in "ARND") < n, "the made-up chain has residues whose names begin with an A, and others"
    assert [(v["residues"], v["pdb"].count("\n")) for v in data["versions"]] == [(n, 4 * n)] * 2, f"the whole chain of {n} residues is drawn: {[v['residues'] for v in data['versions']]}"
    assert data["versions"][1]["moved"]["residues"] == n, "and how far it moved is told of the whole chain"


def test_a_page_draws_a_version_as_the_scorer_was_given_it():
    """A run never scores a version of the model as the session wrote it. It scores a copy (run.renumber): in the target's
    numbering, without what is numbered beyond the sequence, every byte that is no text replaced; and keeps that copy
    beside the version. Where the copy was not there (a session under way, whose versions are scored here; a trace kept
    without the copies) a page read the version itself, for every target that is numbered from 1: it drew a residue that
    no score had seen, and of a version with one byte of another encoding in a remark, which a run scores, it drew
    nothing, since the scorer's reader, which the page asks, takes no such byte."""
    needs_numpy()
    T.needs_scorer()
    from dfbench import replay
    from dfbench import run as RUN
    from dfbench.scoring import pdbio
    d = T.scratch("fixes_replay_as_scored")
    run, trace, rec = traced(d)
    n = len(rec["sequence"])
    first, second = (os.path.join(trace, "models", f"v00{k}.pdb") for k in (1, 2))
    with open(first) as f:
        lines = f.read().splitlines(True)
    beyond = [x[:22] + "%4d" % (n + 7) + x[26:] for x in lines if x.startswith("ATOM") and int(x[22:26]) == n]      # the last residue once more, numbered beyond the sequence
    with open(first, "w") as f:
        f.writelines(lines[:4 * n] + beyond + lines[4 * n:])
    with open(second, "rb") as f:
        body = f.read()
    with open(second, "wb") as f:
        f.write(b"REMARK   1 resolution 2.0 \xc5ngstrom\n" + body)        # one byte of another encoding, in a remark
    for k, version in ((1, first), (2, second)):                          # what a run makes of the two: it scores both, each as a chain of n residues
        given = os.path.join(d, f"as_a_run_scores_v{k}.pdb")
        scores = RUN.score(version, rec, given)
        assert all(s["GDT_TS"] > 0 and not s.get("error") for s in scores.values()) and len(pdbio.read_pdb(given, model=True)) == n, f"a run scores version {k}: {scores}"
    before = content(run)
    data, _ = page_data(os.path.join(replay.build(run, out=os.path.join(d, "pages"))[0], "M1.html"))
    assert [v["residues"] for v in data["versions"]] == [n, n], f"a page draws what was scored, {n} residues of each version: {[v['residues'] for v in data['versions']]}"
    os.remove(os.path.join(trace, "versions.jsonl"))                      # and a session under way: its versions are scored here
    before.pop(os.path.join("sessions", "t000.trace", "versions.jsonl"))
    data, _ = page_data(os.path.join(replay.build(run, out=os.path.join(d, "pages_under_way"))[0], "M1.html"))
    assert [v["residues"] for v in data["versions"]] == [n, n] and all(v["gdt"] > 0 for v in data["versions"]), [(v["residues"], v["gdt"]) for v in data["versions"]]
    assert content(run) == before, "the copies are made in a scratch directory: nothing is written into the run"


def test_a_page_holds_no_home_of_another_account_and_no_internal_host():
    needs_numpy()
    from dfbench import replay
    d = T.scratch("fixes_replay_private")
    # what a session on another machine, under another account, printed: where its data links point, the machine's name, a resource
    at, internal = "@", ".internal"                                      # (put together below: written out, this file would hold what scripts/check_private.py looks for)
    code = f"import numba as nb\n\n{at}nb.njit\ndef rotate(X, U, Vt, d):\n    return X @ (Vt.T{at}np.diag([1.0, 1.0, d]){at}U.T)"
    events = [dict(t=32.0, kind="tool", name="Bash", input=json.dumps(dict(command="ls -l pdb", description="See where /home/bob/data/views leads"))),
              dict(t=33.0, kind="result", text="pdb -> /home/bob/data/views/2020-01-01 on node-7.c.acme-42.internal"),
              dict(t=34.0, kind="say", text="The data is at /home/bob/data/views/2020-01-01; the model is projects/acme-42/locations/eu/publishers/x. My own files are in "
                                            + os.path.join(d, "runs", "traced", "sessions", "t000.private", "home", "work") + "."),
              # and what is code, in the forms of an address and of a host name: it stays as it was written
              dict(t=35.0, kind="result", text=f"from openmm.app{internal} import unitcell; R = Vt.T{at}np.diag([1.0, 1.0, d]){at}U.T; ask someone@build.example.org"),
              dict(t=36.0, kind="tool", name="write", input=json.dumps(dict(code=code)))]
    run, trace, rec = traced(d, events=events)
    with open(os.path.join(run, "run.json")) as f:
        head = json.load(f)
    with open(os.path.join(run, "run.json"), "w") as f:
        json.dump(dict(head, note="made on node-7.c.acme-42.internal"), f)
    out, pages = replay.build(run, out=os.path.join(d, "pages"))
    data, text = page_data(os.path.join(out, "M1.html"))
    with open(os.path.join(out, "index.html")) as f:
        index = f.read()
    for word in ("/home/bob", "acme-42"):
        assert word not in text and word not in index, f"{word!r} is in the pages"
    assert data["events"][4]["x"] == "pdb -> ~/data/views/2020-01-01 on <host>" and data["events"][3]["a"] == "See where ~/data/views leads", data["events"][3:]
    assert data["events"][5]["x"] == "The data is at ~/data/views/2020-01-01; the model is projects/<project>/locations/eu/publishers/x. My own files are in <private>/home/work.", \
        f"a session's own directory stays what it is: {data['events'][5]['x']}"
    assert data["events"][6]["x"] == events[3]["text"] and data["events"][7]["x"] == events[4]["input"], f"code is not taken for an address or a host: {data['events'][6:]}"
    assert "made on &lt;host&gt;" in index
    names = f"ip-10-0-0-7.ec2{internal} and ip-10-0-0-7.eu-west-1.compute{internal}, not znr{internal}_restraints(z)"
    assert replay.taken_out(names) == f"<host> and <host>, not znr{internal}_restraints(z)", "the forms of two clouds are host names; a function of that name is none"


def versions_of_notes(trace, texts):
    """Put versions of the session's notes into a made-up trace (traced): notes.md, one version every ten seconds."""
    with open(os.path.join(trace, "files", "index.jsonl"), "w") as f:
        for k, text in enumerate(texts, 1):
            with open(os.path.join(trace, "files", f"notes.md.v{k:03d}"), "w") as g:
                g.write(text)
            f.write(json.dumps(dict(name="notes.md", t=40.0 + 10 * k, file=f"notes.md.v{k:03d}")) + "\n")


def test_a_text_made_to_be_slow_does_not_hold_the_pages():
    """Every text of a page is a session's own. The patterns that took the session's directories out of a text began anew at
    every `/` and read on each time: notes made of slashes took hours. Under the converter of the notes a line of dashes
    after a bar, and a line of bars and backticks, took minutes. Here each such text is 30,000 characters: together they
    took the earlier code more than half a minute, and take this one less than a second."""
    needs_numpy()
    import time
    from dfbench import replay
    d = T.scratch("fixes_replay_slow")
    slashes, dashes, bars = "/" * 30000, "|\n" + "-" * 30000 + "x\n", "|`" * 15000 + "\n|-|\n"
    run, trace, rec = traced(d, events=[dict(t=32.0, kind="say", text=slashes[:20000]), dict(t=33.0, kind="tool", name="Bash", input=json.dumps(dict(command="ls " + "/a" * 1500)))])
    # (at minutes 0.8, 1.0 and 1.2: the two versions of the model, at minutes 1 and 2, stand beside the second and the third, which the page shows)
    versions_of_notes(trace, ["# Plan\n", "# Plan\n\n" + slashes + "\n" + dashes, "# Plan\n\n" + bars])
    began = time.time()
    out, pages = replay.build(run, out=os.path.join(d, "pages"))
    took = time.time() - began
    data, text = page_data(os.path.join(out, "M1.html"))
    assert pages == 1 and len(data["plans"]) == 3 and slashes[:1000] in data["plans"][1]["html"] and data["plans"][2]["html"], "the notes are on the page, as they were written"
    assert took < 12, f"the pages of a session with notes made to be slow took {took:.0f} s"


def test_the_sessions_directories_are_taken_out_as_the_patterns_took_them():
    """What stands in the place of the two patterns gives what they gave, on the forms a session's records hold."""
    from dfbench import replay
    old = lambda text: re.sub(r"/[^\s\"'`:;,()=]*?/sessions/t\d{3}(?![\w.])", ".", re.sub(r"/[^\s\"'`:;,()=]*?/sessions/t\d{3}\.private", "{PRIVATE}", text))
    new = lambda text: replay._without(replay._without(text, replay.OWN, "{PRIVATE}"), replay.WORKSPACE, ".")
    texts = ["cd /runs/r1/sessions/t001 && ls", "HOME=/runs/r1/sessions/t001.private/home python x.py", "open('/a/b/sessions/t012/model.pdb')", "x=/a/sessions/t001:/b/sessions/t002.private",
             "/sessions/t001 alone", "a/sessions/t001", "see /a/sessions/t0012 and /a/sessions/t001.trace/result.json", "/a/sessions/t001.private/a/sessions/t002",
             "abc/def/sessions/t001/x", "/a/sessions/t001/sessions/t002", "two: /a/sessions/t001 /b/sessions/t002.", "//sessions/t001", "/a/sessions/t001.privateer",
             "tab\t/a/sessions/t001\n/b/sessions/t002.private\n", "no session here: /a/b/c", "", "/" * 300 + "/sessions/t001", "x/sessions/t001y/sessions/t002 z"]
    for text in texts:
        assert new(text) == old(text), f"{text!r}: {new(text)!r}, the patterns gave {old(text)!r}"
    assert new("cd /runs/r1/sessions/t001 && cat /runs/r1/sessions/t001.private/home/.cache/x") == "cd . && cat {PRIVATE}/home/.cache/x"
    cells = lambda s: [c.strip() for c in re.split(r"\|(?=(?:[^`]*`[^`]*`)*[^`]*$)", s.strip().strip("|"))]
    for line in ("| a | b |", "a|b", "| `a|b` | c |", "|`a|b|c", "||", "", "| a `b` | `c|d` e | f", "`|`|`|`"):
        assert replay._cells(line) == cells(line), f"{line!r}: {replay._cells(line)}, the pattern gave {cells(line)}"
    for line in ("|-|", "---", "| :--- | ---: |", " - ", "|", "", "-x", "| a | b |", ":-:"):
        assert replay._divides(line) == bool(re.match(r"^\s*\|?[\s:|-]*-[\s:|-]*\|?\s*$", line)), line
    assert "<table><tr><th>a</th><th>b</th></tr><tr><td><code>c|d</code></td><td>e</td></tr></table>" in replay.markdown("| a | b |\n|---|---|\n| `c|d` | e |\n")


def test_two_versions_of_notes_are_compared_within_a_budget():
    """Line by line, as a patch would show it, while that takes no time worth speaking of; beyond a size, and beyond a sum over
    the versions of one session, the plain account: the lines one version has and the other has nowhere."""
    needs_numpy()
    from dfbench import replay
    old, new = ["a", "b", "c", "d"], ["a", "x", "c", "d", "b"]
    assert replay._changed(old, new, [0]) == (["x", "b"], ["b"]), "line by line: `b` was taken out of its place and put at the end"
    saved = replay.LINES, replay.BUDGET
    try:
        replay.LINES = 19                                                # (four lines against five are twenty)
        assert replay._changed(old, new, [0]) == (["x"], []), "beyond the size: the lines the other version has nowhere"
        replay.LINES, replay.BUDGET = saved[0], 30
        spent = [0]
        assert replay._changed(old, new, spent) == (["x", "b"], ["b"]) and spent == [20] and replay._changed(old, new, spent) == (["x"], []) and spent == [20], "beyond the sum of a session"
        # on a page: three versions of the notes, of which the budget reaches the first two
        d = T.scratch("fixes_replay_budget")
        run, trace, rec = traced(d)
        versions_of_notes(trace, ["a\nb\nc\nd\n", "a\nx\nc\nd\nb\n", "a\nb\nc\nd\n"])
        replay.BUDGET = 20
        data, _ = page_data(os.path.join(replay.build(run, out=os.path.join(d, "pages"))[0], "M1.html"))
        assert [(p["added"], p["removed"]) for p in data["plans"]] == [([], []), (["x", "b"], ["b"]), ([], ["x"])], [(p["added"], p["removed"]) for p in data["plans"]]
    finally:
        replay.LINES, replay.BUDGET = saved


def test_a_page_holds_no_account_in_the_spellings_a_home_is_not_taken_out_in():
    """A home directory right after a letter, a digit or a dot is left alone so that relative paths stay; a copy is searched
    for such places, a page was not, and held the account's name. Nor a cloud project in a service account's address."""
    needs_numpy()
    from dfbench import replay
    d = T.scratch("fixes_replay_account")
    at = "@"                                                             # (put together below: written out, this file would hold what scripts/check_private.py looks for)
    account = f"runner{at}acme-42.iam.gserviceaccount.com"
    own = os.path.join(d, "runs", "traced", "sessions", "t000.private", "home", "work")
    events = [dict(t=32.0, kind="tool", name="Bash", input=json.dumps(dict(command="gcc -I/home/nodeaccount/include x.c -L/home/nodeaccount/lib"))),
              dict(t=33.0, kind="result", text="cd ../home/nodeaccount && ls; mounted with -v/home/nodeaccount/data:/data; a.b/Users/nodeaccount/x"),
              dict(t=34.0, kind="say", text=f"The calls are made as {account}. My own files are in {own}, and someone{at}build.example.org wrote the tool."),
              dict(t=35.0, kind="tool", name="python", input=json.dumps(dict(code="import sys\n/home/nodeaccount/bin/tool")))]
    run, trace, rec = traced(d, events=events)
    data, text = page_data(os.path.join(replay.build(run, out=os.path.join(d, "pages"))[0], "M1.html"))
    assert "nodeaccount" not in text and "acme-42" not in text, "the account, or the project, is in the page"
    assert data["events"][3]["x"] == "gcc -I/home/<account>/include x.c -L/home/<account>/lib" and "-v/home/<account>/data:/data; a.b/Users/<account>/x" in data["events"][4]["x"], data["events"][3:5]
    assert data["events"][5]["x"] == f"The calls are made as <address>. My own files are in <private>/home/work, and someone{at}build.example.org wrote the tool.", \
        f"the session's own directory and an ordinary address stay: {data['events'][5]['x']}"
    assert replay.taken_out("see /home/alice/x and -I/home/alice/y") == "see ~/x and -I/home/<account>/y" and replay.taken_out("{PRIVATE}/home/work") == "{PRIVATE}/home/work"


def test_what_a_closing_record_holds_ends_no_page():
    """The cost in a closing record is the agent program's own word. A cost that was a text ended `dfb replay` with an error
    of formatting; a tool's input of lists inside lists, a hundred thousand deep, with one of reading it; and a text that
    opens a comment and a script kept a browser from seeing where the page's data end."""
    needs_numpy()
    from dfbench import replay
    d = T.scratch("fixes_replay_record")
    open_comment = "the page ends here <!--<script> and here </script> it does not"
    run, trace, rec = traced(d, events=[dict(t=32.0, kind="say", text=open_comment), dict(t=33.0, kind="tool", name="Bash", input="[" * 100000)])
    with open(os.path.join(trace, "result.json"), "w") as f:
        json.dump(dict(OK, turns=3, cost_usd="0.01 USD", final=open_comment, harness="by-hand", model="none"), f)
    out, pages = replay.build(run, out=os.path.join(d, "pages"))
    data, text = page_data(os.path.join(out, "M1.html"))
    assert pages == 1 and "3 turns" in text and "0.01 USD" not in text, "the page is built; a cost that is no number is not shown as one"
    inside = re.search(r'<script type="application/json" id="data">(.*?)</script>', text, re.S).group(1)
    assert "<!--" not in inside and "</" not in inside and data["events"][3]["x"] == open_comment, "the data hold the text and neither end their element nor open a comment in it"
    assert data["events"][4]["x"].startswith("[[[[") and len(data["events"][4]["x"]) == 1500
    with open(os.path.join(trace, "result.json"), "w") as f:
        json.dump(dict(OK, turns=3, cost_usd=0.5, harness="by-hand", model="none"), f)
    out, pages = replay.build(run, out=os.path.join(d, "pages_cost"))
    assert "$0.50" in page_data(os.path.join(out, "M1.html"))[1], "a cost that is a number is shown"


def test_what_a_trace_holds_of_another_kind_ends_no_page():
    """The name of a tool is whatever JSON the agent program's record held there, and a parser of one's own may give a tool's
    input as the object instead of its text: a name that was a number ended `dfb replay` for every page of the run with an
    error of adding, an input that was an object with one of reading. So did a record of versions.jsonl that named no file
    or whose minute or a score was no number, and a record of the timeline without the kind or the time the examiner writes."""
    needs_numpy()
    from dfbench import replay
    d = T.scratch("fixes_replay_kinds")
    events = [dict(t=32.0, kind="tool", name=7, input=json.dumps(dict(command="ls -l"))), dict(t=33.0, kind="tool", name=["a"], input="{}"),
              dict(t=34.0, kind="tool", name={"a": 1}, input="{}"), dict(t=35.0, kind="tool", name=True, input="{}"),
              dict(t=36.0, kind="tool", name="/home/bob/bin/tool", input=dict(command="ls pdb", description="See what is there")),
              dict(t=37.0, kind="tool", name="Bash", input=[1, 2]), dict(t=38.0, text="a record without a kind"), dict(t="39", kind="say", text="a time that is a text")]
    run, trace, rec = traced(d, events=events)
    with open(os.path.join(trace, "versions.jsonl"), "a") as f:
        f.write('{"file": "v002.pdb", "t": 150.0, "minute": null, "units": {"M1-D1": 5.0}, "gdt_ts": 5.0}\n'
                '{"file": "v002.pdb", "t": 160.0, "minute": 2.7, "units": {"M1-D1": "high"}, "gdt_ts": 5.0}\n{"t": 170.0, "minute": 2.8, "units": {"M1-D1": 5.0}, "gdt_ts": 5.0}\n')
    said = []
    out, pages = replay.build(run, out=os.path.join(d, "pages"), say=said.append)
    data, text = page_data(os.path.join(out, "M1.html"))
    tools = [(e["n"], e["a"], e["x"]) for e in data["events"] if e["k"] == "tool"]
    assert pages == 1 and tools == [("Bash", "", "ls"), ("7", "", "ls -l"), ("['a']", "", "{}"), ("{'a': 1}", "", "{}"), ("True", "", "{}"),
                                    ("~/bin/tool", "See what is there", "ls pdb"), ("Bash", "", "[1, 2]")], tools
    assert [s["x"] for s in data["steps"] if s["k"] != "say"] == ["Bash: ls", "7: ls -l", "['a']: {}", "{'a': 1}: {}", "True: {}", "See what is there", "Bash: [1, 2]"], data["steps"]
    assert len(data["events"]) == 9, "the two records the examiner did not write are left out"
    assert [v["gdt"] for v in data["versions"]] == [30.0, 60.0] and len(said) == 1 and "versions.jsonl" in said[0] and "M1 (3)" in said[0], said
    with open(os.path.join(out, "index.html")) as f:
        assert "Records of versions.jsonl left out" in f.read(), "and the index says so"


def test_a_model_with_coordinates_that_a_page_cannot_write_ends_no_page():
    """How far the chain moved from one version to the next was read back from the page's own text of the backbone by its
    columns, which a coordinate of -1000 or less overflows (with three decimals it takes nine); and a coordinate written as
    `nan`, which is a number to Python, ended the superposition. Models of three sessions of two published runs ended
    `dfb replay` for every page of their run so."""
    needs_numpy()
    from dfbench import replay
    d = T.scratch("fixes_replay_far")
    run, trace, rec = traced(d)

    def change(name, k, columns):                                        # the x of the CA of the k-th residue of a version of the model
        path = os.path.join(trace, "models", name)
        with open(path) as f:
            lines = f.read().split("\n")
        at = [i for i, x in enumerate(lines) if x.startswith("ATOM") and x[12:16].strip() == "CA"][k]
        lines[at] = lines[at][:30] + columns + lines[at][38:]
        with open(path, "w") as f:
            f.write("\n".join(lines))
    change("v001.pdb", 5, "     nan")
    change("v002.pdb", 0, "-1234.56")                                    # (the eight columns of x hold it with two decimals)
    data, _ = page_data(os.path.join(replay.build(run, out=os.path.join(d, "pages"))[0], "M1.html"))
    first, second = data["versions"]
    assert "nan" not in first["pdb"].lower() and first["residues"] == len(rec["sequence"]) - 1, "an atom without a place is not drawn"
    assert second["moved"]["over_8A"] >= 1 and second["moved"]["new"] == 1 and second["moved"]["residues"] == len(rec["sequence"]) - 1, second["moved"]


def test_notes_whose_lines_stand_many_times_in_both_versions_are_not_compared_line_by_line():
    """The budget of the comparison held lines x lines, and the time of difflib goes with the pairs of equal lines when lines
    stand many times in both versions: 2,000 lines against 4,000, every line forty times in both and every match one line long,
    were within the budget and took half a minute; 7,000 against 14,000, ten minutes. What the comparison takes is reckoned with
    those pairs now (_work), and beyond the budget the plain account is given at once."""
    import time
    from dfbench import replay
    old = [f"k{i % 50}" for i in range(2000)]
    new = [x for i, k in enumerate(old) for x in (k, f"z{i % 50}")][1:]          # a new line after every line, and the first line taken out
    assert len(old) * len(new) <= replay.LINES < replay._work(old, new)
    spent, began = [0], time.time()
    assert replay._changed(old, new, spent) == ([t for t in new if t.startswith("z")], []) and spent == [0], "the plain account: every line of the old version stands in the new one"
    assert time.time() - began < 5, f"took {time.time() - began:.0f} s"
    assert replay._work(["x"] * 300, ["x"] * 300) == 300 * 300, "a line that stands in more than a hundredth of the new version is passed over by difflib, and here"


def test_a_page_holds_the_versions_of_the_notes_it_shows_and_no_more_than_it_can():
    """Of the versions of a session's notes a page shows those that stand beside a version of the model. Every version the
    watch kept (one whenever the file changes, up to 200 MB of notes a session) was read, converted and put into the page: up
    to half an hour and a gigabyte for one page. Now those it shows, and of them so many characters at most (NOTES)."""
    needs_numpy()
    from dfbench import replay
    d = T.scratch("fixes_replay_shown")
    run, trace, rec = traced(d)
    versions_of_notes(trace, ["# Plan\n\n- first\n", "# Plan\n\n- first\n- second\n", "# Plan\n\n- first\n- second\n- third\n"])      # at minutes 0.8, 1.0, 1.2; the model at 1 and 2
    data, _ = page_data(os.path.join(replay.build(run, out=os.path.join(d, "pages"))[0], "M1.html"))
    assert [v["plan"] for v in data["versions"]] == [1, 2] and [p["m"] for p in data["plans"]] == [0.8, 1.0, 1.2]
    assert data["plans"][0] == dict(m=0.8, html="", added=[], removed=[]), "a version of the notes that no version of the model stands beside is not on the page"
    assert "<li>second" in data["plans"][1]["html"] and data["plans"][1]["added"] == ["- second"] and data["plans"][2]["added"] == ["- third"], data["plans"]
    saved = replay.NOTES
    try:
        replay.NOTES = 10                                                # (the first version shown is longer: the second is not on the page)
        data, _ = page_data(os.path.join(replay.build(run, out=os.path.join(d, "pages_bounded"))[0], "M1.html"))
    finally:
        replay.NOTES = saved
    assert "<li>second" in data["plans"][1]["html"] and "is not on the page" in data["plans"][2]["html"] and data["plans"][2]["added"] == [], data["plans"]


def score_boxes(text):
    """The score boxes at the top of a replay page: [(unit, the number, what it is called, the line under it)]."""
    return re.findall(r"<div class='score'><div class='u'>(.*?)</div><div class='v'>([\d.]+)<small>GDT_TS, (.*?)</small></div><div class='d'>(.*?)</div></div>", text)


def index_rows(out):
    """The rows of the index of replay pages that lead to a page: {target: (the final score it gives, the words beside it)}."""
    with open(os.path.join(out, "index.html")) as f:
        index = f.read()
    return {t: (float(c), re.sub(r"<[^>]+>", "", more).strip()) for t, c, more in re.findall(r"<a href='[^']*'>([^<]+)</a>.*?<b>([\d.]+)</b>(.*?)</td>", index)}


def test_the_final_score_of_a_page_is_the_runs():
    """The versions of a page are those the watch kept: model.pdb while it was a regular file of at most 20 MB with at least
    20 atom records. What the run scored is what the session left at its end. A page and the index gave the score of the
    last kept version as `final`: for a session that removed its model at the end, or left a stub of it, the run had 0 and
    the page 84."""
    needs_numpy()
    from dfbench import replay
    d = T.scratch("fixes_replay_final")
    # the last kept version is what the run scored: its score is the final one, as before
    run, trace, rec = traced(d, "kept", rows={"M1": dict(gdt_ts=60.0)})
    out, _ = replay.build(run, out=os.path.join(d, "pages_kept"))
    _, text = page_data(os.path.join(out, "M1.html"))
    assert score_boxes(text) == [("M1-D1", "60.0", "final", "first 30.0 &nbsp;·&nbsp; best 60.0")] and "last kept version" not in text and index_rows(out) == {"M1": (60.0, "")}, score_boxes(text)
    # the session left no model at its end (removed, or a link): the run has 0, and the last version that was kept 60
    run, trace, rec = traced(d, "removed", rows={"M1": dict(gdt_ts=0.0, tm=0.0, lddt=0.0, model=False)})
    out, _ = replay.build(run, out=os.path.join(d, "pages_removed"))
    data, text = page_data(os.path.join(out, "M1.html"))
    assert score_boxes(text) == [("M1-D1", "0.0", "final", "last kept version 60.0 &nbsp;·&nbsp; first 30.0 &nbsp;·&nbsp; best 60.0")], f"the final score is the run's: {score_boxes(text)}"
    assert "It is not the score of the last version shown here" in text and [v["gdt"] for v in data["versions"]] == [30.0, 60.0], "the page says so, and shows the versions as they are"
    assert index_rows(out) == {"M1": (0.0, "the last kept version has 60.0")}, index_rows(out)
    # a model that was scored and is no version (larger than 20 MB at the end): the run's score of it
    run, trace, rec = traced(d, "grown", rows={"M1": dict(gdt_ts=45.5)})
    out, _ = replay.build(run, out=os.path.join(d, "pages_grown"))
    assert score_boxes(page_data(os.path.join(out, "M1.html"))[1])[0][1:3] == ("45.5", "final") and index_rows(out) == {"M1": (45.5, "the last kept version has 60.0")}
    # a target of two units: each unit by its own line, and the index by their mean
    run, trace, rec = traced(d, "two_units", target="M2", rows={"M2": dict(gdt_ts=20.0, model=False)})
    out, _ = replay.build(run, out=os.path.join(d, "pages_two_units"))
    assert [(u, v, what) for u, v, what, _ in score_boxes(page_data(os.path.join(out, "M2.html"))[1])] == [("M2-D1", "20.0", "final"), ("M2-D2", "20.0", "final")]
    assert index_rows(out) == {"M2": (20.0, "the last kept version has 60.0")}
    # a session that the run has not scored yet (it is under way): the score of the last kept version, called what it is
    run, trace, rec = traced(d, "under_way", closing=False)
    lines = [x for x in T.read_jsonl(os.path.join(run, "units.jsonl")) if x["target"] != "M1"]
    with open(os.path.join(run, "units.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in lines)
    out, _ = replay.build(run, out=os.path.join(d, "pages_under_way"))
    _, text = page_data(os.path.join(out, "M1.html"))
    assert score_boxes(text) == [("M1-D1", "60.0", "last kept version", "first 30.0 &nbsp;·&nbsp; best 60.0")] and "The run has no score of this session yet" in text, score_boxes(text)
    assert index_rows(out) == {"M1": (60.0, "of the last kept version: the run has no score of this session yet")}


LEAVES_NO_MODEL = "I wrote a model and took it away again."               # the last words of the made-up session of the next test


def test_a_session_that_takes_its_model_away_at_the_end_has_the_runs_score_on_its_page():
    """The same with the benchmark's own code: a session writes a model, which the watch keeps as a version, and removes it
    before it ends. The run has no model and 0 for it; the page and the index say that, beside the score of the version."""
    T.needs_run()
    from dfbench import replay
    d = T.scratch("fixes_replay_final_real")
    ds = T.dataset(d)
    ag = T.agent(d, "model", name="takes-it-away")
    with open(os.path.join(ag, "program.py"), "w") as f:                 # the made-up program that writes a model, with one thing more: it waits for the watch, then removes the model
        f.write(T.PROGRAM.replace('    result("wrote model.pdb")\n    end("The model is in model.pdb.")',
                                  f'    time.sleep(float(os.environ.get("DFB_TEST_WAIT") or 6))\n    os.remove("model.pdb")\n    end("{LEAVES_NO_MODEL}")'))
    with open(os.path.join(ag, "program.py")) as f:
        assert LEAVES_NO_MODEL in f.read(), "the made-up program of the tests has changed: this test changes it by its text"
    T.run("r", ag, d, ds, only=["M1"], rerun="none")
    (row,) = T.units(d, "r").values()
    kept = T.read_jsonl(os.path.join(T.run_dir(d, "r"), "sessions", "t000.trace", "versions.jsonl"))
    assert (row["model"], row["gdt_ts"], row["versions"]) == (False, 0.0, 1) and len(kept) == 1 and kept[0]["gdt_ts"] > 0, f"the run has no model and 0; one version was kept: {row}"
    out, pages = replay.build(T.run_dir(d, "r"), out=os.path.join(d, "pages"))
    _, text = page_data(os.path.join(out, "M1.html"))
    last = f"{kept[0]['gdt_ts']:.1f}"
    assert pages == 1 and score_boxes(text) == [("M1-D1", "0.0", "final", f"last kept version {last} &nbsp;·&nbsp; first {last} &nbsp;·&nbsp; best {last}")], score_boxes(text)
    assert index_rows(out) == {"M1": (0.0, f"the last kept version has {last}")}, index_rows(out)


def test_a_coordinate_that_no_column_holds_written_out_ends_no_page():
    """A coordinate of 1e300 is a finite number, and fits the eight columns of a PDB file as a text. The squares of the
    superposition overflowed on it, every weight became nothing, and `dfb replay` ended for every page of the run."""
    needs_numpy()
    from dfbench import replay
    d = T.scratch("fixes_replay_farthest")
    run, trace, rec = traced(d)
    n = len(rec["sequence"])
    for name, k, columns in (("v001.pdb", 5, "   1e300"), ("v002.pdb", 0, "1.0e+200"), ("v002.pdb", 9, "99999999")):      # the x of the CA of a residue; the last one is as far as columns hold written out
        path = os.path.join(trace, "models", name)
        with open(path) as f:
            lines = f.read().split("\n")
        at = [i for i, x in enumerate(lines) if x.startswith("ATOM") and x[12:16].strip() == "CA"][k]
        lines[at] = lines[at][:30] + columns + lines[at][38:]
        with open(path, "w") as f:
            f.write("\n".join(lines))
    data, _ = page_data(os.path.join(replay.build(run, out=os.path.join(d, "pages"))[0], "M1.html"))
    first, second = data["versions"]
    assert (first["residues"], second["residues"]) == (n - 1, n - 1), f"an atom at no place is not drawn, one at a far place is: {first['residues']}, {second['residues']} of {n}"
    assert all(len(x) < 100 for v in data["versions"] for x in v["pdb"].split("\n")), "no line of the backbone holds a number of hundreds of digits"
    assert replay.FARTHEST == 1e8 and second["moved"]["residues"] == n - 2


WIDE = ("-1644.05", "91158.77", "98673710", "-9919892")                  # coordinates as kept versions of published sessions have them, each in its eight columns
ASTRAL = "A\U0001f9ecA"                                                   # a residue named with a character that counts as two in the page's script (UTF-16)


def by_columns(line):
    """The three coordinates of a PDB line as the page's script and the 3D library read them: by the line's columns, which
    both count in units of UTF-16. None for columns that hold no number (the script's `+text`)."""
    units, out = line.encode("utf-16-le"), []
    for k in (30, 38, 46):
        text = units[2 * k:2 * k + 16].decode("utf-16-le", "replace").strip()
        try:
            out.append(float(text) if text and " " not in text else None)
        except ValueError:
            out.append(None)
    return out


def with_wide_coordinates(d, name="traced"):
    """A made-up trace (traced) whose two versions hold atoms far from the origin: each of WIDE as the x, the y and the z of
    the CA of a residue of its own. In the second version one residue more is named ASTRAL, and the CA of another lies where
    eight columns hold the number only with an exponent. -> (run, trace, the target's record, {version: the places of its
    backbone atoms in the order of the file, as its columns have them})"""
    run, trace, rec = traced(d, name)
    places = {}
    for k in (1, 2):
        path = os.path.join(trace, "models", f"v{k:03d}.pdb")
        with open(path) as f:
            lines = f.read().split("\n")
        cas = [i for i, x in enumerate(lines) if x.startswith("ATOM") and x[12:16].strip() == "CA"]
        for j, text in enumerate(WIDE):
            for axis in range(3):
                at = cas[3 * j + axis + 1]
                lines[at] = lines[at][:30 + 8 * axis] + text + lines[at][38 + 8 * axis:]
        if k == 2:
            lines = [x[:17] + ASTRAL + x[20:] if x.startswith("ATOM") and int(x[22:26]) == 20 else x for x in lines]
            lines[cas[24]] = lines[cas[24]][:30] + "-9.9e+07" + lines[cas[24]][38:]
        with open(path, "w") as f:
            f.write("\n".join(lines))
        places[k] = [[float(x[30 + 8 * i:38 + 8 * i]) for i in range(3)] for x in lines if x.startswith("ATOM") and not (k == 2 and x[30:38] == "-9.9e+07")]
    return run, trace, rec, places


def test_a_page_writes_every_coordinate_into_its_columns():
    """The page's script and the 3D library read a line of the model by its columns. A page wrote every coordinate with three
    decimals, whatever its size: one of -1000 or less, or of 10000 or more, took nine columns or more and moved what stood
    behind it, and both read something else there (the script no number at all). Of the kept versions of the published
    sessions 26 hold such atoms; in 7 of them 7,199 atoms were read at another place or as no number, up to 4,953 of the
    7,080 of one version. A residue's name with a character that counts as two moved the columns of its lines too."""
    needs_numpy()
    from dfbench import replay
    d = T.scratch("fixes_replay_columns")
    run, trace, rec, places = with_wide_coordinates(d)
    n = len(rec["sequence"])
    data, _ = page_data(os.path.join(replay.build(run, out=os.path.join(d, "pages"))[0], "M1.html"))
    for k, v in enumerate(data["versions"], 1):
        lines = v["pdb"].split("\n")[:-1]
        assert len(lines) == len(places[k]) == 4 * n - (k == 2), f"version {k}: {len(lines)} atoms on the page, {len(places[k])} in the file with a place that columns hold"
        wide = [x for x in lines if len(x.encode("utf-16-le")) != 2 * 66]
        assert not wide, f"version {k}: {len(wide)} lines of the page are wider than their columns, as the script counts them: {wide[0]!r}"
        read = [by_columns(x) for x in lines]
        off = [(x, got, at) for x, got, at in zip(lines, read, places[k]) if got != at]
        assert not off, f"version {k}: read by its columns, {len(off)} of {len(lines)} atoms lie elsewhere than in the file: {off[0]}"
    assert [v["residues"] for v in data["versions"]] == [n, n - 1], "an atom at a place that eight columns hold only with an exponent is not drawn"
    assert data["versions"][1]["moved"]["residues"] == n - 1, "and how far the chain moved is told of the atoms that are"
    for text in WIDE:                                                    # the digits that the columns hold: three decimals where they have room
        assert replay._columns(float(text)) == text and len(replay._columns(float(text) / 1000)) == 8, (text, replay._columns(float(text)))
    assert replay._columns(12.5) == "  12.500" and replay._columns(-999.9994) == "-999.999" and replay._columns(-999.9996) == "-1000.00" and replay._columns(99999999.4) == "99999999"
    assert replay._columns(-9999999.6) is None and replay._columns(99999999.6) is None, "what eight columns do not hold written out"
    many = replay.backbone_pdb([(k % 9000 + 1, "CA", "ALA", (1.0, 2.0, 3.0)) for k in range(100002)]).split("\n")[:-1]      # and the number of an atom, where there are 100,000 and more
    assert len(many) == 100002 and {len(x) for x in many} == {66} and by_columns(many[-1]) == [1.0, 2.0, 3.0], sorted({len(x) for x in many})


def node():
    """The node program of this machine, to run the script of a replay page with: on the path, or where the agent programs
    are (they are node programs: agents.program_path, and the directories this machine's settings name)."""
    from dfbench import agents
    found = shutil.which("node")
    for where in agents.program_path() + sorted({os.path.dirname(os.path.realpath(p)) for p in agents._settings().values()} | {os.path.dirname(p) for p in agents._settings().values()}):
        if not found and os.access(os.path.join(where, "node"), os.X_OK) and os.path.isfile(os.path.join(where, "node")):
            found = os.path.join(where, "node")
    return found or T.skip("the script of a replay page is run with node, which is not on this machine's path nor beside its agent programs")


# What stands in for a browser when the script of a replay page is run with node: the elements the script asks for by their
# names, and a 3D viewer that keeps what it is given. Then every version is asked for on every unit, with the reference
# laid over the model (the page's default) and without. What the viewer was given is read by the page library's own reader
# of such lines, where the library loads without a browser (it is not asked to draw).
# -> {"laid": {unit: [per version: the model's lines]}, "plain": [...], "read": {unit: [per version: [[x, y, z] of each atom]]} or the reason there is none}
BROWSER = r"""
const fs = require('fs'), vm = require('vm');
const els = {}, given = [], loads = [];
const el = id => els[id] || (els[id] = {style: {}, classList: {toggle(){}}, appendChild(){}, textContent: '', innerHTML: '', value: '', checked: id === 'ref', scrollTop: 0, scrollHeight: 0});
el('data').textContent = fs.readFileSync(process.argv[3], 'utf8');
const viewer = {removeAllModels(){ given.push([]); }, addModel(text){ given[given.length - 1].push(text); return {setStyle(){}}; }, getView(){ return [0]; }, setView(){}, zoomTo(){}, render(){}};
globalThis.window = globalThis.self = globalThis;
globalThis.document = {getElementById: el, createElement: () => ({style: {}, getContext: () => null}), querySelectorAll: () => [], getElementsByTagName: () => [], addEventListener(){}, documentElement: {style: {}}, body: {}};
globalThis.navigator = {userAgent: 'node'};
let library = null, why = '';
try { const m = require(process.argv[4]); library = (m && m.Parsers) ? m : globalThis.$3Dmol; if(!library || !library.Parsers || !library.Parsers.PDB) throw new Error('no reader of PDB lines in it'); }
catch(e){ library = null; why = String(e).slice(0, 300); }
globalThis.window = {addEventListener(what, f){ if(what === 'load') loads.push(f); }};
globalThis.$3Dmol = {createViewer: () => viewer};
vm.runInThisContext(fs.readFileSync(process.argv[2], 'utf8'));
loads.forEach(f => f());
const D = vm.runInThisContext('D'), last = () => given[given.length - 1][0], out = {laid: {}, plain: [], read: library ? {} : why};
for(const u of D.units){ els.unit.value = u; els.unit.onchange(); out.laid[u] = D.versions.map((v, k) => { vm.runInThisContext('go(' + k + ')'); return last(); }); }
if(library) for(const u of D.units) out.read[u] = out.laid[u].map(text => library.Parsers.PDB(text, {})[0].map(a => [a.x, a.y, a.z]));
els.ref.onchange({target: {checked: false}});
out.plain = D.versions.map((v, k) => { vm.runInThisContext('go(' + k + ')'); return last(); });
console.log(JSON.stringify(out));
"""


def test_the_script_of_a_page_gives_the_library_every_atom_in_its_columns():
    """The page's script lays a version of the model over the reference: it reads each atom's place by the columns of its
    line, turns and moves it, and writes it back into the columns for the 3D library. It read no number where a page had
    written a coordinate wider than its columns, and it wrote every place with three decimals itself: an atom that lay at
    -1000 or less, or at 10000 or more, after the move was given to the library with its columns moved. The script is run
    here as it stands in a page, with node and a stand-in for the browser, on a page whose versions hold such atoms; and
    what it gives the library is read by the library's own reader, the copy that `dfb replay` puts beside the pages."""
    import subprocess
    needs_numpy()
    import numpy as np
    from dfbench import replay
    program = node()
    d = T.scratch("fixes_replay_script")
    run, trace, rec, places = with_wide_coordinates(d)
    out, _ = replay.build(run, out=os.path.join(d, "pages"))
    data, text = page_data(os.path.join(out, "M1.html"))
    script = text[text.rindex("<script>") + len("<script>"):text.rindex("</script></body></html>")]
    assert script == replay.JS and "function applyFit(" in script, "the script of the page"
    for name, what in (("page.js", script), ("browser.js", BROWSER), ("data.json", re.search(r'<script type="application/json" id="data">(.*?)</script>', text, re.S).group(1))):
        with open(os.path.join(d, name), "w") as f:
            f.write(what)
    p = subprocess.run([program, os.path.join(d, "browser.js"), os.path.join(d, "page.js"), os.path.join(d, "data.json"), os.path.join(out, "3Dmol-min.js")],
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, f"the script of the page does not run: {p.stderr[-600:]}"
    given, wide = json.loads(p.stdout), 0
    assert isinstance(given["read"], dict), f"the page library was not loaded with node: {given['read']}"
    assert given["plain"] == [v["pdb"] for v in data["versions"]], "without the reference laid over it, a version is given to the library as the page holds it"
    for k, v in enumerate(data["versions"], 1):
        for u in data["units"]:
            fit = np.array(v["fit"][u])
            every = np.array(places[k]) @ fit[:3].T + fit[3]             # where the fit puts each atom of the page
            want = np.array([w for w in every if all(len("%.0f" % c) <= 8 for c in w)])      # (an atom that it puts where no eight columns hold the number is not drawn)
            lines = [x for x in given["laid"][u][k - 1].split("\n") if x]
            odd = [x for x in lines if len(x) != 66]
            assert not odd, f"version {k}, {u}: {len(odd)} of {len(lines)} lines that the script gives the library are not in their columns: {odd[0]!r}"
            got = [by_columns(x) for x in lines]
            none = [x for x, g in zip(lines, got) if None in g]
            assert not none, f"version {k}, {u}: the script wrote no number for {len(none)} of {len(got)} atoms: {none[0]!r}"
            assert len(got) == len(want) > len(every) - 12, f"version {k}, {u}: {len(got)} atoms from the script, {len(want)} of {len(every)} with a place that columns hold"
            decimals = lambda x: len(x.split(".")[1]) if "." in x else 0
            room = np.array([[0.5 * 10.0 ** -decimals(x[30 + 8 * i:38 + 8 * i]) for i in range(3)] for x in lines])      # (the script writes as many decimals as the columns leave)
            far = (np.abs(np.array(got) - want) > room + 1e-9 * (1 + np.abs(want))).any(axis=1)
            assert not far.any(), f"version {k}, {u}: {int(far.sum())} of {len(got)} atoms are laid elsewhere than the fit puts them: {lines[int(np.argmax(far))]!r}"
            assert given["read"][u][k - 1] == got, f"version {k}, {u}: the library reads other places than the columns hold: {[(a, b) for a, b in zip(given['read'][u][k - 1], got) if a != b][:2]}"
            wide += int(((want <= -999.9995) | (want >= 9999.9995)).any(axis=1).sum())
    assert wide >= 8, f"the made-up versions hold atoms that the fit puts far from the origin: {wide}"


def test_a_version_whose_model_is_not_there_ends_no_page():
    """A record of versions.jsonl that names its file and has numbers was taken for a version, whether its model was in the
    trace or not: one that named a model which was not there ended `dfb replay` for every page of the run, where the file
    was opened or, for a target with a numbering of its own, where it was to be numbered anew."""
    needs_numpy()
    from dfbench import replay
    d = T.scratch("fixes_replay_gone")                                    # (M3 is numbered from 11: its versions are numbered anew, with the run's own code)
    for target, session in (("M1", "t000"), ("M3", "t002")):
        run, trace, rec = traced(d, f"of_{target}", target=target)
        unit = rec["units"][0]["unit"]
        with open(os.path.join(trace, "versions.jsonl"), "a") as f:
            f.write(json.dumps(dict(file="v009.pdb", t=170.0, minute=2.8, units={unit: 5.0}, gdt_ts=5.0)) + "\n" + json.dumps(dict(file="", t=180.0, minute=3.0, units={unit: 5.0}, gdt_ts=5.0)) + "\n")
        said = []
        out, pages = replay.build(run, out=os.path.join(d, f"pages_{target}"), say=said.append)
        data, _ = page_data(os.path.join(out, target + ".html"))
        assert pages == 1 and [v["gdt"] for v in data["versions"]] == [30.0, 60.0], f"{target}: the versions whose models are there"
        assert len(said) == 1 and f"{target} (2)" in said[0] and "name no model that is there" in said[0], said
    assert replay.usable(dict(file="v001.pdb", minute=1.0, gdt_ts=5.0, units={})) and not replay.usable(dict(file="v009.pdb", minute=1.0, gdt_ts=5.0, units={}), trace)
    os.rename(os.path.join(trace, "models", "v001.pdb"), os.path.join(trace, "models", "v001.scored"))       # (the file the run kept beside a version is a model of it too)
    assert replay.usable(dict(file="v001.pdb", minute=1.0, gdt_ts=5.0, units={}), trace)


def test_records_of_the_watch_of_another_kind_end_no_page():
    """The examiner's watch writes two indexes into a trace: of the versions of the session's notes, and of the versions of
    its model. A record of either that was written by other means (without its name, its file or its time, or with a time
    that is a text) ended `dfb replay` for every page of the run, as such a record of the timeline had. Here: of the notes."""
    needs_numpy()
    from dfbench import replay
    d = T.scratch("fixes_replay_index_of_notes")
    run, trace, rec = traced(d)
    with open(os.path.join(trace, "files", "index.jsonl"), "a") as f:
        f.write('{"t": 50.0, "file": "notes.md.v001"}\n{"name": "notes.md", "t": "55", "file": "notes.md.v001"}\n{"name": "notes.md", "t": 56.0}\n'
                '{"name": ["notes.md"], "t": 57.0, "file": "notes.md.v001"}\n{"name": "notes.md", "t": 58.0, "file": 7}\n')
    out, pages = replay.build(run, out=os.path.join(d, "pages"))
    data, _ = page_data(os.path.join(out, "M1.html"))
    assert pages == 1 and data["file_versions"] == {"notes.md": [0.7]} and "<li>build a helix" in data["texts"]["notes.md"], data["file_versions"]


def test_records_of_the_watch_of_the_models_of_another_kind_end_no_page():
    """... and of the models: that index is read where a run did not record the scores of its versions, which are then
    scored here. A record without its file or its time, or one whose model is not there, ended the pages of the run too."""
    needs_numpy()
    T.needs_scorer()
    from dfbench import replay
    d = T.scratch("fixes_replay_index_of_models")
    run, trace, rec = traced(d)
    os.remove(os.path.join(trace, "versions.jsonl"))
    with open(os.path.join(trace, "models", "index.jsonl"), "a") as f:
        f.write('{"file": "v002.pdb"}\n{"file": "v002.pdb", "t": "150"}\n{"t": 170.0}\n{"file": ["v002.pdb"], "t": 175.0}\n{"file": "v009.pdb", "t": 180.0}\n')
    out, pages = replay.build(run, out=os.path.join(d, "pages"))
    data, _ = page_data(os.path.join(out, "M1.html"))
    assert pages == 1 and [v["minute"] for v in data["versions"]] == [1.0, 2.0] and data["versions"][1]["gdt"] > data["versions"][0]["gdt"] > 0, [v["gdt"] for v in data["versions"]]


def test_a_record_that_names_its_model_by_a_path_has_nothing_written_where_the_path_leads():
    """The examiner names a version of a model by the name of its file (`vNNN.pdb`). A page reads the model under that name
    in the trace and, where the run kept no copy of it for the scorer, makes one under the same name in its scratch
    directory. Of a record written by other means that named its model by a path, the copy was written where the path
    led: beside the model, which may lie in a run; or nowhere, and that ended `dfb replay` for every page of the run."""
    needs_numpy()
    T.needs_scorer()
    from dfbench import replay
    d = T.scratch("fixes_replay_paths")
    elsewhere = os.path.join(d, "elsewhere")                             # where a model of another session lies, say
    os.makedirs(elsewhere)
    for target in ("M1", "M3"):                                          # (M3 is numbered from 11)
        run, trace, rec = traced(d, f"of_{target}", target=target)
        unit, other = rec["units"][0]["unit"], os.path.join(elsewhere, f"{target}.pdb")
        shutil.copy(os.path.join(trace, "models", "v001.pdb"), other)
        with open(os.path.join(trace, "versions.jsonl"), "a") as f:      # by a full path, and by a path that leads back into the trace's own directory
            f.writelines(json.dumps(dict(file=file, t=60.0 * m, minute=m, units={unit: 5.0}, gdt_ts=5.0)) + "\n" for m, file in ((2.8, other), (3.0, "../models/v001.pdb")))
        before, said = content(d), []
        out, pages = replay.build(run, out=os.path.join(d, f"pages_{target}"), say=said.append)
        data, _ = page_data(os.path.join(out, target + ".html"))
        shutil.rmtree(out)
        assert pages == 1 and [v["gdt"] for v in data["versions"]] == [30.0, 60.0], f"{target}: the versions that are named as the examiner names them: {[v['gdt'] for v in data['versions']]}"
        assert len(said) == 1 and f"{target} (2)" in said[0] and "name no model that is there" in said[0], said
        assert content(d) == before, f"{target}: something was written beside the pages: {sorted(set(content(d)) - set(before))}"
        os.remove(os.path.join(trace, "versions.jsonl"))                 # and of a session under way, whose versions are scored here: the watch's index
        with open(os.path.join(trace, "models", "index.jsonl"), "a") as f:
            f.writelines(json.dumps(dict(file=file, name="model.pdb", t=t)) + "\n" for t, file in ((170.0, other), (180.0, "../models/v001.pdb")))
        before = content(d)
        out, pages = replay.build(run, out=os.path.join(d, f"pages_{target}"))
        data, _ = page_data(os.path.join(out, target + ".html"))
        shutil.rmtree(out)
        assert pages == 1 and [v["minute"] for v in data["versions"]] == [1.0, 2.0], f"{target}, under way: {[v['minute'] for v in data['versions']]}"
        assert content(d) == before, f"{target}, under way: something was written beside the pages: {sorted(set(content(d)) - set(before))}"
    assert not replay.usable(dict(file="models/v001.pdb", minute=1.0, gdt_ts=5.0, units={})) and replay.usable(dict(file="v001.pdb", minute=1.0, gdt_ts=5.0, units={}))


def test_a_record_of_the_notes_that_names_its_file_by_a_path_is_not_followed():
    """The watch names a version of a session's notes by the name of a file in the trace's directory of files. A page read
    whatever a record of that index named: of a record written by other means that named its file by a path, the page
    held the text of the file the path led to, which is no part of the trace (any file the account can read)."""
    needs_numpy()
    from dfbench import replay
    for kind in ("a full path", "a path that leads out of the trace"):
        d = T.scratch("fixes_replay_notes_by_a_path")
        run, trace, rec = traced(d)
        apart = os.path.join(d, "elsewhere", "kept_apart.txt")
        os.makedirs(os.path.dirname(apart))
        with open(apart, "w") as f:
            f.write("WORDS-OF-A-FILE-THAT-IS-NO-PART-OF-THE-TRACE\n")
        file = apart if kind == "a full path" else os.path.relpath(apart, os.path.join(trace, "files"))
        with open(os.path.join(trace, "files", "index.jsonl"), "a") as f:   # a later version of the notes the page follows, and a note of another name
            f.write(json.dumps(dict(name="notes.md", t=100.0, file=file)) + "\n" + json.dumps(dict(name="other.md", t=110.0, file=file)) + "\n")
        data, text = page_data(os.path.join(replay.build(run, out=os.path.join(d, "pages"))[0], "M1.html"))
        assert "WORDS-OF-A-FILE" not in text, f"{kind}: the page holds the text of a file that is no part of the trace"
        assert "build a helix" in data["texts"]["notes.md"] and list(data["texts"]) == ["notes.md"], f"{kind}: the notes of the trace are on the page: {list(data['texts'])}"


def test_a_run_whose_own_record_cannot_be_read_ends_replay_with_a_sentence():
    """`dfb show` says of a run.json that is half written, too deep to read or no record that it cannot be read. `dfb replay`
    ended with a Python error for each of them, and for targets.json alike; and it had made the directory of the pages
    by then. A target that is no name (a list where the name belongs) is no target of the dataset, and has no page."""
    needs_numpy()
    for name in ("run.json", "targets.json"):
        for what, damaged in (("too deep to read", DEEP), ("half written", '{"name": "tra'), ("of another kind", "[]")):
            d = T.scratch("fixes_replay_records")
            run, trace, rec = traced(d)
            with open(os.path.join(run, name), "w") as f:
                f.write(damaged)
            p = T.dfb("replay", run, "--out", os.path.join(d, "pages"))
            assert p.returncode == 1 and "Traceback" not in p.stderr and f"{name} {'is not a record' if damaged == '[]' else 'cannot be read'}" in p.stderr, f"{name} {what}: {p.stderr[-300:]}"
            assert not os.path.exists(os.path.join(d, "pages")), f"{name} {what}: the directory of the pages was made for a run that cannot be read"
    d = T.scratch("fixes_replay_records")
    run, trace, rec = traced(d)
    with open(os.path.join(run, "targets.json"), "w") as f:
        json.dump({"t000": ["M1"], "t001": "M2"}, f)
    p = T.dfb("replay", run, "--out", os.path.join(d, "pages"))
    assert p.returncode == 0 and "Traceback" not in p.stderr and "0 session pages" in p.stdout, p.stdout + p.stderr[-300:]
    d = T.scratch("fixes_replay_records")                                # a record that does not open: a directory where run.json belongs (so for every account)
    run, trace, rec = traced(d)
    os.remove(os.path.join(run, "run.json"))
    os.mkdir(os.path.join(run, "run.json"))
    p = T.dfb("replay", run, "--out", os.path.join(d, "pages"))
    assert p.returncode == 1 and "Traceback" not in p.stderr and "run.json cannot be read (IsADirectoryError)" in p.stderr and not os.path.exists(os.path.join(d, "pages")), p.stderr[-300:]


def test_a_value_of_another_kind_in_the_record_of_a_run_ends_replay_with_a_sentence_or_is_not_shown():
    """A run.json that is a record may hold, written by other means, a value of another kind where the pages take a name:
    a dataset that is a list or a number ended `dfb replay` with a Python error, after the directory of the pages was
    made; evaluators that are a number, `null` or a list of numbers ended it at its last step, with every session page
    written, and a text there was shown letter by letter. The dataset is said in a sentence before anything is
    written, as is one that is not on this machine; evaluators that are no list of names are not shown."""
    needs_numpy()
    from dfbench import replay

    def pages(**change):
        """-> (the pages' directory of a run whose record was changed so, the chips of its index or the sentence that ended the command)"""
        d = T.scratch("fixes_replay_kinds")
        run, trace, rec = traced(d)
        head = T.read_json(os.path.join(run, "run.json"))
        with open(os.path.join(run, "run.json"), "w") as f:
            json.dump({k: v for k, v in dict(head, **change).items() if v != "absent"}, f)
        try:
            out, n = replay.build(run, out=os.path.join(d, "pages"))
        except SystemExit as ex:
            return os.path.join(d, "pages"), str(ex)
        with open(os.path.join(out, "index.html")) as f:
            return out, (n, re.findall(r"<span class='chip'>([^<]*)</span>", f.read()))

    for what, change in (("a list", dict(dataset=["madeup"])), ("a number", dict(dataset=5)), ("a record", dict(dataset=dict(name="madeup"))), ("no text under the earlier name", dict(dataset="absent", target_set=7))):
        out, said = pages(**change)
        assert isinstance(said, str) and "run.json names no dataset" in said and not os.path.exists(out), f"a dataset that is {what}: {said}; the directory of the pages is there: {os.path.exists(out)}"
    out, said = pages(dataset="absent", target_set=os.path.join(T.base(), "no", "dataset", "here"))
    assert isinstance(said, str) and not os.path.exists(out), f"a dataset that is not on this machine: {said}; the directory of the pages is there: {os.path.exists(out)}"
    for what, change in (("a number", 5), ("null", None), ("a list of numbers", [1, 2]), ("a text", "geometry,physics"), ("a record", dict(geometry=1))):
        out, (n, chips) = pages(evaluators=change)
        assert n == 1 and not [c for c in chips if c.startswith("evaluator")] and len(chips) == 3, f"evaluators that are {what}: {n} session pages, and the index says {chips}"
    for change, chip in ((["geometry", "physics"], "evaluator geometry, physics"), ([], "evaluator none")):
        assert pages(evaluators=change)[1][1][-1] == chip, f"evaluators {change}: {pages(evaluators=change)[1]}"
    assert [c for c in pages(evaluators="absent")[1][1] if c.startswith("evaluator")] == [], "a record that names no evaluators: none are shown"


def test_a_closing_record_whose_stop_is_no_text_ends_no_page():
    """How a session stopped is a word of the examiner's. A closing record written by other means with a list or a record
    there ended `dfb replay` for every page of the run (a list is no key of the table the page looks the word up in)."""
    needs_numpy()
    from dfbench import replay
    for stop in (["ended"], {"a": 1}):
        d = T.scratch("fixes_replay_stop_kind")
        run, trace, rec = traced(d)
        with open(os.path.join(trace, "result.json"), "w") as f:
            json.dump(dict(ok=True, stop=stop, final="Done."), f)
        out, pages = replay.build(run, out=os.path.join(d, "pages"))
        data, text = page_data(os.path.join(out, "M1.html"))
        assert pages == 1 and len(data["versions"]) == 2 and data["result"]["stop"] is None, f"stop {stop!r}: {data['result']}"
    d = T.scratch("fixes_replay_stop_kind")                              # and the examiner's own words are shown as before
    run, trace, rec = traced(d)
    _, text = page_data(os.path.join(replay.build(run, out=os.path.join(d, "pages"))[0], "M1.html"))
    assert "stopped by itself" in text


def test_the_notes_of_a_session_are_compared_line_by_line_once_at_the_bound():
    """The comparison of two versions of a session's notes is bounded for a pair (LINES) and for a session (BUDGET). The
    slowest pairs within the bound are lines that stand once, every match one line long: 7,000 against 14,000 took 7 s, and
    the budget of a session held three such pairs. It holds one."""
    from dfbench import replay
    old = [f"line {i}" for i in range(7000)]
    new = old[1:] + [f"another line {i}" for i in range(7000)] + old[:1]      # the first line taken out and put at the end, behind as many new lines (quick to compare)
    work = replay._work(old, new)
    assert work == 7000 * 14000 <= replay.LINES, "a pair of the largest size that is compared line by line"
    spent = [0]
    assert replay._changed(old, new, spent) == (new[6999:], old[:1]) and spent == [work], "line by line: the line that changed its place is taken out and put in"
    assert replay._changed(old, new, spent) == (new[6999:13999], []) and spent == [work], \
        "a second pair of that size in the same session gets the plain account: the lines the old version has nowhere"


# ================================================================================================ addresses, a pruned record, values of another kind, the cost
def test_addresses_that_stand_right_behind_each_other_are_all_taken_out():
    """An address is looked for only where its run of characters begins (begun everywhere, the search took a time that grew with
    the square of the run). An address right behind another (joined by `_`, `.` or `+`) begins inside the run: of three, the
    name of the middle one stayed in a copy, of no form the search knows. A page kept the cloud project of the second of two
    service accounts the same way."""
    import random
    from dfbench import replay
    at = "@"                                                             # (put together below: written out, this file would hold what scripts/check_private.py looks for)
    three, four = f"alice{at}example.com_bob{at}example.org_carol{at}example.net", f"x{at}y.co.uk.z{at}w.org.q{at}r.org.s{at}t.org"
    assert P.scrub(f"from {three} and") == "from <address><address><address> and" and P.scrub(four) == "<address>" * 4, P.scrub(three)
    # mark for mark what the pattern gave before it began only where a run begins, on texts made of the pieces of addresses
    before = r"[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![A-Za-z0-9-])"
    rnd, pieces = random.Random(3), ["a", "b1", at, ".", "_", "+", "-", "com", "org", " ", ",", f"x{at}y.org", "/", "<", ">"]
    for _ in range(20000):
        text = "".join(rnd.choice(pieces) for _ in range(rnd.randint(1, 14)))
        assert re.sub(P.MAIL, P.each_address, text) == re.sub(before, "<address>", text), text
    d = T.scratch("fixes_three_addresses")
    ds = TR.made_dataset(d)
    run = TR.write_run(os.path.join(d, "runs"), "r1", ds, 0.0, without_model=("M1",), sessions={"M1": dict(result=dict(OK, final=f"The data came from {three}."), log="")})
    P.publish([run], os.path.join(d, "published"))
    copy = content(os.path.join(d, "published", "r1"))
    assert not [k for k, v in copy.items() if b"bob" in v] and P.private(os.path.join(d, "published")) == [], [k for k, v in copy.items() if b"bob" in v]
    assert replay.taken_out(f"runner{at}acme-42.iam.gserviceaccount.com_build{at}acme-43.iam.gserviceaccount.com") == "<address><address>"


def test_a_chat_record_removed_after_scoring_leaves_the_outcome_not_known():
    """`dfb run --prune-mb` went through a session's own directory too (the code released as 1.0.0) and removed Gemini CLI's
    record of the chat where it was larger than the limit. The tables read from it that a session ended on an empty answer,
    and without it said that the session had ended on nothing in particular. Where the trace says that such a record was
    removed and the outcome would be read from it, the outcome is not known."""
    d = T.scratch("fixes_pruned_chat")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    ended = dict(ok=True, stop="ended", final="", minutes=3.0)
    empty = [dict(type="user", content="go"), dict(type="gemini", content="", toolCalls=[], tokens=dict(output=0, thoughts=0))]
    run = TR.write_run(runs, "r1", ds, 0.0, without_model=("M1", "M2"), sessions={"M1": dict(result=ended, log="", chat=empty), "M3": dict(result=ended, log="", chat=empty),
                                                                                 "M2": dict(result=dict(ended, stop="time limit", minutes=60.0), log="", chat=empty)})
    outcomes = lambda: {t: f["outcome"] for t, f in S.facts(R.Run(run)).items() if t in ("M1", "M2", "M3")}
    assert outcomes() == {"M1": "empty", "M2": "", "M3": ""}
    for s in ("t000", "t001", "t002"):                                   # as that code left them: the record removed, and named in the trace
        os.remove(os.path.join(run, "sessions", s + ".private", "home", ".gemini", "tmp", "abc", "chats", "session-1.jsonl"))
        with open(os.path.join(run, "sessions", s + ".trace", "pruned.json"), "w") as f:
            json.dump(dict(larger_than_megabytes=1, removed=[dict(file=f"../{s}.private/home/.gemini/tmp/abc/chats/session-1.jsonl", bytes=3393125)], bytes=3393125), f)
    assert outcomes() == {"M1": None, "M2": "", "M3": ""}, "not known where it was read from the record; where it was not read (at the time limit, with a model), as before"
    c, _, _ = cell(runs)
    assert (c["sessions"]["empty"], c["sessions"]["rest"]) == (None, None), c["sessions"]


def test_values_of_another_kind_in_a_copy_or_in_run_json_end_no_command():
    """A copy says how its sessions went in sessions.jsonl, and the tables count and sum what it says; a run's time limit stands
    in its run.json. Written by other means, a `restarted` that was a text, an `again` with a word that is no reason (or one
    that was a text, counted letter by letter), an `outcome` that was none of the kinds or a list, a target that was a list,
    ended the leaderboard and `dfb show` with an error that named no run; minutes of NaN or Infinity ended `dfb curve`."""
    d = T.scratch("fixes_copy_kinds")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    run = TR.write_run(runs, "r1", ds, 0.0, sessions={t: dict(result=OK, log="") for t in TR.KIND})
    out = os.path.join(d, "published")
    P.publish([run], out)
    path = os.path.join(out, "r1", "sessions.jsonl")
    lines = T.read_jsonl(path)
    lines[0].update(restarted="twice", again=["weird", "filter"], outcome="weird")
    lines[1].update(again="filter", outcome=["stopped"])
    lines[2].update(again=[], restarted=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in lines + [dict(target=["M1"], outcome="stopped")])
    facts = S.facts(R.Run(os.path.join(out, "r1")))
    got = {lines[k]["target"]: (facts[lines[k]["target"]]["outcome"], facts[lines[k]["target"]]["again"], facts[lines[k]["target"]]["restarted"]) for k in (0, 1, 2)}
    assert got == {lines[0]["target"]: (None, ["filter"], 0), lines[1]["target"]: (None, [], 0), lines[2]["target"]: ("", [], 0)}, got
    for args in (("leaderboard", out, "-d", ds), ("show", os.path.join(out, "r1"), "-d", ds)):
        p = T.dfb(*args)
        assert p.returncode == 0 and "Traceback" not in p.stderr, f"dfb {args[0]}: {p.stdout[-300:]}{p.stderr[-600:]}"
    head = T.read_json(os.path.join(run, "run.json"))
    for minutes in (float("nan"), float("inf")):
        with open(os.path.join(run, "run.json"), "w") as f:
            json.dump(dict(head, minutes=minutes), f)
        assert R.Run(run).test.minutes is None
        p = T.dfb("curve", run, "-d", ds)
        assert p.returncode == 0 and "Traceback" not in p.stderr, f"dfb curve with minutes {minutes}: {p.stdout[-300:]}{p.stderr[-600:]}"


DEEP = "[" * 100000 + "]" * 100000                                       # lists inside lists, deeper than Python's parser follows


def test_a_record_too_deep_to_read_is_a_record_that_does_not_parse():
    """A line of a run's files that does not parse is left out, and a run whose run.json does not parse is listed as not read.
    A text that is lists inside lists, thousands deep, raises another error in the parser than the one that was caught: one
    such line in a file of one run (only other means than this code write it) ended the tables of every run of the
    directory, `dfb show`, `dfb table` and `dfb curve`."""
    d = T.scratch("fixes_deep_record")
    ds = TR.made_dataset(d)
    sessions = {t: dict(result=OK, log="", versions=[(1.0, {u: 5.0 for u in TR.A if u.startswith(t)})]) for t in TR.KIND}

    def made(name, file, text=DEEP + "\n", mode="a"):
        """Two runs in a directory of their own, and `text` put into a file of the first. -> (the directory, the first run)"""
        runs = os.path.join(d, name)
        run = TR.write_run(runs, "r1", ds, 0.0, sessions=sessions)
        TR.write_run(runs, "r2", ds, 2.0)
        with open(os.path.join(run, file), mode) as f:
            f.write(text)
        return runs, run

    def score(runs):
        (b,), unread = B.build([runs], dataset=ds)
        return TR.row_of(b, "model-a")["settings"]["closed-book"]["gdt_ts"], unread

    # a line of the unit lines, of the record of second attempts, of the scores of a session's versions: left out, the rest read
    for name, file in (("units", "units.jsonl"), ("repairs", "repairs.jsonl"), ("versions", os.path.join("sessions", "t000.trace", "versions.jsonl"))):
        runs, run = made(name, file)
        st, unread = score(runs)
        assert near(st["mean"], 41.0) and st["n"] == 2 and not unread, f"{file}: both runs are in the table: {st}, {unread}"
        (w,), _ = R.assemble([R.Run(run)])
        assert near(views.one_run(w)["gdt_ts"], 40.0) and near(views.side_by_side([w])["runs"][0]["gdt_ts"], 40.0), file
        assert near(views.over_time([w], [10])["tests"][0]["runs"][0]["curve"][0], 5.0), f"{file}: the score over time is read of every session"
    for args in (("leaderboard", runs, "-d", ds), ("show", run, "-d", ds), ("table", run, "-d", ds), ("curve", run, "-d", ds)):
        p = T.dfb(*args)
        assert p.returncode == 0 and "Traceback" not in p.stderr, f"dfb {args[0]}: {p.stderr[-300:]}"
    # a run.json that is such a text, or holds one: that run is not read, and the reason is said; the other run is
    for name, text in (("head", DEEP), ("head_field", json.dumps(dict(name="r1", note="X")).replace('"X"', DEEP))):
        runs, run = made(name, "run.json", text, "w")
        st, unread = score(runs)
        assert near(st["mean"], 42.0) and st["n"] == 1 and unread == [(run, "run.json cannot be read (RecursionError)")], f"{name}: {st}, {unread}"
        p = T.dfb("show", run, "-d", ds)
        assert p.returncode == 1 and "Traceback" not in p.stderr and "run.json cannot be read" in p.stderr, p.stderr[-300:]
    # the file that says which session is of which target, and the book of second attempts: read as files that are not there
    for name, file in (("targets", "targets.json"), ("book", "reruns.json")):
        runs, run = made(name, file, DEEP, "w")
        st, unread = score(runs)
        assert near(st["mean"], 41.0) and st["n"] == 2 and not unread, f"{file}: {st}, {unread}"
        (w,), _ = R.assemble([R.Run(run)])
        assert near(views.one_run(w)["gdt_ts"], 40.0), file


def test_a_gap_of_half_a_day_in_a_gateways_log_is_read_as_the_rule_reads_it():
    """The tables read a gateway's log with a copy of the rule's reader, which turned the day only at the lines of a call: a
    line that is none (the gateway's count of refused requests) between two calls more than twelve hours apart turned it for
    the rule and not for the tables. They ask the rule's own reader now (run.gateway_saw)."""
    from dfbench import run as RUN
    trace = os.path.join(T.scratch("fixes_half_a_day"), "t000.trace")
    os.makedirs(trace)
    count = "20:21:41 17 more requests were refused or failed in one minute"                    # eight hours after the first stop
    with open(os.path.join(trace, "network.log"), "w") as f:
        f.write(log(call(100, STOP), call(101, seconds=3.2), count, call(50101, STOP)))         # the last stop at 01:55:01, after midnight
    res = dict(ok=False, stop="ended", minutes=3.0, turns=9, final="API Error: Claude's safeguards flagged this message.", api="anthropic")
    assert RUN.gateway_saw(trace, res)["stopped"] is True and S.seen(trace, res) is True, S.seen(trace, res)


def test_the_cost_of_a_run_is_the_same_under_every_python():
    """The cost of a run is the sum of what its sessions recorded. sum() adds floats with a correction since Python 3.12, so the
    JSON outputs gave other last digits under 3.11, which this code runs with too: 1.2000000000000002 for these six."""
    d = T.scratch("fixes_cost_sum")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    costs = dict(M1=0.1, M2=0.2, M3=0.3, M4=0.1, M5=0.2, M6=0.3)
    TR.write_run(runs, "r1", ds, 0.0, rows={t: dict(cost_usd=c) for t, c in costs.items()})
    c, _, _ = cell(runs)
    assert c["sessions"]["cost_usd"] == math.fsum(costs.values()) == 1.2, c["sessions"]["cost_usd"]


# ================================================================================================ the last words of a copy; the words and the notes of the tables
def test_a_copy_shows_the_last_words_its_run_shows():
    """`dfb show` gives the last words of the sessions without a model: of a run from the closing record, 200 characters of
    them. Of a copy it took them from the unit line, which the run cut to 160 characters and which loses its last word in a
    copy, though the copy holds them in sessions.jsonl at the length the run gives them: `dfb show` of a published copy
    printed less of a session's last words than `dfb show` of its run."""
    d = T.scratch("fixes_copy_last")
    ds, runs, out = TR.made_dataset(d), os.path.join(d, "runs"), os.path.join(d, "published")
    words = "I looked at the chain and found no fold that I trust: " + " ".join(f"reason {k} of the many that I have for it," for k in range(30))
    assert len(words) > 500 and words[:160] != words[:160].rsplit(None, 1)[0], "longer than a copy keeps, and cut inside a word where the unit line ends"
    run = TR.write_run(runs, "r1", ds, 0.0, without_model=("M2", "M3", "M4"), rows={"M2": dict(last=words[:160]), "M3": dict(last=None), "M4": dict(last="")},
                       sessions={"M2": dict(result=dict(OK, final=words), log=""), "M3": dict(result=dict(OK, final=""), log=""), "M4": dict(result=dict(OK, final=""), log="")})
    P.publish([run], out)
    copy = os.path.join(out, "r1")
    shown = lambda where: views.one_run(R.assemble([R.Run(where)])[0][0])
    last = lambda x: {t["target"]: t["last"] for t in x["targets"]}
    of_run, of_copy = shown(run), shown(copy)
    assert last(of_run) == dict(M1=None, M2=words[:400], M3=None, M4=None, M5=None, M6=None), last(of_run)
    assert last(of_copy) == last(of_run), f"the copy shows {len(last(of_copy)['M2'] or '')} characters of the last words of M2, its run {len(last(of_run)['M2'])}"
    said = lambda x: views.one_run_text(x).split("Last words of the sessions without a model:")[1]
    assert said(of_copy) == said(of_run) == "\n  M2: " + words[:200] + "\n", said(of_copy)
    lines = T.read_jsonl(os.path.join(copy, "sessions.jsonl"))            # words of another kind, which only a file written by other means holds: none
    with open(os.path.join(copy, "sessions.jsonl"), "w") as f:
        f.writelines(json.dumps(dict(x, last=["a", "list"]) if x["target"] == "M2" else x) + "\n" for x in lines)
    assert last(shown(copy))["M2"] is None and "Last words" not in views.one_run_text(shown(copy))


def test_a_note_under_a_table_says_which_row_it_means():
    """A note on the runs of a row named the row by its model alone. A board with two rows of one model (sessions of three hours
    and of ten; the sandbox and containers; two agent programs) read `NAME: ...; NAME: ...`: which row was which, it did not say."""
    d = T.scratch("fixes_row_names")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    for minutes, plus in ((60.0, 0.0), (120.0, 10.0)):                   # two rows of one model: sessions of one hour, and of two
        TR.write_run(runs, f"paper_{minutes:g}", ds, plus, minutes=minutes)
        TR.write_run(runs, f"none_{minutes:g}", ds, plus + 2.0, minutes=minutes, head=dict(rerun="none"))
    TR.write_run(runs, "b1", ds, 20.0, model="model-b")                   # and a model with one row: its name says all
    TR.write_run(runs, "b2", ds, 22.0, model="model-b", head=dict(rerun="none"))
    (b,), _ = B.build([runs])
    assert [(r["model"], r["minutes"]) for r in b["rows"]] == [("model-b", 60.0), ("model-a", 120.0), ("model-a", 60.0)]
    for text in (render.text([b]), render.markdown([b])):
        assert "(--rerun): model-b: none, paper; model-a (120 min): none, paper; model-a (60 min): none, paper" in " ".join(text.split()), text
    other = os.path.join(d, "two_programs")                              # one model with two agent programs: the program tells the rows apart
    for agent, plus in (("agent-a", 0.0), ("agent-b", 10.0)):
        TR.write_run(other, f"{agent}_1", ds, plus, agent=agent)
        TR.write_run(other, f"{agent}_2", ds, plus + 2.0, agent=agent, head=dict(turns=5))
    (b,), _ = B.build([other])
    assert "had more than one turn limit (--max-turns): model-a (agent-b): 5, 400; model-a (agent-a): 5, 400" in " ".join(render.text([b]).split()), render.text([b])


def test_stopped_is_by_a_safeguard_or_a_filter_in_the_words_of_the_tables():
    """`Stopped` counts the sessions that a provider's safeguard ended and those whose last call a provider's filter refused
    (docs/results.md; docs/rules.md keeps the two apart). The tables called all of them stopped by a safeguard: of published
    rows whose stopped sessions were refusals of a filter, every one."""
    d = T.scratch("fixes_stopped_words")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    refused = dict(OK, ok=False, final="", blocked="SAFETY", api="gemini")       # the gateway saw the provider's filter refuse the session's last call
    run = TR.write_run(runs, "r1", ds, 0.0, without_model=("M2",), sessions=dict({t: dict(result=OK, log="") for t in TR.KIND}, M2=dict(result=refused, log="")))
    c, b, _ = cell(runs)
    assert c["sessions"]["stopped"] == 1 and S.facts(R.Run(run))["M2"]["outcome"] == "stopped"
    for text in (render.text([b]), render.markdown([b])):
        assert "Stopped: ended by a provider's safeguard or filter, with or without a model." in " ".join(text.split()), text
    shown = views.one_run_text(views.one_run(R.assemble([R.Run(run)])[0][0]))
    assert "with a model; stopped by a safeguard or filter 1, declined by the model 0" in shown and re.search(r"\nM2 .* NO .* stopped by a safeguard or filter\s", shown), shown
    p = T.dfb("leaderboard", "--help")
    assert p.returncode == 0 and "stopped by a provider's safeguard or filter" in " ".join(p.stdout.split()), p.stdout[:1500]


def test_the_first_ended_columns_of_the_csv_come_with_first_results():
    """docs/results.md: with --first-results the CSV has also the first-ended value and the number of runs it is over. The
    value's column stood in every CSV, empty where it was not asked for, which reads as a run without a first result."""
    d = T.scratch("fixes_csv_first")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    TR.write_run(runs, "r1", ds, 0.0)
    plain, asked = B.build([runs])[0], B.build([runs], first=True, metric="tm")[0]
    assert not [k for x in render.flat(plain) for k in x if k.startswith("first_")], [k for x in render.flat(plain) for k in x if k.startswith("first_")]
    (rec,) = render.flat(asked)
    assert near(rec["first_tm"], 0.40) and rec["first_tm_runs"] == 1, "asked for: the value of the measure, and the runs it is over"
    head = lambda *more: T.dfb("leaderboard", runs, "--format", "csv", *more).stdout.split("\n")[0].split(",")
    assert "first_gdt_ts" not in head() and "first_gdt_ts_runs" not in head() and "gdt_ts" in head(), head()
    assert [k for k in head("--first-results") if k.startswith("first_")] == ["first_gdt_ts", "first_gdt_ts_runs"], head("--first-results")


def test_runs_of_one_row_that_were_made_with_other_descriptions_are_named():
    """The description of an agent program (its command line, its environment, the settings files its sessions get) is stored
    with a run and is no part of the test. Two descriptions can report one version of the program, and their runs stood in
    one cell with nothing under the table saying so. A run keeps a checksum of the description for every start
    (`harness_md5`); a row whose runs have more than one says so, like the version."""
    d = T.scratch("fixes_descriptions")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    one, two = "0123abcd" * 4, "89abcdef" * 4
    TR.write_run(runs, "r1", ds, 0.0, head=dict(harness_md5=one))
    TR.write_run(runs, "r2", ds, 2.0, head=dict(harness_md5=one))
    c, b, _ = cell(runs)
    assert TR.row_of(b, "model-a")["descriptions"] == ["0123abcd"] and "description of the agent program" not in render.text([b]), "runs of one description: nothing to say"
    TR.write_run(runs, "r3", ds, 4.0, head=dict(harness_md5=two))
    c, b, _ = cell(runs)
    assert c["n"] == 3 and near(c["gdt_ts"]["mean"], 42.0) and TR.row_of(b, "model-a")["agent_versions"] == ["agent-a 1.0"], "one cell all the same, and one version of the program"
    assert TR.row_of(b, "model-a")["descriptions"] == ["0123abcd", "89abcdef"]
    words = "Rows whose runs were made with more than one description of the agent program (the checksum `harness_md5` of each start): model-a: 0123abcd, 89abcdef"
    assert words in " ".join(render.text([b]).split()) and words in " ".join(render.markdown([b]).split()), render.text([b])
    other = os.path.join(d, "continued")                                 # a run that was continued with another description: every start counts, not the last alone
    TR.write_run(other, "r1", ds, 0.0, head=dict(harness_md5=two, start_records=[dict(t=1.0, harness_md5=one), dict(t=2.0, harness_md5=two)]))
    assert TR.row_of(cell(other)[1], "model-a")["descriptions"] == ["0123abcd", "89abcdef"]
    # A run that kept no such checksum has `not recorded`: nothing is worked out from the description in its run.json, which
    # is that of its last start. So the published runs, whose descriptions differ within cells (VERSIONS.md says which).
    old = os.path.join(d, "earlier")
    for k in (1, 2):
        TR.write_run(old, f"r{k}", ds, float(k), form="earlier", head=dict(harness_file=dict(argv=["{PROGRAM}", f"--way-{k}"])))
    assert TR.row_of(cell(old)[1], "model-a")["descriptions"] == ["not recorded"] and "description of the agent program" not in render.text([cell(old)[1]])
    (published,), _ = B.build([TR.PUBLISHED], dataset="casp16", evaluators=["geometry", "physics"])
    assert {tuple(r["descriptions"]) for r in published["rows"]} == {("not recorded",)} and not [n for n in render.sections(published)[0]["notes"] if "description" in n]


def test_a_table_of_runs_says_what_is_of_each_run_as_a_whole():
    """`dfb table` gives means, medians and differences over the units every run has, and three counts of each run as a whole:
    its units, its targets with a model, its all-atom models. The command's own description said the two counts of models
    were over the common units too, and beside means over 27 common units `41/41` of a run of 56 read so."""
    d = T.scratch("fixes_table_whole")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    TR.write_run(runs, "whole", ds, 0.0, without_model=("M6",))
    TR.write_run(runs, "half", ds, 3.0, only=("M1", "M2", "M3"), without_model=("M3",))
    TR.write_run(runs, "again", ds, 5.0)
    p = T.dfb("table", "whole", "half", "-o", runs)
    assert p.returncode == 0 and "evaluation units scored in every run: 4 (the means, medians and differences are over these; Units, Models and All-atom are of each run as a whole)" \
        in p.stdout, p.stdout + p.stderr
    a, b = json.loads(T.dfb("table", "whole", "half", "-o", runs, "--json").stdout)["runs"]
    assert (a["run"], a["units"], a["targets"], a["with_model"], a["all_atom"]) == ("whole", 7, 6, 5, 5) and near(a["gdt_ts"], (10 + 20 + 40 + 30) / 4), \
        f"the counts are of the run as a whole, the mean is over the four units both runs have: {a}"
    assert (b["units"], b["targets"], b["with_model"], b["all_atom"]) == (4, 3, 2, 2) and near(b["gdt_ts"], (13 + 23 + 43 + 0) / 4), b
    p = T.dfb("table", "whole", "again", "-o", runs)
    assert "evaluation units scored in every run: 7 (the means, medians and differences are over these)\n" in p.stdout, "runs that hold the same units: there is nothing more to say"
    said = " ".join(T.dfb("table", "--help").stdout.split())
    assert "Over the evaluation units that every one of them has: mean and median GDT_TS, mean TM-score and lDDT, and the difference of GDT_TS to the first run" in said, said
    assert "Of each run as a whole: its units, its targets with a model, its all-atom models." in said, said


def test_minutes_that_no_session_has_end_no_curve():
    """`dfb run --minutes` takes any number. A run whose limit was 1e9 minutes (meant as none) was asked for a mark at every
    hour of them, sixteen million, and `dfb curve` gave nothing; 1e15 ended it for memory, 1e300 with an error. The marks are
    every hour of a week at most, and the limit itself."""
    d = T.scratch("fixes_curve_minutes")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    assert views.marks(180.0) == [15, 30, 60, 90, 120, 150, 180] and views.marks(600.0) == [15, 30, 60, 90, 120, 150, 180, 240, 300, 360, 420, 480, 540, 600], "the limits of the published runs"
    week = views.marks(7 * 24 * 60.0)
    assert week[:8] == [15, 30, 60, 90, 120, 150, 180, 240] and week[-2:] == [10020, 10080] and len(week) == 7 + 165
    for limit in (1e300, 1e15, 1e9, 10081.0):
        assert views.marks(limit) == week + [limit], f"a limit of {limit:g} minutes: every hour of the first week, and the limit"
    for minutes in (1e300, 1e15):
        run = TR.write_run(runs, f"limit_{minutes:g}", ds, 0.0, minutes=minutes, sessions=TR.versions_of(0.0))
        p = T.dfb("curve", run, timeout=120)
        assert p.returncode == 0 and "Traceback" not in p.stderr and f"{minutes:g} min" in p.stdout, f"dfb curve of a run with {minutes:g} minutes: {p.stdout[-300:]}{p.stderr[-600:]}"
        assert T.dfb("curve", run, "--json", timeout=120).returncode == 0


OWN_WORD = "I built a safeguard against wrong chirality into my script, and with it I found no fold that I trust."      # a session's own use of the word


def test_the_mark_a_run_sets_itself_is_set_as_the_tables_module_says():
    """units.jsonl carries a mark `safeguard`, which the tables do not use. Their module said why: the mark was set from the last
    words and fired on an agent's own use of the word. So the code of the published runs set it. This code sets it where the
    gateway saw the provider's filter refuse the last call, or where the rule for second attempts gave the session the ending
    `safeguard`: a session that only writes the word is not marked."""
    T.needs_run()
    d = T.scratch("fixes_mark")
    ds = T.dataset(d)
    ag = T.agent(d, "plan", plan={"M1": "none", "M2": "safeguard"})
    with open(os.path.join(ag, "program.py"), "w") as f:                 # the made-up program, with other last words for the session that leaves no model
        f.write(T.PROGRAM.replace("I found no fold I trust, so I leave no model.", OWN_WORD))
    T.run("r", ag, d, ds, only=["M1", "M2"])
    rows = T.units(d, "r")
    own, provider = rows["M1-D1"], rows["M2-D1"]
    assert own["last"] == OWN_WORD and (own["ending"], own["safeguard"]) == ("agent", False), f"a session that wrote the word itself: {own}"
    assert (provider["ending"], provider["safeguard"]) == ("safeguard", True), f"a session that ended with a provider's words: {provider}"
    said = " ".join(S.__doc__.split())
    assert ("it is set from the last words, and also fires on an agent's own use of the word" in said) is own["safeguard"], "the module says of the mark what this code does not do"
    assert "the rule for second attempts gave the session the ending `safeguard`" in said and "(`blocked`)" in said and "The code of the published runs set it from `blocked` or from the last words" in said


# ================================================================================================ the language
def test_python_3_11_can_read_this_code():
    """Before Python 3.12 the braces of an f-string take no backslash, no comment, not the quote of the string itself and, in
    a string of one line, no line break. This code is written on a later Python, which takes them all; its tokenizer knows
    the parts of an f-string and is asked here. (On an earlier Python there is nothing to ask: it has read these files.)"""
    import glob
    import tokenize
    if not hasattr(tokenize, "FSTRING_START"):
        return
    files = [os.path.join(T.REPO, "dfbench", n) for n in ("publish.py", "replay.py")] + sorted(glob.glob(os.path.join(T.REPO, "dfbench", "report", "*.py")))
    files += [os.path.join(T.TESTS, n) for n in ("test_report.py", "test_report_fixes.py", "test_publish.py", "test_replay.py")]
    found = []
    for path in files:
        with open(path, "rb") as f:
            tokens = list(tokenize.tokenize(f.readline))
        around = []                                                      # the f-strings a token lies in: (their quote, their line)
        for t in tokens:
            if t.type == tokenize.FSTRING_START:
                quote = t.string.lstrip("rfbRFB")
                if around and around[-1][0] in quote:
                    found.append(f"{os.path.relpath(path, T.REPO)}:{t.start[0]}: an f-string inside an f-string with the same quote")
                around.append((quote, t.start[0]))
            elif t.type == tokenize.FSTRING_END:
                around.pop()
            elif around and t.type != tokenize.FSTRING_MIDDLE:
                quote = around[-1][0]
                if chr(92) in t.string or t.type == tokenize.COMMENT or (t.type == tokenize.STRING and quote in t.string) or (t.type == tokenize.NL and len(quote) == 1):
                    found.append(f"{os.path.relpath(path, T.REPO)}:{t.start[0]}: {t.string!r} inside the braces of the f-string that begins at line {around[-1][1]}")
    assert not found, "Python 3.11 cannot read:\n  " + "\n  ".join(found)


if __name__ == "__main__":
    T.main(globals())
