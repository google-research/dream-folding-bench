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
"""One run of the benchmark (run.py), with made-up agent programs and a made-up dataset: no model, no data.

    python -m pytest tests/test_run.py        or        python tests/test_run.py [WORD ...]

Every test is a real run of the benchmark's own code: sessions in the sandbox, their traces, the scorer. (A few ask
only what run() does around its sessions, and have stand-ins for them (`stand_ins`): no sandbox, no model file.) Checked:
the files of a run and the numbers in them; the rule for sessions that are run again (once, only without a model, the
first results kept), also for a program whose closing record only its own parser reads; a decision by hand: only for a
finished run of that name and for its own targets, refused aloud where a session's end cannot be read, and each session
at the endpoint on record for it (the run's own, or the one a second attempt by hand names), which the run says where
it is not the command's; a record that names no endpoint, and the default endpoint in repairs.jsonl; a run whose
sessions earlier code numbered is not continued with a target it numbers otherwise, a record of a run that cannot be
read is not taken for none, nor one that is not there in a run that holds what it writes after it, and a session that
its lines alone call a second attempt is not run a third time; the endpoint that the whole of several parts names; the
summary of a run when lines are taken out of it, and when a start finds targets without lines (before that start is on
record); a run that is interrupted
between its two passes or in the middle and started again (a session that was under way begins anew, one that had ended
is scored as it stands, a results file that was cut short is made whole); one process per run and one test per name;
what each start of a run was made with; parts of a run and their merge; the time limit of a session; the limit on the size of a file; the removal of large files
after a session; a model that is not where it belongs; scoring again; a damaged record under `dfb rescore` and `dfb merge`.

The time limit: a session is told its minutes and is ended three minutes later. The test leaves those three minutes out
(DFB_SLOW=1 keeps them: three minutes longer).
"""
import contextlib
import gc
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import config as C  # noqa: E402
from dfbench import run as R  # noqa: E402
from dfbench import session, tasktext  # noqa: E402

SECOND_ATTEMPT_FILES = ("units.before_retry_1.jsonl", "repairs.jsonl", "reruns.json")


def refused(f, *words):
    try:
        f()
    except SystemExit as ex:
        assert all(w in str(ex) for w in words), f"the message does not say {words}: {ex}"
        return str(ex)
    assert False, "what cannot be run was accepted in silence"


def attempts(d, name):
    """-> {session: how many earlier attempts of it were put aside}."""
    out = {}
    for x in T.session_dirs(d, name):
        if ".trace.attempt" in x:
            out[x.split(".")[0]] = out.get(x.split(".")[0], 0) + 1
    return out


def rows(d, name, file="units.jsonl"):
    return T.read_jsonl(os.path.join(T.run_dir(d, name), file))


# ------------------------------------------------------------------------------------------------ the files of a run
def test_a_run_and_its_files():
    T.needs_run()
    from dfbench.scoring.score import evaluate
    from dfbench import datasets
    d = T.scratch("run_files")
    ds, ag = T.dataset(d), T.agent(d, "model")
    said = []
    summary = T.run("first", ag, d, ds, say=said.append)
    rd = T.run_dir(d, "first")
    assert not [x for x in SECOND_ATTEMPT_FILES if os.path.exists(os.path.join(rd, x))], "no session was run again, so nothing says one was"
    head = T.read_json(os.path.join(rd, "run.json"))
    want = dict(name="first", harness="model", harness_version="made-up 1.0", model="none", effort="max", minutes=1, databases=False, evaluators=[], shared_cores=False,
                prompt_md5=tasktext.checksum(tasktext.task_text(ds, "closed-book", [])), dataset=ds, target_set=ds, setting="closed-book", provider="none", api="none",
                turns=C.TURNS, fallback=[], fallback_always=False, rerun="paper", shard=None, file_limit=C.FILE_LIMIT, session_threads=C.CORES)
    assert {k: head.get(k) for k in want} == want
    assert head["harness_file"] == T.read_json(os.path.join(ag, "agent.json")), "the agent's description is kept with the run as it was written"
    assert T.read_json(os.path.join(rd, "targets.json")) == {f"t{k:03d}": f"M{k + 1}" for k in range(6)}, "a session's directory is numbered by the place of its target in the dataset"

    units = T.units(d, "first")
    recs = {r["target"]: r for r in datasets.load(ds)}
    assert sorted(units) == ["M1-D1", "M2-D1", "M2-D2", "M3-D1", "M4-D1", "M5-D1", "M6-D1"] and len(rows(d, "first")) == 7, "one line per evaluation unit"
    for u, r in units.items():
        t, k = r["target"], int(r["target"][1:]) - 1
        unit = [x for x in recs[t]["units"] if x["unit"] == u][0]
        again = evaluate(os.path.join(rd, "sessions", f"t{k:03d}.scored.pdb"), unit["reference_path"], unit["ranges"])      # scored once more, here
        assert (r["gdt_ts"], r["tm"], r["gdt_ha"], r["lddt"], r["lddt_ca"]) == (again["GDT_TS"], again["TM_score"], again["GDT_HA"], round(100 * again["lDDT"], 2), round(100 * again["lDDT_CA"], 2)), u
        assert 0 < r["gdt_ts"] <= 100 and 0 < r["tm"] <= 1 and 0 < r["lddt"] <= 100, f"{u}: GDT_TS and lDDT are percentages, the TM-score a fraction: {r}"
        fixed = dict(target=t, length=recs[t]["length"], model=True, atoms_per_residue=4.0, versions=1, best_version_gdt_ts=r["gdt_ts"], turns=1, cost_usd=0.01, stop="ended",
                     safeguard=False, harness="model", model_name="none", target_set=ds, databases=False, evaluators="none", error=None, last=None, setting="closed-book",
                     provider="none", session=f"t{k:03d}", ending="model")
        assert {x: r.get(x) for x in fixed} == fixed, u
        assert r["class"] == ("easy" if (k + 1) % 2 else "hard") and "retry" not in r
    assert units["M2-D1"]["gdt_ts"] == 100.0 and units["M2-D2"]["gdt_ts"] < 100.0, "each unit is superposed on its own: the model bends only in the second half of M2"

    g, tm = [r["gdt_ts"] for r in units.values()], [r["tm"] for r in units.values()]
    assert summary == T.read_json(os.path.join(rd, "summary.json")) and "harness_file" not in summary
    assert (summary["targets"], summary["units"], summary["targets_without_model"], summary["all_atom_models"]) == (6, 7, 0, 0)
    assert (summary["gdt_ts_mean"], summary["gdt_ts_median"]) == (round(statistics.mean(g), 1), round(statistics.median(g), 1)), "the score of a run is the mean over its evaluation units"
    assert (summary["tm_mean"], summary["lddt_mean"]) == (round(statistics.mean(tm), 3), round(statistics.mean(r["lddt"] for r in units.values()), 1))
    assert summary["prompt_md5"] == head["prompt_md5"] and "sessions_run_again" not in summary

    assert T.session_dirs(d, "first") == sorted(f"t{k:03d}{x}" for k in range(6) for x in ("", ".private", ".scored.pdb", ".trace"))
    assert not [x for x in os.listdir(rd) + T.session_dirs(d, "first") if any(t in x for t in recs)], "nothing in a run is named after a target but the lines of its results"
    v = T.read_jsonl(os.path.join(rd, "sessions", "t001.trace", "versions.jsonl"))
    assert len(v) == 1 and v[0]["file"] == "v001.pdb" and v[0]["units"] == {"M2-D1": 100.0, "M2-D2": units["M2-D2"]["gdt_ts"]}, "the score of every version of the model, per unit"
    assert v[0]["gdt_ts"] == round((100.0 + units["M2-D2"]["gdt_ts"]) / 2, 2) and v[0]["minute"] == round(v[0]["t"] / 60, 1)
    with open(os.path.join(rd, "sessions", "t002.scored.pdb")) as f:
        assert min(int(x[22:26]) for x in f if x.startswith("ATOM")) == 11, "the model as it was scored carries the numbers of the target's references"
    assert len(said) == 6 and all(x.startswith("first M") and "GDT_TS" in x for x in said)

    # the same run started again when it is finished: nothing is done, nothing is put aside
    before = (rows(d, "first"), T.session_dirs(d, "first"), os.path.getmtime(os.path.join(rd, "sessions", "t000", "model.pdb")))
    said.clear()
    again = T.run("first", ag, d, ds, say=said.append)
    assert (rows(d, "first"), T.session_dirs(d, "first"), os.path.getmtime(os.path.join(rd, "sessions", "t000", "model.pdb"))) == before and said == []
    assert again["gdt_ts_mean"] == summary["gdt_ts_mean"] and T.read_json(os.path.join(rd, "run.json"))["started"] == head["started"], "the first start stays on record"


def test_a_residue_numbered_zero_is_no_residue_of_the_sequence():
    """An agent numbers the residues of its model 1..L along the sequence it was given, and the model is given the target's
    own numbers before it is scored (run.renumber). A residue 0 (an agent that counted from 0 wrote one more) is no
    residue of the sequence: its lines are left out, and no residue of the target gets its atoms."""
    d = T.scratch("run_residue_zero")
    lines = T.pdb("ACDEF").splitlines(True)
    with open(os.path.join(d, "model.pdb"), "w") as f:
        f.write("".join([x[:22] + "%4d" % 0 + x[26:] for x in lines[:4]] + lines))      # the atoms of residue 1 once more, numbered 0, first in the file
    with open(R.renumber(os.path.join(d, "model.pdb"), [11, 12, 13, 14, 15], os.path.join(d, "scored.pdb"))) as f:
        numbers = [int(x[22:26]) for x in f if x.startswith("ATOM")]
    assert numbers == [n for n in (11, 12, 13, 14, 15) for _ in range(4)], numbers


def test_what_cannot_be_run_is_refused_before_anything_starts():
    T.needs_scorer()
    d = T.scratch("run_refused")
    ds, ag = T.dataset(d), T.agent(d, "model")
    refused(lambda: T.run("r", ag, d, ds, evaluators=["geometry", "magic"]), "magic")
    refused(lambda: T.run("r", ag, d, ds, setting="open-book"), "open-book", "closed-book")
    refused(lambda: T.run("r", ag, d, ds, only=["M1", "T9999"]), "T9999")
    refused(lambda: T.run("r", ag, d, ds, shard=(3, 2)), "3/2")
    refused(lambda: T.run("r", ag, d, ds, rerun="always"), "always")
    refused(lambda: T.run("r", ag, d, ds, provider="vertex"), "vertex")
    refused(lambda: T.run("r", os.path.join(d, "agents", "no-such-agent"), d, ds), "no-such-agent")
    broken = T.agent(d, "model", name="broken", argv=[], colour="blue")
    refused(lambda: T.run("r", broken, d, ds), "argv", "colour")
    # an evaluator whose library is not here: said with what the benchmark's image has of it. Of PyRosetta it has the place alone (the words once said
    # that the image has everything but the data, also to a run inside the image)
    was = C.EVALUATORS["rosetta"]
    try:
        C.EVALUATORS["rosetta"] = dict(was, rx=[os.path.join(d, "no-such-place", "pyrosetta")])
        said = refused(lambda: T.run("r", ag, d, ds, evaluators=["rosetta"]), "the rosetta evaluator needs", "no-such-place", "PYROSETTA_SITE", "the library of `physics`")
        assert "everything but the data" not in said, said
    finally:
        C.EVALUATORS["rosetta"] = was
    os.remove(os.path.join(ds, "references", "M5-D1.pdb"))
    refused(lambda: T.run("r", ag, d, ds), "reference", "M5-D1")
    assert not os.path.exists(os.path.join(d, "runs")), "a run that is refused leaves nothing behind"


# ------------------------------------------------------------------------------------------------ sessions that are run again
PLAN = {"M1": "model", "M2": "none", "M3": "safeguard", "M4": "connection", "M5": "never-began", "M6": "partial"}
SECOND = {"M3": "model", "M4": "connection", "M5": "model", "*": "none"}        # what the same agent does when it is asked a second time


def test_sessions_without_a_model_are_run_again_once():
    T.needs_run()
    d = T.scratch("run_again")
    ds, ag = T.dataset(d), T.agent(d, "plan", plan=PLAN)
    said = []

    def say(line):
        said.append(line)
        if "are run again" in line:
            T.set_plan(ag, SECOND)

    summary = T.run("mixed", ag, d, ds, say=say)
    rd = T.run_dir(d, "mixed")
    again = [x for x in said if "are run again" in x]
    assert len(again) == 1 and "3 sessions" in again[0] and all(x in again[0] for x in ("M3: safeguard", "M4: infrastructure", "M5: infrastructure")), said
    assert said.index(again[0]) == 6, "the second attempts begin when every session has ended once"

    # the run as it first ended is kept
    first = {r["unit"]: r for r in rows(d, "mixed", "units.before_retry_1.jsonl")}
    assert len(first) == 7 and {u: r["ending"] for u, r in first.items()} == {"M1-D1": "model", "M2-D1": "agent", "M2-D2": "agent", "M3-D1": "safeguard", "M4-D1": "infrastructure",
                                                                               "M5-D1": "infrastructure", "M6-D1": "model"}
    assert all(not r["model"] and r["gdt_ts"] == 0.0 and r["tm"] == 0.0 and r["lddt"] == 0.0 for u, r in first.items() if u[:2] in ("M2", "M3", "M4", "M5")), "a target without a model scores zero on its units"
    assert first["M3-D1"]["safeguard"] is True and first["M3-D1"]["last"].startswith("API Error: The model's safeguards") and not any("retry" in r for r in first.values())
    assert first["M6-D1"]["model"] and first["M6-D1"]["gdt_ts"] > 0, "a session that wrote a model before its connection broke has a model: it is scored and never run again"

    # what stands: every target once; the second result of those run again, whatever it is
    now = T.units(d, "mixed")
    assert len(rows(d, "mixed")) == 7 and sorted(now) == sorted(first)
    assert all(now[u] == first[u] for u in ("M1-D1", "M2-D1", "M2-D2", "M6-D1")), "what was not run again is untouched"
    assert (now["M3-D1"]["model"], now["M3-D1"]["retry"], now["M3-D1"]["ending"]) == (True, "safeguard", "model") and now["M3-D1"]["gdt_ts"] > 0
    assert (now["M5-D1"]["model"], now["M5-D1"]["retry"], now["M5-D1"]["ending"]) == (True, "infrastructure", "model") and now["M5-D1"]["gdt_ts"] > 0
    assert (now["M4-D1"]["model"], now["M4-D1"]["retry"], now["M4-D1"]["gdt_ts"], now["M4-D1"]["ending"]) == (False, "infrastructure", 0.0, "infrastructure"), \
        "a second attempt that fails like the first stands as it is"
    assert "retry" not in now["M2-D1"], "a session that ended without a model by the agent's own doing is not run again"

    # the first attempts stay beside the second ones
    assert attempts(d, "mixed") == {"t002": 1, "t003": 1, "t004": 1}
    dirs = T.session_dirs(d, "mixed")
    assert all(f"{s}{x}.attempt1" in dirs for s in ("t002", "t003", "t004") for x in ("", ".private", ".trace")) and not [x for x in dirs if x.endswith(".attempt2")]
    kept = T.read_json(os.path.join(rd, "sessions", "t002.trace.attempt1", "result.json"))
    assert kept["final"].startswith("API Error: The model's safeguards") and kept["ok"] is False
    assert T.read_json(os.path.join(rd, "sessions", "t002.trace", "result.json"))["ok"] is True and os.path.isfile(os.path.join(rd, "sessions", "t002", "model.pdb"))
    assert not os.path.exists(os.path.join(rd, "sessions", "t002.attempt1", "model.pdb")), "a second attempt starts in an empty directory"

    # the book of second attempts, and what was replaced
    book = T.read_json(os.path.join(rd, "reruns.json"))
    assert sorted(book) == ["M3", "M4", "M5"] and (book["M3"]["kind"], book["M4"]["kind"], book["M5"]["kind"]) == ("safeguard", "infrastructure", "infrastructure")
    assert "safeguard" in book["M3"]["why"] and "connection" in book["M4"]["why"] and "never began" in book["M5"]["why"]
    repairs = rows(d, "mixed", "repairs.jsonl")
    assert len(repairs) == 1
    rep = repairs[0]
    assert rep["targets"] == ["M3", "M4", "M5"] and rep["kept"] == "units.before_retry_1.jsonl" and sorted(rep["why"]) == ["M3", "M4", "M5"]
    assert rep["gdt_ts_before"] == {"M3": [0.0], "M4": [0.0], "M5": [0.0]}
    assert rep["gdt_ts_after"] == {"M3": [round(now["M3-D1"]["gdt_ts"], 1)], "M4": [0.0], "M5": [round(now["M5-D1"]["gdt_ts"], 1)]}
    assert rep["run_mean_before"] == round(statistics.mean(r["gdt_ts"] for r in first.values()), 1) and rep["run_mean_after"] == round(statistics.mean(r["gdt_ts"] for r in now.values()), 1)
    assert rep["run_mean_after"] > rep["run_mean_before"]
    assert summary["sessions_run_again"] == ["M3", "M4", "M5"] and summary["targets_without_model"] == 2 and summary["gdt_ts_mean"] == rep["run_mean_after"]

    # and nothing a third time: M4 still has no model and ended as before, and stays so
    state = (rows(d, "mixed"), T.session_dirs(d, "mixed"), rows(d, "mixed", "repairs.jsonl"), sorted(x for x in os.listdir(rd) if x.startswith("units.")))
    said.clear()
    T.run("mixed", ag, d, ds, say=say)
    assert said == [] and (rows(d, "mixed"), T.session_dirs(d, "mixed"), rows(d, "mixed", "repairs.jsonl"), sorted(x for x in os.listdir(rd) if x.startswith("units."))) == state
    assert state[3] == ["units.before_retry_1.jsonl", "units.jsonl"]


def test_a_session_that_a_safeguard_ended_is_counted_as_one():
    T.needs_run()
    d = T.scratch("run_safeguard_count")
    ds = T.dataset(d)
    summary = T.run("r", T.agent(d, "plan", plan={"M1": "safeguard", "M2": "fallback-refused", "M3": "model"}), d, ds, only=["M1", "M2", "M3"], rerun="none")
    marked = {r["target"]: (r["ending"], r["safeguard"]) for r in rows(d, "r")}
    assert marked == {"M1": ("safeguard", True), "M2": ("safeguard", True), "M3": ("model", False)}, marked
    assert summary["sessions_stopped_by_safeguard"] == 2, summary["sessions_stopped_by_safeguard"]


def test_sessions_run_again_by_hand_stay_within_the_rule():
    T.needs_run()
    d = T.scratch("run_again_by_hand")
    ds, ag = T.dataset(d), T.agent(d, "plan", plan={"M1": "model", "M2": "none", "M3": "safeguard", "M4": "none"})
    only = ["M1", "M2", "M3", "M4"]

    def run(**kw):
        said = []
        return T.run("r", ag, d, ds, only=only, say=said.append, **kw), said

    summary, said = run()                                                # by the rule: M3 (a safeguard) is run again, and ends as before
    assert summary["sessions_run_again"] == ["M3"] and summary["targets_without_model"] == 3 and attempts(d, "r") == {"t002": 1}
    T.set_plan(ag, {"*": "model"})
    refused(lambda: T.run("r", ag, d, ds, only=only, again=["M2"]), "--why")
    refused(lambda: T.run("r", ag, d, ds, only=only, again=["M2", "M6"], why="a reason"), "M6")
    assert attempts(d, "r") == {"t002": 1}, "a decision that is refused runs nothing"
    summary, said = run(again=["M1", "M2", "M3"], why="the endpoint left calls unanswered")
    now = T.units(d, "r")
    assert any("M1: has a model" in x for x in said) and any("M3: was run again once already" in x for x in said), f"a model stands, and nothing is run a third time: {said}"
    assert attempts(d, "r") == {"t001": 1, "t002": 1} and now["M2-D1"]["model"] and now["M2-D1"].get("retry") and "retry" not in now["M4-D1"], \
        "the session that was named, had no model and had not been run again is run again; no other"
    assert summary["sessions_run_again"] == ["M2", "M3"] and summary["targets_without_model"] == 2
    book, repairs = T.read_json(os.path.join(T.run_dir(d, "r"), "reruns.json")), rows(d, "r", "repairs.jsonl")
    assert "the endpoint left calls unanswered" in book["M2"]["why"] and len(repairs) == 2, "the decision and its reason are on record with the run"
    assert repairs[1]["targets"] == ["M2"] and "the endpoint left calls unanswered" in repairs[1]["why"]["M2"] and repairs[1]["gdt_ts_before"] == {"M2": [0.0, 0.0]}
    # and it is told apart from what the rule did by itself: its reason is "by hand", in the book, in the lines of the result, in what was replaced
    assert (book["M2"]["kind"], book["M2"]["why"], book["M3"]["kind"]) == ("by hand", "the endpoint left calls unanswered", "safeguard"), book
    assert (now["M2-D1"]["retry"], now["M2-D2"]["retry"], now["M3-D1"]["retry"]) == ("by hand", "by hand", "safeguard")
    assert repairs[1]["why"]["M2"] == "by hand: the endpoint left calls unanswered"
    from dfbench.report import runs as report_runs, views              # the reports count it apart from the three reasons of the rule
    shown = views.one_run(report_runs.assemble([report_runs.Run(T.run_dir(d, "r"))])[0][0])
    assert {t["target"]: t["again"] for t in shown["targets"]} == {"M1": [], "M2": ["by hand"], "M3": ["safeguard"], "M4": []}, shown["targets"]
    assert shown["sessions"]["again"] == {"infrastructure": 0, "filter": 0, "safeguard": 1, "by hand": 1}, shown["sessions"]["again"]
    assert sorted(x for x in os.listdir(T.run_dir(d, "r")) if x.startswith("units.")) == ["units.before_retry_1.jsonl", "units.before_retry_2.jsonl", "units.jsonl"]
    summary, said = run(again=["M2", "M3"], why="once more")
    assert attempts(d, "r") == {"t001": 1, "t002": 1} and any("M2: has a model" in x for x in said) and any("M3: was run again once already" in x for x in said), f"and not again: {said}"


def test_a_decision_that_cannot_be_taken_is_refused_before_anything_starts():
    T.needs_run()
    d = T.scratch("run_again_by_hand_refused")
    ds, ag = T.dataset(d), T.agent(d, "model")
    refused(lambda: T.run("r", ag, d, ds, only=["M1", "M2"], again=["M1"]), "--why")
    assert not os.path.exists(os.path.join(T.run_dir(d, "r"), "units.jsonl")), "the run folded its targets before it refused the decision"


# ------------------------------------------------------------------------------------------------ by hand: of which run, and to which endpoint
ENDPOINT = ("GOOGLE_CLOUD_LOCATION", "CLOUD_ML_REGION", "GATEWAY_GOOGLE_TIER")      # what a gateway takes its endpoint from where the shell of a command names it
BROKE = "API Error: Connection error."                                             # what a program closes with when its connection to the model failed
WHY = "the endpoint left calls unanswered"


@contextlib.contextmanager
def shell(**named):
    """The shell of a command, as far as a gateway takes its endpoint from it: of the three variables those named, and no other."""
    was = {k: os.environ.pop(k, None) for k in ENDPOINT}
    os.environ.update(named)
    try:
        yield
    finally:
        for k in ENDPOINT:
            os.environ.pop(k, None)
        os.environ.update({k: v for k, v in was.items() if v is not None})


class stand_ins:
    """While it holds, the sessions of a run are stand-ins for fold(): no sandbox, no agent program, no model. A session
    ends as `closes` says for its target: with these words as the error of its closing record, or (none) well and by its
    own doing. What an earlier session of the target left is put aside first, as fold() does. Noted, per session that
    begins: `began` = [target]; `went[target]` = [the endpoint its gateway has: the three variables of the shell and the
    settings fold() is given for the gateway, as a gateway reads them (an empty one is not set)]; `served[target]` =
    [the fallback models it is given]. cut: targets at whose next session the run is cut, as a kill cuts it."""

    def __init__(self, closes=None, cut=()):
        self.closes, self.cut, self.began, self.went, self.served, self.real = dict(closes or {}), set(cut), [], {}, {}, R.fold

    def __enter__(self):
        def fold(wd, rec, *args):                                        # fold(workdir, rec, text, minutes, agent, model, effort, who, cpus, dataset, setting, evaluators,
            t, settings = rec["target"], args[16] or {}                  #      evaluate, provider, FALLBACK, turns, no_pdb, start_gap, GATEWAY_ENV, isolation, run_label)
            self.began.append(t)
            self.went.setdefault(t, []).append({k: v for k, v in dict({k: os.environ[k] for k in ENDPOINT if k in os.environ}, **settings).items() if v != "" or k not in ENDPOINT})
            self.served.setdefault(t, []).append(tuple(args[12]))
            names, k = (wd, wd + ".private", wd + ".trace", wd + ".scored.pdb"), 1
            if any(os.path.lexists(x) for x in names):
                while any(os.path.lexists(f"{x}.attempt{k}") for x in names):
                    k += 1
                for x in names:
                    if os.path.lexists(x):
                        os.rename(x, f"{x}.attempt{k}")
            if t in self.cut:
                self.cut.discard(t)
                raise Cut()
            words = self.closes.get(t, "")
            os.makedirs(wd + ".trace")
            os.makedirs(wd)
            with open(os.path.join(wd + ".trace", "raw.jsonl"), "w") as f:
                f.write(json.dumps(dict(t=1.0, line=json.dumps({"type": "result", "is_error": bool(words), "num_turns": 3, "result": words or "I leave no model."}))) + "\n")
            res = dict(ok=not words, final=words or "I leave no model.", minutes=1.0, turns=3, cost_usd=None, stop="ended", harness="model", model="none", provider="none", api="none")
            with open(os.path.join(wd + ".trace", "result.json"), "w") as f:
                json.dump(res, f)
            return None, res
        R.fold = fold
        return self

    def __exit__(self, *a):
        R.fold = self.real


def held(d, name):
    """What a run holds, to tell whether a start left a mark on it: its files with their text (but the lock, which every
    start opens), and the names of what its sessions left."""
    rd, files = T.run_dir(d, name), {}
    for x in sorted(os.listdir(rd)):
        if x != "run.lock" and os.path.isfile(os.path.join(rd, x)):
            with open(os.path.join(rd, x)) as f:
                files[x] = f.read()
    return files, T.session_dirs(d, name)


def test_a_decision_by_hand_is_for_a_finished_run_and_for_its_own_targets():
    """`--again` runs sessions of a FINISHED run a second time. It was taken for any run. Under a name that no run had (a
    slip in --name) it made a run, folded its targets, and ran the named session again at once, on record with the reason
    given. Without the run's own --targets, --subset or --shard it first folded every other target the command named: a
    part of a run grew into the targets of the other parts, and no longer merged with them. And a decision that was
    refused was on record as one more start of the run. Now the run must be there, and every target the command names
    must have its lines (or its second attempt booked and under way): else the start is refused before anything is
    made or written."""
    T.needs_scorer()
    d = T.scratch("run_again_scope")
    ds, ag, only = T.dataset(d), T.agent(d, "model"), ["M1", "M2"]
    with stand_ins() as s:
        refused(lambda: T.run("no_such_run", ag, d, ds, only=only, again=["M1"], why=WHY), "no run of this name", "--name")
        assert s.began == [] and not os.path.exists(T.run_dir(d, "no_such_run")), f"no session, and nothing left under the name: {s.began}"
        T.run("r", ag, d, ds, only=only)                                 # a finished run of two targets; both sessions ended without a model, by their own doing
        T.run("part", ag, d, ds, shard=(1, 2))                           # ... and a part of a run: M1, M3, M5
        before, s.began[:] = (held(d, "r"), held(d, "part")), []
        refused(lambda: T.run("r", ag, d, ds, again=["M1"], why=WHY), "4 of the targets this command names have no lines", "M3, M4, M5, M6", "--targets, --subset or --shard", "without --again")
        refused(lambda: T.run("part", ag, d, ds, again=["M1"], why=WHY), "3 of the targets", "M2, M4, M6")
        refused(lambda: T.run("r", ag, d, ds, only=only, again=["M5"], why=WHY), "not among this run's", "M5")
        refused(lambda: T.run("r", ag, d, ds, only=only, again=["M1"]), "--why")
        assert s.began == [] and (held(d, "r"), held(d, "part")) == before, "a decision that is refused begins no session and is on no record: not one start more, not one target"
        # the decision as it is meant: the named session, and no other
        T.run("part", ag, d, ds, shard=(1, 2), again=["M1"], why=WHY)
        summary = T.run("r", ag, d, ds, only=only, again=["M1"], why=WHY)
        assert s.began == ["M1", "M1"] and sorted({r["target"] for r in rows(d, "part")}) == ["M1", "M3", "M5"] and summary["targets"] == 2, s.began
        assert (T.units(d, "r")["M1-D1"]["retry"], T.units(d, "part")["M1-D1"]["retry"]) == ("by hand", "by hand") and len(T.read_json(os.path.join(T.run_dir(d, "r"), "run.json"))["starts"]) == 2
        # a second attempt by hand that a kill cut is continued by the same command: its target has no lines then, and is on the books
        s.cut.add("M2")
        cut(lambda: T.run("r", ag, d, ds, only=only, again=["M2"], why=WHY))
        assert [r["target"] for r in rows(d, "r")] == ["M1"] and T.read_json(os.path.join(T.run_dir(d, "r"), "reruns.json"))["M2"]["recorded"] is False
        s.began[:] = []
        T.run("r", ag, d, ds, only=only, again=["M2"], why=WHY)
        assert s.began == ["M2"] and [T.units(d, "r")[u]["retry"] for u in ("M2-D1", "M2-D2")] == ["by hand", "by hand"] and attempts(d, "r") == {"t000": 1, "t001": 1}, s.began


def test_a_session_goes_to_the_endpoint_on_record_for_it():
    """What the gateway of a session takes its endpoint from is on record: with the run (`endpoint_env`), and with a second
    attempt by hand that goes elsewhere. But every start gave each session it began the settings of its own command. A
    start with `--again T --env ...` sent the rule's second attempts to the other endpoint too, and no record said so
    (the run's own stayed, only T's attempt has one); and an attempt by hand that was cut, and continued by the plain
    command, went to the run's endpoint under a record that named the other. The same through the shell: with another
    location there the plain command is another test, one with --again is taken. Now a session goes where its record says."""
    T.needs_scorer()
    d = T.scratch("run_endpoints")
    ds, ag, only = T.dataset(d), T.agent(d, "model"), ["M1", "M2"]
    record = lambda name, file="run.json": T.read_json(os.path.join(T.run_dir(d, name), file))      # noqa: E731
    home, away, there = {"CLOUD_ML_REGION": "global"}, {"CLOUD_ML_REGION": "global", "DFB_TEST_PLACE": "elsewhere"}, {"CLOUD_ML_REGION": "global", "GOOGLE_CLOUD_LOCATION": "eu"}
    with shell(**home):
        # a run made without the rule: M1 ended by its own doing, M2 with a broken connection. Then M1 by hand, away from the run's endpoint; the rule, which
        # that start applies, runs M2 again: at the run's own
        with stand_ins({"M2": BROKE}) as s:
            T.run("r", ag, d, ds, only=only, rerun="none")
            assert s.went == {"M1": [home], "M2": [home]} and record("r")["endpoint_env"] == home, s.went
            T.run("r", ag, d, ds, only=only, again=["M1"], why=WHY, env={"DFB_TEST_PLACE": "elsewhere"})
        assert s.went == {"M1": [home, away], "M2": [home, home]}, f"the attempt by hand goes elsewhere, the rule's to the endpoint of the run: {s.went}"
        book = record("r", "reruns.json")
        assert (book["M1"]["kind"], book["M1"]["endpoint_env"], book["M2"]["kind"]) == ("by hand", away, "infrastructure") and "endpoint_env" not in book["M2"], book
        assert rows(d, "r", "repairs.jsonl")[-1]["endpoint_env"] == {"M1": away} and record("r")["endpoint_env"] == home, "the run's own endpoint is what it was"
        # an attempt by hand that is cut, and then the plain command: the attempt goes where its record says it went
        with stand_ins() as s:
            T.run("c", ag, d, ds, only=only)
            s.cut.add("M1")
            cut(lambda: T.run("c", ag, d, ds, only=only, again=["M1"], why=WHY, env={"DFB_TEST_PLACE": "elsewhere"}))
            assert record("c", "reruns.json")["M1"]["endpoint_env"] == away and [r["target"] for r in rows(d, "c")] == ["M2", "M2"]
            T.run("c", ag, d, ds, only=only)
        assert s.went == {"M1": [home, away, away], "M2": [home]}, f"begun by the plain command, the booked attempt goes to its endpoint: {s.went}"
        assert T.units(d, "c")["M1-D1"]["retry"] == "by hand" and rows(d, "c", "repairs.jsonl")[-1]["endpoint_env"] == {"M1": away} and record("c")["endpoint_env"] == home
        with stand_ins({"M2": BROKE}):
            T.run("s", ag, d, ds, only=only, rerun="none")
    # the endpoint a command has from its shell: the attempt by hand goes there, on record; the rule's goes to the run's own, which names no location
    with shell(**there), stand_ins() as s:
        refused(lambda: T.run("s", ag, d, ds, only=only), "another test", "endpoint_env")
        T.run("s", ag, d, ds, only=only, again=["M1"], why=WHY)
        assert s.went == {"M1": [there], "M2": [home]}, f"the location of this shell is not the run's: {s.went}"
        assert record("s", "reruns.json")["M1"]["endpoint_env"] == there and "endpoint_env" not in record("s", "reruns.json")["M2"] and record("s")["endpoint_env"] == home
        # how: a variable of the shell that the record does not name is given to the gateway empty, and the gateways read an empty one as not set
        assert R.at_endpoint(home) == {"GOOGLE_CLOUD_LOCATION": "", "CLOUD_ML_REGION": "global"} and R.at_endpoint(there) == there and R.at_endpoint({"A": "1"}) == dict.fromkeys(there, "") | {"A": "1"}
    assert tuple(R.ENDPOINT) == ENDPOINT
    for name in ("gateway_vertex.py", "gateway_api.py", "gateway_chatgpt.py"):
        with open(os.path.join(T.REPO, "dfbench", "sandbox", name)) as f:
            text = f.read()
        for k in ENDPOINT:
            reads = re.findall(r'os\.environ[^\n]{0,8}"%s"[^\n]{0,6}' % k, text)
            assert all(x.startswith(f'os.environ.get("{k}") or ') for x in reads), f"{name} reads {k} so that an empty one counts: {reads}"
    with open(os.path.join(T.REPO, "dfbench", "sandbox", "gateway_vertex.py")) as f:
        assert len(re.findall(r'os\.environ\.get\("(?:%s)"\) or ' % "|".join(ENDPOINT), f.read())) >= 3, "the gateway of the published runs takes its location and tier from these"
    # ... and so does that gateway itself, asked through a stand-in for its provider: given the location empty, it goes where it goes without one
    import test_gateway_hardening as H
    went = {}
    for what, given in (("not set", {}), ("empty", {"GOOGLE_CLOUD_LOCATION": ""}), ("empty, with a region", {"GOOGLE_CLOUD_LOCATION": "", "CLOUD_ML_REGION": "a-region"}), ("eu", {"GOOGLE_CLOUD_LOCATION": "eu"})):
        with H.StandIn() as up, H.Gateway("vertex", up, env=given) as g:
            assert g.ask(H.CALL["vertex"][0], H.GEMINI)[0] == 200
            went[what] = [re.search(r"/locations/([a-z0-9-]+)/", x["line"]).group(1) for x in up.seen if "/locations/" in x["line"]]
    assert went == {"not set": ["global"], "empty": ["global"], "empty, with a region": ["a-region"], "eu": ["eu"]}, went


def test_the_whole_of_parts_made_at_different_endpoints_names_none_and_each_start_its_parts():
    """The parts of one run are made at different endpoints where a fleet's limits place them so. The record of the whole
    took the first part's `endpoint_env` for the sessions of all, and so did its summary. Now it names an endpoint where
    every part had the same and none where they differ, and each start in `start_records` has its part's. A whole
    without an endpoint of its own cannot go on by the plain command; by hand its sessions are run again, each attempt
    with the endpoint of its command on record, and so is an attempt the rule makes at that start."""
    T.needs_scorer()
    d = T.scratch("run_merge_endpoints")
    ds, ag, runs = T.dataset(d), T.agent(d, "model"), os.path.join(d, "runs")
    record = lambda name, file="run.json": T.read_json(os.path.join(runs, name, file))      # noqa: E731
    a, b, c = ({"DFB_TEST_PLACE": x} for x in "abc")
    with shell(), stand_ins({"M2": BROKE}) as s:
        for name, shard, env in (("p1", (1, 2), a), ("p2", (2, 2), b), ("q1", (1, 2), a), ("q2", (2, 2), a)):
            T.run(name, ag, d, ds, shard=shard, env=env, rerun="none")
        R.merge("same", ["q1", "q2"], runs)
        whole = R.merge("whole", ["p1", "p2"], runs)
        head = record("whole")
        assert head["endpoint_env"] is None and whole["endpoint_env"] is None and record("whole", "summary.json")["endpoint_env"] is None, \
            f"the parts went to {a} and {b}: the whole names {head['endpoint_env']} for all of them"
        assert [(x["part"], x["endpoint_env"]) for x in head["start_records"]] == [("p1", a), ("p2", b)] and (record("p1")["endpoint_env"], record("p2")["endpoint_env"]) == (a, b)
        assert record("same")["endpoint_env"] == a and [x["endpoint_env"] for x in record("same")["start_records"]] == [a, a], "parts made at one endpoint: it is the whole's"
        # parts whose records say nothing of an endpoint (made by earlier code): the whole says nothing either, as before
        for name in ("q1", "q2"):
            earlier = {k: v for k, v in record(name).items() if k != "endpoint_env"}
            with open(os.path.join(runs, name, "run.json"), "w") as f:
                json.dump(earlier, f)
        R.merge("silent", ["q1", "q2"], runs)
        assert "endpoint_env" not in record("silent") and not [x for x in record("silent")["start_records"] if "endpoint_env" in x]
        # the whole without an endpoint of its own: not by the plain command, which says what there is instead
        before, s.began[:] = held(d, "whole"), []
        refused(lambda: T.run("whole", ag, d, ds, env=a), "different endpoints", "--again")
        assert s.began == [] and held(d, "whole") == before
        # by hand: M1 goes to the endpoint of the command, on record; and so does M2, which the rule runs again at this start (its part was made without the rule)
        s.closes.clear()
        s.went.clear()
        T.run("whole", ag, d, ds, again=["M1"], why=WHY, env=c)
        book = record("whole", "reruns.json")
        assert s.went == {"M1": [c], "M2": [c]} and [(book[t]["kind"], book[t]["endpoint_env"]) for t in ("M1", "M2")] == [("by hand", c), ("infrastructure", c)], (s.went, book)
        assert record("whole")["endpoint_env"] is None and [x.get("part") for x in record("whole")["start_records"]] == ["p1", "p2", None]
        assert rows(d, "whole", "repairs.jsonl")[-1]["endpoint_env"] == {"M1": c, "M2": c}
        # ... and one more, by a command that names no setting: the default endpoint, on record like any other (test_a_second_attempt_at_the_default_endpoint_...)
        T.run("whole", ag, d, ds, again=["M3"], why=WHY)
        assert s.went["M3"] == [{}] and record("whole", "reruns.json")["M3"]["endpoint_env"] == {} and rows(d, "whole", "repairs.jsonl")[-1].get("endpoint_env") == {"M3": {}}


def test_the_summary_of_a_finished_run_goes_when_lines_are_taken_out_of_it():
    """A finished run has its summary. A later start that books second attempts (by hand; or by the rule, for a run made
    without it) takes the lines of their targets out of units.jsonl. Cut there, it left the summary of before: more
    targets, more units and another mean than the lines held, in a run that counted as finished for having a summary."""
    T.needs_scorer()
    d = T.scratch("run_stale_summary")
    ds, ag, only = T.dataset(d), T.agent(d, "model"), ["M1", "M2"]
    for name, how in (("by_hand", dict(again=["M1"], why=WHY)), ("by_the_rule", {})):
        summary = os.path.join(T.run_dir(d, name), "summary.json")
        with stand_ins({"M1": BROKE}) as s:
            T.run(name, ag, d, ds, only=only, rerun="none")
            assert (T.read_json(summary)["targets"], T.read_json(summary)["units"]) == (2, 3)
            s.cut.add("M1")
            cut(lambda: T.run(name, ag, d, ds, only=only, **how))        # cut as the second attempt of M1 begins: its lines are out of the file by then
        assert [r["target"] for r in rows(d, name)] == ["M2", "M2"] and not os.path.exists(summary), \
            f"{name}: units.jsonl holds {len(rows(d, name))} lines of one target, and the summary says {T.read_json(summary)['units']} units of {T.read_json(summary)['targets']}"
        with stand_ins():
            again = T.run(name, ag, d, ds, only=only)
        assert T.read_json(summary) == again and (again["targets"], again["units"], again["sessions_run_again"]) == (2, 3, ["M1"]), again


def test_the_summary_of_a_finished_run_goes_when_a_start_finds_targets_without_lines():
    """A run that is finished for some targets and is started under its name for more (a first look with --targets, then
    the whole run) kept the summary of the first start while the new sessions ran, and for good where that start was
    cut: one target and one unit, in a run of three targets that counted as finished for having a summary (`dfb
    node-status` called it so). The summary goes before a session of such a start begins, and is written anew when
    every target of the start is scored. A start that names only some of the run's targets writes it when those are
    scored: its `targets` beside its `targets_planned` then says that the run holds others without lines."""
    T.needs_scorer()
    d = T.scratch("run_summary_further_targets")
    ds, ag, every = T.dataset(d), T.agent(d, "model"), ["M1", "M2", "M3"]
    summary = os.path.join(T.run_dir(d, "r"), "summary.json")
    with stand_ins(cut=["M3"]) as s:
        first = T.run("r", ag, d, ds, only=["M1"])                        # the first look: one target
        assert T.read_json(summary) == first and (first["targets"], first["units"], first["targets_planned"]) == (1, 1, 1)
        seen, fold = [], R.fold

        def watched(wd, rec, *args):                                     # is the summary there when a session begins?
            seen.append((rec["target"], os.path.exists(summary)))
            return fold(wd, rec, *args)
        R.fold = watched
        cut(lambda: T.run("r", ag, d, ds, only=every, n_concurrent=1))   # the whole run under the same name, cut as the session of M3 begins
        assert seen == [("M2", False), ("M3", False)], f"the sessions of the further targets, and whether the summary of the first look was there when each began: {seen}"
        assert sorted({r["target"] for r in rows(d, "r")}) == ["M1", "M2"] and not os.path.exists(summary), \
            f"units.jsonl holds the lines of two of three targets, and the summary says {T.read_json(summary)['targets']} of {T.read_json(summary)['targets_planned']}"
        part = T.run("r", ag, d, ds, only=["M1", "M2"])                  # a start for the targets that have their lines: nothing to fold, and a summary of what is there
        assert T.read_json(summary) == part and (part["targets"], part["units"], part["targets_planned"]) == (2, 3, 3) and s.began == ["M1", "M2", "M3"], (part, s.began)
        whole = T.run("r", ag, d, ds, only=every)
        assert T.read_json(summary) == whole and (whole["targets"], whole["units"], whole["targets_planned"]) == (3, 4, 3) and s.began[3:] == ["M3"], (whole, s.began)


def test_the_summary_of_an_earlier_start_goes_before_a_start_for_further_targets_is_on_record():
    """A start that finds one of its targets without its lines removed the summary of the start before it only after it had
    put itself on record (targets.json and run.json name the further targets). Cut between the two, by a kill or by a
    disk that was full when the evaluators were copied, it left the summary of a first look in a run whose record named
    more targets: the state the removal is there to prevent, and `dfb node-status` called such a run finished. The
    summary goes before the record is written, also where a target of the start has lines for only some of its units."""
    T.needs_scorer()
    d = T.scratch("run_summary_before_record")
    ds, ag = T.dataset(d), T.agent(d, "model")
    summary, write = os.path.join(T.run_dir(d, "r"), "summary.json"), R._write

    def start(**asked):
        """-> (the records the start wrote, and whether the summary was there when each was written; what the start gave)"""
        seen = []

        def watched(path, text):
            if os.path.basename(path) in ("targets.json", "run.json"):
                seen.append((os.path.basename(path), os.path.exists(summary)))
            return write(path, text)
        R._write = watched
        try:
            return seen, T.run("r", ag, d, ds, **asked)
        finally:
            R._write = write

    with stand_ins() as s:
        seen, first = start(only=["M1"])                                 # the first look: one target
        assert seen == [("targets.json", False), ("run.json", False)] and T.read_json(summary) == first
        seen, same = start(only=["M1"])                                  # a start that finds every target with its lines keeps the summary until it writes its own
        assert seen == [("targets.json", True), ("run.json", True)] and T.read_json(summary) == same, seen
        seen, whole = start(only=["M1", "M2"])                           # a start for a further target
        assert seen == [("targets.json", False), ("run.json", False)], f"the records of the start, and whether the summary of the first look was there when each was written: {seen}"
        assert T.read_json(summary) == whole and (whole["targets"], whole["targets_planned"]) == (2, 2) and s.began == ["M1", "M2"], (whole, s.began)
        lines = rows(d, "r")                                             # the two lines of M2 were being written when the disk was full: one is there
        with open(os.path.join(T.run_dir(d, "r"), "units.jsonl"), "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in lines[:-1])
        seen, again = start(only=["M1", "M2"])
        assert seen == [("targets.json", False), ("run.json", False)], f"a target with one of its two lines; the summary when the records of the start were written: {seen}"
        assert T.read_json(summary) == again and len(rows(d, "r")) == 3 and s.began == ["M1", "M2"], (again, s.began)
        # a start for a further target that is cut where it comes to write its record: the summary is gone and the record is the earlier start's,
        # so the run has no summary though every target on its record is scored; the next start writes it

        def cut_there(path, text):
            raise Cut()
        R._write = cut_there
        try:
            cut(lambda: T.run("r", ag, d, ds, only=["M1", "M2", "M3"]))
        finally:
            R._write = write
        left = (os.path.exists(summary), T.read_json(os.path.join(T.run_dir(d, "r"), "run.json"))["targets_planned"], sorted({r["target"] for r in rows(d, "r")}))
        seen, once_more = start(only=["M1", "M2"])
        assert left == (False, 2, ["M1", "M2"]) and T.read_json(summary) == once_more and s.began == ["M1", "M2"], (left, s.began)
    with open(os.path.join(T.REPO, "docs", "results.md")) as f:
        said = " ".join(f.read().split())
    assert ("A start that finds a target without lines removes the summary before it is on record itself (targets.json, run.json): cut at any point, such a start leaves no "
            "summary of an earlier start beside a record that names its targets." in said), "docs/results.md, summary.json: the page does not say when such a start removes the summary"
    assert ("A run can so be without a summary though every target on its record is scored (a start that was cut right after it removed the summary, or between its last line and "
            "its summary): the next start writes it." in said) is (left == (False, 2, ["M1", "M2"])), f"docs/results.md, summary.json, and what a start that was cut so left: {left}"


def test_a_decision_by_hand_on_a_session_whose_end_cannot_be_read_is_refused_aloud():
    """Only a session without a model is run again, by hand too, and a run says whether a session left one: in its lines,
    or in what the session left (a version of a model in its trace). Where the record of the session is not there (a copy
    of a run without its sessions; a run put together from parts that were moved since), a decision by hand on a target
    whose lines name no model did nothing, said nothing, and the command ended well. It is refused, with the reason;
    a target whose lines say that it has a model is answered from the lines."""
    T.needs_scorer()
    d = T.scratch("run_again_unread")
    ds, ag, only = T.dataset(d), T.agent(d, "model"), ["M1", "M2"]
    with stand_ins() as s:
        T.run("r", ag, d, ds, only=only)
        result = os.path.join(T.run_dir(d, "r"), "sessions", "t000.trace", "result.json")
        os.rename(result, result + ".away")
        before, s.began[:] = held(d, "r"), []
        refused(lambda: T.run("r", ag, d, ds, only=only, again=["M1"], why=WHY), "--again names M1", "cannot be read", "result.json", "Nothing was started")
        assert s.began == [] and held(d, "r") == before, "nothing is begun or booked, and no start is on record"
        # the lines of the run say that M1 has a model: that answers it, whatever is left of its session
        lines = rows(d, "r")
        with open(os.path.join(T.run_dir(d, "r"), "units.jsonl"), "w") as f:
            f.writelines(json.dumps(dict(r, model=r["target"] == "M1")) + "\n" for r in lines)
        said = []
        T.run("r", ag, d, ds, only=only, again=["M1"], why=WHY, say=said.append)
        assert said == ["r M1: has a model: not run again (a session that delivered a model stands)"] and s.began == [], said
        # with the record of its session back, and no model in its lines: run again
        os.rename(result + ".away", result)
        with open(os.path.join(T.run_dir(d, "r"), "units.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in lines)
        T.run("r", ag, d, ds, only=only, again=["M1"], why=WHY)
        assert s.began == ["M1"] and T.units(d, "r")["M1-D1"]["retry"] == "by hand"


def numbered_from_zero(d, name):
    """Make of a run what earlier code made: its sessions numbered from 0 in the run's own order of targets (their
    directories, targets.json, and the `session` of its lines)."""
    rd = T.run_dir(d, name)
    where = T.read_json(os.path.join(rd, "targets.json"))
    new = {s: f"t{k:03d}" for k, s in enumerate(sorted(where))}
    for s in sorted(where):                                              # (in rising order: the lower number is free by then)
        for x in T.session_dirs(d, name):
            if x == s or x.startswith(s + "."):
                os.rename(os.path.join(rd, "sessions", x), os.path.join(rd, "sessions", new[s] + x[len(s):]))
    with open(os.path.join(rd, "targets.json"), "w") as f:
        json.dump({new[s]: t for s, t in where.items()}, f)
    lines = rows(d, name)
    with open(os.path.join(rd, "units.jsonl"), "w") as f:
        f.writelines(json.dumps(dict(r, session=new[r["session"]])) + "\n" for r in lines)


def test_a_run_whose_sessions_are_numbered_otherwise_is_not_continued():
    """A run finds the session of a target by the target's place in the dataset. Earlier code numbered the sessions of a
    run from 0 in the run's own order of targets (a run of some targets only is then numbered otherwise), and a whole
    put together from such parts keeps their numbers. Given such a run, the plain command with nothing to do wrote
    targets.json anew with one target under two numbers, and counted three targets planned for two. A decision by hand
    read how the session of ANOTHER target had ended, put that session aside and wrote the second attempt in its place.
    And a further target was begun by no session: it got its lines from the session of another target, which stood
    where its own belongs. Now such a start is refused before anything is made or written, the lock too; what only
    reads a run takes it as it is."""
    T.needs_scorer()
    d = T.scratch("run_numbered_otherwise")
    ds, ag, runs = T.dataset(d), T.agent(d, "model"), os.path.join(d, "runs")
    targets = lambda name: T.read_json(os.path.join(runs, name, "targets.json"))      # noqa: E731
    with stand_ins({"M3": BROKE}) as s:
        for name, only in (("r", ["M2", "M3"]), ("b", ["M5", "M6"]), ("ours", ["M2", "M3"])):
            T.run(name, ag, d, ds, only=only, rerun="none")              # M3 ended with a broken connection, the others by their own doing; the rule was off
        for name in ("r", "b"):
            numbered_from_zero(d, name)
            os.remove(os.path.join(runs, name, "run.lock"))              # (a run of earlier code has none: a start that is refused must not leave one either)
        assert targets("r") == {"t000": "M2", "t001": "M3"} and T.session_dirs(d, "r") == ["t000", "t000.trace", "t001", "t001.trace"] and targets("ours") == {"t001": "M2", "t002": "M3"}
        R.merge("whole", ["r", "b"], runs)
        assert targets("whole") == {"t000": "M2", "t001": "M3", "t500": "M5", "t501": "M6"}, "the whole of such parts has their numbers"
        before, s.began[:] = {name: held(d, name) for name in ("r", "whole")}, []
        asked, says = dict(only=["M2", "M3"], rerun="none"), ("not numbered as this code numbers them", "Nothing was started", "--name")
        refused(lambda: T.run("r", ag, d, ds, **asked), *says, "2 of the targets", "(M2, M3;", "M2 has the place t001", "has it as t000")
        refused(lambda: T.run("r", ag, d, ds, again=["M2"], why=WHY, **asked), *says, "M2 has the place t001")
        refused(lambda: T.run("r", ag, d, ds, only=["M3"]), *says, "1 of the targets", "M3 has the place t002", "has it as t001")
        refused(lambda: T.run("r", ag, d, ds, only=["M1"], rerun="none"), *says, "M1 has the place t000", "has M2 there")      # a further target, whose number another one has
        refused(lambda: T.run("whole", ag, d, ds, only=["M2", "M3", "M5", "M6"], rerun="none", again=["M5"], why=WHY), *says, "4 of the targets", "M2, M3, M5, M6")
        assert s.began == [] and {name: held(d, name) for name in before} == before, f"a start that is refused begins no session and leaves the run as it was: {s.began}"
        assert not [name for name in before if os.path.exists(os.path.join(runs, name, "run.lock"))], "a start that was refused left its lock in a run that had none"
        # What is refused is a start that names such a target, and the refusal says so (it said that the run is not continued and that no session of
        # it is run again). A start that names only targets which stand at their places is taken, and works on the right sessions: here M1, whose
        # session is t000 in both ways of numbering, and a further target whose place no other has.
        T.run("z", ag, d, ds, only=["M1", "M3"], rerun="none")
        numbered_from_zero(d, "z")
        assert targets("z") == {"t000": "M1", "t001": "M3"}
        assert "a start that names such a target is not taken" in refused(lambda: T.run("z", ag, d, ds, only=["M1", "M3"], rerun="none"), *says, "1 of the targets", "(M3;")
        s.began[:] = []
        T.run("z", ag, d, ds, only=["M1"], rerun="none", again=["M1"], why=WHY)
        T.run("z", ag, d, ds, only=["M4"], rerun="none")
        assert s.began == ["M1", "M4"] and targets("z") == {"t000": "M1", "t001": "M3", "t003": "M4"} and T.units(d, "z")["M1-D1"]["retry"] == "by hand", (s.began, targets("z"))
        assert [x for x in T.session_dirs(d, "z") if ".trace" not in x and ".scored" not in x and ".private" not in x] == ["t000", "t000.attempt1", "t001", "t003"], T.session_dirs(d, "z")
        s.began[:] = []
        # a run that the plain command had written anew already: M2 under two numbers
        with open(os.path.join(runs, "r", "targets.json"), "w") as f:
            json.dump({"t000": "M2", "t001": "M2", "t002": "M3"}, f)
        refused(lambda: T.run("r", ag, d, ds, again=["M2"], why=WHY, **asked), *says, "has it as t000, t001")
        assert s.began == [] and targets("r") == {"t000": "M2", "t001": "M2", "t002": "M3"}
        # what only reads such a run takes it as it is; and the same decision on the same run as this code numbers it is taken
        assert (R.rescore("whole", runs)["units"], R.rescore("b", runs)["units"]) == (5, 2)
        T.run("ours", ag, d, ds, again=["M2"], why=WHY, **asked)
        assert s.began == ["M2"] and T.units(d, "ours")["M2-D1"]["retry"] == "by hand" and targets("ours") == {"t001": "M2", "t002": "M3"}
        # a record as earlier code wrote it (`target_set`, no `dataset_md5`), and a command that names ANOTHER dataset under the run's name, with other
        # places: what is said is that it is another test, by its dataset (asked by the places of that other dataset, the run was called one numbered
        # otherwise and made by earlier code, which is the wrong reason)
        other = T.dataset(d, name="another")
        with open(os.path.join(other, "set.json")) as f:
            there = json.load(f)
        there["targets"].reverse()
        with open(os.path.join(other, "set.json"), "w") as f:
            json.dump(there, f)
        head = T.read_json(os.path.join(runs, "ours", "run.json"))
        try:
            with open(os.path.join(runs, "ours", "run.json"), "w") as f:
                json.dump({k: v for k, v in head.items() if k not in ("dataset", "dataset_md5")}, f)
            assert "numbers them" not in refused(lambda: T.run("ours", ag, d, other, **asked), "another test", "target_set")
        finally:
            with open(os.path.join(runs, "ours", "run.json"), "w") as f:
                json.dump(head, f)
        # a run of this code whose dataset was changed since (its targets in another order): the places are no longer those of its targets, and what is
        # said is that it is another test, by its dataset
        from dfbench import datasets
        try:
            with open(os.path.join(ds, "set.json")) as f:
                changed = json.load(f)
            changed["targets"].reverse()
            with open(os.path.join(ds, "set.json"), "w") as f:
                json.dump(changed, f)
            datasets._cache.pop(datasets.directory(ds), None)            # (a process reads the records of a dataset once)
            assert "numbers them" not in refused(lambda: T.run("ours", ag, d, ds, **asked), "another test", "dataset_md5")
        finally:
            datasets._cache.pop(datasets.directory(ds), None)


DEEP = "[" * 100000 + "]" * 100000                                       # lists inside lists, deeper than Python's parser follows


def test_a_record_of_a_run_that_cannot_be_read_is_not_taken_for_none():
    """A run replaces run.json, targets.json and its book of second attempts each as a whole, so one that is no record was
    damaged from outside. It was taken for a file that is not there. With run.json so, the start was not compared with
    the run: another test went on under its name, and the record was written anew from that command. With targets.json
    so, the file was written anew with the targets of the command alone: the others kept their lines and lost their
    sessions (scoring the run again ended in a KeyError), and in a run that earlier code had numbered a decision by hand
    put the session of another target aside. With the book so, the second attempts it named were on no record. Such a
    start is refused before anything is made or written, whatever it asks, also where the file does not open (a
    directory of its name); a book that is not there is none, as before (the other two that are not there: the next test)."""
    T.needs_scorer()
    d = T.scratch("run_record_unreadable")
    ds, ag, only = T.dataset(d), T.agent(d, "model"), ["M2", "M3"]
    with stand_ins({"M3": BROKE}) as s:
        T.run("r", ag, d, ds, only=only)                                 # M3: a broken connection, run again by the rule, so the run has its book
        whole = held(d, "r")
        for part in ("run.json", "targets.json", "reruns.json"):
            path = os.path.join(T.run_dir(d, "r"), part)
            with open(path) as f:
                as_it_was = f.read()
            for what, damaged in (("half written", as_it_was[:len(as_it_was) // 2]), ("of another kind", "[]"), ("too deep to read", DEEP)):
                with open(path, "w") as f:
                    f.write(damaged)
                before, s.began[:] = held(d, "r"), []
                for asked in (dict(only=["M2"]), dict(only=only), dict(only=only, minutes=2), dict(only=only, again=["M2"], why=WHY)):
                    refused(lambda: T.run("r", ag, d, ds, **asked), f"r: {part} of this run cannot be read", "Nothing was started", "--name")
                assert s.began == [] and held(d, "r") == before, f"{part}, {what}: a start that is refused begins no session and leaves the run as it was: {s.began}"
            os.remove(path)                                              # ... and one that does not open: a directory where the file belongs (so for every account)
            os.mkdir(path)
            before, s.began[:] = held(d, "r"), []
            for asked in (dict(only=["M2"]), dict(only=only)):
                refused(lambda: T.run("r", ag, d, ds, **asked), f"r: {part} of this run cannot be read", "IsADirectoryError", "Nothing was started", "--name")
            assert s.began == [] and held(d, "r") == before, f"{part}, a directory of its name: a start that is refused begins no session and leaves the run as it was: {s.began}"
            os.rmdir(path)
            with open(path, "w") as f:
                f.write(as_it_was)
        assert held(d, "r") == whole
        os.remove(os.path.join(T.run_dir(d, "r"), "reruns.json"))        # no book at all (a copy of a run without it): the start is taken, and the lines say what was run again
        assert T.run("r", ag, d, ds, only=only)["sessions_run_again"] == ["M3"] and s.began == []


def test_a_record_that_is_not_there_in_a_run_that_holds_what_it_writes_after_it_is_not_taken_for_none():
    """A run writes targets.json, then run.json, then its lines. One that has lines and no run.json, or its record or its
    lines and no targets.json, lost the file from outside: a damaged one that was removed, which the refusal of a file
    that cannot be read may lead to. It was taken for none. Without targets.json the file was written anew from the
    targets of the command alone, by their places: after a start for some of the run's targets the others kept their
    lines and lost their sessions. Without run.json the start was not compared with the run, and the record of its
    earlier starts was gone. Such a start is refused before anything is written; the file put back, the run goes on.
    What a first start leaves that was cut between the two files (targets.json and nothing after it) is taken."""
    T.needs_scorer()
    d = T.scratch("run_record_not_there")
    ds, ag, only = T.dataset(d), T.agent(d, "model"), ["M2", "M3"]
    with stand_ins() as s:
        T.run("r", ag, d, ds, only=only)
        for part, there in (("targets.json", "run.json and units.jsonl are"), ("run.json", "units.jsonl is")):
            path = os.path.join(T.run_dir(d, "r"), part)
            with open(path) as f:
                as_it_was = f.read()
            os.remove(path)
            before, s.began[:] = held(d, "r"), []
            # (a decision by hand on a run without run.json is refused in words of its own: no run of this name is here)
            for asked in (dict(only=["M2"]), dict(only=only), dict(only=only, minutes=2)) + ((dict(only=only, again=["M2"], why=WHY),) if part == "targets.json" else ()):
                refused(lambda: T.run("r", ag, d, ds, **asked), f"r: {part} of this run cannot be read", f"it is not there, and {there}", "Nothing was started", "--name")
            assert s.began == [] and held(d, "r") == before, f"{part} not there: a start that is refused begins no session and leaves the run as it was: {s.began}, {held(d, 'r')[0].keys()}"
            with open(path, "w") as f:
                f.write(as_it_was)
        again = T.run("r", ag, d, ds, only=only)
        assert (again["targets"], len(again["starts"])) == (2, 2) and s.began == [], (again["starts"], s.began)
        os.makedirs(os.path.join(T.run_dir(d, "first"), "sessions"))     # a first start that was cut right after it wrote targets.json
        with open(os.path.join(T.run_dir(d, "first"), "targets.json"), "w") as f:
            json.dump({"t001": "M2"}, f)
        first = T.run("first", ag, d, ds, only=only)
        assert (first["targets"], len(first["starts"])) == (2, 1) and sorted(s.began) == only and T.read_json(os.path.join(T.run_dir(d, "first"), "targets.json")) == {"t001": "M2", "t002": "M3"}


def test_a_session_that_its_lines_call_a_second_attempt_is_not_run_a_third_time():
    """Nothing is run a second time, and the book of second attempts (reruns.json) says what was run again. A run made by
    earlier code has no book: its second attempts were sessions of another run, which the `retry` of its lines names;
    and a copy of a run can be without the file. The book alone was asked: where such a session had ended without a
    model at its second attempt too, the rule ran it a third time, and so did a decision by hand."""
    T.needs_scorer()
    d = T.scratch("run_again_no_book")
    ds, ag, only = T.dataset(d), T.agent(d, "model"), ["M1", "M2"]
    rd = T.run_dir(d, "r")
    with stand_ins({"M2": BROKE}) as s:
        T.run("r", ag, d, ds, only=only)                                 # M2: a broken connection, run again by the rule, broken again
        assert sorted(s.began) == ["M1", "M2", "M2"] and [T.units(d, "r")[u].get("retry") for u in ("M1-D1", "M2-D1", "M2-D2")] == [None, "infrastructure", "infrastructure"]
        os.remove(os.path.join(rd, "reruns.json"))
        for retry in ("infrastructure", "retry_r"):                      # the lines as this code writes them; and as earlier code did, where `retry` names the other run
            lines = rows(d, "r")
            with open(os.path.join(rd, "units.jsonl"), "w") as f:
                f.writelines(json.dumps(dict(r, retry=retry) if r.get("retry") else r) + "\n" for r in lines)
            said, s.began[:] = [], []
            T.run("r", ag, d, ds, only=only, say=said.append)
            assert s.began == [] and said == [], f"`retry`: {retry!r}, no book: the rule ran {s.began} once more ({said})"
            T.run("r", ag, d, ds, only=only, again=["M2"], why=WHY, say=said.append)
            assert s.began == [] and said == ["r M2: was run again once already: not a second time"], f"`retry`: {retry!r}, no book: by hand, {s.began} was run once more ({said})"
            assert attempts(d, "r") == {"t001": 1} and not os.path.exists(os.path.join(rd, "reruns.json")), "the one first attempt is kept, and nothing was booked"
        # a copy of such a run without what its sessions left: the lines answer, as they do for a model
        result = os.path.join(rd, "sessions", "t001.trace", "result.json")
        os.rename(result, result + ".away")
        said.clear()
        T.run("r", ag, d, ds, only=only, again=["M2"], why=WHY, say=said.append)
        assert s.began == [] and said == ["r M2: was run again once already: not a second time"], said


def test_a_run_whose_record_names_no_endpoint_is_given_none_by_a_decision_by_hand():
    """A second attempt by hand may go to another endpoint than its run's, and the run's own stays on record as it was.
    A run made by earlier code may name none in its record. There a start with `--again T --env ...` wrote the endpoint
    of its own command down as the run's, for sessions that were made at an endpoint nobody recorded; the rule's second
    attempts at that start went there too, and neither attempt had it on record. Now such a record keeps none, and
    every second attempt of the start has its endpoint in the book and in repairs.jsonl."""
    T.needs_scorer()
    d = T.scratch("run_endpoint_not_on_record")
    ds, ag, only = T.dataset(d), T.agent(d, "model"), ["M1", "M2"]
    record = lambda file="run.json": T.read_json(os.path.join(T.run_dir(d, "r"), file))      # noqa: E731
    made, away = {"DFB_TEST_PLACE": "where it was made"}, {"DFB_TEST_PLACE": "elsewhere"}
    with shell(), stand_ins({"M2": BROKE}) as s:
        T.run("r", ag, d, ds, only=only, rerun="none", env=made)         # M1 ended by its own doing, M2 with a broken connection; the rule was off
        head = record()
        with open(os.path.join(T.run_dir(d, "r"), "run.json"), "w") as f:
            json.dump({k: v for k, v in head.items() if k != "endpoint_env"}, f)      # the record as earlier code left it
        s.went.clear()
        summary = T.run("r", ag, d, ds, only=only, again=["M1"], why=WHY, env=away)   # M1 by hand, elsewhere; the rule runs M2 again at this start
        book = record("reruns.json")
        assert s.went == {"M1": [away], "M2": [away]}, f"no endpoint of the run is known: the rule's attempt goes where the command goes: {s.went}"
        assert "endpoint_env" not in record() and "endpoint_env" not in summary and "endpoint_env" not in record("summary.json"), \
            f"the endpoint of the decision by hand is written down as the run's own: {record().get('endpoint_env')}"
        assert [(book[t]["kind"], book[t].get("endpoint_env")) for t in only] == [("by hand", away), ("infrastructure", away)], f"each attempt has its endpoint in the book: {book}"
        assert rows(d, "r", "repairs.jsonl")[-1]["endpoint_env"] == {"M1": away, "M2": away}
        # the plain command says that it goes on with the run as it is: what the record lacks is taken from it, as before
        T.run("r", ag, d, ds, only=only, env=made)
        assert record()["endpoint_env"] == made


def test_a_second_attempt_at_the_default_endpoint_is_named_in_repairs_too():
    """The line of a pass of second attempts in repairs.jsonl names the endpoint of every attempt that the book has one for.
    A command that names no setting at all goes to the gateway's default endpoint, and the book says so with an empty
    one. The line asked for the endpoint by its truth and left that attempt out: a decision by hand that forgot the
    `--env` of its run went away from the run's endpoint, and the line said nothing of it."""
    T.needs_scorer()
    d = T.scratch("run_endpoint_default")
    ds, ag, only = T.dataset(d), T.agent(d, "model"), ["M1", "M2"]
    made = {"DFB_TEST_PLACE": "where it was made"}
    with shell(), stand_ins({"M2": BROKE}) as s:
        T.run("r", ag, d, ds, only=only, rerun="none", env=made)
        T.run("r", ag, d, ds, only=only, again=["M1"], why=WHY)          # by hand, without the --env of the run; the rule's attempt at this start (M2) goes to the run's own
    book, line = T.read_json(os.path.join(T.run_dir(d, "r"), "reruns.json")), rows(d, "r", "repairs.jsonl")[-1]
    assert s.went["M1"] == [made, {}] and book["M1"]["endpoint_env"] == {}, (s.went, book)
    assert line["targets"] == ["M1", "M2"] and line.get("endpoint_env") == {"M1": {}}, f"M1 went to the default endpoint, away from the run's; of the endpoints the line says: {line.get('endpoint_env')}"
    assert s.went["M2"] == [made, made] and "endpoint_env" not in book["M2"], (s.went, book)


def test_a_session_that_goes_elsewhere_than_its_command_names_says_so():
    """The settings of a command (`--env`, the location of its shell) are the endpoint of the attempts by hand that it
    books. Every other session it begins goes where the record says: a second attempt by the rule to the run's own
    endpoint, an attempt that was booked and cut to the one in the book. The command was not told: `--again T --env
    ...`, cut and given again with another `--env`, began the attempt of T anew at the endpoint in the book, in silence."""
    T.needs_scorer()
    d = T.scratch("run_endpoint_said")
    ds, ag, only = T.dataset(d), T.agent(d, "model"), ["M1", "M2", "M3"]
    a, b, c = ({"DFB_TEST_PLACE": x} for x in "abc")
    of_endpoints = lambda said: [x for x in said if "endpoint" in x]      # noqa: E731
    line = "r {}: its session goes to the endpoint on record for it (DFB_TEST_PLACE={}), which is not the one of this command (DFB_TEST_PLACE=c)"
    with shell(), stand_ins({"M2": BROKE}) as s:
        said = []
        T.run("r", ag, d, ds, only=only, rerun="none", env=a, say=said.append)      # M2 ended with a broken connection, M1 and M3 by their own doing; the rule was off
        assert of_endpoints(said) == [], said
        s.cut.add("M1")
        cut(lambda: T.run("r", ag, d, ds, only=only, rerun="none", again=["M1"], why=WHY, env=b))      # booked at b, and cut as its session began
        T.run("r", ag, d, ds, only=only, rerun="none", again=["M1"], why=WHY, env=c, say=said.append)  # ... and named again, with another --env
        assert s.went["M1"] == [a, b, b] and of_endpoints(said) == [line.format("M1", "b")], (s.went, said)
        # a second attempt by the rule, at a start that books one by hand elsewhere: the rule's goes to the run's own and says so, the one by hand goes with its command
        said.clear()
        T.run("r", ag, d, ds, only=only, again=["M3"], why=WHY, env=c, say=said.append)
        assert (s.went["M2"], s.went["M3"]) == ([a, a], [a, c]) and of_endpoints(said) == [line.format("M2", "a")], (s.went, said)
    assert R._settings({}) == "no setting: the default" and R._settings({"B": "2", "A": "1"}) == "A=1, B=2"


def test_the_rule_can_be_switched_off():
    T.needs_run()
    d = T.scratch("run_again_off")
    ds, ag = T.dataset(d), T.agent(d, "plan", plan={"M1": "safeguard", "M2": "never-began", "M3": "model"})
    said = []
    summary = T.run("off", ag, d, ds, only=["M1", "M2", "M3"], rerun="none", say=said.append)
    assert len(said) == 3 and summary["targets_without_model"] == 2 and "sessions_run_again" not in summary
    assert attempts(d, "off") == {} and not [x for x in SECOND_ATTEMPT_FILES if os.path.exists(os.path.join(T.run_dir(d, "off"), x))]
    assert {r["target"]: r["ending"] for r in rows(d, "off")} == {"M1": "safeguard", "M2": "infrastructure", "M3": "model"}, "how a session ended is recorded all the same"


def test_a_run_interrupted_between_its_two_passes():
    T.needs_run()
    d = T.scratch("run_between")
    ds, ag = T.dataset(d), T.agent(d, "plan", plan={"M1": "model", "M3": "safeguard", "M4": "connection"})
    only = ["M1", "M3", "M4"]

    class Interrupted(Exception):
        pass

    def stop_there(line):
        if "are run again" in line:                                      # the book of second attempts is written, none of them has begun
            raise Interrupted()

    try:
        T.run("r", ag, d, ds, only=only, say=stop_there)
        assert False, "the run was not interrupted where the test meant to"
    except Interrupted:
        pass
    gc.collect()                                                         # (the interrupted run's hold on its directory goes with it)
    rd = T.run_dir(d, "r")
    assert sorted(T.read_json(os.path.join(rd, "reruns.json"))) == ["M3", "M4"] and [r["target"] for r in rows(d, "r")] == ["M1"] and attempts(d, "r") == {}
    assert len(rows(d, "r", "units.before_retry_1.jsonl")) == 3 and not os.path.exists(os.path.join(rd, "summary.json"))

    T.set_plan(ag, {"M3": "model", "M4": "connection"})
    said = []
    summary = T.run("r", ag, d, ds, only=only, say=said.append)
    now = T.units(d, "r")
    assert len(said) == 2 and not [x for x in said if "are run again" in x], f"the two sessions get their second attempt, and that is all: {said}"
    assert attempts(d, "r") == {"t002": 1, "t003": 1} and len(rows(d, "r")) == 3
    assert now["M3-D1"]["model"] and now["M3-D1"]["gdt_ts"] > 0 and not now["M4-D1"]["model"]
    said.clear()
    T.run("r", ag, d, ds, only=only, say=said.append)
    assert said == [] and attempts(d, "r") == {"t002": 1, "t003": 1}, "nothing is run a third time, also not the session that failed twice"
    # the second attempts are on record as second attempts, although another start of the run made them
    assert (now["M3-D1"].get("retry"), now["M4-D1"].get("retry")) == ("safeguard", "infrastructure"), "the lines of the second attempts say that they are second attempts"
    repairs = rows(d, "r", "repairs.jsonl") if os.path.exists(os.path.join(rd, "repairs.jsonl")) else []
    assert len(repairs) == 1 and repairs[0]["targets"] == ["M3", "M4"] and repairs[0]["gdt_ts_before"] == {"M3": [0.0], "M4": [0.0]} and repairs[0]["kept"] == "units.before_retry_1.jsonl"
    assert summary.get("sessions_run_again") == ["M3", "M4"]
    assert sorted(x for x in os.listdir(rd) if x.startswith("units.")) == ["units.before_retry_1.jsonl", "units.jsonl"]


def trace(d, name, lines=(), model=False, events=None):
    """A made-up trace directory: the lines a program printed, whether a version of its model was kept, and (events) the
    timeline its parser made of the lines."""
    t = os.path.join(d, name)
    os.makedirs(os.path.join(t, "models"))
    with open(os.path.join(t, "raw.jsonl"), "w") as f:
        f.writelines(json.dumps(dict(t=1.0, line=x if isinstance(x, str) else json.dumps(x, separators=(",", ":")))) + "\n" for x in lines)
    if events is not None:
        with open(os.path.join(t, "events.jsonl"), "w") as f:
            f.writelines(json.dumps(dict(t=1.0, **e), ensure_ascii=False) + "\n" for e in events)
    if model:
        with open(os.path.join(t, "models", "v001.pdb"), "w") as f:
            f.write(T.pdb("A" * 30))
    return t


def test_what_ended_a_session():
    """The five ways a session can have ended, in the terms of the rule (the published runs' cases, one of each)."""
    d = T.scratch("run_ending")
    claude = lambda text, error=True: {"type": "result", "subtype": "success", "is_error": error, "num_turns": 9, "result": text}      # noqa: E731
    gemini = lambda message: {"type": "result", "status": "error", "error": {"type": "Error", "message": message}, "stats": {"tool_calls": 4}}      # noqa: E731
    fallback_refused = "Google Cloud authentication failed · check access · API Error: 403 this session's gateway serves some-model only"
    cases = [
        ("a model, then a safeguard", True, [claude("API Error: The model's safeguards flagged this message.")], dict(ok=False, final="API Error: The model's safeguards flagged this message."), "model"),
        ("a model, then the filter", True, [], dict(ok=False, blocked="PROHIBITED_CONTENT", final=""), "model"),
        ("a model, then the time limit", True, [], dict(ok=False, stop="time limit", final=""), "model"),
        ("the provider's filter refused the last call", False, [], dict(ok=False, blocked="PROHIBITED_CONTENT", blocked_calls=3, final="", turns=4), "filter"),
        ("a safeguard ended an answer", False, [claude("API Error: The model's safeguards flagged this message.")], dict(ok=False, final="API Error: The model's safeguards flagged this message.", turns=9), "safeguard"),
        ("the program's fallback model was refused by the gateway", False, [claude(fallback_refused)], dict(ok=False, final=fallback_refused, turns=9), "safeguard"),
        ("the gateway refused the program's own call to compress its context", False,
         ["[ChatCompressionService] compressing", gemini('[API Error: Failed to generate content: {"error":{"message":"this session\'s gateway serves some-model only"}}]')],
         dict(ok=False, final="this session's gateway serves some-model only", turns=4), "infrastructure"),
        ("a provider's flag on the account", False, [], dict(ok=False, final="This content was flagged for possible biological risk. If this seems wrong, try rephrasing.", turns=2), "agent"),
        ("the model's own refusal", False, [claude("I can't help with that.", error=False)], dict(ok=True, final="I can't help with that.", turns=1), "agent"),
        ("an empty answer", False, [{"type": "result", "status": "success", "stats": {"tool_calls": 6}}], dict(ok=True, final="", turns=6), "agent"),
        ("the time limit", False, [], dict(ok=False, stop="time limit", final="I am still searching.", turns=80), "agent"),
        ("an answer ended for safety, in the model's words", False, [], dict(ok=False, final="The response was stopped: SAFETY", turns=3), "agent"),
        ("the connection broke and the program gave up (Claude Code)", False, [claude("API Error: Connection error.")], dict(ok=False, final="API Error: Connection error.", turns=30), "infrastructure"),
        ("the connection broke and the program gave up (Claude Code, another wording)", False, [claude("API Error: terminated")], dict(ok=False, final="API Error: terminated", turns=30), "infrastructure"),
        ("the connection broke and the program gave up (Gemini CLI)", False, [gemini("[API Error: exception TypeError: fetch failed sending request]")], dict(ok=False, final="I will now build", turns=55), "infrastructure"),
        ("a socket closed on the program", False, [claude("API Error: socket hang up")], dict(ok=False, final="API Error: socket hang up", turns=5), "infrastructure"),
        ("the program never began", False, [], dict(ok=False, stop="no closing record", final="", turns=0), "infrastructure"),
        ("the program was ended from inside after it had worked", False, [], dict(ok=False, stop="no closing record", final="", turns=111), "agent"),
        ("the answer exceeded the output limit", False, [claude("API Error: Claude's response exceeded the 64000 output token maximum.")], dict(ok=False, final="API Error: Claude's response exceeded the 64000 output token maximum.", turns=9), "agent"),
        ("a request the endpoint called invalid", False, [gemini("[API Error: Request contains an invalid argument.]")], dict(ok=False, final="a plan", turns=6), "agent"),
    ]
    wrong = []
    for k, (what, model, lines, res, want) in enumerate(cases):
        kind, reason = R.ending(trace(d, f"t{k:03d}.trace", lines, model), res)
        if kind != want or (kind in ("infrastructure", "filter", "safeguard") and not reason):      # what is run again says why
            wrong.append(f"{what}: {kind} ({reason!r}), not {want}")
    assert not wrong, "\n".join(wrong)
    assert R.ending(os.path.join(d, "no-such-trace"), dict(ok=False, final="", turns=0))[0] == "infrastructure"


# ------------------------------------------------------------------------------------------------ a program whose records only its own parser reads
def end(ok, final="", **more):
    """An `end` event as a parser gives it for a program's closing record (dfbench/streams.py)."""
    return dict(kind="end", ok=ok, turns=3, cost_usd=None, usage={}, final=final, **more)


TOOL, BACK, SAID = dict(kind="tool", name="shell", input="fold"), dict(kind="result", text="step 1 of 9", error=False), dict(kind="say", text="I go on.")


def test_the_closing_record_of_any_program_is_read_through_its_parser():
    """The rule reads the error with which a session's program closed. For the three programs of the published results it
    is read from their own records. For every other program it is read from the timeline its parser makes: the last
    `end` event, unless the session went on after it (some parsers give one with the counts so far after every call of
    the model: what the agent had said by then is no error of the program)."""
    d = T.scratch("run_closing_record")
    claude = {"type": "result", "subtype": "success", "is_error": True, "num_turns": 9, "result": "API Error: Connection error."}
    network = "I had begun.\n[the program: There was a network issue connecting to the server, please try again.]"
    cases = [
        ("no closing record at all", [], None, None),
        ("a timeline without an `end` event", [], [TOOL, BACK, SAID], None),
        ("closed well", [], [TOOL, BACK, end(True, "The model is in model.pdb.")], ""),
        ("closed with an error", [], [TOOL, BACK, end(False, network)], network),
        ("closed with an error and no words", [], [end(False)], "error"),
        ("a notice of the program after its closing record", [], [TOOL, BACK, end(False, "the endpoint refused: 500"), dict(kind="other", record="[program] exit 3")],
         "the endpoint refused: 500"),
        ("the counts so far after a call of the model, and the session went on: no closing record", [], [SAID, end(False, "I go on."), TOOL, BACK], None),
        ("... and the closing record that follows stands", [], [SAID, end(False, "I go on."), TOOL, BACK, end(True, "Done.")], ""),
        ("one of the three programs: its own record is read, whatever the timeline says", [claude], [end(True, "")], "API Error: Connection error."),
    ]
    wrong = []
    for k, (what, lines, events, want) in enumerate(cases):
        got = R._closing_error(trace(d, f"t{k:03d}.trace", lines, events=events))
        if got != want:
            wrong.append(f"{what}: {got!r}, not {want!r}")
    assert not wrong, "\n".join(wrong)
    # a long timeline whose last line was being written when it is read: the closing record is found all the same
    t = trace(d, "long.trace", events=[SAID] * 3000 + [end(False, "API Error: socket hang up")])
    with open(os.path.join(t, "events.jsonl"), "a") as f:
        f.write('{"t": 2.0, "kind": "oth')
    assert R._closing_error(t) == "API Error: socket hang up"
    # so the rule classes a session of such a program as it classes those of the three: by the words of what failed
    res = dict(ok=False, turns=3, stop="ended")
    kinds = {what: R.ending(trace(d, f"e{k:03d}.trace", events=events), dict(res, final=final))[0]
             for k, (what, events, final) in enumerate((("the connection broke", [TOOL, BACK, end(False, "API Error: Connection error.")], "API Error: Connection error."),
                                                        ("its own error", [TOOL, BACK, end(False, "the model declined")], "the model declined"),
                                                        ("it went on", [end(False, "fetch failed, I try again"), TOOL, BACK], "fetch failed, I try again")))}
    assert kinds == {"the connection broke": "infrastructure", "its own error": "agent", "it went on": "agent"}, kinds


OWN_FORM = r'''#!/usr/bin/python3
"""A made-up agent program whose records have a form of their own: no reader of the benchmark knows them but the parser
beside this file. What it does stands in `what.txt` beside it: `connection` (it gives up with the error of a broken
connection, without a model), `declined` (it ends with an error of its own, without a model), `model`.

    program.py TASK_TEXT
"""
import json
import os
import re
import sys
__SHAPE__

if sys.argv[1:] == ["--version"]:
    print("own-form 1.0")
    sys.exit(0)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "what.txt")) as f:
    what = f.read().strip()
seq = max((x.strip() for x in sys.argv[1].split("\n") if re.fullmatch(r"[A-Z]{10,}", x.strip())), key=len, default="")
print(json.dumps({"step": "call", "command": "python fold.py"}), flush=True)
print(json.dumps({"step": "back", "output": "step 1 of 9"}), flush=True)
if what == "model":
    with open("model.pdb", "w") as f:
        f.write(pdb(seq, int(len(seq) * 0.6)) + "TER\nEND\n")
    print(json.dumps({"step": "closed", "outcome": "DONE", "words": "The model is in model.pdb."}), flush=True)
    sys.exit(0)
print(json.dumps({"step": "closed", "outcome": "FAILED", "words": "API Error: Connection error." if what == "connection" else "I will not fold this."}), flush=True)
sys.exit(3)
'''.replace("__SHAPE__", T.SHAPE)
OWN_PARSER = r'''"""The records of the made-up program beside this file -> events of the benchmark's timeline."""
import json


def events(line):
    try:
        m = json.loads(line)
    except ValueError:
        return []
    if m.get("step") == "call":
        return [dict(kind="tool", name="shell", input=m.get("command"))]
    if m.get("step") == "back":
        return [dict(kind="result", text=m.get("output"), error=False)]
    if m.get("step") == "closed":
        return [dict(kind="end", ok=m.get("outcome") == "DONE", turns=1, cost_usd=0.0, usage={}, final=m.get("words") or "")]
    return []
'''


def does(agent_path, what):
    """What the made-up program with records of its own does from now on (OWN_FORM)."""
    with open(os.path.join(agent_path, "what.txt.new"), "w") as f:
        f.write(what)
    os.replace(os.path.join(agent_path, "what.txt.new"), os.path.join(agent_path, "what.txt"))


def own_form(d, what):
    """A made-up agent program whose records only the parser beside it reads, and its description. -> its path."""
    a = os.path.join(d, "agents", "own-form")
    os.makedirs(a, exist_ok=True)
    for name, text in (("program.py", OWN_FORM), ("parse.py", OWN_PARSER)):
        with open(os.path.join(a, name), "w") as f:
            f.write(text)
    os.chmod(os.path.join(a, "program.py"), 0o755)
    does(a, what)
    with open(os.path.join(a, "agent.json"), "w") as f:
        json.dump(dict(about="A made-up agent program of the tests whose records only its own parser reads. No model of any kind.", program="{AGENT_DIR}/program.py",
                       argv=["{PROGRAM}", "{PROMPT}"], endpoints={"none": {}}, stream="parse.py:events", images="no", program_dirs=["{AGENT_DIR}"]), f, indent=1)
    return a


def test_a_program_with_a_parser_of_its_own_is_run_again_by_the_same_rule():
    T.needs_run()
    d = T.scratch("run_own_form")
    ds, ag = T.dataset(d), own_form(d, "connection")
    said = []

    def say(line):
        said.append(line)
        if "are run again" in line:
            does(ag, "model")

    summary = T.run("r", ag, d, ds, only=["M1"], say=say)
    first, now = T.units(d, "r", "units.before_retry_1.jsonl")["M1-D1"], T.units(d, "r")["M1-D1"]
    assert (first["model"], first["ending"], first["last"], first["turns"]) == (False, "infrastructure", "API Error: Connection error.", 1), first
    assert T.read_json(os.path.join(T.run_dir(d, "r"), "reruns.json"))["M1"]["why"] == "the connection to the model failed"
    assert (now["model"], now["retry"], now["ending"]) == (True, "infrastructure", "model") and now["gdt_ts"] > 0 and summary["sessions_run_again"] == ["M1"], now
    assert attempts(d, "r") == {"t000": 1} and len([x for x in said if "are run again" in x]) == 1
    # an error of the program's own is no failure of the infrastructure: such a session stands as it ended
    does(ag, "declined")
    T.run("s", ag, d, ds, only=["M1"])
    row = T.units(d, "s")["M1-D1"]
    assert (row["model"], row["ending"], row["last"]) == (False, "agent", "I will not fold this.") and "retry" not in row and attempts(d, "s") == {}, row


# ------------------------------------------------------------------------------------------------ interrupted in the middle; one process; one test
def wait_for(condition, seconds, what):
    end = time.time() + seconds
    while time.time() < end:
        if condition():
            return
        time.sleep(0.1)
    assert False, f"waited {seconds} s in vain for {what}"


def stopped_run(d, plan):
    """A run of M1, M2, M3 as another process, stopped with a signal when M1 is scored and the two others are under way.
    Checked on the way: one process makes a run; the stop ends the command and its sessions.
    -> (the command that made it, its agent, when M1's model was written)"""
    ds, ag = T.dataset(d), T.agent(d, "plan", plan=plan)
    runs, rd = os.path.join(d, "runs"), T.run_dir(d, "r")
    command = ("run", "--name", "r", "-a", ag, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--minutes", "30", "--start-gap", "0", "--targets", "M1,M2,M3", "-o", runs)
    p = T.dfb(*command, wait=False)
    pids = []
    try:
        wait_for(lambda: os.path.exists(os.path.join(rd, "units.jsonl")) and all(os.path.exists(os.path.join(rd, "sessions", s, "started.txt")) for s in ("t001", "t002")),
                 900, "the first session to be scored and the two slow ones to be under way (they wait for free session cores of the machine)")
        for s in ("t001", "t002"):
            with open(os.path.join(rd, "sessions", s, "started.txt")) as f:
                pids.append(int(f.read()))
        assert all(T.alive(x) for x in pids)
        # one process makes a run: the same run started a second time meanwhile is refused, and disturbs nothing
        other = T.dfb(*command)
        assert other.returncode != 0 and "another process" in other.stdout + other.stderr, other.stdout + other.stderr
        assert all(T.alive(x) for x in pids) and attempts(d, "r") == {}
        mtime = os.path.getmtime(os.path.join(rd, "sessions", "t000", "model.pdb"))
        os.kill(p.pid, signal.SIGTERM)                                   # the run is stopped (Ctrl-C, the stop of a container)
        out = p.communicate(timeout=60)[0]
        assert p.returncode == 128 + signal.SIGTERM, out
        wait_for(lambda: not any(T.alive(x) for x in pids), 20, "the sessions of the stopped run to end: none may go on without its examiner")
        return command, ag, mtime
    finally:
        if p.poll() is None:
            p.kill()
        for x in pids:
            if T.alive(x):
                os.kill(x, signal.SIGKILL)


def test_a_run_writes_where_it_is_told_and_nowhere_else():
    T.needs_run()
    d = T.scratch("run_elsewhere_only")
    ds, ag, cwd = T.dataset(d), T.agent(d, "model"), os.path.join(d, "here")
    os.makedirs(cwd)
    r = T.dfb("run", "--name", "r", "-a", ag, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--minutes", "1", "--start-gap", "0", "--targets", "M1",
              "-o", os.path.join(d, "runs"), cwd=cwd)
    assert r.returncode == 0 and os.path.isfile(os.path.join(d, "runs", "r", "summary.json")), r.stdout + r.stderr
    assert os.listdir(cwd) == [], f"left in the directory the command was given in: {sorted(os.listdir(cwd))}"


def test_an_interrupted_run_goes_on_where_it_stopped():
    T.needs_run()
    if len(C.SESSION_CORES) < 2:
        T.skip("this machine has one session core: two sessions cannot be under way when the run is stopped")
    d = T.scratch("run_interrupted")
    command, ag, mtime = stopped_run(d, {"M1": "model", "M2": "slow:600", "M3": "working:600"})
    rd = T.run_dir(d, "r")
    time.sleep(1.0)                                                      # (whatever the stopped process still wrote is written by now)
    left = sorted(os.listdir(rd))
    assert [r["target"] for r in rows(d, "r")] == ["M1"], f"only what was scored before the stop is on record: {[(r['target'], r['stop'], r['ending']) for r in rows(d, 'r')]}"
    assert not [x for x in SECOND_ATTEMPT_FILES + ("summary.json",) if x in left] and attempts(d, "r") == {}, f"a stop is no ending of a session, and begins no second attempt: {left}"

    T.set_plan(ag, {"*": "model"})
    again = T.dfb(*command)
    assert again.returncode == 0, again.stdout + again.stderr
    assert sorted(r["unit"] for r in rows(d, "r")) == ["M1-D1", "M2-D1", "M2-D2", "M3-D1"] and all(r["model"] for r in rows(d, "r")), \
        f"every unit once, and the sessions that were under way folded anew: {[(r['unit'], r['model'], r['stop']) for r in rows(d, 'r')]}"
    assert os.path.getmtime(os.path.join(rd, "sessions", "t000", "model.pdb")) == mtime and "r M1:" not in again.stdout, "a target that was scored is not folded again"
    assert attempts(d, "r") == {"t001": 1, "t002": 1}, f"a session that was under way is put aside and begun anew, never continued: {attempts(d, 'r')}"
    assert os.path.exists(os.path.join(rd, "sessions", "t001.attempt1", "started.txt")) and not os.path.exists(os.path.join(rd, "sessions", "t001.attempt1", "model.pdb"))
    assert not os.path.exists(os.path.join(rd, "sessions", "t001", "started.txt")), "the new session has nothing of the old one"
    head, summary = T.read_json(os.path.join(rd, "run.json")), T.read_json(os.path.join(rd, "summary.json"))
    assert (summary["targets"], summary["units"], summary["targets_without_model"]) == (3, 4, 0) and "sessions_run_again" not in summary, "an interruption is no second attempt"
    assert not [x for x in SECOND_ATTEMPT_FILES if os.path.exists(os.path.join(rd, x))] and not [r for r in rows(d, "r") if "retry" in r]
    assert len(head["starts"]) == 2 and head["started"] == head["starts"][0], "both starts are on record"


def test_a_run_started_to_ignore_a_hangup_goes_on_through_one():
    """`nohup dfb run ...`: the command is started with the hangup signal ignored, so that it outlives the connection it
    was started over. The command once put its own handler in that place, and a run under nohup ended, and its sessions
    with it, when the connection dropped. A signal that is ignored when the command starts stays ignored. A run that
    was not started so is stopped by a hangup as by Ctrl-C."""
    T.needs_run()
    d = T.scratch("run_nohup")
    ds, ag, runs = T.dataset(d), T.agent(d, "slow:3"), os.path.join(d, "runs")

    def started(name, ignored):
        """The run as another process, as `nohup` starts a command (ignored) or as a shell does; when its session is under way."""
        cmd = [sys.executable, "-m", "dfbench", "run", "--name", name, "-a", ag, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--minutes", "5",
               "--start-gap", "0", "--targets", "M1", "-o", runs]
        env = dict(os.environ, PYTHONPATH=T.REPO + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""), PYTHONDONTWRITEBYTECODE="1")
        # (as a shell starts a command, the signal has its usual meaning, whatever it is for this process: under `nohup python
        # -m pytest` the command inherited the ignored signal, went on through the hangup as it should, and the test failed)
        p = subprocess.Popen(cmd, cwd=T.base(), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
                             preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN if ignored else signal.SIG_DFL))
        mark = os.path.join(runs, name, "sessions", "t000", "started.txt")
        try:
            wait_for(lambda: os.path.exists(mark) or p.poll() is not None, 900, "the session to be under way (it waits for a free session core of the machine)")
            assert p.poll() is None, p.communicate()[0]
            with open(mark) as f:
                return p, int(f.read())
        except BaseException:
            p.kill()
            raise

    p, session_pid = started("kept", True)
    try:
        os.kill(p.pid, signal.SIGHUP)                                    # the connection drops
        out = p.communicate(timeout=120)[0]
    finally:
        if p.poll() is None:
            p.kill()
    row = T.units(d, "kept")["M1-D1"]
    assert p.returncode == 0 and "stopped" not in out and (row["model"], row["stop"]) == (True, "ended") and attempts(d, "kept") == {}, f"exit {p.returncode}: {out[-600:]}"
    p, session_pid = started("plain", False)
    try:
        os.kill(p.pid, signal.SIGHUP)
        out = p.communicate(timeout=60)[0]
    finally:
        if p.poll() is None:
            p.kill()
    assert p.returncode == 128 + signal.SIGHUP and "stopped: sessions under way were ended" in out, f"exit {p.returncode}: {out[-600:]}"
    wait_for(lambda: not T.alive(session_pid), 20, "the session of the stopped run to end")
    assert not os.path.exists(os.path.join(runs, "plain", "units.jsonl")) and not os.path.exists(os.path.join(runs, "plain", "sessions", "t000.trace", "result.json")), \
        "a session that was cut off is no session that ended"


class Cut(BaseException):
    """What a kill is to a run: nothing of the code under test catches it."""


class scoring_cut:
    """While it holds and is switched on: the run is cut when it comes to score the session of one of these targets. That
    session has ended by then (its result is written); its lines in the run's results are not."""

    def __init__(self, *targets, on=True):
        self.targets, self.on, self.real = set(targets), on, R.score

    def __enter__(self):
        def score(model, rec, out, *more, **kw):
            if self.on and rec["target"] in self.targets:
                raise Cut()
            return self.real(model, rec, out, *more, **kw)
        R.score = score
        return self

    def __exit__(self, *a):
        R.score = self.real


def cut(run):
    try:
        run()
    except Cut:
        gc.collect()                                                     # (the cut run's hold on its directory goes with it)
        return
    assert False, "the run was not cut where the test meant to"


def result_of(d, name, session):
    return T.read_json(os.path.join(T.run_dir(d, name), "sessions", session + ".trace", "result.json"))


STOOD = "[its session had ended before this start of the run: scored as it stands]"


def test_a_session_that_had_ended_when_the_run_was_cut_is_scored_and_not_run_again():
    """A run that is stopped while it scores: the sessions it had not scored yet have ENDED, each with what it delivered.
    Started again, the run scores them as they stand. (They were once put aside and run again, and nothing in the run's
    records said so: the model of another session then stood where a session had delivered its own.) What the rule then
    does with a session that ended without a model is what it does in a run that was never cut."""
    T.needs_run()
    d = T.scratch("run_ended_unscored")
    ds, ag = T.dataset(d), T.agent(d, "plan", plan={"M1": "model", "M2": "model", "M3": "none", "M4": "connection"})
    only = ["M1", "M2", "M3", "M4"]
    with scoring_cut("M2", "M3", "M4"):
        cut(lambda: T.run("r", ag, d, ds, only=only))
    rd = T.run_dir(d, "r")
    assert [r["target"] for r in rows(d, "r")] == ["M1"] and not os.path.exists(os.path.join(rd, "summary.json")), "the run was cut with one target scored"
    ended = {s: result_of(d, "r", s) for s in ("t001", "t002", "t003")}
    assert all("ending" not in r and "attempt" not in r for r in ended.values()) and ended["t001"]["ok"] and not ended["t003"]["ok"], "three sessions had ended and were not scored"
    model = os.path.join(rd, "sessions", "t001", "model.pdb")
    with open(model) as f:
        delivered = (os.path.getmtime(model), f.read())

    T.set_plan(ag, {"*": "model"})                                       # a session that starts now delivers a model: what stands must not be replaced by one
    said = []
    summary = T.run("r", ag, d, ds, only=only, say=said.append)
    now, first = T.units(d, "r"), T.units(d, "r", "units.before_retry_1.jsonl")
    with open(model) as f:
        assert (os.path.getmtime(model), f.read()) == delivered, "the model the session delivered is the model that was scored"
    assert attempts(d, "r") == {"t003": 1}, f"only the session the rule runs again was put aside, once: {attempts(d, 'r')}"
    assert (now["M2-D1"]["model"], now["M2-D1"]["ending"], now["M2-D1"]["turns"]) == (True, "model", 1) and now["M2-D1"]["gdt_ts"] > 0 and "retry" not in now["M2-D1"], now["M2-D1"]
    assert (now["M3-D1"]["model"], now["M3-D1"]["ending"], now["M3-D1"]["gdt_ts"]) == (False, "agent", 0.0) and "retry" not in now["M3-D1"], \
        "a session that ended without a model by the agent's own doing stands as it ended"
    # the session whose connection broke: scored as it ended, then run again by the rule, on record like any other
    assert (first["M4-D1"]["model"], first["M4-D1"]["ending"]) == (False, "infrastructure") and len(first) == 5 and not any("retry" in r for r in first.values())
    assert (now["M4-D1"]["model"], now["M4-D1"]["retry"], now["M4-D1"]["ending"]) == (True, "infrastructure", "model")
    repairs = rows(d, "r", "repairs.jsonl")
    assert len(repairs) == 1 and repairs[0]["targets"] == ["M4"] and repairs[0]["gdt_ts_before"] == {"M4": [0.0]} and summary["sessions_run_again"] == ["M4"]
    assert (result_of(d, "r", "t001")["ending"], result_of(d, "r", "t001")["attempt"], result_of(d, "r", "t003")["attempt"]) == ("model", 1, 2)
    stood = [x for x in said if STOOD in x]
    assert sorted(x.split(":")[0] for x in stood) == ["r M2", "r M3", "r M4"] and len(said) == 5, f"what was scored as it stood is said: {said}"
    assert said.index([x for x in said if "are run again" in x][0]) == 3 and "[run again]" in said[4] and STOOD not in said[4]
    assert (summary["targets"], summary["units"], summary["targets_without_model"]) == (4, 5, 1) and len(T.read_json(os.path.join(rd, "run.json"))["starts"]) == 2
    said.clear()
    T.run("r", ag, d, ds, only=only, say=said.append)
    assert said == [] and attempts(d, "r") == {"t003": 1}, "a third start finds nothing to do"


def test_a_session_that_had_ended_stands_only_with_the_workspace_it_left():
    """What stands is what the session left in its workspace. A copy of a run that has the trace of a session and not its
    workspace cannot score that session as it stands: it is begun anew, like a session that was under way."""
    T.needs_run()
    d = T.scratch("run_ended_no_workspace")
    ds, ag = T.dataset(d), T.agent(d, "model")
    with scoring_cut("M1"):
        cut(lambda: T.run("r", ag, d, ds, only=["M1"]))
    wd = os.path.join(T.run_dir(d, "r"), "sessions", "t000")
    assert R._ended(wd)["ok"] is True and R._ended(wd, booked=True) is None, "it had ended; and were a second attempt booked, it would be the first, which is replaced"
    os.rename(wd, wd + ".elsewhere")
    assert R._ended(wd) is None
    said = []
    T.run("r", ag, d, ds, only=["M1"], say=said.append)
    assert attempts(d, "r") == {"t000": 1} and len(said) == 1 and STOOD not in said[0] and T.units(d, "r")["M1-D1"]["model"], said


def test_a_second_attempt_that_had_ended_when_the_run_was_cut_stands_too():
    """The same in the second pass: a second attempt that had ended, and was not scored when the run was cut, is the second
    attempt. It is scored as it stands, whatever it delivered, and nothing is run a third time."""
    T.needs_run()
    d = T.scratch("run_ended_second_attempt")
    ds, ag = T.dataset(d), T.agent(d, "plan", plan={"M1": "model", "M3": "connection", "M4": "safeguard"})
    only = ["M1", "M3", "M4"]
    with scoring_cut("M3", "M4", on=False) as scoring:
        def second_pass(line):                                           # the second attempts: M3 delivers a model, M4 ends as before; the run is cut
            if "are run again" in line:                                  # when it comes to score them
                T.set_plan(ag, {"M3": "model", "M4": "safeguard"})
                scoring.on = True
        cut(lambda: T.run("r", ag, d, ds, only=only, say=second_pass))
    rd = T.run_dir(d, "r")
    assert [r["target"] for r in rows(d, "r")] == ["M1"] and attempts(d, "r") == {"t002": 1, "t003": 1} and sorted(T.read_json(os.path.join(rd, "reruns.json"))) == ["M3", "M4"]
    assert "attempt" not in result_of(d, "r", "t002") and result_of(d, "r", "t002")["ok"], "the second attempt of M3 has ended with its model, and is not scored"
    assert T.read_json(os.path.join(rd, "sessions", "t002.trace.attempt1", "result.json"))["attempt"] == 1

    T.set_plan(ag, {"*": "none"})                                        # a third session, if one were started, would leave no model
    said = []
    summary = T.run("r", ag, d, ds, only=only, say=said.append)
    now = T.units(d, "r")
    assert attempts(d, "r") == {"t002": 1, "t003": 1}, f"no session was begun a third time: {attempts(d, 'r')}"
    assert (now["M3-D1"]["model"], now["M3-D1"]["retry"], now["M3-D1"]["ending"]) == (True, "infrastructure", "model") and now["M3-D1"]["gdt_ts"] > 0, now["M3-D1"]
    assert (now["M4-D1"]["model"], now["M4-D1"]["retry"], now["M4-D1"]["ending"]) == (False, "safeguard", "safeguard"), "a second attempt that ended as the first stands as it is"
    assert len(said) == 2 and all(STOOD in x and "[run again]" in x for x in said), said
    assert (result_of(d, "r", "t002")["attempt"], result_of(d, "r", "t003")["attempt"]) == (2, 2)
    repairs = rows(d, "r", "repairs.jsonl")
    assert len(repairs) == 1 and repairs[0]["targets"] == ["M3", "M4"] and repairs[0]["gdt_ts_before"] == {"M3": [0.0], "M4": [0.0]} and repairs[0]["gdt_ts_after"]["M3"][0] > 0
    assert summary["sessions_run_again"] == ["M3", "M4"] and summary["targets_without_model"] == 1 and len(rows(d, "r", "units.before_retry_1.jsonl")) == 3
    # the lines of a second attempt that was scored are lost (the results file was cut after it): it is scored again as the second attempt it is
    path = os.path.join(rd, "units.jsonl")
    with open(path) as f:
        kept = [x for x in f if json.loads(x)["target"] != "M3"]
    with open(path, "w") as f:
        f.writelines(kept)
    said.clear()
    T.run("r", ag, d, ds, only=only, say=said.append)
    assert T.units(d, "r")["M3-D1"] == now["M3-D1"] and attempts(d, "r") == {"t002": 1, "t003": 1} and len(rows(d, "r", "repairs.jsonl")) == 1, said
    assert len(said) == 1 and STOOD in said[0]


def test_a_results_file_that_was_cut_short_is_made_whole_from_what_the_sessions_left():
    """units.jsonl as a kill or a full disk leaves it: a last line that breaks off, a target with the lines of only some
    of its units. What was cut is taken out and said, and those targets are scored again; their sessions had ended, and
    none is run again."""
    T.needs_run()
    d = T.scratch("run_units_cut")
    ds, ag = T.dataset(d), T.agent(d, "plan", plan={"M3": "none", "*": "model"})
    only = ["M1", "M2", "M3"]
    T.run("r", ag, d, ds, only=only)
    rd = T.run_dir(d, "r")
    whole = sorted(rows(d, "r"), key=lambda r: r["unit"])
    line = {r["unit"]: json.dumps(r) + "\n" for r in whole}
    with open(os.path.join(rd, "units.jsonl"), "w") as f:
        f.write(line["M1-D1"] + line["M2-D1"] + line["M3-D1"][:len(line["M3-D1"]) // 2])
    os.remove(os.path.join(rd, "summary.json"))
    T.set_plan(ag, {"*": "model"})                                       # a session that starts now would deliver another model
    said = []
    summary = T.run("r", ag, d, ds, only=only, say=said.append)
    assert len(said) == 3 and "units.jsonl was cut short (1 broken line(s); M2 had lines for only some of their units)" in said[0] and "scored again from what their sessions left" in said[0], said
    assert sorted(x.split(":")[0] for x in said[1:]) == ["r M2", "r M3"] and all(STOOD in x for x in said[1:])
    assert attempts(d, "r") == {}, f"no session was run again: {attempts(d, 'r')}"
    assert sorted(rows(d, "r"), key=lambda r: r["unit"]) == whole, "the lines are what they were"
    assert (summary["units"], summary["targets_without_model"]) == (4, 1) and not T.units(d, "r")["M3-D1"]["model"]


def test_a_last_line_that_a_kill_cut_in_half_is_taken_out_of_the_results():
    """The cut line alone. (The test above also leaves a target with the lines of only some of its units, and for those the
    file is written anew whatever is done about the line.) Left in the file, the cut line got the lines of the target that
    is scored again appended to it, and the run ended at its summary with an error of the reader, at every start."""
    T.needs_scorer()
    d = T.scratch("run_units_cut_line")
    ds, ag, only = T.dataset(d), T.agent(d, "model"), ["M1", "M3"]
    with stand_ins() as s:
        T.run("r", ag, d, ds, only=only)
        rd = T.run_dir(d, "r")
        whole = sorted(rows(d, "r"), key=lambda r: r["unit"])
        line = {r["unit"]: json.dumps(r) + "\n" for r in whole}
        with open(os.path.join(rd, "units.jsonl"), "w") as f:
            f.write(line["M1-D1"] + line["M3-D1"][:len(line["M3-D1"]) // 2])
        os.remove(os.path.join(rd, "summary.json"))
        said, s.began[:] = [], []
        summary = T.run("r", ag, d, ds, only=only, say=said.append)
    assert len(said) == 2 and "units.jsonl was cut short (1 broken line(s))" in said[0] and said[1].startswith("r M3:") and STOOD in said[1] and s.began == [], said
    assert summary["units"] == 2 and sorted(rows(d, "r"), key=lambda r: r["unit"]) == whole, "every line once, and as it was"


def test_what_a_run_planned_is_counted_over_every_target_it_was_started_for():
    """run.json: `targets_planned` and `units_planned` say how many targets and units the run was started for, over all its
    starts (targets.json keeps every target ever folded under the name), and the two agree. M2 has two units."""
    T.needs_scorer()
    d = T.scratch("run_planned")
    ds, ag = T.dataset(d), T.agent(d, "model")
    with stand_ins():
        T.run("r", ag, d, ds, only=["M1"])
        T.run("r", ag, d, ds, only=["M2"])                               # the same test on a further target
    head = T.read_json(os.path.join(T.run_dir(d, "r"), "run.json"))
    assert (head["targets_planned"], head["units_planned"]) == (2, 3), f"started for M1, then for M2: {head['targets_planned']} targets and {head['units_planned']} units planned"


def test_the_fallback_model_is_served_in_a_second_attempt_after_a_safeguard_alone():
    """docs/rules.md, the third case: if the run names a fallback model, the gateway serves it in the second attempt of a
    session that a provider's safeguard stopped. A session that is run again for another reason has the model under
    test alone, and so has every first attempt, unless the run says otherwise (--fallback-always)."""
    T.needs_scorer()
    d = T.scratch("run_fallback_second")
    ds, ag = T.dataset(d), T.agent(d, "model")
    with stand_ins({"M1": BROKE, "M2": "API Error: The model's safeguards flagged this message."}) as s:
        T.run("r", ag, d, ds, only=["M1", "M2"], fallback=("model-f",))
        assert s.served == {"M1": [(), ()], "M2": [(), ("model-f",)]}, f"after a broken connection, and after a safeguard's stop: {s.served}"
        assert {t: h["kind"] for t, h in T.read_json(os.path.join(T.run_dir(d, "r"), "reruns.json")).items()} == {"M1": "infrastructure", "M2": "safeguard"}
        s.served.clear()
        T.run("always", ag, d, ds, only=["M1"], fallback=("model-f",), fallback_always=True)
        assert s.served == {"M1": [("model-f",), ("model-f",)]}, s.served


def test_a_name_stands_for_one_test():
    T.needs_run()
    d = T.scratch("run_name")
    ds, ag, other = T.dataset(d), T.agent(d, "model"), T.agent(d, "none")
    T.run("r", ag, d, ds, only=["M1"])
    before = rows(d, "r")
    refused(lambda: T.run("r", ag, d, ds, only=["M2"], minutes=2), "another test", "minutes")
    refused(lambda: T.run("r", other, d, ds, only=["M2"]), "another test", "harness")
    refused(lambda: T.run("r", ag, d, ds, only=["M2"], evaluators=["geometry"]), "another test", "evaluators")
    assert rows(d, "r") == before and T.read_json(os.path.join(T.run_dir(d, "r"), "targets.json")) == {"t000": "M1"}, "a refused start changes nothing"
    summary = T.run("r", ag, d, ds, only=["M2", "M3"])                   # the same test on further targets: they are added
    assert summary["targets"] == 3 and T.read_json(os.path.join(T.run_dir(d, "r"), "targets.json")) == {"t000": "M1", "t001": "M2", "t002": "M3"}
    assert rows(d, "r")[:1] == before


def test_a_run_that_is_continued_keeps_what_each_of_its_starts_was_made_with():
    """The record of a run says at its top what its LAST start was made with. A run that was continued by another version
    of the agent program, by other code, under another rule for second attempts or another limit on a file's size kept
    of its earlier starts only their times."""
    T.needs_run()
    d = T.scratch("run_starts")
    ds, ag, runs = T.dataset(d), T.agent(d, "model"), os.path.join(d, "runs")
    record = lambda name: T.read_json(os.path.join(runs, name, "run.json"))      # noqa: E731
    T.run("r", ag, d, ds, only=["M1"], rerun="none")
    first = record("r")
    made = dict(harness_version="made-up 1.0", harness_md5=first["harness_md5"], code=first["code"], bench_version=first["bench_version"], rerun="none", file_limit=C.FILE_LIMIT,
                isolation="sandbox")
    assert first["start_records"] == [dict(made, t=first["starts"][0])] and list(first["start_records"][0])[0] == "t", first.get("start_records")
    was = (C.FILE_LIMIT, R.code_version, R.agent_version)
    try:                                                                 # the same run continued: another limit, other code, another version of the program, another rule
        C.FILE_LIMIT, R.code_version, R.agent_version = 8_000_000_000, lambda: "other code", lambda *a, **k: "made-up 2.0"
        summary = T.run("r", ag, d, ds, only=["M1", "M2"])
    finally:
        C.FILE_LIMIT, R.code_version, R.agent_version = was
    now = record("r")
    then = dict(made, harness_version="made-up 2.0", code="other code", rerun="paper", file_limit=8_000_000_000)
    assert {k: now[k] for k in then} == then, "the top of the record is the last start's"
    assert now["start_records"] == [dict(made, t=now["starts"][0]), dict(then, t=now["starts"][1])] == summary["start_records"] and now["starts"][0] == first["starts"][0], now["start_records"]
    # a record made before runs kept this: of its last start it knows what stands at its top, of the starts before only the time
    with open(os.path.join(runs, "r", "run.json"), "w") as f:
        json.dump({k: v for k, v in now.items() if k != "start_records"}, f)
    T.run("r", ag, d, ds, only=["M1", "M2", "M3"], rerun="none")
    later = record("r")
    assert later["start_records"] == [dict(t=now["starts"][0]), dict(then, t=now["starts"][1]), dict(made, t=later["starts"][2])] and len(later["starts"]) == 3, later["start_records"]
    assert R.starts_of(dict(started=5.0, rerun="paper")) == [dict(t=5.0, rerun="paper")] and R.starts_of({}) == []
    assert R.starts_of(dict(starts=[1.0, 2.0, 3.0], start_records=[dict(t=3.0, code="c"), dict(t=1.0, code="a")])) == [dict(t=1.0, code="a"), dict(t=2.0), dict(t=3.0, code="c")], \
        "a record that other code put together: what is known of a start, by its time"
    # the parts of a run put together: every start of every part, with its part
    T.run("other", ag, d, ds, only=["M4"], rerun="none")
    R.merge("whole", ["r", "other"], runs)
    whole, other = record("whole"), record("other")
    assert whole["start_records"] == [dict(x, part="r", endpoint_env=later["endpoint_env"]) for x in later["start_records"]] \
        + [dict(other["start_records"][0], part="other", endpoint_env=other["endpoint_env"])], whole["start_records"]      # (the endpoint of a part: test_the_whole_of_parts_...)
    assert [x["t"] for x in whole["start_records"]] == whole["starts"] == sorted(later["starts"] + other["starts"])


def test_a_run_keeps_the_checksum_of_its_agents_description_for_every_start():
    """Two descriptions of one agent program can report one version of it (another argument, other settings files), and a
    run that was continued with another description kept only the last one (`harness_file`): nothing said that its
    sessions were started in two ways, and the tables could not name a row whose runs differ in it. The record keeps a
    checksum of the description for every start (`harness_md5`). The words for readers (`about`) are no part of it,
    and it is no part of the test: the same run goes on with another description, and says so."""
    one = dict(about="words", program="{AGENT_DIR}/program.py", argv=["{PROGRAM}", "{PROMPT}"], env={"A": "1"}, endpoints={"vertex": {"about": "more words", "env": {"B": "2"}}},
               files={"{PRIVATE}/settings.json": {"tools": ["x"], "about": "a key of this name in a settings file is the program's to read"}})
    same = dict(reversed(list(dict(one, about="other words", endpoints={"vertex": {"env": {"B": "2"}, "about": "none"}}).items())))
    assert R.description_md5(one) == R.description_md5(same) and re.fullmatch(r"[0-9a-f]{32}", R.description_md5(one)), "other words for readers, the keys in another order"
    others = [dict(one, argv=one["argv"] + ["--more"]), dict(one, env={"A": "2"}), dict(one, endpoints={"vertex": {"about": "more words", "env": {"B": "3"}}}),
              dict(one, files={"{PRIVATE}/settings.json": {"tools": ["y"], "about": one["files"]["{PRIVATE}/settings.json"]["about"]}}), dict(one, program="{AGENT_DIR}/other.py"),
              dict(one, files={"{PRIVATE}/settings.json": {"tools": ["x"], "about": "another value of that key"}})]
    assert len({R.description_md5(x) for x in [one] + others}) == 7, \
        "another argument, another environment, another endpoint, another settings file, another program, another value under `about` in a settings file"
    assert one["about"] == "words" and json.dumps(one).count("about") == 3, "the checksum takes nothing out of the description it is given"
    assert "harness_md5" in R.PER_START
    T.needs_run()
    d = T.scratch("run_description")
    ds, ag, runs = T.dataset(d), T.agent(d, "model"), os.path.join(d, "runs")
    record = lambda: T.read_json(os.path.join(runs, "r", "run.json"))                 # noqa: E731
    described = lambda: T.read_json(os.path.join(ag, "agent.json"))                   # noqa: E731

    def describe(**more):
        new = dict(described(), **more)
        with open(os.path.join(ag, "agent.json"), "w") as f:
            json.dump(new, f, indent=1)

    T.run("r", ag, d, ds, only=["M1"], rerun="none")
    first = record()
    assert first["harness_md5"] == R.description_md5(first["harness_file"]) == first["start_records"][0]["harness_md5"], first.get("harness_md5")
    describe(about="The same program, described in other words.")                    # other words: the same checksum at the next start
    T.run("r", ag, d, ds, only=["M1", "M2"], rerun="none")
    assert [x["harness_md5"] for x in record()["start_records"]] == [first["harness_md5"]] * 2 and record()["harness_file"]["about"].startswith("The same program")
    describe(pass_env=["DFB_TEST_WAIT", "DFB_TEST_MORE"])                            # another environment for the sessions: the run goes on, and the record says it
    summary = T.run("r", ag, d, ds, rerun="none")
    now = record()
    assert now["harness_md5"] != first["harness_md5"] and [x["harness_md5"] for x in now["start_records"]] == [first["harness_md5"]] * 2 + [now["harness_md5"]], now["start_records"]
    assert summary["harness_md5"] == now["harness_md5"] and "harness_file" not in summary and summary["targets"] == 6, "the same test: every target once, in one run"
    # the tables read it: the row of a run that was started with more than one description says so (dfbench/report/board.py)
    from dfbench.report import board, render
    (b,), _ = board.build([runs])
    assert [r["descriptions"] for r in b["rows"]] == [sorted({first["harness_md5"][:8], now["harness_md5"][:8]})], [r.get("descriptions") for r in b["rows"]]
    assert "were made with more than one description of the agent program (the checksum `harness_md5` of each start)" in " ".join(render.text([b]).split()), render.text([b])


# ------------------------------------------------------------------------------------------------ parts of a run
def comparable(row):
    """What must be equal between a target folded in one run and the same target folded in a part of it (not the time it took)."""
    return {k: v for k, v in row.items() if k not in ("minutes",)}


def test_the_parts_of_a_run_equal_the_whole():
    T.needs_run()
    d = T.scratch("run_parts")
    ds, ag = T.dataset(d), T.agent(d, "plan", plan={"M2": "none", "M5": "partial", "*": "model"})
    for n in (2, 3):
        parts = [[r["target"] for _, r in R.plan(ag, "none", dataset=ds, setting="closed-book", evaluators=[], shard=(i, n))["records"]] for i in range(1, n + 1)]
        assert sorted(t for p in parts for t in p) == [f"M{k}" for k in range(1, 7)] and max(map(len, parts)) - min(map(len, parts)) <= 1, f"{n} parts hold every target once and are alike in size: {parts}"
    assert parts[0] == ["M1", "M4"], "part i of n is every n-th target"
    whole = T.run("whole", ag, d, ds, rerun="none")
    T.run("part1", ag, d, ds, shard=(1, 2), rerun="none")
    T.run("part2", ag, d, ds, shard=(2, 2), rerun="none")
    assert T.read_json(os.path.join(T.run_dir(d, "part2"), "targets.json")) == {"t001": "M2", "t003": "M4", "t005": "M6"}, "a target has the same number in a part as in the whole"
    assert T.read_json(os.path.join(T.run_dir(d, "part1"), "run.json"))["shard"] == [1, 2]
    merged = R.merge("merged", ["part1", "part2"], os.path.join(d, "runs"))
    md = T.run_dir(d, "merged")
    assert {u: comparable(r) for u, r in T.units(d, "merged").items()} == {u: comparable(r) for u, r in T.units(d, "whole").items()}, "the lines of the parts are the lines of the whole"
    assert len(rows(d, "merged")) == 7 and T.read_json(os.path.join(md, "targets.json")) == T.read_json(os.path.join(T.run_dir(d, "whole"), "targets.json"))
    scores = ("targets", "units", "gdt_ts_mean", "gdt_ts_median", "tm_mean", "tm_median", "lddt_mean", "targets_without_model", "all_atom_models", "cost_usd")
    assert {k: merged[k] for k in scores} == {k: whole[k] for k in scores} and merged == T.read_json(os.path.join(md, "summary.json"))
    head = T.read_json(os.path.join(md, "run.json"))
    assert head["name"] == "merged" and head["parts"] == ["part1", "part2"] and head["shard"] is None and head["prompt_md5"] == whole["prompt_md5"]
    for s in ("t000", "t001", "t005"):                                   # the sessions of the parts are reached through the whole, not copied
        link = os.path.join(md, "sessions", s + ".trace")
        assert os.path.islink(link) and os.path.isfile(os.path.join(link, "result.json")) and os.path.realpath(link).startswith(os.path.realpath(os.path.join(d, "runs", "part")))
    again = R.rescore("merged", os.path.join(d, "runs"))
    assert again["largest_gdt_ts_difference"] == 0 and again["units"] == 7, "a merged run can be scored again through its links"

    refused(lambda: R.merge("merged", ["part1", "part2"], os.path.join(d, "runs")), "exists")
    refused(lambda: R.merge("twice", ["part1", "part1"], os.path.join(d, "runs")), "more than one part")
    refused(lambda: R.merge("overlap", ["whole", "part2"], os.path.join(d, "runs")), "more than one part")
    T.run("longer", ag, d, ds, only=["M1"], minutes=2, rerun="none")
    refused(lambda: R.merge("mixed", ["part2", "longer"], os.path.join(d, "runs")), "not the same test", "minutes")
    assert not os.path.exists(os.path.join(d, "runs", "mixed"))
    T.run("by_targets_a", ag, d, ds, only=["M1", "M2", "M3"], rerun="none")
    T.run("by_targets_b", ag, d, ds, only=["M4", "M5", "M6"], rerun="none")
    by_targets = R.merge("by_targets", ["by_targets_a", "by_targets_b"], os.path.join(d, "runs"))
    assert {k: by_targets[k] for k in scores} == {k: whole[k] for k in scores}, "parts made with --targets are parts too"


def two_parts(d):
    ds, ag = T.dataset(d), T.agent(d, "model")
    T.run("a", ag, d, ds, only=["M1", "M2"], rerun="none")
    T.run("b", ag, d, ds, only=["M2", "M3"], rerun="none")
    T.run("c", ag, d, ds, only=["M3", "M4"], rerun="none")
    return os.path.join(d, "runs")


def test_a_merge_that_is_refused_leaves_nothing_behind():
    T.needs_run()
    runs = two_parts(T.scratch("run_merge_refused"))
    refused(lambda: R.merge("whole", ["a", "b"], runs), "more than one part")
    assert not os.path.exists(os.path.join(runs, "whole", "units.jsonl")), f"the refused merge left {sorted(os.listdir(os.path.join(runs, 'whole')))} behind"


def test_a_merged_run_records_what_the_whole_planned():
    T.needs_run()
    runs = two_parts(T.scratch("run_merge_planned"))
    R.merge("whole", ["a", "c"], runs)
    head = T.read_json(os.path.join(runs, "whole", "run.json"))
    planned = lambda h: (h.get("targets_planned"), h.get("units_planned"))      # noqa: E731
    assert planned(head) == (4, 5), f"planned: {head.get('targets_planned')} targets, {head.get('units_planned')} units; there are 4 and 5"
    assert [planned(T.read_json(os.path.join(runs, x, "run.json"))) for x in ("a", "c")] == [(2, 3), (2, 2)], "every part records what it planned itself"


def test_a_merged_run_that_is_started_again_stays_the_whole_of_its_parts():
    """A run that was put together from parts records them (`parts`). Started again under its own name, to run one of
    its sessions again by hand, it once lost that record (a run's record is written anew at every start), and the tables
    then took the whole and its parts for two runs."""
    T.needs_run()
    d = T.scratch("run_merged_again")
    ds, ag, runs = T.dataset(d), T.agent(d, "plan", plan={"M2": "none", "*": "model"}), os.path.join(d, "runs")
    for i in (1, 2):
        T.run(f"part{i}", ag, d, ds, shard=(i, 2), rerun="none")
    R.merge("whole", ["part1", "part2"], runs)
    head = T.read_json(os.path.join(runs, "whole", "run.json"))
    T.set_plan(ag, {"*": "model"})
    summary = T.run("whole", ag, d, ds, rerun="none", again=["M2"], why="the endpoint left calls unanswered")
    now = T.read_json(os.path.join(runs, "whole", "run.json"))
    assert now["parts"] == head["parts"] == summary["parts"] == ["part1", "part2"], f"what the run was put together from stays on record: {now.get('parts')}"
    assert now["started"] == head["started"] and len(now["starts"]) == len(head["starts"]) + 1 and now["shard"] is None
    assert now["start_records"][:-1] == head["start_records"] and [x.get("part") for x in now["start_records"]] == ["part1", "part2", None] and now["start_records"][-1]["t"] == now["starts"][-1], \
        "what each start was made with stays too: those of the parts, and the one of the whole"
    assert T.units(d, "whole")["M2-D1"]["retry"] == "by hand" and T.units(d, "whole")["M2-D1"]["model"] and not T.units(d, "part2")["M2-D1"]["model"], "the part is as it was"
    sessions = os.path.join(runs, "whole", "sessions")
    assert os.path.islink(os.path.join(sessions, "t001.trace.attempt1")) and os.path.isdir(os.path.join(sessions, "t001.trace")) and not os.path.islink(os.path.join(sessions, "t001.trace")), \
        "the first attempt stays in its part, reached through the whole; the second attempt is the whole's own"
    assert "parts" not in T.read_json(os.path.join(runs, "part1", "run.json")), "a run that was never put together has no such record"


def test_a_part_without_its_summary_is_not_merged():
    """A part whose every target has its lines and that has no summary: its last start did not end (second attempts may be
    under way). The test below also takes the lines of a target out, and that alone refuses the part."""
    T.needs_scorer()
    d = T.scratch("run_merge_no_summary")
    ds, ag, runs = T.dataset(d), T.agent(d, "model"), os.path.join(d, "runs")
    with stand_ins():
        T.run("a", ag, d, ds, only=["M1", "M2"])
        T.run("c", ag, d, ds, only=["M3", "M4"])
    os.remove(os.path.join(runs, "c", "summary.json"))
    refused(lambda: R.merge("whole", ["a", "c"], runs), "the part c is not finished", "no summary.json")
    assert not os.path.exists(os.path.join(runs, "whole"))


def test_a_part_that_is_not_finished_is_not_merged():
    T.needs_run()
    runs = two_parts(T.scratch("run_merge_unfinished"))
    os.remove(os.path.join(runs, "c", "summary.json"))                    # the part c as an interruption would have left it: M4 not yet scored
    with open(os.path.join(runs, "c", "units.jsonl")) as f:
        kept = [x for x in f if json.loads(x)["target"] != "M4"]
    with open(os.path.join(runs, "c", "units.jsonl"), "w") as f:
        f.writelines(kept)
    refused(lambda: R.merge("whole", ["a", "c"], runs), "c")


def test_a_run_without_a_record_of_its_dataset_belongs_to_the_one_that_has_its_targets():
    """A run made before runs recorded their dataset names it as `target_set`, or not at all: then it belongs to the one
    dataset that has all its targets (docs/results.md). Putting parts together and scoring again once took the
    benchmark's default dataset for such a run, whatever its targets were."""
    from dfbench import datasets
    assert R.dataset_of(dict(dataset="a", target_set="b")) == "a" and R.dataset_of(dict(target_set="b"), ["T1201"]) == "b"
    for name in datasets.names():
        targets = [r["target"] for r in datasets.load(name)]
        assert R.dataset_of({}, targets[:3]) == name and R.dataset_of({}, set(targets)) == name, name
    assert R.dataset_of({}, ["no-such-target"]) == C.DATASET and R.dataset_of({}) == C.DATASET, "what no dataset holds: the default one, as before"
    other = [n for n in datasets.names() if n != C.DATASET]
    assert other, "the benchmark comes with a dataset besides the one a run takes when it names none"
    # two parts of a run on targets of a dataset that is not the default one, with no record of it: the whole plans that dataset's units
    recs = datasets.load(other[0])[:4]
    d = T.scratch("run_dataset_of")
    runs = os.path.join(d, "runs")
    for name, mine in (("a", recs[:2]), ("b", recs[2:])):
        os.makedirs(os.path.join(runs, name, "sessions"))
        files = {"run.json": dict(name=name, harness="agent-a", model="model-a", minutes=60.0, started=2000000000.0, starts=[2000000000.0]),
                 "targets.json": {f"t{k:03d}": r["target"] for k, r in enumerate(mine)}, "summary.json": {}}
        for file, content in files.items():
            with open(os.path.join(runs, name, file), "w") as f:
                json.dump(content, f)
        with open(os.path.join(runs, name, "units.jsonl"), "w") as f:
            f.writelines(json.dumps(dict(unit=u["unit"], target=r["target"], gdt_ts=50.0, tm=0.5, model=True, minutes=30.0, cost_usd=1.0)) + "\n" for r in mine for u in r["units"])
    R.merge("whole", ["a", "b"], runs)
    head = T.read_json(os.path.join(runs, "whole", "run.json"))
    assert (head["targets_planned"], head["units_planned"]) == (4, sum(len(r["units"]) for r in recs)), (head["targets_planned"], head["units_planned"])


def test_scoring_a_run_again_gives_what_it_recorded():
    T.needs_run()
    d = T.scratch("run_rescore")
    ds, ag = T.dataset(d), T.agent(d, "plan", plan={"M2": "none", "*": "model"})
    T.run("r", ag, d, ds, rerun="none")
    rd = T.run_dir(d, "r")
    with open(os.path.join(rd, "units.jsonl")) as f:
        before = f.read()
    out = R.rescore("r", os.path.join(d, "runs"))
    assert out["largest_gdt_ts_difference"] == 0 and out["units"] == 7 and out["run"] == "r"
    with open(os.path.join(rd, "units.jsonl")) as f:
        assert f.read() == before, "scoring again leaves the run's own results alone"
    again = {r["unit"]: r for r in rows(d, "r", "units_rescored.jsonl")}
    first = T.units(d, "r")
    assert sorted(again) == sorted(first)
    for u, r in again.items():
        assert (r["gdt_ts"], r["tm"], r["gdt_ha"], r["lddt"], r["lddt_ca"], r["gdt_ts_recorded"]) == (first[u]["gdt_ts"], first[u]["tm"], first[u]["gdt_ha"], first[u]["lddt"], first[u]["lddt_ca"], first[u]["gdt_ts"]), u
    assert again["M2-D1"]["gdt_ts"] == 0.0 and not again["M2-D1"]["model"], "a target without a model stays at zero"
    by_path = R.rescore(rd)
    assert by_path["largest_gdt_ts_difference"] == 0, "a run may be named by its directory"


# ------------------------------------------------------------------------------------------------ the limits of a session
class WithoutTheGrace:
    """Stands where session.py finds `threading`: a session is ended when its minutes are over instead of three minutes
    later. Those three minutes are a fixed wait; nothing else is changed."""

    def __getattr__(self, name):
        return getattr(threading, name)

    @staticmethod
    def Timer(seconds, function):
        return threading.Timer(max(0.0, seconds - 180), function)


class grace_left_out:
    def __enter__(self):
        if os.environ.get("DFB_SLOW") != "1":
            session.threading = WithoutTheGrace()

    def __exit__(self, *a):
        session.threading = threading


def run_that_never_ends(d, what, wait=40):
    """A run of one session that never ends by itself and has three seconds of time. -> (lines said, which of the processes
    it started are still there, the minutes the session took: None if the run had not ended `wait` seconds after the
    session's time was over and the test had to end a process to free it)."""
    ds, ag = T.dataset(d), T.agent(d, what)
    said, pids = [], {}
    rd = T.run_dir(d, "r")
    record = os.path.join(rd, "sessions", "t000", "processes.json")

    def go():
        with grace_left_out():
            T.run("r", ag, d, ds, only=["M1"], minutes=0.05, say=said.append)

    t = threading.Thread(target=go)
    t.start()
    try:
        def begun():
            try:
                pids.update(T.read_json(record))
            except (OSError, ValueError):                                # not there yet, or not written to its end
                return False
            return True

        wait_for(begun, 900, "the session to begin (it waits for a free session core of the machine)")
        t.join(3 + wait + (180 if os.environ.get("DFB_SLOW") == "1" else 0))
        ended = not t.is_alive()
        if not ended:                                                    # the run does not end: free it, so that the test can say so
            for x in pids.values():
                if T.alive(x):
                    os.kill(x, signal.SIGKILL)
            t.join(60)
        time.sleep(0.5)
        took = T.read_json(os.path.join(rd, "sessions", "t000.trace", "result.json"))["minutes"] if ended else None
        return said, {k: T.alive(v) for k, v in pids.items()}, took
    finally:
        for x in pids.values():
            if T.alive(x):
                os.kill(x, signal.SIGKILL)


def test_the_time_limit_ends_a_session_and_what_it_started():
    T.needs_run()
    d = T.scratch("run_time_limit")
    said, alive, took = run_that_never_ends(d, "forever")
    assert took is not None and took <= (3.3 if os.environ.get("DFB_SLOW") == "1" else 0.3), f"a session of 3 seconds took {took} minutes to be ended"
    assert alive == {"program": False, "child": False}, f"the program and the process it started are gone: {alive}"
    rd = T.run_dir(d, "r")
    res = T.read_json(os.path.join(rd, "sessions", "t000.trace", "result.json"))
    assert (res["stop"], res["ok"], res["exit_code"], res["final"]) == ("time limit", False, -signal.SIGKILL, "I wait."), res
    row = rows(d, "r")[0]
    assert (row["stop"], row["model"], row["gdt_ts"], row["ending"], row["last"]) == ("time limit", False, 0.0, "agent", "I wait.") and "retry" not in row
    assert len(said) == 1 and attempts(d, "r") == {} and not os.path.exists(os.path.join(rd, "reruns.json")), "a session that ran out of time is not run again"
    assert T.read_json(os.path.join(rd, "summary.json"))["targets_without_model"] == 1


def test_the_time_limit_ends_processes_in_a_group_of_their_own():
    T.needs_run()
    d = T.scratch("run_time_limit_own_group")
    said, alive, took = run_that_never_ends(d, "forever-own-group", wait=15)
    assert took is not None and not alive["program"] and not alive["child"]
    assert not alive["own_group"], "a process the session started in a process group of its own is still running after the session was ended"


def test_a_process_that_keeps_the_output_open_does_not_hold_the_run():
    T.needs_run()
    d = T.scratch("run_time_limit_output")
    said, alive, took = run_that_never_ends(d, "forever-holds-output", wait=15)
    assert took is not None, "the run had not ended 12 seconds after its session's time was over; it ended when the test ended the process that held the session's output"
    assert not alive["own_group"]


def test_no_file_of_a_session_exceeds_the_limit():
    T.needs_run()
    d = T.scratch("run_file_limit")
    limit, usual = 1_000_000, C.FILE_LIMIT
    ds, ag = T.dataset(d), T.agent(d, f"big-file:{limit}")
    C.FILE_LIMIT = limit                                                 # (the published runs: 500 MB; the test does not write that much)
    try:
        summary = T.run("r", ag, d, ds, only=["M1"])
    finally:
        C.FILE_LIMIT = usual
    wd = os.path.join(T.run_dir(d, "r"), "sessions", "t000")
    seen = T.read_json(os.path.join(wd, "big.json"))
    assert os.path.getsize(os.path.join(wd, "big.bin")) == seen["size"] <= limit, f"the file stopped growing at the limit: {seen}"
    assert "File too large" in seen["error"], f"the session sees the error at once and can go on: {seen}"
    assert summary["targets_without_model"] == 0 and summary["file_limit"] == limit and rows(d, "r")[0]["gdt_ts"] > 0, "the session went on and delivered its model; the run records its limit"


def big(path, megabytes):
    with open(path, "wb") as f:
        f.write(b"x" * int(megabytes * 1e6))


def test_large_files_of_a_workspace_are_removed_after_its_session_and_nothing_else():
    """`--prune-mb N`: after a session is scored, the files of its workspace that are larger than N megabytes are removed
    (databases a search program built, trajectories), and listed in the trace. The model stays whatever its size, what
    is smaller stays, and the data a session was given, which it reaches through links, is never touched."""
    d = T.scratch("run_prune")
    wd, tr, data = os.path.join(d, "t000"), os.path.join(d, "t000.trace"), os.path.join(d, "data")
    for x in (wd, tr, data, os.path.join(wd, "sub")):
        os.makedirs(x)
    big(os.path.join(data, "db.ffdata"), 3)                              # the data: reached through links only
    os.symlink(data, os.path.join(wd, "seqdb"))
    os.symlink(os.path.join(data, "db.ffdata"), os.path.join(wd, "db_link"))
    big(os.path.join(wd, "model.pdb"), 3)
    big(os.path.join(wd, "sub", "trajectory.dcd"), 3)
    big(os.path.join(wd, "search.tmp"), 2.5)
    big(os.path.join(wd, "notes.md"), 0.1)
    big(os.path.join(wd, "sub", "fold.py"), 1.9)
    gone = R.prune(wd, tr, 2)
    assert sorted(g["file"] for g in gone) == ["search.tmp", os.path.join("sub", "trajectory.dcd")] and sorted(g["bytes"] for g in gone) == [2_500_000, 3_000_000], gone
    assert sorted(os.listdir(wd)) == ["db_link", "model.pdb", "notes.md", "seqdb", "sub"] and os.listdir(os.path.join(wd, "sub")) == ["fold.py"]
    assert os.path.getsize(os.path.join(data, "db.ffdata")) == 3_000_000 and os.path.getsize(os.path.join(wd, "model.pdb")) == 3_000_000, "what a link leads to, and the model, are not touched"
    note = T.read_json(os.path.join(tr, "pruned.json"))
    assert (note["larger_than_megabytes"], note["bytes"]) == (2, 5_500_000) and sorted(x["file"] for x in note["removed"]) == sorted(g["file"] for g in gone), note
    assert R.prune(wd, tr, 2) == [] and T.read_json(os.path.join(tr, "pruned.json")) == note, "a second call removes nothing and leaves the note as it is"
    assert R.prune(wd, os.path.join(d, "no-trace"), 5) == [], "nothing is large enough: nothing is removed, and no note is written"


def test_a_run_removes_the_large_files_of_a_session_when_it_is_scored():
    T.needs_run()
    d = T.scratch("run_prune_in_a_run")
    ds, ag = T.dataset(d), T.agent(d, "big-file:600000")                 # (writes a file of 1.2 MB, then its model)
    summary = T.run("r", ag, d, ds, only=["M1"], prune_mb=1)
    wd = os.path.join(T.run_dir(d, "r"), "sessions", "t000")
    assert sorted(os.listdir(wd)) == ["big.json", "model.pdb", "view"] and T.read_json(os.path.join(wd, "big.json"))["size"] > 1_000_000, sorted(os.listdir(wd))
    note = T.read_json(wd + ".trace/pruned.json")
    assert [x["file"] for x in note["removed"]] == ["big.bin"] and note["bytes"] == T.read_json(os.path.join(wd, "big.json"))["size"] and note["larger_than_megabytes"] == 1
    row = rows(d, "r")[0]
    assert row["model"] and row["gdt_ts"] > 0 and "after_session_errors" not in row and summary["targets_without_model"] == 0
    T.run("kept", ag, d, ds, only=["M1"])                                # without the option everything stays
    assert "big.bin" in os.listdir(os.path.join(T.run_dir(d, "kept"), "sessions", "t000")) and not os.path.exists(os.path.join(T.run_dir(d, "kept"), "sessions", "t000.trace", "pruned.json"))


def test_a_model_that_is_not_at_the_top_of_the_workspace_is_no_model():
    T.needs_run()
    d = T.scratch("run_elsewhere")
    ds, ag = T.dataset(d), T.agent(d, "elsewhere")
    summary = T.run("r", ag, d, ds, only=["M1"])
    wd = os.path.join(T.run_dir(d, "r"), "sessions", "t000")
    assert os.path.isfile(os.path.join(wd, "work", "model.pdb")) and os.path.islink(os.path.join(wd, "model.pdb"))
    row = rows(d, "r")[0]
    assert (row["model"], row["gdt_ts"], row["versions"], row["ending"]) == (False, 0.0, 0, "agent") and "retry" not in row and summary["targets_without_model"] == 1, \
        "a model in a subdirectory, or a link at the top, is not a model, and such a session is not run again"
    assert not os.path.exists(wd + ".scored.pdb") and attempts(d, "r") == {}


def test_a_damaged_record_ends_rescore_and_merge_with_a_sentence():
    """`dfb rescore` and `dfb merge` only read a run. Its run.json, its targets.json and its lines were read as they came:
    one that is half written, too deep to read, of another kind, not there or no file ended both commands with a Python
    error, where `dfb run`, `dfb show`, `dfb replay` and `dfb publish` say a sentence. So did a last line of units.jsonl
    that a kill had cut in half, which the next start of its run takes out, a line without its scores, and a line of a
    target that has no session. Each is said in a sentence that names the file, and nothing is written: no
    units_rescored.jsonl (an empty units.jsonl gave an empty one), no whole. And the book of second attempts of a part
    that could not be read was passed over: the whole had none of that part's. (Sessions stood in for: they leave no
    model, and a run without models is scored again as zeros.)"""
    T.needs_scorer()
    d = T.scratch("run_readers_damaged")
    ds, ag, runs = T.dataset(d, n=4), T.agent(d, "model"), os.path.join(d, "runs")
    with stand_ins():
        T.run("a", ag, d, ds, only=["M1", "M2"])
        T.run("b", ag, d, ds, only=["M3", "M4"])
    whole = {}
    for name in ("run.json", "targets.json", "units.jsonl"):
        with open(os.path.join(runs, "a", name)) as f:
            whole[name] = f.read()
    head, line = json.loads(whole["run.json"]), json.loads(whole["units.jsonl"].splitlines()[-1])
    more = lambda x: whole["units.jsonl"] + (x if isinstance(x, str) else json.dumps(x)) + "\n"      # noqa: E731   (the lines of the run, and one more)
    both, rescore, merge = ("rescore", "merge"), ("rescore",), ("merge",)
    damage = {"run.json": [("half written", whole["run.json"][:25], "run.json cannot be read (JSONDecodeError)", both), ("too deep to read", DEEP, "run.json cannot be read (RecursionError)", both),
                           ("of another kind", "[]", "run.json holds no record", both), ("not there", None, "not a run (no run.json)", both),
                           ("a directory", os.mkdir, "run.json cannot be read (IsADirectoryError)", both),
                           ("with a dataset that is no name", json.dumps(dict(head, dataset=[ds])), "run.json names no dataset", both),
                           ("without the name of its run", json.dumps({k: v for k, v in head.items() if k != "name"}), "run.json does not name its run", merge)],
              "targets.json": [("half written", whole["targets.json"][:10], "targets.json cannot be read", both), ("too deep to read", DEEP, "targets.json cannot be read", both),
                               ("of another kind", "null", "targets.json holds no record", both), ("not there", None, "not a run (no targets.json)", both),
                               ("with a target that is no name", json.dumps({"t000": ["M1"], "t001": "M2"}), "targets.json names no target for t000", both),
                               ("without the session of a target that has lines", json.dumps({"t001": "M2"}), "belong to no session of targets.json", rescore)],
              "units.jsonl": [("with a last line cut in half", whole["units.jsonl"] + '{"unit": "M2-D2", "tar', "units.jsonl, line 4: cannot be read (JSONDecodeError)", both),
                              ("with a line too deep to read", more(DEEP), "units.jsonl, line 4: cannot be read (RecursionError)", both),
                              ("with a line that is no record", more([1, 2]), "units.jsonl, line 4: not a line of a run", both),
                              ("with a line without its target", more(dict(unit="M2-D2")), "units.jsonl, line 4: not the line of a unit", both),
                              ("with a line without its scores", more(dict(unit="M2-D2", target="M2")), "units.jsonl, line 4: not the line of a unit", both),
                              ("with a line whose score is a text", more(dict(line, gdt_ts="high")), "units.jsonl, line 4: not the line of a unit", both),
                              ("with a line of a target that is none of the dataset's", more(dict(line, unit="M9-D1", target="M9")), "1 of the units in units.jsonl belong to no session", rescore),
                              ("with no line", "", "not a run with results (no line in units.jsonl)", rescore)],
              "reruns.json": [("half written", '{"M1": {"kind"', "reruns.json cannot be read", merge), ("too deep to read", DEEP, "reruns.json cannot be read", merge),
                              ("of another kind", "[]", "reruns.json holds no record", merge)],
              "repairs.jsonl": [("with a line cut in half", '{"t": "2020-01-02", "retry', "repairs.jsonl, line 1: cannot be read", merge),
                                ("with a line that is no record", "[1]\n", "repairs.jsonl, line 1: not a line of a run", merge)]}
    commands = dict(rescore=lambda: R.rescore("a", runs), merge=lambda: R.merge("whole", ["a", "b"], runs))
    for name, cases in damage.items():
        path = os.path.join(runs, "a", name)
        for what, text, says, asked in cases:
            if os.path.exists(path):
                os.remove(path)
            if text is os.mkdir:
                os.mkdir(path)
            elif text is not None:
                with open(path, "w") as f:
                    f.write(text)
            for command in asked:
                refused(commands[command], says)
                assert sorted(os.listdir(runs)) == ["a", "b"] and not os.path.exists(os.path.join(runs, "a", "units_rescored.jsonl")), \
                    f"dfb {command}, {name} {what}: something was written: {sorted(os.listdir(runs))}, {sorted(os.listdir(os.path.join(runs, 'a')))}"
            if what == "half written" and name == "run.json":              # ... and the command line: exit code 1, and no Python error
                for args in (("rescore", "a"), ("merge", "whole", "a", "b")):
                    p = T.dfb(*args, "-o", runs)
                    assert p.returncode == 1 and "Traceback" not in p.stderr and says in p.stderr, f"dfb {args[0]}, {name} {what}: {p.stderr[-300:]}"
            if os.path.isdir(path):
                os.rmdir(path)
        if name in whole:
            with open(path, "w") as f:
                f.write(whole[name])
        elif os.path.exists(path):
            os.remove(path)
    # an empty line is no line; and the run as it was is scored again and put together
    with open(os.path.join(runs, "a", "units.jsonl"), "a") as f:
        f.write("\n")
    assert R.rescore("a", runs)["units"] == 3 and R.merge("whole", ["a", "b"], runs)["units"] == 5
    with open(os.path.join(T.REPO, "docs", "results.md")) as f:
        said = " ".join(f.read().split())
    assert "A record of the run that cannot be read (run.json, targets.json, a line of units.jsonl) ends the command with a sentence that names it, before a model is scored" in said, \
        "docs/results.md, units_rescored.jsonl: the page does not say what `dfb rescore` does with a record that cannot be read"


if __name__ == "__main__":
    T.main(globals())
