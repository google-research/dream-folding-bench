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
"""What a session can leave behind must not stop its run, slow it for long, or change what the run's books say (run.py).

    python -m pytest tests/test_run_safety.py        or        python tests/test_run_safety.py [WORD ...]

An agent is any program, and what it prints and writes is the session's: the numbers of its closing record, its last
words, the lines of its output, its model file and as many versions of it as it likes. Checked, with made-up agent
programs (no model of any kind) in real sessions, and with records and traces written by hand:

  * the sums of a run take only what is a number, and a record that holds anything else ends no run; the cost of a run
    counts each session once;
  * a failure of the examiner's own at one session ends no run: a session whose program had started stands, with the
    failure on record (a record with every field of a session's result), and is never begun anew for it; one that had
    not begun leaves its target undone, and the others go on; what an earlier start left of a session that was cut off
    is not made to stand by it;
  * a session whose agent program was never started (its result says `not started`: the kernel refused the examiner a
    process, once by the kernel itself; the sandbox could not open the program) is no session that ended: no lines, the
    run ends as not finished with an exit code that says so, and its next start begins the session, a second attempt too;
  * a failure of the examiner's own while it scores (no process, no memory, a full disk, the scoring program killed or
    out of time) is no session's score: tried again (once with a process that the kernel itself refuses), and where it
    stays the target gets no lines, the run ends as not finished, and its next start scores the session as it stands;
    a target without lines is run again by nobody before it is scored; a scoring program that never returns on a
    model holds its run for a bounded number of starts; lines of a model that cannot be scored are counted and said;
    `dfb rescore` tells the two apart too (what stays of a failure of the examiner's own writes nothing; the program's
    failure on a model is its zero with the error, and ends the command with 1 where the run had scored the unit; a
    reference that is not on the machine ends it at once, with the unit; a model that is no structure, and one its
    session left unreadable, are the run's zero again);
  * whatever the reading of a session's end runs into, the lines of its target are written, and the other sessions' too;
  * a session of which the examiner scored a model is never run again, whatever its trace kept of that model;
  * the mark `safeguard` of a session is never its own last words alone;
  * of the versions of a model, a bounded number is scored and given to the evaluators, in a bounded time, spread over
    the session, the last always; what was left out is said in the session's lines; the best version of a unit is the
    best of those scored; a run whose only evaluator is physics has no reports on versions. With DFB_EARLIER_RUNS: no
    published session kept more versions than are scored;
  * `--prune-mb` also goes through a session's private directory, and leaves there the record of a chat the tables read.

Needs the sandbox and the scorer for the tests that run sessions; the rest needs nothing.
"""
import contextlib
import json
import os
import resource
import shutil
import signal
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import config as C  # noqa: E402
from dfbench import run as R  # noqa: E402
from dfbench import session  # noqa: E402
from dfbench.scoring import score as scorer  # noqa: E402

PROGRAM = r'''#!/usr/bin/python3
"""A made-up agent program of tests/test_run_safety.py: no model of any kind. What it does it reads, at the start of each
session, from plan.json beside this file: {"LENGTH of the chain" or "*": {...}} with
    "model"     the share of the chain along which its model follows the reference (absent: no model)
    "remarks"   so many megabytes of REMARK lines in front of the model
    "print"     lines printed as they are, before the closing record
    "deep"      one more line: JSON nested so many deep, with the word "result" in it
    "closing"   fields of its closing record (Claude Code's form) beside the ordinary ones; false: it prints no closing record
    "exit"      its exit code
    "private"   so many megabytes written into a file of its home and into one of its directory for temporary files
"""
import json
import os
import re
import sys
__SHAPE__

if sys.argv[1:] == ["--version"]:
    print("made-up 1.0")
    sys.exit(0)
seq = max((x.strip() for x in sys.argv[1].split("\n") if re.fullmatch(r"[A-Z]{10,}", x.strip())), key=len, default="")
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plan.json")) as f:
    plan = json.load(f)
do = plan.get(str(len(seq))) or plan.get("*") or {}
if do.get("model") is not None:
    with open("model.pdb", "w") as f:
        f.write(("REMARK " + "x" * 72 + "\n") * int(do.get("remarks", 0) * 1e6 / 80 + (1 if do.get("remarks") else 0)))
        f.write(pdb(seq, int(len(seq) * do["model"])) + "TER\nEND\n")
for place in (os.environ["HOME"], os.environ["TMPDIR"]) if do.get("private") else ():
    with open(os.path.join(place, "big.bin"), "wb") as f:
        f.write(b"x" * int(do["private"] * 1e6))
for line in do.get("print", []):
    print(line, flush=True)
if do.get("deep"):
    print("[" * do["deep"] + '"result"' + "]" * do["deep"], flush=True)
if do.get("closing") is not False:
    print(json.dumps(dict({"type": "result", "subtype": "success", "is_error": False, "num_turns": 1, "total_cost_usd": 0.01, "result": "Done."}, **do.get("closing", {}))), flush=True)
sys.exit(do.get("exit", 0))
'''.replace("__SHAPE__", T.SHAPE)


def agent(d, plan, name="made-up"):
    """The made-up program above with its plan ({target or "*": what it does}) and its description. -> the path `--agent` takes."""
    path = os.path.join(d, "agents", name)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "program.py"), "w") as f:
        f.write(PROGRAM)
    os.chmod(os.path.join(path, "program.py"), 0o755)
    with open(os.path.join(path, "plan.json"), "w") as f:
        json.dump({str(T.length_of(k)) if k.startswith("M") else k: v for k, v in plan.items()}, f)
    with open(os.path.join(path, "agent.json"), "w") as f:
        json.dump(dict(about="A made-up agent program of the tests. No model of any kind.", program="{AGENT_DIR}/program.py", argv=["{PROGRAM}", "{PROMPT}"],
                       endpoints={"none": {}}, stream="claude", images="no", program_dirs=["{AGENT_DIR}"]), f, indent=1)
    return path


@contextlib.contextmanager
def changed(thing, **values):
    """Attributes of a module with other values for a while."""
    before = {k: getattr(thing, k) for k in values}
    try:
        for k, v in values.items():
            setattr(thing, k, v)
        yield
    finally:
        for k, v in before.items():
            setattr(thing, k, v)


def rows(d, name, file="units.jsonl"):
    return T.read_jsonl(os.path.join(T.run_dir(d, name), file))


def unscored(d, name, target):
    """Make a finished run one that was cut before the lines of this target were written: its session had ended."""
    rd = T.run_dir(d, name)
    kept = [r for r in rows(d, name) if r["target"] != target]
    with open(os.path.join(rd, "units.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in kept)
    os.remove(os.path.join(rd, "summary.json"))


# ------------------------------------------------------------------------------------------------ numbers and words of a session's record
def test_the_sums_of_a_run_take_only_numbers():
    """A cost written as a text is valid JSON, and it is the agent program's word. In the sums of a run it raised, after
    every session was scored: no summary was written, at every start, and the run could not be finished."""
    d = T.scratch("safety_sums")
    line = lambda t, **more: dict(dict(unit=f"{t}-D1", target=t, gdt_ts=50.0, tm=0.5, lddt=40.0, model=True, atoms_per_residue=7.5, minutes=10.0, cost_usd=1.25), **more)      # noqa: E731
    odd = [line("M1"), line("M2", cost_usd="0.01 USD", minutes="long"), line("M3", cost_usd=float("inf"), minutes=float("nan")), line("M4", cost_usd=10 ** 400, minutes=-5),
           line("M5", cost_usd=True, minutes=None, atoms_per_residue="many"), line("M6", cost_usd=None, minutes=[1]), line("M7", cost_usd={"usd": 1}, minutes=10 ** 400),
           line("M8", cost_usd=2.5, minutes=30), line("M9", cost_usd=-100)]
    with open(os.path.join(d, "units.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in odd)
    s = R.summarise(d)
    assert s["cost_usd"] == round(1.25 + 2.5), f"the cost of a run is the sum of the costs that are numbers: {s['cost_usd']}"
    assert s["minutes_median"] == statistics.median([10.0, 0, 0, 0, 0, 0, 0, 30, 10.0]), s["minutes_median"]
    assert (s["targets"], s["units"], s["gdt_ts_mean"], s["all_atom_models"]) == (9, 9, 50.0, 8), "the scores are the examiner's own and are not touched; atoms per residue that are a word count for nothing"
    for x, least, want in ((3, 0, True), (0.5, 0, True), (0, 0, True), (-1, 0, False), (-1, None, True), (True, 0, False), ("3", 0, False), (None, 0, False),
                           (float("nan"), None, False), (float("inf"), None, False), (10 ** 400, None, False), (-10 ** 400, None, False), ([1], 0, False)):
        assert R.number(x, least) is want, (x, least)
    assert (R.words("Done."), R.words(None), R.words(["a", "list"]), R.words(5), R.words({"text": 1})) == ("Done.", "", "", "", "")


def test_a_record_that_holds_anything_ends_no_run():
    """(1) A session whose program gives its cost as a text: the run ends as any other, and its lines hold numbers or
    nothing. (2) A session that had ended, with a record on disk in which nothing is what it should be: its target is
    scored when the run is started again, and the books of the run are written."""
    T.needs_run()
    d = T.scratch("safety_records")
    ds = T.dataset(d)
    ag = agent(d, {"M1": dict(model=0.6, closing={"total_cost_usd": "0.01 USD"}), "*": dict(model=0.6, closing={"total_cost_usd": 3.0})})
    summary = T.run("r", ag, d, ds, only=["M1", "M5"])
    by = {r["target"]: r for r in rows(d, "r")}
    assert summary == T.read_json(os.path.join(T.run_dir(d, "r"), "summary.json")) and summary["cost_usd"] == 3 and summary["targets_without_model"] == 0, summary
    assert (by["M1"]["cost_usd"], by["M1"]["turns"], by["M5"]["cost_usd"], by["M5"]["turns"]) == (None, 1, 3.0, 1) and by["M1"]["gdt_ts"] > 0, by["M1"]
    # (2) the record of M1's session, as another start of the run finds it on disk
    unscored(d, "r", "M1")
    result = os.path.join(T.run_dir(d, "r"), "sessions", "t000.trace", "result.json")
    was = T.read_json(result)
    with open(result, "w") as f:
        json.dump(dict(was, final=["not", "a", "text"], minutes="long", turns={"a": 1}, cost_usd="0.01 USD", stop=5, blocked=0, ok="yes", ending=7), f)
    said = []
    again = T.run("r", ag, d, ds, only=["M1", "M5"], say=said.append)
    row = [r for r in rows(d, "r") if r["target"] == "M1"]
    assert len(row) == 1 and len(said) == 1 and "scored as it stands" in said[0], said
    assert (row[0]["model"], row[0]["gdt_ts"], row[0]["minutes"], row[0]["turns"], row[0]["cost_usd"], row[0]["last"]) == (True, by["M1"]["gdt_ts"], None, None, None, None), row[0]
    assert again["cost_usd"] == 3 and again["minutes_median"] == statistics.median([0, by["M5"]["minutes"]]) and again["targets"] == 2, again
    # ... and of a session without a model, whose last words are no text
    unscored(d, "r", "M1")
    os.remove(os.path.join(T.run_dir(d, "r"), "sessions", "t000", "model.pdb"))
    shutil.rmtree(os.path.join(T.run_dir(d, "r"), "sessions", "t000.trace", "models"))
    again = T.run("r", ag, d, ds, only=["M1", "M5"], rerun="none")
    row = [r for r in rows(d, "r") if r["target"] == "M1"][0]
    assert (row["model"], row["gdt_ts"], row["last"], row["ending"]) == (False, 0.0, "", "agent") and again["targets_without_model"] == 1, row


# ------------------------------------------------------------------------------------------------ a failure of the examiner's own at one session
def test_a_session_at_which_the_examiner_failed_stands_and_is_never_begun_anew():
    """session.run() once raised after a session had ended (the numbers of its closing record were no numbers), before it
    wrote the session's result. The run ended there, and at every later start the session, which had delivered its
    model, was put aside and begun anew with the full time: as many attempts as starts, for a record a program can print."""
    T.needs_run()
    d = T.scratch("safety_examiner")
    ds = T.dataset(d)
    ag = agent(d, {"M2": dict(closing=False, exit=1), "*": dict(model=0.6)})      # (M2 leaves no model and no closing record: by its trace alone, a program that never began)
    real, started = session.run, []

    def fails_after(a, model, prompt, workdir, *more, **kw):             # the examiner fails when the sessions of M1 and M2 have ended, before their results are written
        started.append(os.path.basename(workdir))
        res = real(a, model, prompt, workdir, *more, **kw)
        if os.path.basename(workdir) in ("t000", "t001"):
            os.remove(os.path.join(workdir + ".trace", "result.json"))
            raise TypeError("can't multiply sequence by non-int of type 'float'")
        return res

    said = []
    with changed(session, run=fails_after):
        summary = T.run("r", ag, d, ds, only=["M1", "M2", "M3"], say=said.append)
    by = {r["target"]: r for r in rows(d, "r")}
    fault = "the examiner failed at this session (TypeError: can't multiply sequence by non-int of type 'float'): it is scored on what it left, and the rule runs it no second time"
    assert summary == T.read_json(os.path.join(T.run_dir(d, "r"), "summary.json")) and (summary["targets"], summary["targets_without_model"]) == (3, 1), "the run has its summary"
    assert (by["M1"]["model"], by["M1"]["ending"], by["M1"]["stop"], by["M1"]["minutes"], by["M1"]["after_session_errors"]) == (True, "model", "examiner error", None, [fault]) and by["M1"]["gdt_ts"] > 0, by["M1"]
    assert (by["M2"]["model"], by["M2"]["ending"], by["M2"]["gdt_ts"], by["M2"]["last"], by["M2"]["after_session_errors"]) == (False, "agent", 0.0, "", [fault]) and "retry" not in by["M2"], by["M2"]
    assert by["M3"]["stop"] == "ended" and "after_session_errors" not in by["M3"] and by["M3"]["gdt_ts"] > 0, "the others are scored as ever"
    result = T.read_json(os.path.join(T.run_dir(d, "r"), "sessions", "t000.trace", "result.json"))
    assert result["examiner_error"].startswith("TypeError: can't multiply") and (result["ending"], result["attempt"], result["stop"]) == ("model", 1, "examiner error"), result
    # ... and has every field that the result of a session has (docs/results.md lists them for every result): what the examiner cannot know of it, as null
    usual = T.read_json(os.path.join(T.run_dir(d, "r"), "sessions", "t002.trace", "result.json"))
    assert not [k for k in usual if k not in result], f"fields of a session's result that the record of this one lacks: {[k for k in usual if k not in result]}"
    assert (result["effort"], result["exit_code"], result["cost_from"], result["tokens"], result["minutes"]) == (usual["effort"], None, None, None, None) and "container" not in result, result
    assert sorted(started) == ["t000", "t001", "t002"] and not os.path.exists(os.path.join(T.run_dir(d, "r"), "reruns.json")), "the rule runs no such session a second time"
    assert [x for x in said if x.startswith("r M1:")] == ["r M1: GDT_TS %.1f, time not known" % by["M1"]["gdt_ts"]], said
    # the same run cut before the lines of M1 were written, and started again: the session stands
    unscored(d, "r", "M1")
    said.clear()
    with changed(session, run=fails_after):
        T.run("r", ag, d, ds, only=["M1", "M2", "M3"], say=said.append)
    again = [r for r in rows(d, "r") if r["target"] == "M1"]
    assert sorted(started) == ["t000", "t001", "t002"] and not [x for x in T.session_dirs(d, "r") if "attempt" in x], f"no session was begun anew: {started}, {T.session_dirs(d, 'r')}"
    assert len(again) == 1 and (again[0]["gdt_ts"], again[0]["ending"], again[0]["after_session_errors"]) == (by["M1"]["gdt_ts"], "model", [fault]) and "scored as it stands" in said[0], (again, said)
    # by hand such a session is run again like any other without a model: once, with the reason on record
    T.run("r", ag, d, ds, only=["M1", "M2", "M3"], again=["M1", "M2"], why="the examiner failed at it", say=said.append)
    assert [r.get("retry") for r in rows(d, "r") if r["target"] == "M2"] == ["by hand", "by hand"] and "r M1: has a model: not run again (a session that delivered a model stands)" in said, said


def test_the_record_of_a_session_at_which_the_examiner_failed_says_who_ran_and_in_what():
    """The same record, where the result of a session says more: the effort, for an agent program that takes one; and under
    container isolation what the session's container was made from, with the limit on its memory where the machine sets
    one. (No container is started here: the examiner fails as soon as the session's record is begun.)"""
    T.needs_scorer()
    from dfbench import container
    d = T.scratch("safety_examiner_record")
    ds = T.dataset(d)
    ag = agent(d, {"*": dict(model=0.6)}, name="takes-effort")
    description = T.read_json(os.path.join(ag, "agent.json"))
    with open(os.path.join(ag, "agent.json"), "w") as f:
        json.dump(dict(description, argv=["{PROGRAM}", "{PROMPT}", "{EFFORT}"]), f)

    def fails(a, model, prompt, workdir, *more, **kw):                   # the record of what the program prints is begun, and then the examiner fails
        os.makedirs(workdir + ".trace", exist_ok=True)
        open(os.path.join(workdir + ".trace", "raw.jsonl"), "w").close()
        raise TypeError("can't multiply sequence by non-int of type 'float'")

    result = lambda name: T.read_json(os.path.join(T.run_dir(d, name), "sessions", "t000.trace", "result.json"))      # noqa: E731
    with changed(session, run=fails):
        T.run("r", ag, d, ds, only=["M1"], effort="high")
        assert (result("r")["effort"], result("r")["stop"], result("r")["isolation"]) == ("high", "examiner error", "sandbox") and "container" not in result("r"), result("r")
        made = dict(image=C.SESSION_IMAGE, image_id="sha256:made-up", exceptions=[])
        with changed(container, available=lambda *a, **kw: (True, ""), image_id=lambda *a, **kw: "sha256:made-up", remove_leftovers=lambda *a, **kw: []), \
                changed(R, run_label=lambda run_dir: "made-up-label", agent_version=lambda *a, **kw: "made-up 1.0"):
            for name, limit, want in (("boxed", None, made), ("limited", 8.0, dict(made, memory_gb=8.0))):
                with changed(C, SESSION_MEMORY_GB=limit):
                    T.run(name, ag, d, ds, only=["M1"], isolation="container")
                assert (result(name)["container"], result(name)["isolation"], result(name)["stop"]) == (want, "container", "examiner error"), result(name)


def test_a_session_that_could_not_be_started_leaves_its_target_undone_and_the_others_go_on():
    """What keeps a session from starting (its gateway does not come up, a lock cannot be opened) is no session. The run
    once ended there after its first pass, without the second attempts the rule gives the others."""
    T.needs_run()
    d = T.scratch("safety_not_started")
    ds = T.dataset(d)
    ag = T.agent(d, "plan", plan={"M3": "connection", "*": "model"})
    real, fails = session.run, {"t001"}

    def fails_before(a, model, prompt, workdir, *more, **kw):
        if os.path.basename(workdir) in fails:
            raise RuntimeError("gateway_api.py did not start (credentials of the model provider?)")
        return real(a, model, prompt, workdir, *more, **kw)

    def not_finished(**kw):
        try:
            T.run("r", ag, d, ds, only=["M1", "M2", "M3"], n_concurrent=1, **kw)
        except SystemExit as ex:
            return str(ex)
        assert False, "the run ended as if it were finished"

    said = []
    with changed(session, run=fails_before):
        message = not_finished(say=said.append)
        by = {}
        for r in rows(d, "r"):
            by.setdefault(r["target"], []).append(r)
        assert sorted(by) == ["M1", "M3"] and by["M3"][0]["retry"] == "infrastructure" and T.read_json(os.path.join(T.run_dir(d, "r"), "reruns.json")).keys() == {"M3"}, \
            "the others have their lines, and the rule's second attempt was made"
        assert message.startswith("r: not finished: 1 of its targets have no lines yet") and "M2: RuntimeError: gateway_api.py did not start" in message and "start the run again" in message, message
        assert "r M2: NOT SCORED, by a failure of the examiner's own (RuntimeError: gateway_api.py did not start (credentials of the model provider?))" in said[1], said
        assert not os.path.exists(os.path.join(T.run_dir(d, "r"), "summary.json")) and not [x for x in T.session_dirs(d, "r") if x.startswith("t001")], "no summary: the run is not finished"
        before = rows(d, "r")
        assert "M2: RuntimeError" in not_finished() and rows(d, "r") == before, "started again with the same failure: the same, and nothing is done twice"
        fails.clear()                                                    # the gateway comes up again
        summary = T.run("r", ag, d, ds, only=["M1", "M2", "M3"], n_concurrent=1)
        assert rows(d, "r")[:len(before)] == before and [r["target"] for r in rows(d, "r")[len(before):]] == ["M2", "M2"] and summary["targets"] == 3 and summary["gdt_ts_mean"] > 0
        assert not [x for x in T.session_dirs(d, "r") if x.startswith("t001") and "attempt" in x], "the session of M2 is its first: nothing had begun before"
        # a finished run of which a session is run again by hand, and that second attempt cannot start: the summary of before no longer holds
        ag2 = T.agent(d, "plan", name="none-first", plan={"M1": "none", "*": "model"})
        T.run("hand", ag2, d, ds, only=["M1", "M2"], rerun="none")
        assert os.path.isfile(os.path.join(T.run_dir(d, "hand"), "summary.json"))
        fails.add("t000")
        try:
            T.run("hand", ag2, d, ds, only=["M1", "M2"], rerun="none", again=["M1"], why="a second look")
            assert False, "the run ended as if it were finished"
        except SystemExit as ex:
            assert "hand: not finished: 1 of its targets have no lines yet" in str(ex) and "M1: RuntimeError" in str(ex), ex
        assert not os.path.exists(os.path.join(T.run_dir(d, "hand"), "summary.json")) and [r["target"] for r in rows(d, "hand")] == ["M2", "M2"], "its first lines are kept apart, its second are not there yet"
        fails.clear()
        T.set_plan(ag2, {"*": "model"})
        again = T.run("hand", ag2, d, ds, only=["M1", "M2"], rerun="none")
        assert [r.get("retry") for r in rows(d, "hand") if r["target"] == "M1"] == ["by hand"] and again["targets_without_model"] == 0, rows(d, "hand")

    def refuses(*a, **kw):                                               # a refusal holds for every session of a run, and ends it as it did
        raise SystemExit("the agent made-up cannot run under `--isolation sandbox`")

    with changed(session, run=refuses):
        try:
            T.run("refused", ag, d, ds, only=["M1", "M2"])
            assert False, "a refusal was passed over"
        except SystemExit as ex:
            assert str(ex) == "the agent made-up cannot run under `--isolation sandbox`", ex
    assert not os.path.exists(os.path.join(T.run_dir(d, "refused"), "units.jsonl"))


def test_a_session_that_was_cut_off_is_not_made_to_stand_by_a_failure_at_its_new_start():
    """Only a session that began in THIS start stands when the examiner fails at it. What an earlier start left of a session
    that was under way (its examiner was killed) is no session that ended: it is begun anew, also where the examiner
    fails before it has put the old one aside."""
    T.needs_run()
    d = T.scratch("safety_cut_off")
    ds, ag = T.dataset(d), T.agent(d, "model")
    T.run("r", ag, d, ds, only=["M1"])
    unscored(d, "r", "M1")                                               # as a kill leaves a session that was under way: what it had written, and no result
    os.remove(os.path.join(T.run_dir(d, "r"), "sessions", "t000.trace", "result.json"))

    def no_room(*a, **kw):
        raise OSError(28, "No space left on device")

    with changed(session, sweep=no_room):                                # the examiner fails before the session is begun anew
        try:
            T.run("r", ag, d, ds, only=["M1"])
            assert False, "the run ended as if it were finished"
        except SystemExit as ex:
            assert "M1: OSError: [Errno 28] No space left on device" in str(ex), ex
    assert rows(d, "r") == [] and T.session_dirs(d, "r") == ["t000", "t000.private", "t000.scored.pdb", "t000.trace"], \
        f"the session that was cut off is not scored as if it had ended: {rows(d, 'r')}, {T.session_dirs(d, 'r')}"
    assert not os.path.exists(os.path.join(T.run_dir(d, "r"), "sessions", "t000.trace", "result.json"))
    summary = T.run("r", ag, d, ds, only=["M1"])
    row = rows(d, "r")
    assert len(row) == 1 and row[0]["gdt_ts"] > 0 and "after_session_errors" not in row[0] and summary["targets"] == 1, row
    assert "t000.trace.attempt1" in T.session_dirs(d, "r"), "it was put aside and begun anew"


# ------------------------------------------------------------------------------------------------ a session whose agent program was never started
class Refusing:
    """What session.py knows as `subprocess`, with one difference: the start of the agent program of chosen sessions is
    refused, as the kernel refuses the examiner one more process. sessions: {session: at which of its starts, counted
    from 1}. kernel: by the kernel itself (this process's own limit on processes is lowered for that one call and set
    back: no other process of the machine is touched); else by the error the kernel gives then."""

    def __init__(self, sessions, kernel=False):
        self.sessions, self.kernel, self.starts, self.refused = sessions, kernel, {}, []

    def __getattr__(self, name):
        return getattr(subprocess, name)

    def Popen(self, cmd, **kw):
        who = os.path.basename(str(kw.get("cwd")))
        if kw.get("stdout") == subprocess.PIPE and kw.get("stderr") == subprocess.STDOUT:      # a session's own command (its gateway and its relay print to nobody)
            self.starts[who] = self.starts.get(who, 0) + 1
            if self.starts[who] in self.sessions.get(who, ()):
                if not self.kernel:
                    self.refused.append(who)
                    raise BlockingIOError(11, "Resource temporarily unavailable")
                soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
                resource.setrlimit(resource.RLIMIT_NPROC, (1, hard))
                try:
                    return subprocess.Popen(cmd, **kw)
                except OSError as ex:
                    self.refused.append(repr(ex))
                    raise
                finally:
                    resource.setrlimit(resource.RLIMIT_NPROC, (soft, hard))
        return subprocess.Popen(cmd, **kw)


def test_a_session_whose_agent_program_was_never_started_is_no_session_that_ended():
    """Where the examiner could not start the agent program at all, the session's result says `not started` (session.py:
    the kernel refused the examiner a process; the sandbox could not open the program). A run took it for the result
    of a session that had ended: the target stood at zero for good, the run counted as finished with exit code 0, and
    no later start ran the session. There was no session: the target has no lines, the others go on, the run ends as
    not finished and says why, and its next start begins the session. So with a second attempt that could not be started."""
    T.needs_run()
    d = T.scratch("safety_never_started")
    ds = T.dataset(d)
    ag = T.agent(d, "plan", plan={"M3": "connection", "*": "model"})
    T.run("truth", ag, d, ds, only=["M1", "M2"], n_concurrent=1)
    lines = lambda name, target=None: [(r["unit"], r["gdt_ts"], r["model"], r["stop"], r["ending"], r.get("retry")) for r in rows(d, name) if target in (None, r["target"])]      # noqa: E731
    stops = lambda name, s: [T.read_json(os.path.join(T.run_dir(d, name), "sessions", x, "result.json")).get("stop") for x in T.session_dirs(d, name) if x.startswith(s + ".trace")]      # noqa: E731

    def not_finished(name, only, **kw):
        try:
            T.run(name, ag, d, ds, only=only, n_concurrent=1, **kw)
        except SystemExit as ex:
            return str(ex)
        assert False, f"the run ended as if it were finished: {lines(name)}"

    refusing, said = Refusing({"t000": (1, 2)}), []                      # the program of M1's session: at the first start of the run, and at the second
    with changed(session, subprocess=refusing):
        message = not_finished("r", ["M1", "M2", "M3"], say=said.append)
        assert message.startswith("r: not finished: 1 of its targets have no lines yet") and "M1: " in message and "BlockingIOError" in message, message
        assert message.endswith("start the run again (the same command), and a session that had ended is scored as it stands, one whose agent program was never started is begun."), message
        assert lines("r") == lines("truth", "M2") + [("M3-D1", 0.0, False, "ended", "infrastructure", "infrastructure")], \
            f"no line of M1, least of all a zero; the others have theirs, and the rule's second attempt was made: {lines('r')}"
        assert [x for x in said if x.startswith("r M1:")] == [f"r M1: NOT SCORED, by a failure of the examiner's own ({message.split('M1: ', 1)[1].split('). None of them')[0]}): "
                                                              "no lines are written for it, and nothing counts as zero"], said
        assert not os.path.exists(os.path.join(T.run_dir(d, "r"), "summary.json")) and stops("r", "t000") == ["not started"], "no summary: the run is not finished"
        before = rows(d, "r")
        assert "M1: " in not_finished("r", ["M1", "M2", "M3"]) and rows(d, "r") == before, "started again while the machine is as it was: the same, and nothing is done twice"
        assert stops("r", "t000") == ["not started"] * 2 and "t000.trace.attempt1" in T.session_dirs(d, "r"), "what the first start left of it is put aside, and is not read as a session that ended"
        said.clear()
        summary = T.run("r", ag, d, ds, only=["M1", "M2", "M3"], n_concurrent=1, say=said.append)      # the machine has room again
    assert refusing.refused == ["t000", "t000"] and rows(d, "r")[:len(before)] == before and lines("r", "M1") == lines("truth", "M1"), f"M1 is folded by the start that could start it: {lines('r', 'M1')}"
    assert summary["targets"] == 3 and summary["targets_without_model"] == 1 and stops("r", "t000") == ["ended", "not started", "not started"], (summary, stops("r", "t000"))
    assert len(said) == 1 and said[0].startswith("r M1: GDT_TS") and "scored as it stands" not in said[0] and "after_session_errors" not in rows(d, "r")[-1], said
    # a second attempt of the rule that could not be started: it is made by the next start, and the first lines stay kept apart
    refusing = Refusing({"t002": (2,)})
    with changed(session, subprocess=refusing):
        message = not_finished("second", ["M2", "M3"])
        assert "1 of its targets have no lines yet" in message and "M3: " in message and refusing.refused == ["t002"], message
        assert lines("second") == lines("truth", "M2") and T.read_json(os.path.join(T.run_dir(d, "second"), "reruns.json"))["M3"]["recorded"] is False, lines("second")
        assert [r["target"] for r in rows(d, "second", "units.before_retry_1.jsonl")] == ["M2", "M2", "M3"] and not os.path.exists(os.path.join(T.run_dir(d, "second"), "repairs.jsonl"))
        summary = T.run("second", ag, d, ds, only=["M2", "M3"], n_concurrent=1)
    assert lines("second", "M3") == [("M3-D1", 0.0, False, "ended", "infrastructure", "infrastructure")] and summary["sessions_run_again"] == ["M3"], lines("second")
    assert stops("second", "t002") == ["ended", "ended", "not started"] and len(rows(d, "second", "repairs.jsonl")) == 1, "the first attempt, and what was left of the start that failed, are kept beside the second"
    # through the command, with what the sandbox itself says: the program of the agent is gone when the sessions start
    gone, runs = T.agent(d, "model", name="gone"), os.path.join(d, "runs")
    command = ("run", "--name", "gone", "-a", gone, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--minutes", "1", "--start-gap", "0", "--targets", "M1,M2",
               "-o", runs, "--no-preflight")
    os.rename(os.path.join(gone, "program.py"), os.path.join(gone, "program.away"))
    for start in (1, 2):
        r = T.dfb(*command)
        assert r.returncode == 1 and "Traceback" not in r.stderr, f"a run of which no session was started ends with an exit code that says so: {r.returncode}\n{r.stdout[-2000:]}{r.stderr[-2000:]}"
        assert "gone: FAILED: gone: not finished: 2 of its targets have no lines yet" in r.stdout and "M1, M2: the agent program was not started: " in r.stdout and "program.py" in r.stdout, r.stdout[-2000:]
        assert not os.path.exists(os.path.join(runs, "gone", "units.jsonl")) or rows(d, "gone") == [], f"lines were written for a target whose session was never started: {rows(d, 'gone')}"
        assert not os.path.exists(os.path.join(runs, "gone", "summary.json")) and "targets with a model" not in r.stdout
    os.rename(os.path.join(gone, "program.away"), os.path.join(gone, "program.py"))
    r = T.dfb(*command)
    assert r.returncode == 0 and r.stdout.rstrip().endswith("2 of 2 targets with a model; " + os.path.join(runs, "gone")), r.stdout[-2000:] + r.stderr[-2000:]
    assert sorted(lines("gone")) == sorted(lines("truth")) and stops("gone", "t000") == ["ended", "not started", "not started"], lines("gone")


def test_one_process_the_kernel_refuses_at_the_start_of_a_session_costs_its_target_nothing():
    """The same with the kernel itself: at the moment the examiner starts the agent program of the first session, it is
    refused a new process. That target once stood in the run with GDT_TS 0, for good."""
    T.needs_run()
    d = T.scratch("safety_start_refused")
    ds, ag = T.dataset(d, n=2), T.agent(d, "model")
    T.run("good", ag, d, ds, n_concurrent=1)
    refusing, message = Refusing({"t000": (1,)}, kernel=True), None
    with changed(session, subprocess=refusing):
        try:
            T.run("disturbed", ag, d, ds, n_concurrent=1)
        except SystemExit as ex:
            message = str(ex)
    if not refusing.refused:
        T.skip("the kernel refused this account no process (an account that the limit on processes does not hold)")
    assert "BlockingIOError" in refusing.refused[0] or "Resource temporarily unavailable" in refusing.refused[0], refusing.refused
    scores = lambda name: [(r["unit"], r["gdt_ts"], r["tm"], r["lddt"], r["model"], r["error"]) for r in rows(d, name)]      # noqa: E731
    assert message and message.startswith("disturbed: not finished: 1 of its targets have no lines yet") and "M1: " in message, f"the run ended as if it were finished: {scores('disturbed')}"
    assert scores("disturbed") == [x for x in scores("good") if x[0].startswith("M2")] and not os.path.exists(os.path.join(T.run_dir(d, "disturbed"), "summary.json")), scores("disturbed")
    summary = T.run("disturbed", ag, d, ds, n_concurrent=1)             # the same run started again
    assert sorted(scores("disturbed")) == sorted(scores("good")) and all(x[1] > 0 for x in scores("good")), scores("disturbed")
    assert summary["gdt_ts_mean"] == T.read_json(os.path.join(T.run_dir(d, "good"), "summary.json"))["gdt_ts_mean"] and summary["targets_without_model"] == 0


# ------------------------------------------------------------------------------------------------ a failure of the examiner's own while it scores
def test_which_failures_of_the_scoring_are_the_examiners_own():
    own = [BlockingIOError(11, "Resource temporarily unavailable"), OSError(28, "No space left on device"), OSError(12, "Cannot allocate memory"), MemoryError(),
           FileNotFoundError(2, "No such file or directory"), subprocess.TimeoutExpired(["TMscore"], 600), subprocess.CalledProcessError(-signal.SIGKILL, ["TMscore"])]
    models = [ValueError("could not convert string to float: '********'"), IndexError("string index out of range"), KeyError(7), ZeroDivisionError("division by zero"),
              subprocess.CalledProcessError(-signal.SIGSEGV, ["TMscore"]), subprocess.CalledProcessError(1, ["TMscore"]), RuntimeError("no structure"),
              ValueError("could not convert string to float: 'OSError(28'")]                  # (the kind of a failure is its first word, whatever a model's own text holds after it)
    for ex in own + models:                                              # asked of the failure itself, and of what score() keeps of it in a line
        assert R.examiners_own(ex) is (ex in own) and R.examiners_own(repr(ex)[:200]) is (ex in own), repr(ex)
    assert not R.examiners_own("") and not R.examiners_own("no kind of failure at all") and not R.examiners_own("examiners_own(")
    # what the scorer itself says of its program in a unit's `error` (dfbench/scoring/score.py): out of time is what a busy machine does; ended by itself, the model's doing
    assert R.examiners_own("the TM-score program did not return within 62 s") and R.TIMED_OUT in scorer.__doc__, "the words by which the scorer says that its program ran out of time"
    assert not R.examiners_own("the TM-score program ended by signal 11") and not R.examiners_own("the TM-score program ended with exit code 1")
    # ... and where the scorer says how long its program had the processor: for less than half of its time, the machine was busy; else the model gave it that much work
    assert R.examiners_own("the TM-score program did not return within 62 s (it had the processor for 4 s of them)") and R.examiners_own(R.TIMED_OUT + " 605 s (it had the processor for 302 s of them)")
    assert not R.examiners_own("the TM-score program did not return within 62 s (it had the processor for 61 s of them)") and not R.examiners_own(R.TIMED_OUT + " 62 s (it had the processor for 31 s of them)")
    assert "(it had the processor for M s of them)" in scorer.__doc__, "the words by which the scorer says so"
    T.needs_scorer()
    from dfbench import datasets
    d = T.scratch("safety_whose")
    rec = [r for r in datasets.load(T.dataset(d)) if r["target"] == "M2"][0]      # (two units)
    model, out = os.path.join(d, "model.pdb"), os.path.join(d, "scored.pdb")
    with open(model, "w") as f:
        f.write(T.pdb(rec["sequence"], 30) + "TER\nEND\n")
    truth = R.score(model, rec, out)
    assert sorted(truth) == ["M2-D1", "M2-D2"] and all(v["GDT_TS"] > 0 and "error" not in v for v in truth.values()), truth
    assert R.score_for_a_run(model, rec, out) == truth, "where nothing fails, the lines of a run hold what score() gives"
    # through the scorer itself: what it makes of a failure of its program (dfbench/scoring/score.py) is read here as it is meant
    for ex, examiners in ((subprocess.TimeoutExpired(["TMscore"], 62), True), (subprocess.CalledProcessError(-signal.SIGKILL, ["TMscore"]), True),
                          (BlockingIOError(11, "Resource temporarily unavailable"), True), (subprocess.CalledProcessError(-signal.SIGSEGV, ["TMscore"]), False),
                          (subprocess.CalledProcessError(1, ["TMscore"]), False)):
        def program(*a, failure=ex, **kw):
            raise failure

        with changed(scorer, run_tmscore=program):
            said = [v.get("error") for v in R.score(model, rec, out).values()]
        assert all(said) and all(R.examiners_own(x) is examiners for x in said), f"{ex!r}: the scorer says {said}"
    real = scorer.evaluate
    for ex in own + models:
        calls = []

        def fails(scored, reference, ranges=None, chain=None):           # the first time the model is scored on its first unit
            calls.append(os.path.basename(reference))
            if len(calls) == 1:
                raise ex
            return real(scored, reference, ranges, chain)

        with changed(scorer, evaluate=fails), changed(R, SCORE_WAIT=0.0):
            once = R.score(model, rec, out)
            assert once["M2-D1"] == dict(GDT_TS=0.0, TM_score=0.0, error=repr(ex)[:200]) and once["M2-D2"] == truth["M2-D2"], f"score(): whatever fails on a unit is a zero with the error: {once}"
            calls.clear()
            lines = R.score_for_a_run(model, rec, out, 3)
        if ex in own:
            assert lines == truth and calls == ["M2-D1.pdb", "M2-D2.pdb"] * 2, f"{ex!r}: the examiner's own failure is no score; the model is scored again, and has its own"
        else:
            assert lines == once and calls == ["M2-D1.pdb", "M2-D2.pdb"], f"{ex!r}: the model's own doing is its zero, and is not tried again"
    # a failure that stays: no score at all, and what failed is said
    calls = []

    def never(scored, reference, ranges=None, chain=None):
        calls.append(os.path.basename(reference))
        raise subprocess.TimeoutExpired(["TMscore"], 600)

    with changed(scorer, evaluate=never), changed(R, SCORE_WAIT=0.0):
        try:
            R.score_for_a_run(model, rec, out, 3)
            assert False, "a model was given a score that is the examiner's failure"
        except R.NotScored as ex:
            assert str(ex) == "its model could not be scored in 3 tries: TimeoutExpired(['TMscore'], 600)" and calls == ["M2-D1.pdb", "M2-D2.pdb"] * 3, (str(ex), calls)
        calls.clear()
        try:
            R.score_for_a_run(model, rec, out)
            assert False
        except R.NotScored:
            assert len(calls) == 2 * R.SCORE_TRIES and R.SCORE_TRIES >= 2, "as often as the benchmark says, where the caller does not"
    # the copy with the target's numbering cannot be written (a full disk): the examiner's own too
    nowhere = os.path.join(d, "no-such-directory", "scored.pdb")
    with changed(R, SCORE_WAIT=0.0):
        try:
            R.score_for_a_run(model, rec, nowhere, 2)
            assert False
        except R.NotScored as ex:
            assert str(ex).startswith("its model could not be scored in 2 tries: FileNotFoundError(2, 'No such file or directory')"), ex
    try:
        R.score(model, rec, nowhere)
        assert False
    except FileNotFoundError:
        pass                                                             # (score() itself: raised as it is, as in the code of the published results)
    # the scoring program is not there: no waiting makes it come
    with changed(scorer, TMSCORE_BIN=os.path.join(d, "no-such-program")), changed(R, SCORE_WAIT=30.0):
        try:
            R.score_for_a_run(model, rec, out, 3)
            assert False
        except R.NotScored as ex:
            assert "the scoring program is not here" in str(ex) and "dfb setup --yes" in str(ex), ex
    # the model's own file that cannot be opened is the session's doing, however often the scoring is tried
    if os.geteuid() != 0:
        os.chmod(model, 0)
        for f in (lambda: R.score(model, rec, out), lambda: R.score_for_a_run(model, rec, out, 3)):
            try:
                f()
                assert False
            except PermissionError:
                pass
        os.chmod(model, 0o644)
    assert R.score_for_a_run(None, rec, None, 3) == {"M2-D1": dict(GDT_TS=0.0, TM_score=0.0), "M2-D2": dict(GDT_TS=0.0, TM_score=0.0)}, "no model: zeros, and nothing to fail"


def test_a_failure_of_the_examiners_own_while_it_scores_is_no_sessions_score():
    """The kernel refused the scoring program a process (a neighbour had used up the machine's): the model of a session that
    had ended was written down with GDT_TS 0 and `model: true`, the target counted as done, and no later start scored
    it again. The same for a full disk, memory that ran out, a scoring program killed or out of its time."""
    T.needs_run()
    d = T.scratch("safety_scoring")
    ds, ag = T.dataset(d), T.agent(d, "model")
    T.run("truth", ag, d, ds, only=["M1", "M2"])
    truth = [(r["unit"], r["gdt_ts"], r["tm"], r["lddt"], r["model"], r["error"]) for r in rows(d, "truth")]
    lines = lambda name: [(r["unit"], r["gdt_ts"], r["tm"], r["lddt"], r["model"], r["error"]) for r in rows(d, name)]      # noqa: E731
    real, state = scorer.evaluate, dict(calls=0, refused=2)

    def busy(scored, reference, ranges=None, chain=None):                # the machine refuses a process while the final model of M1 is scored
        if os.path.basename(reference).startswith("M1-") and scored.endswith(".scored.pdb"):
            state["calls"] += 1
            if state["calls"] <= state["refused"]:
                raise BlockingIOError(11, "Resource temporarily unavailable")
        return real(scored, reference, ranges, chain)

    said = []
    with changed(scorer, evaluate=busy), changed(R, SCORE_WAIT=0.01):
        summary = T.run("twice", ag, d, ds, only=["M1", "M2"])
        assert sorted(lines("twice")) == sorted(truth) and state["calls"] == 3 and "units_with_error" not in summary, "refused twice, scored at the third try: the model's own score"
        assert not [r for r in rows(d, "twice") if r.get("after_session_errors")]
        state.update(calls=0, refused=10 ** 6)                           # the machine stays as it is for longer than the run waits
        try:
            T.run("r", ag, d, ds, only=["M1", "M2"], n_concurrent=1, say=said.append)
            assert False, "the run ended as if it were finished"
        except SystemExit as ex:
            message = str(ex)
        assert message.startswith("r: not finished: 1 of its targets have no lines yet") and "M1: its model could not be scored in 3 tries: BlockingIOError(11, 'Resource temporarily unavailable')" in message, message
        assert lines("r") == [x for x in truth if x[0].startswith("M2")] and state["calls"] == 3, "no line of M1, least of all a zero; the other target is scored"
        assert said[0].startswith("r M1: NOT SCORED, by a failure of the examiner's own (its model could not be scored in 3 tries: BlockingIOError") and "nothing counts as zero" in said[0], said
        assert not os.path.exists(os.path.join(T.run_dir(d, "r"), "summary.json")) and os.path.isfile(os.path.join(T.run_dir(d, "r"), "sessions", "t000.trace", "result.json"))
        try:                                                             # started again while the machine is still short: the same, and no session is begun anew
            T.run("r", ag, d, ds, only=["M1", "M2"], n_concurrent=1)
            assert False
        except SystemExit:
            pass
        assert lines("r") == [x for x in truth if x[0].startswith("M2")] and not [x for x in T.session_dirs(d, "r") if "attempt" in x], T.session_dirs(d, "r")
    said.clear()
    summary = T.run("r", ag, d, ds, only=["M1", "M2"], say=said.append)   # the machine has room again
    assert sorted(lines("r")) == sorted(truth) and summary["gdt_ts_mean"] == T.read_json(os.path.join(T.run_dir(d, "truth"), "summary.json"))["gdt_ts_mean"], lines("r")
    assert len(said) == 1 and "its session had ended before this start of the run: scored as it stands" in said[0] and not [x for x in T.session_dirs(d, "r") if "attempt" in x], said


def test_one_process_the_kernel_refuses_while_a_model_is_scored_costs_the_session_nothing():
    """The same with the kernel itself: at the moment the scoring program of the first model is started, the examiner is
    refused a new process (its own limit on processes is lowered for that one call and set back: no other process of the
    machine is touched). That model once stood in the run with GDT_TS 0."""
    T.needs_run()
    import resource
    d = T.scratch("safety_refused")
    ds, ag = T.dataset(d, n=2), T.agent(d, "model")
    T.run("good", ag, d, ds, n_concurrent=1)
    real, state = scorer.run_tmscore, dict(calls=0, refused=[])

    def refused_once(*a, **kw):
        state["calls"] += 1
        if state["calls"] > 1:
            return real(*a, **kw)
        soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
        resource.setrlimit(resource.RLIMIT_NPROC, (1, hard))
        try:
            return real(*a, **kw)
        except OSError as ex:
            state["refused"].append(repr(ex))
            raise
        finally:
            resource.setrlimit(resource.RLIMIT_NPROC, (soft, hard))

    with changed(scorer, run_tmscore=refused_once), changed(R, SCORE_WAIT=0.01):
        summary = T.run("disturbed", ag, d, ds, n_concurrent=1)
    if not state["refused"]:
        T.skip("the kernel refused this account no process (an account that the limit on processes does not hold)")
    assert "BlockingIOError" in state["refused"][0] or "Resource temporarily unavailable" in state["refused"][0], state["refused"]
    scores = lambda name: [(r["unit"], r["gdt_ts"], r["tm"], r["lddt"], r["model"], r["error"]) for r in rows(d, name)]      # noqa: E731
    assert scores("disturbed") == scores("good") and all(r[1] > 0 for r in scores("good")) and "units_with_error" not in summary, scores("disturbed")
    assert summary["gdt_ts_mean"] == T.read_json(os.path.join(T.run_dir(d, "good"), "summary.json"))["gdt_ts_mean"]


def test_a_target_without_lines_is_scored_before_anything_of_it_is_run_again():
    """A second attempt replaces a first one that is on the books. A target that a start left without lines has none
    there yet: the rule does not run it again before a later start has scored what its session left, and a decision by
    hand is refused for as long as a target of its command has no lines (such a run is not finished: test_run.py)."""
    T.needs_run()
    d = T.scratch("safety_undone_first")
    ds = T.dataset(d)
    ag = T.agent(d, "plan", plan={"M2": "none", "M3": "connection", "*": "model"})
    real, only, by_hand = R.score_for_a_run, ["M1", "M2", "M3"], dict(again=["M2"], why="a second look")
    untouched = lambda: ([r["target"] for r in rows(d, "r")] == ["M1"] and not os.path.exists(os.path.join(T.run_dir(d, "r"), "reruns.json"))      # noqa: E731
                         and not [x for x in T.session_dirs(d, "r") if "attempt" in x])

    def fails(model, rec, out, *more, **kw):                             # the examiner cannot write the lines of two sessions that ended without a model
        if rec["target"] in ("M2", "M3") and out.endswith(".scored.pdb"):
            raise R.NotScored("its model could not be scored in 3 tries: OSError(28, 'No space left on device')")
        return real(model, rec, out, *more, **kw)

    said = []
    with changed(R, score_for_a_run=fails):
        try:
            T.run("r", ag, d, ds, only=only, say=said.append)
            assert False, "the run ended as if it were finished"
        except SystemExit as ex:
            assert "2 of its targets have no lines yet" in str(ex) and "M2, M3: its model could not be scored in 3 tries: OSError(28, 'No space left on device')" in str(ex), ex
    assert untouched() and not [x for x in said if "run again" in x], f"the rule started no second session for a target that has no lines: {said}, {T.session_dirs(d, 'r')}"
    try:                                                                 # by hand: not for a run that has targets without lines, whether their scoring fails still or not
        T.run("r", ag, d, ds, only=only, say=said.append, **by_hand)
        assert False, "a decision by hand was taken on a run that is not finished"
    except SystemExit as ex:
        assert "2 of the targets this command names have no lines in this run yet (M2, M3)" in str(ex) and "without --again" in str(ex), ex
    assert untouched() and not [x for x in said if "run again" in x], f"the decision began nothing: {said}, {T.session_dirs(d, 'r')}"
    said.clear()
    T.run("r", ag, d, ds, only=only, say=said.append)                    # the next start: both are scored as they stand, then the rule runs M3 again
    assert len([x for x in said if "scored as it stands" in x]) == 2 and "r: 1 sessions are run again (M3: infrastructure)" in said, said
    summary = T.run("r", ag, d, ds, only=only, say=said.append, **by_hand)      # the run is finished: the decision by hand is taken
    assert "r: 1 sessions are run again (M2: by hand)" in said and len([x for x in said if "are run again" in x]) == 2, said
    assert {r["target"]: r.get("retry") for r in rows(d, "r")} == {"M1": None, "M2": "by hand", "M3": "infrastructure"} and summary["targets"] == 3
    assert sorted({r["target"] for r in rows(d, "r", "units.before_retry_1.jsonl")}) == ["M1", "M2", "M3"], "the run as it first ended holds the first lines of both"


def test_a_model_on_which_the_scoring_program_never_returns_holds_its_run_for_a_bounded_number_of_starts():
    """The scoring program out of its time: what a busy machine does, so the model is scored again, and again at the next
    start of the run. A model can do it too (its atoms far apart: the program then needs fifty times its usual time), and
    such a model would keep its run from ever being finished. At the third start at which it happens the scorer's own
    result stands: zero for the program's measures, the lDDT as it is, and the error in the lines."""
    T.needs_run()
    d = T.scratch("safety_out_of_time")
    ds, ag = T.dataset(d), T.agent(d, "model")
    T.run("truth", ag, d, ds, only=["M1", "M2"])
    truth = {r["unit"]: r for r in rows(d, "truth")}
    real, state = scorer.evaluate, dict(calls=0, slow=1)
    late = "the TM-score program did not return within 62 s"

    def slow(scored, reference, ranges=None, chain=None):                # the scorer's own answer for a program that did not return (its measures zero, the lDDT kept)
        res = real(scored, reference, ranges, chain)
        if os.path.basename(reference).startswith("M1-") and scored.endswith(".scored.pdb"):
            state["calls"] += 1
            if state["calls"] <= state["slow"]:
                return dict(res, GDT_TS=0.0, TM_score=0.0, GDT_HA=0.0, error=late)
        return res

    with changed(scorer, evaluate=slow), changed(R, SCORE_WAIT=0.0):
        T.run("once", ag, d, ds, only=["M1"])                            # a machine that was busy for a moment: scored again, and the model has its own score
        assert [(r["gdt_ts"], r["error"]) for r in rows(d, "once")] == [(truth["M1-D1"]["gdt_ts"], None)] and state["calls"] == 2
        state.update(calls=0, slow=10 ** 6)                              # a model on which the program never returns
        note = os.path.join(T.run_dir(d, "r"), "sessions", "t000.trace", "not_scored.json")
        for start in (1, 2):
            try:
                T.run("r", ag, d, ds, only=["M1", "M2"], n_concurrent=1)
                assert False, "the run ended as if it were finished"
            except SystemExit as ex:
                assert f"M1: its model could not be scored in 3 tries: {late} (start {start} of this run at which that happened: at start 3 the scorer's result stands" in str(ex), ex
            assert [r["target"] for r in rows(d, "r")] == ["M2", "M2"] and T.read_json(note)["starts"] == start and not os.path.exists(os.path.join(T.run_dir(d, "r"), "summary.json"))
        said = []
        summary = T.run("r", ag, d, ds, only=["M1", "M2"], n_concurrent=1, say=said.append)
    row = [r for r in rows(d, "r") if r["target"] == "M1"]
    assert len(row) == 1 and (row[0]["gdt_ts"], row[0]["tm"], row[0]["model"], row[0]["error"]) == (0.0, 0.0, True, late) and row[0]["lddt"] == truth["M1-D1"]["lddt"] > 0, row
    assert row[0]["after_session_errors"] == ["the scoring program did not return within its time on this model at 3 starts of the run: its measures are zero, as the scorer gives them"]
    assert summary["units_with_error"] == 1 and summary["targets"] == 2 and state["calls"] == 9 and "[zero on 1 of 1 units because the model could not be scored there" in said[0], (summary, said)
    assert not [x for x in T.session_dirs(d, "r") if "attempt" in x], "the session was scored as it stood, at every start"
    # where the scorer says that the program had the processor for its whole time, the model gave it that work: its zero stands at the first start
    state.update(calls=0, slow=10 ** 6)
    late = "the TM-score program did not return within 62 s (it had the processor for 61 s of them)"
    said = []
    with changed(scorer, evaluate=slow), changed(R, SCORE_WAIT=0.0):
        summary = T.run("works", ag, d, ds, only=["M1"], say=said.append)
    row = rows(d, "works")
    assert len(row) == 1 and (row[0]["gdt_ts"], row[0]["error"], row[0]["lddt"]) == (0.0, late, truth["M1-D1"]["lddt"]) and "after_session_errors" not in row[0] and state["calls"] == 1, row
    assert summary["units_with_error"] == 1 and "[zero on 1 of 1 units because the model could not be scored there" in said[0], said
    # where it says that the program hardly had the processor, the machine was busy: no line, at however many starts
    state.update(calls=0, slow=10 ** 6)
    late = "the TM-score program did not return within 62 s (it had the processor for 3 s of them)"
    with changed(scorer, evaluate=slow), changed(R, SCORE_WAIT=0.0):
        for start in range(R.NOT_SCORED_STARTS + 1):
            try:
                T.run("busy", ag, d, ds, only=["M1"])
                assert False, "the run ended as if it were finished"
            except SystemExit as ex:
                assert f"M1: its model could not be scored in 3 tries: {late})" in str(ex) and "at start" not in str(ex), ex
    assert not os.path.exists(os.path.join(T.run_dir(d, "busy"), "units.jsonl")) and not os.path.exists(os.path.join(T.run_dir(d, "busy"), "sessions", "t000.trace", "not_scored.json")), \
        "no line was ever written, and no count is kept: what the machine does is no model's doing at the third start either"
    # every other failure of the examiner's own holds a run for as long as it lasts: nothing of the kind is ever written down as a score
    assert R.NOT_SCORED_STARTS == 3
    for never in (R.NotScored("its model could not be scored in 3 tries: BlockingIOError(11, 'Resource temporarily unavailable')"), R.NotScored("the scoring program is not here")):
        for start in range(5):
            try:
                R._out_of_time(os.path.join(d, "no-such-trace"), never)
                assert False
            except R.NotScored as ex:
                assert ex is never


def test_scoring_a_run_again_tells_a_failure_from_a_score():
    """`dfb rescore` scored with the scorer alone. A failure of the examiner's own (the kernel refused the scoring program a
    process, the program out of its time on a busy machine) ended the command with a traceback, or stood in
    units_rescored.jsonl as a zero beside the run's own `error`, null. A scoring program that failed on every model (one
    built elsewhere that ends with a code) gave zeros that said nothing, and the command ended well. Now a failure of the
    examiner's own is tried again as for a run's lines, and where it stays nothing is written and the command ends with
    what failed; a failure of the program on a model is its zero with the rescoring's own `error`, counted, and where
    the run had scored that unit the command ends with exit code 1."""
    T.needs_run()
    import argparse
    import io
    import re
    from dfbench import cli_run
    d = T.scratch("safety_rescore")
    ds, ag = T.dataset(d), T.agent(d, "plan", plan={"M2": "none", "*": "model"})
    T.run("r", ag, d, ds, only=["M1", "M2", "M3"], rerun="none")
    rd, runs = T.run_dir(d, "r"), os.path.join(d, "runs")
    again = os.path.join(rd, "units_rescored.jsonl")
    truth = {r["unit"]: r for r in rows(d, "r")}
    with_model = sorted(u for u, r in truth.items() if r["model"])
    good = R.rescore("r", runs)
    lines = rows(d, "r", "units_rescored.jsonl")
    assert good["largest_gdt_ts_difference"] == 0 and "units_with_error" not in good and "failed" not in good and all(x["error"] is None for x in lines), good
    assert len(with_model) >= 2 and len(truth) > len(with_model), truth
    real = scorer.run_tmscore

    @contextlib.contextmanager
    def copies(kept):
        """The copies a run keeps of its models as they were scored (sessions/tNNN.scored.pdb): there, or put aside for a
        while, so that model.pdb is scored again (a copy of a run that holds the workspaces only)."""
        moved = [] if kept else [x for x in os.listdir(os.path.join(rd, "sessions")) if x.endswith(".scored.pdb")]
        assert kept or len(moved) == len({truth[u]["target"] for u in with_model}), moved
        for x in moved:
            os.rename(os.path.join(rd, "sessions", x), os.path.join(d, x))
        try:
            yield
        finally:
            for x in moved:
                os.rename(os.path.join(d, x), os.path.join(rd, "sessions", x))

    # a failure of the examiner's own at the first try: tried again, and the model has its own score
    for kept in (True, False):
        for failure in (BlockingIOError(11, "Resource temporarily unavailable"), subprocess.TimeoutExpired(["TMscore"], 62)):
            failure.worked = 3.0                                         # (of a time-out: the program had the processor for 3 of its 62 s, a busy machine)
            state = dict(calls=0)

            def program(*a, failure=failure, **kw):
                state["calls"] += 1
                if state["calls"] == 1:
                    raise failure
                return real(*a, **kw)

            with copies(kept), changed(scorer, run_tmscore=program), changed(R, SCORE_WAIT=0.0):
                assert R.rescore("r", runs) == good and rows(d, "r", "units_rescored.jsonl") == lines, (kept, failure)
            assert state["calls"] == len(with_model) + 1, (kept, failure, state)
    # ... and one that stays: nothing is written, and the command says what failed
    os.remove(again)

    def refused(*a, **kw):
        raise BlockingIOError(11, "Resource temporarily unavailable")

    for kept in (True, False):
        try:
            with copies(kept), changed(scorer, run_tmscore=refused), changed(R, SCORE_WAIT=0.0):
                R.rescore("r", runs)
            assert False, "a failure of the examiner's own was written down"
        except SystemExit as ex:
            assert re.search(r": M[13]: its model could not be scored in 3 tries: BlockingIOError\(11, 'Resource temporarily unavailable'\)\. That is a failure of the examiner's "
                             r"own, and no score of the model: nothing is written", str(ex)), ex
        assert not os.path.exists(again) and not [x for x in os.listdir(os.path.join(rd, "sessions")) if x.endswith(".rescored.pdb")], (kept, os.listdir(os.path.join(rd, "sessions")))
    # the program fails on every model by itself (it ends with a code): zeros with the rescoring's own error, counted; the command ends with exit code 1
    stand_in = os.path.join(d, "TMscore")
    with open(stand_in, "w") as f:
        f.write("#!/bin/sh\nexit 3\n")
    os.chmod(stand_in, 0o755)
    failed = "the TM-score program ended with exit code 3"
    with changed(scorer, TMSCORE_BIN=stand_in), changed(R, SCORE_WAIT=0.0):
        said, printed = None, io.StringIO()
        with contextlib.redirect_stdout(printed):
            try:
                cli_run.cmd_rescore(argparse.Namespace(runs=["r"], runs_dir=runs))
            except SystemExit as ex:
                said = str(ex)
    record, now = json.loads(printed.getvalue()), {x["unit"]: x for x in rows(d, "r", "units_rescored.jsonl")}
    assert record["units_with_error"] == record["failed"] == len(with_model) and record["largest_gdt_ts_difference"] == max(truth[u]["gdt_ts"] for u in with_model), record
    assert said and f"r: {len(with_model)} of its units" in said and "`error` says why" in said, said
    for u, x in now.items():
        assert (x["gdt_ts"], x["tm"], x["gdt_ts_recorded"], x["error"]) == (0.0, 0.0, truth[u]["gdt_ts"], failed if u in with_model else None), x
        assert x["lddt"] == truth[u]["lddt"], "the lDDT needs no program"
    # ... where the run had recorded that failure too (the model's own doing then): counted, and no failure of the rescoring
    with open(os.path.join(rd, "units.jsonl"), "w") as f:
        f.writelines(json.dumps(dict(r, gdt_ts=0.0, tm=0.0, error=failed) if r["model"] else r) + "\n" for r in truth.values())
    printed = io.StringIO()
    with changed(scorer, TMSCORE_BIN=stand_in), changed(R, SCORE_WAIT=0.0), contextlib.redirect_stdout(printed):
        cli_run.cmd_rescore(argparse.Namespace(runs=["r"], runs_dir=runs))       # (it ends well: no SystemExit)
    record = json.loads(printed.getvalue())
    assert record["units_with_error"] == len(with_model) and "failed" not in record and record["largest_gdt_ts_difference"] == 0, record


def left_by_the_session(d, what):
    """A run of M1, M2 and M3 (whose session leaves no model) in which the session of M1 left its model so: `as written`;
    `no structure` (with a residue of 120 atoms, which no reader takes for a protein's); `unreadable` (a file the
    examiner cannot open). -> (the run's name, {unit: its line})"""
    ds, real, name = os.path.join(d, "madeup"), R.score_for_a_run, what.replace(" ", "_")
    ag = T.agent(d, "plan", plan={"M3": "none", "*": "model"})

    def score(model, rec, out, *more, **kw):                             # (when the session has ended, before its model is scored)
        if model and rec["target"] == "M1" and out.endswith(".scored.pdb"):
            if what == "no structure":
                with open(model) as f:
                    text = f.read()
                with open(model, "w") as f:
                    f.write("".join("ATOM  %5d %-4s ALA A   1    %8.3f%8.3f%8.3f  1.00  0.00           C\n" % (9000 + i, "Q%03d" % i, 0.5 * i, 0.0, 0.0) for i in range(120)) + text)
            elif what == "unreadable":
                os.chmod(model, 0)
        return real(model, rec, out, *more, **kw)

    with changed(R, score_for_a_run=score):
        T.run(name, ag, d, T.dataset(d) if not os.path.isdir(ds) else ds, only=["M1", "M2", "M3"], rerun="none")
    return name, {r["unit"]: r for r in rows(d, name)}


def test_scoring_a_run_again_where_a_reference_is_not_on_the_machine():
    """`dfb rescore` on a checkout whose reference structures were never fetched. The missing file was read as a failure of
    the examiner's own: tried three times with the waits between, and then said without the file, with advice for a
    machine short of processes. The command ends at once, with the units that lack a reference, before a model is
    scored. The reference of a target whose session left no model is not asked for: nothing is scored against it."""
    T.needs_run()
    d = T.scratch("safety_rescore_reference")
    name, truth = left_by_the_session(d, "as written")
    runs, calls, program = os.path.join(d, "runs"), [], scorer.run_tmscore
    again = os.path.join(runs, name, "units_rescored.jsonl")
    for unit, missed in (("M3-D1", False), ("M2-D2", True)):
        ref = os.path.join(d, "madeup", "references", unit + ".pdb")
        os.rename(ref, ref + ".away")
        try:
            with changed(scorer, run_tmscore=lambda *a, **kw: calls.append(a) or program(*a, **kw)), changed(R, SCORE_WAIT=0.0):
                record = R.rescore(name, runs)
            assert not missed and record["largest_gdt_ts_difference"] == 0 and len(calls) == 3, f"the reference of {unit} is not there: {record}"
        except SystemExit as ex:
            assert missed and str(ex).startswith(os.path.join(runs, name) + ": 1 reference structures") and "e.g. M2-D2." in str(ex) and "datasets/README.md" in str(ex), ex
            assert not calls and not os.path.exists(again), "no model was scored and nothing is written"
        finally:
            os.rename(ref + ".away", ref)
            calls.clear()
            if os.path.exists(again):
                os.remove(again)


def test_scoring_a_run_again_a_model_that_the_run_could_not_read_is_its_zero_again():
    """`dfb rescore` and a model the scorer cannot read. One that is no structure (a residue of more than a hundred atoms)
    once ended the command with a traceback: it is the model's zero with the error, as in the lines of the run. One
    that its session left unreadable is the model's zero in those lines too, and was called a failure of the
    examiner's own here, with the advice to start the command again elsewhere: such a run could be scored again on no
    machine. A model that the run could read and this command cannot stays what it is: no doing of the session."""
    T.needs_run()
    d = T.scratch("safety_rescore_models")
    runs = os.path.join(d, "runs")
    plain, truth = left_by_the_session(d, "as written")
    name, lines = left_by_the_session(d, "no structure")
    no_protein = "ValueError('more than 100 atoms in residue 1: this is no model of a protein')"
    assert (lines["M1-D1"]["gdt_ts"], lines["M1-D1"]["model"], lines["M1-D1"]["error"]) == (0.0, True, no_protein) and lines["M2-D1"]["error"] is None, lines["M1-D1"]
    record = R.rescore(name, runs)
    now = {r["unit"]: r for r in rows(d, name, "units_rescored.jsonl")}
    assert (record["units_with_error"], record["largest_gdt_ts_difference"]) == (1, 0) and "failed" not in record and (now["M1-D1"]["gdt_ts"], now["M1-D1"]["error"]) == (0.0, no_protein), record
    assert all(now[u]["gdt_ts"] == truth[u]["gdt_ts"] for u in ("M2-D1", "M2-D2", "M3-D1")), "the other models have their scores"
    if os.geteuid() == 0:
        T.skip("root reads every file: the two cases of a model that cannot be opened are left out (the case before them passed)")
    name, lines = left_by_the_session(d, "unreadable")
    denied = "PermissionError(13, 'Permission denied')"
    try:
        assert (lines["M1-D1"]["gdt_ts"], lines["M1-D1"]["model"], lines["M1-D1"]["error"]) == (0.0, True, denied) and not os.path.exists(os.path.join(runs, name, "sessions", "t000.scored.pdb")), lines["M1-D1"]
        with changed(R, SCORE_WAIT=0.0):
            record = R.rescore(name, runs)
        now = {r["unit"]: r for r in rows(d, name, "units_rescored.jsonl")}
        assert (record["units_with_error"], record["largest_gdt_ts_difference"]) == (1, 0) and "failed" not in record and (now["M1-D1"]["gdt_ts"], now["M1-D1"]["error"]) == (0.0, denied), record
        assert all(now[u]["gdt_ts"] == truth[u]["gdt_ts"] for u in ("M2-D1", "M2-D2", "M3-D1")) and not [x for x in os.listdir(os.path.join(runs, name, "sessions")) if "rescored" in x]
    finally:
        os.chmod(os.path.join(runs, name, "sessions", "t000", "model.pdb"), 0o644)
    # the run scored the model, and this command cannot open it (the kept copy is not there either): nothing is written, and it is no zero of the session
    os.rename(os.path.join(runs, plain, "sessions", "t000.scored.pdb"), os.path.join(d, "t000.scored.pdb"))
    os.chmod(os.path.join(runs, plain, "sessions", "t000", "model.pdb"), 0)
    try:
        with changed(R, SCORE_WAIT=0.0):
            R.rescore(plain, runs)
        assert False, "a model that cannot be read here was given the session's zero"
    except SystemExit as ex:
        assert ": M1: " in str(ex) and "Permission denied" in str(ex) and "nothing is written" in str(ex) and not os.path.exists(os.path.join(runs, plain, "units_rescored.jsonl")), ex
    finally:
        os.chmod(os.path.join(runs, plain, "sessions", "t000", "model.pdb"), 0o644)


def test_the_cost_of_a_run_counts_each_session_once():
    """summary.json: `cost_usd` is the sum over the sessions. A target of two units has two lines, and each carries the cost
    of its one session."""
    d = T.scratch("safety_cost_once")
    line = lambda u, t, cost: dict(unit=u, target=t, gdt_ts=50.0, tm=0.5, lddt=40.0, model=True, atoms_per_residue=7.5, minutes=10.0, cost_usd=cost)      # noqa: E731
    with open(os.path.join(d, "units.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in (line("M1-D1", "M1", 1.0), line("M2-D1", "M2", 2.0), line("M2-D2", "M2", 2.0)))
    assert R.summarise(d)["cost_usd"] == 3, f"sessions of 1 and 2 dollars: {R.summarise(d)['cost_usd']}"


def test_a_run_whose_only_evaluator_is_physics_has_no_reports_on_the_versions():
    """The reports of the evaluators on every version of a model leave the physics evaluator out (minutes for each model).
    With no other evaluator there is nothing to report: nothing is written, and no version counts as reported."""
    d = T.scratch("safety_physics_only")
    trace = os.path.join(d, "t000.trace")
    os.makedirs(os.path.join(trace, "models"))
    with open(os.path.join(trace, "models", "v001.pdb"), "w") as f:
        f.write(T.pdb("A" * 20))
    with open(os.path.join(trace, "models", "index.jsonl"), "w") as f:
        f.write(json.dumps(dict(file="v001.pdb", name="model.pdb", t=5.0, bytes=1, atoms=80)) + "\n")
    assert R.evaluate_versions(trace, ["physics"]) == 0 and not os.path.exists(os.path.join(trace, "evaluations_all")), os.listdir(trace)


def test_lines_of_a_model_that_could_not_be_scored_are_counted_and_said():
    """A model that cannot be read is the session's own doing: zero. Nothing but the field `error` of its lines said that
    such a zero is no measure of a structure: not the progress line, not the summary."""
    T.needs_run()
    d = T.scratch("safety_errors")
    ds, ag = T.dataset(d), T.agent(d, "model")
    real = scorer.evaluate

    def unreadable(scored, reference, ranges=None, chain=None):          # (as a model with a coordinate that is no number is to the reader)
        if os.path.basename(reference) == "M2-D1.pdb" and scored.endswith(".scored.pdb"):
            raise ValueError("could not convert string to float: '********'")
        return real(scored, reference, ranges, chain)

    said = []
    with changed(scorer, evaluate=unreadable):
        summary = T.run("r", ag, d, ds, only=["M1", "M2"], n_concurrent=1, say=said.append)
    by = {r["unit"]: r for r in rows(d, "r")}
    assert (by["M2-D1"]["gdt_ts"], by["M2-D1"]["model"]) == (0.0, True) and by["M2-D1"]["error"].startswith("ValueError(") and by["M2-D2"]["gdt_ts"] > 0 and by["M2-D2"]["error"] is None, by["M2-D1"]
    assert summary["units_with_error"] == 1 and T.read_json(os.path.join(T.run_dir(d, "r"), "summary.json"))["units_with_error"] == 1, summary
    assert "[zero on 1 of 2 units because the model could not be scored there: ValueError(" in said[1] and "[zero on" not in said[0], said
    line = lambda t, **more: dict(dict(unit=f"{t}-D1", target=t, gdt_ts=50.0, tm=0.5, model=True, minutes=1.0, cost_usd=0), **more)      # noqa: E731
    with open(os.path.join(d, "units.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in (line("M1"), line("M2", error=None), line("M3", error=""), line("M4", gdt_ts=0.0, error="TimeoutExpired(...)")))
    assert R.summarise(d)["units_with_error"] == 1
    with open(os.path.join(d, "units.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in (line("M1"), line("M2", error=None)))
    assert "units_with_error" not in R.summarise(d), "a run without such a line says nothing of it, as the runs before did"


# ------------------------------------------------------------------------------------------------ the reading of a session's end
def test_whatever_the_reading_of_a_sessions_end_runs_into_its_lines_are_written():
    """ending() reads what a session printed and left. Where it raised, the run ended there: the lines of that target were
    never written, the sessions that waited were not started, and every start of the run ended at the same place."""
    T.needs_run()
    d = T.scratch("safety_ending")
    ds = T.dataset(d)
    ag = T.agent(d, "plan", plan={"M2": "connection", "*": "model"})
    real = R.ending

    def breaks(trace, res, *more, **kw):                                 # the reading fails for one session (the second target's) and for no other
        if os.path.basename(trace) == "t001.trace":
            raise RecursionError("maximum recursion depth exceeded while decoding a JSON array from a unicode string")
        return real(trace, res, *more, **kw)

    said = []
    with changed(R, ending=breaks):
        summary = T.run("r", ag, d, ds, only=["M1", "M2", "M3"], n_concurrent=1, say=said.append)
        by = {r["unit"]: r for r in rows(d, "r")}
        assert sorted(by) == ["M1-D1", "M2-D1", "M2-D2", "M3-D1"] and summary == T.read_json(os.path.join(T.run_dir(d, "r"), "summary.json")), "every target has its lines, and the run its summary"
        for u in ("M2-D1", "M2-D2"):
            assert (by[u]["model"], by[u]["gdt_ts"], by[u]["ending"]) == (False, 0.0, "agent") and "retry" not in by[u], by[u]
            assert by[u]["after_session_errors"] == ["how the session ended: RecursionError: maximum recursion depth exceeded while decoding a JSON array from a unicode string"], by[u]
        assert by["M1-D1"]["ending"] == by["M3-D1"]["ending"] == "model" and "after_session_errors" not in by["M1-D1"] and by["M3-D1"]["gdt_ts"] > 0, "the others are scored as ever"
        assert T.read_json(os.path.join(T.run_dir(d, "r"), "sessions", "t001.trace", "result.json"))["ending"] == "agent" and not [x for x in said if "run again" in x], said
        # the same run started again, and a second attempt asked for by hand: the reading is the one of the first start, and ends nothing
        before = rows(d, "r")
        T.run("r", ag, d, ds, only=["M1", "M2", "M3"], say=said.append)
        assert rows(d, "r") == before and not os.path.exists(os.path.join(T.run_dir(d, "r"), "reruns.json"))
        T.run("r", ag, d, ds, only=["M1", "M2", "M3"], again=["M2"], why="the reading of its end failed", say=said.append)
        assert [r["retry"] for r in rows(d, "r") if r["target"] == "M2"] == ["by hand", "by hand"], "by hand it is run again: it had no model"


def test_a_line_of_output_that_no_reader_can_take_ends_no_run():
    """The case that was seen: one line of a session's output, JSON nested deeper than the reader of a closing record goes."""
    T.needs_run()
    d = T.scratch("safety_deep")
    ds = T.dataset(d)
    tool = json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}]}})
    ag = agent(d, {"M2": dict(print=[tool], deep=20000, closing=False, exit=1), "*": dict(model=0.6)})      # (it worked, printed the line and ended without a closing record)
    summary = T.run("r", ag, d, ds, only=["M1", "M2"], rerun="none")
    by = {r["unit"]: r for r in rows(d, "r")}
    assert sorted(by) == ["M1-D1", "M2-D1", "M2-D2"] and summary["targets_without_model"] == 1 and os.path.isfile(os.path.join(T.run_dir(d, "r"), "summary.json")), sorted(by)
    assert (by["M2-D1"]["model"], by["M2-D1"]["gdt_ts"], by["M2-D1"]["ending"]) == (False, 0.0, "agent") and by["M1-D1"]["gdt_ts"] > 0, by["M2-D1"]


# ------------------------------------------------------------------------------------------------ a session with a model
def test_a_session_with_a_scored_model_is_never_run_again():
    """The rule: only a session that ended WITHOUT a model is run a second time. Whether it has one is what the score
    says (model.pdb at the top of its workspace). The rule once asked the trace instead, which keeps no version of a
    model file above 20 MB: such a session was scored AND run again when it ended with one of the rule's endings."""
    T.needs_run()
    d = T.scratch("safety_model")
    ds = T.dataset(d)
    broke = dict(closing={"is_error": True, "result": "API Error: Connection error."}, exit=1)
    ag = agent(d, {"M1": dict(broke, model=0.6, remarks=21), "M2": dict(broke), "*": dict(model=0.6)})
    said = []
    T.run("r", ag, d, ds, only=["M1", "M2", "M3"], say=said.append)
    by = {r["target"]: r for r in rows(d, "r")}
    trace = os.path.join(T.run_dir(d, "r"), "sessions", "t000.trace")
    assert os.path.getsize(os.path.join(T.run_dir(d, "r"), "sessions", "t000", "model.pdb")) > 21e6 and not [x for x in os.listdir(os.path.join(trace, "models")) if x.endswith(".pdb")], \
        "the trace keeps no version of a model file of this size"
    assert (by["M1"]["model"], by["M1"]["ending"], by["M1"]["versions"]) == (True, "model", 0) and by["M1"]["gdt_ts"] > 0 and "retry" not in by["M1"], by["M1"]
    assert by["M2"]["retry"] == "infrastructure" and "retry" not in by["M3"], "the session without a model that ended the same way is run again, as the rule says"
    assert T.read_json(os.path.join(T.run_dir(d, "r"), "reruns.json")).keys() == {"M2"} and [x for x in said if "run again" in x] == ["r: 1 sessions are run again (M2: infrastructure)", said[-1]], said
    # by hand: the same test
    said.clear()
    T.run("r", ag, d, ds, only=["M1", "M2", "M3"], again=["M1"], why="a second look", say=said.append)
    assert said == ["r M1: has a model: not run again (a session that delivered a model stands)"], said
    # a session that an earlier start scored: the `model` of its lines decides, whatever its trace kept
    T.run("early", ag, d, ds, only=["M1"], rerun="none")
    said.clear()
    T.run("early", ag, d, ds, only=["M1"], say=said.append)
    assert said == [] and len(rows(d, "early")) == 1 and not os.path.exists(os.path.join(T.run_dir(d, "early"), "reruns.json")), said


def test_the_mark_of_a_safeguard_is_never_the_sessions_own_words():
    """`safeguard` in a session's lines and `sessions_stopped_by_safeguard` in the summary were set from the session's last
    words: an agent that wrote about safeguards, or of a biological risk it did not see, was counted as stopped by a provider."""
    T.needs_run()
    d = T.scratch("safety_mark")
    ds = T.dataset(d)
    ag = agent(d, {"M1": dict(model=0.6, closing={"result": "Done. No safeguard was needed: I see no biological risk in this protein."}),
                   "M2": dict(closing={"is_error": True, "result": "API Error: The model's safeguards flagged this message."}, exit=1), "*": dict(model=0.6)})
    summary = T.run("r", ag, d, ds, only=["M1", "M2", "M3"], rerun="none")
    marked = {r["target"]: (r["model"], r["ending"], r["safeguard"]) for r in rows(d, "r")}
    assert marked == {"M1": (True, "model", False), "M2": (False, "safeguard", True), "M3": (True, "model", False)}, marked
    assert summary["sessions_stopped_by_safeguard"] == 1, summary["sessions_stopped_by_safeguard"]


# ------------------------------------------------------------------------------------------------ the versions of a model
def test_which_versions_of_a_model_are_worked_on_and_in_which_order():
    assert R.spread(0) == [] and R.spread(1) == [0] and R.spread(2) == [1, 0] and R.spread(5) == [4, 0, 2, 1, 3]
    for n in (3, 7, 50, 175, R.VERSIONS):                                # as many as are worked on, or fewer: every one, once
        assert sorted(R.spread(n)) == list(range(n)) and R.spread(n)[0] == n - 1, n
    assert R.VERSIONS >= 175, "the most a published session kept: none of them is touched by the bound"
    for n, most in ((201, 200), (1000, 200), (2880, 200), (9600, 200), (12, 5), (12, 1), (13, 2)):
        places = R.spread(n, most)
        assert len(places) == len(set(places)) == most and places[0] == n - 1 and (most == 1 or places[1] == 0), (n, most, places[:5])
        gaps = [b - a for a, b in zip(sorted(places), sorted(places)[1:])]
        assert not gaps or max(gaps) - min(gaps) <= 1, f"{most} of {n} versions are spread evenly over the session: gaps from {min(gaps)} to {max(gaps)}"
        for cut in (3, 5, 9, 17, 33):                                    # where the work is cut off, what is done is spread over the session too
            done = sorted(places[:cut])
            if len(done) == cut:
                steps = [b - a for a, b in zip(done, done[1:])]
                assert max(steps) <= 2 * min(steps) + 2, (n, most, cut, done)
    assert R.spread(12, None) == R.spread(12) and R.spread(12, 0) == [11], "the last version is always among them"


def made_trace(d, rec, n):
    """A trace with n versions of a model of this target, each bent at another residue, as a session's watch keeps them."""
    trace = os.path.join(d, "t000.trace")
    os.makedirs(os.path.join(trace, "models"))
    with open(os.path.join(trace, "models", "index.jsonl"), "w") as f:
        for k in range(1, n + 1):
            text = T.pdb(rec["sequence"], 3 + 2 * k) + "TER\nEND\n"
            with open(os.path.join(trace, "models", f"v{k:03d}.pdb"), "w") as g:
                g.write(text)
            f.write(json.dumps(dict(file=f"v{k:03d}.pdb", name="model.pdb", t=round(4.1 * k, 1), bytes=len(text), atoms=text.count("\nATOM"))) + "\n")
    return trace


def test_the_versions_that_are_scored_are_bounded_in_number_and_in_time():
    T.needs_scorer()
    from dfbench import datasets
    d = T.scratch("safety_versions")
    rec = [r for r in datasets.load(T.dataset(d)) if r["target"] == "M5"][0]
    trace = made_trace(d, rec, 12)
    every = R.score_versions(trace, rec)
    assert [v["file"] for v in every] == [f"v{k:03d}.pdb" for k in range(1, 13)] and every == T.read_jsonl(os.path.join(trace, "versions.jsonl")), "within the bounds: every version, in the order they were written"
    assert len({v["gdt_ts"] for v in every}) > 6 and all(v["minute"] == round(v["t"] / 60, 1) and list(v["units"]) == ["M5-D1"] for v in every)
    with changed(R, VERSIONS=5):
        some = R.score_versions(trace, rec)
    assert [v["file"] for v in some] == [f"v{k + 1:03d}.pdb" for k in sorted(R.spread(12, 5))] == ["v001.pdb", "v004.pdb", "v007.pdb", "v009.pdb", "v012.pdb"], [v["file"] for v in some]
    assert some == [v for v in every if v["file"] in {x["file"] for x in some}] == T.read_jsonl(os.path.join(trace, "versions.jsonl")), "the scores are the same, of fewer versions"
    with changed(R, VERSIONS_SECONDS=-1):                                # the time is used as soon as the first is done: the last version, and no other
        assert [v["file"] for v in R.score_versions(trace, rec)] == ["v012.pdb"]
    assert R.versions_kept(trace) == open(os.path.join(trace, "models", "index.jsonl")).read().splitlines() and R.versions_kept(os.path.join(d, "no-such-trace")) == []
    assert R.not_all("scores of the versions", 200, 2880) == f"scores of the versions: 200 of the 2880 versions, spread over the session (at most {R.VERSIONS} are)"
    assert R.not_all("x", 3, 12) == f"x: 3 of the 12 versions, spread over the session (the time for them, {R.VERSIONS_SECONDS} s, was used)"
    assert "at most" in R.not_all("x", 3, 2880) and "the time for them" in R.not_all("x", 3, 2880)
    # a version whose scoring fails by the examiner's own doing has no line (a zero would be a model the session never wrote), and that is said
    real, calls = scorer.evaluate, []

    def refused(scored, reference, ranges=None, chain=None):
        calls.append(os.path.basename(scored))
        if os.path.basename(scored) == "v007.scored":
            raise BlockingIOError(11, "Resource temporarily unavailable")
        return real(scored, reference, ranges, chain)

    failed = []
    with changed(scorer, evaluate=refused), changed(R, SCORE_WAIT=0.0):
        rest = R.score_versions(trace, rec, failed)
    assert rest == [v for v in every if v["file"] != "v007.pdb"] == T.read_jsonl(os.path.join(trace, "versions.jsonl")) and calls.count("v007.scored") == 2, [v["file"] for v in rest]
    assert failed == ["v007.pdb: its model could not be scored in 2 tries: BlockingIOError(11, 'Resource temporarily unavailable')"], failed
    assert R.not_all("scores of the versions", 11, 12, 1) == "scores of the versions: 11 of the 12 versions, spread over the session (1 could not be scored by a failure of the examiner's own)"
    assert R.not_all("x", 3, 12, 1) == f"x: 3 of the 12 versions, spread over the session (the time for them, {R.VERSIONS_SECONDS} s, was used; 1 could not be scored by a failure of the examiner's own)"


def test_the_evaluators_reports_are_of_the_same_bounded_number_of_versions():
    """The evaluators' reports on the versions of a model, of the same versions as are scored (the test above). They are
    made with the Python of the sessions."""
    if not os.path.isfile(os.path.join(C.RUNTIME, "bin", "python")):
        T.skip(f"the Python of the sessions is not on this machine (RUNTIME = {C.RUNTIME}; `dfb doctor`): the evaluators' reports are made with it")
    from dfbench import datasets
    d = T.scratch("safety_versions_reports")
    rec = [r for r in datasets.load(T.dataset(d)) if r["target"] == "M5"][0]
    trace = made_trace(d, rec, 12)
    with changed(R, VERSIONS=5):
        assert R.evaluate_versions(trace, ["geometry", "physics"]) == 5
    assert sorted(os.listdir(os.path.join(trace, "evaluations_all"))) == ["v001.txt", "v004.txt", "v007.txt", "v009.txt", "v012.txt"]
    assert "===== geometry =====" in open(os.path.join(trace, "evaluations_all", "v012.txt")).read()


def test_a_session_says_in_its_lines_which_of_its_versions_were_scored():
    """A real session that writes two versions of its model, in a run that scores one version of a session at most."""
    T.needs_run()
    d = T.scratch("safety_versions_run")
    ds, ag = T.dataset(d), T.agent(d, "trace")
    with changed(R, VERSIONS=1):
        T.run("one", ag, d, ds, only=["M2"])
    T.run("all", ag, d, ds, only=["M2"])
    one, every = rows(d, "one"), rows(d, "all")
    kept = sorted(x for x in os.listdir(os.path.join(T.run_dir(d, "one"), "sessions", "t001.trace", "models")) if x.endswith(".pdb"))
    assert kept == ["v001.pdb", "v002.pdb"], kept
    for r in one:
        assert (r["versions"], r["versions_scored"], r["after_session_errors"]) == (2, 1, ["scores of the versions: 1 of the 2 versions, spread over the session (at most 1 are)"]), r
        assert r["best_version_gdt_ts"] == r["gdt_ts"], "the one that is scored is the last version: the model the session ended with"
    assert [v["file"] for v in T.read_jsonl(os.path.join(T.run_dir(d, "one"), "sessions", "t001.trace", "versions.jsonl"))] == ["v002.pdb"]
    for r in every:
        assert r["versions"] == 2 and "versions_scored" not in r and "after_session_errors" not in r, r
    assert [(r["unit"], r["gdt_ts"]) for r in one] == [(r["unit"], r["gdt_ts"]) for r in every], "the score of the final model is never left out"
    # the best version of a unit is the best of the versions that were scored (the two differ on the first unit of M2: the first bends there, the second does not)
    scored = T.read_jsonl(os.path.join(T.run_dir(d, "all"), "sessions", "t001.trace", "versions.jsonl"))
    assert len(scored) == 2 and scored[0]["units"]["M2-D1"] < scored[1]["units"]["M2-D1"], scored
    for r in every:
        assert r["best_version_gdt_ts"] == max(v["units"][r["unit"]] for v in scored), (r["unit"], r["best_version_gdt_ts"], [v["units"][r["unit"]] for v in scored])


def test_a_version_the_examiner_could_not_score_is_said_in_the_lines_of_its_session():
    T.needs_run()
    d = T.scratch("safety_versions_failed")
    ds, ag = T.dataset(d), T.agent(d, "trace")
    real = scorer.evaluate

    def refused(scored, reference, ranges=None, chain=None):
        if os.path.basename(scored) == "v001.scored":
            raise MemoryError()
        return real(scored, reference, ranges, chain)

    with changed(scorer, evaluate=refused), changed(R, SCORE_WAIT=0.0):
        summary = T.run("r", ag, d, ds, only=["M2"])
    for r in rows(d, "r"):
        assert (r["versions"], r["versions_scored"], r["model"]) == (2, 1, True) and r["gdt_ts"] > 0 and r["error"] is None, r
        assert r["after_session_errors"] == ["scores of the versions: 1 of the 2 versions, spread over the session (1 could not be scored by a failure of the examiner's own): "
                                             "v001.pdb: its model could not be scored in 2 tries: MemoryError()"], r["after_session_errors"]
    assert [v["file"] for v in T.read_jsonl(os.path.join(T.run_dir(d, "r"), "sessions", "t001.trace", "versions.jsonl"))] == ["v002.pdb"] and "units_with_error" not in summary


# ------------------------------------------------------------------------------------------------ large files, after a session
def big(path, megabytes):
    with open(path, "wb") as f:
        f.write(b"x" * int(megabytes * 1e6))


def test_large_files_of_a_sessions_private_directory_are_removed_too():
    """`--prune-mb` went through the workspace only. A session writes its home and its temporary files under the same
    limit on a file's size: the same files can lie there, and they stayed, and went home with the run."""
    d = T.scratch("safety_prune")
    wd, tr, private, data = (os.path.join(d, x) for x in ("t000", "t000.trace", "t000.private", "data"))
    for x in (wd, tr, data, os.path.join(private, "home", ".cache"), os.path.join(private, "tmp"), os.path.join(private, "cfg")):
        os.makedirs(x)
    big(os.path.join(data, "db.ffdata"), 3)                              # the data: never touched, through whatever link
    os.symlink(data, os.path.join(private, "home", "data"))
    os.symlink(os.path.join(data, "db.ffdata"), os.path.join(private, "tmp", "db_link"))
    big(os.path.join(wd, "model.pdb"), 3)
    big(os.path.join(wd, "search.tmp"), 2.5)
    big(os.path.join(private, "home", ".cache", "weights.bin"), 4)
    big(os.path.join(private, "home", "model.pdb"), 3)                   # (the model that counts is the one at the top of the workspace)
    big(os.path.join(private, "tmp", "scratch.dat"), 2.1)
    big(os.path.join(private, "cfg", "settings.json"), 0.1)
    big(os.path.join(private, "home", "history.jsonl"), 1.9)
    gone = R.prune(wd, tr, 2, private)
    names = sorted(g["file"] for g in gone)
    assert names == ["../t000.private/home/.cache/weights.bin", "../t000.private/home/model.pdb", "../t000.private/tmp/scratch.dat", "search.tmp"], names
    assert all(not os.path.exists(os.path.join(wd, n)) for n in names) and sorted(g["bytes"] for g in gone) == [2_100_000, 2_500_000, 3_000_000, 4_000_000]
    assert sorted(os.listdir(os.path.join(private, "home"))) == [".cache", "data", "history.jsonl"] and os.listdir(os.path.join(private, "cfg")) == ["settings.json"], "what is smaller stays"
    assert os.path.getsize(os.path.join(data, "db.ffdata")) == 3_000_000 and os.path.islink(os.path.join(private, "tmp", "db_link")) and os.path.getsize(os.path.join(wd, "model.pdb")) == 3_000_000
    note = T.read_json(os.path.join(tr, "pruned.json"))
    assert note["bytes"] == 11_600_000 and sorted(x["file"] for x in note["removed"]) == names, note
    assert R.prune(wd, tr, 2, private) == [] and R.prune(wd, tr, 2) == [] and R.prune(wd, tr, 2, os.path.join(d, "no-such-directory")) == []
    # a private directory that is a link is not gone through (a copy of a run put together from parts links them)
    elsewhere = os.path.join(d, "elsewhere")
    os.makedirs(elsewhere)
    big(os.path.join(elsewhere, "kept.bin"), 3)
    os.symlink(elsewhere, os.path.join(d, "t001.private"))
    os.makedirs(os.path.join(d, "t001"))
    assert R.prune(os.path.join(d, "t001"), tr, 2, os.path.join(d, "t001.private")) == [] and os.path.getsize(os.path.join(elsewhere, "kept.bin")) == 3_000_000


def test_the_record_of_a_chat_that_the_tables_read_is_never_pruned():
    """The tables tell a Gemini CLI session that ended on an answer without content from the program's own record of the
    chat, which lies in the session's private directory (dfbench/report/sessions.py, empty_answer). `--prune-mb` removed
    it with the other large files there, and the tables no longer told it (of the published sessions of that kind, 28
    have a record above 1 MB). That one kind of file stays; every other is pruned as before, beside it too."""
    from dfbench.report import sessions as RS
    d = T.scratch("safety_prune_chat")
    wd, tr, private = (os.path.join(d, x) for x in ("t000", "t000.trace", "t000.private"))
    tmp = os.path.join(private, "home", ".gemini", "tmp")
    for x in (wd, tr, os.path.join(tmp, "3f2a9c", "chats"), os.path.join(tmp, ".cache", "chats")):
        os.makedirs(x)
    record = os.path.join(tmp, "3f2a9c", "chats", "session-2020-01-01T00-00-1a2b.jsonl")
    with open(record, "w") as f:                                         # a long chat, and at its end an answer of the model without content
        f.write(json.dumps(dict(type="user", content="x" * 3_000_000)) + "\n" + json.dumps(dict(type="gemini", content="", tokens=dict(output=0))) + "\n")
    others = [os.path.join(tmp, "3f2a9c", "chats", "notes.jsonl"), os.path.join(tmp, "3f2a9c", "chats", "session-1.json"), os.path.join(tmp, "3f2a9c", "session-1.jsonl"),
              os.path.join(tmp, ".cache", "chats", "session-1.jsonl"), os.path.join(private, "home", "session-1.jsonl")]      # (none of them is read by the tables)
    for p in others:
        big(p, 2.5)
    assert RS.empty_answer(private) == "empty", "what the tables tell of the session before"
    gone = R.prune(wd, tr, 2, private)
    assert os.path.getsize(record) > 3_000_000 and RS.empty_answer(private) == "empty", "the record stays, and the tables tell what they told before"
    assert sorted(g["file"] for g in gone) == sorted(os.path.relpath(p, wd) for p in others) and not any(os.path.exists(p) for p in others), gone
    assert R.prune(wd, tr, 2, private) == [] and os.path.exists(record)


def test_a_run_removes_the_large_files_a_session_left_in_its_home():
    T.needs_run()
    d = T.scratch("safety_prune_run")
    ds = T.dataset(d)
    ag = agent(d, {"*": dict(model=0.6, private=1.2)})
    summary = T.run("r", ag, d, ds, only=["M1"], prune_mb=1)
    private = os.path.join(T.run_dir(d, "r"), "sessions", "t000.private")
    note = T.read_json(os.path.join(T.run_dir(d, "r"), "sessions", "t000.trace", "pruned.json"))
    assert sorted(x["file"] for x in note["removed"]) == ["../t000.private/home/big.bin", "../t000.private/tmp/big.bin"] and note["bytes"] == 2_400_000, note
    assert not os.path.exists(os.path.join(private, "home", "big.bin")) and not os.path.exists(os.path.join(private, "tmp", "big.bin"))
    row = rows(d, "r")[0]
    assert row["model"] and row["gdt_ts"] > 0 and "after_session_errors" not in row and summary["targets_without_model"] == 0
    T.run("kept", ag, d, ds, only=["M1"])                                # without the option everything stays
    assert os.path.getsize(os.path.join(T.run_dir(d, "kept"), "sessions", "t000.private", "home", "big.bin")) == 1_200_000


def test_no_published_session_kept_more_versions_than_are_scored():
    roots = [x for k in ("DFB_EARLIER_RUNS", "DFB_EARLIER_RUNS_CASP12") for x in (os.environ.get(k) or "").split(os.pathsep) if x and os.path.isdir(x)]
    if not roots:
        T.skip("DFB_EARLIER_RUNS is not set: it names the directory of the published runs (DFB_EARLIER_RUNS_CASP12: that of the CASP12 runs)")
    most, sessions = (0, ""), 0
    for root in roots:
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name, "units.jsonl")
            for line in open(path) if os.path.isfile(path) else []:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                sessions += 1
                most = max(most, (r.get("versions") or 0, f"{name} {r.get('target')}"))
    print(f"{sessions} unit lines of the published runs: the most versions a session kept is {most[0]} ({most[1]}); {R.VERSIONS} are scored")
    assert sessions > 1000 and 0 < most[0] <= R.VERSIONS, most


if __name__ == "__main__":
    T.main(globals())
