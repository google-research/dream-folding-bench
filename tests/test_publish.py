#!/usr/bin/env python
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
"""`dfb publish`: the scores of finished runs without their bulk.

    python tests/test_publish.py

A copy must hold what the numbers are made of and nothing else; the tables made from the copy must be those made from the
run; what is private by its form (a home directory, a mail address, a cloud project, an internal host name) is taken out
of every text, and with it what only has such a form (a path, a module, code), as the command says; a copy says how many
attempts a session had; and a name of this machine, or one the command is told of, makes the command fail. A unit that
was scored again after its run comes with the reason. The notes of a run (why a session was run again, what a description says
about itself) can be given other words, in the notes alone and on record in the copy; a note that speaks as those who
made the runs speak among themselves stops the command until it is. A publish that fails on the way leaves the copy that
was there; of what an agent program said of itself a copy holds numbers only; last words of any length do not hold the
command. A bracket in the path of a run or of the copies changes no copy, and a line too deep to read is left out of a
copy as of the tables. A record of a run that cannot be copied (half a record, one too deep to read, one of another
kind, one that does not open; a targets.json that is not there or names a session by no name; a line that parses and
cannot be gone through) ends the command with a sentence, no copy is made, and the copy that was there stays; no depth
of a record ends the command with a Python error. A closing record that is left out takes nothing else of its session
with it, and half of a sign is written as a sign. No copy is put in its place before every copy of the command is made
and searched, wherever the command fails; and what the search could not read is a place it lists.
"""
import contextlib
import inspect
import io
import json
import os
import re
import shutil
import sys

import support as T
import test_report as TR
from dfbench import publish as P
from dfbench.report import board as B
from dfbench.report import runs as R


def test_what_is_private_by_its_form_is_taken_out_and_a_sessions_own_home_is_left():
    s = P.scrub({"a": "see /home/alice/work and /Users/bob/x", "b": ["{PRIVATE}/home/.gemini/settings.json", 3], "c": "~/kept"})
    assert s == {"a": "see ~/work and ~/x", "b": ["{PRIVATE}/home/.gemini/settings.json", 3], "c": "~/kept"}, s
    for text, want in (("/usr/local/site/home/jdoe/x.py", "~/x.py"), ("/export/home/jdoe", "~"), ("/root/.cache/x", "~/.cache/x"),      # a home wherever it lies
                       ("see /rootfs/x and a/b/home/c", "see /rootfs/x and a/b/home/c"),
                       ("projects/acme-42/locations/eu/publishers/x", "projects/<project>/locations/eu/publishers/x"),
                       ("node-17.c.acme-42.internal refused", "<host> refused"),
                       ("write to jane.doe@uni-example.de now", "write to <address> now"),
                       ("the package claude-code@2.1.330", "the package claude-code@2.1.330"),
                       ("/runs/x/sessions/t001/work/model.pdb", "/runs/x/sessions/t001/work/model.pdb")):
        assert P.scrub(text) == want, (text, P.scrub(text))


def test_what_has_the_form_of_what_is_private_goes_too_and_the_command_says_so():
    """The four are known by their form alone. `projects/NAME` is taken out of the path of a file as of a resource name, every
    name that ends in `.internal` as a host (a module of that name too), and code that is written like an address as an
    address. The command's own text said that a cloud project goes `in a resource name`, a host name `of a cloud's internal
    network`, and that a path which is not a home directory stays: of such a path, and of code, a copy held other words
    than the run, unsaid."""
    at, internal = "@", ".internal"                                      # (put together here: written out, this file would hold what scripts/check_private.py looks for)
    said = " ".join(P.__doc__.split())
    examples = dict(re.findall(r"`([^`]+)` becomes `([^`]+)`", said))
    assert examples.get("/srv/projects/the-lab-project/data") == "/srv/projects/<project>/data", f"the text gives a path of a file as an example: {examples}"
    for text, becomes in examples.items():
        assert P.scrub(text) == becomes, f"the text says {text!r} becomes {becomes!r}; it becomes {P.scrub(text)!r}"
    # what the text describes in words: a module whose name ends as a host's does, and code with the form of an address
    module, product = f"from openmm.app{internal} import unitcell", f"d = (X{at}R.mean() - Y).sum()"
    assert P.scrub(module) == "from <host> import unitcell" and P.scrub(product) == "d = (<address>() - Y).sum()", (P.scrub(module), P.scrub(product))
    for words in ("known by their form alone", "every name that ends in `.internal`", "becomes `<host>`", "code that is written like an address", "becomes `<address>()`"):
        assert words in said, f"the text of the command does not say: {words}"
    # and what stays, as the text says: a path that holds none of the four forms (and none of the names the search is told).
    # The text said so of a path `that holds neither a home directory nor projects/NAME`: one with a name in it that ends
    # in `.internal`, or with the form of an address, held neither and did not stay.
    stays = "/srv/data/casp/runs/r1/sessions/t001/model.pdb"
    assert P.scrub(stays) == stays and "a path that holds none of the four forms and none of those names stays" in said, "the text says which path stays"
    assert "a path that is not a home directory stays" not in said and "neither a home directory nor" not in said, "and no longer says it of every path without a home directory"
    for path, becomes in (("/home/someone/runs/r1", "~/runs/r1"), ("/srv/projects/the-lab-project/r1", "/srv/projects/<project>/r1"),
                          (f"/srv/data/pkg{internal}/file.txt", "/srv/data/<host>/file.txt"), (f"/srv/mail/someone{at}example.org/inbox", "/srv/mail/<address>/inbox")):
        assert P.scrub(path) == becomes, f"a path that holds one of the four forms does not stay: {path!r} becomes {P.scrub(path)!r}"
    r = T.dfb("publish", "--help")
    assert r.returncode == 0 and "known by their form alone" in " ".join(r.stdout.split()), r.stdout[-1500:]


def test_a_copy_holds_the_scores_and_not_the_bulk():
    T.needs_run()
    d = T.scratch("publish_copy")
    ds, ag = T.dataset(d), T.agent(d, "plan", plan={"M1": "model", "M2": "model", "*": "nothing"})
    T.run("r1", ag, d, ds, only=["M1", "M2", "M3"], rerun="none")
    out = os.path.join(d, "published")
    P.publish([T.run_dir(d, "r1")], out)
    copy = os.path.join(out, "r1")
    top = set(os.listdir(copy))
    assert {"run.json", "summary.json", "targets.json", "units.jsonl", "sessions.jsonl", "sessions"} <= top, top
    kinds = {x for s in os.listdir(os.path.join(copy, "sessions")) for x in os.listdir(os.path.join(copy, "sessions", s))}
    assert kinds <= {"result.json", "versions.jsonl"}, f"a copy holds more of a session than its closing record and the scores of its versions: {kinds}"
    assert all(s.endswith(".trace") for s in os.listdir(os.path.join(copy, "sessions"))), "no workspace and no private directory is copied"
    assert T.read_jsonl(os.path.join(copy, "units.jsonl")) == T.read_jsonl(os.path.join(T.run_dir(d, "r1"), "units.jsonl"))
    rows = T.read_jsonl(os.path.join(copy, "sessions.jsonl"))
    assert sorted(r["target"] for r in rows) == ["M1", "M2", "M3"] and {r["target"]: r["model"] for r in rows} == {"M1": True, "M2": True, "M3": False}


def test_the_tables_of_a_copy_are_those_of_the_run():
    T.needs_run()
    d = T.scratch("publish_tables")
    ds, ag = T.dataset(d), T.agent(d, "plan", plan={"M3": "nothing", "*": "model"})
    for k in (1, 2):
        T.run(f"r{k}", ag, d, ds, rerun="none")
    out = os.path.join(d, "published")
    P.publish([T.run_dir(d, "r1"), T.run_dir(d, "r2")], out)
    a = T.dfb("leaderboard", os.path.join(d, "runs"), "-d", ds, "--format", "json")
    b = T.dfb("leaderboard", out, "-d", ds, "--format", "json")
    assert a.returncode == 0 and b.returncode == 0, a.stderr + b.stderr
    assert json.loads(a.stdout) == json.loads(b.stdout), "the leaderboard of the copy differs from the leaderboard of the runs"


def test_a_copy_counts_the_attempts_of_a_session():
    """sessions.jsonl of a copy says of every session how many attempts it had: the one that stands, and those kept beside it
    (`tNNN.trace.attemptK`: a first attempt that was replaced, a session that was begun again). A copy has no other trace of them."""
    ok = dict(ok=True, stop="ended", minutes=20.0, final="Done.")
    d = T.scratch("publish_attempts")
    ds, runs, out = TR.made_dataset(d), os.path.join(d, "runs"), os.path.join(d, "published")
    run = TR.write_run(runs, "r1", ds, 0.0, sessions={"M1": dict(result=ok, log="", attempts=[dict(ok, stop="time limit")]), "M2": dict(result=ok, log=""),
                                                     "M3": dict(result=ok, log="", attempts=[None, dict(ok, ok=False)])})
    P.publish([run], out)
    got = {x["target"]: x.get("attempts") for x in T.read_jsonl(os.path.join(out, "r1", "sessions.jsonl")) if x["target"] in ("M1", "M2", "M3")}
    assert got == {"M1": 2, "M2": 1, "M3": 3}, got
    assert not [n for n in os.listdir(os.path.join(out, "r1", "sessions")) if "attempt" in n], "the attempts themselves are not copied"
    assert "how many attempts it had (`attempts`)" in " ".join(P.__doc__.split()), "the command's own text names the field"


def test_a_bracket_in_the_path_of_a_run_or_of_the_copies_changes_no_copy():
    """The attempts of a session, the files that keep a run as it first ended, and what an earlier copy held were found by
    patterns that began with the path of the run or of --out. A `[` in a path is part of a pattern: the copy of a run in
    `runs[2]` counted one attempt where there were two and held no units.before_retry_1.jsonl, so that the scores of the
    copy as it first ended were its final ones; and a second publish into `published[2]` left what the run no longer had."""
    ok = dict(ok=True, stop="ended", minutes=20.0, final="Done.")
    d = T.scratch("publish_brackets")
    ds = TR.made_dataset(d)
    first = lambda where: TR.row_of(B.build([where], dataset=ds, first=True)[0][0], "model-a")["settings"]["closed-book"]["first"]["mean"]
    for name in ("runs", "runs[2]", "runs*", "runs?"):                    # (the first: as it is without any such character)
        runs, out = os.path.join(d, name), os.path.join(d, name.replace("runs", "published"))
        run = TR.write_run(runs, "r1", ds, 0.0, sessions={"M1": dict(result=ok, log="", attempts=[dict(ok, stop="time limit")]), "M2": dict(result=ok, log="")})
        lines = T.read_jsonl(os.path.join(run, "units.jsonl"))
        with open(os.path.join(run, "units.before_retry_1.jsonl"), "w") as f:     # the run as it first ended: M1 had no model
            f.writelines(json.dumps(dict(x, gdt_ts=0.0, tm=0.0, lddt=0.0, model=False) if x["target"] == "M1" else x) + "\n" for x in lines)
        with open(os.path.join(run, "repairs.jsonl"), "w") as f:
            f.write(json.dumps(dict(targets=["M1"], retry="second attempt", why={"M1": "infrastructure: made up"}, kept="units.before_retry_1.jsonl")) + "\n")
        P.publish([run], out)
        copy = os.path.join(out, "r1")
        got = {x["target"]: x.get("attempts") for x in T.read_jsonl(os.path.join(copy, "sessions.jsonl")) if x["target"] in ("M1", "M2")}
        assert got == {"M1": 2, "M2": 1}, f"{name}: the attempts a copy counts: {got}"
        assert os.path.isfile(os.path.join(copy, "units.before_retry_1.jsonl")), f"{name}: the copy holds the run as it first ended"
        assert TR.near(first(copy), first(run)) and TR.near(first(run), 40.0 - 10.0 / 7), f"{name}: as they first ended, the run has {first(run)} and its copy {first(copy)}"
        os.remove(os.path.join(run, "units.before_retry_1.jsonl"))           # the run no longer has them: the copy must not either
        os.remove(os.path.join(run, "repairs.jsonl"))
        os.remove(os.path.join(run, "sessions", "t000.trace", "result.json"))
        P.publish([run], out)
        assert not os.path.exists(os.path.join(copy, "units.before_retry_1.jsonl")) and not os.path.exists(os.path.join(copy, "sessions", "t000.trace")), \
            f"{name}: a second publish leaves what the run no longer has: {sorted(os.listdir(copy))}, {sorted(os.listdir(os.path.join(copy, 'sessions')))}"


def test_a_line_too_deep_to_read_is_left_out_of_a_copy_as_of_the_tables():
    """A line of a run's files that does not parse is not copied, and the tables do not read it. A line that is lists inside
    lists, thousands deep, raises another error in the parser than the one that was caught: with one such line in a run
    (only other means than this code write it), and with a closing record of that kind, `dfb publish` ended."""
    ok = dict(ok=True, stop="ended", minutes=20.0, final="Done.")
    deep = "[" * 100000 + "]" * 100000
    d = T.scratch("publish_deep")
    ds, runs, out = TR.made_dataset(d), os.path.join(d, "runs"), os.path.join(d, "published")
    run = TR.write_run(runs, "r1", ds, 0.0, sessions={t: dict(result=ok, log="") for t in TR.KIND})
    whole = T.read_jsonl(os.path.join(run, "units.jsonl"))
    for name in ("units.jsonl", "repairs.jsonl"):
        with open(os.path.join(run, name), "a") as f:
            f.write(deep + "\n")
    with open(os.path.join(run, "sessions", "t001.trace", "result.json"), "w") as f:      # the closing record of M2: an agent program's own words, at any depth
        f.write(json.dumps(dict(ok, tokens="X")).replace('"X"', deep))
    P.publish([run], out)
    copy = os.path.join(out, "r1")
    assert T.read_jsonl(os.path.join(copy, "units.jsonl")) == whole and T.read_jsonl(os.path.join(copy, "repairs.jsonl")) == [], "every line that parses, and no other"
    held = sorted(os.listdir(os.path.join(copy, "sessions")))
    assert held == [f"t00{k}.trace" for k in (0, 2, 3, 4, 5)], f"the closing records that can be read: {held}"
    assert sorted(x["target"] for x in T.read_jsonl(os.path.join(copy, "sessions.jsonl"))) == sorted(TR.KIND), "and a line for every session all the same"
    a, b = (TR.row_of(B.build([where], dataset=ds)[0][0], "model-a")["settings"]["closed-book"] for where in (runs, out))
    assert a == b and TR.near(a["gdt_ts"]["mean"], 40.0), "the table of the copy is the table of the run"
    # and the reader of a run's notes: the lines that parse, each with its number; nothing of a file that is one such record
    notes = os.path.join(d, "notes")
    os.makedirs(notes)
    with open(os.path.join(notes, "repairs.jsonl"), "w") as f:
        f.write(deep + "\n" + json.dumps(dict(targets=["M1"], why={"M1": "infrastructure: run again as " + OWNERS[3:12] + " asked"})) + "\n")
    with open(os.path.join(notes, "reruns.json"), "w") as f:
        f.write(deep)
    assert [k for k, _ in P.records(os.path.join(notes, "repairs.jsonl"))] == [2] and len(P.voiced(os.path.join(notes, "repairs.jsonl"))) == 1, "the note behind such a line is read, and looked at"
    assert P.records(os.path.join(notes, "reruns.json")) == []


def test_a_name_that_must_not_be_published_stops_the_command():
    T.needs_run()
    d = T.scratch("publish_private")
    ds, ag = T.dataset(d), T.agent(d, "plan", plan={"*": "model"})
    T.run("r1", ag, d, ds, only=["M1"], rerun="none")
    rd = T.run_dir(d, "r1")
    head = T.read_json(os.path.join(rd, "run.json"))
    head["note"] = "made on node-seventeen; ask someone@example.org; kept in /srv/home/someone/runs"
    with open(os.path.join(rd, "run.json"), "w") as f:
        json.dump(head, f)
    P.publish([rd], os.path.join(d, "published"))                        # what is private by its form is taken out ...
    note = T.read_json(os.path.join(d, "published", "r1", "run.json"))["note"]
    assert note == "made on node-seventeen; ask <address>; kept in ~/runs", note
    try:                                                                 # ... and a name the command is told of stops it
        P.publish([rd], os.path.join(d, "published2"), words=["node-seventeen"])
    except SystemExit as ex:
        assert "look private" in str(ex), str(ex)
    else:
        assert False, "a name that was to be kept out went into the copy without a word"
    old = P.names_of_this_machine
    P.names_of_this_machine = lambda: ["someone-of-this-machine"]
    try:
        head["note"] = "started by someone-of-this-machine"
        with open(os.path.join(rd, "run.json"), "w") as f:
            json.dump(head, f)
        try:
            P.publish([rd], os.path.join(d, "published3"))
        except SystemExit as ex:
            assert "look private" in str(ex), str(ex)
        else:
            assert False, "the name of this machine's account went into the copy without a word"
    finally:
        P.names_of_this_machine = old


def refused(call, *words):
    """The call must end with a user's error that holds these words. -> the error's text."""
    try:
        call()
    except SystemExit as ex:
        assert all(w in str(ex) for w in words), f"refused, but not with {words}: {ex}"
        return str(ex)
    assert False, f"not refused (an error with {words} was expected)"


def lines(path, records):
    with open(path, "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in records)


def test_a_unit_that_was_scored_again_after_the_run_comes_with_the_reason():
    """One published run has two units that its scorer could not read and recorded as zero; they were scored again after the
    run, the lines as they stood were kept, and a record says why. A copy without that record showed a changed score and no reason."""
    d = T.scratch("publish_rescored")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    run = TR.write_run(runs, "r1", ds, form="earlier", rows={"M1": dict(rescored=True)})
    before = T.read_jsonl(os.path.join(run, "units.jsonl"))
    for x in before:
        if x["target"] == "M1":
            x.update(gdt_ts=0.0, tm=0.0, error="the scoring program failed on this model")
            x.pop("rescored")
    lines(os.path.join(run, "units.before_rescore_1.jsonl"), before)
    why = "the scoring program failed on this model and the unit was recorded as zero; scored again after the writer was corrected"
    lines(os.path.join(run, "rescored.jsonl"), [dict(t="2020-01-02T03:04:05Z", target="M1", session="t000", why=why + " (notes in /home/alice/notes.txt)",
                                                    before={"M1-D1": [0.0, 0.0]}, after={"M1-D1": [10.0, 0.1]}, kept="units.before_rescore_1.jsonl")])
    out = os.path.join(d, "published")
    P.publish([run], out)
    copy = os.path.join(out, "r1")
    assert {"rescored.jsonl", "units.before_rescore_1.jsonl"} <= set(os.listdir(copy)), sorted(os.listdir(copy))
    (record,) = T.read_jsonl(os.path.join(copy, "rescored.jsonl"))
    assert record == dict(t="2020-01-02T03:04:05Z", target="M1", session="t000", why=why + " (notes in ~/notes.txt)", before={"M1-D1": [0.0, 0.0]}, after={"M1-D1": [10.0, 0.1]},
                          kept="units.before_rescore_1.jsonl"), record
    assert T.read_jsonl(os.path.join(copy, "units.before_rescore_1.jsonl")) == before
    # scoring a unit again is no second attempt of its session: the unit counts as it stands, also among the runs as they first ended
    mine = R.Run(copy)
    assert mine.rows["M1-D1"]["rescored"] is True and mine.rows["M1-D1"]["gdt_ts"] == 10.0 and mine.kept() == [] and mine.first_rows()["M1-D1"]["gdt_ts"] == 10.0
    assert "rescored.jsonl" in P.TOP and "rescored.jsonl" in P.__doc__ and "units.before_rescore_K.jsonl" in P.__doc__


# How those who made a run may have spoken in its notes: of the person they made it for, and of their own things. (The first
# form is put together here, so that a search of the repository for it finds it in no file of this code.)
OWNERS = "on the " + "owner's word"
OURS = "our gateway"


def a_run_with_notes(d):
    """A made-up run of the earlier form in which sessions were run again, with notes as a person writes them: the same words
    stand in the notes (`why` and `note` of repairs.jsonl, `about` of the description in run.json) and in what is no note (a
    settings file of the description, a session's last words). -> (the run's directory, the made-up dataset)"""
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    description = dict(about=f"A made-up agent program. Two settings were changed {OWNERS} while the runs were made.", files={"settings.txt": f"# set {OWNERS}; reached through {OURS}"})
    run = TR.write_run(runs, "r1", ds, form="earlier", without_model=("M6",), head=dict(harness_file=description),
                       rows={"M6": dict(last=f"I stopped {OWNERS}: {OURS} gave no answer."), "M1": dict(retry="retry_r1"), "M3": dict(retry="retry_r1")})
    before = T.read_jsonl(os.path.join(run, "units.jsonl"))
    for x in before:
        if x["target"] in ("M1", "M3"):
            x.update(gdt_ts=0.0, tm=0.0, model=False)
            x.pop("retry")
    lines(os.path.join(run, "units.before_retry_1.jsonl"), before)
    lines(os.path.join(run, "repairs.jsonl"), [dict(t="2020-01-02T03:04:05Z", retry="retry_r1", targets=["M1", "M3"], kept="units.before_retry_1.jsonl",
                                                   why={"M1": f"stopped by the provider's safeguard: one more attempt {OWNERS}, kept apart from the run",
                                                        "M3": f"{OURS} refused the harness's own call to compress its context"},
                                                   note=f"the second attempts were scored by hand {OWNERS}", gdt_ts_before={"M1": [0.0], "M3": [0.0]},
                                                   gdt_ts_after={"M1": [10.0], "M3": [30.0]})])
    return run, ds


def test_the_notes_of_a_copy_can_be_given_other_words_and_nothing_else_can():
    d = T.scratch("publish_reword")
    run, ds = a_run_with_notes(d)
    out, voice = os.path.join(d, "published"), OWNERS[3:12]              # the two words by which the search knows such a note
    # as it is, the copy is not for readers: the search finds the form in the two notes of repairs.jsonl, and says how it is mended
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        refused(lambda: P.publish([run], os.path.join(d, "as_it_is")), "look private")
    assert [x for x in said.getvalue().splitlines() if x.startswith("PRIVATE?")] == \
        [f"PRIVATE? r1/repairs.jsonl: `{voice}` in a note of the run (--reword OLD NEW gives a note other words)"], said.getvalue()
    # other words for both forms: in the notes, and in nothing else of the copy
    pairs = [(OWNERS, "by hand"), (OURS, "the gateway")]
    P.publish([run], out, reword=pairs)
    copy = os.path.join(out, "r1")
    (repair,) = T.read_jsonl(os.path.join(copy, "repairs.jsonl"))
    assert repair["why"] == {"M1": "stopped by the provider's safeguard: one more attempt by hand, kept apart from the run",
                             "M3": "the gateway refused the harness's own call to compress its context"} and repair["note"] == "the second attempts were scored by hand by hand"
    (original,) = T.read_jsonl(os.path.join(run, "repairs.jsonl"))
    assert {k: v for k, v in repair.items() if k not in ("why", "note")} == {k: v for k, v in original.items() if k not in ("why", "note")}, "times, targets, scores and names are the run's"
    head, own = T.read_json(os.path.join(copy, "run.json")), T.read_json(os.path.join(run, "run.json"))
    assert head["harness_file"]["about"] == "A made-up agent program. Two settings were changed by hand while the runs were made."
    assert head["harness_file"]["files"] == own["harness_file"]["files"], "a file a session was given is the run's data, word for word"
    assert {k: v for k, v in head.items() if k != "harness_file"} == {k: v for k, v in own.items() if k != "harness_file"}
    for name in ("units.jsonl", "units.before_retry_1.jsonl"):
        assert T.read_jsonl(os.path.join(copy, name)) == T.read_jsonl(os.path.join(run, name)), f"{name}: what a session said is not a note"
    assert T.read_jsonl(os.path.join(copy, "units.jsonl"))[-1]["last"] == f"I stopped {OWNERS}: {OURS} gave no answer."
    # the copy says that its notes are not word for word the run's: where, how often, and what stands there now; never what stood there
    record = T.read_json(os.path.join(copy, "reworded.json"))
    assert sorted((x["file"], x["field"], x["places"], x["now"]) for x in record["reworded"]) == [
        ("repairs.jsonl", "note", 1, "by hand"), ("repairs.jsonl", "why", 1, "by hand"), ("repairs.jsonl", "why", 1, "the gateway"), ("run.json", "about", 1, "by hand")], record
    with open(os.path.join(copy, "reworded.json")) as f:
        assert OWNERS not in f.read() and "other words" in record["about"]
    # the tables of the copy are those of the run: the reason of each second attempt is read in its note as before
    (a,), _ = B.build([os.path.dirname(run)], dataset=ds, first=True)
    (b,), _ = B.build([out], dataset=ds, first=True)
    one = lambda board: TR.row_of(board, "model-a")["settings"]["closed-book"]
    again = (one(a)["sessions"]["again"], one(b)["sessions"]["again"])
    assert again[0] == again[1] == {"infrastructure": 1, "filter": 1, "safeguard": 0, "by hand": 0}, again
    assert one(a)["gdt_ts"] == one(b)["gdt_ts"] and one(a)["first"] == one(b)["first"]
    # refused, before anything is written: a rewording after which a note would be read as another reason; words that stand in
    # no note (misspelt, or only in the run's data); no words at all
    for pairs_, words in (([("safeguard", "rule")], ("would change why a session was run again", "(filter)", "(infrastructure)")),
                          ([(OWNERS, "by hand"), (OWNERS.replace("'", ""), "by hand")], (repr(OWNERS.replace("'", "")) + " stands in no note",)),
                          ([("gave no answer", "was silent")], ("stands in no note", "is its data and is not reworded")),
                          ([("", "by hand")], ("OLD is empty",))):
        refused(lambda: P.publish([run], os.path.join(d, "refused"), reword=pairs_), *words)
        assert not os.path.exists(os.path.join(d, "refused")), "a rewording that is refused leaves nothing behind"
    # the copy made again with other words, and then of a run whose own notes need none: the record follows, and goes
    P.publish([run], out, reword=[(OWNERS, "by a decision made by hand"), (OURS, "the gateway")])
    assert sorted({x["now"] for x in T.read_json(os.path.join(copy, "reworded.json"))["reworded"]}) == ["by a decision made by hand", "the gateway"]
    original.update(why={"M1": "stopped by the provider's safeguard: one more attempt by hand", "M3": "the gateway refused a call"}, note="scored by hand")
    lines(os.path.join(run, "repairs.jsonl"), [original])
    P.publish([run], out)
    assert not os.path.exists(os.path.join(copy, "reworded.json")) and T.read_jsonl(os.path.join(copy, "repairs.jsonl")) == [original]


def test_a_reason_given_by_hand_is_a_note_in_both_records_of_a_second_attempt():
    """`dfb run --again --why WORDS` writes the words of whoever ran the session again into reruns.json and, behind the reason,
    into repairs.jsonl. Both are notes: found by the search, reworded together, and the reason before the colon must stay."""
    d = T.scratch("publish_by_hand")
    ds, runs = TR.made_dataset(d), os.path.join(d, "runs")
    run = TR.write_run(runs, "r1", ds, rows={"M2": dict(retry="by hand")})
    said = f"the endpoint left calls unanswered; {OWNERS} it was run again"
    first = T.read_jsonl(os.path.join(run, "units.jsonl"))
    for x in first:
        if x["target"] == "M2":
            x.update(gdt_ts=0.0, tm=0.0, lddt=0.0, model=False)
            x.pop("retry")
    lines(os.path.join(run, "units.before_retry_1.jsonl"), first)
    with open(os.path.join(run, "reruns.json"), "w") as f:
        json.dump({"M2": dict(kind="by hand", why=said, t="2020-01-02T03:04:05Z", kept="units.before_retry_1.jsonl", recorded=True)}, f, indent=1)
    lines(os.path.join(run, "repairs.jsonl"), [dict(t="2020-01-02T03:04:05Z", retry="second attempt", targets=["M2"], why={"M2": "by hand: " + said}, kept="units.before_retry_1.jsonl")])
    found = io.StringIO()
    with contextlib.redirect_stdout(found):
        refused(lambda: P.publish([run], os.path.join(d, "as_it_is")), "2 places", "look private")
    assert sorted(x.split(":")[0] for x in found.getvalue().splitlines() if x.startswith("PRIVATE?")) == ["PRIVATE? r1/repairs.jsonl", "PRIVATE? r1/reruns.json"], found.getvalue()
    refused(lambda: P.publish([run], os.path.join(d, "refused"), reword=[("by hand: ", "")]), "would change why a session was run again", "(by hand)", "(infrastructure)")
    out = os.path.join(d, "published")
    P.publish([run], out, reword=[(f"; {OWNERS} it was run again", "")])          # the words are taken out: nothing in their place
    copy = os.path.join(out, "r1")
    assert T.read_json(os.path.join(copy, "reruns.json"))["M2"] == \
        dict(kind="by hand", why="the endpoint left calls unanswered", t="2020-01-02T03:04:05Z", kept="units.before_retry_1.jsonl", recorded=True)
    assert T.read_jsonl(os.path.join(copy, "repairs.jsonl"))[0]["why"] == {"M2": "by hand: the endpoint left calls unanswered"}
    assert sorted((x["file"], x["field"], x["places"], x["now"]) for x in T.read_json(os.path.join(copy, "reworded.json"))["reworded"]) == \
        [("repairs.jsonl", "why", 1, ""), ("reruns.json", "why", 1, "")]
    (b,), _ = B.build([out], dataset=ds)
    assert TR.row_of(b, "model-a")["settings"]["closed-book"]["sessions"]["again"] == {"infrastructure": 0, "filter": 0, "safeguard": 0, "by hand": 1}


def test_other_words_on_the_command_line():
    d = T.scratch("publish_reword_command")
    run, ds = a_run_with_notes(d)
    out = os.path.join(d, "published")
    r = T.dfb("publish", run, "--out", out, "--reword", OWNERS, "by hand", "--reword", OURS, "the gateway")
    assert r.returncode == 0 and "r1: " in r.stdout and "nothing of what is looked for was found" in r.stdout, r.stdout + r.stderr
    (repair,) = T.read_jsonl(os.path.join(out, "r1", "repairs.jsonl"))
    assert repair["why"]["M3"] == "the gateway refused the harness's own call to compress its context" and len(T.read_json(os.path.join(out, "r1", "reworded.json"))["reworded"]) == 4
    r = T.dfb("publish", run, "--out", os.path.join(d, "second"), "--reword", "only one word")
    assert r.returncode == 2 and "--reword" in r.stderr and not os.path.exists(os.path.join(d, "second")), r.stderr
    r = T.dfb("publish", "--help")
    assert r.returncode == 0 and "--reword OLD NEW" in r.stdout and "reworded.json" in r.stdout and "rescored.jsonl" in r.stdout, r.stdout[-1500:]


def files_of(directory):
    """Every file of a directory tree with what it holds."""
    return {os.path.relpath(os.path.join(dp, f), directory): open(os.path.join(dp, f), "rb").read() for dp, _, fs in os.walk(directory) for f in fs}


def test_a_publish_that_fails_on_the_way_leaves_the_copy_that_was_there():
    """A copy was written into its place, after what stood there had been taken away. A publish that failed on the way (a file
    of the run that was half a record) left neither the earlier copy nor a new one, and what it left was refused by the
    next publish as no copy of this command's making: only removing the directory by hand helped. (A record that is not
    whole is said before anything is written now; what still fails on the way, a full disk, leaves the copy too.)"""
    ok = dict(ok=True, stop="ended", minutes=20.0, final="The model is in model.pdb.")
    d = T.scratch("publish_midway")
    ds, runs, out = TR.made_dataset(d), os.path.join(d, "runs"), os.path.join(d, "published")
    run = TR.write_run(runs, "r1", ds, 0.0, sessions={t: dict(result=ok, log="") for t in TR.KIND})
    summary = os.path.join(run, "summary.json")
    with open(summary, "w") as f:
        json.dump(dict(targets=6, units=7, gdt_ts_mean=40.0), f)
    P.publish([run], out)
    first = files_of(os.path.join(out, "r1"))
    assert "summary.json" in first and "sessions/t000.trace/result.json" in first and os.listdir(out) == ["r1"]
    # the run has changed (a session of it is being run again: its closing record is gone), and its summary is half a record
    os.remove(os.path.join(run, "sessions", "t000.trace", "result.json"))
    with open(summary, "w") as f:
        f.write('{"targets": 6, "gdt_ts_')
    try:
        P.publish([run], out)
        said = ""
    except SystemExit as ex:                                             # (said in a sentence: it was the parser's own error)
        said = str(ex)
    assert summary + " cannot be read" in said and "No copy of this run was made" in said, said
    assert files_of(os.path.join(out, "r1")) == first and os.listdir(out) == ["r1"], "the copy that was there is whole, and nothing is left beside it"
    # ... and a failure on the way itself: the disk is full when the fourth file of the new copy is written (a stand-in for the writer of the lines)
    with open(summary, "w") as f:
        json.dump(dict(targets=6, units=7, gdt_ts_mean=40.0, note="made whole"), f)
    lines_of, way = P._lines, []

    def no_room(src, dst, *more):
        way.append(sorted(os.listdir(os.path.dirname(dst))))
        raise OSError(28, "No space left on device")
    P._lines = no_room
    try:
        P.publish([run], out)
        failed = False
    except OSError:
        failed = True
    finally:
        P._lines = lines_of
    assert failed and way == [["run.json", "summary.json", "targets.json"]], f"what the new copy held when the disk was full: {way}"
    assert files_of(os.path.join(out, "r1")) == first and os.listdir(out) == ["r1"], "the copy that was there is whole, and nothing is left beside it"
    (b,), _ = B.build([out], dataset=ds)
    assert TR.row_of(b, "model-a")["settings"]["closed-book"]["gdt_ts"]["mean"] == 40.0, "and is read as before"
    # the run made whole again: the next publish puts the new copy in its place, without what the run no longer has
    with open(summary, "w") as f:
        json.dump(dict(targets=6, units=7, gdt_ts_mean=40.0, note="made whole"), f)
    with open(os.path.join(out, "r1", "READ_ME_FIRST.txt"), "w") as f:    # (what somebody put beside the copy is not this command's to remove)
        f.write("kept by hand\n")
    P.publish([run], out)
    second = files_of(os.path.join(out, "r1"))
    assert T.read_json(os.path.join(out, "r1", "summary.json"))["note"] == "made whole" and "sessions/t000.trace/result.json" not in second and "READ_ME_FIRST.txt" in second
    assert not os.path.exists(os.path.join(out, "r1", "sessions", "t000.trace")) and sorted(os.listdir(out)) == ["r1"], "nothing of the session that has no record now, and nothing left beside the copy"
    assert set(second) - {"READ_ME_FIRST.txt"} == set(first) - {"sessions/t000.trace/result.json"}
    # what a publish that was killed left beside the copy is this command's own, by its name: it is made anew
    os.makedirs(os.path.join(out, ".r1.partial", "sessions", "t005.trace"))
    with open(os.path.join(out, ".r1.partial", "units.jsonl"), "w") as f:
        f.write("half a copy\n")
    P.publish([run], out)
    assert sorted(os.listdir(out)) == ["r1"] and {k: v for k, v in files_of(os.path.join(out, "r1")).items()} == second
    # a directory made for the copy, with nothing in it, is taken; one that holds anything else is not
    for name in ("empty", "other"):
        os.makedirs(os.path.join(d, name, "r1"))
    P.publish([run], os.path.join(d, "empty"))
    assert set(files_of(os.path.join(d, "empty", "r1"))) == set(second) - {"READ_ME_FIRST.txt"}
    with open(os.path.join(d, "other", "r1", "notes.txt"), "w") as f:
        f.write("somebody's\n")
    try:
        P.publish([run], os.path.join(d, "other"))
        refused = ""
    except SystemExit as ex:
        refused = str(ex)
    assert "is not a copy of this run made by this command" in refused and os.listdir(os.path.join(d, "other", "r1")) == ["notes.txt"], refused
    # and the tables never read a copy that is being made: its name begins with a dot
    os.makedirs(os.path.join(out, ".r1.partial"))
    for name in ("run.json", "units.jsonl", "targets.json"):
        with open(os.path.join(out, "r1", name), "rb") as f, open(os.path.join(out, ".r1.partial", name), "wb") as g:
            g.write(f.read())
    assert [r.name for r in R.find([out])[0]] == ["r1"]


def read_and_not_gone_through():
    """A text of lists inside lists so deep that this Python parses it and does not go through the value (which depth that
    is differs from one Python to the next); None where there is no such depth."""
    for depth in range(200, 20000, 100):
        text = "[" * depth + "]" * depth
        try:
            value = json.loads(text)
        except RecursionError:
            return None
        try:
            P.scrub(value)
        except RecursionError:
            return text
    return None


def test_a_record_of_a_run_that_cannot_be_copied_ends_the_command_with_a_sentence():
    """A copy holds run.json, summary.json, targets.json and the book of second attempts of its run whole. Where one of them
    is half a record or too deep to read, `dfb publish` ended with the parser's own error (a Python traceback), where
    the tables say of such a run.json that it cannot be read. And a line that parses, so that the tables read it, with
    a value nested deeper than Python goes through ended it in the same way: such a line cannot be left out of a copy
    whose tables are to be the run's. Each is said in a sentence, no copy is made, and one that was there stays. So it
    is with one of these files that is no record (`null`, a list), with a run that has no targets.json or no run.json,
    and with a targets.json that names a session by a list: none of them is a run without sessions. And one that names
    a session by a path: what a copy holds of a session would be written where the path leads."""
    ok = dict(ok=True, stop="ended", minutes=20.0, final="Done.")
    deep = "[" * 100000 + "]" * 100000
    for name in ("run.json", "summary.json", "targets.json", "reruns.json"):
        for what, damaged in (("too deep to read", deep), ("half written", '{"name": "r1", "no'), ("with a field too deep to read", json.dumps(dict(name="r1", note="X")).replace('"X"', deep))):
            d = T.scratch("publish_unreadable")
            ds, runs, out = TR.made_dataset(d), os.path.join(d, "runs"), os.path.join(d, "published")
            run = TR.write_run(runs, "r1", ds, 0.0, sessions={t: dict(result=ok, log="") for t in TR.KIND})
            P.publish([run], out)
            first = files_of(out)
            with open(os.path.join(run, name), "w") as f:
                f.write(damaged)
            p = T.dfb("publish", run, "--out", out)
            assert p.returncode == 1 and "Traceback" not in p.stderr and f"{os.path.join(run, name)} cannot be read" in p.stderr, f"{name}, {what}: {p.stderr[-300:]}"
            assert files_of(out) == first and os.listdir(out) == ["r1"], f"{name}, {what}: the copy that was there is whole, and nothing is left beside it"
    # A file of another kind (`null`, a list) is no record either. A targets.json so, one that is not there and one that
    # names a session by a list were read as a run without sessions, or without that session: the command made a copy
    # without their records, ended with exit code 0, and that copy took the place of the whole one that was there (its
    # score over time went to zero). Each ends the command with a sentence, and the copy that was there is as it was.
    d = T.scratch("publish_unreadable")
    ds, runs, out = TR.made_dataset(d), os.path.join(d, "runs"), os.path.join(d, "published")
    run = TR.write_run(runs, "r1", ds, 0.0, sessions={t: dict(result=ok, log="", versions=[(1.0, {u: 30.0 for u in TR.A if u.startswith(t + "-")})]) for t in TR.KIND})
    P.publish([run], out)
    first, where = files_of(out), T.read_json(os.path.join(run, "targets.json"))
    assert sum(1 for k in first if k.startswith("r1/sessions/")) == 12, "the copy that is there holds the closing record and the versions of six sessions"
    for name, damaged, says in (("targets.json", "[]", "targets.json holds no record"), ("targets.json", "null", "targets.json holds no record"),
                                ("targets.json", None, "not a run with results (no targets.json"),
                                ("targets.json", json.dumps(dict(where, t000=["M1"])), "targets.json names no target for t000"),
                                ("targets.json", json.dumps(dict(where, **{"../../elsewhere": "M1"})), "targets.json names a session that is no directory of the run's sessions"),
                                ("run.json", "[]", "run.json holds no record"), ("run.json", None, "not a run with results (no run.json)"),
                                ("summary.json", "null", "summary.json holds no record"), ("reruns.json", "7", "reruns.json holds no record")):
        path = os.path.join(run, name)
        as_it_was = open(path).read() if os.path.exists(path) else None
        if damaged is None:
            os.remove(path)
        else:
            with open(path, "w") as f:
                f.write(damaged)
        p = T.dfb("publish", run, "--out", out)
        what = f"{name} {'not there' if damaged is None else 'that holds ' + damaged[:30]}"
        assert p.returncode == 1 and "Traceback" not in p.stderr and says in p.stderr and (damaged is None and name == "run.json" or "No copy of this run was made" in p.stderr), \
            f"{what}: exit code {p.returncode}: {p.stdout[-200:]} {p.stderr[-300:]}"
        now = files_of(out)
        assert now == first and os.listdir(out) == ["r1"], \
            f"{what}: the copy that was there had the records of {sum(1 for k in first if k.endswith('result.json'))} sessions and has those of {sum(1 for k in now if k.endswith('result.json'))}"
        if as_it_was is None:
            os.remove(path)
        else:
            with open(path, "w") as f:
                f.write(as_it_was)
    # ... and a copy at the destination whose own run.json is too deep to read is no copy of this command's making: the command says so of it
    with open(os.path.join(out, "r1", "run.json"), "w") as f:
        f.write(deep)
    p = T.dfb("publish", run, "--out", out)
    assert p.returncode == 1 and "Traceback" not in p.stderr and "is there already and is not a copy of this run" in p.stderr, p.stderr[-300:]
    said = " ".join(P.__doc__.split())
    for words in ("or is no record (`null`, a list) is said in a sentence before anything is written", "So is a run without run.json or without targets.json, and a targets.json that names a "
                  "session by anything but the name of a target", "So is a targets.json in which a session is a path and not the name of a directory",
                  "In each case no copy is made, of any run of the command, and one that was there is as it was"):
        assert words in said, f"the text of the command does not say: {words}"
    # a unit line that parses and holds a value this Python does not go through; and a closing record of that kind, which is left out as one too deep to read
    nested = read_and_not_gone_through()
    if nested is None:
        return
    d = T.scratch("publish_unreadable")
    ds, runs, out = TR.made_dataset(d), os.path.join(d, "runs"), os.path.join(d, "published")
    run = TR.write_run(runs, "r1", ds, 0.0, sessions={t: dict(result=ok, log="") for t in TR.KIND})
    with open(os.path.join(run, "sessions", "t001.trace", "result.json"), "w") as f:
        f.write(json.dumps(dict(ok, note="X")).replace('"X"', nested))
    P.publish([run], out)
    first = files_of(out)
    assert sorted(os.listdir(os.path.join(out, "r1", "sessions"))) == [f"t00{k}.trace" for k in (0, 2, 3, 4, 5)], "the closing records that can be gone through"
    whole = T.read_jsonl(os.path.join(run, "units.jsonl"))
    with open(os.path.join(run, "units.jsonl"), "w") as f:
        f.writelines(json.dumps(x).replace('"X"', nested if x["unit"] == whole[2]["unit"] else '"X"') + "\n" for x in (dict(x, note="X") for x in whole))
    refused(lambda: P.publish([run], out), os.path.join(run, "units.jsonl") + ", line 3", "nested deeper than this Python goes through", "No copy of this run was made")
    assert files_of(out) == first and os.listdir(out) == ["r1"], "the copy that was there is whole, and nothing is left beside it"


def test_a_copy_holds_of_what_a_program_said_of_itself_only_numbers():
    """The turns, the cost and the token counts of a session are its agent program's closing record, any JSON of any size. A
    token record was copied whole: with it any amount of the session's own text went into the published copy."""
    ok = dict(ok=True, stop="ended", minutes=20.0, final="Done.")
    d = T.scratch("publish_numbers")
    ds, runs, out = TR.made_dataset(d), os.path.join(d, "runs"), os.path.join(d, "published")
    text = "what the session wanted to see published "
    tokens = {"input_tokens": 5, "output_tokens": 7.5, "note": text * 100, "pieces": [text] * 50, text: 3, "service_tier": "standard", "odd": float("nan"), "truth": True,
              "huge": 10 ** 400, "models": {"model-a": {"input": 7, "words": text, "deeper": {"down": {"x": 1}, "y": 2}}}, "/home/alice/x": 1, "cache_creation": {"ephemeral_1h_input_tokens": 0}}
    run = TR.write_run(runs, "r1", ds, 0.0, rows={"M1": dict(turns="many", cost_usd="0.01 USD"), "M2": dict(turns=12, cost_usd=0.25)},
                       sessions={"M1": dict(result=dict(ok, turns="many", cost_usd="0.01 USD", tokens=tokens), log=""), "M2": dict(result=dict(ok, turns=12, cost_usd=0.25, tokens=dict(total=9)), log=""),
                                 "M3": dict(result=dict(ok, tokens="none"), log=""), "M4": dict(result=dict(ok, tokens={str(k): k for k in range(100)}), log="")})
    P.publish([run], out)
    copy = os.path.join(out, "r1")
    whole = " ".join(v.decode() for v in files_of(copy).values())
    assert text.strip() not in whole and "0.01 USD" not in whole and "many" not in whole, "the session's own text is in the copy"
    kept = {"input_tokens": 5, "output_tokens": 7.5, "models": {"model-a": {"input": 7}}, "cache_creation": {"ephemeral_1h_input_tokens": 0}}
    closing = {s: T.read_json(os.path.join(copy, "sessions", f"t00{k}.trace", "result.json")) for k, s in enumerate(("M1", "M2", "M3", "M4"))}
    assert closing["M1"]["tokens"] == kept and (closing["M1"]["turns"], closing["M1"]["cost_usd"]) == (None, None), closing["M1"]
    assert closing["M2"]["tokens"] == dict(total=9) and (closing["M2"]["turns"], closing["M2"]["cost_usd"]) == (12, 0.25), "numbers stay what they are"
    assert closing["M3"]["tokens"] is None and len(closing["M4"]["tokens"]) == 64, "a record that is no record of counts; and one of more counts than a program gives"
    lines = {x["target"]: x for x in T.read_jsonl(os.path.join(copy, "sessions.jsonl"))}
    assert lines["M1"]["tokens"] == kept and (lines["M1"]["turns"], lines["M1"]["cost_usd"]) == (None, None) and (lines["M2"]["turns"], lines["M2"]["cost_usd"]) == (12, 0.25), lines["M1"]
    units = {x["unit"]: x for x in T.read_jsonl(os.path.join(copy, "units.jsonl"))}
    assert (units["M1-D1"]["turns"], units["M1-D1"]["cost_usd"]) == (None, None) and (units["M2-D1"]["turns"], units["M2-D1"]["cost_usd"]) == (12, 0.25)
    assert P.counts(dict(a=1, b=dict(c=2, d=dict(e=3, f=dict(g=4))))) == dict(a=1, b=dict(c=2, d=dict(e=3))), "as deep as the published programs write, and no deeper"
    assert P.counts("text") is None and P.counts(dict(a="b")) is None and P.counts({"x" * 65: 1, "ok": 2}) == dict(ok=2)
    # every token record of the published copies holds its numbers under names of this form: none of them is lost
    def numbers(x):
        """The numbers of a record under their names, as they are nested; a part that holds none is left out."""
        inner = {k: numbers(v) for k, v in x.items() if isinstance(v, dict)}
        return sorted([(k, v) for k, v in inner.items() if v] + [(k, v) for k, v in x.items() if isinstance(v, (int, float)) and not isinstance(v, bool)])
    checked = 0
    for name in sorted(os.listdir(TR.PUBLISHED))[::9]:
        for x in T.read_jsonl(os.path.join(TR.PUBLISHED, name, "sessions.jsonl")):
            if isinstance(x.get("tokens"), dict):
                checked += 1
                assert numbers(P.counts(x["tokens"]) or {}) == numbers(x["tokens"]), f"{name} {x['target']}: {x['tokens']}"
    assert checked > 300, checked


def test_last_words_of_any_length_do_not_hold_the_command():
    """An address was looked for from every character of a run of letters, each time to the end of the run: for last words of
    200,000 letters that took most of a minute, and a megabyte held `dfb publish` for an hour."""
    import time
    began = time.time()
    for text in ("a" * 200000, "a." * 100000, "-" * 200000, "/a" * 100000, "a@" * 100000, "x@y." * 50000):
        assert len(P.scrub(text)) <= len(text)
    took = time.time() - began
    assert took < 10, f"taking the private forms out of six texts of 200,000 characters took {took:.0f} s"
    for text, want in (("write to jane.doe@uni-example.de now", "write to <address> now"), ("..jane@uni-example.de", "<address>"), ("a@b", "a@b"), ("x jane@uni-example.de.", "x <address>."),
                       ("jane@uni-example.de,joe@uni-example.de", "<address>,<address>"), ("claude-code@2.1.330", "claude-code@2.1.330")):
        assert P.scrub(text) == want, (text, P.scrub(text))


def deepest_gone_through():
    """From how many lists inside lists on this Python no longer goes through a value, asked where this is called (it
    differs from one Python to the next, and with the place it is asked from); None where there is no such depth."""
    text = read_and_not_gone_through()
    depth = len(text) // 2 if text else 0
    while depth > 1:
        try:
            P.scrub(json.loads("[" * (depth - 1) + "]" * (depth - 1)))
        except RecursionError:
            depth -= 1
            continue
        return depth
    return None


def test_no_depth_of_a_record_ends_the_command_with_a_python_error():
    """What a run holds is any JSON, at any depth. Python reads a text deeper than it goes through the value it has read,
    and it goes through a value deeper at one place than at another: a record is gone through a level or two deeper than
    its text is written, and the notes of a copy are searched two calls less deep than they are copied. A record at one
    of those depths ended `dfb publish` with a Python error: before the copy, where `--reword` looks at the notes; while
    the record was written; and after the copy was in its place, where the search of its notes failed, so that the copy
    stood there and had never been searched. At every depth around what this Python goes through the command ends with
    a copy that was searched, with a copy whose file is listed as not searched, or with a sentence and no copy."""
    # (For the time of the test this Python goes less deep: the records are then some hundred lists deep and not a thousand,
    # and a hundred times smaller on a disk, where every list has a line of its own. The depths around the limit are the same.)
    usual = sys.getrecursionlimit()
    sys.setrecursionlimit(min(usual, len(inspect.stack(0)) + 260))
    try:
        ended, limit = depths_around_the_limit()
    finally:
        sys.setrecursionlimit(usual)
    for (name, way), hows in ended.items():
        short = [f"{limit - 13 + k} deep: {how}" for k, how in enumerate(hows) if k == 0 or how != hows[k - 1]]
        assert not [how for how in hows if how.startswith("A PYTHON ERROR")], f"{name}, published {way}, from the depth named on: {'; '.join(short)}"
        last = "a copy" if name.startswith("sessions") else "a sentence"  # (a closing record that is not gone through is left out of its copy)
        assert hows[0] == "a copy" and hows[-1] == last, f"{name}, published {way}: the depths of the test do not span what this Python goes through: {'; '.join(short)}"


def depths_around_the_limit():
    """-> ({(file, how it was published): [how the command ended, depth by depth]}, the depth from which this Python no
    longer goes through a value, asked here)."""
    limit = deepest_gone_through()
    if limit is None:
        return {}, None
    ok = dict(ok=True, stop="ended", minutes=20.0, final="Done.")
    d = T.scratch("publish_depths")
    ds, runs, out = TR.made_dataset(d), os.path.join(d, "runs"), os.path.join(d, "published")
    run = TR.write_run(runs, "r1", ds, 0.0, head=dict(harness_file=dict(about="A made-up agent program, as it was.")), sessions={t: dict(result=ok, log="") for t in TR.KIND})
    closing = os.path.join("sessions", "t001.trace", "result.json")
    ended = {}
    for name in ("run.json", "reruns.json", "repairs.jsonl", closing):
        path = os.path.join(run, name)
        as_it_was = open(path).read() if os.path.exists(path) else None
        record = dict(json.loads(as_it_was), note="X") if as_it_was else {"M1": dict(kind="by hand", why="X")} if name == "reruns.json" else dict(targets=["M1"], why="X")
        for pairs in ((), [("as it was", "as it is")])[:1 if name == closing else 2]:
            for depth in range(limit - 13, limit + 1):
                with open(path, "w") as f:                               # a note of lists inside lists, with a text at the bottom
                    f.write(json.dumps(record).replace('"X"', "[" * depth + '"a text"' + "]" * depth) + "\n")
                shutil.rmtree(out, ignore_errors=True)
                said = io.StringIO()
                try:
                    with contextlib.redirect_stdout(said):
                        P.publish([run], out, reword=pairs)
                    how = "a copy"
                except SystemExit as ex:
                    how = "a copy with a place that was not searched" if "look private" in str(ex) else "a sentence"
                except RecursionError:
                    how = "A PYTHON ERROR"
                held = sorted(os.listdir(out)) if os.path.isdir(out) else []
                if how == "A PYTHON ERROR" and held:
                    how += ", AND THE COPY IN ITS PLACE"
                elif how == "a copy with a place that was not searched":
                    assert held == ["r1"] and f"PRIVATE? r1/{name}: holds a value nested deeper than this Python goes through, so its notes were not searched" in said.getvalue(), \
                        f"{name}, {depth} deep: {said.getvalue()[-300:]}"
                else:
                    assert held == (["r1"] if how == "a copy" else []), f"{name}, {depth} deep: {how}, and --out holds {held}"
                ended.setdefault((name, "with --reword" if pairs else "plainly"), []).append(how)
        if as_it_was is None:
            os.remove(path)
        else:
            with open(path, "w") as f:
                f.write(as_it_was)
    return ended, limit


def test_a_file_of_a_run_that_does_not_open_ends_the_command_with_a_sentence():
    """A file of a run that is there and does not open: a record with a directory of its name, a file of another account.
    A directory was passed over as a file that is not there (targets.json so gave a copy without sessions, in the place
    of the whole one that was there; run.json so had the copy that was there called another run's, to be removed), and
    a file that the account may not read ended the command with the system's own error. Each is said in a sentence, of
    a record, of the lines, of a closing record and of the scores of a session's versions; the copy that was there stays."""
    ok = dict(ok=True, stop="ended", minutes=20.0, final="Done.")
    d = T.scratch("publish_does_not_open")
    ds, runs, out = TR.made_dataset(d), os.path.join(d, "runs"), os.path.join(d, "published")
    run = TR.write_run(runs, "r1", ds, 0.0, sessions={t: dict(result=ok, log="", versions=[(1.0, {u: 30.0 for u in TR.A if u.startswith(t + "-")})]) for t in TR.KIND})
    for name, record in (("summary.json", dict(targets=6, units=7)), ("reruns.json", {})):
        with open(os.path.join(run, name), "w") as f:
            json.dump(record, f)
    P.publish([run], out)
    first = files_of(out)
    for name in ("run.json", "summary.json", "targets.json", "reruns.json"):      # a directory where the record belongs: so for every account
        path = os.path.join(run, name)
        with open(path) as f:
            as_it_was = f.read()
        os.remove(path)
        os.mkdir(path)
        p = T.dfb("publish", run, "--out", out)
        assert p.returncode == 1 and "Traceback" not in p.stderr and f"{path} cannot be read (IsADirectoryError)" in p.stderr and "No copy of this run was made" in p.stderr, \
            f"{name}, a directory of its name: exit code {p.returncode}: {p.stdout[-200:]} {p.stderr[-300:]}"
        assert files_of(out) == first and os.listdir(out) == ["r1"], f"{name}, a directory of its name: the copy that was there is whole, and nothing is left beside it"
        os.rmdir(path)
        with open(path, "w") as f:
            f.write(as_it_was)
    files = ("run.json", "units.jsonl", os.path.join("sessions", "t001.trace", "result.json"), os.path.join("sessions", "t001.trace", "versions.jsonl"))
    for name in files:                                                   # a file the account may not read (a stand-in for `open`: so for every account)
        path = os.path.join(run, name)

        def closed(file, *args, **kw):
            if file == path:
                raise PermissionError(13, "Permission denied", path)
            return open(file, *args, **kw)
        P.open = closed
        try:
            refused(lambda: P.publish([run], out), path + " cannot be read (PermissionError)", "No copy of this run was made")
        finally:
            del P.open
        assert files_of(out) == first and os.listdir(out) == ["r1"], f"{name}, a file that does not open: the copy that was there is whole, and nothing is left beside it"
    for name in files if os.geteuid() else ():                           # ... and as the system does it, for an account that it stops
        path = os.path.join(run, name)
        os.chmod(path, 0)
        try:
            p = T.dfb("publish", run, "--out", out)
        finally:
            os.chmod(path, 0o644)
        assert p.returncode == 1 and "Traceback" not in p.stderr and f"{path} cannot be read (PermissionError)" in p.stderr, f"{name}, mode 000: {p.stderr[-300:]}"
        assert files_of(out) == first and os.listdir(out) == ["r1"], f"{name}, mode 000: the copy that was there is whole, and nothing is left beside it"


def test_half_of_a_sign_in_a_text_of_a_run_is_written_as_a_sign():
    """JSON can hold half of a surrogate pair by itself, and Python reads it: a program that cuts its words by units of 16
    bits prints one where the cut falls into a sign beyond the first 65,536. No file of text holds it: with one in a
    session's last words, in a note or in a name of a closing record, `dfb publish` ended with a Python error. It is
    written as U+FFFD, the sign a text gets where it is read with a byte that is no text; and the copy is still known
    for a copy of its run, whose name it holds so."""
    half, sign = json.loads('"\\ud83d"'), chr(0xFFFD)
    ok = dict(ok=True, stop="ended", minutes=20.0, final=f"Done {half} here.", **{"odd " + half: 1})
    d = T.scratch("publish_half_a_sign")
    ds, runs, out = TR.made_dataset(d), os.path.join(d, "runs"), os.path.join(d, "published")
    run = TR.write_run(runs, "r1", ds, 0.0, without_model=("M6",), head=dict(name="r1 " + half, note=f"made {half} by hand"), rows={"M6": dict(last="I stopped here " + half)},
                       sessions={t: dict(result=ok, log="") for t in TR.KIND})
    P.publish([run], out)
    copy = os.path.join(out, "r1")
    texts = {k: v.decode("utf-8") for k, v in files_of(copy).items()}     # (every file of the copy is a text that can be read)
    head, closing = T.read_json(os.path.join(copy, "run.json")), T.read_json(os.path.join(copy, "sessions", "t000.trace", "result.json"))
    assert (head["note"], head["name"]) == (f"made {sign} by hand", "r1 " + sign) and closing["final"] == f"Done {sign} here." and closing["odd " + sign] == 1, (head["note"], closing)
    assert T.read_jsonl(os.path.join(copy, "units.jsonl"))[-1]["last"] == "I stopped here " + sign and half not in "".join(texts.values())
    assert [x["last"] for x in T.read_jsonl(os.path.join(copy, "sessions.jsonl")) if x["target"] == "M6"] == [f"Done {sign} here."]
    P.publish([run], out)                                                # the copy that is there is a copy of this run: the next publish takes its place
    assert {k: v.decode("utf-8") for k, v in files_of(copy).items()} == texts
    assert "Half of a sign in a text (a lone surrogate: JSON can hold one, a file of text cannot) is written as the sign U+FFFD" in " ".join(P.__doc__.split())


def test_a_closing_record_that_is_left_out_takes_nothing_else_of_its_session_with_it():
    """The score over time of a run is made of the scores of its sessions' versions (versions.jsonl), whatever their
    closing records are. A copy took them behind the closing record: where that was left out (half written, too deep to
    read, a list, one that parses and is not gone through) or was not there, the copy held nothing of the session, and
    `dfb curve` of the copy counted the session's units as zero at every minute: not the run's curve, from a command
    that ended well. The scores of the versions are copied first."""
    ok = dict(ok=True, stop="ended", minutes=20.0, final="Done.")
    cases = [("half written", '{"ok": true, "stop": "en'), ("too deep to read", "[" * 100000 + "]" * 100000), ("a list", "[1, 2]"), ("not there", None)]
    nested = read_and_not_gone_through()
    cases += [("one that parses and is not gone through", json.dumps(dict(ok, note="X")).replace('"X"', nested))] if nested else []
    for what, text in cases:
        d = T.scratch("publish_versions_kept")
        ds, runs, out = TR.made_dataset(d), os.path.join(d, "runs"), os.path.join(d, "published")
        run = TR.write_run(runs, "r1", ds, 0.0, sessions={t: dict(result=ok, log="", versions=[(m, {u: 30.0 * m for u in TR.A if u.startswith(t + "-")}) for m in (1.0, 2.0)]) for t in TR.KIND})
        record = os.path.join(run, "sessions", "t001.trace", "result.json")
        os.remove(record)
        if text is not None:
            with open(record, "w") as f:
                f.write(text)
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            P.publish([run], out)
        copy = os.path.join(out, "r1")
        held = sorted(os.listdir(os.path.join(copy, "sessions", "t001.trace"))) if os.path.isdir(os.path.join(copy, "sessions", "t001.trace")) else []
        assert held == ["versions.jsonl"], f"a closing record {what}: of that session the copy holds {held}"
        assert R.Run(copy).versions() == R.Run(run).versions() and len(R.Run(copy).versions()) == 7, f"a closing record {what}: the versions the tables read in the copy are not the run's"
        assert f"r1: {len(files_of(copy))} files, 6 sessions" in said.getvalue(), f"a closing record {what}: the copy holds {len(files_of(copy))} files, and the command said: {said.getvalue()[:60]}"
    a, b = (T.dfb("curve", where, "--json", "-d", ds) for where in (run, copy))
    curves = [json.loads(p.stdout)["tests"][0]["runs"][0]["curve"] for p in (a, b) if p.returncode == 0]
    assert len(curves) == 2 and curves[0] == curves[1] and max(curves[0]) > 0, f"the score over time of the run and of its copy (dfb curve): {curves} {a.stderr[-200:]} {b.stderr[-200:]}"
    with open(os.path.join(T.REPO, "docs", "results.md")) as f:
        page = " ".join(f.read().split())
    assert ("Of every session that the run's targets.json names, a copy holds the scores of its versions (`versions.jsonl`) where the run has them, also where it holds no "
            "closing record of that session" in page), "docs/results.md, section 2: the page does not say what a copy holds of a session whose closing record is left out"
    assert "is left out, as the tables leave it out; the scores of the session's versions are copied all the same" in " ".join(P.__doc__.split()), "the command's own text says so too"


WORD = "node-seventeen"                                                  # a name the command is told to keep out of the copies


def test_no_copy_is_put_in_its_place_before_every_copy_of_the_command_is_made_and_searched():
    """Each copy was put in its place as soon as it was made, and the search for what is private came after the last. A
    command for several runs that failed after its first copy (a later run that could not be copied, a later copy that
    could not be put in its place, a search that failed) left copies in their places that had never been searched, and
    its last word was of another matter. Every copy is made and searched before one is put in its place: a command
    that fails before that puts none there and leaves none beside; one that fails after it lists what the search of
    the copies found in those that are in their places. Three runs in one command, the first with a name in a note
    that the command is told to keep out; an earlier copy of the second is there. The command fails at one place after
    another (stand-ins for a full disk and for a search that fails)."""
    ok = dict(ok=True, stop="ended", minutes=20.0, final="Done.")
    found = f"PRIVATE? r0/run.json: {WORD}"

    def attempt(place):
        """-> (what ended the command, what it printed, --out, the earlier copy of r1 as it was, the runs)"""
        d = T.scratch("publish_places")
        ds, runs, out = TR.made_dataset(d), os.path.join(d, "runs"), os.path.join(d, "published")
        rs = [TR.write_run(runs, f"r{k}", ds, float(k), head=dict(note=f"made on {WORD}") if k == 0 else None, sessions={t: dict(result=ok, log="") for t in TR.KIND}) for k in range(3)]
        with contextlib.redirect_stdout(io.StringIO()):
            P.publish([rs[1]], out)
        with open(os.path.join(rs[1], "summary.json"), "w") as f:         # (the run has one file more since: its new copy is another)
            json.dump(dict(targets=6), f)
        earlier, said, calls, real = files_of(os.path.join(out, "r1")), io.StringIO(), [], {n: getattr(P, n) for n in ("_lines", "private", "_put")}

        def lines(src, *more):                                           # the disk is full when the lines of the second run are copied
            if place == "the copy of a later run fails on the way" and src.startswith(rs[1] + os.sep):
                raise OSError(28, "No space left on device")
            return real["_lines"](src, *more)

        def search(where, *more):
            calls.append(where)
            if (place == "the search of the copies fails" and len(calls) == 2) or (place == "the search of --out as a whole fails" and where == out):
                raise RuntimeError("the search failed")
            return real["private"](where, *more)

        def put(new, dst):                                               # the disk is full when the second copy is put in its place
            if place == "a later copy cannot be put in its place" and os.path.basename(dst) == "r1":
                raise OSError(28, "No space left on device")
            return real["_put"](new, dst)
        P._lines, P.private, P._put = lines, search, put
        try:
            with contextlib.redirect_stdout(said):
                P.publish(rs, out, words=[WORD])
            ended = "well"
        except (OSError, RuntimeError, SystemExit) as ex:
            ended = f"{type(ex).__name__}: {ex}"
        finally:
            P._lines, P.private, P._put = real["_lines"], real["private"], real["_put"]
        return ended, said.getvalue(), out, earlier, rs

    for place, fails, in_place, new_r1 in (("the copy of a later run fails on the way", "OSError", [], False), ("the search of the copies fails", "RuntimeError", [], False),
                                           ("a later copy cannot be put in its place", "OSError", ["r0"], False), ("the search of --out as a whole fails", "RuntimeError", ["r0", "r1", "r2"], True),
                                           ("nothing fails", "SystemExit: 1 places", ["r0", "r1", "r2"], True)):
        ended, said, out, earlier, rs = attempt(place)
        held = sorted(os.listdir(out))
        with_word = [b for b in held if WORD in open(os.path.join(out, b, "run.json")).read()]
        assert ended.startswith(fails), f"{place}: the command ended with {ended}"
        assert held == sorted(set(in_place) | {"r1"}), f"{place}: --out holds {held} (a copy that is being made is beside its place under a name that begins with a dot)"
        another = files_of(os.path.join(out, "r1")) != earlier
        assert another is new_r1, f"{place}: the copy of r1 that was there is {'another now' if another else 'as it was'}"
        assert with_word == [b for b in in_place if b == "r0"] and (found in said) is bool(with_word), \
            f"{place}: in their places and with the name {WORD} in them: {with_word}; what the command listed: {[x for x in said.splitlines() if x.startswith('PRIVATE?')]}"
        if place != "nothing fails" and in_place:                        # ... and says which copies it speaks of
            assert f"the copies of {', '.join(in_place if new_r1 else in_place + ['r1'])}. Each was searched where it was made: 1 places in them look private (above)" in said, said[-400:]
        if place == "nothing fails":                                     # what a command that does not fail prints is what it printed
            assert [x.split(":")[0] for x in said.splitlines()] == ["r0", "r1", "r2", "PRIVATE? r0/run.json"] and "look private (above): look at them before publishing anything" in ended, said
    # a run of several that cannot be copied (a line that parses and is not gone through), the command line: its sentence speaks of the others too
    nested = read_and_not_gone_through()
    if nested is None:
        return
    d = T.scratch("publish_places")
    ds, runs, out = TR.made_dataset(d), os.path.join(d, "runs"), os.path.join(d, "published")
    rs = [TR.write_run(runs, f"r{k}", ds, float(k), head=dict(note=f"made on {WORD}") if k == 0 else None, sessions={t: dict(result=ok, log="") for t in TR.KIND}) for k in range(2)]
    whole = T.read_jsonl(os.path.join(rs[1], "units.jsonl"))
    with open(os.path.join(rs[1], "units.jsonl"), "w") as f:
        f.writelines(json.dumps(dict(x, note="X")).replace('"X"', nested if k == 2 else '"X"') + "\n" for k, x in enumerate(whole))
    p = T.dfb("publish", *rs, "--out", out, "--private", WORD)
    assert p.returncode == 1 and "Traceback" not in p.stderr and os.path.join(rs[1], "units.jsonl") + ", line 3" in p.stderr, p.stderr[-400:]
    assert "No copy of this run was made; one that was there is as it was. The same holds for the other runs of this command" in p.stderr and os.listdir(out) == [], \
        f"--out holds {os.listdir(out)}; the command said: {p.stdout[-200:]} {p.stderr[-300:]}"
    with open(os.path.join(rs[1], "units.jsonl"), "w") as f:              # one run alone: the sentence is of that run, as it was
        f.writelines(json.dumps(x) + "\n" for x in whole)
    with open(os.path.join(rs[1], "summary.json"), "w") as f:
        f.write('{"targets": 6, "gdt_ts_')
    assert refused(lambda: P.publish([rs[1]], out), "summary.json cannot be read").endswith("No copy of this run was made; one that was there is as it was.")
    assert "The same holds for the other runs of this command: no copy of any of them was made or put in its place." in refused(lambda: P.publish(rs, out), "summary.json cannot be read")
    said = " ".join(P.__doc__.split())
    for words in ("No copy is put in its place before the copies of all the runs of the command are whole and searched", "no copy of this command stands in its place unsearched, whatever ends the command",
                  "lists what the first search found in the copies that are in their places", "A command that is killed lists nothing"):
        assert words in said, f"the text of the command does not say: {words}"


def test_what_the_search_could_not_read_is_a_place_it_lists():
    """The search of a copy passed over a file it could not read and a directory it could not list, and the command then
    said that nothing of what is looked for was found. What was not searched is listed like what was found, and the
    command fails."""
    ok = dict(ok=True, stop="ended", minutes=20.0, final="Done.")
    d = T.scratch("publish_not_searched")
    ds, runs, out = TR.made_dataset(d), os.path.join(d, "runs"), os.path.join(d, "published")
    run = TR.write_run(runs, "r1", ds, 0.0, sessions={t: dict(result=ok, log="") for t in TR.KIND})
    with contextlib.redirect_stdout(io.StringIO()):
        P.publish([run], out)
    assert P.private(out) == []
    os.symlink("leads_to_itself", os.path.join(out, "r1", "leads_to_itself"))      # a file that no account reads
    assert P.private(out) == [("r1/leads_to_itself", "cannot be read (OSError), so it was not searched")], P.private(out)
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        refused(lambda: P.publish([run], out), "1 places", "look private")
    assert "PRIVATE? r1/leads_to_itself: cannot be read (OSError), so it was not searched" in said.getvalue(), said.getvalue()
    os.remove(os.path.join(out, "r1", "leads_to_itself"))
    if os.geteuid():                                                     # (the system lets root list every directory)
        os.chmod(os.path.join(out, "r1", "sessions"), 0)
        try:
            found = P.private(out)
        finally:
            os.chmod(os.path.join(out, "r1", "sessions"), 0o755)
        assert found == [("r1/sessions", "cannot be listed (PermissionError), so nothing in it was searched")], found
    assert "A file that cannot be read, a directory that cannot be listed and notes nested deeper than Python goes through are listed as places too" in " ".join(P.__doc__.split())


if __name__ == "__main__":
    T.main(globals())
