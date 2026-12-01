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
"""The isolation of a run as an option: `--isolation sandbox | container` (docs/isolation.md) at the level of a run.

    python -m pytest tests/test_isolation_option.py        or        python tests/test_isolation_option.py [WORD ...]

Checked: the option on the command line, in a job file and in the line that starts a run (what `--dry-run` prints and
the fleet sends); what is refused before anything starts (an agent that runs in a container only, under the sandbox; a
run of an existing name under the other isolation; parts of the two ways put together; container isolation where Docker
is not); what a run records, and what its sessions are told; that the tables never put runs of the two ways into one
cell, and name the isolation only where the runs on a board differ in it; the rows of `dfb doctor` with and without
Docker; what `dfb setup` says, that it changes nothing unasked, that it ends by what the examiner itself needs and says
in one line each whether sessions can be isolated in the sandbox and in containers here; and that `dfb --docker` hands
the Docker socket to the examiner's container for container isolation and for nothing else.

Most of it needs neither Docker nor the sandbox: where a run is made, its sessions are a stand-in of this file that
writes a model and notes what it was started with, and Docker is a stand-in that notes what it was asked. The tests at
the end start real containers of the session image. They skip, with the reason, where Docker or the image is missing;
every container they start carries the label of a run of this file, or a name drawn here, and is removed whatever
happens. No model is called anywhere.
"""
import contextlib
import csv
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import __version__  # noqa: E402
from dfbench import agents, cli, cli_run, doctor, jobs, session, tasktext  # noqa: E402
from dfbench import config as C  # noqa: E402
from dfbench import container as K  # noqa: E402
from dfbench import docker as D  # noqa: E402
from dfbench import run as R  # noqa: E402
from dfbench import setup as S  # noqa: E402
from dfbench.report import board as B  # noqa: E402
from dfbench.report import render, views  # noqa: E402
from dfbench.report import runs as RUNS  # noqa: E402

NOWHERE = "/nonexistent/dfb-test/docker"             # a docker command that is not there
IMAGE_ID = "sha256:" + "5e" * 32                     # what the stand-in for Docker says the session image's id is


def refused(f, *words):
    """f() must end with a message for the person who made the mistake, holding these words."""
    try:
        f()
    except SystemExit as ex:
        assert all(w in str(ex) for w in words), f"the message does not say {words}: {ex}"
        return str(ex)
    assert False, "what cannot be run was accepted in silence"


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


@contextlib.contextmanager
def environment(**values):
    """The environment of this process with these variables for a while (None: without the variable)."""
    before = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        yield
    finally:
        for k, v in before.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def write(d, name, text):
    p = os.path.join(d, name)
    with open(p, "w") as f:
        f.write(text)
    return p


# ------------------------------------------------------------------------------------------------ stand-ins: a session, and Docker
def stand_in_session(noted):
    """What takes the place of session.run: it writes a model for the chain of the task text, the records a run reads of
    a session, and notes how it was started."""
    def run(agent, model, prompt, workdir, **kw):
        noted.append(("session", kw.get("isolation"), kw.get("run_label"), kw.get("who")))
        trace = workdir + ".trace"
        for x in (workdir, workdir + ".private", os.path.join(trace, "models")):
            os.makedirs(x, exist_ok=True)
        chain = max((x.strip() for x in prompt.split("\n") if re.fullmatch(r"[A-Z]{10,}", x.strip())), key=len)
        text = T.pdb(chain, int(len(chain) * 0.6)) + "TER\nEND\n"
        for p in (os.path.join(workdir, "model.pdb"), os.path.join(trace, "models", "v001.pdb")):
            write(os.path.dirname(p), os.path.basename(p), text)
        write(os.path.join(trace, "models"), "index.jsonl", json.dumps(dict(file="v001.pdb", name="model.pdb", t=1.0, bytes=len(text), atoms=text.count("ATOM"))) + "\n")
        res = dict(ok=True, final="The model is in model.pdb.", minutes=0.0, turns=1, cost_usd=0.0, stop="ended", harness="stand-in", model=model, isolation=kw.get("isolation"))
        write(trace, "result.json", json.dumps(res))
        return res
    return run


@contextlib.contextmanager
def stand_in_docker(noted, left=()):
    """Docker and the session image, as far as a run asks about them: they are there. What is removed by a run's label is
    noted; `left`: the containers the first such question finds."""
    found = [list(left)]

    def remove_leftovers(run, *a, **k):
        noted.append(("remove_leftovers", run))
        return found.pop() if found else []

    with changed(K, available=lambda *a, **k: (True, "a stand-in for Docker"), image_id=lambda *a, **k: IMAGE_ID, remove_leftovers=remove_leftovers,
                 host_path=lambda path, *a, **k: os.path.abspath(path)), \
            changed(doctor, starts_in_a_container=lambda a, *x, **k: (True, "made-up 2.0, the one of the image")):
        yield


def docker_missing():
    """-> why no session's container can be started on this machine ('' if one can)."""
    ok, why = K.available()
    return "" if ok else why


def needs_docker():
    if docker_missing():
        T.skip("no session's container can be started here: " + docker_missing())


def row(rows, what):
    """The one row of the doctor that is called so."""
    found = [r for r in rows if r[0].strip() == what]
    assert len(found) == 1, f"{len(found)} rows `{what}` in {[r[0] for r in rows]}"
    return found[0]


def mounted(words):
    """-> {path on this machine: path in the container} of the `-v` options of a command line."""
    return {words[k + 1].split(":")[0]: words[k + 1].split(":")[1] for k, x in enumerate(words) if x == "-v"}


# ------------------------------------------------------------------------------------------------ the option
def test_the_option_on_the_command_line_in_a_job_file_and_in_the_line_of_a_run():
    d = T.scratch("option_described")
    ds, ag = T.dataset(d), T.agent(d, "model", name="made-up")
    ap = cli.parser()
    with changed(C, ISOLATION="sandbox"):
        plain = jobs.make(agent="claude-code", model="vertex/claude-fable-5-2")
        assert plain["isolation"] == "sandbox" and plain["name"] == "claude-fable-5-2_claude-code_set16_open-book_r1", "nothing said: the sandbox, and the name a run always had"
        boxed = jobs.make(agent="claude-code", model="vertex/claude-fable-5-2", isolation="container")
        assert boxed["isolation"] == "container" and boxed["name"] == "claude-fable-5-2_claude-code_set16_open-book_container_r1", "a name says what differs from the main way"
        assert set(plain) == set(jobs.FIELDS) and "isolation" in jobs.FIELDS
        refused(lambda: jobs.make(agent="x", model="m", isolation="vm"), "vm", "sandbox", "container")
        # the line of a run carries it, and describes the same run when it is read again
        for s in (jobs.make(name="one", agent=ag, model="none", dataset=ds, setting="closed-book", evaluator="none", minutes=1),
                  jobs.make(name="two", agent=ag, model="none", dataset=ds, setting="closed-book", evaluator="none", minutes=1, isolation="container")):
            line = jobs.command(s)
            assert line[line.index("--isolation") + 1] == s["isolation"], line
            a = ap.parse_args(line[1:])
            assert a.isolation == s["isolation"] and cli_run.specs(a) == [s], "the command line of the run describes the same run"
        assert ap.parse_args(["run", "-a", "x", "-m", "m"]).isolation is None, "not given: for the machine's setting to decide"
        old = {k: v for k, v in plain.items() if k != "isolation"}        # a description made before there was a choice (a fleet's record of a run)
        assert "--isolation" not in jobs.command(old), "it names no isolation: the machine that starts it decides"
        # a job file: for all its runs, for a table, or as a list that stands for one run per way
        specs = jobs.from_file(write(d, "jobs.toml", '''
[defaults]
agent = "claude-code"
model = "vertex/claude-fable-5-2"
isolation = "container"

[[runs]]
setting = "closed-book"

[[runs]]
isolation = "sandbox"

[[runs]]
agent = "gemini-cli"
model = "vertex/gemini-4-neon"
isolation = ["sandbox", "container"]

[[runs]]
agent = "codex"
model = "m"
isolation = ["sandbox", "container"]
name = "codex_{isolation}_{k}"
'''))
        assert [s["isolation"] for s in specs] == ["container", "sandbox", "sandbox", "container", "sandbox", "container"]
        assert [s["name"] for s in specs] == ["claude-fable-5-2_claude-code_set16_closed-book_container_r1", "claude-fable-5-2_claude-code_set16_open-book_r1",
                                              "gemini-4-neon_gemini-cli_set16_open-book_r1", "gemini-4-neon_gemini-cli_set16_open-book_container_r1",
                                              "codex_sandbox_1", "codex_container_1"], [s["name"] for s in specs]
        refused(lambda: jobs.from_file(write(d, "bad.toml", '[[runs]]\nagent = "x"\nmodel = "m"\nisolation = "jail"\n')), "jail", "sandbox", "container")
        # beside a job file the option is refused: what is run is the file's to say
        a = ap.parse_args(["run", "-c", os.path.join(d, "jobs.toml"), "--isolation", "sandbox"])
        refused(lambda: cli_run.specs(a), "--isolation", "job file")
    with changed(C, ISOLATION="container"):                              # the machine's setting, where nothing is said
        assert jobs.make(agent="x", model="m")["isolation"] == "container" and jobs.make(agent="x", model="m", isolation="sandbox")["isolation"] == "sandbox"

    # through the command itself: the plan says the isolation, and the line it prints starts the same run
    there = ["-a", ag, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--dry-run", "-o", os.path.join(d, "runs")]
    r = T.dfb("run", *there, "--isolation", "container", env={"ISOLATION": ""})
    printed = [x for x in r.stdout.splitlines() if x.startswith("dfb run ")]
    assert r.returncode == 0 and "isolation container" in r.stdout and len(printed) == 1 and " --isolation container" in printed[0], r.stdout + r.stderr
    assert "_container_r1 " in printed[0], "the name the run was given by itself says so too"
    again = T.dfb(*printed[0].split()[1:], "--dry-run", "-o", os.path.join(d, "runs"), env={"ISOLATION": ""})
    assert again.returncode == 0 and [x for x in again.stdout.splitlines() if x.startswith("dfb run ")] == printed, again.stdout + again.stderr
    r = T.dfb("run", *there, env={"ISOLATION": ""})
    assert r.returncode == 0 and "isolation sandbox" in r.stdout and " --isolation sandbox" in r.stdout and "container" not in r.stdout, r.stdout + r.stderr
    r = T.dfb("run", *there, env={"ISOLATION": "container"})             # the machine's setting: in the environment, or in its machine file
    assert r.returncode == 0 and " --isolation container" in r.stdout, r.stdout + r.stderr
    r = T.dfb("run", *there, "--isolation", "vm")
    assert r.returncode != 0 and "sandbox" in r.stderr and "container" in r.stderr and "Traceback" not in r.stderr, r.stderr
    assert not os.path.exists(os.path.join(d, "runs")), "--dry-run starts nothing and writes nothing"


# ------------------------------------------------------------------------------------------------ the refusals
def test_an_agent_that_runs_in_a_container_only_is_refused_under_the_sandbox():
    d = T.scratch("option_agent")
    ds = T.dataset(d)
    ag = T.agent(d, "model", name="needs-box", isolation="container", container={"devices": ["pty"], "proc": True})
    with changed(C, ISOLATION="sandbox"):
        said = refused(lambda: T.run("r", ag, d, ds), "needs-box", "--isolation sandbox", '"isolation": "container"', "Add `--isolation container` to the command")
        assert '"devices": ["pty"]' in said and "job file" in said and "dfb doctor --isolation container" in said, said
        refused(lambda: R.plan(ag, "none", dataset=ds, setting="closed-book", evaluators=[]), "Add `--isolation container`")
        refused(lambda: R.plan(ag, "none", dataset=ds, setting="closed-book", evaluators=[], isolation="vm"), "'vm'", "sandbox", "container", "ISOLATION")
    assert not os.path.exists(os.path.join(d, "runs")), "a run that is refused leaves nothing behind"
    # the command says the same, also when it is only asked what it would do, and starts nothing
    for more in ([], ["--dry-run"], ["--isolation", "sandbox"]):
        r = T.dfb("run", "-a", ag, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "-o", os.path.join(d, "runs"), *more, env={"ISOLATION": ""})
        assert r.returncode != 0 and "Add `--isolation container` to the command" in r.stderr and "Traceback" not in r.stderr, r.stdout + r.stderr
    assert not os.path.exists(os.path.join(d, "runs"))
    # a description that asks for an exception without saying where it runs is not usable, under either isolation: it says what to add
    half = T.agent(d, "model", name="half", container={"proc": True})
    for isolation in ("sandbox", "container"):
        refused(lambda: R.plan(half, "none", dataset=ds, setting="closed-book", evaluators=[], isolation=isolation), "half", "is not usable", '"isolation": "container"')
    # the third thing a description may ask for, a port of the kernel's choice to listen on: known like the two others, and refused under the sandbox like them
    assert set(agents.EXCEPTIONS) == {"devices", "proc", "listen"} and agents.EXCEPTIONS["listen"] == (True, False)
    listens = T.agent(d, "model", name="listens", isolation="container", container={"devices": ["pty"], "listen": True})
    assert agents.check(agents.load(listens)) == [], agents.check(agents.load(listens))
    with changed(C, ISOLATION="sandbox"):
        refused(lambda: T.run("r", listens, d, ds), "listens", "--isolation sandbox", '"isolation": "container"', '"listen": true', "Add `--isolation container` to the command")
    assert R.plan(listens, "none", dataset=ds, setting="closed-book", evaluators=[], isolation="container")["exceptions"] == ["listen", "pty"], "in a container of its own it is given, and named"
    for k, value in enumerate(("yes", 1, None, ["tcp"])):
        bad = agents.check(agents.load(T.agent(d, "model", name=f"listens{k}", isolation="container", container={"listen": value})))
        assert bad == ["`container.listen` must be true or false"], (value, bad)
    alone = T.agent(d, "model", name="listens-anywhere", container={"listen": True})
    assert agents.check(agents.load(alone)) == ['`container` asks for what only a container of its own can give a session: say `"isolation": "container"` too']
    assert agents.check(agents.load(T.agent(d, "model", name="listens-not", container={"listen": False}))) == [], "a description that says it asks for nothing asks for nothing"
    assert not os.path.exists(os.path.join(d, "runs"))


def test_such_an_agent_runs_in_a_container_and_what_it_is_given_is_recorded():
    T.needs_scorer()
    d = T.scratch("option_agent_boxed")
    ds = T.dataset(d)
    ag = T.agent(d, "model", name="needs-box", isolation="container", container={"devices": ["pty"], "proc": True})
    assert not agents.check(agents.load(ag)), f"a description may say `isolation` and `container` (agents/README.md): {agents.check(agents.load(ag))}"
    noted = []
    with changed(session, run=stand_in_session(noted)), stand_in_docker(noted):
        summary = T.run("boxed", ag, d, ds, only=["M1"], isolation="container")
    head = T.read_json(os.path.join(T.run_dir(d, "boxed"), "run.json"))
    assert head["isolation"] == summary["isolation"] == "container" and head["container"]["exceptions"] == ["proc", "pty"], head.get("container")
    assert head["harness_file"]["container"] == {"devices": ["pty"], "proc": True}, "the description is kept with the run as it was written"


def test_container_isolation_is_refused_where_docker_is_not():
    d = T.scratch("option_no_docker")
    ds, ag = T.dataset(d), T.agent(d, "model")
    with changed(C, DOCKER=[NOWHERE]):
        said = refused(lambda: T.run("r", ag, d, ds, isolation="container"), "`--isolation container` cannot be used on this machine", NOWHERE, "DFB_DOCKER",
                       "dfb doctor --isolation container", "--isolation sandbox")
        assert "cannot be started" in said, "the message says what is missing: " + said
        assert not os.path.exists(os.path.join(d, "runs")), "a run that cannot begin leaves nothing behind"
        assert R.plan(ag, "none", dataset=ds, setting="closed-book", evaluators=[], isolation="container")["isolation"] == "container", "planning asks nothing of Docker"
    # the command: the check before a run names what is missing; without that check the run itself refuses
    there = ["-a", ag, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--targets", "M1", "--minutes", "1", "-o", os.path.join(d, "runs"),
             "--isolation", "container"]
    r = T.dfb("run", *there, env={"DFB_DOCKER": NOWHERE})
    assert r.returncode != 0 and "docker for session containers" in r.stderr and NOWHERE in r.stderr and "Traceback" not in r.stderr, r.stdout + r.stderr
    r = T.dfb("run", *there, "--no-preflight", env={"DFB_DOCKER": NOWHERE})
    assert r.returncode != 0 and "cannot be used on this machine" in r.stdout + r.stderr and "Traceback" not in r.stderr, r.stdout + r.stderr
    assert not os.path.isdir(os.path.join(d, "runs", "none_model_madeup_closed-book_eval-none_1m_container_r1", "sessions")), "no session was started"


def test_what_an_evaluator_needs_of_this_machine_depends_on_the_isolation():
    d = T.scratch("option_evaluators")
    ds, ag = T.dataset(d), T.agent(d, "model")
    nowhere, mine = os.path.join(d, "no_openmm"), os.path.join(d, "no_pyrosetta")
    libraries = dict(C.EVALUATORS, physics=dict(C.EVALUATORS["physics"], rx=[nowhere], pythonpath=nowhere),
                     rosetta=dict(C.EVALUATORS["rosetta"], rx=[mine + "/pyrosetta", mine + "/rosetta", mine], pythonpath=mine))
    plan = lambda evaluators, isolation: R.plan(ag, "none", dataset=ds, setting="closed-book", evaluators=evaluators, isolation=isolation)
    with changed(C, EVALUATORS=libraries, _ROSETTA=mine):
        # in the sandbox a session reads an evaluator's library on this machine: it must be here
        refused(lambda: plan(["physics"], "sandbox"), "the physics evaluator needs", nowhere)
        refused(lambda: plan(["rosetta"], "sandbox"), "the rosetta evaluator needs", mine)
        # in a container it reads the session image's; only what the image has the mere place of is taken from here
        assert plan(["geometry", "physics"], "container")["evaluators"] == ["geometry", "physics"], "a machine beside session containers needs no library of its own"
        refused(lambda: plan(["rosetta"], "container"), "the rosetta evaluator needs", mine)
        assert not R.needed_here(nowhere, "container") and R.needed_here(nowhere, "sandbox") and R.needed_here(mine + "/pyrosetta", "container") and R.needed_here(mine, "container")
        with changed(C, DOCKER=[NOWHERE]):
            found = doctor.rows(ds, "closed-book", ag, ["physics"], runs_dir=os.path.join(d, "runs"), isolation="container")
        assert row(found, "evaluator physics")[1:] == (True, "needs nothing of this machine: its library is the session image's", True), row(found, "evaluator physics")
        assert not row(found, "evaluator rosetta")[1] and "given to a session's container from this machine" in row(found, "evaluator rosetta")[2]
        assert not row(doctor.rows(ds, "closed-book", ag, ["physics"], runs_dir=os.path.join(d, "runs"), isolation="sandbox"), "evaluator physics")[1]


def test_a_run_of_the_same_name_under_the_other_isolation_is_another_test():
    T.needs_scorer()
    d = T.scratch("option_one_test")
    ds, ag = T.dataset(d), T.agent(d, "model")
    noted, runs = [], os.path.join(d, "runs")
    with changed(session, run=stand_in_session(noted)), stand_in_docker(noted), changed(C, ISOLATION="sandbox"):
        T.run("plain", ag, d, ds, only=["M1"])
        refused(lambda: T.run("plain", ag, d, ds, only=["M2"], isolation="container"), "a run of this name exists and is another test", "isolation: 'sandbox' there, 'container' now")
        T.run("boxed", ag, d, ds, only=["M1"], isolation="container")
        refused(lambda: T.run("boxed", ag, d, ds, only=["M2"]), "another test", "isolation: 'container' there, 'sandbox' now")
        refused(lambda: T.run("boxed", ag, d, ds, only=["M2"], isolation="sandbox"), "isolation: 'container' there, 'sandbox' now")
        assert [x for x in os.listdir(os.path.join(runs, "plain", "sessions")) if not x.startswith("t000")] == [], "the refused start made no session"
        # a run recorded before there was a choice was made in the sandbox: it goes on there, and nowhere else
        path = os.path.join(runs, "plain", "run.json")
        head = T.read_json(path)
        write(os.path.dirname(path), "run.json", json.dumps({k: v for k, v in head.items() if k != "isolation"}))
        refused(lambda: T.run("plain", ag, d, ds, only=["M2"], isolation="container"), "isolation: 'sandbox' there, 'container' now")
        T.run("plain", ag, d, ds, only=["M2"])
        assert T.read_json(path)["isolation"] == "sandbox" and len(T.units(d, "plain")) == 3, "the same test under its name: it went on, and now says how it was made"
        # parts made the two ways are not one run
        T.run("half_box", ag, d, ds, only=["M3"], isolation="container")
        refused(lambda: R.merge("whole", ["plain", "half_box"], runs_dir=runs), "not the same test", "isolation")
        assert not os.path.exists(os.path.join(runs, "whole")), "a merge that is refused leaves nothing behind"
        T.run("other_half", ag, d, ds, only=["M3"])
        assert R.merge("whole", ["plain", "other_half"], runs_dir=runs)["isolation"] == "sandbox"


# ------------------------------------------------------------------------------------------------ the record
def test_a_run_records_its_isolation_and_tells_its_sessions():
    T.needs_scorer()
    d = T.scratch("option_record")
    ds, ag = T.dataset(d), T.agent(d, "model")
    noted, said = [], []
    with changed(session, run=stand_in_session(noted)), changed(C, ISOLATION="sandbox"):
        plain = T.run("plain", ag, d, ds, only=["M1", "M2"])
        assert sorted(noted) == [("session", "sandbox", None, "t000"), ("session", "sandbox", None, "t001")], f"a session of the sandbox way is told so, and has no label: {noted}"
        head = T.read_json(os.path.join(T.run_dir(d, "plain"), "run.json"))
        assert head["isolation"] == plain["isolation"] == T.read_json(os.path.join(T.run_dir(d, "plain"), "summary.json"))["isolation"] == "sandbox"
        assert "container" not in head and head["harness_version"] == "made-up 1.0", "the program of this machine was asked for its version"
        del noted[:]
        with stand_in_docker(noted, left=["dfb-0123456789ab"]):
            boxed = T.run("boxed", ag, d, ds, only=["M1", "M2"], isolation="container", say=said.append)
            first = list(noted)
            del noted[:]
            T.run("boxed", ag, d, ds, only=["M1", "M2", "M3"], isolation="container")      # started again: it goes on, under the same label
            second = list(noted)
            del noted[:]
            T.run("boxed", ag, d, ds, only=["M1"], isolation="container", runs_dir=os.path.join(d, "elsewhere"))
            elsewhere = list(noted)
    rd = T.run_dir(d, "boxed")
    head, summary = T.read_json(os.path.join(rd, "run.json")), T.read_json(os.path.join(rd, "summary.json"))
    assert head["isolation"] == summary["isolation"] == boxed["isolation"] == "container"
    assert head["container"] == summary["container"] == dict(image=C.SESSION_IMAGE, image_id=IMAGE_ID, exceptions=[], memory_gb=None), head.get("container")
    assert [(x["isolation"], x["image_id"], x["memory_gb"]) for x in head["start_records"]] == [("container", IMAGE_ID, None)] * 2, "what each start was made with: the image, and no memory limit"
    assert "image_id" not in T.read_json(os.path.join(T.run_dir(d, "plain"), "run.json"))["start_records"][0] and "memory_gb" not in T.read_json(os.path.join(T.run_dir(d, "plain"), "run.json"))["start_records"][0]
    # the most memory a session's container may use (this machine's setting) is recorded with the run, start by start
    with changed(session, run=stand_in_session(noted)), stand_in_docker(noted), changed(C, SESSION_MEMORY_GB=6.5):
        T.run("boxed", ag, d, ds, only=["M1", "M2", "M3", "M4"], isolation="container")
    head = T.read_json(os.path.join(rd, "run.json"))
    assert head["container"]["memory_gb"] == 6.5 and [x["memory_gb"] for x in head["start_records"]] == [None, None, 6.5], head["start_records"]
    assert head["harness_version"] == "made-up 2.0, the one of the image", "under container isolation the version is the one of the program in the session image"
    label = first[0][1]
    assert re.fullmatch(r"boxed\.[0-9a-f]{12}", label), f"the label of a run: its name and a checksum of where it lies ({label})"
    assert first[0] == first[-1] == ("remove_leftovers", label) and sorted(first[1:-1]) == [("session", "container", label, "t000"), ("session", "container", label, "t001")], \
        f"what an earlier examiner left is removed by the run's label before a session starts, and again when the run ends; every session is told the isolation and the label: {first}"
    assert any("1 session container(s) of an earlier start" in x and "removed" in x for x in said), said
    assert second == [("remove_leftovers", label), ("session", "container", label, "t002"), ("remove_leftovers", label)], second
    assert elsewhere[0][0] == "remove_leftovers" and elsewhere[0][1].startswith("boxed.") and elsewhere[0][1] != label, \
        "a run of the same name under another runs directory is another run: its containers are not this one's"
    assert label == R.run_label(rd) and K.name(label, "t000") != K.name(elsewhere[0][1], "t000")
    # what the summary line of a run prints stays what it was; `dfb show` says the isolation
    shown = views.one_run_text(views.one_run(RUNS.assemble([RUNS.Run(rd)])[0][0]))
    assert "isolation container" in shown and f"session image {C.SESSION_IMAGE} ({IMAGE_ID.split(':')[1][:12]}), exceptions: none" in shown, shown
    assert "isolation sandbox" in views.one_run_text(views.one_run(RUNS.assemble([RUNS.Run(T.run_dir(d, "plain"))])[0][0]))


def test_an_examiner_beside_session_containers_needs_no_python_of_the_sessions():
    T.needs_scorer()
    d = T.scratch("option_bare")
    ds, ag = T.dataset(d), T.agent(d, "model")
    noted, said = [], []
    with changed(session, run=stand_in_session(noted)), stand_in_docker(noted), changed(C, RUNTIME=os.path.join(d, "no_python_of_the_sessions")):
        T.run("boxed", ag, d, ds, only=["M1"], evaluators=["geometry"], isolation="container", say=said.append)
    trace = os.path.join(T.run_dir(d, "boxed"), "sessions", "t000.trace")
    assert [x for x in said if "evaluations_all" in x and "left out" in x and "no_python_of_the_sessions" in x], f"what is left out is said, once: {said}"
    assert len([x for x in said if "left out" in x]) == 1 and not os.path.exists(os.path.join(trace, "evaluations_all"))
    assert "after_session_errors" not in T.units(d, "boxed")["M1-D1"], "and it is no error beside every session"


# ------------------------------------------------------------------------------------------------ the reports
UNITS = {"M1-D1": 10.0, "M2-D1": 20.0, "M2-D2": 40.0, "M3-D1": 30.0, "M4-D1": 50.0, "M5-D1": 60.0, "M6-D1": 70.0}      # the mean is 40


def made_run(runs, name, ds, plus=0.0, isolation=None, only=None, model="model-a", **more):
    """A made-up run directory as run.py writes it: every unit scores UNITS[unit] + plus. isolation: None = a run.json
    without the field, as every run had before there was a choice."""
    from dfbench import datasets
    recs = [(k, r) for k, r in enumerate(datasets.load(ds)) if only is None or r["target"] in only]
    d = os.path.join(runs, name)
    os.makedirs(os.path.join(d, "sessions"))
    head = dict(name=name, target_set=ds, dataset=ds, harness="agent-a", harness_version="agent-a 1.0", model=model, effort="high", endpoint_env={}, minutes=60.0, databases=False,
                evaluators=[], shared_cores=False, started=2000000000.0, harness_file={}, prompt_md5=tasktext.checksum(tasktext.task_text(ds, "closed-book", [])),
                setting="closed-book", provider="none", api="none", turns=400, fallback=[], fallback_always=False, rerun="paper", shard=None, bench_version=__version__,
                targets_planned=len(recs), units_planned=sum(len(r["units"]) for _, r in recs))
    if isolation:
        head["isolation"] = isolation
    if isolation == "container":
        head["container"] = dict(image="dream-folding-bench-session:" + __version__, image_id=IMAGE_ID, exceptions=["pty"])
    head.update(more)
    write(d, "run.json", json.dumps(head))
    write(d, "targets.json", json.dumps({f"t{k:03d}": r["target"] for k, r in recs}))
    rows = [dict(unit=u["unit"], target=r["target"], length=r["length"], gdt_ts=UNITS[u["unit"]] + plus, tm=round((UNITS[u["unit"]] + plus) / 100, 4), lddt=UNITS[u["unit"]] + plus,
                 model=True, atoms_per_residue=7.8, versions=1, minutes=30.0, turns=10, cost_usd=1.0, stop="ended", safeguard=False, setting="closed-book", provider="none",
                 session=f"t{k:03d}", ending="model") for k, r in recs for u in r["units"]]
    write(d, "units.jsonl", "".join(json.dumps(x) + "\n" for x in rows))
    return d


def test_the_tables_keep_runs_of_the_two_ways_apart():
    d = T.scratch("option_report")
    ds, runs = T.dataset(d), os.path.join(d, "runs")
    made_run(runs, "s1", ds, 0.0, "sandbox")
    made_run(runs, "s2", ds, 4.0, "sandbox")
    made_run(runs, "old", ds, 8.0, None)                                  # a run without the field: of the sandbox
    made_run(runs, "c1", ds, 20.0, "container")
    made_run(runs, "c2", ds, 30.0, "container")
    made_run(runs, "c_half", ds, 0.0, "container", only=["M1"], model="model-b")
    found = {r.name: r for r in RUNS.find([runs])[0]}
    assert found["old"].test.isolation == "sandbox" and found["old"].test == found["s1"].test and found["c1"].test != found["s1"].test, "the isolation is part of what a run tested"
    assert RUNS.Test("a", "m", "e", "d", "s", (), 60.0, "x").isolation == "sandbox"
    (b,), unread = B.build([runs])
    assert not unread and len(b["rows"]) == 2, "one model, one agent, one effort: two rows, because the runs were isolated in two ways"
    by = {r["isolation"]: r["settings"]["closed-book"] for r in b["rows"]}
    assert by["sandbox"]["runs"] == ["old", "s1", "s2"] and by["container"]["runs"] == ["c1", "c2"], "never one cell"
    assert abs(by["sandbox"]["gdt_ts"]["mean"] - 44.0) < 1e-9 and abs(by["container"]["gdt_ts"]["mean"] - 65.0) < 1e-9
    assert [x["isolation"] for x in b["incomplete"]] == ["container"]
    text = render.text([b])
    line = lambda words: [x for x in text.splitlines() if all(w in x for w in words)]
    assert "Isolation" in text and line(["model-a", "sandbox", "44.0 ± 4.0 (3)"]) and line(["model-a", "container", "65.0 ± 7.1 (2)"]), text
    assert line(["c_half", "container", "started for these targets only"]), "a run that is not complete says its isolation where the board has both"
    records = list(csv.DictReader(io.StringIO(render.as_csv([b]))))
    assert [(x["kind"], x["isolation"], x["runs"]) for x in records] == [("row", "container", "2"), ("row", "sandbox", "3"), ("incomplete", "container", "")], records
    # only the runs of one way
    (only,), _ = B.build([runs], isolation="container")
    assert [r["isolation"] for r in only["rows"]] == ["container"] and "Isolation" not in render.text([only]).split("Runs that are not complete")[0], \
        "one way on the board: no column"
    assert "isolation container." in render.text([only]), "a board of container runs alone says so above its table"
    (plain,), _ = B.build([runs], isolation="sandbox")
    words = render.text([plain]) + render.markdown([plain]) + render.as_csv([plain])
    assert [r["settings"]["closed-book"]["n"] for r in plain["rows"]] == [3] and "solation" not in words, "runs of the sandbox alone: their tables say nothing of isolation, as they never did"
    # runs side by side, and one run
    wholes = {w.name: w for w in RUNS.assemble(list(found.values()))[0]}
    side = views.side_by_side_text(views.side_by_side([wholes["s1"], wholes["c1"]]))
    assert "What the runs tested" in side and "isolation sandbox" in side and "isolation container" in side, side
    assert "What the runs tested" not in views.side_by_side_text(views.side_by_side([wholes["s1"], wholes["old"]])), "a run without the field is the same test as a sandbox run"
    curves = views.over_time([wholes["s1"], wholes["old"], wholes["c1"]])
    assert sorted((t["test"]["isolation"], len(t["runs"])) for t in curves["tests"]) == [("container", 1), ("sandbox", 2)], "runs of the two ways are never one curve"
    shown = views.one_run(wholes["c1"])
    assert shown["test"]["isolation"] == "container" and shown["container"]["exceptions"] == ["pty"]
    assert "isolation container" in views.one_run_text(shown) and "exceptions: pty" in views.one_run_text(shown)
    assert views.one_run(wholes["old"])["test"]["isolation"] == "sandbox" and views.one_run(wholes["old"])["container"] is None
    # the commands
    p = T.dfb("leaderboard", runs)
    assert p.returncode == 0 and "Isolation" in p.stdout and "65.0 ± 7.1 (2)" in p.stdout, p.stdout + p.stderr
    p = T.dfb("leaderboard", runs, "--isolation", "sandbox", "--format", "json")
    rows = json.loads(p.stdout)["datasets"][0]["rows"]
    assert [(r["isolation"], r["settings"]["closed-book"]["n"]) for r in rows] == [("sandbox", 3)], rows
    p = T.dfb("show", "c1", "-o", runs)
    assert p.returncode == 0 and "isolation container" in p.stdout and "exceptions: pty" in p.stdout, p.stdout + p.stderr


# ------------------------------------------------------------------------------------------------ the doctor
def test_the_doctor_without_docker():
    d = T.scratch("option_doctor")
    ds, ag = T.dataset(d), T.agent(d, "model")
    with changed(C, DOCKER=[NOWHERE]):
        three = doctor.container_rows()
        assert [r[0] for r in three] == ["docker for session containers", "session image", "a session container starts closed"] and not any(r[1] for r in three)
        assert NOWHERE in three[0][2] and "DFB_DOCKER" in three[0][2] and "not looked for" in three[1][2] and "not tried" in three[2][2], three
        assert all(r[3] for r in three) and not any(r[3] for r in doctor.container_rows(needed=False))
        boxed = doctor.rows(ds, "closed-book", ag, [], runs_dir=os.path.join(d, "runs"), isolation="container")
        lacking = doctor.missing(ds, "closed-book", ag, [], runs_dir=os.path.join(d, "runs"), isolation="container")
    assert [x for x in lacking if x.startswith("docker for session containers: ")] and [x for x in lacking if x.startswith("session image: ")] \
        and [x for x in lacking if x.startswith("a session container starts closed: ")], lacking
    # under the container way the programs of a session are the image's: what this machine has of them is not what a run waits for
    assert not row(boxed, "Python of the sessions")[3] and "session image" in row(boxed, "Python of the sessions")[2]
    assert not any(r[3] for r in boxed if r[0].startswith("search tool")) and row(boxed, "scorer (TMscore)")[3] and row(boxed, "sandbox (Landlock in the kernel)")[3]
    assert row(boxed, "agent model")[1] and "in a session's container" in row(boxed, "agent model")[2], row(boxed, "agent model")
    assert not [r for r in boxed if "starts in" in r[0]], "no session's container can start: the agent program is not tried in one"
    assert not [x for x in lacking if x.startswith(("Python of the sessions", "agent", "search tool"))], lacking
    # under the sandbox way Docker is not asked at all, unless the doctor is asked to show both
    def never(*a, **k):
        raise AssertionError("Docker was asked for a run of the sandbox way")
    with changed(K, docker_answers=never, image_ready=never, available=never):
        plain = doctor.rows(ds, "closed-book", ag, [], runs_dir=os.path.join(d, "runs"), isolation="sandbox")
        doctor.missing(ds, "closed-book", ag, [], runs_dir=os.path.join(d, "runs"), isolation="sandbox")
    assert not [r for r in plain if "container" in r[0] or r[0] == "session image"] and row(plain, "Python of the sessions")[3]
    with changed(C, DOCKER=[NOWHERE]):
        both = doctor.rows(ds, "closed-book", ag, [], runs_dir=os.path.join(d, "runs"), isolation="sandbox", containers=True)
    assert not row(both, "docker for session containers")[1] and not row(both, "docker for session containers")[3], "shown beside the sandbox way, and not needed for it"
    # an agent that runs in a container only: the doctor of the sandbox way says where to ask about it
    box = T.agent(d, "model", name="needs-box", isolation="container", container={"proc": True})
    r = row(doctor.rows(ds, "closed-book", box, [], runs_dir=os.path.join(d, "runs"), isolation="sandbox"), "agent needs-box")
    assert not r[1] and r[3] and "--isolation container" in r[2], r
    # the command
    p = T.dfb("doctor", "-d", ds, "--setting", "closed-book", "-a", ag, "-o", os.path.join(d, "runs"), "--isolation", "container", env={"DFB_DOCKER": NOWHERE})
    assert p.returncode == 1 and re.search(r"MISSING docker for session containers", p.stdout) and "`--isolation container`" in p.stdout and "dfb setup" in p.stdout, p.stdout + p.stderr
    assert not os.path.exists(os.path.join(d, "runs")), "the doctor changes nothing"


def test_what_the_probe_of_a_container_takes_for_closed():
    closed = dict(interfaces=["lo"], status=dict(CapInh="0000000000000000", CapPrm="0000000000000000", CapEff="0000000000000000", CapBnd="0000000000000000",
                                                CapAmb="0000000000000000", NoNewPrivs="1"), uid=1000, root_written=[], work=True, private=True, cwd="/work",
                  docker_socket=[], gateway=doctor.ANSWER)
    assert doctor.not_closed(closed) == []
    for change, word in ((dict(interfaces=["eth0", "lo"]), "network interfaces: eth0, lo"), (dict(status=dict(closed["status"], CapBnd="00000000a80425fb")), "capabilities"),
                         (dict(status=dict(closed["status"], NoNewPrivs="0")), "gain privileges"), (dict(uid=0), "root"), (dict(root_written=["/tmp"]), "can be written (/tmp)"),
                         (dict(work="Read-only file system"), "the workspace cannot be written"), (dict(private="Permission denied"), "private directory cannot be written"),
                         (dict(cwd="/"), "starts in /"), (dict(docker_socket=["/var/run/docker.sock"]), "the Docker socket is in it"),
                         (dict(gateway="error: Connection refused"), "socket did not answer"), (dict(status={}), "capabilities could not be read")):
        wrong = doctor.not_closed(dict(closed, **change))
        assert len(wrong) == 1 and word in wrong[0], (change, wrong)


# ------------------------------------------------------------------------------------------------ dfb setup
def test_setup_says_what_is_there_and_changes_nothing():
    d = T.scratch("option_setup")
    scorer, lines = os.path.join(d, "checkout", "scoring", "bin", "TMscore"), []
    with changed(C, DOCKER=[NOWHERE]):
        found = {r[0]: r for r in S.rows(scorer)}
        assert list(found) == ["python", "numpy", "scorer", "sandbox", "session python", "docker", "session image", "image"]
        assert found["python"][2] == (sys.version_info[:2] >= (3, 11)) and not found["scorer"][2] and not found["docker"][2] and not found["session image"][2] and not found["image"][2]
        assert found["sandbox"][2] == (doctor.landlock_abi() >= 6) and found["session python"][2] == os.path.isfile(os.path.join(C.RUNTIME, "bin", "python"))
        assert all(found[k][4] for k in ("python", "numpy", "scorer", "sandbox")), "what the examiner needs whatever its sessions run in"
        assert not any(found[k][4] for k in ("session python", "docker", "session image", "image")), "what one way to isolate a session needs is asked for only with that way"
        assert [k for k, r in {r[0]: r for r in S.rows(scorer, "container")}.items() if r[4]] == ["python", "numpy", "scorer", "sandbox", "docker", "session image"]
        assert [k for k, r in {r[0]: r for r in S.rows(scorer, "sandbox")}.items() if r[4]] == ["python", "numpy", "scorer", "sandbox", "session python"]
        assert NOWHERE in found["docker"][3] and "not looked for" in found["session image"][3]
        ok = S.report(False, scorer, lines.append)
        text = "\n".join(lines)
        assert not ok and re.search(r"MISSING the scorer's program", text) and re.search(r"absent +docker", text) and re.search(r"absent +the benchmark's image", text), text
        assert "nothing was changed" in text and "dfb setup --yes" in text and "dfbench/scoring/build.sh" in text and "docker/build.sh" in text and "DFB_DOCKER" in text, text
        del lines[:]
        assert not S.report(True, scorer, lines.append) and "NOT copied" in "\n".join(lines), "asked to do what it can, where Docker is not: it says why it did not"
    assert os.listdir(d) == [], "neither question made a file or a directory"
    write(d, "not_a_scorer", "#!/bin/sh\necho something else\n")
    os.chmod(os.path.join(d, "not_a_scorer"), 0o755)
    assert S.scorer_runs(os.path.join(d, "not_a_scorer")) == (False, "it starts, and does not print what the TMscore program prints")
    assert "setup" in T.dfb("--help").stdout


def test_setup_finds_the_scorer_of_this_checkout_where_it_is_built():
    """The scorer of this checkout, where it is built: found, and tried (the test above asks for one that is not there)."""
    T.needs_scorer()
    here = {r[0]: r for r in S.rows()}
    assert here["scorer"][2] and here["numpy"][2], here


def said_of_setup(isolation=None, **there):
    """What `dfb setup` says and how it ends (0 or 1) on a machine that has (True) or lacks (False) each thing named in
    `there`, which stands for what the machine itself was found to have; what is not named is there."""
    def rows(scorer=S.SCORER, asked=None):
        needed = dict(python=True, numpy=True, scorer=True, sandbox=True, docker=asked == "container", image=False)
        needed.update({"session python": asked == "sandbox", "session image": asked == "container"})
        details = {"sandbox": "Landlock version 8" if there.get("sandbox", True) else "Landlock version 0; a session's sandbox needs version 6 or newer", "session python": C.RUNTIME}
        return [(key, f"what is called {key}", there.get(key, True), details.get(key, "its detail"), needed[key], f"how {key} is got") for key in needed]

    def available(*a, **k):
        return (True, "docker 29.0.0; the-session-image (0123456789ab), built from version 0") if there.get("docker", True) and there.get("session image", True) \
            else (False, "the session image the-session-image is not on this machine: docker/build.sh builds it" if there.get("docker", True) else "the docker command `docker` cannot be started")

    lines = []
    with changed(S, rows=rows), changed(K, available=available):
        ok = S.report(False, say=lines.append, isolation=isolation)
    return 0 if ok else 1, lines


def test_setup_ends_well_where_the_examiner_has_what_it_needs_and_says_which_isolation_can_be_used():
    """`dfb setup` on a machine without Docker ended with 1, though such a machine is ready for runs in the sandbox, which
    is what a run is given when nothing else is said: the fleet's setup called every such node not ready. It ends with 0
    when the examiner has its own four things. Whether sessions can be isolated each way is said in one line each, in a
    form that is read by `dfb fleet setup`; `--isolation` asks for one of the ways too."""
    both = ["sandbox isolation: possible (Landlock version 8; the Python of the sessions is " + C.RUNTIME + ")",
            "container isolation: possible (docker 29.0.0; the-session-image (0123456789ab), built from version 0)"]
    no_docker = "container isolation: not possible (the docker command `docker` cannot be started)"
    no_python = f'sandbox isolation: not possible (the Python of the sessions is not on this machine (RUNTIME = {C.RUNTIME}); docker/README.md, "Without Docker", says how the programs of a session are put on one)'
    for isolation in (None, "sandbox", "container"):
        code, lines = said_of_setup(isolation)
        assert code == 0 and lines[-2:] == both and "The examiner has what it needs on this machine." in lines[-3], (isolation, lines)
    # a machine without Docker: ready, and the line says why sessions cannot have containers here
    code, lines = said_of_setup(docker=False)
    assert code == 0 and lines[-2:] == [both[0], no_docker] and "The examiner has what it needs" in lines[-3] and not [x for x in lines if "MISSING" in x], lines
    assert said_of_setup("sandbox", docker=False)[0] == 0, "asked for the sandbox way: Docker is not what it needs"
    code, lines = said_of_setup("container", docker=False)
    assert code == 1 and lines[-2:] == [both[0], no_docker] and "1 things are MISSING on this machine: what is called docker." in lines[-3], lines
    assert "  what is called docker:  how docker is got" in lines, "what is asked for and missing is told with how to get it"
    # a machine with Docker and the session image and without the programs of a session: ready, for sessions in containers
    code, lines = said_of_setup(**{"session python": False})
    assert code == 0 and lines[-2:] == [no_python, both[1]], lines
    assert said_of_setup("container", **{"session python": False})[0] == 0 and said_of_setup("sandbox", **{"session python": False})[0] == 1
    # neither the programs of a session nor Docker: the examiner has its own, and no session can be isolated here yet, which is said in words too
    code, lines = said_of_setup(docker=False, **{"session python": False})
    assert code == 0 and lines[-2:] == [no_python, no_docker] and "sessions cannot be isolated here yet, in the sandbox or in containers" in lines[-3], lines
    # the session image is not there
    code, lines = said_of_setup(**{"session image": False})
    assert code == 0 and lines[-1] == "container isolation: not possible (the session image the-session-image is not on this machine: docker/build.sh builds it)", lines
    assert said_of_setup("container", **{"session image": False})[0] == 1
    # what the examiner itself needs is missing: never ready, whatever is asked for
    for key in ("python", "numpy", "scorer", "sandbox"):
        for isolation in (None, "sandbox", "container"):
            code, lines = said_of_setup(isolation, **{key: False})
            assert code == 1 and f"1 things are MISSING on this machine: what is called {key}." in lines[-3] and f"  what is called {key}:  how {key} is got" in lines, (key, isolation, lines)
    code, lines = said_of_setup(sandbox=False)                           # without the kernel's sandbox no session can be isolated, in a container or not
    assert [x.split(" (")[0] for x in lines[-2:]] == ["sandbox isolation: not possible", "container isolation: not possible"] and "Landlock version 0" in lines[-1], lines
    # an examiner that is root: Docker and the image are there, and no session's container is started by it; the rows cannot say so, the line does
    with changed(S, rows=lambda scorer=S.SCORER, asked=None: [(k, k, True, "Landlock version 8" if k == "sandbox" else C.RUNTIME, k != "image", "") for k in
                                                              ("python", "numpy", "scorer", "sandbox", "session python", "docker", "session image", "image")]), \
            changed(K, available=lambda *a, **k: (False, "the examiner runs as root")):
        lines = []
        assert not S.report(False, say=lines.append, isolation="container") and lines[-1] == "container isolation: not possible (the examiner runs as root)", lines
        assert "sessions cannot be isolated the container way here" in lines[-3] and S.report(False, say=lambda x: None, isolation="sandbox") and S.report(False, say=lambda x: None)
    assert S.line("container", False, "two\n lines   of words") == "container isolation: not possible (two lines of words)", "always one line"

    # the command, on this machine as it is and without Docker
    p = T.dfb("setup", env={"DFB_DOCKER": NOWHERE})
    last = p.stdout.rstrip("\n").split("\n")[-2:]
    assert last[0].startswith(("sandbox isolation: possible (", "sandbox isolation: not possible (")) and last[1].startswith("container isolation: not possible ("), p.stdout
    assert NOWHERE in last[1] or "Landlock version" in last[1], f"why not: the docker command that is not there, or first of all a kernel without the sandbox: {last[1]}"
    assert re.search(r"absent +docker \(container isolation\)", p.stdout) and "python 3.11 or newer" in p.stdout and "the scorer's program (TMscore)" in p.stdout and "Traceback" not in p.stderr, p.stdout + p.stderr
    needs = {r[0]: r[2] for r in S.rows()}
    assert p.returncode == (0 if all(needs[k] for k in ("python", "numpy", "scorer", "sandbox")) else 1), f"it ends by what the examiner needs alone: {needs}\n{p.stdout}"
    q = T.dfb("setup", "--isolation", "container", env={"DFB_DOCKER": NOWHERE})
    assert q.returncode == 1 and re.search(r"MISSING docker \(container isolation\)", q.stdout) and re.search(r"MISSING the session image", q.stdout) and "Traceback" not in q.stderr, q.stdout + q.stderr
    assert T.dfb("setup", "--isolation", "vm").returncode == 2


# ------------------------------------------------------------------------------------------------ dfb --docker
def test_the_examiners_container_is_given_the_docker_socket_for_container_isolation_only():
    d = T.scratch("option_docker")
    sock = os.path.join(d, "docker.sock")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(sock)
    gid = str(os.stat(sock).st_gid)
    run = ["run", "-a", "claude-code", "-m", "vertex/some-model"]
    line = lambda argv, **kw: D.command(D.translate(list(argv))[0], runs_dir=os.path.join(d, "runs"), **kw)
    given = lambda words: (mounted(words).get(os.path.realpath(sock)), words[words.index("--group-add") + 1] if "--group-add" in words else None, "DFB_DOCKER=docker" in words)
    try:
        with environment(DOCKER_HOST="unix://" + sock, ISOLATION=None, DFB_SESSION_IMAGE=None), changed(C, ISOLATION="sandbox", SESSION_IMAGE=f"dream-folding-bench-session:{__version__}"):
            for argv in (run + ["--isolation", "container"], run + ["--isolation=container"], ["doctor", "--isolation", "container"]):
                words = line(argv)
                assert given(words) == (D.SOCKET, gid, True), f"{argv}: the socket, the group it belongs to, the docker command of the image: {words}"
                assert words[-len(argv):] == argv and words.index("--group-add") < words.index(D.image()), "the command itself is passed as it is"
            for argv in (run, run + ["--isolation", "sandbox"], ["doctor"], ["leaderboard", "--isolation", "container"], ["show", "container"], ["agents"]):
                words = line(argv)
                assert given(words) == (None, None, False) and not [x for x in words if "docker.sock" in x], f"{argv}: no socket without container isolation: {words}"
            # a job file whose runs ask for it, and one whose runs ask for the sandbox
            boxed = write(d, "boxed.toml", '[defaults]\nagent = "claude-code"\nmodel = "vertex/some-model"\nisolation = "container"\n[[runs]]\nsetting = "closed-book"\n'
                                           '[[runs]]\nsetting = "open-book"\n')
            plain = write(d, "plain.toml", '[defaults]\nagent = "claude-code"\nmodel = "vertex/some-model"\nisolation = "container"\n[[runs]]\nisolation = "sandbox"\n')
            assert given(line(["run", "-c", boxed])) == (D.SOCKET, gid, True) and given(line(["run", "-c", plain])) == (None, None, False)
            assert given(line(["run", f"-c{boxed}"]))[2] and given(line(["run", f"--config={boxed}"]))[2]
            # one whose runs are isolated in both ways is refused: the socket would be in the container in which the sandbox sessions run
            both = write(d, "both.toml", '[defaults]\nagent = "claude-code"\nmodel = "vertex/some-model"\n[[runs]]\nsetting = "closed-book"\n[[runs]]\nisolation = ["sandbox", "container"]\n')
            refused(lambda: line(["run", "-c", both]), "isolated in more than one way", "container, sandbox", "Start two commands")
            # a container that is named is told its name: the examiner in it then need not find out which container it is
            assert "DFB_EXAMINER_CONTAINER=r1" in line(run + ["--isolation", "container"], name="r1") and not [x for x in line(run, name="r1") if "EXAMINER" in x]
            # the machine's setting, where the command says nothing: it reaches the container too
            with changed(C, ISOLATION="container"), environment(ISOLATION="container"):
                words = line(run)
                assert given(words) == (D.SOCKET, gid, True) and words[words.index("ISOLATION") - 1] == "-e", words
                assert given(line(run + ["--isolation", "sandbox"])) == (None, None, False), "what the command says wins"
                assert given(line(["run", "-c", plain])) == (None, None, False) and given(line(["leaderboard"])) == (None, None, False)
            machine = dict(C.MACHINE)
            try:
                C.MACHINE["ISOLATION"] = "container"
                with changed(C, ISOLATION="container"):
                    assert "ISOLATION=container" in line(run), "from the machine file, which the container cannot see, by value"
            finally:
                C.MACHINE.clear()
                C.MACHINE.update(machine)
            with changed(C, SESSION_IMAGE="my-session-image:7"):
                assert "DFB_SESSION_IMAGE=my-session-image:7" in line(run + ["--isolation", "container"]) and not [x for x in line(run) if "my-session-image" in x]
            # a word of the command that happens to name a directory here is not mounted for it
            old = os.getcwd()
            os.chdir(d)
            try:
                os.makedirs("container")
                assert os.path.join(d, "container") not in mounted(D.translate(run + ["--isolation", "container"])[2])
            finally:
                os.chdir(old)
        # no socket where the command asks for one: said, with the place
        with environment(DOCKER_HOST="unix://" + os.path.join(d, "no.sock")):
            refused(lambda: line(run + ["--isolation", "container"]), "Docker socket", os.path.join(d, "no.sock"), "DOCKER_HOST")
            assert line(run)
        with environment(DOCKER_HOST="unix://" + write(d, "a_file", "")):
            refused(lambda: line(run + ["--isolation", "container"]), "is not a socket")
        with environment(DOCKER_HOST="tcp://10.0.0.1:2375"):
            refused(lambda: line(run + ["--isolation", "container"]), "tcp://10.0.0.1:2375", "without --docker")
    finally:
        listener.close()
    assert "What holding that socket means" in D.__doc__ and "administrator of the machine" in D.__doc__, "the module says what holding the socket means"


# ================================================================================================ with Docker: real containers
def test_the_doctor_starts_a_closed_container_and_sees_an_open_one():
    needs_docker()
    three = doctor.container_rows()
    assert [r[1] for r in three] == [True, True, True], three
    assert "docker" in three[0][2] and C.SESSION_IMAGE in three[1][2] and "removed again" in three[2][2], three
    ok, seen = doctor.session_container_closed()
    assert ok and "no network interface but the loopback" in seen and "the gateway's socket answers" in seen, seen
    # the same probe in a container that is NOT a session's (Docker's own defaults): it must say what is open
    name = K.name(None, None)
    try:
        r = subprocess.run(K.docker() + ["run", "--rm", "--name", name, "--cpuset-cpus", ",".join(map(str, doctor._probe_threads())), "--pull", "never",
                                         "--entrypoint", K.PYTHON, C.SESSION_IMAGE, "-I", "-c", doctor.PROBE, str(doctor.PROBE_PORT)],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
    finally:
        K.remove(name)
    found = [x for x in r.stdout.splitlines() if x.startswith("DFB-PROBE ")]
    assert r.returncode == 0 and found, r.stdout + r.stderr
    wrong = " | ".join(doctor.not_closed(json.loads(found[0][len("DFB-PROBE "):])))
    for word in ("network interfaces", "capabilities", "gain privileges", "its processes are root", "root file system can be written", "the workspace cannot be written",
                 "socket did not answer"):
        assert word in wrong, f"the probe did not see `{word}` in a container with Docker's defaults: {wrong}"


def test_the_doctor_of_a_run_in_containers():
    needs_docker()
    T.needs_scorer()
    d = T.scratch("option_doctor_real")
    ds, ag = T.dataset(d), T.agent(d, "model")
    started, said = doctor.starts_in_a_container(agents.load(ag))
    assert started and said == "made-up 1.0", f"`program --version` as a session of the container way: {said}"
    broken = dict(agents.load(ag), program="/usr/bin/false")              # a program of the image that fails when it is started
    started, said = doctor.starts_in_a_container(broken)
    assert not started and "exit code 1" in said and "in a session's container" in said, said
    p = T.dfb("doctor", "-d", ds, "--setting", "closed-book", "-a", ag, "-o", os.path.join(d, "runs"), "--isolation", "container")
    for word in (r"ok +docker for session containers", r"ok +session image", r"ok +a session container starts closed", r"ok +agent model starts in a session's container +made-up 1\.0",
                 r"can run the benchmark with every session in a container of its own"):
        assert re.search(word, p.stdout), f"`{word}` is not in:\n{p.stdout}\n{p.stderr}"
    assert p.returncode == 0 and not os.path.exists(os.path.join(d, "runs")), "the doctor changes nothing: " + p.stdout[-600:]
    assert not [x for x in doctor.missing(ds, "closed-book", ag, [], runs_dir=os.path.join(d, "runs"), isolation="container")], "what the check before a run finds missing: nothing"


def test_a_run_in_containers_and_what_an_examiner_left():
    needs_docker()
    T.needs_scorer()
    if T.landlock_abi() < 6:
        T.skip(f"the sandbox inside a session's container needs Landlock version 6 or newer; this kernel has {T.landlock_abi()}")
    d = T.scratch("option_real")
    ds, ag = T.dataset(d), T.agent(d, "model")
    rd, said = T.run_dir(d, "boxed"), []
    label = R.run_label(rd)
    left = K.name(label, "t005")                                         # a container as an examiner of this run would have left it: this run's label, a session that never ends
    work, private = os.path.join(d, "left", "work"), os.path.join(d, "left", "private")
    os.makedirs(work)
    os.makedirs(private)
    stray = None
    try:
        with T.core() as cpus:
            stray = subprocess.Popen(K.command(["/usr/bin/sleep", "600"], cpus=cpus, name=left, mounts=dict(workspace=work, private=private), labels=K.labels(label, "t005")),
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            until = time.time() + 60
            while left not in K.leftovers(label) and time.time() < until:
                time.sleep(0.3)
            assert K.leftovers(label) == [left], "the container of the test did not start"
        summary = T.run("boxed", ag, d, ds, only=["M1", "M2"], isolation="container", say=said.append)
        assert K.leftovers(label) == [], "no container of the run is left: neither its sessions' nor the one an earlier examiner left"
        assert any("1 session container(s) of an earlier start" in x for x in said), said
        assert stray.wait(timeout=60) is not None
    finally:
        try:
            K.remove_leftovers(label)
        finally:
            if stray and stray.poll() is None:
                stray.kill()
    head = T.read_json(os.path.join(rd, "run.json"))
    assert head["isolation"] == summary["isolation"] == "container" and head["harness_version"] == "made-up 1.0", head["harness_version"]
    assert head["container"]["image"] == C.SESSION_IMAGE and str(head["container"]["image_id"]).startswith("sha256:") and head["container"]["exceptions"] == []
    assert summary["targets"] == 2 and summary["targets_without_model"] == 0 and summary["gdt_ts_mean"] > 0, summary
    for s in ("t000", "t001"):
        res = T.read_json(os.path.join(rd, "sessions", s + ".trace", "result.json"))
        assert res["isolation"] == "container" and res["ending"] == "model" and os.path.isfile(os.path.join(rd, "sessions", s, "model.pdb")), res
    # the same name under the sandbox is another test, and the reports read the run as a container run
    refused(lambda: T.run("boxed", ag, d, ds, only=["M3"], isolation="sandbox"), "another test", "isolation: 'container' there, 'sandbox' now")
    p = T.dfb("show", "boxed", "-o", os.path.join(d, "runs"))
    assert p.returncode == 0 and "isolation container" in p.stdout and f"session image {C.SESSION_IMAGE}" in p.stdout and "exceptions: none" in p.stdout, p.stdout + p.stderr


def test_setup_copies_the_scorer_out_of_the_benchmarks_image():
    ok, why = K.docker_answers()
    if not ok:
        T.skip("Docker does not answer here: " + why)
    there, about, version = S.image(D.image())
    if not there or version != __version__:
        T.skip(f"the benchmark's image {D.image()} of this code's version is not on this machine ({about})")
    d = T.scratch("option_setup_real")
    scorer, box, lines = os.path.join(d, "bin", "TMscore"), "dfb-setup-test-" + os.urandom(4).hex(), []
    try:
        assert not S.report(False, scorer, lines.append) and not os.path.exists(os.path.dirname(scorer)), "without --yes nothing is made"
        assert "dfb setup --yes" in "\n".join(lines)
        done, what = S.copy_scorer(scorer, box=box)
        assert done and "copied out of" in what, what
        st = os.stat(scorer)
        assert st.st_uid == os.getuid() and st.st_mode & 0o111 and os.listdir(os.path.dirname(scorer)) == ["TMscore"], "the program is this account's, can be run, and nothing lies beside it"
        assert S.scorer_runs(scorer) == (True, "") and {r[0]: r for r in S.rows(scorer)}["scorer"][2]
        code, out, _ = S._ask(["ps", "-a", "--filter", f"name=^{box}$", "--format", "{{.Names}}"])
        assert code == 0 and out.strip() == "", "the container the scorer was read from is removed"
        shutil.rmtree(os.path.dirname(scorer))
        del lines[:]
        S.report(True, scorer, lines.append)                             # what `dfb setup --yes` does
        assert os.path.isfile(scorer) and "copied out of" in lines[0] and re.search(r"ok +the scorer's program", "\n".join(lines)), "\n".join(lines)
    finally:
        S._ask(["rm", "-f", box], 60)


if __name__ == "__main__":
    T.main(globals())
