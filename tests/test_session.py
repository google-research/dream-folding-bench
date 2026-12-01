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
"""One session and its trace (session.py, streams.py), with made-up agent programs: no model is called.

    python -m pytest tests/test_session.py        or        python tests/test_session.py

A made-up program says, reasons, runs tools, writes two versions of its model and of its notes and keeps a report; the
trace beside its workspace must hold all of it: every line it printed, the timeline that does not depend on the program,
every version of the model and of the notes, the report as it grew, the size of the workspace, the result. The watch
over a workspace leaves, for an ordinary one, the trace the code of the published runs left, follows no link a session
puts there, and no name or pipe ends it; what it opens it closes again, it reads no more of a file than its limit,
its measure of the workspace follows no directory that turns into a link, no depth of directories ends it, and it
holds few descriptors of the examiner however deep a tree is. A session whose agent program the examiner could not
start (a start the machine refuses, or the thread that reads the program; a program or a directory that is not there,
a processor that is not this machine's) is no session that ended, and its result says so; where not even that result
can be written, no record of a session is left; a program that worked and then said what the sandbox says has run.
Then what a
session is given (its environment, its limits, its settings files) and what it is not given (anything of the
examiner's environment), the timelines of the three published agent programs' records, a parser of one's own, and what
is recorded of a session that ends without a closing record, of one whose program ended by itself at the session's
time, and of one whose model has no price. At the end, what is asked of an agent program before any session: its
version, in a home of its own, and whether it starts inside the sandbox of a session (`dfb doctor`, the check before
`dfb run`); and what is asked of these tests themselves: none leaves a part out without saying so (a part that needs
the sandbox or the scorer is a test of its own, which is skipped with the reason).
"""
import ast
import hashlib
import json
import os
import re
import resource
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import agents, session, streams  # noqa: E402
from dfbench import config as C  # noqa: E402

SEQ = T.sequence(1, 40)
TASK = f"Predict the three-dimensional structure of the following protein chain (40 residues).\n\n{SEQ}\n\nWrite your prediction to `model.pdb`.\n"


def test_the_trace_of_a_session():
    T.needs_sandbox()
    d = T.scratch("session_trace")
    ag = T.agent(d, "trace")
    wd = os.path.join(d, "sessions", "t000")
    with T.core() as cpus:
        res = session.run(ag, "none", TASK, wd, ro=dict(view=C.VIEW), minutes=1, cpus=cpus, who="t000", search_tools=False, start_gap=0)
    trace = wd + ".trace"
    assert sorted(os.listdir(os.path.dirname(wd))) == ["t000", "t000.private", "t000.trace"], "the trace and the program's own directory lie beside the workspace, not in it"
    assert sorted(os.listdir(wd)) == ["evaluations", "model.pdb", "notes.md", "view", "work"] and os.path.islink(os.path.join(wd, "view"))
    assert sorted(os.listdir(wd + ".private")) == ["cfg", "home", "tmp"]

    # every line the program printed, in order, with the second it arrived
    raw = T.read_jsonl(os.path.join(trace, "raw.jsonl"))
    assert len(raw) == 9 and all(set(x) == {"t", "line"} for x in raw) and [x["t"] for x in raw] == sorted(x["t"] for x in raw)
    assert raw[7]["line"] == "a notice of the program itself, not a record" and json.loads(raw[0]["line"])["type"] == "assistant"

    # the timeline that does not depend on the program
    ev = T.read_jsonl(os.path.join(trace, "events.jsonl"))
    assert [e["kind"] for e in ev] == ["say", "think", "tool", "result", "tool", "result", "retry", "other", "end"]
    assert ev[0]["text"] == "First I look at what is here." and ev[1]["text"] == "A helix is a fair first guess." and ev[1]["seconds"] == 1.5
    assert ev[2]["name"] == "Bash" and json.loads(ev[2]["input"]) == {"command": "ls"} and ev[3]["text"] == "view" and ev[3]["error"] is False
    assert ev[5]["text"].endswith("minutes left of 1"), f"`time_left` is on the session's PATH and knows the session's end: {ev[5]['text']!r}"
    assert (ev[6]["status"], ev[6]["attempt"]) == (529, 1) and ev[7]["record"] == "a notice of the program itself, not a record"
    assert ev[8]["ok"] is True and ev[8]["turns"] == 4 and ev[8]["cost_usd"] == 0.25 and ev[8]["final"] == "Done: model.pdb holds the second version."

    # every version of the model: what was too little to be a model is none
    models = T.read_jsonl(os.path.join(trace, "models", "index.jsonl"))
    assert [m["file"] for m in models] == ["v001.pdb", "v002.pdb"] and all(m["name"] == "model.pdb" for m in models), models
    assert all(m["atoms"] in (159, 160) for m in models), "160 atoms (the count as the published runs made it leaves out a record on the first line of the file)"
    assert 5 < models[0]["t"] < models[1]["t"] and all(m["bytes"] == os.path.getsize(os.path.join(trace, "models", m["file"])) for m in models)
    with open(os.path.join(trace, "models", "v001.pdb")) as f:
        assert f.read() == T.pdb(SEQ, 12) + "TER\nEND\n", "the first version as it was written"
    with open(os.path.join(trace, "models", "v002.pdb")) as f, open(os.path.join(wd, "model.pdb")) as g:
        assert f.read() == g.read() == T.pdb(SEQ, 28) + "TER\nEND\n", "the last version is the model the session left"
    assert sorted(os.listdir(os.path.join(trace, "models"))) == ["index.jsonl", "v001.pdb", "v002.pdb"]

    # every version of the text files at the top of the workspace
    files = T.read_jsonl(os.path.join(trace, "files", "index.jsonl"))
    assert [(f["file"], f["name"]) for f in files] == [("notes.md.v001", "notes.md"), ("notes.md.v002", "notes.md")], files
    with open(os.path.join(trace, "files", "notes.md.v001")) as f, open(os.path.join(trace, "files", "notes.md.v002")) as g:
        assert f.read() == "# Plan\n\n- build a helix\n" and g.read() == "# Plan\n\n- build a helix\n- bend it later\n"

    # the report of an evaluator, kept again when it had grown
    reports = T.read_jsonl(os.path.join(trace, "evaluations", "index.jsonl"))
    assert [r["file"] for r in reports] == ["001.txt", "001.txt"] and [r["first"] for r in reports] == [True, False] and [r["complete"] for r in reports] == [False, True], reports
    with open(os.path.join(trace, "evaluations", "001.txt")) as f:
        assert f.read().endswith("(complete: 1 of 1 evaluators)\n")

    size = T.read_jsonl(os.path.join(trace, "workspace.jsonl"))
    assert size and all(set(x) == {"t", "files", "bytes"} for x in size)

    # the result
    assert res == T.read_json(os.path.join(trace, "result.json"))
    assert (res["ok"], res["final"], res["turns"], res["cost_usd"], res["cost_from"], res["exit_code"], res["stop"]) == \
        (True, "Done: model.pdb holds the second version.", 4, 0.25, "the program", 0, "ended"), res
    assert (res["harness"], res["model"], res["provider"], res["api"], res["tokens"]) == ("trace", "none", "none", "none", {"input_tokens": 10, "output_tokens": 5}), res
    assert res["effort"] is None, "a program that is given no effort has none on record"
    assert 0.2 <= res["minutes"] < 1


def test_whatever_the_examiner_starts_is_told_who_starts_it():
    """A supervisor asks who its parent is when it begins; an examiner that was killed in the moment a supervisor takes to
    begin left a session, or a gateway, that nothing ended. Every supervisor is told the examiner's process number
    (--starter): with another parent it starts nothing (tests/test_supervise.py). Sessions and gateways are started
    through the one function that says it. The relay of a session in a container is started by the examiner itself,
    with the same word: it starts no process, and behind a supervisor it watched the supervisor (one that was killed
    as the relay began left a relay for good). Supervisor and relay load nothing of the examiner's Python but its
    standard library (-I -S): the supervisor starts a session of this machine with its own environment, and a Python
    whose installation sets variables for itself as it starts gave such a session variables its plan does not hold."""
    me = str(os.getpid())
    assert session._supervised(["x", "y"]) == [sys.executable, "-I", "-S", session.SUPERVISE, "--starter", me, "--", "x", "y"]
    assert session._supervised(["x"], grace=3, on_end=["docker", "rm", "-f", "NAME"], remove=["/a/env.json", "/b"]) == \
        [sys.executable, "-I", "-S", session.SUPERVISE, "--starter", me, "--grace", "3", "--on-end", '["docker", "rm", "-f", "NAME"]', "--remove", "/a/env.json", "--remove", "/b", "--", "x"]
    with open(os.path.join(C.PACKAGE, "session.py")) as f:
        text = f.read()
    started = [line.strip() for line in text.splitlines() if "subprocess.Popen(" in line]
    assert len(started) == 3 and sum("subprocess.Popen(_supervised(" in x for x in started) == 1 and sum("subprocess.Popen(start," in x for x in started) == 1 \
        and text.count("start = _supervised(") == 2, f"session.py starts a process in three places: a gateway and a session, each through its supervisor, and a relay: {started}"
    relay = [line.strip() for line in text.splitlines() if line.strip().startswith("argv = [sys.executable") and "RELAY" in line]
    assert len(relay) == 1 and relay[0].startswith('argv = [sys.executable, "-I", "-S", RELAY,') and relay[0].endswith('"--starter", str(os.getpid())]') \
        and "p = subprocess.Popen(argv, " in text, f"the relay is started by the examiner itself and told the examiner's number: {relay}"


def test_the_supervisor_of_a_session_under_way_carries_the_examiners_number():
    """The same (the test above) of a session of this machine, looked at while it runs: its supervisor carries the number
    of this process, and loads nothing of the examiner's Python but its standard library."""
    T.needs_sandbox()
    me = str(os.getpid())
    d = T.scratch("session_starter")
    ag, wd, got = T.agent(d, "slow:4"), os.path.join(d, "sessions", "t000"), {}

    def go():
        with T.core() as cpus:
            got["result"] = session.run(ag, "none", TASK, wd, ro=dict(view=C.VIEW), minutes=1, cpus=cpus, who="t000", search_tools=False, start_gap=0)

    t = threading.Thread(target=go)
    t.start()
    try:
        wait_for(lambda: os.path.exists(os.path.join(wd, "started.txt")) or not t.is_alive(), 60, "the session to be under way")
        told = []
        for pid in [x for x in os.listdir("/proc") if x.isdigit() and int(x) != os.getpid()]:
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    w = f.read().split(b"\0")[:-1]
            except OSError:
                continue
            if any(x.endswith(b"/supervise.py") for x in w[:4]) and (wd + ".private").encode() in w:
                told.append((w[w.index(b"--starter") + 1] if b"--starter" in w else None, w[1:3]))
    finally:
        t.join(60)
    assert told == [(me.encode(), [b"-I", b"-S"])] and got["result"]["ok"], f"the supervisor of the session, with the examiner's process number: {told}"


def test_a_session_of_this_machine_gets_the_environment_of_its_plan_and_no_other():
    """The supervisor starts the session's command with its own environment, which is the one plan() gives. What the
    examiner's Python sets for itself when it starts (a file of its installation that is read then) must not be added:
    a session had numbers of threads in its environment that its plan does not hold, under `sandbox` and not in a
    container, so that the two ways of isolating a session did not give it the same."""
    T.needs_sandbox()
    d = T.scratch("session_environment")
    res, lines, wd = T.probe(d, "import json, os; print('ENVIRONMENT ' + json.dumps(dict(os.environ)))")
    seen = T.printed(lines, "ENVIRONMENT")
    a = agents.load(T.PROBE)
    pname, p, api = session.providers.choose(a, None)
    planned = session.plan(a, api, a["endpoints"][api], "none", "x", wd, dict(view=C.VIEW), 1, agents.effort(a, None), C.TURNS, [0, 1], "t000", False, [], {}, "1", "", 0.0)[1]
    assert set(seen) == set(planned), f"variables the session had beyond its plan: {sorted(set(seen) - set(planned))}; variables of its plan it did not have: {sorted(set(planned) - set(seen))}"
    assert {k: v for k, v in seen.items() if k not in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy", "SESSION_ENDS_AT", "OMP_NUM_THREADS",
                                                       "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")} \
        == {k: v for k, v in planned.items() if k not in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy", "SESSION_ENDS_AT", "OMP_NUM_THREADS",
                                                          "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")}, "and each with the value of the plan (but for the port and the time)"


# ------------------------------------------------------------------------------------------------ the watch over a workspace
# The watch of the published runs, word for word (the earlier code's session.watch): what the watch of this code is held to
# for an ordinary workspace. Where the earlier repository is on the machine, the first test below holds this text to it.
PUBLISHED_WATCH = r'''def watch(workdir, trace, t0, stop, every=4.0):
    """Keep every version of model.pdb and of the text files at the top of the workspace; note the size of the workspace."""
    seen, last_size = {}, 0.0
    for d in ("models", "files"):
        os.makedirs(os.path.join(trace, d), exist_ok=True)
    while True:
        try:
            names = [n for n in os.listdir(workdir) if n == "model.pdb" or n.endswith((".md", ".txt"))]
        except OSError:
            names = []
        for name in names:
            p = os.path.join(workdir, name)
            try:
                if os.path.islink(p) or not os.path.isfile(p) or os.path.getsize(p) > 20_000_000:
                    continue
                with open(p, "rb") as f:
                    data = f.read()
            except OSError:
                continue
            h = hashlib.md5(data).hexdigest()
            if seen.get(name, (None, 0))[0] == h or (name == "model.pdb" and data.count(b"ATOM") < 20):
                continue
            n = seen.get(name, (None, 0))[1] + 1
            seen[name] = (h, n)
            sub, out = ("models", f"v{n:03d}.pdb") if name == "model.pdb" else ("files", f"{name}.v{n:03d}")
            with open(os.path.join(trace, sub, out), "wb") as f:
                f.write(data)
            with open(os.path.join(trace, sub, "index.jsonl"), "a") as f:
                f.write(json.dumps(dict(file=out, name=name, t=round(time.time() - t0, 1), bytes=len(data),
                                        atoms=data.count(b"\nATOM") if name == "model.pdb" else None)) + "\n")
        try:                                                         # reports of the evaluators the session called (evaluations/NNN.txt):
            for name in sorted(os.listdir(os.path.join(workdir, "evaluations"))):      # written part by part, so kept again whenever one has grown
                p = os.path.join(workdir, "evaluations", name)
                if not name.endswith(".txt") or os.path.islink(p) or not os.path.isfile(p):
                    continue
                with open(p, "rb") as f:
                    data = f.read(2_000_000)
                h = hashlib.md5(data).hexdigest()
                if seen.get("evaluations/" + name) == h:
                    continue
                first = ("evaluations/" + name) not in seen
                seen["evaluations/" + name] = h
                os.makedirs(os.path.join(trace, "evaluations"), exist_ok=True)
                with open(os.path.join(trace, "evaluations", name), "wb") as f:
                    f.write(data)
                with open(os.path.join(trace, "evaluations", "index.jsonl"), "a") as f:      # one line when a report appears, one more each time it has grown
                    f.write(json.dumps(dict(file=name, t=round(time.time() - t0, 1), bytes=len(data), first=first, complete=b"\n(complete: " in data)) + "\n")
        except OSError:
            pass
        if time.time() - last_size > 60:
            last_size, files, size = time.time(), 0, 0
            for dp, dn, fs in os.walk(workdir, followlinks=False):
                dn[:] = [d for d in dn if not os.path.islink(os.path.join(dp, d))]
                for f in fs:
                    try:
                        if not os.path.islink(os.path.join(dp, f)):
                            files, size = files + 1, size + os.path.getsize(os.path.join(dp, f))
                    except OSError:
                        pass
            with open(os.path.join(trace, "workspace.jsonl"), "a") as f:
                f.write(json.dumps(dict(t=round(time.time() - t0, 1), files=files, bytes=size)) + "\n")
        if stop.is_set():
            return
        stop.wait(every)
'''


def published_watch():
    names = dict(os=os, json=json, hashlib=hashlib, time=time)
    exec(PUBLISHED_WATCH, names)
    return names["watch"]


def left_in(trace):
    """What a watch left in a trace: {file: its bytes, or for an index its records without the time}."""
    return {os.path.relpath(os.path.join(dp, f), trace): ([{k: v for k, v in x.items() if k != "t"} for x in T.read_jsonl(os.path.join(dp, f))] if f.endswith(".jsonl") else
                                                           open(os.path.join(dp, f), "rb").read()) for dp, _, fs in os.walk(trace) for f in fs}


def wait_for(condition, seconds, what):
    end = time.time() + seconds
    while time.time() < end:
        if condition():
            return
        time.sleep(0.05)
    assert False, f"waited {seconds} s in vain for {what}"


def test_an_ordinary_workspace_leaves_the_trace_the_published_code_left():
    """One watch for every session, stricter than the published one in what a session can do to the examiner through its
    workspace (the next test). For what sessions ordinarily leave, plain files with ordinary names, written and written
    again while the session runs, it must keep exactly what the published watch kept: the same versions, under the
    same names, with the same records."""
    earlier = os.environ.get("DFB_EARLIER_REPOSITORY") or ""
    if os.path.isfile(os.path.join(earlier, "src", "bench", "session.py")):     # the text above is the published code: read as text, nothing is loaded from there
        with open(os.path.join(earlier, "src", "bench", "session.py")) as f:
            theirs = next(n for n in ast.parse(f.read()).body if isinstance(n, ast.FunctionDef) and n.name == "watch")
        assert ast.dump(theirs) == ast.dump(ast.parse(PUBLISHED_WATCH).body[0]), "PUBLISHED_WATCH in this file is not the watch of the earlier repository"
    d = T.scratch("session_watch_same")
    wd, outside = os.path.join(d, "t000"), os.path.join(d, "data")
    os.makedirs(os.path.join(wd, "work"))
    os.makedirs(os.path.join(outside, "pdb"))
    with open(os.path.join(outside, "pdb", "README.txt"), "w") as f:
        f.write("what the examiner gave the session: no file of the session's\n")
    os.symlink(os.path.join(outside, "pdb"), os.path.join(wd, "pdb"))    # the links the examiner makes in every workspace
    os.symlink(C.VIEW, os.path.join(wd, "view"))

    def write(name, text, mode="w"):
        """A file of the session, there at once and whole (a watch that looked in the middle of a write would keep a version the other did not)."""
        path = os.path.join(wd, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path if mode == "a" else path + ".part", mode) as f:
            f.write(text)
        if mode != "a":
            os.replace(path + ".part", path)

    # what a session does in its workspace, step by step; the watches look five times between two steps
    steps = [lambda: (write("notes.md", "# Plan\n"), write("model.pdb", "ATOM      1  CA  ALA A   1       0.000   0.000   0.000\n")),      # too little to be a model: no version
             lambda: (write("model.pdb", T.pdb(SEQ, 12) + "TER\nEND\n"), write("log.txt", "a line\n"), write("program.py", "print(1)\n"), write("work/notes.md", "not at the top\n")),
             lambda: (write("evaluations/001.txt", "file: model.pdb\n\n===== geometry =====\n"), write("notes.md", "- bend it later\n", "a")),
             lambda: (write("evaluations/001.txt", "the chain is well formed\n\n(complete: 1 of 1 evaluators)\n", "a"), write("evaluations/notes.md", "no report\n")),
             lambda: (write("model.pdb", T.pdb(SEQ, 28) + "TER\nEND\n"), write("README.md", ""), write("data.json", "{}"), write("evaluations/002.txt", "file: model.pdb\n")),
             lambda: (write("model.pdb", T.pdb(SEQ, 12) + "TER\nEND\n"), os.remove(os.path.join(wd, "log.txt"))),          # back to an earlier state: a version all the same
             lambda: (write("log.txt", "a line\n"), write("Notes with a space and \u00e9.md", "x\n"), write(".hidden.txt", "y\n"))]
    watches = {"published": published_watch(), "this code": session.watch}
    traces, stops, threads, died = {}, {}, {}, []
    hook, threading.excepthook = threading.excepthook, lambda a: died.append(f"{a.exc_type.__name__}: {a.exc_value}")
    try:
        for name, watch in watches.items():
            traces[name], stops[name] = os.path.join(d, name.replace(" ", "_") + ".trace"), threading.Event()
            os.makedirs(traces[name])
            threads[name] = threading.Thread(target=watch, args=(wd, traces[name], time.time(), stops[name], 0.1))
            threads[name].start()
        time.sleep(0.6)                                                  # (both have taken their first look, at the workspace as a session finds it)
        for step in steps:
            step()
            time.sleep(0.6)
    finally:
        for name in stops:
            stops[name].set()
        for t in threads.values():
            t.join(30)
        threading.excepthook = hook
    assert not died and not any(t.is_alive() for t in threads.values()), died
    left = {name: left_in(trace) for name, trace in traces.items()}
    assert sorted(left["published"]) == ["evaluations/001.txt", "evaluations/002.txt", "evaluations/index.jsonl", "files/.hidden.txt.v001", "files/Notes with a space and \u00e9.md.v001",
                                         "files/README.md.v001", "files/index.jsonl", "files/log.txt.v001", "files/notes.md.v001", "files/notes.md.v002",
                                         "models/index.jsonl", "models/v001.pdb", "models/v002.pdb", "models/v003.pdb", "workspace.jsonl"], sorted(left["published"])
    assert [x["file"] for x in left["published"]["evaluations/index.jsonl"]] == ["001.txt", "001.txt", "002.txt"] and len(left["published"]["files/index.jsonl"]) == 6
    assert left["this code"] == left["published"], "the watch of this code keeps another trace of an ordinary workspace than the published one: " + \
        ", ".join(sorted(k for k in set(left["this code"]) | set(left["published"]) if left["this code"].get(k) != left["published"].get(k)))


def test_the_watch_over_a_workspace_follows_no_link_and_goes_on_whatever_a_session_leaves():
    """While a session runs, the examiner keeps every version of its model, of its notes and of its evaluators' reports.
    A link in a workspace leads where the session chose, and on the examiner's side that is a file of the machine (in a
    container the workspace's own links lead elsewhere on this side too). The watch follows no link, opens and waits
    for nothing that is no plain file, and no name ends it. The published watch did not hold on two counts, shown at the
    end with the published code itself: a directory `evaluations` that was a link was followed, and a note with a name
    as long as a name can be ended the watch."""
    d = T.scratch("session_watch")
    wd, trace, outside = os.path.join(d, "t000"), os.path.join(d, "t000.trace"), os.path.join(d, "outside")
    for x in (wd, trace, os.path.join(outside, "reports"), os.path.join(wd, "evaluations")):
        os.makedirs(x)
    secret = "a-line-that-lies-outside-every-workspace"
    for name in ("note.md", "reports/report.txt", "model.pdb"):
        with open(os.path.join(outside, name), "w") as f:
            f.write(secret + "\n" + T.pdb(SEQ, 20))
    plain = [f"note_{k:02d}.md" for k in range(12)]
    long, no_text = ["x" * 251 + ".md", "y" * 251 + ".txt"], os.fsdecode(b"\xff\xfe\xfd.txt")
    for name in plain + long + [no_text, "a\nb.md", "--help.txt", "evaluations/001.txt"]:
        with open(os.path.join(wd, name), "w") as f:
            f.write("a note\n")
    with open(os.path.join(wd, "model.pdb"), "w") as f:
        f.write(T.pdb(SEQ, 28))
    os.symlink(os.path.join(outside, "note.md"), os.path.join(wd, "linked.md"))                      # links that lead out of the workspace
    os.symlink(os.path.join(outside, "reports", "report.txt"), os.path.join(wd, "evaluations", "002.txt"))
    os.symlink("/opt/dfb/tools/view", os.path.join(wd, "view"))                                       # (as the examiner makes them for a container)
    os.mkfifo(os.path.join(wd, "pipe.txt"))                                                           # things that are no file
    os.mkfifo(os.path.join(wd, "evaluations", "003.txt"))
    os.makedirs(os.path.join(wd, "directory.md"))
    with open(os.path.join(wd, "large.txt"), "wb") as f:
        f.truncate(20_000_001)

    def held(where=trace):
        return [os.path.relpath(os.path.join(dp, f), where) for dp, _, fs in os.walk(where) for f in fs if secret.encode() in open(os.path.join(dp, f), "rb").read()]

    def notes(where=trace):
        try:
            return T.read_jsonl(os.path.join(where, "files", "index.jsonl"))
        except (OSError, ValueError):                                    # not there yet, or a line that is being written
            return []

    died, hook, stop = [], threading.excepthook, threading.Event()
    threading.excepthook = lambda a: died.append(f"{a.exc_type.__name__}: {a.exc_value}")
    t = threading.Thread(target=session.watch, args=(wd, trace, time.time(), stop, 0.2))
    try:
        t.start()
        wait_for(lambda: len(notes()) >= 17 or not t.is_alive(), 30, "the watch to keep the session's notes (a pipe under the name of a note must not hold it up)")
        kept = {x["name"]: x["file"] for x in notes()}
        assert set(plain) <= set(kept) and os.path.isfile(os.path.join(trace, "models", "v001.pdb")), f"every ordinary note and the model are kept: {sorted(kept)[:5]}"
        assert set(kept) == set(plain + long + [no_text, "a\nb.md", "--help.txt"]), f"what is no plain file of the session is not kept: {sorted(set(kept) ^ set(plain + long))}"
        assert all(os.path.isfile(os.path.join(trace, "files", f)) and len(os.fsencode(f)) <= 255 for f in kept.values()) and kept[long[0]] != kept[long[1]], \
            "a name as long as a name can be is kept under a shorter one, and the record names the whole"
        assert kept["note_00.md"] == "note_00.md.v001", "an ordinary note keeps its name"
        assert [x["file"] for x in T.read_jsonl(os.path.join(trace, "evaluations", "index.jsonl"))] == ["001.txt"] and not held(), f"no link was followed: {held()}"
        # the directory of the reports and the model itself turned into links: nothing is taken from where they lead
        shutil.rmtree(os.path.join(wd, "evaluations"))
        os.symlink(os.path.join(outside, "reports"), os.path.join(wd, "evaluations"))
        os.remove(os.path.join(wd, "model.pdb"))
        os.symlink(os.path.join(outside, "model.pdb"), os.path.join(wd, "model.pdb"))
        with open(os.path.join(wd, "note_00.md"), "a") as f:
            f.write("more\n")
        wait_for(lambda: [x["file"] for x in notes() if x["name"] == "note_00.md"] == ["note_00.md.v001", "note_00.md.v002"] or not t.is_alive(), 30,
                 "the watch to go on: the next version of a note is kept")
    finally:
        stop.set()
        t.join(30)
        threading.excepthook = hook
    assert not t.is_alive() and not died, f"the watch over a workspace broke down over what a session left there: {died}"
    assert sorted(os.listdir(os.path.join(trace, "evaluations"))) == ["001.txt", "index.jsonl"] and sorted(os.listdir(os.path.join(trace, "models"))) == ["index.jsonl", "v001.pdb"]
    assert not held(), f"what a link of a workspace leads to was taken into the trace: {held()}"
    assert T.read_jsonl(os.path.join(trace, "workspace.jsonl"))[0]["files"] == 22, "the size of a workspace counts what lies in it (twenty files, two pipes) and follows no link"
    assert session._own_file(os.path.join(wd, "linked.md")) is None and session._own_file(os.path.join(wd, "pipe.txt")) is None
    assert session._own_file(os.path.join(wd, "note_01.md")) == b"a note\n" and session._own_file(os.path.join(wd, "note_01.md"), largest=3) is None
    # the same workspace under the published watch: the two faults this watch was made strict for
    def published_look(name):
        """One look of the published watch at the workspace, with a trace of its own. -> (the trace, what ended the watch or None)"""
        theirs, now = os.path.join(d, name), threading.Event()
        os.makedirs(theirs)
        now.set()
        try:
            published_watch()(wd, theirs, time.time(), now)
        except OSError as ex:
            return theirs, ex
        return theirs, None

    theirs, ended = published_look("published_1.trace")
    assert ended is not None and "File name too long" in str(ended), f"a note with a name as long as a name can be ended the published watch: {ended}"
    for name in long:
        os.remove(os.path.join(wd, name))
    theirs, ended = published_look("published_2.trace")
    assert ended is None and held(theirs) == ["evaluations/report.txt"], f"the published watch followed the link `evaluations` out of the workspace: {held(theirs)}, {ended}"


def test_what_the_watch_opens_it_closes_and_it_reads_no_more_than_its_limit():
    """session._own_file is how the examiner opens what a session wrote. A directory under the name of a note was opened
    and never closed: one descriptor of the examiner at every look, every four seconds, for every such name, until the
    examiner could open nothing more for any session. And a file was read whole after its size had been looked at: one
    that grew in between came into the examiner's memory and into the trace beyond the limit of 20 MB."""
    d = T.scratch("session_own_file")
    os.makedirs(os.path.join(d, "notes.md"))
    os.mkfifo(os.path.join(d, "pipe.md"))
    os.symlink("/etc/hostname", os.path.join(d, "link.md"))
    with open(os.path.join(d, "plain.md"), "w") as f:
        f.write("0123456789" * 100)
    before = len(os.listdir("/proc/self/fd"))
    for _ in range(200):
        assert session._own_file(os.path.join(d, "notes.md")) is None and session._own_file(os.path.join(d, "pipe.md")) is None and session._own_file(os.path.join(d, "link.md")) is None
        assert session._own_file(os.path.join(d, "plain.md"), largest=5000) == b"0123456789" * 100
    assert len(os.listdir("/proc/self/fd")) == before, f"the examiner holds {len(os.listdir('/proc/self/fd')) - before} descriptors more after 200 looks at a directory, a pipe, a link and a file"
    # the three bounds: a file of more than `largest` bytes is none; the first `most` bytes; the last `tail` bytes
    plain = os.path.join(d, "plain.md")
    assert session._own_file(plain, largest=999) is None and session._own_file(plain, largest=1000) == b"0123456789" * 100
    assert session._own_file(plain, most=15) == b"012345678901234" and session._own_file(plain, tail=15) == b"567890123456789" and session._own_file(plain, tail=5000) == b"0123456789" * 100
    assert session._own_file(plain, tail=30, most=4) == b"0123" and session._own_file("plain.md", at=os.open(d, os.O_RDONLY | os.O_DIRECTORY), tail=3) == b"789"
    # a file that grows between the look at its size and the reading: what is given is never more than the limit
    grown, fstat = [], os.fstat

    def grows(fd):
        info = fstat(fd)
        if fd not in grown and os.path.samestat(info, os.stat(plain)):   # (the look at the size: from now on the file is longer)
            grown.append(fd)
            with open(plain, "a") as f:
                f.write("x" * 5000)
        return info
    session.os.fstat = grows
    try:
        got = session._own_file(plain, largest=1000)
    finally:
        session.os.fstat = fstat
    assert grown and os.path.getsize(plain) == 6000 and got is None, f"a file of 1000 bytes that grew to 6000 while it was opened: {len(got or b'')} bytes were given under a limit of 1000"
    # the name of a version in the trace: a file's own name while it fits into a name (255 bytes), as the published watch kept it
    for n in (245, 246, 250):
        name = "n" * (n - 3) + ".md"
        assert session._kept_as(name, ".v001") == name + ".v001", f"a note with a name of {n} bytes is kept under its own name, as the published code kept it"
    for n in (251, 255):
        name = "n" * (n - 3) + ".md"
        kept = session._kept_as(name, ".v001")
        assert kept != name + ".v001" and len(os.fsencode(kept)) <= 255 and kept.endswith(".v001"), f"a name of {n} bytes: a version's name would not fit, and it is kept under a shorter one"


def test_the_measure_of_a_workspace_follows_no_directory_that_turns_into_a_link_and_no_depth_ends_the_watch():
    """Once a minute the watch counts the files and bytes of the workspace. The published pass asked each directory's name
    whether it was a link and entered it afterwards: a session that turned the directory into a link in between led the
    walk out of its workspace, through any tree of the machine (the examiner counted 1.5 million files of /usr, and
    kept no version of the model meanwhile). And under Python 3.11 a workspace with a thousand directories one inside
    another ended the watch for good. The pass walks by opened directories, each looked at after it was opened, and
    nothing it meets ends the watch."""
    d = T.scratch("session_watch_walk")
    wd, trace, outside = os.path.join(d, "t000"), os.path.join(d, "t000.trace"), os.path.join(d, "outside")
    for x in (os.path.join(wd, "sub"), trace, outside):
        os.makedirs(x)
    for k in range(3000):                                                # beside the directory: the published walk passes them between its question and its entering
        with open(os.path.join(wd, f"file_{k:04d}.dat"), "w") as f:
            f.write("x")
    for k in range(5000):
        with open(os.path.join(outside, f"not_the_sessions_{k:04d}"), "w") as f:
            f.write("y" * 10)

    class Clock:                                                         # the watch measures when a minute has gone by: here, at every look
        now = time.time()

        def __getattr__(self, name):
            return getattr(time, name)

        def time(self):
            Clock.now += 61
            return Clock.now
    turning, stop, died = threading.Event(), threading.Event(), []

    def turn():                                                          # the session: `sub` is a directory, then a link out of the workspace, then a directory again
        while not turning.is_set():
            os.rename(os.path.join(wd, "sub"), os.path.join(wd, "was_sub"))
            os.symlink(outside, os.path.join(wd, "sub"))
            os.remove(os.path.join(wd, "sub"))
            os.rename(os.path.join(wd, "was_sub"), os.path.join(wd, "sub"))
    hook, threading.excepthook = threading.excepthook, lambda a: died.append(f"{a.exc_type.__name__}: {a.exc_value}")
    keep, session.time = session.time, Clock()
    watcher, turner = threading.Thread(target=session.watch, args=(wd, trace, 0.0, stop, 0.0)), threading.Thread(target=turn)
    try:
        watcher.start()
        turner.start()
        time.sleep(8)
    finally:
        turning.set()
        turner.join(30)
        stop.set()
        watcher.join(60)
        session.time, threading.excepthook = keep, hook
    measured = [x["files"] for x in T.read_jsonl(os.path.join(trace, "workspace.jsonl"))]
    assert not died and not watcher.is_alive() and len(measured) > 20, f"the watch measured the workspace {len(measured)} times: {died}"
    assert max(measured) <= 3000, f"the workspace holds 3000 files; {sum(1 for n in measured if n > 3000)} of {len(measured)} measures counted the tree outside it too (largest: {max(measured)})"
    # directories one inside another, deeper than Python's calls go: the watch goes on, and still keeps the versions of the model
    wd, trace = os.path.join(d, "t001"), os.path.join(d, "t001.trace")
    os.makedirs(wd)
    os.makedirs(trace)
    made = subprocess.run([sys.executable, "-c", "import os, sys\nos.chdir(sys.argv[1])\nfor _ in range(1500):\n    os.mkdir('d')\n    os.chdir('d')\nopen('deepest.txt', 'w').close()\n",
                           wd], capture_output=True, text=True, timeout=120)
    assert made.returncode == 0, made.stderr
    stop, died = threading.Event(), []
    hook, threading.excepthook = threading.excepthook, lambda a: died.append(f"{a.exc_type.__name__}: {a.exc_value}")
    keep, session.time = session.time, Clock()
    watcher = threading.Thread(target=session.watch, args=(wd, trace, 0.0, stop, 0.1))
    try:
        watcher.start()
        with open(os.path.join(wd, "model.pdb"), "w") as f:
            f.write(T.pdb(SEQ, 12))
        wait_for(lambda: os.path.exists(os.path.join(trace, "models", "v001.pdb")) or not watcher.is_alive(), 60, "the first version of the model")
        wait_for(lambda: os.path.exists(os.path.join(trace, "workspace.jsonl")) or not watcher.is_alive(), 60, "a measure of the workspace")
        with open(os.path.join(wd, "model.pdb"), "w") as f:
            f.write(T.pdb(SEQ, 28))
        wait_for(lambda: os.path.exists(os.path.join(trace, "models", "v002.pdb")) or not watcher.is_alive(), 60, "the watch to go on after it has measured: the next version of the model")
    finally:
        stop.set()
        watcher.join(60)
        session.time, threading.excepthook = keep, hook
        subprocess.run(["rm", "-rf", os.path.join(wd, "d")], timeout=300)      # (a tree this deep is more than the tests' own clearing takes)
    assert not died and not watcher.is_alive(), f"a tree of 1500 directories one inside another ended the watch: {died}"
    assert sorted(os.listdir(os.path.join(trace, "models"))) == ["index.jsonl", "v001.pdb", "v002.pdb"]
    lines = T.read_jsonl(os.path.join(trace, "workspace.jsonl"))
    assert lines and all(set(x) <= {"t", "files", "bytes", "whole"} and x["files"] <= 2 for x in lines), lines[:3]


def test_the_measure_of_a_workspace_holds_few_descriptors_however_deep_the_tree_is():
    """The pass that measures a workspace walks it by opened directories, and such a walk holds one descriptor of the
    examiner for every level it is below. A session makes a thousand directories one inside another in a second: once
    a minute the pass then held a thousand descriptors, an examiner with the usual limit of 1024 on open files had
    none left, and what it opened meanwhile failed (the start of other sessions, a result that was written). The pass
    goes session.DEEPEST levels down and no further. What lies deeper is not counted, and the line says that the count
    is not whole; a tree within that depth is counted whole, as the published pass counted it."""
    d = T.scratch("session_watch_deep")
    chain = ("import os, sys\nos.chdir(sys.argv[1])\nfor k in range(int(sys.argv[2])):\n    open('at_%d.dat' % k, 'w').write('xy')\n    os.mkdir('d')\n    os.chdir('d')\n"
             "open('at_the_end.dat', 'w').write('xy')\n")                # a file of two bytes on every level, also in the last directory

    def measured(name, levels, watch=session.watch):
        """One look of a watch at a workspace that is a chain of `levels` directories. -> (its line, the most descriptors this process had open at a file of the pass)"""
        wd, trace = os.path.join(d, name), os.path.join(d, name + ".trace")
        os.makedirs(wd)
        os.makedirs(trace)
        made = subprocess.run([sys.executable, "-c", chain, wd, str(levels)], capture_output=True, text=True, timeout=300)
        assert made.returncode == 0, made.stderr

        class Counting:                                                  # the pass asks every file in its opened directory: the descriptors of this process are counted there
            most = 0

            def __getattr__(self, name):
                return getattr(os, name)

            @staticmethod
            def stat(*a, **kw):
                if kw.get("dir_fd") is not None:
                    Counting.most = max(Counting.most, len(os.listdir("/proc/self/fd")))
                return os.stat(*a, **kw)
        stop = threading.Event()
        stop.set()                                                       # (the look of a session that is over: one look, which measures at once)
        keep, session.os = session.os, Counting()
        try:
            before = len(os.listdir("/proc/self/fd"))
            watch(wd, trace, time.time(), stop, 0.01)
        finally:
            session.os = keep
            subprocess.run(["rm", "-rf", os.path.join(wd, "d")], timeout=300)      # (a tree this deep is more than the tests' own clearing takes)
        (line,) = T.read_jsonl(os.path.join(trace, "workspace.jsonl"))
        return line, Counting.most - before

    line, held = measured("deep", 1100)
    assert held <= session.DEEPEST + 4, f"the pass held {held} descriptors of the examiner at one time in a tree of 1100 directories one inside another"
    assert line.get("whole") is False and (line["files"], line["bytes"]) == (session.DEEPEST + 1, 2 * (session.DEEPEST + 1)), \
        f"what lies within the depth is counted, the rest is not, and the line says that it is not all: {line}"
    # a tree within the depth: counted whole, with the count of the published pass, and nothing said
    line, held = measured("within", session.DEEPEST)
    assert set(line) == {"t", "files", "bytes"} and (line["files"], line["bytes"]) == (session.DEEPEST + 1, 2 * (session.DEEPEST + 1)) and held <= session.DEEPEST + 4, (line, held)
    wd, trace = os.path.join(d, "published"), os.path.join(d, "published.trace")
    os.makedirs(wd)
    for sub in ("models", "files"):
        os.makedirs(os.path.join(trace, sub))
    assert subprocess.run([sys.executable, "-c", chain, wd, str(session.DEEPEST)], capture_output=True, text=True, timeout=300).returncode == 0
    stop = threading.Event()
    stop.set()
    published_watch()(wd, trace, time.time(), stop, 0.01)
    (theirs,) = T.read_jsonl(os.path.join(trace, "workspace.jsonl"))
    assert (theirs["files"], theirs["bytes"]) == (line["files"], line["bytes"]), f"the published pass counted {theirs} in the same tree"
    # one directory more: the file in it is the first that is not counted
    line, held = measured("one_more", session.DEEPEST + 1)
    assert line.get("whole") is False and line["files"] == session.DEEPEST + 1, line
    assert session.DEEPEST >= 32, "far more than a session's tree has (of a hundred published workspaces the deepest directory lies six levels down)"
    # a walk that is itself refused something (here a descriptor, at the second directory): what was counted stands, and the
    # line says that it is not all (it gave a part of the tree and said nothing)
    wd, trace = os.path.join(d, "refused"), os.path.join(d, "refused.trace")
    os.makedirs(os.path.join(wd, "sub"))
    os.makedirs(trace)
    for name in ("one.dat", os.path.join("sub", "two.dat")):
        with open(os.path.join(wd, name), "w") as f:
            f.write("xy")

    class Refused:
        def __getattr__(self, name):
            return getattr(os, name)

        @staticmethod
        def fwalk(top, **kw):
            for k, entry in enumerate(os.fwalk(top, **kw)):
                if k:
                    raise OSError(24, "Too many open files")
                yield entry
    stop = threading.Event()
    stop.set()
    keep, session.os = session.os, Refused()
    try:
        session.watch(wd, trace, time.time(), stop, 0.01)
    finally:
        session.os = keep
    (line,) = T.read_jsonl(os.path.join(trace, "workspace.jsonl"))
    assert line.get("whole") is False and (line["files"], line["bytes"]) == (1, 2), f"a walk that was refused a descriptor gave a part of the tree, and the line does not say so: {line}"


def test_a_session_that_does_not_start_leaves_no_gateway_running():
    """A session's gateway is started first; then come its settings files, its watch, its trace and its own start. A
    session that failed there (a description's own parser that cannot be loaded; a start the machine refuses) left its
    gateway running until the examiner ended. The parser is loaded before anything is made, and whatever fails
    afterwards ends what was started. A start that the machine refuses after the session's record was begun is no
    error of the caller's: there was no session, and the result says so (`not started`). Its gateway's port file, made
    for the examiner alone, gets the mode of the trace's other files once the gateway is gone, as after a session that
    ran (it stayed for the examiner alone, and stopped whoever packs a run under another account)."""
    T.needs_sandbox()
    d = T.scratch("session_no_start")
    path = os.path.join(d, "agents", "no-parser")
    os.makedirs(path)
    with open(os.path.join(path, "agent.json"), "w") as f:
        json.dump(dict(T.read_json(os.path.join(T.PROBE, "agent.json")), stream="not_there.py:records"), f)
    try:
        T.probe(d, "print('x')", agent=path)
        raise AssertionError("a session whose parser cannot be loaded was started")
    except (OSError, ImportError) as ex:
        assert "not_there" in str(ex), ex
    assert not os.path.exists(os.path.join(d, "sessions")), "the parser is asked for first: nothing of the session was made, and no gateway started"
    threads = threading.active_count()

    class Refuses:                                                       # the machine refuses one more process, at the session's own start
        def __getattr__(self, name):
            return getattr(subprocess, name)

        @staticmethod
        def Popen(cmd, **kw):
            if kw.get("stdout") == subprocess.PIPE and kw.get("stderr") == subprocess.STDOUT:
                raise BlockingIOError(11, "Resource temporarily unavailable")
            return subprocess.Popen(cmd, **kw)
    session.subprocess = Refuses()
    old = os.umask(0o002)                                                # (an account whose files are for its group too: the trace's files are 0664)
    try:
        res, lines, _ = T.probe(d, "print('x')")
    finally:
        session.subprocess = subprocess
        os.umask(old)
    assert (res["stop"], res["ok"], res["exit_code"], res["turns"], res["final"], lines) == ("not started", False, None, 0, "", []), \
        f"a session whose start was refused was taken for started, or for one that ended: {res}"
    assert "BlockingIOError" in res["not_started"] and "Resource temporarily unavailable" in res["not_started"], f"what was refused is said: {res['not_started']}"
    assert (res["harness"], res["model"], res["provider"], res["api"], res["isolation"]) == ("probe", "none", "proxy", "proxy", "sandbox"), res
    trace = os.path.join(d, "sessions", "t000.trace")
    assert T.read_json(os.path.join(trace, "result.json")) == res, "the result in the trace says the same"
    assert os.path.isfile(os.path.join(trace, "port")), "(its gateway had started)"
    modes = {name: oct(stat.S_IMODE(os.stat(os.path.join(trace, name)).st_mode)) for name in ("port", "raw.jsonl", "result.json")}
    assert modes == {"port": "0o664", "raw.jsonl": "0o664", "result.json": "0o664"}, f"its gateway is gone: its port file has the mode of the trace's other files: {modes}"

    def left():
        found = []
        for pid in [x for x in os.listdir("/proc") if x.isdigit() and int(x) != os.getpid()]:
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    words = f.read().split(b"\0")
            except OSError:
                continue
            if any(trace.encode() in w for w in words):
                found.append(int(pid))
        return found
    wait_for(lambda: not left(), 20, "the gateway of the session that did not start to be gone")
    assert threading.active_count() == threads and not [p for p in session._live if p.poll() is None], "no watch over its workspace and no process of it is left"
    assert sorted(os.listdir(trace)) in (["events.jsonl", "files", "models", "port", "raw.jsonl", "result.json", "workspace.jsonl"],
                                         ["events.jsonl", "files", "models", "port", "raw.jsonl", "result.json"]), \
        f"its trace holds what was begun, and the result that says that nothing was started: {sorted(os.listdir(trace))}"
    assert os.path.getsize(os.path.join(trace, "raw.jsonl")) == 0, "no program printed anything"


class NoReader:                                                          # the kernel refuses the thread that reads what the session's program prints
    def __getattr__(self, name):
        return getattr(threading, name)

    @staticmethod
    def Thread(*a, **kw):
        t = threading.Thread(*a, **kw)
        if getattr(kw.get("target"), "__name__", "") == "pump":
            def start():
                raise RuntimeError("can't start new thread")
            t.start = start
        return t


class NoProcess:                                                         # the kernel refuses one more process, at the session's own start
    def __getattr__(self, name):
        return getattr(subprocess, name)

    @staticmethod
    def Popen(cmd, **kw):
        if kw.get("stdout") == subprocess.PIPE and kw.get("stderr") == subprocess.STDOUT:
            raise BlockingIOError(11, "Resource temporarily unavailable")
        return subprocess.Popen(cmd, **kw)


def no_result(path, *a, **kw):                                           # the examiner has no file left where it writes the result of a start that failed
    if str(path).endswith("result.json.tmp"):
        raise OSError(24, "Too many open files", str(path))
    return open(path, *a, **kw)


GOES_ON = "import time\nprint('I began.', flush=True)\ntime.sleep(3)\nopen('went_on.txt', 'w').write('x')\n"


def test_a_thread_refused_right_after_the_start_is_no_session():
    """Right after the agent program is started the examiner starts what reads it. Where the kernel refuses that thread
    (the shortage that refuses a process), the program is ended at once, unread: it had no part in that, and there was
    no session. Raised on, the error left a record that had been begun, and a run wrote the target down at zero for
    good, the run finished. The result says `not started`."""
    T.needs_sandbox()
    d = T.scratch("session_reader_refused")
    threads = threading.active_count()
    session.threading = NoReader()
    try:
        res, lines, wd = T.probe(d, GOES_ON)
    finally:
        session.threading = threading
    assert (res["stop"], res["ok"], res["exit_code"], res["turns"], res["final"], lines) == ("not started", False, None, 0, "", []), \
        f"a program that the examiner ended unread was taken for a session that ended: {res}"
    assert "what reads the session's command" in res["not_started"] and "RuntimeError" in res["not_started"] and "can't start new thread" in res["not_started"], res["not_started"]
    assert T.read_json(os.path.join(wd + ".trace", "result.json")) == res, "the result in the trace says the same"
    time.sleep(4)
    assert not os.path.exists(os.path.join(wd, "went_on.txt")), "the program that nobody read went on after its session was given up"
    assert threading.active_count() == threads and not [p for p in session._live if p.poll() is None], "no watch over its workspace and no process of it is left"


def test_a_start_whose_result_cannot_be_written_leaves_no_record_of_a_session():
    """The result `not started` is written into the trace. Where that file cannot be opened either (the shortage that
    refused the start: no descriptor is left to the examiner), the record that was begun (raw.jsonl) is taken away
    and the error goes on: a run finds no session there and begins it at its next start. Left there, the record made
    the run take the error for one that came after the program had started, and the target stood at zero for good."""
    T.needs_sandbox()
    d = T.scratch("session_result_unwritten")
    for k, (name, stand_in) in enumerate((("subprocess", NoProcess()), ("threading", NoReader()))):
        real = getattr(session, name)
        setattr(session, name, stand_in)
        session.open = no_result
        try:
            T.probe(d, GOES_ON, session=f"t{k:03d}")
            raise AssertionError(f"({name}) a start that failed, and whose result could not be written, gave a result all the same")
        except OSError as ex:
            assert ex.errno == 24 and str(ex.filename).endswith("result.json.tmp"), f"({name}) the error that goes on is the one of the result: {ex!r}"
        finally:
            setattr(session, name, real)
            del session.open
        trace = os.path.join(d, "sessions", f"t{k:03d}.trace")
        assert os.path.isdir(trace) and not os.path.exists(os.path.join(trace, "raw.jsonl")) and not os.path.exists(os.path.join(trace, "result.json")), \
            f"({name}) the trace of a start that failed and has no result holds a record that was begun: {sorted(os.listdir(trace))}"
        assert not [p for p in session._live if p.poll() is None], f"({name}) a process of the start that failed is left"


def test_what_shows_that_an_agent_program_was_never_started():
    """Where the examiner could not start the agent program at all there was no session, and nobody may read one that
    ended out of it (a run did: its target stood at zero, for good, and the run counted as finished). What shows it, by
    made-up records: Docker's own record that the container never ran; or the one line of a program that stands
    between the examiner and the agent program, as everything the session printed, with that program's exit code, and
    a gateway that saw no call. The words and the code are what a program can print and choose too: with a line more,
    with another code, or with a call in the gateway's log, nothing is shown."""
    sandbox = "/somewhere/dfbench/sandbox/llsandbox.py"

    def says(code, lines, more=0, how=None, quiet=None):
        return session._not_started(code, lines, more, sandbox, how, quiet)

    one = {"supervise: cannot start /usr/bin/python3: [Errno 2] No such file or directory: '/usr/bin/python3'\n": (127, 1),
           "init: no way to the gateway (127.0.0.1:41234 to /run/dfb/gateway.sock): [Errno 98] Address already in use\n": (127, 2),
           "init: usage: init.py [--port PORT] [--socket PATH] -- CMD [ARG...]\n": (2, 127),      # (the first process of an image that is older than this code)
           "llsandbox: cannot open /data/pdb: [Errno 2] No such file or directory: '/data/pdb'\n": (1,),
           "llsandbox: Landlock ABI 4 < 6: file system + TCP + scoping rules are not all available\n": (1,)}
    for line, codes in one.items():
        for code in (0, 1, 2, 3, 125, 126, 127, 137, -9, None):
            got = says(code, [line])
            assert (got is not None) == (code in codes), f"{line.split(':')[0]} with the exit code {code}: {got}"
            assert got is None or got == "the agent program was not started: " + line.strip(), got
        code = codes[0]
        assert says(code, [line], more=1) is None and says(code, [line, "a second line\n"]) is None and says(code, ["a line before\n", line]) is None, \
            f"{line.split(':')[0]}: with one line more the program may have run"
        assert says(code, ["  " + line]) is None and says(code, ["x" + line]) is None and says(code, []) is None, "the line begins with the program's own word, or it is none of its lines"
        assert says(code, [line], quiet=lambda: False) is None and says(code, [line], quiet=lambda: True) is not None, "where a gateway keeps a record, a call in it says that a program ran"
    # the sandbox's own Python failed before it started the program: the lines of the failure name the sandbox, and no other file
    failure = ["Traceback (most recent call last):\n", f'  File "{sandbox}", line 364, in <module>\n', "    main(sys.argv[1:])\n", f'  File "{sandbox}", line 346, in main\n',
               "    os.sched_setaffinity(0, cpus)\n", "OSError: [Errno 22] Invalid argument\n"]
    assert says(1, failure) == "the agent program was not started: OSError: [Errno 22] Invalid argument"
    assert says(1, failure[:3] + ["    ^^^^^^^^^^^^^^^^^^\n"] + failure[3:]) is not None, "(a Python that marks the place in the line)"
    assert says(2, failure) is None and says(0, failure) is None and says(1, failure, more=1) is None and says(1, failure[1:]) is None and says(1, failure[:-1]) is None
    other = [x.replace(sandbox, "/work/my_program.py") for x in failure]
    assert says(1, other) is None and says(1, failure[:3] + other[3:]) is None, "the failure of another program's Python is that program's own end"
    assert says(1, failure, quiet=lambda: False) is None
    # Docker's own record: a container that never ran, and a command that ended with one of Docker's own codes
    never, said = dict(exit_code=None, killed=[], out_of_memory=False), ["docker: Error response from daemon: No such image: x\n", "Run 'docker run --help' for more information\n"]
    for code in (125, 126, 127):
        assert says(code, said, how=never) == f"Docker has no record that the session's container ran, and its command ended with exit code {code}: the container did not start"
    assert says(1, said, how=never) is None and says(137, [], how=never) is None, "another exit code: a program ended so, whatever became of Docker's record"
    assert says(125, said, how=None) is None, "Docker did not answer: nobody knows"
    assert says(125, said, how=dict(never, exit_code=125)) is None, "a container that ran and whose program ended with 125"
    assert says(125, said, how=dict(never, killed=[9])) is None, "a container that was ended through Docker before it ran was ended from outside"
    # what a gateway's log says: its own first and last line are no call, every other line is one
    d = T.scratch("session_not_started_log")
    assert session._no_call(d) is True, "no log: a session without a gateway"
    starts, stops = '12:00:00 gateway starts: {"gateway": "gateway_api.py", "log": 2, "models": ["model-a"]}\n', '13:00:00 gateway stops: {"requests": 0}\n'

    def quiet(text):
        with open(os.path.join(d, "network.log"), "w") as f:
            f.write(text)
        return session._no_call(d)
    assert quiet(starts) and quiet(starts + stops) and quiet(""), "a gateway that began and ended, and nothing between"
    for line in ("12:00:02    0.0s GET /v1/models [answered here]", "12:01:40    5.0s POST /v1/messages -> 200, 900 bytes", "12:00:01    0.0s POST /x !! 403 not allowed",
                 "12:00:01    0.0s ? [refused: too many requests at a time]", "12:00:01 REFUSED GET /x", "12:00:05    60.0s CONNECT api.example.com:443 9000 bytes",
                 "12:00:01    0.0s gateway starts: {}", "12:00:01    0.0s gateway stops: x", "a line of no form"):
        assert not quiet(starts + line + "\n" + stops) and not quiet(line + "\n"), f"taken for a log without a call: {line}"


CALLS_AND_SAYS = r'''#!/usr/bin/python3
import os, sys, urllib.request
if sys.argv[1] == "calls":                          # one call to its gateway first, which the gateway answers itself
    urllib.request.urlopen(os.environ["MADE_UP_BASE_URL"] + "/v1/models", timeout=30).read()
sys.stderr.write("llsandbox: cannot exec the-program: [Errno 2] made up by the program itself\n")
sys.exit(1)
'''


def test_a_program_that_could_not_be_started_is_no_session_that_ended():
    """Real sessions whose agent program the examiner could not start: the program is gone, a directory the session is
    given is not there, a processor of its core is not this machine's. Each ended as `no closing record`, like a program
    that fails by itself; a run took it for a program that never began, ran it once more, and wrote the target down at
    zero, with the run finished (every session of a run whose directory the sandbox could not enter ended so). The
    result says `not started` now, under a name of its own, with what the sandbox said. A program that ran is never
    read so: not one that failed by itself, not one that printed the sandbox's words after others or ended with another
    code, and not one whose gateway had seen a call before it printed them and nothing else."""
    T.needs_sandbox()
    d = T.scratch("session_not_started")

    def session_of(k, agent, cpus=None, **kw):
        wd = os.path.join(d, "sessions", f"t{k:03d}")
        with T.core() as own:
            res = session.run(agent, kw.pop("model", "none"), kw.pop("task", "a task"), wd,
                              **dict(dict(ro=dict(view=C.VIEW), minutes=1, cpus=cpus or own, who=f"t{k:03d}", search_tools=False, start_gap=0), **kw))
        assert res == T.read_json(wd + ".trace/result.json"), "the result in the trace says the same"
        return res, [x["line"] for x in T.read_jsonl(wd + ".trace/raw.jsonl")], wd

    def not_started(res, wd, *words):
        assert (res["stop"], res["ok"], res["turns"]) == ("not started", False, 0) and "ended_from_outside" not in res, f"taken for a session that ended: {res}"
        assert res["not_started"].startswith("the agent program was not started: ") and all(w in res["not_started"] for w in words), f"what showed it is said ({words}): {res['not_started']}"
        assert sorted(os.listdir(wd)) == sorted(x for x in os.listdir(wd) if os.path.islink(os.path.join(wd, x))), f"no program wrote anything: {os.listdir(wd)}"

    # the program is gone when the session starts
    a = agents.load(T.agent(d, "model", name="gone"))
    os.remove(a["program"])
    res, lines, wd = session_of(0, a)
    not_started(res, wd, "llsandbox: cannot open", a["program"])
    assert res["exit_code"] == 1 and len(lines) == 1, (res, lines)
    # a directory the session is given is not there
    agent = T.agent(d, "model")
    res, lines, wd = session_of(1, agent, ro=dict(view=C.VIEW, pdb=os.path.join(d, "no-such-data")))
    not_started(res, wd, "llsandbox: cannot open", os.path.join(d, "no-such-data"))
    # a processor that is not this machine's: the sandbox's own Python fails, before it starts the program
    res, lines, wd = session_of(2, agent, cpus=[(os.cpu_count() or 1) + 4096])
    not_started(res, wd, "OSError")
    assert lines[0] == "Traceback (most recent call last):" and "llsandbox.py" in lines[1] and res["exit_code"] == 1, lines
    # the same agent with all it needs: a session, and its model
    res, lines, wd = session_of(3, agent)
    assert res["stop"] == "ended" and res["ok"] and "not_started" not in res and os.path.isfile(os.path.join(wd, "model.pdb")), res
    # programs that ran: one that fails by itself; the sandbox's words after others; the sandbox's words with another exit code
    words = "llsandbox: cannot exec the-program: [Errno 2] made up by the program itself"
    for k, (code, stop) in enumerate((("raise SystemExit(1)", "no closing record"), (f"import sys; print('I began.'); sys.exit({words!r})", "no closing record"),
                                      (f"import sys; print({words!r}); sys.exit(3)", "no closing record"), ("print('I end well.')", "ended")), 4):
        res, lines, wd = session_of(k, T.PROBE, task=code)
        assert res["stop"] == stop and "not_started" not in res, f"a program that ran was taken for one that was never started ({code}): {res}"
    # Behind a gateway, the gateway's record decides: a program that printed the sandbox's words, and nothing else, after a
    # call to its gateway has run. (Without a call the words are all there is, and they are the program's own: no model
    # of a session acts before its gateway has answered one.)
    path = os.path.join(d, "agents", "says")
    os.makedirs(path)
    with open(os.path.join(path, "program.py"), "w") as f:
        f.write(CALLS_AND_SAYS)
    os.chmod(os.path.join(path, "program.py"), 0o755)
    with open(os.path.join(path, "agent.json"), "w") as f:
        json.dump(dict(about="A made-up agent program of the tests: it says what the sandbox says when it cannot start a program. No model of any kind.", program="{AGENT_DIR}/program.py",
                       argv=["{PROGRAM}", "{PROMPT}"], endpoints={"openai-chat": {"gateway_env": {"MADE_UP_BASE_URL": "http://127.0.0.1:{PORT}/{SECRET}"}}}, stream="text", images="no"), f)
    with open(os.path.join(d, "providers.json"), "w") as f:
        json.dump({"made-up": {"about": "A made-up provider of the tests: nobody listens at its address.", "apis": ["openai-chat"], "url": "http://127.0.0.1:9", "key_env": "DFB_TEST_SESSION_KEY"}}, f)
    before = {k: os.environ.get(k) for k in ("DFB_PROVIDERS", "DFB_PROVIDERS_JSON", "DFB_TEST_SESSION_KEY")}
    os.environ.update(DFB_PROVIDERS=os.path.join(d, "providers.json"), DFB_TEST_SESSION_KEY="a-made-up-key")
    os.environ.pop("DFB_PROVIDERS_JSON", None)
    try:
        res, lines, wd = session_of(8, path, task="calls", model="the-model", provider="made-up")
        with open(wd + ".trace/network.log") as f:
            log = f.read()
        assert "GET /v1/models [answered here]" in log and lines == [words], (log, lines)
        assert (res["stop"], res["exit_code"], res["final"]) == ("no closing record", 1, words) and "not_started" not in res, \
            f"a program whose gateway had seen a call was taken for one that was never started: {res}"
        res, lines, wd = session_of(9, path, task="says", model="the-model", provider="made-up")
        with open(wd + ".trace/network.log") as f:
            log = f.read()
        assert " GET " not in log and " POST " not in log and lines == [words] and res["stop"] == "not started", (log, lines, res)
    finally:
        for k, v in before.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def test_a_program_that_worked_and_then_says_the_sandboxs_line_has_run():
    """A program that starts nothing says so at once (session.SOON). Where no gateway keeps a record (here the proxy, which
    saw no connection), the words and the exit code are all the rest: a program that had worked and then printed the
    sandbox's line as all it printed, with the sandbox's code, was read as never started, and every start of its run
    gave it a new session. The time its command took is the examiner's own record. A program that says the line at
    once is read as before. (SOON is made small here, so that the test need not wait a minute; still, a session's start
    on a busy machine takes its time.)"""
    T.needs_sandbox()
    d = T.scratch("session_not_started_late")
    words = "llsandbox: cannot exec the-program: [Errno 2] made up by the program itself"
    keep, session.SOON = session.SOON, 3
    try:
        res, lines, _ = T.probe(d, f"import sys, time; time.sleep(6); sys.exit({words!r})")
        at_once, _, _ = T.probe(d, f"import sys; sys.exit({words!r})", session="t001")
    finally:
        session.SOON = keep
    assert lines == [words] and (res["stop"], res["exit_code"]) == ("no closing record", 1) and "not_started" not in res, \
        f"a program that had worked for six seconds was taken for one that was never started: {res}"
    assert at_once["stop"] == "not started" and at_once["not_started"] == "the agent program was not started: " + words, at_once


ENVIRONMENT = r'''
import json, os, resource, subprocess
out = dict(env=dict(os.environ), cwd=os.getcwd(), cpus=sorted(os.sched_getaffinity(0)), file_limit=resource.getrlimit(resource.RLIMIT_FSIZE)[0],
           here=sorted(os.listdir(".")), time_left=subprocess.run(["time_left"], capture_output=True, text=True).stdout.strip())
for name in ("HOME", "TMPDIR"):
    with open(os.path.join(os.environ[name], "written.txt"), "w") as f:
        f.write("x")
try:
    with open(os.path.join(os.environ["MADE_UP_SETTINGS"])) as f:
        out["settings"] = json.load(f)
except (OSError, KeyError) as ex:
    out["settings"] = repr(ex)
print("SEEN " + json.dumps(out))
'''


def test_what_a_session_is_given():
    T.needs_sandbox()
    d = T.scratch("session_given")
    description = T.read_json(os.path.join(T.PROBE, "agent.json"))
    description.update(argv=["{PROGRAM}", "-c", "{PROMPT}", "--model", "{MODEL}", "--effort", "{EFFORT}", "--empty", "", "--turns", "{TURNS}"],
                       env={"MADE_UP_SETTINGS": "{PRIVATE}/cfg/settings.json", "MADE_UP_EFFORT": "{EFFORT}"}, effort="high", efforts=["low", "high"],
                       files={"{PRIVATE}/cfg/settings.json": {"model": "{MODEL}", "effort": "{EFFORT}", "workspace": "{WORKDIR}", "text": "{PROMPT} stays",
                                                              "limits": {"turns": "{TURNS}", "minutes": "{MINUTES}"}}})
    os.makedirs(os.path.join(d, "agents", "given"))
    with open(os.path.join(d, "agents", "given", "agent.json"), "w") as f:
        json.dump(description, f)
    ag = os.path.join(d, "agents", "given")
    assert agents.check(agents.load(ag)) == []
    theirs = {"DFB_TEST_OF_THE_EXAMINER": "not for the session", "GOOGLE_APPLICATION_CREDENTIALS": "/nowhere/credentials.json", "ANTHROPIC_API_KEY": "made-up-key",
              "OPENAI_API_KEY": "made-up-key", "GEMINI_API_KEY": "made-up-key"}
    before = {k: os.environ.get(k) for k in theirs}
    os.environ.update(theirs)
    try:
        with T.core() as cpus:
            wd = os.path.join(d, "sessions", "t007")
            res = session.run(ag, "some-model", ENVIRONMENT, wd, ro=dict(view=C.VIEW), minutes=7, effort="low", turns=33, cpus=cpus, who="t007", search_tools=False, start_gap=0,
                              more_env={"EVALUATE_PYTHONPATH_PHYSICS": "/somewhere"})
    finally:
        for k, v in before.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    seen = T.printed([x["line"] for x in T.read_jsonl(wd + ".trace/raw.jsonl")], "SEEN")
    env, private = seen["env"], wd + ".private"
    assert not set(theirs) & set(env) and not [k for k in env if "KEY" in k or "TOKEN" in k or "CREDENTIALS" in k], \
        f"nothing of the examiner's environment reaches a session: {sorted(set(theirs) & set(env))}"
    assert seen["cwd"] == wd and seen["here"] == ["view"], "a session starts in its workspace, which holds what it was given and nothing else"
    assert (env["HOME"], env["TMPDIR"], env["USER"]) == (private + "/home", private + "/tmp", "agent")
    assert os.path.isfile(private + "/home/written.txt") and os.path.isfile(private + "/tmp/written.txt"), "its home and its temporary directory are its own, and writable"
    assert seen["cpus"] == sorted(cpus) and env["OMP_NUM_THREADS"] == str(min(C.CORES, len(cpus))), "it is bound to the core it was given"
    assert seen["file_limit"] == C.FILE_LIMIT, "no file it writes may exceed the limit"
    assert env["PATH"].split(":")[:2] == [C.RUNTIME + "/bin", C.SESSION_TOOLS] and C.SEARCH_TOOLS not in env["PATH"].split(":") and env["HHLIB"] == "", \
        "the Python of the sessions comes first on its PATH; without databases there are no search programs"
    assert seen["time_left"].endswith("minutes left of 7") and env["SESSION_MINUTES"] == "7"
    assert env["GIT_AUTHOR_NAME"] == "t007" and env["EVALUATE_PYTHONPATH_PHYSICS"] == "/somewhere" and env["MADE_UP_EFFORT"] == "low"
    assert env["HTTPS_PROXY"].startswith("http://127.0.0.1:") and env["NO_PROXY"] == "", "a program that holds its own key reaches the hosts of its provider through the session's port"
    assert seen["settings"] == {"model": "some-model", "effort": "low", "workspace": wd, "text": "{PROMPT} stays", "limits": {"turns": "33", "minutes": "7"}}, \
        "the settings file of the description is written before the program starts, with the model, the effort and the limits of the session filled in"
    assert res["effort"] == "low" and res["model"] == "some-model" and res["harness"] == "given" and res["provider"] == "proxy" and res["stop"] == "ended" and res["ok"]
    try:
        agents.effort(agents.load(ag), "extreme")
        assert False, "an effort the program does not know must be refused"
    except SystemExit as ex:
        assert "extreme" in str(ex)


def test_planning_a_session_starts_and_writes_nothing():
    d = T.scratch("session_plan")
    data = os.path.join(d, "data", "pdb")
    os.makedirs(data)
    a = agents.load(T.agent(d, "model", argv=["{PROGRAM}", "model", "{PROMPT}", "--model", "{MODEL}", "--effort", "{EFFORT}", "--nothing", "", "--dirs", "{LINKED_DIRS}"],
                            files={"{PRIVATE}/cfg/config.toml": 'model = "{MODEL}"\nmax_turns = {TURNS}\nminutes = {MINUTES}\nnote = "{PROMPT} stays"\n'}))
    wd = os.path.join(d, "sessions", "t000")
    text = "a task text with {MODEL} and {EFFORT} in it"
    cmd, env, files = session.plan(a, "none", a["endpoints"]["none"], "m", text, wd, {"pdb": data}, 30, "max", 400, [5, 69], "t000", True, [], {}, "", "", 0.0)
    assert not os.path.exists(os.path.join(d, "sessions")), "plan() only says what would be started"
    box, argv = cmd[:cmd.index("--")], cmd[cmd.index("--") + 1:]
    assert argv == [a["program"], "model", text, "--model", "m", "--effort", "max", "--dirs", data], "what is filled in is not searched again; an option without a value is left out"
    assert box[:2] == ["/usr/bin/python3", os.path.join(C.PACKAGE, "sandbox", "llsandbox.py")]
    pairs = list(zip(box[2::2], box[3::2]))
    assert ("--rwx", wd) in pairs and ("--rw", wd + ".private") in pairs and ("--ro", data) in pairs and ("--chdir", wd) in pairs
    assert ("--cpus", "5,69") in pairs and ("--fsize", str(C.FILE_LIMIT)) in pairs and ("--rxf", a["program"]) in pairs
    assert "--tcp-connect" not in box and "--allow-unix-sockets" not in box and "--allow-netlink" not in box, "a session without a model has no network path at all"
    assert "--pty" not in box and "--proc" not in box, "the sandbox's two exceptions (terminals, /proc) are for a session in a container of its own: none on the machine itself"
    inside = [v for k, v in pairs if k in ("--ro", "--rx", "--rw", "--rwx", "--rof", "--rxf", "--rwf")]
    assert not [v for v in inside if v in (T.REPO, C.PACKAGE, C.DATASETS, C.AGENTS, os.path.join(C.PACKAGE, "scoring"), os.path.expanduser("~"), "/", "/tmp", "/home", "/proc")], \
        f"the sandbox opens nothing of the examiner's side: {inside}"
    assert files == {wd + ".private/cfg/config.toml": 'model = "m"\nmax_turns = 400\nminutes = 30\nnote = "{PROMPT} stays"\n'}, \
        "a settings file gets the model and the limits of the session (a program whose turn limit is a setting); the task text is never written into one"
    assert env["HOME"] == wd + ".private/home" and env["SESSION_MINUTES"] == "30" and not [k for k in env if k.endswith("_PROXY")]
    cmd, env, files = session.plan(a, "proxy", {"allow": ["example.invalid"]}, "m", text, wd, {}, 30, "max", 400, [5, 69], "t000", False, [], {}, "4321", "", 0.0)
    assert cmd[cmd.index("--tcp-connect") + 1] == "4321" and cmd.count("--tcp-connect") == 1 and env["HTTPS_PROXY"] == "http://127.0.0.1:4321", "one port, and no other"


def test_the_minutes_of_a_run_are_filled_in_as_the_session_is_told_them():
    """A run gives its sessions the minutes of its description, which is a number with a fraction (`--minutes 2.5` is
    allowed). What an agent program gets for {MINUTES}, on its command line and in a settings file, must read as the
    session is told its time everywhere else: 180, not 180.0."""
    from dfbench import cli, cli_run
    d = T.scratch("session_minutes")
    a = agents.load(T.agent(d, "model", argv=["{PROGRAM}", "model", "{PROMPT}", "--minutes", "{MINUTES}"], files={"{PRIVATE}/cfg/config.toml": "minutes = {MINUTES}\n"}))
    wd = os.path.join(d, "sessions", "t000")
    for more, want in (([], "180"), (["--minutes", "30"], "30"), (["--minutes", "2.5"], "2.5")):
        line = ["run", "-a", "x", "-m", "m"] + more
        minutes = cli_run.specs(cli.parser().parse_args(line))[0]["minutes"]              # what `dfb run` passes on to every session of the run
        cmd, env, files = session.plan(a, "none", a["endpoints"]["none"], "m", "a task", wd, {}, minutes, "max", 400, [5, 69], "t000", False, [], {}, "", "", 0.0)
        assert env["SESSION_MINUTES"] == want
        assert (cmd[-1], files[wd + ".private/cfg/config.toml"]) == (want, f"minutes = {want}\n"), f"{' '.join(line)}: the program is given {cmd[-1]!r}, its settings file {files}"


def test_a_session_without_a_closing_record():
    T.needs_sandbox()
    d = T.scratch("session_no_record")
    res, lines, wd = T.probe(d, "print('first words'); print('last words')")
    assert (res["ok"], res["stop"], res["final"], res["turns"], res["exit_code"], res["cost_usd"]) == (True, "ended", "last words", 0, 0, None), \
        f"a program that prints text and ends well: its last words are its closing account: {res}"
    res, lines, wd = T.probe(d, "import sys; print('it breaks'); sys.exit(3)", session="t001")
    assert (res["ok"], res["stop"], res["final"], res["exit_code"]) == (False, "no closing record", "it breaks", 3), res
    res, lines, wd = T.probe(d, "raise SystemExit(1)", session="t002")
    assert (res["ok"], res["stop"], res["final"], res["turns"], lines) == (False, "no closing record", "", 0, []), res


def test_a_session_cannot_write_what_its_gateway_is_read_by():
    """The gateway's log decides whether a session is run again (a filter's refusal of its last call). It lies in the trace,
    which the session cannot reach: a line in the gateway's form that a session writes where the log used to lie, in its
    own directory, is read by nobody."""
    T.needs_sandbox()
    from dfbench import run as R
    d = T.scratch("session_gateway_log")
    code = ('import os\n'
            'try:\n'
            '    with open(os.path.join(os.environ["HOME"], "..", "network.log"), "a") as f:\n'
            '        f.write("12:00:00    1.0s POST /made-up/call -> 200, 5 bytes, blocked PROHIBITED_CONTENT\\n")\n'
            'except OSError as ex:\n'
            '    print("could not write:", type(ex).__name__)\n'
            'print("I leave no model.")\n')
    res, lines, wd = T.probe(d, code)
    assert not os.path.exists(os.path.join(wd + ".private", "port")), "the address of the gateway is not kept where the session can write"
    assert not res.get("blocked") and R.ending(wd + ".trace", res)[0] == "agent", \
        f"the session wrote its own gateway's log: its result says {res.get('blocked')!r}, and it would be run again as {R.ending(wd + '.trace', res)}"


def events(kind, *records):
    return [e for r in records for e in streams.events_of(kind, r if isinstance(r, str) else json.dumps(r))]


def test_the_timeline_of_each_program():
    c = events("claude",
               {"type": "system", "subtype": "init", "tools": ["Bash"]},
               {"type": "assistant", "message": {"content": [{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "I begin."},
                                                             {"type": "tool_use", "name": "Bash", "input": {"command": "ls", "description": "look"}}]}, "thinking_duration_ms": 2500},
               {"type": "user", "message": {"content": [{"type": "tool_result", "content": [{"type": "text", "text": "a\n"}, {"type": "text", "text": "b"}], "is_error": True}]}},
               {"type": "user", "message": {"content": [{"type": "tool_result", "content": "plain"}]}},
               {"type": "system", "subtype": "api_retry", "error_status": 529, "error": "overloaded", "attempt": 2},
               {"type": "result", "subtype": "success", "is_error": False, "num_turns": 9, "total_cost_usd": 1.5, "usage": {"output_tokens": 7}, "result": "Done."},
               "Warning: something the program says besides its records")
    assert [e["kind"] for e in c] == ["think", "say", "tool", "result", "result", "retry", "end", "other"], c
    assert c[0] == dict(kind="think", text="hm", seconds=2.5) and c[2]["name"] == "Bash" and json.loads(c[2]["input"])["description"] == "look"
    assert c[3] == dict(kind="result", text="a\nb", error=True) and c[4] == dict(kind="result", text="plain", error=False)
    assert c[6] == dict(kind="end", ok=True, turns=9, cost_usd=1.5, usage={"output_tokens": 7}, final="Done.")
    assert events("claude", {"type": "result", "is_error": True, "result": "API Error: terminated"})[0]["ok"] is False

    g = events("gemini",
               {"type": "init", "model": "m"},
               {"type": "message", "role": "user", "content": "the task"},
               {"type": "message", "role": "assistant", "content": "I will ", "delta": True},
               {"type": "message", "role": "assistant", "content": "search.", "delta": True},
               {"type": "tool_use", "tool_name": "update_topic", "tool_id": "update_topic_1", "parameters": {"title": "Search", "summary": "look for templates"}},
               {"type": "tool_result", "tool_id": "update_topic_1", "status": "success", "output": "ok"},
               {"type": "tool_use", "tool_name": "run_shell_command", "tool_id": "x1", "parameters": {"command": "hhblits -h"}},
               {"type": "tool_result", "tool_id": "x1", "status": "success", "output": "usage"},
               {"type": "tool_result", "tool_id": "x2", "status": "error", "error": "no such file"},
               {"type": "result", "status": "success", "stats": {"tool_calls": 12, "total_tokens": 100}})
    assert [e["kind"] for e in g] == ["say", "say", "say", "tool", "result", "result", "end"], g
    assert g[0] == dict(kind="say", text="I will ", delta=True) and g[2]["text"] == "Search\nlook for templates", "the task as the CLI echoes it is no event; the CLI's topic tool is what the model says it will do"
    assert g[3]["name"] == "run_shell_command" and g[4]["error"] is False and g[5] == dict(kind="result", text="no such file", error=True)
    assert g[6] == dict(kind="end", ok=True, turns=12, usage={"tool_calls": 12, "total_tokens": 100}, final="")
    assert events("gemini", {"type": "result", "status": "error", "error": {"message": "[API Error: fetch failed]"}})[0]["ok"] is False

    x = events("codex",
               {"type": "thread.started", "thread_id": "t"},
               {"type": "item.completed", "item": {"type": "reasoning", "text": "thinking about it"}},
               {"type": "item.completed", "item": {"type": "agent_message", "text": "I begin."}},
               {"type": "item.started", "item": {"type": "command_execution", "command": "/usr/bin/bash -lc 'ls -la'"}},
               {"type": "item.completed", "item": {"type": "command_execution", "aggregated_output": "total 0", "exit_code": 0}},
               {"type": "item.completed", "item": {"type": "command_execution", "aggregated_output": "not found", "exit_code": 127}},
               {"type": "item.started", "item": {"type": "file_change", "changes": [{"path": "a.py"}]}},
               {"type": "item.completed", "item": {"type": "file_change", "status": "completed"}},
               {"type": "item.completed", "item": {"type": "todo_list", "items": [{"text": "search", "completed": True}, {"text": "build", "completed": False}]}},
               {"type": "error", "message": "stream disconnected; retrying"},
               {"type": "turn.completed", "usage": {"input_tokens": 5, "output_tokens": 6}},
               {"type": "turn.failed", "error": {"message": "This content was flagged"}})
    assert [e["kind"] for e in x] == ["think", "say", "tool", "result", "result", "tool", "result", "say", "retry", "end", "end"], x
    assert json.loads(x[2]["input"]) == {"command": "ls -la"}, "the command is shown without the shell the CLI wraps it in"
    assert x[3]["error"] is False and x[4]["error"] is True and x[5]["name"] == "apply_patch" and x[7]["text"] == "[x] search\n[ ] build"
    assert x[9] == dict(kind="end", ok=True, usage={"input_tokens": 5, "output_tokens": 6}, final="") and (x[10]["ok"], x[10]["final"]) == (False, "This content was flagged")

    for kind in ("text", "generic-json"):
        o = events(kind, "plain words", "", {"type": "tool_call", "name": "shell", "args": {"cmd": "ls"}}, {"type": "tool_result", "output": "a b"},
                   {"type": "message", "content": "I am done."}, {"type": "result", "status": "success", "usage": {"tokens": 3}}, {"type": "ping"}, "[1, 2]")
        assert [e["kind"] for e in o] == ["say", "tool", "result", "say", "end", "other"], o
        assert o[0]["text"] == "plain words" and o[1]["name"] == "shell" and o[2]["text"] == "a b" and o[4]["ok"] is True
    long = events("claude", {"type": "assistant", "message": {"content": [{"type": "text", "text": "x" * 5000}]}})[0]["text"]
    assert long.startswith("x" * 4000) and long.endswith("[1000 more characters]"), "what is long is cut, and says by how much"


def test_pieces_of_a_message_are_one_record_and_a_parser_of_ones_own():
    T.needs_sandbox()
    d = T.scratch("session_streams")
    description = dict(T.read_json(os.path.join(T.PROBE, "agent.json")), stream="gemini", endpoints={"none": {}})
    os.makedirs(os.path.join(d, "agents", "pieces"))
    with open(os.path.join(d, "agents", "pieces", "agent.json"), "w") as f:
        json.dump(description, f)
    code = r'''
import json, time
def p(**kw): print(json.dumps(kw), flush=True)
p(type="message", role="assistant", content="I will ", delta=True)
time.sleep(1.2)
p(type="message", role="assistant", content="search ", delta=True)
p(type="message", role="assistant", content="first.", delta=True)
p(type="tool_use", tool_name="run_shell_command", tool_id="a", parameters={"command": "ls"})
p(type="tool_result", tool_id="a", status="success", output="view")
p(type="message", role="assistant", content="Nothing ", delta=True)
p(type="message", role="assistant", content="found.", delta=True)
p(type="result", status="success", stats={"tool_calls": 1})
'''
    res, lines, wd = T.probe(d, code, agent=os.path.join(d, "agents", "pieces"))
    ev = T.read_jsonl(wd + ".trace/events.jsonl")
    assert [(e["kind"], e.get("text")) for e in ev] == [("say", "I will search first."), ("tool", None), ("result", "view"), ("say", "Nothing found."), ("end", None)], ev
    assert ev[0]["t"] < ev[1]["t"] and "delta" not in ev[0], "a message that came in pieces is one record, at the time its first piece came"
    assert (res["turns"], res["final"], res["ok"]) == (1, "Nothing found.", True), "a closing record without words: the last thing said is the closing account"

    os.makedirs(os.path.join(d, "agents", "own"))
    with open(os.path.join(d, "agents", "own", "agent.json"), "w") as f:
        json.dump(dict(description, stream="parse.py:records"), f)
    with open(os.path.join(d, "agents", "own", "parse.py"), "w") as f:
        f.write('def records(line):\n'
                '    word, _, rest = line.strip().partition(" ")\n'
                '    if word == "RUN":\n        return [dict(kind="tool", name="run", input=rest)]\n'
                '    if word == "BYE":\n        return [dict(kind="end", ok=True, turns=5, cost_usd=0.5, usage={"tokens": 9}, final=rest)]\n'
                '    return [dict(kind="say", text=line.strip())] if line.strip() else []\n')
    res, lines, wd = T.probe(d, "print('hello'); print('RUN ls'); print(); print('BYE all is done')", agent=os.path.join(d, "agents", "own"), session="t001")
    ev = T.read_jsonl(wd + ".trace/events.jsonl")
    assert [e["kind"] for e in ev] == ["say", "tool", "end"] and ev[1]["input"] == "ls", ev
    assert (res["final"], res["turns"], res["cost_usd"], res["cost_from"], res["tokens"], res["ok"]) == ("all is done", 5, 0.5, "the program", {"tokens": 9}, True), res


# ------------------------------------------------------------------------------------------------ what a closing record says
PARSER = '''import json


def records(line):
    """WORD REST -> an event: SAY, and three closing records: BYE (the program ended by itself), TIME (it ended by itself
    because the session's time was over), USED (it ended by itself and reports token counts, as JSON, and no cost)."""
    word, _, rest = line.strip().partition(" ")
    if word == "SAY":
        return [dict(kind="say", text=rest)]
    if word in ("BYE", "TIME"):
        return [dict(kind="end", ok=word == "BYE", turns=3, cost_usd=None, usage={}, final=rest, ended="time_limit" if word == "TIME" else "success")]
    if word == "USED":
        return [dict(kind="end", ok=True, turns=1, cost_usd=None, usage=json.loads(rest), final="")]
    return []
'''


def own_records(d, name):
    """A description like the probe's (the program runs the code it is given) without a model, read by PARSER. -> its path"""
    path = os.path.join(d, "agents", name)
    os.makedirs(path)
    with open(os.path.join(path, "agent.json"), "w") as f:
        json.dump(dict(T.read_json(os.path.join(T.PROBE, "agent.json")), stream="parse.py:records", endpoints={"none": {}}), f)
    with open(os.path.join(path, "parse.py"), "w") as f:
        f.write(PARSER)
    return path


def test_a_program_that_ended_by_itself_at_the_sessions_time_is_a_session_at_the_time_limit():
    """The examiner ends a session three minutes after its time. A program that ends by itself when the session's time is
    over, and says so in its closing record (`ended` = "time_limit" in the `end` event), is recorded in the same way:
    `stop` = "time limit", and the reports count the session as at the time limit."""
    T.needs_sandbox()
    from dfbench import run as R
    d = T.scratch("session_own_end")
    ag = own_records(d, "own-clock")
    res, lines, wd = T.probe(d, "print('SAY I work.'); print('TIME The time of the session is over.')", agent=ag)
    assert (res["stop"], res["ok"], res["exit_code"], res["final"], res["turns"]) == ("time limit", False, 0, "The time of the session is over.", 3), res
    assert T.read_json(wd + ".trace/result.json")["stop"] == "time limit" and T.read_jsonl(wd + ".trace/events.jsonl")[-1]["ended"] == "time_limit"
    assert R.ending(wd + ".trace", res) == ("agent", ""), "a session without a model at its time limit is not run again, whoever ended it"
    res, lines, wd = T.probe(d, "print('SAY I work.'); print('BYE All is done.')", agent=ag, session="t001")
    assert (res["stop"], res["ok"], res["final"]) == ("ended", True, "All is done."), f"a closing record that names another end: the program ended, as before: {res}"
    for kind, record in (("claude", {"type": "result", "subtype": "error_max_turns", "is_error": True, "num_turns": 400, "result": ""}),
                         ("gemini", {"type": "result", "status": "success", "stats": {"tool_calls": 3}}), ("codex", {"type": "turn.completed", "usage": {"input_tokens": 5}})):
        closing = events(kind, record)
        assert [e["kind"] for e in closing] == ["end"] and "ended" not in closing[0], f"{kind}: the published agent programs' records name no such end: nothing changes for them"
    with open(os.path.join(T.REPO, "docs", "results.md")) as f:
        row = [x for x in f if x.startswith("| `stop` | `time limit`")]
    assert len(row) == 1 and "ended by itself" in row[0] and "closing record" in row[0], "docs/results.md says when `stop` is `time limit`"


def test_a_run_counts_a_session_that_ended_by_itself_at_its_time_as_at_the_time_limit():
    """The same (the test above) in a whole run: the line of the session, and what `dfb show` counts. The made-up program
    prints Claude Code's records; its closing record without a model is taken here to say that the session's time was
    over."""
    T.needs_run()
    d = T.scratch("session_own_end_run")
    ds = T.dataset(d)
    clock = T.agent(d, "plan", name="by-its-own-clock", plan={"M1": "none", "M2": "model"}, stream="parse.py:records")
    with open(os.path.join(clock, "parse.py"), "w") as f:
        f.write('from dfbench import streams\n\n\ndef records(line):\n    out = streams.events_of("claude", line)\n    for e in out:\n'
                '        if e["kind"] == "end" and "no model" in e["final"]:\n            e.update(ok=False, ended="time_limit")\n    return out\n')
    T.run("clock", clock, d, ds, only=["M1", "M2"], rerun="none")
    rows = T.units(d, "clock")
    assert (rows["M1-D1"]["stop"], rows["M1-D1"]["model"], rows["M1-D1"]["ending"]) == ("time limit", False, "agent"), rows["M1-D1"]
    assert rows["M2-D1"]["stop"] == rows["M2-D2"]["stop"] == "ended", rows["M2-D1"]
    r = T.dfb("show", "clock", "-o", os.path.join(d, "runs"), "--json")
    assert r.returncode == 0 and json.loads(r.stdout)["at_time_limit"] == 1, r.stdout[-1500:] + r.stderr[-1500:]


def test_a_model_the_price_list_does_not_hold_has_no_cost_and_its_tokens_are_recorded():
    """Where a program reports token counts and no cost, the cost is worked out from the list price of the model
    (dfbench/prices.json). A model that is not in that file has no cost: none is guessed, and its tokens are recorded."""
    T.needs_sandbox()
    d = T.scratch("session_cost")
    ag = own_records(d, "counts")
    used = {"input": 1000000, "cached": 2000000, "input_tokens": 3000000, "total_tokens": 3400000}
    prices = C.prices()["prices"]
    listed, unlisted = sorted(prices)[0] if prices else None, "a-model-without-a-price"
    got = {}
    with T.core() as cpus:
        for k, model in enumerate(m for m in (listed, unlisted) if m):
            got[model] = session.run(ag, model, "print('USED ' + %r)" % json.dumps(used), os.path.join(d, "sessions", f"t{k:03d}"), ro=dict(view=C.VIEW), minutes=1, cpus=cpus,
                                     who=f"t{k:03d}", search_tools=False, start_gap=0)
    if listed:
        per_million = prices[listed]                                     # [input, output, cached input]; what is neither input nor cached input is billed as output
        assert got[listed]["cost_usd"] == round(1.0 * per_million[0] + 2.0 * per_million[2] + 0.4 * per_million[1], 4), got[listed]
        assert got[listed]["cost_from"] == "token counts and list prices" and got[listed]["tokens"] == used, got[listed]
    assert unlisted not in prices and (got[unlisted]["cost_usd"], got[unlisted]["cost_from"], got[unlisted]["tokens"]) == (None, None, used), \
        f"no price: no cost, and the tokens as the program reported them: {got[unlisted]}"
    with open(os.path.join(T.REPO, "docs", "models.md")) as f:
        costs = " ".join(f.read().split("## What a model costs", 1)[1].split())
    for words in ("has no cost recorded", "Its tokens are recorded", '`"MODEL": [input, output, cached input]`', "under `read`"):
        assert words in costs, f"docs/models.md, What a model costs, says what holds for a model without a price and how one is added: {words!r} is not there"


# ------------------------------------------------------------------------------------------------ what an agent program is asked before any session
PREPARES = r'''#!/usr/bin/python3
"""A made-up agent program that makes its directories before it answers anything, as some programs do: in its home and
in the XDG base directories. It notes where they were. No model of any kind."""
import json
import os
import sys

homes = {k: os.environ.get(k) for k in ("HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", "XDG_RUNTIME_DIR")}
for k, v in homes.items():
    os.makedirs(os.path.join(v or os.path.join(os.path.expanduser("~"), "without-" + k), "made-up-program"), exist_ok=True)
with open(os.environ["DFB_TEST_SEEN"], "w") as f:
    json.dump(homes, f)
if sys.argv[1:] == ["--version"]:
    print("prepares 2.0")
'''
NEEDS_ITS_MAP = r'''#!/usr/bin/python3
"""A made-up agent program that starts only where it can read its own memory map, as a runtime does that asks where its
stack is. No model of any kind."""
import sys

with open("/proc/self/maps") as f:
    f.read()
if sys.argv[1:] == ["--version"]:
    print("needs-its-map 1.0")
    sys.exit(0)
print("I leave no model.")
'''
NEVER_ANSWERS = r'''#!/usr/bin/python3
"""A made-up agent program that never answers, and leaves a process in a session of its own. No model of any kind."""
import subprocess
import time

subprocess.Popen(["/usr/bin/sleep", "SECONDS"], start_new_session=True)
print("I begin.", flush=True)
time.sleep(100000)
'''


def sleeping(seconds):
    """The processes of this machine that sleep for that many seconds (the made-up program's own process sleeps for a number of its own)."""
    found = []
    for pid in [x for x in os.listdir("/proc") if x.isdigit()]:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                if f"sleep\0{seconds}\0".encode() in f.read():
                    found.append(int(pid))
        except OSError:
            pass
    return found


def program(d, name, text):
    """A made-up agent program of its own text, with its description. -> the description's path"""
    path = os.path.join(d, "agents", name)
    os.makedirs(path)
    with open(os.path.join(path, "program.py"), "w") as f:
        f.write(text)
    os.chmod(os.path.join(path, "program.py"), 0o755)
    with open(os.path.join(path, "agent.json"), "w") as f:
        json.dump(dict(about=f"A made-up agent program of the tests: {name}. No model of any kind.", program="{AGENT_DIR}/program.py", argv=["{PROGRAM}", "{PROMPT}"],
                       endpoints={"none": {}}, stream="text", images="no"), f, indent=1)
    return path


def test_the_version_is_asked_in_a_home_of_its_own():
    """`PROGRAM --version` is asked outside the sandbox, by whoever runs the benchmark. A program that prepares its
    directories first must not make them in that person's home: it is given a home of its own, which is removed."""
    d = T.scratch("session_version")
    ag, home, note = program(d, "prepares", PREPARES), os.path.join(d, "home"), os.path.join(d, "seen.json")
    os.makedirs(home)
    theirs = dict(HOME=home, XDG_CONFIG_HOME=os.path.join(home, "config"), XDG_DATA_HOME=os.path.join(home, "data"), XDG_STATE_HOME=os.path.join(home, "state"),
                  XDG_CACHE_HOME=os.path.join(home, "cache"), XDG_RUNTIME_DIR=os.path.join(home, "run"), DFB_TEST_SEEN=note)
    before = {k: os.environ.get(k) for k in theirs}
    os.environ.update(theirs)
    try:
        version = agents.version(agents.load(ag))
    finally:
        for k, v in before.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    seen = T.read_json(note)
    assert version == "prepares 2.0", version
    assert os.listdir(home) == [], f"the program made directories in the home, or the XDG directories, of whoever runs the benchmark: {os.listdir(home)}"
    assert all(v and v != theirs[k] and not v.startswith(home) and (v == seen["HOME"] or v.startswith(seen["HOME"] + os.sep)) for k, v in seen.items()), \
        f"its home and every XDG base directory lie in one directory of its own: {seen}"
    assert not os.path.exists(seen["HOME"]), "the home the program was given is removed afterwards"


def test_the_doctor_asks_the_agent_program_inside_the_sandbox_of_a_session():
    """A program that says its version outside the sandbox may be unable to start inside it (one aborts where it cannot read
    /proc/self/maps): every session of a run would end at once. `dfb doctor` starts `PROGRAM --version` once in the sandbox
    a session of the agent gets, and the check before `dfb run` refuses the run with what the program said."""
    T.needs_sandbox()
    from dfbench import doctor
    d = T.scratch("session_doctor")
    ds, runs = T.dataset(d), os.path.join(d, "runs")
    good, bad = T.agent(d, "model", name="made-up"), program(d, "needs-its-map", NEEDS_ITS_MAP)
    keep, tempfile.tempdir = tempfile.tempdir, os.path.join(d, "tmp")    # where the doctor makes the directory of its question: looked at below
    os.makedirs(tempfile.tempdir)
    number, left = str(40000000 + os.getpid() % 1000000), []             # seconds no other process of the machine sleeps for
    try:
        assert doctor.starts_in_a_session(agents.load(good)) == (True, "made-up 1.0")
        ok, said = doctor.starts_in_a_session(agents.load(bad))
        t0 = time.time()                                                 # a program that never answers: ended at the time limit, with everything it started
        late = doctor.starts_in_a_session(agents.load(program(d, "never-answers", NEVER_ANSWERS.replace("SECONDS", number))), seconds=2)
        took = time.time() - t0
        assert os.listdir(tempfile.tempdir) == [], "the doctor leaves nothing behind"
    finally:
        tempfile.tempdir = keep
        for pid in sleeping(number):
            left.append(pid)
            os.kill(pid, 9)
    assert ok is False and "`program.py --version` ended with exit code 1 inside the sandbox of a session" in said and "PermissionError" in said and "/proc/self/maps" in said, said
    assert late == (False, "`program.py --version` did not end within 2 seconds inside the sandbox of a session") and took < 30 and not left, (late, took, left)
    assert agents.version(agents.load(bad)) == "needs-its-map 1.0", "outside the sandbox the program says its version: the fault shows only inside a session"

    def rows_of(agent, **kw):
        return {what.strip(): (ok, detail, needed) for what, ok, detail, needed in doctor.rows(ds, "closed-book", agent, [], runs_dir=runs, **kw)}
    rows = rows_of(good)
    assert rows["agent made-up"][0] is True and rows["agent made-up starts inside a session"] == (True, "made-up 1.0", True), rows
    rows = rows_of(bad)
    assert rows["agent needs-its-map"][0] is True and rows["agent needs-its-map"][2] is True, "the program is there and says its version"
    assert rows["agent needs-its-map starts inside a session"][0] is False and rows["agent needs-its-map starts inside a session"][2] is True, rows
    lacking = doctor.missing(ds, "closed-book", bad, [], runs_dir=runs)
    assert [x for x in lacking if x.startswith("agent needs-its-map starts inside a session: ") and "/proc/self/maps" in x], lacking
    keep, doctor.landlock_abi = doctor.landlock_abi, lambda: 0           # a machine without the sandbox: its own row says so, and no program is started
    try:
        rows = rows_of(good)
    finally:
        doctor.landlock_abi = keep
    assert rows["sandbox (Landlock in the kernel)"][0] is False and "agent made-up" in rows and "agent made-up starts inside a session" not in rows, rows

    # the command: dfb doctor -a
    r = T.dfb("doctor", "-a", good, "-d", ds, "--setting", "closed-book", "-o", runs)
    lines = [x for x in r.stdout.splitlines() if re.match(r"(ok|MISSING|absent)\s+agent made-up", x)]
    assert len(lines) == 2 and all(x.startswith("ok ") for x in lines) and lines[1].split("starts inside a session", 1)[1].strip() == "made-up 1.0", r.stdout + r.stderr
    r = T.dfb("doctor", "-a", bad, "-d", ds, "--setting", "closed-book", "-o", runs)
    lines = [x for x in r.stdout.splitlines() if re.match(r"(ok|MISSING|absent)\s+agent needs-its-map", x)]
    assert r.returncode == 1 and len(lines) == 2 and lines[0].startswith("ok ") and lines[1].startswith("MISSING agent needs-its-map starts inside a session") \
        and "/proc/self/maps" in lines[1], r.stdout + r.stderr
    assert "agent needs-its-map starts inside a session" in r.stdout.split("MISSING for a run", 1)[1], "the last line names what is missing"

    # the check before a run: refused, with the program's own words, before anything is made
    line = ["-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--targets", "M1", "--minutes", "1", "--start-gap", "0", "--rerun", "none", "-o", runs]
    r = T.dfb("run", "-a", bad, "--name", "refused", *line)
    assert r.returncode != 0 and "this machine lacks what these runs need" in r.stderr and "agent needs-its-map starts inside a session" in r.stderr, r.stdout + r.stderr
    assert "PermissionError" in r.stderr and "/proc/self/maps" in r.stderr and not os.path.exists(os.path.join(runs, "refused")), r.stdout + r.stderr


def test_the_check_before_a_run_does_not_hold_back_a_program_that_starts_inside_a_session():
    """The check before `dfb run` (the test above) asks the agent program inside the sandbox of a session: a program that
    starts there is not held back, and its run is made."""
    T.needs_run()
    d = T.scratch("session_doctor_run")
    ds, runs = T.dataset(d), os.path.join(d, "runs")
    r = T.dfb("run", "-a", T.agent(d, "model", name="made-up"), "--name", "started", "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--targets", "M1",
              "--minutes", "1", "--start-gap", "0", "--rerun", "none", "-o", runs)
    assert r.returncode == 0 and T.read_jsonl(os.path.join(runs, "started", "units.jsonl"))[0]["model"] is True, r.stdout + r.stderr


# ------------------------------------------------------------------------------------------------ what these tests leave out, they say
def test_no_test_of_a_session_ends_early_without_a_word():
    """A test that cannot run on a machine is skipped and names what is missing (tests/README.md). Tests that checked first
    what needs nothing and then ended with a bare `return` where the sandbox, or the scorer, was missing were reported
    as passed there: on a machine without the Python of the sessions (a hosted runner) their sessions never ran, and
    nothing said so. In the test files of a session and of what it is given (sessions, containers, the relay, the
    supervisor, isolation, the gateways) no test ends early, and none has a part that runs only where the machine
    lacks nothing (`if not T.sandbox_missing():`): the part that needs something is a test of its own, which skips
    with the reason (T.needs_sandbox, T.needs_scorer, T.needs_run)."""
    def called(code):
        """The names of the functions a piece of code calls."""
        return {getattr(c.func, "attr", getattr(c.func, "id", "")) for c in ast.walk(code) if isinstance(c, ast.Call)}
    silent = []
    for name in sorted(os.listdir(T.TESTS)):
        if not re.fullmatch(r"test_(session|container|relay|supervise|docker_away|isolation|gateway)\w*\.py", name):
            continue
        with open(os.path.join(T.TESTS, name)) as f:
            tests = [n for n in ast.parse(f.read()).body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
        for test in tests:
            inner = {id(x) for part in ast.walk(test) if part is not test and isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) for x in ast.walk(part)}
            for x in ast.walk(test):
                if id(x) in inner:                                       # (a function inside a test returns as it likes)
                    continue
                if isinstance(x, ast.Return) and x.value is None:
                    silent.append(f"{name}:{x.lineno} {test.name}: ends early with a bare `return`")
                elif (isinstance(x, ast.If) and not x.orelse and any(w.endswith("_missing") for w in called(x.test))
                      and not any(isinstance(s, ast.Return) or "skip" in called(s) for s in x.body)):
                    silent.append(f"{name}:{x.lineno} {test.name}: a part that runs only where the machine lacks nothing")
    assert not silent, "what these tests leave out without a word is reported as passed:\n" + "\n".join(silent)


if __name__ == "__main__":
    T.main(globals())
