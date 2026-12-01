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
"""The fleet where things do not go straight: runs that are stopped, put back and found again, nodes that are gone, what
a node lacks. On one machine, no network, no model.

    python -m pytest tests/test_fleet_recovery.py        or        python tests/test_fleet_recovery.py [WORD ...]

tests/test_fleet.py shows the fleet's ways with made-up nodes that are directories of this machine (its helpers are used
here). Every test of this file is a case in which the scheduler once did the wrong thing, and holds what it does now:

    a run that was stopped and put back keeps the endpoint it was given, and its worker continues; a scheduler without
    its state counts a run it finds on a node at the endpoint the run was made at; a run that is put back waits for the
    node that holds what it scored, and where it does begin again elsewhere that is said; a run that came home under a
    scheduler that then ended is home; a run on a node that is gone for good is given up there when it is put back; a
    run goes only to a node that holds the credentials of its provider; a smaller run of the same name on a node is
    continued, not taken for the run finished; a scheduler under nohup is not ended by a hangup; `dfb fleet stop --all`
    leaves nothing for the next scheduler, and a request that its scheduler never read is done by the command itself; a
    node behind a transport whose runs directory is the home directory keeps its runs; a name that is no run is refused;
    no split is decided by one node's answer; a variable that is passed by name reaches a container through sudo; `dfb
    fleet check` names what a node's own shell lacks, a runs directory that cannot be written, and a node of two
    accounts without sudo; what could not be done on a node is said when a run comes home; a packer that fails or is cut
    short leaves no part of an archive, also where no signal reaches its tar; a run found at another endpoint than its
    job file names stays at the one it has, and on another node, where it starts from nothing, is given the one its job
    file names; a worker that has not written its record yet is among what a node holds, and goes back at the endpoint
    of its record when it was stopped before a round saw the record; a run made before its limit had endpoints goes on
    at none; back on its node a run takes what that node has; a run that finished on a node that is set aside and gone
    can be given up there; a scheduler without its state finds what a node that is set aside holds, and asks one that
    never answers three times at most; a fuller copy of a run that is home is never a reason to make the run again; what
    a session closed to everyone does not keep its run from being packed; a node says how far a run is whatever its
    sessions' records hold for a cost, and counts no start at which the agent program could not be started; a run found
    under way is counted, and started again, as its limits and its node allow; a run whose start on another node did
    not take, or which has files on two nodes, goes back to a node at the endpoint of its files there; the record of
    starts says which of them started no worker; a start that fails on the only node does not fail the run at once; a
    fuller copy asked for while the lighter one comes home is not dropped; a node is asked again what a kind of waiting
    run needs after `recheck`; a node that root logs in to needs no sudo for its second account; what a node holds of
    a run is kept whatever the run does when the node says so, and a run put back without a node of its own is looked
    for on every node first; what a start whose answer was lost gave its worker is kept by node too; a start that was
    said never to have reached its node is a start when the run is found there (the last one sent to that node and no
    other, or the one whose endpoint the run's record names), and that node is asked about the run until the run is
    home (not a node that is set aside), so that a start which arrives late and breaks off is found before the run is
    started there again, and is weighed against what the run's own node holds; the node a run waits for is asked about
    it in every round, is not left for a node where the run broke off while it has said nothing, and is the one taken
    where both hold as much; a node that says for the first time that it holds a waiting run is weighed in the same
    way; a start that arrives after its run was started again is counted where its files are made (on the same node)
    and said with the way to end its worker (on another); a start over files that arrives after its run has failed is
    found when the run is put back; the record of a run on its node is the word for that node also while the run is
    under way there, in the round that reads it; a copy that another node holds finished and whole is called so; a
    start that fails on the only node that could take the run is tried there again;
    a run that is whole at home is home whatever was asked for it meanwhile; an archive that could not be removed on
    its node is said.

Where the worker's own doing is the point, the workers are real (`./dfb run` with the made-up agents of
tests/support.py). Where only the scheduler's decision is, the machines are made up behind `remote.ask` (Machines
below): no process is started, and such a test takes a moment.
"""
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402
import test_fleet as F  # noqa: E402    (the made-up nodes of the fleet's tests: directories of this machine, stand-ins for ssh and scp, waiting, cleaning up)

from dfbench import __version__, jobs  # noqa: E402
from dfbench.fleet import cli as fleet_cli, collect, nodes, nodeside, place, remote, scheduler  # noqa: E402
from dfbench.fleet.state import State  # noqa: E402


# ------------------------------------------------------------------------------------------------ what the tests share
class Machines:
    """Made-up machines behind `remote.ask`: native nodes that answer `dfb node-status` from what they are said to hold,
    note what is started on them, and give no answer while they are named in `silent`. `with Machines({name: session
    cores}) as m:` puts them in the place of the transport; outside it `remote.ask` is what it was."""

    def __init__(self, cores):
        self.cores = dict(cores)
        self.runs = {name: {} for name in self.cores}                    # {node: {run: what node-status says of it}}
        self.silent, self.started, self.lacks, self.says = set(), [], {}, {}

    def holds(self, node, run, **status):
        """A run that is on a node already (what an earlier scheduler started there)."""
        self.runs[node][run] = dict(dict(exists=True, summary=False, alive=False, units=0, scored=0, sessions=0, ended=0, with_model=0, at_a_time=0), **status)

    def ask(self, node, script, limit=None):
        name = node["name"]
        if name in self.silent:
            return remote.Answer(None, None, "", "no answer within 60 s")
        words = shlex.split(script.splitlines()[-1])
        if "node-status" in words:
            mine = self.runs[name]
            asked = (list(mine) if "--all" in words else []) + words[words.index("-o") + 2:]
            held = sum(r["at_a_time"] for r in mine.values() if r.get("alive"))
            facts = dict(version=__version__, cores=self.cores[name], free=self.cores[name] - held, free_gb=800.0, landlock=8)
            if "--can" in words:
                facts["can"] = [dict(kind=k, lacks=list(self.lacks.get(name, []))) for k in json.loads(words[words.index("--can") + 1])]
            said = {n: {k: v for k, v in mine[n].items() if k != "at_a_time"} if n in mine else dict(exists=False, summary=False, alive=None) for n in asked}
            return remote.Answer(True, 0, json.dumps(dict(node=facts, runs=said)) + "\n", "")
        if "nohup setsid" in script:                                     # the start of a worker: noted with the run's own settings, and alive from then on
            run, env = re.search(r"--name (\S+)", script).group(1), dict(re.findall(r"--env (\w+)=([^\s']+)", script))
            at_a_time = int(re.search(r"--n-concurrent (\d+)", script).group(1))
            self.started.append((name, run, env))
            self.holds(name, run, alive=True, sessions=at_a_time, endpoint_env=env, at_a_time=at_a_time)
            return remote.Answer(True, 0, self.says.get(name, ""), "")
        if "node-stop" in words and "--leftovers" not in words:
            self.runs[name].get(words[words.index("node-stop") + 1], {})["alive"] = False
            return remote.Answer(True, 0, json.dumps(dict(alive=False)) + "\n", "")
        return remote.Answer(True, 0, "", "")

    def __enter__(self):
        self._kept, remote.ask = remote.ask, self.ask
        return self

    def __exit__(self, *exc):
        remote.ask = self._kept


def made_up(d, names, more="", fleet=""):
    """A nodes file of native nodes that are never reached (Machines answers for them). names: [name], or {name: further
    lines of its table}. more: what follows the nodes (limits). fleet: further lines of its [fleet] table."""
    text = f"[fleet]\nround = 0.5\ngrace = 0\n{fleet}\n[defaults]\nmode = \"native\"\ncheckout = \"/opt/bench\"\nruns = \"/runs\"\nrun = \"ssh {{name}}\"\nfetch = \"scp {{name}}:{{src}} {{dst}}\"\n"
    lines = names if isinstance(names, dict) else {n: "" for n in names}
    return F.write(os.path.join(d, "nodes.toml"), text + "".join(f"\n[[nodes]]\nname = \"{n}\"\n{extra}\n" for n, extra in lines.items()) + more)


def a_scheduler(d, nf, said=None):
    """A scheduler in this process on a state of its own, which it holds; what it says goes into `said`."""
    st = State(os.path.join(d, "state"))
    st.lock()
    return scheduler.Scheduler(st, nf, os.path.join(d, "home"), say=said.append if said is not None else (lambda text: None))


def fable(name, **more):
    """The description of a run of the main dataset as a job file gives it (53 targets; no file of it is needed here)."""
    return json.loads(json.dumps(jobs.make(**dict(dict(agent="claude-code", model="vertex/claude-fable-5-2", name=name), **more))))


def blocks(text, names):
    """What `dfb fleet check` printed, by node: {name: its lines}."""
    out, name = {}, None
    for line in text.splitlines():
        head = next((n for n in names if line.startswith(n + ": ")), None)
        if head:
            name = head
        elif not line.startswith("    "):
            name = None
        if name:
            out[name] = out.get(name, "") + line + "\n"
    return out


def scored(directory):
    """The targets a run has scored, by its own file in `directory`."""
    path = os.path.join(directory, "units.jsonl")
    return {r["target"] for r in T.read_jsonl(path)} if os.path.exists(path) else set()


def whole_at_home(d, s, name):
    """A made-up run that is whole at home for the scheduler `s`: its record, its summary, a line for every evaluation unit."""
    home, spec = os.path.join(d, "home", name), (s.parts.get(name) or s.runs[name])["spec"]
    for rel in ("run.json", "summary.json"):
        F.write(os.path.join(home, rel), "{}")
    F.write(os.path.join(home, "units.jsonl"), "".join(json.dumps(dict(unit=u["unit"], target=r["target"])) + "\n" for _, r in scheduler.selection(spec) for u in r["units"]))
    assert collect.verify(home, scheduler.expected(spec))[0]
    return home


def taken_in(s, name):
    """One round of a scheduler, with what it sent for taken in, and no pause before the next try for the part `name`."""
    s.round()
    for t in list(s.collecting.values()):
        t.join(30)
    s.collections()
    s.finish()
    s.parts[name]["collect"]["next"] = 0


# ------------------------------------------------------------------------------------------------ the endpoint of a run
def test_a_run_that_is_stopped_and_put_back_keeps_its_endpoint():
    """A limit with two endpoints. A run that was given one is stopped and put back at a moment when the other is the
    least used. Its files on the node were made at the first, and a worker that is given another refuses to continue
    them ("another test"): it is started at the endpoint it had, and continues."""
    F.needs_node()
    d = T.scratch("fleet_rec_endpoint")
    try:
        nf = F.nodes_file(d, n=2, more='\n[[limits]]\nname = "places"\nagent = "slow*"\nmax_sessions = 2\nendpoints = [{DFB_TEST_PLACE = "a"}, {DFB_TEST_PLACE = "b"}]\n')
        jf = F.madeup_jobs(d, "slow:2", '[[runs]]\nname = "r1"\ntargets = ["M1"]\nn_concurrent = 1\n\n[[runs]]\nname = "r2"\ntargets = ["M1", "M2", "M3"]\nn_concurrent = 1\n')
        p = F.fleet(d, "run", "-c", jf, "--nodes", nf, wait=False)
        F.until(lambda: F.state(d).get("parts", {}).get("r2", {}).get("status") == "running", why="r2 under way")
        first = F.state(d)["parts"]
        assert (first["r1"]["env"], first["r2"]["env"]) == ({"DFB_TEST_PLACE": "a"}, {"DFB_TEST_PLACE": "b"}), (first["r1"]["env"], first["r2"]["env"])
        there = os.path.join(d, first["r2"]["node"], "runs", "r2")
        F.until(lambda: len(scored(there)) >= 1, why="the first target of r2 scored")
        assert F.fleet(d, "stop", "r2").returncode == 0
        assert F.ended(p) == 0                                                                                  # r1 has ended by then: its endpoint, a, is the least used now
        before = scored(there)
        st = F.state(d)
        assert st["runs"]["r1"]["status"] == "done" and st["runs"]["r2"]["status"] == "stopped" and before and len(before) < 3, (st["runs"], before)
        r = F.fleet(d, "requeue", "r2")
        part = F.state(d)["parts"]["r2"]
        assert r.returncode == 0 and part["status"] == "queued" and part["prefer"] == first["r2"]["node"] and part["env"] == {"DFB_TEST_PLACE": "b"}, (r.stdout + r.stderr, part)
        r = F.fleet(d, "run", "--nodes", nf)
        assert r.returncode == 0 and "2 of 2 runs done" in r.stdout and "DFB_TEST_PLACE=b" in r.stdout and "FAILED" not in r.stdout, r.stdout + r.stderr
        part = F.state(d)["parts"]["r2"]
        assert part["env"] == {"DFB_TEST_PLACE": "b"} and part["limits"] == [["places", "DFB_TEST_PLACE=b"]] and part["restarts"] == 0, part
        assert [(x["node"], x["why"]) for x in part["starts"]] == [(first["r2"]["node"], "first start"), (first["r2"]["node"], "it continues there")], part["starts"]
        assert T.read_json(os.path.join(there, "run.json"))["endpoint_env"]["DFB_TEST_PLACE"] == "b"            # one endpoint for the whole of the run
        again = {t for s, t in T.read_json(os.path.join(there, "targets.json")).items() if os.path.exists(os.path.join(there, "sessions", s + ".trace.attempt1"))}
        assert not (again & before) and len(T.read_jsonl(os.path.join(d, "home", "r2", "units.jsonl"))) == 4, (again, before)      # what was scored was not folded again
        assert T.read_json(os.path.join(d, "home", "r2", "fleet.json"))["parts"][0]["environment"] == {"DFB_TEST_PLACE": "b"}
    finally:
        F.clean(d)


def test_a_run_that_is_found_on_a_node_is_counted_at_the_endpoint_it_was_made_at():
    """A scheduler without its state (lost, or a new --state) finds runs alive on the nodes. Each is taken with the
    endpoint its own record on the node names, so the limit of that endpoint holds for the runs that are placed next.
    The record holds also where the job file names another endpoint for the run: its sessions are where they are."""
    d = T.scratch("fleet_rec_adopted")
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    nf = made_up(d, ["n01", "n02", "n03", "n04"], limit)
    m = Machines(dict(n01=62, n02=62, n03=62, n04=62))
    for node, run in (("n01", "fable_r1"), ("n02", "fable_r2")):                                                # both started at "global" by the scheduler before: that endpoint is full
        m.holds(node, run, alive=True, targets=53, sessions=53, at_a_time=53, endpoint_env={"GOOGLE_CLOUD_LOCATION": "global", "GATEWAY_GOOGLE_TIER": "x"})
    m.holds("n04", "own_r1", alive=True, targets=53, sessions=53, at_a_time=53, endpoint_env={"GOOGLE_CLOUD_LOCATION": "global"})      # made at "global" too; its job file names "us"
    said = []
    s = a_scheduler(d, nf, said)
    try:
        with m:
            s.add([fable("fable_r1"), fable("fable_r2"), fable("fable_r3"), fable("own_r1", env={"GOOGLE_CLOUD_LOCATION": "us", "GATEWAY_GOOGLE_TIER": "y"})])
            s.round()
        for name in ("fable_r1", "fable_r2"):                                                                   # the endpoint of the limit, and nothing else of the run's settings there
            assert s.parts[name]["status"] == "running" and s.parts[name]["env"] == {"GOOGLE_CLOUD_LOCATION": "global"} and s.parts[name]["limits"] == [["fable", "GOOGLE_CLOUD_LOCATION=global"]]
        assert m.started == [("n03", "fable_r3", {"GOOGLE_CLOUD_LOCATION": "us"})], m.started                   # not sent to the endpoint that is full
        # A run whose job file names another endpoint than the one it was made at: its sessions are where they are, and are
        # counted there. Counted where the job file says, the three runs at "global" looked like two, and "us" like full.
        # Everything else the job file says of the run stays.
        assert s.parts["own_r1"]["env"] == {"GOOGLE_CLOUD_LOCATION": "global", "GATEWAY_GOOGLE_TIER": "y"} and s.parts["own_r1"]["limits"] == [["fable", "GOOGLE_CLOUD_LOCATION=global"]]
        assert {ep: v["now"] for ep, v in s.data["limits"]["fable"].items()} == {"GOOGLE_CLOUD_LOCATION=global": 159, "GOOGLE_CLOUD_LOCATION=us": 53}, s.data["limits"]
        assert s.part_record("fable_r2")["environment"] == {"GOOGLE_CLOUD_LOCATION": "global"} and sum("taken from there" in x for x in said) == 3, said
        assert s.part_record("own_r1")["environment"]["GOOGLE_CLOUD_LOCATION"] == "global"                      # the record of the run says where it was made
        differ = [x for x in said if "its job file names" in x]                                                 # said once, and of no run that is where its job file says
        assert differ == ["own_r1 was made at GOOGLE_CLOUD_LOCATION=global on n04, and its job file names GOOGLE_CLOUD_LOCATION=us: a run is made at one endpoint, so it stays "
                          "at the one it has, and is counted there"], differ
        assert s.runs["own_r1"]["spec"]["env"] == {"GOOGLE_CLOUD_LOCATION": "us", "GATEWAY_GOOGLE_TIER": "y"}   # (its description stays the job file's: the same file read again is the same run)
    finally:
        s.st.unlock()


def test_a_run_that_is_found_on_a_node_is_counted_and_started_again_as_its_limits_allow():
    """A scheduler without its state finds a run under way and takes it as placed there. It counted it by the run's own
    number of sessions, or by the cores of the node: under a limit of 24 sessions a run of 53 targets, which its first
    scheduler had started with 24 at a time and 30 seconds apart, was counted at 53, the limit's record said 53, and
    when its worker was gone it was started again with 53 at a time and without the limit's gap. The same on a node
    whose nodes file gives it fewer sessions than it has cores. It is counted as a run that is placed there is."""
    d = T.scratch("fleet_rec_adopted_limit")
    limit = '\n[[limits]]\nname = "claude"\nagent = "claude-code"\nmax_sessions = 24\nstart_gap = 30\n'
    flag = lambda line, word: (re.search(rf"--{word} (\S+)", line) or [None, None])[1]                           # noqa: E731
    for case, lines, more, most, gap in (("a limit", ["n1"], limit, 24, "30"), ("the node's own number", {"n1": "sessions = 10"}, "", 10, None)):
        dd = os.path.join(d, case.split()[-1])
        nf = made_up(dd, lines, more)
        with Machines(dict(n1=62)) as m:
            s = a_scheduler(dd, nf)
            try:
                s.add([fable("big")])
                s.round()
                first = s.parts["big"]
                assert (first["sessions"], flag(first["command"], "n-concurrent"), flag(first["command"], "start-gap")) == (most, str(most), gap), (case, first)
            finally:
                s.st.unlock()
            shutil.rmtree(os.path.join(dd, "state"))                                                            # the scheduler's directory is lost
            s = a_scheduler(dd, nf)
            try:
                s.add([fable("big")])
                s.round()
                p = s.parts["big"]
                assert (p["status"], p["starts"][-1]["why"], p["sessions"]) == ("running", "found there by the scheduler", most), (case, p)
                if more:
                    assert s.data["limits"]["claude"][""] == dict(now=24, most=24), s.data["limits"]            # the limit's record: never more than the limit
                m.runs["n1"]["big"]["alive"] = False                                                            # its worker is gone (the node was started again)
                s.round()
                assert p["starts"][-1]["why"] == "its worker was gone" and (flag(p["command"], "n-concurrent"), flag(p["command"], "start-gap")) == (str(most), gap), (case, p["command"])
            finally:
                s.st.unlock()
    assert "counted with the sessions at a time and the start gap that its limits and the node's `sessions` give a run there" in F.flat(F.manual("Stopped and started again"))


def test_a_run_that_broke_off_at_another_endpoint_than_its_job_file_names_continues_where_it_was_made():
    """A run breaks off on a node (its worker is ended). Then its job file is given another endpoint for it, and a
    scheduler without the earlier state takes the file. The run's files were made at the first endpoint, and a worker
    that is given another refuses to continue them: it is started again at the endpoint it has, continues, and what it
    had scored is not folded again. The record says that the two differ."""
    F.needs_node()
    d = T.scratch("fleet_rec_other_endpoint")
    try:
        nf = F.nodes_file(d, n=1, more='\n[[limits]]\nname = "places"\nagent = "slow*"\nmax_sessions = 2\nendpoints = [{DFB_TEST_PLACE = "a"}, {DFB_TEST_PLACE = "b"}]\n')
        table = '[[runs]]\nname = "r"\ntargets = ["M1", "M2", "M3"]\nn_concurrent = 1\n'
        jf = F.madeup_jobs(d, "slow:2", table)
        p = F.fleet(d, "run", "-c", jf, "--nodes", nf, wait=False)
        there = os.path.join(d, "n1", "runs", "r")
        F.until(lambda: len(scored(there)) >= 1, why="the first target of r scored")
        assert F.state(d)["parts"]["r"]["env"] == {"DFB_TEST_PLACE": "a"}                                       # the first endpoint of the limit: the least used
        assert F.fleet(d, "stop", "r").returncode == 0 and F.ended(p) == 0
        before = scored(there)
        assert before and len(before) < 3 and T.read_json(os.path.join(there, "run.json"))["endpoint_env"]["DFB_TEST_PLACE"] == "a", before
        os.rename(os.path.join(d, "home", ".fleet"), os.path.join(d, "home", ".fleet.before"))                  # the state is gone ...
        jf = F.madeup_jobs(d, "slow:2", table + 'env = {DFB_TEST_PLACE = "b"}\n')                               # ... and the job file names the other endpoint now
        r = F.fleet(d, "run", "-c", jf, "--nodes", nf)
        assert r.returncode == 0 and "1 of 1 runs done" in r.stdout and "FAILED" not in r.stdout, r.stdout + r.stderr
        assert "r was made at DFB_TEST_PLACE=a on n1, and its job file names DFB_TEST_PLACE=b: a run is made at one endpoint, so it stays at the one it has" in r.stdout, r.stdout
        part = F.state(d)["parts"]["r"]
        assert part["env"] == {"DFB_TEST_PLACE": "a"} and part["limits"] == [["places", "DFB_TEST_PLACE=a"]] and part["restarts"] == 0, part
        assert [x["why"] for x in part["starts"]] == ["it continues there"] and "--env DFB_TEST_PLACE=a" in part["starts"][0]["command"], part["starts"]
        assert T.read_json(os.path.join(there, "run.json"))["endpoint_env"]["DFB_TEST_PLACE"] == "a"            # one endpoint for the whole of the run
        again = {t for s, t in T.read_json(os.path.join(there, "targets.json")).items() if os.path.exists(os.path.join(there, "sessions", s + ".trace.attempt1"))}
        assert not (again & before) and len(T.read_jsonl(os.path.join(d, "home", "r", "units.jsonl"))) == 4, (again, before)      # what was scored was not folded again
        assert T.read_json(os.path.join(d, "home", "r", "fleet.json"))["parts"][0]["environment"] == {"DFB_TEST_PLACE": "a"}      # the record at home says where it was made
    finally:
        F.clean(d)


def test_a_run_made_at_no_endpoint_whose_job_file_names_one_goes_on_at_none():
    """The other way round. Runs were made at no endpoint (begun before their job file named one, or by hand): one is
    under way on a node, one broke off. Their job file names an endpoint now, and a scheduler without the earlier state
    takes it. The one under way is counted where its sessions are, at none; the one that broke off is started as it was
    made: given the job file's endpoint, it was refused by its own worker at every start. That the two differ is said."""
    d = T.scratch("fleet_rec_made_at_none")
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    nf = made_up(d, ["n01", "n02"], limit)
    m, said = Machines(dict(n01=62, n02=62)), []
    m.holds("n01", "broke", targets=53, sessions=20, scored=5, units=7, endpoint_env={"GATEWAY_GOOGLE_TIER": "x"})         # its record names no location
    m.holds("n02", "alive", alive=True, targets=53, sessions=53, at_a_time=53, endpoint_env={})
    s = a_scheduler(d, nf, said)
    try:
        with m:
            s.add([fable(name, env={"GOOGLE_CLOUD_LOCATION": "us"}) for name in ("broke", "alive")])
            s.round()
        assert s.parts["alive"]["status"] == "running" and s.parts["alive"]["env"] == {} and s.parts["alive"]["limits"] == [["fable", ""]], s.parts["alive"]
        assert m.started == [("n01", "broke", {})] and s.parts["broke"]["env"] == {} and s.parts["broke"]["limits"] == [["fable", ""]], (m.started, s.parts["broke"])
        assert {ep: v["now"] for ep, v in s.data["limits"]["fable"].items() if v["now"]} == {"": 106}, s.data["limits"]
        assert sorted(x for x in said if "its job file names" in x) == [
            f"{name} was made at no endpoint on {node}, and its job file names GOOGLE_CLOUD_LOCATION=us: a run goes on as it was begun, so it stays at none, and is counted so"
            for name, node in (("alive", "n02"), ("broke", "n01"))], said
        assert all(s.runs[name]["spec"]["env"] == {"GOOGLE_CLOUD_LOCATION": "us"} for name in ("broke", "alive"))            # (their descriptions stay the job file's)
    finally:
        s.st.unlock()


def test_a_run_that_starts_from_nothing_on_another_node_is_given_the_endpoint_its_job_file_names():
    """The two tests above, and the node that holds the run takes it no more (set aside here): the run goes to another node
    and starts there from nothing. There the job file's word holds again. Kept at the endpoint of the files it left
    behind, it began from nothing at that one, or, made at none, at whichever endpoint was least used: at an endpoint
    its job file does not name. Back on its own node it continues at the one it was made at, as before. A dry run
    prints the line that would start it."""
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    us, at_global = {"GOOGLE_CLOUD_LOCATION": "us"}, {"GOOGLE_CLOUD_LOCATION": "global"}
    for made in ({}, at_global):
        for aside in (True, False):
            d = T.scratch("fleet_rec_elsewhere")
            nf = made_up(d, {"n01": "ready = false" if aside else "", "n02": ""}, limit)
            m = Machines(dict(n01=62, n02=62))
            m.holds("n01", "broke", targets=53, sessions=20, scored=5, units=7, endpoint_env=made)                  # broke off there; its job file names "us"
            s = a_scheduler(d, nf)
            try:
                with m:
                    s.add([fable("broke", env=us)])
                    s.round()
            finally:
                s.st.unlock()
            node, env = ("n02", us) if aside else ("n01", made)
            assert m.started == [(node, "broke", env)] and s.parts["broke"]["env"] == env, (made, aside, m.started, s.parts["broke"])
            assert s.parts["broke"]["limits"] == [["fable", place.endpoint_key(env)]], (made, aside, s.parts["broke"])
    d = T.scratch("fleet_rec_elsewhere_dry")
    nf = made_up(d, ["n01", "n02"], limit)
    m = Machines(dict(n01=62, n02=62))
    m.holds("n01", "broke", targets=53, sessions=20, scored=5, units=7, endpoint_env=at_global)
    m.holds("n01", "other", alive=True, at_a_time=62)                                                           # (a run of no plan has every core of n01: the run waits for n01)
    s = a_scheduler(d, nf)
    try:
        with m:
            s.add([fable("broke", env=us)])
            s.round()
        assert m.started == [] and (s.parts["broke"]["prefer"], s.parts["broke"]["env"]) == ("n01", at_global), (m.started, s.parts["broke"])
    finally:
        s.st.unlock()
    made_up(d, {"n01": "ready = false", "n02": ""}, limit)
    with m:
        lines = scheduler.Scheduler(State(os.path.join(d, "state")), nf, os.path.join(d, "home"), dry=True, say=lambda text: None).dry_run()
    assert lines[0] == "would start broke on n02, 53 sessions at a time, GOOGLE_CLOUD_LOCATION=us" and "--env GOOGLE_CLOUD_LOCATION=us" in lines[1] and "global" not in lines[1], lines


def test_a_run_whose_start_on_another_node_did_not_take_goes_back_to_its_node_at_the_endpoint_of_its_files():
    """The test above, and the start on the other node does not take: it fails there, or it never reaches that node.
    Later, under the same scheduler, the run goes back to the node that holds what it made (that node takes runs again,
    or the run is put back after a start failed there too). The one set of settings a part had was by then the other
    node's, the job file's endpoint: given it on its own node, its worker refused it (another endpoint than its files
    were made at: "another test"), three times, and the run failed. What the files on a node were made with is kept by
    the node's name, and holds there."""
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    us = {"GOOGLE_CLOUD_LOCATION": "us"}
    for made in ({"GOOGLE_CLOUD_LOCATION": "global"}, {}):                                                     # its files: made at another endpoint than its job file names, or at none
        for case in ("failed there", "never reached there", "put back"):
            d = T.scratch("fleet_rec_elsewhere_back")
            nf = made_up(d, {"n01": "" if case == "put back" else "ready = false", "n02": ""}, limit, fleet="restarts = 0\n")
            m = Machines(dict(n01=62, n02=62))
            m.holds("n01", "broke", targets=53, sessions=20, scored=5, units=7, endpoint_env=made)             # broke off there; its job file names "us"
            bad = {"n01": "fails", "n02": "fails"} if case == "put back" else {"n02": "fails" if case == "failed there" else "no answer"}

            def once(node, script, limit=None, bad=bad, ask=m.ask):                                             # one start on each node of `bad` does not take
                if "nohup setsid" in script and node["name"] in bad:
                    return remote.Answer(False, remote.NO_TOOLS, "", "") if bad.pop(node["name"]) == "fails" else remote.Answer(None, None, "", "no answer within 60 s")
                return ask(node, script, limit)
            m.ask = once
            s = a_scheduler(d, nf)
            try:
                with m:
                    s.add([fable("broke", env=us)])
                    for _ in range(3 if case == "put back" else 1):
                        s.round()
                        for n in ("n01", "n02"):
                            s.data["nodes"].get(n, {}).pop("trouble", None)                                      # (the pause after a failed start is over)
                    if case == "put back":
                        assert s.parts["broke"]["status"] == "failed" and s.requeue(["broke"]) == ["broke"], s.parts["broke"]
                    else:
                        assert s.parts["broke"]["env"] == us, (case, s.parts["broke"])                          # what it was given for the other node, where it began from nothing
                        made_up(d, ["n01", "n02"], limit, fleet="restarts = 0\n")                               # its node takes runs again
                    for _ in range(3):
                        if not m.started:
                            s.round()
                assert m.started == [("n01", "broke", made)] and s.parts["broke"]["env"] == made, (made, case, m.started, s.parts["broke"])
                assert s.parts["broke"]["limits"] == [["fable", place.endpoint_key(made)]] and s.parts["broke"]["starts"][-1]["why"] == "it continues there", (made, case, s.parts["broke"])
            finally:
                s.st.unlock()


def test_a_run_with_files_on_two_nodes_goes_back_to_each_at_the_endpoint_of_its_files_there():
    """A run broke off on its node, began again from nothing on a second node (the first was set aside), at the endpoint
    its job file names, and was made there for a while. Then the second node is given up, and the first takes runs
    again: the run goes back to it. The scheduler took the first node for any other node by then, and gave the run the
    job file's endpoint there; but that node holds the run's earlier files, and a worker refuses another endpoint than
    its files were made at. On a node it was on before, a run continues at the endpoint of what it left there."""
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    us = {"GOOGLE_CLOUD_LOCATION": "us"}
    for made in ({"GOOGLE_CLOUD_LOCATION": "global"}, {}):
        d = T.scratch("fleet_rec_two_nodes")
        nf = made_up(d, {"n01": "ready = false", "n02": "", "n03": "ready = false"}, limit)
        m, said = Machines(dict(n01=62, n02=62, n03=62)), []
        m.holds("n01", "broke", targets=53, sessions=20, scored=5, units=7, endpoint_env=made)
        s = a_scheduler(d, nf, said)
        try:
            with m:
                s.add([fable("broke", env=us)])
                s.round()                                                                                       # from nothing on n02, at the job file's endpoint
                s.round()
                assert m.started == [("n02", "broke", us)] and s.parts["broke"]["env"] == us, (m.started, s.parts["broke"])
                m.silent.add("n02")
                made_up(d, {"n01": "", "n02": "ready = false", "n03": ""}, limit)                               # the second node is set aside and silent; the first takes runs again
                s.round()
                del said[:]
                assert s.requeue(["broke"]) == ["broke"] and s.parts["broke"]["prefer"] == "n02", s.parts["broke"]
                for _ in range(3):
                    if len(m.started) == 1:
                        s.round()
            assert m.started[1:] == [("n01", "broke", made)], (made, m.started)                                # on the first node, not on the empty n03: there it continues
            p = s.parts["broke"]
            assert p["env"] == made and p["limits"] == [["fable", place.endpoint_key(made)]] and p["starts"][-1]["why"] == "it continues there", (made, p)
            assert p["made"] == {"n01": made, "n02": us}, p                                                    # what its files on each node were made with
            assert ("broke: n02 holds what an earlier start of it made, and does not take it again (it is set aside in the nodes file (ready = false)). On n01 it continues what "
                    "another start of it made there, and what is on n02 stays there") in said, said
        finally:
            s.st.unlock()
    assert "A run that comes back to a node it was on before continues there what it left, at the endpoint those files were made at." in F.flat(F.manual("Limits"))
    # The same for a scheduler without its state that finds the run on both nodes: it takes the one with more of it scored as
    # the run's node, and keeps what the files on the other were made with. That other node was any node to it, and the
    # run, sent there when its own node took it no more, was given the job file's endpoint over files made at another.
    d = T.scratch("fleet_rec_two_nodes_found")
    nf = made_up(d, {"n01": "ready = false", "n02": ""}, limit)
    m, said = Machines(dict(n01=62, n02=62)), []
    m.holds("n01", "broke", targets=53, sessions=20, scored=5, units=7, endpoint_env=us)
    m.holds("n02", "broke", targets=53, sessions=10, scored=2, units=3, endpoint_env={"GOOGLE_CLOUD_LOCATION": "global"})
    s = a_scheduler(d, nf, said)
    try:
        with m:
            s.add([fable("broke", env=us)])
            s.round()
            s.round()
        assert "broke broke off on n01 earlier: it is sent there again first, where it continues; also on n02, left alone" in said, said
        assert m.started == [("n02", "broke", {"GOOGLE_CLOUD_LOCATION": "global"})] and s.parts["broke"]["starts"][-1]["why"] == "it continues there", (m.started, s.parts["broke"])
        assert s.parts["broke"]["made"] == {"n01": us, "n02": {"GOOGLE_CLOUD_LOCATION": "global"}}, s.parts["broke"]
    finally:
        s.st.unlock()


def test_a_run_that_another_scheduler_finds_again_is_given_no_endpoint_its_record_does_not_name():
    """A part that waits carries the settings of its last placement. Here that was a start on another node, which did
    not take, at an endpoint the limit chose for it there; then another scheduler takes the state. The node that holds
    the run's files says what it holds, and the run's record there is read again. Of the variables that tell endpoints
    apart the record is the whole word: the endpoint the part carried from the other node was kept beside a record that
    names none, and the run was started on its own node at an endpoint its files were not made at."""
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    d = T.scratch("fleet_rec_found_again")
    nf = made_up(d, {"n01": "ready = false", "n02": ""}, limit)
    m = Machines(dict(n01=62, n02=62))
    m.holds("n01", "broke", targets=53, sessions=20, scored=5, units=7, endpoint_env={})                       # made at none (its limit had no endpoints then); its job file names none
    ask, refuse = m.ask, [remote.Answer(False, remote.NO_TOOLS, "", "")]
    m.ask = lambda node, script, limit=None: refuse.pop() if "nohup setsid" in script and refuse else ask(node, script, limit)
    with m:
        s = a_scheduler(d, nf)
        try:
            s.add([fable("broke")])
            s.round()                                                                                           # from nothing on n02, at the endpoint the limit gives it: that start fails
            assert (s.parts["broke"]["prefer"], s.parts["broke"]["env"], m.started) == ("n01", {"GOOGLE_CLOUD_LOCATION": "global"}, []), s.parts["broke"]
        finally:
            s.st.unlock()
        made_up(d, ["n01", "n02"], limit)                                                                       # its node takes runs again, and another scheduler takes the state
        s = a_scheduler(d, nf)
        try:
            s.round()
            s.round()
        finally:
            s.st.unlock()
    assert m.started == [("n01", "broke", {})] and s.parts["broke"]["env"] == {} and s.parts["broke"]["limits"] == [["fable", ""]], (m.started, s.parts["broke"])


def test_what_a_node_holds_of_a_run_that_does_not_wait_is_kept_for_the_day_the_run_goes_there():
    """A node says everything it holds once, in its first answer to a scheduler. What its files of a run were made with
    was kept only where the run waited at that moment. Of a run that was under way on another node by then (the node
    had given no answer when the scheduler started), or that had ended, nothing was kept: when the run later went to
    that node it was given its job file's endpoint over files made at another, and its worker refused it there. It is
    kept whatever the run does at that moment, and that a second node holds the run is said."""
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    us, at_global = {"GOOGLE_CLOUD_LOCATION": "us"}, {"GOOGLE_CLOUD_LOCATION": "global"}
    later = "If the run goes to n01 later, it continues those files, at the endpoint they were made at"
    for made in (at_global, {}):                                                                                # its files there: made at another endpoint than its job file names, or at none
        for alive in (False, True):                                                                             # ... by a start that broke off, or by a worker that is alive there still
            d = T.scratch("fleet_rec_held_unheard")
            nf = made_up(d, ["n01", "n02"], limit)
            m, said = Machines(dict(n01=62, n02=62)), []
            m.holds("n01", "broke", alive=alive, targets=53, sessions=20, scored=5, units=7, endpoint_env=made)
            m.silent.add("n01")                                                                                 # no answer from n01 when the scheduler starts
            s = a_scheduler(d, nf, said)
            try:
                with m:
                    s.add([fable("broke", env=us)])
                    s.round()
                    s.round()
                    assert m.started == [("n02", "broke", us)], m.started
                    m.silent.clear()                                                                            # n01 answers, for the first time: the run is under way on n02
                    for known in s.data["nodes"].values():
                        known["ask_again"] = 0
                    s.round()
                    p = s.parts["broke"]
                    assert (p["status"], p["node"]) == ("running", "n02") and p["made"] == {"n02": us, "n01": made}, p
                    assert "broke is on n01 too, " + ("its worker alive there: left alone (the scheduler has the run on n02; `dfb node-stop broke` on n01 ends the one there). " if alive
                                                      else "from an earlier start: left alone (the scheduler has the run on n02). ") + later in said, said
                    del said[:]
                    s.round()
                    assert not [x for x in said if "is on n01 too" in x], said                                  # (said when it is first seen, not in every round)
                    m.runs["n01"]["broke"]["alive"] = False                                                     # (the worker there, where one was alive, is ended by hand)
                    m.silent.add("n02")
                    made_up(d, {"n01": "", "n02": "ready = false"}, limit)                                      # n02 is set aside and silent: the run is given up there
                    s.round()
                    assert s.requeue(["broke"]) == ["broke"]
                    for _ in range(3):
                        if len(m.started) == 1:
                            s.round()
                assert m.started[1:] == [("n01", "broke", made)] and p["starts"][-1]["why"] == "it continues there" and p["env"] == made, (made, alive, m.started, p)
            finally:
                s.st.unlock()
    # Where the other node holds the run finished and whole, the line says so.
    d = T.scratch("fleet_rec_held_whole")
    nf = made_up(d, ["n01", "n02"], limit)
    m, said = Machines(dict(n01=62, n02=62)), []
    m.holds("n01", "broke", targets=53, sessions=53, ended=53, scored=53, units=75, summary=True, endpoint_env=at_global)
    m.silent.add("n01")
    s = a_scheduler(d, nf, said)
    try:
        with m:
            s.add([fable("broke", env=us)])
            s.round()
            s.round()
            m.silent.clear()
            s.data["nodes"]["n01"]["ask_again"] = 0
            s.round()
        assert "broke is on n01 too, finished and whole there: left alone (the scheduler has the run on n02). " + later in said, said
    finally:
        s.st.unlock()
    # The same for the run's own node, where the run has ended: the record of the run there is the word, also in the place of
    # what the state says its files there were made with. (Here a state in which the run was started on its node at its
    # job file's endpoint, over files made at another: its worker refused that every time, and the run failed.)
    d = T.scratch("fleet_rec_held_own")
    nf = made_up(d, ["n01"], limit)
    m = Machines(dict(n01=62))
    m.holds("n01", "broke", targets=53, sessions=20, scored=5, units=7, endpoint_env=at_global)
    with m:
        s = a_scheduler(d, nf)
        try:
            s.add([fable("broke", env=us)])
            s.new_part("broke", s.runs["broke"]["spec"])
            s.runs["broke"].update(parts=["broke"], status="failed")
            s.parts["broke"].update(status="failed", node="n01", sessions=53, env=dict(us), made={"n01": dict(us)}, progress=dict(sessions=20),
                                    why="its worker on n01 was gone 3 times before the run finished")
            s.save()
        finally:
            s.st.unlock()
        s = a_scheduler(d, nf)                                                                                  # another scheduler takes the state: n01 says what it holds
        try:
            s.round()
            assert s.parts["broke"]["status"] == "failed" and s.parts["broke"]["made"] == {"n01": at_global}, s.parts["broke"]
            assert s.requeue(["broke"]) == ["broke"]
            s.round()
        finally:
            s.st.unlock()
    assert m.started == [("n01", "broke", at_global)] and s.parts["broke"]["starts"][-1]["why"] == "it continues there", (m.started, s.parts["broke"])
    assert "a run that it has on one node and finds on another too stays where it is, and the record says that the other node holds it" in F.flat(F.manual("Stopped and started again"))


def test_the_record_of_a_run_is_the_word_also_on_the_node_it_is_under_way_on():
    """A run is under way on a node at another endpoint than its files there were made at: the scheduler that wrote the
    state had started it so, and its worker refuses that every time. The node says the record in every round. Passed
    over for as long as the run was under way there, the wrong endpoint stayed for that node: the worker that was gone
    was started again at it, refused, and the run failed; and put back under the same scheduler it was started wrong
    again. The record is the word in the round that reads it: a fleet starts no worker at another endpoint than the
    files of its run were made at, so the starts that follow are at the endpoint of the files, the first of them too."""
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    us, at_global = {"GOOGLE_CLOUD_LOCATION": "us"}, {"GOOGLE_CLOUD_LOCATION": "global"}
    d = T.scratch("fleet_rec_held_under_way")
    nf = made_up(d, ["n01"], limit)
    m = Machines(dict(n01=62))
    m.holds("n01", "broke", targets=53, sessions=20, scored=5, units=7, endpoint_env=at_global)             # its files there: made at global
    said = []
    with m:
        s = a_scheduler(d, nf)
        try:
            s.add([fable("broke", env=us)])
            s.new_part("broke", s.runs["broke"]["spec"])
            s.runs["broke"].update(parts=["broke"], status="running")
            s.parts["broke"].update(status="running", node="n01", sessions=53, env=dict(us), made={"n01": dict(us)}, last_start=0, progress=dict(sessions=20))
            s.save()
        finally:
            s.st.unlock()
        s = a_scheduler(d, nf, said)                                                                        # another scheduler takes the state, the run still "under way"
        try:
            s.round()                                                                                       # its worker is gone (it refused the endpoint); the node says the record
            p = s.parts["broke"]
            assert m.started == [("n01", "broke", at_global)] and p["starts"][-1]["why"] == "its worker was gone", (m.started, p["starts"])      # started again where its files were made
            assert p["env"] == at_global and p["limits"] == [["fable", "GOOGLE_CLOUD_LOCATION=global"]] and p["made"] == {"n01": at_global}, (p["env"], p["limits"], p["made"])
            assert {ep: v["now"] for ep, v in s.data["limits"]["fable"].items()} == {"GOOGLE_CLOUD_LOCATION=global": 53}, s.data["limits"]      # ... and counted there
            assert any(x.startswith("broke was made at GOOGLE_CLOUD_LOCATION=global on n01, and the scheduler had it under way there at GOOGLE_CLOUD_LOCATION=us") for x in said), said
            for _ in range(6):                                                                              # (a worker that is gone every time, whatever it is given)
                m.runs["n01"]["broke"].update(alive=False, endpoint_env=at_global)
                s.round()
                if p["status"] == "failed":
                    break
            assert p["status"] == "failed" and m.started == [("n01", "broke", at_global)] * 2, (p, m.started)
            assert s.requeue(["broke"]) == ["broke"]
            s.round()
        finally:
            s.st.unlock()
    assert m.started[2:] == [("n01", "broke", at_global)] and s.parts["broke"]["starts"][-1]["why"] == "it continues there", (m.started, s.parts["broke"]["made"])
    # What is kept for that node (`made`: what the run is given there when it comes back) follows the record too, where the
    # run's own settings are right and only that word of the state is another's.
    d = T.scratch("fleet_rec_held_under_way_kept")
    nf = made_up(d, ["n01"], limit)
    m = Machines(dict(n01=62))
    m.holds("n01", "broke", alive=True, targets=53, sessions=53, at_a_time=53, scored=5, units=7, endpoint_env=at_global)
    with m:
        s = a_scheduler(d, nf)
        try:
            s.add([fable("broke", env=us)])
            s.new_part("broke", s.runs["broke"]["spec"])
            s.runs["broke"].update(parts=["broke"], status="running")
            s.parts["broke"].update(status="running", node="n01", sessions=53, env=dict(at_global), made={"n01": dict(us)}, last_start=0, progress=dict(sessions=20))
            s.round()
            assert s.parts["broke"]["made"] == {"n01": at_global} and s.parts["broke"]["env"] == at_global and m.started == [], (s.parts["broke"]["made"], m.started)
        finally:
            s.st.unlock()


def test_a_run_that_is_put_back_without_a_node_of_its_own_is_looked_for_on_every_node_first():
    """A run that was taken out of the queue before the nodes had answered did not wait when they said what they hold, and
    nothing was known of its files. Put back later, it went to the node that holds them as to any other, with its job
    file's endpoint, and its worker refused it. What is put back without a node of its own is looked for first: every
    node says once more everything it holds. A run that goes back to its own node needs no such answer."""
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    us = {"GOOGLE_CLOUD_LOCATION": "us"}
    for made in ({"GOOGLE_CLOUD_LOCATION": "global"}, {}):
        d = T.scratch("fleet_rec_back_unknown")
        nf = made_up(d, ["n01"], limit)
        m, said = Machines(dict(n01=62)), []
        m.holds("n01", "broke", targets=53, sessions=20, scored=5, units=7, endpoint_env=made)
        everything = []                                                                                         # the questions for everything a node holds

        def noting(node, script, limit=None, ask=m.ask, everything=everything):
            words = shlex.split(script.splitlines()[-1])
            if "node-status" in words and "--all" in words:
                everything.append(node["name"])
            return ask(node, script, limit)
        m.ask = noting
        s = a_scheduler(d, nf, said)
        try:
            with m:
                s.add([fable("broke", env=us, n_concurrent=4), fable("other", env=us, n_concurrent=4)])
                s.stop(["broke"])                                                                               # before any node was asked
                s.round()
                s.round()
                assert m.started == [("n01", "other", us)] and everything == ["n01"], (m.started, everything)
                assert s.requeue(["broke"]) == ["broke"]
                s.round()
                assert m.started[1:] == [("n01", "broke", made)] and everything == ["n01", "n01"], (made, m.started, everything)
                assert "broke broke off on n01 earlier: it is sent there again first, where it continues" in said and s.parts["broke"]["starts"][-1]["why"] == "it continues there", said
                s.stop(["other"])                                                                               # a run with a node of its own, stopped and put back: it waits for
                assert s.requeue(["other"]) == ["other"] and s.parts["other"]["prefer"] == "n01"               # that node, and no node is asked for everything again
                s.round()
            assert m.started[2:] == [("n01", "other", us)] and everything == ["n01", "n01"], (m.started, everything)
        finally:
            s.st.unlock()
    # The same for a run that waited as a part when it was taken out of the queue, and whose node gave its first answer only
    # then. What the node holds is kept, and said; put back, the run is looked for, found broken off there, and waits for
    # that node as any run does that a scheduler finds so.
    d = T.scratch("fleet_rec_back_unplaced")
    nf = made_up(d, ["n01", "n02"], limit)
    m, said = Machines(dict(n01=62, n02=62)), []
    m.holds("n01", "broke", targets=53, sessions=20, scored=5, units=7, endpoint_env={"GOOGLE_CLOUD_LOCATION": "global"})
    m.holds("n02", "other", alive=True, at_a_time=62)                                                           # (a run of no plan has every core of n02: the run waits)
    m.silent.add("n01")
    s = a_scheduler(d, nf, said)
    try:
        with m:
            s.add([fable("broke", env=us)])
            s.round()
            assert s.parts["broke"]["status"] == "queued" and m.started == [], (s.parts["broke"], m.started)
            s.stop(["broke"])
            m.silent.clear()                                                                                    # n01 answers, for the first time: the run does not wait
            s.data["nodes"]["n01"]["ask_again"] = 0
            s.round()
            assert ("broke is on n01, from an earlier start: left alone (the scheduler has the run on no node). If the run goes to n01 later, it continues those files, at the endpoint "
                    "they were made at") in said and s.parts["broke"]["made"] == {"n01": {"GOOGLE_CLOUD_LOCATION": "global"}}, (said, s.parts["broke"])
            assert s.requeue(["broke"]) == ["broke"]
            s.round()
        p = s.parts["broke"]
        assert m.started == [("n01", "broke", {"GOOGLE_CLOUD_LOCATION": "global"})] and p["prefer"] == "n01" and p["holds"] == 20, (m.started, p)
        assert "broke broke off on n01 earlier: it is sent there again first, where it continues" in said, said
    finally:
        s.st.unlock()
    assert "One that the scheduler had on no node (it was taken out of the queue before it was started) is looked for on every node first" in F.flat(F.manual("The commands"))


def test_what_a_start_whose_answer_was_lost_gave_its_worker_is_kept_by_node_too():
    """A start whose answer is lost and whose worker is then seen alive made files on its node like any other: what they
    were made with is kept by the node's name. Not kept, a run that began before its limit had endpoints, went to a
    second node, and came back was given the second node's endpoint over files made at none."""
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\n'
    endpoints = limit + 'endpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    d = T.scratch("fleet_rec_lost_answer_made")
    nf = made_up(d, {"n1": "", "n2": "ready = false"}, limit)
    m = Machines(dict(n1=62, n2=62))
    ask, lost = m.ask, []

    def answer_lost(node, script, limit=None):
        a = ask(node, script, limit)
        if "nohup setsid" in script and not lost:                                                               # the first start arrives, and its answer does not
            lost.append(script)
            return remote.Answer(None, None, "", "no answer within 60 s")
        return a
    m.ask = answer_lost
    s = a_scheduler(d, nf)
    try:
        with m:
            s.add([fable("r", n_concurrent=4)])
            s.round()
            assert s.parts["r"]["status"] == "starting" and "made" not in s.parts["r"], s.parts["r"]
            s.round()
            assert s.parts["r"]["status"] == "running" and s.parts["r"].get("made") == {"n1": {}} and m.started == [("n1", "r", {})], (s.parts["r"], m.started)
            m.silent.add("n1")
            made_up(d, {"n1": "ready = false", "n2": ""}, endpoints)                                            # its limit has endpoints now; n1 is set aside and silent
            s.round()
            assert s.requeue(["r"]) == ["r"]
            for _ in range(3):
                if len(m.started) == 1:
                    s.round()
            assert m.started[1:] == [("n2", "r", {"GOOGLE_CLOUD_LOCATION": "global"})], m.started               # from nothing on n2, at the endpoint the limit gives it
            m.silent.clear()
            m.silent.add("n2")
            m.runs["n1"]["r"]["alive"] = False
            made_up(d, {"n1": "", "n2": "ready = false"}, endpoints)                                            # n2 is given up, n1 takes runs again
            for known in s.data["nodes"].values():
                known["ask_again"] = 0
            s.round()
            assert s.requeue(["r"]) == ["r"]
            for _ in range(3):
                if len(m.started) == 2:
                    s.round()
        assert m.started[2:] == [("n1", "r", {})] and s.parts["r"]["limits"] == [["fable", ""]], (m.started, s.parts["r"])      # back on n1: at none, as its files there were made
    finally:
        s.st.unlock()


def test_a_worker_found_before_it_has_written_its_record_is_counted_at_its_endpoint_when_the_record_is_there():
    """A scheduler without its state finds a worker in its first seconds: alive, and without the run's record, which names
    the endpoint. It is taken as under way, and counted at no endpoint. When the record is there, the next round takes
    the endpoint from it: left at none, the run was never counted where its sessions are, and a restart of it was given
    no endpoint, which its worker refuses."""
    d = T.scratch("fleet_rec_early")
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 53\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    nf = made_up(d, ["n01", "n02", "n03"], limit)
    m = Machines(dict(n01=62, n02=62, n03=62))
    m.runs["n01"]["early"] = dict(exists=False, summary=False, alive=True, at_a_time=53)                         # what a node says of a worker that has written nothing yet
    s = a_scheduler(d, nf)
    try:
        with m:
            s.add([fable("early")])
            s.round()
            part = s.parts["early"]
            assert part["status"] == "running" and part["node"] == "n01" and part["env"] == {} and part["limits"] == [["fable", ""]], part
            m.holds("n01", "early", alive=True, targets=53, sessions=53, at_a_time=53, endpoint_env={"GOOGLE_CLOUD_LOCATION": "global"})      # its record is there now
            s.round()
            assert part["env"] == {"GOOGLE_CLOUD_LOCATION": "global"} and part["limits"] == [["fable", "GOOGLE_CLOUD_LOCATION=global"]], part
            s.add([fable("next")])                                                                              # the run that comes next goes to the endpoint that has room
            s.round()
        assert m.started == [("n02", "next", {"GOOGLE_CLOUD_LOCATION": "us"})], m.started
        assert {ep: v["now"] for ep, v in s.data["limits"]["fable"].items() if v["now"]} == {"GOOGLE_CLOUD_LOCATION=global": 53, "GOOGLE_CLOUD_LOCATION=us": 53}, s.data["limits"]
    finally:
        s.st.unlock()


def test_a_worker_found_before_it_has_written_its_record_and_stopped_goes_back_at_the_endpoint_of_its_record():
    """The test above, and the run is stopped (`dfb fleet stop RUN`) before a round has seen the record its worker wrote.
    A part that is not under way was asked about no more: put back, it went to its node at no endpoint while its record
    named one, its worker refused that start (another test), and the run failed. The node is asked about such a part
    while it waits to go back there, and it goes back at the endpoint of its record."""
    d = T.scratch("fleet_rec_early_stopped")
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 53\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    nf = made_up(d, ["n01", "n02"], limit)
    m = Machines(dict(n01=62, n02=62))
    m.runs["n01"]["early"] = dict(exists=False, summary=False, alive=True, at_a_time=53)                         # a worker in its first seconds
    s = a_scheduler(d, nf)
    try:
        with m:
            s.add([fable("early")])
            s.round()
            part = s.parts["early"]
            assert (part["status"], part["node"], part["env"], part.get("endpoint_unknown")) == ("running", "n01", {}, True), part
            s.stop(["early"])
            m.holds("n01", "early", targets=53, sessions=53, scored=3, units=4, endpoint_env={"GOOGLE_CLOUD_LOCATION": "us"})        # what its worker wrote before it ended
            s.round()
            assert part["status"] == "stopped" and s.requeue(["early"]) == ["early"], part
            s.round()
        assert m.started == [("n01", "early", {"GOOGLE_CLOUD_LOCATION": "us"})], m.started
        assert part["limits"] == [["fable", "GOOGLE_CLOUD_LOCATION=us"]] and "endpoint_unknown" not in part, part
    finally:
        s.st.unlock()


def test_a_worker_that_has_not_written_its_record_yet_is_among_what_a_node_holds():
    """A scheduler without its state asks every node for everything it holds (`dfb node-status --all`). A worker in its
    first seconds has written no record yet (it plans, asks its agent program for its version, looks for its
    credentials); it holds its lock from its first moment. Listed by their records alone, the runs of a node did not
    include it: the scheduler did not find it (the test above shows what it does when it does), and started the same
    run on another node, every session of it a second time."""
    import fcntl
    d = T.scratch("fleet_rec_first_seconds")
    runs = os.path.join(d, "runs")
    locks = dict(early=remote.LOCK, by_hand="run.lock", idle=remote.LOCK)                                       # the fleet's worker holds the first, every `dfb run` the second
    held = []
    try:
        for name, lock in locks.items():
            held.append(os.open(F.write(os.path.join(runs, name, lock), ""), os.O_RDWR))
            if name != "idle":                                                                                  # (`idle`: the lock file a worker left that is gone, and no record)
                fcntl.flock(held[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
        F.write(os.path.join(runs, "made", "run.json"), "{}")
        r = T.dfb("node-status", "--json", "--all", "-o", runs)
        assert r.returncode == 0, r.stdout + r.stderr
        said = json.loads(r.stdout.splitlines()[-1])["runs"]
        assert sorted(said) == ["by_hand", "early", "made"], said
        assert all(said[n]["exists"] is False and said[n]["alive"] is True for n in ("early", "by_hand")) and said["made"]["exists"] is True, said
        r = T.dfb("node-status", "--all", "-o", runs)                                                           # and for a person who looks
        assert r.returncode == 0 and "early: a worker is at work on it, and has written no record yet" in r.stdout and "idle" not in r.stdout, r.stdout + r.stderr
    finally:
        for fd in held:
            os.close(fd)


def test_a_run_made_before_its_limit_had_endpoints_goes_on_at_none():
    """A run is made under a limit that has no endpoints. Then the limit is given endpoints in the nodes file (a second
    place for the same models, while runs are under way), and the run is stopped and put back. Its files were made at
    no endpoint. Given one of the new ones, its worker refused to continue it (another endpoint than the run was begun
    at) at every start, and the run failed; nor could it be put back, for the endpoint it had been given stayed with
    it. It goes on at none, and is counted apart from the endpoints."""
    lim = dict(name="places", agent="claude-*", max_sessions=60, endpoints=[{"LOC": "a"}, {"LOC": "b"}])
    back = dict(F._part("r", 53), prefer="x", holds=True, env={})
    d, w = place.place([back], [F._node("x", 62), F._node("y", 62)], [lim], [])
    assert [(x["node"], x["env"], x["limits"]) for x in d] == [("x", {}, [["places", ""]])] and not w, (d, w)   # no endpoint is chosen for it now
    d, w = place.place([back, F._part("n", 53)], [F._node("x", 62), F._node("y", 62)], [lim], [])
    assert [(x["part"], x["env"]) for x in d] == [("r", {}), ("n", {"LOC": "a"})], d                            # (a run that begins is given one, as before)
    under_way = [dict(spec=back["spec"], sessions=53, env={})]                                                  # counted apart: at none, with the limit's number for itself
    assert place.used([lim], under_way) == {"places": {"": 53}}
    d, w = place.place([dict(back, name="r2")], [F._node("x", 62)], [lim], under_way)
    assert not d and w["r2"] == "limit places: 53 of 60 sessions are under way, the run takes 53 at a time", w
    d, w = place.place([dict(back, prefer=None)], [F._node("x", 62)], [lim], [])                                # its node is out of the file, or set aside: elsewhere it begins from nothing, at an endpoint
    assert [x["env"] for x in d] == [{"LOC": "a"}], d
    F.needs_node()                                                                                              # and with a worker, which is what refused
    d = T.scratch("fleet_rec_endpoints_added")
    try:
        lim = '\n[[limits]]\nname = "places"\nagent = "slow*"\nmax_sessions = 2\n'
        nf = F.nodes_file(d, n=1, more=lim)
        jf = F.madeup_jobs(d, "slow:2", '[[runs]]\nname = "r"\ntargets = ["M1", "M2", "M3"]\nn_concurrent = 1\n')
        p = F.fleet(d, "run", "-c", jf, "--nodes", nf, wait=False)
        there = os.path.join(d, "n1", "runs", "r")
        F.until(lambda: len(scored(there)) >= 1, why="the first target of r scored")
        assert F.fleet(d, "stop", "r").returncode == 0 and F.ended(p) == 0
        before, made = scored(there), T.read_json(os.path.join(there, "run.json"))["endpoint_env"]
        assert before and len(before) < 3 and "DFB_TEST_PLACE" not in made and F.state(d)["parts"]["r"]["env"] == {}, (before, made)
        F.nodes_file(d, n=1, more=lim + 'endpoints = [{DFB_TEST_PLACE = "a"}, {DFB_TEST_PLACE = "b"}]\n')       # the limit gains endpoints
        assert F.fleet(d, "requeue", "r").returncode == 0
        r = F.fleet(d, "run", "--nodes", nf)
        assert r.returncode == 0 and "1 of 1 runs done" in r.stdout and "FAILED" not in r.stdout and "DFB_TEST_PLACE" not in r.stdout, r.stdout + r.stderr
        part = F.state(d)["parts"]["r"]
        assert part["env"] == {} and part["limits"] == [["places", ""]] and part["restarts"] == 0 and [x["why"] for x in part["starts"]] == ["first start", "it continues there"], part
        assert T.read_json(os.path.join(there, "run.json"))["endpoint_env"] == made                             # one endpoint for the whole of the run: none
        again = {t for s, t in T.read_json(os.path.join(there, "targets.json")).items() if os.path.exists(os.path.join(there, "sessions", s + ".trace.attempt1"))}
        assert not (again & before) and len(T.read_jsonl(os.path.join(d, "home", "r", "units.jsonl"))) == 4, (again, before)      # what was scored was not folded again
    finally:
        F.clean(d)


# ------------------------------------------------------------------------------------------------ back to the node that holds what was scored
def test_a_run_that_is_put_back_waits_for_the_node_that_holds_what_it_scored():
    """A run is stopped with targets scored; another run takes its node; then it is put back. It waits for that node,
    though the other node is free, and continues there: nothing of it is made on the other node, and what it had scored
    is not folded again."""
    F.needs_node()
    d = T.scratch("fleet_rec_waits")
    try:
        nf = F.nodes_file(d, n=2)                                                                               # n1 has two session cores, n2 one
        ds, slow, filler = T.dataset(d), T.agent(d, "slow:2"), T.agent(d, "slow:7", "filler")
        head = f'[defaults]\nmodel = "none"\ndataset = "{ds}"\nsetting = "closed-book"\nevaluator = "none"\nminutes = 1\nstart_gap = 0\nn_concurrent = 1\n\n'
        run_r = f'[[runs]]\nname = "r"\nagent = "{slow}"\ntargets = ["M1", "M2", "M3", "M4"]\n\n'
        first = F.write(os.path.join(d, "first.toml"), head + run_r)
        both = F.write(os.path.join(d, "both.toml"), head + run_r + f'[[runs]]\nname = "f"\nagent = "{filler}"\ntargets = ["M5"]\n')
        p = F.fleet(d, "run", "-c", first, "--nodes", nf, wait=False)
        F.until(lambda: F.state(d).get("parts", {}).get("r", {}).get("status") == "running", why="r under way")
        node = F.state(d)["parts"]["r"]["node"]
        other = "n1" if node == "n2" else "n2"
        there = os.path.join(d, node, "runs", "r")
        F.until(lambda: len(scored(there)) >= 2, why="two targets of r scored")
        assert F.fleet(d, "stop", "r").returncode == 0 and F.ended(p) == 0
        before = scored(there)
        p = F.fleet(d, "run", "-c", both, "--nodes", nf, wait=False, log="second.log")                          # another run comes into the plan, and takes the node that r was on
        F.until(lambda: F.state(d).get("parts", {}).get("f", {}).get("status") == "running", why="f under way")
        assert F.state(d)["parts"]["f"]["node"] == node, "the test needs the second run on the node of the first"
        assert F.fleet(d, "requeue", "r").returncode == 0
        waits = F.until(lambda: (F.state(d)["parts"]["r"].get("why") or "").startswith("it waits for") and F.state(d)["parts"]["r"]["why"], why="r waiting for its node")
        assert waits.startswith(f"it waits for {node}, which holds what an earlier start of it made: {node}: 0 of ") and F.state(d)["parts"]["r"]["status"] == "queued", waits
        assert f"r: it waits for {node}" in F.fleet(d, "status").stdout                                         # said where one looks for it
        assert F.ended(p) == 0
        st = F.state(d)
        part = st["parts"]["r"]
        assert st["runs"]["r"]["status"] == "done" and [(x["node"], x["why"]) for x in part["starts"]] == [(node, "first start"), (node, "it continues there")], part["starts"]
        assert not os.path.exists(os.path.join(d, other, "runs", "r")), "the run was begun again on the node that was free"
        again = {t for s, t in T.read_json(os.path.join(there, "targets.json")).items() if os.path.exists(os.path.join(there, "sessions", s + ".trace.attempt1"))}
        assert not (again & before) and len(T.read_jsonl(os.path.join(d, "home", "r", "units.jsonl"))) == 5, (again, before)
        assert [e["text"] for e in F.events(d) if e["event"] == "waits"] == [f"r: {waits}"] and "elsewhere" not in [e["event"] for e in F.events(d)]
    finally:
        F.clean(d)


def test_a_run_on_a_node_that_is_gone_for_good_is_given_up_there_and_goes_elsewhere():
    """A machine is deleted while a run is on it: it never answers again, so its run is never judged, and a stop is never
    confirmed. Put back, the run stays where it is for as long as the nodes file says that the node takes runs. With the
    node out of the file, or set aside there, it is given up on that node and goes to another, and what was left behind
    is said."""
    for change, why in ((lambda names: {n: "" for n in names if n != "n1"}, "it is not in the nodes file any more"),
                        (lambda names: {n: "ready = false" if n == "n1" else "" for n in names}, "it is set aside in the nodes file (ready = false) and gives no answer")):
        d = T.scratch("fleet_rec_gone")
        nf = made_up(d, ["n1", "n2"])
        m, said = Machines(dict(n1=62, n2=62)), []
        s = a_scheduler(d, nf, said)
        try:
            with m:
                s.add([fable("r")])
                s.round()
                assert m.started == [("n1", "r", {})] and s.parts["r"]["status"] == "running", (m.started, s.parts)
                s.round()
                assert s.parts["r"]["progress"]["sessions"] == 53                                               # its sessions are under way there
                m.silent.add("n1")                                                                              # the machine is gone
                s.round()
                assert s.parts["r"]["status"] == "running" and s.data["nodes"]["n1"]["silent"] == 1             # no answer is not "the run is gone"
                s.stop(["r"])
                assert s.parts["r"]["status"] == "stopping" and s.runs["r"]["status"] == "stopped"
                del said[:]
                assert s.requeue(["r"]) == [] and s.parts["r"]["status"] == "stopping" and s.runs["r"]["status"] == "stopped"
                assert len(said) == 1 and said[0].startswith("r: NOT put back (r is stopping on n1)") and "take it out of the nodes file, or set `ready = false` there" in said[0], said
                made_up(d, change(["n1", "n2"]))                                                                # whoever runs the fleet says that the machine is gone
                s.reload()
                del said[:]
                assert s.requeue(["r"]) == ["r"] and s.parts["r"]["status"] == "queued" and (s.parts["r"]["prefer"], s.parts["r"]["holds"]) == ("n1", 53) and s.runs["r"]["status"] == "queued"
                assert said == [f"r: given up on n1: {why}. If that machine still runs, its worker goes on there: end it by hand (`dfb node-stop r` on the machine)", "put back: r"], said
                assert s.requeue(["other"]) == [] and s.parts["r"]["status"] == "queued"                        # (a name that is none of its runs changes nothing)
                s.round()
            assert m.started[-1] == ("n2", "r", {}) and s.parts["r"]["node"] == "n2" and s.parts["r"]["status"] == "running", (m.started, s.parts["r"])
            assert [x["why"] for x in s.parts["r"]["starts"]] == ["first start", "first start"]
            left = [e for e in T.read_jsonl(s.st.path("events.jsonl")) if e["event"] == "elsewhere"]
            assert len(left) == 1 and left[0]["left_on"] == "n1" and left[0]["node"] == "n2" and "On n2 it starts from nothing" in left[0]["text"] and "what is on n1 stays there" in left[0]["text"], left
            # the same for a run that had finished on such a node and was not yet fetched: it cannot come home, and is made again
            s.parts["r"].update(status="finished", node="n1", finished="2020-01-01T00:00:00Z")
            assert s.requeue(["r"]) == ["r"] and s.parts["r"]["status"] == "queued" and "finished" not in s.parts["r"] and s.parts["r"]["prefer"] == "n1", s.parts["r"]
        finally:
            s.st.unlock()


def test_a_run_that_finished_on_a_node_that_is_set_aside_and_gone_can_be_given_up_there():
    """A node is set aside (`ready = false`) while its last run is under way; the run finishes there, and the machine is
    deleted before the run was fetched. The manual's way out is `requeue`, which gives a run up on a node that is set
    aside and gives no answer. A node that is set aside was asked only while a run was under way on it: with a finished
    run left there it was not asked any more, never counted as silent, and whatever was put back, the run stayed
    "finished" on a machine that was gone."""
    d = T.scratch("fleet_rec_set_aside")
    nf = made_up(d, ["n1", "n2"])
    m, said = Machines(dict(n1=62, n2=62)), []
    s = a_scheduler(d, nf, said)
    try:
        with m:
            s.add([fable("r")])
            s.round()
            assert m.started == [("n1", "r", {})], m.started
            made_up(d, {"n1": "ready = false", "n2": ""})                                                       # n1 is set aside while r runs there ...
            s.round()
            m.holds("n1", "r", summary=True, units=s.parts["r"]["units"], sessions=53, with_model=53)           # ... r finishes there ...
            taken_in(s, "r")
            assert s.parts["r"]["status"] == "finished" and s.parts["r"]["node"] == "n1" and not s.data["nodes"]["n1"].get("silent"), s.parts["r"]
            m.silent.add("n1")                                                                                  # ... and the machine is deleted before r could be fetched
            for _ in range(2):
                taken_in(s, "r")
            assert s.parts["r"]["status"] == "finished" and s.data["nodes"]["n1"]["silent"] >= 1, (s.parts["r"], s.data["nodes"]["n1"])
            del said[:]
            assert s.requeue(["r"]) == ["r"] and s.parts["r"]["status"] == "queued", (said, s.parts["r"])
            assert said[0] == ("r: given up on n1: it is set aside in the nodes file (ready = false) and gives no answer. If that machine still runs, its worker goes on there: "
                               "end it by hand (`dfb node-stop r` on the machine)"), said
            s.round()
        assert m.started[-1] == ("n2", "r", {}) and s.parts["r"]["node"] == "n2" and s.parts["r"]["status"] == "running", (m.started, s.parts["r"])
    finally:
        s.st.unlock()


def test_a_scheduler_without_its_state_finds_what_a_node_that_is_set_aside_holds():
    """A node is set aside (`ready = false`: no further run, and what is on it is still watched and brought home) while a
    run is under way on it. Then the scheduler's state is lost, or another `--state` is given. A node that is set aside
    was asked only for the parts the state knew to be there, so a scheduler without its state never asked it: it did
    not find the run, and started the same run on another node, every session a second time and both at once. A state
    that has never heard a node asks it once, whatever the nodes file says of it; one that gives no answer is not asked
    again by that scheduler."""
    d = T.scratch("fleet_rec_set_aside_lost")
    nf = made_up(d, {"n1": "ready = false", "n2": "", "n3": "ready = false"})
    m, said = Machines(dict(n1=62, n2=62, n3=62)), []
    m.holds("n1", "r", alive=True, targets=53, sessions=53, at_a_time=53, endpoint_env={})
    m.silent.add("n3")                                                                                          # a machine that was set aside because it is gone
    asked, ask = [], m.ask
    m.ask = lambda node, script, limit=None: asked.append(node["name"]) or ask(node, script, limit)
    s = a_scheduler(d, nf, said)
    try:
        with m:
            s.add([fable("r"), fable("q")])
            for _ in range(3):
                s.round()
        assert m.started == [("n2", "q", {})] and (s.parts["r"]["status"], s.parts["r"]["node"]) == ("running", "n1"), (m.started, s.parts["r"])
        assert "r is on n1 already (its worker is alive): taken from there" in said, said
        assert asked.count("n3") == 1 and s.data["nodes"]["n3"]["silent"] == 1 and asked.count("n1") >= 3, asked     # n1 holds a part of the plan now: asked in every round
    finally:
        s.st.unlock()


def test_a_node_that_is_set_aside_and_never_answers_is_asked_three_times_at_most():
    """The test above, with a scheduler started again and again on one state (`dfb fleet run --once` from a timer). The
    node that was set aside because it is gone was asked by each of them whenever its pause was over (ten minutes at
    most), and each such round waited for its time limit, for as long as the node was in the nodes file. A state that
    has never heard a node that is set aside asks it three times at most while it gives no answer (decide() waits as
    long for a node that has never answered)."""
    d = T.scratch("fleet_rec_set_aside_silent")
    nf = made_up(d, {"n1": "", "gone": "ready = false"})
    m = Machines(dict(n1=62, gone=62))
    m.silent.add("gone")
    asked, ask = [], m.ask
    m.ask = lambda node, script, limit=None: asked.append(node["name"]) or ask(node, script, limit)
    with m:
        for k in range(6):                                                                                      # six schedulers, one after the other, each its own process
            s = a_scheduler(d, nf)
            try:
                if not k:
                    s.add([fable("r")])
                s.data["nodes"].setdefault("gone", {})["ask_again"] = 0                                          # (its pause is over each time)
                s.round()
            finally:
                s.st.unlock()
    assert asked.count("gone") == 3 and s.data["nodes"]["gone"]["silent"] == 3 and asked.count("n1") >= 6, asked


def test_a_run_that_goes_back_to_its_node_takes_what_that_node_has():
    """A run asked for more sessions at a time than its node has, and took what the node has. It is stopped; a larger node
    joins the fleet; the run is put back. It waits for the node that holds what it made, and there it takes what that
    node has, as before. Counted by the largest node there is by then, it asked for more than its own node has, and
    waited for ever for a node that was empty."""
    part = dict(F._part("r", 53, n_concurrent=53), prefer="x", holds=True, largest=62)
    got, waits = place.place([part], [F._node("x", 30), F._node("y", 62)], [], [])
    assert [(x["node"], x["sessions"]) for x in got] == [("x", 30)] and not waits, (got, waits)
    got, waits = place.place([part], [F._node("x", 30, free=12), F._node("y", 62)], [], [])                     # it waits for all the node has, not for a part of it
    assert not got and waits["r"] == "it waits for x, which holds what an earlier start of it made: x: 12 of 30 session cores free, the run takes 30 at a time", waits
    got, waits = place.place([dict(part, prefer=None)], [F._node("x", 30), F._node("y", 62)], [], [])           # (a run without files anywhere goes where it gets what it asks for)
    assert [(x["node"], x["sessions"]) for x in got] == [("y", 53)], got
    d = T.scratch("fleet_rec_own_node")                                                                         # the scheduler, the whole way, with made-up machines
    nf = made_up(d, ["n1"])
    m = Machines(dict(n1=30, n2=62))
    s = a_scheduler(d, nf)
    try:
        with m:
            s.add([fable("r", n_concurrent=53)])
            s.round()
            s.round()
            assert m.started == [("n1", "r", {})] and s.parts["r"]["sessions"] == 30 and s.parts["r"]["progress"]["sessions"] == 30, (m.started, s.parts["r"])
            s.stop(["r"])
            made_up(d, ["n1", "n2"])                                                                            # a larger node joins
            s.round()
            assert s.requeue(["r"]) == ["r"]
            for _ in range(3):
                s.round()
        assert m.started == [("n1", "r", {}), ("n1", "r", {})] and s.parts["r"]["status"] == "running" and (s.parts["r"]["node"], s.parts["r"]["sessions"]) == ("n1", 30), (m.started, s.parts["r"])
    finally:
        s.st.unlock()


# ------------------------------------------------------------------------------------------------ home
def test_a_run_that_came_home_under_a_scheduler_that_then_ended_is_home():
    """A run comes home, and is removed on its node, in a thread; the state says "home" when the next round has taken that
    in. A scheduler that ends in between leaves the part "finished". The next one finds the run whole at home and takes
    it as home: it does not ask the node to pack a run that is no longer there, and does not fetch a second copy."""
    F.needs_node()
    for remove in (True, False):
        d = T.scratch("fleet_rec_came_home")
        try:
            nf = F.nodes_file(d, n=1, node=f"remove_after_collect = {'true' if remove else 'false'}")
            jf = F.madeup_jobs(d, "model", '[[runs]]\nname = "r"\ntargets = ["M1", "M2"]\n')
            home = os.path.join(d, "home")
            st = State(os.path.join(home, ".fleet"))
            st.lock()
            try:
                s = scheduler.Scheduler(st, nf, home, say=lambda text: None)
                s.add(fleet_cli.read_jobs(jf))
                F.until(lambda: s.round() or s.collecting, 120, 0.3, why="the run finished and sent for")
                for t in list(s.collecting.values()):
                    t.join(120)
                name, res = s.arrived.queue[0]                                                                  # the run is home (and removed there); the scheduler never takes that in
                assert name == "r" and res["ok"] and res["removed"] is remove and os.path.isdir(os.path.join(d, "n1", "runs", "r")) is not remove, res
            finally:
                remote.end_all()
                st.unlock()                                                                                     # here it ends
            assert F.state(d)["parts"]["r"]["status"] == "finished" and collect.verify(os.path.join(home, "r"), scheduler.expected(F.state(d)["parts"]["r"]["spec"]))[0]
            r = F.fleet(d, "run", "--nodes", nf)
            assert r.returncode == 0 and "1 of 1 runs done" in r.stdout and "r: whole at home already (3 units): not fetched from n1 again" in r.stdout, r.stdout + r.stderr
            part = F.state(d)["parts"]["r"]
            assert part["status"] == "home" and part["collected"]["mode"] == "found at home" and F.state(d)["runs"]["r"]["status"] == "done", part
            assert not os.path.exists(os.path.join(home, ".fleet", "aside")) and os.path.isfile(os.path.join(home, "r", "fleet.json"))      # no second copy, nothing put aside
            if not remove:                                                                                      # the node still has the run: a fuller copy can be sent for
                r = F.fleet(d, "collect", "--full", "r")
                part = F.state(d)["parts"]["r"]
                assert r.returncode == 0 and part["collected"]["mode"] == "full" and os.path.islink(os.path.join(home, "r", "sessions", "t000", "view")), (r.stdout + r.stderr, part)
        finally:
            F.clean(d)


def test_a_fuller_copy_of_a_run_that_is_home_is_never_a_reason_to_make_the_run_again():
    """`dfb fleet collect --full RUN` sends for the working directories of a run that is home without them: its part is
    to be fetched again, and its run is under way until the copy is there. That is right only while a node can give
    the copy. Sent for where no node can (a run that was whole at home when the state first saw it has none; a node may
    have left the nodes file since its runs came home), the part waited on nothing, and the run that was done did not
    end again; and the way out the manual names for a node that is gone, `requeue`, gave the run up there like one
    that had never come home: all of it was made a second time on another node."""
    d = T.scratch("fleet_rec_fuller")
    for case in ("no node", "left before", "leaves after", "set aside and silent", "silent"):
        dd = os.path.join(d, case.replace(" ", "_"))
        nf = made_up(dd, ["n1", "n2"])
        m, said = Machines(dict(n1=62, n2=62)), []
        if case == "no node":
            m.silent.update(("n1", "n2"))                                                                       # (no node has answered when the run is added: it has no part yet)
        s = a_scheduler(dd, nf, said)
        try:
            with m:
                s.add([fable("r")])
                s.round()
                whole_at_home(dd, s, "r")
                if case == "no node":                                                                           # whole at home when its part is made: found at home, on no node
                    m.silent.clear()
                    for known in s.data["nodes"].values():
                        known["ask_again"] = 0
                    s.round()
                    s.round()                                                                                   # (the part is made at the end of a round, and its run is put together in the next)
                    assert s.parts["r"]["node"] is None and s.parts["r"]["collected"]["mode"] == "found at home", s.parts["r"]
                else:                                                                                           # made on n1, home as a light copy, and still on its node
                    assert m.started == [("n1", "r", {})], m.started
                    m.holds("n1", "r", summary=True, units=s.parts["r"]["units"], sessions=53, with_model=53)
                    s.parts["r"].update(status="home", finished="2020-01-01T00:00:00Z",
                                        collected=dict(t="2020-01-01T00:00:00Z", mode="light", units=s.parts["r"]["units"], removed_from_node=False))
                    s.finish()
                was, started = dict(s.parts["r"]["collected"]), list(m.started)
                assert s.runs["r"]["status"] == "done", s.runs["r"]
                del said[:]
                if case == "left before":
                    made_up(dd, ["n2"])
                    s.reload()
                s.recollect(["r"], full=True)                                                                   # what `dfb fleet collect --full r` asks for
                if case == "no node":
                    assert said == ["r: there is no fuller copy to fetch: it was whole at home when this state first saw it, and no node of it is known. The copy at home stays as it is"], said
                elif case == "left before":
                    assert said == ["r: there is no fuller copy to fetch: n1, which made it, is not in the nodes file any more. The copy at home stays as it is"], said
                else:                                                                                           # there is a node to ask: the copy is sent for
                    assert s.parts["r"]["status"] == "finished" and s.parts["r"]["collect"]["was_home"] and s.runs["r"]["status"] == "running", s.parts["r"]
                    if case == "leaves after":
                        made_up(dd, ["n2"])                                                                     # (the round reads the file again)
                        taken_in(s, "r")
                        why = "n1 is not in the nodes file any more"
                    elif case == "set aside and silent":                                                        # a machine that is gone: the manual names `requeue`
                        made_up(dd, {"n1": "ready = false", "n2": ""})
                        m.silent.add("n1")
                        taken_in(s, "r")
                        assert s.parts["r"]["status"] == "finished" and s.requeue(["r"]) == [], (s.parts["r"], said)
                        why = "it is set aside in the nodes file (ready = false) and gives no answer"
                    else:                                                                                       # a node that keeps silent: given up after five tries, answered or not
                        m.silent.add("n1")
                        for k in range(5):
                            assert s.parts["r"]["status"] == "finished", (k, s.parts["r"])
                            taken_in(s, "r")
                        why = "packing on the node: no answer (no answer within 60 s)"
                    assert f"r: the full copy could not be fetched from n1 ({why}); the copy at home stays as it is" in said, said
                for _ in range(3):
                    s.round()
                p = s.parts["r"]
                assert p["status"] == "home" and p["collected"] == was and not p["collect"].get("was_home") and s.runs["r"]["status"] == "done" and s.idle(), (case, p, s.runs["r"])
                assert m.started == started and not [x for x in said if "given up" in x or "put back" in x], (case, m.started, said)      # the run was not made a second time
        finally:
            s.st.unlock()


def test_a_fuller_copy_that_is_asked_for_while_the_lighter_one_comes_home_is_sent_for_or_said_to_be_gone():
    """`dfb fleet collect --full RUN` for a run that is finished and on its way home marks its part: the copy that is sent
    for next is to be the full one. When the light copy that was under way arrived, the mark was dropped with it. It
    stands: the part is sent for again, with everything; and where the run is gone from its node by then (the request
    came after the node had removed it), that is said."""
    d = T.scratch("fleet_rec_fuller_in_flight")
    nf = made_up(d, ["n1"])
    for removed in (False, True):
        said = []
        s = a_scheduler(os.path.join(d, str(removed)), nf, said)
        try:
            with Machines(dict(n1=62)):                                                                         # (the copy that is sent for at the end asks the node: no answer of use, and none needed here)
                s.add([fable("r")])
                s.new_part("r", s.runs["r"]["spec"])
                s.runs["r"]["parts"] = ["r"]
                s.parts["r"].update(status="finished", node="n1", sessions=53)
                s.recollect(["r"], True)                                                                        # the request, taken up while the light copy is on its way
                assert s.parts["r"]["collect"]["full"] is True and s.parts["r"]["status"] == "finished"
                s.arrived.put(("r", dict(ok=True, mode="light", units=71, bytes=5_000_000, sha256="0" * 64, removed=removed)))
                s.collections()
                for t in list(s.collecting.values()):
                    t.join(30)
            p = s.parts["r"]
            assert p["collected"]["mode"] == "light" and p["collected"]["removed_from_node"] is removed, p
            if removed:
                assert p["status"] == "home" and said[-1] == "r: it was removed from n1 when it came home; there is no fuller copy to fetch", (p, said)
            else:                                                                                               # sent for again, as a run that is home and of which more is wanted
                assert (p["status"], p["collect"].get("full"), p["collect"].get("was_home")) == ("finished", True, True), p
        finally:
            s.st.unlock()
    # What a bring asks before it removes the run of a light copy on its node: is a fuller copy wanted by now, in any of the
    # ways it can be (the scheduler takes the same word when the copy has come)? By a request for the part, and by the
    # nodes file, which is read again in every round.
    s = a_scheduler(os.path.join(d, "asks"), nf)
    kept, given = collect.bring, []
    try:
        collect.bring = lambda *a: given.append(a) or dict(ok=False, answered=False, why="(nothing is brought in this test)")
        s.add([fable("r")])
        s.new_part("r", s.runs["r"]["spec"])
        s._bring("r", nodes.find(s.cfg, "n1"), scheduler.expected(s.parts["r"]["spec"]), False)
        wanted = given[0][-1]
        assert wanted() is False
        s.parts["r"]["collect"]["full"] = True
        assert wanted() is True
        s.parts["r"]["collect"]["full"] = False
        made_up(d, ["n1"], fleet='collect = "full"\n')
        s.reload()
        assert wanted() is True, "the nodes file says that runs come home with everything"
    finally:
        collect.bring = kept
        s.st.unlock()


def test_a_run_that_is_whole_at_home_is_home_whatever_was_asked_for_it_meanwhile():
    """A run comes home under a scheduler that ends before it takes that in: its part is left "finished", and the next
    scheduler finds the run whole at home. Two things that were asked for such a part meanwhile went wrong.
    `dfb fleet collect --full RUN`: the request stood, and was dropped without a word when the part was taken as home.
    It is sent for, as for any run that was found at home. And `dfb fleet requeue RUN` after its node was lost (the
    manual's way for a machine that is gone): the part was given up there like one that never came home, and the run
    was made a second time on another node, with the whole of it at home."""
    d = T.scratch("fleet_rec_home_meanwhile")

    def finished(dd, nf, said):
        """A scheduler whose run r has finished on n1 and is whole at home, which its state does not say yet."""
        s = a_scheduler(dd, nf, said)
        s.add([fable("r")])
        s.new_part("r", s.runs["r"]["spec"])
        s.runs["r"]["parts"] = ["r"]
        s.parts["r"].update(status="finished", node="n1", sessions=53, finished="2020-01-01T00:00:00Z")
        whole_at_home(dd, s, "r")
        return s
    said = []
    s = finished(os.path.join(d, "full"), made_up(os.path.join(d, "full"), ["n1"]), said)
    try:
        s.recollect(["r"], True)                                                                                # the request, taken up while the run was on its way home
        del said[:]
        s.collections()
        p = s.parts["r"]
        assert said == ["r: whole at home already (75 units): not fetched from n1 again"] and p["collected"]["mode"] == "found at home", (said, p)
        assert (p["status"], p["collect"].get("full"), p["collect"].get("was_home")) == ("finished", True, True) and not s.collecting, p      # sent for in the next round
    finally:
        s.st.unlock()
    for note in (False, True):                                                                                  # (True: the bring that put it there was cut before its last step, and left its note)
        dd, said = os.path.join(d, f"lost_{note}"), []
        s = finished(dd, made_up(dd, ["n1", "n2"]), said)
        try:
            if note:
                F.write(s.st.path("arrivals", "r.json"), json.dumps(dict(ok=True, node="n1", mode="light", units=75, sha256="0" * 64, bytes=1)))
            s.data["nodes"]["n1"] = dict(silent=3, why="no answer (no answer within 60 s)")                     # the machine is gone: no answer, and set aside in the nodes file
            made_up(dd, {"n1": "ready = false", "n2": ""})
            s.reload()
            del said[:]
            assert s.requeue(["r"]) == [] and said[0] == "r: whole at home already (75 units): not fetched from n1 again", said
            p = s.parts["r"]
            assert p["status"] == "home" and s.runs["r"]["status"] == "done" and not [x for x in said if "given up" in x or "put back" in x], (p, s.runs["r"], said)
        finally:
            s.st.unlock()


def test_a_node_whose_runs_directory_is_the_home_directory_keeps_its_runs():
    """A node behind a transport that writes its runs into the home directory itself (a file system both mount). Its runs
    are home where they are: none is replaced by a lighter copy of itself, and none is removed "on the node", which is
    home, however the node's `remove_after_collect` is set."""
    F.needs_node()
    for remove in ("true", "false"):
        d = T.scratch("fleet_rec_shared")
        b = F.stand_ins(d)
        try:
            home = os.path.join(d, "home")
            nf = F.write(os.path.join(d, "nodes.toml"), f"[fleet]\nround = 0.5\ngrace = 1.5\ntimeout = 30\n\n[[nodes]]\nname = \"n1\"\nrun = \"{b}/via n1\"\nfetch = \"{b}/copy n1 {{src}} {{dst}}\"\n"
                         f"mode = \"native\"\ncheckout = \"{T.REPO}\"\nmin_free_gb = 0.01\n{F.own_cores(d, 'n1')}\nruns = \"{home}\"\nremove_after_collect = {remove}\n")
            jf = F.madeup_jobs(d, "model", '[[runs]]\nname = "p"\ntargets = ["M1", "M2"]\n')
            r = F.fleet(d, "run", "-c", jf, "--nodes", nf)
            assert r.returncode == 0 and "1 of 1 runs done" in r.stdout, r.stdout + r.stderr
            work, aside = os.path.join(home, "p", "sessions", "t000"), os.path.join(home, ".fleet", "aside")
            assert len(os.listdir(work)) > 1 and not os.path.exists(aside), (os.listdir(work), "the run was replaced by a lighter copy of itself")
            part = F.state(d)["parts"]["p"]
            assert part["collected"]["mode"] == "found at home" and not part["collected"].get("removed_from_node") and len(T.read_jsonl(os.path.join(home, "p", "units.jsonl"))) == 3, part
            # the step that brings a run home, by itself: it knows such a node by the archive, which lies in the home directory's own .outbox
            res = collect.bring(nodes.load(nf)["nodes"][0], "p", home, scheduler.expected(part["spec"]), incoming=os.path.join(d, "incoming"), aside=os.path.join(d, "aside"), limit=60)
            assert res["ok"] and res["mode"] == "in place" and res["removed"] is False and res["units"] == 3, res
            assert len(os.listdir(work)) > 1 and not os.path.exists(os.path.join(d, "aside")) and os.listdir(os.path.join(home, remote.OUTBOX)) == [], res
        finally:
            F.clean(d)


def test_a_packer_that_fails_or_is_cut_short_leaves_no_part_of_an_archive():
    """A packer that failed, or was ended at its time limit, left what it had written of the archive on the node, every try
    another file, until a later pack found them a day old: on a node short of room, packing filled the disk and left it
    full. Now the part goes with the packer, however it ends."""
    d = T.scratch("fleet_rec_pack")
    runs = os.path.join(d, "runs")
    for rel, text in (("r1/summary.json", "{}"), ("r1/run.json", "{}"), ("r1/sessions/t000/model.pdb", "END\n"), ("r1/sessions/t000.trace/raw.jsonl", "{}\n")):
        F.write(os.path.join(runs, rel), text)
    node = lambda **more: nodes.parse(dict(nodes=[dict(dict(name="n1", run="local", mode="native", checkout=T.REPO, runs=runs), **more)]))["nodes"][0]      # noqa: E731
    left = lambda: sorted(os.listdir(os.path.join(runs, remote.OUTBOX)))                                        # noqa: E731
    a = remote.ask(node(), remote.pack(node(sudo="false"), "r1"), 60)                                          # a `sudo` that refuses: the files of the run cannot be read
    assert a.ok is False and a.code == remote.NO_ARCHIVE and left() == [], (a, left())
    large = os.path.join(runs, "r1", "sessions", "t000.trace", "large.bin")
    with open(large, "wb") as f:
        f.truncate(20 << 30)                                                                                    # takes no room on the disk, and far longer than a second to pack
    for _ in range(2):
        a = remote.ask(node(), remote.pack(node(), "r1"), 1)
        assert a.ok is False and a.code == 124, a                                                               # ended at its time limit, twice
    time.sleep(0.5)
    assert left() == [], left()
    os.remove(large)
    a = remote.ask(node(), remote.pack(node(), "r1"), 60)                                                       # with the time it needs: the archive, and nothing beside it
    assert a.ok is True and left() == ["r1.light.tgz"] and len(remote.marks(a.out)["sha256"]) == 64, (a, left())


def test_a_packer_whose_tar_no_signal_reaches_leaves_no_part_of_an_archive():
    """A node of two accounts: `sudo` stands before the tar, and a signal of the account that logs in need not reach what
    runs behind it. (The real `sudo` passes the first signal on; another program in its place may not.) Here a program
    stands in for it whose commands are in a session of their own, where no signal of the time limit reaches them, and
    whose tar is held up where it reads: it writes nothing, so it does not end by itself either. The shell waited for
    it, was killed five seconds after the time limit with its trap not run, and the part of the archive stayed."""
    if not all(shutil.which(x) for x in ("bash", "timeout", "setsid", "tar", "find")):
        T.skip("needs bash, timeout, setsid, tar and find")
    d = T.scratch("fleet_rec_pack_sudo")
    runs = os.path.join(d, "runs")
    try:
        for rel, text in (("r1/summary.json", "{}"), ("r1/run.json", "{}"), ("r1/sessions/t000/model.pdb", "END\n"), ("r1/sessions/t000.trace/raw.jsonl", "{}\n")):
            F.write(os.path.join(runs, rel), text)
        held = F.write(os.path.join(d, "bin", "held_tar.py"), "import sys, time\nsys.stdin.buffer.read()\ntime.sleep(60)\n")      # reads the names, then nothing more comes of it
        apart = F.write(os.path.join(d, "bin", "apart"), f"#!/bin/bash\n[ \"$1\" = -n ] && shift\nif [ \"$1\" = tar ]; then exec setsid {shlex.quote(sys.executable)} {shlex.quote(held)}; fi\n"
                        "exec setsid \"$@\"\n")
        os.chmod(apart, 0o755)
        node = nodes.parse(dict(nodes=[dict(name="n1", run="local", mode="native", checkout=T.REPO, runs=runs, sudo=f"{apart} -n")]))["nodes"][0]
        t0 = time.time()
        a = remote.ask(node, remote.pack(node, "r1"), 1)
        assert a.ok is not True and time.time() - t0 < 30, (a, time.time() - t0)                                # (the tar that is still there holds the answer up: no answer in time, or "too long")
        assert F.processes_of(d), "the test needs the tar that no signal reached to be there still"
        assert os.listdir(os.path.join(runs, remote.OUTBOX)) == [], os.listdir(os.path.join(runs, remote.OUTBOX))
    finally:
        F.clean(d)


def test_what_a_session_closed_to_everyone_does_not_keep_its_run_from_being_packed():
    """A session may leave a file, or a directory, that nobody may read, its own account included (`chmod 000` in its
    home, which goes into the archive, or in its working directory). Tar could not read it, and the archive of the
    whole run failed each time it was tried: after five tries the run counted as failed, finished on its node with every
    target scored. What a run's own account closed to itself is opened for reading before the run is packed."""
    import tarfile
    if not all(shutil.which(x) for x in ("bash", "tar", "find", "chmod", "sha256sum")):
        T.skip("needs bash, tar, find, chmod and sha256sum")
    d = T.scratch("fleet_rec_closed")
    runs = os.path.join(d, "runs")
    home, work = "r1/sessions/t000.private/home", "r1/sessions/t000"
    try:
        for rel in ("r1/summary.json", "r1/run.json", "r1/sessions/t000.trace/raw.jsonl", f"{work}/model.pdb", f"{work}/kept/inside.txt", f"{home}/notes.txt", f"{home}/closed.txt",
                    f"{home}/shut/inside.txt"):
            F.write(os.path.join(runs, rel), "{}\n")
        node = nodes.parse(dict(nodes=[dict(name="n1", run="local", mode="native", checkout=T.REPO, runs=runs)]))["nodes"][0]
        for full, there, absent in ((False, {f"{home}/closed.txt", f"{home}/shut/inside.txt", f"{work}/model.pdb"}, {f"{work}/kept/inside.txt"}),
                                    (True, {f"{home}/closed.txt", f"{home}/shut/inside.txt", f"{work}/model.pdb", f"{work}/kept/inside.txt"}, set())):
            for rel in (f"{home}/closed.txt", f"{home}/shut", f"{work}/kept"):                                  # (closed anew: the packer before has opened them)
                os.chmod(os.path.join(runs, rel), 0)
            if os.access(os.path.join(runs, home, "closed.txt"), os.R_OK):
                T.skip("this account reads what is closed to everyone")
            a = remote.ask(node, remote.pack(node, "r1", full), 120)
            assert a.ok is True, remote.why(a)
            with tarfile.open(remote.marks(a.out)["path"]) as t:
                names = set(t.getnames())
            assert there <= names and not absent & names, (full, sorted(names))
    finally:
        subprocess.run(["chmod", "-R", "u+rwX", runs], capture_output=True, timeout=60)                         # (so that the test's directory can be removed)
        F.clean(d)


def test_a_smaller_run_of_the_same_name_on_a_node_is_continued():
    """A first look at one target (`--targets`, with a home and a state of its own), then the whole job file: the run has
    the same name on the node, where it is finished with one target. That is not the run finished: its worker is
    started there, folds the rest, and the target of the first look is not folded again."""
    F.needs_node()
    d = T.scratch("fleet_rec_smaller")
    try:
        nf = F.nodes_file(d, n=1)
        jf = F.madeup_jobs(d, "model", '[[runs]]\nname = "r"\n')
        env = dict(os.environ, PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1")
        run = lambda *a: subprocess.run([sys.executable, "-m", "dfbench", "fleet", "run", "-c", jf, "--nodes", nf, *a], cwd=d, env=env, capture_output=True, text=True, timeout=600)
        r = run("--targets", "M1", "-o", os.path.join(d, "look"))
        there = os.path.join(d, "n1", "runs", "r")
        assert r.returncode == 0 and "1 of 1 runs done" in r.stdout and os.path.isfile(os.path.join(there, "summary.json")) and scored(there) == {"M1"}, r.stdout + r.stderr
        r = run("-o", os.path.join(d, "home"))
        assert r.returncode == 0 and "1 of 1 runs done" in r.stdout and "FAILED" not in r.stdout, r.stdout + r.stderr
        assert "r is on n1 with 1 of its 7 evaluation units (a run of its name with fewer targets was made there): it is sent there again first, where it continues" in r.stdout, r.stdout
        part = T.read_json(os.path.join(d, "home", ".fleet", "state.json"))["parts"]["r"]
        assert [x["why"] for x in part["starts"]] == ["it continues there"] and part["restarts"] == 0, part["starts"]
        assert len(T.read_jsonl(os.path.join(d, "home", "r", "units.jsonl"))) == 7 and len(T.read_json(os.path.join(there, "run.json"))["starts"]) == 2
        assert not F.attempts(d)                                                                                # no session was made a second time
        # as a node says it: a summary with fewer lines than the part has units is not the part finished
        p = dict(units=7)
        assert scheduler.whole_there(dict(summary=True, units=7), p) and scheduler.whole_there(dict(summary=True), p) and not scheduler.whole_there(dict(summary=True, units=1), p)
        assert not scheduler.whole_there(dict(summary=False, units=7), p)
    finally:
        F.clean(d)


# ------------------------------------------------------------------------------------------------ what a node needs for a run
def test_a_run_goes_only_to_a_node_that_holds_the_credentials_of_its_provider():
    """Whether a run would start on a node is asked with the worker's own checks, the credentials of its provider among
    them. A node without them said "ready", its worker ended at once, and the run failed there three times."""
    F.needs_node()
    d = T.scratch("fleet_rec_credentials")
    keep = {k: os.environ.get(k) for k in ("DFB_PROVIDERS", "DFB_TEST_FLEET_KEY")}
    try:
        os.environ["DFB_PROVIDERS"] = F.write(os.path.join(d, "providers.json"), json.dumps({"keyed": dict(about="a made-up provider of the tests", apis=["anthropic"],
                                                                                                         url="http://127.0.0.1:9", key_env="DFB_TEST_FLEET_KEY")}))
        os.environ.pop("DFB_TEST_FLEET_KEY", None)
        ds = T.dataset(d)
        ag = T.agent(d, "model", name="keyed", endpoints={"anthropic": {"gateway_env": {"KEYED_BASE_URL": "http://127.0.0.1:{PORT}/{SECRET}"}}})
        lack = "credentials of the provider keyed: the environment variable DFB_TEST_FLEET_KEY (docs/models.md)"
        assert nodeside.no_credentials(ag, "keyed") == [lack] and nodeside.no_credentials(T.agent(d, "model"), None) == []       # (a program without a model needs none)
        assert "no provider 'nobody'" in nodeside.no_credentials(ag, "nobody")[0]
        assert lack in nodeside.lacking(ds, "closed-book", ag, [], provider="keyed", runs_dir=os.path.join(d, "runs"))
        os.environ["DFB_TEST_FLEET_KEY"] = "not-a-key"
        assert nodeside.no_credentials(ag, "keyed") == []
        del os.environ["DFB_TEST_FLEET_KEY"]
        keys = F.write(os.path.join(d, "keys.env"), "DFB_TEST_FLEET_KEY=not-a-key\n")                           # on the second node only: the file of its keys
        head = f"[fleet]\nround = 0.5\ntimeout = 60\ngrace = 1.5\n\n[defaults]\nrun = \"local\"\nmode = \"native\"\ncheckout = \"{T.REPO}\"\nmin_free_gb = 0.01\n"
        n1 = f"\n[[nodes]]\nname = \"n1\"\nruns = \"{d}/n1/runs\"\n{F.own_cores(d, 'n1')}\n"
        nf = F.write(os.path.join(d, "nodes.toml"), head + n1 + f"\n[[nodes]]\nname = \"n2\"\nruns = \"{d}/n2/runs\"\n{F.own_cores(d, 'n2')}\nenv_file = \"{keys}\"\n")
        jf = F.write(os.path.join(d, "jobs.toml"), f'[[runs]]\nname = "k"\nagent = "{ag}"\nmodel = "keyed/some-model"\ndataset = "{ds}"\nsetting = "closed-book"\n'
                     'evaluator = "none"\nminutes = 1\ntargets = ["M1", "M2"]\n')
        spec = fleet_cli.read_jobs(jf)[0]
        assert spec["provider"] == "keyed" and place.kind(spec)[:5] == [ds, "closed-book", ag, [], "provider=keyed"] and place.provider_of(place.kind(spec)) == "keyed"
        r = F.fleet(d, "check", "--nodes", nf, "-c", jf)
        out = blocks(r.stdout, ("n1", "n2"))
        assert f"madeup closed-book, keyed through keyed: lacks {lack}" in out["n1"] and "madeup closed-book, keyed through keyed: ready" in out["n2"] and r.returncode == 0, r.stdout + r.stderr
        r = F.fleet(d, "run", "-c", jf, "--nodes", nf, "--dry-run")                                             # n1 has two session cores for the two targets, n2 one: it would go to n1
        assert r.returncode == 0 and "would start k on n2, 1 sessions at a time" in r.stdout and "would start k on n1" not in r.stdout, r.stdout + r.stderr
        only = F.write(os.path.join(d, "only.toml"), head + n1)
        r = F.fleet(d, "run", "-c", jf, "--nodes", only, "--dry-run")
        assert r.returncode == 0 and f"would wait  k: n1 lacks {lack}" in r.stdout and "would start" not in r.stdout, r.stdout + r.stderr
        r = F.fleet(d, "check", "--nodes", only, "-c", jf)
        assert r.returncode == 1 and f"no node can start: {ds} closed-book with keyed through keyed" in r.stdout, r.stdout + r.stderr
    finally:
        for k, v in keep.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
        F.clean(d)


def test_a_variable_that_is_passed_by_name_reaches_a_container_through_sudo():
    """`pass_env` gives a container a variable by its name (`docker run -e NAME`): the value never stands on a command line.
    Behind sudo, which clears the environment, the docker command would find no value to pass, and say nothing. Here a
    program stands in for sudo that does what sudo does: it keeps only what `--preserve-env` names."""
    F.needs_node()
    d = T.scratch("fleet_rec_pass_env")
    keep = os.environ.get("DFB_TEST_PASSED")
    try:
        docker = F.write(os.path.join(d, "bin", "docker"), F.DOCKER.replace("__REPO__", T.REPO))
        sudo = F.write(os.path.join(d, "bin", "sudo"), "#!/bin/bash\nkept=(\"PATH=$PATH\" \"HOME=$HOME\")\nwhile [ $# -gt 0 ]; do\n  case \"$1\" in\n"
                       "    --preserve-env=*) IFS=, read -ra names <<< \"${1#--preserve-env=}\"; for n in \"${names[@]}\"; do [ -n \"${!n+set}\" ] && kept+=(\"$n=${!n}\"); done; shift;;\n"
                       "    -n) shift;;\n    *) break;;\n  esac\ndone\nexec env -i \"${kept[@]}\" \"$@\"\n")
        for program in (docker, sudo):
            os.chmod(program, 0o755)
        providers = F.write(os.path.join(d, "providers.json"), json.dumps({"passed": dict(about="a made-up provider of the tests", apis=["anthropic"], url="http://127.0.0.1:9",
                                                                                         key_env="DFB_TEST_PASSED")}))
        node = nodes.parse(dict(nodes=[dict(name="d1", run="local", mode="docker", image="bench:test", docker=f"{sudo} -n {docker}", runs=os.path.join(d, "runs"), min_free_gb=0.01,
                                            docker_socket=False, pass_env=["DFB_TEST_PASSED"], env=dict(F.cores_of(d, "d1"), DFB_PROVIDERS=providers, DFB_PYTHON=sys.executable))]))["nodes"][0]
        asked = remote.status(node, (), check=True)
        assert f"{sudo} --preserve-env=DFB_TEST_PASSED -n {docker} run --rm " in asked and f"{sudo} -n {docker} ps " in asked and "not-a-key" not in asked
        os.environ["DFB_TEST_PASSED"] = "not-a-key"
        said = remote.read_status(node, remote.ask(node, asked, 120))
        assert said is not None and said["node"]["providers"]["passed"] is True, said                           # the container has the variable, and so the provider's credentials
        del os.environ["DFB_TEST_PASSED"]
        said = remote.read_status(node, remote.ask(node, asked, 120))
        assert said["node"]["providers"]["passed"] is False                                                     # (and has none where this machine has none)
    finally:
        os.environ.pop("DFB_TEST_PASSED", None)
        if keep is not None:
            os.environ["DFB_TEST_PASSED"] = keep
        F.clean(d)


def test_fleet_check_names_what_a_nodes_own_shell_lacks_and_a_runs_directory_that_cannot_be_written():
    """Packing a run uses programs of the node's own shell (on a docker node they are not the image's). A node without one
    of them took a run, made it, and could not bring it home. And a runs directory that the account of the workers
    cannot write takes no run at all. `dfb fleet check` says both, and counts such a node among those that take no run."""
    F.needs_node()
    d = T.scratch("fleet_rec_check")
    closed = os.path.join(d, "closed")
    try:
        lean = os.path.join(d, "lean")                                                                          # a PATH with what a node's shell is asked for, but no sha256sum, and a tar that is not GNU's
        os.makedirs(lean)
        for tool in remote.TOOLS + remote.NATIVE_TOOLS + ("bash", "gzip", "dirname", "readlink", "env", "timeout"):
            if tool not in ("sha256sum", "tar") and shutil.which(tool):
                os.symlink(shutil.which(tool), os.path.join(lean, tool))
        os.chmod(F.write(os.path.join(lean, "tar"), "#!/bin/bash\necho 'tar: unrecognized option' >&2\nexit 1\n"), 0o755)
        os.makedirs(os.path.join(closed, "of_another"))
        os.chmod(os.path.join(closed, "of_another"), 0o555)
        os.chmod(closed, 0o555)
        docker = F.write(os.path.join(d, "bin", "docker"), F.DOCKER.replace("__REPO__", T.REPO))
        os.chmod(docker, 0o755)
        ds, ag = T.dataset(d), T.agent(d, "model")
        table = lambda env: "env = {" + ", ".join(f'{k} = "{v}"' for k, v in env.items()) + "}"                 # noqa: E731
        nf = F.write(os.path.join(d, "nodes.toml"), f"[fleet]\ntimeout = 60\n\n[defaults]\nmode = \"native\"\ncheckout = \"{T.REPO}\"\nmin_free_gb = 0.01\n"
                     f"\n[[nodes]]\nname = \"whole\"\nrun = \"local\"\nruns = \"{d}/whole/runs\"\n{F.own_cores(d, 'n1')}\n"
                     f"\n[[nodes]]\nname = \"lean\"\nrun = \"env PATH={lean} bash -c\"\nfetch = \"cp {{src}} {{dst}}\"\nruns = \"{d}/lean/runs\"\n"
                     f"{table(dict(F.cores_of(d, 'n2'), DFB_PYTHON=sys.executable))}\n"
                     f"\n[[nodes]]\nname = \"shut\"\nrun = \"local\"\nruns = \"{closed}/runs\"\n{F.own_cores(d, 'n3')}\n"
                     # a docker node (a program stands in for docker) whose containers run as another account than the one that made the runs directory
                     f"\n[[nodes]]\nname = \"boxed\"\nrun = \"local\"\nmode = \"docker\"\nimage = \"bench:test\"\ndocker = \"{docker}\"\ndocker_socket = false\n"
                     f"user = \"1005:1005\"\nruns = \"{closed}/of_another\"\n{F.own_cores(d, 'd1')}\n")
        jf = F.write(os.path.join(d, "jobs.toml"), f'[[runs]]\nname = "c"\nagent = "{ag}"\nmodel = "none"\ndataset = "{ds}"\nsetting = "closed-book"\nevaluator = "none"\nminutes = 1\n')
        r = F.fleet(d, "check", "--nodes", nf, "-c", jf, "--json")
        out = blocks(r.stdout, ("whole", "lean", "shut", "boxed"))
        assert "    its own shell LACKS sha256sum, GNU-tar: a run could be made there and not be brought home" in out["lean"], r.stdout + r.stderr
        assert "LACKS" not in out["whole"] and "CANNOT BE WRITTEN" not in out["whole"] and "madeup closed-book, model: ready" in out["whole"], out["whole"]
        said = json.loads(next(x for x in r.stdout.splitlines() if x.startswith("{")))
        assert said["lean"]["shell_lacks"] == ["sha256sum", "GNU-tar"] and said["whole"]["shell_lacks"] == [] and said["whole"]["runs_writable"] is True
        if os.geteuid() != 0:                                                                                   # (root writes anywhere)
            assert f"    runs directory: CANNOT BE WRITTEN by the account its workers run as: no run can start there. Give {closed}/runs on the node to that account" in out["shut"], out["shut"]
            assert said["shut"]["runs_writable"] is False and "madeup closed-book, model: lacks " in out["shut"]
            assert "    runs directory: CANNOT BE WRITTEN by the account its containers run as (user = 1005:1005): no run can start there." in out["boxed"], out["boxed"]
            assert r.returncode == 1 and "3 of 4 nodes cannot take runs: lean, shut, boxed" in r.stdout, r.stdout
        else:
            assert r.returncode == 1 and "1 of 4 nodes cannot take runs: lean" in r.stdout, r.stdout
    finally:
        for shut in (closed, os.path.join(closed, "of_another")):
            if os.path.isdir(shut):
                os.chmod(shut, 0o755)
        F.clean(d)


def test_fleet_check_names_a_node_of_two_accounts_without_sudo():
    """A docker node whose containers run as another account than the one that logs in (`user`) packs a run's files
    through `sudo`: every session leaves files for its own account alone (the agent programs' settings, the files that
    open its gateway), which the account that logs in cannot read. Without `sudo` in the nodes file such a node took
    runs, made them, and each failed after five tries to pack it; `dfb fleet check` passed it. It says so now, and counts
    the node among those that take no run. Whether `user` is another account is asked of the node: it may name the
    account that logs in, by its number or by its name."""
    import pwd
    F.needs_node()
    d = T.scratch("fleet_rec_check_accounts")
    try:
        docker = F.write(os.path.join(d, "bin", "docker"), F.DOCKER.replace("__REPO__", T.REPO))
        os.chmod(docker, 0o755)
        ds, ag = T.dataset(d), T.agent(d, "model")
        other = f"{os.getuid() + 1}:{os.getgid() + 1}"
        lines = dict(apart=f'user = "{other}"', with_sudo=f'user = "{other}"\nsudo = "false"', same=f'user = "{os.getuid()}:{os.getgid()}"')
        try:
            lines["by_name"] = f'user = "{pwd.getpwuid(os.getuid()).pw_name}"'
        except KeyError:                                                                                        # (an account without a name here)
            pass
        text = f"[fleet]\ntimeout = 60\n\n[defaults]\nrun = \"local\"\nmode = \"docker\"\nimage = \"bench:test\"\ndocker = \"{docker}\"\ndocker_socket = false\nmin_free_gb = 0.01\n"
        for (name, more), cores in zip(lines.items(), ("n1", "n2", "n3", "d1")):
            os.makedirs(os.path.join(d, name, "runs"))                                                          # (there already: a runs directory that is made is handed to `user`)
            text += f"\n[[nodes]]\nname = \"{name}\"\nruns = \"{d}/{name}/runs\"\n{more}\n{F.own_cores(d, cores)}\n"
        nf = F.write(os.path.join(d, "nodes.toml"), text)
        jf = F.write(os.path.join(d, "jobs.toml"), f'[[runs]]\nname = "c"\nagent = "{ag}"\nmodel = "none"\ndataset = "{ds}"\nsetting = "closed-book"\nevaluator = "none"\nminutes = 1\n')
        r = F.fleet(d, "check", "--nodes", nf, "-c", jf, "--json")
        out = blocks(r.stdout, tuple(lines))
        assert (f"    its containers run as another account (user = {other}), and the nodes file names NO `sudo` for it: a run could be made there and not be brought home "
                "(docs/scaling.md, \"Two accounts\")") in out["apart"], r.stdout + r.stderr
        assert all("another account" not in out[n] and "madeup closed-book, model: ready" in out[n] for n in lines if n != "apart"), r.stdout
        said = json.loads(next(x for x in r.stdout.splitlines() if x.startswith("{")))
        assert {n: said[n]["two_accounts"] for n in lines} == dict(apart=True, with_sudo=True, same=False, **({"by_name": False} if "by_name" in lines else {})), said
        assert r.returncode == 1 and f"1 of {len(lines)} nodes cannot take runs: apart" in r.stdout, r.stdout
        # Root reads what every account keeps for itself, and packs such runs without sudo: a node that root logs in to was
        # said to take no run. (A stand-in `id` first on the node's PATH answers as root does; every other question goes to
        # the real one.)
        fake = F.write(os.path.join(d, "root", "id"), f'#!/bin/bash\ncase "$*" in\n  -u) echo 0 ;;\n  -un) echo root ;;\n  *) exec {shutil.which("id")} "$@" ;;\nesac\n')
        os.chmod(fake, 0o755)
        kept = os.environ["PATH"]
        os.environ["PATH"] = os.path.dirname(fake) + os.pathsep + kept
        try:
            r = F.fleet(d, "check", "--nodes", nf, "-c", jf, "--json")
        finally:
            os.environ["PATH"] = kept
        said = json.loads(next(x for x in r.stdout.splitlines() if x.startswith("{")))
        assert r.returncode == 0 and "another account" not in r.stdout and not any(said[n]["two_accounts"] for n in lines), r.stdout
        assert "among those that take no run (root, which reads every account's files, needs none)" in F.flat(F.manual("What a node must hold"))
    finally:
        F.clean(d)


def test_a_node_says_how_far_a_run_is_whatever_its_sessions_records_hold_for_a_cost():
    """A session's closing record holds what its agent program printed, and `cost_usd` there need not be a number: a
    word, a truth value, a number that is not finite, an integer of hundreds of digits. `dfb node-status` adds the
    costs of a run's sessions. Added as they stood, the integer ended the command with a traceback: its node gave no
    usable answer, was taken for silent, and got no run for as long as that run lay there. A word left its session out
    of those that have ended, and NaN made the sum no number."""
    d = T.scratch("fleet_rec_costs")
    runs = os.path.join(d, "runs")
    F.write(os.path.join(runs, "r", "run.json"), "{}")
    records = ['{"cost_usd": 0.25}', '{"cost_usd": 3}', '{"cost_usd": "0.5"}', '{"cost_usd": NaN}', '{"cost_usd": Infinity}', '{"cost_usd": 1' + "0" * 400 + '}', '{"cost_usd": true}',
               '{"cost_usd": -4}', '{"cost_usd": null}', '{}', '{"cost_usd": [1]}', '[]', '']
    for k, text in enumerate(records):
        F.write(os.path.join(runs, "r", "sessions", f"t{k:03d}.trace", "result.json"), text)
    said = nodeside.run_status(runs, "r")
    assert (said["sessions"], said["ended"], said["cost_usd"]) == (13, 11, 3.25), said                        # every record that is one is a session that has ended; what is a cost is added
    r = T.dfb("node-status", "--json", "-o", runs, "r")                                                         # the command a scheduler asks a node with
    assert r.returncode == 0 and "NaN" not in r.stdout and "Infinity" not in r.stdout, r.stdout + r.stderr
    assert {k: json.loads(r.stdout.splitlines()[-1])["runs"]["r"][k] for k in ("ended", "cost_usd")} == dict(ended=11, cost_usd=3.25), r.stdout


def test_a_start_at_which_the_agent_program_could_not_be_started_is_no_session_of_a_run():
    """A session whose agent program could not be started leaves a record that says so (`stop`: "not started"), and is no
    session: the next start of its run begins it. `dfb node-status` counted the record among the sessions that were
    started and among those that have ended: "2 of 3 sessions started have ended" of a run in which one session had
    ended, one was under way, and one start had failed."""
    d = T.scratch("fleet_rec_never_started")
    runs = os.path.join(d, "runs")
    F.write(os.path.join(runs, "r", "run.json"), "{}")
    for k, text in enumerate(('{"stop": "end", "cost_usd": 0.5}', '{"stop": "not started", "not_started": "the sandbox could not be started", "cost_usd": null}', None)):
        os.makedirs(os.path.join(runs, "r", "sessions", f"t{k:03d}.trace"))
        if text:                                                                                                # (the third is under way: no record yet)
            F.write(os.path.join(runs, "r", "sessions", f"t{k:03d}.trace", "result.json"), text)
    said = nodeside.run_status(runs, "r")
    assert (said["sessions"], said["ended"], said["cost_usd"]) == (2, 1, 0.5), said
    r = T.dfb("node-status", "-o", runs, "r")
    assert r.returncode == 0 and "1 of 2 sessions started have ended" in r.stdout, r.stdout + r.stderr


# ------------------------------------------------------------------------------------------------ the scheduler itself
def test_a_scheduler_under_nohup_is_not_ended_by_a_hangup():
    """A scheduler started with `nohup` goes on when the connection that started it drops: the hangup it was told to
    ignore stays ignored. Without nohup a hangup stops the scheduler as before, and its runs go on."""
    F.needs_node()
    if not shutil.which("nohup"):
        T.skip("needs nohup")
    d = T.scratch("fleet_rec_nohup")
    try:
        nf = F.nodes_file(d, n=1)
        ds, ag = T.dataset(d), T.agent(d, "slow:3")
        job = lambda name: F.write(os.path.join(d, name + ".toml"), f'[[runs]]\nname = "{name}"\nagent = "{ag}"\nmodel = "none"\ndataset = "{ds}"\nsetting = "closed-book"\n'
                                   'evaluator = "none"\nminutes = 1\nstart_gap = 0\ntargets = ["M1"]\n')
        env = dict(os.environ, PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1")

        def start(prefix, name):
            out = open(os.path.join(d, name + ".out"), "w")
            # The scheduler without nohup is given the hangup as a process has it by default. Where these tests themselves run
            # under nohup (`nohup python -m pytest ... &`), it inherited "ignored", rightly went on after the hangup, and
            # the test failed for the way it had been started.
            default = None if prefix else (lambda: signal.signal(signal.SIGHUP, signal.SIG_DFL))
            return subprocess.Popen(prefix + [sys.executable, "-m", "dfbench", "fleet", "run", "-c", job(name), "--nodes", nf, "-o", os.path.join(d, "home_" + name)], cwd=d, env=env,
                                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=default)

        status = lambda name: T.read_json(os.path.join(d, "home_" + name, ".fleet", "state.json")).get("parts", {}).get(name, {}).get("status") \
            if os.path.exists(os.path.join(d, "home_" + name, ".fleet", "state.json")) else None
        p = start(["nohup"], "kept")
        F.until(lambda: status("kept") == "running", why="the run under way")
        os.kill(p.pid, signal.SIGHUP)                                                                           # the connection drops
        time.sleep(1.5)
        assert p.poll() is None, open(os.path.join(d, "kept.out")).read()                                       # the scheduler is still at work
        assert F.ended(p) == 0 and status("kept") == "home", open(os.path.join(d, "kept.out")).read()
        p = start([], "plain")
        F.until(lambda: status("plain") == "running", why="the second run under way")
        os.kill(p.pid, signal.SIGHUP)
        assert F.ended(p, 30) == 130 and "the scheduler stopped. Nothing was ended on the nodes" in open(os.path.join(d, "plain.out")).read()
        assert status("plain") == "running" and F.processes_of(os.path.join(d, "n1", "runs", "plain"))          # its run goes on
    finally:
        F.clean(d)


def test_stop_all_leaves_no_request_for_the_next_scheduler():
    """`dfb fleet stop --all` ends every run and the scheduler with ONE request. As two, the second was left unread when the
    round of the first had ended the scheduler, and ended the next scheduler after its first round. And a request to end
    the scheduler that does lie in a state from before is not taken for the scheduler that starts."""
    F.needs_node()
    d = T.scratch("fleet_rec_stop_all")
    try:
        nf = F.nodes_file(d, n=1)
        jf = F.madeup_jobs(d, "slow:3", '[[runs]]\nname = "s{k}"\nattempts = 2\ntargets = ["M1", "M2"]\n')
        p = F.fleet(d, "run", "-c", jf, "--nodes", nf, wait=False)
        F.until(lambda: [x["status"] for x in F.state(d).get("parts", {}).values()].count("running") == 1, why="a run under way")
        r = F.fleet(d, "stop", "--all")
        assert r.returncode == 0 and r.stdout.count("the scheduler at work on this state") == 1 and "has taken it up" in r.stdout, r.stdout + r.stderr
        assert F.ended(p) == 0
        requests = os.path.join(d, "home", ".fleet", "requests")
        assert os.listdir(requests) == [] and all(run["status"] == "stopped" for run in F.state(d)["runs"].values()), (os.listdir(requests), F.state(d)["runs"])
        assert not F.processes_of(os.path.join(d, "n1"))
        assert F.fleet(d, "requeue", "s1", "s2").returncode == 0
        r = F.fleet(d, "run", "--nodes", nf)
        assert r.returncode == 0 and "2 of 2 runs done" in r.stdout and "asked to stop" not in r.stdout, r.stdout + r.stderr
        State(os.path.join(d, "home", ".fleet")).request(do="quit")                                            # what a scheduler that ended before it read it has left
        more = F.madeup_jobs(d, "model", '[[runs]]\nname = "later"\ntargets = ["M3"]\n', name="quick")
        r = F.fleet(d, "run", "-c", more, "--nodes", nf)
        assert r.returncode == 0 and "3 of 3 runs done" in r.stdout and "it was for an earlier scheduler" in r.stdout and os.listdir(requests) == [], r.stdout + r.stderr
        # the same request made while a scheduler is at work is for that scheduler
        s, said = a_scheduler(d, made_up(os.path.join(d, "other"), ["n1"]), []), []
        s.say = said.append
        try:
            s.st.request(do="quit")
            s.requests()
            assert s.quit is True and said == ["asked to stop: this is the last round; the workers on the nodes go on"], said
        finally:
            s.st.unlock()
    finally:
        F.clean(d)


def test_a_name_that_is_no_run_of_the_state_is_refused():
    """`dfb fleet stop`, `requeue` and `collect` with a name that is no run or part of the state: passed over in silence, a
    misspelt name looked like a thing done, and the run went on."""
    d = T.scratch("fleet_rec_names")
    nf = made_up(d, ["n1"])
    s = scheduler.Scheduler(State(os.path.join(d, "home", ".fleet")), nf, os.path.join(d, "home"), say=lambda text: None)
    s.add([fable("fable_r1"), fable("fable_r2")])
    for words, unknown in ((("stop", "fable_r3"), "fable_r3"), (("requeue", "fable_r1", "fable_rr2", "x"), "fable_rr2, x"), (("collect", "--full", "nothing"), "nothing")):
        r = F.fleet(d, *words)
        assert r.returncode != 0 and f"no run or part named {unknown} in this state" in r.stderr and "its runs: fable_r1, fable_r2" in r.stderr, r.stdout + r.stderr
    assert all(run["status"] == "queued" for run in F.state(d)["runs"].values())
    r = F.fleet(d, "stop", "fable_r2")                                                                          # a name that is one is taken, as before
    assert r.returncode == 0 and {n: run["status"] for n, run in F.state(d)["runs"].items()} == {"fable_r1": "queued", "fable_r2": "stopped"}, r.stdout + r.stderr


def test_a_request_that_its_scheduler_never_read_is_done_by_the_command_itself():
    """A command leaves its request for the scheduler at work. A scheduler that ends before it reads it (it was in its last
    round) leaves it undone. The command then does it itself, and takes the request back: none lies there for whichever
    scheduler comes next."""
    d = T.scratch("fleet_rec_unread")
    home = os.path.join(d, "home")
    st = State(os.path.join(home, ".fleet"))
    scheduler.Scheduler(st, made_up(d, ["n1"]), home, say=lambda text: None).add([fable("fable_r1"), fable("fable_r2")])
    holds = f"import sys, time; sys.path.insert(0, {T.REPO!r}); from dfbench.fleet.state import State; st = State({st.dir!r}); st.lock(); time.sleep(3)"
    requests = st.path("requests")
    for words, done in ((("stop", "fable_r2"), lambda: F.state(d)["runs"]["fable_r2"]["status"] == "stopped"), (("stop",), lambda: True)):
        holder = subprocess.Popen([sys.executable, "-c", holds], env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))      # holds the state as a scheduler does, and reads nothing
        try:
            F.until(lambda: st.holder(), 30, why="the lock of the stand-in for a scheduler")
            r = F.fleet(d, *words)
        finally:
            holder.wait()
        assert r.returncode == 0 and done() and os.listdir(requests) == [] and "takes it up in its next round" not in r.stdout, (r.stdout + r.stderr, os.listdir(requests))
    assert "has ended" in r.stdout and F.state(d)["runs"]["fable_r1"]["status"] == "queued", r.stdout                 # (the last: end "the scheduler", which had ended)


def test_no_split_is_decided_by_one_nodes_answer():
    """A run that asks for more sessions at a time than a node has is split over nodes. With one node heard there is
    nothing to split it over: it waits for the others' first answer instead of being started whole with what the first
    node has, which it would then keep. A node that stays silent is not waited for for ever."""
    d = T.scratch("fleet_rec_split")
    nf = made_up(d, ["n01", "n02"])
    m = Machines(dict(n01=30, n02=30))
    m.silent.add("n02")
    s = a_scheduler(d, nf)
    try:
        with m:
            s.add([fable("wide", n_concurrent=53), fable("narrow", n_concurrent=24)])
            s.round()
            assert m.started == [("n01", "narrow", {})] and s.runs["wide"]["parts"] is None, (m.started, s.runs["wide"])      # the one that fits a node need not wait
            assert s.runs["wide"]["why"] == "waits for the first answer of n02 before it is split"
            m.silent.discard("n02")
            s.data["nodes"]["n02"]["ask_again"] = 0
            s.round()
        assert s.runs["wide"]["parts"] == ["wide_part1of2", "wide_part2of2"] and [(n, r) for n, r, _ in m.started[1:]] == [("n02", "wide_part1of2")], (s.runs["wide"], m.started)
        assert [s.parts[x]["spec"]["n_concurrent"] for x in s.runs["wide"]["parts"]] == [27, 26]
    finally:
        s.st.unlock()
    d = T.scratch("fleet_rec_split_silent")
    nf = made_up(d, ["n01", "n02"])
    m = Machines(dict(n01=30, n02=30))
    m.silent.add("n02")
    s = a_scheduler(d, nf)
    try:
        with m:
            s.add([fable("wide", n_concurrent=53)])
            for _ in range(3):                                                                                  # three times no answer: decided with the nodes there are
                assert m.started == []
                s.round()
                s.data["nodes"]["n02"]["ask_again"] = 0
        assert m.started == [("n01", "wide", {})] and s.parts["wide"]["sessions"] == 30, (m.started, s.parts)
    finally:
        s.st.unlock()


def test_the_record_of_starts_says_which_of_them_started_no_worker():
    """The record of a start is written before its node is asked, so that a scheduler killed in between knows where to
    look. A start that then started no worker stood in the record like any other: the node refused it; it never reached
    the node; a worker of the run was alive there already. The run's own record at home (fleet.json, "every start")
    then listed starts that were never made. Each says so now, with the reason."""
    d = T.scratch("fleet_rec_starts")
    marks = lambda p: [(x["node"], x["why"], x.get("not_started")) for x in p["starts"]]                         # noqa: E731
    # a start that the node refuses: the run goes to the other node
    nf = made_up(os.path.join(d, "refused"), ["n1", "n2"])
    m = Machines(dict(n1=62, n2=62))
    ask, refuse = m.ask, [remote.Answer(False, remote.NO_START, "", "docker: a moment of trouble")]
    m.ask = lambda node, script, limit=None: refuse.pop() if "nohup setsid" in script and refuse else ask(node, script, limit)
    s = a_scheduler(os.path.join(d, "refused"), nf)
    try:
        with m:
            s.add([fable("r")])
            s.round()
            s.round()
        why = "docker could not start the container (docker: a moment of trouble)"
        assert marks(s.parts["r"]) == [("n1", "first start", why), ("n2", "first start", None)] and m.started == [("n2", "r", {})], (s.parts["r"]["starts"], m.started)
        assert [x.get("not_started") for x in s.part_record("r")["starts"]] == [why, None]                      # what fleet.json gets
    finally:
        s.st.unlock()
    # a start whose answer is lost and which reaches its node late: after the node was asked, and before the run is started there again
    nf = made_up(os.path.join(d, "late"), ["n1"])
    m, said = Machines(dict(n1=62)), []
    ask, lost = m.ask, []

    def late(node, script, limit=None):
        if "nohup setsid" in script and not lost:
            lost.append(script)
            return remote.Answer(None, None, "", "no answer within 60 s")
        if "nohup setsid" in script and "r" not in m.runs["n1"]:                                                 # the first start has arrived by now: its worker is alive
            m.holds("n1", "r", alive=True, targets=53, sessions=53, at_a_time=53, endpoint_env={})
            return remote.Answer(False, remote.ALREADY, "", "")
        return ask(node, script, limit)
    m.ask = late
    s = a_scheduler(os.path.join(d, "late"), nf, said)
    try:
        with m:
            s.add([fable("r")])
            s.round()
            assert marks(s.parts["r"]) == [("n1", "first start", None)] and s.parts["r"]["status"] == "starting", s.parts["r"]
            s.round()
            p = s.parts["r"]
            assert "r: its start never reached n1; it waits again" in said and "r: a worker of it is alive on n1 already; taken as under way there" in said, said
            assert p["status"] == "running" and marks(p) == [("n1", "first start", None), ("n1", "first start", "a worker of the run was alive there already")], p["starts"]
            s.round()
        assert p["status"] == "running" and "endpoint_unknown" not in p and len(p["starts"]) == 2 and m.started == [], (p, m.started)
    finally:
        s.st.unlock()
    # a worker that is alive there already was started with settings of its own: its record says them (as of a run found on a node)
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    nf = made_up(os.path.join(d, "already"), ["n1"], limit)
    m = Machines(dict(n1=62))
    m.holds("n1", "other", alive=True, at_a_time=62)                                                             # (a run of no plan has every core of n1: r waits)
    ask = m.ask
    m.ask = lambda node, script, limit=None: remote.Answer(False, remote.ALREADY, "", "") if "nohup setsid" in script else ask(node, script, limit)
    s = a_scheduler(os.path.join(d, "already"), nf)
    try:
        with m:
            s.add([fable("r")])
            s.round()
            assert s.parts["r"]["status"] == "queued", s.parts["r"]
            del m.runs["n1"]["other"]
            m.holds("n1", "r", alive=True, targets=53, sessions=53, endpoint_env={"GOOGLE_CLOUD_LOCATION": "us"})        # started there by hand since, at the other endpoint
            s.round()
            p = s.parts["r"]
            assert p["status"] == "running" and p["env"] == {"GOOGLE_CLOUD_LOCATION": "global"} and marks(p) == [("n1", "first start", "a worker of the run was alive there already")], p
            s.round()
        assert p["env"] == {"GOOGLE_CLOUD_LOCATION": "us"} and p["limits"] == [["fable", "GOOGLE_CLOUD_LOCATION=us"]] and p["made"] == {"n1": {"GOOGLE_CLOUD_LOCATION": "us"}}, p
    finally:
        s.st.unlock()
    # a worker that is gone is started again, and the node refuses that start: said like a first start that was refused
    nf = made_up(os.path.join(d, "again"), ["n1"])
    m = Machines(dict(n1=62))
    ask, refuse = m.ask, []
    m.ask = lambda node, script, limit=None: refuse.pop() if "nohup setsid" in script and refuse else ask(node, script, limit)
    s = a_scheduler(os.path.join(d, "again"), nf)
    try:
        with m:
            s.add([fable("r", n_concurrent=4)])
            s.round()
            m.runs["n1"]["r"]["alive"] = False                                                                  # its worker is gone
            refuse.append(remote.Answer(False, remote.NO_START, "", "docker: a moment of trouble"))
            s.round()
        assert marks(s.parts["r"]) == [("n1", "first start", None), ("n1", "its worker was gone", why)] and len(m.started) == 1, (s.parts["r"]["starts"], m.started)
    finally:
        s.st.unlock()


def test_a_start_that_was_said_never_to_have_reached_its_node_is_a_start_when_the_run_is_found_there():
    """A start whose answer is lost and of which nothing is seen on the node is marked: it never reached the node. Where it
    arrives after all, and another scheduler then finds its worker alive there, or what that worker left when it broke
    off, the mark stood: the record said of the start that had made the worker that it had started none. (A second
    start that is turned away for that worker takes the mark back already: the test above.)"""
    marks = lambda p: [(x["why"], x.get("not_started")) for x in p["starts"]]                                   # noqa: E731
    for alive in (True, False):
        d = T.scratch("fleet_rec_late_found")
        nf = made_up(d, ["n1"])
        m = Machines(dict(n1=62))

        def late(node, script, limit=None, ask=m.ask, lost=[]):                                                 # the answer to the first start does not come
            if "nohup setsid" in script and not lost:
                lost.append(script)
                return remote.Answer(None, None, "", "no answer within 60 s")
            return ask(node, script, limit)
        m.ask = late
        with m:
            s = a_scheduler(d, nf)
            try:
                s.add([fable("r")])
                s.round()
                s.data["nodes"]["n1"]["trouble"] = dict(n=1, until=1e12, why="(no second start in this test)")
                s.round()
                assert marks(s.parts["r"]) == [("first start", "it never reached the node")] and s.parts["r"]["status"] == "queued", s.parts["r"]
            finally:
                s.st.unlock()
            m.holds("n1", "r", alive=alive, targets=53, sessions=53, at_a_time=53, endpoint_env={})             # it arrives late: its worker is alive, or has broken off by now
            s = a_scheduler(d, nf)                                                                              # another scheduler takes the state
            try:
                s.round()
                p = s.parts["r"]
                if alive:
                    assert p["status"] == "running" and marks(p) == [("first start", None), ("found there by the scheduler", None)], p["starts"]
                else:
                    assert (p["status"], p["prefer"]) == ("queued", "n1") and marks(p) == [("first start", None)], p
                assert [x.get("not_started") for x in s.part_record("r")["starts"]] == [None] * len(p["starts"])      # what fleet.json gets
            finally:
                s.st.unlock()


def test_a_start_that_arrives_late_and_breaks_off_is_found_before_the_run_is_started_there_again():
    """A start whose answer is lost and of which nothing is seen on its node is taken for one that never reached it, and
    the run waits again. It arrives after all, its worker makes files at the endpoint it was given, and breaks off. The
    scheduler did not look there again: it started the run on that node once more as a first start, at the endpoint
    that was the least used by then, and the worker refused it (another endpoint than its files were made at), start
    after start. While the run waits, the node of such a start is asked about it."""
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    at_global = {"GOOGLE_CLOUD_LOCATION": "global"}
    marks = lambda p: [(x["node"], x["why"], x.get("not_started")) for x in p["starts"]]                        # noqa: E731
    d = T.scratch("fleet_rec_late_broke_off")
    nf = made_up(d, ["n1", "n2"], limit)
    m = Machines(dict(n1=62, n2=62))
    m.holds("n2", "of_no_plan", alive=True, at_a_time=38)                                                       # n2 has room for `other` (24 at a time), not for r (53)

    def late(node, script, limit=None, ask=m.ask, lost=[]):                                                     # the answer to the first start of all does not come
        if "nohup setsid" in script and not lost:
            lost.append(script)
            return remote.Answer(None, None, "", "no answer within 60 s")
        return ask(node, script, limit)
    m.ask = late
    s = a_scheduler(d, nf)
    try:
        with m:
            s.add([fable("r", n_concurrent=53), fable("other", n_concurrent=24)])
            s.data["nodes"].setdefault("n2", {})["trouble"] = dict(n=1, until=1e12, why="(r goes to n1 first)")
            s.round()                                                                                           # r on n1, at global: no answer
            s.data["nodes"]["n2"].pop("trouble")
            s.data["nodes"]["n1"]["trouble"] = dict(n=1, until=1e12, why="(n1 gets no run for a while)")
            s.round()                                                                                           # nothing of r on n1: it waits again; `other` takes global on n2
            assert marks(s.parts["r"]) == [("n1", "first start", "it never reached the node")] and s.parts["other"]["env"] == at_global, (s.parts["r"], s.parts["other"])
            m.holds("n1", "r", targets=53, sessions=5, scored=1, units=1, endpoint_env=at_global)               # the start arrives late, makes files at global, and breaks off
            s.data["nodes"]["n1"].pop("trouble")
            s.round()
        p = s.parts["r"]
        assert m.started[-1] == ("n1", "r", at_global) and marks(p) == [("n1", "first start", None), ("n1", "it continues there", None)], (m.started, marks(p))
    finally:
        s.st.unlock()
    rows = {x.split("|")[1].strip(): x for x in F.manual("Stopped and started again").splitlines() if x.startswith("| a start ")}
    lost, late = rows["a start gets no answer from its node"], rows["a start arrives after it was taken for one that never reached its node (a slow connection)"]
    assert f"Where nothing of it is there after `grace` ({nodes.FLEET['grace']:.0f} s), the start counts as one that never reached the node" in lost \
        and "where a node has room it is started again in that same round" in lost, lost
    assert late.split("|")[2].startswith(" it is found: that node is asked about the run until the run is home.") and (
        "While the run waits, it is taken from there (its worker alive, or the run finished) or is sent there again first, where it continues what that start made, at the endpoint "
        "it was made at") in late, late


def test_a_start_that_arrives_late_is_weighed_against_what_the_runs_own_node_holds():
    """A start on n1 gets no answer and is taken for one that never reached it; the run goes to n2, scores twenty targets
    there and is stopped. The start on n1 had arrived meanwhile, scored one target and broken off. Put back, the run
    waits for n2, and n1 is asked about it for the start that was never seen there. Asked alone, n1 was the only node to
    say that it holds the run: the run was sent there first, and what it had scored on n2 was left behind. The node that
    holds its files is asked with it, and the run goes where it holds the most; the mark of the late start is taken
    back, that is said, and what its files on n1 were made with is kept for the day it goes there."""
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    at_global, us = {"GOOGLE_CLOUD_LOCATION": "global"}, {"GOOGLE_CLOUD_LOCATION": "us"}
    marks = lambda p: [(x["node"], x["why"], x.get("not_started")) for x in p["starts"]]                        # noqa: E731
    d = T.scratch("fleet_rec_late_weighed")
    nf = made_up(d, ["n1", "n2"], limit)
    m, said = Machines(dict(n1=62, n2=62)), []

    def late(node, script, limit=None, ask=m.ask, lost=[]):                                                     # the answer to the first start of all does not come
        if "nohup setsid" in script and not lost:
            lost.append(script)
            return remote.Answer(None, None, "", "no answer within 60 s")
        return ask(node, script, limit)
    m.ask = late
    s = a_scheduler(d, nf, said)
    try:
        with m:
            s.add([fable("r", n_concurrent=53, env=us)])
            s.data["nodes"].setdefault("n2", {})["trouble"] = dict(n=1, until=1e12, why="(r goes to n1 first)")
            s.round()                                                                                           # r on n1: no answer
            s.data["nodes"]["n2"].pop("trouble")
            s.data["nodes"]["n1"]["trouble"] = dict(n=1, until=1e12, why="(n1 gets no run for a while)")
            s.round()                                                                                           # nothing of r on n1: it never reached it; r goes to n2
            assert marks(s.parts["r"]) == [("n1", "first start", "it never reached the node"), ("n2", "first start", None)] and m.started == [("n2", "r", us)], (marks(s.parts["r"]), m.started)
            m.runs["n2"]["r"].update(scored=20, units=28, ended=25)
            s.round()
            s.stop(["r"])
            assert s.requeue(["r"]) == ["r"] and s.parts["r"]["prefer"] == "n2"
            m.holds("n1", "r", targets=53, sessions=5, scored=1, units=1, endpoint_env=us)                      # the start on n1 has arrived after all by now, and broke off
            s.data["nodes"]["n1"].pop("trouble")                                                                # n1 takes runs again, and has room
            s.round()
        p = s.parts["r"]
        assert m.started[-1] == ("n2", "r", us) and marks(p)[-1] == ("n2", "it continues there", None) and p["prefer"] == "n2", (m.started, marks(p), p["prefer"])
        assert marks(p)[0] == ("n1", "first start", None) and p["made"]["n1"] == us, (marks(p), p["made"])
        assert any(x.startswith("r is on n1 too, from a start that arrived there after it was taken for one that never reached the node: left alone") for x in said), said
    finally:
        s.st.unlock()
    assert "Where another node holds more of the run by then, the run goes on there, and what the late start made is left alone" in F.flat(F.manual("Stopped and started again"))


def test_only_the_last_start_on_a_node_is_taken_for_the_one_that_made_what_is_found_there():
    """Two starts of a run on one node, each without an answer and with nothing of the run seen there afterwards: both are
    marked. One of them arrives late, and another scheduler finds its worker. One worker was made by one start: the
    mark of the last start on that node is taken back, the earlier one keeps it."""
    marks = lambda p: [(x["why"], x.get("not_started")) for x in p["starts"]]                                   # noqa: E731
    d = T.scratch("fleet_rec_two_marked")
    nf = made_up(d, ["n1"])
    m = Machines(dict(n1=62))
    m.ask = lambda node, script, limit=None, ask=m.ask: remote.Answer(None, None, "", "no answer within 60 s") if "nohup setsid" in script else ask(node, script, limit)
    with m:
        s = a_scheduler(d, nf)
        try:
            s.add([fable("r")])
            s.round()                                                                                           # the first start: no answer
            s.round()                                                                                           # ... it never reached n1; the second start: no answer
            s.data["nodes"]["n1"]["trouble"] = dict(n=1, until=1e12, why="(no third start in this test)")
            s.round()                                                                                           # ... nor did the second
            assert marks(s.parts["r"]) == [("first start", "it never reached the node")] * 2 and s.parts["r"]["status"] == "queued", s.parts["r"]
        finally:
            s.st.unlock()
        m.holds("n1", "r", alive=True, targets=53, sessions=53, at_a_time=53, endpoint_env={})                  # one of them arrives late
        s = a_scheduler(d, nf)
        try:
            s.round()
            assert marks(s.parts["r"]) == [("first start", "it never reached the node"), ("first start", None), ("found there by the scheduler", None)], s.parts["r"]["starts"]
        finally:
            s.st.unlock()


def test_of_two_starts_at_different_endpoints_the_one_the_runs_record_names_made_the_worker():
    """Under a limit with endpoints and a start gap, a start that is taken for one that never reached its node is asked for
    again at the OTHER endpoint: the start gap of the first closes its own. Both get no answer and are marked; the
    FIRST arrives, and its worker holds the run. The mark was taken from the last start on the node: the record said
    of the start that had made the worker that it never reached the node, and of the other that it had started the
    run, while the run's own record named the endpoint of the first. The mark follows the record of the run: at once
    where the record is there when the worker is found, and when the record is read where the worker was found before
    it had written one."""
    limit = ('\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nstart_gap = 6\n'
             'endpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n')
    at_global = {"GOOGLE_CLOUD_LOCATION": "global"}
    marks = lambda p: [(x["why"], x.get("not_started")) for x in p["starts"]]                                   # noqa: E731
    never = "it never reached the node"
    for written in (True, False):                                                                               # the worker has written its record when it is found, or has not yet
        d = T.scratch("fleet_rec_two_marked_two_endpoints")
        nf = made_up(d, ["n1"], limit)
        m, sent = Machines(dict(n1=62)), []

        def slow(node, script, limit=None, ask=m.ask, sent=sent):                                               # no start gets an answer, and nothing of one is on the node
            if "nohup setsid" in script:
                sent.append(dict(re.findall(r"--env (\w+)=([^\s']+)", script)))
                return remote.Answer(None, None, "", "no answer within 60 s")
            return ask(node, script, limit)
        m.ask = slow
        s = a_scheduler(d, nf)
        try:
            with m:
                s.add([fable("r", n_concurrent=53)])
                s.round()                                                                                       # the first start, at global: no answer
                s.round()                                                                                       # it never reached n1; asked for again at once, at us: no answer
                s.round()                                                                                       # nor did that one; both endpoints are closed for a while: the run waits
                p = s.parts["r"]
                assert [x["GOOGLE_CLOUD_LOCATION"] for x in sent] == ["global", "us"] and marks(p) == [("first start", never)] * 2 and p["status"] == "queued", (sent, marks(p), p["status"])
                m.holds("n1", "r", alive=True, targets=53, sessions=53, at_a_time=53, **(dict(endpoint_env=at_global) if written else dict(exists=False)))      # the FIRST start arrives
                s.round()
                assert p["status"] == "running" and marks(p)[2] == ("found there by the scheduler", None), (p["status"], marks(p))
                if not written:
                    assert marks(p)[:2] == [("first start", never), ("first start", None)], marks(p)            # (nothing says which yet: the last one)
                    m.runs["n1"]["r"].update(exists=True, endpoint_env=at_global)                               # its record is there
                    s.round()
            assert marks(p)[:2] == [("first start", None), ("first start", never)] and p["env"] == at_global, (written, marks(p), p["env"])
            assert [x.get("not_started") for x in s.part_record("r")["starts"]] == [None, never, None]          # what fleet.json gets
        finally:
            s.st.unlock()


def test_a_late_start_that_arrives_while_a_second_start_at_another_endpoint_is_awaited_is_counted_where_its_files_are_made():
    """A run is started again in the round that judges its start. Under a limit with endpoints and a start gap that is, on
    the same node, at the OTHER endpoint: the start gap of the first start closes its own. The node is slow for both:
    the first arrives while the second is awaited, and its worker holds the run. The scheduler took the worker it saw
    for the second start's: the run was counted at an endpoint none of its sessions went to, and when the worker was
    gone it was started again there, refused by its own worker each time (run.py: another endpoint than its files
    were made at), and failed. The record of the run on its node is the word, and is said in every round: the run is
    counted, and started again, at the endpoint of its files, and that is said."""
    limit = ('\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nstart_gap = 6\n'
             'endpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n')
    at_global, us = {"GOOGLE_CLOUD_LOCATION": "global"}, {"GOOGLE_CLOUD_LOCATION": "us"}
    marks = lambda p: [(x["why"], x.get("not_started")) for x in p["starts"]]                                   # noqa: E731
    d = T.scratch("fleet_rec_two_late_two_endpoints")
    nf = made_up(d, ["n1"], limit)
    m, sent, said = Machines(dict(n1=62)), [], []

    def slow(node, script, limit=None, ask=m.ask):                                                              # the first two starts get no answer, and nothing of them is on the node yet
        if "nohup setsid" in script and len(sent) < 2:
            sent.append(dict(re.findall(r"--env (\w+)=([^\s']+)", script)))
            return remote.Answer(None, None, "", "no answer within 60 s")
        return ask(node, script, limit)
    m.ask = slow
    s = a_scheduler(d, nf, said)
    try:
        with m:
            s.add([fable("r", n_concurrent=53)])
            s.round()                                                                                           # the first start, at global: no answer
            s.round()                                                                                           # it never reached n1; asked for again at once, at us: no answer
            assert sent == [at_global, us] and s.parts["r"]["status"] == "starting", (sent, s.parts["r"]["status"])
            m.holds("n1", "r", alive=True, targets=53, sessions=53, at_a_time=53, endpoint_env=at_global)       # the FIRST start arrives: its worker holds the run, at global
            s.round()
            p = s.parts["r"]
            assert p["status"] == "running" and p["env"] == at_global and p["limits"] == [["fable", "GOOGLE_CLOUD_LOCATION=global"]] and p["made"] == {"n1": at_global}, (p["status"], p["env"], p["limits"])
            assert {ep: v["now"] for ep, v in s.data["limits"]["fable"].items()} == {"GOOGLE_CLOUD_LOCATION=global": 53, "GOOGLE_CLOUD_LOCATION=us": 0}, s.data["limits"]
            assert [x for x in said if x.startswith("r was made at ")] == [
                "r was made at GOOGLE_CLOUD_LOCATION=global on n1, and the scheduler had it under way there at GOOGLE_CLOUD_LOCATION=us (a start that arrived late holds the run, or its "
                "worker refused the other endpoint): the record of the run is the word, so it is counted, and started again, at the endpoint of its files"], said
            assert marks(p) == [("first start", None), ("first start", "it never reached the node")], marks(p)   # the first start made the worker; the second made none
            m.runs["n1"]["r"].update(alive=False)                                                               # its worker is gone
            s.round()
        assert m.started == [("n1", "r", at_global)] and p["starts"][-1]["why"] == "its worker was gone", (m.started, p["starts"][-1])
        assert len([x for x in said if x.startswith("r was made at ")]) == 1, said                              # (said once: the two agree from then on)
    finally:
        s.st.unlock()
    row = F.flat(next(x for x in F.manual("Stopped and started again").splitlines() if x.startswith("| a start arrives after it was taken for one that never reached its node")))
    assert "on the same node one worker holds the run, the other is turned away, and the run is counted, and started again, at the endpoint its record there names" in row, row


def test_a_start_that_arrives_late_on_another_node_than_the_run_is_under_way_on_is_found_and_said():
    """A run is started again in the round that judges its start: where another node has room, there. The node of the
    lost start was asked about the run only while the run waited, so a start that arrived after that was not looked
    for: its worker made the run a second time, in full, no limit counted it, and nothing was said. That node is asked
    until the run is home. What has come there is said, with the way to end a worker, and the record no longer says of
    that start that it never reached the node. The scheduler ends nothing there. Should the run wait again while that
    worker is alive, it is taken from there, as a run that is found: no further worker is started beside it."""
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    at_global = {"GOOGLE_CLOUD_LOCATION": "global"}
    marks = lambda p: [(x["node"], x["why"], x.get("not_started")) for x in p["starts"]]                        # noqa: E731
    later = "If the run goes to n1 later, it continues those files, at the endpoint they were made at"
    came = "a start that arrived after it was taken for one that never reached the node"
    for stopped in (False, True):                                                                               # the run is under way on n2 when the start arrives; or it was taken out of the queue
        d = T.scratch("fleet_rec_late_elsewhere")
        nf = made_up(d, ["n1", "n2"], limit)
        m, said, asked = Machines(dict(n1=62, n2=62)), [], []

        def late(node, script, limit=None, ask=m.ask, lost=[], asked=asked):                                    # the answer to the first start of all does not come
            if "node-status" in script:
                words = shlex.split(script.splitlines()[-1])
                asked.append((node["name"], "r" in words[words.index("-o") + 2:]))                              # (was the node asked about r?)
            if "nohup setsid" in script and not lost:
                lost.append(script)
                return remote.Answer(None, None, "", "no answer within 60 s")
            return ask(node, script, limit)
        m.ask = late
        s = a_scheduler(d, nf, said)
        try:
            with m:
                s.add([fable("r", n_concurrent=53)])
                s.data["nodes"].setdefault("n2", {})["trouble"] = dict(n=1, until=1e12, why="(r goes to n1 first)")
                s.round()                                                                                       # r on n1: no answer
                s.data["nodes"]["n1"]["trouble"] = dict(n=1, until=1e12, why="(n1 gets no run for a while)")
                if not stopped:
                    s.data["nodes"]["n2"].pop("trouble")
                s.round()                                                                                       # it never reached n1; r goes to n2 in the same round (or waits)
                p = s.parts["r"]
                if stopped:
                    s.stop(["r"])
                assert (p["status"], p["node"]) == (("stopped", None) if stopped else ("running", "n2")) and marks(p)[0] == ("n1", "first start", "it never reached the node"), (p["status"], marks(p))
                del asked[:]
                s.round()
                assert ("n1", True) in asked, asked                                                             # n1 is asked about r, whatever r does
                m.holds("n1", "r", alive=True, targets=53, sessions=53, at_a_time=53, endpoint_env=at_global)   # the start arrives on n1 after all: its worker is alive
                del said[:]
                s.round()
                has = "the scheduler has the run on no node" if stopped else "the scheduler has the run on n2"
                assert [x for x in said if " is on n1" in x] == [f"r is on n1{'' if stopped else ' too'}, its worker alive there ({came}): left alone ({has}; `dfb node-stop r` on n1 ends the one there). "
                                                                 + later], said
                assert marks(p)[0] == ("n1", "first start", None) and p["made"]["n1"] == at_global and p["weigh"] == ["n1"], (marks(p), p.get("made"), p.get("weigh"))
                assert (p["status"], p["node"]) == (("stopped", None) if stopped else ("running", "n2")) and m.runs["n1"]["r"]["alive"], (p["status"], p["node"])      # nothing is ended, nothing moved
                del said[:]
                s.round()
                assert not [x for x in said if "n1" in x], said                                                 # (said when it is first seen, not in every round)
                if not stopped:
                    # The worker on n1 is under no limit: the scheduler counts the run once, where it has it. And the run's own
                    # worker, where it is gone, is started again on the run's node all the same: the run stays where it is.
                    assert {ep: v["now"] for ep, v in s.data["limits"]["fable"].items()} == {"GOOGLE_CLOUD_LOCATION=global": 53}, s.data["limits"]
                    m.runs["n2"]["r"].update(alive=False)
                    s.round()
                    assert m.started[1:] == [("n2", "r", at_global)] and p["starts"][-1]["why"] == "its worker was gone" and m.runs["n1"]["r"]["alive"], (m.started, p["starts"][-1])
                    s.stop(["r"])
                assert s.requeue(["r"]) == ["r"]
                s.data["nodes"]["n2"].pop("trouble", None)
                s.round()                                                                                       # the run waits: it is taken from the worker that is alive
            assert (p["status"], p["node"]) == ("running", "n1") and p["starts"][-1]["why"] == "found there by the scheduler" and len(m.started) == (0 if stopped else 2), (p["status"], p["node"], m.started)
            assert "weigh" not in p, p.get("weigh")
        finally:
            s.st.unlock()
    row = F.flat(next(x for x in F.manual("Stopped and started again").splitlines() if x.startswith("| a start arrives after it was taken for one that never reached its node")))
    assert "that node is asked about the run until the run is home" in row \
        and "a worker that is alive there makes the run a second time, under no limit, until it is ended by hand (`dfb node-stop RUN` on that machine)" in row \
        and "the scheduler ends nothing there, and where the run's own worker is gone it is started again on the run's node all the same" in row \
        and "should the run wait again while that worker is alive, it is taken from there" in row, row


def test_a_node_that_is_set_aside_is_not_asked_about_a_start_that_never_reached_it_as_the_manual_says():
    """What the fleet does not do, and the manual says so: a node that is set aside (`ready = false`) is asked only for
    what is believed on it. A start that was sent there, taken for one that never reached it, and arrives after the
    node was set aside is not found."""
    d = T.scratch("fleet_rec_late_set_aside")
    nf = made_up(d, ["n1", "n2"])
    m, asked = Machines(dict(n1=62, n2=62)), []
    m.holds("n2", "of_no_plan", alive=True, at_a_time=38)                                                       # n2 has no room for r (53 at a time): r waits

    def late(node, script, limit=None, ask=m.ask, lost=[]):
        if "node-status" in script:
            asked.append(node["name"])
        if "nohup setsid" in script and not lost:
            lost.append(script)
            return remote.Answer(None, None, "", "no answer within 60 s")
        return ask(node, script, limit)
    m.ask = late
    s = a_scheduler(d, nf)
    try:
        with m:
            s.add([fable("r", n_concurrent=53)])
            s.round()                                                                                           # r on n1: no answer
            s.data["nodes"]["n1"]["trouble"] = dict(n=1, until=1e12, why="(n1 gets no run for a while)")
            s.round()                                                                                           # it never reached n1; r waits
            assert s.parts["r"]["status"] == "queued" and s.parts["r"]["starts"][0]["not_started"] == "it never reached the node", s.parts["r"]
            made_up(d, {"n1": "ready = false", "n2": ""})                                                       # n1 is set aside
            m.holds("n1", "r", alive=True, targets=53, sessions=53, at_a_time=53, endpoint_env={})              # ... and the start arrives there after all
            del asked[:]
            for _ in range(3):
                s.round()
        assert "n1" not in asked and s.parts["r"]["starts"][0]["not_started"] == "it never reached the node", (asked, s.parts["r"]["starts"])
    finally:
        s.st.unlock()
    row = F.flat(next(x for x in F.manual("Stopped and started again").splitlines() if x.startswith("| a start arrives after it was taken for one that never reached its node")))
    assert "A node that is set aside is not asked" in row, row


def test_a_run_does_not_leave_what_it_scored_for_a_late_starts_files_while_its_own_node_gives_no_answer():
    """A run waits for n2, where it scored twenty targets. A start that was sent to n1 before, and taken for one that
    never reached it, arrives now, scores one target and breaks off; and in that round the answer of n2 is lost. n1 was
    then the only node to say that it holds the run, and the run was sent there at once: twenty scored targets were
    left for one. A node that gives no answer has said nothing: the run waits on, n1 is asked about it again with n2,
    and the two are weighed when n2 answers. Weighed, not given to the run's own node: where n1 holds the more
    (thirty targets against twenty), the run goes there. And only what broke off waits to be weighed: a worker that is
    alive on n1 is taken at once, as any run that is found (no other worker is started beside one that is alive)."""
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    us = {"GOOGLE_CLOUD_LOCATION": "us"}
    marks = lambda p: [(x["node"], x["why"], x.get("not_started")) for x in p["starts"]]                        # noqa: E731
    for late_scored, alive, goes in ((1, False, "n2"), (30, False, "n1"), (0, True, "n1")):
        d = T.scratch("fleet_rec_late_own_node_silent")
        nf = made_up(d, ["n1", "n2"], limit)
        m, said = Machines(dict(n1=62, n2=62)), []

        def late(node, script, limit=None, ask=m.ask, lost=[]):                                                 # the answer to the first start of all does not come
            if "nohup setsid" in script and not lost:
                lost.append(script)
                return remote.Answer(None, None, "", "no answer within 60 s")
            return ask(node, script, limit)
        m.ask = late
        s = a_scheduler(d, nf, said)
        try:
            with m:
                s.add([fable("r", n_concurrent=53, env=us)])
                s.data["nodes"].setdefault("n2", {})["trouble"] = dict(n=1, until=1e12, why="(r goes to n1 first)")
                s.round()                                                                                       # r on n1: no answer
                s.data["nodes"]["n2"].pop("trouble")
                s.data["nodes"]["n1"]["trouble"] = dict(n=1, until=1e12, why="(n1 gets no run for a while)")
                s.round()                                                                                       # it never reached n1; r goes to n2
                m.runs["n2"]["r"].update(scored=20, units=28, ended=25)
                s.round()
                s.stop(["r"])
                assert s.requeue(["r"]) == ["r"] and s.parts["r"]["prefer"] == "n2"
                s.data["nodes"]["n1"].pop("trouble")                                                            # n1 takes runs, and has room
                m.holds("n1", "r", alive=alive, at_a_time=53 if alive else 0, targets=53, sessions=5, scored=late_scored, units=late_scored, endpoint_env=us)      # the start on n1 arrives after all
                m.silent.add("n2")                                                                              # (and breaks off, or its worker is alive); one answer of n2 is lost
                s.round()
                p = s.parts["r"]
                if alive:
                    assert (p["status"], p["node"]) == ("running", "n1") and p["starts"][-1]["why"] == "found there by the scheduler" and m.started == [("n2", "r", us)] and "weigh" not in p, p
                    continue
                assert (p["status"], p["prefer"], p.get("weigh")) == ("queued", "n2", ["n1"]) and m.started == [("n2", "r", us)], (p["status"], p["prefer"], p.get("weigh"), m.started)
                assert marks(p)[0] == ("n1", "first start", None) and p["made"]["n1"] == us, (marks(p), p["made"])      # (the start had arrived: its mark is taken back, and what it made is kept)
                assert [x for x in said if x.startswith("r is on n1")] == [
                    "r is on n1, from a start that arrived there after it was taken for one that never reached the node: left alone (the run waits for n2, which holds what it made and has "
                    "said nothing of it in this round: the two are weighed when it has). If the run goes to n1 later, it continues those files, at the endpoint they were made at"], said
                m.silent.clear()
                s.data["nodes"]["n2"]["ask_again"] = 0
                s.round()
            assert m.started[-1] == (goes, "r", us) and marks(p)[-1] == (goes, "it continues there", None) and p["prefer"] == goes and "weigh" not in p, (late_scored, m.started, marks(p), p["prefer"])
        finally:
            s.st.unlock()
    assert ("A run does not leave the node it waits for, for a node where it merely broke off, while its own node has said nothing of it in that round: the two are weighed when both have "
            "answered") in F.flat(F.manual("Stopped and started again"))


def test_a_node_that_says_for_the_first_time_that_it_holds_a_waiting_run_is_weighed_against_the_runs_own_node():
    """The same weighing without any late start: a run waits for n2, where it scored twenty targets, and n1, which had
    given no answer since the scheduler started, says for the first time what it holds: an older copy of the run. The
    run's own node was not asked about a run that waits for it, so n1 was the only node to speak of the run, and the
    run went there whatever each of them held: with three targets on n1, twenty were left behind. The node a run
    waits for is asked about it in every round, and the node that holds the more is taken; where n2 gives no answer in
    that round, the run waits until it has."""
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    us = {"GOOGLE_CLOUD_LOCATION": "us"}
    for older, goes in ((3, "n2"), (30, "n1")):                                                                 # what n1 holds: less than n2, or more
        for own_silent in (False, True):                                                                        # in the round of n1's first answer n2 answers, or does not
            d = T.scratch("fleet_rec_first_answer_weighed")
            nf = made_up(d, ["n1", "n2"], limit)
            m, said = Machines(dict(n1=62, n2=62)), []
            m.holds("n1", "r", targets=53, sessions=40, scored=older, units=older, endpoint_env=us)
            m.silent.add("n1")                                                                                  # no answer from n1 when the scheduler starts
            s = a_scheduler(d, nf, said)
            try:
                with m:
                    s.add([fable("r", n_concurrent=53, env=us)])
                    s.round()                                                                                   # r on n2
                    m.runs["n2"]["r"].update(scored=20, units=28, ended=25)
                    s.round()
                    s.stop(["r"])
                    assert s.requeue(["r"]) == ["r"] and s.parts["r"]["prefer"] == "n2" and m.started == [("n2", "r", us)]
                    m.silent.clear()
                    if own_silent:
                        m.silent.add("n2")
                    s.data["nodes"]["n1"]["ask_again"] = 0
                    s.round()                                                                                   # n1 answers for the first time; both nodes have room for r
                    p = s.parts["r"]
                    if own_silent:
                        assert (p["status"], p["prefer"], p.get("weigh")) == ("queued", "n2", ["n1"]) and len(m.started) == 1, (older, p["status"], p["prefer"], p.get("weigh"), m.started)
                        m.silent.clear()
                        s.data["nodes"]["n2"]["ask_again"] = 0
                        s.round()
                assert m.started[1:] == [(goes, "r", us)] and p["starts"][-1]["why"] == "it continues there" and "weigh" not in p, (older, own_silent, m.started, p["starts"][-1])
                if goes == "n2" and not own_silent:                                                             # (that another node holds the run too is said when it is first seen)
                    assert ("r is on n1 too, from an earlier start: left alone (the run goes to n2, which holds it too). If the run goes to n1 later, it continues those files, at the "
                            "endpoint they were made at") in said, said
            finally:
                s.st.unlock()


def test_of_two_nodes_that_hold_as_much_of_a_run_its_own_node_is_taken():
    """A run waits for n2, where 53 of its sessions were under way; n1 holds what a late start made. Neither has a target
    scored, as in the first hours of any run. The node that came first in the nodes file was taken: with n1 first, the
    run left its own node."""
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    us = {"GOOGLE_CLOUD_LOCATION": "us"}
    for order in (["n1", "n2"], ["n2", "n1"]):
        d = T.scratch("fleet_rec_late_tie_" + order[0])
        nf = made_up(d, order, limit)
        m, said = Machines(dict(n1=62, n2=62)), []

        def late(node, script, limit=None, ask=m.ask, lost=[]):                                                 # the answer to the first start of all does not come
            if "nohup setsid" in script and not lost:
                lost.append(script)
                return remote.Answer(None, None, "", "no answer within 60 s")
            return ask(node, script, limit)
        m.ask = late
        s = a_scheduler(d, nf, said)
        try:
            with m:
                s.add([fable("r", n_concurrent=53, env=us)])
                s.data["nodes"].setdefault("n2", {})["trouble"] = dict(n=1, until=1e12, why="(r goes to n1 first)")
                s.round()                                                                                       # r on n1: no answer
                s.data["nodes"]["n2"].pop("trouble")
                s.data["nodes"]["n1"]["trouble"] = dict(n=1, until=1e12, why="(n1 gets no run for a while)")
                s.round()                                                                                       # it never reached n1; r goes to n2
                s.round()
                s.stop(["r"])
                assert s.requeue(["r"]) == ["r"] and s.parts["r"]["prefer"] == "n2"
                m.holds("n1", "r", targets=53, sessions=5, scored=0, units=0, endpoint_env=us)                  # the start on n1 arrives after all, and breaks off with nothing scored
                s.data["nodes"]["n1"].pop("trouble")
                s.round()
            assert m.started[-1] == ("n2", "r", us) and s.parts["r"]["prefer"] == "n2", (order, m.started, s.parts["r"]["prefer"])
            assert ("r is on n1 too, from a start that arrived there after it was taken for one that never reached the node: left alone (the run goes to n2, which holds it too). If the run "
                    "goes to n1 later, it continues those files, at the endpoint they were made at") in said and s.parts["r"]["starts"][0].get("not_started") is None, (said, s.parts["r"]["starts"][0])
        finally:
            s.st.unlock()
    assert "the one with the most targets scored, and of two with as many the run's own" in F.flat(F.manual("Stopped and started again"))


def test_a_late_start_whose_worker_is_alive_on_a_node_that_is_not_taken_is_said_with_the_way_to_end_it():
    """Two starts, on n1 and on n2, get no answer and are taken for starts that never reached their nodes; both arrive,
    both workers alive. The run is taken from one node; of the other the line said `left alone`, as of files, and
    nothing of a worker that makes the run a second time."""
    d = T.scratch("fleet_rec_two_late_alive")
    nf = made_up(d, ["n1", "n2", "n3"])
    m, said = Machines(dict(n1=62, n2=62, n3=62)), []
    m.holds("n3", "of_no_plan", alive=True, at_a_time=38)                                                       # (n3 has no room for r)
    m.ask = lambda node, script, limit=None, ask=m.ask: remote.Answer(None, None, "", "no answer within 60 s") if "nohup setsid" in script else ask(node, script, limit)
    s = a_scheduler(d, nf, said)
    try:
        with m:
            s.add([fable("r", n_concurrent=53)])
            s.data["nodes"].setdefault("n2", {})["trouble"] = dict(n=1, until=1e12, why="(first n1)")
            s.round()                                                                                           # r on n1: no answer
            s.data["nodes"]["n2"].pop("trouble")
            s.data["nodes"]["n1"]["trouble"] = dict(n=1, until=1e12, why="(then n2)")
            s.round()                                                                                           # it never reached n1; r on n2: no answer
            s.data["nodes"]["n2"]["trouble"] = dict(n=1, until=1e12, why="(no third start)")
            s.round()                                                                                           # nor n2; r waits
            for node in ("n1", "n2"):
                m.holds(node, "r", alive=True, targets=53, sessions=53, at_a_time=53, endpoint_env={})          # both arrive
            s.round()
        assert s.parts["r"]["node"] == "n1" and (
            "r is on n2 too, from a start that arrived there after it was taken for one that never reached the node: its worker is alive there, and makes the run a second time until it is "
            "ended by hand (`dfb node-stop r` on n2) (the run goes to n1, which holds it too). If the run goes to n2 later, it continues those files, at the endpoint they were made at") in said, said
    finally:
        s.st.unlock()


def test_the_mark_of_a_start_that_never_arrived_stays_when_a_later_start_on_that_node_made_what_is_found_there():
    """A start on n1 never arrives and is marked; a second start on n1 takes. The run is stopped and put back: n1 is asked
    about it, says that it holds the run, and the starts on n1 are looked at. What is there was made by the last start
    on n1, which has no mark: the first one keeps its own. (Taken from any marked start on the node, the record said
    of a start that never arrived that it had started a worker.)"""
    marks = lambda p: [(x["why"], x.get("not_started")) for x in p["starts"]]                                   # noqa: E731
    d = T.scratch("fleet_rec_mark_stays")
    nf = made_up(d, ["n1"])
    m = Machines(dict(n1=62))

    def late(node, script, limit=None, ask=m.ask, lost=[]):                                                     # the first start of all gets no answer, and never arrives
        if "nohup setsid" in script and not lost:
            lost.append(script)
            return remote.Answer(None, None, "", "no answer within 60 s")
        return ask(node, script, limit)
    m.ask = late
    s = a_scheduler(d, nf)
    try:
        with m:
            s.add([fable("r")])
            s.round()
            s.round()                                                                                           # it never reached n1; the second start takes
            assert marks(s.parts["r"]) == [("first start", "it never reached the node"), ("first start", None)], marks(s.parts["r"])
            m.runs["n1"]["r"].update(scored=3, units=4)
            s.round()
            s.stop(["r"])
            assert s.requeue(["r"]) == ["r"]
            s.data["nodes"]["n1"]["trouble"] = dict(n=1, until=1e12, why="(it waits one round)")
            s.round()                                                                                           # n1 says that it holds the run
            assert marks(s.parts["r"]) == [("first start", "it never reached the node"), ("first start", None)], marks(s.parts["r"])
    finally:
        s.st.unlock()


def test_a_start_over_files_that_arrives_after_its_run_has_failed_is_found_when_the_run_is_put_back():
    """A run broke off on n1 and is sent there again; every start gets there late (no answer within the time limit, the
    worker begins minutes later). Such a start is not one that never reached its node (files of the run are there):
    its worker counts as gone, the start is repeated, and the run has failed. Then the worker is alive after all. Put
    back, the run waited for n1, whose session cores its own worker held, and n1 was not asked about it. The node a
    run waits for is asked about it in every round: the run is taken from there."""
    limit = '\n[[limits]]\nname = "fable"\nmodel = "claude-fable-*"\nmax_sessions = 106\nendpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}]\n'
    at_global = {"GOOGLE_CLOUD_LOCATION": "global"}
    d = T.scratch("fleet_rec_restart_late")
    nf = made_up(d, ["n1", "n2"], limit)
    m, said, lost = Machines(dict(n1=62, n2=62)), [], []
    m.holds("n1", "r", targets=53, sessions=20, scored=5, units=7, endpoint_env=at_global)                      # r broke off on n1 earlier
    m.ask = lambda node, script, limit=None, ask=m.ask: (lost.append(node["name"]), remote.Answer(None, None, "", "no answer within 60 s"))[1] if "nohup setsid" in script else ask(node, script, limit)
    s = a_scheduler(d, nf, said)
    try:
        with m:
            s.add([fable("r", n_concurrent=53)])
            for _ in range(6):
                s.round()
                if s.parts["r"]["status"] == "failed":
                    break
            p = s.parts["r"]
            assert p["status"] == "failed" and lost == ["n1"] * 3 and not [x for x in p["starts"] if x.get("not_started")], (p["status"], lost, p["starts"])
            m.runs["n1"]["r"].update(alive=True, at_a_time=53, sessions=53)                                     # the starts arrive after all: one worker (the lock), at the endpoint of the files
            assert s.requeue(["r"]) == ["r"] and p["prefer"] == "n1"
            s.round()
        assert (p["status"], p["node"], p["env"]) == ("running", "n1", at_global) and len(lost) == 3, (p["status"], p["node"], p["env"], lost)
        assert "r is on n1 already (its worker is alive): taken from there" in said, said
    finally:
        s.st.unlock()
    assert "the node a run waits for is asked about it in every round" in F.flat(F.manual("Stopped and started again"))


def test_a_start_that_fails_on_the_only_node_does_not_fail_the_run_at_once():
    """A start that fails puts its node aside for a while, and the run goes to another node. Where a start of it had failed
    on every node that takes runs, the run had failed: on a fleet of one node at the first failed start, of whatever
    kind, while the scheduler said that it went elsewhere. It waits, and is tried again when a node's pause is over;
    it has failed when more starts of it have failed than a worker that is gone is started again (`restarts`)."""
    d = T.scratch("fleet_rec_failed_start")
    nf = made_up(d, ["only"])
    m, said = Machines(dict(only=62)), []
    ask, fails = m.ask, {"left": 1}

    def flaky(node, script, limit=None):
        if "nohup setsid" in script and fails["left"]:
            fails["left"] -= 1
            return remote.Answer(False, remote.NO_START, "", "docker: Error response from daemon: a moment of trouble")
        return ask(node, script, limit)
    m.ask = flaky
    over = lambda: s.data["nodes"]["only"].get("trouble", {}).update(until=0)                                    # noqa: E731    (the node's pause is over)
    s = a_scheduler(d, nf, said)
    try:
        with m:
            s.add([fable("r", n_concurrent=4)])
            s.round()
            s.round()
            p = s.parts["r"]
            assert (p["status"], p["avoid"], p.get("start_failures")) == ("queued", [], 1) and s.runs["r"]["status"] == "queued", (p["status"], p["why"], said)
            assert s.data["nodes"]["only"]["trouble"]["until"] > time.time() + 200 and m.started == []          # the node gets no run for five minutes
            assert any(x.startswith("r could not be started on only (") and x.endswith("it is tried on another node, or on this one again after its pause; only gets no run for 5 minutes")
                       for x in said), said
            assert ("r: a start of it has failed on every node that could take it (1 failed start; after more than 2 the run has failed): it waits, and is tried again when a node's "
                    "pause is over") in said and not any("FAILED" in x for x in said), said
            s.round()
            assert m.started == [] and p["status"] == "queued"                                                  # ... and it waits for as long
            over()
            s.round()
            assert m.started == [("only", "r", {})] and p["status"] == "running" and "start_failures" not in p, (m.started, p)
            # a run whose start fails every time: failed after more than `restarts` failed starts, and it can be put back
            fails["left"] = 99
            s.add([fable("never", n_concurrent=4)])
            for _ in range(8):
                s.round()
                over()
            q = s.parts["never"]
            why = "on only: docker could not start the container (docker: Error response from daemon: a moment of trouble)"
            assert q["status"] == "failed" and q["why"] == f"it could not be started on any node (3 starts of it failed); the last try, {why}", q
            assert [x.get("not_started") for x in q["starts"]] == [why[len("on only: "):]] * 3 and s.runs["never"]["status"] == "failed", q["starts"]
            fails["left"] = 0
            assert s.requeue(failed=True) == ["never"] and "start_failures" not in q
            s.round()
        assert m.started[-1] == ("only", "never", {}) and q["status"] == "running", (m.started, q)
    finally:
        s.st.unlock()
    # with no node left that takes runs (the one where its start failed is set aside), nothing has failed "on every node"
    d = T.scratch("fleet_rec_failed_start_aside")
    nf = made_up(d, ["only"])
    m, said, fails["left"] = Machines(dict(only=62)), [], 1
    ask = m.ask
    m.ask = flaky
    s = a_scheduler(d, nf, said)
    try:
        with m:
            s.add([fable("r", n_concurrent=4)])
            s.round()
            made_up(d, {"only": "ready = false"})
            s.round()
        assert (s.parts["r"]["status"], s.parts["r"]["avoid"]) == ("queued", ["only"]) and not any("FAILED" in x or "every node" in x for x in said), (s.parts["r"], said)
    finally:
        s.st.unlock()
    row = next(x for x in F.manual("Stopped and started again").splitlines() if x.startswith("| a start fails on a node |"))
    assert "it has failed when that is so and more starts of it have failed than `restarts` (2): on a single node, after the third" in row, row
    assert nodes.FLEET["restarts"] == 2


def test_a_start_that_fails_on_the_only_node_that_could_take_the_run_is_tried_there_again():
    """Two nodes, of which one will never take the run: it lacks what the run needs, its nodes file rules it out for a run
    with container isolation, or it is down. A start fails on the other, and the scheduler says that the run is tried
    on another node, or on this one again after its pause. It was neither: the node that would never take the run
    counted among those on which no start had failed yet, and the run waited for ever, not tried again and not failed."""
    trouble = remote.Answer(False, remote.NO_START, "", "docker: a moment of trouble")
    for case in ("lacks what the run needs", "takes no container", "gives no answer"):
        d = T.scratch("fleet_rec_failed_start_one_taker")
        nf = made_up(d, {"n1": "", "n2": 'mode = "docker"\nimage = "bench"\ndocker_socket = false' if case == "takes no container" else ""})
        m, said = Machines(dict(n1=62, n2=62)), []
        if case == "lacks what the run needs":
            m.lacks["n2"] = ["credentials of the provider vertex"]
        elif case == "gives no answer":
            m.silent.add("n2")
        fails = [trouble]

        def flaky(node, script, limit=None, ask=m.ask, fails=fails):
            return fails.pop() if "nohup setsid" in script and fails else ask(node, script, limit)
        m.ask = flaky

        def rounds(k):
            for _ in range(k):
                s.round()
                for known in s.data["nodes"].values():
                    (known.get("trouble") or {}).update(until=0)                                                # every pause is over,
                    known["ask_again"] = 0                                                                      # and a node that gives no answer is asked in every round
        s = a_scheduler(d, nf, said)
        try:
            with m:
                s.add([fable("r", n_concurrent=4, **({"isolation": "container"} if case == "takes no container" else {}))])
                rounds(2)
                p = s.parts["r"]
                if case == "gives no answer":                                                                   # a node is waited for until it has given no answer three times
                    assert (p["status"], p["avoid"]) == ("queued", ["n1"]) and s.data["nodes"]["n2"]["silent"] == 2 and not any("every node" in x for x in said), (p, said)
                    rounds(1)
                assert (p["status"], p["avoid"], p["start_failures"]) == ("queued", [], 1) and m.started == [], (case, p["status"], p["avoid"], p["why"], said)
                assert ("r: a start of it has failed on every node that could take it (1 failed start; after more than 2 the run has failed): it waits, and is tried again when a "
                        "node's pause is over") in said, said
                rounds(1)
                assert m.started == [("n1", "r", {})] and p["status"] == "running" and "start_failures" not in p, (case, m.started, p["status"], p["why"])
                fails.extend([trouble] * 9)                                                                     # a run whose start fails there every time has failed after the third
                s.add([fable("never", n_concurrent=4, **({"isolation": "container"} if case == "takes no container" else {}))])
                rounds(6)
            q = s.parts["never"]
            assert q["status"] == "failed" and q["why"].startswith("it could not be started on any node (3 starts of it failed); the last try, on n1: ") and len(fails) == 6, (case, q, len(fails))
            assert [x["node"] for x in q["starts"]] == ["n1"] * 3 and all(x.get("not_started") for x in q["starts"]), q["starts"]
            assert ("never: a start of it has failed on every node that could take it (2 failed starts; after more than 2 the run has failed): it waits, and is tried again when a "
                    "node's pause is over") in said, said
        finally:
            s.st.unlock()
    d = T.scratch("fleet_rec_failed_start_none_forgiven")                                                       # (`restarts = 0`: no failed start is forgiven; the words for one)
    nf = made_up(d, ["n1"], fleet="restarts = 0\n")
    m = Machines(dict(n1=62))
    m.ask = lambda node, script, limit=None, ask=m.ask: trouble if "nohup setsid" in script else ask(node, script, limit)
    s = a_scheduler(d, nf)
    try:
        with m:
            s.add([fable("r", n_concurrent=4)])
            s.round()
            s.round()
        assert s.parts["r"]["status"] == "failed" and s.parts["r"]["why"].startswith("it could not be started on any node (1 start of it failed); the last try, on n1: "), s.parts["r"]
    finally:
        s.st.unlock()
    row = next(x for x in F.manual("Stopped and started again").splitlines() if x.startswith("| a start fails on a node |"))
    assert ("on every node that could take it (the nodes that take runs, without those that are known to lack what the run needs and those that have given no answer the last "
            "three times they were asked)") in row, row


def test_a_node_is_asked_again_what_a_kind_of_waiting_run_needs_as_the_manual_says():
    """The manual's word for `recheck` was "seconds after which a node is asked again what it holds". What a node holds
    (its runs) is asked once by each scheduler, in its first question. `recheck` is the time after which a node is
    asked again whether it has what a kind of run needs, and that is asked only for the kinds of the runs that wait."""
    assert "`recheck` (seconds after which a node is asked again whether it has what a kind of waiting run needs, 1800)" in F.flat(F.manual("The nodes file"))
    assert nodes.FLEET["recheck"] == 1800.0
    d = T.scratch("fleet_rec_recheck")
    nf = made_up(d, ["n1"])
    m = Machines(dict(n1=62))
    asked, ask = [], m.ask

    def noting(node, script, limit=None):
        words = shlex.split(script.splitlines()[-1])
        if "node-status" in words:
            asked.append(" ".join(w for w in ("--all", "--can") if w in words))
        return ask(node, script, limit)
    m.ask = noting
    s = a_scheduler(d, nf)
    try:
        with m:
            s.add([fable("a", n_concurrent=4)])
            s.round()
            assert asked == ["--all", "--can"] and len(m.started) == 1, (asked, m.started)                      # everything it holds; then what the kind of the waiting run needs
            del asked[:]
            s.round()
            s.round()
            assert asked == ["", ""], asked                                                                     # nothing waits: only the parts believed there are asked about
            s.add([fable("b", n_concurrent=4)])                                                                 # a run of the same kind waits: what the node said of the kind still holds
            s.round()
            assert asked == ["", "", ""] and len(m.started) == 2, (asked, m.started)
            s.add([fable("c", n_concurrent=4)])
            for known in s.data["nodes"]["n1"]["can"].values():
                known["t"] -= nodes.FLEET["recheck"] + 1                                                        # ... until `recheck` seconds are over
            s.round()
        assert asked == ["", "", "", "", "--can"] and len(m.started) == 3, (asked, m.started)
    finally:
        s.st.unlock()


def test_what_could_not_be_done_on_a_node_is_said():
    """Where the account that logs in to a docker node may not write or remove the files of a run (they belong to the
    account of the containers, and the nodes file names no `sudo`), the run comes home without worker.log, stays on the
    node, and an earlier container's words are lost at a restart. Each is said in the scheduler's record."""
    d = T.scratch("fleet_rec_said")
    nf = made_up(d, ["n1"])
    said = []
    s = a_scheduler(d, nf, said)
    try:
        s.add([fable("r")])
        s.new_part("r", s.runs["r"]["spec"])
        s.runs["r"]["parts"] = ["r"]
        s.parts["r"].update(status="finished", node="n1", sessions=53)
        s.arrived.put(("r", dict(ok=True, mode="light", units=71, bytes=5_000_000, sha256="0" * 64, removed=False, not_removed="exit code 1 (rm: cannot remove 'r': Permission denied)",
                                 no_worker_log=True)))
        s.collections()
        assert s.parts["r"]["status"] == "home" and s.parts["r"]["collected"]["removed_from_node"] is False
        assert len(said) == 2 and said[1].startswith("r: home from n1 (71 units; light, 5.0 MB); it could NOT be removed there (exit code 1 (rm: cannot remove 'r': Permission denied)): "
                                                     "it stays on the node; without worker.log: what the worker printed could not be written into the run's directory there"), said
        m = Machines(dict(n1=62))
        m.says["n1"] = "__dfb_nolog=1\n"                                                                        # what the start of a worker answers where the earlier container's words could not be kept
        s.add([fable("again")])
        s.new_part("again", s.runs["again"]["spec"])
        s.runs["again"]["parts"] = ["again"]
        s.parts["again"].update(node="n1", sessions=53)
        with m:
            s.launch("again")
        assert s.parts["again"]["status"] == "running" and said[-1].startswith("again: what the container of its earlier start on n1 printed could not be kept"), said
    finally:
        s.st.unlock()


def test_an_archive_that_could_not_be_removed_on_its_node_is_said():
    """The last step of bringing a run home removes its archive on the node. The answer to that was passed over: a node
    that gave no answer at that moment kept the archive without a word. The scheduler's record names it."""
    d = T.scratch("fleet_rec_archive_left")
    node = nodes.parse(dict(nodes=[dict(name="n1", run="ssh n1", fetch="scp n1:{src} {dst}", mode="native", checkout="/opt/bench", runs="/runs")]))["nodes"][0]
    kept, asked = remote.ask, []
    try:
        remote.ask = lambda node, script, limit=None: asked.append(script) or remote.Answer(None, None, "", "no answer within 60 s")
        res = collect._leave(node, "r", 60, os.path.join(d, "arrivals", "r.json"), None, dict(ok=True, mode="light", units=71, bytes=5_000_000, sha256="0" * 64))
    finally:
        remote.ask = kept
    assert (res["removed"], res["not_removed"], res["archive_left"]) == (False, None, "no answer (no answer within 60 s)") and len(asked) == 1 and ".outbox/r.light.tgz" in asked[0], (res, asked)
    said = []
    s = a_scheduler(d, made_up(d, ["n1"]), said)
    try:
        s.add([fable("r")])
        s.new_part("r", s.runs["r"]["spec"])
        s.runs["r"]["parts"] = ["r"]
        s.parts["r"].update(status="finished", node="n1", sessions=53)
        s.arrived.put(("r", res))
        s.collections()
        assert s.parts["r"]["status"] == "home" and said[-1] == ("r: home from n1 (71 units; light, 5.0 MB); its archive could NOT be removed there (no answer (no answer within 60 s)): it may lie "
                                                                 "in .outbox of the runs directory there"), said
    finally:
        s.st.unlock()
    assert "An archive that could not be removed on the node (the node gave no answer just then) is named in the scheduler's record." in F.flat(F.manual("Bringing runs home"))


if __name__ == "__main__":
    T.main(globals())
