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
"""The rounds of the fleet's scheduler.

    s = Scheduler(state, nodes_file="nodes.toml", home="runs")     # `state`: a State this process has locked (state.py)
    s.add(specs)                                                   # runs into the plan (descriptions as jobs.py makes them)
    code = s.loop()                                                # rounds, until every run is done, failed or stopped

A RUN of the plan is made as one or more PARTS. A part is what one worker (`dfb run`, under the part's name) makes on one
node: a whole run is its own single part; a run that was split has the parts NAME_part1ofN ... NAME_partNofN.

    part:   queued -> starting -> running -> finished -> home          also: failed; stopping -> stopped
    run:    queued -> running -> done                                  also: failed; stopped

A ROUND
    1. the nodes file is read again (it may be changed while runs are under way)
    2. what other commands ask for (stop, requeue, collect) is done
    3. every node is asked, all at once, each with a time limit: about itself (cores, disk, code) and the parts believed there
    4. each part is judged by what its node said: summary.json there -> finished; its worker alive -> under way; neither ->
       the worker is gone, and it is started again under the same name, where it continues with the targets not yet scored
       (at most `restarts` times, then the part has failed). A node that gave no answer has said nothing: its parts stay
       as they are, and nothing new is sent there.
    5. finished parts are brought home in the background (collect.py); those that have arrived are taken in
    6. a run whose parts are all home is put together (run.merge), counted (every evaluation unit of its selection),
       recorded (fleet.json in its directory) and is done
    7. waiting parts are placed (place.py) and started, one after the other

NOTHING IS LOST OR DONE TWICE. Every step is in state.json before the next one is taken. The intent to start a part is
saved before its node is asked, so a scheduler killed in between knows where to look; a start that is then found to
have started no worker says so in the record of starts (`not_started`). A scheduler that starts asks every
node for everything it holds, and takes a part it finds there (alive, finished or broken off) as placed there instead of
starting it somewhere else; a run that is whole at home is done, and so is a part that is whole at home when it is to
be fetched (where the bring that put it there was cut before its last step, the next one does that step: collect.py).
A part that was started before goes back to the node that holds what it made, with the settings its worker
was given there (the endpoint of a limit), and waits for that node rather than begin from nothing on another. The
settings are kept by node (`made`): a part with files on two nodes continues on each with those of its files there. They
are learnt from the node whatever the part does when the node says what it holds (a part that is under way elsewhere
by then stays where it is), and a part that is put back without a node of its own is looked for on every node first.
A start that got no answer and of which nothing was seen on its node counts as one that never reached it, and the part
waits again; where a node has room it is started again in that same round. That node is asked about the part until the
part is home, so a start that arrives late is found there. While the part waits it is taken from there, or goes there
again and continues, and is not begun a second time over what that start made; where the part is under way on another
node by then, the scheduler says so, and the worker that came late makes the run a second time until it is ended by
hand. On the part's own node the record of the run is the word: a part that is under way there at another endpoint than
its files were made at takes the endpoint of the record. The node a part waits for is asked about it in every round,
and the part does not leave it for a node where it merely broke off while its own node has said nothing of it.
A round that ends with an error is written to errors.log, and the next round goes on from the saved state.

The rule for sessions that are run a second time is the worker's (run.py); the scheduler has none.
"""
import fnmatch
import glob
import json
import os
import queue
import re
import shlex
import shutil
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from .. import __version__
from .. import config as C
from .. import datasets
from .. import run as R
from . import collect, nodes, place, remote
from .state import stamp

LIVE = ("starting", "running", "stopping")           # a part that holds session cores on its node
ENDED = ("home", "failed", "stopped")                # a part the scheduler has nothing more to do for
# What the record of a start says (`not_started`) that was asked for and started no worker: besides these two, the node's
# own word for why it refused (remote.why).
NEVER_REACHED, ALREADY_THERE = "it never reached the node", "a worker of the run was alive there already"
FOUND = "found there by the scheduler"               # the `why` of a record of starts that is no start: the scheduler took the run from a node that held it


def reached(starts, node):
    """A worker of the run, or files of it, are seen on a node. Where the record says of the last start that was asked
    for there that it never reached the node (judge), it had, after the node was asked: the mark is taken back. Left
    standing, the record said of the start that made the worker that it had started none. -> was a mark taken back?"""
    for start in reversed(starts):
        if start.get("node") == node:
            if start.get("not_started") == NEVER_REACHED:
                del start["not_started"]
                return True
            break
    return False


def sent_at(start, named):
    """The endpoint a start named for its worker: of the variables by which the limits tell their endpoints apart (named),
    those its command gives it (`--env NAME=VALUE`). None where the command cannot be read."""
    try:
        words = shlex.split(str(start.get("command") or ""))
    except ValueError:
        return None
    given = dict(w.split("=", 1) for flag, w in zip(words, words[1:]) if flag == "--env" and "=" in w)
    return {k: v for k, v in given.items() if k in named}


def credited(starts, node, made, named):
    """The record of the run on a node names the endpoint its files there were made at (made: its endpoint variables).
    Of the first starts that were sent to that node one after the other, the worker was made by one whose command names
    that endpoint: under a limit with endpoints and a start gap, a start that is taken for lost closes its own endpoint,
    and the next one is sent at another. Such a start has its mark taken back, and one that names another endpoint made
    no worker there, whatever was taken for granted when the worker was first seen. With the last start on the node
    always (reached), the record said of the start that had made the worker that it never reached the node, and of one
    whose worker was turned away that it had started the run.
    -> was a mark taken back; None where the commands do not tell (they name the same endpoint, or the record's is not
    among them): then the last start on the node is the one (reached)."""
    group = []
    for start in reversed(starts):
        if start.get("node") != node or start.get("why") == FOUND:
            continue
        if start.get("why") != "first start":                            # (a start that continued the run there: what was sent before it is settled)
            break
        if start.get("not_started") in (None, NEVER_REACHED):
            group.insert(0, start)
    ends = [sent_at(start, named) for start in group]
    mine = [start for start, at in zip(group, ends) if at == made]
    if None in ends or not mine or len(mine) == len(group):
        return None
    for start, at in zip(group, ends):
        if at != made and "not_started" not in start:
            start["not_started"] = NEVER_REACHED
    if all(start.get("not_started") for start in mine):
        del mine[-1]["not_started"]
        return True
    return False


def no_container(node):
    """What a node lacks for a run with container isolation, where the nodes file itself says that it takes none; None
    where the node has to be asked. A docker node gives the worker of such a run its Docker socket (`docker_socket`),
    and a node whose file says `false` there gives none."""
    if node["mode"] == "docker" and not node["docker_socket"]:
        return "a Docker socket for the worker of a run with container isolation (docker_socket = false in the nodes file)"
    return None


def selection(spec):
    """The targets a run folds, chosen as run.plan() chooses them: [(place in the dataset, record)]. (run.plan() itself is not
    asked: it also wants the reference structures and the agent program, which the scheduler's machine need not have.)"""
    records = list(enumerate(datasets.load(spec["dataset"])))
    only = spec.get("targets") or (datasets.subset(spec["dataset"], spec["subset"]) if spec.get("subset") else None)
    if only:
        records = [(k, r) for k, r in records if r["target"] in set(only)]
    if spec.get("shard"):
        i, n = spec["shard"]
        records = [kr for j, kr in enumerate(records) if j % n == i - 1]
    return records


def expected(spec):
    """What a finished run of this description must hold: its evaluation units, its targets, and what its run.json says."""
    sel = selection(spec)
    head = dict(harness=place.agent_name(spec["agent"]), model=spec["model"], dataset=spec["dataset"], setting=spec["setting"], evaluators=list(spec["evaluators"]),
                minutes=spec["minutes"])
    if spec.get("effort"):
        head["effort"] = spec["effort"]
    if spec.get("isolation"):                                            # part of what a run is: the same name under the other isolation is another test
        head["isolation"] = spec["isolation"]
    return dict(units=[u["unit"] for _, r in sel for u in r["units"]], targets=[r["target"] for _, r in sel], head=head)


# What a description stands for that was written before a field existed (a state made by an earlier form of the code): the
# same job file read again names the field, and the run is the same run.
BEFORE = dict(isolation="sandbox")


def whole_there(r, p):
    """Does a node hold the whole of a part: a summary, and no fewer lines in units.jsonl than the part has evaluation units?
    r: what the node said of the run (nodeside.run_status). A finished run of the same name with fewer targets (a first
    look with --targets) has a summary too; taken for the part finished, it was fetched, refused at home for its missing
    units, and failed. It is a part that is not finished: its worker, started there, folds the rest."""
    return bool(r.get("summary")) and (r.get("units") is None or r["units"] >= p["units"])


def left_by_merge(d):
    """What a merge that was cut before it gave the whole `d` its name left beside it: NAME.merging.PID, where run.merge
    writes the whole first. -> the paths of those whose process is no more (or is this one: a number that came round
    again). Such a directory stayed for good, and the tables listed it as a copy of the run. One whose process is alive
    may be a `dfb merge` of the same run by hand, and is left alone."""
    out = []
    for path in glob.glob(glob.escape(d) + ".merging.*"):
        pid = path.rsplit(".", 1)[1]
        if not pid.isdigit() or int(pid) < 1:
            continue
        try:
            os.kill(int(pid), 0)
            alive = int(pid) != os.getpid()
        except PermissionError:                                          # (a process of another account)
            alive = True
        except (OSError, OverflowError):
            alive = False
        if not alive:
            out.append(path)
    return out


def link_parts(home, name, parts):
    """In a run that was put together from parts (run.merge: its session directories are links into the parts), link what
    the parts' session directories hold and the whole does not link yet, under the names run.merge gives them. -> how
    many links were added. A part that came home light has no working directory for a session without a model, and
    none of an earlier attempt: when it came home again with everything (`dfb fleet collect --full`), the whole had no
    way to them. Nothing the whole holds is replaced or renamed, and the whole is never merged anew: a session that was
    run again by hand in the whole (docs/scaling.md) has its lines there and nowhere else. Such a session, whose links
    into the part the second attempt put aside under other names (tNNN*.attemptK), is left as it is."""
    sessions, top = os.path.join(home, name, "sessions"), os.path.realpath(home)
    with open(os.path.join(home, name, "targets.json")) as f:
        mine = {t: s for s, t in json.load(f).items()}                   # the whole's session of each target
    leads = {os.path.realpath(os.path.join(sessions, e)): e for e in os.listdir(sessions) if os.path.islink(os.path.join(sessions, e))}      # where a link of the whole leads: its name
    added = 0
    for part in parts:
        there = os.path.join(home, part, "sessions")
        if not os.path.isdir(there):
            continue
        with open(os.path.join(home, part, "targets.json")) as f:
            where = json.load(f)
        entries = sorted(os.listdir(there))
        for s, t in sorted(where.items()):
            if t not in mine:
                continue
            names = {os.path.realpath(os.path.join(there, e)): mine[t] + e[len(s):] for e in entries if e == s or e.startswith(s + ".")}
            if any(leads.get(real, new) != new for real, new in names.items()):
                continue
            for real, new in names.items():
                if real not in leads and not os.path.lexists(os.path.join(sessions, new)):
                    os.symlink(os.path.relpath(real, os.path.join(top, name, "sessions")) if real.startswith(top + os.sep) else real, os.path.join(sessions, new))
                    added += 1
    return added


class Scheduler:
    def __init__(self, state, nodes_file=None, home=None, say=None, full=None, dry=False):
        """full: bring runs home with the sessions' working directories (`dfb fleet run --full`); False: without; None: as
        the state says. What is given is kept in the state, as the nodes file is: a scheduler that was started again
        without the option (`dfb fleet run --nodes FILE`, a round from a timer) brought the runs that were left home
        light, and where a node removes what is home, their working directories were gone for good."""
        self.st, self.dry = state, dry
        self.say = say or (lambda text: print(time.strftime("%H:%M:%S ") + text, flush=True))
        self.data = state.load()
        if not self.data:
            self.data = dict(format=1, home=os.path.abspath(home or C.RUNS), nodes_file=None, created=stamp(), round=dict(n=0, t=None), runs={}, parts={}, nodes={}, limits={})
        elif self.data.get("format") != 1:
            raise SystemExit(f"{state.path('state.json')} is of a form this version does not know (format {self.data.get('format')!r}): use the version that made it, or another --state")
        elif home and os.path.abspath(home) != self.data["home"]:
            raise SystemExit(f"this state brings its runs home to {self.data['home']}, not to {os.path.abspath(home)}: give the same -o, or another --state")
        if nodes_file:
            self.data["nodes_file"] = os.path.abspath(nodes_file)
        if not self.data.get("nodes_file"):
            raise SystemExit("which machines? Name the nodes file: --nodes FILE (configs/nodes.example.toml is a pattern)")
        if full is not None:
            self.data["full"] = bool(full)
        self.full = bool(self.data.get("full"))
        self.home = self.data["home"]
        self.cfg = nodes.load(self.data["nodes_file"])
        if not dry:
            os.makedirs(self.home, exist_ok=True)
            shutil.rmtree(self.st.path("incoming"), ignore_errors=True)   # what a scheduler that was killed while a run came in left half done (this one holds the lock)
        self.heard, self.quit = set(), False                             # the nodes that have answered this process: a node is asked for everything it holds once
                                                                         # (the set is emptied when runs without a node of their own are put back: requeue)
        self.asked = set()                                               # the nodes this process has asked at all
        self.collecting, self.arrived = {}, queue.Queue()                # parts being brought home; what the threads that bring them report
        self.passive = False                                             # True: look and fetch, start nothing (a `dfb fleet collect` beside no scheduler)
        self._said = {}

    runs = property(lambda self: self.data["runs"])
    parts = property(lambda self: self.data["parts"])

    # ---------------------------------------------------------------------------------------- writing down
    def save(self):
        if not self.dry:
            self.st.save(self.data)

    def note(self, kind, text, **fields):
        if not self.dry:
            self.st.event(kind, text=text, **fields)
        self.say(text)

    def once(self, key, kind, text, **fields):
        """Say a thing when it becomes so, not again in every round (until its key is forgotten)."""
        if key not in self._said:
            self._said[key] = text
            self.note(kind, text, **fields)

    def changed(self, key, kind, text, **fields):
        """Say a thing whenever its words have changed."""
        if self._said.get(key) != text:
            self._said[key] = text
            self.note(kind, text, **fields)

    # ---------------------------------------------------------------------------------------- the plan
    def add(self, specs):
        """Put runs into the plan. A run of a name that is there already must be the same run; it is not added twice."""
        new = 0
        for s in specs:
            spec = json.loads(json.dumps(dict(s)))
            split = bool(spec.pop("split", False))
            name = spec["name"]
            known = self.runs.get(name)
            if known:
                differ = sorted(k for k in set(known["spec"]) | set(spec) if known["spec"].get(k, BEFORE.get(k)) != spec.get(k, BEFORE.get(k)))
                if differ:
                    raise SystemExit(f"a run named {name} is in this state already, with another {', '.join(differ)}: give the new run another name, or use another --state")
                continue
            if name in self.parts:
                raise SystemExit(f"{name} is the name of a part of another run in this state: give the run another name")
            sel = selection(spec)
            if not sel:
                raise SystemExit(f"{name}: no target to fold (the dataset {spec['dataset']} with its targets / subset / shard is empty)")
            self.runs[name] = dict(spec=spec, split=split, targets=len(sel), units=sum(len(r["units"]) for _, r in sel), status="queued", parts=None, why="", added=stamp())
            new += 1
        self.at_home()
        if new:
            self.note("plan", f"{new} runs added to the plan ({len(self.runs)} in all)")
        self.save()
        return new

    def at_home(self):
        """A run that is whole at home is done, whatever the state says: a state that was lost is found again in the runs."""
        for name, run in self.runs.items():
            if run["status"] != "queued" or run["parts"] is not None or not os.path.isfile(os.path.join(self.home, name, "summary.json")):
                continue
            ok, why, n = collect.verify(os.path.join(self.home, name), expected(run["spec"]))
            if ok:
                run.update(status="done", parts=[], done=stamp(), found_at_home=True, why="")
                self.note("done", f"{name}: whole at home already ({n} units): not run again", run=name)
            elif "another test" in why:
                raise SystemExit(f"{os.path.join(self.home, name)}: {why}. Give the new run another name, or move that directory away.")

    def new_part(self, run, spec):
        sel = selection(spec)
        p = dict(run=run, spec=spec, targets=len(sel), units=sum(len(r["units"]) for _, r in sel), status="queued", node=None, sessions=None, env=dict(spec.get("env") or {}),
                 start_gap=None, limits=[], starts=[], restarts=0, avoid=[], prefer=None, why="", progress={}, collect=dict(failures=0, next=0))
        d = os.path.join(self.home, spec["name"])
        if os.path.isfile(os.path.join(d, "summary.json")) and collect.verify(d, expected(spec))[0]:
            p.update(status="home", collected=dict(t=stamp(), mode="found at home"))
        self.parts[spec["name"]] = p
        return p

    def unplace(self, p, **more):
        """A part goes back to the queue. The settings its worker was given (`env`: its job file's, and the endpoint chosen for
        it under a limit) stay with it for as long as a node holds files that were made with them (`prefer`): the worker
        that continues a run refuses another endpoint than the one the run was begun at (run.py: "another test"). Set
        back to the job file's, a run that was stopped and put back got the endpoint that happened to be least used, was
        refused by its own worker three times, and failed. (Where the start that did not take was on another node than
        the one that holds its files, `env` is that other node's: what its own node's files were made with is in `made`,
        and holds there. place.settings.)"""
        p.update(status="queued", node=None, sessions=None, limits=[], **more)
        if not p.get("prefer"):
            p["env"] = dict(p["spec"].get("env") or {})

    def lost(self, name):
        """Why a node will not be heard of again, as far as the nodes file says: it is not in the file any more, or it is
        set aside there (`ready = false`) and gives no answer. None: it may answer yet."""
        node = nodes.find(self.cfg, name)
        if node is None:
            return "it is not in the nodes file any more"
        if not node["ready"] and self.data["nodes"].get(name, {}).get("silent"):
            return "it is set aside in the nodes file (ready = false) and gives no answer"
        return None

    def sizes(self, spec=None):
        """The session cores of the nodes a run can be made on: the ready ones that have answered; for a run with container
        isolation without those the nodes file rules out for it (a node that takes no such run has no cores for it), as
        long as any other is left. A run is split, and takes what the largest node has, by these."""
        known = self.data["nodes"]
        heard = [n for n in self.cfg["nodes"] if n["ready"] and known.get(n["name"], {}).get("cores")]
        every = [(n, min(known[n["name"]]["cores"], n["sessions"] or known[n["name"]]["cores"])) for n in heard]
        mine = [c for n, c in every if not (spec and place.isolation(spec) == place.CONTAINER and no_container(n))]
        return mine or [c for _, c in every]

    def decide(self):
        """Runs that are not yet parts become parts: one (the run itself), or several when the run is split (place.py)."""
        cfg, known = self.cfg, self.data["nodes"]
        ready = [n for n in cfg["nodes"] if n["ready"]]
        sizes = self.sizes()
        unheard = [n["name"] for n in ready if not known.get(n["name"], {}).get("cores") and known.get(n["name"], {}).get("silent", 0) < 3]
        if not sizes:
            return
        for name, run in self.runs.items():
            if run["parts"] is not None or run["status"] != "queued":
                continue
            wide = cfg["fleet"]["split"]
            may = run.get("split") or wide is True or (isinstance(wide, list) and any(fnmatch.fnmatchcase(name, w) for w in wide))
            caps = self.sizes(run["spec"])
            asks = dict(spec=run["spec"], targets=run["targets"], split=may)
            n = place.split_into(asks, caps, cfg["limits"])
            # A node that has not answered yet may be the one large enough: no split before it is heard. And none is decided
            # by ONE node's answer: nothing is split over one node, so a run that asked for more than that node had was
            # started whole there and stayed so. It waits if nodes like the largest one heard would have it split.
            if unheard and (n or place.split_into(asks, caps + [max(caps)] * len(unheard), cfg["limits"])):
                run["why"] = f"waits for the first answer of {', '.join(unheard)} before it is split"
                continue
            specs = place.part_specs(run["spec"], n, run["targets"]) if n else [run["spec"]]
            taken = [s["name"] for s in specs if n and (s["name"] in self.parts or s["name"] in self.runs)]
            if taken:
                run.update(status="failed", why=f"its parts would have the names of other runs ({', '.join(taken)}): give those runs other names")
                self.note("failed", f"{name} FAILED: {run['why']}", run=name)
                continue
            for s in specs:
                self.new_part(name, s)
            run.update(parts=[s["name"] for s in specs], why="")
            if n:
                self.note("split", f"{name} is split into {n} parts: it asks for {run['spec'].get('n_concurrent') or run['targets']} sessions at a time, "
                                   f"the largest node has {max(caps)} session cores", run=name, parts=run["parts"])
            self.save()

    # ---------------------------------------------------------------------------------------- asking the nodes
    def reload(self):
        try:
            self.cfg = nodes.load(self.data["nodes_file"])
            self._said.pop("nodes file", None)
        except SystemExit as ex:
            self.changed("nodes file", "error", f"the nodes file cannot be used as it is now ({ex}): going on with what it said before")

    def watch(self):
        """Ask every node about itself and the parts believed there. -> {node: what it said, or None for no usable answer}.
        A node that answers is then asked what each kind of waiting run lacks there, where that is not known or old: a
        second, longer question, so that a node that does not answer costs only the first, short one."""
        cfg, now = self.cfg, time.time()
        there, awaited, marked = {}, set(), {}
        for name, p in self.parts.items():
            if p["status"] in LIVE and p.get("node"):
                there.setdefault(p["node"], []).append(name)
            elif p["status"] == "finished" and p.get("node"):
                awaited.add(p["node"])
            if p["status"] != "home":
                # A start of which nothing was seen on its node may arrive yet (a slow connection): the nodes of such starts
                # are asked about the part until it is home. While the part waits, what has come there is taken as a run
                # that is found (adopt). Not asked, a start that arrived late and broke off left files the scheduler did
                # not know of: the part was started there again at the endpoint that was the least used by then, and its
                # worker refused it. Where the part is under way on another node by then (it is placed again in the round
                # that judges its start), what has come is said (elsewhere). Not asked, the run was made a second time
                # on the first node, in full, and nothing was said.
                # While the part waits, the node that holds its files (`prefer`) is asked about it in every round, and so
                # are the nodes that are still to be weighed against that one (`weigh`: adopt, elsewhere): adopt takes the
                # node that holds the most. Asked alone, the node of a late start was the only one to say that it holds
                # the run, and the part went there first and left behind what it had scored. Not asked, the part's own
                # node did not say what no round had seen there yet: the record of a worker that was found before it
                # had written one, and stopped (the part went back at no endpoint); or a worker that was alive there
                # after all, from a start over its files that had arrived late, after the part had failed (put back,
                # the part waited for the session cores its own worker held).
                late = [start["node"] for start in p["starts"] if start.get("not_started") == NEVER_REACHED]
                back = (p.get("weigh") or []) + ([p["prefer"]] if p.get("prefer") else []) if p["status"] == "queued" else []
                for node in late + back:
                    if node != p.get("node") and name not in marked.get(node, []):
                        marked.setdefault(node, []).append(name)
        ask = {}
        for node in cfg["nodes"]:
            name = node["name"]
            known = self.data["nodes"].setdefault(name, {})
            # A node that is set aside is asked for as long as something of the plan is on it: a part under way, or one that
            # has finished there and is not home yet. Not asked while only a finished run was left on it, a machine that was
            # deleted then never counted as silent, and `requeue` could not give its run up there (lost).
            # And it is asked once by a state that has never heard it: a scheduler without its state (lost, or another
            # --state) did not find the run that was under way on a node set aside, and started the same run on another.
            # Three times at most while it gives no answer (decide() waits as long for a node): a machine that was set aside
            # because it is gone was asked by every scheduler that started (`--once` from a timer), each round waiting for it.
            unheard = not known.get("seen") and known.get("silent", 0) < 3 and name not in self.asked and now >= known.get("ask_again", 0)
            if not (node["ready"] or name in there or name in awaited or unheard):
                continue
            if name in self.asked and known.get("silent") and now < known.get("ask_again", 0):
                continue                                                 # a node that keeps silent is asked less and less often: every round waits for the slowest answer
            self.asked.add(name)
            ask[name] = (node, remote.status(node, there.get(name, []) + marked.get(name, []), everything=name not in self.heard), node["timeout"])
        for name in sorted(set(there) - {n["name"] for n in cfg["nodes"]}):
            self.once(("left", name), "node", f"{name} is not in the nodes file any more: its parts ({', '.join(there[name])}) cannot be watched until it is back there "
                                              f"(a machine that is gone for good: `dfb fleet requeue {' '.join(there[name])}` gives them up there, and they go to other nodes)")
        with ThreadPoolExecutor(max(1, int(cfg["fleet"]["parallel"]))) as ex:
            answers = dict(zip(ask, ex.map(lambda v: remote.ask(v[0], v[1], v[2]), ask.values())))
        facts = {}
        for name, a in answers.items():
            known = self.data["nodes"][name]
            f = remote.read_status(ask[name][0], a)
            if f is None:
                known["silent"] = known.get("silent", 0) + 1
                known["ask_again"] = now + min(600.0, float(cfg["fleet"]["round"]) * 2 ** min(known["silent"] - 1, 12))
                known["why"] = remote.why(a) if a.ok is not True else "its answer could not be read: " + remote.tail(a.out)
                self.once(("silent", name), "silent", f"{name} gives no answer ({known['why']}): nothing new is sent there, and its parts stay as they are", node=name)
                facts[name] = None
                continue
            if known.get("silent"):
                self._said.pop(("silent", name), None)
                self.note("answers", f"{name} answers again", node=name)
            self.heard.add(name)
            n = f["node"]
            if n.get("version") != __version__:
                self.once(("version", name), "node", f"{name} holds dfb {n.get('version')}, this machine {__version__}: results of different versions should not be put side by side "
                                                     "without saying so", node=name)
            known.update(silent=0, why="", seen=now, cores=n.get("cores"), free=n.get("free"), free_gb=n.get("free_gb"), version=n.get("version"), code=n.get("code"),
                         image_id=n.get("image_id"), landlock=n.get("landlock"), mode=ask[name][0]["mode"])
            facts[name] = f
        waiting = [p["spec"] for p in self.parts.values() if p["status"] == "queued"] + [r["spec"] for r in self.runs.values() if r["parts"] is None and r["status"] == "queued"]
        kinds = {place.kind_key(place.kind(x)): place.kind(x) for x in waiting}
        more = {}
        for name, f in facts.items():
            node, known = ask[name][0], self.data["nodes"][name]
            can = [k for key, k in kinds.items() if now - ((known.get("can") or {}).get(key) or {}).get("t", 0) > cfg["fleet"]["recheck"]
                   and not (place.CONTAINER in k[4:] and no_container(node))]       # (what the nodes file rules out for a node is not asked of it)
            if f and node["ready"] and can:
                more[name] = (node, remote.status(node, (), can=can), node["timeout"] + 20 * len(can))
        if more:
            with ThreadPoolExecutor(max(1, int(cfg["fleet"]["parallel"]))) as ex:
                answers = dict(zip(more, ex.map(lambda v: remote.ask(v[0], v[1], v[2]), more.values())))
            for name, a in answers.items():
                f = remote.read_status(more[name][0], a)
                if f is None:
                    self.once(("can", name), "node", f"{name} did not say whether it has what the waiting runs need ({remote.why(a)}): asked again in the next round", node=name)
                    continue
                self._said.pop(("can", name), None)
                for c in f["node"].get("can") or []:
                    self.data["nodes"][name].setdefault("can", {})[place.kind_key(c["kind"])] = dict(lacks=c["lacks"], t=now)
        return facts

    def adopt(self, facts):
        """What the nodes really hold. A run or part of the plan that a node has (its worker alive, or its files there) and
        that the state does not place anywhere is taken as placed there. A node says everything it holds in its first
        answer to a scheduler (and once more after runs were put back that have no node of their own: requeue); later it
        is asked only about the parts believed there, about the parts that wait to go back to it, and about the parts of
        which a start was sent to it and never seen there (watch: such a start may arrive yet). Of the nodes that hold a
        waiting part the one that holds the most is taken: one where its worker is alive, then one where it is finished
        and whole, then the one with the most targets scored, and of two with as many the part's own. A part that waits
        for its own node is not moved to another where it merely broke off while its own has said nothing of it in this
        round: the two are weighed when both have answered. Of a part that does not wait, what a node holds is kept for
        later (elsewhere)."""
        seen = {}
        for node, f in facts.items():
            for name, r in (f["runs"] if f else {}).items():
                if r.get("exists") or r.get("alive"):
                    seen.setdefault(name, []).append((node, r))
        for name, run in self.runs.items():
            if run["parts"] is not None or run["status"] != "queued":
                continue
            counts = {int(m.group(1)) for x in seen for m in [re.fullmatch(re.escape(name) + r"_part\d+of(\d+)", x)] if m}
            if name in seen:
                self.new_part(name, run["spec"])
                run["parts"] = [name]
            elif len(counts) == 1:                                       # an earlier scheduler split it: the same split again
                specs = place.part_specs(run["spec"], counts.pop(), run["targets"])
                for s in specs:
                    self.new_part(name, s)
                run["parts"] = [s["name"] for s in specs]
        now = time.time()
        for name, p in self.parts.items():
            if name not in seen:
                continue
            if p["status"] != "queued":
                self.elsewhere(name, seen[name])
                continue
            # Of two nodes with as many targets scored (none, in the first hours of a run) the part's own: the first in the nodes
            # file was taken, and a part left the node where 53 of its sessions were under way for the five of a late start.
            node, r = max(seen[name], key=lambda x: (bool(x[1].get("alive")), whole_there(x[1], p), x[1].get("scored") or 0, x[0] == p.get("prefer")))
            own = p.get("prefer") if p.get("holds", True) and (nodes.find(self.cfg, p.get("prefer")) or {}).get("ready") else None
            if own and own != node and name not in ((facts.get(own) or {}).get("runs") or {}) and not r.get("alive") and not whole_there(r, p):
                # The node the part waits for (it holds sessions of the part, and takes runs) has said nothing of the part in
                # this round: it gave no answer, or was not asked. What broke off on another node is not weighed against a
                # node that has said nothing. The part goes on waiting, as it does when it is placed; what the other nodes
                # hold is kept (elsewhere), and they are asked about the part again, with its own node, until that one has
                # answered (`weigh`, watch): then the node that holds the most is taken. Taken at once, a part left the
                # twenty targets it had scored on its node for the one target of a late start, after one lost answer.
                p["weigh"] = sorted(set(p.get("weigh") or []) | {x[0] for x in seen[name]})
                self.elsewhere(name, seen[name])
                self.save()
                continue
            if p.pop("weigh", None):
                self.save()
            self.made_at(name, node, r)
            self.arrived_on(p, node, r)
            stays = p.get("prefer") == node and not r.get("alive") and not whole_there(r, p)      # (the part waits on for its own node: no line below names the others)
            for other, there in seen[name]:                              # on more nodes than one: what its files on the others were made with is kept too, for the
                if other == node:                                        # day it goes to one of them (place.settings). Its worker there refuses any other
                    continue
                new = isinstance(there.get("endpoint_env"), dict) and other not in (p.get("made") or {})
                if isinstance(there.get("endpoint_env"), dict):
                    p.setdefault("made", {})[other] = self.recorded(p, there)[0]
                late = self.arrived_on(p, other, there)                  # (a start that was sent there and never seen has arrived: watch asks that node while the part waits)
                if late or (new and stays):
                    # Said when it is first seen. (Where the worker of a late start is alive there, "left alone" was all that was
                    # said: of a worker that makes the run a second time, that no limit counts, on a node that is not asked
                    # about the part again. And of a node that holds less than the part's own, nothing was said.)
                    self.note("found", f"{name} is on {other} too, from "
                                       + ("a start that arrived there after it was taken for one that never reached the node: " if late else "an earlier start: ")
                                       + (f"its worker is alive there, and makes the run a second time until it is ended by hand (`dfb node-stop {name}` on {other}) "
                                          if there.get("alive") else "left alone ")
                                       + f"(the run goes to {node}, which holds it too). If the run goes to {other} later, it continues those files, at the endpoint they "
                                         f"were made at", part=name, node=other)
                    self.save()
            also = f"; also on {', '.join(x[0] for x in seen[name] if x[0] != node)}, left alone" if len(seen[name]) > 1 else ""
            if not r.get("alive") and not whole_there(r, p):             # it broke off there, or a smaller run of its name was made there: it goes there again
                if p.get("prefer") != node:                              # when it is placed, and continues
                    p.update(prefer=node, holds=int(r.get("sessions") or 0))
                    p["progress"] = dict({k: r.get(k) for k in ("targets", "units", "scored", "sessions", "ended", "with_model", "cost_usd", "attempts")}, seen=now)
                    what = (f"is on {node} with {r.get('units')} of its {p['units']} evaluation units (a run of its name with fewer targets was made there)" if r.get("summary")
                            else f"broke off on {node} earlier")
                    self.note("found", f"{name} {what}: it is sent there again first, where it continues{also}", part=name, node=node)
                    self.save()
                continue
            # Counted as placing counts a part there (place.one): at most what its limits allow and what the node has for
            # sessions (its cores, and `sessions` in the nodes file), with the start gap of its limits. What its worker was
            # really given is on no record of the node; this is what a scheduler with the same nodes file gave it. Counted
            # by the run's own number or the node's cores alone, a run under a limit of 24 sessions was counted at 53 by a
            # scheduler that had lost its state, and when its worker was gone it was started again with 53 at a time and
            # without the limit's start gap.
            at, mine = nodes.find(self.cfg, node), [x for x in self.cfg["limits"] if place.matches(x, p["spec"])]
            cores = self.data["nodes"].get(node, {}).get("cores") or p["targets"]
            capacity = min(cores, (at or {}).get("sessions") or cores)
            k = place.sessions(dict(spec=p["spec"], targets=p["targets"], largest=capacity), capacity, min((x["max_sessions"] for x in mine), default=None))
            p.update(node=node, status="running", sessions=k, start_gap=place.start_gap(p["spec"], mine), last_start=now - 1e9, why="")
            p["starts"].append(dict(t=stamp(now), node=node, why=FOUND))
            self.note("found", f"{name} is on {node} already ({'its worker is alive' if r.get('alive') else 'it is finished'}): taken from there{also}", part=name, node=node)
            self.save()

    def arrived_on(self, p, node, r):
        """A worker of a part, or files of it, are seen on a node (r: what the node said of the run): the start that was
        sent there and taken for one that never reached it had arrived. -> was a mark taken back? By the endpoint of the
        run's record there, where the record is there and the starts on that node named different endpoints (credited);
        else from the last start on the node (reached)."""
        took = credited(p["starts"], node, self.recorded(p, r)[2], self.named()) if isinstance(r.get("endpoint_env"), dict) else None
        return reached(p["starts"], node) if took is None else took

    def named(self):
        """The variables by which the limits tell their endpoints apart."""
        return {k for x in self.cfg["limits"] for e in x["endpoints"] for k in e}

    def elsewhere(self, name, held):
        """A part that does not wait, and the nodes that say they hold it (held: [(node, what it said of the run)]). It
        stays where the state has it; what its files on those nodes were made with is kept by the node's name (`made`),
        as it is for a part that waits (adopt), for the day the part goes there (place.settings). A node says everything
        it holds once, in its first answer. Of a part that was under way or had ended somewhere else at that moment
        nothing was kept: when it waited again later (its own node was given up) it went to that node as to any other,
        with its job file's endpoint over files made at another, and its worker refused it there, start after start.
        The record of the run on a node is the word: it stands also in the place of what an earlier scheduler wrote down
        for that node, and for the node a part is under way on, which says the record in every round: a worker that was
        started there at another endpoint than its files were made at is refused (run.py), and with the scheduler's own
        word kept for that node the part failed there again every time it was put back. That another node than the
        part's own holds the run is said when it is first seen: a worker that is alive there makes the run a second time.
        It is said too when a start that was sent to such a node, and taken for one that never reached it, has arrived
        there (watch asks that node until the part is home), and the mark of that start is taken back. A part is placed
        again in the round that judges its start: the start that came late then made the run a second time, on another
        node, in full, and nothing was said.
        A part that waits comes here only where it stays with the node it waits for (adopt)."""
        p = self.parts[name]
        for node, r in held:
            if not isinstance(r.get("endpoint_env"), dict):
                continue
            new = node not in (p.get("made") or {})
            p.setdefault("made", {})[node] = self.recorded(p, r)[0]
            late = node != p.get("node") and self.arrived_on(p, node, r)
            if late:                                                     # (what it made there is weighed against the part's own node when the part waits: watch, adopt)
                p["weigh"] = sorted(set(p.get("weigh") or []) | {node})
            if (new or late) and node != p.get("node"):
                has = (f"the scheduler has the run on {p['node']}" if p.get("node") else
                       f"the run waits for {p['prefer']}, which holds what it made and has said nothing of it in this round: the two are weighed when it has"
                       if p["status"] == "queued" and p.get("prefer") else "the scheduler has the run on no node")
                came = " (a start that arrived after it was taken for one that never reached the node)" if late else ""
                self.note("found", f"{name} is on {node}{' too' if p.get('node') else ''}, "
                          + (f"its worker alive there{came}: left alone ({has}; `dfb node-stop {name}` on {node} ends the one there)" if r.get("alive")
                             else f"finished and whole there{came}: left alone ({has})" if whole_there(r, p)
                             else f"from {'a start that arrived there after it was taken for one that never reached the node' if late else 'an earlier start'}: left alone ({has})")
                          + f". If the run goes to {node} later, it continues those files, at the endpoint they were made at", part=name, node=node)
            if new or late:
                self.save()

    def made_at(self, name, node, r):
        """A part that a node holds is counted, and started again, at the endpoint its files there were made at: what the
        run's own record on the node says (`endpoint_env`) of the variables by which the limits tell their endpoints apart.
        r: what the node said of the run. Taken without it, its sessions were counted at no endpoint, a full endpoint was
        given further runs, and a restart of the run got another endpoint, which its worker refuses.
        The record holds also where the job file names another endpoint for the run (a job file that was changed, a run
        begun by hand): a run is made at one endpoint. With the job file's word in its place, a run that was alive at
        one endpoint was counted at the other, which was then given fewer runs than it had room for and the first more;
        and one that had broken off was started again at the other, refused by its own worker each time, and failed.
        That the two differ is said. Everything else the job file says of the run stays. The same where the record names
        none and the job file one (a run begun before its job file named an endpoint): it goes on at none (place.under).
        A worker that has not written its record yet (found in its first seconds) names no endpoint: the part is marked,
        and the record is looked for in every round until it is there (judge; and watch, while the part waits to go back
        to its node).
        Of those variables the record is the whole word: one that the part carries from a start on another node (the
        endpoint chosen for it there) and that the record does not name is not given to the worker here either. And what
        the files on this node were made with is kept by the node's name (`made`), for the day the part comes back to it
        from another node (place.settings)."""
        p = self.parts[name]
        p["env"], known, made, asked, other = self.recorded(p, r)
        if known:
            p.pop("endpoint_unknown", None)
            p.setdefault("made", {})[node] = dict(p["env"])
        else:
            p["endpoint_unknown"] = True
        p["limits"] = [[x["name"], place.endpoint(x, p["env"]) or ""] for x in self.cfg["limits"] if place.matches(x, p["spec"])]
        if other:
            at = place.endpoint_key({k: made[k] for k in other if k in made})
            self.once(("endpoint", name), "found", f"{name} was made at {at or 'no endpoint'} on {node}, and its job file names {place.endpoint_key({k: asked[k] for k in other})}: "
                                                   + ("a run is made at one endpoint, so it stays at the one it has, and is counted there" if at else
                                                      "a run goes on as it was begun, so it stays at none, and is counted so"), part=name, node=node)

    def at_another_endpoint(self, p, r):
        """Does the record of the run on a node (r: what the node said of the run) name another endpoint than the part has?"""
        return self.recorded(p, r)[2] != {k: str(v) for k, v in p["env"].items() if k in self.named()}

    def recorded(self, p, r):
        """The settings of a part's worker on a node that holds files of it, by the run's own record there. r: what the node
        said of the run. -> (the settings: those the part has and its job file names, with the variables by which the
        limits tell their endpoints apart as the record has them; is the record there; its endpoint variables; the job
        file's settings; the endpoint variables in which the job file says otherwise)."""
        there, known = r.get("endpoint_env"), isinstance(r.get("endpoint_env"), dict)
        named = {k for x in self.cfg["limits"] for e in x["endpoints"] for k in e}
        asked = {k: str(v) for k, v in (p["spec"].get("env") or {}).items()}
        made = {k: str(v) for k, v in (there if known else {}).items() if k in named}
        other = sorted(k for k in named if known and k in asked and made.get(k) != asked[k])
        return dict({k: v for k, v in dict(p["env"], **asked).items() if not (known and k in named)}, **made), known, made, asked, other

    # ---------------------------------------------------------------------------------------- judging what the nodes said
    def judge(self, facts):
        now, grace = time.time(), float(self.cfg["fleet"]["grace"])
        self.adopt(facts)
        for name, p in list(self.parts.items()):
            if p["status"] not in LIVE or not facts.get(p["node"]):
                continue
            r = facts[p["node"]]["runs"].get(name) or dict(exists=False, summary=False, alive=False)
            alive, before = bool(r.get("alive")), p["status"]
            p["progress"] = dict({k: r.get(k) for k in ("targets", "units", "scored", "sessions", "ended", "with_model", "cost_usd", "attempts")}, seen=now)
            if isinstance(r.get("endpoint_env"), dict) and (p.get("endpoint_unknown") or self.at_another_endpoint(p, r)):
                # Found before its worker had written its record: the record is there now. Or the record names another endpoint
                # than the part was given: the worker there is of another start (one that arrived late, after the part was
                # asked for again at another endpoint), or the worker that was started over those files has refused them
                # (run.py). The record is the word: the part is counted, and started again, at its endpoint. Left as given,
                # the run was counted at an endpoint none of its sessions went to, and when its worker was gone it was
                # started again there, refused `restarts` times, and failed.
                if not p.get("endpoint_unknown"):
                    made, given = self.recorded(p, r)[2], {k: str(v) for k, v in p["env"].items() if k in self.named()}
                    self.note("found", f"{name} was made at {place.endpoint_key(made) or 'no endpoint'} on {p['node']}, and the scheduler had it under way there at "
                                       f"{place.endpoint_key(given) or 'none'} (a start that arrived late holds the run, or its worker refused the other endpoint): "
                                       "the record of the run is the word, so it is counted, and started again, at the endpoint of its files", part=name, node=p["node"])
                self.made_at(name, p["node"], r)
                credited(p["starts"], p["node"], self.recorded(p, r)[2], self.named())      # (the marks of its starts there follow the record)
                self.save()
            if p["status"] == "stopping":
                if alive or place.isolation(p["spec"]) == place.CONTAINER:   # (the containers of its sessions do not end with a worker: asked until the node says they are gone)
                    self.halt(name)
                else:
                    p.update(status="stopped", stopped=stamp())
                    self.note("stopped", f"{name}: its worker on {p['node']} has ended; what it scored stays there", part=name, node=p["node"])
            elif whole_there(r, p) and not alive:
                p.update(status="finished", finished=stamp(), why="")
                self.note("finished", f"{name}: finished on {p['node']} ({r.get('units')} units, {r.get('with_model')} of {r.get('sessions')} sessions with a model)", part=name, node=p["node"])
            elif alive:
                if p["status"] == "starting":
                    p["status"] = "running"
                    p.setdefault("made", {})[p["node"]] = dict(p["env"])  # (the start whose answer did not come had arrived: launch)
                    self.note("running", f"{name} is under way on {p['node']}", part=name, node=p["node"])
            elif now - (p.get("last_start") or 0) < grace or self.passive:
                pass                                                     # just started: a worker needs a moment before it can be seen
            elif p["status"] == "starting" and not r.get("exists") and not p.get("again"):
                # The record of that start says so: it was written before the node was asked (launch), and stood as a start
                # like any other. The run's own record at home (fleet.json) then listed two starts of a run started once.
                for start in p["starts"][-1:]:
                    start["not_started"] = NEVER_REACHED
                self.note("unstarted", f"{name}: its start never reached {p['node']}; it waits again", part=name, node=p["node"])
                self.unplace(p, why="")
            else:
                self.gone(name)
            if p["status"] != before:                                    # a step: written down before the next (how far a run is, is written at the end of the round)
                self.save()

    def gone(self, name):
        """The worker of a part is gone and the part is not finished: start it again under the same name, or give up."""
        p = self.parts[name]
        node = nodes.find(self.cfg, p["node"])
        a = remote.ask(node, remote.last_words(node, name))
        words = remote.tail(a.out, 400) if a.ok is not None else ""
        most = int(self.cfg["fleet"]["restarts"])
        if p["restarts"] >= most:
            p.update(status="failed", why=f"its worker on {p['node']} was gone {p['restarts'] + 1} times before the run finished" + (f"; its last words: {words}" if words else ""))
            self.note("failed", f"{name} FAILED: {p['why']}", part=name, node=p["node"])
            if place.isolation(p["spec"]) == place.CONTAINER:
                # No worker comes after this one to remove what it left: under container isolation the containers of its
                # sessions, which do not end with a worker that was killed, and would keep their cores.
                a = remote.ask(node, remote.stop(node, name, p["spec"]), node["timeout"] + 30)
                if a.ok is not True:
                    self.note("left", f"{name}: the containers its sessions may have left on {p['node']} could not be removed ({remote.why(a)}); on the node, "
                                      f"`docker ps --filter label=dfb=1` shows them, and a later start of the run there removes them", part=name, node=p["node"])
            return
        p["restarts"] += 1
        self.note("gone", f"{name}: no worker alive on {p['node']} and the run is not finished" + (f" (its last words: {words})" if words else "")
                          + f"; started again under the same name, it continues ({p['restarts']} of {most})", part=name, node=p["node"])
        a = self.launch(name, again=True)
        if a.ok is False and a.code != remote.ALREADY:
            p["status"] = "running"                                      # the next round finds it gone again, which counts
            self.note("start-failed", f"{name} could not be started again on {p['node']}: {remote.why(a)}", part=name, node=p["node"])

    # ---------------------------------------------------------------------------------------- starting
    def launch(self, name, again=False):
        """Start the worker of a part on its node. The intent is saved before the node is asked, the outcome after. -> the node's answer.
        again: its worker there was gone. A part that goes back to a node that holds files of it (the node of its last
        start, or one it was on before that: `made`) continues there; in both cases what an earlier worker left running
        there is ended first.
        The record of the start is written with the intent. A start that is then known to have started no worker says so
        (`not_started`, with the reason): the node refused it, a worker of the run was alive there already, or, as a
        later round finds, it never reached the node (judge). Without that word it stood as a start like any other, and
        the run's record at home (fleet.json) listed starts that were never made."""
        p = self.parts[name]
        node, known = nodes.find(self.cfg, p["node"]), self.data["nodes"].get(p["node"], {})
        spec = dict(p["spec"], n_concurrent=p["sessions"])
        if p.get("start_gap") is not None:
            spec["start_gap"] = p["start_gap"]
        back = not again and (p.get("prefer") == node["name"] or node["name"] in (p.get("made") or {}))
        script, line = remote.worker(node, spec, p["env"], again or back)
        now = time.time()
        p.update(status="starting", last_start=now, again=again, command=line, mode=node["mode"])
        p["starts"].append(dict(t=stamp(now), node=node["name"], why="its worker was gone" if again else "it continues there" if back else "first start", mode=node["mode"],
                                version=known.get("version"), code=known.get("code"), image=node["image"] if node["mode"] == "docker" else None, image_id=known.get("image_id"),
                                command=line))
        self.save()
        a = remote.ask(node, script)
        if a.ok is True or (a.ok is False and a.code == remote.ALREADY):
            p["status"] = "running"
            if remote.marks(a.out).get("image"):
                p["starts"][-1]["image_id"] = remote.marks(a.out)["image"]
        if a.ok is True:
            p.setdefault("made", {})[node["name"]] = dict(p["env"])      # what this node holds of the part from now on was made with these (place.settings)
        elif a.ok is False and a.code == remote.ALREADY:
            # This start made no worker: the one alive there is of an earlier start. Where the record says of the last start
            # asked for on this node that it never reached it (judge), it had, after the node was asked (reached; the same
            # where a scheduler finds the worker there: adopt). And the settings of the worker that is alive are its
            # record's, which the next round reads (judge, made_at).
            p["starts"][-1]["not_started"] = ALREADY_THERE
            reached(p["starts"][:-1], node["name"])
            p["endpoint_unknown"] = True
        elif a.ok is False:
            p["starts"][-1]["not_started"] = remote.why(a)
        if remote.marks(a.out).get("nolog"):                             # (remote.worker: the container of the earlier start is removed for the new one, with what it printed)
            self.note("node", f"{name}: what the container of its earlier start on {node['name']} printed could not be kept: it could not be written into the run's "
                              "directory there (where that belongs to the containers' account, the node needs `sudo` in the nodes file)", part=name, node=node["name"])
        self.save()
        return a

    def view(self, facts):
        """The nodes that answered and take runs, as place.py wants them."""
        now, out = time.time(), []
        for node in self.cfg["nodes"]:
            name = node["name"]
            f, known = facts.get(name), self.data["nodes"].get(name, {})
            if not node["ready"] or not f or (known.get("trouble") or {}).get("until", 0) > now or not f["node"].get("cores"):
                continue
            capacity = min(f["node"]["cores"], node["sessions"] or f["node"]["cores"])
            booked = sum(p["sessions"] or 0 for p in self.parts.values() if p["node"] == name and p["status"] in LIVE)
            unheld = capacity if f["node"].get("free") is None else f["node"]["free"]       # cores nobody holds right now, ours or anyone's
            out.append(dict(name=name, capacity=capacity, free=max(0, min(capacity - booked, unheld)), free_gb=f["node"].get("free_gb"), min_free_gb=node["min_free_gb"],
                            can={k: v["lacks"] for k, v in (known.get("can") or {}).items()}, no_container=no_container(node)))
        return out

    def placing(self, facts):
        """-> (decisions, {part: why it waits}) for the parts that wait now (place.py). A part waits for the node that holds
        what an earlier start of it made for as long as the nodes file says that node takes runs; with that node out of
        the file, or set aside there (`ready = false`), it goes to another and starts from nothing. (`holds`: the
        sessions it had made on that node when the node last said. With none it has nothing to wait for. `made`: what
        its files on each node it was on were made with: on such a node it continues them.)"""
        takes = {n["name"] for n in self.cfg["nodes"] if n["ready"]}
        queue_ = [dict(name=n, spec=p["spec"], env=p["env"], targets=p["targets"], avoid=p["avoid"], prefer=p.get("prefer") if p.get("prefer") in takes else None,
                       holds=bool(p.get("holds", True)), made=p.get("made") or {}, largest=max(self.sizes(p["spec"]), default=None))
                  for n, p in self.parts.items() if p["status"] == "queued"]
        placed = [dict(spec=p["spec"], sessions=p["sessions"], env=p["env"]) for p in self.parts.values() if p["status"] in LIVE]
        clocks = {name: {ep: v.get("next", 0) for ep, v in eps.items()} for name, eps in self.data["limits"].items()}
        return place.place(queue_, self.view(facts), self.cfg["limits"], placed, clocks, time.time())

    def takers(self, p):
        """The nodes a part could be started on, as far as is known: those that take runs by the nodes file, without the
        ones known to lack what its run needs (by their own word; by the nodes file for a run with container isolation)
        and the ones that have given no answer the last three times they were asked (decide() waits as long for a node).
        A start that failed keeps its part off that node while another of these is left to try (start). Counted by the
        nodes file alone, a node that would never take the run stood for one that might: after one failed start on the
        only node that could take it, the run was not tried there again, as the scheduler had said it would be, and had
        not failed either. It waited for a machine without the credentials of its provider, or for one that was down."""
        key, boxed = place.kind_key(place.kind(p["spec"])), place.isolation(p["spec"]) == place.CONTAINER
        out = []
        for node in self.cfg["nodes"]:
            known = self.data["nodes"].get(node["name"], {})
            lacks = ((known.get("can") or {}).get(key) or {}).get("lacks") or (boxed and no_container(node))
            if node["ready"] and not lacks and known.get("silent", 0) < 3:
                out.append(node["name"])
        return out

    def start(self, facts):
        self.decide()
        decisions, waits = self.placing(facts)
        every = float(self.cfg["fleet"]["round"])
        for d in decisions:
            name, p = d["part"], self.parts[d["part"]]
            known = self.data["nodes"].setdefault(d["node"], {})
            p.update(node=d["node"], sessions=d["sessions"], env=dict(place.settings(p, d["node"]), **d["env"]), start_gap=d["start_gap"], limits=d["limits"], why="")
            for lim, ep, t in d["clocks"]:
                self.data["limits"].setdefault(lim, {}).setdefault(ep, {})["next"] = t
            self._said.pop(("held", name), None)
            if p.get("prefer") and p["prefer"] != d["node"] and p.get("holds", True):      # said, and written down: what it made before is not where it goes on
                held = nodes.find(self.cfg, p["prefer"])
                why = ("it is not in the nodes file any more" if held is None else "it is set aside in the nodes file (ready = false)" if not held["ready"]
                       else "a start of it failed there" if p["prefer"] in p["avoid"] else "it lacks what the run needs")
                goes = ("continues what another start of it made there" if d["node"] in (p.get("made") or {}) else            # (a node it was on before holds files of it too)
                        "starts from nothing: what it had scored is folded again")
                self.note("elsewhere", f"{name}: {p['prefer']} holds what an earlier start of it made, and does not take it again ({why}). On {d['node']} it {goes}, "
                                       f"and what is on {p['prefer']} stays there", part=name, node=d["node"], left_on=p["prefer"])
            a = self.launch(name)
            at = ", ".join(ep for _, ep in d["limits"] if ep)             # the endpoints it is counted at: chosen now, or kept from an earlier start
            where = f"{name} on {d['node']}, {d['sessions']} sessions at a time" + (f", {at}" if at else "")
            if a.ok is True:
                known.pop("trouble", None)
                p.pop("start_failures", None)
                self.note("start", f"started {where}", part=name, node=d["node"], sessions=d["sessions"], env=d["env"])
            elif a.ok is False and a.code == remote.ALREADY:
                self.note("start", f"{name}: a worker of it is alive on {d['node']} already; taken as under way there", part=name, node=d["node"])
            elif a.ok is False:
                n = (known.get("trouble") or {}).get("n", 0) + 1
                pause = min(6 * 3600.0, max(300.0, 5 * every) * 2 ** (n - 1))
                known["trouble"] = dict(n=n, until=time.time() + pause, why=remote.why(a))
                self.unplace(p, start_error=f"on {d['node']}: {remote.why(a)}", start_failures=p.get("start_failures", len(p["avoid"])) + 1)
                p["avoid"].append(d["node"])
                self.note("start-failed", f"{name} could not be started on {d['node']} ({remote.why(a)}): it is tried on another node, or on this one again after its pause; "
                                          f"{d['node']} gets no run for {pause / 60:.0f} minutes", part=name, node=d["node"])
            else:
                self.note("start-unknown", f"{name}: no answer from {d['node']} to its start ({remote.tail(a.err) or 'time ran out'}); the next rounds look whether it runs there",
                          part=name, node=d["node"])
            self.save()
        most = int(self.cfg["fleet"]["restarts"])
        for name, why in waits.items():
            p = self.parts[name]
            p["why"] = why
            could = self.takers(p) if p["avoid"] else []
            if could and all(n in p["avoid"] for n in could):
                # A start of it has failed on every node that could take it. That alone is not the end of it: on a fleet of one
                # node a single failed start, of a kind that is over a minute later, failed the run at once, while the
                # scheduler said that it went elsewhere. It has failed when more starts of it have failed than a worker
                # that is gone is started again (`restarts`); until then every node is open to it again, each after its pause.
                failures = p.get("start_failures", len(p["avoid"]))
                if failures > most:
                    p.update(status="failed", why=f"it could not be started on any node ({failures} start{'s' if failures != 1 else ''} of it failed); the last try, "
                                                  f"{p.get('start_error')}")
                    self.note("failed", f"{name} FAILED: {p['why']}", part=name)
                else:
                    p["avoid"] = []
                    self.note("waits", f"{name}: a start of it has failed on every node that could take it ({failures} failed start{'s' if failures != 1 else ''}; after more "
                                       f"than {most} the run has failed): it waits, and is tried again when a node's pause is over", part=name)
            elif why.startswith("it waits for "):                       # for the node that holds its files, while others may have room: said once, with the way out
                self.once(("held", name), "waits", f"{name}: {why}", part=name)
            elif why and all(" lacks " in x for x in why.split("; ")):   # no node as it is now will ever take it: said once, not left to `status`
                self.once(("nowhere", name), "waits", f"{name} waits: no node has what it needs ({why})", part=name)
        placed = [dict(spec=p["spec"], sessions=p["sessions"], env=p["env"]) for p in self.parts.values() if p["status"] in LIVE]
        use = place.used(self.cfg["limits"], placed)
        for lim, eps in use.items():                                     # sessions under way by limit, and the most there ever were: the record that a limit held
            for ep in set(eps) | set(self.data["limits"].get(lim, {})):
                rec = self.data["limits"].setdefault(lim, {}).setdefault(ep, {})
                rec["now"] = eps.get(ep, 0)
                rec["most"] = max(rec.get("most", 0), rec["now"])

    # ---------------------------------------------------------------------------------------- bringing home, putting together
    def wants_full(self, name):
        """Is a part to come home with the sessions' working directories? By the scheduler's own word (`--full`, kept in
        the state), by the nodes file (`collect = "full"`), or by a request for this part (`dfb fleet collect --full`)."""
        c = (self.parts.get(name) or {}).get("collect") or {}
        return bool(self.full or c.get("full") or self.cfg["fleet"]["collect"] == "full")

    def _bring(self, name, node, expect, full):
        try:
            res = collect.bring(node, name, self.home, expect, full, self.st.path("incoming"), self.st.path("aside"), float(self.cfg["fleet"]["collect_timeout"]),
                                self.st.path("arrivals"), lambda: self.wants_full(name))
        except Exception as ex:                                          # a thread must report, whatever happens in it
            res = dict(ok=False, answered=True, why=f"{type(ex).__name__}: {ex}")
        self.arrived.put((name, res))

    def came_home(self, name, node):
        """Is a finished part whole at home already? Then it is home, and is not sent for. A run comes home, and is removed
        on its node, in a thread; the state says so only when the next round takes that in. A scheduler that ended in
        between left the part "finished", the next one asked its node to pack a run that was no longer there, and the run
        failed although it was whole at home. Not asked where a fuller copy of a run that is home was sent for (`dfb fleet
        collect --full`), nor of a node of this machine that writes into the home directory (collect.bring: "in place").
        Nor where the bring that put the run in its place was cut before its last step, by its own note: the part is
        then sent for once more, and that bring does what was left on the node (collect.bring). It brings no other copy
        than the one that is there: a fuller one that is wanted by now is sent for when the part is home (collections).
        A fuller copy that was asked for this part (`dfb fleet collect --full`) is sent for here too, as it is for any
        part that was found at home (recollect): which copy is home is on no record. The request was dropped without
        a word."""
        p = self.parts[name]
        d = os.path.join(self.home, name)
        if p["collect"].get("was_home") or (node and collect.in_place(node, self.home)) or not os.path.isfile(os.path.join(d, "summary.json")):
            return False
        if node and collect.landed(self.st.path("arrivals"), name, node["name"]):
            return False
        ok, _, n = collect.verify(d, expected(p["spec"]))
        if not ok:
            return False
        asked = bool(p["collect"].get("full"))
        p.update(status="home", why="", collected=dict(t=stamp(), mode="found at home", units=n))
        p["collect"].update(failures=0, next=0, full=False)
        self.note("home", f"{name}: whole at home already ({n} units): not fetched from {p['node']} again", part=name, node=p["node"])
        if asked:
            self.recollect([name], True)
        self.save()
        return True

    def collections(self):
        """Take in what has arrived; send for finished parts, a few at a time, without waiting for them."""
        now = time.time()
        while True:
            try:
                name, res = self.arrived.get_nowait()
            except queue.Empty:
                break
            self.collecting.pop(name, None)
            p = self.parts.get(name)
            if not p or p["status"] != "finished":
                continue
            c = p["collect"]
            if res["ok"]:
                # A fuller copy than the one that has come is wanted: it was asked for while this one was on its way (recollect);
                # or this is the copy that a bring which was cut had put in its place, taken to its end now (collect.bring),
                # and runs are to come home with everything by now.
                fuller = res["mode"] == "light" and self.wants_full(name)
                p.update(status="home", why="", collected=dict(t=stamp(), mode=res["mode"], units=res.get("units"), sha256=res.get("sha256"), bytes=res.get("bytes"),
                                                             removed_from_node=bool(res.get("removed")), was_there=res.get("aside")))
                c.update(failures=0, next=0, full=False)
                size = f", {res['bytes'] / 1e6:.1f} MB" if res.get("bytes") else ""
                self.note("home", f"{name}: home from {p['node']} ({res.get('units')} units; {res['mode']}{size})" + ("; removed there" if res.get("removed") else "")
                          + (f"; it could NOT be removed there ({res['not_removed']}): it stays on the node" if res.get("not_removed") else "")
                          + (f"; its archive could NOT be removed there ({res['archive_left']}): it may lie in {remote.OUTBOX} of the runs directory there"
                             if res.get("archive_left") else "")
                          + ("; without worker.log: what the worker printed could not be written into the run's directory there (where that belongs to the containers' "
                             "account, the node needs `sudo` in the nodes file)" if res.get("no_worker_log") else ""), part=name, node=p["node"])
                if fuller:
                    # The request stands: the part is sent for again, with everything (or it is said why that cannot be). Dropped
                    # when the lighter copy arrived, it left the run home without its working directories, after the command
                    # had been told that the scheduler had taken it up. Sent for as the fuller copy of a run that is home: it
                    # is given up after five tries, and the run is never failed or made again for it (stays_home).
                    self.recollect([name], True)
            else:
                c["why"] = res["why"]
                # (No answer is no failure of a run that has yet to come home. A fuller copy of a run that IS home is given up
                # after as many tries, answered or not: waited for without end, the run was "under way" for as long as its
                # node kept silent, and its scheduler did not end.)
                c["failures"] += 1 if res.get("answered", True) or c.get("was_home") else 0
                tries = c["tries"] = c.get("tries", 0) + 1
                c["next"] = now + min(600.0, float(self.cfg["fleet"]["round"]) * 2 ** min(tries - 1, 10))
                if c["failures"] >= 5 and c.get("was_home"):
                    self.stays_home(name, res["why"])
                elif c["failures"] >= 5:
                    p.update(status="failed", why=f"it finished on {p['node']} but could not be brought home: {res['why']}")
                    self.note("failed", f"{name} FAILED: {p['why']}", part=name, node=p["node"])
                else:                                                    # (of a run that is home, the fuller copy is what has not come)
                    what = "its full copy is not home yet" if c.get("was_home") else "not home yet"
                    self.changed(("collect", name), "collect-failed", f"{name}: {what} from {p['node']}: {res['why']}; tried again later", part=name, node=p["node"])
            self.save()
        for name, p in self.parts.items():
            if len(self.collecting) >= max(1, int(self.cfg["fleet"]["collectors"])):
                break
            if p["status"] != "finished" or name in self.collecting or p["collect"].get("next", 0) > now:
                continue
            node = nodes.find(self.cfg, p["node"])
            if self.came_home(name, node):
                continue
            if not node and p["collect"].get("was_home"):                # (the node has left the file since the fuller copy was sent for)
                self.stays_home(name, f"{p['node']} is not in the nodes file any more")
                self.save()
                continue
            if not node:
                self.once(("left", p["node"]), "node", f"{p['node']} is not in the nodes file any more: {name} is finished there and cannot be fetched until it is back")
                continue
            t = threading.Thread(target=self._bring, args=(name, node, expected(p["spec"]), self.wants_full(name)), daemon=True, name="collect " + name)
            self.collecting[name] = t
            t.start()

    def stays_home(self, name, why):
        """The fuller copy of a part that is home (`dfb fleet collect --full`) cannot be had: the part is home again, with
        the copy it has. Such a part is never taken for one that has yet to come home: waited for on a node that is gone,
        its run was under way without end; and given up there like a run that never came home (requeue), it was made a
        second time on another node, every target folded again, with the whole run at home."""
        p = self.parts[name]
        p.update(status="home", why="")
        p["collect"].update(failures=0, full=False, was_home=False)
        self.note("collect-failed", f"{name}: the full copy could not be fetched from {p['node']} ({why}); the copy at home stays as it is", part=name)

    def finish(self):
        """What each run is, from its parts; a run whose parts are all home is put together, counted and recorded."""
        for name, run in self.runs.items():
            if run["status"] == "done" or run["parts"] is None:
                continue
            states = {self.parts[x]["status"] for x in run["parts"]}
            if states == {"home"}:
                if run["status"] != "failed":                            # a whole that was not right is not tried again by itself: `dfb fleet requeue`
                    self.complete(name)
                continue
            before = run["status"]
            failed = [x for x in run["parts"] if self.parts[x]["status"] == "failed"]
            if failed:
                run.update(status="failed", why="; ".join(f"{x}: {self.parts[x]['why']}" for x in failed) if failed != [name] else self.parts[name]["why"])
            elif states & {"stopping", "stopped"}:
                run["status"] = "stopped"
            elif states <= {"queued"}:
                run["status"] = "queued"
            else:
                run["status"] = "running"
            if run["status"] != before:
                self.save()

    def complete(self, name):
        """A run whose parts are all home: put together where it was split (run.merge), verified, recorded, done.
        A whole that is there and right is never put together a second time: when a part has come home again, with
        everything (`dfb fleet collect --full`), the whole is given links to what the part holds now (link_parts)."""
        run = self.runs[name]
        d = os.path.join(self.home, name)
        try:
            if run["parts"] != [name]:
                if os.path.lexists(d) and not collect.verify(d, expected(run["spec"]))[0]:      # what an earlier, broken-off merge left
                    os.makedirs(self.st.path("aside"), exist_ok=True)
                    shutil.move(d, self.st.path("aside", f"{name}.before_{time.strftime('%Y%m%dT%H%M%S')}"))
                if not os.path.lexists(d):
                    for left in left_by_merge(d):
                        shutil.rmtree(left, ignore_errors=True)
                    R.merge(name, run["parts"], self.home)
                else:
                    try:
                        added = link_parts(self.home, name, run["parts"])
                    except (OSError, ValueError, KeyError, AttributeError) as ex:      # (what cannot be linked takes nothing from a whole that is right)
                        added = 0
                        self.note("error", f"{name}: what its parts hold now could not be linked into it ({type(ex).__name__}: {ex})", run=name)
                    if added:
                        self.note("linked", f"{name}: {added} more of what the sessions of its parts left can be reached through it now (a part came home again with more)", run=name)
            ok, why, n = collect.verify(d, expected(run["spec"]))
        except (SystemExit, OSError, ValueError, KeyError) as ex:
            ok, why, n = False, f"{type(ex).__name__}: {ex}" if not isinstance(ex, SystemExit) else str(ex), 0
        if not ok:
            run.update(status="failed", why=f"its parts are home, but the whole is not right: {why}")
            self.note("failed", f"{name} FAILED: {run['why']}", run=name)
        else:
            self.record(name)
            run.update(status="done", done=stamp(), why="")
            self.note("done", f"{name}: done; {n} units at home in {d}", run=name, units=n)
        self.save()

    def part_record(self, name):
        p = self.parts[name]
        return dict(name=name, shard=p["spec"].get("shard"), node=p["node"], mode=p.get("mode"), sessions_at_a_time=p["sessions"], environment=p["env"], limits=p["limits"],
                    command=p.get("command"), starts=p["starts"], restarts=p["restarts"], finished=p.get("finished"), collected=p.get("collected"))

    def record(self, name):
        """fleet.json in the run's directory at home (and in each part's): where it was made, by which code, with which command, when."""
        run = self.runs[name]
        doc = dict(run=name, scheduler=dict(version=__version__, state=self.st.dir), parts=[self.part_record(x) for x in run["parts"]])
        for where in {name} | set(run["parts"]):
            try:
                with open(os.path.join(self.home, where, "fleet.json"), "w") as f:
                    json.dump(doc if where == name else dict(doc, parts=[r for r in doc["parts"] if r["name"] == where], part_of=name), f, indent=1)
            except OSError as ex:
                self.note("error", f"{where}: fleet.json could not be written ({ex})")

    # ---------------------------------------------------------------------------------------- what other commands ask for
    def chosen(self, names):
        """The parts a list of run or part names stands for (None: all)."""
        return [x for x, p in self.parts.items() if names is None or x in names or p["run"] in names]

    def halt(self, name):
        p = self.parts[name]
        node = nodes.find(self.cfg, p["node"])
        a = remote.ask(node, remote.stop(node, name, p["spec"]), node["timeout"] + 30) if node else None
        if a is not None and a.ok is True:
            p.update(status="stopped", stopped=stamp(), why="")
            self.note("stopped", f"{name}: its worker on {p['node']} was ended; what it scored stays there", part=name, node=p["node"])
        else:
            p["status"] = "stopping"
            self.once(("stop", name), "stop", f"{name}: {p['node']} has not confirmed the end of its worker ({remote.why(a) if a is not None else 'the node is not in the nodes file'}); "
                                              "asked again in the next round", part=name)

    def stop(self, names=None):
        """End runs on their nodes (None: all). They are not started again until they are put back (requeue)."""
        for name in self.chosen(names):
            p = self.parts[name]
            if p["status"] == "queued":
                p["status"] = "stopped"
                self.note("stopped", f"{name}: taken out of the queue", part=name)
            elif p["status"] in LIVE:
                self.halt(name)
            self.save()
        for name, run in self.runs.items():
            if run["parts"] is None and run["status"] == "queued" and (names is None or name in names):
                run["status"] = "stopped"
                self.note("stopped", f"{name}: taken out of the queue", run=name)
        self.finish()
        self.save()

    def requeue(self, names=None, failed=False):
        """Put failed or stopped runs back: a part that had finished on its node is fetched again, any other waits again,
        for the node that holds what it scored, and keeps the endpoint it was given there (unplace).
        A part that is named and is still on a node that will not be heard of again (lost: out of the nodes file, or set
        aside there and silent) is given up there first, under way or finished and not yet fetched: such a part is never
        judged and never comes home, no answer will ever end it, and without this no command took it off a machine that
        was deleted. (A part that is home, of which only a fuller copy was awaited from there, stays home: stays_home. So
        does one that had finished there and is whole at home, where its scheduler ended before it took that in:
        given up like one that never came home, it was made a second time with the whole run at home.)
        -> the names of what was put back."""
        back, was = [], {n: r["status"] for n, r in self.runs.items()}
        for name, p in self.parts.items():
            named = bool(names and (name in names or p["run"] in names))
            gone = self.lost(p["node"]) if named and p["status"] in LIVE + ("finished",) and p.get("node") else None
            if gone and p["status"] == "finished" and p["collect"].get("was_home"):      # a fuller copy was sent for: the run is home, and is not made again
                self.stays_home(name, gone)
                continue
            if gone and p["status"] == "finished" and self.came_home(name, None):         # whole at home (its scheduler ended before it took that in): home, and not made again
                continue
            if gone:
                self.note("stopped", f"{name}: given up on {p['node']}: {gone}. If that machine still runs, its worker goes on there: end it by hand "
                                     f"(`dfb node-stop {name}` on the machine)", part=name, node=p["node"])
                p.update(status="stopped", stopped=stamp(), why="")
                p.pop("finished", None)                                  # (what had finished there cannot be fetched: it is made again, not sent for)
            if p["status"] not in ("failed", "stopped") or not (named or (failed and p["status"] == "failed") or (not names and not failed)):
                continue
            fetch = bool(p.get("finished") and p.get("node"))
            if p.get("node") and not fetch:                              # (how many sessions it had made there when the node last said: with none it has nothing to wait for)
                p["holds"] = int((p.get("progress") or {}).get("sessions") or 0)
            p.update(status="finished" if fetch else "queued", restarts=0, avoid=[], why="", prefer=None if fetch else (p.get("node") or p.get("prefer")))
            p.pop("start_failures", None)
            p["collect"].update(failures=0, tries=0, next=0)
            if not fetch:
                self.unplace(p)
            back.append(name)
        asked = [name for name, run in self.runs.items()
                 if run["status"] in ("failed", "stopped") and ((names and name in names) or (failed and run["status"] == "failed") or (not names and not failed))]
        for name in asked:
            self.runs[name].update(status="queued", why="")
        self.finish()                                                    # what each run is now, from its parts: only what has changed is said to be put back
        back += [name for name in asked if self.runs[name]["status"] != was[name]]
        if back:
            self.note("requeue", f"put back: {', '.join(sorted(set(back)))}")
        # What waits again without a node of its own (a run that has no parts yet; a part that was never on a node) is
        # looked for where it may lie before it is placed: every node says once more everything it holds (watch, adopt).
        # A run that did not wait when the nodes gave this scheduler their first answers (it had been taken out of the
        # queue) was unknown to them by then; put back, it went to a node that holds files of it as to any other, with
        # its job file's endpoint over files made at another, and its worker refused it.
        if any(self.runs[x]["parts"] is None for x in back if x in self.runs) or any(p["status"] == "queued" and not p.get("prefer") for x, p in self.parts.items() if x in back):
            self.heard.clear()
        for name in asked:
            run = self.runs[name]
            if run["status"] != was[name]:
                continue
            held = [f"{x} is {self.parts[x]['status']} on {self.parts[x]['node']}" for x in run["parts"] or [] if self.parts[x]["status"] in ("stopping", "failed", "stopped")]
            stopping = any(self.parts[x]["status"] == "stopping" for x in run["parts"] or [])
            self.note("requeue", f"{name}: NOT put back ({'; '.join(held) or run['why'] or 'it is ' + run['status'] + ' as before'})"
                      + (". A part that is stopping waits for its node to confirm the end of its worker. A node that will never answer again: take it out of the nodes "
                         "file, or set `ready = false` there; put back once more, the run is then given up there and goes to another node" if stopping else ""), run=name)
        self.save()
        return sorted(set(back))

    def recollect(self, names=None, full=False):
        """Bring runs home now; full: fetch everything (the working directories too) of runs that are home without them."""
        for name in self.chosen(names):
            p = self.parts[name]
            if p["status"] == "finished":
                p["collect"].update(next=0, full=full or p["collect"].get("full", False))
            elif p["status"] == "home" and full and (p.get("collected") or {}).get("mode") in ("light", "found at home"):
                if (p.get("collected") or {}).get("removed_from_node"):
                    self.note("collect", f"{name}: it was removed from {p['node']} when it came home; there is no fuller copy to fetch", part=name)
                    continue
                # A copy is sent for only where there is a node to ask. A part that was whole at home when this state first
                # saw it has none, and a node may have left the nodes file since its run came home: sent for all the same,
                # the part was "finished" on a node that is not there, and the run that was done never ended again.
                if not p.get("node") or nodes.find(self.cfg, p["node"]) is None:
                    self.note("collect", f"{name}: there is no fuller copy to fetch: " + (f"{p['node']}, which made it, is not in the nodes file any more" if p.get("node") else
                                                                                         "it was whole at home when this state first saw it, and no node of it is known")
                              + ". The copy at home stays as it is", part=name)
                    continue
                p["status"] = "finished"
                p["collect"].update(next=0, full=True, was_home=True, failures=0)
                run = self.runs[p["run"]]
                if run["status"] == "done":
                    run["status"] = "running"
        self.save()

    def requests(self):
        """What other commands asked for. A request to end the scheduler ("quit", or `quit` beside the runs to stop: `dfb fleet
        stop --all`) is for the scheduler at work when it was made. One that lay in the state before this scheduler took
        it (State.lock) was left by a scheduler that ended without reading it, and ended the next one after its first round."""
        for path, req in self.st.pending():
            try:
                what = req.get("do")
                ends = what == "quit" or bool(req.get("quit"))
                if what == "stop":
                    self.stop(req.get("runs"))
                elif what == "requeue":
                    self.requeue(req.get("runs"), bool(req.get("failed")))
                elif what == "collect":
                    self.recollect(req.get("runs"), bool(req.get("full")))
                if ends and path in self.st.left:
                    self.note("quit", "a request to end the scheduler lay here from before: it was for an earlier scheduler, which ended without reading it, "
                                      "and is not taken for this one")
                elif ends:
                    self.quit = True
                    self.note("quit", "asked to stop: this is the last round" + ("; the workers on the nodes go on" if what == "quit" else ""))
            finally:
                self.st.dealt(path)

    # ---------------------------------------------------------------------------------------- rounds
    def round(self):
        self.reload()
        self.requests()
        facts = self.watch()
        self.judge(facts)
        self.collections()
        self.finish()
        if not self.quit:
            self.start(facts)
        self.data["round"] = dict(n=self.data["round"]["n"] + 1, t=time.time())
        self.save()
        if self._said.get("digest") != digest(self.data, progress=False):                                       # said when runs change their state, not with every target scored
            self._said["digest"] = digest(self.data, progress=False)
            self.note("round", digest(self.data))

    def idle(self):
        return (not self.collecting and self.arrived.empty() and all(p["status"] in ENDED for p in self.parts.values())
                and all(r["status"] in ("done", "failed", "stopped") for r in self.runs.values()))

    def drain(self, limit=None):
        """Wait for what is being brought home, and take it in."""
        end = time.time() + (limit or 2 * float(self.cfg["fleet"]["collect_timeout"]) + 120)
        while time.time() < end:
            self.collections()                                           # takes in what has arrived, and sends for the next ones
            if not self.collecting:
                break
            for t in list(self.collecting.values()):
                t.join(0.2)
        self.finish()
        self.save()

    def loop(self, once=False):
        """Rounds until every run is done, failed or stopped (once: one round, and what it sent for is waited for).
        -> 0 when every run of the plan is done, 1 when runs have failed, 3 when it was asked to stop before the end."""
        while True:
            try:
                self.round()
            except (Exception, SystemExit) as ex:                        # one round's error must not end the scheduler: written down, and on from the saved state
                self.st.error(traceback.format_exc())
                self.changed("crash", "crash", f"a round ended with an error ({type(ex).__name__}: {ex}); the traceback is in {self.st.path('errors.log')}. Going on from the saved state.")
                try:
                    self.data = self.st.load() or self.data
                except SystemExit:
                    pass
            else:
                self._said.pop("crash", None)
            if once:
                self.drain()
                break
            if self.quit or self.idle():
                break
            end = time.time() + float(self.cfg["fleet"]["round"])
            while time.time() < end and not self.st.pending() and self.arrived.empty():
                time.sleep(min(0.5, max(0.02, end - time.time())))
        remote.end_all()
        failed = [n for n, r in self.runs.items() if r["status"] == "failed"]
        undone = [n for n, r in self.runs.items() if r["status"] not in ("done", "failed", "stopped")]
        return 1 if failed else 3 if (undone and self.quit) else 0

    def dry_run(self):
        """What a round would start now. The nodes are asked (which changes nothing there); nothing is started or written."""
        facts = self.watch()
        self.decide()
        decisions, waits = self.placing(facts)
        lines = []
        for d in decisions:
            p = self.parts[d["part"]]
            node = nodes.find(self.cfg, d["node"])
            spec = dict(p["spec"], n_concurrent=d["sessions"], **({"start_gap": d["start_gap"]} if d["start_gap"] is not None else {}))
            at = ", ".join(ep for _, ep in d["limits"] if ep)
            lines.append(f"would start {d['part']} on {d['node']}, {d['sessions']} sessions at a time" + (f", {at}" if at else ""))
            lines.append("    " + remote.worker(node, spec, dict(place.settings(p, d["node"]), **d["env"]))[1])
        for name, why in waits.items():
            lines.append(f"would wait  {name}: {why}")
        for name, run in self.runs.items():
            if run["parts"] is None and run["status"] == "queued":
                lines.append(f"would wait  {name}: {run.get('why') or 'no node has answered yet'}")
        for name, f in facts.items():
            if f is None:
                lines.append(f"no answer   {name}: {self.data['nodes'][name].get('why')}")
        return lines


# ------------------------------------------------------------------------------------------------ what a state says, in words
def digest(data, progress=True):
    """One line: how many runs are where (progress: and how far those under way are)."""
    runs, parts = data["runs"], data["parts"]
    count = lambda s: sum(1 for r in runs.values() if r["status"] == s)
    live = [p for p in parts.values() if p["status"] in LIVE]
    scored, targets = sum((p.get("progress") or {}).get("scored") or 0 for p in live), sum(p["targets"] for p in live)
    out = [f"{count('done')} of {len(runs)} runs done"]
    if live:
        out.append(f"{len(live)} {'parts ' if len(parts) > len(runs) else ''}under way" + (f" ({scored} of {targets} targets scored)" if progress else ""))
    homing = sum(1 for p in parts.values() if p["status"] == "finished")
    if homing:
        out.append(f"{homing} finished and on the way home")
    waiting = sum(1 for p in parts.values() if p["status"] == "queued") + sum(1 for r in runs.values() if r["parts"] is None and r["status"] == "queued")
    if waiting:
        out.append(f"{waiting} waiting")
    for s in ("failed", "stopped"):
        if count(s):
            out.append(f"{count(s)} {s}")
    return ", ".join(out)


def report(data, holder=None, state_dir=None):
    """What `dfb fleet status` prints: -> [lines]."""
    runs, parts, now = data["runs"], data["parts"], time.time()
    ago = lambda t: "never" if not t else f"{now - t:.0f} s ago" if now - t < 120 else f"{(now - t) / 60:.0f} min ago" if now - t < 7200 else f"{(now - t) / 3600:.1f} h ago"
    last = (data.get("round") or {}).get("t")
    out = [(f"a scheduler is at work (process {holder.get('pid')} on {holder.get('host')}, since {holder.get('since')})" if holder else "no scheduler is at work")
           + f"; last round {ago(last)}; runs come home to {data['home']}" + (", with the sessions' working directories (--full)" if data.get("full") else ""), digest(data)]
    live = [(n, p) for n, p in parts.items() if p["status"] in LIVE]
    if live:
        out.append("under way:")
        for n, p in live:
            g, since = p.get("progress") or {}, (p.get("starts") or [{}])[-1].get("t", "?")
            out.append(f"  {n} on {p['node']} ({p['status']}; started {since}{', again ' + str(p['restarts']) + ' times' if p['restarts'] else ''}): {p['sessions']} sessions at a time; "
                       f"{g.get('scored') or 0} of {p['targets']} targets scored, {g.get('ended') or 0} sessions ended, {g.get('with_model') or 0} with a model"
                       + (f", ${g['cost_usd']:.0f} so far" if g.get("cost_usd") else ""))
    homing = [(n, p) for n, p in parts.items() if p["status"] == "finished"]
    if homing:
        out.append("finished, on the way home:")
        out += [f"  {n} on {p['node']}" + (f": {p['collect']['why']}" if p["collect"].get("why") else "") for n, p in homing]
    waiting = [(n, p.get("why")) for n, p in parts.items() if p["status"] == "queued"] + [(n, r.get("why")) for n, r in runs.items() if r["parts"] is None and r["status"] == "queued"]
    if waiting:
        out.append("waiting:")
        out += [f"  {n}: {why or 'not looked at yet'}" for n, why in waiting]
    for status in ("failed", "stopped"):
        some = [(n, r) for n, r in runs.items() if r["status"] == status]
        if some:
            out.append(f"{status}:")
            out += [f"  {n}" + (f": {r['why']}" if r.get("why") else "") for n, r in some]
    if any(r["status"] in ("failed", "stopped") for r in runs.values()):
        out.append(f"to put runs back: dfb fleet requeue{' --state ' + state_dir if state_dir else ''} RUN ...   (--failed: every failed one)")
    if data.get("nodes"):
        out.append("nodes:")
        for n, k in data["nodes"].items():
            mine = sum(1 for p in parts.values() if p["node"] == n and p["status"] in LIVE)
            if k.get("silent"):
                out.append(f"  {n}: NO ANSWER the last {k['silent']} times it was asked ({k.get('why')}); last heard {ago(k.get('seen'))}" + (f"; {mine} parts are on it" if mine else ""))
            else:
                trouble = f"; no new run until {stamp(k['trouble']['until'])}: a start failed ({k['trouble']['why']})" if (k.get("trouble") or {}).get("until", 0) > now else ""
                out.append(f"  {n}: {k.get('cores')} session cores, {k.get('free')} free; {k.get('free_gb')} GB free; dfb {k.get('version')}"
                           + (f" ({k['code']})" if k.get("code") else "") + f"; {mine} parts; heard {ago(k.get('seen'))}{trouble}")
    lim = [(n, ep, v) for n, eps in (data.get("limits") or {}).items() for ep, v in eps.items() if "most" in v]
    if lim:
        out.append("limits (sessions at a time):")
        out += [f"  {n}{' at ' + ep if ep else ''}: {v.get('now', 0)} under way now, {v['most']} at most so far" for n, ep, v in lim]
    return out
