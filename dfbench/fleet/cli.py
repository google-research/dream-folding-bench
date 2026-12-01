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
"""The same runs on many machines.    (docs/scaling.md is the manual; configs/nodes.example.toml a nodes file to start from)

    dfb fleet check   --nodes FILE [-c JOBS.toml]            every node: does it answer, which code it has, does the sandbox work, can sessions
                                                             have containers of their own there, free session cores and disk, can its runs
                                                             directory be written, what it lacks for packing a run (programs of its own shell;
                                                             `sudo` where its containers run as another account), which datasets' data and
                                                             reference structures it can read; with -c: what the runs of the job file lack
                                                             there, the credentials of their providers included
    dfb fleet setup   --nodes FILE [NODE ...]                bring this checkout to the native nodes and make it ready there (`./dfb setup --yes`)
    dfb fleet run     -c JOBS.toml --nodes FILE [--state DIR] [--once] [--dry-run]
                                                             every run of the job file, on the nodes, until all are home and verified
                                                             (instead of -c: the options of `dfb run`, for one run or -k of them)
    dfb fleet status  [--state DIR] [--json]                 where every run stands
    dfb fleet collect [--state DIR] [--full] [RUN ...]       bring finished runs home now (--full: with the sessions' working directories)
    dfb fleet stop    [--state DIR] [--all | RUN ...]        end the scheduler (its runs go on), or end runs on their nodes
    dfb fleet requeue [--state DIR] [--failed | RUN ...]     put failed or stopped runs back
    dfb fleet export  -c JOBS.toml [--shards N] --format shell|slurm
                                                             the same runs as command lines, for a scheduler of your own

The scheduler can be stopped and started again at any time: `dfb fleet run` with the same --state goes on where the runs
are, starts nothing twice and loses nothing. Its state is in <runs>/.fleet/ unless --state says otherwise.
"""
import argparse
import json
import os
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from .. import __version__
from .. import cli_run
from .. import config as C
from .. import datasets
from .. import jobs
from . import export, nodes, nodeside, place, remote, scheduler, setup
from .state import State

# The options of `dfb run` that `dfb fleet run` carries to the nodes (it takes them all: one list of options, not two), and
# those it refuses, with the reason. One that `dfb run` gains later is refused until it is in one of the two, instead of
# being dropped without a word.
RUN_OPTIONS = {"agent", "model", "provider", "dataset", "setting", "evaluator", "effort", "minutes", "max_turns", "attempts", "n_concurrent", "start_gap", "targets", "subset",
               "shard", "fallback_model", "fallback_always", "rerun", "prune_mb", "env", "name", "config", "only", "runs_dir", "dry_run", "help", "function",
               "isolation"}          # (isolation: a run with `container` goes only to a node that can give every session a container: place.kind, remote.worker)
NOT_CARRIED = {"no_preflight": "a node is asked before every start whether it has what the run needs",
               "again": "sessions are run again by hand with `dfb run --again` on the machine that holds the run",
               "why": "sessions are run again by hand with `dfb run --again` on the machine that holds the run"}
# Was a hangup ignored when the program began (`nohup dfb fleet run ...`)? Looked at here, when the commands are loaded:
# whatever is put on the signal before a command runs (dfbench/cli.py has handlers of its own), what it was is known.
HANGUP_IGNORED = signal.getsignal(signal.SIGHUP) is signal.SIG_IGN


def _run_parser():
    """The parser of `dfb run`, as cli_run makes it: `dfb fleet run` takes the same options."""
    scratch = argparse.ArgumentParser(add_help=False).add_subparsers()
    cli_run.register(scratch)
    return scratch.choices["run"]


def read_jobs(path):
    """A job file -> its runs (jobs.from_file). `split = true`, in [defaults] or in a [[runs]] table, lets those runs be
    split over nodes; `dfb run -c` reads the key and does nothing with it."""
    return jobs.from_file(path)


def specs_of(a):
    """The runs a command line describes: a job file, or the options of `dfb run`, read by the function `dfb run` itself
    reads them with (cli_run.specs)."""
    if a.config or (a.agent and a.model):
        specs = cli_run.specs(a)
    elif a.agent or a.model:
        raise SystemExit("a run needs both --agent and --model (or a job file: -c FILE)")
    else:
        specs = []
    by_hand = [s["name"] for s in specs if s.get("again")]
    if by_hand:
        raise SystemExit(f"{', '.join(by_hand)}: `again` is not for the fleet: " + NOT_CARRIED["again"])
    return [dict(s, split=True) for s in specs] if getattr(a, "split", False) else specs


def _state(a):
    return State(a.state or os.path.join(os.path.abspath(getattr(a, "runs_dir", None) or C.RUNS), ".fleet"))


def _failed(s, st):
    failed = [(n, r) for n, r in s.runs.items() if r["status"] == "failed"]
    for n, r in failed:
        print(f"FAILED  {n}: {r['why']}")
    if failed:
        print(f"to put them back: dfb fleet requeue --state {st.dir} --failed    (or name the runs); then `dfb fleet run` with the same --state and --nodes")
    return failed


# ------------------------------------------------------------------------------------------------ run
def cmd_run(a):
    for action in a.run_actions:                                         # an option of `dfb run` that this command does not carry to the nodes
        if action.dest not in RUN_OPTIONS and getattr(a, action.dest, None) != action.default:
            raise SystemExit(f"dfb fleet run does not take {'/'.join(action.option_strings)}: " + NOT_CARRIED.get(action.dest, "it does not know that option of `dfb run` yet"))
    specs = specs_of(a)
    home = os.path.abspath(a.runs_dir or C.RUNS)
    st = _state(a)
    if a.dry_run:
        s = scheduler.Scheduler(st, a.nodes, home, full=a.full, dry=True, say=lambda text: print(text, flush=True))
        s.add(specs)
        print("\n".join(s.dry_run()) or "nothing to start: every run of the plan is done, failed or stopped")
        return 0
    st.lock()
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    try:
        s = scheduler.Scheduler(st, a.nodes, home, full=a.full)
        s.add(specs)
        if not s.runs:
            raise SystemExit("nothing to run: name a job file (-c FILE) or give the options of `dfb run` (--agent, --model ...)")
        if s.full and a.full is None:                                    # (kept in the state, as the nodes file is: said, so that it is no surprise)
            print("runs come home with the sessions' working directories: --full was given to this state before (--no-full ends that)", flush=True)
        _failed(s, st)
        for sig in before:                                               # a stopped scheduler ends nothing on the nodes: its own way to stop, not the one of `dfb run`
            # A hangup that was ignored when the command began stays ignored. With a handler put on it whatever it was, a
            # scheduler under `nohup` ended when the connection that had started it dropped, and nothing was started or
            # fetched until someone looked.
            hangup_ignored = sig == signal.SIGHUP and (HANGUP_IGNORED or before[sig] is signal.SIG_IGN)
            signal.signal(sig, signal.SIG_IGN if hangup_ignored else interrupt)
        try:
            code = s.loop(once=a.once)
        except KeyboardInterrupt:
            remote.end_all()
            print(f"\nthe scheduler stopped. Nothing was ended on the nodes: runs under way go on. The same command again goes on from here ({scheduler.digest(s.data)}).",
                  file=sys.stderr, flush=True)
            return 130
        print(scheduler.digest(s.data) + f"; at home in {home}")
        _failed(s, st)
        return code
    finally:
        for sig, h in before.items():
            signal.signal(sig, h)
        st.unlock()


# ------------------------------------------------------------------------------------------------ status, and what is asked of a state
def cmd_status(a):
    st = _state(a)
    data = st.load()
    if not data:
        raise SystemExit(f"no fleet state in {st.dir} (give --state, or -o with the runs directory of `dfb fleet run`)")
    holder = st.holder()
    if a.json:
        print(json.dumps(dict(data, scheduler=holder), indent=1))
    else:
        print("\n".join(scheduler.report(data, holder, st.dir)))
    return 0


def _act(a, request, direct, wait=120.0):
    """Have something done on a state: by the scheduler at work on it (a request it takes up within a round), or, when there
    is none, here and now."""
    st = _state(a)
    data = st.load()
    if not data:
        raise SystemExit(f"no fleet state in {st.dir} (give --state, or -o with the runs directory of `dfb fleet run`)")
    unknown = [n for n in request.get("runs") or [] if n not in data["runs"] and n not in data["parts"]]
    if unknown:                                                          # (passed over in silence, a misspelt name looked like a thing done, and the run went on)
        some = sorted(data["runs"])
        raise SystemExit(f"no run or part named {', '.join(unknown)} in this state ({st.dir}); its runs: {', '.join(some[:30])}{' ...' if len(some) > 30 else ''}")
    holder = st.holder()
    if holder:
        path, end = st.request(**request), time.time() + wait
        while os.path.exists(path) and st.holder() and time.time() < end:
            time.sleep(0.2)
        taken = not os.path.exists(path)
        if not taken and not st.holder():
            # The scheduler ended before it read the request (it was in its last round). The request was for that scheduler:
            # it is taken back, and what it asked for is done here, unless another scheduler has begun meanwhile.
            if direct is None:
                st.dealt(path)
                print(f"the scheduler that was at work on this state (process {holder.get('pid')}) has ended")
                return 0
            try:
                st.lock()
            except SystemExit:
                holder = st.holder() or holder                           # (another scheduler has the state now: the request is left for it)
            else:
                st.dealt(path)
                return _here(a, st, direct)
        print(f"the scheduler at work on this state (process {holder.get('pid')}) " + ("has taken it up" if taken else "takes it up in its next round")
              + f"; `dfb fleet status --state {st.dir}` shows what came of it")
        return 0
    if direct is None:
        print(f"no scheduler is at work on this state ({st.dir})")
        return 0
    st.lock()
    return _here(a, st, direct)


def _here(a, st, direct):
    """Do on a state what a command asks for, in this process, which holds the state's lock."""
    try:
        s = scheduler.Scheduler(st, getattr(a, "nodes", None))
        direct(s)
        print(scheduler.digest(s.data))
    finally:
        remote.end_all()
        st.unlock()
    return 0


def cmd_stop(a):
    if not a.runs and not a.all:
        return _act(a, dict(do="quit"), None)
    names = None if a.all else a.runs
    # --all is ONE request, the runs and the scheduler. As two, the second was written while the round that handled the
    # first was under way; that round ended the scheduler, and the request stayed there for the next one.
    return _act(a, dict(do="stop", runs=names, **({"quit": True} if a.all else {})), lambda s: s.stop(names))


def cmd_requeue(a):
    if not a.runs and not a.failed:
        raise SystemExit("which runs? Name them, or --failed for every failed one (`dfb fleet status` lists them)")
    return _act(a, dict(do="requeue", runs=a.runs or None, failed=a.failed), lambda s: s.requeue(a.runs or None, a.failed))


def cmd_collect(a):
    names = a.runs or None

    def here(s):
        s.passive = True
        s.reload()
        s.judge(s.watch())
        s.recollect(names, a.full)
        s.collections()
        s.drain()

    return _act(a, dict(do="collect", runs=names, full=a.full), here)


# ------------------------------------------------------------------------------------------------ check
def container_isolation(node, said):
    """Can sessions on this node have containers of their own (`dfb run --isolation container`)? -> (bool, why).
    said: what the node said of itself. A native node answers for its own docker command. A docker node was asked in a
    container that was given the node's Docker socket, as the worker of such a run is; a node whose file names no socket
    takes no such run, and one where no socket is at that path was asked without it."""
    if scheduler.no_container(node):
        return False, "docker_socket = false in the nodes file: its workers are given no Docker"
    if node["mode"] == "docker" and said.get("docker_socket") is False:
        return False, f"there is no Docker socket at {node['docker_socket']} on the node (`docker_socket` in the nodes file names it)"
    box = said.get("container")
    if not isinstance(box, dict):
        return False, "the node's code does not say: it knows no container isolation (an image or checkout of an earlier version)"
    if node["mode"] == "docker" and not box.get("works") and box.get("client") is False:
        # Asked inside the image, "the docker command cannot be started" reads as if the NODE had no Docker. It has: the image has no client.
        return False, (f"the image {node['image']} holds no docker command, so a worker in it cannot start its sessions' containers. The benchmark's image is built "
                       "with a docker client (docker/README.md): build it again with this version's docker/build.sh. Until then the node's own client can be lent "
                       "to the image: mounts = [\"/usr/bin/docker:/usr/local/bin/docker:ro\"] for the node")
    return bool(box.get("works")), str(box.get("what"))


def cmd_check(a):
    cfg = nodes.load(a.nodes)
    if a.config:
        kinds = list({place.kind_key(place.kind(s)): place.kind(s) for s in read_jobs(a.config)}.values())
    else:                                                                # no job file: what a run of each dataset and setting needs, whatever its agent,
        way = [place.CONTAINER] if C.ISOLATION == place.CONTAINER else []      # under the isolation a run described on this machine is given (its setting ISOLATION)
        kinds = [[d, s, "", []] + way for d in datasets.names() for s in datasets.info(d)["settings"]]

    def one(node):                                                       # a short question first: a node that does not answer is not waited for with the long one
        ans = remote.ask(node, remote.status(node, (), check=True))
        f = remote.read_status(node, ans)
        no = scheduler.no_container(node)                                # what the nodes file rules out for the node is not asked of it
        mine = [k for k in kinds if not (no and place.CONTAINER in k[4:])]
        if f is not None and kinds:
            more = remote.read_status(node, remote.ask(node, remote.status(node, (), can=mine), node["timeout"] + 20 * len(mine))) if mine else {}
            said = {place.kind_key(c["kind"]): c for c in (more or {}).get("node", {}).get("can") or []}
            silent = "the node did not say (its answer to this question did not come)"
            f["node"]["can"] = [said.get(place.kind_key(k)) or dict(kind=k, lacks=[silent if k in mine else no]) for k in kinds]
        return ans, f

    with ThreadPoolExecutor(max(1, int(cfg["fleet"]["parallel"]))) as ex:
        answers = list(ex.map(one, cfg["nodes"]))
    out, bad, takes = {}, [], set()
    for node, (ans, f) in zip(cfg["nodes"], answers):
        name = node["name"]
        if f is None:
            why = remote.why(ans) if ans.ok is not True else "its answer could not be read: " + remote.tail(ans.out)
            out[name] = dict(answers=False, why=why)
            bad.append(name)
            print(f"{name}: NO ANSWER ({why})" if ans.ok is None else f"{name}: NOT USABLE ({why})")
            continue
        n = f["node"]
        out[name] = dict(answers=True, **n)
        box = n.get("sandbox") or {}
        works = box.get("works") is True and (n.get("landlock") or 0) >= 6
        closed = n.get("runs_writable") is False                         # nowhere to write a run: asked as the account the worker runs as (`user` of a docker node)
        # Its containers run as another account, and nothing lets the account that logs in read what a session keeps for its
        # own account alone: such a node made its runs, and each failed after five tries to pack it.
        apart = node["mode"] == "docker" and n.get("two_accounts") is True and not node["sudo"]
        if not works or n.get("shell_lacks") or closed or apart:
            bad.append(name)
        where = f"image {node['image']}" + (f" ({n['image_id'][:19]})" if n.get("image_id") else "") if node["mode"] == "docker" else f"checkout {node['checkout']}"
        print(f"{name}: answers; {node['mode']}, {where}, dfb {n.get('version')}" + (f" ({n['code']})" if n.get("code") else "")
              + (f" [this machine: {__version__}]" if n.get("version") != __version__ else ""))
        print(f"    sandbox: {'works' if works else 'DOES NOT WORK'} (Landlock version {n.get('landlock')}; {box.get('what')})")
        ok, what = container_isolation(node, n)
        out[name]["container_isolation"] = dict(possible=ok, what=what)
        print(f"    container isolation: {'possible' if ok else 'not possible'} ({what})")
        if n.get("shell_lacks"):                                         # (programs of the node itself, outside the image: a run that was made there could not be packed)
            print(f"    its own shell LACKS {', '.join(n['shell_lacks'])}: a run could be made there and not be brought home (docs/scaling.md, \"What a node must hold\")")
        if apart:
            print(f"    its containers run as another account (user = {node['user']}), and the nodes file names NO `sudo` for it: a run could be made there and not be "
                  "brought home (docs/scaling.md, \"Two accounts\")")
        little = n.get("free_gb") is not None and n["free_gb"] < node["min_free_gb"]
        print(f"    session cores: {n.get('cores')}, {n.get('free')} free now" + (f"; at most {node['sessions']} sessions by the nodes file" if node["sessions"] else "")
              + f"; {n.get('free_gb')} GB free where runs go ({node['runs']})" + (f": LESS than min_free_gb = {node['min_free_gb']:g}" if little else ""))
        if closed:
            who = f"the account its containers run as (user = {node['user']})" if node["mode"] == "docker" and node["user"] else "the account its workers run as"
            print(f"    runs directory: CANNOT BE WRITTEN by {who}: no run can start there. Give {node['runs']} on the node to that account, or name another `runs`")
        for c in n.get("can") or []:
            d, s, agent, ev = c["kind"][:4]
            boxed, through = place.CONTAINER in c["kind"][4:], place.provider_of(c["kind"])
            label = (f"{d} {s}" + (f", {place.agent_name(agent)}" if agent else "") + (f" through {through}" if through else "") + (f", evaluator {','.join(ev)}" if ev else "")
                     + (", container isolation" if boxed else ""))
            if not c["lacks"]:
                takes.add(place.kind_key(c["kind"]))
            print(f"    {label}: " + ("ready" if not c["lacks"] else "lacks " + "; ".join(c["lacks"])))
        there = lambda what: ", ".join(k for k, v in (n.get(what) or {}).items() if v)
        print(f"    agent programs there: {there('agents') or 'none'}; evaluators: {there('evaluators') or 'none'}; credentials of: {there('providers') or 'no provider'}")
        if not node["ready"]:
            print("    ready = false in the nodes file: it gets no run")
    nowhere = [k for k in kinds if place.kind_key(k) not in takes]
    if a.json:
        print(json.dumps(out))
    print()
    if bad:
        print(f"{len(bad)} of {len(cfg['nodes'])} nodes cannot take runs: {', '.join(bad)}")
    if a.config and nowhere:
        print("no node can start: " + "; ".join(f"{k[0]} {k[1]} with {place.agent_name(k[2])}" + (f" through {place.provider_of(k)}" if place.provider_of(k) else "")
                                                + (f" and {','.join(k[3])}" if k[3] else "") + (" under container isolation" if place.CONTAINER in k[4:] else "") for k in nowhere))
    if not bad and not (a.config and nowhere):
        print(f"all {len(cfg['nodes'])} nodes answer and their sandbox works" + (": every kind of run of the job file can start somewhere" if a.config else ""))
    return 1 if bad or (a.config and nowhere) else 0


# ------------------------------------------------------------------------------------------------ setup
def cmd_setup(a):
    return setup.run(a.nodes, a.names, everything=a.all, force=a.force, dry=a.dry_run)


# ------------------------------------------------------------------------------------------------ export
def cmd_export(a):
    specs = read_jobs(a.config)
    if a.only:
        specs = [s for s in specs if any(w in s["name"] for w in a.only.split(","))]
    items = export.lines(specs, a.shards, a.program, a.runs_dir)
    if not items:
        raise SystemExit(f"{a.config}: no run left to export")
    sys.stdout.write((export.slurm if a.format == "slurm" else export.shell)(items, os.path.basename(a.config), a.program))
    return 0


def register(sub):
    nodeside.register(sub)
    raw = argparse.RawDescriptionHelpFormatter
    fleet = sub.add_parser("fleet", help="the same runs on many machines (docs/scaling.md)", description=__doc__, formatter_class=raw)
    fleet.set_defaults(function=lambda a: fleet.print_help() or 2)
    f = fleet.add_subparsers(dest="fleet_command", metavar="WHAT")

    def state(p, nodes_too=False):
        p.add_argument("--state", default=None, metavar="DIR", help="the scheduler's directory (default: .fleet in the runs directory)")
        p.add_argument("-o", "--runs-dir", default=None, help=f"where runs are brought home (default: {C.RUNS})")
        if nodes_too:
            p.add_argument("--nodes", default=None, metavar="FILE", help="the nodes file (default: the one the state was made with)")

    p = f.add_parser("check", help="every node: reachable, which code, sandbox, container isolation, free session cores and disk, which data it can read", formatter_class=raw,
                     description="Asks every node of the nodes file and prints what it says. No run is started or touched; the sandbox is started once on each node, "
                                 "and a node's runs directory is made if it is not there yet.\nWhether sessions can have containers of their own there "
                                 "(`dfb run --isolation container`) is asked too: does Docker answer for the account, and is the session image of this version there. "
                                 "It is asked as a worker would find it: on a docker node in a container that is given the node's Docker socket.")
    p.add_argument("--nodes", required=True, metavar="FILE", help="the nodes file (configs/nodes.example.toml)")
    p.add_argument("-c", "--config", default=None, help="a job file: check what its runs need (their agent programs, evaluators and isolation too, and the "
                   "credentials of their providers)")
    p.add_argument("--json", action="store_true", help="also one line of JSON with everything the nodes said")
    p.set_defaults(function=cmd_check)

    p = f.add_parser("setup", help="bring this checkout to the native nodes and make it ready there", description=setup.__doc__, formatter_class=raw)
    p.add_argument("--nodes", required=True, metavar="FILE", help="the nodes file (configs/nodes.example.toml)")
    p.add_argument("names", nargs="*", metavar="NODE", help="only these nodes (default: every native node of the file)")
    p.add_argument("--all", action="store_true", help="send results/ too (the copies of the published runs: most of the size, and read at home)")
    p.add_argument("--force", action="store_true", help="also to a node where a run is under way, or whose directory is a git checkout of its own")
    p.add_argument("--dry-run", action="store_true", help="pack, and print where the checkout would be brought; no node is asked")
    p.set_defaults(function=cmd_setup)

    run = _run_parser()
    p = f.add_parser("run", parents=[run], add_help=False, conflict_handler="resolve", formatter_class=raw,
                     help="every run of a job file (or of the options of `dfb run`), on the nodes, until all are home and verified",
                     description="Places the runs on the nodes, starts them there, watches them, brings the finished ones home, verifies them and puts the parts of split runs "
                                 "together.\nStopped and started again with the same --state, it goes on from where the runs are. docs/scaling.md is the manual.")
    p.add_argument("--nodes", default=None, metavar="FILE", help="the nodes file (configs/nodes.example.toml); needed the first time, remembered in the state")
    p.add_argument("--state", default=None, metavar="DIR", help="the scheduler's directory (default: .fleet in the runs directory)")
    p.add_argument("-o", "--runs-dir", default=None, help=f"where runs are brought home (default: {C.RUNS})")
    p.add_argument("--once", action="store_true", help="one round: look, bring home what is finished, start what fits; then end")
    p.add_argument("--dry-run", action="store_true", help="ask the nodes and print where each run would go and with which command; start and write nothing")
    p.add_argument("--full", action=argparse.BooleanOptionalAction, default=None,
                   help="bring runs home with the sessions' working directories (default: without; `dfb fleet collect --full` fetches them later). Kept in the state, as "
                        "--nodes is: a scheduler started again on it without the option brings runs home so too, until --no-full")
    p.add_argument("--split", action="store_true", help="the runs given here may be split over nodes (in a job file: split = true)")
    p.set_defaults(function=cmd_run, run_actions=[x for x in run._actions if x.dest != "help"])

    p = f.add_parser("status", help="where every run stands, what the nodes last said, the limits")
    state(p)
    p.add_argument("--json", action="store_true", help="the whole state as JSON")
    p.set_defaults(function=cmd_status)

    p = f.add_parser("collect", help="bring finished runs home now")
    state(p, True)
    p.add_argument("--full", action="store_true", help="with the sessions' working directories (also for runs that are home without them, if the node still has them)")
    p.add_argument("runs", nargs="*", metavar="RUN", help="only these (default: every finished one)")
    p.set_defaults(function=cmd_collect)

    p = f.add_parser("stop", help="end the scheduler (runs under way go on), or end runs on their nodes",
                     description="Without a run: the scheduler at work on the state ends after its round; nothing is ended on the nodes. With runs (or --all): their workers "
                                 "are ended on their nodes; what they scored stays there, and `dfb fleet requeue` puts them back.")
    state(p, True)
    p.add_argument("--all", action="store_true", help="end every run on its node, and the scheduler")
    p.add_argument("runs", nargs="*", metavar="RUN")
    p.set_defaults(function=cmd_stop)

    p = f.add_parser("requeue", help="put failed or stopped runs back",
                     description="Failed and stopped runs wait again: each for the node that holds what it scored, where its worker continues, at the endpoint it had. "
                                 "A run that is named and is still on a node that has left the nodes file, or is set aside there (ready = false) and gives no answer, "
                                 "is given up on that node first (under way, or finished and not yet fetched), and goes to another node; one that had finished there "
                                 "and is whole at home is home.")
    state(p, True)
    p.add_argument("--failed", action="store_true", help="every failed run")
    p.add_argument("runs", nargs="*", metavar="RUN")
    p.set_defaults(function=cmd_requeue)

    p = f.add_parser("export", help="the runs of a job file as a shell script or an sbatch array, for a scheduler of your own", description=export.__doc__, formatter_class=raw)
    p.add_argument("-c", "--config", required=True, help="the job file")
    p.add_argument("--format", required=True, choices=("shell", "slurm"))
    p.add_argument("--shards", type=int, default=0, metavar="N", help="every run in N parts (dfb run --shard I/N), one line each")
    p.add_argument("--program", default="./dfb", help="what stands before `run ...` in every line (default: %(default)s; e.g. \"./dfb --docker\")")
    p.add_argument("-o", "--runs-dir", default=None, help="add -o DIR to every line")
    p.add_argument("--only", default=None, help="only the runs whose name contains one of these words (comma-separated)")
    p.set_defaults(function=cmd_export)
