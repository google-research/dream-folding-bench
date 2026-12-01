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
"""The commands that run the benchmark and say what there is to run: run, merge, rescore, agents, providers, datasets."""
import json
import os
import resource
import shlex
import sys
import threading
import time

from . import agents
from . import config as C
from . import cores
from . import datasets
from . import jobs
from . import providers
from . import run as R
from . import tasktext


def _say(text):
    print(time.strftime("%H:%M:%S ") + text, flush=True)


def describe(spec, pl):
    """One line per run for the plan that is printed before anything starts."""
    return (f"{spec['name']}: {pl['agent']['name']} + {pl['model']} through {pl['provider']} ({pl['api']}), effort {pl['effort']}; {pl['dataset']}, {pl['setting']}, "
            f"evaluator {','.join(pl['evaluators']) or 'none'}; {len(pl['records'])} targets, {sum(len(r['units']) for _, r in pl['records'])} units; "
            f"{spec['minutes']:g} min a session, isolation {pl['isolation']}; task text {tasktext.checksum(pl['text'])[:8]}")


def off_the_session_cores():
    """Bind this process, the examiner, to the hardware threads the machine keeps for everything but sessions
    (config.SHARED_CORES), as far as it may run on them. -> the threads it is bound to now, or None: left as it was.
    Everything the examiner starts for itself inherits this: the gateways, the supervisors, the scoring program, the
    evaluators' reports on every version of a model. Left on every thread of the machine, that work ran on the cores of
    the sessions: under sandbox isolation a session lost a share of its one core to the scoring of the sessions that
    had just ended (a container's share is kept apart by its control group), and the two ways to isolate gave a session
    different compute. A session's own core is set by its sandbox, or by Docker for its container, as before.
    Left as it was: a process that may run on none of those threads (an examiner that was given the session cores and
    no other), and a machine whose settings keep no core back from the sessions."""
    try:
        mine = os.sched_getaffinity(0)
        ours = (set(C.SHARED_CORES) - {t for core in C.SESSION_CORES for t in core}) & mine
        if not ours or ours == mine:
            return None
        os.sched_setaffinity(0, ours)                                    # of this thread: every later thread and process starts with it
        for thread in os.listdir("/proc/self/task") if os.path.isdir("/proc/self/task") else []:
            try:                                                         # ... and of the threads there are already: a library for numbers starts
                os.sched_setaffinity(int(thread), ours)                  # a handful of its own when it is loaded, each with what the process had then
            except (OSError, ValueError):
                pass
        return sorted(ours)
    except (AttributeError, OSError):                                    # (a system without the call: nothing is bound there)
        return None


CORE_PATTERN = "/proc/sys/kernel/core_pattern"      # what the kernel does with the memory of a process that dies of a signal ("|program ...": pipes it to that program)


def away_from_the_crash_handler(pattern=None):
    """Set the soft core limit of this process, the examiner, to 1 where the machine pipes the memory of a process that
    dies of a signal to a program (kernel.core_pattern begins with "|": the crash reporter of a distribution) and the
    hard limit allows it. -> 1, or None: left as it was. The kernel starts such a program as root, outside every sandbox
    and container; a limit of 0 does not stop it, and at a limit of exactly 1 it starts nothing (sandbox/llsandbox.py,
    core_limit(), has the rule and gives a session that limit). Everything the examiner starts for itself inherits
    this one: the gateways, which hold the provider's credentials in their memory, the supervisors, the relays. Under
    the limit the command was started with, one of them that died of a signal was handed to that program, memory and
    all. The soft limit alone: the hard one stays, and the sandbox finds by it what it may give a session.
    Left as it was: a pattern that is no pipe or cannot be read (no such program is started; whether a core file is
    written stays with whoever started the command), a limit that is 1 already, and a hard limit of 0, which nothing
    can raise (`dfb doctor` says what follows from that one)."""
    try:
        with open(pattern or CORE_PATTERN, "rb") as f:
            if f.read(1) != b"|":                                        # (as the kernel reads it: by the first character)
                return None
        soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
        if soft == 1 or hard == 0:
            return None
        resource.setrlimit(resource.RLIMIT_CORE, (1, hard))
        return 1
    except (OSError, ValueError):
        return None


def execute(specs, runs_dir=None, dry=False, say=_say, preflight=True):
    """Run every described run on this machine: their sessions share the machine's session cores, one core each, so several
    runs go side by side as far as there are cores. -> [summary]."""
    plans = []
    for s in specs:
        only = s["targets"] or (datasets.subset(s["dataset"], s["subset"]) if s.get("subset") else None)
        plans.append((s, only, R.plan(s["agent"], s["model"], s["provider"], s["effort"], s["dataset"], s["setting"], s["evaluators"], only, s["shard"], s.get("isolation"))))
    for s, _, pl in plans:
        say(describe(s, pl))
        first = pl["model"].split("/")[0]
        if "/" in pl["model"] and not s["provider"]:                     # (`-m PROVIDER/MODEL` with a slip in the provider's name, or without the file that names it)
            say(f"{s['name']}: `{first}` is no provider here (`dfb providers` lists them): the model is called `{pl['model']}` as it stands, at {pl['provider']}")
    if dry:
        for s, _, _ in plans:
            print(shlex.join(jobs.command(s)))                           # (as a shell takes it: the reason of sessions run again by hand is a sentence)
        return []
    off_the_session_cores()                                              # before a thread or a process is started
    away_from_the_crash_handler()                                        # (the same: what the examiner starts from here on has its core limit)
    if preflight:                                                        # what the runs need on this machine, before the first session starts
        from . import doctor
        lacking = {}
        for s, _, pl in plans:
            targets = tuple(r["target"] for _, r in pl["records"])
            key = (pl["dataset"], pl["setting"], s["agent"], tuple(pl["evaluators"]), targets, pl["isolation"])
            if key not in lacking:
                lacking[key] = doctor.missing(pl["dataset"], pl["setting"], s["agent"], pl["evaluators"], targets, runs_dir, pl["isolation"])
        bad = sorted({m for v in lacking.values() for m in v})
        if bad:
            raise SystemExit("this machine lacks what these runs need:\n  " + "\n  ".join(bad) + "\n`dfb doctor` says more; the closed-book setting needs no data; "
                             "`dfb --docker ...` brings everything but the data (an agent of your own: agents/README.md says how its program reaches the image). "
                             "(--no-preflight starts all the same.)")
    for s, _, pl in plans:                                               # the credentials of every provider, before the first session starts
        if pl["api"] not in ("none", "proxy"):
            ok, what = providers.credentials(pl["provider_record"])
            if not ok:
                raise SystemExit(f"{s['name']}: the provider {pl['provider']} needs {what}, which is not here (docs/models.md)")
            lack = providers.prepare(pl["provider_record"])
            if lack:
                raise SystemExit(f"{s['name']}: the provider {pl['provider']} needs {lack} (docs/models.md)")
    pool = cores.CorePool(lock_dir=os.path.join(runs_dir or C.RUNS, ".locks"))
    out, errors = {}, {}

    def one(s, only, place, pl):
        try:
            out[s["name"]] = R.run(s["name"], s["agent"], s["model"], s["provider"], s["effort"], s["dataset"], s["setting"], s["evaluators"], only, s["minutes"],
                                   s["turns"], False, s["n_concurrent"], s["shard"], s["fallback"], s["fallback_always"], s["rerun"], runs_dir, pool, say, s["start_gap"],
                                   s["env"], s["prune_mb"], place, s["again"], s["why"], pl["isolation"])
        except BaseException as ex:                                      # one run that fails does not end the others; it is reported at the end
            errors[s["name"]] = str(ex) if isinstance(ex, SystemExit) else f"{type(ex).__name__}: {ex}"
            say(f"{s['name']}: FAILED ({errors[s['name']]})")

    threads = [threading.Thread(target=one, args=(s, only, place, pl), name=s["name"]) for place, (s, only, pl) in enumerate(plans)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print()
    for s in specs:
        r = out.get(s["name"])
        if r:
            print(f"{s['name']}: GDT_TS {r['gdt_ts_mean']}, TM-score {r['tm_mean']}" + (f", lDDT {r['lddt_mean']}" if r.get("lddt_mean") is not None else "")
                  + f"; {r['targets'] - r['targets_without_model']} of {r['targets']} targets with a model"
                  + (f"; {r['units_with_error']} of {r['units']} units are zero because their model could not be scored (`error` in units.jsonl)" if r.get("units_with_error") else "")
                  + f"; {os.path.join(runs_dir or C.RUNS, s['name'])}")
        else:
            print(f"{s['name']}: FAILED: {errors.get(s['name'])}")
    if errors:
        raise SystemExit(1)
    return [out[s["name"]] for s in specs]


def specs(a):
    """The runs a command line of `dfb run` describes (parsed options -> run descriptions). `dfb fleet run` takes the same
    options and reads them through this function."""
    if a.n_concurrent is not None and a.n_concurrent < 1:
        raise SystemExit("-n: at least one session at a time")
    if a.config:
        # What is run is what the job file says. Options that say what is run are refused beside it (dropped in silence,
        # they would leave someone believing they had run something else); options about how the runs go on this machine,
        # and about which part of them, are laid over every run of the file.
        what = {"--agent": a.agent, "--model": a.model, "--provider": a.provider, "--dataset": a.dataset, "--setting": a.setting, "--evaluator": a.evaluator,
                "--effort": a.effort, "--minutes": a.minutes, "--max-turns": a.max_turns, "--attempts": a.attempts, "--shard": a.shard,
                "--fallback-model": a.fallback_model, "--fallback-always": a.fallback_always or None, "--rerun": a.rerun, "--name": a.name,
                "--again": a.again, "--why": a.why, "--isolation": a.isolation}
        given = [k for k, v in what.items() if v is not None]
        if given:
            raise SystemExit(f"-c {a.config}: {', '.join(given)} {'says' if len(given) == 1 else 'say'} what is run, and with a job file that is the file's to say: "
                             f"change it there, or give one run without -c. (Beside -c: --only, --targets, --subset, -n, --start-gap, --env, --prune-mb, -o, --dry-run.)")
        runs = jobs.from_file(a.config, over=dict(targets=a.targets, subset=a.subset, n_concurrent=a.n_concurrent, start_gap=a.start_gap, prune_mb=a.prune_mb,
                                                   env=a.env or None))
        if a.only is not None:
            words = [w for w in a.only.split(",") if w]
            kept = [s for s in runs if any(w in s["name"] for w in words)]
            if not kept:
                raise SystemExit(f"--only {a.only}: no run of {a.config} has that in its name; its runs are\n  " + "\n  ".join(s["name"] for s in runs))
            runs = kept
    else:
        if a.only is not None:
            raise SystemExit("--only chooses among the runs of a job file (-c FILE)")
        if not a.agent or not a.model:
            raise SystemExit("dfb run needs --agent and --model (or -c FILE); `dfb agents` and `dfb providers` list what there is")
        attempts = 1 if a.attempts is None else a.attempts
        if attempts < 1:
            raise SystemExit(f"-k {attempts}: a run is made at least once")
        base = dict(agent=a.agent, model=a.model, provider=a.provider, effort=a.effort, dataset=a.dataset, setting=a.setting, evaluator=a.evaluator,
                    targets=a.targets, subset=a.subset, minutes=C.MINUTES if a.minutes is None else a.minutes, turns=a.max_turns, n_concurrent=a.n_concurrent,
                    start_gap=a.start_gap, shard=a.shard, fallback=a.fallback_model, fallback_always=a.fallback_always, rerun=a.rerun or "paper",
                    prune_mb=a.prune_mb, env=a.env or None, again=a.again, why=a.why, isolation=a.isolation)
        if a.name and attempts > 1 and "{k}" not in a.name:
            raise SystemExit("--name with --attempts: put {k} into the name, for example --name myrun_r{k}")
        if a.again and attempts > 1:
            raise SystemExit("--again is for one run: give its --name")
        try:
            names = [a.name.format(k=k) if a.name else None for k in range(1, attempts + 1)]
        except (KeyError, IndexError, ValueError) as ex:
            raise SystemExit(f"--name {a.name!r} cannot be filled in ({ex}): only {{k}}, the number of the repetition, may stand in it")
        runs = [jobs.make(**dict(base, attempt=k, name=names[k - 1])) for k in range(1, attempts + 1)]
    return runs


def cmd_run(a):
    # A directory for the runs that is given by a relative path is made whole here, where the command is given: the run is
    # then the one of the full path, in what it prints and for every session (run.run() says what a relative one led to).
    execute(specs(a), a.runs_dir and os.path.abspath(a.runs_dir), a.dry_run, preflight=not a.no_preflight)


def cmd_merge(a):
    print(json.dumps(R.merge(a.name, a.parts, a.runs_dir), indent=1))


def cmd_rescore(a):
    try:                                                                 # asked before a run is opened: a Python without them once ended this command in a traceback
        from .scoring import score  # noqa: F401
    except ImportError as ex:
        raise SystemExit(f"scoring needs numpy and scipy, which this Python lacks ({ex}). `./dfb --docker rescore RUN` scores in the image; or name a Python that has "
                         f"both with DFB_PYTHON.")
    failed = []
    for name in a.runs:
        record = R.rescore(name, a.runs_dir)
        print(json.dumps(record), flush=True)
        if record.get("failed"):                                         # (the check this command is for: it ended well where the scoring program failed on every model)
            failed.append(f"{record['run']}: {record['failed']} of its units")
    if failed:
        raise SystemExit(f"the scoring program failed here where the run had scored the model ({'; '.join(failed)}): their lines in units_rescored.jsonl have zero GDT_TS "
                         f"and TM-score, and `error` says why. A scorer that fails where the run's did not is not the scorer of the run.")


def cmd_agents(a):
    if a.name:
        ag = agents.load(a.name)
        bad = agents.check(ag)
        print(json.dumps({k: v for k, v in ag.items() if k not in ("files",)}, indent=1))
        print("\nproblems: " + ("; ".join(bad) if bad else "none"))
        return 1 if bad else 0
    every, names, unread = providers.load(), agents.names(), 0
    width = max([len(n) for n in names] + [14])                          # (a name longer than the column once pushed the rest of its line out of place)
    for n in names:
        try:
            ag = agents.load(n)
        except SystemExit as ex:                                         # one file that is no description (a slip in it; another JSON file that lies in a
            unread += 1                                                  # directory of DFB_AGENTS_PATH) once ended the list there: the others were not shown
            print(f"{n.ljust(width)} {'NOT READABLE':14s} (what is wrong is said on standard error)")
            print(ex, file=sys.stderr)
            continue
        bad = agents.check(ag)
        ways = [p for p in every if providers.api_for(ag, every[p])] + [x for x in ("proxy", "none") if x in ag["endpoints"]]
        state = "NOT USABLE" if bad else "here" if agents.there(ag) else "NOT INSTALLED"
        about = f"its description is not usable (`dfb agents {n}` says why): {bad[0]}" if bad else ag.get("about") or ""
        print(f"{n.ljust(width)} {state:14s} providers: {', '.join(ways):40s} {about[:110]}")
    print("\nA description of your own: `--agent path/to/agent.json`, or a directory named in DFB_AGENTS_PATH (agents/README.md).")
    return 1 if unread else 0


def cmd_providers(a):
    every = providers.load()
    width = max([len(n) for n in every] + [11])
    for n, p in every.items():
        ok, what = providers.credentials(p)
        print(f"{n.ljust(width)} {'ready' if ok else 'no credentials':15s} interfaces: {', '.join(p.get('apis', [])):38s} {what}")
    print("\nA model is named [PROVIDER[:INTERFACE]/]MODEL, for example vertex/claude-fable-5-2 or openrouter/qwen/qwen3-coder. A run uses the first interface of its "
          "provider that its agent can talk; one that needs another names it: vertex:openai-chat/gemini-4-neon (docs/models.md).")


def cmd_datasets(a):
    if a.name:
        recs = datasets.load(a.name)
        for r in recs:
            print(f"{r['target']:10s} {r['length']:5d} residues  released {r['release_date']}  units {' '.join(u['unit'] for u in r['units'])}")
        return
    for n in datasets.names():
        recs, info = datasets.load(n), datasets.info(n)
        miss = datasets.missing_references(n)
        print(f"{n:8s} {len(recs)} targets, {sum(len(r['units']) for r in recs)} evaluation units; settings: {', '.join(info['settings'])}; "
              f"references: {'all there' if not miss else f'{len(miss)} missing (datasets/{n}/README.md)'}")
        print(f"         {info.get('about', '')}")


def register(sub):
    p = sub.add_parser("run", help="fold every target once with one agent and score it", description=R.__doc__, formatter_class=__import__("argparse").RawDescriptionHelpFormatter)
    p.add_argument("-a", "--agent", dest="agent", help="the agent program: a name of `dfb agents`, or the path of a description of your own")
    p.add_argument("-m", "--model", help="[PROVIDER[:INTERFACE]/]MODEL: the model's name is passed to the agent program as it is; PROVIDER says where its calls go "
                   "(`dfb providers`); INTERFACE names the interface the run uses, where it is not the provider's first that the agent can talk "
                   "(vertex:openai-chat/gemini-4-neon; docs/models.md)")
    p.add_argument("--provider", help="the model provider, if not given with the model: PROVIDER or PROVIDER:INTERFACE")
    p.add_argument("-d", "--dataset", default=None, help=f"the dataset (default: {C.DATASET}; `dfb datasets`)")
    p.add_argument("--setting", default=None, choices=datasets.SETTINGS, help=f"what a session has to work with (default: {C.SETTING})")
    p.add_argument("--evaluator", default=None, help=f"none, or a comma-separated list of geometry, physics, rosetta (default: {C.EVALUATORS_DEFAULT})")
    p.add_argument("--effort", default=None, help="the model's reasoning effort, in the agent program's own words (default: what the agent's description names, "
                   f"`dfb agents NAME` shows it; where it names none: {C.EFFORT}, which the program is given as that word)")
    p.add_argument("--minutes", type=float, default=None, help=f"the longest a session may take (default: {C.MINUTES:g})")
    p.add_argument("--max-turns", type=int, default=None, help=f"turn limit of a session, for agent programs that take one (default: {C.TURNS})")
    p.add_argument("-k", "--attempts", type=int, default=None, help="repeat the whole run this many times (runs ..._r1 to ..._rK)")
    p.add_argument("-n", "--n-concurrent", type=int, default=None, help="sessions of a run at a time (default: one per session core of the machine)")
    p.add_argument("--start-gap", type=float, default=None, help=f"seconds between two session starts (default: {C.START_GAP:g})")
    p.add_argument("--targets", default=None, help="only these targets (comma-separated)")
    p.add_argument("--subset", default=None, help="only a named subset of the dataset (datasets/<name>/subsets.json)")
    p.add_argument("--shard", default=None, metavar="I/N", help="only part I of N of the targets (one part per machine; `dfb merge` joins them)")
    p.add_argument("--fallback-model", default=None, help="model(s) the gateway serves besides the one under test when a session is run again after a safeguard's stop")
    p.add_argument("--fallback-always", action="store_true", help="serve the fallback model from the first attempt on")
    p.add_argument("--rerun", default=None, choices=R.RERUN, help="which sessions are run a second time (default: paper, the rule of the published results; docs/rules.md)")
    p.add_argument("--isolation", default=None, choices=R.ISOLATIONS, help="how a session is isolated: sandbox = the kernel sandbox, the way of the published results; "
                   f"container = a container of its own for every session, with the same sandbox inside it (needs Docker and the session image; docs/isolation.md) "
                   f"(default: {C.ISOLATION})")
    p.add_argument("--env", action="append", default=[], metavar="NAME=VALUE", help="a setting of this run for its sessions' gateways, e.g. GOOGLE_CLOUD_LOCATION=eu (may be given more than once)")
    p.add_argument("--prune-mb", type=float, default=None, help="after a session is scored, remove the files of its workspace and of its private directory (its home "
                   "and temporary files) that are larger than this many megabytes; the model stays, and so does Gemini CLI's record of the chat, which the tables read")
    p.add_argument("--again", default=None, metavar="TARGETS", help="run the sessions of these targets of a finished run a second time by hand (only sessions "
                   "without a model, only once; needs --why, and the run as it was made: its --name and its own --targets, --subset or --shard. Refused, with "
                   "nothing started, where no run of the name is here or a target the command names has no lines in it yet)")
    p.add_argument("--why", default=None, help="with --again: the reason, recorded with the run (repairs.jsonl)")
    p.add_argument("--name", default=None, help="the run's name (default: made from what is run)")
    p.add_argument("-c", "--config", default=None, help="a job file with many runs (configs/README.md). What is run is the file's to say; beside it only "
                   "--only, --targets, --subset, -n, --start-gap, --env, --prune-mb, -o, --dry-run")
    p.add_argument("--only", default=None, help="with -c: only the runs whose name contains one of these words (comma-separated)")
    p.add_argument("-o", "--runs-dir", default=None, help=f"where runs are written (default: {C.RUNS})")
    p.add_argument("--dry-run", action="store_true", help="print what would be run, start nothing")
    p.add_argument("--no-preflight", action="store_true", help="do not check first that this machine has what the runs need")
    p.set_defaults(function=cmd_run)

    p = sub.add_parser("merge", help="put the parts of one run together (runs started with --shard)")
    p.add_argument("name")
    p.add_argument("parts", nargs="+")
    p.add_argument("-o", "--runs-dir", default=None)
    p.set_defaults(function=cmd_merge)

    p = sub.add_parser("rescore", help="score the final models of finished runs again (adds lDDT to runs of earlier code; checks a scorer built elsewhere)")
    p.add_argument("runs", nargs="+")
    p.add_argument("-o", "--runs-dir", default=None)
    p.set_defaults(function=cmd_rescore)

    p = sub.add_parser("agents", help="the agent programs there are descriptions for")
    p.add_argument("name", nargs="?", help="show and check one description")
    p.set_defaults(function=cmd_agents)

    p = sub.add_parser("providers", help="the model providers and whether their credentials are on this machine")
    p.set_defaults(function=cmd_providers)

    p = sub.add_parser("datasets", help="the datasets; with a name: its targets")
    p.add_argument("name", nargs="?")
    p.set_defaults(function=cmd_datasets)
