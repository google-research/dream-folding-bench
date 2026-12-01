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
"""What is to be run: one run from the command line, or many from a job file.

    specs = from_file("configs/paper_casp16.toml")       # every run the file describes
    spec = make(agent="claude-code", model="vertex/claude-fable-5-2")

A run is described by a dictionary (`FIELDS` below): what `dfb run` takes on its command line. A job file (TOML) holds
`[defaults]` and one `[[runs]]` table per group of runs; in a table any of `agent`, `model`, `setting`, `evaluator`,
`minutes`, `effort` and `isolation` may be a list, which stands for one run per value (all combinations), and
`attempts = K` repeats every run K times (`..._r1` to `..._rK`). configs/README.md has examples; `dfb run -c FILE
--dry-run` prints what a file expands to.
"""
import itertools
import os
import re

from . import agents
from . import config as C
from . import datasets
from . import providers
from . import run as R

FIELDS = dict(name=None, agent=None, model=None, provider=None, effort=None, dataset=None, setting=None, evaluators=None, targets=None, subset=None,
              minutes=C.MINUTES, turns=None, n_concurrent=None, start_gap=None, shard=None, fallback=(), fallback_always=False, rerun="paper", env=None,
              prune_mb=None, again=None, why=None, attempt=1, split=False,       # (split: only the fleet reads it: the run may be divided over machines)
              isolation=None)                                                   # how its sessions are isolated (run.ISOLATIONS); None: this machine's setting ISOLATION
LISTS = ("agent", "model", "setting", "evaluator", "minutes", "effort", "isolation")
NAME = r"[A-Za-z0-9][A-Za-z0-9_.-]*"                 # a run's name: a directory, and on a fleet's docker nodes the name of a container
                                                     # (Docker itself wants two characters or more: docs/scaling.md)


def _shard(x):
    if not x:
        return None
    if isinstance(x, str):
        m = re.fullmatch(r"(\d+)/(\d+)", x.strip())
        if not m:
            raise SystemExit(f"--shard {x!r}: write it as I/N, for example 1/2")
        return int(m.group(1)), int(m.group(2))
    return int(x[0]), int(x[1])


def _env(x):
    """The settings of a run's gateways: {NAME: VALUE}, or NAME=VALUE ... as the command line gives them -> {NAME: "VALUE"}."""
    if isinstance(x, (list, tuple)):
        bad = [v for v in x if "=" not in v or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", v.split("=", 1)[0])]
        if bad:
            raise SystemExit(f"--env takes NAME=VALUE, not {bad[0]!r}")
        x = dict(v.split("=", 1) for v in x)
    return {k: str(v) for k, v in dict(x or {}).items()}


def _safe(text):
    """A word as part of a run's name: a name is a directory and a container, so only letters, digits, `_`, `.`, `-`."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(text)).strip("-") or "x"


def make(**kw):
    """One run's description, checked and completed. Unknown keys are an error (a misspelt option must not be dropped silently)."""
    unknown = [k for k in kw if k not in FIELDS and k != "evaluator"]     # (`evaluator`: the word of the command line and of job files for `evaluators`)
    if unknown:                                                          # (the list: the keys a job file takes, so without the two that expand() refuses there)
        raise SystemExit(f"unknown option(s) for a run: {', '.join(unknown)} (known: {', '.join(sorted((set(FIELDS) | {'evaluator'}) - set(NOT_IN_A_FILE)))}; a table of a "
                         f"job file also takes `attempts`, and `name` with words to fill in: configs/README.md)")
    s = dict(FIELDS, **{k: v for k, v in kw.items() if k in FIELDS and v is not None})
    if not s["agent"] or not s["model"]:
        raise SystemExit("a run needs an agent and a model: --agent NAME --model [PROVIDER[:INTERFACE]/]MODEL (`dfb agents` and `dfb providers` list what there is)")
    s["dataset"], s["setting"] = s["dataset"] or C.DATASET, s["setting"] or C.SETTING
    s["isolation"] = s["isolation"] or C.ISOLATION                       # settled here, so that the description says it wherever the run is then started
    if s["isolation"] not in R.ISOLATIONS:
        raise SystemExit(f"isolation {s['isolation']!r}: a run's sessions are isolated by one of {', '.join(R.ISOLATIONS)} (docs/isolation.md)")
    if kw.get("evaluator") is not None and kw.get("evaluators") is not None:
        # (given both, one was dropped without a word: the `evaluators` of a table lost to the `evaluator` of [defaults], and the run was named by the other)
        raise SystemExit("`evaluator` and `evaluators` are one option of a run: give one of them (a job file says `evaluator`, in [defaults] and in its tables alike)")
    s["evaluators"] = R.evaluators_of(kw.get("evaluator") if kw.get("evaluator") is not None else kw.get("evaluators"))
    s["provider"], s["model"] = providers.split(s["model"], s["provider"])
    s["minutes"] = float(s["minutes"])
    s["shard"] = _shard(s["shard"])
    s["fallback"] = [m for m in (s["fallback"].split(",") if isinstance(s["fallback"], str) else list(s["fallback"] or ())) if m]
    given = s["targets"] is not None
    s["targets"] = [t.strip() for t in (s["targets"].split(",") if isinstance(s["targets"], str) else list(s["targets"] or ())) if t.strip()] or None
    if given and not s["targets"]:                                       # (read as "all targets", a slip would start the whole dataset)
        raise SystemExit("--targets names no target")
    if s["targets"] and s["subset"]:
        raise SystemExit("--targets and --subset: give one of them")
    if int(s["attempt"]) < 1:
        raise SystemExit("the number of a run's repetition starts at 1")
    s["again"] = [t for t in (s["again"].split(",") if isinstance(s["again"], str) else list(s["again"] or ())) if t] or None
    if s["again"] and not str(s["why"] or "").strip():                   # (the run itself refuses it too, when it starts: said here, so that a dry run prints no line that cannot start)
        raise SystemExit("sessions are run again by hand (`again`, --again) only with the reason given (`why`, --why): it is recorded with the run")
    s["env"] = _env(s["env"])
    s["split"] = bool(s["split"])
    if not s["name"]:                                                    # an agent or a dataset given by path is named by its directory
        s["name"] = R.default_name(_safe(agents.name_of(s["agent"])), _safe(s["model"]), _safe(_dataset_word(s["dataset"])), s["setting"], s["evaluators"], s["minutes"], s["attempt"],
                                   s["isolation"])
        if s["shard"]:
            s["name"] += f"_part{s['shard'][0]}of{s['shard'][1]}"
    if not re.fullmatch(NAME, s["name"]):
        raise SystemExit(f"the run name {s['name']!r} must be letters, digits, '_', '.', '-', the first a letter or digit (it names a directory and a container)")
    return s


def _dataset_word(dataset):
    """What a dataset is called in the name of a run. A session can read the path of its workspace, and with it the name
    of its run: so not the dataset's own name, which says where its targets are from, but the word its description gives
    for this (`run_word` in dataset.json; the two datasets here: set16, set12). A dataset without one is called by its
    directory."""
    try:
        word = datasets.info(dataset).get("run_word")
    except (OSError, ValueError, SystemExit):
        word = None
    return word or (os.path.basename(os.path.abspath(dataset)) if os.path.sep in dataset else dataset)


OVER = ("targets", "subset", "n_concurrent", "start_gap", "prune_mb", "env")     # what a command line may lay over the runs of a job file: how
                                                                                 # they are run here, and which part of them; never what is run
# Two fields of a description that are no keys of a job file (configs/README.md lists its keys), each with the key the
# file has in its place. They were taken without a word: `attempt = 3` gave one run, where `attempts = 3` gives three
# (the number of a repetition is counted here); a list under `evaluators` gave one run with every entry and dropped
# its "none", where a list under `evaluator` gives one run per entry.
NOT_IN_A_FILE = {"attempt": "`attempts = K` repeats every run K times; the number of a repetition is counted and never given",
                 "evaluators": "`evaluator` and `evaluators` are one option of a run, and a job file says `evaluator` (a list there stands for one run per entry)"}


def expand(table, defaults=None, over=None):
    """One `[[runs]]` table of a job file -> the runs it stands for. over: options of the command line laid over every run."""
    t = dict(defaults or {}, **table)
    for k, instead in NOT_IN_A_FILE.items():
        if k in t:
            raise SystemExit(f"`{k}` is no key of a job file, in [defaults] or in a [[runs]] table: {instead}")
    for k, v in (over or {}).items():
        if v is None or v == []:
            continue
        if k not in OVER:
            raise SystemExit(f"{k} cannot be laid over the runs of a job file")
        if k == "env":
            t["env"] = dict(_env(t.get("env")), **_env(v))
        else:
            t[k] = v
            if k in ("targets", "subset"):                               # one or the other
                t.pop("subset" if k == "targets" else "targets", None)
    attempts = int(t.pop("attempts", 1))
    if attempts < 1:
        raise SystemExit(f"attempts = {attempts}: a run is made at least once")
    template = t.pop("name", None)
    axes = [(k, t[k] if isinstance(t[k], list) else [t[k]]) for k in LISTS if k in t]
    efforts = len(dict(axes).get("effort", [])) > 1                      # several efforts of one model: the name must tell them apart
    out = []
    for combo in itertools.product(*[v for _, v in axes]):
        one = dict(t, **{k: v for (k, _), v in zip(axes, combo)})
        for k in range(1, attempts + 1):
            spec = make(**dict(one, attempt=k))
            if template:
                try:
                    spec["name"] = template.format(agent=_safe(agents.name_of(spec["agent"])), model=_safe(spec["model"]), dataset=_safe(_dataset_word(spec["dataset"])),
                                                   setting=spec["setting"], evaluator="-".join(spec["evaluators"]) or "none", minutes=f"{spec['minutes']:g}",
                                                   effort=_safe(spec["effort"] or "default"), isolation=spec["isolation"], k=k)
                except (KeyError, IndexError, ValueError) as ex:
                    raise SystemExit(f"the name {template!r} of a [[runs]] table cannot be filled in ({ex}): it may use {{agent}} {{model}} {{dataset}} {{setting}} {{evaluator}} {{minutes}} "
                                     f"{{effort}} {{isolation}} {{k}}")
                if not re.fullmatch(NAME, spec["name"]):
                    raise SystemExit(f"the run name {spec['name']!r} (from {template!r}) must be letters, digits, '_', '.', '-', the first a letter or digit "
                                     f"(it names a directory and a container)")
            elif efforts:
                head, _, tail = spec["name"].rpartition("_r")
                spec["name"] = f"{head}_effort-{_safe(spec['effort'])}_r{tail}"
            out.append(spec)
    return out


def from_file(path, over=None):
    """A job file -> every run it describes, in order. Two runs of the same name are an error.
    over: options of the command line laid over every run (OVER)."""
    import tomllib
    try:
        with open(path, "rb") as f:
            doc = tomllib.load(f)
    except OSError as ex:
        raise SystemExit(f"{path}: the job file cannot be read ({ex.strerror})")
    except tomllib.TOMLDecodeError as ex:
        raise SystemExit(f"{path}: not a job file ({ex})")
    stray = [k for k in doc if k not in ("defaults", "runs", "about")]
    if stray:
        raise SystemExit(f"{path}: unknown table(s) {', '.join(stray)} (a job file has [defaults] and [[runs]])")
    specs = [s for table in doc.get("runs", []) for s in expand(table, doc.get("defaults"), over)]
    if not specs:
        raise SystemExit(f"{path}: no [[runs]] table")
    names = [s["name"] for s in specs]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise SystemExit(f"{path}: more than one run is named {', '.join(twice)} (give the tables a `name` with {{k}} in it, or different options)")
    return specs


def command(spec, program="dfb"):
    """The command line that starts this one run (what the fleet sends to a machine, what --dry-run prints)."""
    a = [program, "run", "--name", spec["name"], "--agent", spec["agent"], "--model", (spec["provider"] + "/" if spec["provider"] else "") + spec["model"],
         "--dataset", spec["dataset"], "--setting", spec["setting"], "--evaluator", ",".join(spec["evaluators"]) or "none", "--minutes", f"{spec['minutes']:g}",
         "--rerun", spec["rerun"]]
    if spec.get("isolation"):                                            # (a description made before there was a choice has none: the machine that starts it decides)
        a += ["--isolation", spec["isolation"]]
    for flag, key in (("--effort", "effort"), ("--max-turns", "turns"), ("--n-concurrent", "n_concurrent"), ("--start-gap", "start_gap"), ("--subset", "subset"),
                      ("--prune-mb", "prune_mb")):
        if spec.get(key) is not None:
            a += [flag, f"{spec[key]:g}" if isinstance(spec[key], float) else str(spec[key])]
    if spec.get("targets"):
        a += ["--targets", ",".join(spec["targets"])]
    if spec.get("shard"):
        a += ["--shard", f"{spec['shard'][0]}/{spec['shard'][1]}"]
    if spec.get("fallback"):
        a += ["--fallback-model", ",".join(spec["fallback"])]
    if spec.get("fallback_always"):
        a += ["--fallback-always"]
    for k, v in sorted((spec.get("env") or {}).items()):                 # the settings of the run's gateway (the endpoint's location, for one)
        a += ["--env", f"{k}={v}"]
    if spec.get("again"):                                                # sessions run a second time by hand, and why: a job file may say so, and `dfb run -c`
        a += ["--again", ",".join(spec["again"])]                        # does it. Left out of this line, what a dry run printed started something else:
        if spec.get("why"):                                              # the run was continued and nothing was run again
            a += ["--why", str(spec["why"])]
    return a
