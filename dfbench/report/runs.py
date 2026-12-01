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
"""Finished runs, read from their directories: the present form (run.py) and the earlier one of the published runs.

    runs, unread = find(["runs"])         # every run directory under the given ones; [(path, why it could not be read)]
    wholes, inside = assemble(runs)       # the parts of one run joined; [(run, the merged run that holds it already)]
    w.test                                # what was tested: Test(agent, model, effort, dataset, setting, evaluators, minutes, checksum, isolation)
    w.rows                                # {unit: its line of units.jsonl}, with lDDT where a run keeps it in a file of its own
    w.mean("gdt_ts", units)               # the score of the run over these units (None if a unit has no such value)
    w.first_rows()                        # the run as it first ended, before any session was run again
    w.curve([30, 60, 180], units)         # the score over time: the mean score of the models held at each minute
    w.odd()                               # what stands beside its scores and is no number: taken as not recorded, and said
    w.faulty(units)                       # the units whose line carries an error of the scoring: in the score as the line has them, and said

What a run tested is read from its run.json, never from its name. docs/results.md describes the files, and what the
earlier form lacks; the differences are dealt with in this module and in sessions.py, nowhere else.
"""
import collections
import functools
import json
import math
import os
import re
import statistics

from .. import datasets
from .. import tasktext

# What a run tested. isolation: how its sessions were isolated (run.ISOLATIONS); a run that does not say was made in the sandbox,
# as every run was before there was a choice.
Test = collections.namedtuple("Test", "agent model effort dataset setting evaluators minutes checksum isolation", defaults=("sandbox",))
SETTINGS = ("closed-book", "sequence-only", "open-book")      # the order of the columns: from no data to all of it
KEYS = ("gdt_ts", "tm", "lddt")
# What a unit line holds beside the scores and the tables use as numbers: they sum, compare and print it. The cost and the
# turns are the agent program's own word (its closing record, which is any JSON the program prints); the others the examiner counted.
BESIDE = ("minutes", "cost_usd", "turns", "atoms_per_residue", "versions")
MOST = 1e12                      # no session takes so many minutes, dollars or turns; and sums of smaller numbers stay numbers
# The task texts of the published runs: checksum -> setting, for the six kinds of run in results/published (a test holds this
# table to them). A run of the earlier form recorded only whether its sessions had databases, which says open-book and
# sequence-only alike: its task text tells the two apart, by this table or by the texts this code gives (setting_of).
PUBLISHED_TEXTS = {"e634e596729c55310173aeefd5050018": "open-book", "37a3312ad99920e01f1a25eef0490bf5": "open-book", "2765c3e66fde8e94700dd0a026f33469": "open-book",
                   "2b54b1864fffdd20eb8206f36613ed2f": "open-book",
                   "60f8b014ee5cbfe608eb3fc6353d1300": "closed-book", "1a19c2e636d017f3342375a09aaa5665": "closed-book"}


class Unreadable(Exception):
    """A directory that looks like a run and cannot be read as one; the text says why."""


def jsonl(path):
    """The records of a JSON-lines file; [] without the file. A line that does not parse is left out (the last line of a
    file that a run is writing at this moment), and so is one that is nested deeper than Python reads: lists inside lists,
    thousands deep, are another error to the parser (RecursionError). One such line, which only other means than this
    code write, ended every command that read the file, and with it the tables of every run of the directory."""
    out = []
    try:
        with open(path, errors="replace") as f:
            for line in f:
                try:
                    x = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if isinstance(x, dict):
                    out.append(x)
    except OSError:
        pass
    return out


def natural(name):
    """Sort key that puts r2 before r10."""
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", name)]


# ------------------------------------------------------------------------------------------------ what a run is compared on
_sets = {}


def dataset(name):
    """The evaluation units of a dataset: dict(name, title, units, targets, units_of {target: [units]}, target_of {unit: target}),
    or None where the dataset is not on this machine."""
    if name not in _sets:
        try:
            recs = datasets.load(name) if name else None
        except (SystemExit, ValueError, KeyError, TypeError):
            recs = None
        if recs is None:
            _sets[name] = None
        else:
            units_of = {t["target"]: [u["unit"] for u in t["units"]] for t in recs}
            info = datasets.info(name)
            _sets[name] = dict(name=name, title=info.get("title") or name, units=[u for us in units_of.values() for u in us], targets=list(units_of),
                               units_of=units_of, target_of={u: t for t, us in units_of.items() for u in us})
    return _sets[name]


@functools.lru_cache(None)
def standard_text(name, setting, evaluators):
    """The checksum of the task text this code gives a run of that dataset, setting and evaluators; None if it has none."""
    try:
        return tasktext.checksum(tasktext.task_text(name, setting, list(evaluators)))
    except (SystemExit, KeyError, OSError, TypeError):
        return None


def setting_of(head, name, evaluators):
    """The setting of a run. The present form records it. The earlier form is told by its task text, and where the text is
    not a known one by `databases` (true: open-book, false: closed-book)."""
    if head.get("setting"):
        return head["setting"]
    md5 = head.get("prompt_md5")
    if md5 in PUBLISHED_TEXTS:
        return PUBLISHED_TEXTS[md5]
    for s in datasets.SETTINGS:
        if md5 and md5 == standard_text(name, s, evaluators):
            return s
    return "unknown" if head.get("databases") is None else "open-book" if head["databases"] else "closed-book"


def _dataset_with(targets):
    """Runs older than the record of the dataset: the one dataset on this machine that has all their targets."""
    fit = [n for n in datasets.names() if dataset(n) and targets and set(targets) <= set(dataset(n)["targets"])]
    return fit[0] if len(fit) == 1 else None


def _same_set(md5, also=()):
    """A run whose record of its dataset names none on this machine: the dataset was given by a path, and the path is of
    another machine, or `dfb publish` took a home directory out of it. -> the dataset whose set.json is the one the run was
    made with, by the checksum the present form records (never by the targets alone): one of `also` (named on the command
    line) before those of this machine; None if there is none."""
    for name in list(also) + datasets.names():
        try:
            if md5 and datasets.checksum(name) == md5:
                return name
        except OSError:
            continue
    return None


# ------------------------------------------------------------------------------------------------ one run directory
def _rows(path, name="units.jsonl"):
    rows = {}
    for r in jsonl(os.path.join(path, name)):
        if "unit" in r and "target" in r:
            rows[r["unit"]] = r                                          # a unit that stands twice: the last line counts
    return rows


def _number(v):
    """Is this a number a table can take: an integer or a float, finite, and no truth value?"""
    try:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    except OverflowError:                                                # (an integer of hundreds of digits is no float: asked for one, it raises)
        return False


def amount(v):
    """Is this a number of minutes, dollars, turns, atoms or versions: a number (_number) that is not negative and not
    beyond every session (MOST)?"""
    return _number(v) and 0 <= v <= MOST


class Run:
    """One run directory. also: datasets named on the command line, for a run that recorded its dataset by another path."""

    def __init__(self, path, also=()):
        self.path = os.path.abspath(path)
        self.name = os.path.basename(self.path.rstrip("/"))
        try:
            with open(os.path.join(self.path, "run.json")) as f:
                self.head = json.load(f)
        except (OSError, ValueError, RecursionError) as ex:                # (the last: a record nested deeper than Python reads, as in jsonl)
            raise Unreadable(f"run.json cannot be read ({type(ex).__name__})")
        if not isinstance(self.head, dict):
            raise Unreadable("run.json is not a record")
        if not os.path.isfile(os.path.join(self.path, "units.jsonl")):
            raise Unreadable("no units.jsonl: nothing of this run has been scored")
        h = self.head
        self.rows = _rows(self.path)
        if not self.rows:
            raise Unreadable("units.jsonl holds no unit")
        # lDDT of runs made before it was stored with the unit: written afterwards, beside the run. units_more.jsonl by the
        # scripts of the published results; units_rescored.jsonl by `dfb rescore`, used only where it is about the model that stands
        # (a session run again after the rescoring has another model).
        for more, same in (("units_more.jsonl", "gdt_ts"), ("units_rescored.jsonl", "gdt_ts_recorded")):
            for x in jsonl(os.path.join(self.path, more)):
                r = self.rows.get(x.get("unit"))
                if r is not None and r.get("lddt") is None and _number(x.get("lddt")) and (more == "units_more.jsonl" or x.get(same) == r.get("gdt_ts")):
                    # (a line with the rescoring's own `error`: the TM-score program failed then. Its lDDT, which needs no program, is a measure; its GDT_HA of 0 is none)
                    r.update(lddt=x["lddt"], gdt_ha=None if x.get("error") else x.get("gdt_ha"), lddt_ca=x.get("lddt_ca"))
        # A score that is no number (JSON as Python reads it knows NaN; a line written by other means may hold a word) would end
        # every table of the directory with an error that names no run. Such a run is not read, and says which line it is: of
        # units.jsonl, where GDT_TS and TM-score must stand, or of a kept first result, which is read for the same tables.
        for file, rows in [("units.jsonl", self.rows)] + [(n, _rows(self.path, n)) for n in self.kept()]:
            needed = ("gdt_ts", "tm") if file == "units.jsonl" else ()
            bad = [u for u, r in rows.items() if not all(_number(r.get(k)) for k in KEYS if k in needed or r.get(k) is not None)]
            if bad:
                raise Unreadable(f"{file}: {bad[0]} has a score that is no number" + (f" ({len(bad)} units in all)" if len(bad) > 1 else ""))
        # What stands beside the scores (BESIDE) and is no number is taken as not recorded, here, once: it is in no sum, no median
        # and no comparison, and the tables say of which run and which sessions it is (odd). The run itself stays in the tables:
        # its scores are the examiner's, and what a session says of its cost must not take its run off a board. (A cost that was
        # a text ended `dfb show`, and the leaderboard of every run of the directory, with an error that named no run.)
        self.odd = {}
        for r in self.rows.values():
            for k in BESIDE:
                if r.get(k) is not None and not amount(r[k]):
                    r[k] = None
                    self.odd.setdefault(k, set()).add(str(r["target"]))
        self.odd_versions = 0                                            # records of versions.jsonl with a minute or a score that is no number (versions())
        try:
            with open(os.path.join(self.path, "targets.json")) as f:
                self.where = {t: d for d, t in json.load(f).items()}       # target -> the name of its session directory
        except (OSError, ValueError, AttributeError, RecursionError):
            self.where = {}
        self.targets = {r["target"] for r in self.rows.values()}
        name = h.get("dataset") or h.get("target_set") or _dataset_with(self.targets)
        if name and not dataset(name):                                   # recorded by a path that leads nowhere here: the same set.json, where it is
            name = _same_set(h.get("dataset_md5"), also) or name
        evaluators = tuple(h.get("evaluators") or ())
        try:
            minutes = float(h["minutes"])
        except (KeyError, TypeError, ValueError, OverflowError):
            minutes = None
        if minutes is not None and not math.isfinite(minutes):           # (JSON as Python reads it knows NaN and Infinity: `dfb curve` ended on them)
            minutes = None
        self.test = Test(h.get("harness"), h.get("model"), h.get("effort"), name, setting_of(h, name, evaluators), evaluators, minutes, h.get("prompt_md5"),
                         str(h.get("isolation") or "sandbox"))
        self.started = h["started"] if _number(h.get("started")) else 0
        self.present_form = "bench_version" in h                           # written by this code (the earlier form has no such field)

    @property
    def full(self):
        """Does the directory hold the sessions' own records (it is the run itself, not a copy of its scores)?"""
        return any(os.path.isdir(os.path.join(self.path, "sessions", d + ".private")) for d in list(self.where.values())[:3])

    def by_target(self):
        """{target: one of its lines}: what is the same on every line of a target (the session's minutes, cost, ending)."""
        return {r["target"]: r for r in self.rows.values()}

    def kept(self):
        """The files that keep units.jsonl as it was before sessions were run again, earliest first: units.before_repair_K.jsonl
        (the earlier form, which repaired runs before it called them finished), then units.before_retry_K.jsonl."""
        names = []
        for kind in ("repair", "retry"):
            k = 1
            while os.path.isfile(os.path.join(self.path, f"units.before_{kind}_{k}.jsonl")):
                names.append(f"units.before_{kind}_{k}.jsonl")
                k += 1
        return names

    def first_rows(self):
        """The run as it first ended. Every unit is taken from the earliest kept file that has it (kept()), and as it stands if
        none has (a run in which nothing was run again)."""
        rows = dict(self.rows)
        for name in reversed(self.kept()):
            rows.update({u: r for u, r in _rows(self.path, name).items() if u in self.rows})
        return rows

    def versions(self):
        """{unit: [(minute, GDT_TS of the version of the model written at that minute), ...]} from the sessions' versions.jsonl.
        A record whose minute or score is no number is left out and counted (odd_versions): the curve compares and sums them."""
        out, self.odd_versions = {}, 0
        for d in self.where.values():
            for v in jsonl(os.path.join(self.path, "sessions", d + ".trace", "versions.jsonl")):
                units, minute = v.get("units") or {}, v.get("minute", 0.0)
                if not _number(minute) or not isinstance(units, dict) or not all(_number(g) for g in units.values()):
                    self.odd_versions += 1
                    continue
                for u, g in units.items():
                    out.setdefault(u, []).append((minute, g))
        return out


class Whole:
    """One run as it counts: a run directory, or the parts of one run (directories with different targets of the same test).
    name, at: of a merged run that is read from its parts: its own name and directory (default: those of the parts)."""

    def __init__(self, parts, name=None, at=None):
        self.parts = list(parts)
        self.name = name or " + ".join(p.name for p in self.parts)
        self.at = at or self.parts[0].path                               # the directory the run is named after
        self.test, self.head = self.parts[0].test, self.parts[0].head
        self.rows = {u: r for p in self.parts for u, r in p.rows.items()}
        self._versions = None

    def have(self, units):
        return [u for u in units if u in self.rows]

    def covers(self, units):
        return all(u in self.rows for u in units)

    def by_target(self):
        return {r["target"]: r for r in self.rows.values()}

    def first_rows(self):
        return {u: r for p in self.parts for u, r in p.first_rows().items()}

    def mean(self, key, units, rows=None):
        """The mean of a measure over `units`; None if a unit is missing or has no such value (lDDT in runs that did not store it)."""
        rows = self.rows if rows is None else rows
        vals = [(rows.get(u) or {}).get(key) for u in units]
        return statistics.mean(vals) if vals and all(v is not None for v in vals) else None

    def versions(self):
        if self._versions is None:
            self._versions = {u: v for p in self.parts for u, v in p.versions().items()}
        return self._versions

    def curve(self, minutes, units):
        """The score over time: at each minute, the mean over `units` of the GDT_TS of the last version of the model written
        by then (0 before the first one, and for a session that wrote none). A session that has ended holds its last model."""
        per_unit, out = self.versions(), []
        for m in minutes:
            total = 0.0
            for u in units:
                held = [g for t, g in per_unit.get(u, []) if t <= m]
                total += held[-1] if held else 0.0
            out.append(total / len(units) if units else 0.0)
        return out

    def faulty(self, units):
        """The units of `units` whose line carries an error of the scoring (`error`: the examiner could not score the model the
        session left, and the line holds what run.py then writes, zeros). They are in every mean as their lines have them: a
        table says how many there are, so that such a zero is not read as a model that was scored and found poor."""
        return [u for u in units if u in self.rows and self.rows[u].get("error")]

    def odd(self):
        """What stands beside the scores of this run and is no number, taken as not recorded (Run.odd): [{"run", "what", "targets"}],
        one per kind of value; and, once the score over time was read, the records of versions.jsonl that were left out:
        {"run", "what": "versions.jsonl", "records"}. `run` is the directory's name where the run has more than one."""
        out = []
        for p in self.parts:
            name = self.name if len(self.parts) == 1 else p.name
            out += [dict(run=name, what=k, targets=sorted(p.odd[k], key=natural)) for k in BESIDE if p.odd.get(k)]
            if p.odd_versions:
                out.append(dict(run=name, what="versions.jsonl", records=p.odd_versions))
        return out

    def without_versions(self, units):
        """The targets of `units` whose lines say that versions of the model were kept and of which the directory holds none:
        the sessions' versions.jsonl are not there (a copy of the scores alone, a merged run without its parts). In the curve
        such a session counts 0 like one that wrote no model, which it is not."""
        read = {self.rows[u]["target"] for u in self.versions() if u in self.rows}
        return sorted({self.rows[u]["target"] for u in units if _number(self.rows[u].get("versions")) and self.rows[u]["versions"] > 0} - read)


# ------------------------------------------------------------------------------------------------ the runs under a directory
def find(directories, also=()):
    """Every run directory under the given ones: a directory that holds a run.json, at most two levels down. Names that begin
    with `.` or `_` are not looked into (lock files; folders of analyses and of runs that only replaced sessions of others).
    also: datasets named on the command line (Run). -> ([Run], [(path, why it was not read)])"""
    runs, unread = [], []

    def look(d, depth):
        if os.path.isfile(os.path.join(d, "run.json")):
            try:
                runs.append(Run(d, also))
            except Unreadable as ex:
                unread.append((d, str(ex)))
            return
        if depth >= 2:
            return
        try:
            names = sorted(os.listdir(d), key=natural)
        except OSError:
            return
        for n in names:
            if not n.startswith((".", "_")) and os.path.isdir(os.path.join(d, n)):
                look(os.path.join(d, n), depth + 1)

    for d in directories:
        if not os.path.isdir(d):
            raise SystemExit(f"{d}: no such directory (give the directory that holds the runs, or a run's own)")
        look(os.path.abspath(d), 0)
    return runs, unread


def named(names, runs_dir, also=()):
    """Runs given on a command line: each a run's directory, the name of one under `runs_dir`, or a directory that holds runs.
    also: datasets named on the command line (Run), for runs that recorded their dataset by a path which leads nowhere here."""
    runs = []
    for n in names:
        d = n if os.path.isdir(n) else os.path.join(runs_dir, n)
        if not os.path.isdir(d):
            raise SystemExit(f"no run {n!r}: neither a directory nor a run under {runs_dir}")
        got, unread = find([d], also)
        if not got:
            raise SystemExit(f"{d}: " + ("; ".join(f"{os.path.basename(p)}: {why}" for p, why in unread) or "no run there (a run's directory holds run.json and units.jsonl)"))
        runs += got
    return runs


def _cover(chosen, others, units, budget):
    """Runs of `others` that share no target with the chosen ones and, with them, hold every unit: the first such choice in the
    order given, or None. `budget` bounds the search (a directory full of one-target trials of one test)."""
    have = {u for r in chosen for u in r.rows}
    if units <= have:
        return chosen
    targets = {t for r in chosen for t in r.targets}
    for i, r in enumerate(others):
        budget[0] -= 1
        if budget[0] < 0:
            return None
        if targets.isdisjoint(r.targets):
            got = _cover(chosen + [r], others[i + 1:], units, budget)
            if got:
                return got
    return None


def narrowed(d, targets):
    """A dataset (see dataset()) with only these targets: a named subset of it."""
    keep = [t for t in d["targets"] if t in set(targets)]
    units_of = {t: d["units_of"][t] for t in keep}
    return dict(d, targets=keep, units_of=units_of, units=[u for us in units_of.values() for u in us], target_of={u: t for t, us in units_of.items() for u in us})


def assemble(runs, units=None):
    """Put together what is one run. -> ([Whole], [(Run that is not counted by itself, the Run it is counted with)]).
    A run directory that holds every unit of its dataset is a run. Directories of the same test that hold different targets and
    together every unit are the parts of one run (started with --shard or with --targets on several machines): they count as
    one. Parts with a shard record are only put together with parts of the same division, and parts named RUN_partIofN with
    the parts of their own RUN before any other, those of their own directory first. A run made by `dfb merge` names its
    parts; they are not counted again beside it, and where they are all there the merged run is read from them (a session run
    again in a part after the merge is known there alone), unless a session of the merged run itself was run again: then its
    own directory is read. The same run found twice counts once. What then does not hold every unit stays as it is: a run
    that is not complete. Two runs of one name, and runs with parts of the same names, are named with the directories they lie in.
    units: {dataset: the units that make a run whole}, for a subset of a dataset (default: every unit of the dataset)."""
    wholes, inside = [], []
    by_test, seen = {}, {}
    for r in sorted(runs, key=lambda r: not r.full):
        # The same run found twice (a copy made for publication beside the run, a directory named twice) counts once: the same
        # test, name, start and score of every unit. Two runs of an agent that always writes the same model differ in their start.
        same = (r.test, r.head.get("name"), r.head.get("started"), tuple(sorted((u, x.get("gdt_ts"), x.get("tm")) for u, x in r.rows.items())))
        if same in seen:
            inside.append((r, seen[same]))
            continue
        seen[same] = r
        by_test.setdefault(r.test, []).append(r)
    for test, group in by_test.items():
        group.sort(key=lambda r: natural(r.name))
        d = dataset(test.dataset)
        if d and units and test.dataset in units:
            d = dict(d, units=list(units[test.dataset]))
        holder = {n: m for m in group for n in (m.head.get("parts") or [])}
        left, of = [], {}
        for r in group:
            m = holder.get(r.head.get("name")) or holder.get(r.name)
            if m is not None and m is not r:
                inside.append((r, m))
                of.setdefault(m.path, []).append(r)
            else:
                left.append(r)

        def whole(r):
            # A merged run whose parts are all here, with the same units, is read from the parts. Not where a unit of the merged
            # run is of a second attempt that its part does not have: a session of the merged run itself was run again after
            # the merge (`dfb run --name RUN --again`), and the parts would give the score before it.
            parts = of.get(r.path) or []
            mine = {u: x for p in parts for u, x in p.rows.items()}
            same = len(parts) == len(r.head.get("parts") or []) and set(mine) == set(r.rows)
            later = same and any(x.get("retry") and x["retry"] != mine[u].get("retry") for u, x in r.rows.items())
            return Whole(parts, r.name, r.path) if parts and same and not later else Whole([r])
        if not d:
            wholes += [whole(r) for r in left]
            continue
        all_units = set(d["units"])
        wholes += [whole(r) for r in left if all_units <= set(r.rows)]
        rest = [r for r in left if not all_units <= set(r.rows)]
        division = lambda r: (r.head.get("shard") or [None, None])[1]
        for n in sorted({division(r) for r in rest}, key=lambda x: (x is not None, x)):
            pool = [r for r in rest if division(r) == n]
            # Parts named as job files and the fleet name them (RUN_partIofN) go with the other parts of their own run first.
            # Taken in the order of their names alone, a part whose other half is not home yet was put together with a half of
            # the next repetition: a run that never was counted, and the repetition that is whole was listed as not complete.
            # And first of all with those of their own run that lie in the same directory: two machines give the parts of the
            # same command the same names, and with a half of one of them missing the same mixing came back across the two.
            stem = lambda r: re.sub(r"_part\d+of\d+$", "", r.name)
            for key in (lambda r: (stem(r), os.path.dirname(r.path)), stem):
                own = {}
                for r in pool:
                    own.setdefault(key(r), []).append(r)
                for rs in own.values():
                    if len(rs) > 1 and all_units <= {u for r in rs for u in r.rows} and sum(len(r.targets) for r in rs) == len({t for r in rs for t in r.targets}):
                        wholes.append(Whole(rs))
                        pool = [r for r in pool if r not in rs]
            while pool:
                chosen = _cover(pool[:1], pool[1:], all_units, [20000]) if len(pool) > 1 else None
                chosen = chosen or pool[:1]
                wholes.append(Whole(chosen))
                pool = [r for r in pool if r not in chosen]
    # Two runs of one name (the same command on two machines gives the same default name) are told apart by the directory they
    # lie in: the tables keep the values of a run under its name, and one of the two would drop out of every mean unsaid.
    # So is a run with a part whose name another run's part has too: a half that is listed alone must say whose half it is.
    count, parts = collections.Counter(w.name for w in wholes), collections.Counter(p.name for w in wholes for p in w.parts)
    for w in wholes:
        if count[w.name] > 1 or any(parts[p.name] > 1 for p in w.parts):
            w.name = f"{w.name} [{os.path.dirname(w.at)}]"
    return wholes, inside
