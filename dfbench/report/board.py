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
"""The leaderboard: the runs under some directories, grouped into tests, scored and ranked.

    boards, unread = build(["runs"], dataset="casp16", evaluators=["geometry", "physics"], minutes=180, by="template availability", show_baselines="shown")
    boards, unread = build(["runs"], dataset="casp12", subset="human-track")        # over the units of a named subset of the dataset

One board per dataset. A board is a dictionary that goes to JSON as it is (render.py makes the tables from it):

    rows        one per (agent, model, effort, evaluators, minutes, task text, isolation), ranked; row["settings"][setting] is a CELL:
                the runs of that row in one setting, which are the same test. What is stored with a run, says what was run
                and is no part of the test stands with the row, every value its runs have: "agent_versions", "descriptions"
                (of the agent program: short checksums), "providers", "rules" (for second attempts), "turn_limits",
                "fallbacks" (a table says so where a row has more than one)
    a cell      {"runs": [names], "n", "checksum", "gdt_ts" | "tm" | "lddt": {"mean", "sd", "n", "per_run"} or None,
                 "first": the same for the runs as they first ended, "by": {class: {...}}, "sessions": {...}}
    no_numbers  what stands beside the scores of a counted run and is no number (runs.Whole.odd): in no sum, and said
    scoring_errors   counted runs with unit lines that carry an error of the scoring (runs.Whole.faulty): [{"run", "units"}]
    baselines   the published scores of other predictors on the same units (the dataset's baselines file)
    incomplete  runs that do not hold every unit of the dataset: listed, never counted
    inside      run directories that are parts of a merged run which is counted
    copies      run directories that hold a run which is counted already (the same run found twice)
    other_dataset_version   counted runs whose record of the dataset (the checksum of set.json) is not that of the dataset here

Rules (docs/results.md has them in full). The score of a run is the mean over the evaluation units of the dataset; a unit of
a target without a model is in the run with 0. The score of a cell is the mean over its runs, with the sample standard
deviation. Rows are ranked by their open-book score.
"""
import json
import math
import os
import statistics

from .. import config as C
from .. import datasets
from . import runs as R
from . import sessions as S

METRICS = {"gdt_ts": "GDT_TS", "tm": "TM", "lddt": "lDDT"}
MARK_FROM = 0.05                 # a row is marked when a fallback model was called in this share of its sessions or more


# ------------------------------------------------------------------------------------------------ names, classes, baselines
_names = {}


def names():
    """dfbench/models.json: how models and agent programs are named in tables."""
    if not _names:
        try:
            with open(os.path.join(C.PACKAGE, "models.json")) as f:
                data = json.load(f)
        except (OSError, ValueError):
            data = {}
        _names.update(models={k: v for k, v in data.items() if not k.startswith("_")}, agents=data.get("_agents") or {})
    return _names


def model_name(model):
    return (names()["models"].get(model) or {}).get("name") or str(model)


def agent_name(agent):
    return (names()["agents"].get(agent) or {}).get("name") or str(agent)


def groupings(name):
    """The ways a dataset divides its targets or units into classes: datasets/<name>/groups.json
    {grouping: {"level": "target" | "unit", "order": [classes], "of": {target or unit: class}, "about": ...}}; and, where that
    file names no "class", the classes the dataset's description points to in set.json (per unit)."""
    info, out = datasets.info(name), {}
    try:
        with open(os.path.join(datasets.directory(name), info.get("groupings") or "groups.json")) as f:
            out = {k: v for k, v in json.load(f).items() if isinstance(v, dict) and isinstance(v.get("of"), dict)}
    except (OSError, ValueError):
        pass
    if "class" not in out:
        of, order = datasets.classes(name)
        if of:
            out["class"] = dict(level="unit", order=order, of=of, about=(info.get("classes") or {}).get("about", ""))
    for g in out.values():
        g.setdefault("level", "unit")
        g["order"] = list(g.get("order") or sorted(set(g["of"].values())))
    return out


def members(g, d):
    """{class: its targets (level "target") or its units (level "unit")}, in the dataset's order."""
    return {c: [x for x in (d["targets"] if g["level"] == "target" else d["units"]) if g["of"].get(x) == c] for c in g["order"]}


def class_scores(value, g, d, whole=False):
    """The score of every class of a grouping from {unit: value}, by the grouping's own rule. Level "target": the score of a
    target is the mean over its units, the score of a class the mean over its targets, each target once. Level "unit": the
    mean over the units of the class. What has no value is left out: a reference predictor is averaged over what it has.
    whole: a target counts only with all its units, and a class has a score only with all its targets or units (a run: like
    its score, its score of a class is over every unit or it is none: lDDT of a run that stored it for some units only).
    -> {class: (score or None, how many targets or units it is over)}"""
    out = {}
    if g["level"] == "target":
        of_target = {}
        for t, us in d["units_of"].items():
            vals = [value[u] for u in us if value.get(u) is not None]
            if vals and not (whole and len(vals) < len(us)):
                of_target[t] = statistics.mean(vals)
        for c, ts in members(g, d).items():
            got = [of_target[t] for t in ts if t in of_target]
            out[c] = (statistics.mean(got) if got and not (whole and len(got) < len(ts)) else None, len(got))
    else:
        for c, us in members(g, d).items():
            got = [value[u] for u in us if value.get(u) is not None]
            out[c] = (statistics.mean(got) if got and not (whole and len(got) < len(us)) else None, len(got))
    return out


def baselines(name, d, grouping=None, metric="gdt_ts", every=False):
    """The reference predictors of a dataset: published scores of other methods on the same evaluation units, read from the
    file dataset.json names as `baselines` ({"groups": {code: {"name", "kind", "units": {unit: [values]}}}, "columns": the
    order of the values, by default gdt_ts, tm, lddt; lDDT as published, 0-1}). Which groups are shown is the dataset's
    `baselines_shown`: {"group": code, "name": ...} for one group, or {"best": N, "kind": ..., "units": {grouping: class}} for
    the N best of those (of that kind) that have a model for every unit (of that class). every: all of them, not N.
    Each group is averaged over the units it has; that number is given with it. -> [row], or None without a baselines file."""
    info = datasets.info(name)
    if not info.get("baselines"):
        return None
    try:
        with open(os.path.join(datasets.directory(name), info["baselines"])) as f:
            pub = json.load(f)
    except (OSError, ValueError):
        return None
    cols, groups, gs = pub.get("columns") or ["gdt_ts", "tm", "lddt"], pub.get("groups") or {}, groupings(name)

    def values(code, key):
        if key not in cols:
            return {}
        i = cols.index(key)
        got = {u: v[i] for u, v in groups[code].get("units", {}).items() if u in d["target_of"] and i < len(v) and v[i] is not None}
        return {u: 100 * x for u, x in got.items()} if key == "lddt" else got

    rows, seen = [], set()
    for entry in info.get("baselines_shown") or [dict(best=5)]:
        if entry.get("group") is not None:
            codes = [str(entry["group"])] if str(entry["group"]) in groups else []
        else:
            over = d["units"]
            for gname, klass in (entry.get("units") or {}).items() if isinstance(entry.get("units"), dict) else []:
                g = gs.get(gname)
                over = [u for u in over if g and g["of"].get(d["target_of"][u] if g["level"] == "target" else u) == klass]
            kind = str(entry.get("kind") or "").lower()
            codes = [c for c in groups if (not kind or str(groups[c].get("kind") or "").lower() == kind) and over and all(u in values(c, "gdt_ts") for u in over)]
            codes.sort(key=lambda c: -statistics.mean(values(c, "gdt_ts")[u] for u in over))
            codes = codes if every else codes[:int(entry.get("best") or 1)]
        for c in codes:
            if c in seen:
                continue
            seen.add(c)
            have = values(c, "gdt_ts")
            row = dict(name=entry.get("name") or groups[c].get("name") or c, group=groups[c].get("name") or c, code=c, kind=groups[c].get("kind"), about=entry.get("about"),
                       units=len(have), of=len(d["units"]))
            for key in R.KEYS:
                v = values(c, key)
                row[key] = statistics.mean(v.values()) if v else None
            if grouping:
                row["by"] = {k: dict(mean=s, n=n) for k, (s, n) in class_scores(values(c, metric), gs[grouping], d).items()}
            rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------------ cells and rows
UNSAID = "not recorded"          # of a run whose record does not have the field (the earlier form recorded neither the rule, the turn limit nor a fallback model)


def recorded(head, key):
    """Every value a run's record has under `key`: the one at its top, which is its last start's, and those of its earlier
    starts where the record keeps them (`start_records`, run.py). -> a set of strings; UNSAID for a record without the field."""
    starts = [x for x in head.get("start_records") or [] if isinstance(x, dict) and key in x] if isinstance(head.get("start_records"), list) else []
    values = [x[key] for x in starts] + ([head[key]] if key in head else [])
    return {UNSAID if v is None else str(v) for v in values} or {UNSAID}


def fallback_of(head):
    """What a run's record says of a fallback model, in words: none, or the models and whether the gateway served them from
    the first call or in second attempts only."""
    if "fallback" not in head:
        return UNSAID
    models = [str(m) for m in head["fallback"]] if isinstance(head["fallback"], list) else []
    return ", ".join(models) + (" from the first call" if head.get("fallback_always") else " in second attempts") if models else "none"


def stat(per_run):
    """{run: value or None} -> {"mean", "sd" (sample standard deviation; None for one run), "n", "per_run"} over the runs that have a value."""
    vals = {k: v for k, v in per_run.items() if v is not None}
    if not vals:
        return None
    v = list(vals.values())
    return dict(mean=statistics.mean(v), sd=statistics.stdev(v) if len(v) > 1 else None, n=len(v), per_run=vals)


def session_stats(wholes, d, metric):
    """How the sessions of a cell's runs went, counted over all of them (a session: one target of one run)."""
    out = dict(sessions=0, with_model=0, stopped=0, declined=0, empty=0, again={k: 0 for k in S.REASONS}, restarted=0, fallback=0)
    minutes, costs, rest, known, fallback_known, costed = [], [], {}, True, True, 0
    for w in wholes:
        facts = {t: f for p in w.parts for t, f in S.facts(p).items() if t in d["units_of"]}
        out["sessions"] += len(facts)
        for f in facts.values():
            out["with_model"] += f["model"]
            if f["outcome"] is None:
                known = False
            elif f["outcome"]:
                out[f["outcome"]] += 1
            if f["fallback"] is None:
                fallback_known = False
            out["fallback"] += bool(f["fallback"])
            for k in f["again"]:
                out["again"][k] += 1
            out["restarted"] += f["restarted"]
            if f["minutes"] is not None:                                 # (0.0 is a value: a session that ended within seconds)
                minutes.append(f["minutes"])
        recorded = [f["cost_usd"] for f in facts.values() if f["cost_usd"] is not None]
        costed += len(recorded)
        if recorded:
            costs.append(math.fsum(recorded))                            # (sum() adds floats with a correction since Python 3.12: other last digits under 3.11)
        gone = {t for t, f in facts.items() if f["outcome"]}
        rest[w.name] = w.mean(metric, [u for u in d["units"] if d["target_of"][u] not in gone])
    if not known:                                                        # the sessions' own records are not there: not known, which is not zero
        out.update(stopped=None, declined=None, empty=None)
    if not fallback_known:
        out["fallback"] = None
    out["rest"] = (stat(rest) or {}).get("mean") if known else None      # the score without the targets of sessions that were stopped, declined or empty
    out["minutes_median"] = statistics.median(minutes) if minutes else None
    out["cost_usd"] = statistics.mean(costs) if costs else None          # of one run: the sum of what its sessions recorded; over the runs that recorded any
    out["cost_sessions"] = costed
    return out


def cell(wholes, d, metric, grouping, first):
    wholes = sorted(wholes, key=lambda w: R.natural(w.name))
    units = d["units"]
    c = dict(runs=[w.name for w in wholes], n=len(wholes), checksum=wholes[0].test.checksum)
    for key in R.KEYS:
        c[key] = stat({w.name: w.mean(key, units) for w in wholes})
    if first:
        c["first"] = stat({w.name: w.mean(metric, units, w.first_rows()) for w in wholes})
    if grouping:
        per_run = {w.name: class_scores({u: w.rows[u].get(metric) for u in units}, grouping, d, whole=True) for w in wholes}
        c["by"] = {k: stat({n: s[k][0] for n, s in per_run.items()}) for k in grouping["order"]}
    c["sessions"] = session_stats(wholes, d, metric)
    return c


def board(name, wholes, inside=(), metric="gdt_ts", by=None, first=False, show_baselines=None, subset=None):
    """The board of one dataset from its runs (runs.Whole). by: the name of a grouping; show_baselines: None, "shown" or "all";
    subset: a named subset of the dataset's targets (datasets/<name>/subsets.json): the board is then over its units alone."""
    d = R.dataset(name)
    if subset:
        d = R.narrowed(d, datasets.subset(name, subset))
    gs = groupings(name)
    if by and by not in gs:
        raise SystemExit(f"the dataset {name} has no grouping {by!r}: " + (f"there are {', '.join(repr(g) for g in gs)}" if gs else f"it has none (datasets/{name}/groups.json)"))
    grouping = gs[by] if by else None
    units = d["units"]
    groups = {}
    for w in wholes:
        if not w.covers(units):
            continue
        t = w.test
        text = "" if t.checksum and t.checksum == R.standard_text(t.dataset, t.setting, t.evaluators) else str(t.checksum or "none")[:8]
        groups.setdefault((t.agent, t.model, t.effort, t.evaluators, t.minutes, text, t.isolation), {}).setdefault(t.setting, []).append(w)
    rows = []
    for (agent, model, effort, evaluators, minutes, text, isolation), by_setting in groups.items():     # (runs of the two isolations are never one cell)
        cells = {s: cell(ws, d, metric, grouping, first) for s, ws in by_setting.items()}
        n = sum(c["sessions"]["sessions"] for c in cells.values())
        fb = [c["sessions"]["fallback"] for c in cells.values()]
        share = sum(fb) / n if n and all(x is not None for x in fb) else None
        both = [cells[s][metric]["mean"] for s in ("open-book", "closed-book") if s in cells and cells[s][metric]]
        heads = [p.head for ws in by_setting.values() for w in ws for p in w.parts]
        every = lambda key: sorted({v for h in heads for v in recorded(h, key)}, key=R.natural)
        # The description of the agent program (its command line, environment and settings files) by the checksum a run keeps
        # of it for every start (`harness_md5`, run.py). Two descriptions can report one version of the program (two settings
        # files of one CLI): runs of both stand in one cell, and the note on versions says nothing of it.
        # Never worked out from `harness_file` here: that is the description of a run's LAST start, and most sessions of
        # a run that was continued may have had another. A run without the checksum, as the published ones, has `not recorded`.
        rows.append(dict(rank=None, model=model, name=model_name(model), organisation=(names()["models"].get(model) or {}).get("organisation"), agent=agent,
                         agent_name=agent_name(agent),
                         agent_versions=sorted({v for h in heads if h.get("harness_version") for v in recorded(h, "harness_version")} - {UNSAID, ""}),
                         descriptions=sorted({v if v == UNSAID else v[:8] for h in heads for v in recorded(h, "harness_md5")}),
                         providers=sorted({str(h.get("provider")) for h in heads if h.get("provider")}),
                         rules=every("rerun"), turn_limits=every("turns"), fallbacks=sorted({fallback_of(h) for h in heads}),
                         effort=effort, evaluators=list(evaluators), minutes=minutes, text=text, isolation=isolation, settings=cells,
                         average=sum(both) / 2 if len(both) == 2 else None,
                         fallback_share=share, marked=share is not None and share >= MARK_FROM))
    settings = [s for s in R.SETTINGS if any(s in r["settings"] for r in rows)] + sorted({s for r in rows for s in r["settings"]} - set(R.SETTINGS))
    # The rank: by the open-book score. Rows without one follow, by the score in the setting with the most data they have,
    # and carry no number. A table without any open-book score is ranked by the first setting that has scores.
    order = [s for s in ("open-book", "sequence-only", "closed-book") + tuple(settings) if s in settings]
    order = list(dict.fromkeys(order))
    scored = lambda r, s: s in r["settings"] and r["settings"][s][metric] is not None
    ranked_by = next((s for s in order if any(scored(r, s) for r in rows)), None)

    def place(r):
        for i, s in enumerate(order):
            if scored(r, s):
                return (0 if s == ranked_by else 1 + i, -r["settings"][s][metric]["mean"], r["name"])
        return (len(order) + 1, 0.0, r["name"])
    rows.sort(key=place)
    for k, r in enumerate([r for r in rows if place(r)[0] == 0], 1):
        r["rank"] = k
    incomplete = []
    for w in sorted((w for w in wholes if not w.covers(units) and w.have(units)), key=lambda w: R.natural(w.name)):
        t = w.test
        planned = [p.head.get("units_planned") for p in w.parts]            # the present form records how many units a run was started for
        incomplete.append(dict(run=w.name, units=len(w.have(units)), of=len(units), targets=len({d["target_of"][u] for u in w.have(units)}), agent=t.agent, model=t.model,
                               effort=t.effort, setting=t.setting, evaluators=list(t.evaluators), minutes=t.minutes, checksum=t.checksum, isolation=t.isolation,
                               units_planned=sum(planned) if all(isinstance(x, int) for x in planned) else None, units_scored=len(w.rows),
                               gdt_ts_on_its_units=w.mean("gdt_ts", w.have(units))))
    try:                                                                 # runs made with another set.json than the one here (the present form records its checksum)
        here = datasets.checksum(name)
    except OSError:
        here = None
    changed = sorted({w.name for w in wholes if w.covers(units) and any(p.head.get("dataset_md5") not in (None, here) for p in w.parts)}, key=R.natural)
    out = dict(dataset=name, title=d["title"], subset=subset, targets=len(d["targets"]), units=len(units), metric=metric, settings=settings, ranked_by=ranked_by, rows=rows,
               incomplete=incomplete, inside=[dict(run=r.name, of=m.name) for r, m in inside if r.head.get("name") in (m.head.get("parts") or []) or r.name in (m.head.get("parts") or [])],
               copies=[dict(path=r.path, of=m.path) for r, m in inside if r.head.get("name") not in (m.head.get("parts") or []) and r.name not in (m.head.get("parts") or [])],
               other_dataset_version=changed, no_numbers=[x for w in wholes if w.covers(units) for x in w.odd()],
               scoring_errors=[dict(run=w.name, units=w.faulty(units)) for w in sorted(wholes, key=lambda w: R.natural(w.name)) if w.covers(units) and w.faulty(units)])
    if grouping:
        m = members(grouping, d)
        out["by"] = dict(grouping=by, level=grouping["level"], about=grouping.get("about", ""),
                         classes=[dict(name=k, targets=len({d["target_of"][x] for x in v}) if grouping["level"] == "unit" else len(v),
                                       units=len(v) if grouping["level"] == "unit" else sum(len(d["units_of"][t]) for t in v)) for k, v in m.items()])
    if show_baselines:
        out["baselines"] = baselines(name, d, by, metric, every=show_baselines == "all")
        out["baselines_file"] = datasets.info(name).get("baselines")
    return out


def build(directories, dataset=None, setting=None, evaluators=None, minutes=None, metric="gdt_ts", by=None, first=False, show_baselines=None, subset=None, isolation=None):
    """Every run under the directories -> ([board, one per dataset], [(path, why it is not in any board)]).
    dataset, setting, evaluators (a list; [] = runs without an evaluator), minutes, isolation: only the runs of that kind.
    subset: a named subset of the dataset (which must then be named): a run is whole when it holds the units of the subset.
    A dataset named here is also the dataset of the runs that recorded it by a path which leads nowhere on this machine, where
    its set.json is the one they were made with (runs._same_set)."""
    found, unread = R.find(directories, [dataset] if dataset else ())
    if subset and not dataset:
        raise SystemExit("--subset needs the dataset it is a subset of: -d DATASET --subset NAME")
    if dataset and not R.dataset(dataset):
        raise SystemExit(f"no dataset {dataset!r} on this machine: there are {', '.join(datasets.names()) or 'none'}")
    whole = {dataset: R.narrowed(R.dataset(dataset), datasets.subset(dataset, subset))["units"]} if subset else None
    wholes, inside = R.assemble(found, whole)
    boards = []
    for name in sorted({w.test.dataset for w in wholes if w.test.dataset}, key=lambda n: (n != C.DATASET, n)) if not dataset else [dataset]:      # the main dataset first
        mine = [w for w in wholes if w.test.dataset == name]
        if not R.dataset(name):
            unread += [(p.path, f"its dataset {name!r} is not on this machine") for w in mine for p in w.parts]
            continue
        keep = lambda t: ((not setting or t.setting in setting) and (evaluators is None or sorted(t.evaluators) == sorted(evaluators))
                          and (minutes is None or t.minutes == float(minutes)) and (isolation is None or t.isolation == isolation))
        boards.append(board(name, [w for w in mine if keep(w.test)], [(r, m) for r, m in inside if r.test.dataset == name and keep(r.test)], metric, by, first, show_baselines, subset))
    unread += [(p.path, "its run.json names no dataset, and its targets are not those of one dataset here") for w in wholes if not w.test.dataset for p in w.parts]
    return boards, unread
