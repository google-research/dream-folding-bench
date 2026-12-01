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
"""Single runs looked at closely: runs side by side, one run target by target, the score of runs over time.

    side_by_side(wholes)             `dfb table`: every run on the units all of them have, with paired differences to the first
    one_run(whole)                   `dfb show`: its test, its scores, every target with how its session ended
    over_time(wholes, minutes)       `dfb curve`: the score of the models held at given minutes

Each returns a dictionary (what --json prints); the *_text functions lay it out. `wholes` are runs as they count
(runs.assemble): the parts of one run given together are one run.
"""
import statistics

from . import board as B
from . import render
from . import runs as R
from . import sessions as S

MARKS = (15, 30, 60, 90, 120, 150, 180)          # minutes at which a curve is given when none are asked for; from there on every hour
WEEK = 7 * 24 * 60                               # ... of a week at most (marks)
# How a session ended, in words. Stopped: by a provider's safeguard (it ended an answer) or filter (it refused a prompt); the
# words said `safeguard` alone, also of the sessions that a filter had stopped.
OUTCOME = {"stopped": "stopped by a safeguard or filter", "declined": "declined by the model", "empty": "empty answer"}


def describe(t, isolation=None):
    """One line that says what a run tested. isolation: whether the line says how the sessions were isolated (None: only where
    that is not the sandbox; a list of runs of both kinds says it of each)."""
    said = t.isolation != "sandbox" if isolation is None else isolation
    return (f"{t.agent} + {t.model}, effort {t.effort}; {t.dataset}, {t.setting}, evaluators {','.join(t.evaluators) or 'none'}, "
            f"{render.minutes_text(t.minutes)} minutes a session" + (f", isolation {t.isolation}" if said else "") + f"; task text {str(t.checksum)[:8]}")


def _units(w):
    """The units a run is looked at on: those of its dataset where the dataset is here, else its own. -> (units, the dataset or None)"""
    d = R.dataset(w.test.dataset)
    return (d["units"] if d else sorted(w.rows)), d


# ------------------------------------------------------------------------------------------------ dfb table
def side_by_side(wholes):
    common = [u for u in wholes[0].rows if all(u in w.rows for w in wholes)] if wholes else []
    first, out = wholes[0] if wholes else None, []
    for w in wholes:
        targets = w.by_target()
        diff = [w.rows[u]["gdt_ts"] - first.rows[u]["gdt_ts"] for u in common]
        g = [w.rows[u]["gdt_ts"] for u in common]
        out.append(dict(run=w.name, test=w.test._asdict(), units=len(w.rows), gdt_ts=statistics.mean(g) if g else None, gdt_ts_median=statistics.median(g) if g else None,
                        tm=w.mean("tm", common) if common else None, lddt=w.mean("lddt", common) if common else None, targets=len(targets),
                        with_model=sum(1 for r in targets.values() if r.get("model")),
                        all_atom=sum(1 for r in targets.values() if r.get("model") and (r.get("atoms_per_residue") or 0) >= 6.5),
                        scoring_errors=len(w.faulty(common)),
                        difference=None if w is first or len(diff) < 2 else dict(mean=statistics.mean(diff), standard_error=statistics.stdev(diff) / len(diff) ** 0.5)))
    return dict(units_in_every_run=len(common), first=first.name if first else None, runs=out, no_numbers=[x for w in wholes for x in w.odd()])


def not_numbers(items):
    """The lines that say what stands beside the scores of these runs and is no number (runs.Whole.odd): none where all are."""
    return ["", "Not numbers, and so taken as not recorded (shown as -, in no sum): " + render.left_out(items)] if items else []


def side_by_side_text(x):
    head = ["Run", "Units", "GDT_TS mean", "median", "TM mean", "lDDT mean", "Models", "All-atom", f"Paired difference of GDT_TS to {x['first']} (mean ± standard error)"]
    rows = []
    for r in x["runs"]:
        d = r["difference"]
        rows.append([r["run"], str(r["units"]), render.one(r["gdt_ts"], "gdt_ts"), render.one(r["gdt_ts_median"], "gdt_ts"), render.one(r["tm"], "tm", 1), render.one(r["lddt"], "lddt"),
                     f"{r['with_model']}/{r['targets']}", str(r["all_atom"]), "-" if not d else f"{d['mean']:+.2f} ± {d['standard_error']:.2f}"])
    # What is over the units every run has, and what is of each run as a whole (its units, its targets with a model, its
    # all-atom models): said where the two are not the same, that is, where a run holds units that are not in every run.
    # (Beside means over 27 common units, `41/41` models of a run of 56 read as a count over those 27.)
    whole = any(r["units"] != x["units_in_every_run"] for r in x["runs"])
    lines = [f"evaluation units scored in every run: {x['units_in_every_run']} (the means, medians and differences are over these"
             + ("; Units, Models and All-atom are of each run as a whole" if whole else "") + ")", ""]
    lines += render.table(head, rows, right=("Units", "GDT_TS mean", "median", "TM mean", "lDDT mean", "All-atom"))
    tests = [R.Test(**dict(r["test"], evaluators=tuple(r["test"]["evaluators"]))) for r in x["runs"]]
    if len({t.dataset for t in tests}) > 1:
        lines += ["", "These runs are of different datasets: they share no unit."]
    elif len(set(tests)) > 1:                                             # runs of different tests side by side: said, with what each tested
        said = any(t.isolation != "sandbox" for t in tests)
        lines += ["", "What the runs tested:"] + [f"  {r['run']}: {describe(t, said)}" for r, t in zip(x["runs"], tests)]
    if any(r.get("scoring_errors") for r in x["runs"]):                  # (zeros that are no scores of a model: said, with the run they are in)
        lines += ["", "Units among these whose line carries an error of the scoring (they are in the means as their lines have them: GDT_TS and TM-score 0, the lDDT where the scorer "
                  "could read the file): "
                  + "; ".join(f"{r['run']}: {r['scoring_errors']}" for r in x["runs"] if r.get("scoring_errors"))]
    return render.plain("\n".join(lines + not_numbers(x.get("no_numbers"))) + "\n", breaks=True)


# ------------------------------------------------------------------------------------------------ dfb show
def one_run(w):
    units, d = _units(w)
    have, t = w.have(units), w.test
    facts = {target: f for p in w.parts for target, f in S.facts(p).items()}
    first = w.first_rows()
    targets = []
    for target, r in sorted(w.by_target().items(), key=lambda x: (facts[x[0]]["session"] or "", x[0])):
        us, f = [u for u in w.rows if w.rows[u]["target"] == target], facts[target]
        targets.append(dict(target=target, session=f["session"], units=len(us), length=r.get("length"), gdt_ts=w.mean("gdt_ts", us), tm=w.mean("tm", us), lddt=w.mean("lddt", us),
                            gdt_ts_first=w.mean("gdt_ts", us, first), model=f["model"], atoms_per_residue=r.get("atoms_per_residue"), versions=r.get("versions"),
                            minutes=f["minutes"], turns=f["turns"], cost_usd=f["cost_usd"], stop=f["stop"], ending=f["ending"], outcome=f["outcome"], fallback=f["fallback"],
                            again=f["again"], restarted=f["restarted"], last=f["last"] if not f["model"] else None, scoring_errors=len(w.faulty(us)),
                            per_unit={u: dict(gdt_ts=w.rows[u].get("gdt_ts"), tm=w.rows[u].get("tm"), lddt=w.rows[u].get("lddt")) for u in us}))
    standard = R.standard_text(t.dataset, t.setting, t.evaluators)
    return dict(run=w.name, directories=[p.path for p in w.parts], test=t._asdict(), model_name=B.model_name(t.model),
                agent_version=sorted({str(p.head.get("harness_version")) for p in w.parts if p.head.get("harness_version")}), provider=w.head.get("provider"),
                form="present" if w.parts[0].present_form else "earlier", container=w.head.get("container") if t.isolation == "container" else None,
                task_text=("" if standard and standard == t.checksum else "not ") + "the text this code gives a run of this kind",
                units=len(have), of=len(units) if d else None, complete=bool(d) and len(have) == len(units),
                units_not_in_the_dataset=len(set(w.rows) - set(units)) if d else None,
                gdt_ts=w.mean("gdt_ts", have), tm=w.mean("tm", have), lddt=w.mean("lddt", have), gdt_ts_first=w.mean("gdt_ts", have, first),
                at_time_limit=sum(1 for f in facts.values() if f["stop"] == "time limit"), sessions=B.session_stats([w], d, "gdt_ts") if d else None, targets=targets,
                no_numbers=w.odd(), scoring_errors=w.faulty(have))


def one_run_text(x):
    t = R.Test(**x["test"])
    changed = lambda a, b: a is not None and b is not None and abs(a - b) > 1e-9
    over = (f"{x['units']} of the {x['of']} units of {t.dataset}" + ("" if x["complete"] else "  [NOT COMPLETE: not counted in a leaderboard]")) if x["of"] \
        else f"its {x['units']} units (the dataset is not on this machine)"
    box = x.get("container") or {}                                       # under container isolation: what the sessions' containers were made from, and
    image = str(box.get("image") or "not recorded") + (f" ({str(box['image_id']).split(':')[-1][:12]})" if box.get("image_id") else "")      # what the agent program was given beyond the rules
    lines = [f"{x['run']}   ({', '.join(x['directories'])})",
             f"test      {describe(t, True)} ({x['task_text']})",
             f"          {x['model_name']}; agent program {', '.join(x['agent_version']) or 'of a version that was not recorded'}" + (f"; provider {x['provider']}" if x["provider"] else "")
             + f"; a run directory of the {x['form']} form"
             + (f"; session image {image}, exceptions: {', '.join(box.get('exceptions') or []) or 'none'}" if t.isolation == "container" else ""),
             f"score     GDT_TS {render.one(x['gdt_ts'], 'gdt_ts', 1)}, TM-score {render.one(x['tm'], 'tm', 1)}, lDDT {render.one(x['lddt'], 'lddt', 1)}: the mean over {over}"
             + (f"; as the run first ended: GDT_TS {x['gdt_ts_first']:.2f}" if changed(x["gdt_ts_first"], x["gdt_ts"]) else "")
             + (f"; {len(x['scoring_errors'])} of these units carry an error of the scoring and are in the mean as their lines have them, GDT_TS and TM-score 0 (marked below)"
                if x.get("scoring_errors") else "")]
    s = x["sessions"]
    if s:
        again = ", ".join(f"{k} {v}" for k, v in s["again"].items() if v)
        lines.append(f"sessions  {s['sessions']}: {s['with_model']} with a model; {OUTCOME['stopped']} {render.share(s['stopped'], 0)}, declined by the model "
                     f"{render.share(s['declined'], 0)}, empty answer {render.share(s['empty'], 0)}; run again {sum(s['again'].values())}" + (f" ({again})" if again else "")
                     + (f"; begun again after an interruption {s['restarted']}" if s["restarted"] else "") + f"; a fallback model called in {render.share(s['fallback'], 0)}; "
                     f"at the time limit {x['at_time_limit']}; median minutes {render.one(s['minutes_median'], 'gdt_ts')}; cost recorded "
                     + ("none" if s["cost_usd"] is None else f"${s['cost_usd']:,.0f} ({s['cost_sessions']} of {s['sessions']} sessions)"))
    head = ["Target", "Session", "Units", "GDT_TS", "TM", "lDDT", "Model", "Atoms/res", "Versions", "Minutes", "Turns", "Cost ($)", "Stop", "How it ended", "Run again"]
    dash = lambda v, form="{}": "-" if v is None else form.format(v)
    rows = []
    for r in x["targets"]:
        how = OUTCOME.get(r["outcome"]) or ("" if r["model"] else "no model" + (f" ({r['ending']})" if r["ending"] and r["ending"] != "model" else ""))
        if r["outcome"] is None and not r["model"]:
            how = "no model (the session's records are not here)"
        again = ", ".join(r["again"] + ([f"begun again {r['restarted']}x"] if r["restarted"] else []))
        if r["again"] and changed(r["gdt_ts_first"], r["gdt_ts"]):
            again += f" (first: {r['gdt_ts_first']:.1f})"
        rows.append([r["target"], dash(r["session"]), str(r["units"]), render.one(r["gdt_ts"], "gdt_ts", 1), render.one(r["tm"], "tm", 1), render.one(r["lddt"], "lddt", 1),
                     "yes" if r["model"] else "NO", dash(r["atoms_per_residue"] if r["model"] else None, "{:.1f}"), dash(r["versions"]), dash(r["minutes"], "{:.1f}"),
                     dash(r["turns"]), dash(r["cost_usd"], "{:.2f}"), dash(r["stop"]),
                     how + (" [scoring error]" if r.get("scoring_errors") else "") + (" [fallback model]" if r["fallback"] else ""), again])
    lines += ["", f"{len(x['targets'])} targets (a target's scores: the mean over its units)"]
    lines += render.table(head, rows, right=("Units", "GDT_TS", "TM", "lDDT", "Atoms/res", "Versions", "Minutes", "Turns", "Cost ($)"))
    lines += not_numbers(x.get("no_numbers"))
    said = [r for r in x["targets"] if r["last"]]
    if said:                                                             # (a session's own text: on one line each, and with nothing in it that a terminal acts on)
        lines += ["", "Last words of the sessions without a model:"] + [f"  {r['target']}: {render.plain(' '.join(str(r['last']).split())[:200])}" for r in said]
    return render.plain("\n".join(lines) + "\n", breaks=True)


# ------------------------------------------------------------------------------------------------ dfb curve
def marks(limit):
    """The minutes a curve is given at by default: MARKS, then every hour, up to the time limit of the runs, and the limit itself.
    Every hour of a week at most: `dfb run --minutes` takes any number, and a run whose limit was 1e9 minutes (meant as
    none) was asked for sixteen million marks and gave no curve, one of 1e300 for more marks than a list holds."""
    limit = limit or MARKS[-1]
    out = [m for m in MARKS if m <= limit] + list(range(MARKS[-1] + 60, int(min(limit, WEEK)) + 1, 60))
    return out if out and out[-1] == limit else out + [int(limit) if float(limit).is_integer() else limit]


def over_time(wholes, minutes=None):
    """Per test: the curve of each of its runs and, over its complete runs, the mean curve. A run's curve is over the units of
    its dataset; a run that is not complete is given over the units it has, and is not in the mean. sessions_without_versions:
    the sessions of a run that kept versions of their model, by their unit lines, and whose versions.jsonl is not in the
    directory: they count 0 in the curve like a session without a model, so the curve of such a run is too low."""
    tests = {}
    for w in wholes:
        tests.setdefault(w.test, []).append(w)
    out = []
    for t, ws in tests.items():
        at = list(minutes) if minutes else marks(t.minutes)
        runs = []
        for w in sorted(ws, key=lambda w: R.natural(w.name)):
            units, d = _units(w)
            have = w.have(units)
            runs.append(dict(run=w.name, units=len(have), complete=bool(d) and len(have) == len(units), curve=w.curve(at, have), final=w.mean("gdt_ts", have),
                             sessions_without_versions=len(w.without_versions(have)), no_numbers=[x for x in w.odd() if "records" in x]))
        full = [r for r in runs if r["complete"]]
        out.append(dict(test=t._asdict(), minutes=at, runs=runs, complete_runs=len(full),
                        mean=[statistics.mean(r["curve"][i] for r in full) for i in range(len(at))] if full else None,
                        final=statistics.mean(r["final"] for r in full) if full else None))
    return dict(tests=out)


def over_time_text(x):
    lines = ["GDT_TS over time: at each minute, the mean over the units of the score of the model a session held then (0 before its first model). final: the score of the run.", ""]
    said = any((t["test"].get("isolation") or "sandbox") != "sandbox" for t in x["tests"])       # the isolation: of every test, where one of them is not of the sandbox
    for t in x["tests"]:
        head = ["Run", "Units"] + [f"{m:g} min" for m in t["minutes"]] + ["final"]
        rows = [[r["run"], str(r["units"]) + ("" if r["complete"] else " (not complete)")] + [f"{v:.1f}" for v in r["curve"]] + [render.one(r["final"], "gdt_ts")] for r in t["runs"]]
        if t["complete_runs"] > 1:
            rows.append([f"mean of the {t['complete_runs']} complete runs", ""] + [f"{v:.1f}" for v in t["mean"]] + [render.one(t["final"], "gdt_ts")])
        lines += [describe(R.Test(**dict(t["test"], evaluators=tuple(t["test"]["evaluators"]))), said)] + render.table(head, rows, right=tuple(head[2:]))
        for r in t["runs"]:                                              # said where it is so: a number that is too low must not stand as if it were the score
            if r.get("sessions_without_versions"):
                lines.append(f"{r['run']}: {r['sessions_without_versions']} sessions that kept versions of their model have no versions.jsonl in this directory (a copy of the "
                             "scores alone, a merged run without its parts). They count 0 above: the score over time of this run is too low"
                             + (", and so is the mean of the complete runs." if r["complete"] and t["complete_runs"] > 1 else "."))
            if r.get("no_numbers"):                                      # (a minute that is none cannot be compared with a minute, a score that is none not summed)
                lines.append("Left out above, because their minute or a score in them is no number: " + render.left_out(r["no_numbers"]))
        lines.append("")
    return render.plain("\n".join(lines).rstrip("\n") + "\n", breaks=True)
