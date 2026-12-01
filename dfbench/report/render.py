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
"""A board (board.py) as tables: plain text, Markdown, CSV.

    text(boards, unread)      what `dfb leaderboard` prints
    markdown(boards, unread)  the same tables for a README
    as_csv(boards)            one line per row and setting, per reference predictor and per run that is not complete

A board is first laid out as sections (sentences, column heads, rows of strings, notes); the two text forms print the
same sections.
"""
import csv
import io
import textwrap

from . import board as B
from . import sessions as S

DIGITS = {"gdt_ts": 1, "tm": 2, "lddt": 1}
MARK = "‡"
RIGHT = ("#", "Runs", "Sessions")
WIDTH = 170                      # sentences above and below a table are broken at this width; a table is as wide as its columns
# What the lDDT column is (docs/rules.md, Scoring; docs/results.md): said under every table that shows it. The number is of
# the 75 units of CASP16, where a file with every atom at a random point of one sphere was scored.
LDDT = ("lDDT: all atoms, from distances alone, with no check of stereochemistry. A file that is no structure reaches about 30 on it (measured on CASP16), "
        "so it is read beside GDT_TS, never alone (docs/rules.md)")


def plain(text, breaks=False):
    """A text with nothing in it that a terminal acts on instead of showing it. What the tables print comes in part from
    agent programs and sessions (a session's last words, what a program says its version is): with the characters as they
    were written, last words moved the cursor up into the table above and wrote another row over a target's own. Every
    character that is not printable becomes `?`, or a space if it is one; breaks: line breaks stay."""
    if text.isprintable():
        return text
    if breaks:
        return "\n".join(plain(line) for line in text.split("\n"))
    return "".join(c if c.isprintable() else " " if c.isspace() else "?" for c in text)


def left_out(items):
    """What is no number and was taken as not recorded (runs.Whole.odd), as words: `RUN: cost_usd of T1, T2`."""
    said = []
    for x in items:
        if "records" in x:
            said.append(f"{x['run']}: {x['records']} records of versions.jsonl")
        else:
            said.append(f"{x['run']}: {x['what']} of {', '.join(x['targets'][:5])}" + (f" and {len(x['targets']) - 5} more targets" if len(x["targets"]) > 5 else ""))
    return "; ".join(said)


def pm(st, key, count=None, wide=True):
    """A cell: mean ± standard deviation over the runs. count: True = the number of runs in brackets; a number = in brackets
    only when the cell is over another number of runs than that."""
    if not st:
        return "-"
    d = DIGITS[key]
    w = (4 + d) if wide and key != "tm" else 0
    s = f"{st['mean']:{w}.{d}f}" + (f" ± {st['sd']:.{d}f}" if st["sd"] is not None else "")
    return s + (f" ({st['n']})" if count is True or (count is not None and count != st["n"]) else "")


def one(x, key, more=0, wide=False):
    """One number with the digits of its measure (`more`: further digits; wide: at a fixed width, so that a column lines up)."""
    return "-" if x is None else f"{x:{5 + more if wide and key != 'tm' else 0}.{DIGITS[key] + more}f}"


def share(k, n, digits=1):
    """A count with its share of n; `-` for a count that is not known."""
    return "-" if k is None else str(k) if not k or not n else f"{k} ({100 * k / n:.{digits}f}%)"


def minutes_text(m):
    return "-" if m is None else f"{m:g}"


def way(x):
    """How the sessions of a row, or of a run that is listed, were isolated. The sandbox where the record does not say."""
    return x.get("isolation") or "sandbox"


def _identity(rows):
    """The columns that tell the rows of a board apart, beside model and agent: only those in which rows differ."""
    cols = []
    if len({(r["model"], r["agent"]) for r in rows}) < len({(r["model"], r["agent"], r["effort"]) for r in rows}):
        cols.append(("Effort", lambda r: str(r["effort"])))
    if len({tuple(r["evaluators"]) for r in rows}) > 1:
        cols.append(("Evaluators", lambda r: ",".join(r["evaluators"]) or "none"))
    if len({r["minutes"] for r in rows}) > 1:
        cols.append(("Time limit", lambda r: minutes_text(r["minutes"]) + " min"))
    if any(r["text"] for r in rows):
        cols.append(("Task text", lambda r: r["text"] or "standard"))
    if len({way(r) for r in rows}) > 1:
        cols.append(("Isolation", way))
    return cols


def _name(r):
    return r["name"] + (" " + MARK if r["marked"] else "")


def _told_apart(rows, ident):
    """How a note under a table names a row: by its model's name, and where another row of the board has that name too, by
    what tells the rows of the name apart there: the agent program, and the columns of _identity in which they differ
    (`Claude Fable 5.2 (600 min)`). By the name alone, a note on a board with a row of three hours and one of ten for
    the same model read `NAME: ...; NAME: ...`, and did not say which row was which. -> a function of a row"""
    def name(r):
        alike = [x for x in rows if x["name"] == r["name"]]
        apart = [f(r) for _, f in [("Agent", lambda x: str(x["agent_name"]))] + list(ident) if len({f(x) for x in alike}) > 1]
        return r["name"] + (f" ({', '.join(apart)})" if apart else "")
    return name


def _section(title, head=(), rows=(), over=(), notes=()):
    """title, notes: sentences; head: column heads; rows: lists of strings; over: [(words, first column, last column)] above the heads."""
    return dict(title=list(title), head=list(head), rows=list(rows), over=list(over), notes=list(notes))


def _scores(b, ident):
    rows, metric, M = b["rows"], b["metric"], B.METRICS[b["metric"]]
    same = []
    if rows and len({tuple(r["evaluators"]) for r in rows}) == 1:
        same.append("evaluators " + (",".join(rows[0]["evaluators"]) or "none"))
    if rows and len({r["minutes"] for r in rows}) == 1:
        same.append(f"{minutes_text(rows[0]['minutes'])} minutes a session")
    if rows and len({way(r) for r in rows}) == 1 and way(rows[0]) != "sandbox":      # (the sandbox, the way of the published results, is not named where it
        same.append(f"isolation {way(rows[0])}")                                     # is all there is: their tables stay as they are)
    title = [f"{b['dataset']} ({b['title']})" + (f", subset {b['subset']}" if b.get("subset") else "") + f": {b['targets']} targets, {b['units']} evaluation units"
             + ("; " + "; ".join(same) if same else "") + ".",
             f"Score of a run: the mean over the {b['units']} units (the units of a target without a model have 0). "
             "A cell: mean ± standard deviation over the runs (number of runs)."]
    if b["ranked_by"]:
        title.append(f"Ranked by {M}, {b['ranked_by']}.")
    first = any("first" in c for r in rows for c in r["settings"].values())
    head, over = ["#", "Model", "Agent", "Effort"] + [h for h, _ in ident if h != "Effort"], []
    for s in b["settings"]:
        cols = ([f"{M}, first ended"] if first else []) + ["GDT_TS", "TM", "lDDT"]
        over.append((s, len(head), len(head) + len(cols) - 1))
        head += cols
    average = "open-book" in b["settings"] and "closed-book" in b["settings"]
    if average:
        head.append(f"Average {M}")
    body = []
    for r in rows:
        line = [str(r["rank"] or "-"), _name(r), r["agent_name"], str(r["effort"])] + [f(r) for h, f in ident if h != "Effort"]
        for s in b["settings"]:
            c = r["settings"].get(s)
            if not c:
                line += ["-"] * (4 if first else 3)
                continue
            line += ([pm(c.get("first"), metric, c["n"])] if first else []) + [pm(c["gdt_ts"], "gdt_ts", True), pm(c["tm"], "tm", c["n"]), pm(c["lddt"], "lddt", c["n"])]
        if average:
            line.append(one(r["average"], metric))
        body.append(line)
    notes = []
    if any(r["marked"] for r in rows):
        notes.append(f"{MARK} a fallback model was called in {100 * B.MARK_FROM:.0f}% or more of the row's sessions (the share is in the table of the sessions)")
    if first:                                                            # (lDDT of runs of the earlier form: a run in which a session was run again kept none of its first state)
        fewer = any((c.get("first") or {}).get("n", 0) != c["n"] for r in rows for c in r["settings"].values())
        notes.append("first ended: the runs before any session was run again"
                     + (" (over the runs that kept that measure of their first state: their number where it is not every run of the cell, - where it is none)" if fewer else ""))
    if any(c["lddt"] is not None for r in rows for c in r["settings"].values()):     # (what the column is, said where it is shown: a measure of distances only)
        notes.append(LDDT)
    if any(c["lddt"] is None for r in rows for c in r["settings"].values()):
        notes.append("lDDT: - where the runs did not store it (`dfb rescore RUN` adds it to a run that still holds its models)")
    # What is stored with a run, says what was run and is no part of the test: said where the runs of a row differ in it. The
    # version of the agent program and its description (the command line, the environment and the settings files its
    # sessions were started with: two descriptions report one version); the provider the model was served by; the rule for
    # second attempts, the turn limit and the fallback model, each of which can move a score (the runs of a cell are
    # averaged whatever their records say of these). A row is named so that the note says which row it means (_told_apart).
    name = _told_apart(rows, ident)
    for key, words, sep in (("agent_versions", "were made with more than one version of the agent program", ", "),
                            ("descriptions", "were made with more than one description of the agent program (the checksum `harness_md5` of each start)", ", "),
                            ("providers", "reached the model through more than one provider", ", "),
                            ("rules", "were made under more than one rule for second attempts (--rerun)", ", "),
                            ("turn_limits", "had more than one turn limit (--max-turns)", ", "),
                            ("fallbacks", "differ in the fallback model the gateway served (--fallback-model, --fallback-always)", "; ")):
        mixed = [r for r in rows if len(r.get(key) or ()) > 1]
        if mixed:
            notes.append(f"Rows whose runs {words}: " + ("; " if sep == ", " else " | ").join(f"{name(r)}: {sep.join(r[key])}" for r in mixed))
    if b.get("other_dataset_version"):
        notes.append("Made with another version of the dataset than the one here (set.json has changed since; the units are compared by their names): "
                     + ", ".join(b["other_dataset_version"]))
    if b.get("scoring_errors"):                                          # (such a unit has 0 in the means of GDT_TS and TM-score above: said, so that it is not read as a model that was scored)
        notes.append("Units whose line carries an error of the scoring (the examiner could not score the model; the unit is in the scores as its line has it: GDT_TS and TM-score 0, "
                     "its lDDT where the scorer could read the file): "
                     + "; ".join(f"{x['run']}: {', '.join(x['units'][:5])}" + (f" and {len(x['units']) - 5} more" if len(x["units"]) > 5 else "") for x in b["scoring_errors"]))
    if not rows:
        notes.append("No complete run of this kind was found.")
    return _section(title, head if rows else [], body, over, notes)


def _by_class(b, ident):
    """One table per setting: the score of every class of the grouping."""
    g, metric, M, more = b["by"], b["metric"], B.METRICS[b["metric"]], b["metric"] == "tm"
    how = "a class: the mean over its targets of the target's mean over its units" if g["level"] == "target" else "a class: the mean over its units"
    out = []
    for s in b["settings"]:
        head = ["#", "Model", "Agent"] + [h for h, _ in ident] + [f"all ({b['units']} units)"]
        head += [f"{c['name']} ({c['targets']} targets)" if g["level"] == "target" else f"{c['name']} ({c['units']} units)" for c in g["classes"]]
        body = []
        for r in b["rows"]:
            c = r["settings"].get(s)
            if c:
                body.append([str(r["rank"] or "-"), _name(r), r["agent_name"]] + [f(r) for _, f in ident] + [one((c[metric] or {}).get("mean"), metric, more, True)]
                            + [one((c["by"][k["name"]] or {}).get("mean"), metric, more, True) for k in g["classes"]])
        if body:
            out.append(_section([f"{M} by {g['grouping']}, {s} ({how}; then the mean over the runs)"], head, body))
    return out


def _sessions(b, ident):
    metric, M = b["metric"], B.METRICS[b["metric"]]
    head = ["Model", "Agent"] + [h for h, _ in ident] + ["Setting", "Runs", "Sessions", "With model", "Stopped", "Declined", "Empty", "Rest"] + list(S.REASONS) \
        + ["Fallback", "Minutes", "Cost ($)"]
    body, unknown = [], False
    for r in b["rows"]:
        for s in b["settings"]:
            c = r["settings"].get(s)
            if not c:
                continue
            x = c["sessions"]
            n = x["sessions"]
            unknown = unknown or None in (x["stopped"], x["declined"], x["empty"], x["fallback"])
            cost = "-" if x["cost_usd"] is None else f"{x['cost_usd']:,.0f}" + (f" ({x['cost_sessions']}/{n})" if x["cost_sessions"] < n else "")
            body.append([_name(r), r["agent_name"]] + [f(r) for _, f in ident]
                        + [s, str(c["n"]), str(n), share(x["with_model"], n, 0), share(x["stopped"], n), share(x["declined"], n), share(x["empty"], n), one(x["rest"], metric)]
                        + [str(x["again"][k]) for k in S.REASONS] + [share(x["fallback"], n), "-" if x["minutes_median"] is None else f"{x['minutes_median']:.0f}", cost])
    if not body:
        return []
    k = head.index(S.REASONS[0])
    # (Stopped: a safeguard that ended an answer, or a filter that refused a prompt: docs/rules.md keeps the two apart, and
    # the column counts both. It said `safeguard` alone, of published rows whose stopped sessions were all a filter's.)
    title = ["The sessions of these runs (a session: one target of one run). With model: sessions that left a model. Stopped: ended by a provider's safeguard or filter, "
             "with or without a model. Declined: no model, the model said it would not deliver one. Empty: no model, the session ended on an answer that held nothing. "
             f"Rest: {M} without the targets of stopped, declined and empty sessions. Run again: sessions replaced by a second attempt, by reason. Fallback: sessions "
             "that called a fallback model. Minutes: the median of a session. Cost: what the sessions of one run recorded, in dollars (sessions with a record / all)."]
    notes = ["- : not known from what is in the run's directory"] if unknown else []
    if b.get("no_numbers"):                                              # (the minutes, the cost, the turns of a session; what was counted of its model)
        notes.append("Not numbers, and so taken as not recorded (in no sum and no median): " + left_out(b["no_numbers"]))
    return [_section(title, head, body, [("Run again, by reason", k, k + len(S.REASONS) - 1)], notes)]


def _references(b):
    metric, M = b["metric"], B.METRICS[b["metric"]]
    if not b.get("baselines"):
        return [_section([f"The dataset {b['dataset']} names no reference predictors (`baselines` in its dataset.json)."])] if "baselines" in b else []
    classes = b["by"]["classes"] if b.get("by") else []
    head = ["Predictor", "Group", "Kind", "Units", "GDT_TS", "TM", "lDDT"] + [f"{M}: {c['name']}" for c in classes]
    body = [[x["name"], x["group"], str(x["kind"] or "-"), f"{x['units']} of {x['of']}", one(x["gdt_ts"], "gdt_ts", 0, True), one(x["tm"], "tm"), one(x["lddt"], "lddt", 0, True)]
            + [one(x["by"][c["name"]]["mean"], metric, metric == "tm", True) for c in classes] for x in b["baselines"]]
    # (an lDDT column of two makes: said where the file has one, so that nobody reads a run's lDDT against a predictor's)
    other = (" Their lDDT is the one their assessment published, not a value of this code: it is not the measure of the lDDT column of the runs above, which checks no "
             "stereochemistry (docs/rules.md).") if any(x["lddt"] is not None for x in b["baselines"]) else ""
    return [_section([f"Reference predictors on the same units ({b['baselines_file']}): published scores of other methods, each averaged over the units it has a model for. "
                      "They were not made under the rules of this benchmark." + other], head, body)]


def _not_counted(b):
    out = []
    if b["incomplete"]:
        def why(x):                                                      # the present form says how many units a run was started for
            if x["units_planned"] is None:
                return ""
            left = x["units_planned"] - x["units_scored"]
            return "started for these targets only" if left <= 0 else f"{left} of its {x['units_planned']} units are not scored yet"
        said = any(way(x) != "sandbox" for x in b["incomplete"] + b["rows"])      # the isolation: where anything on the board is not of the sandbox
        body = [[x["run"], f"{x['units']} of {x['of']}", one(x["gdt_ts_on_its_units"], "gdt_ts"), str(x["agent"]), str(x["model"]), str(x["effort"]), str(x["setting"]),
                 ",".join(x["evaluators"]) or "none", minutes_text(x["minutes"]) + " min"] + ([way(x)] if said else []) + [why(x)] for x in b["incomplete"]]
        out.append(_section(["Runs that are not complete (not counted above; their GDT_TS is over the units they have and is not comparable with a score above):"],
                            ["Run", "Units", "GDT_TS", "Agent", "Model", "Effort", "Setting", "Evaluators", "Time limit"] + (["Isolation"] if said else []) + [""], body))
    if b["inside"]:
        out.append(_section(["Parts of merged runs (counted with the merged run): " + ", ".join(f"{x['run']} in {x['of']}" for x in b["inside"])]))
    if b.get("copies"):
        out.append(_section(["The same run found twice (counted once): " + ", ".join(f"{x['path']} = {x['of']}" for x in b["copies"])]))
    return out


def sections(b):
    """The tables of one board, in the order they are printed."""
    ident = _identity(b["rows"])
    return [_scores(b, ident)] + (_by_class(b, ident) if b.get("by") else []) + _sessions(b, ident) + _references(b) + _not_counted(b)


def _unread(unread):
    return ["Not read:"] + [f"  {p}: {why}" for p, why in unread] if unread else []


def table(head, rows, over=(), right=()):
    """Rows of strings as lines of aligned columns. right: the heads of columns set flush right. A cell is one piece of a
    line whatever it holds (plain): nothing in it breaks the line or moves the cursor."""
    if not head:
        return []
    rows = [[plain(str(x)) for x in r] for r in rows]
    width = [max(len(str(x)) for x in [h] + [r[i] for r in rows]) for i, h in enumerate(head)]
    cell = lambda i, x: x.rjust(width[i]) if head[i] in right else x.ljust(width[i])
    lines = []
    if over:
        start = [sum(width[:i]) + 2 * i for i in range(len(head))]
        top = ""
        for words, a, _ in over:
            top = top.ljust(start[a]) + words
        lines.append(top.rstrip())
    lines.append("  ".join(cell(i, h) for i, h in enumerate(head)).rstrip())
    lines += ["  ".join(cell(i, x) for i, x in enumerate(r)).rstrip() for r in rows]
    return lines


def text(boards, unread=()):
    lines = []
    for b in boards:
        for s in sections(b):
            lines += [x for t in s["title"] for x in textwrap.wrap(t, WIDTH)] + ([""] if s["head"] else []) + table(s["head"], s["rows"], s["over"], RIGHT)
            lines += ([""] if s["notes"] and s["head"] else []) + [x for n in s["notes"] for x in textwrap.wrap(n, WIDTH)] + [""]
    if not boards:
        lines += ["no run found", ""]
    return plain("\n".join(lines + _unread(list(unread))).rstrip("\n") + "\n", breaks=True)


def markdown(boards, unread=()):
    lines = []
    esc = lambda x: " ".join(str(x).split()).replace("|", "\\|")
    for b in boards:
        for s in sections(b):
            lines += [" ".join(s["title"]), ""]
            if s["head"]:
                head = list(s["head"])
                for words, a, z in s["over"]:                            # Markdown has no head over several columns: the words go into each
                    for i in range(a, z + 1):
                        head[i] = f"{words} {head[i]}"
                lines += ["| " + " | ".join(esc(h) for h in head) + " |", "|" + "|".join("---" for _ in head) + "|"]
                lines += ["| " + " | ".join(esc(x) for x in r) + " |" for r in s["rows"]] + [""]
            lines += [x for n in s["notes"] for x in (n, "")]
    if not boards:
        lines += ["no run found", ""]
    return plain("\n".join(lines + _unread(list(unread))).rstrip("\n") + "\n", breaks=True)


def flat(boards):
    """One record per row and setting (kind "row"), per reference predictor ("baseline") and per run that is not complete
    ("incomplete"). `units` is what a score is over: the units of the board, those a predictor has, those a run has."""
    out = []
    said = any(way(x) != "sandbox" for b in boards for x in b["rows"] + b["incomplete"])      # the isolation: a field where a run of these boards is not of the sandbox
    isolation = lambda x: dict(isolation=way(x)) if said else {}
    for b in boards:
        classes = [c["name"] for c in (b.get("by") or {}).get("classes", [])]
        base = dict(dataset=b["dataset"], subset=b.get("subset"), units=b["units"])
        for r in b["rows"]:
            for s in b["settings"]:
                c = r["settings"].get(s)
                if not c:
                    continue
                x = c["sessions"]
                rec = dict(base, kind="row", rank=r["rank"], name=r["name"], model=r["model"], organisation=r["organisation"], agent=r["agent"], effort=r["effort"],
                           evaluators=",".join(r["evaluators"]) or "none", minutes=r["minutes"], **isolation(r), setting=s, runs=c["n"], checksum=c["checksum"],
                           fallback_mark=int(r["marked"]))
                for key in ("gdt_ts", "tm", "lddt"):
                    rec.update({key: (c[key] or {}).get("mean"), key + "_sd": (c[key] or {}).get("sd"), key + "_runs": (c[key] or {}).get("n", 0)})
                # Asked for (--first-results): the first-ended value, and the runs it is over, which need not be all of the cell.
                # (The value's column stood in every CSV, empty where it was not asked for, which reads as `no first result`.)
                if "first" in c:
                    rec[f"first_{b['metric']}"] = (c["first"] or {}).get("mean")
                    rec[f"first_{b['metric']}_runs"] = (c["first"] or {}).get("n", 0)
                rec.update({f"{b['metric']}: {k}": (c["by"][k] or {}).get("mean") for k in classes})
                rec.update(sessions=x["sessions"], with_model=x["with_model"], stopped=x["stopped"], declined=x["declined"], empty=x["empty"], rest=x["rest"],
                           **{"again_" + k: x["again"][k] for k in S.REASONS}, fallback_sessions=x["fallback"], minutes_median=x["minutes_median"], cost_usd=x["cost_usd"],
                           cost_sessions=x["cost_sessions"], run_names=" ".join(c["runs"]))
                out.append(rec)
        for x in b.get("baselines") or []:
            rec = dict(base, kind="baseline", name=x["name"], model=x["group"], agent=x["kind"], units=x["units"], gdt_ts=x["gdt_ts"], tm=x["tm"], lddt=x["lddt"])
            rec.update({f"{b['metric']}: {k}": x["by"][k]["mean"] for k in classes} if x.get("by") else {})
            out.append(rec)
        for x in b["incomplete"]:
            out.append(dict(base, kind="incomplete", name=x["run"], model=x["model"], agent=x["agent"], effort=x["effort"], evaluators=",".join(x["evaluators"]) or "none",
                            minutes=x["minutes"], **isolation(x), setting=x["setting"], units=x["units"], gdt_ts=x["gdt_ts_on_its_units"], checksum=x["checksum"],
                            run_names=x["run"]))
    return out


def as_csv(boards):
    records = flat(boards)
    fields = []
    for r in records:
        fields += [k for k in r if k not in fields]
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    for r in records:
        w.writerow({k: ("" if v is None else round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    return f.getvalue()
