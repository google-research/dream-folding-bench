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
"""Results: what finished runs say. Everything here reads run directories and writes nothing into them.

    dfb leaderboard [RUNS_DIR ...] [-d DATASET [--subset NAME]] [--setting S] [--evaluator E] [--minutes M] [--isolation I]
                    [--metric gdt_ts|tm|lddt] [--by GROUPING] [--first-results] [--baselines | --all-baselines]
                    [--format text|md|csv|json] [--out FILE]
    dfb table RUN1 RUN2 ... [-d DATASET]                    runs side by side, with paired differences to the first
    dfb show RUN [-d DATASET]                               one run: its test, every target, how each session ended
    dfb curve RUN ... [--minutes 15,30,60] [-d DATASET]     the score over time

THE LEADERBOARD. Every run under the given directories is read (default: the runs directory). Runs that are the same test
are put together: the same agent, model, effort, dataset, setting, evaluators, minutes, task text and isolation, as their
run.json says (never by their names). The score of a run is the mean over the evaluation units of its dataset, and the units of a
target without a model are in it with 0. The score of a test is the mean over its runs; it is given with the sample
standard deviation over the runs and their number. A row is one agent, model and effort with its settings side by side;
rows are ranked by the open-book score. A run that does not hold every unit of its dataset is not counted and is listed
below the table with the units it has; the parts of one run (started with --shard, or with --targets on several
machines) count as one run when together they hold every unit.

Beside the scores: how the sessions went (with a model; stopped by a provider's safeguard or filter, declined by the
model, ended on an empty answer; run again and why; the share that called a fallback model; minutes; cost). A row is
marked when a fallback model was called in 5% of its sessions or more.

docs/results.md defines every number, every file of a run directory, and how runs of the earlier form are read.
"""
import argparse
import json
import sys

from .. import config as C
from .. import datasets
from . import board as B
from . import render
from . import runs as R
from . import views


def escaped(text):
    """JSON in which no string holds, as itself, a character that a terminal acts on: each stands as its \\u escape, which
    every reader of JSON takes for the same character. (json.dumps escapes the controls below the space and, asked to keep
    other alphabets readable, nothing above it: not the second set of control characters, not what turns the direction
    of a line.) Between its strings JSON has line breaks and spaces only."""
    def code(c):                                                         # (a character beyond the first 65536 is written as JSON writes it: in two halves)
        raw = c.encode("utf-16-le", "surrogatepass")
        return "".join("\\u%04x" % int.from_bytes(raw[i:i + 2], "little") for i in range(0, len(raw), 2))
    return text if text.replace("\n", "").isprintable() else "".join(c if c.isprintable() or c == "\n" else code(c) for c in text)


def emit(text, out=None, form="text"):
    """Print, or write to a file. On a terminal that cannot show ± and the row mark they are spelt in ASCII. form: "json"
    for JSON (escaped), else text, in which nothing is left that a terminal acts on instead of showing it (render.plain):
    names, versions and last words in these outputs are the words of agent programs and sessions."""
    text = escaped(text) if form == "json" else render.plain(text, breaks=True)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"written to {out}", file=sys.stderr)
        return
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        sys.stdout.write(text.replace("±", "+-").replace(render.MARK, "*").encode("ascii", "replace").decode())


def _evaluators(x):
    return None if x is None else [n.strip() for n in x.split(",") if n.strip() and n.strip() != "none"]


def leaderboard(a):
    settings = [s.strip() for s in a.setting.split(",")] if a.setting else None
    for s in settings or []:
        if s not in datasets.SETTINGS:
            raise SystemExit(f"no setting {s!r}: there are {', '.join(datasets.SETTINGS)}")
    boards, unread = B.build(a.runs_dirs or [C.RUNS], a.dataset, settings, _evaluators(a.evaluator), a.minutes, a.metric, a.by, a.first_results,
                             "all" if a.all_baselines else "shown" if a.baselines else None, a.subset, a.isolation)
    if a.format == "json":
        emit(json.dumps(dict(datasets=boards, not_read=[dict(path=p, why=w) for p, w in unread]), indent=1, ensure_ascii=False) + "\n", a.out, "json")
    elif a.format == "csv":
        emit(render.as_csv(boards), a.out)
    else:
        emit((render.markdown if a.format == "md" else render.text)(boards, unread), a.out)


def _wholes(a):
    """The runs named on the command line as they count, in the order given. -d: the dataset of runs that recorded theirs by
    a path which leads nowhere on this machine (a copy made by `dfb publish` of runs of a dataset of one's own), as for the
    leaderboard: without it `dfb curve` called every run of such a copy not complete, and `dfb show` its dataset absent."""
    if a.dataset and not R.dataset(a.dataset):
        raise SystemExit(f"no dataset {a.dataset!r} on this machine: there are {', '.join(datasets.names()) or 'none'}")
    found = R.named(a.runs, a.runs_dir or C.RUNS, [a.dataset] if a.dataset else ())
    order = {r.path: i for i, r in enumerate(found)}
    wholes, _ = R.assemble(found)
    return sorted(wholes, key=lambda w: min(order[p.path] for p in w.parts))


def table(a):
    x = views.side_by_side(_wholes(a))
    emit(json.dumps(x, indent=1) + "\n" if a.json else views.side_by_side_text(x), form="json" if a.json else "text")


def show(a):
    out = [views.one_run(w) for w in _wholes(a)]
    emit(json.dumps(out[0] if len(out) == 1 else out, indent=1, ensure_ascii=False) + "\n" if a.json else "\n".join(views.one_run_text(x) for x in out),
         form="json" if a.json else "text")


def curve(a):
    try:
        minutes = [float(m) for m in a.minutes.split(",") if m.strip()] if a.minutes else None
    except ValueError:
        raise SystemExit(f"--minutes {a.minutes!r}: a list of minutes, for example 15,30,60,120,180")
    x = views.over_time(_wholes(a), minutes)
    emit(json.dumps(x, indent=1) + "\n" if a.json else views.over_time_text(x), form="json" if a.json else "text")


DATASET = ("the dataset of runs that recorded theirs by a path which leads nowhere here (a copy of runs of a dataset of your own): a name under datasets/, "
           "or the path of the dataset the runs were made with")


def register(sub):
    raw = argparse.RawDescriptionHelpFormatter
    p = sub.add_parser("leaderboard", help="the results of every run, grouped and ranked", description=__doc__, formatter_class=raw)
    p.add_argument("runs_dirs", nargs="*", metavar="RUNS_DIR", help=f"directories that hold runs, or runs (default: {C.RUNS})")
    p.add_argument("-d", "--dataset", default=None, help="only the runs of this dataset (default: one table per dataset found)")
    p.add_argument("--subset", default=None, metavar="NAME", help="with -d: the board over a named subset of the dataset's targets (datasets/<name>/subsets.json); "
                   "a run then counts when it holds every unit of the subset")
    p.add_argument("--setting", default=None, help="only these settings (comma-separated: open-book, closed-book, sequence-only)")
    p.add_argument("--evaluator", default=None, help="only the runs with these evaluators: none, or a comma-separated list (the published main results: geometry,physics)")
    p.add_argument("--minutes", type=float, default=None, help="only the runs with this time limit of a session")
    p.add_argument("--isolation", default=None, choices=("sandbox", "container"), help="only the runs whose sessions were isolated this way (a run that does not say: sandbox)")
    p.add_argument("--metric", default="gdt_ts", choices=tuple(B.METRICS), help="the measure the rows are ranked by, and that --by and --first-results show (default: %(default)s)")
    p.add_argument("--by", default=None, metavar="GROUPING", help="the score by class of the dataset's targets or units (datasets/<name>/groups.json; "
                   "casp16: \"template availability\"; casp12: class, track)")
    p.add_argument("--first-results", action="store_true", help="also the runs as they first ended, before any session was run again")
    p.add_argument("--baselines", action="store_true", help="also the published scores of reference predictors on the same units (the dataset's baselines file)")
    p.add_argument("--all-baselines", action="store_true", help="the same with every predictor of that file that meets the dataset's conditions, not the first few")
    p.add_argument("--format", default="text", choices=("text", "md", "csv", "json"))
    p.add_argument("--out", default=None, metavar="FILE", help="write there instead of printing")
    p.set_defaults(function=leaderboard)

    p = sub.add_parser("table", help="runs side by side, with paired differences to the first",
                       description="Runs side by side. Over the evaluation units that every one of them has: mean and median GDT_TS, mean TM-score and lDDT, and the "
                       "difference of GDT_TS to the first run, unit by unit (its mean and standard error). Of each run as a whole: its units, its targets with a model, "
                       "its all-atom models. docs/results.md has the definitions.")
    p.add_argument("runs", nargs="+", metavar="RUN", help="a run's directory, or its name under the runs directory")
    p.add_argument("-o", "--runs-dir", default=None, help=f"where the named runs are (default: {C.RUNS})")
    p.add_argument("-d", "--dataset", default=None, help=DATASET)
    p.add_argument("--json", action="store_true")
    p.set_defaults(function=table)

    p = sub.add_parser("show", help="one run: its test, its targets, how each session ended",
                       description="One run: what it tested, its scores, and for every target the scores of its model, the session's minutes and cost, how the session ended "
                       "and whether it was run again. docs/results.md has the definitions.")
    p.add_argument("runs", nargs="+", metavar="RUN", help="a run's directory, or its name under the runs directory (the parts of one run: all of them)")
    p.add_argument("-o", "--runs-dir", default=None, help=f"where the named runs are (default: {C.RUNS})")
    p.add_argument("-d", "--dataset", default=None, help=DATASET)
    p.add_argument("--json", action="store_true")
    p.set_defaults(function=show)

    p = sub.add_parser("curve", help="the score of runs over time",
                       description="The score over time: at each minute, the mean over the evaluation units of the GDT_TS of the model the session held at that minute (0 before "
                       "its first model), from the versions of the model that were kept and scored (versions.jsonl). Runs of the same test are also averaged.")
    p.add_argument("runs", nargs="+", metavar="RUN", help="a run's directory, its name under the runs directory, or a directory that holds runs")
    p.add_argument("--minutes", default=None, help="the minutes, comma-separated (default: 15,30,60,90,120,150,180, then every hour up to the time limit, of a week at "
                   "most, and the limit itself)")
    p.add_argument("-o", "--runs-dir", default=None, help=f"where the named runs are (default: {C.RUNS})")
    p.add_argument("-d", "--dataset", default=None, help=DATASET)
    p.add_argument("--json", action="store_true")
    p.set_defaults(function=curve)
