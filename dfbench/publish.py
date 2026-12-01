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
"""The scores of finished runs without their bulk, for publication.    dfb publish RUN [RUN ...] --out DIR

A finished run is large (workspaces, traces, every version of every model: gigabytes). What its numbers are made of is
small. This command copies, for each run, into DIR/<run>/ (the same layout, so that every command that reads runs reads
the copy too: leaderboard, table, show, curve):

    run.json, summary.json, targets.json          what was run
    units.jsonl                                    the score of every evaluation unit
    units_more.jsonl, units_rescored.jsonl         (runs of earlier code) GDT_HA and lDDT of every unit, as written after the run or by `dfb rescore`
    units.before_retry_K.jsonl, units.before_repair_K.jsonl, repairs.jsonl, reruns.json
                                                   the run as it first ended, and what was run again and why
    units.before_rescore_K.jsonl, rescored.jsonl   (runs of earlier code) units that were scored again after the run, as they stood before, and why
    sessions.jsonl                                 one line per session: how it ended, minutes, turns, cost, tokens, calls to a fallback model,
                                                   how many attempts it had (`attempts`), and the last words of a session without a model (`last`)
    sessions/tNNN.trace/result.json                the session's own closing record, its last words cut to a few hundred characters
    sessions/tNNN.trace/versions.jsonl             the score of every version of the model, with its minute (the score over time)

No workspace, no trace, no model, no log is copied.

WHAT AN AGENT PROGRAM SAID OF ITSELF. The turns, the cost and the token counts of a session are its agent program's own
word: the closing record it printed, which is any JSON of any size. A copy holds of them what is a number: `turns` and
`cost_usd` where they are numbers (else null), and of the token record the numbers under their names (counts()): no
text, no list, nothing that lies deeper than the published programs write, and at most 64 numbers. (Copied whole, a
token record carried any amount of a session's own text into the copy.)

ONE DIRECTORY PER RUN NAME. Two runs of one name (the same command on two machines gives the same default name) go into
two --out directories: given together they are refused. So is a destination DIR/<run> that holds anything but an earlier
copy of the same run, and one that is the run itself (--out is not the runs directory). All of this is checked before
anything is written. A copy is made beside its place (DIR/.<run>.partial) and put there when it is whole: an earlier
copy of the same run stays as it is until then; then what this command wrote of it goes and the new files take its
place, so that nothing stays of what the run no longer has. No copy is put in its place before the copies of all the
runs of the command are whole and searched (below): a publish that fails on the way (a full disk, a run that cannot
be copied) leaves what was there, of every run it was given.

A RUN THAT CANNOT BE COPIED. A record of a run that a copy holds whole (run.json, summary.json, targets.json,
reruns.json) and that cannot be read (half a record, one nested deeper than Python reads, a file that does not open)
or is no record (`null`, a list) is said in a sentence before anything is written. So is a run without run.json or
without targets.json, and a targets.json that names a session by anything but the name of a target: a copy takes
from that file which session is which target's, and read as a run without sessions such a run gave a copy that held
none, in the place of an earlier whole one. So is a targets.json in which a session is a path and not the name of a
directory: what a copy holds of a session is written under that name. So is a line that parses and cannot be gone
through, when the copy comes to it. In each case no copy is made, of any run of the command, and one that was there
is as it was. A session's closing record that is no record a copy can hold (half written, nested too deep, a list)
is left out, as the tables leave it out; the scores of the session's versions are copied all the same. Half of a
sign in a text (a lone surrogate: JSON can hold one, a file of text cannot) is written as the sign U+FFFD.

WHAT IS TAKEN OUT, AND WHAT IS LOOKED FOR. In every text of the copy
    a home directory, wherever it lies (/home/NAME, /Users/NAME, /export/home/NAME ..., /root)   becomes  ~
    a cloud project in a resource name (projects/NAME)                                           becomes  projects/<project>
    a host name of a cloud's internal network (NAME.internal)                                    becomes  <host>
    an e-mail address                                                                            becomes  <address>
The four are known by their form alone, and whatever has the form goes with them. `projects/NAME` goes where it is part
of the path of a file too: `/srv/projects/the-lab-project/data` becomes `/srv/projects/<project>/data`. So does every
name that ends in `.internal`: the module `internal` of OpenMM's `app`, written with its packages, becomes `<host>`. And
so does code that is written like an address: a matrix product without spaces, `X@R` with `.mean()` right behind it,
becomes `<address>()`. The texts of a copy are last words and notes; where one matters as it was written, the run has it.
Last words are cut after that, not before (half an address is of no form that is known): `--final` characters at most, in
result.json, sessions.jsonl and the unit lines. The words a unit line holds were cut when the run wrote them: at their
full length they lose their last word.
Then the copy is searched for the same four, for a home directory in the places where it is not taken out (right after a
letter, a digit or a dot: `-I/home/NAME`, `../home/NAME`), and for the names of THIS machine and account: its host name,
the account's name, and the cloud projects named in the environment (GOOGLE_CLOUD_PROJECT, ANTHROPIC_VERTEX_PROJECT_ID);
`--private WORD` adds words of your own (the names of other machines the runs were made on). Anything found is listed and
the command fails. That is all that is looked for: the search knows names it is told, not names it would have to guess,
and a path that holds none of the four forms and none of those names stays. Read a copy before you publish it.

WHEN THE COPIES ARE SEARCHED. Each copy where it is made, before it is put in its place: no copy of this command
stands in its place unsearched, whatever ends the command. When all are in their places, --out is searched as a whole
(it may hold more than this command wrote), and what the command lists and says at its end is of that search. A file
that cannot be read, a directory that cannot be listed and notes nested deeper than Python goes through are listed
as places too: they were not searched. A command that ends after it put a copy in its place and before that last
search is done (the next copy cannot be put there) lists what the first search found in the copies that are in their
places. A command that is killed lists nothing: only the closing line of a command says that nothing was found.

THE NOTES, AND OTHER WORDS FOR THEM. A run holds a few texts that whoever made it, or the benchmark's code for them, wrote
about it: why a session was run again or a unit scored again (`why` and `note` in repairs.jsonl, reruns.json and
rescored.jsonl), and the `about` texts of run.json (the agent's description as it was when the run was made). They are
copied as they are. Words in them that were not written for readers get other words with
    --reword OLD NEW        (may be given more than once; NEW may be empty)
in those texts and nowhere else: no score, no time, no name of a run, a target or a file, and nothing a session said is
ever reworded. A copy in which words were replaced says so in reworded.json: the file, the field, the number of places
and the words that stand there now (never the earlier ones). The tables read two things in a `why`: the reason before
its colon, else the words `fallback`, `filter` and `safeguard` (dfbench/report/sessions.py). A rewording after which a
`why` would be read as another reason is refused, and so is one whose OLD stands in no note of the given runs: both
before anything is written. The search of the copy also looks, in its `why` and `note` texts, for the words by which
whoever made the runs speaks of the person they made them for: `owner` or `user` after `the`.
"""
import glob
import json
import os
import re
import shutil

from . import config as C

TOP = ("run.json", "summary.json", "targets.json", "units.jsonl", "units_more.jsonl", "units_rescored.jsonl", "repairs.jsonl", "reruns.json", "rescored.jsonl")
OF_A_SESSION = ("result.json", "versions.jsonl")                         # all that a copy holds of a session
BEFORE = "units.before_*.jsonl"                                          # the files that keep units.jsonl as it stood (before second attempts, a repair, a rescoring)
PARTIAL = ".partial"                                                     # DIR/.<run>.partial: a copy while it is made (publish)
OWN_WORD = ("turns", "cost_usd")                                         # what a closing record and a unit line hold as the agent program gave it: a number, or it is not copied
# A token record in a copy: at most so many numbers, each under a name of this form, nested at most so deep. (The published
# programs: up to 17 numbers, three deep: Gemini CLI gives the counts of each model it called under the model's name.)
COUNTS, COUNT_NAME, COUNT_DEPTH = 64, r"[A-Za-z0-9_.:@/+-]{1,64}", 3
# The notes of a run: what whoever made it, or the benchmark's code for them, wrote about it in words. They stand in these
# files under these names (a `why` may be one text or one per target), and nothing else of a run is a note.
NOTE_FILES = ("run.json", "repairs.jsonl", "reruns.json", "rescored.jsonl")
NOTE_FIELDS = ("why", "note", "about")
REWORDED = "reworded.json"                                               # in a copy whose notes were given other words: where, how often, the words that stand there now
# How whoever made the runs speaks of the person they made them for. Looked for in what was written about a run after it
# was made (`why`, `note`), not in `about`: a description of an agent program may speak of whoever uses that program.
VOICE = ("the " + "owner", "the " + "user")                              # (in two pieces: a plain search of the repository for these words then finds them in records only)
SAID = ("why", "note")
# a home directory wherever it lies (not `{PRIVATE}/home/...`, the placeholder of a session's own directory), and root's
HOME = r"(?<![}A-Za-z0-9_.+-])(?:/[A-Za-z0-9_.+-]+)*/(?:home|Users)/[A-Za-z0-9_][A-Za-z0-9_.-]*|(?<![}A-Za-z0-9_.+-])/root(?![A-Za-z0-9_.-])"
# What the search looks for besides: a home directory in the places HOME leaves alone so that relative paths stay (right after
# a letter, a digit, a dot: `-I/home/NAME`, `../home/NAME`, a quoted `\n/home/NAME`). Found there, it is for a person to look at.
HOME_ANYWHERE = r"(?<!\})/(?:home|Users)/[A-Za-z0-9_][A-Za-z0-9_.-]*"
CUT = 160                        # so many characters of a session's last words stand with a unit line (run.py cuts them when it writes the line)
PROJECT = r"(?<![A-Za-z0-9_])projects/(?!<project>)[A-Za-z0-9_.:-]+"
HOST = r"(?<![A-Za-z0-9.-])[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.internal(?![A-Za-z0-9-])"
# (an address begins where its run of such characters begins, and is looked for from there alone: begun at every character of
# a run, the search took a time that grew with the square of the run, and last words of a megabyte of letters held `dfb publish` for an hour.
# So one match takes the addresses that stand right behind it as well, which begin inside the run: of three joined by `_` the
# first and the last were taken out, and the name of the middle one stayed, before an `@` of no form that is known. Each gets its mark: each_address)
MAIL = r"(?<![A-Za-z0-9_.+-])(?:[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![A-Za-z0-9-]))+"
PLAIN = ("root", "ubuntu", "user", "runner", "nobody", "examiner", "admin", "localhost", "docker")     # account and host names that say nothing
# Half of a sign (a lone surrogate): JSON can hold one, and a program that cuts its words by units of 16 bits prints one.
# No file of text can hold it (_json). The sentence that ends every refusal of one run (publish() adds what it means for the others).
LONE = re.compile("[\ud800-\udfff]")
NO_COPY = "No copy of this run was made; one that was there is as it was."


def each_address(match):
    """`<address>` once for every address of a match of MAIL (they stand right behind each other: one `@` each)."""
    return "<address>" * match.group(0).count("@")


def scrub(x):
    """What is taken out of a text (see above); lists and dictionaries are gone through."""
    if isinstance(x, str):
        x = re.sub(HOME, "~", x)
        x = re.sub(PROJECT, "projects/<project>", x)
        x = re.sub(HOST, "<host>", x)
        return re.sub(MAIL, each_address, x)
    if isinstance(x, list):
        return [scrub(v) for v in x]
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items()}
    return x


def counts(record):
    """Of an agent program's own record of its token use, what a copy holds: the numbers, under their names, as they are
    nested (COUNTS, COUNT_NAME, COUNT_DEPTH). The record is whatever the program printed in its closing record: a text in
    it, a list, a name that is a sentence, what lies deeper or comes after the last number that has room is not copied.
    -> {name: number or {name: ...}}, or None if the record holds no number."""
    from .report.runs import _number                                     # (read where it is used: scripts/check_private.py loads this file for its forms alone)
    room = [COUNTS]

    def of(x, levels):
        out = {}
        for k, v in x.items():
            if not isinstance(k, str) or not re.fullmatch(COUNT_NAME, k) or scrub(k) != k:      # (a name is copied as it is or not at all: nothing is taken out of names)
                continue
            if isinstance(v, dict):
                inner = of(v, levels - 1) if levels > 1 else {}
                if inner:
                    out[k] = inner
            elif _number(v) and abs(v) < 1e18 and room[0] > 0:
                room[0], out[k] = room[0] - 1, v
        return out
    return (of(record, COUNT_DEPTH) if isinstance(record, dict) else {}) or None


def own_word(x):
    """A record with what is the agent program's own word of its turns and cost as a number, or null (OWN_WORD)."""
    from .report.runs import amount
    x.update({k: None for k in OWN_WORD if x.get(k) is not None and not amount(x[k])})
    return x


def notes(x, do, field=None):
    """A record with every text of its notes replaced by do(the name it stands under, the text): the texts under NOTE_FIELDS,
    at any depth. Everything else is returned as it is."""
    if isinstance(x, dict):
        return {k: notes(v, do, field or (k if k in NOTE_FIELDS else None)) for k, v in x.items()}
    if isinstance(x, list):
        return [notes(v, do, field) for v in x]
    return do(field, x) if field and isinstance(x, str) else x


def reword(x, pairs, count=None):
    """A record with other words in its notes: every (OLD, NEW) of `pairs`, in the order given, in the texts of the notes and
    nowhere else. count: {(field, NEW): places}, to which the places of this record are added."""
    def other(field, text):
        for old, new in pairs:
            n = text.count(old)
            if n and count is not None:
                count[(field, new)] = count.get((field, new), 0) + n
            text = text.replace(old, new)
        return text
    return notes(x, other) if pairs else x


def records(path):
    """The records of a file of a run: of a .jsonl file one per line, with the number of its line; of a .json file the one
    record it is, with no line. -> [(line or None, record)]; nothing for a file that is not there or cannot be read.
    (RecursionError: a text nested deeper than Python reads does not parse either, as in report/runs.py, jsonl.)"""
    try:
        with open(path, errors="replace") as f:
            if not path.endswith(".jsonl"):
                return [(None, json.load(f))]
            out = []
            for k, line in enumerate(f, 1):
                try:
                    out.append((k, json.loads(line)))
                except (ValueError, RecursionError):
                    continue
            return out
    except (OSError, ValueError, RecursionError):
        return []


def voiced(path):
    """-> the places where a note of this file speaks as whoever made the runs speaks among themselves (VOICE in a `why` or
    a `note`): [(line of the file, or None where the file is one record; the words)]. Nothing for a file that holds no notes."""
    if os.path.basename(path) not in NOTE_FILES:
        return []
    look, found = re.compile(r"(?<![A-Za-z])(?:" + "|".join(map(re.escape, VOICE)) + r")(?![A-Za-z])", re.I), []

    def see(field, text, k=None):
        if field in SAID:
            found.extend((k, m.group(0)) for m in look.finditer(text))
        return text

    for k, rec in records(path):
        notes(rec, lambda field, text, k=k: see(field, text, k))
    return found


def _reworded(dirs, pairs):
    """What a rewording would do to the notes of these runs, looked at before anything is written. Refused: words that stand
    in no note of any of the runs (a misspelt OLD would leave the words in the copy, unsaid), and a `why` that the tables
    would then read as another reason for a second attempt."""
    from .report import sessions as report_sessions
    seen = {old: 0 for old, _ in pairs}
    for d in dirs:
        for name in NOTE_FILES:
            for k, rec in records(os.path.join(d, name)):
                def look(field, text, name=name, d=d):
                    new = text
                    for old, other in pairs:                             # one after the other, as reword() does: words may stand there only after an earlier pair
                        seen[old] += new.count(old)
                        new = new.replace(old, other)
                    if field == "why" and name in ("repairs.jsonl", "reruns.json") and report_sessions.reason(new) != report_sessions.reason(text):
                        raise SystemExit(f"--reword would change why a session was run again, as the tables read it: {os.path.join(d, name)} has the note {text!r} "
                                         f"({report_sessions.reason(text)}), which would become {new!r} ({report_sessions.reason(new)}). The tables read the reason "
                                         f"before the colon of such a note, else the words `fallback`, `filter` and `safeguard` in it: leave those as they are.")
                    return text
                try:
                    notes(rec, look)
                except RecursionError:                                   # (a record that parses and is nested deeper than this Python goes through)
                    raise SystemExit(f"--reword: {os.path.join(d, name)}{f', line {k}' if k else ''} holds a value nested deeper than this Python goes through, so its "
                                     f"notes cannot be looked at. Nothing was written.")
    never = [old for old, n in seen.items() if not n]
    if never:
        raise SystemExit(f"--reword: {', '.join(repr(x) for x in never)} stand{'s' if len(never) == 1 else ''} in no note of the given runs. The notes are the texts "
                         f"under {', '.join('`' + x + '`' for x in NOTE_FIELDS)} in {', '.join(NOTE_FILES)}; everything else of a run is its data and is not reworded.")


def names_of_this_machine():
    """The words that name this machine and account: host name (whole, and its first part), account, cloud projects."""
    import getpass
    import socket
    words = [socket.gethostname(), socket.gethostname().split(".")[0], os.environ.get("GOOGLE_CLOUD_PROJECT"), os.environ.get("ANTHROPIC_VERTEX_PROJECT_ID")]
    try:
        words.append(getpass.getuser())
    except Exception:                                                    # an account without a name (a container started with a bare number)
        pass
    return sorted({w for w in words if w and len(w) >= 3 and w.lower() not in PLAIN})


def _cut_when_written(text):
    """Last words as a unit line holds them: cut to CUT characters when the run wrote the line, before anything could be taken
    out of them. The last word of a text of that length may be the first half of an address or of a host name, which is of
    no form that is known and would stay: it goes."""
    if len(text) < CUT:
        return text
    words = text[:CUT].rsplit(None, 1)
    return words[0] if len(words) > 1 else ""


def _json(x, indent=None):
    """A record as the text a copy holds of it. Half of a sign in one of its texts (LONE) becomes U+FFFD, the sign a text
    gets where it is read with a byte that is no text: written as it was, it ended the command with a Python error, since
    no file of text holds it."""
    return LONE.sub("\ufffd", json.dumps(x, indent=indent, ensure_ascii=False))


def _lines(src, dst, final=400, other=lambda x: x):
    try:
        f = open(src, errors="replace")
    except OSError as ex:                                                # (a file of the run that does not open, as _record says it of a record)
        raise SystemExit(f"{src} cannot be read ({type(ex).__name__}): a copy holds the lines of this file. {NO_COPY}")
    with f, open(dst, "w") as g:
        for k, line in enumerate(f, 1):
            try:
                x = json.loads(line)
            except (ValueError, RecursionError):                         # a line the tables leave out too (report/runs.py, jsonl): half a line, or one too deep to read
                continue
            if isinstance(x, dict) and isinstance(x.get("last"), str):   # a unit line, with the beginning of its session's last words
                x["last"] = scrub(_cut_when_written(x["last"]))[:final]
            if isinstance(x, dict) and "unit" in x:                      # ... and with the turns and the cost its agent program gave
                own_word(x)
            try:
                g.write(_json(scrub(other(x))) + "\n")
            except RecursionError:
                # A line that parses, so the tables read it, with a value nested deeper than this Python goes through (hundreds
                # deep; only other means than this code write one): left out, the copy's tables were not the run's; so no copy.
                raise SystemExit(f"{src}, line {k}: a value in it is nested deeper than this Python goes through, so the line cannot be copied, and a copy without it "
                                 f"would not give the tables of the run. {NO_COPY}")


def _record(path):
    """A file of a run that is one record (run.json, summary.json, targets.json, the book of second attempts), read whole.
    One that does not open, is half a record, is nested deeper than Python reads or is no record at all (`null`, a list)
    ends the command with a sentence, as the tables say it of a run.json: a copy holds these files whole, so none is made
    of such a run. (The command ended with the parser's own error, or with the system's for a file that did not open.
    And a targets.json that was no record was taken for none: see _targets.)"""
    try:
        with open(path) as f:
            x = json.load(f)
    except (OSError, ValueError, RecursionError) as ex:
        raise SystemExit(f"{path} cannot be read ({type(ex).__name__}): a copy holds this record of its run whole. {NO_COPY}")
    if not isinstance(x, dict):
        raise SystemExit(f"{path} holds no record (a JSON object): a copy holds this record of its run whole. {NO_COPY}")
    return x


def _targets(run_dir):
    """targets.json of a run, {session directory: target}: from it a copy takes which session is which target's, and so
    whose closing record and whose versions it holds. -> the record. A run without the file, with one that is no record,
    or with one that names a session by anything but a name (a list where the target belongs) ends the command with a
    sentence. (Each was read as a run without sessions, or without that session: the copy then held none of their records,
    and put in the place of an earlier copy it took that copy's away. A run writes the file before its first line, so one
    that has lines and no such file lost it.) So does one whose session is no name of a directory but a path: what a
    copy holds of a session is written under that name, and a path there led out of the copy, past its search."""
    path = os.path.join(run_dir, "targets.json")
    if not os.path.lexists(path):
        raise SystemExit(f"{run_dir}: not a run with results (no targets.json: a run writes it before its first line, and a copy takes from it which session is "
                         f"which target's). {NO_COPY}")
    where = _record(path)
    odd = sorted(s for s, t in where.items() if not isinstance(t, str))
    if odd:
        raise SystemExit(f"{path} names no target for {', '.join(odd[:6])}{f' and {len(odd) - 6} more' if len(odd) > 6 else ''} (a value that is no name): a copy "
                         f"takes from this file which session is which target's. {NO_COPY}")
    odd = sorted(s for s in where if os.path.basename(s) != s or s in ("", ".", ".."))
    if odd:
        raise SystemExit(f"{path} names a session that is no directory of the run's sessions but a path ({odd[0]!r}): a copy holds the records of a session under "
                         f"its name. {NO_COPY}")
    return where


def one(run_dir, out, final=400, pairs=()):
    """Copy one run. pairs: (OLD, NEW) for the notes of the copy (reword). -> (files written, sessions)."""
    where = _targets(run_dir)                                            # (asked before anything is written: a run whose sessions cannot be named gets no copy)
    os.makedirs(out, exist_ok=True)
    n, changed = 0, []
    # (glob.escape, here and below: the path of a run or of --out is a path, no pattern. With a `[` in it nothing was found:
    # the copy counted one attempt where there were two, held no units.before_retry_K.jsonl, so that its first-ended scores
    # were its final ones, and a second publish left in it what the run no longer had.)
    for name in list(TOP) + [os.path.basename(p) for p in glob.glob(os.path.join(glob.escape(run_dir), BEFORE))]:
        src = os.path.join(run_dir, name)
        if not os.path.isfile(src):
            continue
        # Other words go into the notes before anything is taken out: OLD is given as the run has it, and what is taken out of
        # every text is then taken out of NEW as well.
        count = {}
        other = (lambda x: reword(x, pairs, count)) if pairs and name in NOTE_FILES else (lambda x: x)
        if name.endswith(".jsonl"):
            _lines(src, os.path.join(out, name), final, other)
        else:
            try:                                                         # (the text is made here, where what cannot be gone through or written is said in a
                text = _json(scrub(other(_record(src))), 1)              # sentence: written straight into the file, a record just too deep to write ended the command)
            except RecursionError:                                       # (one that parses, with a value nested deeper than this Python goes through or writes)
                raise SystemExit(f"{src} cannot be read (RecursionError): a copy holds this record of its run whole. {NO_COPY}")
            with open(os.path.join(out, name), "w") as g:
                g.write(text)
        n += 1
        changed += [dict(file=name, field=field, places=places, now=scrub(new)) for (field, new), places in count.items()]
    if changed:                                                          # a reader of the copy is told that its notes are not word for word the run's
        with open(os.path.join(out, REWORDED), "w") as g:
            g.write(_json(dict(about="`dfb publish` put other words in the place of words in the notes of this run (the texts under `why`, `note` and `about`): in "
                                     "which file and field, in how many places, and the words that stand there now. Nothing else of the copy was reworded.",
                               reworded=changed), 1))
        n += 1
    sessions, said = [], {}
    for s, target in sorted(where.items()):
        trace, held = os.path.join(run_dir, "sessions", s + ".trace"), os.path.join(out, "sessions", s + ".trace")
        # The scores of the versions are the session's whatever its closing record is: the score over time of a run is made of
        # them alone. They were copied behind the closing record: where that is left out below, or is not there, the copy
        # had none, and its score over time (`dfb curve`) was not the run's.
        v = os.path.join(trace, "versions.jsonl")
        versions = os.path.isfile(v)
        if versions:
            try:
                open(v, "rb").close()
            except OSError as ex:
                raise SystemExit(f"{v} cannot be read ({type(ex).__name__}): a copy holds the scores of a session's versions. {NO_COPY}")
            os.makedirs(held, exist_ok=True)
            shutil.copy(v, os.path.join(held, "versions.jsonl"))
        rp = os.path.join(trace, "result.json")
        if not os.path.isfile(rp):
            n += versions
            continue
        try:
            with open(rp) as f:
                r = json.load(f)
        except OSError as ex:                                            # (a record that does not open is not one that is being written: left out, the copy lost it unsaid)
            raise SystemExit(f"{rp} cannot be read ({type(ex).__name__}): a copy holds the closing record of a session. {NO_COPY}")
        except (ValueError, RecursionError):                             # (as report/sessions.py reads it: a closing record that is being written, or too deep to read)
            n += versions
            continue
        if not isinstance(r, dict):
            n += versions
            continue
        try:
            text = scrub(str(r.get("final") or ""))                      # taken out first, cut afterwards: an address that the cut divides is of no form that is known
            r["final"] = text if len(text) <= final else text[:final] + f" ... [{len(text) - final} more characters]"
            if "tokens" in r:                                            # what the program said of itself: the numbers of it (see the top of this file)
                r["tokens"] = counts(r["tokens"])
            r = scrub(own_word(r))
            record = _json(r, 1)
        except RecursionError:                                           # (one that parses and is not gone through, or not written: as one too deep to read)
            n += versions
            continue
        said[target] = text
        os.makedirs(held, exist_ok=True)
        with open(os.path.join(held, "result.json"), "w") as g:
            g.write(record)
        sessions.append(dict(session=s, target=target, model=os.path.exists(os.path.join(trace, "models", "v001.pdb")), stop=r.get("stop"), ok=r.get("ok"),
                             ending=r.get("ending"), minutes=r.get("minutes"), turns=r.get("turns"), cost_usd=r.get("cost_usd"), tokens=r.get("tokens"),
                             blocked=r.get("blocked"), fallback_calls=r.get("fallback_calls"), model_calls=r.get("model_calls"),
                             attempts=1 + len(glob.glob(glob.escape(os.path.join(run_dir, "sessions", s)) + ".trace.attempt*"))))
        n += 2
    # How each session went, as the tables need it (report/sessions.py): decided here from the session's own records, which
    # the copy does not hold, and written down so that the tables made from the copy are those made from the run.
    try:
        from .report import runs as report_runs, sessions as report_sessions
        facts = {f["target"]: f for f in report_sessions.lines(report_runs.Run(run_dir))}
    except Exception as ex:                                              # a run the tables cannot read: the copy says what it can
        facts = {}
        print(f"  ({os.path.basename(run_dir.rstrip('/'))}: how its sessions went could not be worked out: {type(ex).__name__}: {str(ex)[:120]})")
    by = {x["target"]: x for x in sessions}
    rows = []
    for t in sorted(set(by) | set(facts), key=lambda t: ((by.get(t) or facts.get(t)).get("session") or "", t)):
        x = dict(by.get(t, {}), **facts.get(t, {}))
        if x.get("last"):                                                # the beginning of the closing record's last words (report/sessions.py), cut before anything was
            # taken out: again from the whole text, and bounded like result.json's. Without such a record: the words of the unit line.
            x["last"] = (said[t][:min(final, 400)] if said.get(t) else scrub(_cut_when_written(x["last"]))[:final]) or None
        rows.append(scrub(x))
    with open(os.path.join(out, "sessions.jsonl"), "w") as g:
        g.writelines(_json(x) + "\n" for x in rows)
    return n + 1, len(rows)


def private(out, words=()):
    """-> what in the copy looks like something of a person or a machine: [(file, what)]. words: names to look for
    besides this machine's own. What could not be searched is a place too: a file that cannot be read, a directory that
    cannot be listed, a file of notes with a value nested deeper than this Python goes through. (The first two were
    passed over, and the command said that nothing was found; the third ended the command with a Python error, after the
    copies were in their places.)"""
    look = re.compile("|".join([HOME, HOME_ANYWHERE, PROJECT, HOST, MAIL]
                               + [r"(?<![A-Za-z0-9])" + re.escape(w) + r"(?![A-Za-z0-9])" for w in sorted(set(names_of_this_machine()) | set(words))]))
    hits, closed = [], []
    for dp, _, fs in os.walk(out, onerror=closed.append):
        for f in sorted(fs):
            p = os.path.join(dp, f)
            try:
                text = open(p, errors="replace").read()
            except OSError as ex:
                hits.append((os.path.relpath(p, out), f"cannot be read ({type(ex).__name__}), so it was not searched"))
                continue
            for m in sorted({m.group(0) for m in look.finditer(text)}):
                hits.append((os.path.relpath(p, out), m))
            try:
                said = sorted({w.lower() for _, w in voiced(p)})
            except RecursionError:
                hits.append((os.path.relpath(p, out), "holds a value nested deeper than this Python goes through, so its notes were not searched"))
                continue
            for voice in said:
                hits.append((os.path.relpath(p, out), f"`{voice}` in a note of the run (--reword OLD NEW gives a note other words)"))
    for ex in closed:
        hits.append((os.path.relpath(ex.filename or out, out), f"cannot be listed ({type(ex).__name__}), so nothing in it was searched"))
    return hits


def _written(dst):
    """The files of a copy at `dst` that this command wrote: everything a copy holds, and nothing a person put beside it."""
    return ([os.path.join(dst, n) for n in TOP + ("sessions.jsonl", REWORDED)] + glob.glob(os.path.join(glob.escape(dst), BEFORE))
            + [p for n in OF_A_SESSION for p in glob.glob(os.path.join(glob.escape(dst), "sessions", "*.trace", n))])


def _put(new, dst):
    """Put a copy that is whole (`new`, made beside its place) where it belongs. An earlier copy of the same run goes first,
    as far as this command wrote it, so that nothing stays of what the run no longer has (the record of a session that is
    being run again, a file that was taken away); what somebody put beside it stays. Nothing of the run is read here: what
    can fail while a copy is made has failed before this."""
    if not os.path.lexists(dst):
        os.rename(new, dst)
        return
    for old in _written(dst):
        if os.path.isfile(old):
            os.remove(old)
    for dp, _, fs in os.walk(new):
        to = os.path.normpath(os.path.join(dst, os.path.relpath(dp, new)))
        os.makedirs(to, exist_ok=True)
        for f in fs:
            os.replace(os.path.join(dp, f), os.path.join(to, f))
    shutil.rmtree(new)
    for d in glob.glob(os.path.join(glob.escape(dst), "sessions", "*.trace")):      # (of a session the run no longer has a record of: its emptied directory)
        if not os.listdir(d):
            os.rmdir(d)


def _copy_of(dst, run_dir):
    """Is `dst` a copy that this command made of the run in `run_dir`? Its run.json has the run's name and start, it has
    sessions.jsonl (which no run directory has), and of its sessions it holds what a copy holds and nothing else."""
    try:
        with open(os.path.join(dst, "run.json")) as f, open(os.path.join(run_dir, "run.json")) as g:
            there, here = json.load(f), json.load(g)
        held = os.path.join(dst, "sessions")
        name = json.loads(_json(scrub(here.get("name"))))                # (the run's name as a copy holds it)
        return ((there.get("name"), there.get("started")) == (name, here.get("started")) and os.path.isfile(os.path.join(dst, "sessions.jsonl"))
                and all(s.endswith(".trace") and set(os.listdir(os.path.join(held, s))) <= set(OF_A_SESSION) for s in (os.listdir(held) if os.path.isdir(held) else [])))
    except (OSError, ValueError, AttributeError, RecursionError):
        return False


def _for_all(ex, dirs):
    """What ends the copy of one run ends the command for every run it names: no copy of any of them is put in its place.
    The sentence of the run that cannot be copied spoke of that run alone. -> the error to raise."""
    said = ex.code
    if len(dirs) > 1 and isinstance(said, str) and said.endswith(NO_COPY):
        return SystemExit(said + " The same holds for the other runs of this command: no copy of any of them was made or put in its place.")
    return ex


def publish(names, out, runs_dir=None, final=400, words=(), reword=()):
    """reword: [(OLD, NEW)] for the notes of the copies (see the top of this file)."""
    pairs = [(str(old), str(new)) for old, new in reword]
    if any(not old for old, _ in pairs):
        raise SystemExit("--reword OLD NEW: OLD is empty (NEW may be: the words are then taken out)")
    root = runs_dir or C.RUNS
    dirs = [name if os.path.isdir(name) else os.path.join(root, name) for name in names]
    base = [os.path.basename(os.path.abspath(d)) for d in dirs]         # a copy has one directory per run NAME
    # Everything is looked at before anything is written: a command that is refused leaves nothing behind.
    try:
        for d in dirs:
            if not os.path.isfile(os.path.join(d, "units.jsonl")):
                raise SystemExit(f"{d}: not a run with results (no units.jsonl)")
            if not os.path.lexists(os.path.join(d, "run.json")):         # (no table reads a run without it, nor a copy of such a run; and a copy of the run that
                raise SystemExit(f"{d}: not a run with results (no run.json)")      # was there was called another run's, to be removed)
            for name in TOP:                                             # (the records a copy holds whole: one that cannot be read is said here, before the
                if not name.endswith(".jsonl") and os.path.lexists(os.path.join(d, name)):      # copy that is there is asked whether it is of this run. Whatever
                    _record(os.path.join(d, name))                       # has the name: a directory there was passed over as a file that is not there)
            _targets(d)
    except SystemExit as ex:
        raise _for_all(ex, dirs) from None
    twice = sorted({b for b in base if base.count(b) > 1})
    if twice:                                                            # (the same default name on two machines: one run would be lost, the files of both mixed)
        raise SystemExit(f"more than one of the given runs is named {', '.join(twice)}: a copy holds one directory per name. Publish them into different --out "
                         f"directories, or give the run directories different names first.")
    for d, b in zip(dirs, base):
        dst = os.path.join(out, b)
        if os.path.realpath(dst) == os.path.realpath(d):                 # (each of the run's own files would be emptied while it is read)
            raise SystemExit(f"--out {out} is the directory that holds the run {b} itself: give another directory for the copies")
        empty = os.path.isdir(dst) and not os.path.islink(dst) and not os.listdir(dst)      # (a directory made for the copy: nothing is lost there)
        if os.path.lexists(dst) and not empty and not _copy_of(dst, d):  # (a run's own records would be cut and written over, or two runs mixed)
            raise SystemExit(f"{dst} is there already and is not a copy of this run made by this command (another run named {b}, or a run's own directory): "
                             f"remove it, or give another --out")
    if pairs:
        _reworded(dirs, pairs)
    total, made, found, put = 0, [], [], []
    os.makedirs(out, exist_ok=True)
    try:
        for d, b in zip(dirs, base):
            # The copy is made beside its place, under a name no table reads (runs.find passes over names that begin with a dot),
            # and put there when it is whole. Written into its place, a copy that failed on the way (a file of the run that was
            # half a record, a full disk) had emptied the copy that was there, and what it left was then refused as no copy of
            # this command's making: the next publish could not mend it.
            dst, new = os.path.join(out, b), os.path.join(out, f".{b}{PARTIAL}")
            if os.path.lexists(new):                                     # (left by a publish that was killed: this command's own, by its name)
                shutil.rmtree(new) if os.path.isdir(new) and not os.path.islink(new) else os.remove(new)
            made.append((new, dst, b))
            made[-1] += one(d, new, final, pairs)
        # Every copy is searched where it was made, and none is put in its place before all are made and searched. Each
        # was put there as soon as it was made, and the search came after the last: where a later run of the command
        # failed on the way, or a later copy could not be put in its place, or the search itself failed, the copies that
        # were in their places by then had never been searched, and the command's last word was of another matter.
        for new, dst, b, files, sessions in made:
            found += [(os.path.join(b, f), what) for f, what in private(new, words)]
    except BaseException as ex:
        for new, *_ in made:
            shutil.rmtree(new, ignore_errors=True)
        if isinstance(ex, SystemExit):
            raise _for_all(ex, dirs) from None
        raise
    try:
        for new, dst, b, files, sessions in made:
            put.append(b)
            _put(new, dst)
            total += files
            print(f"{b}: {files} files, {sessions} sessions")
        hits = private(out, words)                                       # (--out as a whole: it may hold more than this command wrote)
    except BaseException:
        # Whatever ends the command between the first copy that is put in its place and the end of the last search: what the
        # search of the copies found in those that are in their places is listed, and the others are not left beside them.
        for new, *_ in made:
            shutil.rmtree(new, ignore_errors=True)
        mine = [(f, what) for f, what in found if f.split(os.sep)[0] in put]
        try:
            for f, what in mine[:40]:
                print(f"PRIVATE? {f}: {what}")
            if put:
                print(f"(the command ended before it had searched {out} as a whole. In their places, the last of them perhaps in part: the copies of {', '.join(put)}. "
                      f"Each was searched where it was made: " + (f"{len(mine)} places in them look private (above): look at them before publishing anything"
                                                                  if mine else "nothing of what is looked for was found in them") + ".)", flush=True)
        except OSError:                                                  # (nowhere to say it: what ended the command is said all the same)
            pass
        raise
    if hits:
        for f, what in hits[:40]:
            print(f"PRIVATE? {f}: {what}")
        raise SystemExit(f"{len(hits)} places in {out} look private (above): look at them before publishing anything")
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(out) for f in fs)
    print(f"{len(names)} runs, {total} files, {size / 1e6:.1f} MB in {out}; nothing of what is looked for was found (home directories, cloud projects, internal host names, "
          f"e-mail addresses, the names of this machine and account" + (f", {', '.join(words)}" if words else "")
          + f"; {' and '.join('`' + w + '`' for w in VOICE)} in the notes). Read the copy before you publish it.")


def register(sub):
    p = sub.add_parser("publish", help="copy the scores of finished runs, without their bulk, for publication", description=__doc__,
                       formatter_class=__import__("argparse").RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True, help="the directory the copies go to (one directory per run)")
    p.add_argument("-o", "--runs-dir", default=None)
    p.add_argument("--final", type=int, default=400, help="how many characters of a session's last words are kept at most, in result.json, sessions.jsonl and the unit "
                   "lines (default: %(default)s)")
    p.add_argument("--private", action="append", default=[], metavar="WORD", help="a word that must not be in the copy, besides this machine's own names "
                   "(the name of another machine the runs were made on; may be given more than once)")
    p.add_argument("--reword", nargs=2, action="append", default=[], metavar=("OLD", "NEW"), help="other words for words in the notes of the copies: the texts under `why`, "
                   "`note` and `about` of run.json, repairs.jsonl, reruns.json and rescored.jsonl, and nothing else (may be given more than once; NEW may be empty). "
                   "The copy says in reworded.json that its notes were reworded, and where")
    p.set_defaults(function=lambda a: publish(a.runs, a.out, a.runs_dir, a.final, a.private, a.reword))
