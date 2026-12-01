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
"""Replay pages of a run, for people (examiner side: they show the experimental structures and the scores).

    dfb replay RUN [--n 12] [--out DIR]       RUN: the name of a run in the runs directory, or the directory of a run
    out, pages = build(run)                   ->  <replays>/<run>/index.html and one page per target

One page replays one session in three dimensions: every version of model.pdb the agent wrote, as a cartoon that can be
turned, moved and zoomed with the mouse; a slider and a play button step through the versions; the experimental
structure of an evaluation unit can be laid over the model (the model is superposed on it); beside it the score of
every version against time, and what the agent said and did before each version (from the trace), its plan and notes.

A page is one HTML file with its data inside. The 3D drawing uses 3Dmol.js (loaded from `3Dmol-min.js` beside the page if
it is there, else from 3dmol.org). The command puts the library beside the pages together with its notices
(`3Dmol-min.js.LICENSE.txt`, `3Dmol.js.LICENSE.txt`: vendor/3dmol): whoever passes the pages on passes them on with it.
Runs made by the earlier form of the code are read as well. Nothing is written into
the run: what a run did not record (the score of every version) is worked out in a temporary directory. A session that
is being written gets a page of what it has so far. A copy made by `dfb publish` holds the scores of the versions and
not the models: its targets are named in the index, and replay needs the run itself.

No path of the machine that builds the pages is in a page, and of the machine a session ran on no home directory (where
one stands right after a letter, a digit or a dot, as in `-I/home/NAME`, the name after it goes), no cloud project in a
resource name or in the address of a service account, and no host name of a cloud's internal network (TAKEN_OUT). Other
names are not known to this code, and other e-mail addresses stay (on a page most strings of that form are code): read
pages before you publish them.

WHAT A SESSION WROTE CANNOT HOLD THE COMMAND. Every text of a page is a session's own, of any length and any content. Each
is cut before anything is done with it (MOST characters of a text of the timeline, 200,000 of a version of its notes),
and what is then done takes a time that grows with the length of the text and no faster: the session's directories are
found from their names backwards (_without), the lines of a table are divided by counting (_cells), and two versions of
the notes are compared line by line only within a budget of what that takes (_changed). (A note made of slashes took hours
with the patterns that were here before; a line of dashes or of bars and backticks under the same converter, minutes.)
Of the versions of the notes only those that stand beside a version of the model are read and put into a page, NOTES
characters of them at most. And what the program's records hold that is no text where a text belongs (the name of a tool,
an input given as an object) is read as a text, and a record of versions.jsonl that names no model that is there (by the
name of its file: a path is not followed), or whose minute or a score is no number, is left out and said (usable).

A PAGE DRAWS WHAT WAS SCORED. A version of the model is read as the scorer was given it (the copy the run kept beside
it, or one made the same way in the temporary directory: numbered) and by the scorer's own reader (atoms). Each atom is
written into the columns by which the page's script and the 3D library read a line: a coordinate with three decimals, or
with as many as its eight columns leave; an atom at a place that they do not hold written out is not drawn (_columns).

THE SCORE OF A SESSION IS THE RUN'S. The versions a page shows are those the examiner's watch kept: model.pdb whenever it
was a regular file of at most 20 MB that held at least 20 atom records. What the run scored is what the session left at
its end, and that need not be the last of them: a model that was removed at the end, made a link, cut to a stub or grown
too large is no version, and the run scored it (or no model) all the same. A page and the index give as the final score
what the run's unit lines have; where that is not the score of the last kept version, they say so and give both.
"""
import collections
import difflib
import html
import json
import os
import re
import shutil
import tempfile

try:
    import numpy as np
except ImportError:                                                     # the superposition needs numpy (the scorer's library): build() says so
    np = None

from . import config as C
from . import datasets
from . import publish
from .report.runs import _number                                        # (is this a number: what a closing record says of turns and cost is its program's word)
from .report.runs import jsonl as records                               # a JSON-lines file without the line that is being written at this moment

BACKBONE = ("N", "CA", "C", "O")
# The farthest from the origin a coordinate lies that a page takes for the place of an atom: what the eight columns of a PDB
# file hold written out. A number beyond it stands there only as a text with an exponent (`1.0e+200`), and is no place.
# (Below zero the sign takes one of the columns: _columns says of each number whether they hold it.)
FARTHEST = 1e8
# What is taken out of the texts of a page besides the paths of the machine that builds it: what a session that ran on another
# machine, under another account, printed of that machine (the home directory its data links point into, the machine's name).
# The forms are those `dfb publish` takes out of a copy, but for the two that the code on a page is taken for. In 240 sessions
# of the published runs 204 strings have the form of an address or of a name that ends in `.internal`: 172 are code (a matrix
# product written without spaces, `Vt.T@...`; a line break and a decorator in a tool's input; `internal`, a module of
# OpenMM's `app`), 31 are the addresses the search programs print of their authors, one is a host. So no address is taken
# out, and of the host names those of the forms the clouds give their internal networks, which end in `.c.PROJECT.internal`,
# `.ec2.internal` or `.compute.internal`.
CLOUD_HOST = r"(?<![A-Za-z0-9.-])[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:c\.[A-Za-z0-9-]+|ec2|compute)\.internal(?![A-Za-z0-9-])"
# A home directory in the places publish.HOME leaves alone so that relative paths stay (right after a letter, a digit or a
# dot: `-I/home/NAME`, `../home/NAME`, `-v/home/NAME/data:/data`). A copy is searched for these and the command stops; a
# page has no such search, so here the name itself goes. Its price: a directory named `home` in a workspace loses the name
# after it. Not behind `}`: `{PRIVATE}/home/...` is the session's own directory.
ACCOUNT = r"(?<!\})(/(?:home|Users)/)[A-Za-z0-9_][A-Za-z0-9_.-]*"
# The one form of address that is no code and names a cloud project: a service account's, whose host part is the project.
# One match takes the addresses that stand right behind it too, as publish.MAIL does (and writes one mark for each).
SERVICE_ACCOUNT = r"(?<![A-Za-z0-9_.+-])(?:[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.iam\.gserviceaccount\.com(?![A-Za-z0-9-]))+"
TAKEN_OUT = ((publish.HOME, "~"), (ACCOUNT, r"\1<account>"), (publish.PROJECT, "projects/<project>"), (CLOUD_HOST, "<host>"), (SERVICE_ACCOUNT, publish.each_address))
MOST = 24000                     # so many characters of one text of a session's timeline are cleaned (this code's readers cut a text at 20,000 and say so in a few words)
# Two versions of a session's notes are compared line by line while what that takes (_work) stays within LINES, and the sum
# of it over the versions of one session within BUDGET (_changed). Of the sessions of the published runs the largest pair
# that a page compares takes 6.2e7 (7,848 lines on either side) and the largest sum is as much: their pages are what they were.
# The budget is what one pair may take: with three times as much, a session whose notes were at the bound three times over
# (lines that stand once, every match one line long: the slowest that difflib knows) held its page for 22 s, 47 s on a busy machine.
LINES, BUDGET = 10 ** 8, 10 ** 8
# Of the versions of a session's notes that stand beside a version of its model, a page holds so many characters at most
# (session_data). Of the sessions of the published runs none comes near: their pages show one version of 200,000 at most.
NOTES = 2000000
# A session's own directory and its workspace as a text names them: a path of the machine it ran on that ends in
# sessions/tNNN.private or sessions/tNNN. The path reaches back over what is no delimiter (_without).
DELIMITER = r"[\s\"'`:;,()=]"
OWN, WORKSPACE = re.compile(DELIMITER + r"|(/sessions/t\d{3}\.private)"), re.compile(DELIMITER + r"|(/sessions/t\d{3}(?![\w.]))")
CSS = """:root{--bg:#f5f6f8;--card:#fff;--line:#e2e5ea;--text:#1d2129;--muted:#667085;--faint:#98a2b3;--accent:#2457d6;--tool:#a15c00;--think:#7a3eb1;
--sans:-apple-system,BlinkMacSystemFont,"Segoe UI","Helvetica Neue",Arial,"PingFang SC","Hiragino Sans GB","Microsoft YaHei","Noto Sans CJK SC",sans-serif;
--mono:ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{font-family:var(--sans);font-size:14px;line-height:1.55;margin:0;color:var(--text);background:var(--bg);-webkit-font-smoothing:antialiased}
.wrap{max-width:1480px;margin:0 auto;padding:18px 24px 48px}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
.back{font-size:13px;color:var(--muted)}
h1{font-size:24px;line-height:1.25;font-weight:650;letter-spacing:-.01em;margin:6px 0 2px}h1 .run{font-weight:400;color:var(--muted);font-size:18px;margin-left:8px}
.sub{color:var(--muted);font-size:13.5px;margin-bottom:10px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 14px}.chip{background:#eceff3;border-radius:999px;padding:2px 10px;font-size:12.5px;color:#3d4654;white-space:nowrap}
.label{font-size:11.5px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:0 0 8px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;box-shadow:0 1px 2px rgba(16,24,40,.04)}
.scores{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:14px}
.score{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:150px}
.score .u{font-size:12px;color:var(--muted);font-family:var(--mono)}.score .v{font-size:26px;font-weight:650;line-height:1.15;font-variant-numeric:tabular-nums}
.score .v small{font-size:12px;font-weight:400;color:var(--muted);margin-left:4px}.score .d{font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums}
.grid{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:16px;align-items:start}
@media (max-width:1000px){.grid{grid-template-columns:1fr}}
.vhead{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:8px}
#vlabel{font-weight:600;font-size:14.5px}#vscore{font-family:var(--mono);font-size:12.5px;color:#3d4654}
#v3d{width:100%;height:600px;position:relative;border:1px solid var(--line);border-radius:8px;background:#fff;overflow:hidden}
.bar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-top:10px}.bar input[type=range]{flex:1;min-width:220px;accent-color:var(--accent)}
button{font:inherit;font-size:13px;font-weight:600;padding:5px 14px;border:1px solid var(--accent);background:var(--accent);color:#fff;border-radius:7px;cursor:pointer;min-width:64px}
button:hover{filter:brightness(1.08)}select{font:inherit;font-size:13px;padding:4px 8px;border:1px solid #cfd4dc;border-radius:7px;background:#fff;color:var(--text)}
label{font-size:13px;color:#3d4654}.hint{font-size:12px;color:var(--faint)}.note{font-size:12.5px;color:var(--muted);margin-top:10px}
.legend{display:inline-block;width:86px;height:8px;border-radius:4px;vertical-align:middle;margin:0 6px;background:linear-gradient(90deg,#2b2bd8,#19b8c9,#35c035,#e3d21c,#e02a2a)}
.grey{display:inline-block;width:22px;height:8px;border-radius:4px;vertical-align:middle;margin:0 6px;background:#9a9a9a}
svg text{font-family:var(--sans);font-size:11px;fill:var(--muted)}
.evs{max-height:440px;overflow:auto;margin-top:8px;border-top:1px solid var(--line)}
.ev{display:grid;grid-template-columns:44px minmax(0,1fr);gap:8px;padding:7px 2px;border-bottom:1px solid #f0f2f5;font-size:13px;line-height:1.5}
.ev .t{color:var(--faint);font-size:11.5px;font-variant-numeric:tabular-nums;text-align:right;padding-top:2px}
.ev .b{white-space:pre-wrap;word-break:break-word;overflow:hidden;max-height:7.6em;cursor:pointer;position:relative}
.ev.open .b{max-height:none}.ev .tag{display:inline-block;font-family:var(--sans);font-size:11px;font-weight:600;border-radius:4px;padding:0 6px;margin-right:6px;background:#fdf1dd;color:var(--tool)}
.ev .aim{font-family:var(--sans);font-size:13px;font-weight:600;color:var(--text)}.ev.say .b{color:var(--text)}.ev.tool .b,.ev.result .b{font-family:var(--mono);font-size:12px}.ev.result .b{color:var(--muted)}
.ev.think .b{color:var(--think);font-style:italic}.ev.think .tag{background:#f1e8fb;color:var(--think)}.ev.result .tag{background:#eef0f3;color:var(--muted)}
.steps{max-height:330px;overflow:auto;margin-top:8px;border-top:1px solid var(--line);padding-top:4px}
.step{display:grid;grid-template-columns:40px minmax(0,1fr);gap:8px;padding:3px 2px;font-size:13.5px;line-height:1.45}
.step .t{color:var(--faint);font-size:11.5px;font-variant-numeric:tabular-nums;text-align:right;padding-top:2px}
.step.cmd div{font-family:var(--mono);font-size:12px;color:var(--muted);word-break:break-word}.step.say div{white-space:pre-wrap;border-left:3px solid #d5dae1;padding-left:8px}
.tabs{display:flex;gap:4px;margin:22px 0 0;border-bottom:1px solid var(--line)}
.tab{font-size:13.5px;font-weight:600;color:var(--muted);padding:8px 14px;cursor:pointer;border-bottom:2px solid transparent;margin-bottom:-1px}
.tab.on{color:var(--accent);border-bottom-color:var(--accent)}.pane{display:none}.pane.on{display:block}
.doc{max-width:920px;font-size:14.5px;line-height:1.65;padding:6px 4px 0}
.doc h2,.doc h3,.doc h4{line-height:1.3;margin:1.3em 0 .45em;font-weight:650}.doc h2{font-size:19px}.doc h3{font-size:16.5px}.doc h4{font-size:15px}
.doc p{margin:.55em 0}.doc ul,.doc ol{margin:.4em 0 .7em;padding-left:1.5em}.doc li{margin:.2em 0}
.doc code{font-family:var(--mono);font-size:.88em;background:#f0f2f5;border-radius:4px;padding:.08em .35em}
.doc pre{font-family:var(--mono);font-size:12.5px;line-height:1.5;background:#f3f4f6;border:1px solid var(--line);border-radius:8px;padding:10px 12px;overflow:auto;white-space:pre}
.doc pre code{background:none;padding:0;font-size:inherit}.doc blockquote{margin:.6em 0;padding:.1em 1em;border-left:3px solid #d5dae1;color:var(--muted)}
.chgbox{border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin:8px 0 14px;background:#fbfcfd}.chgbox .add,.chgbox .del{font-size:13px;line-height:1.5;padding:2px 8px;margin:3px 0;border-radius:4px;white-space:pre-wrap;word-break:break-word}.chgbox .add{background:#e8f5e9;border-left:3px solid #2e7d32}.chgbox .del{background:#fdecea;border-left:3px solid #c62828;text-decoration:line-through;color:#7a3a36}
.doc hr{border:0;border-top:1px solid var(--line);margin:1.2em 0}.doc .when{font-size:12.5px;color:var(--muted);margin-bottom:6px}
table{border-collapse:collapse;font-size:13px}th{font-weight:600;color:#3d4654;background:#f7f8fa}
td,th{border:1px solid var(--line);padding:5px 10px;text-align:left;vertical-align:top}
.doc table{margin:.7em 0;display:block;overflow-x:auto;max-width:100%}
table.runs{width:100%;background:var(--card);border-radius:10px;overflow:hidden}table.runs td.n,table.runs th.n{text-align:right;font-variant-numeric:tabular-nums}
.meter{display:inline-block;height:8px;border-radius:4px;background:var(--accent);vertical-align:middle;margin-right:8px;opacity:.85}"""


def taken_out(text):
    """A text without what is private by its form (TAKEN_OUT)."""
    for form, word in TAKEN_OUT:
        text = re.sub(form, word, text)
    return text


def _without(text, form, word):
    """A text with `word` in the place of every path that ends as `form` says (OWN, WORKSPACE): the path begins at the first
    `/` of the stretch without a delimiter that leads to that ending. This is what the pattern `/[^DELIMITERS]*?/sessions/tNNN`
    gave, found in one pass over the text. The pattern began anew at every `/` and read on to the end of the stretch each
    time: for a text of slashes that is the square of its length, and a session's note of 200,000 of them took half an hour."""
    out, done, stretch = [], 0, 0
    for m in form.finditer(text):
        if m.group(1) is None:                                           # a delimiter: no path reaches over it
            stretch = m.end()
            continue
        first = text.find("/", max(stretch, done), m.start())
        if first >= 0:
            out += [text[done:first], word]
            done = m.end()
    return "".join(out + [text[done:]]) if out else text


def _work(old, new):
    """What comparing two versions of a session's notes line by line takes (difflib, in _changed), in its steps up to a small
    factor: lines x lines where the lines differ; where lines stand many times in both, the lines of the shorter version x
    the pairs of equal lines, which lines x lines does not bound (every line a hundred times in both, and in the new version
    another line between every two: 7,000 lines against 14,000 took ten minutes). A line that stands in more than one
    hundredth of a new version of 200 lines or more is passed over by difflib as too common, and so here."""
    times = collections.Counter(new)
    often = len(new) // 100 + 1 if len(new) >= 200 else len(new)
    return max(len(old) * len(new), min(len(old), len(new)) * sum(times[t] for t in old if times[t] <= often))


def _changed(old, new, spent):
    """What changed from one version of a session's notes to the next. old, new: their lines. -> (the lines added, the lines
    removed), in the order of the text. Compared line by line (difflib, as a patch would show it) while that takes some
    seconds at most (_work within LINES: of the pairs within it the slowest are lines that stand once in both versions with
    every match one line long; 7,000 against 14,000 of them took 7 s, 17 s on a busy machine) and the versions of the session
    together stay within BUDGET (spent: [what its earlier versions used]), which is one pair of that size. Beyond that the
    plain account: the lines of the new version that the old one has nowhere, and the reverse."""
    cost = _work(old, new)
    if cost <= LINES and spent[0] + cost <= BUDGET:
        spent[0] += cost
        diff = [d for d in difflib.unified_diff(old, new, lineterm="", n=0) if d[:1] in "+-" and d[:3] not in ("+++", "---")]
        return [d[1:] for d in diff if d[0] == "+"], [d[1:] for d in diff if d[0] == "-"]
    was, now = set(old), set(new)
    return [t for t in new if t not in was], [t for t in old if t not in now]


def inline(text):
    """Inline markdown of one piece of text -> HTML (code, bold, italics; everything else escaped)."""
    out, parts = [], text.split("`")
    for k, part in enumerate(parts):
        if k % 2 and k < len(parts) - 1 or (k % 2 and len(parts) % 2):
            out.append("<code>" + html.escape(part) + "</code>")
            continue
        t = html.escape(("`" if k % 2 else "") + part)
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", t)
        out.append(t)
    return "".join(out)


def _cells(line):
    """The cells of a line of a table: divided at every `|` that is not inside a piece of code, that is, with an even number
    of backticks after it. Counted in one pass from the end of the line. (The pattern that asked every `|` what follows it
    read the rest of the line once for each bar.)"""
    line = line.strip().strip("|")
    out, end, ticks = [], len(line), 0
    for i in range(len(line) - 1, -1, -1):
        if line[i] == "`":
            ticks += 1
        elif line[i] == "|" and not ticks % 2:
            out.append(line[i + 1:end])
            end = i
    return [c.strip() for c in reversed(out + [line[:end]])]


def _divides(line):
    """Is this the line between the head of a table and its rows: bars, colons, dashes and spaces, with a dash among them?
    (As one pattern, `[\\s:|-]*-[\\s:|-]*`, a line of dashes that ended in a letter was read once for every dash in it.)"""
    return "-" in line and not re.search(r"[^\s:|-]", line)


def markdown(text):
    """A small markdown -> HTML converter for what the agents write (their closing account, notes): headings, paragraphs, lists (two levels),
    tables, fenced code, quotes, rules. What it does not know stays readable text."""
    lines, out, i = text.replace("\r", "").split("\n"), [], 0

    def is_item(s):
        return re.match(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$", s)

    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("```"):
                j += 1
            out.append("<pre><code>" + html.escape("\n".join(lines[i + 1:j])) + "</code></pre>")
            i = j + 1
        elif re.match(r"^#{1,6}\s", line):
            n = len(line) - len(line.lstrip("#"))
            out.append(f"<h{min(4, n + 1)}>{inline(line[n:].strip())}</h{min(4, n + 1)}>")
            i += 1
        elif re.match(r"^\s*([-*_])\s*(\1\s*){2,}$", line):
            out.append("<hr>")
            i += 1
        elif line.lstrip().startswith("|") and i + 1 < len(lines) and _divides(lines[i + 1]):
            rows, j = [_cells(line)], i + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                rows.append(_cells(lines[j]))
                j += 1
            out.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in rows[0]) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows[1:]) + "</table>")
            i = j
        elif is_item(line):
            base, stack = len(is_item(line).group(1)), []
            while i < len(lines) and (is_item(lines[i]) or (lines[i].strip() and lines[i].startswith(" ") and stack)):
                m = is_item(lines[i])
                if not m:                                                # a continuation line of the item above
                    out.append(" " + inline(lines[i].strip()))
                    i += 1
                    continue
                depth = 1 if len(m.group(1)) <= base + 1 else 2
                tag = "ol" if m.group(2)[0].isdigit() else "ul"
                while len(stack) > depth:
                    out.append("</li></" + stack.pop() + ">")
                if len(stack) == depth:
                    out.append("</li>")
                while len(stack) < depth:
                    out.append("<" + tag + ">")
                    stack.append(tag)
                out.append("<li>" + inline(m.group(3)))
                i += 1
            while stack:
                out.append("</li></" + stack.pop() + ">")
        elif line.lstrip().startswith(">"):
            j, quote = i, []
            while j < len(lines) and lines[j].lstrip().startswith(">"):
                quote.append(lines[j].lstrip()[1:].strip())
                j += 1
            out.append("<blockquote><p>" + inline(" ".join(quote)) + "</p></blockquote>")
            i = j
        elif not line.strip():
            i += 1
        else:
            j, para = i, []
            while j < len(lines) and lines[j].strip() and not (lines[j].strip().startswith("```") or re.match(r"^#{1,6}\s", lines[j]) or is_item(lines[j])
                                                             or lines[j].lstrip().startswith(("|", ">")) or re.match(r"^\s*([-*_])\s*(\1\s*){2,}$", lines[j])):
                para.append(lines[j].strip())
                j += 1
            if j == i:                                                   # a line that starts like a table or quote but is none
                para, j = [line.strip()], i + 1
            out.append("<p>" + inline(" ".join(para)) + "</p>")
            i = j
    return "\n".join(out)


def atoms(path, names=BACKBONE, first_chain=True):
    """-> [(residue number, atom name, residue name, xyz)] of a PDB file, read by the scorer's own reader (scoring/pdbio.py),
    so that a page draws the structure its score is about: the first MODEL of the file; of a model what a score takes of it
    (the residues of its first chain that have no insertion code, each atom once: its first line); first_chain=False: every
    chain, as a reference is read. A reader of its own stood here, and read otherwise: it passed over every line whose
    column 17 held anything but a blank or an A. Some programs write the name of an atom a column early, and the name of
    its residue then begins in that column: of 108 kept versions of published sessions a page drew the alanines, arginines,
    asparagines and aspartates alone, and laid that piece over the reference. An atom that a file names twice was drawn twice.
    A file the scorer does not read (more atoms in one residue than any protein has) has nothing that was scored, and
    nothing of it is drawn. A model is read here from the copy the scorer was given, not from the version the session
    wrote (numbered): a byte that is no text is replaced in that copy, so a version that holds one is scored, and drawn.
    An atom without a place that a page can write is left out: a coordinate that is no finite number (`nan` is a number
    to float(): models of two published runs hold such atoms), or one beyond what the columns of the file hold written
    out (FARTHEST, _columns: `1.0e+200` is a number too). With either the superposition ended `dfb replay` for every
    page of the run."""
    from .scoring import pdbio
    try:
        residues = pdbio.read_pdb(path, model=first_chain)
    except ValueError:
        return []
    return [(r["resnum"], name, r["resname"], tuple(float(c) for c in xyz)) for r in residues for name, _, xyz, _ in r["atoms"]
            if name in names and all(abs(c) < FARTHEST and _columns(c) for c in xyz)]


def _columns(c):
    """A coordinate as the eight columns of a PDB line hold it: with three decimals, or with as many as the columns leave
    (`-1644.05`, `91158.77`, `98673710`); None for a number that they do not hold written out. The page's script and the
    3D library read a line by its columns. Written with three decimals whatever its size, a coordinate of -1000 or less,
    or of 10000 or more, took nine columns or more and moved everything behind it: the script read `0  12.50` where the
    next coordinate stood, which is no number to it, and the library read a zero there. Of the kept versions of the
    published sessions 26 hold such atoms (24,187 of them, in 15 sessions); in 7 of these versions 7,199 atoms were read
    as no number or at another place, up to 4,953 of the 7,080 that a page draws of one version. The script writes the
    places it has laid over the reference in the same way (`col` in JS: it wrote three decimals too, also for an atom
    that lay within the columns before it was moved), and leaves out an atom that it has moved to where the columns do
    not hold the number."""
    for decimals in (3, 2, 1, 0):
        text = "%.*f" % (decimals, c)
        if len(text) <= 8:
            return text.rjust(8)
    return None


def backbone_pdb(rows):
    """The atoms (as atoms() gives them) as lines of a PDB file, each field in its columns, for the page's script and the 3D
    library: the coordinates as the columns hold them (_columns), the number of an atom as a file of 100,000 atoms and
    more has it (the scorer's writer does the same), and a residue's name as it is only where it is plain text: the
    name is whatever a session wrote there, and a character that counts as two in the page's script moved the columns too."""
    name = lambda r: r if r.isascii() and r.isprintable() else "UNK"
    return "".join("ATOM  %5d  %-3s %3s A%4d    %s%s%s  1.00  0.00\n" % ((i + 1) % 100000, a, name(r), n, *map(_columns, xyz)) for i, (n, a, r, xyz) in enumerate(rows))


def superpose(model_ca, ref_ca, d0=4.0, rounds=12):
    """Rotation R and shift t that lay the model on the reference (x' = R x + t), from the CA atoms with the same residue
    number, weighted so that the part that fits decides (weights 1 / (1 + (d / d0)^2), repeated). -> (R 3x3, t 3, pairs)."""
    common = sorted(set(model_ca) & set(ref_ca))
    if len(common) < 4:
        return np.eye(3), np.zeros(3), len(common)
    X, Y = np.array([model_ca[k] for k in common]), np.array([ref_ca[k] for k in common])
    w = np.ones(len(common))
    R, t = np.eye(3), np.zeros(3)
    for _ in range(rounds):
        cx, cy = (w[:, None] * X).sum(0) / w.sum(), (w[:, None] * Y).sum(0) / w.sum()
        H = ((X - cx) * w[:, None]).T @ (Y - cy)
        U, _, Vt = np.linalg.svd(H)
        D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        t = cy - R @ cx
        d = np.linalg.norm((X @ R.T + t) - Y, axis=1)
        w = 1.0 / (1.0 + (d / d0) ** 2)
    return R, t, len(common)


def read(path, limit=40000):
    """The beginning of a text file of a trace: `limit` characters (None: all of it); "" if it cannot be read. Only so much
    is read: a trace keeps notes of up to 20 MB, and every version of them."""
    try:
        with open(path, errors="replace") as f:
            return f.read(-1 if limit is None else limit)
    except OSError:
        return ""


def _named(v):
    """Does this record (of versions.jsonl, or of the watch's index of the versions) name its model as the examiner names
    it: by the name of a file in the trace's directory of versions (`vNNN.pdb`), not by a path? A page reads the model
    under that name there, and where the run kept no copy of it for the scorer, makes one under the same name in its
    scratch directory (numbered, versions_of). Of a record written by other means that named its model by a path, that
    copy was written where the path led: beside the model, which may lie in a run (nothing is written into a run), or
    nowhere, and that ended `dfb replay` for every page of the run.
    The same for a record of the watch's index of the notes (files/index.jsonl), whose file a page reads under its name
    in the trace's directory of files: named by a path, the page held the text of the file the path led to, which is
    no part of the trace (any file the account that builds the pages can read)."""
    return isinstance(v.get("file"), str) and os.path.basename(v["file"]) == v["file"]


def usable(v, trace=None):
    """Is this record of versions.jsonl one that a page can draw: it names its file (_named), and its minute and scores are
    numbers? trace: and the model it names is there, in that trace (the version, or the file the run kept beside it).
    The file is the examiner's. One record of another kind, written by other means, ended `dfb replay` for every page of
    the run (`dfb curve` leaves such a record out too), and so did one that named a model which was not there."""
    return _named(v) and _number(v.get("minute")) and _number(v.get("gdt_ts")) and isinstance(v.get("units"), dict) \
        and all(_number(g) for g in v["units"].values()) \
        and (trace is None or any(os.path.isfile(os.path.join(trace, "models", n)) for n in (v["file"], v["file"][:-4] + ".scored")))


def versions_of(trace, rec, scratch):
    """The score of every version of a session's model: what the run recorded (versions.jsonl; its records that are usable),
    else scored here with the files in `scratch`. -> [{"file", "t", "minute", "units": {unit: GDT_TS}, "gdt_ts"}]; [] if it
    cannot be known."""
    recorded = os.path.join(trace, "versions.jsonl")
    if os.path.exists(recorded):
        return [v for v in records(recorded) if usable(v, trace)]
    index = os.path.join(trace, "models", "index.jsonl")
    if not os.path.exists(index) or not all(os.path.isfile(u["reference_path"]) for u in rec["units"]):
        return []
    from . import run as R
    rows = []
    for v in records(index):
        # (the examiner's watch writes the file and the time of every version it keeps, and keeps the file: a record of another
        # kind is not its own, and ended the pages of the run like one of versions.jsonl)
        if not (_named(v) and _number(v.get("t")) and os.path.isfile(os.path.join(trace, "models", v["file"]))):
            continue
        s = R.score(os.path.join(trace, "models", v["file"]), rec, os.path.join(scratch, v["file"][:-4] + ".scored"))
        units = {u: float(x["GDT_TS"]) for u, x in s.items()}
        rows.append(dict(file=v["file"], t=v["t"], minute=round(v["t"] / 60, 1), units=units, gdt_ts=round(sum(units.values()) / max(1, len(units)), 2)))
    return rows


def numbered(trace, file, rec, scratch):
    """A version of the model as the scorer was given it: the copy the run kept beside the version, else one made the same
    way in `scratch` (run.renumber: the target's own numbering, no residue beyond the sequence, and every byte that is no
    text replaced). Never the version itself, also where the agent's numbering is the target's: the copy is not the
    version then either. Of a version with one byte of another encoding in a remark, which its run had scored, a page
    that read the version itself drew nothing (the scorer's reader takes no such byte), and it drew a residue numbered
    beyond the sequence, which no score had seen. The copy was not there for a session under way, whose versions are
    scored here, and for a trace kept without the copies."""
    kept = os.path.join(trace, "models", file[:-4] + ".scored")
    if os.path.isfile(kept):
        return kept
    from . import run as R
    return R.renumber(os.path.join(trace, "models", file), rec["numbering"], os.path.join(scratch, file[:-4] + ".scored"))


def session_data(trace, workdir, rec, scratch=None):
    """Everything one page needs. -> dict (JSON-serialisable) or None when the session wrote no model."""
    scratch = scratch or tempfile.mkdtemp(prefix="dfb_replay_")
    versions = versions_of(trace, rec, scratch)
    if not versions:
        return None
    refs = {}
    for unit in rec["units"]:
        u, p = unit["unit"], unit["reference_path"]
        if os.path.isfile(p):
            rows = atoms(p, first_chain=False)
            refs[u] = dict(pdb=backbone_pdb(rows), ca={n: xyz for n, a, r, xyz in rows if a == "CA"})
    out_versions, drawn = [], []
    for v in versions:
        rows = atoms(numbered(trace, v["file"], rec, scratch))
        ca = {n: xyz for n, a, r, xyz in rows if a == "CA"}
        fit = {}
        for u, ref in refs.items():
            R, t, n = superpose(ca, ref["ca"])
            fit[u] = [[round(float(x), 5) for x in row] for row in R] + [[round(float(x), 3) for x in t]]
        out_versions.append(dict(minute=v["minute"], gdt=v["gdt_ts"], units=v["units"], pdb=backbone_pdb(rows), fit=fit, residues=len(ca)))
        # The CA atoms as the page writes them (backbone_pdb: the digits the columns hold). They were read back from that text
        # by its columns, which a coordinate of -1000 or less overflowed: a model of a published session ended `dfb replay` for its run.
        drawn.append({n: tuple(float(_columns(x)) for x in xyz) for n, xyz in ca.items()})
    for k, v in enumerate(out_versions):                                             # how far the chain moved since the version before
        v["moved"] = None
        if k:
            a_, b_ = drawn[k - 1], drawn[k]
            common = sorted(set(a_) & set(b_))
            if len(common) >= 4:
                R, t, _ = superpose({i: a_[i] for i in common}, {i: b_[i] for i in common}, d0=2.0)
                d = np.linalg.norm(np.array([a_[i] for i in common]) @ R.T + t - np.array([b_[i] for i in common]), axis=1)
                far, runs = [i for i, x in zip(common, d) if x > 2], []                 # the stretches that moved: residues over 2 A, gaps of up to 2 closed
                for i in far:
                    if runs and i - runs[-1][1] <= 3:
                        runs[-1][1] = i
                    else:
                        runs.append([i, i])
                v["moved"] = dict(residues=len(common), over_2A=len(far), over_8A=int((d > 8).sum()), new=len(set(b_) - set(a_)),
                                  where=[f"{a}-{b}" if b > a else str(a) for a, b in runs][:12], more=max(0, len(runs) - 12))
    home = os.path.expanduser("~")

    def clean(text):                                                                 # no path of this machine in a page: the session's directory is ".",
        text = _without(_without(text, OWN, "{PRIVATE}"), WORKSPACE, ".")            # the program's own directory "<private>",
        text = text.replace(C.ROOT, "<benchmark>").replace(home, "~")                 # the repository "<benchmark>", the home directory "~"
        text = text.replace(re.sub(r"[/_.]", "-", C.ROOT), "-benchmark").replace(re.sub(r"[/_.]", "-", home), "-home")    # and their names as agent programs write them into directory names
        # And nothing of the machine the session ran on, which need not be this one (TAKEN_OUT). The program's own directory
        # stands as {PRIVATE} meanwhile, the form a home directory is not looked for behind: `<private>/home/...` stays what it is.
        return taken_out(text).replace("{PRIVATE}", "<private>")

    # The records of the session, and from them its steps in the agent's own words where it gave them: agent programs let the
    # model state the aim of a command with the command itself (Claude Code: `description`), and some models say a sentence
    # before they act. Nothing in the task text asks for it. A step without such words is shown by its command.
    events, steps = [], []
    for e in records(os.path.join(trace, "events.jsonl")):
        if not isinstance(e.get("kind"), str) or not _number(e.get("t")):     # (the examiner writes both into every record it keeps: one without them is not its own)
            continue
        m = round(e["t"] / 60, 1)
        if e["kind"] == "tool":
            raw = e.get("input")                                                     # a text, as the readers give it; a parser of one's own may give the object
            try:
                d = raw if isinstance(raw, dict) else json.loads(raw or "{}")
            except (ValueError, TypeError, RecursionError):                          # (the last: lists inside lists, thousands deep, in what a tool was given)
                d = {}
            d = d if isinstance(d, dict) else {}
            name = clean(str(e.get("name") or "")[:200])                             # the tool's name, whatever JSON the program's record held there
            aim = clean(next((str(d[k]).strip() for k in ("description", "justification", "explanation", "reason") if isinstance(d.get(k), str) and d[k].strip()), "")[:MOST])
            cmd = d.get("command") or d.get("cmd") or ""
            cmd = " ".join(map(str, cmd)) if isinstance(cmd, list) else str(cmd)
            path = str(d.get("file_path") or d.get("path") or "")
            if not cmd and path:                                                     # a file written, changed or read
                cmd = path + ("\n" + str(d.get("content") or d.get("new_string") or "")[:1000] if d.get("content") or d.get("new_string") else "")
            cmd = clean(str(cmd or e.get("input") or "")[:MOST])
            events.append(dict(m=m, k="tool", n=name, a=aim[:400], x=cmd[:1500]))
            first = cmd.strip().split("\n")[0]
            steps.append(dict(m=m, k="aim" if aim else "cmd", x=aim[:400] or name + ": " + first[:140] + (" ..." if len(first) > 140 else "")))
        elif e["kind"] in ("say", "result") or (e["kind"] == "think" and (e.get("text") or e.get("seconds"))):
            text = e.get("text") or (f"(reasoned for {e.get('seconds')} seconds)" if e["kind"] == "think" else "")
            text = str(text)[:MOST]
            events.append(dict(m=m, k=e["kind"], n="", x=clean(text)[:6000 if e["kind"] in ("say", "think") else 1200]))
            if e["kind"] == "say" and text.strip():
                steps.append(dict(m=m, k="say", x=clean(text.strip())[:1500]))
    files = {}
    for f in records(os.path.join(trace, "files", "index.jsonl")):
        if isinstance(f.get("name"), str) and _named(f) and _number(f.get("t")):     # (the examiner's watch writes all three: as above; the file by its name, as a model: _named)
            files.setdefault(f["name"], []).append(dict(m=round(f["t"] / 60, 1), file=f["file"]))
    # Text files the session kept of its own accord (the task asks for none): each as it ended, and the one it rewrote most
    # often also as it stood at each version of the model, with what changed in it. Of the versions of that file a page shows
    # only those that stand beside a version of the model, and so only they are read and put into it (with the version before
    # each, for what changed), NOTES characters of them at most: the watch keeps a version whenever the file changes, and with
    # every one of them in it a page took half an hour and a gigabyte. The others stand in the list with their minute alone.
    kept = sorted((n for n in files if n != "model.pdb"), key=lambda n: -len(files[n]))[:6]
    follow = kept[0] if kept and len(files[kept[0]]) > 1 else ""
    written = files.get(follow, [])
    for v in out_versions:
        v["plan"] = max((k for k, x in enumerate(written) if x["m"] <= v["minute"] + 0.05), default=-1)
    notes = lambda k: clean(read(os.path.join(trace, "files", written[k]["file"]), 200000)) if k >= 0 else ""      # (notes name the session's directories too)
    nonblank = lambda text: [t for t in text.split("\n") if t.strip()]
    shown, plans, spent, left = {v["plan"] for v in out_versions}, [], [0], NOTES
    for k, x in enumerate(written):
        plans.append(dict(m=x["m"], html="", added=[], removed=[]))
        if k in shown and left > 0:
            text, last = notes(k), notes(k - 1)
            added, removed = _changed(nonblank(last), nonblank(text), spent)
            plans[-1].update(html=markdown(text), added=[t.strip()[:400] for t in added][:40] if last else [], removed=[t.strip()[:400] for t in removed][:40] if last else [])
            left -= len(text)
        elif k in shown:
            plans[-1]["html"] = (f"<p class='hint'>This version of {html.escape(follow)} is not on the page: a page holds {NOTES:,} characters of the versions of the "
                                 "notes at most, and the versions before it took them.</p>")
    texts = {name: clean(read(os.path.join(trace, "files", files[name][-1]["file"]))) for name in kept}
    texts = {n: markdown(t) for n, t in texts.items() if t.strip()}
    try:
        result = json.loads(read(os.path.join(trace, "result.json"), None) or "{}")
    except (ValueError, RecursionError):                                             # the closing record at the moment it is written: the session is still running
        result = {}
    result = result if isinstance(result, dict) else {}
    closing = markdown(clean(str(result.get("final") or "").strip()[:MOST])[:20000])   # what the agent said when it stopped
    said = {k: result.get(k) for k in ("minutes", "turns", "cost_usd", "stop", "harness", "model", "effort")}
    said.update({k: None for k in ("minutes", "turns", "cost_usd") if not _number(said[k])})      # (the turns and the cost are the program's own word: a number, or nothing)
    if not isinstance(said["stop"], str):                                            # (how the session stopped is a word of the examiner's: a list there was no key of the
        said["stop"] = None                                                          # table a page looks the word up in, and ended the pages of the whole run)
    return dict(versions=out_versions, refs={u: r["pdb"] for u, r in refs.items()}, units=[u["unit"] for u in rec["units"]], events=events, plans=plans, follow=follow,
                steps=steps, closing=closing, last=max([e["m"] for e in events] + [v["minute"] for v in out_versions]), running=not result,
                file_versions={k: [x["m"] for x in v] for k, v in files.items()}, texts=texts, result=said)


JS = r"""
const D = JSON.parse(document.getElementById('data').textContent);
function num(x){ return (x === undefined || x === null) ? 0 : x; }
let viewer = null, cur = D.versions.length - 1, unit = D.units[0], showRef = true, timer = null, style = 'cartoon';
function col(v){ for(const d of [3,2,1,0]){ const s = v.toFixed(d); if(s.length <= 8) return s.padStart(8); } return null; }
function applyFit(pdb, fit){ if(!fit) return pdb; const R = fit, t = fit[3];
  return pdb.split('\n').map(l => { if(!l.startsWith('ATOM')) return l;
    const x = +l.substr(30,8), y = +l.substr(38,8), z = +l.substr(46,8);
    const p = [0,1,2].map(i => col(R[i][0]*x + R[i][1]*y + R[i][2]*z + t[i]));
    return p.includes(null) ? null : l.substr(0,30) + p.join('') + l.substr(54); }).filter(l => l !== null).join('\n'); }
function draw(keepView){
  const v = D.versions[cur];
  if(viewer){
    const view = keepView ? viewer.getView() : null;
    viewer.removeAllModels();
    const m = viewer.addModel(applyFit(v.pdb, showRef ? v.fit[unit] : null), 'pdb');
    if(style === 'cartoon') m.setStyle({}, {cartoon: {color: 'spectrum', thickness: 0.35}});
    else m.setStyle({}, {stick: {radius: 0.18, colorscheme: {prop: 'resi', gradient: 'roygb', min: 1, max: v.residues}}});
    if(showRef && D.refs[unit]){ const r = viewer.addModel(D.refs[unit], 'pdb'); r.setStyle({}, {cartoon: {color: '#9a9a9a', opacity: 0.55, thickness: 0.25}}); }
    if(view) viewer.setView(view); else viewer.zoomTo();
    viewer.render();
  }
  document.getElementById('vlabel').textContent = 'Version ' + (cur + 1) + ' of ' + D.versions.length + '  ·  minute ' + v.minute;
  document.getElementById('vscore').textContent = D.units.map(u => u + '  ' + num(v.units[u]).toFixed(1)).join('     ');
  document.getElementById('slider').value = cur;
  chart(); why(); planAt(); events();
}
function chart(){
  const W = 520, H = 214, L = 38, B = 34, T = 24, R = 12, vs = D.versions;
  const tmax = Math.max(1, D.last || 0, ...vs.map(v => v.minute)), X = m => L + (W - L - R) * m / tmax, Y = g => T + (H - T - B) * (1 - g / 100);
  let s = '';
  for(const g of [0,25,50,75,100]) s += `<line x1="${L}" x2="${W-R}" y1="${Y(g)}" y2="${Y(g)}" stroke="#eceef1"/><text x="${L-7}" y="${Y(g)+4}" text-anchor="end">${g}</text>`;
  const step = tmax > 60 ? 20 : tmax > 20 ? 10 : 5;
  for(let m = 0; m <= tmax; m += step) s += `<text x="${X(m)}" y="${H-B+16}" text-anchor="middle">${m}</text>`;
  s += `<text x="${(W+L)/2}" y="${H-2}" text-anchor="middle">minutes since the session began · marks: the agent's steps</text><text x="${L-30}" y="11">GDT_TS</text>`;
  for(const x of (D.steps || [])) s += `<line x1="${X(x.m)}" x2="${X(x.m)}" y1="${H-B}" y2="${H-B+4}" stroke="#aab1bd" stroke-width="1"/>`;
  const cols = ['#2457d6','#c2410c','#15803d','#7e22ce','#be123c'];
  D.units.forEach((u, i) => { const on = u === unit, pts = vs.map(v => X(v.minute) + ',' + Y(num(v.units[u]))).join(' ');
    s += `<polyline points="${pts}" fill="none" stroke="${cols[i % 5]}" stroke-width="${on ? 2.2 : 1.2}" opacity="${on ? 1 : 0.45}" stroke-linejoin="round"/>`;
    vs.forEach((v, k) => s += `<circle cx="${X(v.minute)}" cy="${Y(num(v.units[u]))}" r="${k === cur ? 5.5 : 3}" fill="${k === cur ? '#fff' : cols[i % 5]}" stroke="${cols[i % 5]}" stroke-width="2" opacity="${on ? 1 : 0.45}" style="cursor:pointer" onclick="go(${k})"><title>${u}, version ${k+1}, minute ${v.minute}: ${num(v.units[u]).toFixed(1)}</title></circle>`); });
  s += `<line x1="${X(vs[cur].minute)}" x2="${X(vs[cur].minute)}" y1="${T}" y2="${H-B}" stroke="#98a2b3" stroke-dasharray="3 3"/>`;
  document.getElementById('chart').innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img">${s}</svg>`;
}
function esc(s){ return String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }
function why(){
  const v = D.versions[cur], prev = cur > 0 ? D.versions[cur - 1] : null;
  let d = '';
  if(prev){ d = '<b>Score</b> ' + D.units.map(u => { const x = num(v.units[u]) - num(prev.units[u]); return esc(u) + ' ' + (x >= 0 ? '+' : '') + x.toFixed(1); }).join('   ');
    if(v.moved){ const mv = v.moved;
      d += '<br><b>Model</b> ' + mv.over_2A + ' of ' + mv.residues + ' residues moved more than 2 Å' + (mv.over_8A ? ' (' + mv.over_8A + ' more than 8 Å)' : '') + (mv.new ? ', ' + mv.new + ' new' : '');
      if(mv.where && mv.where.length) d += ': residues ' + mv.where.join(', ') + (mv.more ? ' and ' + mv.more + ' more stretches' : ''); } }
  else d = 'The first model of the session.';
  const a = prev ? prev.minute : -1, st = (D.steps || []).filter(x => x.m > a && x.m <= v.minute + 0.05);
  const own = st.filter(x => x.k !== 'cmd').length;
  document.getElementById('whyhead').textContent = 'Version ' + (cur + 1) + ': what changed, and what the agent did before it';
  document.getElementById('whydelta').innerHTML = (prev ? 'Against version ' + cur + ' (computed, not the agent\'s claim)<br>' : '') + d;
  document.getElementById('why').innerHTML = st.length ? st.map(x => '<div class="step ' + x.k + '"><span class="t">' + x.m + '</span><div>' + esc(x.x) + '</div></div>').join('')
    : '<p class="hint">No step recorded before this version.</p>';
  document.getElementById('whyfrom').textContent = st.length ? st.length + ' steps since ' + (prev ? 'version ' + cur : 'the start') + '; ' + own
    + ' in the agent\'s own words (the aim it gave for a command, or what it said), the others shown by their command. It never saw a score.' : '';
  const box = document.getElementById('why'); box.scrollTop = box.scrollHeight;
}
function planAt(){
  const v = D.versions[cur], k = v.plan, n = D.plans.length;
  const when = document.getElementById('planwhen'), chg = document.getElementById('planchg'), body = document.getElementById('planat');
  if(!when) return;
  const F = D.follow || 'the notes';
  if(k < 0 || !n){ when.textContent = n ? 'When this version of the model was written the session had not written ' + F + ' yet (first written: minute ' + D.plans[0].m + ').' : ''; chg.innerHTML = ''; body.innerHTML = ''; return; }
  const pl = D.plans[k];
  when.textContent = F + ' as it stood at version ' + (cur + 1) + ' of the model: its version ' + (k + 1) + ' of ' + n + ', written at minute ' + pl.m + (n === 1 ? ' (the session wrote it once and did not change it)' : '');
  const li = (xs, c) => xs.map(x => '<div class="' + c + '">' + esc(x) + '</div>').join('');
  chg.innerHTML = (pl.added.length || pl.removed.length) ? '<div class="chgbox"><div class="label">Changed against its version before</div>' + li(pl.added, 'add') + li(pl.removed, 'del') + '</div>' : '';
  body.innerHTML = pl.html;
}
function events(){
  const a = cur > 0 ? D.versions[cur - 1].minute : -1, b = D.versions[cur].minute, withres = document.getElementById('withres').checked;
  const list = D.events.filter(e => e.m > a && e.m <= b + 0.05 && (e.k !== 'result' || withres));
  document.getElementById('evhead').textContent = 'Trace: minute ' + Math.max(0, a).toFixed(1) + ' to ' + b + ' (' + list.length + ' records)';
  const names = {say: '', think: 'reasoning', result: 'returned'};
  document.getElementById('events').innerHTML = list.slice(-200).map(e => { const tag = e.k === 'tool' ? e.n : names[e.k];
    return `<div class="ev ${e.k}" onclick="this.classList.toggle('open')"><span class="t">${e.m}</span><div class="b">${tag ? '<span class="tag">' + esc(tag) + '</span>' : ''}${e.a ? '<span class="aim">' + esc(e.a) + '</span>\n' : ''}${esc(e.x)}</div></div>`; }).join('')
    || '<div class="hint" style="padding:10px 2px">Nothing recorded in this interval.</div>';
}
function go(k){ cur = Math.max(0, Math.min(D.versions.length - 1, k)); draw(true); }
function play(){ if(timer){ clearInterval(timer); timer = null; document.getElementById('play').textContent = 'Play'; return; }
  if(cur === D.versions.length - 1) cur = -1;
  document.getElementById('play').textContent = 'Stop';
  timer = setInterval(() => { if(cur >= D.versions.length - 1){ play(); return; } go(cur + 1); }, 1200); }
function tab(name){ document.querySelectorAll('.tab').forEach(t => t.classList.toggle('on', t.dataset.t === name));
  document.querySelectorAll('.pane').forEach(p => p.classList.toggle('on', p.dataset.t === name)); }
window.addEventListener('load', () => {
  const sel = document.getElementById('unit'); D.units.forEach(u => { const o = document.createElement('option'); o.value = o.textContent = u; sel.appendChild(o); });
  sel.onchange = () => { unit = sel.value; draw(false); };
  document.getElementById('slider').max = D.versions.length - 1;
  document.getElementById('slider').oninput = e => go(+e.target.value);
  document.getElementById('ref').onchange = e => { showRef = e.target.checked; draw(false); };
  document.getElementById('style').onchange = e => { style = e.target.value; draw(true); };
  document.getElementById('withres').onchange = events;
  document.querySelectorAll('.tab').forEach(t => t.onclick = () => tab(t.dataset.t));
  document.addEventListener('keydown', e => { if(e.target.tagName === 'SELECT') return; if(e.key === 'ArrowRight') go(cur + 1); if(e.key === 'ArrowLeft') go(cur - 1); });
  if(typeof $3Dmol === 'undefined') document.getElementById('v3d').innerHTML = '<p style="padding:24px;color:#667085">The 3D library (3Dmol.js) could not be loaded: put 3Dmol-min.js beside this page, or open the page with internet access.</p>';
  else viewer = $3Dmol.createViewer(document.getElementById('v3d'), {backgroundColor: 'white'});
  draw(false);
});
"""


def final_scores(run_dir):
    """{target: {unit: GDT_TS}} of a run's unit lines (units.jsonl; of a unit that stands twice the last line counts): what the
    run scored of what each session left at its end, which is the session's final score (the top of this file)."""
    out = {}
    for x in records(os.path.join(run_dir, "units.jsonl")):
        if isinstance(x.get("target"), str) and isinstance(x.get("unit"), str) and _number(x.get("gdt_ts")):
            out.setdefault(x["target"], {})[x["unit"]] = x["gdt_ts"]
    return out


def final(versions, units, scored):
    """A session's final score beside the versions of its model that were kept. scored: {unit: GDT_TS} of the run's unit lines
    of the target (final_scores); None, or without one of the units, where the run has not scored the session.
    -> (does the run have the score; is it, on every unit, the score of the last kept version; {unit: that version's score})"""
    last = {u: versions[-1]["units"].get(u, 0) for u in units}
    known = scored is not None and all(_number(scored.get(u)) for u in units)
    return known, known and all(abs(scored[u] - last[u]) < 0.005 for u in units), last


def page(target, run_name, sub, data, scored=None):
    """The page of one session. scored: what the run has as the session's score, {unit: GDT_TS} (final_scores); None where
    the run has not scored the session yet."""
    v, r = data["versions"], data["result"]
    # The final score is the run's. A page gave the score of the last kept version under that name: for a session that
    # removed its model at the end, or left a stub of it, the run had 0 and the page a score of 84. Where the two differ
    # both are given, and where the run has none yet the version's is given as what it is.
    known, same, last = final(v, data["units"], scored)
    boxes = []
    for u in data["units"]:
        beside = "" if same or not known else f"last kept version {last[u]:.1f} &nbsp;·&nbsp; "
        boxes.append(f"<div class='score'><div class='u'>{html.escape(u)}</div><div class='v'>{(last[u] if same or not known else scored[u]):.1f}"
                     f"<small>GDT_TS, {'final' if known else 'last kept version'}</small></div>"
                     f"<div class='d'>{beside}first {v[0]['units'].get(u, 0):.1f} &nbsp;·&nbsp; best {max(x['units'].get(u, 0) for x in v):.1f}</div></div>")
    scores = "".join(boxes)
    said = "" if same else "<div class='note' style='margin:-4px 0 14px'>" + (
        "Final: the score the run has for this session, of what it left at its end. It is not the score of the last version shown here: a version is kept of model.pdb "
        "while it is a regular file of at most 20 MB with at least 20 atom records, and what a session leaves at its end need not be one (a model that was removed, made "
        "a link, cut short or grown too large)." if known else
        "The run has no score of this session yet: the scores are those of the versions of the model that were kept so far.") + "</div>"
    chips = "".join(f"<span class='chip'>{html.escape(str(x))}</span>" for x in (
        r.get("harness"), r.get("model"), f"effort {r.get('effort')}" if r.get("effort") else None, f"{r.get('minutes')} min" if r.get("minutes") else None,
        f"{r.get('turns')} turns" if r.get("turns") else None, f"${r.get('cost_usd'):.2f}" if r.get("cost_usd") else None,
        f"{len(v)} versions", {"ended": "stopped by itself", "time limit": "stopped at the time limit"}.get(r.get("stop"), r.get("stop")),
        "session still running" if data.get("running") else None) if x)
    order = list(data["texts"])                                                            # the text files the session kept of its own accord
    follow = data.get("follow") or ""
    tabs, panes, first = "", "", True
    if data.get("closing"):
        tabs += "<div class='tab on' data-t='closing'>The agent's closing account</div>"
        panes += ("<div class='pane on' data-t='closing'><div class='doc'><div class='when'>What the agent said when it stopped, in its own words. "
                  f"It had seen no score.</div>{data['closing']}</div></div>")
        first = False
    if data["plans"]:
        tabs += f"<div class='tab{' on' if first else ''}' data-t='planat'>{html.escape(follow)} at this version</div>"
        panes += f"<div class='pane{' on' if first else ''}' data-t='planat'><div class='doc'><div class='when' id='planwhen'></div><div id='planchg'></div><div id='planat'></div></div></div>"
        first = False
    for n in order:
        tabs += f"<div class='tab{' on' if first else ''}' data-t='{html.escape(n)}'>{html.escape(n)} (final)</div>"
        panes += (f"<div class='pane{' on' if first else ''}' data-t='{html.escape(n)}'><div class='doc'>"
                  + (f"<div class='when'>written at minute {', '.join(str(m) for m in data['file_versions'][n])}</div>" if data["file_versions"].get(n) else "")
                  + f"{data['texts'][n]}</div></div>")
        first = False
    # The data stand in a script element: no text of a session may end that element (`</`) or open a comment in it (`<!--`:
    # behind one, a `<script` in the same text keeps a browser from seeing the element's end, and the page shows nothing).
    # (Made here: Python 3.11 takes no backslash inside the braces of an f-string.)
    inside = json.dumps(data).replace("</", "<\\/").replace("<!--", "<\\u0021--")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(target)} · {html.escape(run_name)}</title><style>{CSS}</style>
<script src="3Dmol-min.js"></script><script>if(typeof $3Dmol==='undefined')document.write('<script src="https://3Dmol.org/build/3Dmol-min.js"><\\/script>')</script></head>
<body><div class="wrap"><a class="back" href="index.html">&larr; all targets of this run</a>
<h1>{html.escape(target)}<span class="run">{html.escape(run_name)}</span></h1><div class="sub">{html.escape(sub)}</div><div class="chips">{chips}</div>
<div class="scores">{scores}</div>{said}
<div class="grid"><div class="card">
<div class="vhead"><span id="vlabel"></span><span id="vscore"></span></div>
<div id="v3d"></div>
<div class="bar"><button id="play" onclick="play()">Play</button><input type="range" id="slider" min="0" max="0" value="0" aria-label="version"></div>
<div class="bar"><label><input type="checkbox" id="ref" checked> experimental structure laid over the model, unit</label><select id="unit" aria-label="evaluation unit"></select>
<label>drawn as <select id="style"><option value="cartoon">cartoon</option><option value="stick">backbone sticks</option></select></label></div>
<div class="note">Model: first residue<span class="legend"></span>last residue. Experimental structure:<span class="grey"></span>(shown to the reader only; the agent never saw it or a score).<br>
<span class="hint">Drag to turn · wheel to zoom · right-drag or ctrl-drag to move · arrow keys step through the versions</span></div>
</div><div style="display:grid;gap:16px">
<div class="card"><div class="label">Score of every version</div><div id="chart"></div></div>
<div class="card"><div class="label" id="whyhead"></div><div class="d" id="whydelta" style="font-size:12.5px;line-height:1.6;color:#3d4654;font-variant-numeric:tabular-nums"></div>
<div class="steps" id="why"></div><div class="hint" id="whyfrom" style="margin-top:6px"></div></div>
</div></div>
<div class="card" style="margin-top:16px"><div style="display:flex;justify-content:space-between;align-items:baseline;gap:10px"><div class="label" id="evhead" style="margin:0"></div>
<label><input type="checkbox" id="withres"> with what commands returned</label></div><div class="evs" id="events"></div><div class="hint" style="margin-top:6px">Click a record to open it in full.</div></div>
<div class="tabs">{tabs}</div>{panes}
</div><script type="application/json" id="data">{inside}</script><script>{JS}</script></body></html>"""


def has_models(trace):
    """Does a trace hold the versions of its session's model? A copy made by `dfb publish` holds their scores alone."""
    try:
        return any(x.endswith(".pdb") for x in os.listdir(os.path.join(trace, "models")))
    except OSError:
        return False


def build(run, n=None, out=None, runs_dir=None, say=None):
    """Build the pages of one run. run: its name in the runs directory, or its directory. n: at most so many session
    pages. out: where the pages go (default: <replays>/<name of the run>). say: is given what there is to tell beside the
    pages (the command prints it). -> (the directory of the pages, session pages built)."""
    if np is None:
        raise SystemExit("dfb replay needs numpy in this Python (the scorer needs it too; `dfb doctor`)")
    run_dir = run if os.path.isdir(run) else os.path.join(runs_dir or C.RUNS, run)
    if not os.path.isfile(os.path.join(run_dir, "targets.json")):
        raise SystemExit(f"no run at {run_dir}: a run's directory holds targets.json (give the name of a run in {runs_dir or C.RUNS}, or a run's directory)")

    def record(part):
        """A record of the run itself. One that is half written, too deep to read or of another kind is said in a sentence,
        as `dfb show` says it, and before anything is written: read as it came, each ended the command with a Python error."""
        try:
            with open(os.path.join(run_dir, part)) as f:
                x = json.load(f)
        except (OSError, ValueError, RecursionError) as ex:
            raise SystemExit(f"{run_dir}: {part} cannot be read ({type(ex).__name__})")
        if not isinstance(x, dict):
            raise SystemExit(f"{run_dir}: {part} is not a record")
        return x

    where = record("targets.json")
    info = record("run.json") if os.path.exists(os.path.join(run_dir, "run.json")) else {}
    # What the pages take from run.json as what it is. The dataset is opened by its name: a value there that is no text (a
    # record written by other means) ended the command with a Python error, after the directory of the pages was made;
    # it is said in a sentence, and the dataset is opened before anything is written. The evaluators are shown where
    # they are a list of names: a number or `null` there ended the command at its last step, a text was shown letter by letter.
    named = info.get("dataset") or info.get("target_set")
    if named and not isinstance(named, str):
        raise SystemExit(f"{run_dir}: run.json names no dataset (its `dataset` or `target_set` is no text)")
    evaluators = info.get("evaluators")
    evaluators = evaluators if isinstance(evaluators, list) and all(isinstance(e, str) for e in evaluators) else None
    recs = {r["target"]: r for r in datasets.load(named or C.DATASET)}
    name = os.path.basename(os.path.normpath(run_dir))
    out = out or os.path.join(C.REPLAYS, name)
    os.makedirs(out, exist_ok=True)
    # The library, beside the pages, so that they work without internet access: the bundle and the notices it came with
    # (everything in vendor/3dmol). Pages are passed on, and with them this copy of the library: its licence asks that
    # the notices go with every copy, and the bundle itself holds none, only the name of the file beside it.
    library = os.path.join(C.ROOT, "vendor", "3dmol")
    for part in sorted(os.listdir(library)) if os.path.isdir(library) else []:
        if os.path.isfile(os.path.join(library, part)) and not os.path.exists(os.path.join(out, part)):
            shutil.copy(os.path.join(library, part), out)
    finals = final_scores(run_dir)                                              # what the run has as the score of each session
    rows, pages, copied, left_out = [], 0, 0, []
    scratch = tempfile.mkdtemp(prefix="dfb_replay_")                           # what the run did not record is worked out here, never in the run
    try:
        for d, target in sorted(where.items()):
            if not (d.startswith("t") and isinstance(target, str) and target in recs):      # (a target is a name: a list there is no key of the dataset's records)
                continue
            rec = recs[target]
            trace, wd = os.path.join(run_dir, "sessions", d + ".trace"), os.path.join(run_dir, "sessions", d)
            scores = os.path.join(trace, "versions.jsonl")
            if os.path.isfile(scores) and os.path.getsize(scores) and not has_models(trace):      # the scores of the versions and no model to draw: a copy
                rows.append((target, rec["length"], None, None, None, None, None, "the models are not here (a copy of the scores: replay needs the run itself)"))
                copied += 1
                continue
            data = session_data(trace, wd, rec, scratch) if os.path.isdir(trace) and not (n and pages >= n) else None
            if os.path.isdir(trace) and not (n and pages >= n) and os.path.isfile(scores):      # records that a page cannot draw (usable): left out, and said
                bad = sum(1 for v in records(scores) if not usable(v, trace))
                left_out += [f"{target} ({bad})"] if bad else []
            if not data:                                                         # no model (or no page asked for): the target is named all the same
                rows.append((target, rec["length"], None, None, None, None, None, "no session yet" if not os.path.isdir(trace) else "not built (--n)" if n and pages >= n else "no model"))
                continue
            with open(os.path.join(out, target + ".html"), "w") as f:
                f.write(page(target, name, f"{rec['length']} residues · structure released {rec['release_date']} · {len(rec['units'])} evaluation "
                             f"unit{'s' if len(rec['units']) > 1 else ''}", data, finals.get(target)))
            v = data["versions"]
            # The final score of the index is the run's too (page()): the mean over the target's units of what its unit lines have.
            known, same, _ = final(v, data["units"], finals.get(target))
            score = v[-1]["gdt"] if same or not known else round(sum(finals[target][u] for u in data["units"]) / max(1, len(data["units"])), 2)
            rows.append((target, rec["length"], len(v), v[0]["gdt"], max(x["gdt"] for x in v), score, data["result"].get("minutes"),
                         "" if same else f"the last kept version has {v[-1]['gdt']:.1f}" if known else "of the last kept version: the run has no score of this session yet"))
            pages += 1
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    if copied and say:
        say(f"{name}: {copied} session(s) with the scores of their versions and without the models (a copy made by `dfb publish`): replay needs the run itself")
    odd = f"Records of versions.jsonl left out because they name no model that is there, or a minute or a score in them is no number: {', '.join(left_out)}" if left_out else ""
    if odd and say:
        say(f"{name}: {odd}")
    beside = lambda note: f" <span class='hint'>{html.escape(note)}</span>" if note else ""      # (of a session with a page: where its final score is not its last version's)
    body = "".join(f"<tr><td><a href='{html.escape(t)}.html'>{html.escape(t)}</a></td><td class='n'>{L}</td><td class='n'>{k}</td><td class='n'>{a:.1f}</td><td class='n'>{b:.1f}</td>"
                   f"<td><span class='meter' style='width:{max(2, c * 1.4):.0f}px'></span><b>{c:.1f}</b>{beside(note)}</td><td class='n'>{m or ''}</td></tr>" if k is not None else
                   f"<tr><td>{html.escape(t)}</td><td class='n'>{L}</td><td class='n'></td><td class='n'></td><td class='n'></td><td>{html.escape(note)}</td><td class='n'></td></tr>"
                   for t, L, k, a, b, c, m, note in rows)
    setting = info.get("setting") or (("open-book" if info.get("databases") else "closed-book") if "databases" in info else None)
    chips = "".join(f"<span class='chip'>{html.escape(str(x))}</span>" for x in (info.get("harness"), info.get("model"), setting,
                    ("evaluator " + (", ".join(evaluators) or "none")) if evaluators is not None else None, taken_out(str(info.get("note") or ""))) if x)
    with open(os.path.join(out, "index.html"), "w") as f:
        f.write(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>{html.escape(name)}</title>"
                f"<style>{CSS}</style></head><body><div class='wrap' style='max-width:980px'><h1>Replays<span class='run'>{html.escape(name)}</span></h1>"
                f"<div class='chips'>{chips}</div><div class='sub'>One page per session: the model in 3D, version by version, with its score and the agent's reasons. "
                f"Scores are GDT_TS, the mean over a target's evaluation units.</div>"
                f"<table class='runs'><tr><th>target</th><th class='n'>residues</th><th class='n'>versions</th><th class='n'>first version</th><th class='n'>best version</th>"
                f"<th>final</th><th class='n'>minutes</th></tr>{body}</table>" + (f"<div class='note'>{html.escape(odd)}</div>" if odd else "") + "</div></body></html>")
    return out, pages


def command(a):
    out, pages = build(a.run, a.n, a.out, a.runs_dir, print)
    print(f"{pages} session pages: {os.path.join(out, 'index.html')}")


def register(sub):
    p = sub.add_parser("replay", help="pages that replay the sessions of a run in 3D, version by version, with their scores", description=__doc__,
                       formatter_class=__import__("argparse").RawDescriptionHelpFormatter)
    p.add_argument("run", help="the name of a run in the runs directory, or the directory of a run")
    p.add_argument("--n", type=int, default=None, help="at most this many session pages (default: every session that wrote a model)")
    p.add_argument("--out", default=None, help=f"where the pages are written (default: {C.REPLAYS}/RUN)")
    p.add_argument("-o", "--runs-dir", default=None, help=f"where runs are (default: {C.RUNS})")
    p.set_defaults(function=command)
