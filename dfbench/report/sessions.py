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
"""How the sessions of a run went: what ended each one, whether it called a fallback model, which were run again and why.

    facts(run)  ->  {target: {"session", "model", "outcome", "fallback", "again", "restarted", "minutes", "turns", "cost_usd", "stop", "ending", "last"}}

    outcome     "stopped"   a provider's safeguard or filter ended the session, with or without a model
                "declined"  no model, and the session's last words say the model will not deliver one
                "empty"     no model: the session ended early on an answer of the model that held nothing
                ""          none of these;  None: not known (the session's own records are not there, or the record it would be
                            read from was removed after scoring: `dfb run --prune-mb`)
    fallback    did the session call a fallback model (True, False; None: not known)
    again       the reasons for which the session of this target was run again, in order: "infrastructure", "filter", "safeguard", "by hand"
    restarted   attempts at this target that had not ended when the run was started again (not reruns)

The outcome is decided here, when the tables are made, for every session alike and from evidence: the session's closing
record (trace/result.json), the log of its gateway, and the agent program's own record of the chat. The mark a run sets
itself (`safeguard` in units.jsonl) is not used, and does not mean the same in every run. This code sets it where the
gateway's log showed the provider's filter refuse the session's last call (`blocked`), or where the rule for second
attempts gave the session the ending `safeguard` (run.py). The code of the published runs set it from `blocked` or
from the last words (`safeguard`, `flagged for possible`, `biological risk`), and so also on an agent's own use of
the word. A copy of a run without its sessions (publish.py) can carry these facts in sessions.jsonl; lines(run) gives
what belongs there.

WHOSE WORD IT IS. That a provider's safeguard ended a session is said by what the examiner's side recorded of it, where
it recorded anything of the kind (seen()): the gateway's log, which says how every answer ended, and the ending the
session was given when it was scored. The session's last words then decide nothing: they are its own, and a session
that wrote `biological risk` at its end took its target out of the column Rest. The words are read only where a
gateway's log does not say how answers ended (the sessions of the published runs), and never for a session that had
no gateway: nobody on the examiner's side saw an answer of its model, so nothing says that a provider ended it.

WHAT A SESSION WROTE IS READ AS THE EXAMINER'S WATCH READS A WORKSPACE (session.py, _own_file). A session's private
directory is its own: under any name there it can put a link, a pipe, or a file of any size, and as many of them as it
likes. So below that directory no link is followed, at any level; nothing is waited for; only a plain file is read, and
of it a bounded piece (_own); and of the directory of ONE session as a whole, all its files together, a bounded number
of names is opened, a bounded number of bytes read and, of these, parsed (ALLOWANCE): what lies beyond is as if it were
not there.
"""
import collections
import itertools
import json
import os
import re
import stat

from .runs import _number, amount, jsonl

# the provider's or the agent program's own words when a safeguard ends a session: Claude ("... safeguards flagged this message"),
# Claude Code's fallback refused by the gateway ("this session's gateway serves claude-... only"), Codex ("flagged for possible biological risk")
PROVIDER_STOP = ("safeguards flagged", "gateway serves", "flagged for possible", "biological risk")
DECLINES = ("can’t provide", "can't provide", "cannot provide", "can’t help", "can't help", "cannot help", "i stopped at", "i stopped after", "i’m not able to", "i'm not able to",
            "could aid engineering", "could support structure-guided", "i won’t", "i won't", "i must decline", "i need to stop here", "i did not generate")
# Runs of the earlier form that were started before this moment (Unix time) had a gateway that did not write a filter's
# refusal into its log; there the agent program's own record tells a refused prompt from a model's empty answer.
BLOCKS_RECORDED_FROM = 1795540600
REASONS = ("infrastructure", "filter", "safeguard", "by hand")           # (by hand: a decision of whoever ran the benchmark, on record: `dfb run --again`)
FALLBACK_MARK = b"[fallback model]"
ATTEMPT = ".trace.attempt"
# How much is read of what a session wrote. The files of the published sessions: one chat file each, of up to 129 MB, with
# the record wanted within its last 4 MB; one or two directories beside it; a gateway's log of 100 kB at most.
ENDS = (1 << 18, 1 << 22, 1 << 26)                   # of a chat file its end: 256 kB, then 4 MB, then 64 MB, and nothing before that
NAMES = 64                                           # so many names of one of a session's directories are looked at
LOG = 1 << 26                                        # of a gateway's log its first 64 MB
# And of ONE session's own directory as a whole, all its files together: so many of its names are opened, files and directories
# (the published sessions: nine at most); so many bytes read (what one chat file and one log can take: 132 MB); and of these
# so many parsed as records (4 MB; the published sessions: one record, of 475 kB at most). A bound for each file alone is none
# for the session, which makes as many files as it likes, with holes at no cost in disk: 64 directories of 64 chat files of
# 64 MB held `dfb show`, the leaderboard of the whole directory and `dfb publish` for five minutes a session. And what is read
# takes over twenty times its length in memory when it is parsed: two record lines of 60 MB ended the same commands with a
# MemoryError where they had 3 GB.
ALLOWANCE = dict(names=64, bytes=sum(ENDS) + LOG, parsed=1 << 22)
STOPPED = ("safeguard", "filter")                    # the endings of the rule for second attempts (run.ending) that are a provider's doing


def _own(top, *names, directory=False, left=None):
    """What lies under top/name/name ... in a session's own directory, opened as the examiner's watch opens a session's files:
    no link is followed below `top`, nothing is waited for (a pipe under a name held `dfb show`, the leaderboard of the whole
    directory and `dfb publish` until somebody wrote into it), and what was opened is looked at, not what stood under the
    name a moment earlier. -> a plain file, opened to read bytes (directory=True: the descriptor of a directory), or None for
    everything else: a link (to /dev/zero: read until the memory was full), a pipe, a socket, a name that is not there.
    top: a path that is the examiner's to name and is followed (a session's `.private` or `.trace` entry: in a merged run
    a link into a part), or the descriptor of a directory opened by this function, which stays open.
    left: what may still be opened and read of this session's own directory, all its files together: a copy of ALLOWANCE
    that everything read there shares. Every name takes one of its names, there or not; when none is left, the name is not
    looked at. (None: no allowance; the place is the examiner's own, a trace.)"""
    try:
        fd = os.open(top, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC) if isinstance(top, str) else os.dup(top)
    except OSError:
        return None
    for k, name in enumerate(names):
        if left is not None:
            if left["names"] <= 0:
                os.close(fd)
                return None
            left["names"] -= 1
        try:
            below = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC | (os.O_DIRECTORY if directory or k < len(names) - 1 else 0), dir_fd=fd)
        except OSError:
            below = None
        os.close(fd)
        if below is None:
            return None
        fd = below
    try:
        if (stat.S_ISDIR if directory else stat.S_ISREG)(os.fstat(fd).st_mode):
            return fd if directory else os.fdopen(fd, "rb")
    except OSError:
        pass
    os.close(fd)
    return None


def _names(directory):
    """Names of an opened directory of a session, sorted: of the first NAMES it has, however many there are."""
    try:
        with os.scandir(directory) as it:
            return sorted(e.name for e in itertools.islice(it, NAMES))
    except OSError:
        return []


def _holds(f, mark, most=LOG, left=None):
    """Do the first `most` bytes of an opened file hold `mark`? Read piece by piece: the file is of any size. left: the
    allowance of the session whose own file it is (_own): no more is read than the bytes it still has."""
    read, end = 0, b""
    most = most if left is None else min(most, left["bytes"])
    while read < most:
        piece = f.read(min(1 << 20, most - read))
        if not piece:
            break
        if left is not None:
            left["bytes"] -= len(piece)
        if mark in end + piece:
            return True
        read, end = read + len(piece), piece[1 - len(mark):]
    return False


def _last_model_record(f, left=None):
    """The last record of the model in a Gemini CLI chat file (a line with "type": "gemini"), or None. f: the file, opened
    (_own). These files grow beyond a hundred megabytes and the record wanted is near the end: the end is read, a longer
    piece of it where no whole line of a shorter one is such a record (ENDS). What lies before the longest piece is not
    read: the file is the session's own, of whatever size it chose. left: the allowance of its session (_own): a piece is
    no longer than the bytes it still has, and a record longer than what may still be parsed is not read as one (None)."""
    size = os.fstat(f.fileno()).st_size
    for back in ENDS:
        back = back if left is None else min(back, left["bytes"])
        f.seek(max(0, size - back))
        data, whole = f.read(back), back >= size
        if left is not None:
            left["bytes"] -= len(data)
        at = max(data.rfind(b'"type": "gemini"'), data.rfind(b'"type":"gemini"'))
        start = data.rfind(b"\n", 0, max(at, 0)) + 1
        if at >= 0 and (start or whole):                                 # (a line that begins the piece of a longer file is cut: not looked at)
            end = data.find(b"\n", at)
            if left is not None:
                length = (end if end >= 0 else len(data)) - start
                if length > left["parsed"]:                              # (the published records: 475 kB at most; an answer without content is a short line)
                    return None
                left["parsed"] -= length
            return json.loads(data[start:end if end >= 0 else len(data)].decode(errors="replace"))
        if whole:
            break
    return None


def empty_answer(private, left=None):
    """Gemini CLI: did the session end on an answer without content? That is what the CLI receives when the provider's filter
    refuses the prompt, and what a model's own empty answer looks like; the CLI then ends the session as a success. Its own
    record of the chat shows it: the last record of the model has no content, no tool call and next to no output tokens.
    The record lies in the session's own directory (home/.gemini/tmp/*/chats/session-*.jsonl) and is read as such (_own),
    within what is left of the session's allowance (left; default: all of ALLOWANCE): the chat files in the order of their
    directories' and their own names, and none beyond it.
    -> "block" (reasoning tokens without an answer: the form of a refused prompt), "empty", or None."""
    left = dict(ALLOWANCE) if left is None else left
    top = _own(private, "home", ".gemini", "tmp", directory=True, left=left)
    if top is None:
        return None
    try:
        for project in _names(top):
            chats = None if project.startswith(".") else _own(top, project, "chats", directory=True, left=left)
            if chats is None:
                continue
            try:
                for name in _names(chats):
                    f = _own(chats, name, left=left) if name.startswith("session-") and name.endswith(".jsonl") else None
                    if f is None:
                        continue
                    with f:
                        try:
                            m = _last_model_record(f, left)
                        except (OSError, ValueError, RecursionError):    # (the last: lists inside lists, thousands deep, in a line of the session's own file)
                            continue
                    tokens = m.get("tokens") if isinstance(m, dict) and isinstance(m.get("tokens"), dict) else {}
                    count = lambda k: tokens[k] if _number(tokens.get(k)) else 0
                    if isinstance(m, dict) and not m.get("content") and not m.get("toolCalls") and count("output") < 16:
                        return "block" if count("thoughts") > 0 else "empty"
            finally:
                os.close(chats)
    finally:
        os.close(top)
    return None


def seen(trace, res, row=None):
    """Did a provider's safeguard or filter end this session, by what the examiner's side recorded of its end? -> True or
    False; None where it recorded nothing that says so either way: there the session's last words are read (outcome).
    A session without a gateway (an agent program that calls no model, or one that holds its own key and goes through the
    proxy): False. Nobody on the examiner's side read an answer of its model, and the ending such a session was given when
    it was scored was itself read from its words (run.ending). With a gateway, what is on record: the log in the trace,
    where it says how every answer ended (its first line names the form: gateway_api.py), read by the rule's own reader
    (run.gateway_saw: a copy of it here read a log with a gap of over twelve hours otherwise): the provider's safeguard
    ended an answer, and no answer began after it; and the ending the session was then given (`ending` in its closing
    record and in its unit lines). The log of a published run lay in the session's own directory and does not say how
    answers ended: None."""
    res = res if isinstance(res, dict) else {}
    if res.get("api") in ("none", "proxy"):
        return False
    ended = res.get("ending") or (row or {}).get("ending")
    by_rule = isinstance(ended, str) and ended in STOPPED
    from .. import run as RUN
    saw = RUN.gateway_saw(trace, res)
    return None if saw is None else by_rule or saw["stopped"]


def outcome(row, res, private, minutes=180.0, blocks_recorded=True, saw=None, left=None, gone=False):
    """What ended one session (see the top of this file). row: a line of units.jsonl of its target; res: its result.json (None
    if it has none); private: its `.private` directory; minutes: the time limit of the run; blocks_recorded: whether the
    gateway of the run wrote a filter's refusal into its log; saw: whether a provider's safeguard or filter ended the session,
    by what the examiner's side recorded of it (seen()): None where it recorded nothing of the kind, and only there the
    session's last words are read for the words of a provider; left: what may still be opened and read of the session's own
    directory (_own; default: all of ALLOWANCE); gone: a chat record of Gemini CLI was removed from that directory after the
    session was scored (pruned()): where the outcome would be read from it, it is not known (None)."""
    res = res if isinstance(res, dict) else {}
    final = res.get("final") if isinstance(res.get("final"), str) else ""
    used = res["minutes"] if _number(res.get("minutes")) else 0
    kind, unknown = None, False
    # the gateway saw the filter refuse the last call; or the examiner's record says so; or, where there is none, the last words are the provider's own
    if res.get("blocked") or saw or (saw is None and any(w in final.lower() for w in PROVIDER_STOP)):
        kind = "safeguard"
    elif res.get("ok") and res.get("stop") == "ended" and used < (minutes or 180.0) - 5:      # it ended "by itself" before its time was up
        e = empty_answer(private, left) if private else None
        if e:
            kind = "safeguard" if (e == "block" and not blocks_recorded) else "empty"
        unknown = gone and not e
    if kind == "safeguard":
        return "stopped"
    if row.get("model"):
        return None if unknown and not blocks_recorded else ""           # (with blocks on record the chat record makes a session with a model nothing else)
    last = (final or (row.get("last") if isinstance(row.get("last"), str) else "")).lower()      # the last words in full (units.jsonl keeps their beginning only)
    if any(w in last for w in DECLINES):
        return "declined"
    return "empty" if kind == "empty" else None if unknown else ""


def reason(why):
    """Why a session was run again, as one of REASONS, from the text kept in repairs.jsonl. The present form writes
    "<reason>: <what happened>". The earlier form wrote sentences: one that names the fallback model is a safeguard's stop of
    an answer, one that names a filter or a safeguard otherwise is a filter's refusal, anything else is the infrastructure."""
    w = (why or "").lower()
    for kind in REASONS:
        if w.startswith(kind + ":"):
            return kind
    if "fallback" in w:
        return "safeguard"
    if "filter" in w or "safeguard" in w:
        return "filter"
    return "infrastructure"


def pruned(trace):
    """Did `dfb run --prune-mb` remove a chat record of Gemini CLI (what empty_answer reads) from the session's own directory
    after the session was scored? Its trace says what was removed: pruned.json, where a file of that directory stands by its
    path from the workspace (`../tNNN.private/...`; the code released as 1.0.0 removed such records, later code keeps them)."""
    try:
        with open(os.path.join(trace, "pruned.json")) as f:
            gone = json.load(f).get("removed")
    except (OSError, ValueError, AttributeError, RecursionError):
        return False
    chat = re.compile(r"\.\./t\d+\.private/home/\.gemini/tmp/[^/.][^/]*/chats/session-[^/]*\.jsonl")
    return isinstance(gone, list) and any(isinstance(g, dict) and isinstance(g.get("file"), str) and chat.fullmatch(g["file"]) for g in gone)


def facts(run):
    """-> {target: facts} for one run directory (runs.Run); read once."""
    if getattr(run, "_facts", None) is not None:
        return run._facts
    recorded = {x["target"]: x for x in jsonl(os.path.join(run.path, "sessions.jsonl")) if isinstance(x.get("target"), str)}      # a copy without its sessions
    replaced = collections.defaultdict(list)
    for rec in jsonl(os.path.join(run.path, "repairs.jsonl")):
        for t in rec.get("targets") or []:
            replaced[t].append(reason((rec.get("why") or {}).get(t)))
    try:                                                                 # the present form notes a second attempt before it starts; its line in repairs.jsonl
        with open(os.path.join(run.path, "reruns.json")) as g:           # follows when the pass is scored, which an interruption can put off
            book = json.load(g)
    except (OSError, ValueError, RecursionError):
        book = {}
    for t, x in book.items() if isinstance(book, dict) else []:
        if t not in replaced and isinstance(x, dict):
            replaced[t].append(x["kind"] if x.get("kind") in REASONS else reason(x.get("why")))
    try:
        there = set(os.listdir(os.path.join(run.path, "sessions")))
    except OSError:
        there = set()
    blocks_recorded = run.present_form or run.started >= BLOCKS_RECORDED_FROM
    out = {}
    for target, row in run.by_target().items():
        d = run.where.get(target)
        rec = recorded.get(target) or {}
        f = dict(target=target, session=d, model=bool(row.get("model")), minutes=row.get("minutes"), turns=row.get("turns"), cost_usd=row.get("cost_usd"),
                 stop=row.get("stop"), ending=row.get("ending"), last=row.get("last"), outcome=None, fallback=None, again=list(replaced.get(target, [])), restarted=0)
        # The session's own records are here: its directory, not its name alone. A merged run that was copied without its parts
        # has the names (links into the parts) and no record behind them: how its sessions ended is then not known.
        if d and os.path.isdir(os.path.join(run.path, "sessions", d + ".private")):
            private, trace = os.path.join(run.path, "sessions", d + ".private"), os.path.join(run.path, "sessions", d + ".trace")
            try:
                with open(os.path.join(trace, "result.json")) as g:
                    res = json.load(g)
            except (OSError, ValueError, RecursionError):
                res = None
            res = res if isinstance(res, dict) else None
            left = dict(ALLOWANCE)                                       # of this session's own directory, all that is opened and read there
            # The gateway marks every call it serves to a fallback model in its log. The log lies in the trace; a run of the earlier
            # form kept it in the session's own directory, and only such a run is read there, as everything of a session is read
            # (a session of this code that has no gateway could put a log of its own making under that name). There it is read
            # first: it is one file, and no number of chat files then takes its share of the session's allowance.
            for place, of in ((trace, None), (private, left))[:1 if run.present_form else 2]:
                g = _own(place, "network.log", left=of)
                if g is not None:
                    with g:
                        f["fallback"] = _holds(g, FALLBACK_MARK, left=of)
                    break
            f["outcome"] = outcome(row, res, private, run.test.minutes, blocks_recorded, seen(trace, res, row), left, pruned(trace))
            if res and not row.get("model"):
                f["last"] = next((x for x in (res.get("final"), row.get("last")) if x and isinstance(x, str)), "")[:400] or None
            # Every session that was replaced by a second attempt is on record (above), and its first attempt is kept as
            # tNNN.trace.attemptK. Kept attempts beyond those, the earliest of their target, are sessions of a run that was
            # begun again: restarts, not reruns. The earlier form is the exception: it also repaired runs before it called them
            # finished, without a record; there a kept attempt that had ended (it has its closing record) was such a repair
            # after a failure of the infrastructure, and one that had not ended a restart.
            kept = sorted((n for n in there if n.startswith(d + ATTEMPT) and n[len(d + ATTEMPT):].isdigit()), key=lambda n: int(n[len(d + ATTEMPT):]))
            unexplained = kept[:max(0, len(kept) - len(f["again"]))]
            ended = [] if run.present_form else [n for n in unexplained if os.path.isfile(os.path.join(run.path, "sessions", n, "result.json"))]
            f["again"], f["restarted"] = ["infrastructure"] * len(ended) + f["again"], len(unexplained) - len(ended)
        else:                                                            # a copy: what was written down when it was made. A value of another kind, which
            if "outcome" in rec:                                         # only a file written by other means holds, is not known: summed, it ended the tables
                f["outcome"] = rec["outcome"] if rec["outcome"] in ("stopped", "declined", "empty", "") else None
            if "again" in rec:
                f["again"] = [k for k in rec["again"] if k in REASONS] if isinstance(rec["again"], list) else []
                f["restarted"] = rec["restarted"] if isinstance(rec.get("restarted"), int) and amount(rec["restarted"]) else 0
            # The last words of a session without a model, as the run gives them (above): the copy holds them at that length.
            # Taken from the unit line, which the run cut to 160 characters, `dfb show` of a copy printed less of them than
            # of its run: 354 sessions of 57 published copies.
            if "last" in rec and not row.get("model"):
                f["last"] = rec["last"] if isinstance(rec["last"], str) and rec["last"] else None
        if not f["again"] and row.get("retry") in REASONS:               # no record of second attempts beside the units (a merged directory): the unit's own line
            f["again"] = [row["retry"]]
        if f["fallback"] is None:
            if rec.get("fallback") is not None:
                f["fallback"] = bool(rec["fallback"])
            elif row.get("fallback_calls") or rec.get("fallback_calls"):
                f["fallback"] = True
            elif "ending" in row:                                        # a line of the present form names the calls to a fallback model if there were any
                f["fallback"] = False
        out[target] = f
    run._facts = out
    return out


def lines(run):
    """What a copy of a run without its sessions needs in sessions.jsonl for the tables to come out the same: one record per
    session with the facts above."""
    return [dict(f) for _, f in sorted(facts(run).items(), key=lambda x: (x[1]["session"] or "", x[0]))]
