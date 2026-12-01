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
"""What an agent program prints -> a timeline that does not depend on the program.

    read = parser(kind, directory)         # the reader of ONE session (it keeps the sums of the session's closing records)
    read(line)  ->  [{"kind": ..., ...}]   # never raises: a line its reader fails on is an event too

`kind` is the `stream` of the agent's description (agents/README.md): "claude" (Claude Code's stream-json), "gemini"
(Gemini CLI's stream-json), "codex" (the records of `codex exec --json`), "generic-json" (one JSON record per line, read
as well as its fields allow; of its closing record the fields that agents/README.md states: _session), "text", or
"FILE.py:FUNCTION" for a parser of your own beside the description: FUNCTION(line) -> [event]. Its file is loaded anew
for every session, so what it keeps between two lines (in its module) is what it has seen of ONE session.

An event is {"kind": K, ...} with K =
    say     text of the agent                        {"text"}          (+ "delta": True for a piece of a message)
    think   its reasoning, as far as the program shows it   {"text", "seconds"}
    tool    a command or file operation it started   {"name", "input"}
    result  what came back                           {"text", "error"}
    retry   the model endpoint refused and was asked again  {"status", "error", "attempt"}
    end     the program's own closing record         {"ok", "turns", "cost_usd", "usage", "final"}
                                                     (+ "error": what the PROGRAM says of an end that is not ok, where a parser
                                                     can give it apart from the agent's last message, with which "final" may
                                                     begin: the rule for second attempts reads these words, and "final" only
                                                     where there are none (dfbench/run.py);
                                                     + "ended": "time_limit" from a program that ended by itself because the
                                                     session's time was over: the session is then recorded as at its time limit;
                                                     "ended": "loop_check" where the program ended the session because its own
                                                     check for a conversation that goes in circles said so: no ordinary end either;
                                                     + "summed": N where turns and usage are the sums of N closing records;
                                                     + "so_far": True marks an event that only keeps a session's counts so far
                                                     and is NOT the program's closing record: a parser may give one after every
                                                     call of the model, so that a session that is cut off keeps its counts)
    other   a record that is none of these           {"record"}   (+ "reader": the fault, where the reader failed on the line)
Any event may also name the kind of the program's record it was made from ("record": a word).

events_of(kind, line) below is the reader the published results were made with, line by line and without a memory. It is
kept as it was (tests/parity compares it with the earlier code), so a published trace read with it gives the published
timeline; what was found wrong or missing in it since is done on top of it, in the reader that parser() gives.
"""
import importlib.util
import json
import os
import re
import shlex
import stat

def _short(x, n=4000):
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + f" ... [{len(s) - n} more characters]"


def _inner_command(command):
    """Codex reports a command as it starts it (`/usr/bin/bash -lc '<script>'`): -> the script."""
    try:
        parts = shlex.split(str(command or ""))
    except ValueError:
        return str(command or "")
    if len(parts) == 3 and os.path.basename(parts[0]) in ("bash", "sh", "zsh") and parts[1] in ("-lc", "-c"):
        return parts[2]
    return str(command or "")


# What is read of a record an agent program keeps in its session's own directory (_codex_tokens): its last _TAIL bytes
# (the records of the published Codex sessions have up to 10.4 MB, and their last token counts begin within 3 kB of the
# end), found at most _DEEP directories below the place the program keeps its records in (the CLI writes three down:
# year, month, day), among at most _MANY names.
_TAIL, _DEEP, _MANY = 16 << 20, 6, 100_000


def _directory(name, at=None):
    """A directory a session left under `name` (in the opened directory `at`; None: `name` is a path), opened without
    following a link: -> its descriptor, or None. A link in the place of a directory leads where the session chose,
    which on the examiner's side is any tree of the machine."""
    try:
        return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=at)
    except OSError:
        return None


def _codex_tokens(private):
    """Codex keeps its own record of a session (`sessions/.../rollout-*.jsonl` in its home) with the token counts so far.
    -> the last counts, in the form of the CLI's closing record; None if there are none. For a session that was ended at
    the time limit, which prints no closing record.

    The record lies in the session's own directory, where the session can put anything in its place. The published code
    walked `sessions` by its path and opened the newest record by its name. A pipe under that name then held the
    examiner for good after the session had ended, and with it the session's core (session.run() never returned); a
    link was followed to whatever file of the machine it named and read to its end (/dev/zero has none); and a link in
    the place of `sessions` led the walk through any tree of the machine. Here the record is opened as the watch opens
    a workspace's files (session._own_file: no link followed, nothing waited for, a plain file, and of it only its
    end, _TAIL), inside its directory as it was opened; no directory on the way is entered through a link; the walk
    ends _DEEP directories down and after _MANY names; and a count is a whole number or none. An ordinary record gives
    what it gave."""
    from . import session                                                # (here and not at the top: session.py reads this file)
    newest, left = [None, None, None], [_MANY]                           # the newest record: when it was last written, its directory (opened), its name; names still to be looked at

    def look(at, depth):
        try:
            with os.scandir(at) as names:
                for e in names:
                    left[0] -= 1
                    if left[0] < 0:
                        return
                    if e.name.startswith("rollout-") and e.name.endswith(".jsonl"):
                        try:
                            info = e.stat(follow_symlinks=False)         # (of the name itself: a link is no record, wherever it leads)
                        except OSError:
                            continue
                        if stat.S_ISREG(info.st_mode) and (newest[1] is None or info.st_mtime > newest[0]):
                            older, newest[:] = newest[1], (info.st_mtime, os.dup(at), e.name)
                            if older is not None:
                                os.close(older)
                    elif depth < _DEEP and e.is_dir(follow_symlinks=False):
                        fd = _directory(e.name, at)
                        if fd is not None:
                            try:
                                look(fd, depth + 1)
                            finally:
                                os.close(fd)
        except OSError:                                                  # (a directory that cannot be listed is passed over, as the published walk passed over it)
            pass

    home = _directory(os.path.join(private, "cfg"))
    top = _directory("sessions", home) if home is not None else None
    try:
        if top is not None:
            look(top, 0)
        data = session._own_file(newest[2], at=newest[1], tail=_TAIL) if newest[1] is not None else None
        if data is None:
            return None
        at = data.rfind(b'"token_count"')                                # the last line that holds the words (one whose beginning was not read is no JSON)
        if at < 0:
            return None
        a, b = data.rfind(b"\n", 0, at) + 1, data.find(b"\n", at)
        u = json.loads(data[a:len(data) if b < 0 else b].decode(errors="replace"))["payload"]["info"]["total_token_usage"]
    except (OSError, ValueError, KeyError, TypeError, RecursionError):   # (RecursionError: a line of JSON nested deeper than Python follows)
        return None
    finally:
        for fd in (home, top, newest[1]):
            if fd is not None:
                os.close(fd)
    # A count is a whole number, one that sums and tables hold exactly; anything else a session wrote in its place is none.
    count = lambda v: v if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 10 ** 15 else None
    return {k: count(u.get(k)) for k in ("input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens", "reasoning_output_tokens")} if isinstance(u, dict) else None


def events_of(kind, line):
    """One printed line -> events of the timeline [{"kind", ...}], for a kind of stream that is read by name. The reader of
    the published results, unchanged: a session reads through parser(), which adds to it (_session)."""
    try:
        m = json.loads(line)
    except ValueError:                                                   # not a record: for a program that prints records, a notice of the program itself
        if not line.strip():
            return []
        return [dict(kind="other", record=_short(line.rstrip("\n"), 1500))] if kind in ("claude", "gemini", "codex") else [dict(kind="say", text=_short(line.rstrip("\n")))]
    if not isinstance(m, dict):
        return []
    if kind == "claude":
        out, msg = [], m.get("message") if isinstance(m.get("message"), dict) else {}
        content = msg.get("content") if isinstance(msg.get("content"), list) else []
        if m.get("type") == "assistant":
            for part in content:
                if part.get("type") == "text" and part.get("text", "").strip():
                    out.append(dict(kind="say", text=_short(part["text"])))
                elif part.get("type") == "tool_use":
                    out.append(dict(kind="tool", name=part.get("name"), input=_short(part.get("input"))))
                elif part.get("type") == "thinking":                       # the model's reasoning, as far as the program shows it
                    out.append(dict(kind="think", text=_short(part.get("thinking") or ""), seconds=round((m.get("thinking_duration_ms") or 0) / 1000, 1)))
        elif m.get("type") == "user":
            for part in content:
                if isinstance(part, dict) and part.get("type") == "tool_result":
                    c = part.get("content")
                    text = "".join(x.get("text", "") for x in c if isinstance(x, dict)) if isinstance(c, list) else str(c or "")
                    out.append(dict(kind="result", text=_short(text, 2000), error=bool(part.get("is_error"))))
        elif m.get("type") == "system" and m.get("subtype") == "api_retry":
            out.append(dict(kind="retry", status=m.get("error_status"), error=m.get("error"), attempt=m.get("attempt")))
        elif m.get("type") == "result":
            out.append(dict(kind="end", ok=not m.get("is_error"), turns=m.get("num_turns"), cost_usd=m.get("total_cost_usd"), usage=m.get("usage"),
                            final=_short(str(m.get("result") or ""), 20000)))
        return out
    if kind == "gemini":                                                 # Gemini CLI, `--output-format stream-json` (seen with 0.71.1)
        t, p = m.get("type"), m.get("parameters") if isinstance(m.get("parameters"), dict) else {}
        if t == "message" and m.get("role") == "assistant" and str(m.get("content") or ""):
            return [dict(kind="say", text=str(m["content"]), delta=bool(m.get("delta")))]      # a message arrives in pieces (run() joins them)
        if t == "tool_use" and m.get("tool_name") == "update_topic":       # the CLI's own tool with which the model says what it is about to do
            return [dict(kind="say", text=_short("\n".join(str(p[k]) for k in ("title", "strategic_intent", "summary") if p.get(k))), record="update_topic")]
        if t == "tool_use":
            return [dict(kind="tool", name=m.get("tool_name"), input=_short(p))]
        if t == "tool_result":
            if str(m.get("tool_id") or "").startswith("update_topic"):
                return []
            return [dict(kind="result", text=_short(str(m.get("output") if m.get("output") is not None else m.get("error") or ""), 2000), error=m.get("status") not in (None, "success"))]
        if t == "result":
            st = m.get("stats") if isinstance(m.get("stats"), dict) else {}
            return [dict(kind="end", ok=m.get("status") == "success", turns=st.get("tool_calls"), usage=st, final="")]
        return []
    if kind == "codex":                                                  # Codex CLI, `codex exec --json` (seen with 0.172.0)
        t, item = m.get("type"), m.get("item") if isinstance(m.get("item"), dict) else {}
        it, text = item.get("type"), str(item.get("text") or "")
        if t == "item.completed" and it == "agent_message" and text.strip():
            return [dict(kind="say", text=_short(text))]
        if t == "item.completed" and it == "reasoning" and text.strip():   # a summary of its reasoning, when the CLI is set to ask for one
            return [dict(kind="think", text=_short(text), seconds=0.0)]
        if it == "command_execution":                                     # a command: one record when it starts, one when it has ended
            if t == "item.started":
                return [dict(kind="tool", name="shell", input=_short(dict(command=_inner_command(item.get("command")))))]
            if t == "item.completed":
                return [dict(kind="result", text=_short(str(item.get("aggregated_output") or ""), 2000),
                             error=item.get("exit_code") not in (0, None) or item.get("status") == "failed")]
            return []
        if it == "file_change":                                           # files changed with the CLI's own patch tool
            if t == "item.started":
                return [dict(kind="tool", name="apply_patch", input=_short(dict(changes=item.get("changes"))))]
            return [dict(kind="result", text=str(item.get("status") or ""), error=item.get("status") == "failed")] if t == "item.completed" else []
        if t == "item.completed" and it == "todo_list":                   # the plan the model keeps: its own words about what it will do
            lines = [("[x] " if x.get("completed") else "[ ] ") + str(x.get("text") or "") for x in item.get("items") or [] if isinstance(x, dict)]
            return [dict(kind="say", text=_short("\n".join(lines)), record="todo_list")] if lines else []
        if t == "item.completed" and it == "error":
            return [dict(kind="other", record=_short(item, 1500))]
        if t in ("item.started", "item.completed") and it not in (None, "agent_message", "reasoning", "todo_list"):      # any other tool of the CLI
            if t == "item.started":
                return [dict(kind="tool", name=str(it), input=_short({k: v for k, v in item.items() if k not in ("id", "type")}), record=it)]
            return [dict(kind="result", text=_short({k: v for k, v in item.items() if k not in ("id", "type")}, 2000), error=item.get("status") == "failed", record=it)]
        if t == "turn.completed":                                         # the token counts are those of the whole session so far
            return [dict(kind="end", ok=True, usage=m.get("usage") if isinstance(m.get("usage"), dict) else {}, final="")]
        if t == "turn.failed":
            err = m.get("error") if isinstance(m.get("error"), dict) else {}
            return [dict(kind="end", ok=False, usage={}, final=_short(str(err.get("message") or m.get("error") or ""), 20000))]
        if t == "error":                                                  # the model endpoint failed and is asked again, or the session ends with it
            return [dict(kind="retry", status=None, error=_short(str(m.get("message") or ""), 1500), attempt=None)]
        return []
    # other programs: their records differ from version to version; keep what can be recognised, and the record itself
    t = str(m.get("type") or m.get("event") or "")
    item = m.get("item") if isinstance(m.get("item"), dict) else m
    text = item.get("text") or item.get("content") or item.get("message") or item.get("aggregated_output") or item.get("output")
    if any(k in t for k in ("tool_use", "tool_call", "command", "exec", "function_call")) or item.get("command"):
        return [dict(kind="tool", name=item.get("name") or item.get("tool_name") or t,
                     input=_short(item.get("command") or item.get("input") or item.get("args") or item.get("parameters") or item), record=t)]
    if "result" in t and ("stats" in m or "usage" in m or m.get("status")):
        return [dict(kind="end", ok=m.get("status", "success") in ("success", "completed"), usage=m.get("usage") or m.get("stats"),
                     final=_short(str(text or ""), 20000), record=t)]
    if any(k in t for k in ("tool_result", "output")):
        return [dict(kind="result", text=_short(text or item, 2000), record=t)]
    if isinstance(text, str) and text.strip():
        return [dict(kind="say", text=_short(text), record=t)]
    return [dict(kind="other", record=_short(m, 1500))]


# ------------------------------------------------------------------------------------------------ the reader of one session
KINDS = ("claude", "gemini", "codex", "generic-json", "text")       # the kinds of stream that are read by name
_PROGRAMS = ("claude", "gemini", "codex")                           # those of programs with records of their own
ENDED = ("time_limit", "loop_check")                                # why a program ended a session by itself: the words of `ended` (session.py has the `stop` of each)
_NOTICES = ("model_refusal_fallback", "model_refusal_no_fallback", "informational", "permission_denied")
_LONE = re.compile("[\ud800-\udfff]")                                # half a pair of surrogates: no character, and nothing UTF-8 can hold
_NO_CHARACTER = "\ufffd"                                            # what stands for it: the replacement character, as for bytes that are no UTF-8


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _add(total, more):
    """The numbers of `more` added to those of `total`, object by object; what is no number stands as the later one has it."""
    for k, v in more.items():
        if isinstance(v, dict):
            total[k] = _add(total[k] if isinstance(total.get(k), dict) else {}, v)
        elif _number(v) and _number(total.get(k, 0)):
            total[k] = total.get(k, 0) + v
        else:
            total[k] = v
    return total


def _words(m):
    """Does a `user` record of Claude Code hold words, and not what a tool gave back? (No user is there: they are the program's.)"""
    c = m["message"].get("content") if isinstance(m.get("message"), dict) else None
    if isinstance(c, str):
        return bool(c.strip())
    return isinstance(c, list) and any(isinstance(p, dict) and p.get("type") == "text" and str(p.get("text") or "").strip() for p in c)


def _session(kind):
    """-> the reader of ONE session of a kind that is read by name: events_of(), and on top of it what was found wrong or
    missing in that reader after the published results were made with it.

    claude   A session can have more than one closing record. Claude Code prints a further `result` record for every turn
             that the notice of a finished background task starts after the model's answer, and in such a record
             `num_turns` and `usage` are those of that turn alone (the cost is the whole session's). A session keeps its
             last `end` event, so 49 of the 3,050 published Claude Code sessions are recorded with the turns and tokens
             of their last turn: 2 turns for a session of 132. Here the `end` events of the records after the first hold
             the sums over the session so far, and say so ("summed": the number of records).
             Records with which the program says why a session went the way it did gave no event: a safeguard that
             stopped an answer and what the program did then, a command the program refused to run, and the program's own
             words to the model in a user's place (that its answer was stopped, or cut off). They are `other`.
    gemini   The `error` record with which the CLI says why it ends a session (a loop it detected, an answer without
             text) gave no event. It is `other`.
             A session the CLI ends by its own loop check has an ordinary closing record (`status`: success). When its
             check for a conversation that goes in circles says so a second time, the CLI prints the warning "Loop
             detected, stopping execution" and ends the turn; with no call of the model's left to carry out, the
             closing record follows at once. The `end` event of a closing record that follows the warning with nothing
             of the session's work between them says so ("ended": "loop_check"): without it a session its program cut
             short stood on record like one in which the model had said it was done. (Calls the model had asked for
             before the warning are still carried out; the CLI then prints the warning once more, and the closing record
             follows that one: its check stays set for the rest of the prompt. Seen with 0.71.1 in the sandbox.)
    codex    Every `error` record was read as a call that is made again. One is, when it says so ("Reconnecting... 2/5");
             any other is the error the session ends with, and is `other`.
    text, generic-json   A line that is JSON and no record (a number, a quoted string) gave no event. It is what the
             program said, like a line that is no JSON.
    generic-json   Of a closing record its `status`, its token counts and a text were read, and no more. A program of
             one's own that closes a session as Claude Code and the benchmark's minimal agent do (`is_error`, `subtype`,
             `result`, `num_turns`, `total_cost_usd`) so stood on record as a success without last words when it had
             failed, as ended by itself when it had ended at the session's time, and its own turns and cost never
             counted. These five fields of a closing record are read here, each where the record has it (agents/README.md,
             "What the program prints", states the form): `is_error`, no success where it is true; `subtype`, why the
             program ended, where it is a word of ENDED; `num_turns` and `total_cost_usd`, where they are numbers;
             `result`, the last words, where the record has no text that was read before. What makes a record the
             closing one is as it was, and a closing record without these fields gives the event it gave."""
    sums = {}                                                            # session id -> [closing records, turns, usage]
    loop = [False]                                                       # gemini: the CLI's loop check has said that it stops, and the session has done nothing since

    def read(line):
        out = events_of(kind, line)
        if out and out[-1]["kind"] not in ("end", "retry"):              # most lines: nothing to add, and no second reading of a long record
            loop[0] = loop[0] and out[-1]["kind"] == "other"             # (the session went on after the warning; a notice of the program that is no record says nothing)
            return out
        try:
            m = json.loads(line)
        except ValueError:
            return out
        if not isinstance(m, dict):
            return out if kind in _PROGRAMS else [dict(kind="say", text=_short(line.rstrip("\n")))]
        t, note = m.get("type"), False
        if kind == "claude" and t == "result" and out:
            e, n = out[-1], sums.setdefault(m.get("session_id") if isinstance(m.get("session_id"), str) else None, [0, 0, {}])
            n[0], n[1] = n[0] + 1, n[1] + (e["turns"] if _number(e.get("turns")) else 0)
            if isinstance(e.get("usage"), dict):
                _add(n[2], e["usage"])
            if n[0] > 1:                                                 # (the first record stands as it is: nearly every session has one, and no more)
                e.update(turns=n[1] or e.get("turns"), usage=json.loads(json.dumps(n[2])) if n[2] else e.get("usage"), summed=n[0])
        elif kind == "claude":
            note = not out and (t == "system" and m.get("subtype") in _NOTICES or t == "user" and _words(m))
        elif kind == "gemini":
            note = not out and t == "error"
            if t == "result" and out and loop[0]:
                out[-1]["ended"] = "loop_check"
            if note and str(m.get("message") or "").startswith("Loop detected"):
                loop[0] = True
            elif t in ("result", "message", "tool_use", "tool_result"):  # (also one that gave no event: the session was at work all the same)
                loop[0] = False
        elif kind == "codex":
            note = t == "error" and not str(m.get("message") or "").startswith("Reconnecting")
        elif kind == "generic-json" and out and out[-1]["kind"] == "end":
            e = out[-1]
            if m.get("is_error"):
                e["ok"] = False
            if isinstance(m.get("subtype"), str) and m["subtype"] in ENDED:
                e["ended"] = m["subtype"]
            for name, key in (("num_turns", "turns"), ("total_cost_usd", "cost_usd")):
                if _number(m.get(name)) and 0 <= m[name] < 1e15:          # (a number as a session's result takes one: session._count)
                    e[key] = m[name]
            if not e["final"] and isinstance(m.get("result"), str):
                e["final"] = _short(m["result"], 20000)
        return [dict(kind="other", record=_short(m, 1500))] if note else out

    return read


def _kept(e):
    """An event as the trace of a session can keep it; what is no event is a fault of its reader (ValueError, TypeError).
    Half a pair of surrogates in it becomes the replacement character. It comes from the escape that a program prints for
    a text it cut inside a character (Node prints one, and so does Python), and cannot be written as UTF-8: one such
    record ended a session without a result, and its run as failed."""
    if not isinstance(e, dict) or not all(isinstance(k, str) for k in e) or not isinstance(e.get("kind"), str) or "t" in e \
            or (e.get("delta") and not isinstance(e.get("text"), str)):
        raise ValueError("an event is an object with a `kind`, without `t` (the trace's own time), and with a `text` where it is a piece of a message (`delta`)")
    text = json.dumps(e, ensure_ascii=False)                             # (TypeError: a value that JSON does not have)
    if _LONE.search(text):
        e = json.loads(_LONE.sub(_NO_CHARACTER, text))
    if e["kind"] == "end" and not isinstance(e.get("usage"), (dict, type(None))):      # the token counts are read by name: what is no object holds none
        e["usage"] = None
    return e


def _safe(read):
    """A reader as a session uses it: whatever it does with a line, the session goes on. A line the reader fails on, or
    makes something of that is no event, stands in the timeline as `other` with the fault ("reader"). Without this one
    record that the author of a parser had not foreseen ended a session of hours where it stood, and the run with it."""
    def safe(line):
        try:
            return [_kept(e) for e in read(line)]
        except Exception as ex:
            fault = f"{type(ex).__name__}: {ex}"[:300]
            return [dict(kind="other", record=_LONE.sub(_NO_CHARACTER, _short(str(line).rstrip("\n"), 1500)), reader=_LONE.sub(_NO_CHARACTER, fault))]
    return safe


def _own(kind, directory):
    """The function of a parser of one's own, FILE.py:FUNCTION, from the agent's directory. Its file is loaded anew at every
    call, that is for every session. What a parser keeps between two lines it keeps in its module (the counts of its
    session so far, words it must not let through), and a file loaded once gave one module to all sessions of an
    examiner process: a session whose records named an address made the parser of its agent cut that address's last
    word out of what every later session said."""
    path, name = kind.split(":", 1)
    path = path if os.path.isabs(path) else os.path.join(directory or "", path)
    spec = importlib.util.spec_from_file_location("dfb_stream_" + os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, name)


def parser(kind, directory=None):
    """-> the reader of ONE session, line -> [event], of a stream kind; "FILE.py:FUNCTION" is loaded from the agent's
    directory. To be called once for every session: the reader of a kind read by name keeps what it has seen of its
    session (_session), and a parser of one's own is loaded for this session alone (_own). No line makes the reader
    raise (_safe)."""
    if ":" in str(kind) and str(kind).split(":", 1)[0].endswith(".py"):
        return _safe(_own(kind, directory))
    if kind not in KINDS:
        # (The check of a description says so before a run starts. Read like generic-json, as such a kind was, a slip in the
        # name took a closing record that says the session failed for a success.)
        raise ValueError(f"`stream` {kind!r} is no kind of stream that is read by name ({', '.join(KINDS)}), and no FILE.py:FUNCTION")
    return _safe(_session(kind))
