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
"""What `agy --output-format stream-json` prints -> events of the benchmark's timeline (seen with Antigravity CLI 1.5.18).

    events(line) -> [event]            named in agent.json as "stream": "stream.py:events"; dfbench/streams.py says what an event is
    events(line, memory) -> [event]    the same for a caller that reads several sessions with this file loaded once: `memory` is
                                       a dict of the caller's, one for each session, empty before the session's first line

The program prints one JSON record per line on its standard output:

    {"event": "init", "conversation_id", "init": {"model", "cwd", "agent", "tools", "permission_mode"}}
    {"event": "step_update", "step_update": {"conversation_id", "step_index", "state": "ACTIVE" | "DONE" | "ERROR", "step_type", ...}}
        "user_input"       the task text was taken
        "agent_response"   ONE call of the model. ACTIVE records with "text_delta", a piece of what the agent says; then DONE
                           (the last piece) or ERROR, with "duration_seconds" and "usage" {"input_tokens", "output_tokens",
                           "thinking_tokens", "cache_read_tokens", "total_tokens"}. ERROR: the program threw the answer away
                           (it ended at the output limit, the provider's filter refused the prompt, a function call was
                           broken) and asks the model again
        "tool"             ACTIVE when a call starts ("tool_name", "tool_info": {"name", "parameters"}), then DONE with
                           "tool_info": {..., "output"} or ERROR with "tool_info": {..., "error": {"type", "message"}}. The DONE
                           of a command that went on in the background comes when the command has ended. A DONE without
                           "output" (an empty result, no error): a file written or edited, a picture read, and a command in
                           the background that the agent ended itself (manage_task, "kill") before it was over. An output
                           of more than ten thousand characters is a preview behind a preface of the program's own, with
                           the command's exit code in it as in a short one
        "error_message"    the program put an error into the conversation: a model call failed, an answer was thrown away or
                           was empty. The record does not say which. The model is then asked again, or the session ends
        "system_message"   the program told the model something by itself (a command in the background has ended)
    {"event": "result", "result": {"conversation_id", "status": "SUCCESS" | "ERROR", "response", "error", "duration_seconds",
                                   "num_turns", "usage", "finished_reason": "print_timeout" | "interrupted" | "error"}}

and plain lines on its standard error, which a session reads as part of the same stream: `error: ...`, `AGY_ERROR: {...}`,
`root agent idle; waiting up to 10m0s for 1 background task(s)`, `[agy] print timeout after ...`. (A session with a model
that ends by itself prints none of them; one that the program ends at its time limit prints three before the closing record.)

When records come. The program prints its steps in their order and waits at one that is not finished: while a command
runs in the background it prints NOTHING, and the records of what happened meanwhile (model calls, other tools) come all
at once when that command has ended, or at the program's own time limit. The time of such an event in a timeline is the
time its record was printed. A session that is cut off from outside in between has lost those records.

What the records do not hold: the model's reasoning (only how many tokens it took: `thinking_tokens`; the text is in the
program's own transcript in the session's private directory), so there is no `think` event; the content a file tool
wrote, and what a file tool gave back to the model (a tool's "output" is the program's summary: "13 lines, 1124 bytes").

Counts. `num_turns` of the closing record counts the prompts of a session, always 1 here: `turns` is the number of tool calls
instead, as for Gemini CLI. `usage` of an agent_response is that of one model call; the closing record holds the sums. A
session that is ended from outside prints no closing record, so every finished model call gives an `end` event with the
sums up to there, `ok` false and `so_far` true, and the last one stands (dfbench/session.py takes the last): such a session
keeps the token counts of what was printed. `so_far` says that the event is no closing record of the program: the rule
that looks for the error a program closed with passes over it. The names are those the benchmark's cost rule reads:
`input` = tokens not read from the provider's cache (the program's input_tokens), `cached` = read from it, `input_tokens` =
both, `output` = the answer, `reasoning`, `output_tokens` = both (the program's output_tokens), `total_tokens` = everything,
`model_calls`. In sessions with a model on Vertex AI these were the provider's own counts in every call that was compared
(167 calls): `input_tokens` is its promptTokenCount, `output_tokens` its candidates and thoughts, `total_tokens` its
totalTokenCount, which the program's own total is not (that leaves the cache out). A call that is under way when a session
is ended, by the program's time limit too, is in no count: the program learns a call's counts when the answer is complete.

The closing record of a session that did not end well. Its `final` is the agent's last message and after it, in
brackets, what the program says of the end (`[agy: ...]`). The program's words stand alone in `error` too: the rule that
reads why a session ended (a session whose connection failed is run again) reads them there, apart from the agent's last
message. Read from `final`, an agent that had written of a download that failed passed for a broken connection. The
program's words are not free of the agent's, though: they name the commands in the background that the program ended
(at its time limit: `terminated ID/task-2 (sleep 12; echo finished-late, running 4s)`), and a command is the agent's.
The rule reads no words of a session at its time limit, and where the session's gateway recorded how its calls ended,
words alone decide nothing (dfbench/run.py, ending()).

Never kept: the address of the session's gateway. The program writes it out when a call fails (`Post "http://127.0.0.1:PORT/
SECRET/v1beta/models/...": dial tcp 127.0.0.1:PORT: connect: connection refused`), and a command of the agent can print it
(`env`). In every text an event holds, the port and the first path segment of an address of this machine itself are
replaced; a segment that looks like a secret is remembered and replaced where it stands alone, too. What the agent says
is given as one event per message, when the message is complete: in pieces, an address would pass in two halves.

One session, one memory. What is remembered of a session (the counts so far, a message that is not complete yet, the
words that stood in a secret's place) lies in one dict, and no two sessions share one. When they did, a session whose
lines named an address of this machine with a word of its choosing in the secret's place had that word cut out of every
other session's timeline. `events(line)` keeps the dict of this file itself, which is one session's where the file is
loaded anew for every session (dfbench/streams.py); a caller that keeps the file loaded gives every session a dict of
its own (`events(line, memory)`). What is remembered is bounded, because a process of a session can print records of
its own making into what the program prints: at most MOST words in a secret's place, each of at most KEY characters (a
session has one gateway, whose secret has 32, and each word costs a search through every later text), CONVERSATIONS
conversations (a session is one) and STEPS tool calls in all of them, each by an id or a step index that is a text of
at most KEY characters or a number of at most 64 bits (the program's are ids of 36 characters and small whole numbers),
and HELD characters of a message that is not complete. Past a bound a record is still read, as one of which nothing is
remembered; of a longer message the first HELD characters are read; a longer word in a secret's place is taken out
with its address and not remembered. (The bounds were counts of entries at first, and STEPS one for each conversation:
a record could add a megabyte to a message without end, or be remembered by a step index of a megabyte; and a line is
scrubbed whole before it is cut, so MOST words of a printed line's length each were held, megabytes.)
"""
import json
import re

_ONE = {}                                            # what is remembered of the ONE session this file was loaded for (events(line) without a memory)
MOST = 8                                             # words in a secret's place that are remembered for one session
CONVERSATIONS = 16                                   # conversations (the program's ids) that are remembered for one session, which is one conversation
STEPS = 100000                                       # tool calls whose start and end are remembered, in all conversations of a session (1,200 in a row were seen in one)
KEY = 200                                            # characters of an id or a step index that a conversation or a tool call is remembered by, and of a word in a secret's place
HELD = 1 << 20                                       # characters of a message that is not complete that are remembered (an answer of a model has 65,536 tokens at most)
_LOCAL = r"(?:127(?:\.\d{1,3}){3}|localhost|\[::1\])"
_ADDRESS = re.compile(r"(?i)(\bhttps?://)" + _LOCAL + r":\d+(?:/([A-Za-z0-9._~%-]+))?")
_BARE = re.compile(r"(?i)(?<![\w.:/-])" + _LOCAL + r":\d+")
_SECRET = re.compile(r"^[A-Za-z0-9_-]{16,}$")
_EXIT = re.compile(r"^Command exited with code (-?\d+)\.", re.M)


def scrub(text, secrets=None):
    """A text without the address of a service of this machine itself (the session's gateway is the one there is).
    secrets: the session's own set of the words that stood where a gateway's secret stands. A new one is added to it, and
    each is replaced where it stands alone. Without a set, the words of this text alone."""
    secrets = set() if secrets is None else secrets

    def address(m):
        if m.group(2) and len(m.group(2)) <= KEY and _SECRET.match(m.group(2)) and len(secrets) < MOST:
            secrets.add(m.group(2))
        return m.group(1) + "[local address]"
    text = _BARE.sub("[local address]", _ADDRESS.sub(address, text))
    for secret in tuple(secrets):                                        # (a copy: a caller that gives no memory and loads this file once reads its sessions in threads)
        text = text.replace(secret, "[not kept]")
    return text


def _short(x, n, secrets):
    s = scrub(x if isinstance(x, str) else json.dumps(x, ensure_ascii=False), secrets)
    return s if len(s) <= n else s[:n] + f" ... [{len(s) - n} more characters]"


def _count(x):
    return int(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0 else 0


def _key(x):
    """An id or a step index as something to remember by: a text of at most KEY characters, or a number of at most 64 bits.
    Anything else (a text of megabytes, a number of thousands of digits, a list) -> None: nothing is remembered by it."""
    return x if (isinstance(x, str) and len(x) <= KEY) or (isinstance(x, (int, float)) and not isinstance(x, bool) and abs(x) < 2 ** 63) else None


def _remembered(known, kind):
    """How many tool calls a session remembers in all of its conversations: their starts ("started") or their ends ("ended")."""
    return sum(len(c[kind]) for c in known.values())


def _usage(u, calls):
    """The program's token counts, of one call or of a session, under the names the benchmark's cost rule reads."""
    u = u if isinstance(u, dict) else {}
    fresh, cached, out, reasoning = (_count(u.get(k)) for k in ("input_tokens", "cache_read_tokens", "output_tokens", "thinking_tokens"))
    return dict(input=fresh, cached=cached, output=max(0, out - reasoning), reasoning=reasoning, input_tokens=fresh + cached, output_tokens=out,
                total_tokens=fresh + cached + out, model_calls=calls)


def _new():
    return dict(tools=0, calls=0, said="", text="", step=None, started=set(), ended=set(), error=None, noted=False, again=0,
                tokens=dict(input_tokens=0, cache_read_tokens=0, output_tokens=0, thinking_tokens=0))


def _so_far(s, secrets):
    """The counts of a session up to here in the form of a closing record, and marked as none (`so_far`): what stands if the
    session is cut off."""
    return dict(kind="end", ok=False, so_far=True, turns=s["tools"], cost_usd=None, usage=_usage(s["tokens"], s["calls"]), final=_short(s["said"], 20000, secrets),
                record="agent_response")


def events(line, memory=None):
    memory = _ONE if memory is None else memory                          # what is remembered of this session: the caller's dict for it, else this file's own
    known, secrets = memory.setdefault("conversations", {}), memory.setdefault("secrets", set())
    try:
        m = json.loads(line)
    except ValueError:                                                   # not a record: a notice of the program itself, from its standard error
        return [dict(kind="other", record=_short(line.rstrip("\n"), 1500, secrets))] if line.strip() else []
    if not isinstance(m, dict):
        return []
    kind = m.get("event")
    body = m.get(kind) if isinstance(kind, str) and isinstance(m.get(kind), dict) else {}
    who = _key(body.get("conversation_id") or m.get("conversation_id"))
    # (a record without an id, a refusal before any conversation, belongs to no conversation; nor does one of an id beyond the bounds)
    s = known.setdefault(who, _new()) if who and (who in known or len(known) < CONVERSATIONS) else _new()
    if kind == "init":
        return []
    if kind == "result":
        ok, reason, said = body.get("status") == "SUCCESS", body.get("finished_reason"), s["said"] or str(body.get("response") or "").strip()
        closing = _usage(body.get("usage"), s["calls"])
        usage = closing if closing["total_tokens"] else _usage(s["tokens"], s["calls"])
        words = str(body.get("error") or reason or body.get("status") or "error")      # what the program says of a session that did not end well
        final = said if ok else (said + "\n" if said else "") + f"[agy: {words}]"
        told = {} if ok else {"error": _short(words, 2000, secrets)}     # ... and the same apart from the agent's last words, for the rule that reads why a session ended
        ended = {"ended": "time_limit" if reason == "print_timeout" else str(reason)} if reason else {}     # the program's own time limit (--print-timeout)
        return [dict(kind="end", ok=ok, turns=s["tools"], cost_usd=None, usage=usage, final=_short(final, 20000, secrets), **told, **ended)]
    if kind != "step_update":
        return [dict(kind="other", record=_short(m, 1500, secrets))]
    step, state, index = body.get("step_type"), body.get("state"), _key(body.get("step_index"))
    out = []
    if step == "agent_response":
        if index != s["step"]:                                           # a new call of the model
            if s["error"]:                                               # ... after an error: the model is asked again
                s["again"] += 1
                out.append(dict(kind="retry", status=None, error=s["error"], attempt=s["again"]))
            s.update(step=index, text="", error=None, noted=False)
        if isinstance(body.get("text_delta"), str) and len(s["text"]) < HELD:
            s["text"] += body["text_delta"][:HELD - len(s["text"])]
        if state not in ("DONE", "ERROR"):
            return out
        text, thrown = s["text"].strip(), state == "ERROR"
        if text:
            note = {"record": "an answer the program threw away"} if thrown else {}
            out.append(dict(kind="say", text=_short(text, 20000, secrets), **note))
        if thrown:
            s.update(error="the program threw the model's answer away and asked again (output limit, filter or a broken tool call: its record does not say which)", noted=False)
        elif text:
            s["said"], s["again"] = text, 0
        for name in s["tokens"]:
            s["tokens"][name] += _count((body.get("usage") or {}).get(name)) if isinstance(body.get("usage"), dict) else 0
        s["calls"] += 1
        s["text"] = ""
        return out + [_so_far(s, secrets)]
    if step == "tool":
        info = body.get("tool_info") if isinstance(body.get("tool_info"), dict) else {}
        name = info.get("name") or body.get("tool_name")
        if index is None or index not in s["started"]:                   # the call itself: once, also when only its end is printed
            if index is not None and _remembered(known, "started") < STEPS:
                s["started"].add(index)
            s["tools"] += 1
            s["again"] = 0
            out.append(dict(kind="tool", name=name, input=_short(info.get("parameters") if info.get("parameters") is not None else {}, 4000, secrets)))
        if state in ("DONE", "ERROR") and (index is None or index not in s["ended"]):
            if index is not None and _remembered(known, "ended") < STEPS:
                s["ended"].add(index)
            failed = info.get("error") if isinstance(info.get("error"), dict) else None
            back = str(failed.get("message") or failed.get("type") or "error") if failed else str(info.get("output") if info.get("output") is not None else "")
            code = _EXIT.search(back)                                    # a command's own exit code stands in what it gave back; the step is DONE whatever it is
            wrong = state == "ERROR" or bool(failed) or bool(code and code.group(1) != "0") or "Command failed to run" in back[:400]
            back = back.replace("\r\n", "\n")                            # (a command runs in a terminal: its lines end with \r\n)
            out.append(dict(kind="result", text=_short(back, 2000, secrets), error=wrong))
        return out
    if step == "error_message":
        if s["error"] and s["noted"]:                                    # a second error with nothing between: the call was made again, and failed again
            s["again"] += 1
            out.append(dict(kind="retry", status=None, error=s["error"], attempt=s["again"]))
        if not s["error"]:
            s["error"] = "the model call failed or its answer was empty, and the model was asked again (the program's record does not say which)"
        s["noted"] = True
        return out + [dict(kind="other", record="error_message: the program noted an error in the conversation")]
    if step == "system_message":
        return [dict(kind="other", record="system_message: the program told the model something by itself (a command in the background has ended)")]
    if step == "user_input":
        return []
    return [dict(kind="other", record=_short(m, 1500, secrets))]
