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
"""What `opencode run --format json` prints -> events of the benchmark's timeline (seen with opencode 1.19.6).

    events(line) -> [event]            named in agent.json as "stream": "stream.py:events"; dfbench/streams.py says what an event is
    events(line, memory) -> [event]    the same for a caller that reads several sessions with this file loaded once: `memory` is
                                       a dict of the caller's, one for each session, empty before the session's first line

opencode prints one JSON record per line, each with the id of its own session ("sessionID"):

    {"type": "text",        "part": {"text"}}                                      what the agent says, when a piece of text is complete
    {"type": "reasoning",   "part": {"text", "time": {"start", "end"}}}            its reasoning as far as the provider shows it (only with --thinking)
    {"type": "tool_use",    "part": {"tool", "state": {"status": "completed" | "error", "input", "output" | "error"}}}
                                                                                   ONE record per tool call, printed when the call has ended
    {"type": "step_start"}, {"type": "step_finish", "part": {"reason", "cost", "tokens": {"input", "output", "reasoning", "cache": {"read", "write"}}}}
                                                                                   one call of the model
    {"type": "error",       "error": {"name", "data": {"message", "statusCode"}}}  the session ended with an error

It prints no closing record. A session that ends by itself ends with the step_finish of a model call that asked for no
tool ("reason": "stop"); a session that is cut off at the time limit ends with whatever came last. So every step_finish
becomes an `end` event that holds the counts of the whole session up to there, and the last one stands (dfbench/session.py
takes the last): a session that was cut off keeps the tokens of the model calls it had finished. `ok` is true only for the
step_finish that ends a session by itself. The `end` event of a call after which opencode goes on (it asked for a tool, or
gave no reason for its end: opencode then asks the model again) says `so_far`: it keeps the counts and is no closing record,
and the rule that looks for the error a program closed with passes over it. An `end` event that ends a session and not
well (an `error` record; an answer that was cut or stopped) holds what opencode says of the end twice: in `final`, after
the agent's last message where there is one, and alone in `error`. The rule that reads why a session ended (one whose
connection failed is run again) reads `error`, where the agent's last message does not stand.

The token counts are opencode's own, summed over the model calls, under the names the benchmark's cost rule reads:
`input` = tokens that were not read from the provider's cache (cache writes included), `cached` = read from the cache,
`input_tokens` = both, `output_tokens` = answer and reasoning, `total_tokens` = everything. opencode reports a cost only
for a model whose prices its configuration names; the description names none, so the cost is left to that rule
(dfbench/prices.json) and is absent for a model that has no entry there.

One session, one memory. The counts of a session lie in one dict, and no two sessions share one: when they did, the
records of two sessions that named no session id were counted together. `events(line)` keeps the dict of this file
itself, which is one session's where the file is loaded anew for every session (dfbench/streams.py); a caller that
keeps the file loaded gives every session a dict of its own (`events(line, memory)`). At most SESSIONS ids of opencode
are remembered for one session of the benchmark, which is one of them: a process of a session can print records of its
own making into what opencode prints, and a record of an id past the bound is read as one of which nothing is remembered.
So is a record with an id that is no text of at most KEY characters (opencode's own are far shorter); and of the last
message of a session the first HELD characters are remembered. (The bound was a count of ids at first: an id and a
message of megabytes each were remembered for each of them.)
"""
import json

_ONE = {}                                            # what is remembered of the ONE session this file was loaded for (events(line) without a memory)
SESSIONS = 16                                        # ids of opencode's own sessions whose counts are remembered for one session of the benchmark
KEY = 200                                            # characters of an id of opencode's that a session is remembered by
HELD = 1 << 20                                       # characters of the last message of a session that are remembered (a closing record keeps 20,000 of them)


def _short(x, n):
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + f" ... [{len(s) - n} more characters]"


def _closing(s, ok, final=None):
    """The counts of a session so far as a closing record."""
    c = s["tokens"]
    usage = dict(input=c["input"] + c["cache_write"], cached=c["cached"], cache_write=c["cache_write"], output=c["output"], reasoning=c["reasoning"],
                 input_tokens=c["input"] + c["cache_write"] + c["cached"], output_tokens=c["output"] + c["reasoning"], model_calls=s["calls"])
    usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
    return dict(kind="end", ok=ok, turns=s["tools"], cost_usd=round(s["cost"], 6) if s["cost"] else None, usage=usage,
                final=_short(final if final is not None else s["said"], 20000))


def events(line, memory=None):
    known = (_ONE if memory is None else memory).setdefault("sessions", {})  # opencode's own id of a session -> the counts so far
    try:
        m = json.loads(line)
    except ValueError:                                                   # not a record: a notice of the program itself (it prints its crashes as plain text)
        return [dict(kind="other", record=_short(line.rstrip("\n"), 1500))] if line.strip() else []
    if not isinstance(m, dict):
        return []
    kind, part = m.get("type"), m.get("part") if isinstance(m.get("part"), dict) else {}
    new = dict(tools=0, calls=0, cost=0.0, said="", tokens=dict(input=0, cached=0, cache_write=0, output=0, reasoning=0))
    who = m.get("sessionID")
    named = who is None or (isinstance(who, str) and len(who) <= KEY)    # (records without an id are one session's; an id that is no short text is remembered by nothing)
    s = known.setdefault(who, new) if named and (who in known or len(known) < SESSIONS) else new
    if kind == "text":
        text = str(part.get("text") or "")
        if not text.strip():
            return []
        s["said"] = text[:HELD]
        return [dict(kind="say", text=_short(text, 4000))]
    if kind == "reasoning":
        t = part.get("time") if isinstance(part.get("time"), dict) else {}
        seconds = round(max(0.0, ((t.get("end") or 0) - (t.get("start") or 0)) / 1000), 1) if t.get("end") and t.get("start") else 0.0
        return [dict(kind="think", text=_short(str(part.get("text") or ""), 4000), seconds=seconds)]
    if kind == "tool_use":                                               # the call and what came back are one record: two events
        state = part.get("state") if isinstance(part.get("state"), dict) else {}
        failed = state.get("status") == "error"
        s["tools"] += 1
        back = state.get("error") if failed else state.get("output")     # (a picture a tool read is in "attachments", which is not copied: the trace keeps the line itself)
        return [dict(kind="tool", name=part.get("tool"), input=_short(state.get("input") if state.get("input") is not None else {}, 4000)),
                dict(kind="result", text=_short(back if back is not None else "", 2000), error=failed)]
    if kind == "step_finish":
        tokens = part.get("tokens") if isinstance(part.get("tokens"), dict) else {}
        cache = tokens.get("cache") if isinstance(tokens.get("cache"), dict) else {}
        counts = (("input", tokens.get("input")), ("output", tokens.get("output")), ("reasoning", tokens.get("reasoning")), ("cached", cache.get("read")),
                  ("cache_write", cache.get("write")))
        for name, n in counts:
            s["tokens"][name] += n if isinstance(n, (int, float)) and n > 0 else 0
        s["calls"] += 1
        s["cost"] += part.get("cost") if isinstance(part.get("cost"), (int, float)) else 0.0
        reason = str(part.get("reason") or "")
        # "tool-calls" and "unknown": the session goes on (opencode asks the model again), and the event is marked as the counts
        # so far. Anything else ends it; only "stop" is the model ending its own answer ("length": the answer was cut at
        # the output limit; "content-filter": the provider stopped it).
        if reason == "stop":
            return [dict(_closing(s, ok=True), record="step_finish")]
        if reason in ("tool-calls", "unknown"):
            return [dict(_closing(s, ok=False), so_far=True, record="step_finish")]
        words = _short(f"the model's answer ended with `{reason}`", 2000)
        return [dict(_closing(s, ok=False, final=f"{s['said']}\n[opencode: {words}]".strip()), error=words, record="step_finish")]
    if kind == "error":                                                  # the address of the session's gateway stands in the record's metadata: only the words are kept
        err = m.get("error") if isinstance(m.get("error"), dict) else {}
        data = err.get("data") if isinstance(err.get("data"), dict) else {}
        words = " ".join(str(x) for x in (err.get("name"), data.get("statusCode"), data.get("message")) if x not in (None, "")) or "error"
        return [dict(_closing(s, ok=False, final="opencode: " + words), error=_short(words, 2000), record="error")]
    if kind == "step_start":
        return []
    return [dict(kind="other", record=_short(m, 1500))]
