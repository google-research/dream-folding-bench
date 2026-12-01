#!/usr/bin/env python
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
"""A program of one's own that is read as `generic-json`: what is read of its closing record, and what the manual tells its author (dfbench/streams.py, agents/README.md).

    python -m pytest tests/test_generic_stream.py        or        python tests/test_generic_stream.py [WORD ...]

No model, no credential, no network. The records are those of a harness that somebody wrote from the documents alone
(one file, one shell tool; its records have the names of Claude Code's and of the benchmark's minimal agent), as its
sessions printed them: one that failed at its first call, one that the program ended at the session's time, one that
ended well. Read as `generic-json`, the first stood on record as a success without last words, the second as ended by
itself, and the program's own turns and cost counted in none of them. Three tests run sessions in the real sandbox and
are skipped without it.

    the closing record            of the three sessions is read: no success, the time limit, the program's turns and cost, its words
    each field                    is read where it is there and of its kind, and no other name says the same
    a program that prints none    is read as before: records without these fields, records that are no closing record, the
                                  kind `text`, the readers of the three programs
    sessions                      are recorded as their closing records say, and the rule for sessions that are run again
                                  reads the words of one that failed; a program without a closing record, or with one as
                                  it was read before, is recorded as before
    the manual                    gives one example of each record and of an event, and the reader reads them as it says; a
                                  session that prints the example is recorded so; what it says of a parser's events holds
"""
import json
import os
import re

import support as T
from dfbench import run as R
from dfbench import session, streams

USAGE = {"input_tokens": 7422, "output_tokens": 639, "total_tokens": 8061, "input": 7422, "cached": 0, "reasoning_tokens": 0, "calls": 4}
NO_CALL = dict.fromkeys(USAGE, 0)
# The closing records of three sessions of that harness, as it printed them (the third with what a trial of its author
# laid over it: a count of turns and a cost under every name he could think of).
FAILED = {"type": "result", "subtype": "error", "is_error": True, "result": 'the endpoint refused the call: HTTP 404: {"error": {"message": "The model `no-such-model` does not exist"}}',
          "num_turns": 0, "tool_calls": 0, "usage": NO_CALL, "duration_ms": 25, "model_pdb": False}
AT_ITS_TIME = {"type": "result", "subtype": "time_limit", "is_error": False, "result": "the session's time was over", "num_turns": 13, "tool_calls": 13,
               "usage": {"input_tokens": 380592, "output_tokens": 26256, "total_tokens": 430148, "input": 67742, "cached": 312850, "reasoning_tokens": 23300, "calls": 13},
               "duration_ms": 598011, "model_pdb": True}
DONE = {"type": "result", "subtype": "success", "is_error": False, "result": "model.pdb holds my model: one ideal helix over the whole chain. I am done.", "num_turns": 4, "tool_calls": 3,
        "usage": USAGE, "duration_ms": 4670, "model_pdb": True, "turns": 44, "total_cost_usd": 0.0111, "cost_usd": 0.0222, "cost": 0.0333}
PLAIN = {"type": "result", "status": "success", "usage": {"total_tokens": 5}}                 # a closing record with what was read of one before: its status and its token counts
EVENT = dict(kind="end", ok=True, usage={"total_tokens": 5}, final="", record="result")      # ... and the event it gave, and gives


def step(k, said, command, output):
    """What the harness prints for one answer of its model that asks for a command: the words, the call, what came back."""
    return [{"type": "text", "text": said}, {"type": "tool_use", "id": f"call_{k}", "name": "shell", "input": {"command": command}},
            {"type": "tool_result", "tool_use_id": f"call_{k}", "content": f"{output}\n[exit code 0, 0.0 s]", "is_error": False}]


INIT = {"type": "init", "program": "myagent", "version": "0.1.0", "tools": ["shell"]}
WORK = (step(0, "I look around first.", "pwd; ls -la", "total 16")
        + step(1, "I write one ideal helix over the whole chain.", "python3 build_helix.py", "model.pdb written: 142 residues, 699 atoms")
        + step(2, "I ask the evaluator about it.", "python3 evaluate/evaluate.py model.pdb", "SUMMARY"))
WAITS = [r for k in range(3) for r in step(k, "I wait.", "sleep 20; echo still here", "still here")]
LAST_WORDS = {"type": "text", "text": "I am done."}


def read(*records, kind="generic-json"):
    """The events that the reader of one session gives for these records, in their order."""
    reader = streams.parser(kind)
    return [e for r in records for e in reader(json.dumps(r) + "\n")]


# ------------------------------------------------------------------------------------------------ the reader
def test_the_closing_record_of_a_program_of_ones_own_is_read():
    """Of a closing record the reader took its status, its token counts and a text under five names, and no more. This
    harness says what it has to say as Claude Code and the minimal agent do, and so its session that failed at the first
    call (exit code 1) was on record as a success without last words; the session it ended at the session's time as
    ended by itself, which no table counted at the time limit; and its turns and its cost stood under no name that was
    read."""
    (failed,), (at_its_time,), (done,) = read(FAILED), read(AT_ITS_TIME), read(DONE)
    assert failed == dict(kind="end", ok=False, usage=NO_CALL, final=FAILED["result"], record="result", turns=0), failed
    assert at_its_time == dict(kind="end", ok=True, usage=AT_ITS_TIME["usage"], final="the session's time was over", record="result", ended="time_limit", turns=13), at_its_time
    assert done == dict(kind="end", ok=True, usage=USAGE, final=DONE["result"], record="result", turns=4, cost_usd=0.0111), \
        f"the turns are `num_turns` and the cost is `total_cost_usd`, not what stands under `turns`, `cost_usd` or `cost`: {done}"
    for record in (FAILED, AT_ITS_TIME, DONE):               # the reader of the published results, kept as it was: each of them a success without words
        assert streams.events_of("generic-json", json.dumps(record)) == [dict(kind="end", ok=True, usage=record["usage"], final="", record="result")], record
    # in a session: what comes before the closing record is read as it was, and the closing record is the last event
    events = read(INIT, *WORK, LAST_WORDS, DONE)
    assert [e["kind"] for e in events] == ["other"] + ["say", "tool", "result"] * 3 + ["say", "end"] and events[-1] == done, events


def test_each_field_of_the_closing_record_is_read_where_it_is_there_and_of_its_kind():
    """The form is small and stated (agents/README.md): six fields, of which the token counts were read before. Each of
    the other five is read by itself; a value that is not of its kind is not read, and ends nothing; and no other name
    says the same."""
    one = lambda **fields: read(dict(PLAIN, **fields))[0]
    assert one() == EVENT
    # is_error: no success where it is true. The status is read as it was, and one of the two is enough for a failure
    assert one(is_error=True) == dict(EVENT, ok=False) and one(is_error=False) == EVENT
    assert one(is_error=True, status="completed")["ok"] is False and one(is_error=False, status="error")["ok"] is False and one(is_error=False, status="completed")["ok"] is True
    # subtype: why the program ended, where it is one of the two words that a session's result has a `stop` for
    assert streams.ENDED == tuple(session.ENDED) == ("time_limit", "loop_check"), "the words of `ended` are those that dfbench/session.py reads of an `end` event"
    for word in streams.ENDED:
        assert one(subtype=word) == dict(EVENT, ended=word), word
    for word in ("success", "error", "max_turns", "stopped", "time limit", "timeout", "TIME_LIMIT", "", None, True, 7, ["time_limit"], {"time_limit": True}):
        assert one(subtype=word) == EVENT, f"subtype {word!r}"
    # num_turns, total_cost_usd: numbers, as a session's result takes them
    assert one(num_turns=12) == dict(EVENT, turns=12) and one(total_cost_usd=0.31) == dict(EVENT, cost_usd=0.31)
    assert one(num_turns=0, total_cost_usd=0.0) == dict(EVENT, turns=0, cost_usd=0.0)
    assert session._count(12) == 12 and session._count(0.31) == 0.31
    for no_number in ("12", None, True, False, -1, -0.5, [12], {"n": 12}, float("nan"), float("inf"), 1e15, 10 ** 400):
        assert one(num_turns=no_number) == EVENT and one(total_cost_usd=no_number) == EVENT, f"{no_number!r} is no count of turns and no cost"
        assert session._count(no_number) is None, f"a session's result takes {no_number!r} for a number, and the reader for none"
    # result: the last words, where the record has no text under the names that were read before
    assert one(result="The model is written.") == dict(EVENT, final="The model is written.")
    for name in ("text", "content", "message", "aggregated_output", "output"):
        assert one(result="the closing words", **{name: "a text"}) == dict(EVENT, final="a text"), name
    for no_text in ("", None, 5, True, ["words"], {"text": "words"}):
        assert one(result=no_text) == EVENT, f"result {no_text!r}"
    long = one(result="x" * 30000)["final"]
    assert long.startswith("x" * 20000) and long.endswith("[10000 more characters]"), "the last words are cut as the other readers cut them"
    # all five at once; and the names of an event, and others the author of the harness tried, say nothing
    assert one(is_error=True, subtype="time_limit", num_turns=3, total_cost_usd=1.5, result="words") == dict(EVENT, ok=False, ended="time_limit", turns=3, cost_usd=1.5, final="words")
    assert one(ok=False, success=False, ended="time_limit", turns=44, cost_usd=0.0222, cost=0.0333, final="words") == EVENT


def test_a_program_that_prints_no_such_record_is_read_as_before():
    """Whatever has none of the five fields is read as the reader of the published results reads it, and what makes a
    record the closing one is as it was (its type holds `result`, and it has `usage`, `stats` or `status`): the fields
    in any other record say nothing."""
    records = [
        {"type": "message", "text": "I begin."}, {"type": "text", "text": "I look around first."}, {"type": "thinking", "text": "A helix first."},
        {"type": "tool_call", "name": "shell", "args": {"cmd": "ls"}}, {"type": "tool_use", "name": "shell", "input": {"command": "ls"}}, {"type": "step", "command": "ls"},
        {"type": "tool_result", "output": "a b"}, {"type": "tool_result", "content": "x", "is_error": True}, {"type": "init", "tools": ["shell"]}, {"type": "ping"},
        PLAIN, {"type": "result", "status": "error", "text": "it failed"}, {"type": "result", "stats": {"n": 1}},
        {"type": "session.result", "status": "completed", "usage": {}, "item": {"text": "done"}},
        # records of somebody's own design: the messages of the chat interface, and an event of his own at the end
        {"role": "assistant", "content": "I look around first."}, {"role": "tool", "tool_call_id": "call_0", "content": "total 16"},
        {"event": "done", "status": "success", "message": "I am done.", "turns": 4, "commands": 3, "tokens": USAGE},
        # the five fields in records that are no closing record
        {"type": "result", "subtype": "time_limit", "is_error": True, "result": "it failed", "num_turns": 2, "total_cost_usd": 0.1},
        {"type": "tool_result", "content": "x", "subtype": "time_limit", "is_error": True, "num_turns": 2, "total_cost_usd": 0.1, "result": "words"},
        {"type": "text", "text": "x", "subtype": "time_limit", "is_error": True, "num_turns": 2, "total_cost_usd": 0.1, "result": "words"},
    ]
    kinds = []
    for record in records:
        line = json.dumps(record)
        assert streams.parser("generic-json")(line) == streams.events_of("generic-json", line), record
        kinds.append(streams.events_of("generic-json", line)[0]["kind"])
    assert kinds == ["say", "say", "say", "tool", "tool", "tool", "result", "result", "other", "other", "end", "end", "end", "end", "say", "say", "say", "other", "result", "say"], kinds
    for line in ("plain words\n", "\n", "{not JSON\n"):
        assert streams.parser("generic-json")(line) == streams.events_of("generic-json", line), line
    # the kind `text` and the readers of the three programs read a record that has the fields as they did
    for record in (FAILED, AT_ITS_TIME, DONE):
        line = json.dumps(record)
        assert streams.parser("text")(line) == streams.events_of("text", line) == streams.events_of("generic-json", line), record
        for kind in ("claude", "gemini", "codex"):
            assert streams.parser(kind)(line) == streams.events_of(kind, line), (kind, record)


# ------------------------------------------------------------------------------------------------ sessions
PRINTS = "import json, sys\nfor record in json.loads(%r):\n    print(json.dumps(record), flush=True)\nsys.exit(%d)\n"


def sessions(name, files=None, **description):
    """-> a function that runs one session of a made-up description (read as `generic-json`, or as `description` says)
    whose program prints the records it is given and ends with an exit code, and returns the session's result and the
    events of its timeline. files: what lies beside the description."""
    T.needs_sandbox()
    d = T.scratch(name)
    agent = os.path.join(d, "agents", "prints")
    os.makedirs(agent)
    with open(os.path.join(agent, "agent.json"), "w") as f:
        json.dump(dict(T.read_json(os.path.join(T.PROBE, "agent.json")), endpoints={"none": {}}, **dict(dict(stream="generic-json"), **description)), f)
    for file, text in (files or {}).items():
        with open(os.path.join(agent, file), "w") as f:
            f.write(text)
    count = iter(range(1000))

    def run(records, code=0):
        res, lines, wd = T.probe(d, PRINTS % (json.dumps(records), code), session=f"t{next(count):03d}", agent=agent)
        assert [json.loads(x) for x in lines] == records, "the session printed the records it was given"
        run.trace = wd + ".trace"                            # (of the session just run, for what else a test asks of it)
        return res, T.read_jsonl(run.trace + "/events.jsonl")

    return run


def test_sessions_are_recorded_as_their_closing_records_say():
    """The three sessions again, each printed by a program in the sandbox of a session. A session's result holds what its
    reader gave (dfbench/session.py takes it as it took it before): `ok`, the last words, `stop`, the turns, the cost.
    And the rule for sessions that are run again (dfbench/run.py) gets to the words of a session that failed."""
    run = sessions("generic_sessions")
    res, events = run([INIT, FAILED], code=1)
    assert (res["ok"], res["final"], res["stop"], res["turns"], res["exit_code"]) == (False, FAILED["result"], "ended", 0, 1), f"the session that failed at its first call: {res}"
    res, events = run([INIT, *WAITS, AT_ITS_TIME])
    assert (res["stop"], res["turns"], res["final"], res["tokens"]) == ("time limit", 13, "the session's time was over", AT_ITS_TIME["usage"]), \
        f"the session that its program ended at the session's time: {res}"
    assert events[-1]["ended"] == "time_limit" and sum(e["kind"] == "tool" for e in events) == 3, "the turns are the program's count, not the tool calls of the timeline"
    res, events = run([INIT, *WORK, LAST_WORDS, DONE])
    assert (res["ok"], res["stop"], res["turns"], res["cost_usd"], res["cost_from"], res["final"]) == (True, "ended", 4, 0.0111, "the program", DONE["result"]), \
        f"the session that ended well: {res}"
    # the rule for sessions that are run again reads the words such a session closes with (docs/rules.md gives them). A session
    # of this program that had lost its model was the agent's own end whatever it said: its closing record stood as a success
    lost = dict(FAILED, result="Connection error: the endpoint failed 8 times in a row: URLError: <urlopen error [Errno 111] Connection refused>")
    res, events = run([INIT, lost], code=1)
    assert R.ending(run.trace, res) == ("infrastructure", "the connection to the model failed"), f"a session that closed with the words of a broken connection: {R.ending(run.trace, res)}"
    res, events = run([INIT, FAILED], code=1)
    assert R.ending(run.trace, res) == ("agent", ""), "an end with other words is the agent's own"
    # a program that prints no closing record, and one whose closing record holds what was read of one before: as before
    res, events = run([INIT, *WORK, LAST_WORDS])
    assert (res["ok"], res["stop"], res["turns"], res["cost_usd"], res["cost_from"], res["tokens"], res["final"]) == (True, "ended", 3, None, None, None, "I am done."), res
    assert [e["kind"] for e in events] == ["other"] + ["say", "tool", "result"] * 3 + ["say"]
    res, events = run([INIT, *WORK, LAST_WORDS], code=1)
    assert (res["ok"], res["stop"], res["turns"], res["final"]) == (False, "no closing record", 3, "I am done."), res
    res, events = run([INIT, *WORK, LAST_WORDS, PLAIN])
    assert (res["ok"], res["stop"], res["turns"], res["cost_usd"], res["tokens"], res["final"]) == (True, "ended", 3, None, {"total_tokens": 5}, "I am done."), res
    assert {k: v for k, v in events[-1].items() if k != "t"} == EVENT, events[-1]


# ------------------------------------------------------------------------------------------------ the manual
def manual():
    """agents/README.md, "What the program prints": -> (the section as one line, its code blocks line by line, the section)."""
    with open(os.path.join(T.REPO, "agents", "README.md"), encoding="utf-8") as f:
        section = f.read().split("### What the program prints", 1)[1].split("\n## ", 1)[0]
    return " ".join(section.split()), [b.strip("\n").split("\n") for b in section.split("```")[1::2]], section


def test_the_manual_gives_one_example_of_each_record_and_the_reader_reads_it_so():
    """What a program must print stood nowhere a user reads: the manual had no record in it, and sent its reader to a
    source file for what an event is. Somebody who followed it printed records of his own design, and found by seventy
    trial sessions which names are read. The manual's examples are read here by the reader itself."""
    said, blocks, section = manual()
    assert len(blocks) == 2 and len(blocks[0]) == 4 and len(blocks[1]) == 1, "a session in four records, and its closing record as an event"
    records = [json.loads(x) for x in blocks[0]]
    say, tool, result, end = events = read(*records)
    assert [e["kind"] for e in events] == ["say", "tool", "result", "end"], "one example of each kind of record that is read"
    assert say["text"] == records[0]["text"] and (tool["name"], json.loads(tool["input"])) == (records[1]["name"], records[1]["input"]) and result["text"] == records[2]["content"]
    # the closing record: every field the manual lists is in its example, and is read
    closing = records[3]
    listed = re.findall(r"^- `(\w+)`", section, re.M)
    assert listed == ["is_error", "subtype", "result", "num_turns", "total_cost_usd", "usage"] and set(listed) < set(closing), \
        f"the fields the manual lists for the closing record: {listed}"
    assert end == dict(kind="end", ok=True, usage=closing["usage"], final=closing["result"], record="result", turns=closing["num_turns"], cost_usd=closing["total_cost_usd"]), end
    other = dict(is_error=True, subtype="time_limit", result="other words", num_turns=closing["num_turns"] + 1, total_cost_usd=closing["total_cost_usd"] * 2, usage={"total_tokens": 1})
    for name in listed:
        assert read(dict(closing, **{name: other[name]}))[0] != end, f"`{name}` of the manual's example is not read"
    counts = closing["usage"]                                # the token counts under the four names a cost is worked out from
    assert set(counts) == {"input", "cached", "input_tokens", "total_tokens"} and counts["input"] + counts["cached"] == counts["input_tokens"] < counts["total_tokens"], counts
    for word in streams.ENDED:                               # the two words of `subtype` and of `ended`, and what a session's result then says
        assert f"`{word}`" in said and f"`{session.ENDED[word]}`" in said and f'`"ended": "{word}"`' in said, word
    assert "Any other word is not read" in said and "no other value of `ended` is read" in said
    assert read(dict(closing, subtype="time limit"))[0] == end, "a word that is none of the two"
    # the same closing record as a parser of one's own gives it: the manual's event is the reader's own for the manual's record
    (given,) = json.loads(blocks[1][0])
    assert given == {k: v for k, v in end.items() if k != "record"} and streams._kept(dict(given)) == given, given


def test_a_session_that_prints_the_manuals_example_is_recorded_as_the_manual_says():
    """The four records of the manual, printed by a program in the sandbox of a session: its result holds what the
    manual says is read of them. And the same session closed in the other ways the manual names: as a failure, at the
    session's time, by the program's own loop check, and without a closing record."""
    said, blocks, section = manual()
    records = [json.loads(x) for x in blocks[0]]
    closing = records[3]
    run = sessions("generic_manual")
    res, events = run(records)
    assert [e["kind"] for e in events] == ["say", "tool", "result", "end"], events
    assert (res["ok"], res["stop"], res["turns"], res["cost_usd"], res["cost_from"], res["tokens"], res["final"]) == \
        (True, "ended", closing["num_turns"], closing["total_cost_usd"], "the program", closing["usage"], closing["result"]), res
    # the same session closed as a failure, and closed at the session's time: the two fields the example has as a success
    res, events = run(records[:3] + [dict(closing, is_error=True, subtype="error", result="the model endpoint could not be reached")], code=1)
    assert (res["ok"], res["stop"], res["final"]) == (False, "ended", "the model endpoint could not be reached"), res
    for word in streams.ENDED:
        res, events = run(records[:3] + [dict(closing, subtype=word)])
        assert (res["stop"], res["ok"]) == (session.ENDED[word], True) and f"`{session.ENDED[word]}`" in said, (word, res)
    # without a closing record, as the manual says of it
    assert "A program that prints no closing record is recorded without one: a success where it ended with exit code 0, its turns its tool calls, " \
           "its last words the last thing the agent said, no tokens and no cost." in said
    res, events = run(records[:3] + [records[0]])
    assert (res["ok"], res["turns"], res["final"], res["tokens"], res["cost_usd"]) == (True, 1, records[0]["text"], None, None), res


GIVES = '''import json


def events(line):
    """A line holds the events it stands for: {"give": [event, ...]}."""
    return json.loads(line)["give"]
'''


def test_what_the_manual_says_of_the_events_of_a_parser_holds_in_a_session():
    """The manual names the kinds and fields of the events a parser of one's own gives, and what else is read of one. A
    parser that gives the events its lines hold, in sessions: pieces of a message, an event with a time of its own, the
    counts so far, a closing record at the session's time, and values of `ended` that are none."""
    said, blocks, section = manual()
    for words in ('`"delta": true` on a `say` marks a piece of a message, and the pieces are joined',
                  'an `end` event with `"so_far": true` only keeps the counts so far and is no closing record', "No event holds a `t`, the trace's own time",
                  "A line the parser fails on stands in the timeline as `other`, with the fault, and the session goes on",
                  "The `input` of a tool call is a text, an object as its JSON"):
        assert words in said, f"agents/README.md, What the program prints: {words!r} is not said"
    for kind, fields in dict(say=["text"], think=["text", "seconds"], tool=["name", "input"], result=["text", "error"], retry=["status", "error", "attempt"], other=["record"],
                             end=["ok", "turns", "cost_usd", "usage", "final", "error"]).items():
        assert (f"`{kind}` (" in said or f"`{kind}` for the closing record" in said) and all(f"`{x}`" in said for x in fields), f"the manual does not name the kind {kind} with {fields}"
    run = sessions("generic_parser", files={"gives.py": GIVES}, stream="gives.py:events")
    give = lambda *events: {"give": list(events)}
    so_far = dict(kind="end", ok=False, so_far=True, turns=1, usage={"total_tokens": 9}, final="")
    lines = [give(dict(kind="say", text="I build ", delta=True)), give(dict(kind="say", text="a model.", delta=True)),
             give(dict(kind="tool", name="shell", input=json.dumps({"command": "ls"}))), give(dict(kind="result", text="model.pdb", error=False)),
             give(dict(kind="say", text="late", t=1.5)), give(dict(kind="say", text="I go on.")), give(so_far)]
    res, events = run(lines + [give(dict(kind="end", ok=False, ended="time_limit", turns=2, usage={"total_tokens": 20}, final="the session's time was over"))])
    assert [e["kind"] for e in events] == ["say", "tool", "result", "other", "say", "end", "end"] and events[0]["text"] == "I build a model.", events
    assert events[3]["reader"].startswith("ValueError") and events[4]["text"] == "I go on.", "an event with a `t` is a fault of its parser, and the session goes on"
    assert (res["stop"], res["turns"], res["tokens"], res["final"], res["ok"]) == ("time limit", 2, {"total_tokens": 20}, "the session's time was over", False), res
    # a session that is cut off after the counts so far keeps them, and has no closing record
    res, events = run(lines, code=1)
    assert (res["stop"], res["turns"], res["tokens"], res["ok"]) == ("no closing record", 1, {"total_tokens": 9}, False), res
    # a value of `ended` that is none of the two is not read: such a session ended by itself
    for value in ("time limit", "timeout", True):
        res, events = run(lines + [give(dict(kind="end", ok=True, ended=value, turns=2, usage={}, final="done"))])
        assert (res["stop"], res["ok"]) == ("ended", True) and events[-1]["ended"] == value, (value, res)


if __name__ == "__main__":
    T.main(globals())
