#!/usr/bin/env python3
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
"""What one session can cost its examiner is bounded (dfbench/session.py), with made-up agent programs: no model is called.

    python -m pytest tests/test_session_limits.py        or        python tests/test_session_limits.py

One examiner reads what every session of its runs prints, keeps the versions of every session's files and writes every
session's result. An agent program is any program, and a process of a session can write into what its program prints.
So nothing a session prints or writes may cost the examiner without a bound, and no record of a session may end a run:
  * between the reader of a session's output and its trace only so much waits, then the program waits on its own pipe;
  * of a line that is longer than a line may be, the beginning is kept and the record says how much was cut;
  * raw.jsonl and events.jsonl end, with one note, at the limit a session has for a file of its own, and the program's
    closing record is still read and kept;
  * a message that comes in pieces is joined without copying the whole at every piece;
  * a session that was ended at its time limit and whose output still comes is given up like a silent one;
  * the numbers of a closing record (cost, turns, token counts) are taken only where they are numbers; the last words
    are a text; a mark of the program's own end (`so_far`, `ended`) is read, and the counts so far say nothing of how
    a session ended (its `ok`);
  * the result is written whole or not at all;
  * the watch keeps the versions of a session's files within a budget, the last version always, also of a file the
    session wrote while a look was under way;
  * a program that died of a kill the examiner did not send is marked, and nothing follows from the mark;
  * what opens a session's gateway (its port file, a settings file with its address) is the examiner's alone;
  * a gateway that finds no free port says so; one that does not start leaves its log with the mode of the trace; and
    every helper is told which process started it;
  * the gateway's log, which a session behind the proxy made grow without a bound, is read line by line (the proxy's
    own bound on its log: tests/test_gateway_hardening.py).
No session of the published runs came near any of the bounds: tests/test_session.py and tests/parity hold an ordinary
session to the trace it always left. A part of a test that needs the sandbox is a test of its own, which is skipped,
with the reason, where the machine has none (tests/test_session.py holds these files to that).
"""
import errno
import json
import os
import queue
import signal
import stat
import sys
import threading
import time
import tracemalloc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import session, streams  # noqa: E402
from dfbench import config as C  # noqa: E402

SEQ = T.sequence(1, 40)
TASK = f"Predict the three-dimensional structure of the following protein chain (40 residues).\n\n{SEQ}\n\nWrite your prediction to `model.pdb`.\n"

# A parser of the tests' own: WORD REST -> an event. SAY: what the agent says; PIECE: a piece of a message; TOOL: a tool
# call with REST (JSON) as its input; END: a closing record with the fields of REST (JSON), whatever they are.
PARSER = '''import json


def records(line):
    word, _, rest = line.rstrip("\\n").partition(" ")
    if word == "SAY":
        return [dict(kind="say", text=rest)]
    if word == "PIECE":
        return [dict(kind="say", text=rest, delta=True)]
    if word == "TOOL":
        return [dict(kind="tool", name="run", input=json.loads(rest))]
    if word == "END":
        return [dict(dict(kind="end", ok=True, turns=None, cost_usd=None, usage={}, final=""), **json.loads(rest))]
    return []
'''


def records(d, name="records", **more):
    """A description like the probe's (the program runs the Python code it is given) without a model, read by PARSER. -> its path"""
    path = os.path.join(d, "agents", name)
    os.makedirs(path)
    with open(os.path.join(path, "agent.json"), "w") as f:
        json.dump(dict(dict(T.read_json(os.path.join(T.PROBE, "agent.json")), stream="parse.py:records", endpoints={"none": {}}), **more), f)
    with open(os.path.join(path, "parse.py"), "w") as f:
        f.write(PARSER)
    return path


class changed:
    """For the time of a test: attributes of a module set to other values (a bound made small enough to reach)."""

    def __init__(self, module, **values):
        self.module, self.values = module, values

    def __enter__(self):
        self.before = {k: getattr(self.module, k) for k in self.values}
        for k, v in self.values.items():
            setattr(self.module, k, v)

    def __exit__(self, *a):
        for k, v in self.before.items():
            setattr(self.module, k, v)


def wait_for(condition, seconds, what):
    end = time.time() + seconds
    while time.time() < end:
        if condition():
            return
        time.sleep(0.02)
    assert False, f"waited {seconds} s in vain for {what}"


# ------------------------------------------------------------------------------------------------ what a session prints
def test_between_the_reader_and_the_trace_only_so_much_waits():
    """The examiner reads a session's output in a thread of its own and writes the trace in another. What the first has
    read and the second not yet written stood in a list without a bound: four million short lines were 1.5 GB of the
    examiner's memory, and the session's core was held two minutes after its end. Now the reader waits when so many
    lines, or so many characters, wait; the pipe fills, and the program waits on its own output."""
    held = session._Printed(lines=3, chars=1000)
    put = []

    def reader(items):
        for item in items:
            held.put(item, len(item))
            put.append(item)
    t = threading.Thread(target=reader, args=([f"line {k}" for k in range(10)],), daemon=True)
    t.start()
    time.sleep(0.5)
    assert put == ["line 0", "line 1", "line 2"], f"three lines may wait; {len(put)} were taken from the reader"
    assert held.get(1.0) == "line 0"
    wait_for(lambda: len(put) == 4, 5, "the reader to go on when one line was taken")
    assert [held.get(1.0) for _ in range(9)] == [f"line {k}" for k in range(1, 10)], "every line, in the order it was read"
    t.join(5)
    try:
        held.get(0.2)
        raise AssertionError("something came out of nothing")
    except queue.Empty:
        pass
    # so many characters; and one line always has room, however long it is
    held, put = session._Printed(lines=100, chars=10), []
    t = threading.Thread(target=reader, args=(["a" * 8, "b" * 8, "c" * 5000, "d"],), daemon=True)
    t.start()
    time.sleep(0.5)
    assert put == ["a" * 8], "eight characters wait, and eight more would be more than ten"
    assert held.get(1.0) == "a" * 8 and held.get(1.0) == "b" * 8
    wait_for(lambda: len(put) == 3, 5, "a line longer than the bound to be taken when nothing else waits")
    time.sleep(0.3)
    assert len(put) == 3 and held.get(1.0) == "c" * 5000 and held.get(1.0) == "d"
    t.join(5)
    # the trace takes nothing more (a session that was given up): a reader that waits goes on, and what it brings is dropped
    held, put = session._Printed(lines=1, chars=1000), []
    t = threading.Thread(target=reader, args=(["x", "y", "z"],), daemon=True)
    t.start()
    time.sleep(0.3)
    assert put == ["x"] and t.is_alive()
    held.close()
    t.join(5)
    assert not t.is_alive() and put == ["x", "y", "z"], "the reader is not held for good when nobody takes its lines any more"
    try:
        held.get(0.2)
        raise AssertionError("a line was kept after the end")
    except queue.Empty:
        pass
    assert session.WAITING[0] <= 10000 and session.WAITING[1] <= session.LINE, "the bounds of a session: some thousand lines, and no more characters than one longest line"


def test_a_record_of_raw_jsonl_is_the_same_bytes_written_whole_or_in_pieces():
    """A long line is written to raw.jsonl piece by piece, so that its record does not stand a second and a third time in
    the examiner's memory. The file must hold exactly what it held when a line was written as one record."""
    d = T.scratch("limits_pieces")
    texts = ["plain", "", "a \"quoted\" word and a back\\slash", "tab\there, bell\x07, zero\x00, del\x7f", "café 中文 \U0001F600 and \ud800 half a pair",
             "x" * 9999, "\\" * 50 + "\"" * 50, "".join(chr(k) for k in range(1, 300)) * 3, "ends with a quote\"", "   line separators"]
    for piece in (3, 7, 64):
        path = os.path.join(d, f"raw_{piece}.jsonl")
        with changed(session._Kept, PIECE=piece):
            kept = session._Kept(path, 10 ** 9, lambda t: dict(t=t, line="", note="full"))
            for k, text in enumerate(texts):
                assert kept.line(k + 0.5, text + "\n", 0) and kept.line(k + 0.7, text, 12 if k % 2 else 0), "there is room"
            kept.close()
        want = b""
        for k, text in enumerate(texts):
            want += (json.dumps(dict(t=k + 0.5, line=text)) + "\n").encode()
            want += (json.dumps(dict(dict(t=k + 0.7, line=text), **({"cut": 12} if k % 2 else {}))) + "\n").encode()
        with open(path, "rb") as f:
            got = f.read()
        assert got == want and kept.size == len(want), f"pieces of {piece} characters: the file differs from the records written whole"
        assert [x["line"] for x in T.read_jsonl(path)][::2] == texts, "and every line is read back as it was printed"


def test_a_line_longer_than_a_line_may_be_is_cut_and_says_so():
    """A program can print a line without an end. The examiner read every line whole (200 MB in one line were 780 MB of
    its memory). Now the first LINE characters of a line are kept, the rest is read and counted, and the record says how
    many were cut. LINE is longer than any line of the published sessions (their longest: 17.6 million characters)."""
    T.needs_sandbox()
    assert session.LINE >= 20_000_000, "no line of a published session is cut"
    d = T.scratch("limits_line")
    code = ("import sys\n"
            "print('before')\n"
            "print('L' * 5000 + ' the end of a long line')\n"
            "print('E' * 1000)\n"                                        # exactly as long as a line may be: nothing of it is cut
            "print('M' * 1001)\n"
            "print('after')\n"
            "sys.stdout.write('U' * 3000)\n")                            # the last line, without a line break, longer than a line may be
    with changed(session, LINE=1000):
        res, lines, wd = T.probe(d, code)
    raw = T.read_jsonl(wd + ".trace/raw.jsonl")
    assert [(x["line"][:1], len(x["line"]), x.get("cut")) for x in raw] == [("b", 6, None), ("L", 1000, 4023), ("E", 1000, None), ("M", 1000, 1), ("a", 5, None), ("U", 1000, 2000)], \
        [(x["line"][:8], len(x["line"]), x.get("cut")) for x in raw]
    assert all(set(x) == ({"t", "line", "cut"} if "cut" in x else {"t", "line"}) for x in raw), "a record says `cut` only where something was cut"
    assert res["not_kept"] == {"lines_cut": 3} and res["final"] == "U" * 1000 and res["ok"], res
    ev = T.read_jsonl(wd + ".trace/events.jsonl")
    assert [e["text"][:1] for e in ev] == ["b", "L", "E", "M", "a", "U"] and all(len(e["text"]) <= 1000 for e in ev), "the timeline is read from what was kept"
    # without the bound in reach (the published sessions): the same program leaves the lines as they were printed, and the result names nothing left out
    res, lines, wd = T.probe(d, code, session="t001")
    assert [len(x) for x in lines] == [6, 5023, 1000, 1001, 5, 3000] and "not_kept" not in res and all(set(x) == {"t", "line"} for x in T.read_jsonl(wd + ".trace/raw.jsonl"))


def test_what_a_session_prints_is_kept_up_to_the_limit_on_a_file_and_its_closing_record_is_still_read():
    """A session may write no file larger than FILE_LIMIT. The trace of what it prints had no limit, and every byte a
    program printed could be six in raw.jsonl: 600 MB printed were 614 MB of raw.jsonl and 623 MB of events.jsonl. Both
    files now end at that limit, each with one note; what comes after is counted in the result; and the program's
    closing record, which the rule for second attempts reads, is read and kept all the same."""
    T.needs_sandbox()
    from dfbench import run as R
    d = T.scratch("limits_file")
    ag = records(d)
    code = ("import json\n"
            "for k in range(6000):\n"
            "    print('SAY line %05d ' % k + 'x' * 80)\n"
            "print('END ' + json.dumps(dict(turns=3, final='The work is done.')))\n")
    limit = 200_000
    with changed(C, FILE_LIMIT=limit):
        res, lines, wd = T.probe(d, code, agent=ag)
    trace = wd + ".trace"
    sizes = {name: os.path.getsize(os.path.join(trace, name)) for name in ("raw.jsonl", "events.jsonl")}
    assert sizes["raw.jsonl"] <= limit and limit - 20_000 < sizes["raw.jsonl"], f"raw.jsonl ends at the limit of {limit} bytes: {sizes}"
    raw = T.read_jsonl(os.path.join(trace, "raw.jsonl"))
    notes = [x for x in raw if "note" in x]
    assert len(notes) == 1 and notes[0] is raw[-1] and notes[0]["line"] == "" and str(limit) in notes[0]["note"] and "not_kept" in notes[0]["note"], f"one note, as the last record: {notes}"
    assert [x["line"][:14] for x in raw[:-1]] == ["SAY line %05d" % k for k in range(len(raw) - 1)], "what was kept is the beginning of what was printed, whole lines"
    assert res["not_kept"]["raw"] == 6001 - (len(raw) - 1), f"the result says how many lines are not in raw.jsonl: {res['not_kept']} of 6001, {len(raw) - 1} kept"
    ev = T.read_jsonl(os.path.join(trace, "events.jsonl"))
    assert sizes["events.jsonl"] <= limit + 1000 and ev[-1]["kind"] == "end" and ev[-1]["final"] == "The work is done.", "the closing record is the last line of the timeline"
    assert ev[-2].get("examiner") is True and ev[-2]["kind"] == "other" and str(limit) in ev[-2]["record"] and sum(1 for e in ev if e.get("examiner")) == 1, ev[-2]
    assert all(e["kind"] == "say" for e in ev[:-2]) and res["not_kept"]["events"] == 6000 - (len(ev) - 2), (res["not_kept"], len(ev))
    assert (res["ok"], res["turns"], res["final"], res["stop"], res["exit_code"]) == (True, 3, "The work is done.", "ended", 0), f"the closing record was read though the files were full: {res}"
    assert R.ending(trace, res) == ("agent", ""), f"a session that printed past the limit is classed by its closing record, not as one that never began: {R.ending(trace, res)}"
    assert res == T.read_json(os.path.join(trace, "result.json"))
    # the same program within the limit: every line, no note, nothing said in the result
    res, lines, wd = T.probe(d, code, agent=ag, session="t001")
    assert len(lines) == 6001 and "not_kept" not in res and not [x for x in T.read_jsonl(wd + ".trace/raw.jsonl") if "note" in x]
    assert [e["kind"] for e in T.read_jsonl(wd + ".trace/events.jsonl")] == ["say"] * 6000 + ["end"]


def test_many_lines_arrive_whole_and_in_order_while_the_reader_has_to_wait():
    """With the bound on what waits for the trace in reach (five lines), a program that prints fast is slowed, and loses
    nothing."""
    T.needs_sandbox()
    d = T.scratch("limits_many")
    code = "for k in range(30000):\n    print('line %d' % k)\n"
    with changed(session, WAITING=(5, 200)):
        res, lines, wd = T.probe(d, code)
    assert lines == ["line %d" % k for k in range(30000)] and res["ok"] and "not_kept" not in res, f"{len(lines)} of 30000 lines"
    assert res["final"] == "line 29999", "the last words are the last line"


def test_a_message_in_pieces_is_joined_without_copying_it_at_every_piece():
    """Gemini CLI prints a message piece by piece; the timeline has one record for it, with the first 20,000 characters
    and a note of the rest. The pieces were joined one by one into one text that grew with each: 20,000 pieces cost
    the examiner three minutes of a processor, and a session can print pieces without end."""
    for n, size in ((1, 5), (3, 7000), (20, 1000), (21, 1000), (4000, 5), (4001, 5)):
        parts = [(chr(97 + k % 26) * size)[:size] for k in range(n)]
        piece = session._Piece(1.5, dict(kind="say", text=parts[0], record="first"))
        for p in parts[1:]:
            piece.add(p)
        assert piece.record() == dict(t=1.5, kind="say", text=streams._short("".join(parts), 20000), record="first"), f"{n} pieces of {size} characters"
        assert list(piece.record()) == ["t", "kind", "text", "record"], "the record of the first piece, with the whole text in the text's place"
    t0, piece = time.process_time(), session._Piece(0.0, dict(kind="say", text="x" * 1000))
    for _ in range(300000):
        piece.add("y" * 1000)
    took = time.process_time() - t0
    assert took < 5 and len(piece.record()["text"]) < 20100 and piece.record()["text"].endswith(f"[{300001 * 1000 - 20000} more characters]"), \
        f"300,000 pieces of a thousand characters took {took:.1f} s of the processor"


def test_a_message_in_pieces_is_one_record_of_a_sessions_timeline():
    """The same (the test above) in a session: a message of thirty thousand pieces is one record of the timeline, with its
    first 20,000 characters and a note of the rest, and one that the end of the session cut off is kept too."""
    T.needs_sandbox()
    d = T.scratch("limits_message")
    ag = records(d)
    code = ("print('PIECE A message ')\n"
            "for k in range(30000):\n"
            "    print('PIECE in pieces. ')\n"
            "print('SAY A whole one.')\n"
            "print('PIECE The last, ')\nprint('PIECE unfinished')\n")
    res, lines, wd = T.probe(d, code, agent=ag)
    ev = T.read_jsonl(wd + ".trace/events.jsonl")
    whole = "A message " + "in pieces. " * 30000
    assert [e["kind"] for e in ev] == ["say", "say", "say"] and ev[0]["text"] == streams._short(whole, 20000) and "delta" not in ev[0], [e["text"][:40] for e in ev]
    assert ev[1]["text"] == "A whole one." and ev[2]["text"] == "The last, unfinished" and res["final"] == "The last, unfinished", "a message that the end of the session cut off is kept too"


def test_a_session_that_still_prints_after_its_time_limit_is_given_up():
    """At the time limit the supervisor ends everything the session started. A process it did not get to, which still
    holds the session's output, is not waited for: 25 seconds later the session is given up. That held only for a
    process that was silent: one that went on printing was read for as long as it printed."""
    T.needs_sandbox()
    d = T.scratch("limits_given_up")
    code = "import time\nk = 0\nwhile True:\n    print('still here %d' % k, flush=True)\n    k += 1\n    time.sleep(0.05)\n"
    calls, finish = [], session._finish

    def not_at_first(p, **kw):                                           # the examiner's end of the session does not reach the program (as if it had got away)
        calls.append(time.time())
        if len(calls) > 1:
            finish(p, **kw)

    class Timers:                                                        # the session is ended when its minutes are over, not three minutes later
        def __getattr__(self, name):
            return getattr(threading, name)

        @staticmethod
        def Timer(seconds, function):
            return threading.Timer(max(0.0, seconds - 180), function)
    t0 = time.time()
    with changed(session, _finish=not_at_first, threading=Timers(), GIVEN_UP=3):
        res, lines, wd = T.probe(d, code, minutes=0.05)
    took = time.time() - t0
    assert len(calls) >= 2 and res["stop"] == "time limit" and took < 3 + 3 + 30 + 20, f"the session was read for {took:.0f} s after a time limit of 3 s: {res}"
    last = T.read_jsonl(wd + ".trace/raw.jsonl")[-1]
    assert last["t"] < 3 + 3 + 5, f"nothing the program printed more than three seconds after its end is part of the session: the last line came at {last['t']} s"


# ------------------------------------------------------------------------------------------------ the closing record
def test_the_numbers_of_a_closing_record_are_taken_only_where_they_are_numbers():
    """The cost, the turns and the token counts of a session are the word of its agent program, and a process of the
    session can write a closing record into what its program prints. They were used as numbers unchecked: token counts
    that were none, for a model with a list price, ended session.run() after the session and before its result was
    written, at every start of the run; a cost that was a text ended the run before its summary."""
    nan, inf = float("nan"), float("inf")
    for good in (0, 3, 2.5, 10 ** 12, 0.0):
        assert session._count(good) == good and type(session._count(good)) is type(good)
    for bad in (True, False, None, "3", "0.01 USD", [1], {"n": 1}, -1, -0.5, nan, inf, -inf, 10 ** 15, 1e300, 10 ** 400):
        assert session._count(bad) is None, f"{bad!r} was taken for a count"
    record = {"input_tokens": 10, "output_tokens": 5, "cache_creation": {"ephemeral_1h_input_tokens": 0}, "service_tier": "standard", "iterations": [], "inference_geo": None}
    assert session._counts(record) == record and session._counts({}) == {}, "a token record of a published program is taken as it is: numbers, names, an empty list, nothing"
    assert session._counts({"a": nan, "b": True, "c": "many", "d": [1, -1, inf, "x", [2]], "e": {"f": 10 ** 20, "g": 7}}) == \
        {"a": None, "b": None, "c": "many", "d": [1, None, None, "x", [2]], "e": {"f": None, "g": 7}}, "every number is checked, wherever it stands"
    deep = [7]
    for _ in range(3000):
        deep = [deep]
    assert session._counts({"a": deep})["a"] == [[[[[None]]]]], "what is nested deeper than a token record is, is none (and thousands of levels do not end the examiner)"
    for no_record in (None, [1, 2], "tokens", 5, True):
        assert session._counts(no_record) is None
    assert session._counts({"words": "x" * session.TOKENS}) is None and session.TOKENS >= 10000, "a record longer than any program's is not copied into the results"


def test_a_session_whose_closing_record_holds_no_numbers_has_its_result():
    """The same (the test above) in sessions: a closing record whose cost, turns and token counts are texts, lists, truth
    values or no numbers at all leaves a result that is written and is JSON, with none where no number stood; and a
    cost is worked out from the list price only where the record names all four counts it is worked out from."""
    T.needs_sandbox()
    nan, inf = float("nan"), float("inf")
    d = T.scratch("limits_numbers")
    ag = records(d)
    prices = C.prices()["prices"]
    priced = sorted(prices)[0] if prices else "a-model-without-a-price"

    def session_with(k, end, model=priced, before=""):
        with T.core() as cpus:
            wd = os.path.join(d, "sessions", f"t{k:03d}")
            res = session.run(ag, model, before + "print('END ' + %r)" % json.dumps(end), wd, ro=dict(view=C.VIEW), minutes=1, cpus=cpus, who=f"t{k:03d}", search_tools=False,
                              start_gap=0)
        assert res == T.read_json(wd + ".trace/result.json"), "the result is written"
        json.dumps(res, allow_nan=False)                                 # (nothing in it that is no JSON)
        return res

    res = session_with(0, dict(turns="many", cost_usd="0.01 USD", usage={"input": "x", "cached": None, "total_tokens": [5], "input_tokens": True}, final="done"),
                       before="print('TOOL {}'); print('TOOL {}')\n")
    assert (res["cost_usd"], res["cost_from"], res["turns"], res["ok"], res["final"]) == (None, None, 2, True, "done"), \
        f"a cost and turns that are texts are none; the turns are the tool calls: {res}"
    assert res["tokens"] == {"input": "x", "cached": None, "total_tokens": [5], "input_tokens": None}, res["tokens"]
    res = session_with(1, dict(turns=nan, cost_usd=inf, usage={"total_tokens": inf, "input": nan}))
    assert (res["cost_usd"], res["turns"], res["tokens"]) == (None, 0, {"total_tokens": None, "input": None}), res
    res = session_with(2, dict(turns=-3, cost_usd=True, usage={"total_tokens": 1000, "input_tokens": 5000, "input": 1000, "cached": 0}))
    assert (res["cost_usd"], res["turns"]) == (None, 0) or not prices, f"a cost that would be less than nothing (more input than tokens in all) is none: {res}"
    res = session_with(3, dict(turns=7, cost_usd=0.25, usage={"words": "y" * 30000}, final=["no", "text"]), before="print('SAY the last thing said')\n")
    assert (res["turns"], res["cost_usd"], res["cost_from"], res["tokens"], res["final"]) == (7, 0.25, "the program", None, "the last thing said"), \
        f"numbers are taken; a token record of 30,000 characters is not; last words that are no text are the last thing said: {str(res)[:300]}"
    assert res["not_kept"] == {"tokens": True}, res.get("not_kept")
    if prices:                                                           # numbers as a program reports them: the cost by the list price, as before
        used = {"input": 1000000, "cached": 2000000, "input_tokens": 3000000, "total_tokens": 3400000}
        res = session_with(4, dict(turns=1, usage=used))
        per_million = prices[priced]
        assert res["cost_usd"] == round(1.0 * per_million[0] + 2.0 * per_million[2] + 0.4 * per_million[1], 4) and res["cost_from"] == "token counts and list prices" \
            and res["tokens"] == used and "not_kept" not in res, res
        # ... and only from a record that names all four counts. With a total alone every token was priced as output: the names
        # of the chat interface gave 3.7 times the list price, without a word; a record without `input` had its input for nothing.
        for k, lacking in enumerate(({"prompt_tokens": 10000, "completion_tokens": 1000, "total_tokens": 11000}, {"total_tokens": 11000},
                                     {"input_tokens": 10000, "output_tokens": 1000, "total_tokens": 11000}, {"input": 9000, "input_tokens": 10000, "total_tokens": 11000},
                                     {"input": 9000, "cached": "1000", "input_tokens": 10000, "total_tokens": 11000}), 5):
            res = session_with(k, dict(turns=1, usage=lacking))
            assert (res["cost_usd"], res["cost_from"], res["tokens"]) == (None, None, lacking), f"a token record that does not name all four counts has no cost, and stands as it is: {res}"
        res = session_with(10, dict(turns=1, usage={"input": 9000, "cached": 0, "input_tokens": 9000, "total_tokens": 10000}))
        assert res["cost_usd"] == round((9000 * per_million[0] + 1000 * per_million[1]) / 1e6, 4), f"a count of nothing is a count: {res}"


def test_what_a_programs_closing_record_says_of_its_own_end():
    """`stop` in a result: how the session ended. An `end` event that only keeps a session's counts so far (`so_far`: some
    parsers give one after every call of the model) is no closing record: its counts are taken, and a program that then
    ended badly has left no closing record. A closing record may name the program's own end (`ended`): the session's
    time was over, or the program's own check for a loop stopped it."""
    T.needs_sandbox()
    d = T.scratch("limits_ends")
    ag = records(d)
    so_far = "print('END ' + %r)\n" % json.dumps(dict(ok=False, so_far=True, turns=4, usage={"total_tokens": 9}, final="what I said so far"))
    res, lines, wd = T.probe(d, so_far + "raise SystemExit(3)", agent=ag)
    assert (res["stop"], res["ok"], res["turns"], res["tokens"], res["final"], res["exit_code"]) == ("no closing record", False, 4, {"total_tokens": 9}, "what I said so far", 3), \
        f"counts so far and then a bad end: no closing record, and the counts stand: {res}"
    res, lines, wd = T.probe(d, so_far, agent=ag, session="t001")
    assert (res["stop"], res["ok"], res["turns"]) == ("ended", True, 4), f"counts so far and then an ordinary end of the program (its `ok`: the next test): {res}"
    res, lines, wd = T.probe(d, so_far + "print('END ' + %r)\n" % json.dumps(dict(ok=False, final="it failed")) + "raise SystemExit(1)", agent=ag, session="t002")
    assert (res["stop"], res["ok"], res["final"], res["exit_code"]) == ("ended", False, "it failed", 1), f"a closing record after the counts: the program ended, as it says: {res}"
    for k, (ended, stop) in enumerate((("time_limit", "time limit"), ("loop_check", "loop check"), ("success", "ended"), (["time_limit"], "ended"), (5, "ended")), 3):
        res, lines, wd = T.probe(d, "print('END ' + %r)" % json.dumps(dict(ok=True, ended=ended)), agent=ag, session=f"t{k:03d}")
        assert res["stop"] == stop, f"a closing record with `ended` = {ended!r}: {res['stop']}"
    assert session.ENDED == {"time_limit": "time limit", "loop_check": "loop check"}
    res, lines, wd = T.probe(d, "print('END ' + %r)" % json.dumps(dict(ok=False, so_far=True, ended="time_limit")), agent=ag, session="t010")
    assert res["stop"] == "ended", "counts so far are no closing record: they name no end"


def test_the_counts_so_far_say_nothing_of_how_a_session_ended():
    """`ok` in a result is the word of the program's closing record; without one it is exit code 0 and not ended at the
    time limit (docs/results.md). An `end` event that only keeps the counts so far is no closing record, and a parser
    gives it with `ok` false, of a session that is under way (agents/README.md). Its `ok` was taken for the session's
    all the same: a program that left no closing record and ended with exit code 0 was on record as failed after such
    an event, and as ended well without one; and counts that said `ok` true stood for a program that ended badly."""
    T.needs_sandbox()
    d = T.scratch("limits_ok")
    ag = records(d)

    def so_far(ok):
        return "print('END ' + %r)\n" % json.dumps(dict(ok=ok, so_far=True, turns=1, usage={"total_tokens": 9}, final="working"))
    plain, _, _ = T.probe(d, "print('SAY I am done.')", agent=ag)
    assert (plain["ok"], plain["stop"], plain["exit_code"]) == (True, "ended", 0), f"no `end` event at all, and exit code 0: {plain}"
    for k, (then, code, want) in enumerate((("", 0, True), ("raise SystemExit(3)", 3, False)), 1):
        for said in (False, True):
            res, _, _ = T.probe(d, so_far(said) + then, agent=ag, session=f"t{k}{int(said)}0")
            assert (res["ok"], res["exit_code"], res["turns"], res["tokens"]) == (want, code, 1, {"total_tokens": 9}), \
                f"counts so far that say `ok` {said}, then exit code {code}: without a closing record a session is ok by its exit code, and the counts stand: {res}"
    closed = "print('END ' + %r)\n" % json.dumps(dict(ok=False, final="it failed"))
    res, _, _ = T.probe(d, so_far(True) + closed, agent=ag, session="t300")
    assert (res["ok"], res["exit_code"], res["final"]) == (False, 0, "it failed"), f"a closing record after the counts: its word stands, whatever the exit code and the counts said: {res}"
    with open(os.path.join(T.REPO, "docs", "results.md")) as f:
        row = [x for x in f if x.startswith("| `ok` |")]
    assert len(row) == 1 and "exit code 0 and not ended by the time limit" in row[0], "docs/results.md says what `ok` is without a closing record"


def test_the_last_words_of_a_session_are_what_it_said_last():
    """The last words of a session without a closing record were looked for in the whole timeline once more, by the
    letters `"kind": "say"`: an event that held such an object inside it (the input of a tool) and no text ended
    session.run() without a result. They are taken as the session says them."""
    T.needs_sandbox()
    d = T.scratch("limits_words")
    ag = records(d)
    res, lines, wd = T.probe(d, "print('SAY first'); print('SAY the last words'); print('TOOL ' + %r)" % json.dumps({"kind": "say"}), agent=ag)
    assert (res["final"], res["turns"], res["ok"], res["stop"]) == ("the last words", 1, True, "ended"), res
    res, lines, wd = T.probe(d, "print('TOOL ' + %r)" % json.dumps({"kind": "say"}), agent=ag, session="t001")
    assert (res["final"], res["turns"]) == ("", 1), f"a session that said nothing has no last words: {res}"
    with changed(session, WORDS=50):
        res, lines, wd = T.probe(d, "print('SAY ' + 'w' * 400)", agent=ag, session="t002")
    assert res["final"] == "w" * 50 + " ... [350 more characters]" and session.WORDS >= 30000, "last words longer than any reader of a published program gives are cut, and say so"


def test_the_result_is_there_whole_or_not_at_all():
    """A run that is started again takes a session with a result for one that had ended, and scores it as it stands; one
    without for a session that was under way, and begins it anew. The result was written in place: an examiner killed
    in that moment left the file there and empty, and the session that had ended with its model was put aside and run
    again. It is written beside and then given its name."""
    T.needs_sandbox()
    d = T.scratch("limits_result")

    class Cut:                                                           # the examiner is ended in the middle of writing the result
        def __getattr__(self, name):
            return getattr(json, name)

        @staticmethod
        def dump(value, f, **how):
            f.write(json.dumps(value, **how)[:25])
            f.flush()
            raise KeyboardInterrupt("ended while the result was being written")
    with changed(session, json=Cut()):
        try:
            T.probe(d, "print('I leave no model.')")
            raise AssertionError("the examiner was not ended")
        except KeyboardInterrupt:
            pass
    trace = os.path.join(d, "sessions", "t000.trace")
    left = open(os.path.join(trace, "result.json")).read() if os.path.exists(os.path.join(trace, "result.json")) else None
    assert os.path.isfile(os.path.join(trace, "raw.jsonl")) and left is None, f"an examiner that was ended while it wrote the result left a result that is no result: {left!r}"
    res, lines, wd = T.probe(d, "print('I leave no model.')", session="t001")
    assert sorted(x for x in os.listdir(wd + ".trace") if x.startswith("result")) == ["result.json"] and T.read_json(wd + ".trace/result.json") == res, "written, and nothing left beside it"


# ------------------------------------------------------------------------------------------------ the versions of a session's files
def test_the_watch_keeps_the_versions_of_a_sessions_files_within_a_budget_and_the_last_one_always():
    """The watch copies a note, a report and the model whenever they have changed, every four seconds, each up to 20 MB.
    Nothing bounded the copies: a log of 20 MB that grew all the time cost a trace 27 GB in three hours, from a workspace
    of 20 MB, past every limit of a session. The copies are kept within a budget; beyond it a version is passed over
    and counted; and when the session is over, the last version of every file is still kept."""
    assert session.KEEPS == {"models": 4 << 30, "notes": 200 << 20}, "about seventy and twelve times what the largest published session left (55 MB of models, 16 MB of notes and reports)"
    d = T.scratch("limits_versions")
    wd, trace = os.path.join(d, "t000"), os.path.join(d, "t000.trace")
    os.makedirs(os.path.join(wd, "evaluations"))
    os.makedirs(trace)
    model = T.pdb(SEQ, 12)

    def index(sub):
        try:
            return T.read_jsonl(os.path.join(trace, sub, "index.jsonl"))
        except (OSError, ValueError):
            return []

    def write(name, text):
        with open(os.path.join(wd, name + ".part"), "w") as f:
            f.write(text)
        os.replace(os.path.join(wd, name + ".part"), os.path.join(wd, name))
    stop, noted, died = threading.Event(), {}, []
    hook, threading.excepthook = threading.excepthook, lambda a: died.append(f"{a.exc_type.__name__}: {a.exc_value}")
    budget = {"models": 2 * len(model) + 100, "notes": 5500}
    t = threading.Thread(target=session.watch, args=(wd, trace, time.time(), stop, 0.05), kwargs=dict(keeps=budget, noted=noted))
    try:
        t.start()
        for k in range(1, 6):                                            # five versions of a note of 1000 bytes: all kept
            write("notes.md", f"{k}" * 1000)
            wait_for(lambda: len(index("files")) == k, 20, f"version {k} of the note")
        write("evaluations/001.txt", "r" * 400)                          # a report: 400 bytes of the 500 that are left
        wait_for(lambda: len(index("evaluations")) == 1, 20, "the report")
        for k in range(6, 10):                                           # four more versions of the note: no room, passed over
            write("notes.md", f"{k}" * 1000)
            time.sleep(0.4)
        write("evaluations/001.txt", "r" * 400 + "s" * 400)              # the report has grown: no room either
        time.sleep(0.4)
        assert len(index("files")) == 5 and len(index("evaluations")) == 1 and noted == {"versions": 5}, f"beyond the budget nothing more is kept, and it is counted: {noted}"
        write("small.txt", "fits")                                       # what still fits is kept: a small file is not shut out by a large one
        wait_for(lambda: len(index("files")) == 6, 20, "a small note that fits into what is left")
        for k in range(1, 5):                                            # the model has a budget of its own: two versions fit
            write("model.pdb", model + f"REMARK {k}\n")
            time.sleep(0.4)
        assert [x["file"] for x in index("models")] == ["v001.pdb", "v002.pdb"], index("models")
    finally:
        stop.set()                                                       # the session is over: the last version of each is kept
        t.join(30)
        threading.excepthook = hook
    assert not died and not t.is_alive(), died
    files = index("files")
    assert [(x["file"], x["name"], x.get("passed_over")) for x in files] == [(f"notes.md.v00{k}", "notes.md", None) for k in range(1, 6)] + [("small.txt.v001", "small.txt", None),
                                                                                                                                            ("notes.md.v006", "notes.md", 3)], files
    with open(os.path.join(trace, "files", "notes.md.v006")) as f:
        assert f.read() == "9" * 1000, "the last version of the note, as the session left it"
    reports = index("evaluations")
    assert [(x["file"], x["bytes"], x["first"], x.get("passed_over")) for x in reports] == [("001.txt", 400, True, None), ("001.txt", 800, False, None)], reports
    with open(os.path.join(trace, "evaluations", "001.txt")) as f:
        assert f.read() == "r" * 400 + "s" * 400
    models = index("models")
    assert [(x["file"], x.get("passed_over")) for x in models] == [("v001.pdb", None), ("v002.pdb", None), ("v003.pdb", 1)], models
    with open(os.path.join(trace, "models", "v003.pdb")) as f:
        assert f.read() == model + "REMARK 4\n", "the last version of the model"
    assert noted == {"versions": 4}, f"three versions of the note and one of the model are not in the trace: {noted}"
    assert all(set(x) <= {"file", "name", "t", "bytes", "atoms", "passed_over"} for x in files + models), "a line of the index says `passed_over` only where versions were"


def test_the_result_of_a_session_names_the_versions_that_were_passed_over():
    """The same budget (the test above) in a session: of six versions of a note that the budget has no room for, the trace
    keeps the first two and the last, the line of the last says how many were passed over, and so does the result."""
    T.needs_sandbox()
    d = T.scratch("limits_versions_session")
    code = ("import os, time\nfor k in range(6):\n    open('log.part', 'w').write(str(k) * 3000)\n    os.replace('log.part', 'log.txt')\n    time.sleep(0.7)\n")
    with changed(session, KEEPS={"models": 10 ** 6, "notes": 7000}):
        keep, session.watch = session.watch, (lambda *a, **kw: keep(*a[:4], 0.1, **kw))      # (the watch looks ten times a second here)
        try:
            res, lines, wd = T.probe(d, code)
        finally:
            session.watch = keep
    kept = T.read_jsonl(wd + ".trace/files/index.jsonl")
    assert [x["file"] for x in kept] == ["log.txt.v001", "log.txt.v002", "log.txt.v003"] and kept[-1]["passed_over"] == 3 and res["not_kept"] == {"versions": 3}, (kept, res.get("not_kept"))
    with open(wd + ".trace/files/log.txt.v003") as f:
        assert f.read() == "5" * 3000


def test_a_look_under_way_when_the_session_ends_is_not_the_last():
    """When the session's processes have ended the watch is told, and its next look keeps the last version of every file.
    A look that was under way at that moment was taken for that last look: a file it had read before the session wrote
    it a last time had no last version in the trace (9 of 24 times, where a look read 60 notes of 5 MB). The look that
    begins after the session is over is the last one. Here the session writes its notes a last time, and is over, just
    after a look has read them."""
    d = T.scratch("limits_last_look")
    wd, trace = os.path.join(d, "t000"), os.path.join(d, "t000.trace")
    os.makedirs(wd)
    os.makedirs(trace)
    with open(os.path.join(wd, "notes.md"), "w") as f:
        f.write("the first state\n")
    stop, read, ended = threading.Event(), session._own_file, []

    def own_file(path, *a, **kw):                                        # a look reads the notes; then the session writes them a last time and is over
        data = read(path, *a, **kw)
        if not ended and path.endswith("notes.md") and os.path.exists(os.path.join(trace, "files", "notes.md.v001")):
            ended.append(data)
            with open(os.path.join(wd, "notes.md"), "w") as f:
                f.write("the last state\n")
            stop.set()
        return data
    died, hook = [], threading.excepthook
    threading.excepthook = lambda a: died.append(f"{a.exc_type.__name__}: {a.exc_value}")
    t = threading.Thread(target=session.watch, args=(wd, trace, time.time(), stop, 0.05))
    try:
        with changed(session, _own_file=own_file):
            t.start()
            t.join(30)
    finally:
        stop.set()
        t.join(30)
        threading.excepthook = hook
    assert not died and not t.is_alive() and ended == [b"the first state\n"], (died, ended)
    kept = T.read_jsonl(os.path.join(trace, "files", "index.jsonl"))
    assert [x["file"] for x in kept] == ["notes.md.v001", "notes.md.v002"], f"the notes as the session left them have no version in the trace: {kept}"
    with open(os.path.join(trace, "files", "notes.md.v002")) as f:
        assert f.read() == "the last state\n"


# ------------------------------------------------------------------------------------------------ ended from outside
def test_a_program_that_died_of_a_kill_the_examiner_did_not_send_is_marked():
    """Something other than the examiner can end a session's program: the kernel when the machine runs out of memory,
    somebody's `kill`. Such a session was on record like one whose program gave up by itself (`no closing record`).
    It is marked: `stop` = "killed from outside". A program can end itself in the same way, so nothing follows from
    the mark: the session's class in the rule for second attempts is what it was."""
    T.needs_sandbox()
    from dfbench import run as R
    d = T.scratch("limits_killed")
    ag, wd, got = T.agent(d, "working:60"), os.path.join(d, "sessions", "t000"), {}

    def go():
        with T.core() as cpus:
            got["result"] = session.run(ag, "none", TASK, wd, ro=dict(view=C.VIEW), minutes=2, cpus=cpus, who="t000", search_tools=False, start_gap=0)
    t = threading.Thread(target=go)
    t.start()
    try:
        wait_for(lambda: os.path.exists(os.path.join(wd, "started.txt")) or not t.is_alive(), 60, "the session to be under way")
        with open(os.path.join(wd, "started.txt")) as f:
            os.kill(int(f.read()), signal.SIGKILL)                       # somebody else: not the examiner, not the session
    finally:
        t.join(60)
    res = got["result"]
    assert (res["stop"], res["exit_code"], res["ok"], res["turns"]) == ("killed from outside", -signal.SIGKILL, False, 1), res
    assert "ended_from_outside" not in res and R.ending(wd + ".trace", res) == R.ending(wd + ".trace", dict(res, stop="no closing record")) == ("agent", ""), \
        "a mark and no more: on the machine itself a session can end its own program in this way"
    # a program that ends itself so is marked alike; one that ends with an exit code of its own is not; nor is one the examiner ended
    res, lines, wd = T.probe(d, "import os, signal; print('I go.', flush=True); os.kill(os.getpid(), signal.SIGKILL)", session="t001")
    assert (res["stop"], res["exit_code"]) == ("killed from outside", -signal.SIGKILL), res
    res, lines, wd = T.probe(d, "import os, signal; print('I go.', flush=True); os.kill(os.getpid(), signal.SIGTERM)", session="t002")
    assert (res["stop"], res["exit_code"]) == ("no closing record", -signal.SIGTERM), res
    res, lines, wd = T.probe(d, "raise SystemExit(137)", session="t003")
    assert (res["stop"], res["exit_code"]) == ("no closing record", 137), f"an exit code of the program's own, on the machine itself, is no kill: {res}"


# ------------------------------------------------------------------------------------------------ what opens a gateway
SETTINGS = r'''
import json, os, socket, stat, time
seen = {}
for name in ("MADE_UP_SETTINGS",):
    info = os.stat(os.environ[name])
    seen[name] = [oct(stat.S_IMODE(info.st_mode)), info.st_uid == os.getuid(), open(os.environ[name]).read()]
c = socket.create_connection(("127.0.0.1", int(os.environ["HTTPS_PROXY"].rsplit(":", 1)[1])), timeout=20)      # a call the session's helper refuses: a line of its log
c.sendall(b"GET /nothing HTTP/1.1\r\n\r\n")
seen["answer"] = c.recv(100).decode().split("\r\n")[0]
c.close()
print("SEEN " + json.dumps(seen), flush=True)
time.sleep(4)
'''


def test_what_opens_a_sessions_gateway_is_the_examiners_alone():
    """The address of a session's gateway holds the session's secret; with it any account of the machine is served the
    session's model on the examiner's credentials, and its calls stand in the session's log. The gateway's port file,
    and a settings file that names the address, were written for every account to read. They are their owner's alone;
    the session, which runs under the examiner's account, still reads its settings."""
    T.needs_sandbox()
    d = T.scratch("limits_modes")
    description = T.read_json(os.path.join(T.PROBE, "agent.json"))
    description.update(env={"MADE_UP_SETTINGS": "{PRIVATE}/cfg/settings.json"}, files={"{PRIVATE}/cfg/settings.json": {"endpoint": "http://127.0.0.1:{PORT}/{SECRET}"}})
    os.makedirs(os.path.join(d, "agents", "settings"))
    with open(os.path.join(d, "agents", "settings", "agent.json"), "w") as f:
        json.dump(description, f)
    wd, got, modes = os.path.join(d, "sessions", "t000"), {}, {}

    def go():
        got["result"] = T.probe(d, SETTINGS, agent=os.path.join(d, "agents", "settings"))
    old = os.umask(0o002)                                                # (an account whose files are for its group too, as on a shared machine)
    try:
        t = threading.Thread(target=go)
        t.start()
        try:
            wait_for(lambda: os.path.exists(wd + ".trace/raw.jsonl") and os.path.getsize(wd + ".trace/raw.jsonl") > 0 or not t.is_alive(), 60, "the session to be under way")
            for name in ("port", "network.log"):
                modes[name] = stat.S_IMODE(os.stat(os.path.join(wd + ".trace", name)).st_mode)
        finally:
            t.join(60)
    finally:
        os.umask(old)
    res, lines, _ = got["result"]
    assert T.printed(lines, "SEEN")["answer"] == "HTTP/1.1 403 Forbidden"
    seen = T.printed(lines, "SEEN")["MADE_UP_SETTINGS"]
    assert modes == {"port": 0o600, "network.log": 0o600}, f"while a session runs, its gateway's files are for the examiner alone: { {k: oct(v) for k, v in modes.items()} }"
    assert seen[:2] == ["0o600", True] and json.loads(seen[2])["endpoint"].startswith("http://127.0.0.1:"), \
        f"a settings file with the gateway's address: its owner's alone, and the session reads it: {seen}"
    assert stat.S_IMODE(os.stat(wd + ".trace/port").st_mode) == 0o664 and stat.S_IMODE(os.stat(wd + ".trace/network.log").st_mode) == 0o664, \
        "when the session is over its gateway is gone and the two files open nothing: they have the mode of the trace's other files (whoever packs a run under another account reads them)"
    assert stat.S_IMODE(os.stat(wd + ".trace/raw.jsonl").st_mode) == 0o664 and res["ok"] and "gateway_gone" not in res
    # a settings file is made anew: what stood under its name is removed, never written through
    target = os.path.join(d, "a_file_of_the_examiner.txt")
    with open(target, "w") as f:
        f.write("not to be written over")
    private = os.path.join(d, "sessions", "t001.private", "cfg")
    os.makedirs(private)
    os.symlink(target, os.path.join(private, "settings.json"))           # left under the name by whatever was there before
    res, lines, wd = T.probe(d, SETTINGS.replace("time.sleep(4)", ""), agent=os.path.join(d, "agents", "settings"), session="t001")
    with open(target) as f:
        assert f.read() == "not to be written over", "the examiner wrote a session's settings through a link that stood under their name"
    assert not os.path.islink(os.path.join(private, "settings.json")) and T.printed(lines, "SEEN")["MADE_UP_SETTINGS"][0] == "0o600"


def test_a_gateway_that_was_gone_before_its_session_ended_is_on_record():
    """A gateway that dies under a session leaves no line in its log: the agent program's calls fail from then on, the
    session ends with the words of a failed connection, and nothing on record said that the failure was the examiner's
    side. The result says it: "gateway_gone"."""
    T.needs_sandbox()
    d = T.scratch("limits_gateway_gone")
    wd, got = os.path.join(d, "sessions", "t000"), {}

    def go():
        got["result"] = T.probe(d, "import time\nprint('I work.', flush=True)\ntime.sleep(6)\nprint('I end.')")
    t = threading.Thread(target=go)
    t.start()
    try:
        wait_for(lambda: os.path.exists(wd + ".trace/raw.jsonl") and os.path.getsize(wd + ".trace/raw.jsonl") > 0 or not t.is_alive(), 60, "the session to be under way")
        helpers = [p for p in list(session._live) if any(str(w).endswith("proxy.py") for w in p.args) and any((wd + ".trace") in str(w) for w in p.args)]
        assert len(helpers) == 1, f"the session's helper, among the processes on record: {[p.args[:6] for p in session._live]}"
        os.killpg(helpers[0].pid, signal.SIGKILL)                        # the helper dies under the session (with its supervisor: nothing of this side ended it)
    finally:
        t.join(60)
    res, lines, _ = got["result"]
    assert res.get("gateway_gone") is True and lines == ["I work.", "I end."] and res["ok"], f"the session went on and ended; its gateway had gone before: {res}"
    assert T.read_json(wd + ".trace/result.json")["gateway_gone"] is True
    res, lines, _ = T.probe(d, "print('I end.')", session="t001")
    assert "gateway_gone" not in res, "a gateway that was there to the end: nothing is said"


def test_a_gateway_that_found_no_free_port_says_so():
    """A gateway listens on a port the system chooses. A session that holds thousands of connections open can leave none
    (under `sandbox`; docs/isolation.md): the gateway of the next session does not start, and the message spoke of
    credentials."""
    d = T.scratch("limits_no_port")
    never = [sys.executable, os.path.join(d, "gateway_that_never_listens.py")]
    with open(never[1], "w") as f:
        f.write("raise SystemExit(1)\n")
    try:
        session._helper(never, dict(os.environ), d)
        raise AssertionError("a helper that wrote no port was taken for started")
    except RuntimeError as ex:
        assert "gateway_that_never_listens.py did not start" in str(ex) and "credentials" in str(ex) and "free port" not in str(ex), ex

    class NoPort:                                                        # a machine whose loopback has no port left
        def __getattr__(self, name):
            return getattr(__import__("socket"), name)

        @staticmethod
        def socket(*a, **kw):
            raise OSError(errno.EADDRINUSE, "Address already in use")
    with changed(session, socket=NoPort()):
        try:
            session._helper(never, dict(os.environ), d)
            raise AssertionError("a helper that wrote no port was taken for started")
        except RuntimeError as ex:
            assert "did not start" in str(ex) and "no free port" in str(ex) and "credentials" not in str(ex) and "docs/isolation.md" in str(ex), ex
    assert not [p for p in session._live if p.poll() is None], "nothing of a helper that did not start is left on record"


def test_a_gateway_that_does_not_start_leaves_its_log_with_the_mode_of_the_trace():
    """A gateway that refuses to start writes why into its log and ends (a key that is not there, credentials that do not
    work, no project, an address that is none), and the start of its session fails. A gateway makes its files for its
    owner alone, and after such a start nothing gave the log the mode of the trace's other files: a run that is started
    again keeps the trace of that start as an earlier attempt, and the finished run held a file that only the
    examiner's account could read. With a helper that writes its log and ends, and with the benchmark's own gateway
    where the variable of its key is empty."""
    d = T.scratch("limits_never_up")
    key = "DFB_TEST_A_KEY_THAT_IS_NOT_THERE"
    helpers = {"a-helper": lambda where: [sys.executable, "-c", "import sys\nwith open(sys.argv[1], 'a') as f:\n    f.write('12:00:00 gateway does not start: made up\\n')\nraise SystemExit(1)\n",
                                          os.path.join(where, "network.log")],
               "gateway_api.py": lambda where: [sys.executable, os.path.join(C.PACKAGE, "sandbox", "gateway_api.py"), "--port-file", os.path.join(where, "port"),
                                                 "--log", os.path.join(where, "network.log"), "--models", "model-a", "--api", "openai-chat", "--upstream", "http://127.0.0.1:9",
                                                 "--key-env", key]}
    old = os.umask(0o002)                                                # (an account whose files are for its group too: the files of a trace are 0664)
    try:
        for name, argv in helpers.items():
            where = os.path.join(d, name)
            os.makedirs(where)
            try:
                session._helper(argv(where), {k: v for k, v in os.environ.items() if k != key}, where)
                raise AssertionError(f"{name}: a helper that wrote no port was taken for started")
            except RuntimeError as ex:
                assert "did not start" in str(ex), ex
            with open(os.path.join(where, "network.log")) as f:
                assert "gateway does not start: " in f.read(), f"{name}: the log says why"
            mode = stat.S_IMODE(os.stat(os.path.join(where, "network.log")).st_mode)
            assert mode == 0o664, f"{name}: the log of a gateway that did not start is left with the mode {oct(mode)}; the other files of a trace have 0o664 here"
    finally:
        os.umask(old)
    assert not [p for p in session._live if p.poll() is None], "nothing of a helper that did not start is left on record"


def test_a_helper_is_told_which_process_started_it():
    """A gateway ends when the process that started it is gone, and asks who that is with its first statement. Its
    supervisor can be killed in the hundredths of a second before that statement (with the examiner, or by the machine
    for memory): the gateway was handed to another process by then, watched that one, and never stopped. So the
    examiner says its own number to every helper it starts (GATEWAY_STARTER), and a gateway that does not find that
    process among its ancestors when it begins serves nothing (tests/test_gateway_hardening.py holds the three gateways
    to that). Started as a session starts it, behind its supervisor, the benchmark's own gateway finds the examiner
    there, and listens."""
    d = T.scratch("limits_starter")
    says = ("import os, sys, time\nwith open(sys.argv[1] + '.tmp', 'w') as f:\n    f.write(os.environ.get('GATEWAY_STARTER', 'not-told') + ' made-up')\n"
            "os.replace(sys.argv[1] + '.tmp', sys.argv[1])\ntime.sleep(600)\n")
    # (also where the examiner's own environment names another process: what it was started by itself)
    for k, env in enumerate(({key: v for key, v in os.environ.items() if key != "GATEWAY_STARTER"}, dict(os.environ, GATEWAY_STARTER="1"))):
        where = os.path.join(d, f"told_{k}")
        os.makedirs(where)
        p, words = session._helper([sys.executable, "-c", says, os.path.join(where, "port")], env, where)
        session._end(p)
        session._live.discard(p)
        assert words[0] == str(os.getpid()), f"the helper was told {words[0]!r} for the process that started it; the examiner is {os.getpid()}"
    where = os.path.join(d, "gateway")
    os.makedirs(where)
    argv = [sys.executable, os.path.join(C.PACKAGE, "sandbox", "gateway_api.py"), "--port-file", os.path.join(where, "port"), "--log", os.path.join(where, "network.log"),
            "--models", "model-a", "--api", "openai-chat", "--upstream", "http://127.0.0.1:9", "--key-env", "DFB_TEST_PROVIDER_KEY"]
    p, words = session._helper(argv, dict(os.environ, DFB_TEST_PROVIDER_KEY="a-made-up-key"), where)
    session._end(p)
    session._live.discard(p)
    # (That it listened is the evidence: a gateway that does not find its starter says so on its standard error and ends
    # before it writes a port file or a line of its log.)
    assert len(words) == 2 and words[0].isdigit(), f"the benchmark's own gateway, started as a session starts it, did not listen: {words}"
    with open(os.path.join(where, "network.log")) as f:
        log = f.read()
    assert "gateway starts: " in log and "gateway stops: " in log, log
    assert not [p for p in session._live if p.poll() is None]


def test_the_gateways_log_is_read_line_by_line_and_says_what_it_always_said():
    """At the end of a session the examiner reads its gateway's log for the result: the calls the provider's filter
    refused, the calls to a fallback model or to a model the program needs besides. Behind the proxy a session made
    that log grow without a bound (a line for every request the proxy refused: 3,000 a second from one process, 5 GB in
    three hours), and the whole log was read into a list: 13 MB of the examiner's memory after 20 seconds of such
    requests, gigabytes after three hours. It is read line by line, and the result takes of it what it took before.
    (The proxy's log has a bound of its own now; a log of any size is still read so.)"""
    d = T.scratch("limits_log")
    log = os.path.join(d, "network.log")

    def as_before(trace):                                                # the lines of session.run() that read the log before: every line held in a list
        res = {}
        try:
            with open(os.path.join(trace, "network.log"), errors="replace") as f:
                held = [ln for ln in f]
            calls = [ln for ln in held if " POST " in ln and " -> " in ln and " !! " not in ln]
            hit = [ln.rsplit(", blocked ", 1)[1].split(",")[0].strip() for ln in calls if ", blocked " in ln]
            if hit:
                res.update(blocked_calls=len(hit), blocked=hit[-1] if ", blocked " in calls[-1] else None)
            n_fallback = sum(1 for ln in calls if "[fallback model]" in ln)
            if n_fallback:
                res.update(fallback_calls=n_fallback, model_calls=len(calls))
            n_also = sum(1 for ln in calls if "[also model]" in ln)
            if n_also:
                res.update(also_calls=n_also, model_calls=len(calls))
        except OSError:
            pass
        return res
    starts, stops = '12:00:00 gateway starts: {"gateway": "gateway_api.py", "log": 2, "models": ["model-a"]}\n', '13:00:00 gateway stops: {"requests": 9}\n'
    answered = "12:01:00    5.0s POST /v1/messages -> 200, 900 bytes\n"
    blocked = "12:02:00    1.0s POST /v1/messages -> 200, 120 bytes, blocked PROHIBITED_CONTENT\n"
    blocked_too = "12:03:00    1.0s POST /v1/messages -> 200, 120 bytes (sent 2 times), blocked SAFETY\n"
    refused = "12:04:00    0.0s POST /v1/messages !! 403 not allowed, blocked SAFETY -> 200\n"      # a refusal, whatever words it holds, is no answered call
    fallback, also = "12:05:00    4.0s POST /v1/models/model-f [fallback model] -> 200, 700 bytes\n", "12:06:00    2.0s POST /v1/models/model-h [also model] -> 200, 30 bytes\n"
    proxy = "12:07:00 REFUSED GET http://example.invalid/\n"
    cases = [("", {}), (starts + stops, {}), (starts + answered + blocked, dict(blocked_calls=1, blocked="PROHIBITED_CONTENT")),
             (starts + blocked + answered + stops, dict(blocked_calls=1, blocked=None)), (starts + blocked + blocked_too, dict(blocked_calls=2, blocked="SAFETY")),
             (starts + blocked + refused + stops, dict(blocked_calls=1, blocked="PROHIBITED_CONTENT")),
             (starts + answered + fallback + also + fallback, dict(fallback_calls=2, model_calls=4, also_calls=1)), (starts + also, dict(also_calls=1, model_calls=1)),
             (proxy * 3 + blocked.rstrip("\n"), dict(blocked_calls=1, blocked="PROHIBITED_CONTENT")), (starts + "\r\n".join([blocked.rstrip("\n"), answered]), dict(blocked_calls=1, blocked=None))]
    for text, says in cases:
        with open(log, "w", newline="") as f:
            f.write(text)
        got = session._logged_calls(d)
        assert list(got.items()) == list(as_before(d).items()) == list(says.items()), f"{text!r}: {got}, before {as_before(d)}"
    os.remove(log)
    assert session._logged_calls(d) == as_before(d) == {}, "no log: nothing"
    # a log as the proxy leaves it after a minute of refused requests, and the memory of the examiner while it reads it
    with open(log, "w") as f:
        f.write(starts)
        for _ in range(200):
            f.write(("12:00:01 REFUSED GET http://" + "x" * 140 + "/\n") * 1000)
        f.write(blocked)
    size = os.path.getsize(log)
    tracemalloc.start()
    try:
        got = session._logged_calls(d)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert got == dict(blocked_calls=1, blocked="PROHIBITED_CONTENT"), got
    assert size > 30e6 and peak < size / 10, f"the examiner held {peak / 1e6:.1f} MB at a time to read a log of {size / 1e6:.1f} MB"


if __name__ == "__main__":
    T.main(globals())
