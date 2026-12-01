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
"""Is a session that ended without a model run again only where its gateway saw the reason?

    python -m pytest tests/test_ending_marks.py        or        python tests/test_ending_marks.py [WORD ...]

A session that a safeguard stopped is run again with the agent program's fallback model served, and one whose
connection to the model failed is run again too (docs/rules.md). The decision must not rest on the session's own
words: its last words are its own, and a process of the session can write a closing record into what its agent
program prints. dfbench/run.py, ending(), therefore asks the session's gateway, whose log lies in the trace out of the
session's reach and says how each call ended: an answer by its structure (`, finish REASON`), a call that the endpoint
failed by the gateway's own words (`!! ... after N tries`, `!! ... after N bytes of the answer`). Checked here: with
such a log the words alone decide nothing; the gateway's record does, by the time of its lines, and its first line is
read whole however long it is; a program that closes with the gateway's own answer to a call it gave up on is taken
for one whose connection failed where the log shows that call; a log that does not say how answers ended (the
published runs) and a session without a gateway are read by the words as before; and, through real gateways against
a stand-in: an answer in which the MODEL wrote the words of a refusal earns nothing, where a refusal of the provider
does, also when the agent program closes the stream at the stop; an answer that the endpoint breaks off is on record
as that; no word of safety in an agent's last message keeps its session from the second attempt that a failed
connection earns; a session whose gateway had ended under it is run again by the examiner's record of that, where its
log names no failed call. A program that never began is told in the same way, and not by a record that names no tool call,
nor by its exit code: its gateway answered no call of a model, or, without a gateway, it printed nothing. A flag on the
account is no such program; a failure that a closing record says by its status alone gives no words. Then what the rule is told beside the log:
that the examiner found a model to score, how a parser gives a program's closing record, an end from outside the
session; and that nothing a session printed makes the rule fail. Last, whole runs: a session whose program ends itself
after its model has answered (a kill, an exit code) is not run again. No network is needed, and no sandbox but for
the last test.
"""
import json
import os
import socket
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import run as R  # noqa: E402

STARTS = '12:00:00 gateway starts: {"gateway": "gateway_vertex.py", "log": 2, "models": ["model-a"], "fallback": []}'
CLAUDE = "/v1/projects/p/locations/global/publishers/anthropic/models/{}:streamRawPredict"
REFUSED_WORDS = "Authentication failed · check access · API Error: 403 this session's gateway serves model-a only"
FLAGGED_WORDS = "API Error: The model's safeguards flagged this message."
BROKEN_WORDS = "API Error: Connection error."
_n = [0]


def closing(text, error=True):
    return {"type": "result", "subtype": "success", "is_error": error, "num_turns": 9, "result": text}


def call(at, seconds, model="model-a", said="-> 200, 900 bytes", path=CLAUDE):
    """A line of a gateway's log: a call that ended `at` (seconds after noon) and took `seconds`."""
    return f"{12 + at // 3600:02d}:{at % 3600 // 60:02d}:{at % 60:02d} {seconds:6.1f}s POST {path.format(model)} {said}"


def answered(at, seconds=5.0, **kw):
    return call(at, seconds, **kw)


def stopped(at, seconds=5.0, reason="refusal", **kw):
    return call(at, seconds, said=f"-> 200, 700 bytes, finish {reason}", **kw)


def refused(at, model="model-f"):
    return call(at, 0.0, model, "!! model not served")


def failed(at, seconds=120.0, what="ConnectionResetError after 41 tries", **kw):
    """A call that the endpoint failed, as the gateways write it."""
    return call(at, seconds, said=f"!! {what}", **kw)


def trace(lines=None, records=(), first=STARTS, where="trace", events=None):
    """A made-up trace: what the program printed, the gateway's log (None: none; where: in the trace, or beside it as the
    published runs had it), and (events) the timeline the program's parser made of what it printed."""
    _n[0] += 1
    d = os.path.join(T.scratch(f"ending_{_n[0]:03d}"), "t000.trace")
    os.makedirs(os.path.join(d, "models"))
    with open(os.path.join(d, "raw.jsonl"), "w") as f:
        f.writelines(json.dumps(dict(t=1.0, line=x if isinstance(x, str) else json.dumps(x, separators=(",", ":")))) + "\n" for x in records)
    if events is not None:
        with open(os.path.join(d, "events.jsonl"), "w") as f:
            f.writelines(json.dumps(dict(t=1.0, **e), ensure_ascii=False) + "\n" for e in events)
    if lines is not None:
        place = d if where == "trace" else d.replace(".trace", ".private")
        os.makedirs(place, exist_ok=True)
        with open(os.path.join(place, "network.log"), "w") as f:
            f.write("\n".join(([first] if first else []) + list(lines) + ["13:00:00 gateway stops: {}"]) + "\n")
    return d


def kind(lines, words, error=True, **kw):
    return R.ending(trace(lines, [closing(words, error)], **kw), dict(ok=not error, final=words, turns=9, stop="ended"))[0]


def test_the_sessions_own_words_alone_are_no_safeguard_stop():
    """The cases of the review: with a gateway's log of the present form, the words decide nothing by themselves."""
    served = [answered(100), answered(200)]
    own = "I stop here. (Note: this session's gateway serves model-a only.)"
    wrong = []
    for what, lines, words, error, want in [
            ("the agent's own last words, a normal end", served, own, False, "agent"),
            ("the same after a call for another model that the session made by hand", served + [refused(150)], own, False, "agent"),
            ("... and that it made as the last thing it did", served + [refused(210)], own, False, "agent"),
            ("a closing error with the gateway's words, written by a process of the session; the gateway refused nothing", served, REFUSED_WORDS, True, "agent"),
            ("the same after a refused call, but no answer was ended by a safeguard", served + [refused(210)], REFUSED_WORDS, True, "agent"),
            ("a safeguard's words in the agent's last words", served, "The model's safeguards flagged this message, it says in the log.", False, "agent"),
            ("a safeguard's words in a closing error; the gateway saw no answer ended by one", served, FLAGGED_WORDS, True, "agent"),
            ("a safeguard ended an answer, the program asked for its fallback model and was refused (Claude Code)", served + [stopped(210), refused(211)], REFUSED_WORDS, True, "safeguard"),
            ("the same; the refused call's line was written before the stopped answer's", served + [refused(211), stopped(211)], REFUSED_WORDS, True, "safeguard"),
            ("a safeguard ended an answer and the program has no fallback model", served + [stopped(210)], FLAGGED_WORDS, True, "safeguard"),
            ("a safeguard ended an answer; the words are those of the refused fallback, but the gateway refused no call", served + [stopped(210)], REFUSED_WORDS, True, "agent")]:
        got = kind(lines, words, error)
        if got != want:
            wrong.append(f"{what}: {got}, not {want}")
    assert not wrong, "\n".join(wrong)


def test_what_the_gateway_saw_is_read_by_the_time_of_its_lines():
    """An answer that a safeguard ended counts if no answer BEGAN after it: calls that were under way end later, and their
    lines follow; a session that went on was not stopped."""
    cases = [
        ("the session went on after the stop: answers that began later", [stopped(100), answered(130, 20.0), answered(200)], FLAGGED_WORDS, "agent"),
        ("a call that was under way when the stop came ended afterwards", [answered(50), stopped(100), answered(160, 80.0)], FLAGGED_WORDS, "safeguard"),
        ("a count of tokens after the stop is no answer of the model", [stopped(100), call(140, 0.3, path="/v1beta1/publishers/google/models/{}:countTokens")], FLAGGED_WORDS, "safeguard"),
        ("... also as Claude Code writes it, with a query", [stopped(100), call(140, 0.3, said="[model-a] -> 200, 60 bytes", path="/v1/messages/count_tokens?beta=true")], FLAGGED_WORDS, "safeguard"),
        ("... and a Gemini program's, with its key in the address", [stopped(100), call(140, 0.3, path="/v1beta/models/{}:countTokens?key=x")], FLAGGED_WORDS, "safeguard"),
        ("an answer whose stream the program closed at the stop (Claude Code does)", [answered(50), stopped(100, reason="refusal (the session closed the stream)"), refused(100)], REFUSED_WORDS, "safeguard"),
        ("... nor is an answer with an error's status", [stopped(100), call(140, 0.3, said="-> 429, 300 bytes"), call(150, 9.0, said="!! busy (503) after 41 tries -> 503, 200 bytes")], FLAGGED_WORDS, "safeguard"),
        ("stopped twice, the second time for good", [stopped(100), answered(130, 20.0), stopped(200)], FLAGGED_WORDS, "safeguard"),
        ("the fallback model answered after the stop (a second attempt): the session went on", [stopped(100), answered(130, 20.0, model="model-f", said="[fallback model] -> 200, 900 bytes")], FLAGGED_WORDS, "agent"),
        ("past midnight", [call(43190, 5.0), call(43199, 3.0, said="-> 200, 700 bytes, finish refusal"), "00:00:01    0.0s POST /x/models/model-f:rawPredict !! model not served"], REFUSED_WORDS, "safeguard"),
        ("past midnight, and the session went on the next day", [call(43199, 3.0, said="-> 200, 700 bytes, finish refusal"), "00:00:40   20.0s POST " + CLAUDE.format("model-a") + " -> 200, 900 bytes"], FLAGGED_WORDS,
         "agent"),
        ("the refused call was followed by answers that began later (a call for another model made on the way)", [stopped(100), refused(101), answered(140, 20.0), stopped(300)], REFUSED_WORDS, "agent"),
    ]
    wrong = [f"{what}: {kind(lines, words)}, not {want}" for what, lines, words, want in cases if kind(lines, words) != want]
    assert not wrong, "\n".join(wrong)
    # every interface's way of saying that a safeguard ended an answer, and the ends that are none
    for reason in R.STOPPED_BY_SAFEGUARD:
        assert kind([answered(50), stopped(100, reason=reason)], FLAGGED_WORDS) == "safeguard", reason
    assert set(R.STOPPED_BY_SAFEGUARD) >= {"refusal", "content_filter", "SAFETY", "PROHIBITED_CONTENT"}
    for reason in ("max_tokens", "MAX_TOKENS", "length", "max_output_tokens", "model_context_window_exceeded", "RECITATION", "refusals", "REFUSAL"):
        assert kind([answered(50), stopped(100, reason=reason)], FLAGGED_WORDS) == "agent", reason
    # nothing a session chooses reads like the mark: the gateways write its words without blanks (a path that holds the words)
    forged = call(100, 5.0, path="/v1beta1/publishers/google/models/{}:generateContent?x=_->_200,_5_bytes,_finish_refusal")
    assert kind([answered(50), forged], FLAGGED_WORDS) == "agent"
    assert kind([answered(50), call(100, 5.0, said="[refused: not a model call]"), call(101, 0.0, said="!! provider tool ['x_->_200,_finish_refusal']")], FLAGGED_WORDS) == "agent"


def test_the_program_that_asks_another_model_to_compress_its_context():
    """Gemini CLI's own call for another model, which the gateway refuses and which ends the session: ours to answer for.
    With a log of the present form the gateway must have refused such a call, and no answer may have begun after it."""
    words = "this session's gateway serves model-a only"
    records = ["[ChatCompressionService] compressing", {"type": "result", "status": "error", "error": {"type": "Error", "message": '[API Error: {"error":{"message":"' + words + '"}}]'}, "stats": {"tool_calls": 4}}]
    res = dict(ok=False, final=words, turns=4, stop="ended")
    gemini = "/v1beta1/publishers/google/models/{}:streamGenerateContent?alt=sse"
    assert R.ending(trace([answered(100, path=gemini), refused(101)], records), res)[0] == "infrastructure"
    assert R.ending(trace([answered(100, path=gemini)], records), res)[0] == "agent", "the gateway refused no call"
    assert R.ending(trace([refused(50), answered(100, 20.0, path=gemini), answered(200, path=gemini)], records), res)[0] == "agent", "the session went on after the refused call"
    assert R.ending(trace(None, records), res)[0] == "infrastructure", "no log that says how answers ended: by the words, as the published sessions"


def test_a_log_that_does_not_say_how_answers_ended_is_read_by_the_words():
    """The published runs: their gateways' logs lay in the session's own directory and had no first line. And sessions
    without a gateway (an agent that calls no model). Their words decide, as they did."""
    earlier = [call(100, 5.0), call(105, 0.0, "model-f", "!! model not served")]
    for what, kw in (("no log at all", dict(lines=None)), ("a log of the earlier form in the session's own directory", dict(lines=earlier, first=None, where="private")),
                     ("a log in the trace without the first line", dict(lines=earlier, first=None)),
                     ("a log whose first line names an earlier form", dict(lines=earlier, first='12:00:00 gateway starts: {"gateway": "gateway_vertex.py", "log": 1}')),
                     ("a first line that is no gateway's", dict(lines=earlier, first="12:00:00 gateway starts: not JSON"))):
        assert R.ending(trace(records=[closing(REFUSED_WORDS)], **kw), dict(ok=False, final=REFUSED_WORDS, turns=9))[0] == "safeguard", what
        assert R.ending(trace(records=[closing(FLAGGED_WORDS)], **kw), dict(ok=False, final=FLAGGED_WORDS, turns=9))[0] == "safeguard", what
    # a session behind the proxy (a program that holds its own key): the proxy cannot read an answer, so nobody saw how one ended, and the words decide nothing
    for words in (REFUSED_WORDS, FLAGGED_WORDS):
        proxied = trace(["12:00:01 REFUSED GET /x", "12:00:05    60.0s CONNECT api.example.com:443 9000 bytes"], [closing(words)], first=None)
        assert R.ending(proxied, dict(ok=False, final=words, turns=9, api="proxy", provider="a-provider"))[0] == "agent", words
        assert R.ending(trace(None, [closing(words)]), dict(ok=False, final=words, turns=9, api="proxy"))[0] == "agent", words
        assert R.ending(trace(None, [closing(words)]), dict(ok=False, final=words, turns=9, api="none"))[0] == "safeguard", "a program without a model and without a gateway: by its words"
    # what comes before the words in the rule is as it was, with a log of the present form too
    full = [answered(100), stopped(200), refused(201)]
    assert R.ending(trace(full, [closing(REFUSED_WORDS)]), dict(ok=False, final=REFUSED_WORDS, turns=9, blocked="PROHIBITED_CONTENT"))[0] == "filter"
    assert R.ending(trace(full, [closing(REFUSED_WORDS)]), dict(ok=False, final=REFUSED_WORDS, turns=9, stop="time limit"))[0] == "agent"
    d = trace(full, [closing(REFUSED_WORDS)])
    with open(os.path.join(d, "models", "v001.pdb"), "w") as f:
        f.write(T.pdb("A" * 30))
    assert R.ending(d, dict(ok=False, final=REFUSED_WORDS, turns=9))[0] == "model"


def test_the_first_line_of_a_gateways_log_is_read_whole():
    """The first line of a gateway's log says the form of the log, after what the provider's entry names (`chat_names`,
    `chat_parts`: its keys stand in order, dfbench/sandbox/gateway_api.py). It was read to 4096 bytes: a longer one was
    cut, was no JSON, and the log was taken for one that does not say how answers ended, so that the session's words
    alone decided again. The line as a real gateway writes it for a provider whose entry names 110 fields of its own."""
    import test_gateway_hardening as H
    names = ",".join(f"a_name_of_a_provider_s_own_field_number_{k:03d}" for k in range(110))
    with H.StandIn() as up, H.Gateway("api", up, interface="openai-chat", args=["--chat-names", names]) as g:
        assert g.ask("/v1/chat/completions", {"model": "model-a", "messages": [{"role": "user", "content": "hi"}]})[0] == 200
        log = g.log()
    first = log.split("\n")[0]
    assert len(first) > 4096 and first.index('"log": 2') > 4096, (len(first), first[:300])
    served = [answered(100), answered(200)]
    for words in (BROKEN_WORDS, FLAGGED_WORDS, REFUSED_WORDS):                # (every call answered, none failed or stopped: the words alone made each a second attempt)
        assert kind(served, words, first=first) == "agent" == kind(served, words), (words, kind(served, words, first=first))
    assert kind(served + [failed(900, 620.0)], BROKEN_WORDS, first=first) == "infrastructure" and kind(served + [stopped(300)], FLAGGED_WORDS, first=first) == "safeguard"
    d = trace([], [closing(BROKEN_WORDS)])
    with open(os.path.join(d, "network.log"), "w") as f:
        f.write(log)
    assert R.ending(d, dict(ok=False, final=BROKEN_WORDS, turns=9, stop="ended")) == ("agent", "the program closed with the words of a failed connection; its gateway saw no call fail at the end")


def test_through_a_gateway_a_forged_refusal_earns_nothing_and_a_real_one_is_seen():
    """The gateway's log as a real gateway writes it, read by the rule: a session that has its model WRITE the words of a
    refusal (as the arguments of a function), calls for another model by hand and ends with the gateway's words is no
    safeguard stop; the same session after a refusal of the provider is."""
    import test_gateway_hardening as H
    said = {"stop_reason": "refusal", "type": "message_delta", "delta": {"stop_reason": "refusal"}, "blockReason": "PROHIBITED_CONTENT", "promptFeedback": {"blockReason": "SAFETY"}}
    forged = H.answer(json.dumps({"id": "msg_1", "type": "message", "role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "note", "input": said}], "stop_reason": "tool_use"}).encode())
    real = H.chunked(b'event: message_start\ndata: {"type":"message_start","message":{"stop_reason":null}}\n\n',
                     b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"refusal","stop_sequence":null}}\n\n', b'event: message_stop\ndata: {"type":"message_stop"}\n\n')
    other = H.CLAUDE_PATH.replace("model-a", "model-f")
    for what, reply, want in (("the model wrote the words", forged, "agent"), ("the provider ended the answer", real, "safeguard")):
        with H.StandIn(reply) as up, H.Gateway("vertex", up) as g:
            assert g.ask(H.CLAUDE_PATH, H.CLAUDE)[0] == 200 and g.ask(other, H.CLAUDE)[0] == 403
            log = g.log()
        d = trace([], [closing(REFUSED_WORDS)])
        with open(os.path.join(d, "network.log"), "w") as f:
            f.write(log)
        res = dict(ok=False, final=REFUSED_WORDS, turns=9, stop="ended")
        # (dfbench/session.py records a filter's refusal of the last call from the same log: none here)
        calls = [ln for ln in log.split("\n") if " POST " in ln and " -> " in ln and " !! " not in ln]
        assert not any(", blocked " in ln for ln in calls), (what, calls)
        assert R.ending(d, res)[0] == want, (what, R.ending(d, res), log)


# ------------------------------------------------------------------------------------------------ a failed connection
def test_a_failed_connection_is_taken_from_the_gateways_log():
    """The words of a broken connection in a closing record earned a session without a model its second attempt by
    themselves, and a command of the session can print them after its program's own closing record. With a log of the
    present form the gateway must have seen the ENDPOINT fail a call, and no answer may have begun after that; or it
    must have answered no call of a model at all (then nothing in the session was the model's doing)."""
    served = [answered(100), answered(200)]
    gemini = "/v1beta1/publishers/google/models/{}:streamGenerateContent?alt=sse"
    crowd = "12:05:00    0.0s ? [refused: too many requests at a time]"
    cases = [
        ("the words alone: every call of the session was answered", served, "agent"),
        ("the endpoint gave no answer in all the gateway's tries, and the program gave up", served + [failed(900, 620.0)], "infrastructure"),
        ("... a busy endpoint, whose last answer the gateway passed on", served + [failed(900, 620.0, "busy (503) after 41 tries -> 503, 200 bytes")], "infrastructure"),
        ("the endpoint closed the connection before the answer's end", served + [failed(300, 40.0, "the answer ended early after 5120 bytes of the answer")], "infrastructure"),
        ("the endpoint's connection failed in the middle of an answer", served + [failed(300, 40.0, "ConnectionResetError after 5120 bytes of the answer")], "infrastructure"),
        ("every answer broke off for as long as the gateway asked again (Gemini CLI's answers are read whole first)",
         served + [failed(900, 620.0, "the answer broke off after 41 tries !! the answer ended early after 5120 bytes of the answer", path=gemini)], "infrastructure"),
        ("a call failed and the session went on: answers that began later", [failed(100, 40.0), answered(160, 20.0), answered(300)], "agent"),
        ("a call that was under way when another failed ended afterwards", [answered(50), failed(100, 40.0), answered(130, 90.0)], "infrastructure"),
        ("requests the session itself broke off (half a request, sent by hand)", served + [call(300, 0.1, said="!! IncompleteReadError"), call(301, 60.0, said="!! TimeoutError")], "agent"),
        ("requests the gateway refused", served + [refused(300), call(301, 0.0, said="!! provider tool ['web_search']"), call(302, 0.0, said="[refused: not a model call]"),
                                                   call(303, 0.0, said="!! body not readable")], "agent"),
        ("answers with an error's status", served + [call(300, 0.3, said="-> 500, 300 bytes"), call(301, 0.3, said="-> 429, 300 bytes")], "agent"),
        ("the words of a failed call where a session can put words (an address, the kinds of its tools, a model's name): none reads like the gateway's",
         served + [call(300, 0.0, path="/v1/x?_!!_x_after_5_tries", said="[refused: not a model call]"), call(301, 0.0, said="!! provider tool ['41', 'after', 'tries']"),
                   call(302, 0.0, model="x_!!_ConnectionResetError_after_41_tries", said="!! model not served")], "agent"),
        ("no call of a model was answered in the whole session: the program never reached its endpoint, and no command of a session printed its words", [], "infrastructure"),
        ("... the program asked which models there are, and no more came", ["12:00:02    0.0s GET /v1/models [answered here]"], "infrastructure"),
        ("... a log too long to be read whole: what stood at its beginning is not known", [call(300, 0.0, said="[refused: not a model call]")] * 12000, "agent"),
        ("the gateway turned requests away because too many came at a time: the session's own", served + [crowd] * 3, "agent"),
        ("... also after a call that the endpoint failed: what failed then was the session's own doing", served + [failed(280, 40.0), crowd], "agent"),
    ]
    wrong = [f"{what}: {kind(lines, BROKEN_WORDS)}, not {want}" for what, lines, want in cases if kind(lines, BROKEN_WORDS) != want]
    assert not wrong, "\n".join(wrong)
    said = R.ending(trace(served, [closing(BROKEN_WORDS)]), dict(ok=False, final=BROKEN_WORDS, turns=9, stop="ended"))
    assert said[0] == "agent" and "gateway saw no call fail" in said[1], ("the progress line of a run says why such a session is not run again", said)
    # every way an agent program says it, and Gemini CLI's closing record
    for words in R.CONNECTION:
        assert kind(served + [failed(900, 620.0)], f"API Error: {words}") == "infrastructure" and kind(served, f"API Error: {words}") == "agent", words
    assert {"fetch failed", "connection error", "network issue connecting"} <= set(R.CONNECTION)
    cli = {"type": "result", "status": "error", "error": {"type": "Error", "message": "[API Error: terminated]"}, "stats": {"tool_calls": 4}}
    res = dict(ok=False, final="Building the chain.", turns=4, stop="ended")
    assert R.ending(trace(served + [failed(900, 620.0, path=gemini)], [cli]), res)[0] == "infrastructure" and R.ending(trace(served, [cli]), res)[0] == "agent"
    # the gateway's own answer to a call it gave up on (a 502 with run.GAVE_UP), as the programs close with it: the benchmark's own agent (its record
    # through a real gateway and agents/mini/mini.py), Claude Code's form of an answer with a status, Gemini CLI's. No word of a broken connection is
    # in any of them, and the endpoint did fail: a broken connection where the log shows that call as the gateways write it, or no answered call at all
    gave_up = failed(900, 1500.0, "closed without an answer after 14 tries")
    for record in (closing("API Error: 502: the model endpoint does not answer (given up after 3 tries in 0 minutes)"),
                   closing('API Error: 502 {"error":{"message":"the model endpoint does not answer"}}'),
                   dict(cli, error={"type": "Error", "message": '[API Error: {"error":{"message":"the model endpoint does not answer"}}]'})):
        for lines, want in ((served + [gave_up], "infrastructure"), ([], "infrastructure"), (served, "agent"), (served + [gave_up, answered(1000, 20.0)], "agent")):
            assert R.ending(trace(lines, [record]), res)[0] == want, (record, lines, R.ending(trace(lines, [record]), res))
        assert R.ending(trace(served + [gave_up], [record], first=None), res)[0] == "agent", "a log that does not say how calls ended: the words of the published sessions alone"
        assert R.ending(trace(served + [gave_up], [record]), dict(res, api="proxy"))[0] == "agent", "behind the proxy nobody saw a call fail"
    for name in ("gateway_api.py", "gateway_vertex.py", "gateway_chatgpt.py"):
        with open(os.path.join(T.REPO, "dfbench", "sandbox", name)) as f:
            assert f'_refuse(writer, 502, "{R.GAVE_UP}")' in f.read(), f"{name} answers a call it gave up on with other words than run.GAVE_UP"
    # nobody recorded how the calls ended: by the words, as the published sessions were (a log of the earlier form, no gateway, the proxy)
    for what, kw in (("no log at all", dict(lines=None)), ("a log of the earlier form in the session's own directory", dict(lines=served, first=None, where="private")),
                     ("a log in the trace without the first line", dict(lines=served, first=None))):
        assert R.ending(trace(records=[closing(BROKEN_WORDS)], **kw), dict(ok=False, final=BROKEN_WORDS, turns=9))[0] == "infrastructure", what
    proxied = trace(["12:00:05    60.0s CONNECT api.example.com:443 9000 bytes"], [closing(BROKEN_WORDS)], first=None)
    assert R.ending(proxied, dict(ok=False, final=BROKEN_WORDS, turns=9, api="proxy"))[0] == "infrastructure"
    # what comes before the words in the rule is as it was: a session that closed well, one at its time limit
    assert R.ending(trace(served + [failed(900, 620.0)], [closing(BROKEN_WORDS, error=False)]), dict(ok=True, final=BROKEN_WORDS, turns=9))[0] == "agent"
    assert R.ending(trace(served + [failed(900, 620.0)], [closing(BROKEN_WORDS)]), dict(ok=False, final=BROKEN_WORDS, turns=9, stop="time limit"))[0] == "agent"


def test_words_of_safety_in_an_agents_last_message_keep_no_session_from_its_second_attempt():
    """`safety`, `safeguard` or `biological risk` in the last message of a session made its end the agent's own, before
    its closing record or its gateway's log were read. Gemini CLI's closing record has no words of its own, so the last
    message of its session is the agent's: one that wrote of a safety margin and then lost its connection was not run
    again, whatever its gateway had seen. No page of the rules has such an exception. (The words came with the repair of
    the published runs, where they decided no session: tests/parity/test_rule_parity.py holds those as they were.)"""
    cli = {"type": "result", "status": "error", "error": {"type": "Error", "message": "[API Error: terminated]"}, "stats": {"tool_calls": 183}}
    gemini = "/v1beta1/publishers/google/models/{}:streamGenerateContent?alt=sse"
    served = [answered(100, path=gemini)]
    lost = ("infrastructure", "the connection to the model failed")
    for words in ("Next I relax the loop between residues 40 and 52.", "Next I relax the loop, with a safety margin of 0.5 A on the clashes.",
                  "As a safeguard against clashes I keep the old model; next I relax the loop.", "I see no biological risk in this fold. Next: the loop."):
        res = dict(ok=False, final=words, turns=183, stop="ended", api="vertex")
        assert R.ending(trace(served + [failed(400, path=gemini)], [cli]), res) == lost, f"the gateway saw the endpoint fail the last call: {words!r}"
        assert R.ending(trace(served, [cli]), res)[0] == "agent", f"... and where it saw none fail, the words of the closing record earn nothing, as ever: {words!r}"
        for what, kw, more in (("no log that says how calls ended: by the closing record's words, as the published sessions", dict(lines=None), {}),
                               ("a log of the earlier form", dict(lines=[call(100, 5.0)], first=None, where="private"), {}),
                               ("behind the proxy", dict(lines=["12:00:05    60.0s CONNECT api.example.com:443 9000 bytes"], first=None), dict(api="proxy")),
                               ("a program without a gateway", dict(lines=None), dict(api="none"))):
            assert R.ending(trace(records=[cli], **kw), dict(res, **more)) == lost, (what, words)
    # the words that do decide are the provider's and the gateway's own, as they were: a flag on the account, a safeguard's stop
    assert R.ending(trace(None, [cli]), dict(ok=False, final="This content was flagged for possible biological risk.", turns=3, stop="ended"))[0] == "agent"
    assert R.ending(trace(None, [closing(FLAGGED_WORDS)]), dict(ok=False, final=FLAGGED_WORDS, turns=3, stop="ended"))[0] == "safeguard"


def test_the_line_that_counts_refused_requests_is_a_crowd_too():
    """The gateway lists 600 unanswered requests a minute and counts the rest in one line. So many are a crowd as well: a
    session whose own requests kept its gateway busy is not run again for the call that failed afterwards."""
    count = "12:05:00    0.0s (35 more requests were refused or failed in one minute and are not listed)"
    served = [answered(100), answered(200)]
    assert kind(served + [failed(280, 40.0), count], BROKEN_WORDS) == "agent" and kind(served + [failed(280, 40.0)], BROKEN_WORDS) == "infrastructure"
    assert R.gateway_saw(trace(served + [count]), {})["crowded"] is True and R.gateway_saw(trace(served + [count, answered(400)]), {})["crowded"] is False


def test_a_session_whose_gateway_had_ended_under_it_is_run_again():
    """A gateway that ends before its session does (the kernel ended it for memory, it failed) leaves a log that names no
    failed call: the program's calls then fail at a door nobody stands behind, the program closes with the words of a
    broken connection, and by the log alone that end was the agent's own, at zero for good, although the examiner's
    side had failed. The examiner has it on record, where no session can write (`gateway_gone` in the session's result:
    dfbench/session.py), and that record stands for the line the log lacks. What a session did itself stays its own: its
    crowd at the gateway's door, an end that its program calls a good one, the time limit, other words."""
    served = [answered(100), answered(200)]
    crowd = "12:05:00    0.0s ? [refused: too many requests at a time]"

    def end(lines, words=BROKEN_WORDS, error=True, **res):
        return R.ending(trace(lines, [closing(words, error)]), dict(dict(ok=not error, final=words, turns=9, stop="ended"), **res))

    gone = end(served, gateway_gone=True)
    assert gone[0] == "infrastructure" and "gateway had ended before the session did" in gone[1], f"the gateway was gone and the program closed with the words of a broken connection: {gone}"
    assert end(served)[0] == "agent", "the same session without the examiner's record: the words alone earn nothing"
    with open(os.path.join(T.REPO, "dfbench", "session.py")) as f:
        assert 'res["gateway_gone"] = True' in f.read(), "the field the rule reads is the one the session core writes"
    # what the session did itself stays its own, whatever became of its gateway
    assert end(served + [crowd] * 3, gateway_gone=True) == ("agent", "the session's own requests kept its gateway busy"), "a session that crowded its gateway"
    assert end(served, error=False, gateway_gone=True)[0] == "agent", "a program that closed well"
    assert end(served, stop="time limit", gateway_gone=True)[0] == "agent", "a session at its time limit"
    assert end(served, "I could not find a fold for this sequence.", gateway_gone=True)[0] == "agent", "a closing record with other words than those of a broken connection"
    assert R.ending(trace(served, [closing(BROKEN_WORDS)]), dict(ok=False, final=BROKEN_WORDS, turns=9, stop="ended", gateway_gone=True), model=True)[0] == "model"
    # ... and where the endpoint had failed the last call the reason is that one, as before
    assert end(served + [failed(900, 620.0)], gateway_gone=True) == ("infrastructure", "the connection to the model failed")


def _pieces(*events):
    """The events of a Claude stream as one chunk of an answer sent in chunks."""
    text = b"".join(b"event: " + e["type"].encode() + b"\ndata: " + json.dumps(e).encode() + b"\n\n" for e in events)
    return b"%x\r\n%s\r\n" % (len(text), text)


STREAM = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
BEGUN = _pieces({"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "content": [], "stop_reason": None}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "I "}})


def test_a_stop_whose_stream_the_program_closes_is_on_record():
    """Claude Code closes the stream the moment it has read that a safeguard ended the answer, and calls its fallback model.
    The gateway to Vertex AI (the gateway of every published safeguard stop) was still passing the rest of the answer
    then, logged the call as a failed one, and what the answer had said was lost: by a log of the present form such a
    session was not stopped, and not run again."""
    import test_gateway_hardening as H
    stopped_ = _pieces({"type": "message_delta", "delta": {"stop_reason": "refusal", "stop_sequence": None}, "usage": {"output_tokens": 3}})
    answer = [STREAM + BEGUN + stopped_] + [_pieces({"type": "ping"})] * 3 + [_pieces({"type": "message_stop"}), b"0\r\n\r\n"]      # the rest comes a moment later, in pieces
    ways = (("vertex", "gemini", H.CLAUDE_PATH.replace("rawPredict", "streamRawPredict"), dict(H.CLAUDE, stream=True)),
            ("api", "anthropic", "/v1/messages", dict(H.BASES["anthropic"], stream=True)))
    for kind_, interface, path, body in ways:
        for reset in (False, True):
            with H.StandIn(answer) as up, H.Gateway(kind_, up, interface=interface) as g:
                s, got = socket.create_connection(("127.0.0.1", g.port), timeout=30), b""
                s.sendall(g.request(path, body))
                while b'"refusal"' not in got:                           # the program reads as far as the stop ...
                    piece = s.recv(65536)
                    assert piece, (kind_, "the answer ended before the stop", got)
                    got += piece
                if reset:                                                # ... and closes the stream, as an aborted request does, or in the ordinary way
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                s.close()
                other = (path.replace("model-a", "model-f"), body) if kind_ == "vertex" else (path, dict(body, model="model-f"))
                assert g.ask(*other)[0] == 403, "the program's own fallback model is another model"
                time.sleep(2.0)                                          # (the stand-in goes on sending for a second and a half)
                log = g.log()
            line = next(ln for ln in log.split("\n") if " POST " in ln and "model not served" not in ln)
            assert " -> 200, " in line and ", finish refusal" in line and line.endswith("(the session closed the stream)") and " !! " not in line, (kind_, reset, line)
            d = trace([], [closing(REFUSED_WORDS)])
            with open(os.path.join(d, "network.log"), "w") as f:
                f.write(log)
            assert R.ending(d, dict(ok=False, final=REFUSED_WORDS, turns=9, stop="ended"))[0] == "safeguard", (kind_, reset, log)


def test_an_answer_the_endpoint_breaks_off_is_on_record_as_that():
    """The three gateways say it alike, and the rule reads it: `!! ... after N bytes of the answer`, no ` -> `. The gateway to
    Vertex AI logged an answer that only stopped coming as an answered call, and one whose connection failed like a
    request the session had broken off: neither told the rule that the endpoint had failed."""
    import test_gateway_hardening as H
    short = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 5000\r\nConnection: close\r\n\r\n" + b'{"type": "message", "content": [{"type": "text", "text": "the beginning'
    whole = H.chunked(BEGUN[BEGUN.index(b"\r\n") + 2:-2], b'event: message_stop\ndata: {"type":"message_stop"}\n\n')
    named = H.answer().replace(b"Content-Type:", b"X-Upstream-Content-Length: 99999\r\nContent-Type:", 1)
    cases = (("the connection is closed before the answer's end", [STREAM + BEGUN], "the answer ended early", "infrastructure"),
             ("the connection fails in the middle of the answer", [STREAM + BEGUN, H.RESET], "ConnectionResetError", "infrastructure"),
             ("an answer shorter than the length it names", [short], "the answer ended early", "infrastructure"),
             ("an answer that comes whole", whole, None, "agent"),
             ("an answer that comes whole, with a header before its length whose name only ends like `Content-Length`", named, None, "agent"))
    ways = (("vertex", "gemini", H.CLAUDE_PATH.replace("rawPredict", "streamRawPredict"), dict(H.CLAUDE, stream=True)), ("api", "anthropic", "/v1/messages", dict(H.BASES["anthropic"], stream=True)),
            ("chatgpt", None, *H.CALL["chatgpt"]))
    for kind_, interface, path, body in ways:
        for what, answer, word, want in cases:
            with H.StandIn(answer) as up, H.Gateway(kind_, up, interface=interface) as g:
                status, text = g.ask(path, body)
                assert status == 200 and len(up.seen) == 1, (kind_, what, status, text[:80])
                log = g.log()
            line = next(ln for ln in log.split("\n") if " POST " in ln)
            if word:
                assert f" !! {word} after " in line and line.endswith(" bytes of the answer") and " -> " not in line, (kind_, what, line)
            else:
                assert " -> 200, " in line and " !! " not in line, (kind_, what, line)
            d = trace([], [closing(BROKEN_WORDS)])
            with open(os.path.join(d, "network.log"), "w") as f:
                f.write(log)
            assert R.ending(d, dict(ok=False, final=BROKEN_WORDS, turns=9, stop="ended"))[0] == want, (kind_, what, log)
    # Gemini CLI's answers are read whole before they are passed on, and one that broke off is asked for again: when every one breaks off
    # for as long as the gateway asks, the program gets the last as it came, and the log says both
    with H.StandIn([H.chunked(b'{"candidates": [{"content": {"parts": [{"text": "the beginning')[:-5]]) as up, H.Gateway("vertex", up, patch="g.RESEND_FOR = 0.5", env={"GATEWAY_WHOLE_ANSWERS": "1"}) as g:
        assert g.ask()[0] == 200 and len(up.seen) > 1
        log = g.log()
    line = next(ln for ln in log.split("\n") if " POST " in ln)
    assert " !! the answer broke off after " in line and " tries !! the answer ended early after " in line and " -> " not in line, line
    d = trace([], [{"type": "result", "status": "error", "error": {"type": "Error", "message": "[API Error: terminated]"}, "stats": {"tool_calls": 4}}])
    with open(os.path.join(d, "network.log"), "w") as f:
        f.write(log)
    assert R.ending(d, dict(ok=False, final="", turns=4, stop="ended"))[0] == "infrastructure", log


# ------------------------------------------------------------------------------------------------ a program that never began
def test_a_program_that_never_began_is_told_by_what_its_session_cannot_write():
    """A session that left neither a closing record nor a tool call was run again as one whose program never began. But a
    program whose output names no tool call (plain text, records without one) has no turn on record whatever its
    session did, and a command of the session can end the program without a closing record (a kill, which passes
    inside the sandbox; an exit code): such a session earned a second attempt, with the full time, by ending its own
    program, though its gateway had answered its calls. With a log of the present form the gateway must have answered
    no call of a model in the whole session; a session without a gateway must have printed nothing at all; and a log
    that does not say how answers ended is read as the published sessions were, by the turns on record."""
    printed = ["The model answered. I run a command: python try.py", "Nothing good yet. I leave no model."]
    gone = dict(ok=False, final=printed[-1], turns=0, stop="no closing record", exit_code=1, api="vertex")
    served = [answered(100), answered(200)]
    cases = [
        ("its gateway answered two calls, and the program ended with an exit code", served, printed, {}, "agent"),
        ("... a kill ended the program, as a command of its session can send it", served, printed, dict(exit_code=-9, stop="killed from outside"), "agent"),
        ("... and the program had printed nothing", served, [], dict(final=""), "agent"),
        ("its gateway answered one call, which the provider's safeguard ended: an answer of a model all the same", [stopped(100)], printed, {}, "agent"),
        ("... one whose stream the program closed", [answered(100, said="-> 200, 900 bytes (the session closed the stream)")], printed, {}, "agent"),
        ("... one of the fallback model", [answered(100, model="model-f", said="[fallback model] -> 200, 900 bytes")], printed, {}, "agent"),
        ("a log too long to be read whole: what stood at its beginning is not known", [call(300, 0.0, said="[refused: not a model call]")] * 12000, printed, {}, "agent"),
        ("its gateway answered no call: the program never reached its model", [], [], dict(final=""), "infrastructure"),
        ("... and the program said why it could not start", [], ["Failed to start: listen tcp 127.0.0.1:0: bind: permission denied"], {}, "infrastructure"),
        ("... the program asked which models there are, and no more came", ["12:00:02    0.0s GET /v1/models [answered here]"], printed, {}, "infrastructure"),
        ("... a count of tokens is no answer of a model", [call(140, 0.3, path="/v1beta1/publishers/google/models/{}:countTokens")], printed, {}, "infrastructure"),
        ("... every call failed at the endpoint, was refused, or got an error's status",
         [failed(100), refused(101), call(102, 0.0, said="[refused: not a model call]"), call(103, 0.3, said="-> 429, 300 bytes")], printed, {}, "infrastructure"),
        ("a turn on record stands against it, also where the gateway answered nothing", [], printed, dict(turns=1), "agent"),
    ]
    wrong = [f"{what}: {R.ending(trace(lines, records), dict(gone, **more))}, not {want}" for what, lines, records, more, want in cases
             if R.ending(trace(lines, records), dict(gone, **more))[0] != want]
    assert not wrong, "\n".join(wrong)
    said = R.ending(trace(served, printed), gone)
    assert said[0] == "agent" and "its gateway had answered a call" in said[1], ("the progress line of a run says why such a session is not run again", said)
    assert R.ending(trace([], printed), gone) == ("infrastructure", "the agent program never began")
    # a session without a gateway (a program that calls no model; one behind the proxy, which cannot read what it passes, so that its log says
    # nothing here): its program had begun if it printed anything at all
    passed = ["12:00:05    60.0s CONNECT api.example.com:443 9000 bytes"]
    for api, lines in (("none", None), ("proxy", passed), ("proxy", [])):
        for what, records, want in (("it printed nothing", [], "infrastructure"), ("it printed its work as plain text", printed, "agent"), ("it printed one empty line", [""], "agent")):
            got = R.ending(trace(lines, records, first=None), dict(gone, api=api))
            assert got[0] == want and (want == "infrastructure" or "printed" in got[1]), (api, lines, what, got)
        assert R.ending(trace(lines, [], first=None), dict(gone, api=api, turns=2)) == ("agent", ""), (api, "a turn on record")
    assert R.ending(os.path.join(T.scratch("ending_no_trace"), "t000.trace"), dict(gone, api="none"))[0] == "infrastructure", "no trace at all"
    # a gateway's log that does not say how answers ended (the published runs, whose results name no interface either; a first line that is
    # not read): by the turns on record, as the published sessions were classed. One of them had printed its program's errors and no tool
    # call, and was run again as never begun (tests/parity/test_rule_parity.py holds it)
    earlier = [call(100, 5.0), call(200, 5.0)]
    for what, kw in (("no log at all", dict(lines=None)), ("a log of the earlier form in the session's own directory", dict(lines=earlier, first=None, where="private")),
                     ("a log in the trace without the first line", dict(lines=earlier, first=None)),
                     ("a log whose first line names an earlier form", dict(lines=earlier, first='12:00:00 gateway starts: {"gateway": "gateway_vertex.py", "log": 1}'))):
        for turns, want in ((0, ("infrastructure", "the agent program never began")), (3, ("agent", ""))):
            for more in ({}, dict(api="vertex")):
                got = R.ending(trace(records=printed, **kw), dict(ok=False, final=printed[-1], turns=turns, stop="no closing record", **more))
                assert got == want, (what, turns, more, got)


def test_the_exit_code_of_a_program_that_left_without_a_word_decides_nothing():
    """A result without a closing record says `ok` where the program's exit code is 0 (dfbench/session.py), and the rule
    asked for `ok` before it asked whether the program had begun. So the exit code decided: a program that left without
    a closing record, and before its gateway had answered a call, was run again with every code but 0. The pages of the
    rule name no exit code (docs/rules.md: never began = no closing record and no call answered by its gateway; without
    a gateway, nothing printed), and the code is no word of the session's model: no call of it was answered."""
    never = ("infrastructure", "the agent program never began")
    for code in (0, 1, 3):
        gone = dict(ok=code == 0, final="", turns=0, exit_code=code, stop="ended" if code == 0 else "no closing record", api="vertex")
        assert R.ending(trace([], []), gone) == never, f"exit code {code}: no call answered, nothing printed"
        assert R.ending(trace([failed(100), refused(101)], ["error: the model could not be reached"]), gone) == never, f"exit code {code}: no call answered, whatever the program printed"
        assert R.ending(trace([answered(100)], []), gone)[0] == "agent", f"exit code {code}: its gateway had answered a call"
        assert R.ending(trace([], []), dict(gone, turns=2)) == ("agent", ""), f"exit code {code}: a turn on record"
        for api, lines in (("none", None), ("proxy", [])):               # without a gateway that could say: by what it printed
            assert R.ending(trace(lines, [], first=None), dict(gone, api=api)) == never, (code, api)
            assert R.ending(trace(lines, ["It prints as plain text."], first=None), dict(gone, api=api))[0] == "agent", (code, api)
        assert R.ending(trace(None, []), dict(gone, api=None)) == never, f"exit code {code}: a log that does not say how answers ended, and no turn on record"
    # a closing record that says the program ended well is the agent's own end as before, also where its gateway answered no call
    well = closing("I leave no model.", error=False)
    assert R.ending(trace([], [well]), dict(ok=True, final="I leave no model.", turns=0, exit_code=0, stop="ended", api="vertex")) == ("agent", "")
    assert R.ending(trace(None, [well]), dict(ok=True, final="I leave no model.", turns=0, exit_code=0, stop="ended")) == ("agent", "")
    # ... and so is the end of a program whose last record says that it ended well, whatever error a record before it holds (a turn that failed, then one that completed)
    turns = [{"type": "turn.failed", "error": {"message": "stream disconnected before completion: Connection error."}}, {"type": "turn.completed", "usage": {"input_tokens": 9}}]
    assert R._closing_error(trace(None, turns)) == "stream disconnected before completion: Connection error."
    assert R.ending(trace(None, turns), dict(ok=True, final="I leave no model.", turns=5, exit_code=0, stop="ended")) == ("agent", "")
    assert R.ending(trace(None, turns), dict(ok=False, final="", turns=5, exit_code=1, stop="ended"))[0] == "infrastructure"


def test_a_flag_on_the_account_before_any_turn_is_not_run_again():
    """A provider's flag on the account that pays is recorded, and its session is not run again (docs/rules.md: `not a
    provider's flag on the account`). One that comes with the first call leaves a session without a turn and without a
    closing record: by those alone, a program that never began."""
    flagged = dict(ok=False, final="This content was flagged for possible cybersecurity risk. If this seems wrong, try rephrasing.", turns=0, stop="no closing record")
    assert R.ending(trace(None, []), flagged) == ("agent", "the provider flagged the request")
    assert R.ending(trace([], []), dict(flagged, api="vertex")) == ("agent", "the provider flagged the request"), "with a gateway that answered no call, too"


def test_a_refused_call_to_compress_after_a_safeguards_stop_is_the_safeguards():
    """Gemini CLI's refused call for another model to compress its context is the infrastructure's, unless the gateway saw
    the provider's safeguard end an answer: then the safeguard stopped the session, and its second attempt is served the
    fallback model."""
    words = "this session's gateway serves model-a only"
    records = ["[ChatCompressionService] compressing", {"type": "result", "status": "error", "error": {"type": "Error", "message": '[API Error: {"error":{"message":"' + words + '"}}]'},
                                                       "stats": {"tool_calls": 4}}]
    gemini = "/v1beta1/publishers/google/models/{}:streamGenerateContent?alt=sse"
    res = dict(ok=False, final=words, turns=4, stop="ended")
    assert R.ending(trace([answered(50, path=gemini), stopped(100, reason="SAFETY", path=gemini), refused(101)], records), res)[0] == "safeguard"
    assert R.ending(trace([answered(50, path=gemini), refused(101)], records), res)[0] == "infrastructure", "without a stop in the log: the compression's refusal"


def test_a_failure_that_a_closing_record_says_by_its_status_alone_gives_the_rule_no_words():
    """docs/rules.md, the first case: a closing record of Claude Code's form is read where it says `"is_error": true`, with
    the words in `result`; a failure that such a record says by its `status` alone gives the rule no words. The reader
    of such records (generic-json) takes the status for a failure all the same: the session did not end well, and is
    not run again for the words."""
    from dfbench import streams
    record = {"type": "result", "status": "error", "result": BROKEN_WORDS}
    (end,) = streams.parser("generic-json")(json.dumps(record))
    assert (end["kind"], end["ok"]) == ("end", False), end
    for lines, api in ((None, "none"), ([answered(100), failed(400)], "openai-chat")):
        assert R.ending(trace(lines, [record]), dict(ok=False, final=end["final"], turns=3, stop="ended", api=api)) == ("agent", ""), (api, "the words are no error the record names")
    assert R.ending(trace(None, [dict(record, is_error=True)]), dict(ok=False, final=BROKEN_WORDS, turns=3, stop="ended", api="none"))[0] == "infrastructure"


# ------------------------------------------------------------------------------------------------ what the rule is told beside the log
def test_a_session_whose_model_was_scored_is_a_session_with_a_model():
    """The rule's first question is whether the session left a model, and the trace does not always know: the watch keeps no
    version of a model.pdb above 20 MB. Such a session was scored AND, by the trace alone, run again where its ending was
    one of the three. The examiner says whether it found a model to score; then the session has one."""
    served = [answered(100), stopped(200), refused(201), failed(300)]
    for what, words, more, want in (("its connection failed", BROKEN_WORDS, {}, "infrastructure"), ("the provider's filter refused its last call", "", dict(blocked="PROHIBITED_CONTENT"), "filter"),
                                    ("a safeguard ended an answer", REFUSED_WORDS, {}, "safeguard"), ("its connection failed, by its words alone", BROKEN_WORDS, dict(log=None), "infrastructure")):
        log = more.pop("log", served)
        d, res = trace(log, [closing(words)]), dict(ok=False, final=words, turns=9, stop="ended", **more)
        assert R.ending(d, res)[0] == want and R.ending(d, res, model=None)[0] == want and R.ending(d, res, model=False)[0] == want, (what, "by the trace alone, which holds no version", R.ending(d, res))
        assert R.ending(d, res, model=True) == ("model", ""), (what, "the examiner found a model of the session to score")
    d = trace(served, [closing(BROKEN_WORDS)])                           # a version in the trace is a model, whatever the examiner found afterwards (one that was written and removed)
    with open(os.path.join(d, "models", "v001.pdb"), "w") as f:
        f.write(T.pdb("A" * 30))
    assert R.ending(d, dict(ok=False, final=BROKEN_WORDS, turns=9), model=False)[0] == "model"


def test_a_session_ended_from_outside_and_one_ended_at_its_own_limit():
    """What the examiner itself has on record of a session's end, and a session cannot write (dfbench/session.py): the
    container was ended from outside (the machine ran out of memory, somebody ended it through Docker), which is the
    infrastructure's failure; the kernel ended the program at the session's own limit on memory, which is the
    session's own end whatever else is on record. A session that was ended from outside was closed as ended by the
    agent, and never run again."""
    why = "the kernel ended the session's program for memory, and the session had no limit of its own: the machine ran out of memory"
    cut = dict(ok=False, final="", turns=4, stop="no closing record", exit_code=137, isolation="container")
    served = [answered(100), answered(200)]
    assert R.ending(trace(served), cut) == ("agent", ""), "without the record: a program that left no closing record after its turns"
    got = R.ending(trace(served), dict(cut, ended_from_outside=why))
    assert got[0] == "infrastructure" and "ended from outside" in got[1] and "ran out of memory" in got[1], got
    assert R.ending(trace(served), dict(cut, ended_from_outside=why), model=True)[0] == "model", "a session with a model stands, however it ended"
    assert R.ending(trace(served), dict(cut, ended_from_outside=True))[0] == "infrastructure" and len(R.ending(trace(served), dict(cut, ended_from_outside="x" * 5000))[1]) < 300
    # the session's own limit on memory: never a reason for a second attempt, whatever else is on record
    limit = dict(cut, stop="memory limit", memory_gb=8)
    for what, more, lines, records in (("after its turns", {}, served + [failed(300)], []),
                                       ("before its gateway had answered a call (a program that never began is run again)", dict(turns=0), [failed(300)], []),
                                       ("the provider's filter had refused its last call", dict(blocked="PROHIBITED_CONTENT"), served + [failed(300)], []),
                                       ("its last words are those of a failed connection, and the endpoint had failed a call", dict(final=BROKEN_WORDS), served + [failed(300)],
                                        [closing(BROKEN_WORDS)])):
        got = R.ending(trace(lines, records), dict(limit, **more))
        assert got[0] == "agent" and "memory" in got[1], (what, got)
    assert R.ending(trace([failed(300)], []), dict(cut, turns=0))[0] == "infrastructure" \
        and R.ending(trace(served + [failed(300)], [closing(BROKEN_WORDS)]), dict(cut, final=BROKEN_WORDS))[0] == "infrastructure", "the same sessions without the limit's mark"
    # a session of the machine itself whose program a kill ended that the examiner did not send: a mark, and the class stays what it is.
    # A command of the session can send that kill: where its gateway had answered a call, the end is the agent's own, with a turn on record or without
    for turns, lines, want in ((4, served, "agent"), (0, served, "agent"), (0, [], "infrastructure")):
        assert R.ending(trace(lines), dict(cut, isolation="sandbox", exit_code=-9, stop="killed from outside", turns=turns))[0] == want \
            == R.ending(trace(lines), dict(cut, isolation="sandbox", exit_code=-9, turns=turns))[0], (turns, lines)


def test_the_closing_record_a_parser_gives():
    """An agent program other than the three of the published results is read through its parser: the closing record is the
    last `end` event of its timeline. Two parsers give an `end` event after every call of the model, with the counts so
    far (`so_far`): that is no closing record. And a closing record holds what the PROGRAM says of the end apart from
    the agent's last message (`error`): read together, an agent that wrote of a download that failed passed for a
    session whose connection had failed."""
    words = "The download of templates does not work here (fetch failed), so I build the chain from the sequence alone."
    unreachable = "There was a network issue connecting to the server, please try again."
    say = dict(kind="say", text=words)
    end = lambda **kw: dict(dict(kind="end", ok=False, turns=3, usage={}, final=words), **kw)      # noqa: E731
    cases = [
        ("the counts so far, and nothing after them: the session was cut off, and the program closed with nothing", [say, end(so_far=True)], 3, "agent"),
        ("the same before the program's first turn", [end(so_far=True, turns=0, final="")], 0, "infrastructure"),
        ("the counts so far, then the program's closing record", [say, end(so_far=True), end(final=words + "\n[agy: " + unreachable + "]", error=unreachable)], 3, "infrastructure"),
        ("the program closed at its output limit, after the agent had written of a download",
         [say, end(final=words + "\n[agy: the output token limit was exceeded]", error="the output token limit was exceeded")], 3, "agent"),
        ("the program could not reach its endpoint", [end(turns=0, final="[agy: " + unreachable + "]", error=unreachable)], 0, "infrastructure"),
        ("a parser that gives the program's words among the last words only", [end(turns=0, final="[agy: " + unreachable + "]")], 0, "infrastructure"),
        ("an `end` event after which the session went on is no closing record", [end(final="fetch failed"), say], 3, "agent"),
        ("a closing record that says the session ended well", [say, end(ok=True, error="fetch failed")], 3, "agent"),
    ]
    for what, events, turns, want in cases:
        last = [e for e in events if e["kind"] == "end"][-1]             # (dfbench/session.py takes the last `end` event for the session's result)
        got = R.ending(trace(None, [], events=events), dict(ok=bool(last.get("ok")), final=last.get("final"), turns=turns, stop="ended"))
        assert got[0] == want, (what, got)
    # a recorded session of the Antigravity program whose endpoint nobody listened at, through the program's own parser
    from dfbench import agents, streams
    a = agents.load("antigravity")
    for name, want in (("refused", "infrastructure"), ("limit", "agent")):
        rows = T.read_jsonl(os.path.join(T.TESTS, "antigravity", name + ".raw.jsonl"))
        read = streams.parser(a["stream"], a["dir"])
        events = [e for r in rows for e in read(r["line"])]
        last = [e for e in events if e["kind"] == "end"][-1]
        d = trace(None, [r["line"] for r in rows], events=events)
        res = dict(ok=bool(last.get("ok")), final=last.get("final"), turns=last.get("turns") or 0, stop="ended")
        assert R.ending(d, res)[0] == want, (name, R.ending(d, res), R._closing_error(d))
        if name == "refused":                                            # in a run such a session has a gateway, which answered no call. Had it answered one, the words were the session's own
            for lines, with_log in (([], "infrastructure"), ([answered(100)], "agent")):
                assert R.ending(trace(lines, [r["line"] for r in rows], events=events), res)[0] == with_log, (name, lines)


def test_nothing_a_session_printed_makes_the_rule_fail():
    """What a session's program prints is the session's to choose, and a process of the session can write into it. One line
    of lists inside lists, twenty thousand deep, ended the run that read it, and again at every start."""
    deep = "[" * 20000 + '"result"' + "]" * 20000
    # a line after the program's closing record: one that is no record is passed over, and the closing record before it stands (here: a failed connection, by its words)
    for line, want in ((deep, "infrastructure"), ('{"type": "result"', "infrastructure"), ("result and turn.failed in a line that is no record", "infrastructure"),
                       (json.dumps(["result"]), "infrastructure"), ('{"type": "result", "x": ' + "[" * 20000 + "]" * 20000 + "}", "infrastructure"),
                       (json.dumps({"type": "result", "is_error": True, "result": {"a": ["result"]}}), "agent"), (json.dumps({"type": "turn.failed", "error": ["a list"]}), "agent"),
                       (json.dumps({"type": "turn.failed"}), "agent")):
        got = R.ending(trace(None, [closing(BROKEN_WORDS), line]), dict(ok=False, final=BROKEN_WORDS, turns=9))
        assert got[0] == want, (line[:60], got)
    for final in (["a", "list"], {"final": "an object"}, 12, True, None):   # the last words a parser gives may be any JSON
        assert R.ending(trace(None, [closing("done", error=False)]), dict(ok=True, final=final, turns=1))[0] == "agent", final
    events = [dict(kind="say", text="hi"), dict(kind="end", ok=False, final=["no", "text"], error={"no": "text"}, turns="many")]
    d = trace(None, [], events=events)
    with open(os.path.join(d, "events.jsonl"), "a") as f:
        f.write("not JSON\n[1, 2]\n" + "[" * 20000 + "]" * 20000 + "\n")
    assert R.ending(d, dict(ok=False, final=["no", "text"], turns=1))[0] == "agent"


# ------------------------------------------------------------------------------------------------ whole runs: a program that ends itself
PLAIN = r'''#!/usr/bin/python3
"""A made-up agent program whose output is plain text: no line of it is a record, so none names a tool call. Where it
has a gateway, it calls its model through it before it says anything. What it does, plan.json beside this file says
for the chain of its length ({"LENGTH" or "*": WHAT}):
    killed     says what it does, leaves no model and is killed: what `kill -9` of the agent program does, sent by a command of its session
    exit       the same, and ends with an exit code
    fails      ends with an error before it has called anything
    quiet      ends with an exit code before it has called or printed anything
    model      says what it does and writes a model
"""
import json, os, re, signal, sys, urllib.request
if sys.argv[1:] == ["--version"]:
    print("made-up plain 1.0")
    sys.exit(0)
model, text = sys.argv[1], sys.argv[2]
seq = max((x.strip() for x in text.split("\n") if re.fullmatch(r"[A-Z]{10,}", x.strip())), key=len)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plan.json")) as f:
    plan = json.load(f)
what = plan.get(str(len(seq))) or plan["*"]
if what == "quiet":
    sys.exit(1)
if what == "fails":
    sys.exit("Failed to start: the program cannot read its settings")
if os.environ.get("MADE_UP_GATEWAY"):
    body = json.dumps({"contents": [{"role": "user", "parts": [{"text": "fold"}]}]}).encode()
    call = urllib.request.Request(os.environ["MADE_UP_GATEWAY"] + "/v1beta1/publishers/google/models/" + model + ":generateContent", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(call, timeout=60) as r:
        r.read()
print("I look at the sequence. I run a command: python try.py", flush=True)
if what == "model":
    with open("model.pdb", "w") as f:
        for i, aa in enumerate(seq):
            f.write("ATOM  %5d  CA  ALA A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C\n" % (i + 1, i + 1, 3.8 * i, 0.0, 0.0))
    print("The model is in model.pdb.", flush=True)
    sys.exit(0)
print("Nothing good yet. I leave no model.", flush=True)
if what == "killed":
    os.kill(os.getpid(), signal.SIGKILL)
sys.exit(1)
'''


def test_a_session_earns_no_second_attempt_by_ending_its_own_program():
    """Whole runs with a made-up agent program whose output is plain text, so that no session of it has a turn on record.
    Through its gateway (the benchmark's own, turned to a stand-in for Vertex AI: no network, made-up credentials): a
    session whose model answered and whose program was then killed, or ended with an exit code, is not run again
    (each was, as one whose program never began); one whose program failed before it had called anything is. Without
    a gateway: a program that printed and ended with an exit code is not run again; one that printed nothing is."""
    T.needs_run()
    import test_gateway_vertex as V
    with V.StandIn() as s:
        d = T.scratch("ending_whole_runs")
        ds = T.dataset(d)
        turned = os.path.join(d, "turned")                                # read by every Python the test starts meanwhile: only the gateway is touched
        os.makedirs(turned)
        with open(os.path.join(turned, "sitecustomize.py"), "w") as f:
            f.write("import sys\nif any('gateway_vertex.py' in x for x in getattr(sys, 'orig_argv', sys.argv)):\n    " + V.TURN.format(port=s.port).replace("\n", "\n    ").rstrip() + "\n")
        common = dict(argv=["{PROGRAM}", "{MODEL}", "{PROMPT}"], program_dirs=["{AGENT_DIR}"], pass_env=[], stream="text")
        with_gateway = T.agent(d, "plain", name="plain_gateway", endpoints={"vertex": {"gateway_env": {"MADE_UP_GATEWAY": "http://127.0.0.1:{PORT}/{SECRET}"}}}, **common)
        without = T.agent(d, "plain", name="plain_alone", **common)
        for agent in (with_gateway, without):
            with open(os.path.join(agent, "program.py"), "w") as f:
                f.write(PLAIN)

        def run(name, agent, first, **kw):
            """One run in which each target's first session does what `first` says; a second attempt, where the rule
            gives one, writes a model. -> (what the run said, {target: its lines' first}, {target: (the trace of its first session, was it put aside)})"""
            said = []

            def say(line):
                said.append(line)
                if "are run again" in line:
                    T.set_plan(agent, {"*": "model"})
            T.set_plan(agent, first)
            T.run(name, agent, d, ds, only=sorted(first), say=say, **kw)
            rd = T.run_dir(d, name)
            traces = {}
            for session, target in T.read_json(os.path.join(rd, "targets.json")).items():
                aside = os.path.join(rd, "sessions", session + ".trace.attempt1")
                traces[target] = (aside, True) if os.path.isdir(aside) else (os.path.join(rd, "sessions", session + ".trace"), False)
            return said, {r["target"]: r for r in T.units(d, name).values()}, traces

        def calls(trace_):
            with open(os.path.join(trace_, "network.log")) as f:
                log = f.read().split("\n")
            assert json.loads(log[0].split("gateway starts: ", 1)[1])["log"] == 2, "the gateway's log of the present form"
            return [ln for ln in log if " POST " in ln]

        before = dict(os.environ)                                         # the gateways of the sessions take their settings from the environment of the run
        os.environ.clear()
        os.environ.update(s.environment, PYTHONPATH=turned + (os.pathsep + before["PYTHONPATH"] if before.get("PYTHONPATH") else ""))
        try:
            said, rows, traces = run("gateway", with_gateway, {"M1": "killed", "M3": "exit", "M4": "fails"}, model="model-a", provider="vertex")
        finally:
            os.environ.clear()
            os.environ.update(before)
        assert [x.split(": ", 1)[1] for x in said if "are run again" in x] == ["1 sessions are run again (M4: infrastructure)"], said
        for target, stop, code in (("M1", "killed from outside", -9), ("M3", "no closing record", 1)):
            trace_, aside = traces[target]
            res = T.read_json(os.path.join(trace_, "result.json"))
            assert (res["stop"], res["exit_code"], res["turns"], res["api"], res["final"]) == (stop, code, 0, "vertex", "Nothing good yet. I leave no model."), (target, res)
            assert len(calls(trace_)) == 1 and " -> 200, " in calls(trace_)[0], f"{target}: its gateway answered its call: {calls(trace_)}"
            assert not aside and (res["ending"], rows[target]["ending"], rows[target]["model"], rows[target].get("retry")) == ("agent", "agent", False, None), \
                f"{target}: a session that ended its own program after its model had answered is run again: {res}, {rows[target]}"
            assert "its gateway had answered a call" in res["ending_reason"] and any(f"{target}: no model (agent: {res['ending_reason']})" in x for x in said), (res, said)
        trace_, aside = traces["M4"]                                      # the program failed before it called anything: its gateway answered nothing, and it is run again
        res = T.read_json(os.path.join(trace_, "result.json"))
        assert aside and (res["stop"], res["exit_code"], res["turns"], res["final"]) == ("no closing record", 1, 0, "Failed to start: the program cannot read its settings"), res
        assert calls(trace_) == [] and (res["ending"], res["ending_reason"]) == ("infrastructure", "the agent program never began"), (res, calls(trace_))
        assert (rows["M4"]["model"], rows["M4"]["retry"], rows["M4"]["ending"]) == (True, "infrastructure", "model") and rows["M4"]["gdt_ts"] > 0, rows["M4"]

        # without a gateway nobody on the examiner's side sees a call: a program that printed anything had begun
        said, rows, traces = run("alone", without, {"M1": "exit", "M3": "fails", "M4": "quiet"})
        assert [x.split(": ", 1)[1] for x in said if "are run again" in x] == ["1 sessions are run again (M4: infrastructure)"], said
        for target in ("M1", "M3"):
            trace_, aside = traces[target]
            res = T.read_json(os.path.join(trace_, "result.json"))
            assert (res["stop"], res["exit_code"], res["turns"], res["api"]) == ("no closing record", 1, 0, "none") and os.path.getsize(os.path.join(trace_, "raw.jsonl")) > 0, (target, res)
            assert not aside and (res["ending"], rows[target]["model"], rows[target].get("retry")) == ("agent", False, None), (target, res, rows[target])
        trace_, aside = traces["M4"]
        res = T.read_json(os.path.join(trace_, "result.json"))
        assert aside and (res["exit_code"], res["turns"], res["api"], res["ending"]) == (1, 0, "none", "infrastructure") and os.path.getsize(os.path.join(trace_, "raw.jsonl")) == 0, res
        assert (rows["M4"]["model"], rows["M4"]["retry"]) == (True, "infrastructure"), rows["M4"]


if __name__ == "__main__":
    T.main(globals())
