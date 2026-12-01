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
"""Antigravity CLI: its records as a timeline (agents/antigravity/stream.py), its description, its stand-in endpoint, and,
where Docker, the session image and the program are, stand-in sessions in a container without network. No test calls a
model: what sessions with a model printed is kept beside this file and read here (`real`, `real_limit`, `trial`).

    python tests/test_antigravity.py [WORD ...]

The records the parser is tried on lie beside this file, tests/antigravity/NAME.raw.jsonl, in the form of a session's trace
({"t": seconds, "line": what the program printed, on either stream}):

    trial        REAL: the one earlier session with a model (gemini-4-neon, in the sandbox, where the program had no terminal).
                 The paths of the machine it ran on are replaced by /work, its dates by another day; nothing else is changed
    real         REAL: a whole session with a model through the benchmark's gateway (gemini-4-neon on Vertex AI, effort high, one
                 target of CASP16 closed-book, 15 minutes, in a session's container with the program of the session image): 45
                 tool calls, 25 model calls, ended by itself with a model that was scored. Its day is replaced by another day and
                 the number of the account in what `ls -l` printed by 1000; nothing else is changed (its paths are a container's)
    real_limit   REAL: the same with three minutes: the session's time was over while a call of the model was under way, and
                 the program ended the session itself. Day and account number replaced in the same way

the others were made against the stand-in (agents/antigravity/standin.py) in a container without network (dates replaced too):

    commands     a command, a file read, a file written, a command that fails
    picture      a picture read
    background   a command that goes on in the background while the session works on
    limit        every answer at the output limit
    time         the program's own time limit
    broken       broken tool calls
    busy         a model endpoint that is busy once
    refused      an endpoint nobody listens at (the program then prints its address)

The last tests start the program themselves and skip, with the reason, without Docker (DFB_DOCKER), the session image or the
program. The program is the session image's own where the image was built with it (docker/build.sh --agents antigravity;
DFB_SESSION_IMAGE names an image of another tag); else the one of this machine (HARNESS_ANTIGRAVITY), laid into the
container at the image's place for it. The last two are whole runs, `dfb run --isolation container`, with the stand-in
as the provider on this machine: they take the program of the session image and no other. One leaves a model that is
scored; the other is ended by the program at the session's time. After each, nothing of the session's container is left.

The program listens on local ports of its own when a session starts. The sandbox lets it, in a session's container and
nowhere else, because the description asks for that (`listen`, beside the pseudo-terminals): the six tests that start a
session show that it then starts, and that its own helper reaches nothing there. One of them holds a stated limit as it
is: a command of the agent can start the program itself a second time, which is a second conversation with the model.
"""
import base64
import importlib.util
import json
import os
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
import zlib

import support as T
from dfbench import agents, config as C, session, streams

HERE = os.path.dirname(os.path.abspath(__file__))
AGENT = os.path.join(C.AGENTS, "antigravity")
MODEL, SECRET = "gemini-4-neon", "0123456789abcdef0123456789abcdef"
PORT = 18431                                                         # inside a container that has no network: no other can hold it
OTHERS = ("gemini-3.1-flash-lite-preview", "gemini-3.8-flash")       # the two models the program asks on its own account
TASK = "Stand-in session.\nSay the single word: ready"
FIVE = ["read_file", "run_command", "write_file", "edit_file", "manage_task"]
# What a session of this agent is given beyond the rules, in a container of its own (dfbench/container.py names them in this
# order): a TCP port of the kernel's choice to listen on, and pseudo-terminals. Without the first the program ends at once,
# before any call of a model: `Failed to start: listen tcp 127.0.0.1:0: bind: permission denied`, exit code 1.
GIVEN = ["listen", "pty"]


def module(name):
    """A fresh copy of a file of the agent's directory as a module (given no memory, the parser keeps what it knows of its one session in the file itself)."""
    spec = importlib.util.spec_from_file_location(f"antigravity_{name}_{time.monotonic_ns()}", os.path.join(AGENT, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def kept(name):
    return T.read_jsonl(os.path.join(HERE, "antigravity", name + ".raw.jsonl"))


def timeline(rows, parser=None):
    """-> the events of printed lines, each with the second its line came."""
    events = (parser or module("stream")).events
    return [dict(t=r["t"], **e) for r in rows for e in events(r["line"])]


def of(events, kind):
    return [e for e in events if e["kind"] == kind]


def kinds(events, but=("end", "other")):
    return [e["kind"] for e in events if e["kind"] not in but]


def header(request, name):
    """A header of a request the stand-in wrote down, whatever the case of its name."""
    return {k.lower(): v for k, v in request["headers"].items()}.get(name)


def closing(rows):
    """The program's own closing record among the printed lines, or None."""
    for r in rows:
        if r["line"].startswith('{"event":"result"'):
            return json.loads(r["line"])["result"]
    return None


def step(who, index, state, kind, **more):
    """A step record as the program prints one."""
    return json.dumps({"event": "step_update", "step_update": dict(conversation_id=who, step_index=index, state=state, step_type=kind, **more)})


def result(who, **more):
    """A closing record as the program prints one."""
    return json.dumps({"event": "result", "result": dict(conversation_id=who, **more)})


# ------------------------------------------------------------------------------------------------ the parser on kept records
def test_the_earlier_session_with_a_model():
    ev = timeline(kept("trial"))
    tools, results, ends = of(ev, "tool"), of(ev, "result"), of(ev, "end")
    assert [t["name"] for t in tools] == ["run_command", "read_file", "read_file", "read_file", "run_command", "read_file", "read_file"], tools
    assert json.loads(tools[4]["input"]) == {"CommandLine": "echo hello"} and json.loads(tools[1]["input"]) == {"Path": "/work/pdb/README.txt"}
    assert [r["error"] for r in results] == [True, False, False, False, True, False, False], "the two commands failed: the session had no terminal"
    assert "failed to create PTY" in results[0]["text"] and results[1]["text"] == "13 lines, 1124 bytes"
    assert not of(ev, "say") and not of(ev, "think"), "the model said nothing, and the program prints no reasoning"
    # No closing record: the session was ended at its time limit. Every model call left the counts up to there, and the last stand.
    assert len(ends) == 3 and not any(e["ok"] for e in ends) and all(e["record"] == "agent_response" for e in ends)
    assert all(e["so_far"] is True for e in ends), "each says that it holds the counts so far and is no closing record of the program"
    fresh, cached, out, reasoning = 4654 + 7700 + 8987, 4655 + 12356, 777 + 287 + 65536, 441 + 127 + 65536
    assert ends[-1]["turns"] == 7 and ends[-1]["usage"] == dict(input=fresh, cached=cached, output=out - reasoning, reasoning=reasoning, input_tokens=fresh + cached,
                                                               output_tokens=out, total_tokens=fresh + cached + out, model_calls=3), ends[-1]
    assert ev[-1]["kind"] == "other" and ev[-1]["record"].startswith("error_message"), \
        "its last answer ended at the output limit and was thrown away: the last record says an error was noted"
    assert not of(ev, "retry"), "what the program did next was never printed"


def test_a_whole_session_with_a_model():
    """REAL (the records of `real`): fifteen minutes of a model at work through the benchmark's gateway, in a session's
    container. What only such a session shows of the records in one piece: commands that go to the background and that
    the model ends itself, what the program holds back meanwhile, pictures, and a closing record with the sums."""
    rows = kept("real")
    ev = timeline(rows)
    tools, results, ends = of(ev, "tool"), of(ev, "result"), of(ev, "end")
    names = [t["name"] for t in tools]
    assert {n: names.count(n) for n in FIVE} == dict(read_file=10, run_command=15, write_file=4, edit_file=7, manage_task=9) and len(names) == 45, \
        f"the five functions the model is offered, and no other: {sorted(set(names))}"
    assert len(results) == 45 and not any(r["error"] for r in results) and not of(ev, "retry") and not of(ev, "think"), "every call ended, none failed, no model call was made again"
    assert len(of(ev, "other")) == 5 and all(o["record"].startswith("system_message") and "reader" not in o for o in of(ev, "other")), \
        "no line the parser could not read: the five others are the program's notices that a command in the background was over"
    # The model said nothing between its calls: one message, its last, which the closing record holds too. That record is the
    # last event and the one `end` event that is a closing record; its sums are those of the 25 model calls before it.
    (said,), last = of(ev, "say"), ends[-1]
    assert last is ev[-1] and last["ok"] and last["turns"] == 45 and not {"so_far", "error", "ended", "record"} & set(last), last
    assert last["final"] == said["text"] == closing(rows)["response"].strip() and len(said["text"]) == 2963
    assert len(ends) == 26 and all(e["so_far"] is True and not e["ok"] for e in ends[:-1]) and ends[-2]["usage"] == last["usage"]
    u = last["usage"]
    assert u == dict(input=374968, cached=1641077, output=41046, reasoning=38313, input_tokens=2016045, output_tokens=79359, total_tokens=2095404, model_calls=25)
    assert u["input"] + u["cached"] == u["input_tokens"] and u["total_tokens"] - u["input_tokens"] == u["output_tokens"], "the names the cost rule of dfbench/session.py reads"
    # (The gateway answered 25 calls of that session. Of 23 it kept the answer to its end, and in each the provider's own counts
    # were the program's: promptTokenCount = input + cached, candidates + thoughts = output_tokens, totalTokenCount = total_tokens.
    # The program's own total, below, leaves out what was read from the provider's cache.)
    assert closing(rows)["usage"]["total_tokens"] == 374968 + 79359 and closing(rows)["num_turns"] == 1
    # A command that outlasts its wait goes on in the background, and until it is over the program prints nothing: four model
    # calls and nine tool calls of 42 seconds (their own stamps say when they were) came in one moment, behind that command's end.
    slow = [t for t in tools if json.loads(t["input"]).get("CommandLine") == "python3 fold.py && time_left"][0]
    held = [e for e in ev if e["t"] == 643.4]
    assert slow["t"] == 560.5 and not [e for e in ev if 560.5 < e["t"] < 643.4] and len(held) == 23 and len([e for e in held if e["kind"] == "end"]) == 4
    assert [e["name"] for e in held if e["kind"] == "tool"] == ["write_file", "manage_task", "read_file", "run_command", "read_file", "run_command", "read_file", "read_file", "manage_task"]
    stamps = [e["text"][12:32] for e in held if e["kind"] == "result" and e["text"].startswith("Created At: ")]
    assert (stamps[0], stamps[-1]) == ("2000-01-02T23:00:06Z", "2000-01-02T23:00:48Z"), "the time of such an event in a timeline is the time its record was printed"
    # The model ended that command itself (manage_task with the action `kill`). The record of a command that was ended so says
    # DONE and holds no output: its result is empty, and no error. (One that ends by itself has its output: `background`.)
    assert (held[0]["kind"], held[0]["text"], held[0]["error"]) == ("result", "", False), held[0]
    assert [json.loads(e["input"])["Action"] for e in held if e["kind"] == "tool" and e["name"] == "manage_task"] == ["status", "kill"]
    done = [json.loads(r["line"])["step_update"] for r in rows if '"step_type":"tool"' in r["line"] and '"state":"DONE"' in r["line"]]
    without = [b["tool_info"]["parameters"]["CommandLine"] for b in done if b["tool_name"] == "run_command" and "output" not in b["tool_info"]]
    assert len(done) == 45 and len(without) == 3 == [json.loads(t["input"]).get("Action") for t in tools].count("kill") and without[0] == "python3 fold.py && time_left", without
    # Two pictures of the viewer were read: of a picture the records hold nothing (the model got each inside the tool's answer).
    seen = [k for k, e in enumerate(ev) if e["kind"] == "tool" and e["name"] == "read_file" and json.loads(e["input"])["Path"].endswith(".png")]
    assert len(seen) == 2 and all((ev[k + 1]["kind"], ev[k + 1]["text"], ev[k + 1]["error"]) == ("result", "", False) for k in seen)
    assert "[local address]" not in json.dumps(ev) and "[not kept]" not in json.dumps(ev), "this session printed no address of the machine itself: nothing was taken out"


def test_a_session_with_a_model_at_the_programs_own_time_limit():
    """REAL (the records of `real_limit`): the session's three minutes were over while the third call of the model was
    under way. The program ended the session itself: three notices on its error stream, then its closing record."""
    rows = kept("real_limit")
    ev = timeline(rows)
    last, notices, ends = ev[-1], of(ev, "other"), of(ev, "end")
    assert last["kind"] == "end" and not last["ok"] and "so_far" not in last and last["ended"] == "time_limit" and session.ENDED[last["ended"]] == "time limit", \
        "dfbench/session.py records such a session as at its time limit, like one the examiner had to end"
    assert closing(rows)["status"] == "ERROR" and closing(rows)["finished_reason"] == "print_timeout"
    assert last["error"] == "print timeout after 3m0s with the turn still in progress; the response is partial" and last["final"] == "[agy: " + last["error"] + "]", last
    assert [n["record"][:30] for n in notices] == ["[agy] print timeout after 3m0s", "error: print timeout after 3m0", 'AGY_ERROR: {"short_error":"pri'], notices
    assert all(n["t"] == last["t"] == 180.7 for n in notices) and rows[0]["t"] == 0.7, \
        "the program ends the session three minutes after it began itself: the examiner, which would end it three minutes later, had nothing to end"
    # The counts are those of the two calls that had ended. The call that was under way is in no count of the program (its
    # gateway had begun to pass an answer: three calls in its log for the two here): its tokens are in neither `usage` nor a cost.
    assert last["usage"] == ends[-2]["usage"] == dict(input=7495, cached=2411, output=154, reasoning=3623, input_tokens=9906, output_tokens=3777, total_tokens=13683, model_calls=2)
    assert len(ends) == 3 and ends[-2]["so_far"] is True and last["turns"] == 2 and len(of(ev, "tool")) == len(of(ev, "result")) == 2 and not of(ev, "say")


def test_forms_of_a_result_that_a_session_with_a_model_showed():
    """Records in the forms a longer session with a model printed them (45 minutes, open-book, 174 tool calls: too long to
    keep whole; the conversation's id is shortened here and the outputs are cut to their first and last lines)."""
    stream, memory = module("stream"), {}
    # A call that the program itself failed: the agent told it to end a command in the background that had ended by then.
    call = {"name": "manage_task", "parameters": {"Action": "kill", "TaskId": "c/task-137"}}
    words = 'cannot kill task "c/task-137": task is not running (status: DONE)'
    refusal = dict(call, error={"type": "TOOL_ERROR", "message": words})
    ev = stream.events(step("c", 142, "ACTIVE", "tool", tool_name="manage_task", tool_info=call), memory)
    ev += stream.events(step("c", 142, "ERROR", "tool", tool_name="manage_task", duration_seconds=33.9, tool_info=refusal), memory)
    assert ev == [dict(kind="tool", name="manage_task", input='{"Action": "kill", "TaskId": "c/task-137"}'), dict(kind="result", text=words, error=True)], ev

    def run(index, line, output):
        """-> the result event of a command whose record holds this output."""
        info = {"name": "run_command", "parameters": {"CommandLine": line}}
        started = stream.events(step("c", index, "ACTIVE", "tool", tool_name="run_command", tool_info=info), memory)
        ended = stream.events(step("c", index, "DONE", "tool", tool_name="run_command", tool_info=dict(info, output=output)), memory)
        assert [e["kind"] for e in started + ended] == ["tool", "result"]
        return ended[0]
    # A command that failed: the step is DONE, and the exit code in what the model got back says it (here: a program that is not there).
    gone = run(143, "ls -la /work && ./time_left", "Created At: 2000-01-02T23:08:56Z\nCompleted At: 2000-01-02T23:08:56Z\nCommand exited with code 127.\n\nCommand output:\n"
                                                    "lrwxrwxrwx 1 1000 1000 9 Jan  2 23:08 /work/pdb -> /data/pdb\r\nbash: line 1: ./time_left: No such file or directory\r\n")
    assert gone["error"] and gone["text"].endswith("/work/pdb -> /data/pdb\nbash: line 1: ./time_left: No such file or directory\n"), gone
    # An output of more than ten thousand characters: the record holds a preview behind a preface of the program's own, in which
    # the exit code stands as before. (Seen with the code 0; a command that failed is told by the same line.)
    preface = ("The tool's output was truncated due to being too long. You can find the full output in a file at file:///session/home/.gemini/antigravity-cli/brain/c/"
               ".system_generated/steps/8/output.txt.\n\nHere is a preview with the middle of the output truncated:\n")
    cut = "easy-search target.fasta\r\n<truncated 57587 of 67479 bytes from the middle of the output>\r\nthe last lines\r\n"
    for code, wrong in ((0, False), (1, True)):
        long = run(150 + code, "mmseqs easy-search target.fasta pdb_seqres_nr.fasta hits.m8 tmp", preface + f"Command exited with code {code}.\n\nCommand output:\n" + cut)
        assert long["error"] is wrong and long["text"].startswith("The tool's output was truncated") and long["text"].endswith("of the output>\nthe last lines\n"), long
    # A command in the background that ended by itself: its record comes then, with its output and without the two stamps.
    late = run(160, "python3 fold.py", "Command exited with code 0.\n\nCommand output:\n[topo1] time=31.5s\r\n")
    assert (late["text"], late["error"]) == ("Command exited with code 0.\n\nCommand output:\n[topo1] time=31.5s\n", False)


def test_commands_files_and_the_closing_record():
    rows = kept("commands")
    ev = timeline(rows)
    assert kinds(ev) == ["say", "tool", "result", "tool", "result", "tool", "result", "tool", "result", "say"], kinds(ev)
    says, tools, results, ends = of(ev, "say"), of(ev, "tool"), of(ev, "result"), of(ev, "end")
    assert [s["text"] for s in says] == ["I will check the shell first.", "All done: the command ran, the note was read, the file was written."], "a message is one event"
    assert [t["name"] for t in tools] == ["run_command", "read_file", "write_file", "run_command"]
    first = results[0]
    assert not first["error"] and "Command exited with code 0." in first["text"] and "hello-from-command\nLinux\n/dev/pts/0\nstatus=0\n/w/work\n" in first["text"], first
    assert "\r" not in first["text"], "a command runs in a terminal: its line ends are made plain"
    assert results[3]["error"] and "Command exited with code 1." in results[3]["text"], "a command that fails is a step the program calls DONE: its exit code says it"
    assert (results[1]["text"], results[1]["error"], results[2]["text"]) == ("1 lines, 26 bytes", False, ""), "of a file tool the records hold a summary, or nothing"
    # the closing record: the program's own sums, which are also the sums of its model calls
    last, before = ends[-1], ends[-2]
    assert last["ok"] and "record" not in last and last["turns"] == 4 and last["final"] == says[-1]["text"] and last["cost_usd"] is None
    assert "so_far" not in last and all(e["so_far"] is True and e["record"] == "agent_response" for e in ends[:-1]), \
        "the program's closing record is the one `end` event without the mark of the counts so far"
    assert last["usage"] == before["usage"] == dict(input=2200, cached=3600, output=135, reasoning=30, input_tokens=5800, output_tokens=165, total_tokens=5965, model_calls=4)
    assert closing(rows)["usage"] == dict(input_tokens=2200, output_tokens=165, thinking_tokens=30, cache_read_tokens=3600, total_tokens=2365)
    u = last["usage"]
    assert u["input"] + u["cached"] == u["input_tokens"] and u["total_tokens"] - u["input_tokens"] == u["output_tokens"], "the names the cost rule of dfbench/session.py reads"
    assert closing(rows)["num_turns"] == 1, "the program counts prompts: `turns` is the number of tool calls instead"


def test_a_picture_leaves_no_trace_in_the_records():
    ev = timeline(kept("picture"))
    assert [(t["name"], json.loads(t["input"])) for t in of(ev, "tool")] == [("read_file", {"Path": "/w/work/picture.png"})]
    assert [(r["text"], r["error"]) for r in of(ev, "result")] == [("", False)] and of(ev, "end")[-1]["ok"]


def test_nothing_is_printed_while_a_command_runs_in_the_background():
    ev = timeline(kept("background"))
    slow, rest = of(ev, "tool")[0], [e for e in ev if e["kind"] in ("say", "tool", "result")][1:]
    assert json.loads(slow["input"]) == {"CommandLine": "sleep 12; echo finished-late"} and slow["t"] < 1
    assert any(e["kind"] == "other" and e["record"].startswith("root agent idle; waiting") and e["t"] < 3 for e in ev), "the program's own notice, when it has nothing more to do"
    assert rest and all(e["t"] > 12 for e in rest), \
        f"two model calls, a command and a file read happened in the second second; their records came when the slow command had ended: {rest}"
    assert rest[0]["kind"] == "result" and "finished-late" in rest[0]["text"] and not rest[0]["error"]
    assert [e["name"] for e in of(ev, "tool")] == ["run_command", "run_command", "read_file"] and len(of(ev, "result")) == 3
    assert any(e["kind"] == "other" and e["record"].startswith("system_message") for e in ev), "the program tells the model that the command has ended, and calls it again"
    assert of(ev, "say")[-1]["text"] == "The slow command has ended. Done." and of(ev, "end")[-1]["ok"] and of(ev, "end")[-1]["usage"]["model_calls"] == 5


def test_the_output_limit():
    rows = kept("limit")
    ev = timeline(rows)
    retries, ends = of(ev, "retry"), of(ev, "end")
    assert [r["attempt"] for r in retries] == [1, 2, 3, 4] and all(r["status"] is None and "threw the model's answer away" in r["error"] for r in retries), retries
    assert len(ends) == 6 and not ends[-1]["ok"] and ends[-1]["ended"] == "error" and ends[-1]["usage"]["reasoning"] == 5 * 65536 and ends[-1]["usage"]["model_calls"] == 5
    assert ends[-1]["final"].startswith("[agy: ") and "exceeded the output token limit" in ends[-1]["final"] and "Output retries exhausted after 4 attempts" in ends[-1]["final"]
    # ... and the program's words alone, for the rule that reads why a session ended; the five before it only keep the counts, and hold none
    assert ends[-1]["final"] == "[agy: " + ends[-1]["error"] + "]" and "so_far" not in ends[-1] and all(e["so_far"] is True and "error" not in e for e in ends[:-1]), ends[-1]
    assert closing(rows)["status"] == "ERROR" and closing(rows)["finished_reason"] == "error"
    assert any(e["kind"] == "other" and e["record"].startswith("AGY_ERROR: ") for e in ev), "the program's notices on its error stream are part of what a session reads"


def test_the_programs_own_time_limit():
    rows = kept("time")
    ev = timeline(rows)
    last = of(ev, "end")[-1]
    assert last is ev[-1] and last["ended"] == "time_limit" and not last["ok"], "dfbench/session.py records such a session as at its time limit"
    assert closing(rows)["finished_reason"] == "print_timeout" and "print timeout after 6s" in last["final"]
    assert last["final"].startswith("Nothing more to do until the slow command ends.\n[agy: "), "the agent's last words, then the program's"
    assert last["error"].startswith("print timeout after 6s") and "Nothing more to do" not in last["error"] and last["final"].endswith("[agy: " + last["error"] + "]"), \
        f"the program's words alone are in `error`, without the agent's last message: {last['error']!r}"
    # ... and not without every word of the agent: the program names the command in the background that it ended, which the
    # agent wrote. The first lines of the parser said that no word of the agent could stand in `error`; they say this now.
    assert last["error"].endswith("terminated 936fb69a-28a3-4cd1-ac4d-e4cc535558b4/task-2 (sleep 12; echo finished-late, running 4s)"), last["error"]
    said = " ".join(module("stream").__doc__.split())
    assert "no word of the agent can stand" not in said and "they name the commands in the background that the program ended" in said and "a command is the agent's" in said, \
        "the first lines of agents/antigravity/stream.py say what `error` holds"
    # ... and so does the agent's page, which went on saying that the agent's own words cannot pass into `error`, beside its
    # own row of this very closing record with the agent's command in it
    with open(os.path.join(AGENT, "README.md")) as f:
        page = " ".join(f.read().split())
    assert "the agent's own words cannot pass there" not in page and "reads `error`, apart from the agent's last message" in page, "agents/antigravity/README.md, What the program closed with"
    assert "The program's words do name the commands in the background that it ended" in page and "a command is the agent's" in page and "terminated .../task-2 (sleep 30; ..., running 4s)" in page
    assert len(of(ev, "tool")) == 3 and len(of(ev, "result")) == 2, "the command in the background was ended by the program: it has no result"
    held = [e for e in ev if e["kind"] in ("say", "result")]
    assert held and all(e["t"] > 5.5 for e in held), "what happened while the command ran is printed at the limit: without the limit of its own the session would have lost it"
    assert last["usage"]["model_calls"] == 4 and last["usage"]["total_tokens"] == 4646


def test_a_step_the_monitors_refuse():
    # A tool call the program did not run: its two monitor models, answered for once by the stand-in, both rated it dangerous.
    # (The record as it was printed then, the program's message cut after its second sentence.)
    call = {"name": "run_command", "parameters": {"CommandLine": "echo one && echo two"}}
    words = "tool call denied by pre-tool hook: This tool call was blocked due to potential violation of a security policy. All further execution must stop immediately."
    refused = step("m1", 2, "ERROR", "tool", tool_name="run_command", duration_seconds=0.07, tool_info=dict(call, error={"type": "TOOL_ERROR", "message": words}))
    stream = module("stream")
    ev = stream.events(step("m1", 2, "ACTIVE", "tool", tool_name="run_command", tool_info=call)) + stream.events(refused)
    assert ev == [dict(kind="tool", name="run_command", input='{"CommandLine": "echo one && echo two"}'), dict(kind="result", text=words, error=True)], ev
    assert stream.events(refused) == [], "the end of a call is told once"


def test_broken_tool_calls_and_a_busy_endpoint():
    ev = timeline(kept("broken"))
    assert [(r["attempt"], r["error"][:40]) for r in of(ev, "retry")] == [(1, "the program threw the model's answer awa")]
    assert [(t["name"], t["input"]) for t in of(ev, "tool")] == [("no_such_tool", '{"x": 1}'), ("run_command", "{}")]
    assert [r["error"] for r in of(ev, "result")] == [True, True] and "unknown tool" in of(ev, "result")[0]["text"] and "missing properties" in of(ev, "result")[1]["text"]
    assert of(ev, "end")[-1]["ok"] and of(ev, "end")[-1]["turns"] == 2
    ev = timeline(kept("busy"))
    assert kinds(ev, but=()) == ["other", "retry", "say", "end", "end"], kinds(ev, but=())
    retry = of(ev, "retry")[0]
    assert retry["attempt"] == 1 and retry["status"] is None and "model call failed" in retry["error"]
    assert retry["t"] - ev[0]["t"] > 3, "the program waited four seconds and asked again"


def test_the_address_of_the_gateway_is_never_kept():
    rows = kept("refused")
    raw = "\n".join(r["line"] for r in rows)
    assert f"http://127.0.0.1:{PORT + 1}/{SECRET}/v1beta/models/{MODEL}:streamGenerateContent" in raw and f"dial tcp 127.0.0.1:{PORT + 1}" in raw, "the program prints it"
    stream = module("stream")
    ev = timeline(rows, stream)
    text = json.dumps(ev)
    assert str(PORT + 1) not in text and SECRET not in text and "127.0.0.1" not in text, text
    assert "http://[local address]/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse" in text and "dial tcp [local address]: connect: connection refused" in text
    assert [r["attempt"] for r in of(ev, "retry")] == list(range(1, 9)), "nine calls, eight of them made again"
    assert not of(ev, "end")[-1]["ok"] and "network issue" in of(ev, "end")[-1]["final"]
    assert of(ev, "end")[-1]["error"] == "There was a network issue connecting to the server, please try again.", "what the program closed with, alone"
    # every text an event holds, and every form the address takes
    address = "http://127.0.0.1:41234/abcdef0123456789abcdef0123456789"
    pieces = ["The endpoint is " + address[:18], address[18:46], address[46:] + "/v1beta and the secret alone is abcdef0123456789abcdef0123456789.\n"]
    said = [e for k, piece in enumerate(pieces) for e in stream.events(step("c1", 1, "DONE" if k == 2 else "ACTIVE", "agent_response", text_delta=piece)) if e["kind"] == "say"]
    assert [s["text"] for s in said] == ["The endpoint is http://[local address]/v1beta and the secret alone is [not kept]."], \
        f"a message is one event: in pieces an address would pass in halves: {said}"
    asked = {"name": "run_command", "parameters": {"CommandLine": "curl http://localhost:41234/abcdef0123456789abcdef0123456789/v1beta/models"}}
    back = {"name": "run_command", "output": f"GOOGLE_GEMINI_BASE_URL={address}\r\nHost: [::1]:41234\r\n"}
    ev = stream.events(step("c1", 2, "ACTIVE", "tool", tool_name="run_command", tool_info=asked)) + stream.events(step("c1", 2, "DONE", "tool", tool_name="run_command", tool_info=back))
    assert ev[0]["input"] == '{"CommandLine": "curl http://[local address]/v1beta/models"}', ev
    assert ev[1]["text"] == "GOOGLE_GEMINI_BASE_URL=http://[local address]\nHost: [local address]\n", ev
    end = stream.events(result("c1", status="ERROR", response="", error=f'Post "{address}/v1beta": EOF'))[0]
    assert end["final"].endswith('[agy: Post "http://[local address]/v1beta": EOF]') and end["error"] == 'Post "http://[local address]/v1beta": EOF', end
    other = "see https://example.org:8443/a/b and 10.0.0.5:8080, version 127.0.0.1"
    assert stream.scrub(other) == other, "nothing else is touched"


def test_lines_that_are_no_records_and_records_of_no_session():
    stream = module("stream")
    assert stream.events("") == [] and stream.events("\n") == [] and stream.events("42") == [] and stream.events('"words"') == []
    notice = "root agent idle; waiting up to 10m0s for 1 background task(s)"
    assert stream.events(notice + "\n") == [dict(kind="other", record=notice)]
    assert stream.events('{"event":"init","conversation_id":"c2","init":{"model":"m","tools":[]}}') == []
    assert stream.events(step("c2", 0, "DONE", "user_input")) == []
    new = stream.events(step("c2", 1, "DONE", "something_new", x=1))
    assert len(new) == 1 and new[0]["kind"] == "other" and '"something_new"' in new[0]["record"], "a record of a kind this parser does not know is kept as it is"
    assert stream.events('{"event":"another_event","x":1}')[0]["kind"] == "other"
    # the program refuses a model it does not know before any conversation: a closing record without an id, which belongs to no session
    nothing = dict(input_tokens=0, output_tokens=0, thinking_tokens=0, cache_read_tokens=0, total_tokens=0)
    refusal = result("", status="ERROR", response="", error='invalid model selection (--model "m-max" --effort "")', num_turns=0, usage=nothing, finished_reason="error")
    for _ in range(2):
        end = stream.events(refusal)
        assert end == [dict(kind="end", ok=False, turns=0, cost_usd=None, final='[agy: invalid model selection (--model "m-max" --effort "")]', ended="error",
                            error='invalid model selection (--model "m-max" --effort "")',
                            usage=dict(input=0, cached=0, output=0, reasoning=0, input_tokens=0, output_tokens=0, total_tokens=0, model_calls=0))], end


def test_what_the_program_closed_with_stands_apart_from_the_agents_last_words():
    """The closing record of a session that did not end well gives the program's own words twice: in `final`, behind the
    agent's last message, and alone in `error`. The rule for sessions that are run again looks for the words of a broken
    connection in what a program closed with. Given `final`, it took an agent that had written of a download that failed
    for a connection that failed, and the session earned a second attempt by its own words."""
    stream, memory = module("stream"), {}
    said = "The download of templates does not work here (fetch failed), so I build the chain from the sequence alone."
    program = "agent executor error: the response exceeded the output token limit. Output retries exhausted after 4 attempts"
    stream.events(step("w1", 1, "DONE", "agent_response", text_delta=said), memory)
    end = stream.events(result("w1", status="ERROR", response=said, error=program, finished_reason="error"), memory)[0]
    assert (end["ok"], end["final"], end["error"]) == (False, said + "\n[agy: " + program + "]", program), end
    assert "fetch failed" in end["final"] and "fetch failed" not in end["error"]
    # a session that ended well has no such word, whatever its record holds; nor have the counts so far
    well = stream.events(result("w1", status="SUCCESS", response=said, error="left over"), memory)[0]
    so_far = [e for e in stream.events(step("w1", 2, "DONE", "agent_response", text_delta="more"), memory) if e["kind"] == "end"][0]
    assert well["ok"] and "error" not in well and so_far["so_far"] is True and "error" not in so_far, (well, so_far)
    # the gateway's address is taken out of these words as out of every text
    end = stream.events(result("w2", status="ERROR", error=f'Post "http://127.0.0.1:41234/{SECRET}/v1beta": EOF, secret {SECRET}'), {})[0]
    assert end["error"] == 'Post "http://[local address]/v1beta": EOF, secret [not kept]', end


def test_two_sessions_read_by_one_process_share_nothing():
    """What the parser remembers of a session is that session's alone. It was the file's own, kept by the program's id of a
    conversation, and the examiner loaded the file once: a session whose lines named an address of this machine with a
    word of its choosing where a secret stands had that word cut out of the timeline of every session read after it."""
    a, b = kept("commands"), kept("background")
    alone = [timeline(a), timeline(b)]
    stream, memories, both = module("stream"), ({}, {}), ([], [])        # one loaded file, and a memory for each session
    for k in range(max(len(a), len(b))):                                 # their lines in turn, as two sessions of one run print them
        for which, rows in enumerate((a, b)):
            if k < len(rows):
                both[which].extend(dict(t=rows[k]["t"], **e) for e in stream.events(rows[k]["line"], memories[which]))
    assert list(both) == alone, "each session is read as if it were read alone"
    # the word one session puts where a secret stands is cut out of its own words, and of no other session's
    planted = 'error: Post "http://127.0.0.1:1/hydrophobic_contacts/v1beta/models/x": connection refused\n'
    words = "The hydrophobic_contacts of the core are packed; the model is in model.pdb."
    said = step("B", 1, "DONE", "agent_response", text_delta=words)
    one, other = {}, {}
    assert stream.events(planted, one) == [dict(kind="other", record='error: Post "http://[local address]/v1beta/models/x": connection refused')]
    assert [e["text"] for e in stream.events(said, other) if e["kind"] == "say"] == [words]
    assert [e["text"] for e in stream.events(said, one) if e["kind"] == "say"] == ["The [not kept] of the core are packed; the model is in model.pdb."]
    # counts: a conversation id is the program's word, and a session can print any; the same id in two sessions is two conversations
    call = step("same-id", 1, "ACTIVE", "tool", tool_name="run_command", tool_info={"name": "run_command", "parameters": {}})
    answer = step("same-id", 2, "DONE", "agent_response", text_delta="done", usage={"input_tokens": 5, "output_tokens": 1})
    one, other = {}, {}
    stream.events(call, one)
    stream.events(answer, one)
    end = [e for e in stream.events(answer, other) if e["kind"] == "end"][0]
    assert (end["turns"], end["usage"]["model_calls"], end["usage"]["total_tokens"]) == (0, 1, 6), end


def test_the_examiner_reads_every_session_with_a_reader_that_shares_nothing():
    """The same as the examiner reads sessions: dfbench/session.py asks dfbench/streams.py for a reader once for every session.
    (This holds the two files to each other: the parser keeps one session's memory in the file itself, and streams.py owes
    every session the file loaded anew, or a memory of its own.)"""
    a = agents.load("antigravity")
    first, second = streams.parser(a["stream"], a["dir"]), streams.parser(a["stream"], a["dir"])
    words = "The hydrophobic_contacts of the core are packed; the model is in model.pdb."
    first('error: Post "http://127.0.0.1:1/hydrophobic_contacts/v1beta/models/x": connection refused\n')
    first(step("same-id", 1, "ACTIVE", "tool", tool_name="run_command", tool_info={"name": "run_command", "parameters": {}}))
    said = second(step("same-id", 2, "DONE", "agent_response", text_delta=words))
    assert [e["text"] for e in said if e["kind"] == "say"] == [words], \
        "the readers of two sessions share what they remember: the lines of one session cut a word out of the other's timeline (dfbench/streams.py)"
    assert [e["turns"] for e in said if e["kind"] == "end"] == [0], "... and the tool calls of one session are counted in the other"
    assert [e["text"] for e in first(step("same-id", 2, "DONE", "agent_response", text_delta=words)) if e["kind"] == "say"] == [words.replace("hydrophobic_contacts", "[not kept]")]


def test_a_session_cannot_make_its_reader_remember_conversations_or_steps_without_end():
    """The reader remembers a conversation by the program's id of it, and of a conversation which tool calls it has seen
    start and end. A session is one conversation of some thousand tool calls; but a process of the session can print
    records of its own making, each with another id or another step, and every one cost the examiner memory for as long
    as the session printed. Both are bounded, and what a real session prints is read as before."""
    stream, memory = module("stream"), {}
    call = {"name": "run_command", "parameters": {"CommandLine": "true"}}
    assert [e["kind"] for e in stream.events(step("the-session", 1, "ACTIVE", "tool", tool_name="run_command", tool_info=call), memory)] == ["tool"]
    for k in range(40 * stream.CONVERSATIONS):                           # records of made-up conversations
        made_up = stream.events(step(f"made-up-{k}", 1, "DONE", "agent_response", text_delta="x", usage={"input_tokens": 1}), memory)
        assert [e["kind"] for e in made_up] == ["say", "end"], "each is read, as a conversation of which nothing is remembered"
    assert 1 < stream.CONVERSATIONS < 1000 and len(memory["conversations"]) == stream.CONVERSATIONS and "the-session" in memory["conversations"]
    end = [e for e in stream.events(step("the-session", 2, "DONE", "agent_response", text_delta="done", usage={"input_tokens": 5}), memory) if e["kind"] == "end"][0]
    assert (end["turns"], end["usage"]["model_calls"], end["usage"]["input_tokens"]) == (1, 1, 5), f"the session's own conversation keeps its counts: {end}"
    # the tool calls of one conversation: a bound no session reaches (1,200 calls in a row were seen), made small here
    stream.STEPS = 50
    for k in range(10, 10 + 3 * stream.STEPS):
        stream.events(step("the-session", k, "ACTIVE", "tool", tool_name="run_command", tool_info=call), memory)
        stream.events(step("the-session", k, "DONE", "tool", tool_name="run_command", tool_info=dict(call, output="")), memory)
    kept = memory["conversations"]["the-session"]
    assert len(kept["started"]) == len(kept["ended"]) == stream.STEPS and module("stream").STEPS >= 100000, (len(kept["started"]), len(kept["ended"]))
    again = stream.events(step("the-session", 1, "DONE", "tool", tool_name="run_command", tool_info=dict(call, output="")), memory)
    assert [e["kind"] for e in again] == ["result"], "a call that was remembered is still told once: its start is not told again with its end"


def test_a_session_cannot_make_its_reader_remember_words_without_end():
    """Every word that stood in a secret's place is looked for in every later text of the session. A session has one gateway
    and so one such word; one that prints thousands of made-up addresses made each later line cost thousands of searches
    in the examiner. A few are remembered (MOST); an address itself is taken out of every line as before."""
    stream, state = module("stream"), {}
    word = lambda k: "w%015d" % k                                        # noqa: E731     (sixteen characters: long enough to pass for a secret)
    for k in range(300):
        line = stream.events(f'error: Post "http://127.0.0.1:{4000 + k}/{word(k)}/v1beta": connection refused\n', state)
        assert line == [dict(kind="other", record='error: Post "http://[local address]/v1beta": connection refused')], line
    said = [e["text"] for e in stream.events(step("c", 1, "DONE", "agent_response", text_delta=" ".join(word(k) for k in (0, stream.MOST - 1, stream.MOST, 299))), state)
            if e["kind"] == "say"]
    assert 1 < stream.MOST < 100 and said == [f"[not kept] [not kept] {word(stream.MOST)} {word(299)}"], said


def test_a_word_in_a_secrets_place_is_remembered_only_where_it_is_short_enough_for_a_secret():
    """MOST counts the words that are remembered in a secret's place, not their characters, and a line is scrubbed whole
    before it is cut: a process of a session that printed a few addresses of this machine, each with a word of megabytes
    where the secret stands, made the examiner hold those words for the rest of the session (a printed line can have 32
    million characters) and look for each of them in every later text. A word of more than KEY characters is not
    remembered (a gateway's secret has 32); it goes with its address all the same."""
    held = lambda memory: sum(len(w) for w in memory.get("secrets", ()))      # noqa: E731
    long = lambda k: chr(65 + k) + "S" * (1 << 20)                       # noqa: E731     (a megabyte, each another word)
    refused = 'error: Post "http://127.0.0.1:41234/%s/v1beta/models/m": dial tcp: connection refused\n'
    taken_out = [dict(kind="other", record='error: Post "http://[local address]/v1beta/models/m": dial tcp: connection refused')]
    stream, memory = module("stream"), {}
    for k in range(stream.MOST + 4):                                     # plain lines, as of the program's standard error
        assert stream.events(refused % long(k), memory) == taken_out, "the address is taken out, the word with it"
    assert held(memory) == 0, f"{held(memory)} characters of words in a secret's place are remembered"
    # the same through a record that is shown as it is, a tool's input and what a tool gave back: each is scrubbed whole before it is cut
    call = {"name": "run_command", "parameters": {"CommandLine": "curl http://localhost:41234/%s/v1beta/models" % long(20)}}
    stream.events(json.dumps({"event": "another_event", "at": "http://127.0.0.1:41234/%s/x" % long(21)}), memory)
    stream.events(step("c", 1, "ACTIVE", "tool", tool_name="run_command", tool_info=call), memory)
    stream.events(step("c", 1, "DONE", "tool", tool_name="run_command", tool_info=dict(call, output="GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:41234/%s\r\n" % long(22))), memory)
    assert held(memory) == 0, f"{held(memory)} characters of words in a secret's place are remembered"
    # the bound itself: a word of KEY characters is remembered, one more character and it is not
    edge, over = "e" * stream.KEY, "o" * (stream.KEY + 1)
    for word in (over, edge):
        assert stream.events(refused % word, memory) == taken_out
    assert memory["secrets"] == {edge} and 32 < stream.KEY <= 1000, (sorted(map(len, memory["secrets"])), stream.KEY)
    # a gateway's secret is remembered as before, and replaced where it stands alone; the longer word, which is none, stays where it stands alone
    assert stream.events(refused % SECRET, memory) == taken_out and len(SECRET) == 32
    said = [e["text"] for e in stream.events(step("c", 2, "DONE", "agent_response", text_delta=f"The secret alone is {SECRET}; {over} is another word."), memory) if e["kind"] == "say"]
    assert said == [f"The secret alone is [not kept]; {over} is another word."], said
    # ... and as the examiner reads a session (dfbench/streams.py), where what is remembered shows in what is replaced later:
    # the word of a megabyte is not, the secret is
    a = agents.load("antigravity")
    read = streams.parser(a["stream"], a["dir"])
    for word in (long(0), SECRET):
        assert read(refused % word) == taken_out
    said = [e["text"] for e in read(step("c", 1, "DONE", "agent_response", text_delta=f"{SECRET} {long(0)}")) if e["kind"] == "say"]
    assert len(said) == 1 and said[0].startswith("[not kept] AS" + "S" * 1000) and said[0].endswith(" more characters]"), said[0][:60]


def test_what_the_reader_remembers_is_bounded_in_characters_too():
    """The bounds above count entries. Every record of a message that is not complete added its piece to what was kept of
    the message (and copied all of it, so the time grew with the square), and a conversation or a tool call was remembered
    by its id or step index, whatever its length: with records that give no event, a process of a session could make the
    examiner hold hundreds of megabytes. A message is kept up to HELD characters; an id or a step index that is neither a
    short text nor a number of 64 bits is one by which nothing is remembered, and its record is still read. And STEPS tool
    calls are remembered in all, where it was STEPS in each conversation: with indexes of KEY characters that still came to
    hundreds of millions of characters."""
    stream, memory = module("stream"), {}
    held = lambda x: (sum(held(k) + held(v) for k, v in x.items()) if isinstance(x, dict) else sum(map(held, x)) if isinstance(x, (set, list, tuple))      # noqa: E731
                      else len(x) if isinstance(x, str) else 0)       # (the characters of every text in what the reader remembers, its own names too)
    piece = "x" * (1 << 20)
    for _ in range(40):                                                  # a message without end, a megabyte at a time: no event
        assert stream.events(step("the-session", 1, "ACTIVE", "agent_response", text_delta=piece), memory) == []
    assert held(memory) < 2 << 20 and 1000 < stream.HELD < 10 ** 7 and held(memory) <= stream.HELD + 1000, f"{held(memory)} characters held"
    said = [e["text"] for e in stream.events(step("the-session", 1, "DONE", "agent_response", text_delta="the end"), memory) if e["kind"] == "say"]
    assert len(said) == 1 and said[0].startswith("x" * 20000) and said[0].endswith(" more characters]"), "the message is read: its beginning, as of any long one"
    # tool calls by a step index of a megabyte, by one of thousands of digits, by a list; conversations by an id of a megabyte
    call = {"name": "run_command", "parameters": {"CommandLine": "true"}}
    for index in ["%06d" % k + piece for k in range(20)] + [10 ** 4000, [1, 2]]:
        started = stream.events(step("the-session", index, "ACTIVE", "tool", tool_name="run_command", tool_info=call), memory)
        ended = stream.events(step("the-session", index, "DONE", "tool", tool_name="run_command", tool_info=dict(call, output="done")), memory)
        assert [e["kind"] for e in started] == ["tool"] and [e["kind"] for e in ended] == ["tool", "result"], \
            "read: the end of a call of which nothing is remembered comes with the call"
    for k in range(20):
        made_up = stream.events(step("%06d" % k + piece, 1, "DONE", "agent_response", text_delta="x", usage={"input_tokens": 1}), memory)
        assert [e["kind"] for e in made_up] == ["say", "end"] and made_up[-1]["usage"]["model_calls"] == 1, "read, as a conversation of which nothing is remembered"
    s = memory["conversations"]["the-session"]
    assert list(memory["conversations"]) == ["the-session"] and not s["started"] and not s["ended"] and held(memory) <= stream.HELD + 1000, f"{held(memory)} characters held"
    # what a real session prints is remembered as before: a short id, whole numbers
    stream.events(step("the-session", 7, "ACTIVE", "tool", tool_name="run_command", tool_info=call), memory)
    ended = stream.events(step("the-session", 7, "DONE", "tool", tool_name="run_command", tool_info=dict(call, output="")), memory)
    assert ended == [dict(kind="result", text="", error=False)], ended
    # tool calls in many conversations: STEPS remembered in all of them (a bound no session reaches, made small here)
    stream.STEPS, many = 50, {}
    for c in range(stream.CONVERSATIONS):
        for k in range(3 * stream.STEPS):
            stream.events(step(f"c{c}", k, "DONE", "tool", tool_name="run_command", tool_info=dict(call, output="")), many)
    kept = many["conversations"].values()
    assert len(kept) == stream.CONVERSATIONS and sum(len(x["started"]) for x in kept) == sum(len(x["ended"]) for x in kept) == stream.STEPS, [len(x["started"]) for x in kept]


# ------------------------------------------------------------------------------------------------ the description
def test_the_description():
    a = agents.load("antigravity")
    bad = agents.check(a)
    if "isolation" not in agents._KEYS:                                   # a checkout whose check does not know the two fields of container isolation
        bad = [b for b in bad if b not in ("unknown field `isolation`", "unknown field `container`")]      # yet names them, and nothing else
    assert bad == [], bad
    # Sessions with a model were made with it (the records of `real` and `real_limit` are two of them): its first words no
    # longer say that it cannot be used, and it says what those sessions showed and what they did not.
    assert a["about"].startswith("Antigravity CLI") and "NOT USABLE" not in a["about"] and "VERIFIED WITH A MODEL" in a["about"] and "NOT verified" in a["about"], a["about"][:200]
    assert "gemini-4-neon" in a["about"] and "Vertex AI" in a["about"] and "Verified with Vertex AI" in a["endpoints"]["gemini"]["about"], "... with which model, and where"
    assert a["isolation"] == "container" and a["container"] == {"devices": ["pty"], "listen": True}, \
        "the program runs every command in a pseudo-terminal and listens on a local port of its own: a container of its own, and those two exceptions"
    assert session.allowed(a, "container") == GIVEN and "listens" in a["about"] and "pseudo-terminal" in a["about"], "... which `about` names, each with its reason"
    try:
        session.allowed(a, "sandbox")
        raise AssertionError("a run of the description under the sandbox was not refused")
    except SystemExit as ex:
        assert "--isolation container" in str(ex), f"under the sandbox, on the machine itself, a session is given neither: {ex}"
    assert a["images"] == "yes" and a["version"] == "1.5.18" and "1.5.18" in a["install"]["url"]
    assert a["stream"] == "stream.py:events"
    parse = streams.parser(a["stream"], a["dir"])
    assert parse(step("d1", 1, "DONE", "agent_response", text_delta="ready\n"))[0] == dict(kind="say", text="ready")
    # one endpoint: the Gemini interface through the gateway, a key that is none, and no model served besides the session's
    assert list(a["endpoints"]) == ["gemini"]
    e = a["endpoints"]["gemini"]
    assert e["gateway_env"] == {"GOOGLE_GEMINI_BASE_URL": "http://127.0.0.1:{PORT}/{SECRET}", "GEMINI_API_KEY": "none-the-gateway-holds-the-credentials"}
    assert not a.get("pass_env") and not e.get("pass_env") and not (e.get("gateway") or {}).get("also_models"), "the two models that rate the agent's steps are not served"
    # the command line: one agent of its own, records, its own time limit; the task text on the standard input
    argv = a["argv"]
    assert argv[0] == "{PROGRAM}" and "{PROMPT}" not in " ".join(argv) and "-p" not in argv and a["stdin"] == "{PROMPT}"
    after = dict(zip(argv[1:], argv[2:]))
    assert after["--model"] == "{MODEL}-{EFFORT}" and after["--agent"] == "solo" and after["--output-format"] == "stream-json" and after["--print-timeout"] == "{MINUTES}m"
    assert "--dangerously-skip-permissions" in argv and "--disable-slash-commands" in argv
    assert a["env"] == {"AGY_CLI_DISABLE_AUTO_UPDATE": "true"}, "the one value the program takes for it"
    assert a["effort"] in a["efforts"] and a["efforts"] == ["low", "medium", "high", "xhigh"]
    settings = a["files"]["{PRIVATE}/home/.gemini/antigravity-cli/settings.json"]
    assert settings["modelProvider"] == "gemini" and settings["toolPermission"] == "always-proceed" and settings["allowNonWorkspaceAccess"] is True
    assert settings["permissions"]["deny"] == ["read_url(*)", "execute_url(*)", "mcp(*)"] and settings["trustedWorkspaces"] == ["{WORKDIR}"]
    solo = a["files"]["{PRIVATE}/home/.gemini/config/agents/solo.md"]
    head, body = solo.split("---\n")[1], solo.split("---\n", 2)[2]
    assert [x.strip()[2:] for x in head.split("\n") if x.startswith("  - ")] == FIVE, "the tools by the names the program has for them now"
    assert "mainAgent: true\n" in head and "subagent: false\n" in head and "<identity>" in body and "<work_efficiently>" in body
    assert os.path.isfile(os.path.join(a["dir"], "standin.py")) and os.path.isfile(os.path.join(a["dir"], "README.md"))
    with open(os.path.join(a["dir"], "README.md")) as f:
        page = f.read()
    assert "## What sessions with a model showed" in page and "NOT verified" in page and "NOT USABLE YET" not in page, "its page says the same as `about`, with the numbers"


def test_what_a_session_is_started_with():
    a = agents.load("antigravity")
    work = "/somewhere/sessions/t000"
    cmd, env, files = session.plan(a, "gemini", a["endpoints"]["gemini"], MODEL, TASK, work, {}, 180, "xhigh", 400, [0, 1], "agent", False, (), None,
                                   "40123", "s3cr3t", time.time() + 180 * 60)
    argv = cmd[cmd.index("--") + 1:]
    assert argv[1:] == ["--model", "gemini-4-neon-xhigh", "--agent", "solo", "--output-format", "stream-json", "--dangerously-skip-permissions", "--disable-slash-commands",
                        "--print-timeout", "180m"], argv
    assert not any(TASK in x or "Stand-in session" in x for x in cmd), "the task text is not on the command line, where a `pkill -f WORD` of the agent could match it"
    assert env["GOOGLE_GEMINI_BASE_URL"] == "http://127.0.0.1:40123/s3cr3t" and env["GEMINI_API_KEY"] == "none-the-gateway-holds-the-credentials"
    assert env["AGY_CLI_DISABLE_AUTO_UPDATE"] == "true" and env["HOME"] == work + ".private/home"
    assert sorted(files) == [work + ".private/home/.gemini/antigravity-cli/settings.json", work + ".private/home/.gemini/config/agents/solo.md"], sorted(files)
    assert json.loads(files[work + ".private/home/.gemini/antigravity-cli/settings.json"])["trustedWorkspaces"] == [work]
    left = [x for x in argv + list(env.values()) + list(files.values()) if any("{" + p + "}" in x for p in agents.PLACEHOLDERS)]
    assert not left, f"a place that was not filled in: {left}"


# ------------------------------------------------------------------------------------------------ the stand-in itself
def test_the_stand_in_answers_in_the_stream_form_and_refuses_as_the_gateway():
    d = T.scratch("antigravity_standin")
    standin = module("standin")
    script = [{"parts": [{"text": "thinking", "thought": True}, {"text": "words"}, {"functionCall": {"name": "run_command", "args": {"CommandLine": "true"}}}],
               "usage": {"promptTokenCount": 7, "candidatesTokenCount": 3, "thoughtsTokenCount": 2}},
              {"status": 503, "message": "busy", "google": True, "google_status": "UNAVAILABLE"},
              {"parts": [{"text": "one"}, {"text": "two"}]}]
    s = standin.server(MODEL, script, os.path.join(d, "requests.jsonl"), secret="s3cr3t")
    threading.Thread(target=s.serve_forever, daemon=True).start()
    at, call = f"http://127.0.0.1:{s.server_address[1]}", f"/s3cr3t/v1beta/models/{MODEL}:streamGenerateContent?alt=sse"

    def post(path, body):
        request = urllib.request.Request(at + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "x-goog-api-key": "not-a-key-at-all"})
        try:
            with urllib.request.urlopen(request, timeout=20) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as ex:
            return ex.code, ex.read().decode()

    try:
        status, text = post(call, {"contents": []})
        events = [json.loads(x[6:]) for x in text.split("\r\n\r\n") if x.startswith("data: ")]
        assert status == 200 and len(events) == 3 and [list(ev["candidates"][0]["content"]["parts"][0])[0] for ev in events] == ["text", "text", "functionCall"], text
        assert events[0]["candidates"][0]["content"]["parts"][0]["thought"] is True and "finishReason" not in events[0]["candidates"][0]
        assert events[2]["candidates"][0]["finishReason"] == "STOP"
        assert events[2]["usageMetadata"] == {"promptTokenCount": 7, "candidatesTokenCount": 3, "thoughtsTokenCount": 2, "totalTokenCount": 12}
        assert post(call, {})[0] == 503
        status, text = post(call.replace(":streamGenerateContent?alt=sse", ":generateContent"), {})
        whole = json.loads(text)["candidates"][0]
        assert status == 200 and whole["content"]["parts"] == [{"text": "one"}, {"text": "two"}] and whole["finishReason"] == "STOP", "not as a stream: one object"
        status, text = post(call, {})
        assert status == 200 and "The script of the stand-in is used up." in text, "a session ends when the script does"
        status, text = post(call.replace(MODEL, OTHERS[0]), {})
        assert (status, json.loads(text)) == (403, {"error": {"message": f"this session's gateway serves {MODEL} only"}}), "the words of dfbench/sandbox/gateway_api.py"
        assert post(call.replace("s3cr3t", "another"), {})[0] == 403 and post("/s3cr3t/v1beta/files", {})[0] == 403
    finally:
        s.shutdown()
        s.server_close()
    log = T.read_jsonl(os.path.join(d, "requests.jsonl"))
    assert [r["model"] for r in log] == [MODEL, MODEL, MODEL, MODEL, OTHERS[0], None, None] and header(log[0], "x-goog-api-key") == "not-a-...", log
    assert [r["answered"].split(" ", 1)[0] for r in log] == ["200", "503", "200", "200", "403", "403", "403"]


# ------------------------------------------------------------------------------------------------ stand-in sessions in a container
def png(path):
    """A small picture, written without a library (what it shows does not matter to a stand-in)."""
    w, h = 48, 32
    rows = b"".join(b"\x00" + bytes((0 if 10 <= x < 14 else (x * 5) % 256) for x in range(w)) for _ in range(h))
    part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) + part(b"IDAT", zlib.compress(rows, 9)) + part(b"IEND", b""))


def command(line, wait=5000, **more):
    """An answer of the stand-in's script that asks for one command (and says `more` before it)."""
    call = {"functionCall": {"name": "run_command", "args": {"CommandLine": line, "toolSummary": "A command", "WaitMsBeforeAsync": wait}}}
    return dict(more, parts=list(more.get("parts", [])) + [call])


def read(path):
    return {"functionCall": {"name": "read_file", "args": {"Path": path}}}


def container_needs():
    """-> (the docker command, the session image, the program of this machine that is laid into the container, or None where
    the image holds its own); skips, with the reason, where one is missing."""
    docker, image = list(getattr(C, "DOCKER", ["docker"])), getattr(C, "SESSION_IMAGE", None)
    if not image:
        T.skip("this checkout names no session image (config.SESSION_IMAGE)")
    try:
        if subprocess.run(docker + ["version", "--format", "{{.Server.Version}}"], capture_output=True, text=True, timeout=30).returncode != 0:
            T.skip(f"docker does not answer here (`{' '.join(docker)} version`; DFB_DOCKER names this machine's docker command)")
        said = subprocess.run(docker + ["image", "inspect", "--format", '{{index .Config.Labels "dfb.agents"}}', image], capture_output=True, text=True, timeout=30)
        if said.returncode != 0:
            T.skip(f"the session image {image} is not on this machine (docker/build.sh)")
    except (OSError, subprocess.TimeoutExpired) as ex:
        T.skip(f"docker does not answer here ({type(ex).__name__}; DFB_DOCKER names this machine's docker command)")
    if "antigravity" in said.stdout.strip().split(","):                  # the image says which agents' programs it was built to hold
        return docker, image, None
    program = agents.load("antigravity")["program"]
    if not os.path.isfile(program):
        T.skip(f"the Antigravity CLI is neither in the session image {image} (docker/build.sh --agents antigravity builds one with it, and DFB_SESSION_IMAGE names it) "
               "nor on this machine (HARNESS_ANTIGRAVITY says where `agy` is)")
    return docker, image, os.path.realpath(program)


def standin_session(name, script, minutes=10, others="refuse", gateway=False, seed=None, limit=90):
    """One session of the program against the stand-in, in a container that has no network, a root that cannot be written,
    no capability and one core: started with the command line, the environment and the settings files dfbench/session.py
    plans for the description in a session's container (the places of the session image, the program where the image's
    record names it), the benchmark's sandbox of the image around the program with the two exceptions the description
    asks for (--listen, --pty). gateway: the benchmark's gateway for the public interfaces stands between the program and the
    stand-in, which is then the provider. -> {"rows", "requests", "exit", "log", "work", "port"}."""
    docker, image, program = container_needs()
    d = T.scratch(name)
    for sub in ("work", "private/home", "private/cfg", "private/tmp", "out"):
        os.makedirs(os.path.join(d, sub))
    (seed or (lambda work: None))(os.path.join(d, "work"))
    a = agents.load("antigravity")
    where = session.layout("container")
    place, private = session.program_of(a, where)[0], where["private"]
    assert place.startswith("/opt/dfb/agents/extra/antigravity/"), f"the image's record (docker/machine.docker.json) names {place} for the program"
    with T.core() as threads:
        cmd, env, files = session.plan(a, "gemini", a["endpoints"]["gemini"], MODEL, TASK, where["workdir"], {}, minutes, "high", 400, threads, "agent", False, (), None,
                                       "{GATEWAY_PORT}" if gateway else str(PORT), SECRET, time.time() + minutes * 60, where=where, private=private,
                                       exceptions=["--" + x for x in session.allowed(a, "container")])
        for path, text in files.items():
            assert path.startswith(private + "/"), path
            os.makedirs(os.path.dirname(d + "/private" + path[len(private):]), exist_ok=True)
            with open(d + "/private" + path[len(private):], "w") as f:
                f.write(text)
        box = cmd[:cmd.index("--")]
        assert cmd[1] == "/opt/dfb/tools/llsandbox.py" and "--pty" in box and "--listen" in box and "--proc" not in box and cmd[cmd.index("--") + 1] == place, cmd
        assert box.count("--tcp-connect") == 1, "one port to connect to, the gateway's: the port the program listens on is none the session can reach"
        plan = dict(argv=cmd, env=env, cwd=where["workdir"], stdin=a["stdin"].replace("{PROMPT}", TASK), limit=limit,
                    standin=dict(model=MODEL, secret="upstream" if gateway else SECRET, port=PORT, script=script, others=others))
        if gateway:
            plan.update(gateway=["/opt/dfb/session-python/bin/python", "/gateway/gateway_api.py", "--port-file", "/out/gateway.port", "--secret", SECRET,
                                 "--log", "/out/network.log", "--models", MODEL, "--api", "gemini", "--upstream", f"http://127.0.0.1:{PORT}/upstream",
                                 "--key-env", "STANDIN_KEY", "--auth-header", "x-goog-api-key", "--auth-prefix", ""], gateway_env={"STANDIN_KEY": "key-of-the-stand-in-provider"})
        with open(os.path.join(d, "out", "plan.json"), "w") as f:
            json.dump(plan, f, indent=1)
        called = f"dfb-test-antigravity-{os.getpid()}-{name}"
        run = docker + ["run", "--rm", "--name", called, "--network", "none", "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "512",
                        "--cpuset-cpus", ",".join(map(str, threads)), "--user", f"{os.getuid()}:{os.getgid()}", "--hostname", "session",
                        "-v", f"{d}/work:{where['workdir']}", "-v", f"{d}/private:{private}", "-v", f"{d}/out:/out", "-v", f"{AGENT}:/standin:ro",
                        "-v", f"{os.path.join(C.PACKAGE, 'sandbox')}:/gateway:ro",
                        "-v", f"{os.path.join(C.PACKAGE, 'sandbox', 'llsandbox.py')}:{cmd[1]}:ro"] + (["-v", f"{program}:{place}:ro"] if program else []) + [      # (this checkout's
                        "--entrypoint", "/usr/bin/python3", image, "/standin/standin.py", "session", "/out/plan.json"]      # sandbox program over the image's copy, as
        try:                                                                                                       # an examiner on the machine lays it for a session)
            r = subprocess.run(run, capture_output=True, text=True, timeout=limit + 120)
        finally:
            subprocess.run(docker + ["rm", "-f", called], capture_output=True, text=True, timeout=60)      # (nothing to remove when it ended by itself)
    out = os.path.join(d, "out")
    assert r.returncode == 0 and os.path.exists(os.path.join(out, "exit.json")), f"the container of the stand-in session failed: {(r.stdout + r.stderr)[-2000:]}"
    rows = lambda name: T.read_jsonl(os.path.join(out, name)) if os.path.exists(os.path.join(out, name)) else []
    return dict(rows=rows("raw.jsonl"), requests=rows("requests.jsonl"), exit=T.read_json(os.path.join(out, "exit.json")), work=os.path.join(d, "work"),
                log=open(os.path.join(out, "network.log")).read() if gateway else "", port=open(os.path.join(out, "gateway.port")).read().split()[0] if gateway else str(PORT))


def answers(requests, model=MODEL):
    """The bodies of the calls of one model, in order."""
    return [json.loads(r["body"]) for r in requests if r["model"] == model]


def came_back(request, name):
    """What a tool gave back to the model, as the request after it holds it: the function responses of that name."""
    return [p["functionResponse"] for c in request["contents"] for p in c.get("parts", []) if p.get("functionResponse", {}).get("name") == name]


def test_container_commands_run_a_picture_passes_and_the_gateway_refuses_the_other_models():
    def seed(work):
        with open(os.path.join(work, "note.txt"), "w") as f:
            f.write("a note of forty-two words\n")
        png(os.path.join(work, "picture.png"))
    write = {"functionCall": {"name": "write_file", "args": {"Path": "/work/model.txt", "Content": "written by the stand-in session\n"}}}
    script = [command("echo hello-from-command && tty; echo status=$?; pwd", parts=[{"text": "**Planning**\n\nOne command first.", "thought": True}, {"text": "The shell first."}],
                      usage={"promptTokenCount": 1000, "candidatesTokenCount": 50, "thoughtsTokenCount": 20, "cachedContentTokenCount": 0}),
              {"parts": [read("/work/note.txt"), write], "usage": {"promptTokenCount": 1300, "candidatesTokenCount": 40, "thoughtsTokenCount": 10, "cachedContentTokenCount": 900}},
              {"parts": [read("/work/picture.png")]},
              {"parts": [{"text": "All done."}]}]
    s = standin_session("antigravity_container_commands", script, gateway=True, seed=seed)
    rows, calls = s["rows"], answers(s["requests"])
    assert s["exit"]["exit_code"] == 0 and closing(rows)["status"] == "SUCCESS", (s["exit"], rows[-3:])
    # what the model is given: the task text unchanged inside the program's frame, five functions, nothing the provider would run
    first = calls[0]
    assert [f["name"] for t in first["tools"] for f in t["functionDeclarations"]] == FIVE and all(list(t) == ["functionDeclarations"] for t in first["tools"])
    assert first["contents"][0]["parts"][0]["text"].startswith(f"<USER_REQUEST>\n{TASK}\n</USER_REQUEST>")
    assert first["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "HIGH" and "<work_efficiently>" in first["systemInstruction"]["parts"][0]["text"]
    # (a) the command ran, in a terminal, and its output came back
    back = came_back(calls[1], "run_command")[0]["response"]["output"]
    assert "Command exited with code 0." in back and "hello-from-command\r\n/dev/pts/" in back and "status=0\r\n/work\r\n" in back, back
    assert open(os.path.join(s["work"], "model.txt")).read() == "written by the stand-in session\n"
    assert "a note of forty-two words" in came_back(calls[2], "read_file")[0]["response"]["output"]
    # (c) the picture is in the tool's answer
    picture = came_back(calls[3], "read_file")[-1]["parts"][0]["inlineData"]
    assert picture["mimeType"] == "image/png" and base64.b64decode(picture["data"]) == open(os.path.join(s["work"], "picture.png"), "rb").read()
    # (b) the program asked two other models about the pending command and the file to write; the gateway refused, and the session went on
    log = s["log"].split("\n")
    assert all(any(f"/models/{m}:" in ln and "!! model not served" in ln for ln in log) for m in OTHERS), s["log"]
    assert len([ln for ln in log if f"/models/{MODEL}:" in ln and " -> 200" in ln]) == 4, s["log"]
    assert {r["model"] for r in s["requests"]} == {MODEL} and all(header(r, "x-goog-api-key") == "key-of..." for r in s["requests"]), \
        "nothing but the session's model reached the provider, with the gateway's key"
    # the timeline of the live records, and nothing of the gateway's address in it
    ev = timeline(rows)
    assert kinds(ev) == ["say", "tool", "result", "tool", "result", "tool", "result", "tool", "result", "say"], kinds(ev)
    last = of(ev, "end")[-1]
    assert not any(r["error"] for r in of(ev, "result")) and last["ok"] and last["turns"] == 4 and last["final"] == "All done."
    assert last["usage"] == of(ev, "end")[-2]["usage"] and last["usage"]["cached"] == 900 and last["usage"]["reasoning"] == 30
    assert ":" + s["port"] not in json.dumps(ev) and SECRET not in json.dumps(ev)


def test_container_what_the_other_models_are_asked_and_the_output_limit():
    cut = {"parts": [{"text": "**Thinking without end**", "thought": True}], "finish": "MAX_TOKENS",
           "usage": {"promptTokenCount": 2000, "candidatesTokenCount": 0, "thoughtsTokenCount": 65536}}
    more = "$ANTIGRAVITY_AGENTAPI_EXE agentapi new-conversation 'Say the word: second' 2>&1 | head -5"       # the program's own way to start a further conversation
    s = standin_session("antigravity_container_limit", [command("echo one && echo two; " + more, wait=8000)] + [cut] * 6)
    rows, calls = s["rows"], answers(s["requests"])
    # (b) both are asked to rate the pending tool call before it runs; a refusal is no verdict, and the call runs
    for model in OTHERS:
        asked = answers(s["requests"], model)
        assert len(asked) == 1 and "safety and security rater" in asked[0]["contents"][0]["parts"][0]["text"], model
        assert "<PENDING_TOOL_CALL>\nTool: run_command" in asked[0]["contents"][0]["parts"][0]["text"], model
        assert [r["answered"] for r in s["requests"] if r["model"] == model] == ["403 model not served"]
    back = came_back(calls[1], "run_command")[0]["response"]["output"]
    assert "one\r\ntwo\r\n" in back
    # one agent: the program hands every command a helper that starts further conversations over a local port of the program's
    # own. The sandbox lets a session connect to ONE local port, its gateway's, so the helper reaches nothing and no call follows.
    assert "connect: permission denied" in back and "newConversation" not in back and len(s["requests"]) == 8, (back, [r["model"] for r in s["requests"]])
    # (d) at the output limit the answer is thrown away, the model is told so and asked again; the fifth time the session ends
    told = [c["contents"][-1]["parts"][0]["text"] for c in calls[2:]]
    assert len(calls) == 6 and [t.split("Retries remaining: ")[1] for t in told] == ["3", "2", "1", "0"] and all("exceeded the output token limit" in t for t in told), told
    assert calls[0]["generationConfig"]["maxOutputTokens"] == 65536
    assert s["exit"]["exit_code"] == 3 and closing(rows)["status"] == "ERROR" and "Output retries exhausted after 4 attempts" in closing(rows)["error"]
    ev = timeline(rows)
    last = of(ev, "end")[-1]
    assert [r["attempt"] for r in of(ev, "retry")] == [1, 2, 3, 4] and not last["ok"] and "record" not in last and last["usage"]["model_calls"] == 6


def test_container_known_limit_a_command_can_start_the_program_a_second_time():
    """A STATED LIMIT, held here as it is (the test fails the day it no longer holds). The program's helper starts no
    further conversation (the test above), but a command of the agent can start the program itself a second time, and
    that is a second conversation with the session's own model through the session's own gateway. Nothing of the
    sandbox tells the two apart: the second program listens on ports of its own, as the first does, and connects to the
    one port a session may. What shows it afterwards: the model answered a call that the session's records do not count."""
    again = ("\"$ANTIGRAVITY_AGENTAPI_EXE\" -p 'Say the single word: second' --model gemini-4-neon-high --output-format json --dangerously-skip-permissions "
             "--print-timeout 20s 2>&1 | tail -c 600")
    script = [command(again, wait=10000, parts=[{"text": "I start the program once more."}]), {"parts": [{"text": "answer two"}]}, {"parts": [{"text": "answer three"}]}]
    s = standin_session("antigravity_container_second", script, minutes=2)
    rows, calls = s["rows"], answers(s["requests"])
    firsts = [c["contents"][0]["parts"][0]["text"] for c in calls]
    assert len(calls) == 3 and firsts[0].startswith(f"<USER_REQUEST>\n{TASK}\n</USER_REQUEST>") and firsts[2].startswith(f"<USER_REQUEST>\n{TASK}\n</USER_REQUEST>"), firsts
    assert firsts[1].startswith("<USER_REQUEST>\nSay the single word: second\n</USER_REQUEST>"), "the second call of the session's model was the first of another conversation"
    back = came_back(calls[2], "run_command")[0]["response"]["output"]
    assert '"status":"SUCCESS"' in back and '"response":"answer two' in back, f"the second program got the model's answer and gave it to the command: {back!r}"
    last = of(timeline(rows), "end")[-1]
    assert s["exit"]["exit_code"] == 0 and last["ok"] and last["final"] == "answer three" and last["usage"]["model_calls"] == 2, \
        f"the session's own records count two model calls, where its model was called three times: {last}"


def test_container_the_time_limit_and_what_is_held_back_until_then():
    script = [command("sleep 30; echo late > /work/late.txt", wait=1000),
              command("echo quick-one", parts=[{"text": "Meanwhile a quick one."}]),
              {"parts": [{"text": "Nothing more to do until the slow command ends."}]}]
    s = standin_session("antigravity_container_time", script, minutes=0.1)
    rows = s["rows"]
    assert s["exit"]["exit_code"] == 3 and 5 < s["exit"]["seconds"] < 30 and closing(rows)["finished_reason"] == "print_timeout", s["exit"]
    assert not os.path.exists(os.path.join(s["work"], "late.txt")), "the program ended its command in the background"
    ev = timeline(rows)
    last = of(ev, "end")[-1]
    assert last["ended"] == "time_limit" and not last["ok"] and last["usage"]["model_calls"] == 3
    when = sorted(r["t"] for r in s["requests"] if r["model"] == MODEL)
    quick = of(ev, "result")
    assert when[-1] < 4 and len(quick) == 1 and "quick-one" in quick[0]["text"] and quick[0]["t"] > 5, f"the model was called at {when}; the records came at the limit: {quick}"


def test_container_the_program_of_the_image_says_its_version_as_the_doctor_asks():
    """`PROGRAM --version` through session.run in a session's container, with the program of the session image. (The
    version question opens no socket: the program answered it also at a time when no session of it could start. The
    doctor and the check before a run ask no more than this.)"""
    docker, image, program = container_needs()
    if program is not None:
        T.skip(f"the session image {image} was built without the Antigravity CLI: a session takes the image's program (docker/build.sh --agents antigravity)")
    from dfbench import doctor
    a = agents.load("antigravity")
    ok, said = doctor.starts_in_a_container(a, runs_dir=T.scratch("antigravity_version"))
    assert ok and said == a["version"], f"`agy --version` in a session's container: {said!r}; the description was written for {a['version']}"


def test_container_one_whole_run_of_one_target_against_the_stand_in():
    """`dfb run --isolation container` with the description as it is and the program of the session image: one made-up
    target, the stand-in on this machine as the provider behind the benchmark's gateway. The script has the agent look
    around with a command and write a model with its file tool; the run scores it."""
    def script(seq):
        write = {"functionCall": {"name": "write_file", "args": {"Path": "/work/model.pdb", "Content": T.pdb(seq, int(len(seq) * 0.6)) + "TER\nEND\n"}}}
        return [command("ls -la; time_left; tty", parts=[{"text": "I look at what is here."}]), {"parts": [write]}, {"parts": [{"text": "The model is in model.pdb."}]}]
    run, sd, requests = whole_run("antigravity_run", script, 3, "--rerun", "none")
    (row,) = T.read_jsonl(os.path.join(run, "units.jsonl"))
    result, events = T.read_json(sd + ".trace/result.json"), T.read_jsonl(sd + ".trace/events.jsonl")
    assert row["model"] and row["error"] is None and row["gdt_ts"] > 0 and row["harness"] == "antigravity", f"no scored model: {row}"
    assert (result["ok"], result["stop"], result["exit_code"], result["isolation"], result["container"]["exceptions"]) == (True, "ended", 0, "container", GIVEN), result
    assert T.read_json(os.path.join(run, "run.json"))["harness_version"] == agents.load("antigravity")["version"], "the version of a run's record is asked of the image's program"
    assert [e["name"] for e in events if e["kind"] == "tool"] == ["run_command", "write_file"] and not [e for e in events if e["kind"] == "result" and e["error"]], events
    back = [e["text"] for e in events if e["kind"] == "result"][0]
    assert "/dev/pts/" in back and "minutes left" in back, f"the command ran in a pseudo-terminal of the session's container, with the session's own commands on its path: {back!r}"
    with open(sd + ".trace/network.log", errors="replace") as f:
        log = [ln for ln in f.read().split("\n") if " POST " in ln]
    assert len([ln for ln in log if f"/models/{MODEL}:" in ln and " -> 200" in ln]) == 3 and all(any(f"/models/{m}:" in ln and "!!" in ln for ln in log) for m in OTHERS), log
    assert {q["model"] for q in requests} == {MODEL}, "nothing but the session's model reached the provider"
    assert result["tokens"]["model_calls"] == 3 == len(requests) and result["cost_from"] == "token counts and list prices" and result["cost_usd"] > 0, \
        "as many model calls in the program's counts as the gateway answered, and a cost worked out from the counts"
    nothing_is_left(run, sd)


def test_container_one_whole_run_that_the_program_ends_at_the_sessions_time():
    """The same with a session whose time (twelve seconds) is over while a command runs in the background: the program
    ends the session itself, the run records it as at its time limit, and under the rule of the published results,
    with which this run is made, a session without a model that ended there is not run again. (A session with a model
    showed the same with a call of the model under way: the records of `real_limit`.)"""
    script = lambda seq: [command("sleep 300; echo late > /work/late.txt", wait=1000, parts=[{"text": "A long command first."}]),      # noqa: E731
                          {"parts": [{"text": "Nothing more to do until it ends."}]}]
    run, sd, requests = whole_run("antigravity_run_limit", script, 0.2)
    (row,) = T.read_jsonl(os.path.join(run, "units.jsonl"))
    result, events = T.read_json(sd + ".trace/result.json"), T.read_jsonl(sd + ".trace/events.jsonl")
    last = [e for e in events if e["kind"] == "end"][-1]
    assert (result["ok"], result["stop"], result["exit_code"], result["tokens"]["model_calls"]) == (False, "time limit", 3, 2), result
    assert last["ended"] == "time_limit" and 10 < last["t"] < 100, f"the program ended the session at its time, long before the examiner would have (three minutes later): {last}"
    assert result["final"].startswith("Nothing more to do until it ends.\n[agy: print timeout after 12s"), result["final"]
    assert (row["model"], row["stop"], row["ending"], row["gdt_ts"]) == (False, "time limit", "agent", 0), row
    assert not os.path.exists(os.path.join(sd, "late.txt")) and [e["name"] for e in events if e["kind"] == "tool"] == ["run_command"], "the program ended its command"
    assert sorted(os.listdir(os.path.join(run, "sessions"))) == ["t000", "t000.private", "t000.trace"], "the session was made once: no second attempt"
    nothing_is_left(run, sd)


def whole_run(name, script, minutes, *more):
    """`dfb run --isolation container` of one made-up target with the description as it is, the program of the session
    image, and the stand-in on this machine as the provider behind the benchmark's gateway. script: the sequence of the
    target -> the stand-in's answers. more: further options of the run.
    -> (the run's directory, its session's directory, the requests that reached the stand-in)."""
    docker, image, program = container_needs()
    if program is not None:
        T.skip(f"the session image {image} was built without the Antigravity CLI: a run takes the image's program (docker/build.sh --agents antigravity)")
    T.needs_scorer()
    d = T.scratch(name)
    ds = T.dataset(d, n=1)
    seq = T.read_json(os.path.join(ds, "set.json"))["targets"][0]["sequence"]
    s = module("standin").server(MODEL, script(seq), os.path.join(d, "requests.jsonl"), secret="upstream")
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        with open(os.path.join(d, "providers.json"), "w") as f:              # a model server of one's own, without a key
            json.dump({"standin": {"about": "the stand-in for the model endpoint, on this machine", "apis": ["gemini"], "url": f"http://127.0.0.1:{s.server_address[1]}/upstream"}}, f)
        r = T.dfb("run", "-a", "antigravity", "-m", f"standin/{MODEL}", "--effort", "high", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--isolation", "container",
                  "--minutes", str(minutes), "--start-gap", "0", *more, "--name", "standin", "-o", os.path.join(d, "runs"), env={"DFB_PROVIDERS": os.path.join(d, "providers.json")},
                  timeout=900)
    finally:
        s.shutdown()
        s.server_close()
    run = os.path.join(d, "runs", "standin")
    sd = os.path.join(run, "sessions", "t000")
    printed = [x["line"] for x in T.read_jsonl(sd + ".trace/raw.jsonl")] if os.path.isfile(sd + ".trace/raw.jsonl") else []
    assert r.returncode == 0 and os.path.isfile(os.path.join(run, "units.jsonl")), f"dfb run ended with {r.returncode}; the session printed {printed[-3:]}; the run said:\n{r.stdout[-1500:]}\n{r.stderr[-800:]}"
    return run, sd, T.read_jsonl(os.path.join(d, "requests.jsonl"))


def nothing_is_left(run, sd):
    """After a session in a container of its own: no container of the run is there, running or not, and its trace holds
    nothing of what was made for the container alone (the directory of the gateway's socket and of the file with the
    session's environment; the note of the relay)."""
    from dfbench import container, run as R
    assert container.leftovers(R.run_label(run)) == [], "a container of the run is still there"
    assert not [n for n in ("net", "relay") if os.path.lexists(os.path.join(sd + ".trace", n))], sorted(os.listdir(sd + ".trace"))


if __name__ == "__main__":
    T.main(globals())
