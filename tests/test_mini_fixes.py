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
"""Cases a review of the minimal agent and of the readers found, each as a test that fails without its fix (agents/mini, dfbench/streams.py,
agents/opencode/stream.py).

    python -m pytest tests/test_mini_fixes.py        or        python tests/test_mini_fixes.py [WORD ...]

No model, no credential, no network: the agent talks to the made-up endpoint of tests/test_mini_agent.py, and to one of
this file whose answers come in an odd way (in pieces, without an end, broken off). Three tests run a session in the
real sandbox and are skipped without it; two others also read published traces where the earlier runs are on the machine.

    the agent (agents/mini/mini.py)
      a call of the model          has the time of the whole call, whatever its endpoint goes on sending, also while the
                                   first lines of the answer come; an answer that comes in pieces is read whole, one that
                                   breaks off is asked for again; where no thread can be started it is made all the same
      "come again at once"         is not followed: the waits grow
      MINI_EXTRA_BODY              adds to a request, replaces nothing the program sets, and is on record whole
      a tool call of the model     ends no session by what it holds: a NUL character, half a character, a time limit that
                                   is no number, the directory of temporary files removed
      a command that is ended      is asked first, and its whole group gets the two seconds; what does not end is killed
      the agent ended by a signal  prints its closing record, with the turns and tokens so far
      the manual                   says what a call without an answer in 30 minutes leads to
    the readers (dfbench/streams.py)
      Claude Code                  a session with several closing records has the sums of them
      every program                the records that say why a session went the way it did are events
      any reader                   no line ends the session: half a character in a record, a parser that fails
      a parser of one's own        is loaded anew for every session: what it keeps between lines is one session's
      Codex's own record           in a session's directory is opened as the watch opens a workspace's files: no link is
                                   followed, no pipe waited on, its end read and no more; a count is a whole number
      Gemini CLI's loop check      a session the program ended by it says so in its `end` event, also where calls were
                                   still to be carried out after the warning
      the text on events           names every mark an `end` event carries
      opencode's parser            remembers no id and no message of megabytes; what it says of `error` holds
    descriptions (dfbench/agents.py)
      a file that is no JSON       is named, and no traceback
      a kind of stream that is none   is refused, not read as another
"""
import contextlib
import http.server
import importlib.util
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

import support as T
import test_mini_agent as M
from dfbench import agents, streams

HALF = "\ud83d"                                          # half of a pair of surrogates: what a program prints the escape of when it cuts a text inside a character
NO_CHARACTER = "\ufffd"                                  # what stands for it in the timeline: the replacement character
ESCAPE = json.dumps(HALF)[1:-1]                          # the six characters a program prints for that half
PLACED = '{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"all 120 residues placed %s"}]}}' % ESCAPE


def program():
    """mini.py as a module: its functions, called here."""
    spec = importlib.util.spec_from_file_location("mini_under_test", M.MINI)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------------------ an endpoint whose answers come in an odd way
def first_lines(h, length=None, chunked=False):
    """The status and headers of an answer; without a length the answer ends when the connection does."""
    h.send_response(200)
    h.send_header("Content-Type", "application/json")
    if length is not None:
        h.send_header("Content-Length", str(length))
    if chunked:
        h.send_header("Transfer-Encoding", "chunked")
    h.end_headers()


def without_end(h, piece, every):
    """Bytes for as long as the other side reads them."""
    first_lines(h)
    try:
        while True:
            h.wfile.write(piece)
            h.wfile.flush()
            time.sleep(every)
    except OSError:
        pass


def keeps_alive(h, api, body, n):
    """One command; then white space without an end, as some endpoints send it while their model works."""
    if not M.outputs(api, body):
        return whole(h, M.reply(api, body, "One command first.", [("echo hello", None)]))
    without_end(h, b" \n", 0.2)


def then_answers(h, api, body, n):
    """White space for a second and a half, then the answer."""
    first_lines(h)
    for _ in range(6):
        h.wfile.write(b" \n")
        h.wfile.flush()
        time.sleep(0.25)
    h.wfile.write(json.dumps(M.reply(api, body, "Here at last.")).encode())


def in_chunks(h, api, body, n):
    """The answer in the chunked form of HTTP, in pieces a moment apart."""
    data = json.dumps(M.reply(api, body, "In three pieces.")).encode()
    first_lines(h, chunked=True)
    for piece in (data[:40], data[40:41], data[41:]):
        h.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
        h.wfile.flush()
        time.sleep(0.2)
    h.wfile.write(b"0\r\n\r\n")


def breaks_off(h, api, body, n):
    """Twice an answer that names its length and ends after a hundred bytes; then a whole one."""
    data = json.dumps(M.reply(api, body, "x" * 3000 if n <= 2 else "Whole at last.")).encode()
    first_lines(h, length=len(data))
    h.wfile.write(data[:100] if n <= 2 else data)
    h.wfile.flush()
    if n <= 2:
        h.connection.shutdown(socket.SHUT_RDWR)


def whole(h, answer):
    data = json.dumps(answer).encode()
    first_lines(h, length=len(data))
    h.wfile.write(data)


def first_lines_slowly(h, api, body, n):
    """The status and the headers of an answer, a byte every quarter of a second: two minutes before the answer itself begins."""
    for byte in b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nX-Made-Up: " + b"x" * 400 + b"\r\nContent-Length: 2\r\n\r\n{}":
        h.wfile.write(bytes([byte]))
        h.wfile.flush()
        time.sleep(0.25)


WAYS = {"keeps-alive": keeps_alive, "garbage": lambda h, api, body, n: without_end(h, os.urandom(2048), 0.05), "then-answers": then_answers, "in-chunks": in_chunks,
        "breaks-off": breaks_off, "first-lines-slowly": first_lines_slowly}


class Odd(http.server.BaseHTTPRequestHandler):
    """Answers a model call in the way its model names (WAYS), and keeps what it was sent."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        api = {"/v1/chat/completions": "openai-chat", "/v1/messages": "anthropic"}[self.path]
        with self.server.lock:
            self.server.seen.append(dict(api=api, body=body, t=time.time()))
            n = len(self.server.seen)
        self.close_connection = True
        try:
            WAYS[body["model"]](self, api, body, n)
        except OSError:                                  # the agent has gone
            pass


@contextlib.contextmanager
def odd_server():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Odd)
    server.seen, server.lock, server.url = [], threading.Lock(), f"http://127.0.0.1:{server.server_address[1]}"
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


# ------------------------------------------------------------------------------------------------ a call of the model
def test_a_call_has_the_time_of_the_whole_call_whatever_the_endpoint_goes_on_sending():
    """The time limit of a connection is that of one read, and every byte begins it anew. An endpoint that sent white space
    while its model worked, or bytes without an end, was read past the 30 minutes of a call and past the session's time:
    the agent was then ended from outside, without its closing record, and the session's turns and tokens were lost."""
    d = T.scratch("mini_fix_call")
    with odd_server() as up:                             # the session's time: five seconds after it the call is given up, and the agent ends by itself
        t0 = time.time()
        code, records, err = M.agent("openai-chat", "keeps-alive", "a task", os.path.join(d, "session"), up, env={"SESSION_ENDS_AT": str(t0 + 4), "SESSION_MINUTES": "0.07"}, timeout=40)
        took, calls = time.time() - t0, len(up.seen)
    end = M.closing(records)
    assert code == 0 and (end["subtype"], end["result"], end["num_turns"]) == ("time_limit", "One command first.", 1) and 4.5 < took < 20, (took, end, err)
    assert calls == 2 and end["usage"]["calls"] == 1 and end["usage"]["total_tokens"] > 0, "the closing record has the tokens of the call that was answered"
    with odd_server() as up:                             # the time of one call (30 minutes in the program, 2 seconds here), with no session to end it
        t0 = time.time()
        code, records, err = M.agent("anthropic", "garbage", "a task", os.path.join(d, "call"), up, patch="m.CALL_SECONDS = 2; m.PATIENCE = 2", timeout=40)
        took, calls = time.time() - t0, len(up.seen)
    end = M.closing(records)
    assert code == 1 and end["subtype"] == "error" and 1.5 < took < 15 and calls == 1, (took, calls, end, err)
    assert end["result"].startswith("Connection error: TimeoutError: no whole answer within 2 seconds (given up after 1 tries"), end["result"]
    # ... and while the FIRST LINES of an answer come, which the library reads as it likes: an endpoint that sent them a byte
    # now and then held the call for as long as it sent (here two minutes for a call of two seconds)
    for api in ("openai-chat", "anthropic"):
        with odd_server() as up:
            t0 = time.time()
            code, records, err = M.agent(api, "first-lines-slowly", "a task", os.path.join(d, "first_lines_" + api), up, patch="m.CALL_SECONDS = 2; m.PATIENCE = 2", timeout=60)
            took, calls = time.time() - t0, len(up.seen)
        end = M.closing(records)
        assert code == 1 and end["subtype"] == "error" and 1.5 < took < 15 and calls == 1, (api, took, calls, end, err)
        assert end["result"].startswith("Connection error: TimeoutError: no whole answer within 2 seconds (given up after 1 tries"), end["result"]


# A process that may start no further thread and no process: the limit counts every process and thread of the account, which has more than one.
NO_THREAD = "import resource; resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))"


def one_command(server, api, body, n):
    """One command, then the closing words."""
    return 200, (M.reply(api, body, "Done.") if M.outputs(api, body) else M.reply(api, body, "One command first.", [("echo hello", None)])), {}


M.PLAY["fix-one-command"] = one_command


def test_a_call_is_made_where_no_thread_can_be_started():
    """The timer that ends a call whose first lines do not come in time is a thread. Where none could be started (the
    session's commands had used up its processes and threads), starting it raised, and the agent ended the session as for a
    fault of its own (`mini failed: RuntimeError: can't start new thread`), which is never run again. The call is made
    without the timer, with the time limit of each read, as before it; a command needs a process and cannot be started
    either, and the model is told so."""
    probe = subprocess.run([sys.executable, "-c", NO_THREAD.replace("; ", "\n") + "\nimport threading\nthreading.Thread(target=print).start()"],
                           capture_output=True, text=True, timeout=60)
    if probe.returncode == 0:
        T.skip("this account may start threads beyond its limit on processes (root may)")
    d = T.scratch("mini_fix_no_thread")
    for api in ("openai-chat", "anthropic"):
        with M.model_server() as up:
            code, records, err = M.agent(api, "fix-one-command", "a task", os.path.join(d, api), up, patch=NO_THREAD, timeout=60)
        end, back = M.closing(records), M.of(records, "tool_result")
        assert code == 0 and (end["subtype"], end["result"], end["num_turns"]) == ("success", "Done.", 2), (api, end, err[-1500:])
        assert len(back) == 1 and back[0]["is_error"], back
        assert back[0]["output"].startswith("The command could not be started (") and back[0]["output"].endswith("Nothing was run."), back
    with open(os.path.join(T.REPO, "agents", "mini", "README.md")) as f:
        manual = " ".join(f.read().split())
    assert "Where the session can start no further thread, the status and headers of an answer are waited for with the time limit of each read alone" in manual


def test_an_answer_in_pieces_is_read_whole_and_one_that_breaks_off_is_asked_for_again():
    d = T.scratch("mini_fix_pieces")
    for api in ("openai-chat", "anthropic"):
        for model, words in (("then-answers", "Here at last."), ("in-chunks", "In three pieces.")):
            with odd_server() as up:
                code, records, err = M.agent(api, model, "a task", os.path.join(d, f"{api}_{model}"), up, timeout=60)
            end = M.closing(records)
            assert code == 0 and (end["subtype"], end["result"], end["usage"]["calls"]) == ("success", words, 1) and not M.of(records, "api_retry"), (api, model, end, err)
        with odd_server() as up:
            code, records, err = M.agent(api, "breaks-off", "a task", os.path.join(d, f"{api}_breaks_off"), up, patch="m.time.sleep = lambda seconds: None", timeout=60)
            calls = len(up.seen)
        again = M.of(records, "api_retry")
        assert code == 0 and M.closing(records)["result"] == "Whole at last." and calls == 3 and len(again) == 2, (api, calls, again, err)
        assert all(x["status"] is None and "IncompleteRead" in x["error"] for x in again), again


def come_again(server, api, body, n):
    """Seven refusals with what an endpoint may say of when to come again, then the answer."""
    said = ["0", "nan", "0.01", "1000", "2", "-5", "inf"]
    if n <= len(said):
        return M.refusal(api, "slow down", 429, {"retry-after": said[n - 1]})
    return 200, M.reply(api, body, "Done."), {}


M.PLAY.update({"fix-come-again": come_again, "fix-at-once": lambda server, api, body, n: M.refusal(api, "slow down", 429, {"retry-after": "0"})})


def test_come_again_at_once_is_not_followed():
    """`retry-after: 0` was taken at its word (and `nan` for 0): the agent called again without a pause, a thousand calls a
    second and one record for each, for as long as its patience lasted (30 minutes)."""
    d = T.scratch("mini_fix_again")
    for api in ("openai-chat", "anthropic"):
        with M.model_server() as up:                     # (no waits here, and the growing waits without their chance part: 2 ** try / 2 seconds)
            code, records, err = M.agent(api, "fix-come-again", "a task", os.path.join(d, api), up, patch="m.time.sleep = lambda seconds: None; m.random.random = lambda: 0.0")
        waits = [x["wait"] for x in M.of(records, "api_retry")]
        assert code == 0 and M.closing(records)["result"] == "Done.", (api, err)
        assert waits == [1.0, 2.0, 1.0, 300.0, 2.0, 32.0, 32.0], \
            f"{api}: a time is followed (a second at least, five minutes at most); `0`, a time that is past and what is no time are none, and the waits grow: {waits}"
    with M.model_server() as up:                         # with the real waits: a few calls in the two seconds of patience, not thousands
        t0 = time.time()
        code, records, err = M.agent("openai-chat", "fix-at-once", "a task", os.path.join(d, "at_once"), up, patch="m.PATIENCE = 2")
        took, calls = time.time() - t0, len(up.seen)
    end = M.closing(records)
    assert code == 1 and end["result"].startswith("API Error: 429: slow down (given up after") and calls <= 4 and took < 20, (calls, took, end, err)
    assert len(M.of(records, "api_retry")) == calls - 1 and all(x["wait"] >= 1 for x in M.of(records, "api_retry")), M.of(records, "api_retry")


# ------------------------------------------------------------------------------------------------ MINI_EXTRA_BODY
M.PLAY["fix-done"] = lambda server, api, body, n: (200, M.reply(api, body, "Done."), {})


def test_extra_body_adds_to_a_request_replaces_nothing_and_is_on_record_whole():
    """MINI_EXTRA_BODY was laid over the request: with `output_config`, `reasoning_effort` or `system` in it the endpoint got
    another effort and another text than the agent's, while the records of the session gave the run's effort; and only the
    names of its keys were recorded, so what a run had sent besides (a provider's order, a temperature) was written nowhere."""
    d = T.scratch("mini_fix_extra")
    mini = program()
    assert set(mini.APIS) == {"openai-chat", "anthropic"}
    for api in mini.APIS:
        own = mini.APIS[api].own
        for key in own:                                  # what the program sets itself: it does not start, says which key, and calls nobody
            with M.model_server() as up:
                r = subprocess.run([sys.executable, M.MINI, "--api", api, "--model", "fix-done", "--effort", "max"], cwd=d, input="a task", capture_output=True, text=True, timeout=60,
                                   env=dict({k: v for k, v in os.environ.items() if not k.startswith(("MINI_", "SESSION_"))}, MINI_BASE_URL=up.url,
                                            MINI_EXTRA_BODY=json.dumps({key: "low", "seed": 7})))
                assert r.returncode not in (0, None) and "MINI_EXTRA_BODY" in r.stderr and f"it holds `{key}`" in r.stderr and not r.stdout and not up.seen, (api, key, r.returncode, r.stderr)
        extra = {"provider": {"order": ["made-up"]}, "seed": 7, **({"max_tokens": 77} if api == "openai-chat" else {})}
        with M.model_server() as up:                     # what a provider wants besides: sent, and on record as it was given
            code, records, err = M.agent(api, "fix-done", "a task", os.path.join(d, api), up, effort="max", env={"MINI_EXTRA_BODY": json.dumps(extra)})
            sent = up.seen[0]["body"]
        assert code == 0 and records[0]["type"] == "init" and records[0]["extra_body"] == extra and records[0]["effort"] == M.closing(records)["effort"] == "max", (api, records[0], err)
        assert all(sent[k] == v for k, v in extra.items()), (api, sent.keys())
        assert (sent.get("reasoning_effort") or sent["output_config"]["effort"]) == "max", "the effort the endpoint was sent is the one the records give"
        assert set(sent) - set(extra) <= set(own), f"{api}: the program sets {sorted(set(sent) - set(extra) - set(own))} in a request, and `own` does not name it: MINI_EXTRA_BODY could replace it"
    with open(os.path.join(T.REPO, "agents", "mini", "README.md")) as f:
        row = [x for x in f.read().split("\n") if x.startswith("| `MINI_EXTRA_BODY` |")]
    assert len(row) == 1 and all(f"`{k}`" in row[0] for api in mini.APIS for k in mini.APIS[api].own), "the manual names what the object may not hold"


# ------------------------------------------------------------------------------------------------ commands
def odd_commands(server, api, body, n):
    """Six commands whose arguments Python itself or the machine may refuse, then the closing words. The directory the fifth
    removes is named in the task text."""
    tmp = M.task_of(api, body).split("the directory ", 1)[1].split()[0]
    calls = [{"command": "printf 'a\0b' > bin.dat; echo wrote"}, {"command": f"echo {HALF} smile"}, {"command": "echo hi", "timeout": 10 ** 400},
             {"command": "sleep 1; echo slept", "timeout": "nan"}, {"command": f"rm -rf {shlex.quote(tmp)}; echo removed"}, {"command": "echo after"}]
    done = M.outputs(api, body)
    if len(done) < len(calls):
        return 200, M.reply(api, body, f"Command {len(done) + 1}.", [calls[len(done)]]), {}
    return 200, M.reply(api, body, "Done after all six."), {}


M.PLAY["fix-odd-commands"] = odd_commands


def test_what_a_tool_call_holds_ends_no_session():
    """A command with a NUL character, one with half a character, a time limit too large for a number, and a command after
    one that had removed the directory of temporary files each ended the whole session as a fault of the agent program
    (`mini failed: ValueError: embedded null byte`): the model was not told, and the rest of the session's time was lost.
    A time limit of "nan" ended its command the moment it started."""
    d = T.scratch("mini_fix_commands")
    for api in ("openai-chat", "anthropic"):
        tmp = os.path.join(d, api + "_tmp")
        assert tmp.startswith(T.base() + os.sep), "the directory the made-up model removes is one of this test"
        os.makedirs(tmp)
        with M.model_server() as up:
            code, records, err = M.agent(api, "fix-odd-commands", f"a task in the directory {tmp} of temporary files", os.path.join(d, api), up, env={"TMPDIR": tmp})
            statuses = [x["status"] for x in up.seen]
        end, got = M.closing(records), M.of(records, "tool_result")
        assert code == 0 and (end["subtype"], end["result"], end["num_turns"]) == ("success", "Done after all six.", 7), (api, end, err[-1500:])
        assert statuses == [200] * 7 and len(got) == 6, f"{api}: every call of the model has its answer, and the endpoint takes the conversation: {statuses}"
        nul, half, huge, nan, removed, after = got
        assert nul["is_error"] and nul["output"].startswith("The command could not be started (embedded null byte). A command cannot hold a NUL character"), nul
        assert half["is_error"] and half["output"].startswith("The command could not be started (") and "surrogates not allowed" in half["output"], half
        assert not os.path.exists(os.path.join(d, api, "bin.dat")), "what could not be started was not run"
        assert huge["output"].startswith("hi\n[exit code 0, ") and not huge["is_error"], huge
        assert nan["output"].startswith("slept\n[exit code 0, ") and nan["seconds"] >= 1 and "ended" not in nan, f"a time limit that is no time is none, and the command has the usual one: {nan}"
        assert removed["output"].startswith("removed\n[exit code 0, ") and after["output"].startswith("after\n[exit code 0, ") and not after["is_error"], (removed, after)
        assert os.path.isdir(tmp) and not os.listdir(tmp), "the directory of temporary files is there again, and nothing is left in it"
        for e in M.events(records):                      # the timeline of these records can be written: half a character in a command is no character in it
            json.dumps(e, ensure_ascii=False).encode()


JOB = '''import signal, sys, time


def asked(*a):
    time.sleep(0.5)                                      # half a second to write what it has
    open(sys.argv[1], "w").write("saved")
    sys.exit(0)


signal.signal(signal.SIGTERM, asked)
time.sleep(1000)                                         # (the second argument is a number of the test's own, to find the job by)
'''


def started_with(word):
    """The processes of this machine that were started with a word as one of their arguments."""
    found = []
    for pid in [x for x in os.listdir("/proc") if x.isdigit() and int(x) != os.getpid()]:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                if word.encode() in f.read().split(b"\0"):
                    found.append(int(pid))
        except OSError:
            pass
    return found


def test_a_command_that_is_ended_is_asked_first_and_its_whole_group_has_the_two_seconds():
    """The two seconds between the request to end and the kill were the shell's. A shell that still has something to do
    after a job (`python job.py; echo done`, a pipe, `job & wait`) dies of the request at once, so the kill followed a
    millisecond later: a job that writes its state when it is asked to end could not."""
    d = T.scratch("mini_fix_group")
    mini, (mark, n) = program(), M.numbers(2)
    with open(os.path.join(d, "job.py"), "w") as f:
        f.write(JOB)
    here, job = f"cd {shlex.quote(d)}", f"{shlex.quote(sys.executable)} job.py"
    before, tempfile.tempdir = tempfile.tempdir, d       # (the command's output is kept in a file of this test's directory)
    try:
        for name, command in (("alone", f"{here} && exec {job} alone.txt {mark}"), ("a-step", f"{here}; {job} a-step.txt {mark}; echo after"),
                              ("in-a-pipe", f"{here}; {job} in-a-pipe.txt {mark} | cat"), ("in-the-background", f"{here}; {job} in-the-background.txt {mark} & wait")):
            t0 = time.time()
            text, bad, more = mini.run(command, 2.0, float("inf"), dict(os.environ))          # (two seconds: the job has begun by then on a busy machine too)
            took = time.time() - t0
            assert bad and more["ended"] == "limit" and text == "[the command did not end within 2 seconds: it was ended, with everything it had started]", (name, text, more)
            assert os.path.exists(os.path.join(d, name + ".txt")), f"{name}: the job of the command was killed before it had written its state ({took:.2f} s after the command began)"
            assert 2.3 < took < 3.8 and not started_with(mark), f"{name}: the command is over when its group is gone, not two seconds later whatever happens: {took:.2f} s"
        t0 = time.time()                                 # what does not end when asked is killed after the two seconds
        text, bad, more = mini.run(f"trap '' TERM; sleep {n}", 1.0, float("inf"), dict(os.environ))
        took = time.time() - t0
        assert bad and more["ended"] == "limit" and 2.8 < took < 6 and not M.alive(n), (took, more, M.alive(n))
    finally:
        tempfile.tempdir = before
        for pid in started_with(mark) + M.alive(n):
            os.kill(pid, signal.SIGKILL)


# ------------------------------------------------------------------------------------------------ ended by a signal
def signals_its_agent(server, api, body, n):
    """One command; then one that asks the agent program to end, as `kill -TERM -1` would ask every process of the session."""
    done = M.outputs(api, body)
    if not done:
        return 200, M.reply(api, body, "First a command.", [("echo one", None)]), {}
    return 200, M.reply(api, body, "I end what I can.", [(f"kill -TERM $PPID; sleep {M.task_of(api, body).split()[-1]}", None)]), {}


M.PLAY["fix-signals-its-agent"] = signals_its_agent


def test_ended_by_a_signal_the_agent_prints_its_closing_record():
    """The agent ended at once on SIGTERM and SIGHUP, without its closing record: the turns and tokens of the session were
    lost with it. A command of the model can send such a signal (`kill -TERM -1` reaches every process of the session)."""
    d = T.scratch("mini_fix_signal")
    env = lambda up: dict({k: v for k, v in os.environ.items() if not k.startswith(("MINI_", "SESSION_"))}, MINI_BASE_URL=up.url)
    for sig, n in zip((signal.SIGTERM, signal.SIGHUP), M.numbers(2)):          # from outside, while a command of the model is under way
        with M.model_server() as up:
            p = subprocess.Popen([sys.executable, M.MINI, "--api", "anthropic", "--model", "forever"], cwd=d, env=env(up), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True)
            try:
                p.stdin.write(f"sleep for {n}")
                p.stdin.close()
                for _ in range(200):
                    if M.alive(n):
                        break
                    time.sleep(0.05)
                assert M.alive(n), "the command of the made-up model was started"
                p.send_signal(sig)
                out = p.stdout.read()
                assert p.wait(timeout=20) == 143 and not M.alive(n), "the program ended as one that was told to, and its command with it"
            finally:
                p.kill()
                p.stdout.close(), p.stderr.close()
                for pid in M.alive(n):
                    os.kill(pid, signal.SIGKILL)
        records = [json.loads(x) for x in out.split("\n") if x.strip()]
        end = M.closing(records)
        assert (end["subtype"], end["signal"], end["is_error"], end["result"], end["num_turns"]) == ("stopped", sig.name, False, "Step 1.", 1), end
        assert end["usage"]["calls"] == 1 and end["usage"]["total_tokens"] > 0, "the tokens of the session so far"
        assert [x["type"] for x in records] == ["init", "text", "tool_use", "result"], "the command that was under way has no result; the closing record is the last line"
        last = M.events(records)[-1]
        assert (last["kind"], last["ok"], last["ended"], last["turns"]) == ("end", False, "stopped", 1), last
    (n,) = M.numbers(1)                                  # by a command of the model
    try:
        with M.model_server() as up:
            r = subprocess.run([sys.executable, M.MINI, "--api", "openai-chat", "--model", "fix-signals-its-agent"], cwd=d, env=env(up), input=f"a task with the number {n}",
                               capture_output=True, text=True, timeout=60)
        records = [json.loads(x) for x in r.stdout.split("\n") if x.strip()]
        end = M.closing(records)
        assert r.returncode == 143 and (end["subtype"], end["signal"], end["num_turns"], end["usage"]["calls"], end["result"]) == ("stopped", "SIGTERM", 2, 2, "I end what I can."), (end, r.stderr)
        assert not M.alive(n), "the command that asked the agent to end was ended with it"
    finally:
        for pid in M.alive(n):
            os.kill(pid, signal.SIGKILL)
    with open(os.path.join(T.REPO, "agents", "mini", "README.md")) as f:
        manual = " ".join(f.read().split())
    assert "`kill -TERM -1`" in manual and "`subtype: stopped`" in manual, "the manual says what a command that signals every process it may does to the agent"


def test_the_manual_says_what_a_call_without_an_answer_leads_to():
    """The manual listed "an answer that does not come within 30 minutes" among the calls that are made again. Such a call has
    used the 30 minutes of failures up by itself: it is the last one, and the session ends as with a failed connection."""
    d = T.scratch("mini_fix_patience")
    mini = program()
    assert mini.CALL_SECONDS >= mini.PATIENCE, "a call that ran for all of its time has used the patience up: if these change, the manual's paragraph on a call's 30 minutes does too"
    quiet = socket.socket()                              # an endpoint that takes the call and never answers
    quiet.bind(("127.0.0.1", 0))
    quiet.listen(5)
    try:
        t0 = time.time()
        code, records, err = M.agent("anthropic", "fold", "a task", d, f"http://127.0.0.1:{quiet.getsockname()[1]}", patch="m.CALL_SECONDS = 2; m.PATIENCE = 2")
        took = time.time() - t0
    finally:
        quiet.close()
    end = M.closing(records)
    assert code == 1 and not M.of(records, "api_retry") and 1.5 < took < 15, (took, records)
    assert end["result"].startswith("Connection error: TimeoutError: ") and "(given up after 1 tries" in end["result"], end["result"]
    with open(os.path.join(T.REPO, "agents", "mini", "README.md")) as f:
        manual = " ".join(f.read().split())
    again = manual.split("**Calls that fail for a while are made again**", 1)[1].split("**", 1)[0]
    assert "30 minutes or is not whole" not in again and "does not come within" not in again, f"the manual still lists a call without an answer among those made again: {again[:300]}"
    assert "A call that got no whole answer in that time is not made again" in manual and "as with a connection that failed" in manual


# ------------------------------------------------------------------------------------------------ the readers
def closing_record(session, index, turns, tokens, cost, words, **more):
    """A closing record as Claude Code prints it (the fields the reader takes, and some it does not)."""
    usage = {"input_tokens": tokens[0], "cache_creation_input_tokens": tokens[1], "cache_read_input_tokens": tokens[2], "output_tokens": tokens[3],
             "output_tokens_details": {"thinking_tokens": tokens[4]}, "server_tool_use": {"web_search_requests": 0}, "service_tier": "standard", "iterations": [], "fallback_credit": None}
    return json.dumps(dict(type="result", subtype="success", is_error=False, session_id=session, result_index=index, num_turns=turns, total_cost_usd=cost, result=words, usage=usage, **more))


def test_a_claude_code_session_with_several_closing_records_has_their_sums():
    """Claude Code prints one more `result` record for every turn that the notice of a finished background task starts after
    the model's answer; `num_turns` and `usage` of such a record are those of that turn alone. A session keeps its last
    closing record: 2 turns and 459 output tokens were recorded for a session of 132 turns and 203,372 output tokens."""
    first = closing_record("s1", 0, 130, (238, 1496063, 19109645, 202913, 107256), 26.90, "The model is written.")
    second = closing_record("s1", 1, 2, (6, 2861, 622593, 459, 107), 27.07, "The background task was stopped.", origin={"kind": "task-notification"})
    third = closing_record("s1", 2, 3, (4, 100, 1000, 41, 7), 27.11, "Nothing is running.", origin={"kind": "task-notification"})
    read = streams.parser("claude")
    a, b, c = [read(x)[0] for x in (first, second, third)]
    assert a == streams.events_of("claude", first)[0] and "summed" not in a, "a session's first closing record is read as it always was"
    assert (b["turns"], b["summed"], b["cost_usd"], b["final"], b["ok"]) == (132, 2, 27.07, "The background task was stopped.", True), b
    assert b["usage"]["output_tokens"] == 203372 and b["usage"]["input_tokens"] == 244 and b["usage"]["cache_read_input_tokens"] == 19732238 and b["usage"]["cache_creation_input_tokens"] == 1498924
    assert b["usage"]["output_tokens_details"] == {"thinking_tokens": 107363} and b["usage"]["service_tier"] == "standard" and b["usage"]["iterations"] == [], "objects are summed field by field"
    assert (c["turns"], c["summed"], c["usage"]["output_tokens"], c["cost_usd"]) == (135, 3, 203413, 27.11) and b["usage"]["output_tokens"] == 203372, "an event that was given stays as it was"
    assert streams.parser("claude")(second)[0] == streams.events_of("claude", second)[0], "another session's reader begins anew"
    other = read(closing_record("s2", 0, 7, (1, 2, 3, 4, 5), 0.5, "Another session."))[0]
    assert other["turns"] == 7 and "summed" not in other, "one reader keeps the records of two sessions apart, by the session's id"
    odd = streams.parser("claude")                      # records of a made-up program: no id, counts that are no numbers
    assert odd(json.dumps(dict(type="result", num_turns="many", usage="unknown", result="x")))[0]["turns"] == "many"
    again = odd(json.dumps(dict(type="result", num_turns=4, usage={"output_tokens": 9}, result="y")))[0]
    assert (again["turns"], again["usage"], again["summed"]) == (4, {"output_tokens": 9}, 2), again
    # a published session with two closing records, where the earlier runs are on this machine
    trace = os.path.join(os.environ.get("DFB_EARLIER_RUNS") or "", "fable52_gp_dbon_r1", "sessions", "t006.trace")
    if not os.path.isfile(os.path.join(trace, "raw.jsonl")):
        return
    read, ends = streams.parser("claude"), []
    for x in T.read_jsonl(os.path.join(trace, "raw.jsonl")):
        ends += [e for e in read(x["line"] + "\n") if e["kind"] == "end"]
    recorded = T.read_json(os.path.join(trace, "result.json"))
    assert [(e["turns"], e["usage"]["output_tokens"]) for e in ends] == [(130, 202913), (132, 203372)], [(e["turns"], e["usage"]["output_tokens"]) for e in ends]
    assert ends[-1]["cost_usd"] == recorded["cost_usd"], "the cost of the last record is the session's, as it was recorded"
    assert (recorded["turns"], recorded["tokens"]["output_tokens"]) == (2, 459), "what the published run recorded for it: the last turn alone"


def test_a_session_with_several_closing_records_is_recorded_with_their_sums():
    T.needs_sandbox()
    d = T.scratch("mini_fix_sums")
    path = os.path.join(d, "agents", "two-records")
    os.makedirs(path)
    with open(os.path.join(path, "agent.json"), "w") as f:
        json.dump(dict(T.read_json(os.path.join(T.PROBE, "agent.json")), stream="claude", endpoints={"none": {}}), f)
    code = "\n".join(f"print({x!r}, flush=True)" for x in (
        closing_record("s1", 0, 130, (238, 1496063, 19109645, 202913, 107256), 26.90, "The model is written."),
        closing_record("s1", 1, 2, (6, 2861, 622593, 459, 107), 27.07, "The background task was stopped.", origin={"kind": "task-notification"})))
    res, lines, wd = T.probe(d, code, agent=path)
    assert (res["turns"], res["tokens"]["output_tokens"], res["tokens"]["output_tokens_details"], res["cost_usd"], res["final"], res["ok"]) == \
        (132, 203372, {"thinking_tokens": 107363}, 27.07, "The background task was stopped.", True), res
    ends = [e for e in T.read_jsonl(wd + ".trace/events.jsonl") if e["kind"] == "end"]
    assert [(e["turns"], e.get("summed")) for e in ends] == [(130, None), (132, 2)], ends


def test_the_records_that_say_why_a_session_went_the_way_it_did_are_events():
    """The readers of the three programs gave no event for the records with which a program says that a safeguard stopped an
    answer, that it refused a command, or why it ends; and Codex's last error was read as a call that is made again."""
    rec = lambda **kw: json.dumps(kw)
    claude, gemini, codex = (streams.parser(k) for k in ("claude", "gemini", "codex"))
    for subtype, word in (("model_refusal_fallback", "fallback_model"), ("model_refusal_no_fallback", "api_refusal_category"), ("informational", "safeguards stopped"),
                          ("permission_denied", "Dangerous rm")):
        e = claude(rec(type="system", subtype=subtype, fallback_model="another", api_refusal_category="bio", content="a model's safeguards stopped the response above",
                       decision_reason="Dangerous rm operation"))
        assert [x["kind"] for x in e] == ["other"] and subtype in e[0]["record"] and word in e[0]["record"], (subtype, e)
    for subtype in ("init", "task_started", "task_notification", "background_tasks_changed", "task_updated"):
        assert claude(rec(type="system", subtype=subtype, tools=["Bash"])) == [], f"{subtype}: the program's own bookkeeping is no event"
    said = claude(rec(type="user", message={"role": "user", "content": [{"type": "text", "text": "Your response above was stopped by a safety classifier."}]}))
    assert [x["kind"] for x in said] == ["other"] and "stopped by a safety classifier" in said[0]["record"], said
    assert [x["kind"] for x in claude(rec(type="user", message={"role": "user", "content": "Output token limit hit. Resume directly."}))] == ["other"]
    result = claude(rec(type="user", message={"content": [{"type": "tool_result", "content": "a b", "is_error": False}]}))
    assert result == [dict(kind="result", text="a b", error=False)] and claude(rec(type="user", message={"content": []})) == [], "what a tool gave back is a result, as before"
    assert claude(rec(type="system", subtype="api_retry", error_status=529, error="overloaded", attempt=2)) == [dict(kind="retry", status=529, error="overloaded", attempt=2)]
    for severity, words in (("warning", "Loop detected, stopping execution"), ("error", "The model returned reasoning thoughts but no final response text.")):
        e = gemini(rec(type="error", severity=severity, message=words))
        assert [x["kind"] for x in e] == ["other"] and words in e[0]["record"], e
    assert gemini(rec(type="init", model="a-model")) == [] and gemini(rec(type="message", role="user", content="the task")) == []
    again = codex(rec(type="error", message="Reconnecting... 2/5 (stream disconnected before completion)"))
    assert [x["kind"] for x in again] == ["retry"] and again[0]["error"].startswith("Reconnecting... 2/5"), again
    last = codex(rec(type="error", message="This content was flagged for possible biological risk."))
    assert [x["kind"] for x in last] == ["other"] and "flagged for possible biological risk" in last[0]["record"], "the error a session ends with is no call that is made again"
    failed = codex(rec(type="turn.failed", error={"message": "This content was flagged for possible biological risk."}))
    assert [x["kind"] for x in failed] == ["end"] and failed[0]["ok"] is False
    for kind in ("text", "generic-json"):                # a line that is JSON and no record is what the program said, like any other line
        read = streams.parser(kind)
        assert read("42\n") == [dict(kind="say", text="42")] and read('"done"\n') == [dict(kind="say", text='"done"')] and read("[1, 2]\n") == [dict(kind="say", text="[1, 2]")], kind
        assert read("wrote model.pdb\n") == [dict(kind="say", text="wrote model.pdb")] and read("\n") == [] and read("   \n") == []
    assert claude("42\n") == [] and claude("no record\n") == [dict(kind="other", record="no record")]


BROKEN = '''def records(line):
    """SAY words -> what was said; anything else is a record the parser's author had not seen."""
    word, _, rest = line.strip().partition(" ")
    if word == "SAY":
        return [dict(kind="say", text=rest)]
    if word == "NOTHING":
        return None
    if word == "TIME":
        return [dict(kind="say", text=rest, t=1.5)]
    if word == "SET":
        return [dict(kind="say", text={rest})]
    if word == "BYE":
        return [dict(kind="end", ok=True, turns=2, usage="many tokens", final=rest)]
    raise KeyError("a record the parser's author had not seen")
'''


def test_no_line_makes_a_reader_raise_and_every_event_can_be_written():
    """A record whose JSON holds the escape of half a pair of surrogates (Node prints one for a text it cut inside a
    character) became an event that cannot be written as UTF-8, and one exception of a reader left the loop that reads a
    session: either ended the session where it stood, without a result, and its run as failed."""
    d = T.scratch("mini_fix_readers")
    lines = {"claude": PLACED, "gemini": '{"type":"message","role":"assistant","content":"I place %s","delta":true}' % ESCAPE,
             "codex": '{"type":"item.completed","item":{"type":"agent_message","text":"I place %s"}}' % ESCAPE,
             "generic-json": '{"type":"message","text":"I place %s"}' % ESCAPE, "text": '{"content":"I place %s"}' % ESCAPE}
    for kind, line in lines.items():
        got = streams.parser(kind)(line + "\n")
        assert len(got) == 1 and HALF not in json.dumps(got, ensure_ascii=False) and NO_CHARACTER in got[0]["text"], (kind, got)
        json.dumps(got, ensure_ascii=False).encode()
    mini = agents.load("mini")
    said = streams.parser(mini["stream"], mini["dir"])(json.dumps({"type": "text", "text": "I begin " + HALF}))
    assert said == [dict(kind="say", text="I begin " + NO_CHARACTER)], said
    whole = streams.parser("claude")(json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "a whole pair: \U0001F600"}]}}))
    assert whole == [dict(kind="say", text="a whole pair: \U0001F600")], "a character that is written as a pair stays what it is"
    # a reader that fails: the built-in one on a record of a form it does not know, and a parser of one's own
    odd = streams.parser("claude")(json.dumps({"type": "assistant", "message": {"content": ["words, where a part is expected"]}}))
    assert [e["kind"] for e in odd] == ["other"] and odd[0]["reader"].startswith("AttributeError") and "words, where a part is expected" in odd[0]["record"], odd
    with open(os.path.join(d, "parse.py"), "w") as f:
        f.write(BROKEN)
    read = streams.parser("parse.py:records", d)
    assert read("SAY hello\n") == [dict(kind="say", text="hello")]
    for line, fault in (("what is this\n", "KeyError"), ("NOTHING\n", "TypeError"), ("TIME late\n", "ValueError"), ("SET x\n", "TypeError")):
        got = read(line)
        assert len(got) == 1 and got[0]["kind"] == "other" and got[0]["record"] == line.strip() and got[0]["reader"].startswith(fault), (line, got)
    assert read("BYE done\n") == [dict(kind="end", ok=True, turns=2, usage=None, final="done")], "token counts that are no object are none: a session reads them by name"


def test_a_session_goes_on_after_a_record_its_reader_fails_on():
    T.needs_sandbox()
    d = T.scratch("mini_fix_session")
    probe = T.read_json(os.path.join(T.PROBE, "agent.json"))
    for name, more in (("half", dict(stream="claude")), ("own", dict(stream="parse.py:records"))):
        os.makedirs(os.path.join(d, "agents", name))
        with open(os.path.join(d, "agents", name, "agent.json"), "w") as f:
            json.dump(dict(probe, endpoints={"none": {}}, **more), f)
    with open(os.path.join(d, "agents", "own", "parse.py"), "w") as f:
        f.write(BROKEN)
    # a record with half a character in what a tool gave back, a second of work, a model, and closing words with half a character
    code = "\n".join(["import json, time", "print(%r, flush=True)" % PLACED, "time.sleep(1)", "open('model.pdb', 'w').write('ATOM\\n')",
                      "closing = dict(type='result', subtype='success', is_error=False, num_turns=3, total_cost_usd=0.1, usage={})",
                      "print(json.dumps(dict(closing, result='The model is written ' + %r)), flush=True)" % HALF])
    res, lines, wd = T.probe(d, code, agent=os.path.join(d, "agents", "half"))
    ev = T.read_jsonl(wd + ".trace/events.jsonl")
    assert os.path.isfile(os.path.join(wd, "model.pdb")) and os.path.isfile(wd + ".trace/result.json"), "the session went on after the record, and has its result"
    assert [e["kind"] for e in ev] == ["result", "end"] and ev[0]["text"] == "all 120 residues placed " + NO_CHARACTER, ev
    assert (res["ok"], res["turns"], res["final"]) == (True, 3, "The model is written " + NO_CHARACTER), res
    assert ESCAPE in lines[0], "what the program printed is kept as it was printed"
    # a parser of one's own that fails on the second line
    code = "\n".join(["import time", "print('SAY I begin.', flush=True)", "print('a record nobody had seen', flush=True)", "time.sleep(1)",
                      "open('model.pdb', 'w').write('ATOM\\n')", "print('SAY I am done.')"])
    res, lines, wd = T.probe(d, code, agent=os.path.join(d, "agents", "own"), session="t001")
    ev = T.read_jsonl(wd + ".trace/events.jsonl")
    assert [e["kind"] for e in ev] == ["say", "other", "say"] and ev[1]["reader"].startswith("KeyError") and ev[1]["record"] == "a record nobody had seen", ev
    assert os.path.isfile(os.path.join(wd, "model.pdb")) and res["final"] == "I am done." and res["exit_code"] == 0, f"the program was not ended after the line its parser failed on: {res}"


# ------------------------------------------------------------------------------------------------ what one session leaves its reader, and the next
KEEPS = '''seen, cut = [], set()                          # the lines this parser has read, and the words it lets through no more: of ONE session


def records(line):
    """NAME word -> the word is cut out of everything said from then on (as a parser cuts a secret it has seen); any other
    line is what was said, with its number."""
    word, _, rest = line.strip().partition(" ")
    if word == "NAME":
        cut.add(rest)
        return []
    seen.append(line.strip())
    said = seen[-1]
    for w in cut:
        said = said.replace(w, "[not kept]")
    return [dict(kind="say", text="%d: %s" % (len(seen), said))]
'''


def test_a_parser_of_ones_own_is_loaded_anew_for_every_session():
    """A parser's file was loaded once for an examiner process, so what the parser kept in its module was shared by every
    session the process read: the parser of one agent of the repository took a word that one session's records had named,
    where the secret of a gateway's address stands, out of everything the later sessions said."""
    d = T.scratch("mini_fix_own_parser")
    with open(os.path.join(d, "parse.py"), "w") as f:
        f.write(KEEPS)
    a, b = streams.parser("parse.py:records", d), streams.parser("parse.py:records", d)
    words = "the contacts of the core are packed"
    assert a("NAME contacts\n") == [] and a(words + "\n") == [dict(kind="say", text="1: the [not kept] of the core are packed")]
    assert b(words + "\n") == [dict(kind="say", text="1: " + words)], "what one session's records named is cut out of another session's words, or its lines are counted on"
    assert a("more\n") == [dict(kind="say", text="2: more")] and b("more\n") == [dict(kind="say", text="2: more")], "within its session a parser keeps what it has seen"
    # two sessions side by side, as the threads of one examiner read them
    readers = [streams.parser("parse.py:records", d) for _ in range(8)]
    got = [None] * len(readers)

    def session(k):
        got[k] = [readers[k](f"line of session {k}\n") for _ in range(200)][-1]

    threads = [threading.Thread(target=session, args=(k,)) for k in range(len(readers))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert got == [[dict(kind="say", text=f"200: line of session {k}")] for k in range(len(readers))], got


# ------------------------------------------------------------------------------------------------ what a session can put where its program's own record lies
COUNTED = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens", "reasoning_output_tokens")      # what a closing record of the Codex CLI names


def counts(k):
    return {"input_tokens": 1000 * k, "cached_input_tokens": 600 * k, "output_tokens": 90 * k, "reasoning_output_tokens": 40 * k, "total_tokens": 1090 * k}


def codex_record(path, *usages, more="", age=0):
    """A record of the kind the Codex CLI keeps of a session in its home: one line per event, some of them the token counts
    so far. age: written so many seconds ago (the newest record of a session is the one that is read)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines = [json.dumps({"type": "session_meta", "payload": {"id": "made-up"}})]
    for u in usages:
        lines += [json.dumps({"type": "response_item", "payload": {"type": "message", "role": "assistant"}}),
                  json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": u}}})]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n" + more)
    os.utime(path, (time.time() - age,) * 2)


def let_go(pipe):
    """Open a pipe from the other side, so that a reader that waits on it goes on (and nobody is left waiting when a test fails)."""
    try:
        os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
    except OSError:
        pass


def within(seconds, call, pipe=None):
    """-> ("returned", what the call gave) or ("failed", the error); ("waits", None) when it has not come back in time."""
    got = []

    def run():
        try:
            got.append(("returned", call()))
        except BaseException as ex:
            got.append(("failed", f"{type(ex).__name__}: {ex}"[:200]))

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(seconds)
    if pipe and not got:
        let_go(pipe)
        t.join(10)
        return ("waits", None)
    return got[0] if got else ("waits", None)


def test_codex_own_record_is_opened_as_the_watch_opens_a_workspace_file():
    """The token counts of a Codex session that printed none come from the record the CLI keeps in its home, which lies in
    the session's own directory. It was looked for by a walk along paths and opened by its name: a pipe there held the
    examiner for good after the session had ended, a link was followed to any file of the machine and read to its end,
    and a link in the place of the directory led the walk through any tree."""
    subprocess.run(["rm", "-rf", os.path.join(T.base(), "mini_fix_codex_record")], timeout=300)      # (what an interrupted run of this test left may be too deep for Python to remove)
    d = T.scratch("mini_fix_codex_record")
    mine = lambda k: {name: counts(k).get(name) for name in COUNTED}

    def session(name):
        """A session's own directory with one ordinary record, written an hour ago. -> (the directory, where the CLI writes its records of a day)"""
        day = os.path.join(d, name, "cfg", "sessions", "2030", "01", "03")
        codex_record(os.path.join(day, "rollout-a.jsonl"), counts(1), counts(2), age=3600)
        return os.path.join(d, name), day

    private, day = session("ordinary")
    assert streams._codex_tokens(private) == mine(2), "the last counts of the record, as before"
    # a pipe where a record lies (the newest name there): nothing is waited for, and the plain record beside it is read
    private, day = session("pipe")
    os.mkfifo(os.path.join(day, "rollout-b.jsonl"))
    assert within(20, lambda: streams._codex_tokens(private), pipe=os.path.join(day, "rollout-b.jsonl")) == ("returned", mine(2)), "a pipe under the record's name holds the examiner"
    # a link where a record lies: never followed, whatever it leads to (the record of another session, nothing, a device
    # without an end: asked in a process of its own that may take 2 GB, so that a reader that follows the link ends there)
    other = os.path.join(d, "another_session", "rollout-theirs.jsonl")
    codex_record(other, counts(7))
    for name, target in (("theirs", other), ("nowhere", os.path.join(d, "nowhere")), ("zero", "/dev/zero")):
        private, day = session("link_" + name)
        os.symlink(target, os.path.join(day, "rollout-b.jsonl"))
        ask = ("import json, resource, sys\nresource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))\nsys.path.insert(0, sys.argv[1])\n"
               "from dfbench import streams\nprint(json.dumps(streams._codex_tokens(sys.argv[2])))\n")
        r = subprocess.run([sys.executable, "-c", ask, T.REPO, private], capture_output=True, text=True, timeout=300, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        assert r.returncode == 0 and json.loads(r.stdout) == mine(2), f"a link to {target} was followed: {r.stdout[-200:]} {r.stderr[-300:]}"
    # a link in the place of a directory on the way (the directory itself lies elsewhere now): the walk does not enter it
    for place in ("cfg", "cfg/sessions", "cfg/sessions/2030"):
        private, day = session("dir_" + os.path.basename(place))
        os.rename(os.path.join(private, place), os.path.join(private, "elsewhere"))
        os.symlink(os.path.join(private, "elsewhere"), os.path.join(private, place))
        assert os.path.isfile(os.path.join(day, "rollout-a.jsonl")) and streams._codex_tokens(private) is None, f"`{place}` is a link, and what lies behind it was read"
    # directories one inside another, deeper than Python follows calls: no error, and the record is found where the CLI writes it
    # (made and removed here step by step: the tools that make and remove a tree in one call give up on one so deep)
    private, day = session("deep")
    deep = os.path.join(private, "cfg", "sessions", "d")
    try:
        for k in range(1500):
            os.mkdir(deep + "/d" * k)
        assert within(60, lambda: streams._codex_tokens(private)) == ("returned", mine(2))
    finally:
        subprocess.run(["rm", "-rf", deep], timeout=300)
    # a record that lies deeper than the CLI writes one (three directories down) is still found, one far below is not looked for
    private, day = session("below")
    codex_record(os.path.join(day, "a", "b", "c", "rollout-b.jsonl"), counts(3), age=1800)
    assert streams._codex_tokens(private) == mine(3)
    codex_record(os.path.join(day, "a", "b", "c", "d", "rollout-c.jsonl"), counts(4))
    assert streams._codex_tokens(private) == mine(3), "the walk went further down than it says"
    # of a record its end is read, and no more: counts that begin before it are not read, the last ones of a long record are
    private, day = session("long")
    codex_record(os.path.join(day, "rollout-b.jsonl"), counts(3), more=json.dumps({"type": "response_item", "payload": {"text": "x" * 5000}}) + "\n")
    keep, streams._TAIL = streams._TAIL, 2000
    try:
        assert streams._codex_tokens(private) is None, "more than the end of the record was read"
        with open(os.path.join(day, "rollout-b.jsonl"), "a") as f:
            f.write(json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": counts(4)}}}) + "\n")
        assert streams._codex_tokens(private) == mine(4)
    finally:
        streams._TAIL = keep
    assert streams._codex_tokens(private) == mine(4) and streams._TAIL >= 16 << 20, "every record of the published sessions (up to 10.4 MB) is read whole"
    # what a session wrote where a count stands is a whole number or none; a line no reader can follow gives no counts and no error
    private, day = session("odd")
    odd = dict(counts(5), input_tokens="many " * 1000, cached_input_tokens=-5, output_tokens=True, reasoning_output_tokens=float("inf"), cache_write_input_tokens=10 ** 400)
    codex_record(os.path.join(day, "rollout-b.jsonl"), odd, age=1800)
    assert streams._codex_tokens(private) == dict.fromkeys(COUNTED), streams._codex_tokens(private)
    codex_record(os.path.join(day, "rollout-c.jsonl"), more='{"payload": {"type": "token_count", "info": ' + "[" * 100000 + "]" * 100000 + "}}\n")
    assert within(60, lambda: streams._codex_tokens(private)) == ("returned", None)
    # nothing stays open in the examiner, whatever lay there (asked in a process of its own, where nothing else opens anything)
    ask = ("import os, sys\nsys.path.insert(0, sys.argv[1])\nfrom dfbench import streams\nstreams._codex_tokens(sys.argv[2])\nbefore = sorted(os.listdir('/proc/self/fd'))\n"
           "got = [streams._codex_tokens(p) is not None for p in sys.argv[2:]]\nprint(got, sorted(os.listdir('/proc/self/fd')) == before)\n")
    r = subprocess.run([sys.executable, "-c", ask, T.REPO] + [os.path.join(d, name) for name in ("ordinary", "pipe", "link_theirs", "dir_cfg", "below", "odd", "no_such_session")],
                       capture_output=True, text=True, timeout=300, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert r.stdout.strip() == "[True, True, True, False, True, False, False] True", f"a descriptor was left open, or another answer: {r.stdout} {r.stderr[-300:]}"


LEAVES_A_PIPE = r'''
import json, os
home = os.path.join(os.environ["CODEX_HOME"], "sessions", "2030", "01", "03")
os.makedirs(home)
os.mkfifo(os.path.join(home, "rollout-made-up.jsonl"))
print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "I leave a pipe where my record lies."}}), flush=True)
'''


def test_a_codex_session_that_leaves_a_pipe_for_its_record_ends_like_any_other():
    """session.run() asks for the program's own record when a Codex session printed no token counts. With a pipe in its
    place the call never came back: the session had ended, its core stayed taken, and its run never finished."""
    T.needs_sandbox()
    d = T.scratch("mini_fix_codex_session")
    agent = os.path.join(d, "agents", "like-codex")
    os.makedirs(agent)
    with open(os.path.join(agent, "agent.json"), "w") as f:
        json.dump(dict(T.read_json(os.path.join(T.PROBE, "agent.json")), stream="codex", endpoints={"none": {}}, env={"CODEX_HOME": "{PRIVATE}/cfg"}), f)
    pipe = os.path.join(d, "sessions", "t000.private", "cfg", "sessions", "2030", "01", "03", "rollout-made-up.jsonl")
    how, got = within(240, lambda: T.probe(d, LEAVES_A_PIPE, agent=agent), pipe=pipe)
    assert how == "returned", f"the session's program has ended and session.run() {how}: {got}"
    res, lines, wd = got
    assert os.path.exists(pipe) and (res["final"], res["exit_code"]) == ("I leave a pipe where my record lies.", 0) and not res["tokens"], res
    assert os.path.isfile(wd + ".trace/result.json")


# ------------------------------------------------------------------------------------------------ a session its program ended by its own check
# The last records of a session of Gemini CLI that the program ended by its loop check: those of the stand-in session of
# tests/test_gemini_one_model.py (the program itself, against a made-up model whose answers repeat), with a made-up time.
AT = "2030-01-01T00:00:03.361Z"
STATS = {"total_tokens": 42420, "input_tokens": 42000, "output_tokens": 420, "cached": 0, "input": 42000, "duration_ms": 1889, "tool_calls": 38,
         "models": {"gemini-4-neon": {"total_tokens": 42420, "input_tokens": 42000, "output_tokens": 420, "cached": 0, "input": 42000}}}
STEP = [json.dumps({"type": "tool_use", "timestamp": AT, "tool_name": "run_shell_command", "tool_id": "run_shell_command__run_shell_command_1_0",
                    "parameters": {"command": "echo step-38", "description": "a step of the stand-in"}}, separators=(",", ":")),
        json.dumps({"type": "tool_result", "timestamp": AT, "tool_id": "run_shell_command__run_shell_command_1_0", "status": "success", "output": "step-38"}, separators=(",", ":"))]
LOOP = json.dumps({"type": "error", "timestamp": AT, "severity": "warning", "message": "Loop detected, stopping execution"}, separators=(",", ":"))
CLOSING = json.dumps({"type": "result", "timestamp": AT, "status": "success", "stats": STATS}, separators=(",", ":"))


def test_a_session_gemini_cli_ended_by_its_loop_check_says_so():
    """Gemini CLI checks whether a conversation goes in circles, and ends the session when the check says so a second time:
    one warning record (two, with the calls the model had asked for between them), then a closing record with the status
    of a session that ended by itself. Read like any other closing record, a session the program cut short stood on record
    as an ordinary end."""
    def events(*lines):
        read = streams.parser("gemini")
        return [e for x in lines for e in read(x + "\n")]

    got = events(*STEP, LOOP, CLOSING)
    assert [e["kind"] for e in got] == ["tool", "result", "other", "end"] and "Loop detected, stopping execution" in got[2]["record"], got
    end = got[-1]
    assert (end["ended"], end["ok"], end["turns"], end["usage"]) == ("loop_check", True, 38, STATS), end
    assert {k: v for k, v in end.items() if k != "ended"} == streams.events_of("gemini", CLOSING)[0], "but for the mark, the closing record is read as it always was"
    # a notice of the program that is no record, between the two, changes nothing
    assert events(*STEP, LOOP, "(node:17) Warning: a notice of the runtime", CLOSING)[-1]["ended"] == "loop_check"
    # where the model had asked for calls before the warning, the program carries them out, prints the warning once more and
    # then its closing record: its check stays set for the rest of the prompt (seen with 0.71.1 in the sandbox; the text on
    # the readers said that such a session went on, and that the warning ended nothing)
    assert events(STEP[0], LOOP, STEP[1], LOOP, CLOSING)[-1]["ended"] == "loop_check"
    text = " ".join(streams._session.__doc__.split())
    assert "the CLI then prints the warning once more, and the closing record follows that one" in text and "such a warning ends nothing" not in text, text
    # an ordinary end; work of the session between the warning and the closing record, which the program does not print so
    # (it says the warning again first): no mark; another warning of the program
    assert "ended" not in events(*STEP, CLOSING)[-1]
    assert "ended" not in events(LOOP, *STEP, CLOSING)[-1] and "ended" not in events(STEP[0], LOOP, STEP[1], CLOSING)[-1], \
        "work of the session between the warning and the closing record: no end by the check"
    said = json.dumps({"type": "message", "timestamp": AT, "role": "assistant", "content": "The work is done.", "delta": True})
    assert "ended" not in events(STEP[0], LOOP, STEP[1], said, CLOSING)[-1] and "ended" not in events(LOOP, said, CLOSING)[-1]
    assert "ended" not in events(*STEP, json.dumps({"type": "error", "severity": "error", "message": "The model returned reasoning thoughts but no final response text."}), CLOSING)[-1]
    # the reader of another session knows nothing of this one's warning, and a second closing record is no end by the check
    read = streams.parser("gemini")
    read(LOOP + "\n")
    assert "ended" not in streams.parser("gemini")(CLOSING + "\n")[0] and read(CLOSING + "\n")[0]["ended"] == "loop_check" and "ended" not in read(CLOSING + "\n")[0]
    # the other programs' readers make no such mark of these two records (a program read as generic-json says it itself,
    # by the `subtype` of its closing record: tests/test_generic_stream.py)
    for kind in ("claude", "codex", "generic-json", "text"):
        read = streams.parser(kind)
        assert not [e for x in (LOOP, CLOSING) for e in read(x + "\n") if e.get("ended")], kind
    # the published sessions the program ended this way, where the earlier runs are on this machine: on record as ordinary ends
    run = os.path.join(os.environ.get("DFB_EARLIER_RUNS") or "", "gemini31pro_gp_dboff_r3")
    for session in ("t004", "t050"):
        trace = os.path.join(run, "sessions", session + ".trace")
        if not os.path.isfile(os.path.join(trace, "raw.jsonl")):
            continue
        read, ends = streams.parser("gemini"), []
        for x in T.read_jsonl(os.path.join(trace, "raw.jsonl")):
            ends += [e for e in read(x["line"] + "\n") if e["kind"] == "end"]
        recorded = T.read_json(os.path.join(trace, "result.json"))
        assert [e.get("ended") for e in ends] == ["loop_check"] and (recorded["stop"], recorded["ok"]) == ("ended", True), (session, ends, recorded["stop"])


def test_the_text_on_events_names_every_mark_of_an_end_event():
    """What reads a session's `end` events (session.py, run.py, the author of a parser) goes by the list at the top of
    dfbench/streams.py: a mark that is given and not named there is read by nobody, or by guesswork."""
    entry = " ".join(streams.__doc__.split("    end     ", 1)[1].split("    other   ", 1)[0].split())
    for said in ('"error": what the PROGRAM says of an end that is not ok', '"ended": "time_limit"', '"ended": "loop_check"', '"summed": N', '"so_far": True'):
        assert said in entry, f"the list of events does not name {said} on `end`"
    assert '"so_far": True marks an event that only keeps a session\'s counts so far and is NOT the program\'s closing record' in entry, entry
    # every key of the `end` events the readers of the repository give for a closing record of their program
    closing = {"claude": [json.dumps(dict(type="result", is_error=False, num_turns=2, total_cost_usd=0.1, usage={}, result="done", session_id="s"))] * 2,
               "gemini": [LOOP, CLOSING], "codex": [json.dumps({"type": "turn.completed", "usage": {"output_tokens": 5}})],
               "generic-json": [json.dumps(dict(type="result", subtype="time_limit", is_error=False, result="done", num_turns=2, total_cost_usd=0.1, usage={}))]}
    keys = set()
    for kind, lines in closing.items():
        read = streams.parser(kind)
        keys |= {k for x in lines for e in read(x + "\n") if e["kind"] == "end" for k in e}
    mini = agents.load("mini")
    keys |= set(streams.parser(mini["stream"], mini["dir"])(json.dumps(dict(type="result", subtype="time_limit", is_error=False, result="", num_turns=1, usage={})))[0])
    assert {"ok", "turns", "cost_usd", "usage", "final", "ended", "summed"} <= keys, keys
    unnamed = [k for k in sorted(keys - {"kind"}) if f'"{k}"' not in streams.__doc__.split("An event is", 1)[1]]
    assert not unnamed, f"keys of `end` events that the list of events does not name: {unnamed}"


# ------------------------------------------------------------------------------------------------ opencode's parser
OPENCODE = os.path.join(T.REPO, "agents", "opencode", "stream.py")


def test_the_parser_of_opencode_remembers_no_id_and_no_message_of_megabytes():
    """agents/opencode/stream.py remembered SESSIONS ids of opencode's own sessions and of each its last message, whatever
    their length. The description lets a session read /proc, through which a process of the session can write into what
    opencode prints: with made-up records it made the examiner hold an id and a message of up to a printed line each (32
    million characters) for every one of them, about a gigabyte for one session. An id is remembered if it is a short
    text, and of a message its first HELD characters. (And the parser's first lines say of `error` what holds: the
    agent's last message does not stand there. They said that no word of the agent could.)"""
    spec = importlib.util.spec_from_file_location("opencode_stream_under_test", OPENCODE)
    stream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stream)
    held = lambda x: (sum(held(k) + held(v) for k, v in x.items()) if isinstance(x, dict) else sum(map(held, x)) if isinstance(x, (set, list, tuple))      # noqa: E731
                      else len(x) if isinstance(x, str) else 0)       # (the characters of every text in what the parser remembers, its own names too)
    memory, big = {}, "t" * (1 << 20)
    for k in range(40):                                                  # made-up sessions: an id and a message of a megabyte each
        said = stream.events(json.dumps({"type": "text", "sessionID": "%04d" % k + "i" * (1 << 20), "part": {"text": big}}), memory)
        assert [e["kind"] for e in said] == ["say"], "each is read, as a record of which nothing is remembered"
    for _ in range(4):                                                   # the session's own messages, of four megabytes each
        stream.events(json.dumps({"type": "text", "sessionID": "ses_1", "part": {"text": big * 4}}), memory)
    assert list(memory["sessions"]) == ["ses_1"] and 1000 < stream.HELD < 10 ** 7 and held(memory) <= stream.HELD + 1000, f"{held(memory)} characters held"
    end = stream.events(json.dumps({"type": "step_finish", "sessionID": "ses_1", "part": {"reason": "stop", "tokens": {"input": 3, "output": 2}}}), memory)[0]
    assert end["ok"] and end["final"].startswith("t" * 20000) and end["final"].endswith(" more characters]") and end["usage"]["model_calls"] == 1, end["usage"]
    text = " ".join(stream.__doc__.split())
    assert "no word of the agent can stand" not in text and "reads `error`, where the agent's last message does not stand" in text, text


# ------------------------------------------------------------------------------------------------ descriptions
def test_a_description_that_is_no_json_is_named():
    """`dfb agents` ended with a traceback of the JSON reader that named no file: for the one description, and for the list
    of all of them when such a file lay in a directory of DFB_AGENTS_PATH."""
    d = T.scratch("mini_fix_descriptions")
    for name, text in (("slip", '{\n "program": "true",\n "argv": ["{PROGRAM}"]\n "stream": "text"\n}\n'), ("list", '["not", "an", "object"]\n')):
        os.makedirs(os.path.join(d, name))
        with open(os.path.join(d, name, "agent.json"), "w") as f:
            f.write(text)
    for name, word in (("slip", "is not JSON"), ("list", "one JSON object")):
        path = os.path.join(d, name, "agent.json")
        try:
            agents.load(path)
            raise AssertionError(f"{name}: loaded")
        except SystemExit as ex:
            assert path in str(ex) and word in str(ex), ex
        r = T.dfb("agents", path)
        assert r.returncode == 1 and path in r.stderr and word in r.stderr and "Traceback" not in r.stderr, r.stderr[-800:]
    r = T.dfb("agents", env={"DFB_AGENTS_PATH": d})
    assert r.returncode == 1 and "agent.json" in r.stderr and "Traceback" not in r.stderr and d in r.stderr, r.stderr[-800:]


def test_a_kind_of_stream_that_is_none_is_not_read_as_another():
    """A slip in the kind (`claud`) was read like generic-json, without a word: Claude Code's closing record of a session
    that failed was then taken for a success, with no words and no turns."""
    failed = json.dumps(dict(type="result", subtype="error", is_error=True, result="API Error: 401", num_turns=0, usage={"calls": 0}))
    assert [(e["kind"], e["ok"], e["final"]) for e in streams.parser("claude")(failed)] == [("end", False, "API Error: 401")]
    for kind in ("claud", "mini", "", None):
        try:
            streams.parser(kind)
            raise AssertionError(f"{kind!r}: a reader was given")
        except ValueError as ex:
            assert "generic-json" in str(ex) and "FILE.py:FUNCTION" in str(ex), ex
    assert streams.KINDS == ("claude", "gemini", "codex", "generic-json", "text") and all(callable(streams.parser(k)) for k in streams.KINDS)
    assert agents.check(dict(agents.load("mini"), stream="claud")), "and the check of a description says so before a run starts"


if __name__ == "__main__":
    T.main(globals())
