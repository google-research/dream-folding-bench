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
"""The built-in minimal agent (agents/mini) against a made-up model: no real model, no credential, no network.

    python tests/test_mini_agent.py [WORD ...]          or: python -m pytest tests/test_mini_agent.py

A server on this machine plays the model's endpoint for both interfaces the agent speaks (OpenAI chat completions and
Anthropic Messages) and answers by a script that the model's name chooses. It reads a request as a real endpoint does,
and refuses one that is not well formed: tool calls without their answers, a reasoning block whose conversation has
changed since it was written (the check of the newer Claude models), what a provider added to a tool call and did not
get back. Checked: the agent run directly (the conversation it sends, the one tool, the effort, the records it prints
and the events made of them), then whole runs through the real sandbox and the gateway with `dfb run`, which must end
with a scored model; an endpoint that is busy, breaks off or refuses; an effort or a setting an endpoint does not take;
a conversation that outgrows the limit or the model's context; a command that hangs, one that prints megabytes, one
left in the background; the time of the session; answers that are cut off or refused by a safeguard.
"""
import contextlib
import hashlib
import http.server
import importlib.util
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time

import support as T
from dfbench import agents, datasets, session, streams, tasktext
from dfbench import config as C

MINI = os.path.join(T.REPO, "agents", "mini", "mini.py")
KEY = "TEST-KEY-of-the-made-up-provider"
PLACEHOLDER = "none-the-gateway-holds-the-credentials"
SMALL = 3000                                             # tokens of the made-up model with a small context
STEPS = 14                                               # commands of the made-up model that fills a conversation
BOUND = "Invalid `signature` in `thinking` block. The block is bound to a different conversation. Remove the block, or set `thinking.block_binding.prefix_mismatch_behavior` to \"drop_block\"."


# ------------------------------------------------------------------------------------------------ a made-up model's endpoint
def task_of(api, body):
    """The text of the conversation's first message: the task text."""
    first = body["messages"][0 if api == "anthropic" else 1]["content"]
    return first if isinstance(first, str) else "".join(b.get("text", "") for b in first)


def outputs(api, body):
    """What the commands printed, in order, as the request holds it."""
    if api == "anthropic":
        return [b["content"] for m in body["messages"] if m["role"] == "user" and isinstance(m["content"], list) for b in m["content"] if b.get("type") == "tool_result"]
    return [m["content"] for m in body["messages"] if m["role"] == "tool"]


def tokens(body):
    """The made-up model counts four characters a token."""
    return (len(json.dumps(body["messages"])) + len(json.dumps(body.get("system", ""))) + len(json.dumps(body["tools"]))) // 4


def bare(messages):
    """A conversation without the marks for a provider's cache and without reasoning blocks: what a reasoning block is bound to."""
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, list):
            c = [{k: v for k, v in b.items() if k != "cache_control"} for b in c if b.get("type") != "thinking"]
        out.append(dict(m, content=c))
    return out


def bound_to(body, messages):
    """The signature of a reasoning block written after these messages: what stood before it, and the reasoning block before it
    (so the oldest blocks may be taken out of a conversation, and none from the middle: as the newer Claude models have it)."""
    before = [b["signature"] for m in messages if m["role"] == "assistant" for b in m["content"] if b.get("type") == "thinking"]
    return ("bound-" + hashlib.sha256(json.dumps([body.get("system"), sorted(t["name"] for t in body["tools"]), bare(messages)], sort_keys=True).encode()).hexdigest()[:24]
            + "|after-" + (before[-1].split("|")[0] if before else "none"))


def reply(api, body, text=None, calls=(), thinking=None, stop=None):
    """One answer of the made-up model in the form of the interface. calls: [(command, timeout or None)], or ready-made arguments."""
    n = len(body["messages"])
    inputs = [c if isinstance(c, dict) else dict({"command": c[0]}, **({"timeout": c[1]} if c[1] else {})) for c in calls]
    if api == "anthropic":
        content = ([{"type": "thinking", "thinking": thinking, "signature": bound_to(body, body["messages"])}] if thinking else []) + ([{"type": "text", "text": text}] if text else [])
        content += [{"type": "tool_use", "id": f"toolu_{n}_{k}", "name": i.pop("_tool", "shell"), "input": i} for k, i in enumerate(inputs)]
        return {"id": f"msg_{n}", "type": "message", "role": "assistant", "model": body["model"], "content": content, "stop_reason": stop or ("tool_use" if calls else "end_turn"),
                "stop_sequence": None, "usage": {"input_tokens": 7, "cache_creation_input_tokens": 100, "cache_read_input_tokens": tokens(body) - 107, "output_tokens": 50,
                                                 "output_tokens_details": {"thinking_tokens": 20 if thinking else 0}}}
    message = {"role": "assistant", "content": text}
    if inputs:                                           # what a provider adds to a tool call (Gemini: the signature of its reasoning) must come back as it went
        message["tool_calls"] = [{"id": f"call_{n}_{k}", "type": "function", "function": {"name": i.pop("_tool", "shell"), "arguments": i.pop("_raw", None) or json.dumps(i)},
                                  "extra_content": {"made-up": {"signature": f"sig_{n}_{k}"}}} for k, i in enumerate(inputs)]
    if thinking:
        message["reasoning_content"] = thinking
    return {"id": f"chatcmpl-{n}", "object": "chat.completion", "model": body["model"], "choices": [{"index": 0, "message": message, "finish_reason": stop or ("tool_calls" if calls else "stop")}],
            "usage": {"prompt_tokens": tokens(body), "completion_tokens": 30, "total_tokens": tokens(body) + 50, "prompt_tokens_details": {"cached_tokens": tokens(body) - 107},
                      "completion_tokens_details": {"reasoning_tokens": 20}}}      # the reasoning beside the completion, as Gemini's endpoint counts


def refusal(api, message, status=400, headers=None, form=None):
    """An error in the form of the interface (form "list": the form of Vertex AI's OpenAI endpoint)."""
    if api == "anthropic":
        return status, {"type": "error", "error": {"type": "invalid_request_error" if status == 400 else "api_error", "message": message}}, headers or {}
    e = {"error": {"code": status, "message": message, "status": "INVALID_ARGUMENT" if status == 400 else "UNAVAILABLE"}}
    return status, [e] if form == "list" else e, headers or {}


def problems(api, body):
    """What a real endpoint would refuse a request for (the first such thing, or None)."""
    ms = body.get("messages")
    if not isinstance(ms, list) or not ms:
        return "no messages"
    if api == "anthropic":
        if not isinstance(body.get("max_tokens"), int) or [t for t in body.get("tools", []) if set(t) != {"name", "description", "input_schema"}]:
            return "max_tokens or the tools are not as the interface wants them"
        if [m["role"] for m in ms] != ["user" if k % 2 == 0 else "assistant" for k in range(len(ms))] or ms[-1]["role"] != "user":
            return "messages: the roles `user` and `assistant` must alternate, and the last message has the role `user`"
        marks = [(i, j) for i, m in enumerate(ms) if isinstance(m["content"], list) for j, b in enumerate(m["content"]) if "cache_control" in b]
        if len(marks) > 4:
            return "more than four cache marks"
        for i, m in enumerate(ms):
            if m["role"] != "assistant":
                continue
            asked = [b["id"] for b in m["content"] if b.get("type") == "tool_use"]
            nxt = ms[i + 1]["content"] if i + 1 < len(ms) else []
            lead = [b for b in nxt if b.get("type") == "tool_result"]
            if asked and (nxt[:len(lead)] != lead or [b["tool_use_id"] for b in lead] != asked):
                return f"messages.{i + 1}: a tool_result for every tool_use of the message before, first in the message, and no other"
            if not m["content"]:
                return f"messages.{i}: an empty message"
            for j, b in enumerate(m["content"]):                 # a reasoning block: what stood before it is unchanged, and no reasoning block before it is missing but the oldest
                if b.get("type") == "thinking":
                    here, _, after = bound_to(body, ms[:i]).partition("|")
                    if b["signature"].split("|")[0] != here or (after != "after-none" and b["signature"].split("|")[1] != after):
                        return f"messages.{i}.content.{j}: {BOUND}"
        if [b for i, m in enumerate(ms) if m["role"] == "user" for b in m["content"] if b.get("type") == "tool_result"
                and (i == 0 or b["tool_use_id"] not in [x.get("id") for x in ms[i - 1]["content"]])]:
            return "a tool_result without its tool_use"
        return None
    if ms[0]["role"] != "system" or ms[1]["role"] != "user" or ms[-1]["role"] == "assistant":
        return "the conversation must begin with a `system` and a `user` message and may not end with an `assistant` message"
    if [t for t in body.get("tools", []) if t.get("type") != "function" or set(t["function"]) != {"name", "description", "parameters"}]:
        return "the tools are not as the interface wants them"
    open_calls = []
    for i, m in enumerate(ms):
        if m["role"] == "tool":
            if not open_calls or m.get("tool_call_id") != open_calls.pop(0):
                return f"messages.{i}: an answer to a tool call that was not made, or not in its place"
            continue
        if open_calls:
            return f"messages.{i}: tool calls without their answers"
        if m["role"] == "assistant":
            for c in m.get("tool_calls") or []:
                if c.get("extra_content") != {"made-up": {"signature": c["id"].replace("call", "sig")}}:
                    return f"messages.{i}: a tool call came back without what the provider had added to it"
                open_calls.append(c["id"])
    return "tool calls without their answers" if open_calls else None


def writes_model(text):
    """The command with which the made-up model writes a model of the chain in a task text (the shape of the tests' made-up dataset)."""
    seq = max((x.strip() for x in text.split("\n") if re.fullmatch(r"[A-Z]{10,}", x.strip())), key=len, default="")
    return "python3 - <<'EOF'\n" + T.SHAPE + f"\nopen('model.pdb', 'w').write(pdb({seq!r}, {int(len(seq) * 0.6)}) + 'TER\\nEND\\n')\nprint('wrote model.pdb with', {len(seq)}, 'residues')\nEOF"


def fold(server, api, body, n):
    """A command, its output, another command that writes model.pdb, the closing words."""
    done = outputs(api, body)
    if not done:
        return 200, reply(api, body, "I look at what is here.", [("echo \"variables of the agent: $(env | grep -c '^MINI_')\"; ls", None)], thinking="A look at the directory first."), {}
    if len(done) == 1:
        return 200, reply(api, body, "I build the chain.", [(writes_model(task_of(api, body)), 120)]), {}
    return 200, reply(api, body, "The model is in model.pdb."), {}


def busy(server, api, body, n):
    """Too many requests, then overloaded, then a connection closed without a word, then a failure inside an answer with status 200; then it works."""
    if n == 1:
        return refusal(api, "Rate limit reached: too many requests", 429, {"retry-after": "0"})
    if n == 2:
        return refusal(api, "The model is overloaded", 503 if api == "openai-chat" else 529, {"retry-after": "1"})
    if n == 3:
        return None, None, {}
    if n == 4:
        return 200, {"error": {"message": "the provider behind this endpoint is busy", "code": 429}}, {}
    return fold(server, api, body, n)


def denied(server, api, body, n):
    return refusal(api, "invalid x-api-key", 401)


def fills(server, api, body, n, limit=None, answers=False, ponders=False):
    """STEPS commands that print 2400 characters each, then the closing words. limit: the tokens of the model's context
    (answers: a conversation that is longer gets an answer that says so, as the newer Claude models give, not a refusal).
    ponders: the commands print a few characters, and the reasoning before each has 2400."""
    if limit and tokens(body) > limit:
        if answers:
            return 200, reply(api, body, "Half an ans", stop="model_context_window_exceeded"), {}
        if api == "anthropic":
            return refusal(api, f"prompt is too long: {tokens(body)} tokens > {limit} maximum")
        return refusal(api, f"This model's maximum context length is {limit} tokens. However, your messages resulted in {tokens(body)} tokens. Please reduce the length of the messages.")
    said = [x for x in re.findall(r"I print line (\d+)\.", json.dumps(body["messages"]))]
    k = 1 + max([int(x) for x in said] or [0])
    if k > STEPS:
        return 200, reply(api, body, f"Done after {STEPS} lines."), {}
    if ponders:
        return 200, reply(api, body, f"I print line {k}.", [(f"echo line {k}", None)], thinking=f"Line {k} is next. " + "hm " * 800), {}
    return 200, reply(api, body, f"I print line {k}.", [(f"python3 -c \"print('line {k}: ' + 'abcdefghij' * 240)\"", None)], thinking=f"Line {k} is next."), {}


def hangs(server, api, body, n):
    """A command that never ends and starts another, a command that leaves a process in the background, the closing words."""
    a, b, c = re.findall(r"\d{6,}", task_of(api, body))[:3]
    done = outputs(api, body)
    if not done:
        return 200, reply(api, body, "I wait for something that never ends.", [(f"echo before; sleep {a} & sleep {b}; echo never", 2)]), {}
    if len(done) == 1:
        return 200, reply(api, body, "I leave a job in the background.", [(f"nohup sleep {c} > /dev/null 2>&1 &\necho started", None)]), {}
    return 200, reply(api, body, "That is all."), {}


def forever(server, api, body, n):
    """Never ends by itself: a short command, again and again; with a number in the task text, one command that sleeps so long."""
    long = re.findall(r"\d{6,}", task_of(api, body))
    return 200, reply(api, body, f"Step {len(outputs(api, body)) + 1}.", [(f"sleep {long[0]}" if long else "sleep 0.5; echo tick", None)]), {}


def refused(server, api, body, n):
    """One command, then a provider's safeguard ends the answer."""
    if not outputs(api, body):
        return 200, reply(api, body, "I begin.", [("echo begun", None)]), {}
    a = reply(api, body, stop="refusal" if api == "anthropic" else "content_filter")
    if api == "anthropic":
        a["stop_details"] = {"type": "refusal", "category": "bio", "explanation": "made-up words of a safeguard"}
    return 200, a, {}


def cut_off(server, api, body, n, always=False):
    """The first answer is cut off at the limit of the model's output, in the middle of a command."""
    if n == 1 or always:
        return 200, reply(api, body, "I write a long program.", [("cat > fold.py <<'EOF'\nimport nump", None)], stop="max_tokens" if api == "anthropic" else "length"), {}
    return fold(server, api, body, n)


def picky(server, api, body, n, levels=("low", "medium", "high")):
    """An endpoint that takes some levels of effort only (the words are those of the Anthropic API and of Vertex AI's OpenAI endpoint)."""
    effort = (body.get("output_config") or {}).get("effort") if api == "anthropic" else body.get("reasoning_effort")
    if effort is not None and effort not in levels:
        if api == "anthropic":
            return refusal(api, "output_config.effort: Input should be " + ", ".join(repr(x) for x in levels) if levels else "output_config: Extra inputs are not permitted")
        words = "Expected 'reasoning_effort' to be one of: " + ", ".join(repr(x) for x in levels) + f"; found '{effort}'." if levels else "Unrecognized request argument supplied: reasoning_effort"
        return refusal(api, words, form="list")
    return fold(server, api, body, n)


def old(server, api, body, n):
    """An endpoint with the Anthropic interface that knows none of the newer parts of a request."""
    if "display" in (body.get("thinking") or {}):
        return refusal(api, "thinking.adaptive.display: Extra inputs are not permitted")
    if "thinking" in body:
        return refusal(api, "thinking.type: Input should be 'enabled' or 'disabled'")
    if "cache_control" in json.dumps(body["messages"]):
        return refusal(api, f"messages.{len(body['messages']) - 1}.content.0.cache_control: Extra inputs are not permitted")
    if "output_config" in body:
        return refusal(api, "output_config: Extra inputs are not permitted")
    if body["max_tokens"] > 8192:
        return refusal(api, f"max_tokens: {body['max_tokens']} > 8192, which is the maximum allowed number of output tokens for this-model")
    return fold(server, api, body, n)


def clumsy(server, api, body, n):
    """Calls a tool that is not there and the right one with arguments that cannot be read; then does it right."""
    done = outputs(api, body)
    if not done:
        return 200, reply(api, body, "I try.", [{"_tool": "python", "code": "print(1)"}, {"_raw": '{"command": "ls', "cmd": "ls"}, {"command": ""}]), {}
    if len(done) == 3:
        return 200, reply(api, body, "Once more.", [("echo now it works", "soon")]), {}
    return 200, reply(api, body, "Done."), {}


def loud(server, api, body, n):
    """Commands that print more than the model is given (100000 characters, then two megabytes), nothing at all, to the error stream;
    one that is ended by a signal, and one too long to be started."""
    done = outputs(api, body)
    commands = ["python3 -c \"print('A' * 50000 + 'Z' * 50000)\"", "python3 -c \"import sys; [sys.stdout.write('%07d ' % k + 'x' * 991 + chr(10)) for k in range(2000)]\"", "true",
                "echo to the error stream >&2; exit 3", "echo then; kill -KILL $$", "true " + "x" * 200000]
    if len(done) < len(commands):
        return 200, reply(api, body, None, [(commands[len(done)], None)]), {}
    return 200, reply(api, body, "Done."), {}


PLAY = {"fold": fold, "busy": busy, "denied": denied, "fills": fills, "small": lambda *a: fills(*a, limit=SMALL), "brim": lambda *a: fills(*a, limit=SMALL, answers=True),
        "ponders": lambda *a: fills(*a, ponders=True), "hangs": hangs, "forever": forever, "refused": refused, "cut-off": cut_off, "always-cut-off": lambda *a: cut_off(*a, always=True),
        "picky": picky, "no-effort": lambda *a: picky(*a, levels=()), "top-is-max": lambda *a: picky(*a, levels=("minimal", "low", "medium", "high", "max")), "old": old, "clumsy": clumsy,
        "loud": loud}


class Model(http.server.BaseHTTPRequestHandler):
    """Answers a model call by the script its model names, and keeps what it was sent."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        api = {"/v1/chat/completions": "openai-chat", "/v1/messages": "anthropic"}.get(self.path)
        try:
            body = json.loads(raw)
        except ValueError:
            body = None
        if api is None or not isinstance(body, dict) or body.get("model") not in PLAY:
            status, answer, headers = 404, {"error": {"message": f"the made-up endpoint has no {self.path} with this model"}}, {}
            entry = {}
        else:
            with self.server.lock:
                n = self.server.count[(api, body["model"])] = self.server.count.get((api, body["model"]), 0) + 1
                entry = dict(api=api, model=body["model"], headers={k.lower(): v for k, v in self.headers.items()}, body=body, n=n, status=None, t=time.time())
                self.server.seen.append(entry)
            bad = problems(api, body)
            status, answer, headers = refusal(api, bad) if bad else PLAY[body["model"]](self.server, api, body, n)
            entry.update(status=status, malformed=bad if bad and BOUND not in bad else None)
        if status is None:                               # the connection is closed without a word
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)
            return
        data = json.dumps(answer).encode()
        self.send_response(status)
        for k, v in (("Content-Type", "application/json"), ("Content-Length", str(len(data))), *headers.items()):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)


@contextlib.contextmanager
def model_server():
    """A made-up endpoint on a local port: .url, .seen (every model call it got, with its answer's status), .count."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model)
    server.seen, server.count, server.lock, server.url = [], {}, threading.Lock(), f"http://127.0.0.1:{server.server_address[1]}"
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


# ------------------------------------------------------------------------------------------------ the agent, run directly
def task(directory):
    """The task text of a session on the first target of the made-up dataset, as a run would give it."""
    ds = T.dataset(directory)
    return tasktext.fill(tasktext.task_text(ds, "closed-book", []), datasets.load(ds)[0], 2, 2)


def agent(api, model, text, cwd, up, effort="high", env=None, args=(), patch="", timeout=120):
    """Run mini.py as a session runs it, without the sandbox: the task text on its input, the endpoint in its environment.
    patch: Python statements on the program (as the module `m`) before it starts, to shorten its waits.
    -> (exit code, the records it printed, what it printed besides)."""
    argv = ["--api", api, "--model", model, *(["--effort", effort] if effort else []), *map(str, args)]
    if patch:
        code = "\n".join(["import importlib.util, sys", f"spec = importlib.util.spec_from_file_location('mini', {MINI!r})", "m = importlib.util.module_from_spec(spec)",
                          "spec.loader.exec_module(m)", *[x.strip() for x in patch.split(";") if x.strip()], "m.main()"])
        cmd = [sys.executable, "-c", code, *argv]
    else:
        cmd = [sys.executable, MINI, *argv]
    e = {k: v for k, v in os.environ.items() if not k.startswith(("MINI_", "SESSION_"))}
    e.update({"MINI_BASE_URL": up if isinstance(up, str) else up.url, "MINI_API_KEY": KEY, "PYTHONDONTWRITEBYTECODE": "1", **(env or {})})
    os.makedirs(cwd, exist_ok=True)
    r = subprocess.run(cmd, cwd=cwd, env=e, input=text, capture_output=True, text=True, timeout=timeout)
    records, other = [], []
    for line in r.stdout.split("\n"):
        try:
            records.append(json.loads(line))
        except ValueError:
            other += [line] if line.strip() else []
    assert not other, f"the program printed lines that are no records:\n{other[:5]}\n{r.stderr[-2000:]}"
    return r.returncode, records, r.stderr


def of(records, kind):
    return [x for x in records if x.get("type") == kind]


def closing(records):
    assert records and records[-1].get("type") == "result" and len(of(records, "result")) == 1, f"one closing record, at the end: {records[-3:]}"
    return records[-1]


def events(records):
    """The benchmark's timeline of what the program printed, made as a session makes it (the `stream` of the description)."""
    a = agents.load("mini")
    read = streams.parser(a["stream"], a["dir"])
    return [e for x in records for e in read(json.dumps(x, separators=(",", ":")))]


def alive(word):
    """The processes of this machine whose command line holds a word (the tests' commands sleep for numbers of their own)."""
    found = []
    for pid in [x for x in os.listdir("/proc") if x.isdigit() and int(x) != os.getpid()]:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                if f"sleep\0{word}\0".encode() in f.read():
                    found.append(int(pid))
        except OSError:
            pass
    return found


def numbers(k=3):
    """Numbers of seconds no other process of the machine sleeps for."""
    base = 30000000 + (os.getpid() % 10000) * 100 + int(time.time() * 10) % 90
    return [str(base + i) for i in range(k)]


def test_the_description_is_whole_and_the_program_says_its_version():
    a = agents.load("mini")
    assert agents.check(a) == [] and agents.there(a), agents.check(a)
    assert set(a["endpoints"]) == {"openai-chat", "anthropic"} and a["images"] == "no" and a["stdin"] == "{PROMPT}", "the two interfaces; no pictures; the task text on standard input"
    assert agents.version(a) == f"mini {a['version']}", agents.version(a)
    assert agents.effort(a) == "max" and a["efforts"] == ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
    for api in a["endpoints"]:                           # what a session of it is started with: the gateway's address and a key that is none, in the environment only
        cmd, env, files = session.plan(a, api, a["endpoints"][api], "the-model", "THE TASK TEXT", "/w/t000", {}, 5, "high", 400, [0, 1], "t000", False, (), {}, "4321", "SECRET", 1e10)
        assert cmd[-7:] == [a["program"], "--api", api, "--model", "the-model", "--effort", "high"], cmd
        assert env["MINI_BASE_URL"] == "http://127.0.0.1:4321/SECRET" and env["MINI_API_KEY"] == PLACEHOLDER and not files
        assert "THE TASK TEXT" not in json.dumps([cmd, env]) and "SECRET" not in " ".join(cmd), "neither the task text nor the gateway's address is on the command line"
        assert cmd[cmd.index("--tcp-connect") + 1] == "4321" and ["--rxf", os.path.realpath(MINI)] == cmd[cmd.index("--rxf"):cmd.index("--rxf") + 2]
    with open(MINI) as f:
        code = f.read()
    imported = set(re.findall(r"^(?:import|from) (\w+)", code, re.M))
    assert imported <= set(sys.stdlib_module_names) and os.access(MINI, os.X_OK), f"one file of the standard library: {sorted(imported - set(sys.stdlib_module_names))}"


def test_the_records_become_the_timeline():
    ev = events([{"type": "init", "agent": "mini", "tools": ["shell"]}, {"type": "thinking", "thinking": "hm"}, {"type": "thinking", "thinking": " "}, {"type": "text", "text": "I begin."},
                 {"type": "tool_use", "id": "c1", "name": "shell", "input": {"command": "ls", "timeout": 5}},
                 {"type": "tool_result", "id": "c1", "output": "a\n[exit code 0, 0.0 s]", "is_error": False},
                 {"type": "tool_result", "id": "c2", "output": "[exit code 2, 0.1 s]", "is_error": True, "exit_code": 2},
                 {"type": "api_retry", "status": 429, "error": "busy", "attempt": 2, "wait": 4.0}, {"type": "notice", "note": "the conversation was cut"},
                 {"type": "result", "subtype": "success", "is_error": False, "result": "Done.", "num_turns": 9, "usage": {"total_tokens": 7}}])
    assert [e["kind"] for e in ev] == ["think", "say", "tool", "result", "result", "retry", "other", "end"], ev
    assert ev[0] == dict(kind="think", text="hm", seconds=0.0) and ev[1] == dict(kind="say", text="I begin.")
    assert ev[2]["name"] == "shell" and json.loads(ev[2]["input"]) == {"command": "ls", "timeout": 5}
    assert ev[3] == dict(kind="result", text="a\n[exit code 0, 0.0 s]", error=False) and ev[4]["error"] is True
    assert ev[5] == dict(kind="retry", status=429, error="busy", attempt=2) and "the conversation was cut" in ev[6]["record"]
    assert ev[7] == dict(kind="end", ok=True, turns=9, cost_usd=None, usage={"total_tokens": 7}, final="Done.", ended="success")
    for subtype, bad in (("time_limit", False), ("refusal", True), ("error", True)):
        assert events([{"type": "result", "subtype": subtype, "is_error": bad, "result": "x"}])[0]["ok"] is False, "only a session the model ended itself ended well"
    a = agents.load("mini")
    read = streams.parser(a["stream"], a["dir"])
    assert read("Traceback (most recent call last):\n") == [dict(kind="other", record="Traceback (most recent call last):")] and read("\n") == [] and read("[1]") == []
    long = read(json.dumps({"type": "tool_result", "output": "x" * 5000}))[0]["text"]
    assert long.startswith("x" * 2000) and long.endswith("[3000 more characters]")


def test_the_reader_of_its_own_says_what_the_generic_reader_lacks():
    """agents/mini/parse.py says why the agent has a reader of its own: what the generic reader (generic-json) does not know
    of its records. It named the number of turns too, which the generic reader takes from a closing record since."""
    spec = importlib.util.spec_from_file_location("mini_parse_under_test", os.path.join(os.path.dirname(MINI), "parse.py"))
    parse = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parse)
    text, generic = " ".join(parse.__doc__.split()), streams.parser("generic-json")
    lacks = {"no reasoning": ({"type": "thinking", "thinking": "hm"}, "think", lambda e: e["kind"] == "other"),
             "no call that was made again": ({"type": "api_retry", "status": 429, "error": "busy", "attempt": 1, "wait": 2.0}, "retry", lambda e: e["kind"] == "other"),
             "no failed command": ({"type": "tool_result", "id": "c1", "output": "[exit code 2, 0.1 s]", "is_error": True, "exit_code": 2}, "result",
                                   lambda e: e["kind"] == "result" and not e.get("error"))}
    for words, (record, kind, missed) in lacks.items():
        own, theirs = parse.events(json.dumps(record))[0], generic(json.dumps(record))[0]
        assert words in text and own["kind"] == kind and missed(theirs), (words, own, theirs)
    closing = json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "Done.", "num_turns": 9, "usage": {"total_tokens": 7}})
    assert generic(closing)[0]["turns"] == parse.events(closing)[0]["turns"] == 9 and "number of turns" not in text, text


def test_the_conversation_with_the_model_in_both_interfaces():
    d = T.scratch("mini_direct")
    text = task(d)
    for api in ("openai-chat", "anthropic"):
        wd = os.path.join(d, api)
        with model_server() as up:
            code, records, err = agent(api, "fold", text, wd, up, effort="high")
            seen = up.seen
        end = closing(records)
        assert code == 0 and (end["subtype"], end["is_error"], end["result"], end["num_turns"]) == ("success", False, "The model is in model.pdb.", 3), (api, end, err)
        assert [x["status"] for x in seen] == [200, 200, 200] and not [x["malformed"] for x in seen if x["malformed"]], (api, [(x["status"], x["malformed"]) for x in seen])
        # what the program printed, and the timeline made of it
        assert [x["type"] for x in records] == ["init", "thinking", "text", "tool_use", "tool_result", "text", "tool_use", "tool_result", "text", "result"], (api, [x["type"] for x in records])
        assert records[0]["tools"] == ["shell"] and records[0]["api"] == api and records[0]["effort"] == "high", records[0]
        assert up.url not in json.dumps(records), "the record of a session does not hold its endpoint"
        first, second = of(records, "tool_result")
        assert "variables of the agent: 0" in first["output"] and first["output"].rstrip().endswith(" s]") and "[exit code 0, " in first["output"], \
            (api, "the model's commands do not get the address of the model", first)
        assert (first["is_error"], first["exit_code"], second["is_error"]) == (False, 0, False) and "wrote model.pdb with 40 residues" in second["output"], (api, first, second)
        assert json.loads(json.dumps(of(records, "tool_use")[1]["input"]))["timeout"] == 120
        with open(os.path.join(wd, "model.pdb")) as f:
            assert f.read().count("ATOM") == 4 * 40, "the made-up model's command ran in the working directory"
        ev = events(records)
        assert [e["kind"] for e in ev] == ["think", "say", "tool", "result", "say", "tool", "result", "say", "end"] and ev[-1]["ok"] and ev[-1]["turns"] == 3, (api, ev)
        # the tokens: the sum over the three calls, in the names the benchmark's price list is applied to
        u, calls = end["usage"], [tokens(x["body"]) for x in seen]
        assert u["calls"] == 3 and u["input_tokens"] == sum(calls) and u["cached"] == sum(calls) - 3 * 107 and u["input"] == 3 * 107, (api, u, calls)
        assert u["output_tokens"] == 150 and u["total_tokens"] == u["input_tokens"] + 150 and u["cache_write"] == (300 if api == "anthropic" else 0), (api, u)
        assert u["reasoning_tokens"] == (20 if api == "anthropic" else 60), (api, u)
        # what the endpoint was sent
        b = [x["body"] for x in seen]
        assert all("stream" not in x and x["model"] == "fold" for x in b)
        if api == "openai-chat":
            assert all(x["headers"]["authorization"] == "Bearer " + KEY for x in seen)
            assert all(x["reasoning_effort"] == "high" and [t["function"]["name"] for t in x["tools"]] == ["shell"] and "max_tokens" not in x for x in b), b[0].keys()
            assert [m["role"] for m in b[2]["messages"]] == ["system", "user", "assistant", "tool", "assistant", "tool"]
            assert b[2]["messages"][1]["content"] == text and b[2]["messages"][3]["content"] == first["output"], "the task text as it came; a command's output as the record has it"
            assert b[2]["messages"][2]["reasoning_content"] == "A look at the directory first.", "an answer goes back as it came"
        else:
            assert all(x["headers"]["x-api-key"] == KEY and x["headers"]["anthropic-version"] == "2023-06-01" for x in seen)
            assert all(x["thinking"] == {"type": "adaptive", "display": "summarized"} and x["output_config"] == {"effort": "high"} and x["max_tokens"] == 32000 for x in b)
            assert all([t["name"] for t in x["tools"]] == ["shell"] and isinstance(x["system"], str) for x in b)
            assert b[2]["messages"][0]["content"][0]["text"] == text and b[2]["messages"][1]["content"][0]["type"] == "thinking"
            for x in b:                                  # one mark for the provider's cache, on the last block of the last message
                marks = [(i, j) for i, m in enumerate(x["messages"]) for j, blk in enumerate(m["content"]) if "cache_control" in blk]
                assert marks == [(len(x["messages"]) - 1, len(x["messages"][-1]["content"]) - 1)], marks
            assert b[2]["messages"][2]["content"][0] == {"type": "tool_result", "tool_use_id": b[2]["messages"][1]["content"][-1]["id"], "content": first["output"]}
        assert "no web" in (b[0]["messages"][0]["content"] if api == "openai-chat" else b[0]["system"]), "the program's own words to the model say what the tool is"
    # started as a program of its own, as a session starts it
    with model_server() as up:
        r = subprocess.run([MINI, "--api", "openai-chat", "--model", "fold"], cwd=T.scratch("mini_direct_program"), input=text, capture_output=True, text=True, timeout=120,
                           env=dict({k: v for k, v in os.environ.items() if not k.startswith(("MINI_", "SESSION_"))}, MINI_BASE_URL=up.url))
        assert r.returncode == 0 and json.loads(r.stdout.strip().split("\n")[-1])["subtype"] == "success", r.stdout[-500:] + r.stderr[-500:]
        assert "reasoning_effort" not in up.seen[0]["body"] and "authorization" not in up.seen[0]["headers"], "without --effort none is named; without a key none is sent"


def test_what_the_program_refuses_to_start_with():
    d = T.scratch("mini_start")
    for env, args, text, word in (({"MINI_BASE_URL": ""}, (), "a task", "MINI_BASE_URL"), ({}, (), "  \n", "task text"), ({"MINI_EXTRA_BODY": '{"tools": []}'}, (), "a task", "MINI_EXTRA_BODY"),
                                  ({"MINI_EXTRA_BODY": "[1]"}, (), "a task", "MINI_EXTRA_BODY")):
        r = subprocess.run([sys.executable, MINI, "--api", "openai-chat", "--model", "fold", *args], cwd=d, input=text, capture_output=True, text=True, timeout=60,
                           env=dict({k: v for k, v in os.environ.items() if not k.startswith("MINI_")}, **dict({"MINI_BASE_URL": "http://127.0.0.1:9"}, **env)))
        assert r.returncode not in (0, None) and word in r.stderr and not r.stdout, (word, r.returncode, r.stderr)
    with model_server() as up:                           # what one provider wants besides goes into every request
        code, records, _ = agent("openai-chat", "fold", "a task\nACDEFGHIKLMNPQRSTVWY", d, up, env={"MINI_EXTRA_BODY": '{"provider": {"order": ["made-up"]}, "seed": 7}'})
        assert code == 0 and all(x["body"]["provider"] == {"order": ["made-up"]} and x["body"]["seed"] == 7 for x in up.seen)
        assert records[0]["extra_body"] == {"provider": {"order": ["made-up"]}, "seed": 7}, "the first record holds what was added, not the names of its keys alone"


# ------------------------------------------------------------------------------------------------ through the sandbox and the gateway
@contextlib.contextmanager
def providers_of(up, directory):
    """The made-up endpoint as two providers of the benchmark, one for each interface (a local providers file, http, a key that is
    none in an environment variable), named in the environment as a run finds them."""
    path = os.path.join(directory, "providers.json")
    with open(path, "w") as f:
        json.dump({"made-up-chat": {"about": "The tests' made-up endpoint, OpenAI chat interface.", "apis": ["openai-chat"], "url": up.url, "key_env": "DFB_TEST_MINI_KEY",
                                    "auth_header": "Authorization", "auth_prefix": "Bearer "},
                   "made-up-messages": {"about": "The tests' made-up endpoint, Anthropic interface.", "apis": ["anthropic"], "url": up.url, "key_env": "DFB_TEST_MINI_KEY",
                                        "auth_header": "x-api-key", "auth_prefix": ""}}, f)
    before = {k: os.environ.get(k) for k in ("DFB_PROVIDERS", "DFB_TEST_MINI_KEY")}
    os.environ.update(DFB_PROVIDERS=path, DFB_TEST_MINI_KEY=KEY)
    try:
        yield path
    finally:
        for k, v in before.items():
            os.environ.pop(k, None) if v is None else os.environ.update({k: v})


def test_a_run_through_the_sandbox_and_the_gateway_ends_with_a_scored_model():
    T.needs_sandbox()
    if not os.path.isfile(os.path.join(C.PACKAGE, "scoring", "bin", "TMscore")):          # (the run is another process, which finds a Python with the scorer's libraries itself)
        T.skip("the scorer is not built (dfbench/scoring/build.sh)")
    d = T.scratch("mini_run")
    ds = T.dataset(d)
    with model_server() as up, providers_of(up, d):
        for provider, api, path in (("made-up-chat", "openai-chat", "/v1/chat/completions"), ("made-up-messages", "anthropic", "/v1/messages")):
            name = "mini_" + api
            r = T.dfb("run", "-a", "mini", "-m", f"{provider}/fold", "--effort", "high", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--targets", "M1", "--minutes", "2",
                      "--start-gap", "0", "--rerun", "none", "--name", name, "-o", os.path.join(d, "runs"), timeout=300)
            assert r.returncode == 0, f"dfb run ended with {r.returncode}:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
            run = T.run_dir(d, name)
            head = T.read_json(os.path.join(run, "run.json"))
            assert (head["harness"], head["harness_version"], head["provider"], head["api"], head["model"], head["effort"]) == ("mini", "mini 1.0", provider, api, "fold", "high"), head
            rows = T.read_jsonl(os.path.join(run, "units.jsonl"))
            assert len(rows) == 1 and rows[0]["model"] and rows[0]["error"] is None and rows[0]["gdt_ts"] > 20 and rows[0]["tm"] > 0 and rows[0]["ending"] == "model", rows
            assert (rows[0]["turns"], rows[0]["stop"], rows[0]["versions"]) == (3, "ended", 1), rows
            wd = os.path.join(run, "sessions", "t000")
            assert os.path.isfile(os.path.join(wd, "model.pdb")) and os.path.isfile(wd + ".scored.pdb")
            res = T.read_json(wd + ".trace/result.json")
            assert (res["ok"], res["stop"], res["final"], res["turns"], res["exit_code"], res["harness"], res["api"], res["effort"]) == \
                (True, "ended", "The model is in model.pdb.", 3, 0, "mini", api, "high"), res
            assert res["tokens"]["calls"] == 3 and res["tokens"]["total_tokens"] > 1000 and res["tokens"]["output_tokens"] == 150, res["tokens"]
            ev = T.read_jsonl(wd + ".trace/events.jsonl")
            assert [e["kind"] for e in ev] == ["think", "say", "tool", "result", "say", "tool", "result", "say", "end"], [e["kind"] for e in ev]
            assert ev[2]["name"] == "shell" and "variables of the agent: 0" in ev[3]["text"] and not ev[3]["error"] and "view" in ev[3]["text"], ev[3]
            raw = [json.loads(x["line"]) for x in T.read_jsonl(wd + ".trace/raw.jsonl")]
            assert raw[0]["type"] == "init" and raw[0]["tools"] == ["shell"] and raw[-1]["type"] == "result", "every line the program printed is a record"
            # the gateway: three calls of the session's model, answered; and the endpoint got the provider's key, not the session's placeholder
            log = [ln for ln in open(wd + ".trace/network.log").read().split("\n") if " POST " in ln]
            assert len(log) == 3 and all(f" POST {path} [fold] -> 200, " in ln for ln in log), log
            mine = [x for x in up.seen if x["api"] == api]
            assert len(mine) == 3 and all(x["status"] == 200 for x in mine)
            credentials = [x["headers"].get("authorization" if api == "openai-chat" else "x-api-key") for x in mine]
            assert credentials == [("Bearer " if api == "openai-chat" else "") + KEY] * 3 and PLACEHOLDER not in json.dumps([x["headers"] for x in mine]), credentials
            assert task_of(api, mine[0]["body"]).startswith("Predict the three-dimensional structure of the following protein chain (40 residues)."), "the task text reached the model as it is"


def test_in_the_sandbox_a_command_that_hangs_is_ended_and_the_session_ends_at_its_time():
    T.needs_sandbox()
    d = T.scratch("mini_sandbox")
    a, b, c = numbers()
    try:
        with model_server() as up, providers_of(up, d), T.core() as cpus:
            wd, t0 = os.path.join(d, "sessions", "t000"), time.time()
            res = session.run("mini", "hangs", f"the numbers {a} {b} {c}", wd, ro=dict(view=C.VIEW), minutes=1, effort="low", cpus=cpus, who="t000", search_tools=False, start_gap=0,
                              provider="made-up-messages")
            results = [e for e in T.read_jsonl(wd + ".trace/events.jsonl") if e["kind"] == "result"]
            assert res["ok"] and res["stop"] == "ended" and res["final"] == "That is all." and time.time() - t0 < 40, res
            assert results[0]["text"] == "before\n[the command did not end within 2 seconds: it was ended, with everything it had started]" and results[0]["error"], results
            assert results[1]["text"].startswith("started\n[exit code 0, ") and not results[1]["error"], results
            assert not alive(a) and not alive(b), "the command that hung and what it had started were ended by the agent, inside the sandbox"
            assert not alive(c), "the job the model left in the background ended with the session"
            # the time of a session: the agent ends by its own clock, with its closing record, and is not ended from outside three minutes later.
            # Its closing record says so, and the session is recorded as one at its time limit, like a session that was ended from outside.
            wd, t0 = os.path.join(d, "sessions", "t001"), time.time()
            res = session.run("mini", "forever", "a task", wd, ro=dict(view=C.VIEW), minutes=0.1, effort="low", cpus=cpus, who="t001", search_tools=False, start_gap=0, provider="made-up-chat")
            last = T.read_jsonl(wd + ".trace/events.jsonl")[-1]
            assert (res["stop"], res["ok"], res["exit_code"]) == ("time limit", False, 0) and 5 < time.time() - t0 < 30, (res, time.time() - t0)
            assert last["kind"] == "end" and last["ended"] == "time_limit" and res["tokens"]["calls"] == res["turns"] >= 3 and res["final"].startswith("Step "), (last, res)
    finally:
        for pid in alive(a) + alive(b) + alive(c):
            os.kill(pid, signal.SIGKILL)


# ------------------------------------------------------------------------------------------------ an endpoint that fails for a while, or for good
def test_a_busy_endpoint_is_asked_again_and_the_session_goes_on():
    d = T.scratch("mini_busy")
    text = task(d)
    for api in ("openai-chat", "anthropic"):
        with model_server() as up:
            code, records, err = agent(api, "busy", text, os.path.join(d, api), up, patch="m.time.sleep = lambda seconds: None")
            statuses = [x["status"] for x in up.seen]
        end = closing(records)
        assert code == 0 and end["subtype"] == "success" and end["num_turns"] == 3 and os.path.isfile(os.path.join(d, api, "model.pdb")), (api, end, err)
        assert statuses == [429, 503 if api == "openai-chat" else 529, None, 200, 200, 200, 200], (api, statuses)
        again = of(records, "api_retry")
        assert [(x["status"], x["attempt"]) for x in again] == [(429, 1), (statuses[1], 2), (None, 3), (429, 4)], (api, again)
        assert 1 <= again[0]["wait"] <= 3 and again[1]["wait"] == 1 and 4 <= again[2]["wait"] <= 12 and 8 <= again[3]["wait"] <= 24, \
            f"the endpoint's own word of when to come again where it names a time (`0` names none), else waits that grow: {[x['wait'] for x in again]}"
        assert "too many requests" in again[0]["error"] and "overloaded" in again[1]["error"] and "provider behind this endpoint is busy" in again[3]["error"], again
        assert [e["kind"] for e in events(records)][:4] == ["retry"] * 4 and end["usage"]["calls"] == 3


def test_an_endpoint_that_never_answers_ends_the_session_as_a_failed_connection():
    d = T.scratch("mini_dead")
    port = socket.socket()
    port.bind(("127.0.0.1", 0))                          # a port nobody listens on
    dead = port.getsockname()[1]
    port.close()
    t0 = time.time()
    code, records, _ = agent("anthropic", "fold", "a task", d, f"http://127.0.0.1:{dead}", patch="m.PATIENCE = 2; m.random.random = lambda: 0.0")
    end = closing(records)
    assert code == 1 and (end["subtype"], end["is_error"], end["num_turns"]) == ("error", True, 0) and time.time() - t0 < 30, end
    assert end["result"].startswith("Connection error: ConnectionRefusedError") and "given up after" in end["result"], end["result"]
    assert len(of(records, "api_retry")) >= 2 and all(x["status"] is None for x in of(records, "api_retry"))
    # the rule for sessions that are run again reads the closing record: a connection that failed, and no model
    from dfbench import run as R
    trace = os.path.join(d, "trace")
    os.makedirs(trace)
    with open(os.path.join(trace, "raw.jsonl"), "w") as f:
        f.writelines(json.dumps(dict(t=0.0, line=json.dumps(x, separators=(",", ":")))) + "\n" for x in records)
    assert R.ending(trace, dict(ok=False, stop="ended", final=end["result"], turns=0)) == ("infrastructure", "the connection to the model failed")
    with open(os.path.join(T.REPO, "docs", "rules.md")) as f:           # the rules page names the programs whose closing record is read for this case: this one too
        case = " ".join(f.read().split("1. **The infrastructure failed**", 1)[1].split("2. **", 1)[0].split())
    assert "for Claude Code and Gemini CLI" in case and "for `mini`" in case and "Claude Code's form" in case, case
    with model_server() as up:                           # a refusal that waiting does not change: no second call
        code, records, _ = agent("anthropic", "denied", "a task", d, up)
        assert code == 1 and closing(records)["result"] == "API Error: 401 invalid x-api-key" and len(up.seen) == 1 and not of(records, "api_retry"), closing(records)


# ------------------------------------------------------------------------------------------------ what an endpoint does not take
def test_an_effort_the_endpoint_refuses_is_replaced_by_the_nearest_it_may_know():
    d = T.scratch("mini_effort")
    text = task(d)
    asked = lambda x, api: (x["body"].get("output_config") or {}).get("effort") if api == "anthropic" else x["body"].get("reasoning_effort")
    for api in ("openai-chat", "anthropic"):
        for model, effort, sent, last in (("picky", "max", ["max", "xhigh", "high", "high", "high"], "high"), ("picky", "none", ["none", "minimal", "low", "low", "low"], "low"),
                                          ("picky", "medium", ["medium"] * 3, "medium"), ("top-is-max", "max", ["max"] * 3, "max"),
                                          ("top-is-max", "xhigh", ["xhigh", "high", "high", "high"], "high"),
                                          ("no-effort", "xhigh", ["xhigh", "high", None, None, None], None)):
            with model_server() as up:
                code, records, err = agent(api, model, text, os.path.join(d, f"{api}_{model}_{effort}"), up, effort=effort)
                assert [asked(x, api) for x in up.seen] == sent, (api, model, effort, [asked(x, api) for x in up.seen])
            end = closing(records)
            assert code == 0 and end["subtype"] == "success" and end["effort"] == last and records[0]["effort"] == effort, (api, model, effort, end, err)
            said = [x["note"] for x in of(records, "notice")]
            assert len(said) == len(sent) - 3 and all("refused the effort" in x for x in said), (api, model, effort, said)
            assert not of(records, "api_retry") and end["usage"]["calls"] == 3, "a refused parameter is no failure of the endpoint: asked again at once, and only answered calls count"


def test_an_endpoint_without_the_newer_parts_of_the_anthropic_interface():
    d = T.scratch("mini_old")
    with model_server() as up:
        code, records, err = agent("anthropic", "old", task(d), d, up, effort="max", args=["--max-tokens", 20000])
        b = [x["body"] for x in up.seen]
    end = closing(records)
    assert code == 0 and end["subtype"] == "success" and os.path.isfile(os.path.join(d, "model.pdb")), (end, err)
    assert [x["status"] for x in up.seen] == [400] * 7 + [200] * 3, [x["status"] for x in up.seen]
    assert all("thinking" not in x and "output_config" not in x and x["max_tokens"] == 8192 and "cache_control" not in json.dumps(x) for x in b[-3:]), b[-1].keys()
    said = " | ".join(x["note"] for x in of(records, "notice"))
    for word in ("summaries of the reasoning", "setting for reasoning", "keep the conversation between calls", "refused the effort max", "refused the effort xhigh", "refused the effort high",
                 "allows 8192 tokens"):
        assert word in said, (word, said)
    assert end["effort"] is None and len(of(records, "notice")) == 7


def test_a_tool_that_is_not_there_and_arguments_that_cannot_be_read():
    d = T.scratch("mini_clumsy")
    for api in ("openai-chat", "anthropic"):
        with model_server() as up:
            code, records, err = agent(api, "clumsy", "a task", os.path.join(d, api), up)
            assert [x["status"] for x in up.seen] == [200, 200, 200], "the conversation stays one the endpoint takes: every call has its answer"
        results = of(records, "tool_result")
        assert code == 0 and closing(records)["subtype"] == "success" and len(results) == 4, (api, err, results)
        assert "There is no tool `python`" in results[0]["output"] and all("could not be read" in x["output"] and "Nothing was run" in x["output"] for x in results[1:3]), results[:3]
        assert all(x["is_error"] for x in results[:3]) and results[3]["output"].startswith("now it works\n[exit code 0") and not results[3]["is_error"], results
        assert [e["error"] for e in events(records) if e["kind"] == "result"] == [True, True, True, False]


# ------------------------------------------------------------------------------------------------ a long session
def cuts_of(api, body):
    """(how many outputs of a request are replaced by a line, how many outputs it has, how many steps its task text says were removed)"""
    out = outputs(api, body)
    gone = [x.startswith("[output removed by the agent program") for x in out]
    assert gone == sorted(gone, reverse=True), f"the oldest outputs go first: {gone}"
    m = re.search(r"Its first (\d+) steps", task_of(api, body))
    return sum(gone), len(out), int(m.group(1)) if m else 0


def test_a_conversation_that_grows_too_long_is_cut_the_oldest_outputs_first():
    d = T.scratch("mini_long")
    text = task(d)
    for api in ("openai-chat", "anthropic"):
        # 1. room for some outputs: the oldest are replaced by a line, nothing else changes
        with model_server() as up:
            code, records, err = agent(api, "fills", text, os.path.join(d, api + "_outputs"), up, args=["--context-tokens", 7000])
            seen = up.seen
        end = closing(records)
        assert code == 0 and end["result"] == f"Done after {STEPS} lines." and end["num_turns"] == STEPS + 1, (api, end, err)
        assert [x["status"] for x in seen] == [200] * (STEPS + 1) and not [x["malformed"] for x in seen if x["malformed"]], (api, "no request was refused", [x["status"] for x in seen])
        cuts = [cuts_of(api, x["body"]) for x in seen]
        assert max(tokens(x["body"]) for x in seen) <= 7000 * 1.05 and end["context_cuts"] >= 2, (api, [tokens(x["body"]) for x in seen])
        assert cuts[-1][0] >= 5 and cuts[-1][1] == STEPS and cuts[-1][2] == 0 and [c[0] for c in cuts] == sorted(c[0] for c in cuts), (api, cuts)
        last = outputs(api, seen[-1]["body"])
        assert re.fullmatch(r"\[output removed by the agent program to shorten the conversation: it had 24\d\d characters\]", last[0]), last[0]
        assert all(x.startswith(f"line {k}: abcdefghij") for k, x in enumerate(last, 1) if k > STEPS - 2), "the last outputs are as the commands printed them"
        said = [x["note"] for x in of(records, "notice")]
        assert len(said) == end["context_cuts"] and all("the conversation was cut (it had reached the limit)" in x and "steps removed: 0;" in x for x in said), said
        if api == "anthropic":                           # a reasoning block does not outlive a change of what stood before it; later ones are kept until the next cut
            assert all("all reasoning blocks taken out" in x for x in said)
            kept = [reasoning_in(x["body"]) for x in seen]
            assert max(kept) >= 2 and 0 in kept[3:] and kept != sorted(kept), kept
        # 2. no room for the lines either: the oldest steps go whole, and the task text says how many
        with model_server() as up:
            code, records, err = agent(api, "fills", text, os.path.join(d, api + "_steps"), up, env={"MINI_CONTEXT_TOKENS": "4000"})
            seen = up.seen
        end = closing(records)
        assert code == 0 and end["result"] == f"Done after {STEPS} lines." and [x["status"] for x in seen] == [200] * (STEPS + 1), (api, end, [x["status"] for x in seen], err)
        assert not [x["malformed"] for x in seen if x["malformed"]], "a conversation without its first steps is still one the endpoint takes"
        cuts = [cuts_of(api, x["body"]) for x in seen]
        assert cuts[-1][2] >= 4 and cuts[-1][1] == STEPS - cuts[-1][2] and [c[2] for c in cuts] == sorted(c[2] for c in cuts), (api, cuts)
        first = task_of(api, seen[-1]["body"])
        assert first.startswith(text) and "[Note of the agent program: this session is long." in first and f"I print line {STEPS}." in json.dumps(seen[-1]["body"]["messages"]), first[-300:]
        assert max(tokens(x["body"]) for x in seen) <= 4000 * 1.05 and any(re.search(r"steps removed: [1-9]", x["note"]) for x in of(records, "notice")), [x["note"] for x in of(records, "notice")]


def test_a_model_with_a_smaller_context_than_the_limit_is_found_out():
    d = T.scratch("mini_small")
    text = task(d)
    for api in ("openai-chat", "anthropic"):
        with model_server() as up:
            code, records, err = agent(api, "small", text, os.path.join(d, api), up)
            seen = up.seen
        end = closing(records)
        assert code == 0 and end["result"] == f"Done after {STEPS} lines.", (api, end, err)
        refused = [x for x in seen if x["status"] == 400]
        assert 1 <= len(refused) <= 3 and not [x["malformed"] for x in seen if x["malformed"]] and len(seen) == STEPS + 1 + len(refused), (api, [x["status"] for x in seen])
        assert all(tokens(x["body"]) <= SMALL for x in seen if x["status"] == 200)
        said = [x["note"] for x in of(records, "notice")]
        assert "the endpoint says it is too long" in said[0] and re.search(r"the limit is (\d+)$", said[0]) and int(re.search(r"the limit is (\d+)$", said[0]).group(1)) < SMALL, said
        assert not of(records, "api_retry") and end["usage"]["calls"] == STEPS + 1, "a conversation that is too long is no failure of the endpoint"
    with model_server() as up:                           # the same, said in an answer that breaks off (the newer Claude models): the answer is dropped, the conversation cut
        code, records, err = agent("anthropic", "brim", text, os.path.join(d, "brim"), up)
        full = [x for x in up.seen if tokens(x["body"]) > SMALL]
    end = closing(records)
    assert code == 0 and end["result"] == f"Done after {STEPS} lines." and 1 <= len(full) <= 3 and "Half an ans" not in json.dumps(up.seen[-1]["body"]["messages"]), (end, len(full), err)
    assert "the model's context was full" in of(records, "notice")[0]["note"] and end["context_cuts"] >= len(full), of(records, "notice")


def reasoning_in(body):
    """How many reasoning blocks a request of the Anthropic interface holds."""
    return sum(1 for m in body["messages"] if m["role"] == "assistant" for b in m["content"] if b["type"] == "thinking")


def test_the_oldest_reasoning_goes_before_any_output_and_all_of_it_with_the_first_output():
    """The newer Claude models take a conversation without its oldest reasoning blocks, and none with a reasoning block after
    anything else that has changed (tried with claude-fable-5-2; the made-up endpoint refuses the same)."""
    d = T.scratch("mini_reasoning")
    text = task(d)
    with model_server() as up:                           # a model that reasons at length and prints little: the reasoning of the oldest answers makes the room
        code, records, err = agent("anthropic", "ponders", text, os.path.join(d, "ponders"), up, args=["--context-tokens", 6000])
        seen = up.seen
    end = closing(records)
    assert code == 0 and end["result"] == f"Done after {STEPS} lines." and [x["status"] for x in seen] == [200] * (STEPS + 1), (end, [x["status"] for x in seen], err)
    said, kept = [x["note"] for x in of(records, "notice")], [reasoning_in(x["body"]) for x in seen]
    assert len(said) >= 2 and all("the reasoning blocks of the oldest answers taken out" in x and "outputs replaced" not in x for x in said), said
    assert all(cuts_of("anthropic", x["body"])[0] == 0 and cuts_of("anthropic", x["body"])[2] == 0 for x in seen), "no output and no step went"
    assert kept != sorted(kept) and min(kept[2:]) >= 1 and max(tokens(x["body"]) for x in seen) <= 6000 * 1.05, (kept, "the later reasoning stays, and the endpoint takes it")
    oldest = [next((i for i, m in enumerate(x["body"]["messages"]) if m["role"] == "assistant" and m["content"][0]["type"] == "thinking"), None) for x in seen[2:]]
    assert all(i is not None for i in oldest) and oldest == sorted(oldest) and oldest[-1] > oldest[0], f"what is left of the reasoning is the newest: {oldest}"
    with model_server() as up:
        # Should an endpoint refuse reasoning blocks all the same, its words are understood. Here the program's cut is made to
        # leave them in: the made-up endpoint refuses the request as a real one does, and the program takes them out on its word.
        code, records, err = agent("anthropic", "fills", text, os.path.join(d, "refused"), up, args=["--context-tokens", 7000], patch="real = m.Anthropic.forget_reasoning; "
                                   "m.Anthropic.forget_reasoning = lambda self, messages, room=None: 0 if sys._getframe(1).f_code.co_name == 'cut' else real(self, messages, room)")
        statuses = [x["status"] for x in up.seen]
    end = closing(records)
    assert code == 0 and end["result"] == f"Done after {STEPS} lines." and 400 in statuses and not [x["malformed"] for x in up.seen if x["malformed"]], (end, statuses, err)
    assert any("refused the reasoning blocks of earlier answers" in x["note"] for x in of(records, "notice")), [x["note"] for x in of(records, "notice")]
    assert statuses.count(200) == STEPS + 1 and all(reasoning_in(x["body"]) == 0 for a, x in zip(up.seen, up.seen[1:]) if a["status"] == 400)


# ------------------------------------------------------------------------------------------------ commands
def test_a_command_that_hangs_is_ended_with_everything_it_started():
    d = T.scratch("mini_hang")
    a, b, c = numbers()
    try:
        for api in ("openai-chat", "anthropic"):
            with model_server() as up:
                t0 = time.time()
                code, records, err = agent(api, "hangs", f"the numbers {a} {b} {c}", os.path.join(d, api), up)
                took = time.time() - t0
            first, second = of(records, "tool_result")
            assert code == 0 and closing(records)["subtype"] == "success" and took < 20, (api, took, err)
            assert first["output"] == "before\n[the command did not end within 2 seconds: it was ended, with everything it had started]", first
            assert (first["is_error"], first["exit_code"], first["ended"]) == (True, None, "limit") and 2 <= first["seconds"] < 6, first
            assert not alive(a) and not alive(b), "the command and the process it had started in its group are gone"
            # a process left in the background on purpose: the command is over when its shell is, and the process goes on
            assert second["output"].startswith("started\n[exit code 0, ") and second["seconds"] < 2 and not second["is_error"], second
            assert len(alive(c)) == 1, "the job in the background is still there (a session's examiner ends it with the session)"
            for pid in alive(c):
                os.kill(pid, signal.SIGKILL)
            assert events(records)[2]["error"] is True
    finally:
        for pid in alive(a) + alive(b) + alive(c):
            os.kill(pid, signal.SIGKILL)


def test_ended_from_outside_the_program_takes_its_command_with_it():
    d = T.scratch("mini_ended")
    (n,) = numbers(1)
    with model_server() as up:
        env = dict({k: v for k, v in os.environ.items() if not k.startswith(("MINI_", "SESSION_"))}, MINI_BASE_URL=up.url)
        p = subprocess.Popen([sys.executable, MINI, "--api", "openai-chat", "--model", "forever"], cwd=d, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            p.stdin.write(f"sleep for {n}")
            p.stdin.close()
            for _ in range(200):                         # until the command is under way
                if alive(n):
                    break
                time.sleep(0.05)
            assert alive(n), "the command of the made-up model was started"
            p.terminate()
            assert p.wait(timeout=20) == 143 and not alive(n), "the program ended, and the command with it (commands run in a process group of their own)"
        finally:
            p.kill()
            p.stdout.close(), p.stderr.close()
            for pid in alive(n):
                os.kill(pid, signal.SIGKILL)


def test_output_is_cut_to_a_length_and_the_cut_is_stated():
    d = T.scratch("mini_loud")
    for api in ("openai-chat", "anthropic"):
        with model_server() as up:
            code, records, err = agent(api, "loud", "a task", os.path.join(d, api), up)
            got = outputs(api, up.seen[-1]["body"])
        assert code == 0 and closing(records)["subtype"] == "success", (api, err)
        assert got == [x["output"] for x in of(records, "tool_result")], "the model gets what the record holds"
        big, huge, nothing, failed, killed, too_long = got
        assert big.startswith("A" * 10000 + "\n[... 70001 characters of the output are left out here: send long output to a file and read the parts you need ...]\n" + "Z" * 100), big[9990:10200]
        assert big.endswith("Z\n[exit code 0, " + big.rsplit(", ", 1)[1]) and 30100 < len(big) < 30300, len(big)
        assert huge.startswith("0000000 xxx") and re.search(r"\n\[\.\.\. about 19\d{5} bytes of the output are left out here", huge), huge[9990:10200]
        assert "\n0001999 xxx" in huge[-1100:] and 30100 < len(huge) < 30300, len(huge)
        assert re.fullmatch(r"\[exit code 0, \d+\.\d s\]", nothing), nothing
        assert re.fullmatch(r"to the error stream\n\[exit code 3, \d+\.\d s\]", failed) and of(records, "tool_result")[3]["is_error"], failed
        assert re.fullmatch(r"then\n\[the command was ended by signal 9 after \d+\.\d s\]", killed) and of(records, "tool_result")[4]["exit_code"] == -9, killed
        assert too_long.startswith("The command could not be started (") and "write a long file in several parts" in too_long and of(records, "tool_result")[5]["is_error"], too_long[:200]


# ------------------------------------------------------------------------------------------------ how a session ends
def test_the_time_of_the_session_ends_the_loop():
    d = T.scratch("mini_time")
    for api in ("openai-chat", "anthropic"):
        with model_server() as up:
            t0 = time.time()
            code, records, err = agent(api, "forever", "a task", os.path.join(d, api), up, env={"SESSION_ENDS_AT": str(t0 + 4), "SESSION_MINUTES": "0.07"})
            took = time.time() - t0
        end = closing(records)
        assert code == 0 and (end["subtype"], end["is_error"]) == ("time_limit", False) and 3.5 < took < 9, (api, took, end, err)
        assert end["num_turns"] >= 3 and end["usage"]["calls"] == end["num_turns"] and end["usage"]["total_tokens"] > 0 and end["result"] == f"Step {end['num_turns']}.", end
        assert events(records)[-1]["ok"] is False and events(records)[-1]["ended"] == "time_limit", \
            "a session that ran out of time has its closing record, with the tokens, and did not end by itself"
    (n,) = numbers(1)                                    # a command under way when the time is over is ended with it; --minutes says the time where no session does
    with model_server() as up:
        t0 = time.time()
        code, records, err = agent("anthropic", "forever", f"sleep for {n}", os.path.join(d, "command"), up, args=["--minutes", 0.05])
        took = time.time() - t0
    result, end = of(records, "tool_result")[-1], closing(records)
    assert code == 0 and end["subtype"] == "time_limit" and 2.5 < took < 9 and not alive(n), (took, end, err)
    assert result["output"] == "[the time of the session is over: the command was ended]" and (result["ended"], result["is_error"]) == ("session", True), result


def test_a_safeguard_of_the_provider_ends_the_session_and_says_so():
    d = T.scratch("mini_refused")
    from dfbench import run as R
    for api, why in (("anthropic", "stop_reason refusal, category bio: made-up words of a safeguard"), ("openai-chat", "finish_reason content_filter")):
        with model_server() as up:
            code, records, err = agent(api, "refused", "a task", os.path.join(d, api), up)
            assert len(up.seen) == 2, "a refusal is not asked again: a provider's safeguard is not worked around"
        end = closing(records)
        assert code == 1 and (end["subtype"], end["is_error"], end["num_turns"]) == ("refusal", True, 2), (api, end, err)
        assert end["result"] == f"The provider's safeguards flagged this conversation and ended the model's answer ({why}).", end["result"]
        trace = os.path.join(d, api + "_trace")          # the rule for second attempts takes it for what it is
        os.makedirs(trace)
        with open(os.path.join(trace, "raw.jsonl"), "w") as f:
            f.writelines(json.dumps(dict(t=0.0, line=json.dumps(x, separators=(",", ":")))) + "\n" for x in records)
        assert R.ending(trace, dict(ok=False, stop="ended", final=end["result"], turns=2))[0] == "safeguard"


def test_an_answer_cut_off_at_the_output_limit_is_dropped_and_the_model_is_told():
    d = T.scratch("mini_cut_off")
    text = task(d)
    for api in ("openai-chat", "anthropic"):
        with model_server() as up:
            code, records, err = agent(api, "cut-off", text, os.path.join(d, api), up)
            second = up.seen[1]["body"]
        end = closing(records)
        assert code == 0 and end["subtype"] == "success" and end["num_turns"] == 4 and not os.path.exists(os.path.join(d, api, "fold.py")), (api, end, "half a command is not run", err)
        assert [x["status"] for x in up.seen] == [200] * 4 and len(of(records, "tool_use")) == 2 and "it was dropped, and the model was told" in of(records, "notice")[0]["note"]
        told = second["messages"][-1]["content"] if api == "openai-chat" else second["messages"][-1]["content"][-1]["text"]
        assert "your last message was cut off at the limit of the model's output" in told and "I write a long program." not in json.dumps(second["messages"]), told
        with model_server() as up:                       # again and again: the session is given up, it does not go on paying for answers that are dropped
            code, records, err = agent(api, "always-cut-off", text, os.path.join(d, api + "_always"), up)
            assert len(up.seen) == 3
            if api == "anthropic":                       # reasoning counts against the limit of an answer: each answer after a cut may be twice as long
                assert [x["body"]["max_tokens"] for x in up.seen] == [32000, 64000, 128000]
        end = closing(records)
        assert code == 1 and end["subtype"] == "error" and "cut off at the limit of its output 3 times in a row" in end["result"], (api, end)


if __name__ == "__main__":
    T.main(globals())
