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
"""mini: the benchmark's own minimal agent, for any model behind an OpenAI-compatible or an Anthropic-compatible endpoint.

    mini.py --api {openai-chat|anthropic} --model MODEL [--effort LEVEL] < TASK_TEXT          (README.md beside this file)

One file, standard library only: it runs inside a session's sandbox with the session's Python. A plain loop: the task
text and the conversation so far go to the model; the model has ONE tool, `shell`, a command run with /bin/bash in the
working directory; what the command printed goes back; and so on until the model answers without a tool call (the task
text says the session ends then) or the session's time is over (SESSION_ENDS_AT). No web tool, no sub-agents, no memory,
no pictures: the model has the text its commands print.

Where the model is: MINI_BASE_URL (what stands before /v1/chat/completions or /v1/messages: in a session the session's
gateway) and MINI_API_KEY (in a session a placeholder: the gateway holds the credentials). The commands of the model get
the environment of the session without these. MINI_EXTRA_BODY: a JSON object added to every request, for what one
provider wants besides; it adds, it replaces nothing the program sets itself, and it is written whole into the first
record. MINI_CONTEXT_TOKENS, MINI_MAX_TOKENS: as --context-tokens and --max-tokens.

It prints one JSON record per line (parse.py beside this file makes the benchmark's timeline of them):
    {"type":"init", ...}                                                     what the model is offered, the settings in use
    {"type":"thinking","thinking"}                                           reasoning of the model, where the endpoint shows it
    {"type":"text","text"}                                                   what the model said
    {"type":"tool_use","id","name","input"}                                  a command it asked for
    {"type":"tool_result","id","output","is_error","exit_code","seconds"}    what it got back, as it got it
    {"type":"api_retry","status","error","attempt","wait"}                   a call that failed and is made again
    {"type":"notice","note"}                                                 what the program did by itself: a parameter the endpoint refused, a cut of the conversation
    {"type":"result","subtype","is_error","result","num_turns","usage",...}  the closing record; subtype: success | time_limit | stopped | refusal | error
"""
import argparse
import errno
import http.client
import json
import math
import os
import random
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse

VERSION = "1.0"
COMMAND_SECONDS, COMMAND_SECONDS_MOST = 600, 1800    # the time limit of a command: when the model names none, and the most it may name
OUTPUT, HEAD, TAIL = 30000, 10000, 20000             # characters of a command's output the model gets: all up to OUTPUT, else the first HEAD and the last TAIL
CONTEXT_TOKENS = 200000                              # the conversation is cut when it is longer than this ...
CUT_TO = 0.7                                         # ... to this share of it, so that cuts are rare: each one costs the provider's cache of the conversation
KEEP_STEPS = 2                                       # the last steps are never cut: the model has not yet answered to what they showed
MAX_TOKENS, MAX_TOKENS_MOST = 32000, 128000          # of one answer, for the Anthropic interface, which wants a number (reasoning counts): at first, and
                                                     # at most, after answers were cut off at it (an endpoint that allows less says so, and is heard)
CALL_SECONDS = 1800                                  # the longest one call may take: an answer that is not streamed begins when it is complete
PATIENCE = 1800                                      # seconds of failed calls in a row after which the session is given up
CUTS_IN_A_ROW = 3                                    # answers cut off at the output limit, one after the other, after which the session is given up
BUSY = (408, 409, 425, 429)                          # statuses that pass with time, like every 5xx
STEP_TO = {"max": "xhigh", "xhigh": "high", "none": "minimal", "minimal": "low"}      # the level asked for when an endpoint refuses one: the nearest it may know
GONE = "[output removed"
# What an endpoint says when a conversation is longer than the model's context (OpenAI, Anthropic, Gemini, vLLM, llama.cpp, Mistral, OpenRouter).
TOO_LONG = re.compile(r"context.?(length|window|size)|maximum context|prompt is too long|input is too long|too many tokens|input token count|reduce the length")

# What the agent itself says to the model: how its tool behaves, and nothing of the task.
SYSTEM = (
    "You work by yourself in a Linux shell. Your one tool, `shell`, runs a command and returns what it printed. There is nothing else: no web, no other program to ask, "
    "nobody who answers. A message without a tool call ends the session at once, so send one only when everything is finished.\n"
    "\n"
    "How the tool behaves:\n"
    "- Every call starts a new /bin/bash in the working directory. Variables and `cd` do not carry over to the next call; files do.\n"
    "- There is no terminal: a program that waits for input gets none.\n"
    "- A command is ended after `timeout` seconds (600 if you name none, 1800 at most). Start longer work in the background, "
    "for example `nohup python3 job.py > job.log 2>&1 &`, and read its log in later calls.\n"
    "- Output of more than 30000 characters is cut in the middle. Send long output to a file and read the parts you need.\n"
    "- Pictures cannot be shown to you: you have the text that programs print.\n"
    "- In a long session the oldest outputs, and after them the oldest steps, are removed from this conversation to make room. Keep what you will need again in files.")
TOOL = "Run a command with /bin/bash in the working directory. Returns what it printed (standard output and standard error together), its exit code and the seconds it took."
SCHEMA = {"type": "object",
          "properties": {"command": {"type": "string", "description": "The command, as it would be typed into bash. It may have several lines."},
                         "timeout": {"type": "integer", "description": "Seconds after which the command is ended. 600 if left out, 1800 at most."}},
          "required": ["command"]}
OVERHEAD = len(SYSTEM) + len(TOOL) + len(json.dumps(SCHEMA))      # characters of every request besides the conversation


def emit(**record):
    """One record of what happens, on one line (compact, ASCII: the benchmark looks for `"type":"result"` in what was printed)."""
    print(json.dumps(record, separators=(",", ":")), flush=True)


def note(text):
    emit(type="notice", note=text)
    return True


class End(Exception):
    """The session is over: the subtype of the closing record, and its words."""

    def __init__(self, subtype, words=""):
        super().__init__(words)
        self.subtype, self.words = subtype, words


# ------------------------------------------------------------------------------------------------ the two interfaces
class OpenAIChat:
    """OpenAI chat completions: POST {base}/v1/chat/completions. The conversation is kept as the endpoint gave it: an answer
    goes back word for word, with whatever the provider put into it besides (signatures of its reasoning, for one)."""
    path = "/v1/chat/completions"
    own = ("model", "messages", "tools", "reasoning_effort")           # the parts of a request that are this program's to set: MINI_EXTRA_BODY may not hold them

    def headers(self, key):
        return {"Authorization": "Bearer " + key} if key else {}

    def start(self, text):
        return {"role": "user", "content": text}

    def body(self, s):
        body = {"model": s.model, "messages": [{"role": "system", "content": SYSTEM}] + s.messages,
                "tools": [{"type": "function", "function": {"name": "shell", "description": TOOL, "parameters": SCHEMA}}]}
        if s.effort:
            body["reasoning_effort"] = s.effort
        return body

    def read(self, a):
        choice = a["choices"][0] if isinstance(a.get("choices"), list) and a["choices"] and isinstance(a["choices"][0], dict) else {}
        m = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        parts = [("thinking", m[k]) for k in ("reasoning_content", "reasoning") if isinstance(m.get(k), str) and m[k].strip()][:1]
        if isinstance(m.get("content"), str) and m["content"].strip():
            parts.append(("text", m["content"]))
        for c in m.get("tool_calls") if isinstance(m.get("tool_calls"), list) else []:
            f = c.get("function") if isinstance(c, dict) and isinstance(c.get("function"), dict) else {}
            args = f.get("arguments")
            if isinstance(args, str):                                    # the arguments come as JSON in a string; what is no JSON stays a string, and the model is told
                try:
                    args = json.loads(args) if args.strip() else {}
                except ValueError:
                    pass
            parts.append(("call", (c.get("id") if isinstance(c, dict) else None, f.get("name"), args)))
        u = a.get("usage") if isinstance(a.get("usage"), dict) else {}
        details = lambda k: u.get(k) if isinstance(u.get(k), dict) else {}
        n = lambda v: int(v) if isinstance(v, (int, float)) else 0
        prompt = n(u.get("prompt_tokens"))
        cached = n(details("prompt_tokens_details").get("cached_tokens") or u.get("prompt_cache_hit_tokens"))
        # Some endpoints count the reasoning within completion_tokens (OpenAI), some beside it (seen with Gemini on Vertex AI:
        # total = prompt + completion + reasoning). What the answer cost is the larger of the two readings.
        output = max(n(u.get("completion_tokens")), n(u.get("total_tokens")) - prompt)
        finish = choice.get("finish_reason")
        return dict(message=dict(m, role="assistant"), parts=parts, stop={"length": "length", "content_filter": "refusal"}.get(finish, "end"), reason=finish,
                    why=f"finish_reason {finish}",
                    tokens=dict(prompt=prompt, cached=cached, written=0, output=output, reasoning=n(details("completion_tokens_details").get("reasoning_tokens"))))

    def whole(self, a):
        return isinstance(a.get("choices"), list) and bool(a["choices"])

    def results(self, done):
        return [{"role": "tool", "tool_call_id": cid, "content": text} for cid, text, _ in done]

    def tell(self, messages, text):
        messages.append({"role": "user", "content": text})

    def outputs(self, messages):
        return [(m, "content") for m in messages if m.get("role") == "tool" and isinstance(m.get("content"), str)]

    def forget_reasoning(self, messages, room=None):
        return 0


class Anthropic:
    """The Anthropic Messages interface: POST {base}/v1/messages. An answer goes back block for block, its reasoning blocks
    with their signatures. Three parts of a request are left out from the moment an endpoint refuses them (adapt())."""
    path = "/v1/messages"
    own = ("model", "messages", "tools", "system", "max_tokens", "thinking", "output_config")

    def __init__(self):
        self.thinking, self.display, self.cache = True, True, True

    def headers(self, key):
        # 2023-06-01 is what every endpoint with this interface takes. (Vertex AI behind the benchmark's gateway refuses a
        # newer value in the header: the gateway's request names the version in its body.)
        return {"anthropic-version": "2023-06-01", **({"x-api-key": key} if key else {})}

    def start(self, text):
        return {"role": "user", "content": [{"type": "text", "text": text}]}

    def body(self, s):
        messages = s.messages
        if self.cache:                                                   # the provider keeps the conversation up to the marked block and reads it from there
            last = dict(messages[-1], content=list(messages[-1]["content"]))      # in the next call: without it every call pays the whole conversation in full
            last["content"][-1] = dict(last["content"][-1], cache_control={"type": "ephemeral"})
            messages = messages[:-1] + [last]
        body = {"model": s.model, "max_tokens": s.max_tokens, "system": SYSTEM, "tools": [{"name": "shell", "description": TOOL, "input_schema": SCHEMA}],
                "messages": messages}
        if self.thinking:
            body["thinking"] = {"type": "adaptive", "display": "summarized"} if self.display else {"type": "adaptive"}
        if s.effort:
            body["output_config"] = {"effort": s.effort}
        return body

    def read(self, a):
        blocks = [b for b in a["content"] if isinstance(b, dict)] if isinstance(a.get("content"), list) else []
        parts = []
        for b in blocks:
            if b.get("type") == "thinking" and str(b.get("thinking") or "").strip():
                parts.append(("thinking", b["thinking"]))
            elif b.get("type") == "text" and str(b.get("text") or "").strip():
                parts.append(("text", b["text"]))
            elif b.get("type") == "tool_use":
                parts.append(("call", (b.get("id"), b.get("name"), b.get("input"))))
        u = a.get("usage") if isinstance(a.get("usage"), dict) else {}
        n = lambda v: int(v) if isinstance(v, (int, float)) else 0
        fresh, written, cached = n(u.get("input_tokens")), n(u.get("cache_creation_input_tokens")), n(u.get("cache_read_input_tokens"))
        reason, d = a.get("stop_reason"), a.get("stop_details") if isinstance(a.get("stop_details"), dict) else {}
        why = f"stop_reason {reason}" + (f", category {d['category']}" if d.get("category") else "") + (f": {d['explanation']}" if d.get("explanation") else "")
        return dict(message={"role": "assistant", "content": blocks}, parts=parts, reason=reason, why=why,
                    stop={"max_tokens": "length", "model_context_window_exceeded": "context", "refusal": "refusal"}.get(reason, "end"),
                    tokens=dict(prompt=fresh + written + cached, cached=cached, written=written, output=n(u.get("output_tokens")),
                                reasoning=n((u.get("output_tokens_details") if isinstance(u.get("output_tokens_details"), dict) else {}).get("thinking_tokens"))))

    def whole(self, a):
        return isinstance(a.get("content"), list)

    def results(self, done):
        return [{"role": "user",
                 "content": [dict({"type": "tool_result", "tool_use_id": cid, "content": text}, **({"is_error": True} if bad else {})) for cid, text, bad in done]}]

    def tell(self, messages, text):
        messages[-1]["content"].append({"type": "text", "text": text})          # into the last message, whose role is `user`: not every endpoint takes two such in a row

    def outputs(self, messages):
        return [(b, "content") for m in messages if m.get("role") == "user" for b in m["content"] if b.get("type") == "tool_result" and isinstance(b.get("content"), str)]

    def forget_reasoning(self, messages, room=None):
        """Take reasoning blocks out of the conversation, the oldest first: all of them, or as many as free `room` characters.
        -> the characters freed. A reasoning block of the newer Claude models is bound to all that stood before it and to
        the reasoning block before it. So the oldest ones may go while the later ones stay; but once anything else has
        changed, the endpoint refuses the whole request for every reasoning block after the change, and all of them must
        go (seen with claude-fable-5-2: "Invalid `signature` in `thinking` block. The block is bound to a different
        conversation"; without the blocks the same conversation is taken, in the middle of a step too)."""
        freed = 0
        for m in messages:
            if room is not None and freed >= room:
                break
            if m.get("role") == "assistant":
                kept = [b for b in m["content"] if b.get("type") not in ("thinking", "redacted_thinking")]
                if kept and len(kept) < len(m["content"]):
                    freed += size(m["content"]) - size(kept)
                    m["content"] = kept
        return freed


APIS = {"openai-chat": OpenAIChat, "anthropic": Anthropic}


# ------------------------------------------------------------------------------------------------ a command
def end_with_its_group(p):
    """End a command and everything it started in its process group: asked first; what is left of the group two seconds
    later is killed. The two seconds are the group's, not the shell's: a shell that still has something to do after a
    job (`python job.py; echo done`, a pipe, `job & wait`) dies of the request at once, and a job that writes its state
    when asked would be killed a millisecond later if the shell's end were what is waited for."""
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except OSError:
        pass
    until = time.time() + 2
    while time.time() < until:
        p.poll()                                                         # (a shell that has ended is taken off the group by this: else it would count as alive)
        try:
            os.killpg(p.pid, 0)
        except OSError:                                                  # nobody is left in the group
            break
        time.sleep(0.02)
    else:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def printed(back):
    """What a command printed, as the model gets it: all of it up to OUTPUT characters, else its beginning and its end."""
    length = os.fstat(back.fileno()).st_size
    if length <= 4 * OUTPUT:                                             # (a character has at most four bytes)
        text = back.read().decode(errors="replace")
        if len(text) <= OUTPUT:
            return text
        head, tail, left_out = text[:HEAD], text[-TAIL:], f"{len(text) - HEAD - TAIL} characters"
    else:                                                                # too much to read whole: megabytes of a program's log
        head = back.read(4 * HEAD).decode(errors="replace")[:HEAD]
        back.seek(length - 4 * TAIL)
        tail = back.read().decode(errors="replace")[-TAIL:]
        left_out = f"about {length - len(head.encode()) - len(tail.encode())} bytes"
    return f"{head}\n[... {left_out} of the output are left out here: send long output to a file and read the parts you need ...]\n{tail}"


def run(command, seconds, ends_at, env):
    """One command, with a time limit. -> (what the model gets back, whether it failed, what the record says besides)."""
    # The output goes to a file, not a pipe. A process the command leaves in the background keeps the output open: a
    # pipe would have to be read until that process ends too. With a file the command is over when its shell is.
    out = back = None
    began = time.time()
    try:
        os.makedirs(tempfile.gettempdir(), exist_ok=True)               # a command before this one may have removed the directory of temporary files (`rm -rf "$TMPDIR"`)
        fd, path = tempfile.mkstemp(prefix="mini_output_")
        os.close(fd)
        try:
            out, back = open(path, "ab"), open(path, "rb")
        finally:
            os.unlink(path)
        p = subprocess.Popen(["/bin/bash", "-c", command], stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    except (OSError, ValueError) as ex:                                  # nothing was run. The model is told why and the session goes on: what a model writes into
        if back:                                                         # a command must not end the session as a fault of this program would
            back.close()
        if getattr(ex, "errno", None) == errno.E2BIG:                    # a command of more than 128 kB cannot be given to a program as one argument
            hint = "A command may have about 100000 characters at most: write a long file in several parts."
        elif isinstance(ex, ValueError):                                 # (Python's refusal of a NUL character, or of half a character, in an argument)
            hint = "A command cannot hold a NUL character, nor half of a character that is written as a pair (a lone surrogate). Nothing was run."
        else:
            hint = "Nothing was run."
        return f"The command could not be started ({ex}). {hint}", True, dict(exit_code=None, seconds=0.0)
    finally:
        if out:
            out.close()
    ended = ""
    try:
        p.wait(timeout=max(0.0, min(began + seconds, ends_at) - time.time()))
    except subprocess.TimeoutExpired:
        ended = "session" if time.time() >= ends_at else "limit"
    finally:
        if p.poll() is None:
            end_with_its_group(p)
    took = round(time.time() - began, 1)
    text = printed(back).rstrip("\n")
    back.close()
    if ended == "limit":
        last = f"[the command did not end within {seconds:g} seconds: it was ended, with everything it had started]"
    elif ended:
        last = "[the time of the session is over: the command was ended]"
    elif p.returncode < 0:
        last = f"[the command was ended by signal {-p.returncode} after {took} s]"
    else:
        last = f"[exit code {p.returncode}, {took} s]"
    more = dict(exit_code=None if ended else p.returncode, seconds=took, **({"ended": ended} if ended else {}))
    return (text + "\n" if text else "") + last, bool(ended) or p.returncode != 0, more


def act(s, name, args):
    """One call of the model's tool. -> as run()."""
    if name != "shell":
        return f"There is no tool `{name}`. The one tool is `shell`.", True, {}
    if not isinstance(args, dict) or not isinstance(args.get("command"), str) or not args["command"].strip():
        return ("The arguments of this call could not be read. `shell` takes a JSON object with `command` (a string) and, if wanted, `timeout` (seconds). "
                "Nothing was run."), True, {}
    seconds = args.get("timeout") or COMMAND_SECONDS
    try:
        seconds = float(seconds)
    except OverflowError:                                                # a whole number too large for a float: the most, like every number above it (or the least)
        seconds = COMMAND_SECONDS_MOST if seconds > 0 else 1.0
    except (TypeError, ValueError):
        seconds = COMMAND_SECONDS
    if math.isnan(seconds):                                              # "nan" is no time: the command would be ended the moment it starts
        seconds = COMMAND_SECONDS
    return run(args["command"], min(max(seconds, 1.0), COMMAND_SECONDS_MOST), s.ends_at, s.env)


# ------------------------------------------------------------------------------------------------ the length of the conversation
def size(messages):
    return len(json.dumps(messages))


def tokens_now(s):
    """About how many tokens the next request has: its characters, by the tokens per character of the last request (the
    endpoint said how many tokens that one had)."""
    return int((size(s.messages) + OVERHEAD) * s.per_character)


def cut(s, why):
    """Make the conversation fit CUT_TO of the limit. The oldest outputs of commands are replaced, one after the other, by a
    line that says how long each was; if that is not enough the oldest steps are removed whole (the model's message, its
    commands and what they printed) and the task text gets a line that says how many. The last KEEP_STEPS steps stay as
    they are. With the Anthropic interface the reasoning blocks of the oldest answers go before any output does: the
    endpoint takes no reasoning block after a change of the conversation, so the first output that went would cost all of
    them at once (forget_reasoning()). -> whether anything was cut."""
    before = now = size(s.messages)
    target = CUT_TO * s.limit / s.per_character - OVERHEAD
    forgot = s.api.forget_reasoning(s.messages, now - target)
    now -= forgot
    steps = [i for i, m in enumerate(s.messages) if m.get("role") == "assistant"]          # a step begins with a message of the model
    old = s.messages[:steps[-KEEP_STEPS]] if len(steps) >= KEEP_STEPS else []
    outputs = removed = 0
    for holder, key in s.api.outputs(old):
        if now <= target:
            break
        text = holder[key]
        line = f"{GONE} by the agent program to shorten the conversation: it had {len(text)} characters]"
        if not text.startswith(GONE) and len(text) > len(line):
            holder[key], outputs, now = line, outputs + 1, now - len(json.dumps(text)) + len(json.dumps(line))
    while now > target and len(steps) > KEEP_STEPS:
        now -= size(s.messages[1:steps[1]])
        del s.messages[1:steps[1]]                                       # from after the task text up to the model's next message
        removed += 1
        steps = [i for i, m in enumerate(s.messages) if m.get("role") == "assistant"]
    if not (forgot or outputs or removed):
        return False
    if removed:
        s.removed += removed
        s.messages[0] = s.api.start(f"{s.task}\n\n[Note of the agent program: this session is long. Its first {s.removed} steps (your messages, your commands and what "
                                    "they printed) were removed from this conversation to make room. The files in the working directory are as you left them.]")
    if outputs or removed:
        forgot += s.api.forget_reasoning(s.messages)
    s.cuts += 1
    what = "the reasoning blocks of the oldest answers taken out"
    if outputs or removed:
        what = f"outputs replaced by a line: {outputs}; steps removed: {removed}" + ("; all reasoning blocks taken out" if forgot else "")
    return note(f"the conversation was cut ({why}): {what}; about {int((before + OVERHEAD) * s.per_character)} tokens before, {tokens_now(s)} after; the limit is {s.limit}")


# ------------------------------------------------------------------------------------------------ a call of the model
def hang_up(sock):
    """End a connection from another thread: a read that waits on it comes back at once, with nothing."""
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def post(url, headers, body, seconds):
    """One request. -> (status, headers of the answer, its text); a failure of the connection is an OSError or an HTTPException.
    `seconds` is the time of the whole call. The connection's own time limit is that of one read, and begins anew with
    every byte: an endpoint that sends white space while its model works (some do, to keep the connection open), or
    anything else without an end, would be read for as long as it sends. So the answer is read in pieces, each with the
    time that is left of the call. Its first lines (the status and the headers) are read by the library, which reads
    them as it likes: for them a timer ends the connection when the call's time is over. (An endpoint that sent them a
    byte now and then held a call for as long as it sent, past the session's time.) Where no thread can be started, the
    first lines have the time limit of each read, as before the timer."""
    u = urllib.parse.urlsplit(url)
    until = time.time() + seconds
    c = (http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection)(u.hostname, u.port, timeout=seconds)
    late = None
    try:
        c.request("POST", u.path + ("?" + u.query if u.query else ""), body=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json", "Connection": "close", **headers})
        sock = c.sock                                                    # (kept here: the connection lets go of it when the answer's first lines are read)
        sock.settimeout(max(0.001, until - time.time()))
        late = threading.Timer(max(0.001, until - time.time()), hang_up, [sock])
        late.daemon = True
        try:
            late.start()
        except RuntimeError:                                             # no thread can be started (the session's commands have used up its processes and
            late = None                                                  # threads), and the session ended with it: the call goes on with the time limit of each read
        r = c.getresponse()
        if late is not None:
            late.cancel()                                                # (from here on every read has the time that is left)
        pieces = []
        while not r.isclosed():                                          # (closed: the answer is whole, and its socket is no more)
            left = until - time.time()
            if left <= 0:
                raise TimeoutError
            sock.settimeout(left)
            piece = r.read1(65536)
            if not piece:
                break
            pieces.append(piece)
        if r.length:                                                     # the connection ended before the length the answer's first lines had named
            raise http.client.IncompleteRead(b"".join(pieces), r.length)
        return r.status, {k.lower(): v for k, v in r.getheaders()}, b"".join(pieces).decode(errors="replace")
    except TimeoutError:                                                 # (whichever read ran out of time: the wait for the first byte, or the one after the last)
        raise TimeoutError(f"no whole answer within {seconds:.0f} seconds") from None
    except (OSError, http.client.HTTPException):
        if late is not None and time.time() >= until:                    # the timer ended the connection: the library says that in words of its own
            raise TimeoutError(f"no whole answer within {seconds:.0f} seconds") from None
        raise
    finally:
        if late is not None:
            late.cancel()
        c.close()


def words_of(text):
    """What an endpoint's error says, in a line: the message of its JSON if it is JSON, else its beginning."""
    try:
        x = json.loads(text)
        x = x[0] if isinstance(x, list) and x else x
        e = x.get("error", x) if isinstance(x, dict) else x
        text = (e.get("message") or json.dumps(e)) if isinstance(e, dict) else str(e)
    except (ValueError, AttributeError):
        pass
    return " ".join(str(text).split())[:600]


def adapt(s, status, text):
    """An endpoint refused a request for what it holds: change what can be changed. -> whether the request is worth making again.
    The interfaces are spoken by many endpoints, and what one takes another refuses; the refusal names the part."""
    low = text.lower()
    if "signature" in low and "thinking" in low:
        return s.api.forget_reasoning(s.messages) and note("the endpoint refused the reasoning blocks of earlier answers: they are taken out of the conversation")
    m = re.search(r"max_tokens: \d+ > (\d+)", text)                      # "max_tokens: 500000 > 128000, which is the maximum allowed number of output tokens for ..."
    if m and int(m.group(1)) < s.max_tokens:
        s.max_tokens = int(m.group(1))
        return note(f"the endpoint allows {s.max_tokens} tokens for an answer: that is asked for from now on")
    if status == 413 or TOO_LONG.search(low):                            # the model's context is smaller than the limit in use: the limit comes down
        s.limit = int(0.8 * min(s.limit, tokens_now(s)))
        return cut(s, "the endpoint says it is too long")
    if s.effort and ("effort" in low or "output_config" in low):
        was, s.effort = s.effort, STEP_TO.get(s.effort)
        return note(f"the endpoint refused the effort {was}: " + (f"{s.effort} is asked for instead" if s.effort else "none is named from now on, the model works at its own"))
    if getattr(s.api, "cache", False) and "cache_control" in low:
        s.api.cache = False
        return note("the endpoint refused the mark that lets a provider keep the conversation between calls: it is left out")
    if getattr(s.api, "display", False) and "display" in low:
        s.api.display = False
        return note("the endpoint refused the request for summaries of the reasoning: it is left out")
    if getattr(s.api, "thinking", False) and "thinking" in low:
        s.api.thinking = False
        return note("the endpoint refused the setting for reasoning (adaptive): it is left out, the model reasons as it does by itself")
    return False


def ask(s):
    """The model's answer to the conversation as it stands, however many requests that takes. Calls that fail for a while
    (the endpoint is busy, a connection breaks, no answer comes) are made again with growing waits, for PATIENCE seconds."""
    since, tries, changes = None, 0, 0
    while True:
        left = s.ends_at - time.time()
        if left <= 0:
            raise End("time_limit")
        s.sent, began = size(s.messages) + OVERHEAD, time.time()
        try:
            status, headers, text = post(s.url, s.headers, dict(s.api.body(s), **s.extra), min(CALL_SECONDS, left + 5))
        except (OSError, http.client.HTTPException) as ex:
            status, headers, text = 0, {}, f"{type(ex).__name__}: {ex}"
        if status != 200 and time.time() >= s.ends_at:                   # the time ran out while the call was under way: that is no failure of the endpoint
            raise End("time_limit")
        if status == 200:
            try:
                answer = json.loads(text)
            except ValueError:
                answer = None
            if not isinstance(answer, dict):
                status, text = 0, "the answer is not JSON: it broke off, or something that is not the model answered"
            elif s.api.whole(answer):
                return answer
            elif answer.get("error"):                                    # some endpoints put a failure into an answer with status 200
                code = answer["error"].get("code") if isinstance(answer["error"], dict) else None
                status = code if isinstance(code, int) and code >= 400 else 500
            else:
                status, text = 0, "the answer has no message of the model in it"
        words = words_of(text)
        if status in (400, 413, 422) and changes < 20 and adapt(s, status, text):
            changes += 1
            continue
        if not (status == 0 or status in BUSY or status >= 500) or "insufficient_quota" in text or "enforced_spend_limit" in text:
            raise End("error", f"API Error: {status} {words}")
        tries, since = tries + 1, since or began                         # a call that got no answer for half an hour has used the patience up by itself
        if time.time() - since >= PATIENCE:                              # (the words are those the benchmark's rule for second attempts looks for)
            raise End("error", ("Connection error" if status == 0 else f"API Error: {status}")
                      + f": {words} (given up after {tries} tries in {(time.time() - since) / 60:.0f} minutes)")
        try:
            wait = float(headers.get("retry-after"))                     # the endpoint says when to come again
        except (TypeError, ValueError):
            wait = 0.0
        # Its word is followed where it names a time: a second at least, five minutes at most. `0`, or what is no time at
        # all, is none: an endpoint that says "at once" with every refusal would be called a thousand times a second for
        # as long as the patience lasts, each call a record of the trace.
        if 0 < wait < float("inf"):
            wait = min(300.0, max(1.0, wait))
        else:
            wait = 2 ** min(tries, 6) * (0.5 + random.random())           # 1 to 3 seconds at first, 32 to 96 from the sixth try on
        emit(type="api_retry", status=status or None, error=words[:300], attempt=tries, wait=round(wait, 1))
        time.sleep(max(0.0, min(wait, s.ends_at - time.time())))


# ------------------------------------------------------------------------------------------------ the session
class Session:
    """What the loop keeps: the interface and where the model is (api, url, headers, extra), the conversation in the interface's
    own form (messages; task: the task text; removed: the steps that were cut away), what is asked of the endpoint and may come
    down when it says so (effort, max_tokens, limit), the tokens a character has (per_character, sent), and the sums (usage,
    turns, cuts)."""


def loop(s):
    cut_off = 0
    while True:
        if time.time() >= s.ends_at:
            raise End("time_limit")
        if tokens_now(s) > s.limit:
            cut(s, "it had reached the limit")
        r = s.api.read(ask(s))
        t = r["tokens"]
        s.turns += 1
        s.reason = r["reason"]
        for k, v in (("input_tokens", t["prompt"]), ("output_tokens", t["output"]), ("total_tokens", t["prompt"] + t["output"]), ("input", t["prompt"] - t["cached"]),
                     ("cached", t["cached"]), ("cache_write", t["written"]), ("reasoning_tokens", t["reasoning"]), ("calls", 1)):
            s.usage[k] += v
        if t["prompt"] > 0:
            s.per_character = min(2.0, max(0.02, t["prompt"] / s.sent))
        if r["stop"] == "refusal":                                       # never asked again: a provider's safeguard is not worked around
            raise End("refusal", f"The provider's safeguards flagged this conversation and ended the model's answer ({r['why']}).")
        if r["stop"] == "context":
            s.limit = int(0.8 * min(s.limit, tokens_now(s)))
            if not cut(s, "the model's context was full"):
                raise End("error", "The conversation is longer than the model's context and cannot be made shorter.")
            continue
        if r["stop"] == "length":                                        # the answer is not kept: a command in it may be half a command
            cut_off += 1
            if cut_off >= CUTS_IN_A_ROW:
                raise End("error", f"The model's answers were cut off at the limit of its output {cut_off} times in a row ({r['why']}).")
            s.api.tell(s.messages, "[Note of the agent program: your last message was cut off at the limit of the model's output and was dropped whole: "
                                   "nothing of it was run. Go on in smaller steps, and write long files in several parts.]")
            s.max_tokens = min(2 * s.max_tokens, MAX_TOKENS_MOST)       # reasoning counts against the limit: a model that reasons at length gets room for it
            note(f"an answer was cut off at the output limit ({r['why']}): it was dropped, and the model was told")
            continue
        cut_off = 0
        s.messages.append(r["message"])
        done, said = [], [x for kind, x in r["parts"] if kind == "text"]
        s.said = "\n\n".join(said) or s.said                             # (before its commands are run: the program may be ended while one is under way)
        for kind, x in r["parts"]:
            if kind == "thinking":
                emit(type="thinking", thinking=x)
            elif kind == "text":
                emit(type="text", text=x)
            elif time.time() < s.ends_at:
                cid, name, args = x
                emit(type="tool_use", id=cid, name=name, input=args)
                text, bad, more = act(s, name, args)
                emit(type="tool_result", id=cid, output=text, is_error=bad, **more)
                done.append((cid, text, bad))
        if not any(kind == "call" for kind, _ in r["parts"]):
            raise End("success", "\n\n".join(said))
        s.messages += s.api.results(done)


def main():
    ap = argparse.ArgumentParser(description="The benchmark's minimal agent: one model, one tool (a shell), a plain loop. The task text comes on standard input; "
                                             "MINI_BASE_URL says where the model is.")
    ap.add_argument("--version", action="version", version="mini " + VERSION)
    ap.add_argument("--api", required=True, choices=sorted(APIS), help="the interface the endpoint speaks")
    ap.add_argument("--model", required=True, help="the model's name, as the endpoint knows it")
    ap.add_argument("--effort", default="", help="the model's reasoning effort, sent as the interface's own parameter: none, minimal, low, medium, high, xhigh, max; "
                                                 "a level the endpoint refuses is replaced by the nearest it may know (default: none is named)")
    ap.add_argument("--minutes", type=float, default=None, help="the time of the session, if SESSION_ENDS_AT does not say when it ends")
    ap.add_argument("--context-tokens", type=int, default=int(os.environ.get("MINI_CONTEXT_TOKENS") or CONTEXT_TOKENS),
                    help="the conversation is cut when it is longer than this (default: %(default)s; it comes down by itself when the endpoint says "
                         "the model's context is smaller)")
    ap.add_argument("--max-tokens", type=int, default=int(os.environ.get("MINI_MAX_TOKENS") or MAX_TOKENS),
                    help="the most one answer may have, on the Anthropic interface (default: %(default)s)")
    a = ap.parse_args()
    base = (os.environ.get("MINI_BASE_URL") or "").rstrip("/")
    if not base.startswith(("http://", "https://")):
        sys.exit("mini: MINI_BASE_URL must say where the model is: what stands before /v1/chat/completions or /v1/messages, for example https://api.example.com")
    if sys.stdin.isatty():
        sys.exit("mini: the task text is read from standard input: mini.py --api ... --model ... < task.txt")
    # What one provider wants besides is added to a request; it replaces nothing this program sets itself. With `output_config`
    # or `system` in it an endpoint was sent another effort and another text than the records of the session said.
    own = APIS[a.api].own
    try:
        extra = json.loads(os.environ.get("MINI_EXTRA_BODY") or "{}")
        if not isinstance(extra, dict):
            raise ValueError("it must be one JSON object")
        if set(own) & set(extra):
            raise ValueError(f"it holds {', '.join('`' + k + '`' for k in own if k in extra)}; with --api {a.api} the program sets {', '.join('`' + k + '`' for k in own)} itself "
                             "(the effort: --effort; the most an answer may have, on the Anthropic interface: MINI_MAX_TOKENS)")
    except ValueError as ex:
        sys.exit(f"mini: MINI_EXTRA_BODY cannot be used ({ex})")
    s = Session()
    s.api, s.model, s.effort, s.extra = APIS[a.api](), a.model, a.effort, extra
    s.url, s.headers = base + s.api.path, s.api.headers(os.environ.get("MINI_API_KEY") or "")
    s.task = sys.stdin.read()
    if not s.task.strip():
        sys.exit("mini: the task text on standard input is empty")
    s.messages, s.removed, s.cuts, s.turns, s.said, s.reason, s.sent = [s.api.start(s.task)], 0, 0, 0, "", None, 0
    s.limit, s.max_tokens, s.per_character = a.context_tokens, a.max_tokens, 0.4          # (0.4 tokens a character until the endpoint has said what a request had)
    s.usage = dict.fromkeys(("input_tokens", "output_tokens", "total_tokens", "input", "cached", "cache_write", "reasoning_tokens", "calls"), 0)
    began = time.time()
    s.ends_at = float(os.environ.get("SESSION_ENDS_AT") or 0) or (began + 60 * a.minutes if a.minutes else float("inf"))
    # What the model's commands get: the session's environment without where the model is. A command that could call the
    # model would be an agent beside this one.
    s.env = {k: v for k, v in os.environ.items() if not k.startswith("MINI_")}
    if a.minutes and "SESSION_ENDS_AT" not in s.env:                     # outside a session: so that `time_left` has an answer
        s.env.update(SESSION_ENDS_AT=str(s.ends_at), SESSION_MINUTES=f"{a.minutes:g}")
    stops = (signal.SIGTERM, signal.SIGHUP)

    def stop(number, frame):
        # Asked to end, from outside or by a command of the model that signals every process it may (`kill -TERM -1`): the
        # loop is left where it stands, the command under way ends with the program (run() sees to it), and the session
        # still gets its closing record, with the turns and tokens so far. Asked once is enough: a second request must
        # not cut the way out short.
        for sig in stops:
            signal.signal(sig, signal.SIG_IGN)
        raise End("stopped", signal.Signals(number).name)

    try:
        try:
            for sig in stops:
                signal.signal(sig, stop)
            emit(type="init", agent="mini", version=VERSION, api=a.api, model=a.model, effort=a.effort or None, tools=["shell"], context_tokens=s.limit,
                 max_tokens=s.max_tokens if a.api == "anthropic" else None, extra_body=extra)
            loop(s)
        finally:                                                         # the loop is over: a request to end that comes now changes nothing, and
            for sig in stops:                                            # does not break into the closing record
                signal.signal(sig, signal.SIG_IGN)
    except End as e:
        subtype, words = e.subtype, e.words
    except Exception as ex:                                              # a fault of this program: the session still gets its closing record
        traceback.print_exc()
        subtype, words = "error", f"mini failed: {type(ex).__name__}: {ex}"
    # (`result` of a session that did not end by the model's own word, or by a failure with words of its own: the model's last words)
    emit(type="result", subtype=subtype, is_error=subtype in ("error", "refusal"), result=s.said if subtype in ("time_limit", "stopped") else words, num_turns=s.turns,
         duration_s=round(time.time() - began, 1), usage=s.usage, effort=s.effort or None, context_cuts=s.cuts, stop_reason=s.reason,
         **({"signal": words} if subtype == "stopped" else {}))
    sys.exit(143 if subtype == "stopped" else 1 if subtype in ("error", "refusal") else 0)


if __name__ == "__main__":
    main()
