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
"""A stand-in for the model endpoint of an Antigravity session: no model, a script of answers in the Gemini API's stream form.

    standin.py serve --model MODEL --script FILE --log FILE [--port N] [--port-file F] [--secret S] [--others refuse|answer|fail|silent]
    standin.py session PLAN.json

What the program does with its tools, its records and its endpoint can be seen without a model: the stand-in answers each
call of the session's model with the next entry of a script, and the program runs the function calls it finds there.
README.md beside this file says what was seen this way; tests/test_antigravity.py repeats it where Docker and the program are.

`serve` listens on 127.0.0.1 and answers `POST /SECRET/v1beta/models/M:streamGenerateContent` (and `:generateContent`):

  M is MODEL      the next entry of the script (a JSON list), as `data: {...}` events; when the script is used up, a text that
                  says so, which ends the session. An entry is one of
                    {"parts": [PART, ...], "finish": "STOP", "usage": {...}}   PART as in the Gemini API: {"text": ...},
                                                                               {"text": ..., "thought": true}, {"functionCall": {"name", "args"}}
                    {"events": [...]}                                           the events word for word (a refused prompt, an empty answer)
                    {"status": 503, "message": "...", "google": true}           an error; "google": in the Gemini API's own form, else in the gateway's
                    {"cut": true, "parts": [...]}                               the stream breaks off after the parts
                  each with "wait": SECONDS before the answer begins, if wanted.
  another model   refuse: 403 {"error": {"message": "this session's gateway serves MODEL only"}}, word for word what the
                  benchmark's gateway answers (dfbench/sandbox/gateway_api.py); answer: a text (--others-text, JSON {model or "*":
                  text}); fail: 500; silent: the connection is closed without an answer.
  anything else   403, as the gateway.
Every request is written to the log, one JSON record per line: {"t", "n", "method", "path", "model", "headers", "body",
"answered"}; a key header is cut to its first six characters.

`session` is for the inside of a container without network: it serves as above in this process and runs the program as
PLAN.json says, {"argv", "env", "cwd", "stdin", "limit", "standin": {"model", "secret", "port", "script", "others",
"others_text"}, "gateway": [argv]}. With "gateway", that command (the benchmark's gateway, with `--port-file DIR/gateway.port`)
is started between the two, and `{GATEWAY_PORT}` in the program's command line and environment becomes its port. Written
beside the plan: requests.jsonl (the log above), raw.jsonl (every line the program printed on either stream, with the second
it came: {"t", "line"}, as a session's trace has it) and exit.json {"exit_code", "seconds", "how"}.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CALL = re.compile(r"^/(v1beta|v1)/models/([A-Za-z0-9@._-]+):(streamGenerateContent|generateContent|countTokens)$")
USED_UP = {"parts": [{"text": "The script of the stand-in is used up."}]}


def usage(given, parts, step):
    """usageMetadata of an answer: the script's numbers, else made-up ones that differ from call to call."""
    made = {"promptTokenCount": 1000 + 100 * step, "candidatesTokenCount": 10 + step, "thoughtsTokenCount": 5 if any(p.get("thought") for p in parts) else 0}
    made.update(given or {})
    made.setdefault("totalTokenCount", made["promptTokenCount"] + made["candidatesTokenCount"] + made.get("thoughtsTokenCount", 0))
    return made


def events(entry, model, step):
    """The `data:` events of one answer: one per part, the last with the reason of the end and the token counts."""
    if "events" in entry:
        return entry["events"]
    parts, out = entry.get("parts") or [{"text": "ok"}], []
    for i, part in enumerate(parts):
        candidate = {"content": {"role": "model", "parts": [part]}, "index": 0}
        event = {"candidates": [candidate], "modelVersion": model, "responseId": f"standin-{step}"}
        if i == len(parts) - 1 and not entry.get("cut"):
            candidate["finishReason"] = entry.get("finish", "STOP")
            event["usageMetadata"] = usage(entry.get("usage"), parts, step)
        out.append(event)
    return out


def server(model, script, log, port=0, secret="standin-secret", others="refuse", others_text=None):
    """-> the stand-in, listening (serve_forever() runs it; server_address[1] is its port)."""
    t0, lock, state, texts = time.time(), threading.Lock(), {"n": 0, "step": 0}, others_text or {}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def error(self, code, body):
            raw = json.dumps(body).encode()
            self.send_response(code, "Refused" if code == 403 else None)
            for k, v in (("Content-Type", "application/json"), ("Content-Length", str(len(raw))), ("Connection", "close")):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)
            self.close_connection = True

        def stream(self, evs, verb, cut=False):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if verb == "streamGenerateContent" else "application/json")
            self.send_header("Connection", "close")
            self.end_headers()
            if verb == "streamGenerateContent":
                for ev in evs:
                    self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\r\n\r\n")
                    self.wfile.flush()
                    time.sleep(0.02)                                     # pieces, as a provider sends them: the program prints a record per piece
            else:                                                        # the whole answer as one object: the parts of all events together
                whole = json.loads(json.dumps(evs[-1]))
                parts = [p for ev in evs for c in ev.get("candidates", []) for p in (c.get("content") or {}).get("parts", [])]
                if whole.get("candidates"):                              # (an answer given word for word may have none: a refused prompt)
                    whole["candidates"][0].setdefault("content", {"role": "model"})["parts"] = parts
                self.wfile.write(json.dumps(whole).encode())
            self.close_connection = True
            if cut:
                self.connection.close()

        def answer(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else b""
            path = self.path.partition("?")[0]
            m = CALL.match(path[len(secret) + 1:]) if path.startswith(f"/{secret}/") else None
            called = m.group(2) if m else None
            with lock:
                state["n"] += 1
                number, entry, step = state["n"], None, state["step"]
                if self.command == "POST" and m and called == model and m.group(3) != "countTokens":
                    entry = script[step] if step < len(script) else USED_UP
                    state["step"] += 1
            rec = dict(t=round(time.time() - t0, 3), n=number, method=self.command, path=self.path, model=called,
                       headers={k: (v if k.lower() not in ("authorization", "x-goog-api-key") else v[:6] + "...") for k, v in self.headers.items()},
                       body=body.decode("utf-8", "replace"))

            def note(answered):
                rec["answered"] = answered
                with lock, open(log, "a") as f:
                    f.write(json.dumps(rec) + "\n")

            if entry is not None:
                time.sleep(float(entry.get("wait") or 0))
                if "status" in entry:
                    msg = entry.get("message", "stand-in error")
                    note(f"{entry['status']} {msg}")
                    return self.error(int(entry["status"]), {"error": {"code": entry["status"], "message": msg, "status": entry.get("google_status", "INTERNAL")}}
                                      if entry.get("google") else {"error": {"message": msg}})
                note(f"200 script entry {step}")
                return self.stream(events(entry, model, step), m.group(3), cut=bool(entry.get("cut")))
            if self.command == "POST" and m:                             # a call for another model than the session's
                if others == "answer":
                    text = texts.get(called, texts.get("*", "ok"))
                    note("200 another model, answered: " + text[:200])
                    return self.stream(events({"parts": [{"text": text}]}, called, 0), m.group(3))
                if others == "fail":
                    note("500 another model")
                    return self.error(500, {"error": {"code": 500, "message": "stand-in failure", "status": "INTERNAL"}})
                if others == "silent":
                    note("another model: closed without an answer")
                    self.close_connection = True
                    return self.connection.close()
                note("403 model not served")
                return self.error(403, {"error": {"message": f"this session's gateway serves {model} only"}})
            note("403 not a model call")
            return self.error(403, {"error": {"message": "this gateway forwards calls of the session's model only (gemini interface)"}})

        do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_OPTIONS = answer

    s = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    s.daemon_threads = True
    return s


def session(plan_file):
    """Inside a container: the stand-in, the gateway if the plan names one, then the program; what it printed and how it ended."""
    with open(plan_file) as f:
        plan = json.load(f)
    here, st = os.path.dirname(os.path.abspath(plan_file)), plan["standin"]
    s = server(st["model"], st["script"], f"{here}/requests.jsonl", port=st.get("port", 0), secret=st.get("secret", "standin-secret"),
               others=st.get("others", "refuse"), others_text=st.get("others_text"))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    argv, env, gateway = plan["argv"], plan["env"], None
    if plan.get("gateway"):
        gateway = subprocess.Popen(plan["gateway"], env=dict(os.environ, **plan.get("gateway_env", {})), stdout=open(f"{here}/gateway.out", "w"), stderr=subprocess.STDOUT)
        for _ in range(150):                                             # the gateway writes "PORT SECRET" when it listens
            if os.path.exists(f"{here}/gateway.port") or gateway.poll() is not None:
                break
            time.sleep(0.1)
        if not os.path.exists(f"{here}/gateway.port"):
            raise SystemExit("the gateway did not start: " + open(f"{here}/gateway.out").read()[-2000:])
        port = open(f"{here}/gateway.port").read().split()[0]
        argv, env = [x.replace("{GATEWAY_PORT}", port) for x in argv], {k: v.replace("{GATEWAY_PORT}", port) for k, v in env.items()}
    t0, how = time.time(), "ended"
    p = subprocess.Popen(argv, cwd=plan["cwd"], env=env, stdin=subprocess.PIPE if plan.get("stdin") is not None else subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, start_new_session=True, text=True, errors="replace")

    def give():                                                          # by a thread of its own: a program that prints before it reads must not block this one
        try:
            p.stdin.write(plan["stdin"])
            p.stdin.close()
        except (OSError, ValueError):
            pass

    def pump():
        with open(f"{here}/raw.jsonl", "w") as raw:
            for line in p.stdout:
                raw.write(json.dumps(dict(t=round(time.time() - t0, 2), line=line.rstrip("\n"))) + "\n")
                raw.flush()

    if plan.get("stdin") is not None:
        threading.Thread(target=give, daemon=True).start()
    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    try:
        p.wait(timeout=plan.get("limit", 120))
    except subprocess.TimeoutExpired:
        how = "killed at the limit of the stand-in session"
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        p.wait()
    reader.join(timeout=5)
    if gateway:
        gateway.terminate()
        try:
            gateway.wait(timeout=10)
        except subprocess.TimeoutExpired:
            gateway.kill()
    with open(f"{here}/exit.json", "w") as f:
        json.dump(dict(exit_code=p.returncode, seconds=round(time.time() - t0, 2), how=how), f)


def main():
    ap = argparse.ArgumentParser(description="A stand-in for the model endpoint of an Antigravity session (see the top of this file).")
    sub = ap.add_subparsers(dest="command", required=True)
    one = sub.add_parser("serve", help="the stand-in alone")
    one.add_argument("--model", required=True, help="the session's model: it gets the script's answers")
    one.add_argument("--script", required=True, help="a JSON file: the list of answers")
    one.add_argument("--log", required=True, help="every request is written here")
    one.add_argument("--port", type=int, default=0)
    one.add_argument("--port-file", help="the port is written here when the stand-in listens")
    one.add_argument("--secret", default="standin-secret", help="the first part of the path, as a session's gateway has one")
    one.add_argument("--others", default="refuse", choices=("refuse", "answer", "fail", "silent"), help="what a call for another model gets")
    one.add_argument("--others-text", default="{}", help='with --others answer: JSON {MODEL or "*": the text that model answers}')
    two = sub.add_parser("session", help="inside a container: the stand-in and the program, as a plan says")
    two.add_argument("plan")
    a = ap.parse_args()
    if a.command == "session":
        return session(a.plan)
    with open(a.script) as f:
        script = json.load(f)
    s = server(a.model, script, a.log, port=a.port, secret=a.secret, others=a.others, others_text=json.loads(a.others_text))
    if a.port_file:
        with open(a.port_file, "w") as f:
            f.write(str(s.server_address[1]))
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
