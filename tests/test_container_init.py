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
"""The first process of a session's container (dfbench/sandbox/init.py): the command's own streams and end, no orphan
left in the process table, the way to the gateway open before the command starts; the command's environment from a
file and from nowhere else, its file mode mask, its two output streams as one; and the time at which it ends
everything by itself, for a container whose examiner is gone.

    python tests/test_container_init.py

Inside a container this program is process 1. Here it runs as an ordinary process, which it must be able to do: it then
asks the kernel for the orphans of what it started, and ends what its command left running as the kernel would have
ended it with the container. What only a container shows (that it is given the container's orphans as process 1, that
its end ends the container) is checked where a session container is started. No container, no model and, but for the
last test, no sandbox is needed: the commands are small programs.
"""
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import support as T

INIT = os.path.join(T.C.PACKAGE, "sandbox", "init.py")
LLSANDBOX = os.path.join(T.C.PACKAGE, "sandbox", "llsandbox.py")
# A process of a test is found by the number of seconds it sleeps for; the numbers are this process's own, so that two
# runs of these tests on one machine do not take each other's processes for theirs.
M1, M2, M3, M4, M5, M6 = (str(300000000 + 10 * os.getpid() + k) for k in range(1, 7))


def init(script, *options, **kw):
    """Start `bash -c SCRIPT` through init.py."""
    return subprocess.Popen([sys.executable, "-I", INIT, *options, "--", "bash", "-c", script], **kw)


def patched(setting, *args, **kw):
    """init.py with one thing about it changed first (`setting`: Python, with the module as I): its ten seconds, for a test
    that cannot wait for them."""
    code = f"import sys\nsys.path.insert(0, {os.path.dirname(INIT)!r})\nimport init as I\n{setting}\nI.main(sys.argv[1:])\n"
    return subprocess.Popen([sys.executable, "-I", "-B", "-c", code, *args], **kw)


def marks(word):
    """The processes that sleep for `word` seconds."""
    out = []
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    words = f.read().split(b"\0")
            except OSError:
                continue
            if words[:1] == [b"sleep"] and word.encode() in words:
                out.append(int(pid))
    return out


def there(word, within=10.0):
    until = time.time() + within
    while time.time() < until:
        if marks(word):
            return True
        time.sleep(0.05)
    return False


def gone(word, within=8.0):
    until = time.time() + within
    while time.time() < until:
        if not marks(word):
            return True
        time.sleep(0.05)
    return not marks(word)


def end_marked(*words, pids=()):
    """(a failure must not leave the processes of a test behind)"""
    for pid in [pid for word in words for pid in marks(word)] + [pid for pid in pids if pid]:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def gateway(path):
    """A stand-in for the gateway behind its socket file: sends back what it gets. -> the listening socket"""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(path)
    s.listen(64)

    def one(c):
        try:
            while True:
                data = c.recv(65536)
                if not data:
                    break
                c.sendall(data)
        except OSError:
            pass
        c.close()

    def take():
        while True:
            try:
                c, _ = s.accept()
            except OSError:
                return
            threading.Thread(target=one, args=(c,), daemon=True).start()
    threading.Thread(target=take, daemon=True).start()
    return s


def free_port():
    """A port of this machine on which nothing listens (at this moment)."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


CALLS = r'''
import socket, sys, threading
port, n, bad = int(sys.argv[1]), int(sys.argv[2]), []
def call(k):
    try:
        c = socket.create_connection(("127.0.0.1", port), timeout=30)       # at once, and once: the way is open before this program starts
        words = (b"call %d " % k) * 2000
        c.sendall(words)
        c.shutdown(socket.SHUT_WR)
        got = b""
        while True:
            data = c.recv(65536)
            if not data:
                break
            got += data
        c.close()
        if got != words:
            bad.append((k, len(got)))
    except Exception as ex:
        bad.append((k, repr(ex)))
call(0)
threads = [threading.Thread(target=call, args=(k,)) for k in range(1, n)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print("ANSWERED %d of %d" % (n - len(bad), n), bad[:3])
'''


# ------------------------------------------------------------------------------------------------ the tests
def test_the_command_runs_as_without_it():
    d = T.scratch("init_command")
    p = init("read x; echo \"got $x in $PWD with $GIVEN\"; echo err >&2; exit 7", stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
             cwd=d, env=dict(os.environ, GIVEN="its environment"))
    out, err = p.communicate("hello\n", timeout=30)
    assert (p.returncode, out, err) == (7, f"got hello in {d} with its environment\n", "err\n"), "its input, output, directory, environment and exit code are the command's own"
    for sig in (signal.SIGTERM, signal.SIGKILL, signal.SIGUSR1):
        p = init(f"kill -{sig.name[3:]} $$", stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, err = p.communicate(timeout=30)
        assert (p.returncode, out, err) == (128 + sig, "", ""), f"a command that {sig.name} ended: 128 + the signal's number, and no word of its own"
    direct = subprocess.run(["bash", "-c", "grep -E 'SigBlk|SigIgn' /proc/$$/status"], capture_output=True, text=True).stdout
    p = init("grep -E 'SigBlk|SigIgn' /proc/$$/status", stdout=subprocess.PIPE, text=True)
    assert p.communicate(timeout=30)[0] == direct, "the command starts with the signals of a command started without it"
    p = init("echo $(ps -o pgid= -p $$) $$", stdout=subprocess.PIPE, text=True)
    group, pid = p.communicate(timeout=30)[0].split()
    assert group == pid, "the command has a process group of its own, to which a stop can be passed on"


def test_a_command_that_cannot_be_started():
    p = subprocess.run([sys.executable, "-I", INIT, "--", "/no/such/program", "x"], capture_output=True, text=True, timeout=30)
    assert p.returncode == 127 and p.stdout == "" and p.stderr.count("\n") == 1 and "cannot start /no/such/program" in p.stderr, f"{p}"
    for args in ([], ["--"], ["true"], ["--port", "x", "--", "true"], ["--port", "0", "--", "true"], ["--socket", "--", "true"], ["--env", "--", "true"],
                 ["--umask", "8", "--", "true"], ["--umask", "00022", "--", "true"], ["--umask", "", "--", "true"], ["--umask", "--", "true"], ["--one-stream"],
                 ["--ends-at", "--", "true"], ["--ends-at", "soon", "--", "true"], ["--ends-at", "1795898832.5", "--", "true"], ["--ends-at", "-5", "--", "true"],
                 ["--ends-at", "1" * 12, "--", "true"], ["--no-such-option", "--", "true"]):
        p = subprocess.run([sys.executable, "-I", INIT, *args], capture_output=True, text=True, timeout=30)
        assert p.returncode == 2 and p.stdout == "" and p.stderr.count("\n") == 1 and "usage" in p.stderr, f"{args}: {p}"
    # a program that is named without a directory is looked for along the PATH the command itself is given
    p = subprocess.run([sys.executable, "-I", INIT, "--", "no-such-program-of-any-name"], capture_output=True, text=True, timeout=30)
    assert p.returncode == 127 and p.stdout == "" and p.stderr.count("\n") == 1 and "cannot start no-such-program-of-any-name" in p.stderr, f"{p}"


SEEN = r"""
import json, os, sys
mask = os.umask(0)
print("SEEN " + json.dumps(dict(env={os.fsdecode(k): v.hex() for k, v in os.environb.items()}, mask=mask, argv=sys.argv[1:])), flush=True)
sys.stderr.write("a notice\n")
"""


def test_the_environment_of_the_command_is_what_the_file_holds_and_nothing_else():
    """--env: the command starts with the variables of a file, a JSON object, and with none of the first process's own.
    No value of a session's environment then stands on a command line. Every value arrives as it is: one with a line
    break, one that is no ASCII, one that is no text of any encoding, an empty one."""
    d = T.scratch("init_env")
    file, tools = os.path.join(d, "env.json"), os.path.join(d, "bin")
    os.makedirs(tools)
    os.symlink(sys.executable, os.path.join(tools, "the-python-of-this-test"))
    env = {"PATH": tools + ":/usr/bin:/bin", "LANG": "C.UTF-8", "ADDRESS": "http://127.0.0.1:41234/a-secret-of-the-session/v1", "TWO_LINES": "one\ntwo\n", "EMPTY": "",
           "NOT_ASCII": "caf\u00e9 \u4e2d\u6587 \U0001f9ec", "NO_TEXT": os.fsdecode(b"\xff\xfe raw"), "SPACES": "  a b\t", "EQUALS": "a=b=c", "QUOTES": "'\"$HOME`id`\\"}
    with open(file, "w") as f:
        json.dump(env, f)
    theirs = dict(os.environ, HOSTNAME="session", PWD="/somewhere", OF_THE_FIRST_PROCESS="not for the command", PYTHONPATH=d)
    # (the program is named without a directory: it is found along the PATH of the file, not along the first process's own)
    p = subprocess.run([sys.executable, "-I", INIT, "--env", file, "--", "the-python-of-this-test", "-c", SEEN, "a word"], capture_output=True, text=True, timeout=60, env=theirs, cwd=d)
    assert p.returncode == 0 and p.stderr == "a notice\n", f"{p}"
    seen = T.printed(p.stdout.splitlines(), "SEEN")
    assert {k: bytes.fromhex(v) for k, v in seen["env"].items()} == {k: os.fsencode(v) for k, v in env.items()}, \
        f"the command's environment is the file's, name by name and byte by byte: {sorted(set(seen['env']) ^ set(env))}"
    assert seen["argv"] == ["a word"]
    # without the option: the first process's own environment, as before
    p = subprocess.run([sys.executable, "-I", INIT, "--", sys.executable, "-c", SEEN], capture_output=True, text=True, timeout=60, env=dict(theirs, LANG="C.UTF-8"), cwd=d)
    assert bytes.fromhex(T.printed(p.stdout.splitlines(), "SEEN")["env"]["OF_THE_FIRST_PROCESS"]) == b"not for the command"
    # a file that cannot be read, or that holds anything else: one line, 127, and the command is not started; no word of what the file holds
    started = os.path.join(d, "started")
    cases = {"not there": None, "no JSON": "PATH=/usr/bin a-secret-of-the-session", "a list": json.dumps(["a-secret-of-the-session"]), "a word": json.dumps("a-secret-of-the-session"),
             "a number as a value": json.dumps({"A": 1, "B": "a-secret-of-the-session"}), "an object as a value": json.dumps({"A": {"B": "a-secret-of-the-session"}}),
             "nothing as a value": json.dumps({"A": None, "B": "a-secret-of-the-session"}), "a name with =": json.dumps({"A=B": "a-secret-of-the-session"}),
             "a name that is empty": json.dumps({"": "a-secret-of-the-session"}), "a value with a zero byte": json.dumps({"A": "a-secret-of-the-session\0x"}),
             "no text": b"\xff\xfe a-secret-of-the-session", "empty": ""}
    for what, text in cases.items():
        bad = os.path.join(d, "bad.json")
        if os.path.lexists(bad):
            os.remove(bad)
        if text is not None:
            with open(bad, "wb") as f:
                f.write(text if isinstance(text, bytes) else text.encode())
        p = subprocess.run([sys.executable, "-I", INIT, "--env", bad, "--", "touch", started], capture_output=True, text=True, timeout=30, errors="replace")
        assert p.returncode == 127 and p.stdout == "" and p.stderr.count("\n") == 1 and bad in p.stderr and "a-secret" not in p.stderr, f"{what}: {p}"
        assert not os.path.exists(started), f"{what}: the command was started without its environment"
    os.makedirs(os.path.join(d, "a-directory"))
    p = subprocess.run([sys.executable, "-I", INIT, "--env", os.path.join(d, "a-directory"), "--", "touch", started], capture_output=True, text=True, timeout=30)
    assert p.returncode == 127 and p.stderr.count("\n") == 1 and not os.path.exists(started), f"a directory: {p}"
    # an object without a variable is an environment: an empty one
    with open(file, "w") as f:
        f.write("{}")
    p = subprocess.run([sys.executable, "-I", INIT, "--env", file, "--", "/usr/bin/env"], capture_output=True, text=True, timeout=30, env=theirs)
    assert (p.returncode, p.stdout, p.stderr) == (0, "", ""), f"an empty environment: {p}"


def test_the_commands_file_mode_mask_and_its_one_stream():
    d = T.scratch("init_mask")
    for mask in ("0002", "0027", "077", "0", "0777"):
        p = subprocess.run([sys.executable, "-I", INIT, "--umask", mask, "--", "bash", "-c", f"umask; : > {d}/made_{mask}"], capture_output=True, text=True, timeout=30)
        assert (p.returncode, p.stdout.strip(), p.stderr) == (0, f"{int(mask, 8):04o}", ""), f"--umask {mask}: {p}"
        assert os.stat(f"{d}/made_{mask}").st_mode & 0o777 == 0o666 & ~int(mask, 8), "the files the command makes have the modes of that mask"
    mine = os.umask(0)
    os.umask(mine)
    p = subprocess.run([sys.executable, "-I", INIT, "--", "bash", "-c", "umask"], capture_output=True, text=True, timeout=30)
    assert p.stdout.strip() == f"{mine:04o}", "without the option: the mask the first process has"
    # --one-stream: what the command writes to its standard error arrives on the standard output, in the order it was written
    program = "import sys\nfor k in range(200):\n    sys.stdout.write('record %03d\\n' % k); sys.stdout.flush(); sys.stderr.write('notice %03d\\n' % k); sys.stderr.flush()\n"
    p = subprocess.run([sys.executable, "-I", INIT, "--one-stream", "--", sys.executable, "-c", program], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and p.stderr == "" and p.stdout.split("\n")[:-1] == [f"{w} {k:03d}" for k in range(200) for w in ("record", "notice")], \
        f"one stream, whole and in order: {p.stdout[:200]!r} {p.stderr[:200]!r}"
    p = subprocess.run([sys.executable, "-I", INIT, "--", sys.executable, "-c", program], capture_output=True, text=True, timeout=60)
    assert p.stdout.count("\n") == p.stderr.count("\n") == 200, "without the option: the command's two streams are the first process's two"
    # what the first process itself has to say stays on its own standard error
    p = subprocess.run([sys.executable, "-I", INIT, "--one-stream", "--", "/no/such/program"], capture_output=True, text=True, timeout=30)
    assert p.returncode == 127 and p.stdout == "" and "cannot start /no/such/program" in p.stderr, f"{p}"
    # the three together, in any order, as a session's container is started
    file = os.path.join(d, "env.json")
    with open(file, "w") as f:
        json.dump({"PATH": "/usr/bin:/bin", "GIVEN": "by the file"}, f)
    for options in (["--env", file, "--umask", "0027", "--one-stream"], ["--one-stream", "--umask", "0027", "--env", file]):
        p = subprocess.run([sys.executable, "-I", INIT, *options, "--", "bash", "-c", "echo $GIVEN $(umask); echo to the other stream >&2"], capture_output=True, text=True, timeout=30)
        assert (p.returncode, p.stdout, p.stderr) == (0, "by the file 0027\nto the other stream\n", ""), f"{options}: {p}"


def test_orphans_are_handed_to_it_and_reaped_while_the_command_runs():
    # One orphan says who its parent is once its own parent has ended. Then three hundred short processes whose parents end
    # at once: their exit statuses must be taken, or they stay in the process table for as long as the session lasts.
    script = ("(bash -c 'sleep 0.3; echo orphan of $(ps -o ppid= -p $$)' &)\n"
              "for i in $(seq 300); do (sleep 0.01 &); done; sleep 1.5\n"
              "echo init $PPID\n"
              "echo unreaped $(ps -eo stat=,ppid= | awk -v p=$PPID '$2 == p && $1 ~ /^Z/' | wc -l)")
    p = init(script, stdout=subprocess.PIPE, text=True)
    out = dict(x.rsplit(" ", 1) for x in p.communicate(timeout=60)[0].strip().split("\n"))
    assert p.returncode == 0 and out["orphan of"] == out["init"] == str(p.pid), f"a process whose parent had ended was not handed to the first process: {out}"
    assert out["unreaped"] == "0", f"{out['unreaped']} ended processes were left unreaped"


def test_what_the_command_left_running_ends_with_it():
    # a process in a session of its own with an empty environment; and a daemon made by a double fork whose parent is gone
    script = (f"env -i setsid nohup sleep {M1} >/dev/null 2>&1 &\n"
              f"env -i setsid bash -c '(sleep {M2} &); exit'\n"
              "sleep 0.5; exit 3")
    try:
        p = init(script, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert p.wait(timeout=30) == 3
        assert gone(M1) and gone(M2), "a process the command left behind was still alive after the first process had ended"
    finally:
        end_marked(M1, M2)


def test_a_stop_is_passed_on_to_the_commands_group():
    # a command that ends by itself when asked: it is not waited for ten seconds, and its own exit code is the end
    program = ("import os, signal, sys, time\n"
               "def got(n, frame):\n    print('got', signal.Signals(n).name, flush=True)\n    sys.exit(40 + n)\n"
               "for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):\n    signal.signal(s, got)\n"
               "print('ready', os.getpid(), flush=True)\ntime.sleep(600)\n")
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        p, command = subprocess.Popen([sys.executable, "-I", INIT, "--", sys.executable, "-c", program], stdout=subprocess.PIPE, text=True), None
        try:
            command = int(p.stdout.readline().split()[1])
            t0 = time.time()
            p.send_signal(sig)
            out = p.communicate(timeout=30)[0]
            assert (p.returncode, out) == (40 + sig, f"got {sig.name}\n") and time.time() - t0 < 5, f"{sig.name} was not passed on to the command: {p.returncode} {out!r}"
        finally:
            end_marked(pids=[p.pid if p.poll() is None else None, command])


def test_ten_seconds_after_a_stop_everything_is_ended():
    # The command does not listen to the stop. One process of its group does (the stop is passed to the group, not to the
    # command alone); one has left the group. When the time is over (two seconds here) all of it is ended.
    program = ("import os, signal, subprocess, time\n"
               "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
               f"subprocess.Popen(['sleep', '{M3}'], preexec_fn=lambda: signal.signal(signal.SIGTERM, signal.SIG_DFL))\n"
               f"subprocess.Popen(['sleep', '{M4}'], start_new_session=True)\n"
               "print('ready', os.getpid(), flush=True)\ntime.sleep(600)\n")
    p, command = patched("I.GRACE = 2.0", "--", sys.executable, "-c", program, stdout=subprocess.PIPE, text=True), None
    try:
        command = int(p.stdout.readline().split()[1])
        assert there(M3) and there(M4)
        t0 = time.time()
        p.send_signal(signal.SIGTERM)
        assert gone(M3, 1.5), "the stop did not reach the other process of the command's group"
        assert p.poll() is None and marks(M4), "the command does not listen, and a process outside its group was not asked: both go on until the time is over"
        assert p.wait(timeout=30) == 128 + signal.SIGKILL, "a command that had to be ended: 128 + 9"
        assert 1.5 < time.time() - t0 < 8 and gone(M4), "when the time is over, what left the command's group is ended too"
    finally:
        end_marked(M3, M4, pids=[p.pid if p.poll() is None else None, command])


def test_at_the_time_it_was_told_it_ends_everything_by_itself():
    """A session's container is ended by its examiner: at the session's time limit, at a stop, and by the session's
    supervisor when the examiner is gone. When examiner and supervisor are killed in one moment (an examiner's own
    container that is killed outright), nobody is left to end it: the container ran on without a limit, on a core
    that the next examiner gave to another session. So its first process is told a time (--ends-at, some minutes after
    the time at which the examiner would have ended the session) and ends everything then, as if the command had
    been ended."""
    d = T.scratch("init_ends_at")
    try:
        # the command, a process it left in a group of its own, and one that ignores every signal: all gone at that time
        script = f"setsid sleep {M5} & (trap '' TERM INT HUP; sleep {M6}) & echo started; wait"
        t0 = time.time()
        p = init(script, "--ends-at", str(int(t0) + 4), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert p.stdout.readline() == "started\n" and there(M5) and there(M6)
        out, err = p.communicate(timeout=30)
        took = time.time() - t0
        assert p.returncode == 128 + signal.SIGKILL and err == "", f"at its time the first process ends as if its command had been ended by SIGKILL: {p.returncode} {err!r}"
        assert 2.5 <= took <= 9, f"told to end 4 s after its start (whole seconds), it ended after {took:.1f} s"
        assert gone(M5) and gone(M6), "what the command had started went on after the time at which everything was to end"
        # a command that ends before that time ends as without the option
        p = init("echo out; exit 5", "--ends-at", str(int(time.time()) + 600), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, err = p.communicate(timeout=30)
        assert (p.returncode, out, err) == (5, "out\n", ""), "before its time the option changes nothing"
        # a time that is over when it begins: one line, and the command is not started
        note = os.path.join(d, "started")
        p = init(f"touch {note}", "--ends-at", str(int(time.time()) - 5), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, err = p.communicate(timeout=30)
        assert p.returncode == 127 and out == "" and err.count("\n") == 1 and "--ends-at" in err and "is over" in err and not os.path.exists(note), f"a time that is over: {p.returncode} {err!r}"
        # a stop before that time is passed on as always, and the ten seconds after it are not cut short by the option
        p = init(f"trap 'exit 9' TERM; sleep {M5} & wait", "--ends-at", str(int(time.time()) + 600), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert there(M5)
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=30) == 9 and gone(M5), "a stop is passed on to the command, which ends in its own way"
        for stream in (p.stdout, p.stderr):
            stream.close()
    finally:
        end_marked(M5, M6)
    with open(INIT) as f:
        text = f.read()
    assert "[--ends-at EPOCH]" in text.split('"""')[1].splitlines()[2] and text.count("[--ends-at EPOCH]") == 2, "the usage line and the first lines of the file name the option"


def test_the_way_to_the_gateway_is_open_before_the_command_starts():
    d = T.scratch("init_gateway")
    file = os.path.join(d, "gateway.sock")
    srv = gateway(file)
    try:
        for attempt in range(3):                                         # (a port that was free a moment ago may be another program's by now)
            port = free_port()
            p = subprocess.run([sys.executable, "-I", INIT, "--port", str(port), "--socket", file, "--", sys.executable, "-c", CALLS, str(port), "40"],
                               capture_output=True, text=True, timeout=120)
            if not (p.returncode == 127 and "Address already in use" in p.stderr):
                break
        assert (p.returncode, p.stdout, p.stderr) == (0, "ANSWERED 40 of 40 []\n", ""), f"the command's calls to 127.0.0.1:{port} did not reach the gateway behind the socket file: {p}"
    finally:
        srv.close()


def test_no_way_to_the_gateway_no_command():
    d = T.scratch("init_no_gateway")
    file, started = os.path.join(d, "gateway.sock"), os.path.join(d, "started")
    srv = gateway(file)
    taken = socket.socket()                                              # the port is another program's
    taken.bind(("127.0.0.1", 0))
    taken.listen(1)
    with open(os.path.join(d, "plain"), "w") as f:
        f.write("not a socket")
    try:
        cases = [("the port is taken", taken.getsockname()[1], file), ("no socket file", free_port(), os.path.join(d, "none.sock")),
                 ("a file that is no socket", free_port(), os.path.join(d, "plain"))]
        for what, port, sock in cases:
            p = subprocess.run([sys.executable, "-I", INIT, "--port", str(port), "--socket", sock, "--", "touch", started], capture_output=True, text=True, timeout=30)
            assert p.returncode == 127 and p.stdout == "" and p.stderr.count("\n") == 1 and f"127.0.0.1:{port}" in p.stderr, f"{what}: {p}"
            assert not os.path.exists(started), f"{what}: the command was started without its gateway"
    finally:
        taken.close()
        srv.close()


def test_it_loads_nothing_from_where_a_session_can_write():
    """It runs outside the sandbox. Started as the examiner starts it, with -I, it loads no module from a search path that
    leads into a directory a session could write. Started without -I it starts itself again with it before it loads
    anything of its own. What the interpreter loads by itself when it starts is not this program's to prevent (a .pth
    file of an installation may import a module, and with a search path in the environment that module is looked for
    there first: seen with the Python of a system, whose own start loaded a planted `threading`): so the measure here
    is what the bare interpreter loads with the same environment, and this program must add nothing to it."""
    d = T.scratch("init_isolated")
    planted, file, note = os.path.join(d, "planted"), os.path.join(d, "gateway.sock"), os.path.join(d, "loaded")
    os.makedirs(os.path.join(planted, "asyncio"))
    os.makedirs(os.path.join(planted, "json"))
    # (what it loads after its first lines, and what an interpreter may load when it starts)
    for name in ("relay.py", "signal.py", "socket.py", "threading.py", "argparse.py", "asyncio/__init__.py", "json/__init__.py", "stat.py", "time.py"):
        with open(os.path.join(planted, name), "w") as f:
            f.write(f"open({note!r}, 'a').write({name!r} + '\\n')\nraise ImportError('planted')\n")

    def started(*words):
        """Start a program with the search path that leads into the planted directory. -> (the process, the planted modules that were loaded)"""
        if os.path.exists(note):
            os.remove(note)
        p = subprocess.run(list(words), capture_output=True, text=True, timeout=60, env=dict(os.environ, PYTHONPATH=planted), cwd=planted)
        return p, (sorted(set(open(note).read().split())) if os.path.exists(note) else [])

    srv = gateway(file)
    try:
        bare, by_itself = started(sys.executable, "-c", "pass")           # the interpreter alone, before a line of any program
        for options in (["-I"], []):
            for attempt in range(3):
                port = free_port()
                p, loaded = started(sys.executable, *options, INIT, "--port", str(port), "--socket", file, "--", "bash", "-c", "echo \"the command has $PYTHONPATH\"")
                if not (p.returncode == 127 and "Address already in use" in p.stderr):
                    break
            if options:
                assert loaded == [], f"started with -I, as the examiner starts it, it loaded a module from the search path of its environment: {loaded}"
                assert (p.returncode, p.stdout, p.stderr) == (0, f"the command has {planted}\n", ""), f"{p}"
            else:
                assert loaded == by_itself, f"started without -I it loaded modules from the search path that the interpreter alone does not load: {sorted(set(loaded) - set(by_itself))}"
                assert (p.returncode, p.stdout, p.stderr) == (0, f"the command has {planted}\n", bare.stderr), f"the command keeps its environment, and nothing more is said: {p}"
    finally:
        srv.close()


def test_with_the_sandbox_inside_it():
    # The arrangement inside a session's container: this program first, the sandbox as its command, the agent program in
    # the sandbox. The program reaches its gateway through the port, and only so; it cannot signal the first process.
    if T.landlock_abi() < 6 or not os.path.isfile("/usr/bin/python3"):
        T.skip("the sandbox needs Landlock version 6 or newer and /usr/bin/python3")
    d = T.scratch("init_sandbox")
    work, file = os.path.join(d, "work"), os.path.join(d, "net", "gateway.sock")
    os.makedirs(work)
    os.makedirs(os.path.dirname(file))
    srv = gateway(file)
    other = socket.socket()                                              # another server of the machine: not the session's
    other.bind(("127.0.0.1", 0))
    other.listen(1)
    probe = r'''
import json, os, socket, sys
port, other, file = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
def attempt(f):
    try:
        return f()
    except Exception as e:
        return "no (%s)" % type(e).__name__
def call():
    c = socket.create_connection(("127.0.0.1", port), timeout=20)
    c.sendall(b"from inside the sandbox")
    return c.recv(100).decode()
def straight():
    s = socket.socket(socket.AF_UNIX)
    s.connect(file)
    return "CONNECTED"
print("PROBE " + json.dumps({"its gateway": attempt(call), "another port": attempt(lambda: socket.create_connection(("127.0.0.1", other), timeout=5) and "CONNECTED"),
                             "the socket file itself": attempt(straight), "the socket file's directory": attempt(lambda: "LISTED %d" % len(os.listdir(os.path.dirname(file)))),
                             "a signal to the first process": attempt(lambda: os.kill(os.getppid(), 0) or "SENT")}))
sys.exit(9)
'''
    try:
        for attempt in range(3):
            port = free_port()
            box = ["/usr/bin/python3", LLSANDBOX, "--rx", "/usr", "--ro", "/etc", "--rwf", "/dev/null", "--rof", "/dev/urandom", "--rwx", work, "--tcp-connect", str(port), "--chdir", work, "--"]
            p = subprocess.run([sys.executable, "-I", INIT, "--port", str(port), "--socket", file, "--", *box, "/usr/bin/python3", "-c", probe, str(port), str(other.getsockname()[1]), file],
                               capture_output=True, text=True, timeout=120)
            if not (p.returncode == 127 and "Address already in use" in p.stderr):
                break
        assert p.returncode == 9 and p.stderr == "" and p.stdout.count("\n") == 1, f"the exit code of the program in the sandbox is the end of the first process, its output the only output: {p}"
        seen = T.printed(p.stdout.splitlines(), "PROBE")
        assert seen == {"its gateway": "from inside the sandbox", "another port": "no (PermissionError)", "the socket file itself": "no (PermissionError)",
                        "the socket file's directory": "no (PermissionError)", "a signal to the first process": "no (PermissionError)"}, f"{seen}"
    finally:
        other.close()
        srv.close()


if __name__ == "__main__":
    T.main(globals())
