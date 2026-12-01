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
"""The supervisor of a session (dfbench/sandbox/supervise.py): nothing a session started outlives it.

    python tests/test_supervise.py

Every session, and every gateway, is started through this program. It must be invisible while the command runs (the
same streams, exit code and signals as without it) and must end every process the command started, however that
process tried to get away: a session of its own, a daemon's double fork, an emptied environment. A starter that is
gone before the supervisor has begun is not missed (--starter); a closing command runs once at every end (--on-end),
and the files named for it are removed at every end (--remove), in the directory that was theirs when the supervisor
began, whatever stands under that path by then. No sandbox and no model is needed: the commands here are small shell
scripts.
"""
import json
import os
import signal
import subprocess
import sys
import time

import support as T

SUPERVISE = os.path.join(T.C.PACKAGE, "sandbox", "supervise.py")
# A process of a test is found by the number of seconds it sleeps for. The numbers are this process's own, so that these
# tests run twice side by side on one machine (two checkouts, two people) do not take each other's processes for theirs.
S1, S2, S3, S4, S5, S6, S7, S8, S9 = (str(100000000 + 10 * os.getpid() + k) for k in range(1, 10))


def supervised(script, *options, **kw):
    """Start `bash -c SCRIPT` through the supervisor."""
    return subprocess.Popen([sys.executable, "-I", SUPERVISE, *options, "--", "bash", "-c", script], **kw)


def marks(word):
    """The processes that sleep for `word` seconds (a number of this process's own, as S1 above)."""
    out = []
    for pid in os.listdir("/proc"):
        if pid.isdigit() and int(pid) != os.getpid():
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    words = f.read().split(b"\0")
            except OSError:
                continue
            if words[:1] == [b"sleep"] and word.encode() in words:
                out.append(int(pid))
    return out


def there(word, within=10.0):
    """Wait until a process with this mark is running."""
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


def test_the_command_runs_as_without_it():
    p = supervised("read x; echo \"got $x\"; echo err >&2; exit 7", stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = p.communicate("hello\n", timeout=30)
    assert (p.returncode, out, err) == (7, "got hello\n", "err\n"), "its input, its output and its exit code are the command's own"
    p = supervised("kill -TERM $$", stdout=subprocess.DEVNULL)
    assert p.wait(timeout=30) == -signal.SIGTERM, "a command that a signal ended: the supervisor ends by the same signal"
    direct = subprocess.run(["bash", "-c", "grep -E 'SigBlk|SigIgn' /proc/$$/status"], capture_output=True, text=True).stdout
    p = supervised("grep -E 'SigBlk|SigIgn' /proc/$$/status", stdout=subprocess.PIPE, text=True)
    assert p.communicate(timeout=30)[0] == direct, "the command starts with the signals of a command started without the supervisor"
    p = subprocess.run([sys.executable, "-I", SUPERVISE, "--", "/no/such/program"], capture_output=True, text=True, timeout=30)
    assert p.returncode == 127 and "cannot start" in p.stderr and p.stdout == ""


def test_what_the_command_started_ends_with_it_wherever_it_went():
    # a process in a session of its own with an empty environment; and a daemon made by a double fork whose parent is gone
    script = (f"env -i setsid nohup sleep {S1} >/dev/null 2>&1 &\n"
              f"env -i setsid bash -c '(sleep {S2} &); exit'\n"
              "sleep 0.5; exit 3")
    p = supervised(script, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert p.wait(timeout=30) == 3
    assert gone(S1) and gone(S2), "a process the command left behind was still alive after the command had ended"


def test_a_stop_ends_everything_and_reads_like_a_kill():
    p = supervised(f"setsid sleep {S3} & sleep {S4}", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert there(S3) and there(S4), "the command did not start"
    t0 = time.time()
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=30) == -signal.SIGKILL, "a session that was ended reads as it always did: ended by SIGKILL"
    assert time.time() - t0 < 5 and gone(S3) and gone(S4)


def test_asked_first_when_given_the_time():
    p = supervised(f"trap 'echo closing; exit 5' TERM; sleep {S5} & wait", "--grace", "5", stdout=subprocess.PIPE, text=True)
    assert there(S5)
    p.send_signal(signal.SIGTERM)
    out = p.communicate(timeout=30)[0]
    assert (p.returncode, out) == (5, "closing\n") and gone(S5), "with --grace the command ends by itself, and what it started is ended after it"


def test_nothing_outlives_the_process_that_started_the_supervisor():
    # The starter is killed when the command is seen to run (it notes that in a file), not after a time: on a busy machine
    # the supervisor may take longer than any fixed wait to start, and a starter that is gone before then is not the case here.
    started = os.path.join(T.scratch("supervise_starter_gone"), "started")
    code = (f"import subprocess, sys, time, os\n"
            f"subprocess.Popen([sys.executable, '-I', {SUPERVISE!r}, '--', 'bash', '-c', 'setsid sleep {S6} & touch {started}; sleep {S7}'], start_new_session=True)\n"
            f"end = time.time() + 60\n"
            f"while not os.path.exists({started!r}) and time.time() < end:\n    time.sleep(0.05)\n"
            f"time.sleep(0.2)\nos.kill(os.getpid(), 9)\n")
    subprocess.run([sys.executable, "-c", code], timeout=90)
    try:
        assert os.path.exists(started), "the command did not start"
        assert gone(S6, 10) and gone(S7, 10), "the starter was killed, and its session went on"
    finally:
        for pid in marks(S6) + marks(S7):                     # (a failure here must not leave them for a day)
            os.kill(pid, signal.SIGKILL)


def left(word):
    """The processes with `word` among the words of their command line (a supervisor and its command both carry it)."""
    found = []
    for pid in os.listdir("/proc"):
        if pid.isdigit() and int(pid) != os.getpid():
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    if word.encode() in f.read().split(b"\0"):
                        found.append(int(pid))
            except OSError:
                continue
    return found


def test_a_starter_that_is_gone_before_the_supervisor_begins():
    """The time in question is the supervisor's own start, some hundredths of a second: an examiner that is killed just
    then left a session, or a gateway, that nothing ended until its run was started again. The supervisor asked who its
    parent was when it began, and found the machine's init. Now its starter says its own process number (--starter): a
    parent that is another process means the starter is gone, and nothing is started."""
    d = T.scratch("supervise_starter_first")
    # as it happens: a starter that ends at once, before the supervisor's first line
    code = (f"import os, subprocess, sys\n"
            f"subprocess.Popen([sys.executable, '-I', {SUPERVISE!r}, '--starter', str(os.getpid()), '--', 'sleep', '{S8}'], start_new_session=True)\n")
    subprocess.run([sys.executable, "-c", code], timeout=30)
    try:
        until = time.time() + 10
        while left(S8) and time.time() < until:
            time.sleep(0.1)
        assert not left(S8), "the starter was gone when the supervisor began, and ten seconds later the supervisor and its command were still there"
    finally:
        for pid in left(S8):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    # the same without a race: the number of a process that is not the parent (one that has ended; one that never was)
    ended = subprocess.Popen(["true"])
    ended.wait()
    with open("/proc/sys/kernel/pid_max") as f:
        nobody = int(f.read()) + 1
    for k, starter in enumerate((ended.pid, nobody, 1 if os.getppid() != 1 else nobody)):
        note, kept = os.path.join(d, f"started_{k}"), os.path.join(d, f"kept_{k}")
        with open(kept, "w") as f:
            f.write("a file that was to be removed at the end")
        t0 = time.time()
        r = subprocess.run([sys.executable, "-I", SUPERVISE, "--starter", str(starter), "--on-end", json.dumps(["touch", note + ".closed"]), "--remove", kept, "--",
                            "bash", "-c", f"touch {note}; sleep {S9}"], capture_output=True, text=True, timeout=60)
        assert r.returncode == 1 and r.stdout == "" and r.stderr.count("\n") == 1 and "is gone" in r.stderr and str(starter) in r.stderr, f"--starter {starter}: {r}"
        assert time.time() - t0 < 10 and not os.path.exists(note) and not left(S9), "a supervisor whose starter is gone starts nothing, and ends at once"
        assert not os.path.exists(note + ".closed"), "nothing was started: there is nothing for the closing command to close"
        assert not os.path.exists(kept), "a file that was to be removed at the end is removed also when nothing was started"
    # its own starter's number: the command runs as without the option, and ends with its starter
    p = supervised("echo out; exit 4", "--starter", str(os.getpid()), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = p.communicate(timeout=30)
    assert (p.returncode, out, err) == (4, "out\n", ""), "with its starter's own number the supervisor is what it is without the option"
    for bad in ("x", "-5", ""):                                          # not a process number: the usage, and nothing started
        r = subprocess.run([sys.executable, "-I", SUPERVISE, "--starter", bad, "--", "bash", "-c", f"touch {d}/started_bad"], capture_output=True, text=True, timeout=30)
        assert r.returncode == 1 and "supervise.py [--starter PID]" in r.stderr and not os.path.exists(f"{d}/started_bad"), f"--starter {bad!r}: {r}"


def test_orphans_are_reaped_while_the_command_runs():
    # three hundred short processes whose parents end at once: handed to the supervisor, which must take their exit
    # statuses, or they would stay in the process table for as long as the session lasts
    p = supervised("for i in $(seq 300); do (sleep 0.01 &); done; sleep 1.5; ps -eo stat=,ppid= | awk -v p=$PPID '$2 == p && $1 ~ /^Z/' | wc -l", stdout=subprocess.PIPE, text=True)
    out = p.communicate(timeout=60)[0]
    assert p.returncode == 0 and out.strip() == "0", f"{out.strip()} ended processes were left unreaped under the supervisor"


# ------------------------------------------------------------------------------------------------ the closing command (--on-end)
E1, E2, E3, E4, E5, E6, E7, E8, E9 = (str(200000000 + 10 * os.getpid() + k) for k in range(1, 10))      # marks of these tests, as S1 ... above


def closing(note, mark, more="true"):
    """A closing command, as --on-end takes it: it adds a line to the file `note` that says how many processes with the mark
    were still running when it ran, prints to both its streams, and then does `more`."""
    return json.dumps(["bash", "-c", f"echo \"ran, $(ps -eo args= | grep -c '^sleep {mark}$') left\" >> {note}; echo noise; echo noise >&2; {more}"])


def patched(setting, *args, **kw):
    """The supervisor with one thing about it changed first (`setting`: Python, with the module as S), for what a test cannot
    wait for or cannot have: its times, a process of another account."""
    code = f"import os, sys\nsys.path.insert(0, {os.path.dirname(SUPERVISE)!r})\nimport supervise as S\n{setting}\nS.main(sys.argv[1:])\n"
    return subprocess.Popen([sys.executable, "-I", "-B", "-c", code, *args], **kw)


def test_the_closing_command_runs_once_whatever_ends_the_supervisor():
    d = T.scratch("supervise_on_end")
    try:
        # the command ends by itself: what it left running is ended, then the closing command runs; its output goes nowhere
        note = os.path.join(d, "ended.txt")
        p = supervised(f"setsid sleep {E1} & echo out; exit 3", "--on-end", closing(note, E1), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, err = p.communicate(timeout=30)
        assert (p.returncode, out, err) == (3, "out\n", ""), "the supervisor ends as the command did, and nothing of the closing command is in its output"
        assert open(note).read() == "ran, 0 left\n", "the closing command runs once, when what the command started has been ended"
        # a stop
        note = os.path.join(d, "stopped.txt")
        p = supervised(f"setsid sleep {E2} & sleep {E2}", "--on-end", closing(note, E2), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert there(E2)
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=30) == -signal.SIGKILL, "with a closing command too, a session that was ended reads as ended by SIGKILL"
        assert open(note).read() == "ran, 0 left\n" and gone(E2)
        # the starter is gone (killed when the command is seen to run)
        note, started = os.path.join(d, "starter_gone.txt"), os.path.join(d, "started")
        code = (f"import subprocess, sys, time, os\n"
                f"subprocess.Popen([sys.executable, '-I', {SUPERVISE!r}, '--on-end', {closing(note, E3)!r}, '--', 'bash', '-c', 'setsid sleep {E3} & touch {started}; sleep {E3}'], start_new_session=True)\n"
                f"end = time.time() + 60\n"
                f"while not os.path.exists({started!r}) and time.time() < end:\n    time.sleep(0.05)\n"
                f"time.sleep(0.2)\nos.kill(os.getpid(), 9)\n")
        subprocess.run([sys.executable, "-c", code], timeout=90)
        until = time.time() + 15
        while not os.path.exists(note) and time.time() < until:
            time.sleep(0.05)
        assert os.path.exists(started) and gone(E3, 10) and open(note).read() == "ran, 0 left\n", "the starter was killed: the closing command runs all the same"
    finally:
        for pid in marks(E1) + marks(E2) + marks(E3):                    # (a failure here must not leave them for a day)
            os.kill(pid, signal.SIGKILL)


def test_what_happens_to_the_closing_command_changes_nothing():
    d = T.scratch("supervise_on_end_fails")
    for words in (["/no/such/program"], ["bash", "-c", "exit 9"], ["bash", "-c", "kill -KILL $$"]):
        p = supervised("echo out; exit 5", "--on-end", json.dumps(words), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, err = p.communicate(timeout=30)
        assert (p.returncode, out, err) == (5, "out\n", ""), f"the closing command {words} changed how the supervisor ended"
    try:
        # one that takes too long is ended when its time is over (30 seconds; one second here), with what it started
        note, t0 = os.path.join(d, "slow.txt"), time.time()
        p = patched("S.ON_END = 1.0", "--on-end", closing(note, E4, f"setsid sleep {E5} & sleep {E5}"), "--", "bash", "-c", "exit 5", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert p.wait(timeout=30) == 5 and time.time() - t0 < 10, "a closing command that does not end must not keep the supervisor"
        assert open(note).read() == "ran, 0 left\n" and gone(E5), "the closing command is ended after its time, with what it started"
    finally:
        for pid in ([p.pid] if p.poll() is None else []) + marks(E5):
            os.kill(pid, signal.SIGKILL)
    # not a command: refused before anything is started
    for bad in ("docker rm -f NAME", "[]", '["docker", 5]', '{"a": 1}'):
        r = subprocess.run([sys.executable, "-I", SUPERVISE, "--on-end", bad, "--", "bash", "-c", f"touch {d}/started"], capture_output=True, text=True, timeout=30)
        assert r.returncode == 1 and "JSON list" in r.stderr and r.stdout == "" and not os.path.exists(f"{d}/started"), f"--on-end {bad!r}: {r}"


def test_the_closing_command_is_not_kept_waiting_by_what_cannot_be_ended():
    # A command of another account (`sudo docker run`) cannot be ended by the supervisor, which gives such a process a
    # minute. Its container would run on for that minute if the closing command, which removes it, came after. Here such a
    # process is made up: one more descendant, which is there until the closing command has run.
    d = T.scratch("supervise_on_end_first")
    note = os.path.join(d, "note.txt")
    with open("/proc/sys/kernel/pid_max") as f:
        nobody = int(f.read()) + 1                                       # no process has this number: a signal to it does nothing
    setting = f"real = S.descendants\nS.descendants = lambda me: real(me) + ([] if os.path.exists({note!r}) else [{nobody}])"
    p = patched(setting, "--on-end", closing(note, E6), "--", "bash", "-c", f"setsid sleep {E6} & sleep {E6}", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert there(E6)
        t0 = time.time()
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=90) == -signal.SIGKILL
        assert time.time() - t0 < 10, f"the supervisor took {time.time() - t0:.0f} s: the closing command waited for a process that only it could end"
        assert open(note).read() == "ran, 0 left\n" and gone(E6), "what could be ended was ended before the closing command ran"
    finally:
        for pid in ([p.pid] if p.poll() is None else []) + marks(E6):
            os.kill(pid, signal.SIGKILL)


def test_the_files_named_for_it_are_removed_at_every_end():
    """--remove: a file that only the command needed and that must not stay (the environment of a session in a container).
    Removed when the command ended, at a stop, when the starter is gone and when the command could not be started; after
    the closing command, which finds the file still there; a file that is not there, or is a directory, is passed over."""
    d = T.scratch("supervise_remove")

    def files(name):
        paths = [os.path.join(d, f"{name}_{k}.json") for k in range(2)]
        for path in paths:
            with open(path, "w") as f:
                f.write("{}")
        os.makedirs(os.path.join(d, name + "_directory"), exist_ok=True)
        return paths, [w for path in paths + [os.path.join(d, name + "_absent"), os.path.join(d, name + "_directory")] for w in ("--remove", path)]

    try:
        # the command ended by itself; the closing command ran while the files were there
        (a, b), options = files("ended")
        note = os.path.join(d, "ended.txt")
        p = supervised(f"cat {a}; exit 3", *options, "--on-end", json.dumps(["bash", "-c", f"ls {a} {b} > {note} 2>&1"]), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, err = p.communicate(timeout=30)
        assert (p.returncode, out, err) == (3, "{}", ""), "the command read the file, and the supervisor ends as the command did"
        assert open(note).read().split() == [a, b], "the closing command ran before the files were removed"
        assert not os.path.exists(a) and not os.path.exists(b) and os.path.isdir(os.path.join(d, "ended_directory")), "both files are removed; a directory is left alone"
        # a stop
        (a, b), options = files("stopped")
        p = supervised(f"sleep {E7}", *options, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert there(E7) and os.path.exists(a)
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=30) == -signal.SIGKILL and not os.path.exists(a) and not os.path.exists(b) and gone(E7), "at a stop the files are removed"
        # the starter is gone (killed when the command is seen to run)
        (a, b), options = files("starter_gone")
        started = os.path.join(d, "started")
        code = (f"import subprocess, sys, time, os\n"
                f"subprocess.Popen([sys.executable, '-I', {SUPERVISE!r}, '--starter', str(os.getpid())] + {options!r} + ['--', 'bash', '-c', 'touch {started}; sleep {E8}'], start_new_session=True)\n"
                f"end = time.time() + 60\n"
                f"while not os.path.exists({started!r}) and time.time() < end:\n    time.sleep(0.05)\n"
                f"time.sleep(0.2)\nos.kill(os.getpid(), 9)\n")
        subprocess.run([sys.executable, "-c", code], timeout=90)
        assert os.path.exists(started) and gone(E8, 10), "the starter was killed, and its command went on"
        until = time.time() + 10
        while (os.path.exists(a) or os.path.exists(b)) and time.time() < until:
            time.sleep(0.05)
        assert not os.path.exists(a) and not os.path.exists(b), "the starter was killed: the files are removed all the same"
        # a command that cannot be started
        (a, b), options = files("not_started")
        r = subprocess.run([sys.executable, "-I", SUPERVISE, *options, "--", "/no/such/program"], capture_output=True, text=True, timeout=30)
        assert r.returncode == 127 and not os.path.exists(a) and not os.path.exists(b), f"a command that could not be started: {r}"
    finally:
        for pid in marks(E7) + marks(E8):
            os.kill(pid, signal.SIGKILL)


def test_a_file_is_removed_in_the_directory_it_lay_in_when_the_supervisor_began():
    """A run that is started again puts what a session left aside under another name (`t000.trace.attempt1`) and makes the
    session's directories anew under the old one. The supervisor of the earlier session ends some seconds after its
    examiner; by its PATH it then removed the file of the new session's environment, which the new session's container
    had not read yet. It removes the file in the directory it opened when it began: the earlier session's own."""
    d = T.scratch("supervise_remove_moved")
    net = os.path.join(d, "t000.trace", "net")
    os.makedirs(net)
    with open(os.path.join(net, "env.json"), "w") as f:
        f.write('{"of": "the earlier session"}')
    p = supervised(f"sleep {E9}", "--remove", os.path.join(net, "env.json"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert there(E9)
        os.rename(os.path.join(d, "t000.trace"), os.path.join(d, "t000.trace.attempt1"))      # the run is started again: the earlier trace is put aside,
        os.makedirs(net)                                                                        # and the new session writes its own file under the old path
        with open(os.path.join(net, "env.json"), "w") as f:
            f.write('{"of": "the new session"}')
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=30) == -signal.SIGKILL and gone(E9)
        assert os.path.exists(os.path.join(net, "env.json")) and open(os.path.join(net, "env.json")).read() == '{"of": "the new session"}', \
            "the supervisor of the earlier session removed the file of the new session, which lies under the path the earlier one had"
        assert not os.path.exists(os.path.join(d, "t000.trace.attempt1", "net", "env.json")), "the earlier session's own file, moved aside with its directory, is the one to remove"
        # a file whose directory is not there when the supervisor begins is removed by its path, as before
        late = os.path.join(d, "made_later", "env.json")
        q = supervised(f"mkdir -p {os.path.dirname(late)} && echo x > {late}", "--remove", late, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert q.wait(timeout=30) == 0 and os.path.isdir(os.path.dirname(late)) and not os.path.exists(late), "a file in a directory that was made later is removed by its path"
    finally:
        for pid in ([p.pid] if p.poll() is None else []) + marks(E9):
            os.kill(pid, signal.SIGKILL)


if __name__ == "__main__":
    T.main(globals())
