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
"""The first process of a session's container.

    init.py [--env FILE] [--umask OCTAL] [--one-stream] [--ends-at EPOCH] [--port PORT] [--socket PATH] -- CMD [ARG...]

A container's first process has duties no other process can take over. This program does them and nothing else:
  * It starts CMD as its child, with its own standard streams, environment and directory, and it ends as CMD ended:
    the same exit code, or 128 + n when signal n ended CMD. When the first process ends, the kernel ends every process
    that is left in the container.
  * Every process whose parent has ended is handed to it. It takes their exit statuses while CMD runs, so that none
    stays in the process table for the hours a session lasts.
  * The kernel gives a first process only the signals it has asked for. SIGTERM, SIGINT and SIGHUP are passed on to CMD's
    process group; ten seconds later everything that still runs is ended (SIGKILL).
With --port it first opens the session's way to its gateway: connections to 127.0.0.1:PORT inside the container are
passed on to the socket file (--socket, default /run/dfb/gateway.sock), behind which the gateway listens outside the
container. That is relay.py, which lies beside this file, in a thread of this process; it listens before CMD starts.
With --ends-at the container ends itself: at that time (whole seconds since 1970) this process ends, as if CMD had
been ended, and the kernel ends everything that is left in the container. The examiner ends a session at its time
limit and removes the container; it names a time some minutes after that, which is reached only when the examiner and
the session's supervisor are both gone (an examiner's own container that was killed outright). Nothing else ended the
container then: it ran on without a limit, on a core that the next examiner gave to another session. The time is
turned into a wait when this process begins, so a clock that is set meanwhile neither ends a session early nor lets
it run on. A time that is over when this process begins: one line, code 127, CMD is not started.

How CMD is started, where it is not to start as this process did:
  --env FILE     CMD's environment is what the file holds, a JSON object of names and values, and nothing else: none of
                 the container's own variables (Docker gives a first process HOSTNAME, HOME and a PATH) reaches CMD. So
                 no value of a session's environment stands on a command line, where every account of the machine reads
                 it in the list of processes: the address of the session's gateway is one of them.
  --umask OCTAL  the file mode mask CMD starts with (the examiner's: the files a session makes then get the modes they
                 get without a container, where a container has Docker's own mask).
  --one-stream   CMD's standard error is its standard output. One stream leaves the container, whole and in the order
                 it was written; Docker carries two streams apart and its command puts them together again piece by
                 piece (of 400 lines one process wrote in turn, a long record and a short notice, 219 arrived with a
                 notice in the middle of a record).

CMD gets a process group of its own and the signals of a command started without this program. This program prints
nothing to standard output, which is the session's record. If the file of the environment cannot be read or holds
anything else, if the way to the gateway cannot be opened (the port is taken, the socket file is not there) or CMD
cannot be started, it says so in one line on standard error and ends with code 127; CMD is not started without its
environment or its gateway.

It works as an ordinary process too (the tests run it so): then it asks the kernel for the orphans of what it started
(prctl(2), PR_SET_CHILD_SUBREAPER), and it ends what CMD left running itself, as the kernel would have.

It runs outside the session's sandbox (without --env: with the session's environment), so it must load nothing from a
place a session can write: start it as `python3 -I init.py ...` (no PYTHONPATH, no directory of the account), as the
examiner does. Started without -I it starts itself again with it before it loads anything more; what the interpreter
loaded by itself when it started (a .pth file of an installation may import a module, which is looked for along
PYTHONPATH first) was loaded by then, and only -I keeps that out. python3 and Linux are all it needs.
"""
import os
import sys

if __name__ == "__main__" and not sys.flags.isolated:                    # before anything else is loaded
    try:
        os.execv(sys.executable, [sys.executable, "-I"] + sys.argv)
    except OSError:
        pass

import importlib.util
import json
import signal
import stat
import time

sys.dont_write_bytecode = True                                           # it writes nothing, not even beside relay.py
HERE = os.path.dirname(os.path.abspath(__file__))
PR_SET_CHILD_SUBREAPER = 36
STOP = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
GRACE = 10.0                     # seconds between a stop that was passed on and the end of everything
SOCKET = "/run/dfb/gateway.sock"
# CMD starts with the signals of a command started without this program: those that Python set to "ignore" for itself
# when it started are set back (as subprocess does), and the ones watched here are not blocked for CMD.
SET_BACK = [s for s in (signal.SIGPIPE, getattr(signal, "SIGXFZ", None), getattr(signal, "SIGXFSZ", None)) if s is not None]


def _fail(what):
    os.write(2, f"init: {what}\n".encode())
    os._exit(127)


def _relay():
    """relay.py beside this file, loaded by its place: no search path decides what runs in this process."""
    spec = importlib.util.spec_from_file_location("relay", os.path.join(HERE, "relay.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _environment(path):
    """What the file of CMD's environment holds: {name: value}. ValueError when it is anything else."""
    with open(path, "rb") as f:
        env = json.loads(f.read())
    if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) and k and "=" not in k and "\0" not in k + v for k, v in env.items()):
        raise ValueError("it is not one JSON object of names and values")
    return env


def _found(name, env):
    """A program that is named without a directory: where it is along the PATH that CMD itself is given, as a shell finds
    it. None: nowhere."""
    for d in (env.get("PATH") or os.defpath).split(os.pathsep):
        path = os.path.join(d or ".", name)
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def descendants(root):
    """The processes whose chain of parents leads to `root`, from the parent that each process of the container names."""
    children = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return []
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as f:
                text = f.read()
            parent = int(text[text.rindex(b")") + 2:].split()[1])        # after "(the program's name)": state, parent, ...
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(parent, []).append(int(name))
    out, todo = [], [root]
    while todo:
        for pid in children.get(todo.pop(), ()):
            out.append(pid)
            todo.append(pid)
    return out


def reap(child=None):
    """Take the exit status of every child that has ended (also of those handed to this process).
    -> the status of `child` if it was among them, else None."""
    status = None
    while True:
        try:
            pid, st = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            break
        if pid == child:
            status = st
    return status


def end_all(me, child=None):
    """End every process that descends from this one (SIGKILL), again until none is left: one that was being started
    while the others were ended is found the next time round. Given up after twenty seconds. For a process that is not
    the first of a container: there the kernel ends them all, at once and without fail, when the first process ends.
    -> the status of `child` if it ended here, else None."""
    status, until = None, time.monotonic() + 20
    while me != 1 and time.monotonic() < until:
        found = descendants(me)
        if not found:
            break
        for pid in found:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        st = reap(child)
        status = st if st is not None else status
        time.sleep(0.005)
    return status


def main(argv):
    port, sock, given, mask, one, ends_at = None, SOCKET, None, None, False, None
    while argv and argv[0] != "--":
        if len(argv) > 1 and argv[0] == "--port" and argv[1].isdecimal() and 0 < int(argv[1]) < 65536:
            port, argv = int(argv[1]), argv[2:]
        elif len(argv) > 1 and argv[0] == "--socket":
            sock, argv = argv[1], argv[2:]
        elif len(argv) > 1 and argv[0] == "--env":
            given, argv = argv[1], argv[2:]
        elif len(argv) > 1 and argv[0] == "--umask" and 0 < len(argv[1]) <= 4 and not argv[1].strip("01234567"):
            mask, argv = int(argv[1], 8), argv[2:]
        elif argv[0] == "--one-stream":
            one, argv = True, argv[1:]
        elif len(argv) > 1 and argv[0] == "--ends-at" and argv[1].isascii() and argv[1].isdecimal() and len(argv[1]) < 12:
            ends_at, argv = int(argv[1]), argv[2:]
        else:
            break
    if len(argv) < 2 or argv[0] != "--":
        os.write(2, b"init: usage: init.py [--env FILE] [--umask OCTAL] [--one-stream] [--ends-at EPOCH] [--port PORT] [--socket PATH] -- CMD [ARG...]\n")
        os._exit(2)
    cmd, me, env = argv[1:], os.getpid(), os.environ
    last = None
    if ends_at is not None:
        if time.time() >= ends_at:
            _fail(f"the time at which this container was to end (--ends-at {ends_at}) is over: {cmd[0]} is not started")
        last = time.monotonic() + (ends_at - time.time())                # by the clock that is never set: the wait, not the hour
    if given is not None:
        try:
            env = _environment(given)
        except (OSError, ValueError) as ex:                              # (never a word of what the file holds: the reason names the place of the fault at most)
            _fail(f"the environment of the command cannot be taken from {given}: {(str(ex).splitlines() or [type(ex).__name__])[0][:300]}")
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)                        # (a starter may have left it ignored: the kernel would then throw CMD's exit status away)
    watched = {signal.SIGCHLD, *STOP}
    before = signal.pthread_sigmask(signal.SIG_BLOCK, watched)           # taken below, one at a time; a thread started from here on leaves them to this one
    if me != 1:                                                          # not a container's first process: orphans are handed to it only when it asks
        try:
            import ctypes
            ctypes.CDLL(None).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
        except (ImportError, OSError):
            pass
    if port is not None:
        try:
            if not stat.S_ISSOCK(os.stat(sock).st_mode):
                raise OSError(f"{sock} is not a socket")
            relay = _relay()
            relay.in_thread(relay.listen_tcp("127.0.0.1", port), relay.to_unix(sock))      # it listens from this line on: CMD's first call is not too early
        except Exception as ex:
            _fail(f"no way to the gateway (127.0.0.1:{port} to {sock}): {ex}")
    program = cmd[0] if "/" in cmd[0] else _found(cmd[0], env)
    if program is None:
        _fail(f"cannot start {cmd[0]}: no program of that name is on the command's PATH")
    if mask is not None:
        os.umask(mask)                                                   # (this process makes no file)
    try:
        child = os.posix_spawn(program, cmd, env, file_actions=[(os.POSIX_SPAWN_DUP2, 1, 2)] if one else None, setpgroup=0, setsigmask=before, setsigdef=SET_BACK)
    except (OSError, ValueError) as ex:
        _fail(f"cannot start {cmd[0]}: {ex}")
    status, end_at = None, None
    while status is None:
        left = min([2.0] + [max(0.0, t - time.monotonic()) for t in (end_at, last) if t is not None])
        got = signal.sigtimedwait(watched, left)                         # a child ended, a stop, or the time went by
        if got is not None and got.si_signo != signal.SIGCHLD:
            try:
                os.killpg(child, got.si_signo)
            except OSError:
                pass
            end_at = end_at or time.monotonic() + GRACE
        status = reap(child)
        if status is None and any(t is not None and time.monotonic() >= t for t in (end_at, last)):      # ten seconds after a stop; or the time named with --ends-at,
            status = end_all(me, child)                                  # when nobody outside has ended this container. (The first process of a container ends
            break                                                        # instead, as if CMD had been ended: the kernel then ends CMD with all the rest)
    end_all(me)                                                          # what CMD left running
    if status is None or os.WIFSIGNALED(status):
        os._exit(128 + (signal.SIGKILL if status is None else os.WTERMSIG(status)))
    os._exit(os.WEXITSTATUS(status))


if __name__ == "__main__":
    main(sys.argv[1:])
