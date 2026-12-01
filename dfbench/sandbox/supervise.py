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
"""One session's own init.    supervise.py [--starter PID] [--grace SECONDS] [--on-end JSON] [--remove FILE]... [--] COMMAND [ARG...]

The examiner starts every session, and every gateway, through this program. It starts the command as its child, waits
for it, and ends as the command did (the same exit code; ended by the same signal). Meanwhile it is the "child
subreaper" of everything the command starts (prctl(2), PR_SET_CHILD_SUBREAPER): a process whose parent ends is handed
to this process, not to the machine's init. So whatever a process of the session does (a session of its own, a daemon's
double fork, an emptied environment), it stays a descendant of this process, and is found by that alone.

Every descendant is ended (SIGKILL)
  * when the command has ended: a session is over when its agent program ends, and nothing it started goes on;
  * when this process is told to stop (SIGTERM, SIGINT, SIGHUP): so the examiner ends a session at its time limit;
  * when the process that started this one is gone: no session, and no gateway, outlives its examiner.
With --grace the command itself is first asked to end (SIGTERM) and given that many seconds.

With --starter the process that starts this one says its own process number. Without it this process asks who its parent
is when it begins, and a starter that was gone by then (an examiner killed in the hundredths of a second this program
takes to start) goes unnoticed: the parent it finds is the machine's init, and the command would run on with nobody to
end it. With the number, a parent that is not that process means the starter is already gone: this process ends at
once, with exit code 1 and one line, and the command is not started. (The same where the process of that number lives
and is not the parent: something that waits stands between them, a wrapper that does not replace itself by this
program. Start this program directly.)

With --on-end a closing command is run once at the end, whatever brought the end about (the command ended, a stop, the
starter is gone). It is given as a JSON list of words (no shell reads it): '["docker", "rm", "-f", "NAME"]' removes the
container of a session whose command is `docker run`, for the container is no descendant of this process and would
go on without it. The closing command runs when every descendant has been ended that can be ended from here, and
before this process waits its minute for those that cannot: a command of another account (`sudo docker run`) ends when
its container is gone, not before. Its output is discarded, it is given 30 seconds, and nothing that happens to it
changes how this process ends.

With --remove (once for every file) a file is removed at the end, whatever brought the end about, also when the command
was never started: a file that only the command needed and that must not stay behind (the environment of a session in a
container, which the container's first process reads when it begins). After the closing command, so that nothing reads
the file any more. A file that is not there is passed over. The file's directory is opened when this process begins,
and the file is removed IN that directory, wherever its path leads by then: a run that is started again puts the
records of a session aside under another name and makes new ones under the old, and by its path the supervisor of
the earlier session, which ends some seconds after its examiner, removed the file of the NEW session.

The command is started as `subprocess` starts one, with this process's environment, directory and standard streams;
this process prints nothing. A sandboxed session cannot signal it (the sandbox confines a session's signals to the
session's own processes). Nothing here knows the benchmark: python3 and Linux are all it needs.
"""
import ctypes
import json
import os
import resource
import signal
import subprocess
import sys
import time

PR_SET_CHILD_SUBREAPER, PR_SET_DUMPABLE = 36, 4
STOP = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
ON_END = 30.0                    # seconds the closing command is given
ON_END_FIRST = 1.0               # seconds given, before it runs, to the end of what can be ended from here


def children_of(pid):
    """The children of one process, from the kernel's own list (one small file per thread). None: this kernel keeps no such list."""
    try:
        out = []
        for tid in os.listdir(f"/proc/{pid}/task"):
            with open(f"/proc/{pid}/task/{tid}/children") as f:
                out += [int(x) for x in f.read().split()]
        return out
    except FileNotFoundError:                                            # the process is gone; or the kernel has no such file
        return [] if os.path.exists(f"/proc/self/task/{os.getpid()}/children") else None
    except (OSError, ValueError):
        return []


def descendants(root):
    """The processes whose chain of parents leads to `root`. Read from the kernel's lists of children where it keeps them:
    that takes microseconds, where reading every process of the machine takes long enough for a process that forks on
    and on to be somewhere else when the list is done."""
    kids = children_of(root)
    if kids is None:
        return every_descendant(root)
    out, todo = [], list(kids)
    while todo:
        pid = todo.pop()
        out.append(pid)
        todo += children_of(pid) or []
    return out


def every_descendant(root):
    """The same from the parent each process of the machine names: slower, and complete."""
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
                stat = f.read()
            parent = int(stat[stat.rindex(b")") + 2:].split()[1])        # after "(the program's name)": state, parent, ...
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


def end_all(me, child=None, within=60.0):
    """End every descendant, again and again without a pause until none is left: a process that was being started while
    the others were ended is found the next time round, and one that forks on and on cannot run ahead of a list that
    takes microseconds. The kernel's lists can miss a process that is just being made, so "none left" is asked once more
    of every process of the machine. Given up after a minute (a process the kernel itself cannot end, or one of another
    account, which this process may not end).
    -> the status of `child` if it ended here, else None."""
    status, until = None, time.time() + within
    while time.time() < until:
        found = descendants(me) or every_descendant(me)
        if not found:
            break
        for pid in found:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        st = reap(child)
        status = st if st is not None else status
    return status


def close_with(words, watched):
    """Run the closing command (--on-end) and wait for it, ON_END seconds at most: one that has not ended by then is
    ended with whatever else is left (end_all, which follows). Its output goes nowhere, and whatever happens to it (it
    cannot be started, it fails, it takes too long) changes nothing here."""
    try:
        p = subprocess.Popen(words, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             preexec_fn=lambda: signal.pthread_sigmask(signal.SIG_UNBLOCK, watched))
    except (OSError, ValueError):
        return
    until = time.time() + ON_END
    while time.time() < until:
        try:
            if os.waitpid(p.pid, os.WNOHANG)[0]:                         # its own status only: the command's, if it ends now, is taken afterwards
                return
        except ChildProcessError:
            return
        signal.sigtimedwait({signal.SIGCHLD}, 0.2)


def kept(paths):
    """The files that are to be removed at the end (--remove) -> [(its directory, opened now; its name there; its path)].
    The directory is None where it cannot be opened now: the file is then removed by its path."""
    out = []
    for path in paths:
        try:
            where = os.open(os.path.dirname(path) or ".", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        except OSError:
            where = None
        out.append((where, os.path.basename(path), path))
    return out


def clear(files):
    """Remove the files that were to be removed at the end (kept()), each in the directory that was opened for it when
    this process began; one that is not there, or is no file, is passed over."""
    for where, name, path in files:
        try:
            if where is None:
                os.unlink(path)
            else:
                os.unlink(name, dir_fd=where)
        except OSError:
            pass


def end_as(status):
    """End this process as the command ended: the same exit code, or the same signal."""
    if status is None or os.WIFSIGNALED(status):
        sig = signal.SIGKILL if status is None else os.WTERMSIG(status)   # (ended from here: as the examiner's own kill would have ended it)
        try:
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))             # the signal is passed on, not a second core file
            ctypes.CDLL(None).prctl(PR_SET_DUMPABLE, 0, 0, 0, 0)         # (nor a second report to the machine's crash handler)
            if sig != signal.SIGKILL:
                signal.signal(sig, signal.SIG_DFL)
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {sig})
            os.kill(os.getpid(), sig)
            time.sleep(1)
        except (OSError, ValueError):
            pass
        os._exit(128 + sig)
    os._exit(os.WEXITSTATUS(status))


def main(argv):
    grace, on_end, starter, remove = 0.0, None, None, []
    while argv and argv[0].startswith("--"):
        if argv[0] == "--":
            argv = argv[1:]
            break
        if argv[0] == "--grace" and len(argv) > 1:
            grace, argv = float(argv[1]), argv[2:]
            continue
        if argv[0] == "--starter" and len(argv) > 1 and argv[1].isdecimal():
            starter, argv = int(argv[1]), argv[2:]
            continue
        if argv[0] == "--remove" and len(argv) > 1:
            remove, argv = remove + [argv[1]], argv[2:]
            continue
        if argv[0] == "--on-end" and len(argv) > 1:
            try:
                on_end = json.loads(argv[1])
            except ValueError:
                on_end = None
            if not (isinstance(on_end, list) and on_end and all(isinstance(w, str) for w in on_end)):
                sys.exit("supervise: --on-end takes a command as a JSON list of words, such as '[\"docker\", \"rm\", \"-f\", \"NAME\"]'")
            argv = argv[2:]
            continue
        sys.exit(__doc__)
    if not argv:
        sys.exit(__doc__)
    me, parent, remove = os.getpid(), os.getppid(), kept(remove)
    if starter is not None and parent != starter:                        # (asked first: whoever is the parent now is not the process that started this one)
        clear(remove)
        sys.exit(f"supervise: the process that started this one ({starter}) is gone, or is not the parent of this process: {argv[0]} is not started")
    starter = parent
    if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        sys.exit("supervise: this kernel cannot hand a session's orphaned processes to its supervisor (prctl PR_SET_CHILD_SUBREAPER)")
    watched = {signal.SIGCHLD, *STOP}
    signal.pthread_sigmask(signal.SIG_BLOCK, watched)                    # taken below, one at a time; the command starts with none blocked
    try:
        child = subprocess.Popen(argv, preexec_fn=lambda: signal.pthread_sigmask(signal.SIG_UNBLOCK, watched)).pid
    except OSError as ex:
        clear(remove)
        os.write(2, f"supervise: cannot start {argv[0]}: {ex}\n".encode())
        os._exit(127)
    status, stop = None, False
    while status is None and not stop:
        got = signal.sigtimedwait(watched, 2.0)                          # a child ended, a stop, or two seconds went by
        stop = (got is not None and got.si_signo != signal.SIGCHLD) or os.getppid() != starter
        status = reap(child)
    if status is None and grace > 0:                                     # asked to end by itself first
        try:
            os.kill(child, signal.SIGTERM)
        except OSError:
            pass
        until = time.time() + grace
        while status is None and time.time() < until:
            signal.sigtimedwait({signal.SIGCHLD}, 0.2)
            status = reap(child)
    if on_end is None:
        ended = end_all(me, child)
        clear(remove)
    else:
        # What can be ended from here is ended in a moment. A command of another account cannot be (measured with
        # `sudo docker run`: a minute went by, and the container ran on all the while), so the closing command is not
        # kept waiting for it: it removes the container, the rest then ends by itself, and is waited for as always.
        first = end_all(me, child, ON_END_FIRST)
        close_with(on_end, watched)
        clear(remove)                                                    # (before the wait that follows, which whoever stopped this process may cut short)
        ended = end_all(me, child)                                       # also the closing command, if its time was over, and what it left
        ended = first if first is not None else ended
    end_as(status if status is not None else ended)


if __name__ == "__main__":
    main(sys.argv[1:])
