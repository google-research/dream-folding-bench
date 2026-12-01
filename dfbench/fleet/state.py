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
"""The scheduler's directory: what it knows, written down after every step.

    st = State(directory)
    st.lock()                              # one scheduler per state: a second one is refused
    data = st.load()                       # {} when there is none yet
    st.save(data)                          # the file is whole at every moment
    st.event("start", run="r1", node="n01")

    <state>/state.json     the runs and their parts, what each node last said, the limits' clocks, where runs come home and how
    <state>/events.jsonl   every step, one JSON line each; only ever appended to
    <state>/errors.log     the traceback of a round that failed
    <state>/lock           held by the scheduler at work on this state; says who it is
    <state>/requests/      what other commands ask of a scheduler at work (stop, requeue, collect)
    <state>/incoming/      archives and unpacked runs on their way in, before they are verified
    <state>/arrivals/      a note for every run that is in its place at home while its node has yet to be told (collect.bring)
    <state>/aside/         what was at home under a run's name when the run came home (never removed by the fleet)

The state is a record, not the truth: the truth is in the runs' own files on the nodes and at home, and a scheduler that
starts asks the nodes instead of trusting this file (scheduler.py).
"""
import fcntl
import json
import os
import socket
import threading
import time


def stamp(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


class State:
    def __init__(self, directory):
        self.dir = os.path.abspath(directory)
        self._fd = None
        self.left = set()                                                # the requests that lay here when this process took the lock (lock())

    def path(self, *names):
        return os.path.join(self.dir, *names)

    # ---- one scheduler per state
    def lock(self):
        """Take the state for this process, or end with who has it. The kernel frees the lock when its holder ends, however
        it ends, so no lock is ever left behind."""
        os.makedirs(self.dir, exist_ok=True)
        fd = os.open(self.path("lock"), os.O_RDWR | os.O_CREAT, 0o644)
        for _ in range(10):                                              # a command that only looks who holds the lock has it for a moment: try again
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                time.sleep(0.2)
        else:
            who = self._who(fd)
            os.close(fd)
            raise SystemExit(f"another scheduler works on this state ({self.dir}): process {who.get('pid', '?')} on {who.get('host', '?')} since {who.get('since', '?')}. "
                             f"`dfb fleet status --state {self.dir}` shows what it does, `dfb fleet stop --state {self.dir}` ends it; "
                             "for other runs beside it, give this one another --state (each state counts the limits of the nodes file over its own runs only: "
                             "runs that share a limit belong in one state).")
        os.ftruncate(fd, 0)
        os.write(fd, json.dumps(dict(pid=os.getpid(), host=socket.gethostname(), since=stamp())).encode())
        self._fd = fd
        # What other commands asked of the scheduler that held this state before, and that it ended without reading. A
        # request to end "the scheduler" among them was for that one (scheduler.requests).
        self.left = {path for path, _ in self.pending()}

    def unlock(self):
        if self._fd is not None:
            try:
                os.ftruncate(self._fd, 0)
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None

    @staticmethod
    def _who(fd):
        try:
            return json.loads(os.pread(fd, 4096, 0).decode() or "{}")
        except (OSError, ValueError):
            return {}

    def holder(self):
        """Who works on this state now: {"pid", "host", "since"}; None when nobody does."""
        try:
            fd = os.open(self.path("lock"), os.O_RDONLY)
        except OSError:
            return None
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except OSError:
                return self._who(fd) or {"pid": "?"}
            fcntl.flock(fd, fcntl.LOCK_UN)
            return None
        finally:
            os.close(fd)

    # ---- what is known
    def load(self):
        try:
            with open(self.path("state.json")) as f:
                return json.load(f)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as ex:
            raise SystemExit(f"{self.path('state.json')} cannot be read ({ex}). Move it away to start from what the nodes and the runs at home say; "
                             f"{self.path('events.jsonl')} has every step that was taken.")

    def save(self, data):
        """Write the state so that the file is whole at every moment: a new file beside it, forced to the disk, put in its
        place in one step. The name of the new file is this process's and thread's own."""
        os.makedirs(self.dir, exist_ok=True)
        tmp = self.path(f"state.json.{os.getpid()}.{threading.get_ident()}.tmp")
        with open(tmp, "w") as f:
            json.dump(data, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path("state.json"))

    def event(self, kind, **fields):
        os.makedirs(self.dir, exist_ok=True)
        with open(self.path("events.jsonl"), "a") as f:
            f.write(json.dumps(dict(t=stamp(), event=kind, **fields)) + "\n")

    def error(self, text):
        os.makedirs(self.dir, exist_ok=True)
        with open(self.path("errors.log"), "a") as f:
            f.write(f"---- {stamp()}\n{text.rstrip()}\n")

    # ---- what other commands ask of the scheduler at work
    def request(self, **what):
        """Leave a request for the scheduler that holds this state. -> its file (gone when the request has been dealt with)."""
        d = self.path("requests")
        os.makedirs(d, exist_ok=True)
        name = f"{time.time_ns()}_{os.getpid()}.json"
        with open(os.path.join(d, name + ".tmp"), "w") as f:
            json.dump(what, f)
        os.replace(os.path.join(d, name + ".tmp"), os.path.join(d, name))
        return os.path.join(d, name)

    def pending(self):
        """-> [(file, request)] in the order they were made."""
        d, out = self.path("requests"), []
        try:
            names = sorted(n for n in os.listdir(d) if n.endswith(".json"))
        except OSError:
            return out
        for n in names:
            try:
                with open(os.path.join(d, n)) as f:
                    out.append((os.path.join(d, n), json.load(f)))
            except (OSError, ValueError):
                out.append((os.path.join(d, n), {}))
        return out

    def dealt(self, path):
        try:
            os.remove(path)
        except OSError:
            pass
