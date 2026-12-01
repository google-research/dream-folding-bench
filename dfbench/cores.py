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
"""One physical core per session, also when several runs are started side by side on one machine.

    pool = CorePool()                      # the session cores of this machine (config.SESSION_CORES)
    core, lock = pool.acquire(priority)    # blocks until a core is free; `core` are its hardware threads
    ...                                    # one session
    pool.release(core, lock)

A core is held through locks on files: the kernel frees a lock when its holder ends, however it ends, so a run that is
killed leaves no core taken. A core is locked in TWO places, and a session has it only with both: one place for the whole
machine (`/tmp/dfb_locks`, or the directory DFB_LOCKS names), so that every `dfb` process of the machine shares the
pool whatever its runs directory is; and `<RUNS>/.locks`, so that containers, each of which has a /tmp of its own, share
it when they mount the same runs directory. Containers with different runs directories on one machine see neither of
each other's locks: give them different ranges of cores (SESSION_CORES_FROM), or the same DFB_LOCKS directory mounted.

Inside one process many runs may wait for cores at once (a job file with dozens of runs). They are served in the order
of their priority (the place of the run in the job file), so that runs finish one after the other instead of all at the
end; and only one waiting thread at a time looks whether another process has given a core back.

A lock says who holds a core among the live `dfb` processes. A session's container can outlive its examiner (one that
was killed together with its supervisors): its lock is gone and it still computes. So a core is also passed over while
a session container of this benchmark runs on one of its threads (container.busy_cpus: Docker is asked, a few seconds
apart at most; where it does not answer, the locks alone decide).
"""
import bisect
import contextlib
import errno
import fcntl
import os
import random
import sys
import threading
import time

from . import config as C


MACHINE = "/tmp/dfb_locks"                           # the same for every process of a machine, whatever its TMPDIR
ASK_AGAIN = 5.0                                      # seconds for which one answer about the machine's session containers is taken as still true


def session_containers():
    """The processor numbers on which a session container of this benchmark runs right now (container.busy_cpus: the live
    containers that carry the benchmark's label, whoever started them). -> a set; empty where Docker does not answer or
    is not there, and where nothing can be asked."""
    try:
        from . import container
        ask = getattr(container, "busy_cpus", None)
        return {int(x) for x in ask()} if ask else set()
    except Exception:                                                    # (whatever Docker's answer was: a pool that cannot ask goes by its locks, as before)
        return set()


class NoPlace(OSError):
    """A place for locks cannot be made or written."""


class CorePool:
    def __init__(self, cores=None, lock_dir=None, machine_dir=None, busy=None):
        """lock_dir: the runs directory's own place for the locks (default: <RUNS>/.locks). machine_dir: the place for the
        whole machine (default: DFB_LOCKS, else /tmp/dfb_locks); "" for none (tests that stand for several machines).
        busy: what says on which processor numbers a session container runs (default: session_containers)."""
        self.cores = [list(c) for c in (cores if cores is not None else C.SESSION_CORES)]
        self._busy = session_containers if busy is None else busy
        self._seen = (None, set())                   # (when the containers were last asked about, the processor numbers they ran on)
        self.dir = lock_dir or os.path.join(C.RUNS, ".locks")
        machine = (os.environ.get("DFB_LOCKS") or MACHINE) if machine_dir is None else machine_dir
        self.dirs = []                                   # [(directory, is it the machine's)]: made when a core is first taken, not before
        for d, shared in ((machine, True), (self.dir, False)):
            if d and os.path.realpath(d) not in [os.path.realpath(x) for x, _ in self.dirs]:
                self.dirs.append((d, shared))
        self._cv = threading.Condition()             # the threads of this process take cores one at a time
        self._held = set()                           # first thread of each core a session of this process holds
        self._waiting = []                           # priorities of the threads that wait
        self._looking = False                        # a thread is the one that looks at the other processes' locks
        self._said = set()                           # places that cannot be used, and cores that are passed over, said once

    @staticmethod
    def _open(d, shared, core, make):
        """The lock file of a core in one place, opened. -> file descriptor; None if it is not there and is not to be made.
        The files and their directory are every user's (another user's run must be able to take cores too), whatever the
        umask of this process is. A file that exists is opened as it is: in a directory like /tmp the kernel refuses to
        open another user's file with the flag that would create it."""
        path = os.path.join(d, f"core_{core[0]}")
        for _ in range(4):
            try:
                return os.open(path, os.O_RDWR)
            except FileNotFoundError:
                if not make:
                    return None
            try:
                if not os.path.isdir(d):
                    os.makedirs(d, exist_ok=True)
                    try:
                        os.chmod(d, 0o1777 if shared else 0o777)
                    except OSError:
                        pass                                             # made by another user at the same moment: theirs to set
                fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o666)
            except FileExistsError:
                continue                                                 # made by another process meanwhile: opened the next time round
            except OSError as ex:
                raise NoPlace(ex.errno, ex.strerror, d) from ex          # the place cannot be made or written (not: a lock that is there and closed)
            os.fchmod(fd, 0o666)
            return fd
        raise OSError(errno.EBUSY, "the lock file appears and disappears", path)

    def _try(self, core, make=True):
        """Lock the core in every place, or in none. -> the locks (file descriptors), or None: another session holds it.
        make=False (only asking): a place that does not exist yet is not made; nobody holds a lock there.
        Only a lock that is held means "taken". Anything else that goes wrong is an error and is said: a run that waited
        for a core it can never get would wait without a word."""
        fds = []
        try:
            for d, shared in self.dirs:
                try:
                    fd = self._open(d, shared, core, make)
                except OSError as ex:
                    if shared and isinstance(ex, NoPlace):               # no place for the whole machine (a /tmp that cannot be written, a directory
                        if d not in self._said:                          # another account made for itself): the runs directory's place alone, and that is said
                            self._said.add(d)
                            print(f"dfb: no lock can be made in {d} ({ex.strerror}): the cores of this machine are shared only among runs under the same "
                                  f"runs directory; DFB_LOCKS names another place for the whole machine", file=sys.stderr, flush=True)
                        continue
                    raise RuntimeError(f"the lock of core {core[0]} cannot be opened ({os.path.join(d, 'core_%d' % core[0])}: {ex.strerror}). Without it nobody "
                                       f"can tell whether the core is free. If the file is another user's and closed to you, have it removed, or name another "
                                       f"place with DFB_LOCKS.") from ex
                if fd is None:
                    continue                                             # only asking, and nobody has ever taken this core there
                fds.append(fd)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as ex:
                    if ex.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
                        for f in fds:
                            os.close(f)
                        return None
                    raise RuntimeError(f"the lock of core {core[0]} cannot be taken ({os.path.join(d, 'core_%d' % core[0])}: {ex.strerror}); "
                                       f"does the file system of that directory have file locks? DFB_LOCKS names another place") from ex
        except BaseException:
            for f in fds:
                try:
                    os.close(f)
                except OSError:
                    pass
            raise
        return fds

    def _in_use(self, core, since, say=False):
        """Does a session container of this benchmark run on a thread of this core, whose lock is free? Then the examiner
        that held the core is gone without its container (killed together with its supervisors), or keeps its locks in
        other places; the container computes on until its own time is over or its run is started again, and a session
        given the core would share it. One answer of Docker serves for a few seconds. An answer from before `since`
        (when the caller began to look) is not believed where it says that the core is in use: the session that held
        it may have ended since, and its container is removed before its lock is given back.
        say: tell once, on standard error, that the core is passed over and how to see why."""
        at, threads = self._seen
        if at is None or not 0 <= time.monotonic() - at < ASK_AGAIN or (at < since and threads & set(core)):
            threads = set(self._busy())
            self._seen = (time.monotonic(), threads)
        if not threads & set(core):
            self._said.discard(("core", core[0]))
            return False
        if say and ("core", core[0]) not in self._said:
            self._said.add(("core", core[0]))
            print(f"dfb: core {core[0]} is passed over: a session container of this benchmark runs on it, and no run that shares these locks holds the core (left by "
                  f"an examiner that was killed, or started by a dfb that keeps its locks elsewhere; `docker ps --filter label=dfb=1` shows it). It ends at its "
                  f"own time, or when its run is started again.", file=sys.stderr, flush=True)
        return True

    def _scan(self):
        began = time.monotonic()
        for core in self.cores:
            if core[0] in self._held:
                continue
            fd = self._try(core)
            if fd is not None:
                if self._in_use(core, began, say=True):                  # (asked with the lock held: no other pool takes the core meanwhile)
                    for f in fd:
                        os.close(f)
                    continue
                self._held.add(core[0])
                return core, fd
        return None

    def _one_is_free(self):
        """Is there a core that nobody holds (this process or another) and no session container runs on? Nothing is taken."""
        began = time.monotonic()
        for core in self.cores:
            if core[0] in self._held:
                continue
            fd = self._try(core, make=False)
            if fd is not None:
                for f in fd:
                    os.close(f)
                if not self._in_use(core, began):
                    return True
        return False

    def acquire(self, priority=0):
        """-> (hardware threads of a free core, the lock). Waits until a core is free; among the waiting threads of this
        process the smallest priority goes first."""
        with self._cv:
            bisect.insort(self._waiting, priority)
            try:
                while True:
                    if priority <= self._waiting[0] and len(self._held) < len(self.cores):
                        got = self._scan()
                        if got:
                            return got
                    if not self._looking:                                # cores another process holds come back without a word: ONE waiting thread
                        self._looking = True                             # looks again every second or two, and wakes the others only when a core is free
                        try:
                            self._cv.wait(1.0 + random.random())
                            if priority > self._waiting[0] and len(self._held) < len(self.cores) and self._one_is_free():
                                self._cv.notify_all()
                        finally:
                            self._looking = False
                            self._cv.notify()
                    else:
                        self._cv.wait(120.0)
            finally:
                self._waiting.pop(bisect.bisect_left(self._waiting, priority))
                self._cv.notify_all()

    def release(self, core, fd):
        try:
            for f in fd:
                try:
                    os.close(f)                                          # closing gives the lock back
                except OSError:
                    pass
        finally:
            with self._cv:
                self._held.discard(core[0])
                self._cv.notify_all()

    @contextlib.contextmanager
    def lease(self, priority=0):
        core, fd = self.acquire(priority)
        try:
            yield core
        finally:
            self.release(core, fd)

    def free(self):
        """How many cores of the pool nobody holds right now and no session container runs on (for `dfb doctor` and the
        fleet's view of a node)."""
        n, began = 0, time.monotonic()
        with self._cv:
            for core in self.cores:
                if core[0] in self._held:
                    continue
                fd = self._try(core, make=False)
                if fd is not None:
                    for f in fd:
                        os.close(f)
                    n += not self._in_use(core, began)
        return n
