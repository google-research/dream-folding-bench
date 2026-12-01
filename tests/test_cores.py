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
"""One physical core per session, whoever starts the sessions (cores.py).

    python -m pytest tests/test_cores.py        or        python tests/test_cores.py

A core is held through locks on files in two places: one for the whole machine, one in the runs directory. So the rule
holds within one run, between the runs of one command, between commands started side by side as separate processes
whatever their runs directories are, and between containers that share a runs directory. Checked first on the pool alone
(made-up cores, no session; also that a core another process gives back goes to the run that is first in line), then
with real sessions: every session of two runs started side by side notes the hardware threads it is bound to and when
it worked, and no two that worked at the same time had a thread in common. A lock is gone with its holder; a session's
container can outlive it. So a core is also passed over while a session container of the benchmark runs on it: checked
on the pool with a stand-in for what Docker says. And the examiner's own work (scoring, the gateways, the evaluators'
reports) stays off the session cores: a `dfb run` binds itself to the threads the machine keeps for everything else.
"""
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import config as C  # noqa: E402
from dfbench import cores  # noqa: E402

MADE_UP = [[900, 964], [901, 965]]                                       # two "cores": the pool only names them, it binds nothing
HOLD = r'''
import os, sys, time
from dfbench import cores
pool = cores.CorePool(cores=[[900, 964], [901, 965]], lock_dir=sys.argv[1], machine_dir=sys.argv[2])
for _ in range(int(sys.argv[3])):
    core, lock = pool.acquire()
    start = time.time()
    print("HELD", core[0], flush=True)
    time.sleep(float(sys.argv[4]))
    end = time.time()
    pool.release(core, lock)
    print("TIMES", core[0], start, end, flush=True)
'''


def places(name):
    """A place for the locks of a runs directory and one for the whole machine, both the test's own."""
    d = T.scratch(name)
    return os.path.join(d, "runs", ".locks"), os.path.join(d, "machine")


def made_up(runs, machine):
    return cores.CorePool(cores=MADE_UP, lock_dir=runs, machine_dir=machine)


def holder(runs, machine, times, seconds):
    return subprocess.Popen([sys.executable, "-c", HOLD, runs, machine, str(times), str(seconds)], stdout=subprocess.PIPE, text=True,
                            env=dict(os.environ, PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1"))


def test_a_core_is_given_to_one_holder_at_a_time():
    runs, machine = places("cores_pool")
    pool = made_up(runs, machine)
    assert pool.free() == 2 and not os.path.exists(runs) and not os.path.exists(machine), "asking how many cores are free makes nothing"
    a, lock_a = pool.acquire()
    b, lock_b = pool.acquire()
    assert sorted([a, b]) == MADE_UP and pool.free() == 0
    got = []
    waiter = threading.Thread(target=lambda: got.append(pool.acquire()))
    waiter.start()
    waiter.join(2.5)
    assert waiter.is_alive() and not got, "with every core held, the next session waits"
    pool.release(a, lock_a)
    waiter.join(10)
    assert got and got[0][0] == a, "and gets the core that is given back"
    pool.release(*got[0])
    pool.release(b, lock_b)
    assert pool.free() == 2
    try:
        with pool.lease() as threads:
            assert threads in MADE_UP and pool.free() == 1
            raise RuntimeError("a session that fails")
    except RuntimeError:
        pass
    assert pool.free() == 2, "a core is given back however the session ended"
    assert sorted(os.listdir(runs)) == sorted(os.listdir(machine)) == ["core_900", "core_901"], "one lock file per core in each place, named by the core's first hardware thread"


def test_which_pools_are_one_pool():
    runs, machine = places("cores_two_pools")
    other_runs, other_machine = places("cores_other_places")

    def share(one, two):
        """Do two pools know of each other's cores?"""
        a, lock_a = one.acquire()
        seen = two.free() == 1
        if seen:
            b, lock_b = two.acquire()
            assert a != b and one.free() == 0 and two.free() == 0
            two.release(b, lock_b)
        one.release(a, lock_a)
        assert one.free() == 2 and two.free() == 2
        return seen

    assert share(made_up(runs, machine), made_up(runs, machine)), "two runs of one command, or two commands on one runs directory"
    assert share(made_up(runs, machine), made_up(other_runs, machine)), "two commands of one machine with different runs directories: the machine's place makes them one pool"
    assert share(made_up(runs, machine), made_up(runs, other_machine)), "two containers (each with a place of its own for the machine) that mount one runs directory"
    assert share(made_up(runs, ""), made_up(runs, "")), "without a place for the machine: the runs directory's alone"
    assert not share(made_up(runs, machine), made_up(other_runs, other_machine)), "different in both: they do not know of each other (give them different cores: SESSION_CORES_FROM)"
    assert not share(made_up(runs, ""), made_up(other_runs, "")) and not os.path.exists(os.path.join(os.path.dirname(runs), "dfb_locks"))
    # where the two places are when a pool is not told: the machine's is /tmp/dfb_locks, or the directory DFB_LOCKS names; the other is in the runs directory
    before = os.environ.pop("DFB_LOCKS", None)
    try:
        assert cores.CorePool(cores=MADE_UP, lock_dir=runs).dirs == [("/tmp/dfb_locks", True), (runs, False)]
        assert cores.CorePool(cores=MADE_UP).dirs == [("/tmp/dfb_locks", True), (os.path.join(C.RUNS, ".locks"), False)]
        os.environ["DFB_LOCKS"] = other_machine
        assert cores.CorePool(cores=MADE_UP, lock_dir=runs).dirs == [(other_machine, True), (runs, False)]
        assert cores.CorePool(cores=MADE_UP, lock_dir=other_machine).dirs == [(other_machine, True)], "one directory named for both is one place"
    finally:
        os.environ.pop("DFB_LOCKS", None) if before is None else os.environ.__setitem__("DFB_LOCKS", before)


def test_a_holder_that_is_killed_leaves_no_core_taken():
    runs, machine = places("cores_killed")
    pool = made_up(runs, machine)
    p = holder(runs, machine, 1, 600)
    try:
        assert p.stdout.readline().startswith("HELD"), "the other process did not get a core"
        assert pool.free() == 1
        os.kill(p.pid, signal.SIGKILL)
        p.wait(30)
        assert pool.free() == 2, "the lock of a process that was killed is gone with it"
    finally:
        if p.poll() is None:
            p.kill()


def test_a_core_that_another_process_gives_back_goes_to_the_run_that_is_first_in_line():
    """The runs of one process wait for cores in the order of their place in the job file. A core that ANOTHER process
    holds comes back without a word: one waiting thread looks every second or two whether a core is free, without taking
    it and without making a lock, and wakes the others. So the run that is first in line gets the core, not the one
    that happened to look."""
    runs, machine = places("cores_given_back")
    other, pool = made_up(runs, machine), made_up(runs, machine)         # two pools on the same places: what two processes are to each other
    a, lock_a = other.acquire()
    b, lock_b = other.acquire()
    assert pool._one_is_free() is False and pool.free() == 0, "the other holds every core"
    got, order = {}, []

    def wait(name, priority):
        got[name] = pool.acquire(priority)
        order.append(name)

    later = threading.Thread(target=wait, args=("later in the job file", 5))
    later.start()
    time.sleep(0.5)                                                      # (the one that waits already is the one that looks)
    first = threading.Thread(target=wait, args=("first in the job file", 1))
    first.start()
    time.sleep(2.5)
    assert not order and later.is_alive() and first.is_alive(), "both wait while the other holds every core"
    other.release(a, lock_a)
    first.join(20)
    assert order == ["first in the job file"] and got["first in the job file"][0] == a and later.is_alive(), f"the core that came back went to: {order}"
    other.release(b, lock_b)
    later.join(20)
    assert order == ["first in the job file", "later in the job file"] and got["later in the job file"][0] == b
    for held in got.values():
        pool.release(*held)
    assert pool.free() == 2 and pool._one_is_free() is True
    # looking takes nothing and makes nothing
    nowhere_runs, nowhere_machine = places("cores_only_looked_at")
    fresh = made_up(nowhere_runs, nowhere_machine)
    assert fresh._one_is_free() is True and not os.path.exists(nowhere_runs) and not os.path.exists(nowhere_machine) and fresh.free() == 2
    held = fresh.acquire()
    assert fresh._one_is_free() is True and made_up(nowhere_runs, nowhere_machine)._one_is_free() is True, "one of two cores is held: one is free, for this pool and for another"
    fresh.release(*held)


def test_a_core_on_which_a_session_container_still_runs_is_passed_over():
    """An examiner that is killed together with its supervisors leaves its session containers running, and its locks are
    gone at that moment: the next session of any run was given a core on which such a container still computed."""
    runs, machine = places("cores_containers")
    there = {"threads": {965}, "asked": 0}                               # a container on the second hardware thread of the second core

    def busy():
        there["asked"] += 1
        return set(there["threads"])

    pool = cores.CorePool(cores=MADE_UP, lock_dir=runs, machine_dir=machine, busy=busy)
    said = io.StringIO()
    with contextlib.redirect_stderr(said):
        assert pool.free() == 1 and not os.path.exists(runs), "one core is free: nobody holds the other, and it is in use all the same"
        a, lock_a = pool.acquire()
        assert a == [900, 964], "the core without a container"
        got = []
        waiter = threading.Thread(target=lambda: got.append(pool.acquire()))
        waiter.start()
        waiter.join(3.5)
        assert waiter.is_alive() and not got and pool.free() == 0, "the core on which a session's container runs is given to nobody, though its lock is free"
        there["threads"] = set()                                         # the container has ended (its own time was over, or its run was started again)
        waiter.join(20)
        assert got and got[0][0] == [901, 965], "and when the container is gone the core is given out"
        pool.release(*got[0])
        pool.release(a, lock_a)
    words = said.getvalue()
    assert words.count("core 901 is passed over") == 1 and "docker ps --filter label=dfb=1" in words and "core 900" not in words, f"said once, with how to see why: {words!r}"
    # an answer of a moment ago is not believed where it says that a core is in use: the session that held it may just have ended
    there.update(threads={900, 964, 901}, asked=0)
    pool = cores.CorePool(cores=MADE_UP, lock_dir=runs, machine_dir=machine, busy=busy)
    with contextlib.redirect_stderr(io.StringIO()):
        assert pool.free() == 0
        there["threads"] = set()
        began = time.time()
        b, lock_b = pool.acquire()
    assert b == [900, 964] and time.time() - began < 1.0, "the pool asks again at once, and does not wait for its last answer to grow old"
    pool.release(b, lock_b)
    # where nothing is in use one answer serves for some seconds: Docker is not asked for every session
    there["asked"] = 0
    for _ in range(20):
        pool.release(*pool.acquire())
    assert there["asked"] <= 2, f"asked {there['asked']} times for twenty sessions in a row"
    # other pools on the same locks see the same: the first core is held, the second has a container
    there["threads"] = {901}
    with contextlib.redirect_stderr(io.StringIO()):
        a, lock_a = pool.acquire()
        other = cores.CorePool(cores=MADE_UP, lock_dir=runs, machine_dir=machine, busy=busy)
        assert other.free() == 0
        pool.release(a, lock_a)
        assert other.free() == 1


def test_what_the_pool_takes_for_docker_s_answer():
    """The pool asks container.busy_cpus(). Whatever goes wrong there, it goes by its locks alone, as it did before."""
    from dfbench import container
    missing = object()
    was = getattr(container, "busy_cpus", missing)
    try:
        container.busy_cpus = lambda: [3, "67"]
        assert cores.session_containers() == {3, 67}
        container.busy_cpus = lambda: set()
        assert cores.session_containers() == set()
        for fails in (OSError("the docker command is not there"), RuntimeError("Docker did not answer"), ValueError("not a number")):
            def ask(ex=fails):
                raise ex
            container.busy_cpus = ask
            assert cores.session_containers() == set(), fails
        del container.busy_cpus                                          # (a container.py without the function)
        assert cores.session_containers() == set()
    finally:
        if was is missing:
            if hasattr(container, "busy_cpus"):
                del container.busy_cpus
        else:
            container.busy_cpus = was
    runs, machine = places("cores_default_answer")
    assert cores.CorePool(cores=MADE_UP, lock_dir=runs, machine_dir=machine)._busy is cores.session_containers, "a pool that is told nothing else asks Docker"


def test_a_session_container_that_an_examiner_left_keeps_its_core_until_it_is_gone():
    """The same with Docker itself: a container as an examiner leaves it that was killed together with its supervisors (the
    benchmark's label, bound to one core, nobody holding the core's lock). Skipped where no session's container can be started."""
    from dfbench import container as K
    ok, why = K.available()
    if not ok:
        T.skip("no session's container can be started here: " + why)
    d = T.scratch("cores_left")
    work, private = os.path.join(d, "work"), os.path.join(d, "private")
    os.makedirs(work)
    os.makedirs(private)
    name, left = K.name(None, None), None
    try:
        with T.core() as threads:                                        # a core of this machine that no session is on, held while the container starts
            left = subprocess.Popen(K.command(["/usr/bin/sleep", "600"], cpus=threads, name=name, mounts=dict(workspace=work, private=private), labels=K.labels("left.0123456789ab", "t000")),
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            until = time.time() + 60
            while not set(threads) <= K.busy_cpus() and time.time() < until and left.poll() is None:
                time.sleep(0.3)
            assert set(threads) <= K.busy_cpus(), f"the container of the test did not start on {threads} (Docker says that session containers run on {sorted(K.busy_cpus())})"
        # its examiner is gone and the lock with it; the container computes on
        pool = cores.CorePool(cores=[threads], lock_dir=os.path.join(d, "locks"), machine_dir=os.path.join(d, "machine"))
        with contextlib.redirect_stderr(io.StringIO()) as said:
            assert pool.free() == 0, "the core is nobody's by the locks, and is given to no session while the container runs on it"
            got = []
            waiter = threading.Thread(target=lambda: got.append(pool.acquire()), daemon=True)
            waiter.start()
            waiter.join(4)
            assert waiter.is_alive() and not got, "a session that asks for a core waits"
            assert K.remove(name), "the container of the test could not be removed"
            waiter.join(90)
        assert got and got[0][0] == list(threads) and f"core {threads[0]} is passed over" in said.getvalue(), (got, said.getvalue())
        pool.release(*got[0])
    finally:
        K.remove(name)
        if left and left.poll() is None:
            left.kill()


def overlaps(holds):
    """holds: [(what, start, end)] -> pairs that held the same thing at the same time, and the largest number of holds at one time."""
    clash = [(a, b) for i, a in enumerate(holds) for b in holds[i + 1:] if set(a[0]) & set(b[0]) and a[1] < b[2] and b[1] < a[2]]
    most = max(sum(1 for b in holds if b[1] <= a[1] < b[2]) for a in holds)
    return clash, most


def test_processes_side_by_side_never_hold_one_core_together():
    runs, machine = places("cores_processes")
    procs = [holder(runs, machine, 3, 0.4) for _ in range(4)]
    holds = []
    for p in procs:
        out, _ = p.communicate(timeout=120)
        assert p.returncode == 0, out
        holds += [((int(x.split()[1]),), float(x.split()[2]), float(x.split()[3])) for x in out.splitlines() if x.startswith("TIMES")]
    clash, most = overlaps(holds)
    assert len(holds) == 12 and not clash, f"two processes held one core at the same time: {clash}"
    assert most == 2, f"four processes that want cores all the time keep both cores busy and no more: {most} at a time"


def test_sessions_of_commands_with_different_runs_directories_have_a_core_each():
    """Two `dfb run` commands at once, three sessions each, with runs directories of their own, on two of this machine's
    session cores: the machine's place for the locks is what they have in common. (Two commands with places of their own
    for the machine, as two containers have, are checked on the pool alone, above: sessions on cores that the rest of the
    machine does not know to be taken would share them with whatever else runs there.)"""
    T.needs_run()
    if len(C.SESSION_CORES) < 2:
        T.skip("this machine has one session core: sessions cannot run side by side")
    d = T.scratch("cores_runs")
    ds, ag = T.dataset(d), T.agent(d, "cores:1.2")
    first = C.physical_cores().index(C.SESSION_CORES[0])
    env = {"SESSION_CORES": "2", "SESSION_CORES_FROM": str(first)}       # two of this machine's session cores for six sessions
    where = {run: os.path.join(d, "runs_" + run) for run in ("left", "right")}
    procs = [T.dfb("run", "--name", run, "-a", ag, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--minutes", "1", "--start-gap", "0",
                   "--targets", targets, "-o", where[run], env=env, wait=False) for run, targets in (("left", "M1,M2,M3"), ("right", "M4,M5,M6"))]
    outs = [p.communicate(timeout=900)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs), "\n".join(outs)[-3000:]
    holds = []
    for run in ("left", "right"):
        for s in T.read_json(os.path.join(where[run], run, "targets.json")):
            c = T.read_json(os.path.join(where[run], run, "sessions", s, "cores.json"))
            holds.append((tuple(c["cpus"]), c["start"], c["end"]))
    allowed = [tuple(c) for c in C.SESSION_CORES[:2]]
    assert len(holds) == 6 and all(h[0] in allowed for h in holds), f"every session is bound to exactly one of the session cores {allowed}: {[h[0] for h in holds]}"
    clash, most = overlaps(holds)
    assert not clash, f"two sessions that worked at the same time had a hardware thread in common: {clash}"
    assert most <= 2, f"six sessions on two cores: never more than two at a time ({most} seen)"      # (two, unless another run of the machine held one of the cores meanwhile)
    assert sorted(x["target"] for run in ("left", "right") for x in T.read_jsonl(os.path.join(where[run], run, "units.jsonl")) if x["model"]) == ["M1", "M2", "M2", "M3", "M4", "M5", "M6"]


def test_runs_of_one_process_share_the_cores_too():
    T.needs_run()
    if len(C.SESSION_CORES) < 2:
        T.skip("this machine has one session core: sessions cannot run side by side")
    d = T.scratch("cores_one_process")
    ds, ag = T.dataset(d), T.agent(d, "cores:1.0")
    pool = cores.CorePool(cores=C.SESSION_CORES[:2], lock_dir=os.path.join(d, "locks"))
    errors = []

    def one(name, targets):
        try:
            T.run(name, ag, d, ds, only=targets, pool=pool)
        except BaseException as ex:
            errors.append(f"{name}: {ex!r}")

    threads = [threading.Thread(target=one, args=a) for a in (("left", ["M1", "M2", "M3"]), ("right", ["M4", "M5", "M6"]))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(300)
    assert not errors, errors
    holds = []
    for name in ("left", "right"):
        for s in T.read_json(os.path.join(T.run_dir(d, name), "targets.json")):
            c = T.read_json(os.path.join(T.run_dir(d, name), "sessions", s, "cores.json"))
            holds.append((tuple(c["cpus"]), c["start"], c["end"]))
    clash, most = overlaps(holds)
    assert len(holds) == 6 and not clash and most <= 2, f"clashes {clash}, {most} at a time"


def test_the_examiner_itself_stays_off_the_cores_of_the_sessions():
    """All but two cores are for sessions, the rest "for scoring and for the machine itself": nothing held the examiner to
    that rest. The scoring program, the evaluators' reports on every version of a model, the gateways and the supervisors
    ran wherever the kernel put them, the cores of the sessions among them; in the sandbox a session lost part of its
    one core to the scoring of the sessions that had just ended."""
    mine = os.sched_getaffinity(0)
    every = C.physical_cores()
    whole = [c for c in every if set(c) <= mine]
    if len(whole) < 2:
        T.skip("this process may run on fewer than two whole cores: with one for a session, none is left that the examiner could keep to")
    env = {"SESSION_CORES": "1", "SESSION_CORES_FROM": str(every.index(whole[0]))}      # one core of ours for sessions; the rest of ours is among what the machine keeps
    kept = sorted(mine - set(whole[0]))

    def asked(code, **settings):
        p = subprocess.run([sys.executable, "-c", "import json, os; from dfbench import cli_run, config as C\n" + code], capture_output=True, text=True, timeout=120, cwd=T.base(),
                           env=dict(os.environ, PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1", **settings))
        assert p.returncode == 0, p.stderr[-2000:]
        return json.loads(p.stdout)

    look = "print(json.dumps([sorted(os.sched_getaffinity(0)), cli_run.off_the_session_cores(), sorted(os.sched_getaffinity(0))]))"
    assert asked(look, **env) == [sorted(mine), kept, kept], "bound to the threads the machine keeps for everything but sessions, as far as this process has them"
    # a process that has none of those threads (an examiner that was given the session cores and no other) stays where it is
    held = sorted(whole[0])
    assert asked(f"os.sched_setaffinity(0, {held})\n" + look, **env) == [held, None, held]
    # so does one on a machine whose settings keep no core back from the sessions
    assert asked(look, SESSION_CORES=str(len(every)), SESSION_CORES_FROM="0") == [sorted(mine), None, sorted(mine)]
    # a run: every thread of the examiner is on the kept threads while a session is under way, and the session is on its core
    T.needs_run()
    d = T.scratch("cores_examiner")
    ds, ag = T.dataset(d), T.agent(d, "cores:4")
    p = T.dfb("run", "--name", "r", "-a", ag, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--minutes", "1", "--start-gap", "0", "--targets", "M1",
              "-o", os.path.join(d, "runs"), env=env, wait=False)
    seen, end = {}, time.time() + 120
    try:
        while not seen and p.poll() is None and time.time() < end:
            if os.path.exists(os.path.join(T.run_dir(d, "r"), "sessions", "t000.trace", "raw.jsonl")):      # the session's program is started
                try:
                    seen = {tid: sorted(os.sched_getaffinity(int(tid))) for tid in os.listdir(f"/proc/{p.pid}/task")}
                except OSError:
                    seen = {}
            time.sleep(0.05)
        out = p.communicate(timeout=300)[0]
    finally:
        if p.poll() is None:
            p.kill()
    assert p.returncode == 0 and seen, out[-2000:]
    assert all(threads == kept for threads in seen.values()), f"the threads of the examiner while a session ran: {seen} (kept for everything but sessions: {kept})"
    session_threads = T.read_json(os.path.join(T.run_dir(d, "r"), "sessions", "t000", "cores.json"))["cpus"]
    assert session_threads == sorted(whole[0]) and not set(session_threads) & set(kept), f"the session has its core to itself: {session_threads}"
    assert T.read_jsonl(os.path.join(T.run_dir(d, "r"), "units.jsonl"))[0]["gdt_ts"] > 0


def test_the_end_of_a_session_does_not_end_a_session_of_another_run():
    """Two pools that do not know of each other can give one core to two sessions (commands or containers with places of
    their own for the locks and no ranges of cores of their own). They then share the core; the end of one must not be
    the end of the other: what a session leaves behind is found by what belongs to it, not by the core it was on."""
    T.needs_run()
    d = T.scratch("cores_two_on_one")
    ds, slow, quick = T.dataset(d), T.agent(d, "slow:6"), T.agent(d, "model")
    errors = []
    with T.core() as threads:                                            # a core of the machine, held for this test: no session of anybody else is on it
        mine = [cores.CorePool(cores=[threads], lock_dir=os.path.join(d, x, "locks"), machine_dir=os.path.join(d, x, "machine")) for x in ("a", "b")]

        def first():
            try:
                T.run("a", slow, d, ds, only=["M1"], pool=mine[0], rerun="none")
            except BaseException as ex:
                errors.append(repr(ex))

        t = threading.Thread(target=first)
        t.start()
        end = time.time() + 120
        while not os.path.exists(os.path.join(T.run_dir(d, "a"), "sessions", "t000", "started.txt")) and time.time() < end:
            time.sleep(0.1)
        T.run("b", quick, d, ds, only=["M2"], pool=mine[1], rerun="none")      # a session of another run on the same core, which ends at once
        t.join(120)
    row = T.read_jsonl(os.path.join(T.run_dir(d, "a"), "units.jsonl"))[0]
    assert not errors and (row["model"], row["stop"]) == (True, "ended"), f"the session that was under way when the other ended: model {row['model']}, stop {row['stop']!r}, ending {row['ending']!r}"


if __name__ == "__main__":
    T.main(globals())
