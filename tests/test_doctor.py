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
"""`dfb doctor` (doctor.py): what it says about the machine itself, what it prints, and how it ends.

    python -m pytest tests/test_doctor.py        or        python tests/test_doctor.py [WORD ...]

Checked: the note about the machine's crash handler (kernel.core_pattern: a pipe to a program is said, with what it
means and what to do, and never keeps a run from starting); the hardware threads the doctor's probes are bound to (those
this process may use: a doctor that is held to the session cores must not find every agent unable to start); session
cores that lie outside the CPU set of the process (missing for a run in the sandbox); the notes about the memory of a
session (and that its setting is a number, in the environment and in the machine file), the file watchers all sessions
share and what a restart of Docker does to session containers; what the row about an agent program in a session's
container says where the machine refuses the start; what the row about Docker says in a container that was given no
Docker socket (the benchmark's own, for the sandbox way); the lines `dfb doctor` prints and how it ends; and `--data`,
which hands the data to scripts/data/check_data.py.

Needs nothing but this checkout: the sandbox, Docker and the data are stood in for or left out. (That an agent program
is asked inside a session's sandbox is in tests/test_session.py; the rows of the container way are in
tests/test_isolation_option.py.)
"""
import contextlib
import io
import os
import re
import resource
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import agents, doctor, session  # noqa: E402
from dfbench import config as C  # noqa: E402

NOWHERE = "/nonexistent/dfb-test/docker"             # a docker command that is not there: no test of this file starts a container
NOTES = ("crash handler of the machine", "memory of a session", "file watchers of the sessions", "session cores this process may use",
         "session containers outlive a restart of Docker")              # the rows that may be a note: something to know about the machine, never needed as such
APPORT = "|/usr/share/apport/apport -p%p -s%s -c%c -d%d -P%P -u%u -g%g -F%F -- %E\n"      # what one widespread system sets


@contextlib.contextmanager
def changed(thing, **values):
    """Attributes of a module with other values for a while."""
    before = {k: getattr(thing, k) for k in values}
    try:
        for k, v in values.items():
            setattr(thing, k, v)
        yield
    finally:
        for k, v in before.items():
            setattr(thing, k, v)


def pattern(d, text, name="core_pattern"):
    """A file that stands for /proc/sys/kernel/core_pattern."""
    path = os.path.join(d, name)
    with open(path, "w") as f:
        f.write(text)
    return path


def row(rows, what):
    found = [r for r in rows if r[0].strip() == what]
    assert len(found) == 1, f"{len(found)} rows `{what}` in {[r[0] for r in rows]}"
    return found[0]


def printed(f, *a, **k):
    """-> (what f returned, what it printed)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        got = f(*a, **k)
    return got, out.getvalue()


# ------------------------------------------------------------------------------------------------ the crash handler of the machine
def test_what_the_kernel_does_with_a_process_that_crashes_is_a_note_and_never_a_refusal():
    """Where kernel.core_pattern is a pipe, the kernel starts that program as root, outside the sandbox and outside every
    container, for a process that crashes, and a core limit of 0 does not stop it. A limit of exactly 1 does, and the
    sandbox gives a session that limit on such a machine: the doctor says for whose processes the program is started,
    and what to do. It is the machine's administrator's to decide: no run is refused for it."""
    d = T.scratch("doctor_crash_handler")
    ok, said = doctor.crash_handler(pattern(d, APPORT))
    assert ok is None, "a pipe is a note: neither in order nor missing"
    for words in ("/usr/share/apport/apport", "as root", "outside the sandbox and outside every container", "a process of a session", "core limit of 0 does not stop a pipe",
                  "No run needs it", "sysctl -w kernel.core_pattern=core", "docs/isolation.md"):
        assert words in said, f"the note does not say `{words}`: {said}"
    assert "%p" not in said, "the program is named, not its whole command line"
    assert doctor.crash_handler(pattern(d, "| /opt/handler\n"))[0] is None and doctor.crash_handler(pattern(d, "|\n"))[0] is None
    # for whose processes: the examiner's side; a session's only where the sandbox cannot give it the limit that stops the kernel
    ok, said = doctor.crash_handler(pattern(d, APPORT), hard=-1)         # (no hard limit on core files, as on most machines)
    assert ok is None and "for a process of the examiner's side that crashes" in said and "Not for a process of a session: the sandbox gives a session the core limit 1" in said, said
    # ... and not `dfb run` itself, which sets its own limit to 1 when it starts (the note read as if every process of the examiner's side were handed on)
    own = "Not for `dfb run` and what it starts for itself (gateways, supervisors, relays): it sets its own core limit to 1 when it starts."
    assert own in said and said.index("for a process of the examiner's side that crashes") < said.index(own) < said.index("Not for a process of a session"), said
    ok, said = doctor.crash_handler(pattern(d, APPORT), hard=0)
    assert ok is None and "ALSO for a process of a session" in said and "hard core limit of 0" in said and "`ulimit -Hc` is not 0" in said, said
    assert "Not for `dfb run`" not in said, f"under a hard limit of 0 `dfb run` cannot give itself the limit either: {said}"
    from dfbench import cli_run                                          # what `dfb run` does, which the note retells: 1 for a pipe where the hard limit is not 0
    look = ("import resource, sys\nfrom dfbench import cli_run\nresource.setrlimit(resource.RLIMIT_CORE, (0, int(sys.argv[2])))\n"
            "print(cli_run.away_from_the_crash_handler(sys.argv[1]), resource.getrlimit(resource.RLIMIT_CORE)[0])")
    most = resource.getrlimit(resource.RLIMIT_CORE)[1]
    for limit, gives in ((most if most != 0 else 0, "1 1" if most != 0 else "None 0"), (0, "None 0")):
        r = subprocess.run([sys.executable, "-c", look, pattern(d, APPORT), str(limit)], capture_output=True, text=True, cwd=T.REPO, timeout=60)
        assert r.stdout.strip() == gives, f"`dfb run` under the hard core limit {limit}: {r.stdout}{r.stderr[-300:]}"
    assert cli_run.CORE_PATTERN == doctor.CORE_PATTERN
    from dfbench.sandbox import llsandbox                                # the sandbox's own rule, which the note retells
    hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
    assert llsandbox.core_limit(pattern(d, APPORT)) == (hard if 0 <= hard < 1 else 1) and llsandbox.core_limit(pattern(d, "core\n")) == 0, "1 for a pipe (where the hard limit allows it), else 0"
    # a pattern that names a socket: a note too, and no limit is known to stop it
    ok, said = doctor.crash_handler(pattern(d, "@/run/crash-handler.sock\n"))
    assert ok is None and "names a socket (@/run/crash-handler.sock)" in said and "a session's too" in said and "no limit is known to stop it" in said and "sysctl -w kernel.core_pattern=core" in said, said
    # read as the kernel reads it, by its first character: a blank before the bar is the name of a file
    ok, said = doctor.crash_handler(pattern(d, " |/opt/handler\n"))
    assert ok is True and "no program is started" in said, said
    for text, word in (("core\n", "'core'"), ("/var/crash/core.%e.%p\n", "'/var/crash/core.%e.%p'"), ("", "is empty")):
        ok, said = doctor.crash_handler(pattern(d, text))
        assert ok is True and word in said and "no program is started" in said and "core limit is 0" in said, (text, said)
    ok, said = doctor.crash_handler(os.path.join(d, "no-such-file"))
    assert ok is None and "cannot be read" in said and "not known" in said, said
    assert doctor.CORE_PATTERN == "/proc/sys/kernel/core_pattern"

    # in the doctor's rows: a note, with either kind of pattern never needed, and never among what a run lacks
    ds, ag, runs = T.dataset(d), T.agent(d, "model"), os.path.join(d, "runs")
    lacking = {}
    with changed(C, DOCKER=[NOWHERE]), changed(doctor, starts_in_a_session=lambda a, *x, **k: (True, "made-up 1.0")):
        for kind, text in (("pipe", APPORT), ("file", "core\n")):
            with changed(doctor, CORE_PATTERN=pattern(d, text)):
                found = doctor.rows(ds, "closed-book", ag, [], runs_dir=runs, isolation="sandbox")
                lacking[kind] = doctor.missing(ds, "closed-book", ag, [], runs_dir=runs, isolation="sandbox")
                r = row(found, "crash handler of the machine")
                assert r[1] is (None if kind == "pipe" else True) and r[3] is False, r
                assert [x[0] for x in found].index("crash handler of the machine") == [x[0] for x in found].index("sandbox (Landlock in the kernel)") + 1
                assert all(isinstance(x[1], bool) for x in found if x[0] not in NOTES), "every other row is there or is not"
                assert all(x[3] is False for x in found if x[1] is None), "and a note is never among what a run needs"
                assert row(doctor.rows(ds, "closed-book", ag, [], runs_dir=runs, isolation="container"), "crash handler of the machine")[1:] == r[1:], "the same under either isolation"
        assert lacking["pipe"] == lacking["file"] and not [x for x in lacking["pipe"] if "crash" in x or "core_pattern" in x], lacking
        # as it is printed: the word `note`, and not counted among what is absent
        with changed(doctor, CORE_PATTERN=pattern(d, APPORT)):
            ok, text = printed(doctor.check, ds, "closed-book", ag, runs, "sandbox")
        with changed(doctor, CORE_PATTERN=pattern(d, "core\n")):
            ok_file, text_file = printed(doctor.check, ds, "closed-book", ag, runs, "sandbox")
    assert re.search(r"^note +crash handler of the machine +kernel\.core_pattern pipes", text, re.M) and re.search(r"^ok +crash handler of the machine +kernel\.core_pattern is 'core'", text_file, re.M), text
    assert ok == ok_file and text.strip().split("\n")[-1] == text_file.strip().split("\n")[-1], "what the doctor concludes does not depend on it"
    # a note is not counted as something that is absent, and never as something that is missing
    fixed = [("a thing a run needs", True, "there", True), ("crash handler of the machine", None, "something to know", False), ("an agent nobody asked about", False, "not installed", False)]
    with changed(doctor, rows=lambda *a, **k: fixed):
        ok, text = printed(doctor.check, None, None, None, None, "sandbox")
    assert ok is True and [x.split()[0] for x in text.split("\n")[:3]] == ["ok", "note", "absent"] and " 1 optional things are absent" in text, text


# ------------------------------------------------------------------------------------------------ the threads of the doctor's probes
def test_the_doctors_probes_run_on_threads_this_process_may_use():
    """The doctor starts an agent program once in a session's sandbox (and a container as a probe) on the hardware threads
    the machine keeps for everything but sessions. A process that is held to other threads, an examiner in a container
    that was given the session cores and no more, cannot bind anything to those: the sandbox ended with "Invalid
    argument", the agent counted as one that does not start in a session, and every run was refused. The probes run on
    the shared threads this process has, and on its own where it has none of them."""
    shared, cores = list(C.SHARED_CORES), [t for c in C.SESSION_CORES for t in c]
    real = os.sched_getaffinity
    try:
        os.sched_getaffinity = lambda pid: set(shared) | set(cores)
        assert doctor._probe_threads() == sorted(shared), "a process that may run anywhere: the threads kept for everything but sessions"
        os.sched_getaffinity = lambda pid: set(shared[:2]) | set(cores)
        assert doctor._probe_threads() == sorted(shared[:2]), "... as far as this process has them"
        only_session_cores = set(cores) - set(shared)
        if not only_session_cores:
            T.skip("this machine has one core: its session core is also what everything else runs on")
        os.sched_getaffinity = lambda pid: set(only_session_cores)
        assert doctor._probe_threads() == sorted(only_session_cores), "a process held to the session cores: its own threads"
        # ... and those are the threads the probe in a session's sandbox is planned with
        d = T.scratch("doctor_probe_threads")
        seen = []

        def plan(a, api, endpoint, model, prompt, workdir, ro, minutes, effort, turns, cpus, *more, **kw):
            seen.append(list(cpus))
            raise OSError("the test looks at the plan only")

        with changed(session, plan=plan):
            started, said = doctor.starts_in_a_session(agents.load(T.agent(d, "model")))
        assert seen == [sorted(only_session_cores)] and not started and "the test looks at the plan only" in said, (seen, said)
    finally:
        os.sched_getaffinity = real


def test_session_cores_outside_the_cpu_set_of_the_process_are_missing_for_a_run_in_the_sandbox():
    """The cores for sessions are counted from the machine's topology, whatever CPU set the process was given (a container's
    --cpuset-cpus, a job's control group). A session bound to a core outside that set ended in the sandbox before its
    agent program started; the doctor said ready all the same, the run began, and those targets stood with zero."""
    mine = sorted(os.sched_getaffinity(0))
    nowhere = [(os.cpu_count() or 1) + 4096]                             # a processor this machine does not have: what the kernel refuses as it refuses one outside a CPU set
    assert doctor.refused_cores([mine[:1], nowhere, mine[-1:]]) == [nowhere], "a child process binds itself to each core in turn and gives back those the kernel refuses"
    assert doctor.refused_cores([mine[:1]]) == [] and sorted(os.sched_getaffinity(0)) == mine, "this process stays on its own threads"
    with changed(doctor.sys, executable="/nonexistent/dfb-test/python"):
        assert doctor.refused_cores([mine[:1]]) is None, "no child could be asked: not known"
    d = T.scratch("doctor_cores")
    ds, ag, runs = T.dataset(d), T.agent(d, "model"), os.path.join(d, "runs")
    what = "session cores this process may use"
    with changed(C, DOCKER=[NOWHERE]), changed(doctor, starts_in_a_session=lambda a, *x, **k: (True, "made-up 1.0")):
        for out, isolation, there, needed in (([[22, 86], [23, 87]], "sandbox", False, True), ([[22, 86]], "container", False, False), ([], "sandbox", True, True),
                                              (None, "sandbox", None, False)):
            with changed(doctor, refused_cores=lambda cores=None, *a, **k: out):
                r = row(doctor.rows(ds, "closed-book", ag, [], runs_dir=runs, isolation=isolation), what)
                lacking = doctor.missing(ds, "closed-book", ag, [], runs_dir=runs, isolation=isolation)
            assert (r[1], r[3]) == (there, needed), (out, isolation, r)
            assert bool([x for x in lacking if x.startswith(what)]) == (there is False and needed), f"missing for a run in the sandbox, and for no other: {lacking}"
            if out:
                threads = ", ".join(str(t) for c in out for t in c)
                assert f"{len(out)} of {len(C.SESSION_CORES)} lie outside the CPU set" in r[2] and f"(threads {threads})" in r[2] and "SESSION_CORES_FROM" in r[2], r[2]
        r = row(doctor.rows(ds, "closed-book", ag, [], runs_dir=runs, isolation="sandbox"), what)
        assert r[1] is True and r[2] == f"all {len(C.SESSION_CORES)}", f"on this machine as it is, every session core can be given to a session: {r}"


# ------------------------------------------------------------------------------------------------ what all sessions of a machine share
def test_the_memory_of_a_session_is_said_with_what_to_set():
    """Neither way to isolate gave a session a memory limit. A machine that runs short then loses whichever process the
    kernel finds largest: a session that did nothing wrong, or the examiner with every session it holds. Under container
    isolation the setting SESSION_MEMORY_GB gives every session's container a limit; the doctor says what is in use."""
    d = T.scratch("doctor_memory")
    meminfo = pattern(d, "MemTotal:       65843088 kB\nMemFree:        1000 kB\n", "meminfo")
    ok, said = doctor.memory(4, True, 8, meminfo)
    assert ok is True and "SESSION_MEMORY_GB = 8" in said and "8 GB and no swap beyond it" in said and "4 at a time use 32 GB at most" in said and "this machine has 66 GB" in said, said
    ok, said = doctor.memory(4, True, 0, meminfo)
    assert ok is None and "SESSION_MEMORY_GB is not set" in said and "may use all the memory of the machine" in said and "the examiner with every session" in said, said
    assert "for example 14" in said and "machine.example.json" in said, f"(66 GB - 8) / 4 sessions: {said}"
    ok, said = doctor.memory(10, True, 8, meminfo)
    assert ok is None and "10 sessions at a time may use 80 GB together" in said and "does not keep the machine from running short" in said, said
    for limit in (0, 8):
        ok, said = doctor.memory(4, False, limit, meminfo)
        assert ok is None and "in the sandbox a session has no memory limit of its own" in said and "Under container isolation the setting SESSION_MEMORY_GB" in said, said
        assert ("it is 8 here" in said) == bool(limit), said
    ok, said = doctor.memory(4, True, 8, os.path.join(d, "no-such-file"))
    assert ok is True and "how much memory this machine has is not known" in said, said
    assert doctor.MEMORY == "/proc/meminfo" and C.SESSION_MEMORY_GB is None or isinstance(C.SESSION_MEMORY_GB, float)
    # in the rows: under either isolation, a note unless a limit is set for containers; never among what a run lacks
    ds, ag, runs = T.dataset(d), T.agent(d, "model"), os.path.join(d, "runs")
    with changed(C, DOCKER=[NOWHERE]), changed(doctor, starts_in_a_session=lambda a, *x, **k: (True, "made-up 1.0")):
        for limit, isolation, there in ((None, "sandbox", None), (8.0, "sandbox", None), (None, "container", None), (1.0, "container", True)):
            with changed(C, SESSION_MEMORY_GB=limit):
                r = row(doctor.rows(ds, "closed-book", ag, [], runs_dir=runs, isolation=isolation), "memory of a session")
                lacking = doctor.missing(ds, "closed-book", ag, [], runs_dir=runs, isolation=isolation)
            assert r[1] is there and r[3] is False and not [x for x in lacking if "memory" in x], (limit, isolation, r)


def test_the_setting_of_a_sessions_memory_is_a_number_of_gigabytes():
    def setting(given):
        """What the code takes the setting for, in a process of its own (config.py reads it once, when it is loaded)."""
        return subprocess.run([sys.executable, "-c", "from dfbench import config as C; print(repr(C.SESSION_MEMORY_GB))"], capture_output=True, text=True, timeout=120, cwd=T.base(),
                              env=dict(os.environ, PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1", SESSION_MEMORY_GB=given))

    for given, want in (("", "None"), ("0", "None"), ("8", "8.0"), ("1.5", "1.5")):
        p = setting(given)
        assert p.returncode == 0 and p.stdout.strip() == want, (given, p.stdout, p.stderr[-300:])
    for given in ("8GB", "-1", "nan", "inf", "many"):                    # read as "no limit", a slip would leave a machine without the limit it was to have
        p = setting(given)
        assert p.returncode != 0 and "SESSION_MEMORY_GB" in p.stderr and "a number of gigabytes" in p.stderr and "Traceback" not in p.stderr, (given, p.stderr[-300:])
    # in the machine file, where the setting is JSON: a truth value is no number of gigabytes either (`true` was read as no limit)
    machine = os.path.join(T.scratch("doctor_memory_in_the_file"), "machine.json")
    for text, want in (("8", "8.0"), ("1.5", "1.5"), ("0", "None"), ("null", "None"), ('""', "None"), ("true", None), ("false", None), ('"8GB"', None), ("[8]", None), ('{"gb": 8}', None)):
        with open(machine, "w") as f:
            f.write('{"SESSION_MEMORY_GB": %s}\n' % text)
        p = subprocess.run([sys.executable, "-c", "from dfbench import config as C; print(repr(C.SESSION_MEMORY_GB))"], capture_output=True, text=True, timeout=120, cwd=T.base(),
                           env=dict(os.environ, PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1", SESSION_MEMORY_GB="", DFB_MACHINE=machine))
        if want:
            assert p.returncode == 0 and p.stdout.strip() == want, (text, p.stdout, p.stderr[-300:])
        else:
            assert p.returncode != 0 and "SESSION_MEMORY_GB" in p.stderr and "a number of gigabytes" in p.stderr and "Traceback" not in p.stderr, (text, p.stdout, p.stderr[-300:])
    example = T.read_json(os.path.join(T.REPO, "machine.example.json"))
    assert example["SESSION_MEMORY_GB"] is None and "no swap beyond it" in example["_SESSION_MEMORY_GB"] and "never a reason for a second attempt" in example["_SESSION_MEMORY_GB"]


def test_what_all_sessions_of_an_account_share_is_said():
    """Kernel quotas that are counted per account are shared by every session of the machine, in the sandbox and in
    containers alike (they run under the examiner's account): inotify instances, 128 on many systems."""
    d = T.scratch("doctor_watchers")
    ok, said = doctor.watchers(4, pattern(d, "128\n", "inotify"))
    assert ok is True and "fs.inotify.max_user_instances is 128" in said and "enough for 4 sessions at a time" in said and "one session can use it up" in said, said
    ok, said = doctor.watchers(60, pattern(d, "128\n", "inotify"))
    assert ok is None and "60 sessions may run at a time" in said and "sysctl -w fs.inotify.max_user_instances=1920" in said and "docs/isolation.md" in said, said
    assert doctor.watchers(8, pattern(d, "128\n", "inotify"))[0] is True and doctor.watchers(9, pattern(d, "128\n", "inotify"))[0] is None, "sixteen for each session at a time"
    ok, said = doctor.watchers(4, os.path.join(d, "no-such-file"))
    assert ok is None and "cannot be read" in said and "not known" in said, said
    assert doctor.watchers(4, pattern(d, "many\n", "inotify"))[0] is None and doctor.WATCHERS == "/proc/sys/fs/inotify/max_user_instances"
    ds, ag, runs = T.dataset(d), T.agent(d, "model"), os.path.join(d, "runs")
    with changed(C, DOCKER=[NOWHERE]), changed(doctor, starts_in_a_session=lambda a, *x, **k: (True, "made-up 1.0")):
        for isolation in ("sandbox", "container"):
            with changed(doctor, WATCHERS=pattern(d, "3\n", "inotify")):
                r = row(doctor.rows(ds, "closed-book", ag, [], runs_dir=runs, isolation=isolation), "file watchers of the sessions")
                lacking = doctor.missing(ds, "closed-book", ag, [], runs_dir=runs, isolation=isolation)
            assert r[1] is None and r[3] is False and not [x for x in lacking if "watchers" in x or "inotify" in x], f"a note, and no run waits for it: {r}"


def test_what_a_restart_of_docker_does_to_session_containers_is_said():
    """Without Docker's live-restore a restart of its daemon (an upgrade of its package) ends every session container of
    the machine at once. The doctor says which it is, where Docker answers."""
    from dfbench import setup
    asked = []

    def answers(code, out, err=""):
        def ask(words, seconds=30, text=True):
            asked.append(list(words))
            return code, out, err
        return ask

    with changed(setup, _ask=answers(0, "true\n")):
        assert doctor.live_restore() == (True, "live-restore is on: session containers go on while the Docker daemon is restarted")
    assert asked == [["info", "--format", "{{.LiveRestoreEnabled}}"]], "one question to Docker, which names nothing of the machine"
    with changed(setup, _ask=answers(0, "false\n")):
        ok, said = doctor.live_restore()
    assert ok is None and "live-restore is off" in said and "every session container of this machine ends at that moment" in said and '"live-restore": true' in said, said
    for code, out, err in ((1, "", "permission denied"), (None, "", "did not answer within 20 seconds"), (0, "<no value>\n", "")):
        with changed(setup, _ask=answers(code, out, err)):
            ok, said = doctor.live_restore()
        assert ok is None and "Docker does not say" in said and (err or out.strip()) in said, said
    # the row is made only where Docker answers, and no run waits for it
    d = T.scratch("doctor_restart")
    ds, ag, runs = T.dataset(d), T.agent(d, "model"), os.path.join(d, "runs")
    with changed(C, DOCKER=[NOWHERE]), changed(doctor, starts_in_a_session=lambda a, *x, **k: (True, "made-up 1.0")):
        found = doctor.rows(ds, "closed-book", ag, [], runs_dir=runs, isolation="sandbox", containers=True)
        assert "session containers outlive a restart of Docker" not in [x[0] for x in found], "Docker does not answer: nothing is asked of it"
        there = [("docker for session containers", True, "it answers", False), ("session image", False, "not there", False), ("a session container starts closed", False, "not tried", False)]
        with changed(doctor, container_rows=lambda *a, **k: list(there)), changed(setup, _ask=answers(0, "false\n")):
            found = doctor.rows(ds, "closed-book", ag, [], runs_dir=runs, isolation="sandbox", containers=True)
        r = row(found, "session containers outlive a restart of Docker")
        assert r[1] is None and r[3] is False and "live-restore is off" in r[2], r


def test_a_start_in_a_session_container_that_the_machine_refuses_says_why():
    """Where the machine refuses the start of a session, session.run() gives the result `not started` (it raised before), and
    `not_started` says what showed it. The doctor's row about the agent program in a session's container read that result
    as a program that had ended: "ended with exit code None ... It said: nothing", and the reason was gone. Nothing is
    started here: the session is a stand-in that gives what session.run() gives then."""
    from dfbench import container
    d = T.scratch("doctor_not_started")
    a = agents.load(T.agent(d, "model"))
    why = "the examiner could not start the session's command: BlockingIOError: [Errno 11] Resource temporarily unavailable"

    def session_of(printed, **res):
        """A stand-in for session.run(): what it leaves (the record of what the program printed, if any) and the result it gives."""
        def run(agent, model, prompt, workdir, **kw):
            os.makedirs(workdir + ".trace")
            if printed is not None:                                      # (the record is made right before the program is started: there, or not yet)
                with open(os.path.join(workdir + ".trace", "raw.jsonl"), "w") as f:
                    f.writelines('{"t": 0.1, "line": "%s"}\n' % x for x in printed)
            return dict(dict(ok=False, final="", minutes=0.0, turns=0, cost_usd=None, exit_code=None, isolation=kw.get("isolation")), **res)
        return run

    for printed in ([], None):
        with changed(session, run=session_of(printed, stop="not started", not_started=why)), changed(container, own_mounts=lambda: None):
            ok, said = doctor.starts_in_a_container(a, runs_dir=d)
        assert (ok, said) == (False, f"`program.py --version` could not be started in a session's container ({why})"), (printed, said)
    # a program that did start and failed is said as before
    with changed(session, run=session_of(["no such option: --version"], stop="ended", exit_code=2)), changed(container, own_mounts=lambda: None):
        ok, said = doctor.starts_in_a_container(a, runs_dir=d)
    assert not ok and said.startswith("`program.py --version` ended with exit code 2 in a session's container") and said.endswith("It said: no such option: --version"), said


def test_in_a_container_without_the_docker_socket_the_doctor_gives_no_advice_about_docker():
    """`./dfb --docker doctor`: the benchmark's container is given this machine's Docker socket only where its command asks
    for container isolation (dfbench/docker.py). Asked there about the sandbox way, the row about Docker said to see
    that the Docker daemon runs and to name the docker command with DFB_DOCKER: the daemon ran, and that very command
    had started the container the doctor was in. The row says that the question is not asked there, and which command
    asks it. Nothing is started: Docker's answer and the files that tell such a container are stand-ins."""
    from dfbench import container, docker
    d = T.scratch("doctor_no_socket")
    failed = (False, "`docker version` failed (Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?): see that the Docker daemon "
                     "runs. " + container._WITH_SUDO)
    names, real, plain = ["docker for session containers", "session image", "a session container starts closed"], os.path.exists, {k: v for k, v in os.environ.items() if k != "DOCKER_HOST"}
    image, elsewhere = os.path.join(d, "image"), os.path.join(d, "elsewhere")      # DFB_HOME in the benchmark's image (it holds the record of its build), and anywhere else
    os.makedirs(image)
    os.makedirs(elsewhere)
    open(os.path.join(image, "BUILD"), "w").close()

    def rows_where(in_a_container, with_the_socket, needed=False, home=image, command=sys.executable):
        """The rows where Docker does not answer. command: the docker command of the machine's settings (a program that is there stands for the image's client)."""
        there = {"/.dockerenv": in_a_container, docker.SOCKET: with_the_socket}
        with changed(container, docker_answers=lambda *a, **kw: failed), changed(os.path, exists=lambda p: there[p] if p in there else real(p)), changed(os, environ=plain), \
                changed(C, HOME=home, DOCKER=[command]):
            found = doctor.container_rows(needed)
        assert [r[0] for r in found] == names and not any(r[1] for r in found) and all(r[3] is needed for r in found), found
        return [r[2] for r in found]

    for needed in (False, True):
        said = rows_where(True, False, needed)
        assert said[0].startswith("not asked here: this container was given no Docker socket") and "`./dfb --docker doctor --isolation container` asks it" in said[0], said[0]
        assert "DFB_DOCKER" not in said[0] and "daemon runs" not in said[0] and "not looked for (Docker is not asked here)" in said[1] and said[2] == "not tried (Docker is not asked here)", said
    # on the machine itself, in the benchmark's container with the socket, in a container that is not the benchmark's, and where the docker command is not there: Docker's own answer
    for where in (dict(in_a_container=False, with_the_socket=False), dict(in_a_container=True, with_the_socket=True), dict(in_a_container=True, with_the_socket=False, home=elsewhere),
                  dict(in_a_container=True, with_the_socket=False, command=NOWHERE)):
        said = rows_where(**where)
        assert said[0] == failed[1] and "not looked for (Docker does not answer)" in said[1] and said[2] == "not tried (Docker does not answer)", (where, said)
    # what tells such a container: the file Docker puts into every container, the record of the image's build, a docker command, and no socket where it looks for one
    mark, socket = os.path.join(d, "dockerenv"), os.path.join(d, "docker.sock")
    with changed(os, environ=plain), changed(C, HOME=image, DOCKER=[sys.executable]):
        assert doctor.no_docker_by_design(mark, socket) is False, "no container"
        open(mark, "w").close()
        assert doctor.no_docker_by_design(mark, socket) is True, "the benchmark's container without the socket"
        with changed(C, HOME=elsewhere):
            assert doctor.no_docker_by_design(mark, socket) is False, "a container that is not of the benchmark's image"
        with changed(C, DOCKER=[NOWHERE]):
            assert doctor.no_docker_by_design(mark, socket) is False, "no docker command"
        with changed(os, environ=dict(plain, DOCKER_HOST="tcp://127.0.0.1:2375")):
            assert doctor.no_docker_by_design(mark, socket) is False, "a daemon that is reached in another way"
        open(socket, "w").close()
        assert doctor.no_docker_by_design(mark, socket) is False, "a container that was given the socket"


# ------------------------------------------------------------------------------------------------ what is printed, and how it ends
def test_what_dfb_doctor_prints_and_how_it_ends():
    d = T.scratch("doctor_check")
    ds, runs = T.dataset(d), os.path.join(d, "runs")
    good, broken = T.agent(d, "model"), T.agent(d, "model", name="broken", argv=[])
    with changed(C, DOCKER=[NOWHERE]), changed(doctor, starts_in_a_session=lambda a, *x, **k: (True, "made-up 1.0")):
        found = doctor.rows(ds, "closed-book", good, runs_dir=runs, isolation="sandbox", containers=True)
        ok, text = printed(doctor.check, ds, "closed-book", good, runs, "sandbox")
        bad, text_bad = printed(doctor.check, ds, "closed-book", broken, runs, "sandbox")
    lines = text.split("\n")
    assert len(lines) >= len(found) + 2 and lines[len(found)] == "", "one line for every row, an empty one, then what it comes to"
    for (what, there, detail, needed), line in zip(found, lines):         # the word of a row: there, a note, missing for this run, or absent and not needed
        word = "ok" if there else "note" if there is None else "MISSING" if needed else "absent"
        if what == "session cores free now":                             # (counted when the row is made, and the rows and the text here are two calls: a session of
            detail, line = (re.sub(r"\d+ of (\d+)$", r"N of \1", x) for x in (detail, line))      # another run or suite that began or ended between them made the test fail)
        assert line.startswith(f"{word:7s} {what}") and line.endswith(detail), (what, there, needed, line)
    missing = [what.strip() for what, there, _, needed in found if needed and there is False]
    assert ok == (not missing) and ok == (not re.search(r"^MISSING ", text, re.M)), "it is ready exactly when no row is MISSING"
    last = lines[len(found) + 1]
    if ok:
        assert last.startswith("This machine can run the benchmark with its sessions in the sandbox (`--isolation sandbox`)."), last
    else:
        assert last.startswith(f"{len(missing)} things are MISSING for a run of {ds}, closed-book with its sessions in the sandbox (`--isolation sandbox`): {'; '.join(missing)}"), last
    assert re.search(r"^absent +docker for session containers", text, re.M), "what the other way needs is shown, and is not missing for this one"
    # an agent whose description is not usable: missing for a run of that agent, with what is wrong
    assert bad is False and re.search(r"^MISSING agent broken +.*`argv` is missing", text_bad, re.M) and "agent broken" in text_bad.strip().split("\n")[-2], text_bad[-800:]
    assert not os.path.exists(runs), "the doctor changes nothing"
    # the command ends with 1 where something is missing, and names it
    p = T.dfb("doctor", "-d", ds, "--setting", "closed-book", "-a", broken, "-o", runs, env={"DFB_DOCKER": NOWHERE})
    assert p.returncode == 1 and re.search(r"^MISSING agent broken", p.stdout, re.M) and "things are MISSING for a run" in p.stdout and "Traceback" not in p.stderr, p.stdout[-800:] + p.stderr
    assert re.search(r"^(ok|note) +crash handler of the machine", p.stdout, re.M), "the row about the machine's crash handler is printed"


# ------------------------------------------------------------------------------------------------ dfb doctor --data
STAND_IN = r'''#!/usr/bin/env python3
"""Stands for scripts/data/check_data.py in a test: notes what it was asked, and ends as the file `answer` beside it says."""
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "asked.jsonl"), "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\n")
print("the data was looked at")
sys.exit(int(open(os.path.join(here, "answer")).read()))
'''


def test_the_doctor_hands_the_data_to_the_script_that_checks_it():
    """`dfb doctor --data`: the data of the open-book settings is gone through file by file by scripts/data/check_data.py.
    The doctor names it the setting and the dataset it was asked about, and takes its answer."""
    d = T.scratch("doctor_data")
    where = os.path.join(d, "scripts", "data")
    os.makedirs(where)
    with changed(C, ROOT=d):
        ok, said = printed(doctor.data, "casp12", "open-book")
        assert ok is False and "check_data.py is not here" in said, "a checkout without the script: said, and not taken for data in order"
        with open(os.path.join(where, "check_data.py"), "w") as f:
            f.write(STAND_IN)
        asked = []
        for answer, call, want in ((0, ("casp12", "sequence-only"), ["--setting", "sequence-only", "--dataset", "casp12"]), (0, (), ["--setting", C.SETTING]),
                                   (1, (None, "open-book"), ["--setting", "open-book"]), (2, ("casp16",), ["--setting", C.SETTING, "--dataset", "casp16"])):
            with open(os.path.join(where, "answer"), "w") as f:
                f.write(str(answer))
            assert doctor.data(*call) is (answer == 0), (answer, call)
            asked.append(want)
        assert T.read_jsonl(os.path.join(where, "asked.jsonl")) == asked, "the script is told the setting, and the dataset where one was named"
    # the script that comes with the benchmark takes these two options
    script = os.path.join(T.REPO, "scripts", "data", "check_data.py")
    assert os.path.isfile(script), "scripts/data/check_data.py is what `dfb doctor --data` starts"
    with open(script) as f:
        text = f.read()
    assert '"--setting"' in text and '"--dataset"' in text, "scripts/data/check_data.py no longer takes --setting and --dataset, which `dfb doctor --data` gives it"


if __name__ == "__main__":
    T.main(globals())
