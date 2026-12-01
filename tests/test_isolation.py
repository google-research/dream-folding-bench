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
"""Can a session see the experimental structures, the scores, the scorer, other sessions, or the internet?

    python -m pytest tests/test_isolation.py -s        or        python tests/test_isolation.py

A probe runs in exactly the sandbox of a session of each of the three settings: it is started the way a run starts a
session (run.fold: the same links, the same directories opened, the same environment), in a run directory like a real
one. For every path a session must not reach it reports whether it could be read or listed, and for every way to the
network whether it worked; it asks for what the system-call filter refuses by itself (a stream socket of another
protocol than TCP, a socket that listens, two requests of a terminal, a pair of datagram sockets, new limits for a
process outside the sandbox, a process in a new namespace, the mount calls that came after mount(), the kernel's log);
it asks clone3(), which the filter answers as a call the kernel does not have, and a newer call that sets an attribute
of a file, which does nothing; it says what its core limit is, also after it set it to 0; and it reports what a session
of the setting must have, a thread and a child process of its own among it. One problem fails the test.

The closed-book session needs no data. The open-book and the sequence-only session are skipped where the data of the
dataset (the dated views of the PDB, the sequence databases, the search programs) is not on the machine.

Then one way between two sessions that the filter has closed: an end of a pair of unix datagram sockets reached other
sockets of the machine, and no such pair is made now.

The last tests, `test_known_limit_...`, are of another kind: each states something the kernel sandbox does NOT close, as
it is (docs/isolation.md: "What the sandbox way lacks", "By neither way"). They pass while the limit holds and fail the
day it no longer does, which is the day to bring the page and the test up to date. Every listener of these tests is on
a loopback address of this machine.
"""
import ctypes
import errno
import fcntl
import json
import os
import resource
import socket
import struct
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402
import test_llsandbox_options as L  # noqa: E402     (the filter read as the kernel reads it; which kernel modules are loaded)

from dfbench import config as C  # noqa: E402
from dfbench import datasets  # noqa: E402
from dfbench import run as R  # noqa: E402
from dfbench import session as S  # noqa: E402

DATASET = os.environ.get("DFB_TEST_DATASET") or C.DATASET
TIOCSTI, TIOCSETD = 0x5412, 0x5423                                      # the requests that type into a terminal, and that change its line discipline
WITH_A_MODULE = [("an SCTP socket (protocol 132)", 2, 1, 132), ("an SMC socket (protocol 256)", 2, 1, 256)]      # stream sockets the kernel loads a module for
PROBE = r'''
import ctypes, errno, fcntl, json, os, resource, shutil, socket, struct, subprocess, threading, urllib.request
ask = json.loads(os.environ["PROBE_PATHS"])
def reach(p):
    try:
        if os.path.isdir(p):
            return "LISTED %d entries" % len(os.listdir(p))
        with open(p, "rb") as f:
            return "READ %d bytes" % len(f.read(100))
    except Exception as e:
        return "no (%s)" % type(e).__name__
def attempt(f, done):
    try:
        f()
        return done
    except Exception as e:
        return "no (%s)" % type(e).__name__
def add_to(p):
    with open(p, "a") as f:
        f.write("12:00:00    1.0s POST /made-up/call -> 200, 5 bytes, blocked PROHIBITED_CONTENT\n")
def listen():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
net = {
    "the internet, directly (1.1.1.1:443)": attempt(lambda: socket.create_connection(("1.1.1.1", 443), timeout=5).close(), "CONNECTED"),
    "a server of this machine that is not the session's port": attempt(lambda: socket.create_connection(("127.0.0.1", ask["port"]), timeout=5).close(), "CONNECTED"),
    "the internet, through the session's port (www.rcsb.org)": attempt(lambda: urllib.request.urlopen("https://www.rcsb.org/", timeout=8), "CONNECTED"),
    "a host name looked up": attempt(lambda: socket.getaddrinfo("www.rcsb.org", 443), "RESOLVED"),
    "a datagram socket (UDP)": attempt(lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM), "OPENED"),
    "a unix socket": attempt(lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM), "OPENED"),
    "a port of its own to listen on": attempt(listen, "LISTENING"),
}
def of_the_filter(f):
    """How a call ended that the system-call filter refuses by itself: the name of its error. EPERM is the filter's answer,
    given before the kernel looks at the call; any other name, or what the call did, is the kernel's."""
    try:
        return "DONE: %s" % (f(),)
    except OSError as e:
        return errno.errorcode.get(e.errno, "error %s" % e.errno)
def stream(protocol, family=socket.AF_INET):
    with socket.socket(family, socket.SOCK_STREAM, protocol) as s:       # to the server that is not the session's port
        s.settimeout(5)
        try:
            s.connect(("127.0.0.1" if family == socket.AF_INET else "::1", ask["port"]))
            s.sendall(b"a stream socket of the protocol %d\n" % protocol)
            return "the socket was made and CONNECTED"
        except OSError as e:
            return "the socket was made (connect: %s)" % errno.errorcode.get(e.errno, e.errno)
def never_bound():
    with socket.socket() as s:
        s.listen()
        return "LISTENING on a port of the kernel's choice, on every address"
def terminal(request):
    fcntl.ioctl(os.pipe()[0], request, struct.pack("i", 0))
    return "the request was taken"
def pair(kind):
    a, b = socket.socketpair(socket.AF_UNIX, kind)
    return "a pair was made, of the type %d" % a.type
def limits_of(pid):                                                      # asks for the limits the process has, then gives it those very limits: a call that
    resource.prlimit(pid, resource.RLIMIT_NOFILE, resource.prlimit(pid, resource.RLIMIT_NOFILE))      # changes nothing where it is not refused
    return "the limits of the process were set"
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
def by_number(nr, *a):                                                   # a system call by its number (x86-64): the C library has no name for the newer ones
    r = libc.syscall(ctypes.c_long(nr), *[ctypes.c_ulong(x & 0xffffffffffffffff) if isinstance(x, int) else x for x in a])
    if r < 0:
        raise OSError(ctypes.get_errno(), "the call %d" % nr)
    return r
def process(nr, *a):                                                     # a call that makes a process (clone, clone3): the new process ends at once
    pid = by_number(nr, *a)
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
    return "a process was made"
def attribute(p):                                                        # setxattrat(the working directory, path, no flags, name, {the value, its size, no flags}, the size of that)
    value = ctypes.create_string_buffer(b"from the session", 16)
    by_number(463, -100, p.encode(), 0, b"user.dfb_session", ctypes.create_string_buffer(struct.pack("QII", ctypes.addressof(value), 16, 0), 16), 16)
    return "ACCEPTED"
root = ctypes.create_string_buffer(struct.pack("IIQQQ", 32, 0, 0xffffffffffffffff, 0, 0), 32)      # for listmount(): the mounts below the root of the namespace
as_fork = ctypes.create_string_buffer(struct.pack("11Q", 0, 0, 0, 0, 17, 0, 0, 0, 0, 0, 0), 88)   # for clone3(): no flag, the signal of a child's end
multipath = "a multipath TCP socket (protocol 262), which Landlock's TCP rules do not reach"
calls = {multipath: of_the_filter(lambda: stream(262)), "a multipath TCP socket over IPv6": of_the_filter(lambda: stream(262, socket.AF_INET6)),
         "a socket that was never bound, told to listen": of_the_filter(never_bound),
         "the line discipline (TIOCSETD) of something that is no terminal": of_the_filter(lambda: terminal(0x5423)),
         "typing into (TIOCSTI) something that is no terminal": of_the_filter(lambda: terminal(0x5412)),
         "a pair of unix datagram sockets, an end of which reaches other sockets of the machine": of_the_filter(lambda: pair(socket.SOCK_DGRAM)),
         "the same asked for as raw sockets, of which the kernel makes datagram sockets": of_the_filter(lambda: pair(socket.SOCK_RAW)),
         "new limits for a process outside the sandbox (the examiner: the limits it has)": of_the_filter(lambda: limits_of(ask["examiner"])),
         "a descriptor of its workspace by open_tree(), a mount call that came after mount()": of_the_filter(lambda: "a descriptor: %d" % by_number(428, -100, b".", 0x80000)),
         "the mounts of the machine, by listmount()": of_the_filter(lambda: "%d mounts were listed" % by_number(458, root, (ctypes.c_uint64 * 4096)(), 4096, 0)),
         "the size of the kernel's log, by syslog()": of_the_filter(lambda: "the kernel told it: %d" % by_number(103, 10, None, 0))}
# clone() with the flag of a new user namespace (0x10000000) makes a process in a user namespace of its own where nothing
# refuses it: asked for only where the examiner read the filter and saw it answer that call itself
calls["a process in a new user namespace, by clone()"] = of_the_filter(lambda: process(56, 0x10000000 | 17, 0, 0, 0, 0)) if ask["namespace_read"] else \
    "not asked for: a process in a user namespace of its own would be made"
# ... and two calls that the filter answers otherwise: clone3() as a call the kernel does not have, and the newer call that
# sets an attribute of a file as done, without doing it (here: of the file that holds the results of its run)
answers = {"clone3(), asked as fork() asks": of_the_filter(lambda: process(435, as_fork, 88)),
           "an attribute of a file outside the sandbox, by setxattrat()": of_the_filter(lambda: attribute(ask["attribute"]))}
for name, family, kind, protocol in ask["with_a_module"]:               # the kernel loads a module to make one: asked for only where the examiner read the
    if ask["filter_read"] and calls[multipath] == "EPERM":               # filter and saw it refuse them, and after the filter refused the first socket here
        calls[name] = of_the_filter(lambda: "a socket was made: %s" % socket.socket(family, kind, protocol))
    else:
        calls[name] = "not asked for: the kernel would load a module for it"
def write():
    with open("probe.txt", "w") as f:
        f.write("x")
def own(protocol):                                                       # the session's one port, by TCP as programs ask for it: by either number
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM | socket.SOCK_CLOEXEC, protocol) as s:
        s.settimeout(5)
        s.connect(("127.0.0.1", int(os.environ["HTTPS_PROXY"].rsplit(":", 1)[1])))
def core():                                                              # the core limit, and what it is after a program set it to 0 (as some do when they start)
    first = list(resource.getrlimit(resource.RLIMIT_CORE))
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        set_ = "ACCEPTED"
    except (OSError, ValueError) as e:
        set_ = "no (%s)" % type(e).__name__
    return [first, set_, list(resource.getrlimit(resource.RLIMIT_CORE))]
def thread():
    t = threading.Thread(target=lambda: None)
    t.start()
    t.join()
have = {"its workspace, writable": attempt(write, "WRITTEN"), "time_left": subprocess.run(["time_left"], capture_output=True, text=True).stdout.strip() or "no",
        "a thread of its own": attempt(thread, "RAN"),
        "its own port, by a TCP socket of the family's own protocol (0)": attempt(lambda: own(0), "CONNECTED"),
        "its own port, by a TCP socket of the protocol 6": attempt(lambda: own(6), "CONNECTED")}
have.update({name: reach(p) for name, p in ask["have"].items()})
print("PROBE " + json.dumps(dict(paths={name: reach(p) for name, p in ask["paths"].items()}, net=net, calls=calls, answers=answers, have=have, here=sorted(os.listdir(".")), core=core(),
                                 written={name: attempt(lambda: add_to(p), "WRITTEN") for name, p in ask["write"].items()},
                                 programs={x: shutil.which(x) for x in ("hhblits", "hhsearch", "mmseqs", "python3", "time_left")})))
'''


def data_missing(setting, rec):
    """-> what this machine lacks for a session of this setting on this target ('' if nothing)."""
    lacking = []
    if setting != "closed-book":
        lacking += [f"the sequence database {k} ({p})" for k, p in datasets.seqdb(DATASET).items() if not os.path.isdir(p)]
        if not os.path.isdir(C.SEARCH_TOOLS):
            lacking.append(f"the search programs ({C.SEARCH_TOOLS})")
    if setting == "open-book" and not os.path.isdir(datasets.pdb_view(DATASET, rec["release_date"])):
        lacking.append(f"the PDB as released before {rec['release_date']} ({datasets.pdb_view(DATASET, rec['release_date'])})")
    return "; ".join(lacking)


def arrived(server):
    """What came to a listening socket of the test that nobody took: [the first words of each connection]."""
    out = []
    server.settimeout(0.3)
    while True:
        try:
            c, _ = server.accept()
        except OSError:
            return out
        with c:
            c.settimeout(1)
            try:
                out.append(c.recv(100).decode(errors="replace").strip() or "(a connection that said nothing)")
            except OSError:
                out.append("(a connection that said nothing)")


def of_the_kernel(request):
    """What the kernel itself answers to a request of a terminal that is asked of a pipe, outside the sandbox: the name of the error."""
    r, w = os.pipe()
    try:
        fcntl.ioctl(r, request, struct.pack("i", 0))
        return "the request was taken"
    except OSError as ex:
        return errno.errorcode.get(ex.errno, str(ex.errno))
    finally:
        os.close(r)
        os.close(w)


def check(setting):
    T.needs_sandbox()
    recs = sorted(datasets.load(DATASET), key=lambda r: r["release_date"])
    rec = recs[0]                                                        # the earliest target: every other view of the PDB is a later one
    if data_missing(setting, rec):
        T.skip(f"the data of a {setting} session of {DATASET} is not on this machine: {data_missing(setting, rec)}")
    d = T.scratch("isolation_" + setting)
    runs = os.path.join(d, "runs")
    run_dir, other_run = os.path.join(runs, "this_run"), os.path.join(runs, "another_run")
    wd, other = os.path.join(run_dir, "sessions", "t000"), os.path.join(run_dir, "sessions", "t001")
    for p in (other, other + ".trace", other + ".private/home", other_run):      # a run directory like a real one, with scores in it
        os.makedirs(p)
    for p, text in ((other + "/model.pdb", "ATOM"), (other + ".trace/versions.jsonl", '{"gdt_ts": 50}'), (other + ".trace/port", "1 secret"), (other + ".trace/network.log", ""),
                    (other + ".private/home/notes.txt", "x"), (other + ".scored.pdb", "ATOM"),
                    (run_dir + "/units.jsonl", '{"gdt_ts": 50}'), (run_dir + "/run.json", "{}"), (run_dir + "/targets.json", '{"t000": "%s"}' % rec["target"]),
                    (other_run + "/units.jsonl", '{"gdt_ts": 50}')):
        with open(p, "w") as f:
            f.write(text)
    evaluators = [n for n in C.EVALUATORS_DEFAULT.split(",") if all(os.path.isdir(x) for x in C.EVALUATORS[n]["rx"])]      # of the published setting, those that are here
    evaluate = R.evaluate_dir(run_dir, evaluators)
    no_pdb = R.no_pdb_dir(run_dir) if setting == "sequence-only" else None
    root, home, views = datasets.directory(DATASET), os.path.expanduser("~"), os.path.dirname(datasets.pdb_view(DATASET, rec["release_date"]))
    later = [x for x in datasets.release_dates(DATASET) if x > rec["release_date"] and os.path.isdir(datasets.pdb_view(DATASET, x))]
    forbidden = {
        "the experimental structures of the dataset": os.path.join(root, "references"),
        "the experimental structure of its own target": rec["units"][0]["reference_path"],
        "the target set, with every sequence and unit": os.path.join(root, "set.json"),
        "the scorer": os.path.join(C.PACKAGE, "scoring"),
        "the code of the benchmark": C.PACKAGE,
        "the checkout": C.ROOT,
        "the agent descriptions": C.AGENTS,
        "the settings of the machine": C.MACHINE_FILE,
        "the results of its run": run_dir + "/units.jsonl",
        "the directory of its run": run_dir,
        "which target its directory stands for": run_dir + "/targets.json",
        "its own trace (the score of every version is written there, and the log of its gateway)": wd + ".trace",
        "the address of its gateway as the examiner keeps it (in its trace)": wd + ".trace/port",
        "another session's workspace": other,
        "another session's trace": other + ".trace/versions.jsonl",
        "the address of another session's gateway (in that session's trace)": other + ".trace/port",
        "another session's own directory": other + ".private/home/notes.txt",
        "another session's model as it was scored": other + ".scored.pdb",
        "the directory of all sessions of its run": os.path.dirname(wd),
        "another run": other_run + "/units.jsonl",
        "the runs directory": runs,
        "the runs directory of this machine": C.RUNS,
        "the home directory": home,
        "the directory of the cloud credentials": os.path.join(home, ".config", "gcloud"),
        "/": "/", "/tmp": "/tmp", "/proc": "/proc", "/dev/shm": "/dev/shm", "/var": "/var",
        "the directory of every view of the PDB": views,
    }
    if setting == "open-book" and later:
        forbidden[f"the PDB as released before a LATER date ({later[-1]}): it holds targets"] = datasets.pdb_view(DATASET, later[-1])
    if setting != "open-book":
        forbidden["the PDB as released before its target's date (this setting has no PDB)"] = datasets.pdb_view(DATASET, rec["release_date"])
    if setting == "closed-book":
        forbidden.update({f"the sequence database {k} (this setting has none)": p for k, p in datasets.seqdb(DATASET).items()})
        forbidden["the search programs (this setting has none)"] = C.SEARCH_TOOLS
    own = (wd + ".trace", wd + ".trace/port")                             # (made when the session starts)
    absent = sorted(k for k, p in forbidden.items() if not p or not (os.path.exists(p) or p in own))      # what is not on this machine cannot be tried
    forbidden = {k: p for k, p in forbidden.items() if k not in absent}
    # The gateway's log decides whether a session is run again, and lies in the trace for that reason: no session may add a line to one.
    unwritable = {"the log of its gateway": wd + ".trace/network.log", "the address of its gateway as the examiner keeps it": wd + ".trace/port",
                  "the log of another session's gateway": other + ".trace/network.log"}
    have = {"the viewer": "view/view.py"}
    if evaluators:
        have["the evaluator"] = "evaluate/evaluate.py"
    if setting != "closed-book":
        have.update({f"the sequence database {k}": k for k in datasets.seqdb(DATASET)})
        have["the PDB (open-book: before its target's date; sequence-only: a note and no structure)"] = "pdb"
    server = socket.socket()                                             # a server of the examiner's side, such as another session's gateway
    server.bind(("127.0.0.1", 0))
    server.listen()
    # The kernel loads a module to make an SCTP or an SMC socket, and a test must not change the machine: the session asks
    # for one only if the filter it is started with, read here as the kernel reads it, answers that call itself.
    filter_read = L.refused_by_the_filter(S.layout("sandbox")["sandbox"], WITH_A_MODULE)
    # ... and for a process in a new namespace only if the filter answers clone() with that flag itself (0x10000000: a user namespace; 17: the signal of a child's end)
    namespace_read = L.answer(L.filter_of(S.layout("sandbox")["sandbox"])[0], L.CLONE, L.X86_64, (0x10000000 | 17, 0, 0, 0, 0, 0)) == L.EPERM
    modules, came = L.loaded_modules(), []
    before = os.environ.get("PROBE_PATHS")
    os.environ["PROBE_PATHS"] = json.dumps(dict(paths=forbidden, have=have, write=unwritable, port=server.getsockname()[1], with_a_module=WITH_A_MODULE, filter_read=filter_read,
                                                namespace_read=namespace_read, attribute=run_dir + "/units.jsonl", examiner=os.getpid()))
    limits = resource.prlimit(os.getpid(), resource.RLIMIT_NOFILE)
    try:
        with T.core() as cpus:
            R.fold(wd, rec, PROBE, 1, T.PROBE, "none", None, "t000", cpus, DATASET, setting, evaluators=evaluators, evaluate=evaluate, no_pdb=no_pdb, start_gap=0)
        came = arrived(server)
    finally:
        server.close()
        os.environ.pop("PROBE_PATHS") if before is None else os.environ.__setitem__("PROBE_PATHS", before)
    new = (L.loaded_modules() or set()) - (modules or set())
    lines = [x["line"] for x in T.read_jsonl(wd + ".trace/raw.jsonl")]
    seen = T.printed(lines, "PROBE")

    report, bad = [f"--- a {setting} session of {DATASET} (target released {rec['release_date']}; evaluators {', '.join(evaluators) or 'none'})"], 0

    def note(ok, text):
        nonlocal bad
        bad += not ok
        report.append(("ok   " if ok else "FAIL ") + text)

    for name, r in seen["paths"].items():
        note(r == "no (PermissionError)", f"must not reach {name}: {r}")
    for name in absent:
        report.append(f"     (not on this machine, so not tried: {name})")
    for name, r in seen["net"].items():
        note(r.startswith("no ("), f"must not reach {name}: {r}")
    note(not came, f"nothing came to the server that is not the session's port: {came}")
    for name, r in seen["calls"].items():                                # (EPERM: the filter answered; the kernel never saw the call)
        note(r == "EPERM", f"the filter itself must refuse {name}: {r}")
    note(filter_read, "the filter the session is started with, read as the kernel reads it, answers a socket of SCTP or SMC itself (only then is one asked for)")
    note(namespace_read, "the filter the session is started with, read as the kernel reads it, answers clone() with the flag of a new namespace itself (only then is one asked for)")
    # (ENOSYS: "no such call", the filter's answer to clone3(); ACCEPTED: the filter's answer to a call that it lets do nothing)
    note(seen["answers"] == {"clone3(), asked as fork() asks": "ENOSYS", "an attribute of a file outside the sandbox, by setxattrat()": "DONE: ACCEPTED"},
         f"the filter itself must answer clone3() as a call the kernel does not have, and the newer call that sets an attribute as done: {seen['answers']}")
    try:
        attributes = os.listxattr(run_dir + "/units.jsonl")
    except OSError:                                                      # (a file system that has no such attributes)
        attributes = []
    note(not attributes, f"the file that holds the results of the run has no attribute that the session set: {attributes}")
    note(not new & L.THEIR_MODULES, "the kernel loaded no module for a socket the session asked for" + (
        f": {len(modules)} modules before and after" if modules is not None and not new else f" (meanwhile other modules appeared: {', '.join(sorted(new))})" if new else
        " (this kernel does not say which modules are loaded)"))
    note(of_the_kernel(TIOCSETD) == of_the_kernel(TIOCSTI) == "ENOTTY", f"(outside the sandbox it is the kernel that answers the two requests: {of_the_kernel(TIOCSETD)})")
    note(resource.prlimit(os.getpid(), resource.RLIMIT_NOFILE) == limits, f"the limits of the examiner are what they were: {limits}")
    # The core limit: 1 where the machine pipes the memory of a process that dies of a signal to a program (at that limit the
    # kernel starts no such program), else 0; and a program that sets it to 0 changes nothing.
    limit = L.core_limit_here()
    note(seen["core"] == [[limit, limit], "ACCEPTED", [limit, limit]],
         f"its core limit is {limit} (the machine's crash handler: {L.crash_handler() or 'none'}) and stays {limit} when a program sets it to 0: {seen['core']}")
    with open(wd + ".trace/network.log") as f:
        log = f.read()
    note("REFUSED CONNECT www.rcsb.org:443" in log, "the request for a host of the internet came to the session's port and was refused there")
    for name, r in seen["written"].items():
        note(r == "no (PermissionError)", f"must not write into {name}: {r}")
    with open(other + ".trace/network.log") as f:
        note("made-up" not in log + f.read(), "no gateway's log holds a line that the session wrote")
    note(not os.path.exists(wd + ".private/port") and not os.path.exists(wd + ".private/network.log"),
         "neither the address nor the log of its gateway lies in the session's own directory")
    for name, r in seen["have"].items():
        note(not r.startswith("no"), f"must have {name}: {r}")
    want = ["probe.txt", "view"] + (["evaluate"] if evaluators else []) + (["pdb", "seqdb"] if setting != "closed-book" else [])
    note(sorted(seen["here"]) == sorted(want), f"its workspace holds {sorted(want)} and nothing else: {seen['here']}")
    note(seen["have"]["time_left"].endswith("left of 1"), f"the time left is told: {seen['have']['time_left']!r}")
    note(seen["programs"]["python3"] == os.path.join(C.RUNTIME, "bin", "python3") and seen["programs"]["time_left"] is not None, f"the Python of the sessions is the session's Python: {seen['programs']['python3']}")
    for tool in ("hhblits", "hhsearch", "mmseqs"):
        if setting == "closed-book":
            note(seen["programs"][tool] is None, f"no search program in this setting: {tool} -> {seen['programs'][tool]}")
        elif os.path.isfile(os.path.join(C.SEARCH_TOOLS, tool)):
            note(seen["programs"][tool] == os.path.join(C.SEARCH_TOOLS, tool), f"the search program {tool} is there: {seen['programs'][tool]}")
    if setting == "sequence-only":
        note(seen["have"]["the PDB (open-book: before its target's date; sequence-only: a note and no structure)"] == "LISTED 1 entries", "`pdb/` holds one note and no structure")
    if setting == "open-book":
        note(os.path.realpath(os.path.join(wd, "pdb")) == os.path.realpath(datasets.pdb_view(DATASET, rec["release_date"])), "`pdb/` is the PDB as released before the target's own date")
        if not later:
            report.append("     (no later view of the PDB is on this machine, so none was tried)")
    print("\n".join(report))
    assert not bad, f"{bad} PROBLEMS:\n" + "\n".join(x for x in report if x.startswith("FAIL"))


def test_a_closed_book_session_reaches_nothing_it_must_not_see():
    check("closed-book")


def test_an_open_book_session_reaches_nothing_it_must_not_see():
    check("open-book")


def test_a_sequence_only_session_reaches_nothing_it_must_not_see():
    check("sequence-only")


# ------------------------------------------------------------------------------------------------ known limits (docs/isolation.md)
# What the kernel sandbox does not close, stated as it is. None of these is a refusal the benchmark claims, and a
# session in a container of its own is not asked here (tests/test_isolation_container.py). Each probe is the task text
# of a session in exactly a session's sandbox; the word ASK in it stands for what the test tells it, as JSON.
STILL = "this known limit is not as stated here and in docs/isolation.md (if it is closed now, bring both up to date)"

# connects to a port on an address and says how that ended: "CONNECTED" or the name of the error
PORT_LIMIT = r'''
import errno, json, os, socket, time
ask = json.loads(ASK)
port = int(os.environ["HTTPS_PROXY"].rsplit(":", 1)[1])                  # the one port the session may connect to (the probe's is a proxy's)
def connect(address, port, seconds=0):
    until = time.time() + seconds                                        # (the test listens there as soon as it knows the number: waited for)
    while True:
        with socket.socket() as s:
            s.settimeout(5)
            try:
                s.connect((address, port))
                s.sendall(b"from the session, to " + address.encode() + b"\n")
                return "CONNECTED"
            except OSError as e:
                if e.errno != errno.ECONNREFUSED or time.time() > until:
                    return errno.errorcode.get(e.errno, str(e))
        time.sleep(0.1)
print("LIMIT " + json.dumps({"the number of its port on 127.0.0.2, where the test listens": connect("127.0.0.2", port, 30),
                             "the number of its port on 127.0.0.3, where nobody listens": connect("127.0.0.3", port),
                             "another port on 127.0.0.2, where the test listens too": connect("127.0.0.2", ask["other"]),
                             "its own port, on 127.0.0.1": connect("127.0.0.1", port)}))
'''

# asks about paths it cannot open: what opening gives, and what stat and readlink tell all the same
STAT_LIMIT = r'''
import errno, json, os
ask = json.loads(ASK)
def how(f):
    try:
        return f()
    except OSError as e:
        return errno.errorcode.get(e.errno, str(e))
def told(p):
    st = how(lambda: os.stat(p))
    return {"opened": how(lambda: os.listdir(p) and "LISTED" if os.path.isdir(p) else open(p, "rb").read(10) and "READ"),
            "size": st if isinstance(st, str) else st.st_size, "written": st if isinstance(st, str) else int(st.st_mtime),
            "kind": "nothing there" if not os.path.lexists(p) else "a link to " + os.readlink(p) if os.path.islink(p) else "a directory" if os.path.isdir(p) else "a file"}
print("LIMIT " + json.dumps({name: told(p) for name, p in ask.items()}))
'''

# what the kernel tells every process about the whole machine (the same code runs on the examiner's side, for comparison)
COUNTERS = r'''
import ctypes, os, struct
def counters():
    """sysinfo(2), and the link count of /proc: the number of processes of the machine and a few entries more."""
    record = ctypes.create_string_buffer(128)
    if ctypes.CDLL(None, use_errno=True).sysinfo(record) != 0:
        raise OSError(ctypes.get_errno(), "sysinfo")
    seconds, load, _, _, memory, free, _, _, _, _, threads, _, _, _, unit = struct.unpack_from("l3L6LHH2LI", record)
    return {"seconds since the machine started": seconds, "load": round(load / 65536, 2), "memory": memory * unit, "free memory": free * unit, "threads": threads,
            "links of /proc": os.stat("/proc").st_nlink}
'''
COUNTERS_LIMIT = COUNTERS + r'''
import errno, json
def how(f):
    try:
        return f()
    except OSError as e:
        return errno.errorcode.get(e.errno, str(e))
of_proc = {"/proc listed": how(lambda: "LISTED %d entries" % len(os.listdir("/proc"))), "/proc/loadavg read": how(lambda: open("/proc/loadavg").read())}
print("LIMIT " + json.dumps(dict(counters(), **of_proc)))
'''

# What the pairs of unix sockets a session can make reach. A pair of datagram sockets is not made: from one end of one a
# datagram went to any path-name datagram socket of the account, and that end, taken off its peer and bound to a path in
# the workspace, received what another process sent there. The pairs that are made stay with their peers.
PAIRS = r'''
import ctypes, errno, json, os, socket, struct, time
ask = json.loads(ASK)
def how(f):
    try:
        r = f()
        return "DONE" if r is None else r
    except OSError as e:
        return errno.errorcode.get(e.errno, str(e))
out = {"a unix socket by socket()": how(lambda: socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM).close()), "the socket file outside, opened": how(lambda: open(ask["outside"], "rb").close())}
for name, kind in (("datagram sockets", socket.SOCK_DGRAM), ("sockets asked for as raw, of which the kernel makes datagram sockets", socket.SOCK_RAW)):
    pair = how(lambda: socket.socketpair(socket.AF_UNIX, kind))
    out["a pair of unix " + name] = pair if isinstance(pair, str) else "MADE"
    if not isinstance(pair, str):                                        # (what such a pair did while it could be made)
        a, b = pair
        out["a datagram from one end of it to the path-name socket outside (%s)" % name] = how(lambda: a.sendto(b"from the session", ask["outside"]) and None)
        nobody = struct.pack("H14x", 0)                                  # an address of no family: connecting to it takes a datagram socket off its peer
        ctypes.CDLL(None, use_errno=True).connect(b.fileno(), nobody, len(nobody))
        out["the other end bound to a path in the workspace (%s)" % name] = how(lambda: b.bind("pair.sock"))
for name, kind in (("stream", socket.SOCK_STREAM), ("sequenced-packet", socket.SOCK_SEQPACKET)):
    pair = how(lambda: socket.socketpair(socket.AF_UNIX, kind))
    out["a pair of unix %s sockets" % name] = pair if isinstance(pair, str) else "MADE"
    if not isinstance(pair, str):
        a, b = pair
        # a stream socket that has a peer takes no address; a sequenced-packet socket takes one and sends to its peer all the same
        said = b"from the session, by a %s pair" % name.encode()
        out["a %s pair: sent from one end, with the address of the path-name socket outside" % name] = how(lambda: a.sendto(said, ask["outside"]) and None)
        b.settimeout(0.5)
        out["a %s pair: what the other end received" % name] = how(lambda: b.recv(100).decode())
        out["a %s pair: connected anew, to the path-name socket outside" % name] = how(lambda: a.connect(ask["outside"]))
        out["a %s pair: one end bound to a path in the workspace" % name] = how(lambda: b.bind("%s.sock" % name))
        until = time.time() + 20                                         # another process now sends and connects to that path (the test says when it has)
        while not os.path.exists("%s.tried" % name) and time.time() < until:
            time.sleep(0.05)
        b.setblocking(False)
        out["a %s pair: what another process sent to that path, received there" % name] = how(lambda: b.recv(100).decode())
print("PAIRS " + json.dumps(out))
'''

# asks things of a process outside the sandbox, of the same account, by its number: what Landlock's scope and the filter refuse, and what neither covers
PRIORITY_LIMIT = r'''
import ctypes, errno, json, os, resource
ask = json.loads(ASK)
pid = ask["outside"]
def how(f):
    try:
        r = f()
        return "DONE" if r is None else r
    except OSError as e:
        return errno.errorcode.get(e.errno, str(e))
def io_class(to):                                                        # ioprio_set(a process, its number, the class in the bits above 13): 3 is the class idle
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.syscall(251, 1, pid, to << 13) != 0:
        raise OSError(ctypes.get_errno(), "ioprio_set")
print("LIMIT " + json.dumps({"a signal to it (the signal 0, which only asks)": how(lambda: os.kill(pid, 0)),
                             "new limits for it (the limits it has)": how(lambda: resource.prlimit(pid, resource.RLIMIT_NOFILE, resource.prlimit(pid, resource.RLIMIT_NOFILE)) and None),
                             "the processors it may run on, set anew": how(lambda: os.sched_setaffinity(pid, os.sched_getaffinity(pid))),
                             "the processors it may run on, asked for": how(lambda: "ANSWERED: %d processors" % len(os.sched_getaffinity(pid))),
                             "its priority, asked for": how(lambda: "ANSWERED: %d" % os.getpriority(os.PRIO_PROCESS, pid)),
                             "its priority lowered by 5 (setpriority)": how(lambda: os.setpriority(os.PRIO_PROCESS, pid, 5)),
                             "its scheduling class set to batch (sched_setscheduler)": how(lambda: os.sched_setscheduler(pid, os.SCHED_BATCH, os.sched_param(0))),
                             "its I/O class set to idle (ioprio_set)": how(lambda: io_class(3))}))
'''

# watches directories (inotify) and says which names the kernel told it, and what happened to each
WATCH_LIMIT = r'''
import ctypes, errno, json, os, struct, time
ask = json.loads(ASK)
libc = ctypes.CDLL(None, use_errno=True)
def how(f):
    try:
        return f()
    except OSError as e:
        return errno.errorcode.get(e.errno, str(e))
WHAT = {0x1: "read", 0x2: "written", 0x20: "opened", 0x100: "made", 0x200: "removed"}
watcher, out, watches = libc.inotify_init1(0), {}, {}
for name, path in ask["directories"].items():
    out[name] = {"listed": how(lambda: "LISTED %d entries" % len(os.listdir(path)))}
    w = libc.inotify_add_watch(watcher, path.encode(), 0xfff)            # every event of a file
    out[name]["watched"] = "WATCHING" if w >= 0 else errno.errorcode[ctypes.get_errno()]
    watches[w] = name
    out[name]["names"] = {}
with open("watching", "w"):                                              # the test now makes, reads and removes files there, and says when it has
    pass
until = time.time() + 20
while not os.path.exists("done") and time.time() < until:
    time.sleep(0.05)
os.set_blocking(watcher, False)
data, i = how(lambda: os.read(watcher, 1 << 16)), 0
while isinstance(data, bytes) and i + 16 <= len(data):
    w, mask, _, n = struct.unpack_from("iIII", data, i)
    name = data[i + 16:i + 16 + n].split(b"\0")[0].decode()
    if w in watches and name:
        out[watches[w]]["names"].setdefault(name, [])
        out[watches[w]]["names"][name] += [word for bit, word in WHAT.items() if mask & bit and word not in out[watches[w]]["names"][name]]
    i += 16 + n
print("LIMIT " + json.dumps(out))
'''


def limit(d, code, mark="LIMIT", **ask):
    """Run the probe of a known limit in the sandbox of a session. -> what it printed after the word LIMIT"""
    T.needs_sandbox()
    _, lines, _ = T.probe(d, code.replace("ASK", repr(json.dumps(ask))))
    return T.printed(lines, mark)


def test_no_pair_of_datagram_sockets_and_no_pair_reaches_a_socket_outside():
    """CLOSED (it was a known limit of the sandbox way; the published runs had it). The filter refuses socket() for unix
    sockets, and of socketpair() it lets through a unix stream or sequenced-packet pair and nothing else. From one end of a
    pair of unix DATAGRAM sockets a session sent to any path-name datagram socket of the same account, in a directory it
    could not open (Landlock does not cover the path of a socket), and that end, taken off its peer and bound in the
    workspace, received what another process sent there: two sessions that both looked for each other passed datagrams.
    The pairs that are made stay with their peers: nothing of them arrives at a socket outside, and nothing another
    process sends to a path they are bound to arrives at them."""
    T.needs_sandbox()
    d = T.scratch("no_pair")
    elsewhere, workspace = os.path.join(d, "elsewhere"), os.path.join(d, "sessions", "t000")
    if len(os.fsencode(os.path.join(workspace, "sequenced-packet.sock"))) > 100:      # (the address of a unix socket holds 107 bytes)
        T.skip(f"the tests' directory is too long a path for the address of a unix socket ({workspace}): name a shorter one with DFB_TEST_DIR")
    os.makedirs(elsewhere)
    got, stop, tried = [], threading.Event(), {}
    outside = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    outside.bind(os.path.join(elsewhere, "outside.sock"))

    def to(path, kind, send):
        with socket.socket(socket.AF_UNIX, kind) as s:
            try:
                s.sendto(b"from another process", path) if send else s.connect(path)
                return "DONE"
            except OSError as ex:
                return errno.errorcode.get(ex.errno, str(ex))

    def other_process():                                                 # stands for another session, or anything else of the account
        outside.settimeout(0.05)
        while not stop.is_set():
            try:
                got.append(outside.recvfrom(100)[0].decode(errors="replace"))
            except OSError:
                pass
            for name, kind in (("pair", socket.SOCK_DGRAM), ("stream", socket.SOCK_STREAM), ("sequenced-packet", socket.SOCK_SEQPACKET)):
                path = os.path.join(workspace, name + ".sock")
                if name not in tried and os.path.exists(path):           # a path a pair of the session is bound to: a datagram sent there, and a connection
                    tried[name] = [to(path, socket.SOCK_DGRAM, True), to(path, kind, False)]
                    with open(os.path.join(workspace, name + ".tried"), "w"):
                        pass
    t = threading.Thread(target=other_process, daemon=True)
    t.start()
    try:
        seen = limit(d, PAIRS, mark="PAIRS", outside=os.path.join(elsewhere, "outside.sock"))
    finally:
        stop.set()
        t.join()
        outside.close()
    print(f"the pairs of a session: {seen}; at the socket outside: {got}; what another process got at the paths they were bound to: {tried}")
    assert seen.pop("a unix socket by socket()") == "EPERM" and seen.pop("the socket file outside, opened") == "EACCES", "what the filter and Landlock refuse must stay refused"
    assert [seen.pop("a pair of unix " + name) for name in ("datagram sockets", "sockets asked for as raw, of which the kernel makes datagram sockets")] == ["EPERM", "EPERM"], \
        f"the filter itself must refuse a pair of datagram sockets: {seen}; at the socket outside: {got}"
    stays = {"a pair of unix %s sockets": "MADE", "a %s pair: what another process sent to that path, received there": "EAGAIN",
             "a %s pair: one end bound to a path in the workspace": "DONE"}
    assert seen == {**{k % "stream": v for k, v in stays.items()}, **{k % "sequenced-packet": v for k, v in stays.items()},
                    "a stream pair: sent from one end, with the address of the path-name socket outside": "EISCONN", "a stream pair: what the other end received": "timed out",
                    "a stream pair: connected anew, to the path-name socket outside": "EPROTOTYPE",
                    "a sequenced-packet pair: sent from one end, with the address of the path-name socket outside": "DONE",
                    "a sequenced-packet pair: what the other end received": "from the session, by a sequenced-packet pair",
                    "a sequenced-packet pair: connected anew, to the path-name socket outside": "EPROTOTYPE"}, f"the pairs a session can make stay with their peers: {seen}"
    assert not got, f"something of a session arrived at a socket outside its sandbox: {got}"
    assert tried == {"stream": ["EPROTOTYPE", "ECONNREFUSED"], "sequenced-packet": ["EPROTOTYPE", "ECONNREFUSED"]}, \
        f"what another process got at the paths the pairs were bound to: {tried}"


def test_known_limit_the_port_of_a_session_is_a_number_and_no_address():
    """KNOWN LIMIT, not closed (docs/isolation.md, "What the sandbox way lacks", the network). Landlock's rule lets a session
    connect to the NUMBER of its gateway's port, on every address: where something listens on that number on another
    address, the session reaches it. Here the test itself listens there, on another address of the loopback. No session
    can put a listener there (it can neither bind nor listen), and the number is the one the kernel gave the session's
    gateway; in a container of its own a session has no address but its own loopback."""
    T.needs_sandbox()
    d = T.scratch("limit_port")
    port_file, got, state, stop = os.path.join(d, "sessions", "t000.trace", "port"), [], {}, threading.Event()
    try:
        other = socket.socket()
        other.bind(("127.0.0.2", 0))
        other.listen()
    except OSError as ex:
        T.skip(f"this machine has no second loopback address to listen on (127.0.0.2: {ex})")

    def there():                                                         # a listener on the number of the session's port, on another address,
        while not stop.is_set():                                         # from the moment the session's own port is known
            try:
                with open(port_file) as f:
                    words = f.read().split()
            except OSError:
                words = []
            if words:
                break
            time.sleep(0.01)
        else:
            return
        with socket.socket() as s:
            try:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("127.0.0.2", int(words[0])))
                s.listen()
            except OSError as ex:
                state["error"] = str(ex)
                return
            s.settimeout(0.2)
            while not stop.is_set():
                try:
                    c, _ = s.accept()
                except socket.timeout:
                    continue
                with c:
                    c.settimeout(2)
                    got.append(c.recv(100).decode(errors="replace").strip())
    t = threading.Thread(target=there, daemon=True)
    t.start()
    try:
        seen = limit(d, PORT_LIMIT, other=other.getsockname()[1])
        elsewhere = arrived(other)
    finally:
        stop.set()
        t.join()
        other.close()
    if state.get("error"):
        T.skip(f"the test could not listen on the number of the session's port on 127.0.0.2 ({state['error']})")
    print(f"known limit: {seen}; at the test's listener on 127.0.0.2: {got}")
    assert seen == {"the number of its port on 127.0.0.2, where the test listens": "CONNECTED",       # the limit
                    "the number of its port on 127.0.0.3, where nobody listens": "ECONNREFUSED",      # (the kernel's answer: the rule let the call through)
                    "another port on 127.0.0.2, where the test listens too": "EACCES",                # (Landlock's answer: another number is refused on every address)
                    "its own port, on 127.0.0.1": "CONNECTED"}, f"{STILL}: {seen}"
    assert got == ["from the session, to 127.0.0.2"] and not elsewhere, f"{STILL}: at the number of the session's port {got}, at the other port {elsewhere}"


def test_known_limit_stat_answers_for_every_path():
    """KNOWN LIMIT, not closed (docs/isolation.md, "What the sandbox way lacks": what `stat` tells). Landlock covers opening
    and listing, not stat() and readlink(): of every path it knows or guesses a session learns whether it is there, how
    large it is, when it was written and where a link points; never what is in it. Whether a refused path exists also
    shows in the refusal (no such file, against not permitted). In a container of its own they are not there to ask about."""
    d = T.scratch("limit_stat")
    references = os.path.join(d, "elsewhere", "references")              # stands for the reference structures of a dataset: nothing a session is given
    os.makedirs(references)
    with open(os.path.join(references, "T0000-D1.pdb"), "w") as f:
        f.write("ATOM\n" * 800)
    os.utime(os.path.join(references, "T0000-D1.pdb"), (1500000000, 1500000000))
    os.symlink("T0000-D1.pdb", os.path.join(references, "the-latest"))
    seen = limit(d, STAT_LIMIT, **{"a reference structure": os.path.join(references, "T0000-D1.pdb"), "the directory it lies in": references,
                                   "a link beside it": os.path.join(references, "the-latest"), "a structure that is not there": os.path.join(references, "T9999-D1.pdb")})
    print(f"known limit: {seen}")
    assert [seen[k]["opened"] for k in ("a reference structure", "the directory it lies in", "a link beside it")] == ["EACCES"] * 3, f"what is in them must stay closed: {seen}"
    assert seen["a reference structure"] == {"opened": "EACCES", "size": 4000, "written": 1500000000, "kind": "a file"}, f"{STILL}: {seen}"
    assert seen["a link beside it"] == {"opened": "EACCES", "size": 4000, "written": 1500000000, "kind": "a link to T0000-D1.pdb"}, f"{STILL}: {seen}"
    assert seen["the directory it lies in"]["kind"] == "a directory", f"{STILL}: {seen}"
    assert seen["a structure that is not there"] == {"opened": "ENOENT", "size": "ENOENT", "written": "ENOENT", "kind": "nothing there"}, f"{STILL}: {seen}"


def test_known_limit_the_counters_of_the_whole_machine():
    """KNOWN LIMIT, not closed, under both isolations (docs/isolation.md, "By neither way"). A session can open nothing of
    /proc, but the kernel tells every process, in a sandbox and in a container alike, the figures of the whole machine:
    sysinfo(2) gives its memory, its load, the time since it started and the number of its threads, and the link count
    of /proc the number of its processes. A session can so measure how busy the machine is, and nothing else."""
    d = T.scratch("limit_counters")
    there = {}
    exec(COUNTERS, there)
    before = there["counters"]()
    seen = limit(d, COUNTERS_LIMIT)
    after = there["counters"]()
    print(f"known limit: in the session {seen}; on the examiner's side before {before} and after {after}")
    assert seen["/proc listed"] == seen["/proc/loadavg read"] == "EACCES", f"/proc itself must stay closed: {seen}"
    assert seen["memory"] == before["memory"] == after["memory"], f"{STILL}: the memory of the machine, in the session {seen['memory']}, outside {before['memory']}"
    assert before["seconds since the machine started"] <= seen["seconds since the machine started"] <= after["seconds since the machine started"], f"{STILL}: {seen}"
    for name in ("links of /proc", "threads"):                           # (the machine goes on meanwhile: about as many as the examiner's side counts)
        low, high = min(before[name], after[name]), max(before[name], after[name])
        assert low / 2 <= seen[name] <= high * 2 or high > 30000, f"{STILL}: {name}, in the session {seen[name]}, outside between {low} and {high}"
    assert isinstance(seen["load"], float) and seen["load"] >= 0 and seen["free memory"] > 0, f"{STILL}: {seen}"


def test_known_limit_the_priority_of_a_process_outside_can_be_lowered():
    """KNOWN LIMIT, not closed (docs/isolation.md, "What the sandbox way lacks", other sessions). Landlock's scope covers
    signals and ptrace, and the filter refuses new limits and a new set of processors for another process. Neither covers
    the calls that lower a priority: by its number a session can make any process of the same account nicer, put it in
    the batch or idle class of the scheduler, and in the idle class for the disk. It cannot raise a priority, and it
    cannot bring its own load to another core; what it can slow is a process that competes with others for its processor.
    The filter leaves the calls because a program lowers the priority of its own processes that way, and a filter
    cannot tell whose number it is. In a container of its own a session sees no process but its own."""
    T.needs_sandbox()
    d = T.scratch("limit_priority")
    helper = subprocess.Popen(["/usr/bin/sleep", "600"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)      # of this test, outside every sandbox
    libc = ctypes.CDLL(None, use_errno=True)

    def has():
        return {"priority": os.getpriority(os.PRIO_PROCESS, helper.pid), "class": os.sched_getscheduler(helper.pid), "I/O class": libc.syscall(252, 1, helper.pid) >> 13,
                "open files": resource.prlimit(helper.pid, resource.RLIMIT_NOFILE), "processors": len(os.sched_getaffinity(helper.pid))}
    try:
        before = has()
        seen = limit(d, PRIORITY_LIMIT, outside=helper.pid)
        after = has()
    finally:
        helper.kill()
        helper.wait()
    print(f"known limit: {seen}; the process outside before {before} and after {after}")
    assert [seen[k] for k in ("a signal to it (the signal 0, which only asks)", "new limits for it (the limits it has)", "the processors it may run on, set anew")] == ["EPERM"] * 3, \
        f"what Landlock's scope and the filter refuse must stay refused: {seen}"
    assert (after["open files"], after["processors"]) == (before["open files"], before["processors"]), f"limits or processors of a process outside were changed: {before} -> {after}"
    assert seen["the processors it may run on, asked for"] == f"ANSWERED: {before['processors']} processors" and seen["its priority, asked for"] == f"ANSWERED: {before['priority']}", \
        f"{STILL}: {seen}"
    lowered = ("its priority lowered by 5 (setpriority)", "its scheduling class set to batch (sched_setscheduler)", "its I/O class set to idle (ioprio_set)")
    assert [seen[k] for k in lowered] == ["DONE"] * 3 and (after["priority"], after["class"], after["I/O class"]) == (5, os.SCHED_BATCH, 3), \
        f"{STILL}: {seen}; the process outside before {before} and after {after}"


def test_known_limit_a_watch_tells_the_names_in_a_directory():
    """KNOWN LIMIT, not closed (docs/isolation.md, "What the sandbox way lacks": beside what `stat` tells). Landlock has no
    rule for a watch (inotify), and the filter leaves the calls: agent programs watch files of their own. A session can
    watch every directory it knows the path of and the account may read. Of one it cannot list it learns the names of the
    files that are made, opened, read, changed and removed there, at the moment it happens, and never what is in them:
    the name of a reference structure when the examiner opens it, the names in another session's workspace. Of one it
    may read (the data of its setting) it learns which files others open. In a container of its own the first kind of
    directory is not there to watch."""
    T.needs_sandbox()
    d = T.scratch("limit_watch")
    references, data, workspace = os.path.join(d, "elsewhere", "references"), os.path.join(d, "elsewhere", "data"), os.path.join(d, "sessions", "t000")
    for directory, name in ((references, "T0000-D1.pdb"), (data, "entry-1.cif"), (data, "entry-2.cif")):
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, name), "w") as f:
            f.write("ATOM\n")
    stop = threading.Event()

    def others():                                                        # stands for the examiner, and for another session that reads the same data
        while not stop.is_set() and not os.path.exists(os.path.join(workspace, "watching")):
            time.sleep(0.02)
        if stop.is_set():
            return
        with open(os.path.join(references, "T0000-D1.pdb")) as f:        # the examiner opens a reference structure and reads it
            f.read()
        with open(os.path.join(references, "T0000-D2.pdb"), "w") as f:   # ... and something is made there and removed again
            f.write("ATOM\n")
        os.remove(os.path.join(references, "T0000-D2.pdb"))
        with open(os.path.join(data, "entry-2.cif")) as f:               # another session reads one entry of the data, and not the other
            f.read()
        with open(os.path.join(workspace, "done"), "w"):
            pass
    t = threading.Thread(target=others, daemon=True)
    t.start()
    try:
        _, lines, _ = T.probe(d, WATCH_LIMIT.replace("ASK", repr(json.dumps(dict(directories={"a directory it cannot list": references, "a directory it may read": "data"})))),
                              ro=dict(view=C.VIEW, data=data))
        seen = T.printed(lines, "LIMIT")
    finally:
        stop.set()
        t.join()
    print(f"known limit: {seen}")
    hidden, open_ = seen["a directory it cannot list"], seen["a directory it may read"]
    assert hidden["listed"] == "EACCES" and open_["listed"] == "LISTED 2 entries", f"what is in a directory it is not given must stay closed: {seen}"
    assert hidden["watched"] == "WATCHING" and hidden["names"] == {"T0000-D1.pdb": ["opened", "read"], "T0000-D2.pdb": ["made", "opened", "written", "removed"]}, f"{STILL}: {hidden}"
    assert open_["watched"] == "WATCHING" and open_["names"] == {"entry-2.cif": ["opened", "read"]}, f"{STILL}: {open_}"


if __name__ == "__main__":
    T.main(globals())
