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
"""The relay between a session's container and its gateway (dfbench/sandbox/relay.py): every byte, both ways, and nothing else.

    python tests/test_relay.py

A session in a container of its own reaches its gateway through two relays: one inside the container (the gateway's
port there -> a socket file), one on the examiner's side (the socket file -> the gateway's port). Here both are started
as they are started for a session, one behind the other, with a stand-in for the gateway at the far end: a server of
this test. What is checked is what a model call needs of the path: many connections at once, large bodies both ways,
answers that pause, a side that ends its sending first, a reader that is slow, and that thousands of calls leave
nothing behind; and that a relay ends with its starter, also with one that was gone before the relay began. Then
the two bounds that keep one session from taking the ports and descriptors other sessions' gateways need: no more
than a fixed number of connections at a time (the next waits, none is dropped), and a connection whose gateway has
ended its sending is closed a minute later, however long the session keeps its own end open. No container, no
sandbox and no model is needed.
"""
import hashlib
import importlib.util
import os
import resource
import signal
import socket
import stat
import subprocess
import sys
import threading
import time

import support as T

RELAY = os.path.join(T.C.PACKAGE, "sandbox", "relay.py")


# ------------------------------------------------------------------------------------------------ stand-ins
def server(handler, path=None):
    """A stand-in for a gateway: it listens (on a free TCP port of this machine, or at the socket file `path`) and gives every
    connection to handler(connection) in a thread of its own. -> (the listening socket, its address)"""
    s = socket.socket(socket.AF_UNIX if path else socket.AF_INET, socket.SOCK_STREAM)
    s.bind(path or ("127.0.0.1", 0))
    s.listen(512)

    def take():
        while True:
            try:
                c, _ = s.accept()
            except OSError:
                return
            threading.Thread(target=handler, args=(c,), daemon=True).start()
    threading.Thread(target=take, daemon=True).start()
    return s, (path or "127.0.0.1:%d" % s.getsockname()[1])


def echo(c):
    """Sends back what it gets, until the other side has ended its sending."""
    try:
        while True:
            data = c.recv(65536)
            if not data:
                break
            c.sendall(data)
    except OSError:
        pass
    c.close()


def relay(d, *args, descriptors=None):
    """Start relay.py and wait until it says that it listens. descriptors: how many it may have open (default: as many as
    this process). -> (the process, the address it listens on)"""
    ready = os.path.join(d, "ready%d" % len(os.listdir(d)))
    few = (lambda: resource.setrlimit(resource.RLIMIT_NOFILE, (descriptors, descriptors))) if descriptors else None
    p = subprocess.Popen([sys.executable, "-I", RELAY, *args, "--ready-file", ready], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=few)
    until = time.time() + 20
    while not os.path.exists(ready):
        assert p.poll() is None, f"the relay ended at once: {p.stderr.read().decode()}"
        assert time.time() < until, "the relay did not say that it listens"
        time.sleep(0.01)
    with open(ready) as f:
        return p, f.read().strip()


def path_to(d, target, name="gateway.sock"):
    """The whole path of a session: a relay as inside the container (a port -> the socket file) behind a relay as on the
    examiner's side (the socket file -> `target`, the gateway's stand-in). -> (both processes, (host, port) to connect to, the socket file)"""
    file = os.path.join(d, name)
    outside, said = relay(d, "--listen-unix", file, "--connect-tcp", target)
    assert said == file
    inside, at = relay(d, "--listen-tcp", "127.0.0.1:0", "--connect-unix", file)
    host, port = at.rsplit(":", 1)
    return (outside, inside), (host, int(port)), file


def end(*relays):
    """End relays as their starter does, and check that they ended well and printed nothing in all their time."""
    for p in relays:
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
    for p in relays:
        out, err = p.communicate(timeout=20)
        assert (p.returncode, out, err) == (0, b"", b""), f"a relay ended with code {p.returncode} and printed {out!r} {err!r}"


def kill(*relays):
    for p in relays:
        if p.poll() is None:
            p.kill()
            p.wait()
        for stream in (p.stdout, p.stderr):
            stream.close()


def descriptors(p):
    return len(os.listdir(f"/proc/{p.pid}/fd"))


def memory(p):
    """The memory a process holds, in MB."""
    with open(f"/proc/{p.pid}/status") as f:
        return next(int(x.split()[1]) for x in f if x.startswith("VmRSS:")) / 1024


def read_all(c):
    out = b""
    while True:
        data = c.recv(65536)
        if not data:
            return out
        out += data


# ------------------------------------------------------------------------------------------------ the tests
def test_many_connections_at_once_each_with_its_own_bytes():
    d = T.scratch("relay_many")
    srv, target = server(echo)
    relays, at, _ = path_to(d, target)
    n, all_open, bad = 200, threading.Barrier(200, timeout=60), []

    def one(k):
        try:
            words = (b"connection %d " % k) * 300
            c = socket.create_connection(at, timeout=60)
            c.sendall(words[:100])
            all_open.wait()                                              # every one of them is open before any goes on
            c.sendall(words[100:])
            c.shutdown(socket.SHUT_WR)
            got = read_all(c)
            c.close()
            if got != words:
                bad.append((k, len(got)))
        except Exception as ex:
            bad.append((k, repr(ex)))
    try:
        threads = [threading.Thread(target=one, args=(k,)) for k in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(90)
        assert not bad, f"{len(bad)} of {n} connections that were open at the same time did not get their own bytes back: {bad[:5]}"
        end(*relays)
    finally:
        kill(*relays)
        srv.close()


def test_a_megabyte_each_way_at_the_same_time():
    d = T.scratch("relay_megabyte")
    up, down = os.urandom(1 << 20) + b"the end of what the session sent", os.urandom(1 << 20) + b"the end of what the gateway sent"
    seen = {}

    def gateway(c):                                                      # sends its megabyte while it is given the other one
        t = threading.Thread(target=c.sendall, args=(down,))
        t.start()
        got = b""
        while len(got) < len(up):
            data = c.recv(65536)
            if not data:                                                 # (cut off: the test fails on what was seen, and this thread does not turn on the spot)
                break
            got += data
        t.join()
        seen["gateway"] = got
        c.close()
    srv, target = server(gateway)
    relays, at, _ = path_to(d, target)
    try:
        c = socket.create_connection(at, timeout=60)
        t = threading.Thread(target=c.sendall, args=(up,))
        t.start()
        got = read_all(c)
        t.join()
        c.close()
        assert got == down, f"the session got {len(got)} bytes, and not the {len(down)} the gateway sent"
        assert seen["gateway"] == up, f"the gateway got {len(seen['gateway'])} bytes, and not the {len(up)} the session sent"
        end(*relays)
    finally:
        kill(*relays)
        srv.close()


def test_an_answer_that_pauses_arrives_piece_by_piece():
    d = T.scratch("relay_pauses")
    sent = []

    def gateway(c):                                                      # an answer as a model streams it: a piece, a pause, a piece ...
        c.recv(100)
        for k in range(4):
            sent.append(time.time())
            c.sendall(b"piece %d\n" % k)
            time.sleep(1.5)
        c.close()
    srv, target = server(gateway)
    relays, at, _ = path_to(d, target)
    try:
        c = socket.create_connection(at, timeout=60)
        c.sendall(b"ask")
        came = []
        while True:
            data = c.recv(100)
            if not data:
                break
            came.append((time.time(), data))
        c.close()
        assert [x for _, x in came] == [b"piece %d\n" % k for k in range(4)], f"the pieces did not come one by one: {came}"
        late = [round(t - sent[k], 2) for k, (t, _) in enumerate(came)]
        assert max(late) < 0.5, f"a piece was held back: it came {late} seconds after it was sent"
        assert came[-1][0] - came[0][0] > 4, "the connection was open through the pauses"
        end(*relays)
    finally:
        kill(*relays)
        srv.close()


def test_one_side_ends_its_sending_and_the_other_still_answers():
    d = T.scratch("relay_half_close")
    seen = {}

    def counts(c):                                                       # answers only when the other side has ended its sending
        got = read_all(c)
        time.sleep(0.3)
        c.sendall(b"%d bytes, then your end" % len(got))
        c.close()

    def greets(c):                                                       # ends its own sending first, and reads on
        c.sendall(b"welcome")
        c.shutdown(socket.SHUT_WR)
        seen["after its own end"] = read_all(c)
        c.close()
    for handler in (counts, greets):
        srv, target = server(handler)
        os.makedirs(os.path.join(d, handler.__name__))
        relays, at, _ = path_to(os.path.join(d, handler.__name__), target)
        try:
            c = socket.create_connection(at, timeout=30)
            if handler is counts:
                c.sendall(b"x" * 70000)
                c.shutdown(socket.SHUT_WR)
                assert read_all(c) == b"70000 bytes, then your end", "the session ended its sending, and the answer that came afterwards was lost"
            else:
                assert read_all(c) == b"welcome", "the gateway's end of sending did not reach the session"
                time.sleep(0.3)
                c.sendall(b"said after the gateway had ended its sending")
                c.close()
                until = time.time() + 10
                while "after its own end" not in seen and time.time() < until:
                    time.sleep(0.02)
                assert seen.get("after its own end") == b"said after the gateway had ended its sending", "the gateway ended its sending, and what the session sent afterwards was lost"
            end(*relays)
        finally:
            kill(*relays)
            srv.close()


def test_a_slow_reader_slows_the_sender():
    d = T.scratch("relay_slow_reader")
    total, block = 128 << 20, os.urandom(1 << 20)
    go, got = threading.Event(), {}

    def gateway(c):                                                      # does not read until it is told to
        go.wait(60)
        h, n = hashlib.sha256(), 0
        while True:
            data = c.recv(1 << 20)
            if not data:
                break
            h.update(data)
            n += len(data)
        got.update(n=n, sum=h.hexdigest())
        c.close()
    srv, target = server(gateway)
    relays, at, _ = path_to(d, target)
    try:
        before = [memory(p) for p in relays]
        c, sent, h = socket.create_connection(at, timeout=120), [0], hashlib.sha256()

        def send():
            for _ in range(total >> 20):
                c.sendall(block)
                h.update(block)
                sent[0] += len(block)
            c.shutdown(socket.SHUT_WR)
        t = threading.Thread(target=send)
        t.start()
        time.sleep(3)                                                    # time enough to send all of it, were anything on the way willing to hold it
        held, after = sent[0], [memory(p) for p in relays]
        assert held < total // 2, f"the gateway read nothing, and the session could still send {held >> 20} MB: the relays hold what the reader does not take"
        assert all(b - a < 16 for a, b in zip(before, after)), f"the relays grew while the reader was slow: {before} -> {after} MB"
        go.set()
        t.join(120)
        assert read_all(c) == b""
        c.close()
        until = time.time() + 30
        while "n" not in got and time.time() < until:
            time.sleep(0.05)
        assert got == dict(n=total, sum=h.hexdigest()), f"what arrived once the reader read is not what was sent: {got.get('n')} of {total} bytes"
        end(*relays)
    finally:
        go.set()
        kill(*relays)
        srv.close()


def test_the_socket_file_is_made_for_the_container_and_removed_at_the_end():
    d = T.scratch("relay_socket_file")
    srv, target = server(echo)
    file, plain = os.path.join(d, "gateway.sock"), os.path.join(d, "notes.txt")
    old = socket.socket(socket.AF_UNIX)                                  # the socket file of a relay that is gone: nobody listens there
    old.bind(file)
    old.close()
    with open(plain, "w") as f:
        f.write("not a socket")
    p = later = None
    try:
        p, said = relay(d, "--listen-unix", file, "--connect-tcp", target)
        st = os.stat(file)
        assert stat.S_ISSOCK(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o600, \
            f"the socket file has mode {oct(stat.S_IMODE(st.st_mode))}: it is for the account that started the relay alone (a session's container runs under that account)"
        c = socket.socket(socket.AF_UNIX)
        c.connect(file)
        c.sendall(b"over the file an earlier relay had left")
        assert c.recv(100) == b"over the file an earlier relay had left"
        c.close()
        refused = subprocess.run([sys.executable, "-I", RELAY, "--listen-unix", plain, "--connect-tcp", target], capture_output=True, text=True, timeout=30)
        assert refused.returncode == 1 and refused.stdout == "" and refused.stderr.count("\n") == 1 and "cannot" in refused.stderr, f"a file that is no socket: {refused}"
        with open(plain) as f:
            assert f.read() == "not a socket", "a file that is no socket was touched"
        # a relay started later at the same path has the file from then on: the earlier one, when it ends, leaves it alone
        later, _ = relay(d, "--listen-unix", file, "--connect-tcp", target)
        end(p)
        c = socket.socket(socket.AF_UNIX)
        c.connect(file)
        c.sendall(b"the later relay's file is still there")
        assert c.recv(100) == b"the later relay's file is still there", "a relay that ended took away the socket file of the relay started after it"
        c.close()
        end(later)
        assert not os.path.lexists(file), "the relay ended and left its socket file"
    finally:
        for x in (p, later):
            if x:
                kill(x)
        srv.close()


def test_a_path_longer_than_a_socket_address():
    d = T.scratch("relay_long_path")
    deep = os.path.join(d, "runs", "a-run-with-a-long-name-" + "x" * 60, "sessions", "t000.trace", "net")
    os.makedirs(deep)
    assert len(os.path.join(deep, "gateway.sock")) > 107                 # more than the address of a socket file holds
    srv, target = server(echo)
    relays = ()
    try:
        relays, at, file = path_to(deep, target)
        st = os.stat(file)
        assert stat.S_ISSOCK(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o600
        c = socket.create_connection(at, timeout=30)
        c.sendall(b"through a socket file whose path is long")
        assert c.recv(100) == b"through a socket file whose path is long"
        c.close()
        end(*relays)
        assert not os.path.lexists(file), "the relay ended and left its socket file"
    finally:
        kill(*relays)
        srv.close()


def test_it_ends_with_its_starter_and_on_a_signal():
    d = T.scratch("relay_end")
    srv, target = server(echo)
    starter = pid = None
    try:
        # the starter is killed: nobody tells the relay, it sees by itself that the process that started it is gone
        file, ready, printed = os.path.join(d, "gateway.sock"), os.path.join(d, "ready"), os.path.join(d, "printed.txt")
        code = (f"import subprocess, sys, time\n"
                f"p = subprocess.Popen([sys.executable, '-I', {RELAY!r}, '--listen-unix', {file!r}, '--connect-tcp', {target!r}, '--ready-file', {ready!r}],\n"
                f"                     stdin=subprocess.DEVNULL, stdout=open({printed!r}, 'w'), stderr=subprocess.STDOUT, start_new_session=True)\n"
                f"print(p.pid, flush=True)\ntime.sleep(600)\n")
        starter = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        pid = int(starter.stdout.readline())
        until = time.time() + 20
        while not os.path.exists(ready) and time.time() < until:
            time.sleep(0.01)
        c = socket.socket(socket.AF_UNIX)
        c.connect(file)
        c.sendall(b"while the starter lives")
        assert c.recv(100) == b"while the starter lives"
        starter.kill()
        starter.wait()
        t0 = time.time()
        while T.alive(pid) and time.time() - t0 < 15:
            time.sleep(0.05)
        assert not T.alive(pid), "the starter was killed, and its relay went on"
        assert time.time() - t0 < 6, f"the relay took {time.time() - t0:.1f} s to see that its starter was gone"
        assert not os.path.lexists(file), "the relay ended with its starter and left its socket file"
        assert c.recv(100) == b"", "an open connection was not closed when the relay ended"
        c.close()
        with open(printed) as f:
            assert f.read() == "", "the relay printed something"
        # a signal: an open connection is closed, the socket file removed, nothing printed
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            p, _ = relay(d, "--listen-unix", file, "--connect-tcp", target)
            try:
                c = socket.socket(socket.AF_UNIX)
                c.connect(file)
                c.sendall(b"before the signal")
                assert c.recv(100) == b"before the signal"
                p.send_signal(sig)
                out, err = p.communicate(timeout=20)
                assert (p.returncode, out, err) == (0, b"", b""), f"after {sig.name} the relay ended with code {p.returncode} and printed {out!r} {err!r}"
                assert c.recv(100) == b"" and not os.path.lexists(file)
                c.close()
            finally:
                kill(p)
    finally:
        if starter and starter.poll() is None:
            starter.kill()
        if pid and T.alive(pid):                                         # (a failure here must not leave the relay for good)
            os.kill(pid, signal.SIGKILL)
        srv.close()


def test_a_starter_that_is_gone_before_the_relay_begins():
    """A relay asks who started it when it begins, and looks from then on whether that process is still its parent. A
    starter that was gone by then went unnoticed: the parent the relay found was the machine's init, and it listened on
    with its socket file for good. A starter now says its own process number (--starter): a parent that is another
    process means the starter is gone, and the relay makes nothing."""
    d = T.scratch("relay_starter_first")
    srv, target = server(echo)
    found = []
    try:
        # as it happens: a starter that ends at once, before the relay's first line
        file, ready = os.path.join(d, "gateway.sock"), os.path.join(d, "ready")
        code = (f"import os, subprocess, sys\n"
                f"p = subprocess.Popen([sys.executable, '-I', {RELAY!r}, '--listen-unix', {file!r}, '--connect-tcp', {target!r}, '--ready-file', {ready!r}, '--starter', str(os.getpid())],\n"
                f"                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
                f"print(p.pid, flush=True)\n")
        pid = int(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30).stdout)
        found.append(pid)
        t0 = time.time()
        while T.alive(pid) and time.time() - t0 < 10:
            time.sleep(0.05)
        assert not T.alive(pid), "the starter was gone when the relay began, and ten seconds later the relay was still there"
        assert not os.path.lexists(file), "a relay whose starter is gone left a socket file"
        # the same without a race: the number of a process that is not the parent (one that has ended; one that never was)
        ended = subprocess.Popen(["true"])
        ended.wait()
        with open("/proc/sys/kernel/pid_max") as f:
            nobody = int(f.read()) + 1
        for k, starter in enumerate((ended.pid, nobody)):
            file, ready = os.path.join(d, f"gateway_{k}.sock"), os.path.join(d, f"ready_{k}")
            r = subprocess.run([sys.executable, "-I", RELAY, "--listen-unix", file, "--connect-tcp", target, "--ready-file", ready, "--starter", str(starter)],
                               capture_output=True, text=True, timeout=30)
            assert r.returncode == 1 and r.stdout == "" and r.stderr.count("\n") == 1 and "is gone" in r.stderr and str(starter) in r.stderr, f"--starter {starter}: {r}"
            assert not os.path.lexists(file) and not os.path.lexists(ready), "a relay whose starter is gone makes nothing: no socket file, no word that it listens"
        # its own starter's number: the relay is what it is without the option
        p, said = relay(d, "--listen-unix", os.path.join(d, "mine.sock"), "--connect-tcp", target, "--starter", str(os.getpid()))
        try:
            c = socket.socket(socket.AF_UNIX)
            c.connect(said)
            c.sendall(b"with its starter's own number")
            assert c.recv(100) == b"with its starter's own number"
            c.close()
            end(p)
        finally:
            kill(p)
        r = subprocess.run([sys.executable, "-I", RELAY, "--listen-unix", os.path.join(d, "x.sock"), "--connect-tcp", target, "--starter", "soon"],
                           capture_output=True, text=True, timeout=30)
        assert r.returncode == 2 and "--starter" in r.stderr and not os.path.lexists(os.path.join(d, "x.sock")), f"a starter that is no number: {r}"
    finally:
        for pid in found:
            if T.alive(pid):                                             # (a failure here must not leave the relay for good)
                os.kill(pid, signal.SIGKILL)
        srv.close()


def test_thousands_of_connections_leave_no_descriptor_open():
    d = T.scratch("relay_descriptors")
    srv, target = server(echo)
    relays, at, _ = path_to(d, target)
    try:
        c = socket.create_connection(at, timeout=30)                     # one first, so that what a relay opens once is open
        c.sendall(b"first")
        assert c.recv(100) == b"first"
        c.close()
        time.sleep(0.3)
        before = [descriptors(p) for p in relays]
        for k in range(3000):
            c = socket.create_connection(at, timeout=30)
            if k % 10 == 7:                                              # some are cut off with their answer on the way
                c.sendall(b"x" * 5000)
                c.close()
                continue
            c.sendall(b"call %d" % k)
            assert c.recv(100) == b"call %d" % k
            if k % 10 == 3:                                              # some end their sending first, as a client may
                c.shutdown(socket.SHUT_WR)
                assert c.recv(100) == b""
            c.close()
        until = time.time() + 10
        while [descriptors(p) for p in relays] != before and time.time() < until:
            time.sleep(0.1)
        assert [descriptors(p) for p in relays] == before, f"descriptors open in the two relays: {before} before 3000 connections, {[descriptors(p) for p in relays]} after"
        end(*relays)
    finally:
        kill(*relays)
        srv.close()


def test_more_connections_than_it_has_descriptors_for_wait_and_none_is_dropped():
    # A relay that may have forty descriptors open carries sixteen connections at a time (two each). The others must wait
    # in the queue until one is free; a connection taken with the last descriptor could only be closed without an answer.
    d = T.scratch("relay_few_descriptors")
    srv, target = server(echo)
    p, at = relay(d, "--listen-tcp", "127.0.0.1:0", "--connect-tcp", target, descriptors=40)
    host, port = at.rsplit(":", 1)
    n, bad = 80, []

    def one(k):
        try:
            words = (b"connection %d " % k) * 100
            c = socket.create_connection((host, int(port)), timeout=60)
            c.sendall(words)
            time.sleep(0.2)                                              # held open for a moment: more are open at once than the relay can carry
            c.shutdown(socket.SHUT_WR)
            got = read_all(c)
            c.close()
            if got != words:
                bad.append((k, len(got)))
        except Exception as ex:
            bad.append((k, repr(ex)))
    try:
        threads = [threading.Thread(target=one, args=(k,)) for k in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(90)
        assert not bad, f"{len(bad)} of {n} connections to a relay with few descriptors were dropped or cut: {bad[:5]}"
        end(p)
    finally:
        kill(p)
        srv.close()


def constants():
    """relay.py's own numbers, read from the file as it stands (loaded by its path, nothing started)."""
    spec = importlib.util.spec_from_file_location("relay_under_test", RELAY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def with_linger(d, seconds, *args):
    """relay.py as it is, but for the seconds it waits after its gateway's end (LINGER: a minute, which a test cannot
    wait for every time). -> (the process, the address it listens on)"""
    starter, ready = os.path.join(d, "short_linger.py"), os.path.join(d, "ready%d" % len(os.listdir(d)))
    with open(starter, "w") as f:
        f.write(f"import importlib.util, sys\nspec = importlib.util.spec_from_file_location('relay', {RELAY!r})\nrelay = importlib.util.module_from_spec(spec)\n"
                f"spec.loader.exec_module(relay)\nrelay.LINGER = {seconds!r}\nrelay.main(sys.argv[1:])\n")
    p = subprocess.Popen([sys.executable, "-I", starter, *args, "--ready-file", ready], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    until = time.time() + 20
    while not os.path.exists(ready):
        assert p.poll() is None, f"the relay ended at once: {p.stderr.read().decode()}"
        assert time.time() < until, "the relay did not say that it listens"
        time.sleep(0.01)
    with open(ready) as f:
        return p, f.read().strip()


def test_no_more_connections_at_a_time_than_its_bound_and_the_next_waits():
    """One session can open connections without end, and for each the relay on the examiner's side holds two descriptors
    and a port of the machine's loopback: with 28,000 of them no other session's gateway found a port to listen on.
    The relay carries LIVE connections at a time; one more waits in the queue until one has ended, and is then carried
    like any other."""
    d = T.scratch("relay_live")
    live = constants().LIVE
    assert 64 < live <= 1024, f"more than a gateway serves at a time (64), and far fewer than the ports of a machine: {live}"
    reached, hold, counting = [], threading.Event(), threading.Event()

    def gateway(c):                                                      # counts who reached it once the count has begun; answers when it is told to
        if counting.is_set():
            reached.append(c)
            hold.wait(120)
        echo(c)
    srv, target = server(gateway)
    p, at = relay(d, "--listen-tcp", "127.0.0.1:0", "--connect-tcp", target)
    host, port = at.rsplit(":", 1)
    more, clients = 40, []
    try:
        c = socket.create_connection((host, int(port)), timeout=30)     # one first, so that what the relay opens once is open: it says that it listens before
        c.sendall(b"first")                                              # its loop has made the socket it keeps ready for the next connection, and a count
        assert c.recv(100) == b"first"                                   # taken in that moment was one short now and then
        c.close()
        time.sleep(0.3)
        base = descriptors(p)
        counting.set()
        for k in range(live + more):
            c = socket.create_connection((host, int(port)), timeout=60)
            c.sendall(b"connection %d" % k)
            clients.append(c)
        until = time.time() + 20
        while len(reached) < live and time.time() < until:
            time.sleep(0.05)
        time.sleep(1.5)                                                  # (time enough for one more to get through, were it let)
        assert len(reached) == live, f"{len(reached)} connections reached the gateway at a time; the relay's bound is {live}"
        assert descriptors(p) <= base + 2 * live + 2, f"the relay holds {descriptors(p)} descriptors for {live} connections (it had {base} with none)"
        hold.set()                                                       # the gateway answers: the first ones end, the ones that waited are carried
        for k, c in enumerate(clients[:live]):
            assert c.recv(100) == b"connection %d" % k
            c.close()
        for k, c in enumerate(clients[live:], live):
            assert c.recv(100) == b"connection %d" % k, f"connection {k}, which had to wait for room, was dropped or got another's bytes"
            c.close()
        until = time.time() + 20
        while descriptors(p) != base and time.time() < until:
            time.sleep(0.1)
        assert descriptors(p) == base, f"after all of them the relay holds {descriptors(p)} descriptors; it had {base}"
        end(p)
    finally:
        hold.set()
        for c in clients:
            c.close()
        kill(p)
        srv.close()


def test_a_connection_whose_gateway_has_ended_its_sending_is_closed_after_a_while():
    """A gateway that has answered ends its sending; a program then closes its own end. A session that does not, kept
    two descriptors of the relay and a port of the machine for as long as it liked, for every such connection. The
    relay gives the session LINGER seconds after its gateway's end and then closes both sides. The other way has no
    limit: a session that ended its sending first is answered however long the answer takes."""
    d = T.scratch("relay_linger")
    assert constants().LINGER == 60, "a minute, as the documents say"
    linger, ended, late = 3, {}, {}

    def ends_first(c):                                                   # answers, ends its sending, and reads on until the other side is closed
        c.sendall(b"the answer")
        c.shutdown(socket.SHUT_WR)
        ended["read"] = read_all(c)
        ended["at"] = time.time()
        c.close()

    def answers_late(c):                                                 # answers long after the other side has ended its sending
        got = read_all(c)
        time.sleep(3 * linger)
        c.sendall(b"%d bytes, answered late" % len(got))
        c.close()
    srv, target = server(ends_first)
    slow, slow_target = server(answers_late)
    p, at = with_linger(d, linger, "--listen-tcp", "127.0.0.1:0", "--connect-tcp", target)
    q, slow_at = with_linger(d, linger, "--listen-tcp", "127.0.0.1:0", "--connect-tcp", slow_target)
    held = waiting = first = None
    try:
        first = socket.create_connection((at.rsplit(":", 1)[0], int(at.rsplit(":", 1)[1])), timeout=30)      # one first, so that what the relay opens once is
        assert read_all(first) == b"the answer"                                                               # open (the test above says why), carried to its end
        first.close()
        until = time.time() + 10
        while "at" not in ended and time.time() < until:
            time.sleep(0.05)
        assert "at" in ended, "the first connection was not carried to its end"
        ended.clear()
        time.sleep(0.3)
        base = descriptors(p)
        waiting = socket.create_connection((slow_at.rsplit(":", 1)[0], int(slow_at.rsplit(":", 1)[1])), timeout=60)
        waiting.sendall(b"x" * 1000)
        waiting.shutdown(socket.SHUT_WR)                                 # (this one is read at the end: it must outlast the wait by far)
        held = socket.create_connection((at.rsplit(":", 1)[0], int(at.rsplit(":", 1)[1])), timeout=30)
        t0 = time.time()
        assert read_all(held) == b"the answer", "the gateway's answer and its end of sending did not reach the session"
        time.sleep(linger / 3)
        held.sendall(b"said soon after")                                 # within the wait the way to the gateway is still open
        until = time.time() + 5 * linger
        while "at" not in ended and time.time() < until:
            time.sleep(0.05)
        assert "at" in ended, f"the session kept its end open, and {5 * linger} s after its gateway's end the relay still held the connection"
        assert ended["read"] == b"said soon after", f"what the session sent within the wait was lost: {ended['read']!r}"
        assert linger - 0.5 <= ended["at"] - t0 <= linger + 4, f"the connection was closed {ended['at'] - t0:.1f} s after the gateway's end; the wait is {linger} s"
        until = time.time() + 5
        while descriptors(p) != base and time.time() < until:
            time.sleep(0.05)
        assert descriptors(p) == base, f"the relay still holds {descriptors(p) - base} descriptors of a connection it has closed"
        assert read_all(waiting) == b"1000 bytes, answered late", "a session that had ended its sending lost an answer that took longer than the wait"
        end(p, q)
    finally:
        for c in (held, waiting, first):
            if c:
                c.close()
        kill(p, q)
        srv.close()
        slow.close()


def test_a_gateway_that_is_not_there():
    d = T.scratch("relay_no_gateway")
    probe = socket.socket()                                              # a port on which nothing listens
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    relays, at, _ = path_to(d, f"127.0.0.1:{port}")
    srv = None
    try:
        before = None
        for k in range(21):
            c = socket.create_connection(at, timeout=30)
            c.sendall(b"anybody there?")
            t0 = time.time()
            assert c.recv(100) == b"" and time.time() - t0 < 5, "a connection whose gateway is not there must be closed at once"
            c.close()
            if k == 0:                                                   # after the first, so that what a relay opens once is open
                time.sleep(0.3)
                before = [descriptors(p) for p in relays]
        time.sleep(0.3)
        assert [descriptors(p) for p in relays] == before and all(p.poll() is None for p in relays), "the relays go on, with nothing left open"
        srv = socket.socket()                                            # the gateway comes: the next connection reaches it
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(5)
        threading.Thread(target=lambda: echo(srv.accept()[0]), daemon=True).start()
        c = socket.create_connection(at, timeout=30)
        c.sendall(b"now it is there")
        assert c.recv(100) == b"now it is there"
        c.close()
        end(*relays)
    finally:
        kill(*relays)
        if srv:
            srv.close()


def test_a_wrong_command_line_is_refused():
    for args in ([], ["--listen-tcp", "127.0.0.1:0"], ["--listen-tcp", "127.0.0.1:0", "--listen-unix", "/tmp/x.sock", "--connect-tcp", "127.0.0.1:9"],
                 ["--listen-tcp", "127.0.0.1:0", "--connect-tcp", "127.0.0.1:9", "--connect-unix", "/tmp/x.sock"]):
        r = subprocess.run([sys.executable, "-I", RELAY, *args], capture_output=True, text=True, timeout=30)
        assert r.returncode == 2 and r.stdout == "" and "--listen-unix" in r.stderr, f"{args}: {r}"
    r = subprocess.run([sys.executable, "-I", RELAY, "--listen-tcp", "nowhere", "--connect-tcp", "127.0.0.1:9"], capture_output=True, text=True, timeout=30)
    assert r.returncode == 1 and r.stdout == "" and "HOST:PORT" in r.stderr and r.stderr.count("\n") == 1, f"an address that is none: {r}"


if __name__ == "__main__":
    T.main(globals())
