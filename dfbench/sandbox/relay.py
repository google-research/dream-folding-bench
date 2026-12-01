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
"""Bytes between two sockets, both ways: how a session in a container of its own reaches its gateway.

    relay.py --listen-unix PATH --connect-tcp HOST:PORT [--ready-file F] [--starter PID]      on the examiner's side
    relay.py --listen-tcp HOST:PORT --connect-unix PATH [--ready-file F] [--starter PID]      inside the session's container

A session's container has no network but its own loopback, and its gateway stays outside, at 127.0.0.1:PORT of the
machine. The first form makes a socket file, in a directory that is mounted into the container, and passes every
connection to it on to the gateway's port. The second form listens on the same 127.0.0.1:PORT inside the container and
passes every connection on to the socket file (init.py runs it in its own process). So the agent program finds its
gateway at the address it has without a container, and nothing else is at the other end of that path.

For every connection that comes in, one is made to the other side, and every byte is passed on as it came, both ways,
until both sides have ended. Nothing is read, changed, added or logged: what a session may ask is the gateway's to
decide, with a container as without one.
  * No time limit on an open connection: a model's answer is a stream that lasts for minutes and pauses.
  * One side may end its sending while the other still answers: the end is passed on, the other way stays open. When
    it is the side connected to (the gateway's) that has ended its sending, the other way stays open for LINGER
    seconds more and the connection is closed then: that side has said all it will say. A session that kept its end
    open after its gateway had closed held, for as long as it liked, two descriptors here and one port of the
    machine's loopback for every such connection.
  * At most LIVE connections are carried at a time; the next waits in the queue until one has ended. A gateway serves
    fewer at a time than that, so a program that closes its connections when they are done never waits. With both
    bounds one session holds at most LIVE ports of the machine (on the examiner's side every connection is one from
    a port of the loopback to the gateway), each for LINGER seconds after its gateway closed it. Without them one
    session took every free port of the machine's loopback (28,232 where it was tried), and no other session's
    gateway could start.
  * A slow reader slows the sender: of each direction of a connection one piece (64 KiB at most) is held here, and no
    more is read before that piece is written.
  * A connection that breaks, or whose other side cannot be reached, is closed on both sides. Its two descriptors are
    given back whatever happened, so a session's thousands of calls leave nothing behind.
  * A connection is taken only when both of its descriptors can be had: more connections than the relay may have
    descriptors for wait in the queue, and none is taken to be dropped.

The socket file is its owner's alone (mode 0600): a session's container runs under the account of the examiner, which
starts this relay, and no other account of the machine reaches a session's gateway through the file. A socket file
that an earlier relay left at the path is replaced; a file that is no socket is not touched, and the relay does not
start. The path may be longer than a socket's address can hold (107 bytes): the directory of a run's records usually is.

Ends on SIGTERM, SIGINT or SIGHUP, and when the process that started it is gone (it looks every two seconds); the
socket file is removed then. Who started it, it asks when it begins: a starter that was gone by then would go
unnoticed, so a starter says its own process number with --starter, and a parent that is not that process means the
starter is already gone: the relay ends at once, with code 1 and one line, and makes nothing. The examiner starts it
so, as its own child and with no supervisor in between: the relay starts no process, so a supervisor would have
nothing to end, and behind one the relay would watch the supervisor and not the examiner (a supervisor that was killed
in the relay's first tenth of a second left a relay that nothing ended).
Prints nothing; if it cannot begin, it says why in one line on standard error and ends with code 1. With --ready-file
the address it listens on is written to that file as soon as connections are taken, so that a starter waits for the
file and not for a time. python3 and Linux are all it needs.
"""
import argparse
import asyncio
import os
import signal
import socket
import stat
import sys
import threading

PIECE = 1 << 16                  # bytes read at once: all that is ever held of one direction of one connection
QUEUE = 512                      # connections that may wait to be taken
REACH = 30                       # seconds to reach the other side (an open connection has no limit)
LIVE = 256                       # connections carried at a time; the next waits in the queue (a gateway serves 64 at a time and refuses the rest unread)
LINGER = 60                      # seconds the way TO the side connected to stays open after that side has ended its sending
ADDRESS = 107                    # bytes of a path that a socket's address can hold
STOP = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)


def host_port(text):
    """'HOST:PORT' -> (host, port); '[::1]:80' too."""
    host, _, port = text.rpartition(":")
    if not host or not port.isdecimal() or int(port) > 65535:          # (a larger number is taken by the system, and stands for another port)
        raise ValueError(f"{text!r} is not HOST:PORT")
    return host.strip("[]"), int(port)


def near(path):
    """The name by which the kernel is told a socket file. A path that a socket's address cannot hold is named through its
    directory, which is opened once and stays open for as long as the process lives."""
    if len(os.fsencode(path)) <= ADDRESS:
        return path
    d = os.open(os.path.dirname(path) or ".", os.O_PATH | os.O_DIRECTORY)
    return f"/proc/self/fd/{d}/{os.path.basename(path)}"


def listen_unix(path):
    """-> a socket that listens at the socket file `path` (mode 0600), and the name the kernel knows the file by."""
    name = near(path)
    try:
        if stat.S_ISSOCK(os.lstat(name).st_mode):                        # left by an earlier relay; anything else stays, and bind() fails
            os.unlink(name)
    except FileNotFoundError:
        pass
    s, made = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM), False
    try:
        s.bind(name)
        made = True
        os.chmod(name, 0o600)                                            # before listen(): nobody is let in on the way to this mode
        s.listen(QUEUE)
        s.setblocking(False)
    except BaseException:
        s.close()
        if made:
            os.unlink(name)
        raise
    return s, name


def listen_tcp(host, port):
    """-> a socket that listens on host:port (port 0: any free one; getsockname() says which)."""
    family, _, _, _, address = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)[0]
    s = socket.socket(family, socket.SOCK_STREAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(address)
        s.listen(QUEUE)
        s.setblocking(False)
    except BaseException:
        s.close()
        raise
    return s


def to_unix(path):
    """Where connections are passed on to: a socket file."""
    return socket.AF_UNIX, near(path)


def to_tcp(host, port):
    """Where connections are passed on to: host:port, looked up once."""
    family, _, _, _, address = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0]
    return family, address


def _at_once(s):
    """TCP sends a piece when it is there: the small pieces of a stream are not held back to be sent together."""
    if s.family != socket.AF_UNIX:
        try:
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass


async def _reach(loop, s, address):
    """Connect a socket to the other side."""
    s.setblocking(False)
    if s.family == socket.AF_UNIX:
        # A socket file whose queue is full answers "try again" at once, where TCP would wait; and the loop's own
        # connect takes that answer for a connection that is being made. So it is asked again until there is room.
        until = loop.time() + REACH
        while True:
            try:
                s.connect(address)
                break
            except BlockingIOError:
                if loop.time() > until:
                    raise
                await asyncio.sleep(0.02)
    else:
        _at_once(s)
        await asyncio.wait_for(loop.sock_connect(s, address), REACH)


async def _pass(loop, src, dst):
    """Bytes from one side to the other until the one has ended its sending; the other is told so and may go on with its own."""
    while True:
        piece = await loop.sock_recv(src, PIECE)
        if not piece:
            break
        await loop.sock_sendall(dst, piece)                              # (nothing more is read before this piece is written: a slow reader slows the sender)
    try:
        dst.shutdown(socket.SHUT_WR)
    except OSError:
        pass


async def _carry(loop, a, b, address):
    """One connection that came in (a), joined through a socket of its own (b) to the other side until both have ended, or
    one broke, or the side connected to (b) ended its sending LINGER seconds ago."""
    try:
        _at_once(a)
        await _reach(loop, b, address)
        ways = [loop.create_task(_pass(loop, a, b)), loop.create_task(_pass(loop, b, a))]
        try:
            done, _ = await asyncio.wait(ways, return_when=asyncio.FIRST_COMPLETED)
            for way in done:
                way.result()                                             # (a way that broke ends the connection at once)
            if ways[1] in done:                                          # b has said all it will say: what still comes for it is passed on for a
                await asyncio.wait_for(ways[0], LINGER)                  # while, not for ever (the top of this file says what that held)
            else:
                await ways[1]                                            # a has ended its sending; b may answer for as long as it takes
        finally:                                                         # the loop lets go of both sockets before they are closed:
            for w in ways:                                               # their numbers are given to the next connections
                w.cancel()
            await asyncio.gather(*ways, return_exceptions=True)
    except Exception:                                                    # a side is gone or cannot be reached: closing the other is all a relay can say
        pass
    finally:
        a.close()
        b.close()


async def serve(sock, to):
    """Take connections from the listening socket `sock` and pass each on to `to` (to_unix(), to_tcp()), until cancelled."""
    loop, under_way, other, room = asyncio.get_running_loop(), set(), None, asyncio.Semaphore(LIVE)
    loop.set_exception_handler(lambda loop, context: None)              # nothing is printed, whatever happens to a connection

    def ended(task):
        under_way.discard(task)
        room.release()
    try:
        while True:
            await room.acquire()                                         # no more than LIVE at a time: the next one waits in the queue
            try:
                # The socket for the other side first, the connection then: with the last free descriptor a connection would
                # be taken that could only be dropped. Without one, those that wait stay in the queue until one is free.
                other = other or socket.socket(to[0], socket.SOCK_STREAM)
                conn, _ = await loop.sock_accept(sock)
                task, other = loop.create_task(_carry(loop, conn, other, to[1])), None
            except Exception:                                            # (whatever it was: the next connection is taken all the same)
                room.release()
                await asyncio.sleep(0.1)
                continue
            under_way.add(task)
            task.add_done_callback(ended)
            await asyncio.sleep(0)                                       # (it begins before the next is taken)
    finally:
        if other is not None:
            other.close()
        for task in list(under_way):
            task.cancel()
        await asyncio.gather(*under_way, return_exceptions=True)


def in_thread(sock, to):
    """The same in a thread of its own, for a program that has other work to do (init.py): it serves until the process ends."""
    loop = asyncio.new_event_loop()                                      # made here: if it cannot be made, the caller hears of it

    def work():
        try:
            loop.run_until_complete(serve(sock, to))
        except BaseException:
            pass
    thread = threading.Thread(target=work, name="relay", daemon=True)
    thread.start()
    return thread


async def _until_stopped(sock, to, parent):
    """Serve until a signal asks for the end, or the process that started this one is gone."""
    loop, stop = asyncio.get_running_loop(), asyncio.Event()
    for s in STOP:
        loop.add_signal_handler(s, stop.set)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP)                     # one that came while the socket was made is taken now
    serving = loop.create_task(serve(sock, to))
    while os.getppid() == parent and not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), 2)
        except asyncio.TimeoutError:
            pass
    serving.cancel()
    await asyncio.gather(serving, return_exceptions=True)


def main(argv=None):
    parent = os.getppid()                                                # asked first: the starter may be gone a moment later
    ap = argparse.ArgumentParser(description="Passes bytes between a socket it listens on and a socket it connects to (see the top of this file).")
    ap.add_argument("--listen-unix", metavar="PATH", help="listen at this socket file (made with mode 0600: its owner's alone)")
    ap.add_argument("--listen-tcp", metavar="HOST:PORT", help="listen on this address (port 0: any free one)")
    ap.add_argument("--connect-unix", metavar="PATH", help="pass every connection on to this socket file")
    ap.add_argument("--connect-tcp", metavar="HOST:PORT", help="pass every connection on to this address")
    ap.add_argument("--ready-file", metavar="FILE", help="written, with the address listened on, when connections are taken")
    ap.add_argument("--starter", metavar="PID", type=int, help="the process number of whoever starts this relay: if that is not its parent when it begins, it ends at once")
    a = ap.parse_args(argv)
    if bool(a.listen_unix) == bool(a.listen_tcp) or bool(a.connect_unix) == bool(a.connect_tcp):
        ap.error("give one of --listen-unix / --listen-tcp and one of --connect-unix / --connect-tcp")
    if a.starter is not None and parent != a.starter:
        sys.exit(f"relay.py: the process that started this one ({a.starter}) is gone, or is not the parent of this process: nothing is passed on")
    signal.pthread_sigmask(signal.SIG_BLOCK, STOP)                       # no end between making the socket file and being able to remove it
    sock = file = made = None
    try:
        try:
            to = to_unix(a.connect_unix) if a.connect_unix else to_tcp(*host_port(a.connect_tcp))
            if a.listen_unix:
                sock, file = listen_unix(a.listen_unix)
                said, made = a.listen_unix, os.stat(file)
            else:
                sock = listen_tcp(*host_port(a.listen_tcp))
                said = "%s:%d" % sock.getsockname()[:2]
            if a.ready_file:                                             # the file appears complete: a starter may read it the moment it is there
                with open(a.ready_file + ".tmp", "w") as f:
                    f.write(said + "\n")
                os.replace(a.ready_file + ".tmp", a.ready_file)
        except (OSError, ValueError) as ex:
            sys.exit(f"relay.py: cannot pass {a.listen_unix or a.listen_tcp} on to {a.connect_unix or a.connect_tcp}: {ex}")
        asyncio.run(_until_stopped(sock, to, parent))
    finally:
        if sock is not None:
            sock.close()
        try:
            now = os.stat(file) if made else None
            if now and (now.st_dev, now.st_ino) == (made.st_dev, made.st_ino):      # still the file made here, not that of a relay started after this one
                os.unlink(file)
        except OSError:
            pass


if __name__ == "__main__":
    main()
