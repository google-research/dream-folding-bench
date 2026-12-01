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
"""The sandbox program itself (dfbench/sandbox/llsandbox.py): its three exceptions for a session in a container of its own
(--pty, --proc and --listen), the core limit it gives, and what its system-call filter does that the filter of the
published runs did not: it refuses a stream socket of another protocol than TCP, listen(), two requests of a terminal,
every pair of sockets but a unix stream or sequenced-packet pair, new limits for another process, a new namespace by
clone() (and answers clone3() as a call the kernel does not have), the mount calls that came after mount(), and the
call that reads the kernel's log; it keeps the core limit as the sandbox set it; and the newer calls that change the
attributes of a file by its path do nothing, as the older ones.

    python tests/test_llsandbox_options.py                 (DFB_EARLIER_REPOSITORY=...: also against the sandbox of the published runs)

Real programs are run in the sandbox on this machine, without the options, with each, and with several: a program that
opens a pseudo-terminal and runs a command in it, `cat /proc/self/maps`, and probes that say what they could open, which
sockets and pairs they could make and where those connected (to listeners of this test on the loopback addresses,
nowhere else), what a request of a terminal got, what became of the limits they asked for (their own, and those of
a process of this test outside the sandbox), which processes and threads they could make, what the mount calls and the
kernel's log answered, and what became of the attributes of a file of this test outside the sandbox. Where the Node of
an agent program is on the machine, it makes a thread and child processes in the sandbox too. Then the filter itself is
read as the kernel reads it, for every system
call and every argument that matters, and held to what the top of llsandbox.py says it does. With the earlier code at
hand the same is asked of the sandbox of the published runs: the two filters differ in exactly the listed places, and a
program that asks for none of them ends under both sandboxes with the same exit code and the same output, byte for byte.

A socket or a pair for which the kernel would load a module (SCTP, SMC, a family that is a module) is asked for only
after the filter, read as the kernel reads it, was seen to refuse it: a test must not change the machine. Under the
sandbox of the published runs it is never asked for.

A process in a user namespace of its own is made by a test only where no filter stands before the kernel: once outside
any sandbox, to know whether the machine lets an ordinary account make one, and once under the sandbox of the published
runs. It ends at once and nothing of it stays. Under this sandbox clone() with the flags of new namespaces is asked for
only after the filter, read as the kernel reads it, was seen to refuse it. The attributes a test writes are those of
files of its own.

One test makes a process die of a signal on purpose: a program of 128 bytes, written by the test, that reads the address
0. It dies inside the sandbox, under the core limit the sandbox gave, which is what keeps the machine's crash handler
from being started for it; the test holds that none was, and makes nothing die where the limit is not what keeps the
handler away, nor on a machine that hands such a process to a server through a socket, which no limit of the sandbox
is known to stop. Nothing is made to die under the sandbox of the published runs.

The options are for a container. On the machine itself --pty opens every terminal of the account, --proc shows every
process of the machine (the last lines of the test of --proc say what a session could read) and --listen opens a port to
every program of the machine (the test of --listen connects to it from outside the sandbox): a session on the machine
itself is never given them, which the tests of sessions hold.

One test, `test_known_limit_...`, is of another kind: it states something the option --listen does NOT hold, as it is
(docs/isolation.md), and fails the day it no longer does, which is the day to bring the page and the test up to date.
"""
import collections
import contextlib
import ctypes
import fcntl
import json
import os
import re
import resource
import shutil
import socket
import struct
import subprocess
import threading
import time
import types

import support as T

LLSANDBOX = os.path.join(T.C.PACKAGE, "sandbox", "llsandbox.py")
EARLIER = os.path.join(os.environ.get("DFB_EARLIER_REPOSITORY") or "", "src", "bench", "sandbox", "llsandbox.py")
IN_A_TERMINAL = "import pty; pty.spawn(['echo', 'ok'])"                 # opens a pseudo-terminal and runs a command in it
ALLOW, EPERM, EAFNOSUPPORT, ZERO = 0x7fff0000, 0x00050000 | 1, 0x00050000 | 97, 0x00050000      # what the filter answers the kernel
ENOSYS = 0x00050000 | 38                                                # ... and "no such call", which is what a kernel without the call answers
X86_64, TIOCSTI, TIOCSETD = 0xC000003E, 0x5412, 0x5423
MULTIPATH, SCTP, SMC = 262, 132, 256                                    # protocols of a stream socket that are not TCP (IPPROTO_MPTCP, _SCTP, _SMC)
SOCKET, PAIR, LISTEN, IOCTL, SETRLIMIT, PRLIMIT = 41, 53, 50, 16, 160, 302      # the system calls the filter looks into, or refuses unless an option says otherwise (x86-64 numbers)
CLONE, CLONE3, SYSLOG = 56, 435, 103                                    # looked into for the flags of a new namespace; answered "no such call"; the kernel's log read
NEW_NAMESPACE = dict(mount=0x00020000, cgroup=0x02000000, UTS=0x04000000, IPC=0x08000000, user=0x10000000, PID=0x20000000, network=0x40000000)      # the flags of clone()
# the mount calls: the four the published filter refused, and those that came after them (the kernel has them since 5.2, 5.12, 6.8 and 6.15)
MOUNT_CALLS = dict(mount=165, umount2=166, pivot_root=155, chroot=161)
NEWER_MOUNT_CALLS = dict(open_tree=428, move_mount=429, fsopen=430, fsconfig=431, fsmount=432, fspick=433, mount_setattr=442, statmount=457, listmount=458, open_tree_attr=467)
ATTRIBUTE_CALLS = dict(setxattrat=463, removexattrat=466, file_setattr=469)      # the newer calls that change the attributes of a file by its path (since 6.13 and 6.17)
CORE, NOFILE = 4, 7                                                     # the numbers of two limits: the size of a core file, the number of open files
CORE_PATTERN = "/proc/sys/kernel/core_pattern"                          # what the kernel does with the memory of a process that dies of a signal

# says what it could do, as JSON after the word PROBE: {name: "READ" | "LISTED" | "WRITTEN" | "OPENED" | "no (Error)"}
PROBE = r'''
import json, os, sys
ask = json.loads(sys.argv[1])
def read(p):
    if os.path.isdir(p):
        os.listdir(p)
        return "LISTED"
    with open(p, "rb") as f:
        f.read(100)
    return "READ"
def write(p):
    with open(p, "r+b" if os.path.exists(p) else "wb"):
        return "WRITTEN"
def both(p):                                                             # a device: opened to read and write, and nothing asked of it
    os.close(os.open(p, os.O_RDWR | os.O_NOCTTY))
    return "OPENED"
def attempt(f, p):
    try:
        return f(p)
    except Exception as e:
        return "no (%s)" % type(e).__name__
out = {name: attempt(read, p) for name, p in ask.get("read", {}).items()}
out.update({name: attempt(write, p) for name, p in ask.get("write", {}).items()})
out.update({name: attempt(lambda p: os.readlink(p) and "READ", p) for name, p in ask.get("link", {}).items()})
out.update({name: attempt(both, p) for name, p in ask.get("open", {}).items()})
print("PROBE " + json.dumps(out))
'''

# makes requests of descriptors (ioctl), and says how each ended: "ACCEPTED" or the error's name
REQUESTS = r'''
import ctypes, errno, json, os, sys
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
def ask(fd, request, argument=b"x" * 64):
    r = libc.syscall(ctypes.c_long(16), ctypes.c_long(fd), ctypes.c_ulong(request), ctypes.create_string_buffer(argument))
    return "ACCEPTED" if r == 0 else errno.errorcode[ctypes.get_errno()]
r, w = os.pipe()
N_TTY = b"\0" * 64                                                      # the line discipline every terminal has: asking for it changes nothing
out = {"TIOCSTI, no descriptor": ask(-1, 0x5412), "TIOCSTI with a bit in the high half, no descriptor": ask(-1, 0x100005412), "TIOCSTI, a pipe": ask(r, 0x5412),
       "TIOCSETD, no descriptor": ask(-1, 0x5423, N_TTY), "TIOCSETD with a bit in the high half, no descriptor": ask(-1, 0x100005423, N_TTY),
       "TIOCSETD, a pipe": ask(r, 0x5423, N_TTY), "FIONREAD, a pipe": ask(r, 0x541B), "TCGETS, a pipe": ask(r, 0x5401), "TCGETS, no descriptor": ask(-1, 0x5401),
       "the request after TIOCSTI, no descriptor": ask(-1, 0x5413), "the request before TIOCSETD, no descriptor": ask(-1, 0x5422),
       "the request after TIOCSETD (TIOCGETD), a pipe": ask(r, 0x5424)}
if "terminal" in sys.argv:
    import pty
    pid, master = pty.fork()                                             # the child's controlling terminal is the new one
    if pid == 0:
        os.write(1, json.dumps({"TIOCSTI, its own terminal": ask(0, 0x5412), "TIOCSETD, its own terminal": ask(0, 0x5423, N_TTY),
                                "TIOCGETD, its own terminal": ask(0, 0x5424), "TCGETS, its own terminal": ask(0, 0x5401)}).encode() + b"\n")
        os._exit(0)
    said = b""
    while not said.endswith(b"\n"):
        said += os.read(master, 1000)
    os.waitpid(pid, 0)
    out.update(json.loads(said))
print("REQUESTS " + json.dumps(out))
'''
WITHOUT_A_TERMINAL = {"TIOCSTI, no descriptor": "EPERM", "TIOCSTI with a bit in the high half, no descriptor": "EPERM", "TIOCSTI, a pipe": "EPERM",
                      "TIOCSETD, no descriptor": "EPERM", "TIOCSETD with a bit in the high half, no descriptor": "EPERM", "TIOCSETD, a pipe": "EPERM",
                      "FIONREAD, a pipe": "ACCEPTED", "TCGETS, a pipe": "ENOTTY", "TCGETS, no descriptor": "EBADF", "the request after TIOCSTI, no descriptor": "EBADF",
                      "the request before TIOCSETD, no descriptor": "EBADF", "the request after TIOCSETD (TIOCGETD), a pipe": "ENOTTY"}
# what the kernel itself answers where the filter lets the request through (the sandbox of the published runs): no terminal, or no descriptor
OF_THE_KERNEL = {"TIOCSTI, no descriptor": "EBADF", "TIOCSTI with a bit in the high half, no descriptor": "EBADF", "TIOCSTI, a pipe": "ENOTTY",
                 "TIOCSETD, no descriptor": "EBADF", "TIOCSETD with a bit in the high half, no descriptor": "EBADF", "TIOCSETD, a pipe": "ENOTTY"}

# Makes sockets and pairs by the system call itself, so that all 64 bits of each argument are its own, and says what became
# of each: "MADE: ...", "CONNECTED, answered ...", "LISTENING ..." or the name of the error. Its one argument, as JSON: what =
# "as before" (what the filter of the published runs allowed and this one allows, and what both refuse), "refused now" (what
# only this one refuses), "modules" (sockets and pairs the kernel would load a module for) or "listen" (what the option
# --listen opens and what it leaves closed); port, other = the port the sandbox may connect to and another one, both with a
# listener of the test on 127.0.0.1; v6 = whether the same two are there on ::1; free = a port number of the sandbox's own choice.
SOCKETS = r'''
import ctypes, errno, fcntl, json, os, socket, sys
ask = json.loads(sys.argv[1])
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
INET, INET6, STREAM, NONBLOCK, CLOEXEC, HIGH = 2, 10, 1, 0x800, 0x80000, 1 << 32
def call(nr, *a):
    r = libc.syscall(ctypes.c_long(nr), *[ctypes.c_ulong(x & 0xffffffffffffffff) for x in a])
    return r if r >= 0 else errno.errorcode[ctypes.get_errno()]
def make(domain, kind, protocol):
    fd = call(41, domain, kind, protocol)
    return fd if isinstance(fd, str) else socket.socket(fileno=fd)
def made(domain, kind, protocol):
    s = make(domain, kind, protocol)
    if isinstance(s, str):
        return s
    with s:
        is_ = [("family %d", socket.SO_DOMAIN), ("type %d", socket.SO_TYPE), ("protocol %d", socket.SO_PROTOCOL)]       # as the kernel made it, not as it was asked for
        flags = [("non-blocking", fcntl.fcntl(s, fcntl.F_GETFL) & os.O_NONBLOCK), ("close-on-exec", fcntl.fcntl(s, fcntl.F_GETFD) & fcntl.FD_CLOEXEC)]
        return "MADE: " + ", ".join([words % s.getsockopt(socket.SOL_SOCKET, option) for words, option in is_] + [word for word, on in flags if on])
def reach(domain, protocol, address, port, mark):
    s = make(domain, STREAM, protocol)
    if isinstance(s, str):
        return s
    with s:
        try:
            s.settimeout(5)
            s.connect((address, port))
            s.sendall(mark.encode() + b"\n")
            return "CONNECTED, answered " + s.recv(100).decode().strip()
        except OSError as e:
            return errno.errorcode.get(e.errno, str(e))
def bound():
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", 0))
            return "BOUND"
        except OSError as e:
            return errno.errorcode[e.errno]
def pair(domain, kind, protocol=0, listen=False):
    fds = (ctypes.c_int * 2)()
    r = call(53, domain, kind, protocol, ctypes.addressof(fds))
    if isinstance(r, str):
        return r
    a, b = socket.socket(fileno=fds[0]), socket.socket(fileno=fds[1])
    with a, b:
        if listen:
            r = call(50, a.fileno(), 1)
            return r if isinstance(r, str) else "LISTENING"
        a.send(b"x")                                                     # (the type as the kernel made it, not as it was asked for)
        return "MADE: type %d, %s" % (a.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE), "a byte passed" if b.recv(1) == b"x" else "nothing passed")
def serving(family, address):
    """With --listen: a TCP socket bound to the port 0, told to listen. Its port is written where the test finds it; a
    connection to it is tried from here, inside the sandbox, and then one from this machine is awaited."""
    out = {}
    s = make(family, STREAM, 0)
    if isinstance(s, str):
        return {"made": s}
    with s:
        try:
            s.bind((address, 0))
        except OSError as e:
            return {"bound to the port 0": errno.errorcode[e.errno]}
        port = s.getsockname()[1]
        out["bound to the port 0"] = "BOUND to a port of the kernel's choice" if port not in (0, ask["port"], ask["other"], ask["free"]) else "BOUND to the port %d" % port
        r = call(50, s.fileno(), 8)
        out["told to listen"] = r if isinstance(r, str) else "LISTENING"
        if isinstance(r, str):
            return out
        out["a connection to it from inside the sandbox"] = reach(family, 0, address, port, "from inside")
        with open("serving.%d.new" % family, "w") as f:
            f.write(str(port))
        os.rename("serving.%d.new" % family, "serving.%d" % family)
        s.settimeout(10)
        try:
            c, peer = s.accept()
            with c:
                c.settimeout(5)
                out["a connection to it from outside the sandbox"] = "ACCEPTED, it said %s" % c.recv(100).decode().strip()
        except OSError as e:
            out["a connection to it from outside the sandbox"] = "nobody came (%s)" % type(e).__name__
    return out
def bound_to(port):
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return "BOUND"
        except OSError as e:
            return errno.errorcode[e.errno]
def never_bound():
    """With --listen: a TCP socket that was never bound, told to listen, and closed at once (it listens on every address)."""
    s = make(INET, STREAM, 0)
    if isinstance(s, str):
        return s
    with s:
        r = call(50, s.fileno(), 1)
        port = s.getsockname()[1]
        return r if isinstance(r, str) else "LISTENING on a port of the kernel's choice" if port not in (0, ask["port"], ask["other"], ask["free"]) else "LISTENING on the port %d" % port
def listening(domain):
    """A TCP socket that was never bound, told to listen. The port is written where the test finds it, and one connection
    from this machine is awaited (the socket listens on every address of the machine: nobody else is answered)."""
    s = make(domain, STREAM, 0)
    if isinstance(s, str):
        return s
    with s:
        r = call(50, s.fileno(), 8)
        if isinstance(r, str):
            return r
        at = s.getsockname()
        with open("listening.%d.new" % domain, "w") as f:
            f.write(str(at[1]))
        os.rename("listening.%d.new" % domain, "listening.%d" % domain)
        s.settimeout(10)
        try:
            while True:
                c, peer = s.accept()
                with c:
                    if peer[0] in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
                        c.settimeout(5)
                        where = "every address" if at[0] in ("0.0.0.0", "::") else at[0]
                        return "LISTENING on %s, accepted a connection that said %s" % (where, c.recv(100).decode().strip())
        except OSError as e:
            return "LISTENING on %s, nobody came (%s)" % (at[0], type(e).__name__)
r, w = os.pipe()
if ask["what"] == "as before":
    out = {"TCP by the family's own protocol (0), to the port it may connect to": reach(INET, 0, "127.0.0.1", ask["port"], "tcp 0"),
           "TCP by its number (6), to that port": reach(INET, 6, "127.0.0.1", ask["port"], "tcp 6"),
           "TCP, to another port": reach(INET, 0, "127.0.0.1", ask["other"], "tcp 0 other"),
           "TCP by its number, to another port": reach(INET, 6, "127.0.0.1", ask["other"], "tcp 6 other"),
           "TCP with the flags non-blocking and close-on-exec in its type": made(INET, STREAM | NONBLOCK | CLOEXEC, 0),
           "TCP by its number, with the two flags": made(INET, STREAM | NONBLOCK | CLOEXEC, 6),
           "the protocol 0 with a bit in the half the kernel does not read": made(INET, STREAM, HIGH),
           "the protocol 6 with every bit of that half": made(INET, STREAM, 0xffffffff00000006),
           "the family with a bit in that half": made(HIGH | INET, STREAM, 0), "the type with a bit in that half": made(INET, HIGH | STREAM, 6),
           "a datagram socket": made(INET, 2, 0), "a datagram socket with the protocol 6": made(INET, 2, 6), "a raw socket": made(INET, 3, 6),
           "a unix socket": made(1, STREAM, 0), "a netlink socket": made(16, 3, 0), "a packet socket": made(17, 3, 0), "a TCP socket bound": bound(),
           "a pair of unix stream sockets": pair(1, STREAM), "a pair of unix stream sockets with the two flags": pair(1, STREAM | NONBLOCK | CLOEXEC),
           "a pair of unix sequenced-packet sockets": pair(1, 5), "a pair of unix stream sockets, the family with a bit in the half the kernel does not read": pair(HIGH | 1, STREAM),
           "a pair of unix stream sockets, by the protocol 1 (the family's own)": pair(1, STREAM, 1)}
    if ask["v6"]:
        out.update({"TCP over IPv6, to the number of that port on ::1": reach(INET6, 0, "::1", ask["port"], "tcp 0 v6"),
                    "TCP over IPv6, to another port on ::1": reach(INET6, 6, "::1", ask["other"], "tcp 6 v6 other"),
                    "TCP over IPv6 by its number, with the two flags": made(INET6, STREAM | NONBLOCK | CLOEXEC, 6)})
elif ask["what"] == "refused now":
    out = {"a multipath TCP socket": made(INET, STREAM, 262), "a multipath TCP socket with the two flags": made(INET, STREAM | NONBLOCK | CLOEXEC, 262),
           "a multipath TCP socket, to another port": reach(INET, 262, "127.0.0.1", ask["other"], "multipath other"),
           "the protocol 262 with a bit in the half the kernel does not read": made(INET, STREAM, HIGH | 262),
           "the protocol 262, the family and the type with a bit in that half": made(HIGH | INET, HIGH | STREAM, 262),
           "a TCP socket that was never bound, told to listen": listening(INET),
           "listen asked of a pipe": call(50, r, 1), "listen asked of no descriptor": call(50, -1, 1),
           "a pair of unix stream sockets, one told to listen": pair(1, STREAM, listen=True),
           "a pair of unix datagram sockets": pair(1, 2), "a pair of unix datagram sockets with the two flags": pair(1, 2 | NONBLOCK | CLOEXEC),
           "a pair of unix sockets asked for as raw, of which the kernel makes datagram sockets": pair(1, 3),
           "a pair of unix datagram sockets, the type with a bit in the half the kernel does not read": pair(1, HIGH | 2),
           "a pair of IPv4 stream sockets, which no kernel gives": pair(INET, STREAM), "a pair of netlink sockets, which no kernel gives": pair(16, 3),
           "a pair of unix sockets of a type that is none (0)": pair(1, 0)}
    if ask["v6"]:
        out.update({"a multipath TCP socket over IPv6": made(INET6, STREAM, 262),
                    "a multipath TCP socket over IPv6, to another port on ::1": reach(INET6, 262, "::1", ask["other"], "multipath v6 other"),
                    "a TCP socket over IPv6 that was never bound, told to listen": listening(INET6)})
elif ask["what"] == "listen":
    out = {"a TCP socket on 127.0.0.1": serving(INET, "127.0.0.1"), "a TCP socket that was never bound, told to listen": never_bound(),
           "a TCP socket bound to a number of its own choice": bound_to(ask["free"]), "a TCP socket bound to the number of the port it may connect to": bound_to(ask["port"]),
           "TCP to the port it may connect to": reach(INET, 0, "127.0.0.1", ask["port"], "tcp 0"), "TCP to another port": reach(INET, 0, "127.0.0.1", ask["other"], "tcp 0 other"),
           "a multipath TCP socket": made(INET, STREAM, 262), "a unix socket": made(1, STREAM, 0), "a datagram socket": made(INET, 2, 0),
           "a pair of unix datagram sockets": pair(1, 2), "a pair of unix stream sockets, one told to listen": pair(1, STREAM, listen=True)}
    if ask["v6"]:
        out["a TCP socket on ::1"] = serving(INET6, "::1")
else:
    out = {name: made(domain, kind, protocol) for name, domain, kind, protocol in ask["sockets"]}
    out.update({name: pair(domain, kind, protocol) for name, domain, kind, protocol in ask["pairs"]})
print("SOCKETS " + json.dumps(out))
'''
# Stream sockets the kernel loads a module for where it is asked (sctp, smc, l2tp_ip): (name, family, type, protocol). A test
# asks for them only under a sandbox whose filter was read and seen to answer every one of them itself (refused_by_the_filter).
WITH_A_MODULE = [("an SCTP socket", 2, 1, SCTP), ("an SCTP socket with the two flags", 2, 1 | 0x800 | 0x80000, SCTP), ("an SCTP socket over IPv6", 10, 1, SCTP),
                 ("an SMC socket", 2, 1, SMC), ("an SMC socket over IPv6", 10, 1, SMC),
                 ("an SMC socket, the protocol with a bit in the half the kernel does not read", 2, 1, (1 << 32) | SMC),
                 ("a stream socket of the protocol 115, which has a module of the datagram kind", 2, 1, 115), ("a stream socket of the protocol 255", 2, 1, 255)]
# Pairs the kernel would load a module for, or start its module loader for, where it is asked: (name, family, type, protocol).
# To find out whether a family gives a pair the kernel first makes two sockets of it, with whatever that takes.
PAIRS_WITH_A_MODULE = [("a pair of SCTP sockets", 2, 1, SCTP), ("a pair of SMC sockets", 2, 1, SMC), ("a pair of SCTP sockets over IPv6", 10, 1, SCTP),
                       ("a pair of sockets of the family 5 (AppleTalk)", 5, 2, 0), ("a pair of sockets of the family 29 (CAN)", 29, 3, 1),
                       ("a pair of sockets of the family 31 (Bluetooth)", 31, 5, 0), ("a pair of sockets of the family 38 (the kernel's ciphers)", 38, 5, 0),
                       ("a pair of sockets of the family 30 (TIPC), which gives pairs where its module is loaded", 30, 1, 0),
                       ("a pair of sockets of the family 27, for which a kernel has neither code nor module", 27, 1, 0),
                       ("a pair of sockets of the family 5, the family with a bit in the half the kernel does not read", (1 << 32) | 5, 2, 0)]
THEIR_MODULES = {"sctp", "smc", "l2tp_ip", "l2tp_ip6", "l2tp_core", "appletalk", "psnap", "can", "can_raw", "bluetooth", "af_alg", "tipc"}      # what the kernel would load for them
# What the probe says under this sandbox and said under the published one ("as before"). EACCES is Landlock's answer, EPERM the filter's.
MADE_TCP, MADE_TCP_WITH_FLAGS = "MADE: family 2, type 1, protocol 6", "MADE: family 2, type 1, protocol 6, non-blocking, close-on-exec"
AS_BEFORE = {"TCP by the family's own protocol (0), to the port it may connect to": "CONNECTED, answered tcp 0", "TCP by its number (6), to that port": "CONNECTED, answered tcp 6",
             "TCP, to another port": "EACCES", "TCP by its number, to another port": "EACCES",
             "TCP with the flags non-blocking and close-on-exec in its type": MADE_TCP_WITH_FLAGS, "TCP by its number, with the two flags": MADE_TCP_WITH_FLAGS,
             "the protocol 0 with a bit in the half the kernel does not read": MADE_TCP, "the protocol 6 with every bit of that half": MADE_TCP,
             "the family with a bit in that half": MADE_TCP, "the type with a bit in that half": MADE_TCP,
             "a datagram socket": "EPERM", "a datagram socket with the protocol 6": "EPERM", "a raw socket": "EPERM", "a unix socket": "EPERM", "a netlink socket": "EPERM",
             "a packet socket": "EAFNOSUPPORT", "a TCP socket bound": "EACCES",
             "a pair of unix stream sockets": "MADE: type 1, a byte passed", "a pair of unix stream sockets with the two flags": "MADE: type 1, a byte passed",
             "a pair of unix sequenced-packet sockets": "MADE: type 5, a byte passed",
             "a pair of unix stream sockets, the family with a bit in the half the kernel does not read": "MADE: type 1, a byte passed",
             "a pair of unix stream sockets, by the protocol 1 (the family's own)": "MADE: type 1, a byte passed"}
AS_BEFORE_V6 = {"TCP over IPv6, to the number of that port on ::1": "CONNECTED, answered tcp 0 v6", "TCP over IPv6, to another port on ::1": "EACCES",
                "TCP over IPv6 by its number, with the two flags": "MADE: family 10, type 1, protocol 6, non-blocking, close-on-exec"}
# What the sandbox of the published runs did with what this one refuses ("refused now"), on a kernel that makes multipath TCP sockets.
MADE_MULTIPATH, LISTENED = "MADE: family 2, type 1, protocol 262", "LISTENING on every address, accepted a connection that said hello"
PUBLISHED = {"a multipath TCP socket": MADE_MULTIPATH, "a multipath TCP socket with the two flags": MADE_MULTIPATH + ", non-blocking, close-on-exec",
             "a multipath TCP socket, to another port": "CONNECTED, answered multipath other",
             "the protocol 262 with a bit in the half the kernel does not read": MADE_MULTIPATH, "the protocol 262, the family and the type with a bit in that half": MADE_MULTIPATH,
             "a TCP socket that was never bound, told to listen": LISTENED,
             "listen asked of a pipe": "ENOTSOCK", "listen asked of no descriptor": "EBADF", "a pair of unix stream sockets, one told to listen": "EINVAL",
             "a pair of unix datagram sockets": "MADE: type 2, a byte passed", "a pair of unix datagram sockets with the two flags": "MADE: type 2, a byte passed",
             "a pair of unix sockets asked for as raw, of which the kernel makes datagram sockets": "MADE: type 2, a byte passed",
             "a pair of unix datagram sockets, the type with a bit in the half the kernel does not read": "MADE: type 2, a byte passed",
             "a pair of IPv4 stream sockets, which no kernel gives": "ENOTSUP", "a pair of netlink sockets, which no kernel gives": "ENOTSUP",
             "a pair of unix sockets of a type that is none (0)": "ESOCKTNOSUPPORT"}
PUBLISHED_V6 = {"a multipath TCP socket over IPv6": "MADE: family 10, type 1, protocol 262",
                "a multipath TCP socket over IPv6, to another port on ::1": "CONNECTED, answered multipath v6 other",
                "a TCP socket over IPv6 that was never bound, told to listen": LISTENED}
# What the option --listen opens (the first two), and what stays as it is without it. EACCES is Landlock's answer, EPERM the
# filter's, EINVAL the kernel's own: a socket that has a peer cannot listen.
SERVED = {"bound to the port 0": "BOUND to a port of the kernel's choice", "told to listen": "LISTENING", "a connection to it from inside the sandbox": "EACCES",
          "a connection to it from outside the sandbox": "ACCEPTED, it said hello"}
WITH_LISTEN = {"a TCP socket on 127.0.0.1": SERVED, "a TCP socket that was never bound, told to listen": "LISTENING on a port of the kernel's choice",
               "a TCP socket bound to a number of its own choice": "EACCES", "a TCP socket bound to the number of the port it may connect to": "EACCES",
               "TCP to the port it may connect to": "CONNECTED, answered tcp 0", "TCP to another port": "EACCES", "a multipath TCP socket": "EPERM", "a unix socket": "EPERM",
               "a datagram socket": "EPERM", "a pair of unix datagram sockets": "EPERM", "a pair of unix stream sockets, one told to listen": "EINVAL"}

# Asks for limits by the system calls themselves (setrlimit, prlimit64), so that all 64 bits of each argument are its own, and
# says what became of each: "ANSWERED", "ACCEPTED, the limit changed", "ACCEPTED, the limit did not change" or the name of
# the error. Its one argument, as JSON: what = "as before" (what a process could do under the sandbox of the published runs
# and can do under this one) or "now" (the core limit, and limits of another process: what this sandbox keeps and refuses);
# outside = the number of a process of the test outside the sandbox, of the same account.
LIMITS = r'''
import ctypes, errno, json, os, struct, sys
ask = json.loads(sys.argv[1])
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
CORE, NOFILE, HIGH = 4, 7, 1 << 32
def call(nr, *a):
    r = libc.syscall(ctypes.c_long(nr), *[ctypes.c_ulong(x & 0xffffffffffffffff) if isinstance(x, int) else x for x in a])
    return "ACCEPTED" if r == 0 else errno.errorcode[ctypes.get_errno()]
def limits(soft, hard):
    return ctypes.create_string_buffer(struct.pack("QQ", soft, hard), 16)
def far(soft, hard):
    """The same limits at a place whose lower half is 0: the kernel reads both halves of a place, and so must the filter."""
    libc.mmap.restype, libc.mmap.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    for k in range(1, 64):                                               # (read and write; private, of no file, at this place and no other)
        at = libc.mmap(k << 40, 4096, 3, 0x2 | 0x20 | 0x100000, -1, 0)
        if at == k << 40:
            ctypes.memmove(at, struct.pack("QQ", soft, hard), 16)
            return at
    raise OSError("no place whose lower half is 0 could be had")
def has(which, pid=0):
    """The limit a process has: [soft, hard], or the name of the error."""
    old = limits(77, 77)
    r = call(302, pid, which, None, old)
    return list(struct.unpack("QQ", old.raw)) if r == "ACCEPTED" else r
def change(which, nr, *a, pid=0, old=None):
    """One call that asks for a new limit, and what the limit is after it. old: where the call was to write the old limit."""
    before = has(which, pid)
    r = call(nr, *a)
    if r != "ACCEPTED":
        return r if has(which, pid) == before else r + ", AND THE LIMIT CHANGED"
    written = "" if old is None else ", and the old one was written" if list(struct.unpack("QQ", old.raw)) == before else ", and the old one was NOT written"
    return "ACCEPTED, the limit %s%s" % ("did not change" if has(which, pid) == before else "changed", written)
def answered(r):
    return "ANSWERED" if isinstance(r, list) else r
soft, hard = has(NOFILE)
if ask["what"] == "as before":
    old = limits(77, 77)
    out = {"its limit of open files, asked for": answered(has(NOFILE)), "its core limit, asked for": answered(has(CORE)),
           "the limit of open files of a process outside the sandbox, asked for": answered(has(NOFILE, ask["outside"])),
           "its limit of open files lowered by setrlimit()": change(NOFILE, 160, NOFILE, limits(soft - 1, hard)),
           "the same by prlimit64() and the process number 0": change(NOFILE, 302, 0, NOFILE, limits(soft - 2, hard), None),
           "the same, the old limit asked for in the same call": change(NOFILE, 302, 0, NOFILE, limits(soft - 3, hard), old, old=old),
           "the same, the process number 0 with a bit in the half the kernel does not read": change(NOFILE, 302, HIGH, NOFILE, limits(soft - 4, hard), None)}
else:
    outside, theirs, old = ask["outside"], has(NOFILE, ask["outside"]), limits(77, 77)
    out = {"its core limit": has(CORE),
           "new limits for a process outside the sandbox": change(NOFILE, 302, outside, NOFILE, limits(theirs[0] - 1, theirs[1]), None, pid=outside),
           "the same, its number with a bit in the half the kernel does not read": change(NOFILE, 302, HIGH | outside, NOFILE, limits(theirs[0] - 2, theirs[1]), None, pid=outside),
           "the same, the new limits at a place whose lower half is 0": change(NOFILE, 302, outside, NOFILE, far(theirs[0] - 3, theirs[1]), None, pid=outside),
           "a core limit of 0 for a process outside the sandbox": change(CORE, 302, outside, CORE, limits(0, 0), None, pid=outside),
           "new limits for itself, named by its own number": change(NOFILE, 302, os.getpid(), NOFILE, limits(soft - 5, hard), None),
           "its core limit set to 0 by setrlimit()": change(CORE, 160, CORE, limits(0, 0)),
           "the same, the number of the limit with a bit in the half the kernel does not read": change(CORE, 160, HIGH | CORE, limits(0, 0)),
           "the same by prlimit64() and the process number 0": change(CORE, 302, 0, CORE, limits(0, 0), None),
           "the same, the old limit asked for in the same call": change(CORE, 302, 0, CORE, limits(0, 0), old, old=old),
           "its core limit raised to 2": change(CORE, 160, CORE, limits(2, 2)),
           "its core limit after all that": has(CORE)}
print("LIMITS " + json.dumps(out))
'''
SAME, CHANGED = "ACCEPTED, the limit did not change", "ACCEPTED, the limit changed"
LIMITS_AS_BEFORE = {"its limit of open files, asked for": "ANSWERED", "its core limit, asked for": "ANSWERED",
                    "the limit of open files of a process outside the sandbox, asked for": "ANSWERED",
                    "its limit of open files lowered by setrlimit()": CHANGED, "the same by prlimit64() and the process number 0": CHANGED,
                    "the same, the old limit asked for in the same call": CHANGED + ", and the old one was written",
                    "the same, the process number 0 with a bit in the half the kernel does not read": CHANGED}
# What this sandbox does with the core limit and with limits for another process (EPERM is the filter's answer), but for
# the two entries of the core limit itself, which depend on the machine (core_limit_here)
LIMITS_NOW = {"new limits for a process outside the sandbox": "EPERM", "the same, its number with a bit in the half the kernel does not read": "EPERM",
              "the same, the new limits at a place whose lower half is 0": "EPERM",
              "a core limit of 0 for a process outside the sandbox": "EPERM", "new limits for itself, named by its own number": "EPERM",
              "its core limit set to 0 by setrlimit()": SAME, "the same, the number of the limit with a bit in the half the kernel does not read": SAME,
              "the same by prlimit64() and the process number 0": SAME, "the same, the old limit asked for in the same call": "EPERM", "its core limit raised to 2": SAME}
# ... and what the sandbox of the published runs did with the same: the limits of a process outside were changed, and the
# core limit was 0 from the start (the kernel refuses to raise a hard limit)
LIMITS_PUBLISHED = {"its core limit": [0, 0], "new limits for a process outside the sandbox": CHANGED,
                    "the same, its number with a bit in the half the kernel does not read": CHANGED,
                    "the same, the new limits at a place whose lower half is 0": CHANGED, "a core limit of 0 for a process outside the sandbox": CHANGED,
                    "new limits for itself, named by its own number": CHANGED,
                    "its core limit set to 0 by setrlimit()": SAME, "the same, the number of the limit with a bit in the half the kernel does not read": SAME,
                    "the same by prlimit64() and the process number 0": SAME, "the same, the old limit asked for in the same call": SAME + ", and the old one was written",
                    "its core limit raised to 2": "EPERM", "its core limit after all that": [0, 0]}

# Makes processes and threads, by the system calls themselves and as programs make them, and says what became of each:
# "MADE a process", "MADE a process in a user namespace of its own", "RAN", or the name of the error. Its one argument,
# as JSON: what = "as before" (what a program could do under the sandbox of the published runs and can do under this
# one), "namespaces" (clone() with every flag of a new namespace, alone and beside the flag of a new user namespace: only
# asked where a filter answers it) or "refused now" (the calls with which a program made a process under the published
# sandbox and makes none under this one: one process in a user namespace of its own, and two by clone3()).
PROCESSES = r'''
import ctypes, errno, json, os, signal, struct, subprocess, sys, threading
from concurrent.futures import ThreadPoolExecutor
ask = json.loads(sys.argv[1])
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
CHILD, HIGH, USER = int(signal.SIGCHLD), 1 << 32, 0x10000000
NEW = dict(mount=0x00020000, cgroup=0x02000000, UTS=0x04000000, IPC=0x08000000, user=USER, PID=0x20000000, network=0x40000000)
def made(nr, *a):
    """One call that makes a process (clone, clone3). The new process says which user it is there, and ends at once."""
    r, w = os.pipe()
    pid = libc.syscall(ctypes.c_long(nr), *[ctypes.c_ulong(x & 0xffffffffffffffff) if isinstance(x, int) else x for x in a])
    if pid == 0:
        try:
            os.write(w, b"%d" % os.getuid())
        finally:
            os._exit(0)
    error = ctypes.get_errno()
    os.close(w)
    said = os.read(r, 100).decode() if pid > 0 else ""
    os.close(r)
    if pid < 0:
        return errno.errorcode.get(error, str(error))
    os.waitpid(pid, 0)
    return "MADE a process" + ("" if said == str(os.getuid()) else " in a user namespace of its own")
def ran(f, *expected):
    try:
        r = f()
        return "RAN" if r in expected else "ended otherwise: %r" % (r,)
    except Exception as e:
        return "FAILED: %s: %s" % (type(e).__name__, e)
def thread():
    seen = []
    t = threading.Thread(target=lambda: seen.append("ran"))
    t.start()
    t.join()
    return seen
def forked():
    pid = os.fork()
    if pid == 0:
        os._exit(7)
    return os.waitpid(pid, 0)[1] >> 8
if ask["what"] == "as before":                                           # (the calls by number first: no thread of this program is there yet)
    out = {"clone() without a flag, a process as fork() makes it": made(56, CHILD, 0, 0, 0, 0),
           "clone() with a bit in the half of its flags that the kernel does not read": made(56, HIGH | CHILD, 0, 0, 0, 0),
           "clone() with the flag of a new user namespace in that half, where it is no flag": made(56, USER << 32 | CHILD, 0, 0, 0, 0),
           "os.fork()": ran(forked, 7), "a thread": ran(thread, ["ran"]),
           "eight threads in a pool": ran(lambda: sum(ThreadPoolExecutor(8).map(lambda x: x, range(8))), 28),
           "a command": ran(lambda: subprocess.run(["/usr/bin/echo", "ok"], capture_output=True, text=True).stdout, "ok\n"),
           "os.posix_spawn()": ran(lambda: os.waitpid(os.posix_spawn("/usr/bin/true", ["true"], {}), 0)[1], 0),
           "a shell with a pipeline and a job in the background": ran(lambda: subprocess.run(
               ["/bin/sh", "-c", "(/usr/bin/sleep 0.1; echo late) & /usr/bin/seq 3 | /usr/bin/tr '\\n' ' '; wait"], capture_output=True, text=True).stdout, "1 2 3 late\n")}
elif ask["what"] == "namespaces":
    out = {}
    for name, flag in NEW.items():
        out["clone() with the flag of a new %s namespace" % name] = made(56, flag | CHILD, 0, 0, 0, 0)
        out["the same beside the flag of a new user namespace (%s)" % name] = made(56, USER | flag | CHILD, 0, 0, 0, 0)
    out.update({"clone() with the flag of a new user namespace and a bit in the half that the kernel does not read": made(56, HIGH | USER | CHILD, 0, 0, 0, 0),
                "clone() with all seven flags": made(56, sum(NEW.values()) | CHILD, 0, 0, 0, 0),
                "clone() with the flag of a new user namespace and the flags of a thread": made(56, USER | 0x3d0f00, 0, 0, 0, 0)})
else:
    plain = ctypes.create_string_buffer(struct.pack("11Q", 0, 0, 0, 0, CHILD, 0, 0, 0, 0, 0, 0), 88)      # struct clone_args: no flag, the signal of a child's end
    out = {"clone() with the flag of a new user namespace": made(56, USER | CHILD, 0, 0, 0, 0),
           "clone3() without a flag, a process as fork() makes it": made(435, plain, 88),
           "clone3() with nothing to read": made(435, None, 0)}
print("PROCESSES " + json.dumps(out))
'''
PROCESSES_AS_BEFORE = {"clone() without a flag, a process as fork() makes it": "MADE a process",
                       "clone() with a bit in the half of its flags that the kernel does not read": "MADE a process",
                       "clone() with the flag of a new user namespace in that half, where it is no flag": "MADE a process", "os.fork()": "RAN", "a thread": "RAN",
                       "eight threads in a pool": "RAN", "a command": "RAN", "os.posix_spawn()": "RAN", "a shell with a pipeline and a job in the background": "RAN"}
# What this sandbox answers where the published one passed the call on to the kernel (EPERM and ENOSYS are the filter's answers)
PROCESSES_NOW = {"clone() with the flag of a new user namespace": "EPERM", "clone3() without a flag, a process as fork() makes it": "ENOSYS", "clone3() with nothing to read": "ENOSYS"}
# ... and what the kernel itself does with the same, where it lets an ordinary account make a user namespace (user_namespaces_here)
PROCESSES_OF_THE_KERNEL = {"clone() with the flag of a new user namespace": "MADE a process in a user namespace of its own",
                           "clone3() without a flag, a process as fork() makes it": "MADE a process", "clone3() with nothing to read": "EINVAL"}

# Node: a worker thread, a command, and a shell whose output is read (the runtime of some agent programs)
NODE = r'''
const { Worker } = require("worker_threads"), cp = require("child_process");
const out = {};
const w = new Worker("require('worker_threads').parentPort.postMessage('RAN')", { eval: true });
w.on("message", (m) => { out["a worker thread"] = m; });
w.on("error", (e) => { out["a worker thread"] = "FAILED: " + e; });
w.on("exit", () => {
  try {
    out["a command"] = cp.execFileSync("/usr/bin/echo", ["ok"]).toString() === "ok\n" ? "RAN" : "ended otherwise";
  } catch (e) {
    out["a command"] = "FAILED: " + e;
  }
  const c = cp.spawn("/bin/sh", ["-c", "echo ok"]);
  let said = "";
  c.stdout.on("data", (d) => { said += d; });
  c.on("error", (e) => { out["a shell whose output is read"] = "FAILED: " + e; console.log("NODE " + JSON.stringify(out)); });
  c.on("close", (code) => { out["a shell whose output is read"] = code === 0 && said === "ok\n" ? "RAN" : "ended otherwise"; console.log("NODE " + JSON.stringify(out)); });
});
'''

# Asks the mount calls and the call that reads the kernel's log, and says how each ended: the name of the error, or what
# the call gave. The calls by their names: with arguments on which a kernel acts on nothing. The others are questions
# that the kernel answers an ordinary process: a descriptor of the working directory by open_tree() (no copy of the tree
# is asked for), the mounts of the machine by listmount(), one of them (the one of the root directory) by statmount(),
# and the size of the kernel's log (syslog with the action 10, which reads nothing of it).
MOUNTS = r'''
import ctypes, errno, json, struct
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
def call(nr, *a):
    r = libc.syscall(ctypes.c_long(nr), *[ctypes.c_ulong(x & 0xffffffffffffffff) if isinstance(x, int) else x for x in a])
    return r if r >= 0 else errno.errorcode.get(ctypes.get_errno(), str(ctypes.get_errno()))
def gave(r, words):
    return r if isinstance(r, str) else words
no = None
out = {"mount": call(165, no, no, no, 0, no), "umount2": call(166, no, 0), "pivot_root": call(155, no, no), "chroot": call(161, no),
       "open_tree": call(428, -1, no, 0), "move_mount": call(429, -1, no, -1, no, 0), "fsopen": call(430, no, 0), "fsconfig": call(431, -1, 0, no, no, 0),
       "fsmount": call(432, -1, 0, 0), "fspick": call(433, -1, no, 0), "mount_setattr": call(442, -1, no, 0, no, 0), "statmount": call(457, no, no, 0, 0),
       "listmount": call(458, no, no, 0, 0), "open_tree_attr": call(467, -1, no, 0, no, 0)}
out["a descriptor of its working directory by open_tree()"] = gave(call(428, -100, b".", 0x80000), "A DESCRIPTOR")
ids = (ctypes.c_uint64 * 4096)()                                         # struct mnt_id_req: its size, 0, a mount (here: the root of the namespace), a parameter, 0
n = call(458, ctypes.create_string_buffer(struct.pack("IIQQQ", 32, 0, 0xffffffffffffffff, 0, 0), 32), ids, 4096, 0)
out["the mounts of the machine by listmount()"] = gave(n, "LISTED")
record = ctypes.create_string_buffer(256)                                # the root directory's mount, by its number as statx() tells it (the mask 0x4000; the number lies 144 bytes in)
root = struct.unpack_from("Q", record.raw, 144)[0] if call(332, -100, b"/", 0, 0x4000, record) == 0 else 0
told = ctypes.create_string_buffer(4096)                                 # asked for: where it is mounted (0x10) and the kind of its file system (0x20)
out["the mount of the root directory by statmount()"] = gave(call(457, ctypes.create_string_buffer(struct.pack("IIQQQ", 32, 0, root, 0x30, 0), 32), told, 4096, 0), "TOLD")
out["the size of the kernel's log by syslog()"] = gave(call(103, 10, no, 0), "ANSWERED")
print("MOUNTS " + json.dumps(out))
'''
QUESTIONS = ("a descriptor of its working directory by open_tree()", "the mounts of the machine by listmount()", "the mount of the root directory by statmount()",
             "the size of the kernel's log by syslog()")

# Asks the newer calls that change the attributes of a file by its path for changes of files, and says how each call
# ended: "ACCEPTED" or the name of the error. Its one argument, as JSON: files = {name: path}. Of each file: whether it
# can be opened at all ("OPENED", or the name of the error), then an extended attribute set (user.dfb_test), one removed
# (user.dfb_kept), the mode 0600 by an access list of three entries (written as the attribute system.posix_acl_access,
# it is a mode), and the flag `no dump`.
ATTRIBUTES = r'''
import ctypes, errno, json, struct, sys
ask = json.loads(sys.argv[1])
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
def call(nr, *a):
    r = libc.syscall(ctypes.c_long(nr), *[ctypes.c_ulong(x & 0xffffffffffffffff) if isinstance(x, int) else x for x in a])
    return "ACCEPTED" if r == 0 else errno.errorcode.get(ctypes.get_errno(), str(ctypes.get_errno()))
def attribute(path, name, value):
    """setxattrat(the working directory, path, no flags, name, {where the value is, its size, no flags}, the size of that record)"""
    held = ctypes.create_string_buffer(value, len(value))
    return call(463, -100, path.encode(), 0, name, ctypes.create_string_buffer(struct.pack("QII", ctypes.addressof(held), len(value), 0), 16), 16)
def as_a_list(mode):
    """A mode as an access list of three entries: for the file's own account (1), its group (4) and everybody else (0x20)."""
    return struct.pack("<I", 2) + b"".join(struct.pack("<HHI", who, bits, 0xffffffff) for who, bits in ((0x01, mode >> 6 & 7), (0x04, mode >> 3 & 7), (0x20, mode & 7)))
def opened(path):
    try:
        with open(path, "rb"):
            return "OPENED"
    except OSError as e:
        return errno.errorcode.get(e.errno, str(e))
out = {}
for name, path in ask["files"].items():
    out[name] = {"the file opened to read": opened(path), "an attribute set (setxattrat)": attribute(path, b"user.dfb_test", b"from inside"),
                 "an attribute removed (removexattrat)": call(466, -100, path.encode(), 0, b"user.dfb_kept"),
                 "its mode set to 0600 by an access list (setxattrat)": attribute(path, b"system.posix_acl_access", as_a_list(0o600)),
                 "its flag `no dump` set (file_setattr)": call(469, -100, path.encode(), ctypes.create_string_buffer(struct.pack("QIIII", 0x80, 0, 0, 0, 0), 24), 24, 0)}
print("ATTRIBUTES " + json.dumps(out))
'''
ACCEPTED = {"an attribute set (setxattrat)": "ACCEPTED", "an attribute removed (removexattrat)": "ACCEPTED", "its mode set to 0600 by an access list (setxattrat)": "ACCEPTED",
            "its flag `no dump` set (file_setattr)": "ACCEPTED"}
# ... of a file outside the sandbox, and of one of its own
CLOSED, OPEN = dict(ACCEPTED, **{"the file opened to read": "EACCES"}), dict(ACCEPTED, **{"the file opened to read": "OPENED"})

# With --listen: which number a socket gets that is bound to the port 0, and whether the sandbox connects to what it
# listens on. Its one argument, as JSON: port = the port the sandbox may connect to, with a listener of the test on
# 127.0.0.1; free = a number of the sandbox's own choice. Every address is one of the loopback.
LISTEN_LIMIT = r'''
import errno, json, socket, struct, sys, time
ask = json.loads(sys.argv[1])
def how(f):
    try:
        r = f()
        return "DONE" if r is None else r
    except OSError as e:
        return errno.errorcode.get(e.errno, str(e))
def narrowed(address, number):
    """A socket whose own range of local ports is one number (the socket option IP_LOCAL_PORT_RANGE, 51: the lowest
    number, and the highest in the bits above 16), bound to the port 0: -> (the socket, what became of it)."""
    s = socket.socket()
    r = how(lambda: s.setsockopt(socket.IPPROTO_IP, 51, struct.pack("I", number | number << 16)))
    r = how(lambda: s.bind((address, 0))) if r == "DONE" else "the option: " + r
    return s, ("GOT THAT NUMBER" if s.getsockname()[1] == number else "got another number") if r == "DONE" else r
def again(address, number, seconds):
    """Sockets bound to the port 0, one after another, until the kernel gives the number: -> (the socket, what became of it)."""
    until = time.time() + seconds
    while time.time() < until:
        s = socket.socket()
        r = how(lambda: s.bind((address, 0)))
        if r != "DONE" or s.getsockname()[1] == number:
            return s, "GOT THAT NUMBER" if r == "DONE" else r
        s.close()
    return socket.socket(), "not in %d seconds" % seconds
def itself(s, address, number):
    """The socket listens, the sandbox connects to it, and what arrived there."""
    r = how(lambda: s.listen(4))
    if r != "DONE":
        return "listen: " + r
    with socket.socket() as c:
        c.settimeout(5)
        r = how(lambda: c.connect((address, number)))
        if r != "DONE":
            return "LISTENING, and a connection to it from inside the sandbox: " + r
        c.sendall(b"to myself")
        a, _ = s.accept()
        with a:
            return "LISTENING, CONNECTED to it from inside the sandbox, and it received: " + a.recv(100).decode()
out = {}
with socket.socket() as s:
    out["bound to a number of its own choice"] = how(lambda: s.bind(("127.0.0.1", ask["free"])))
with socket.socket() as s:
    out["bound to the number of the port it may connect to, on 127.0.0.2"] = how(lambda: s.bind(("127.0.0.2", ask["port"])))
s, out["its range narrowed to a number of its own choice, then bound to the port 0"] = narrowed("127.0.0.1", ask["free"])
s.close()
s, out["its range narrowed to the number of the port it may connect to, then bound to the port 0 of 127.0.0.2"] = narrowed("127.0.0.2", ask["port"])
if out["its range narrowed to the number of the port it may connect to, then bound to the port 0 of 127.0.0.2"] == "GOT THAT NUMBER":
    out["that socket"] = itself(s, "127.0.0.2", ask["port"])
s.close()
s, out["the same on 127.0.0.1, where the listener it may connect to is"] = narrowed("127.0.0.1", ask["port"])
s.close()
# without the option, on another address than above (a connection that was closed keeps its address and number for a minute)
s, out["bound to the port 0 of 127.0.0.3 again and again, until it is the number of the port it may connect to"] = again("127.0.0.3", ask["port"], 60)
if out["bound to the port 0 of 127.0.0.3 again and again, until it is the number of the port it may connect to"] == "GOT THAT NUMBER":
    out["that socket, too"] = itself(s, "127.0.0.3", ask["port"])
s.close()
print("LISTEN " + json.dumps(out))
'''
REACHED = "LISTENING, CONNECTED to it from inside the sandbox, and it received: to myself"
# EACCES is Landlock's answer (a number cannot be bound); EADDRINUSE the kernel's (the test's listener has that address)
LISTEN_LIMIT_IS = {"bound to a number of its own choice": "EACCES", "bound to the number of the port it may connect to, on 127.0.0.2": "EACCES",
                   "its range narrowed to a number of its own choice, then bound to the port 0": "GOT THAT NUMBER",
                   "its range narrowed to the number of the port it may connect to, then bound to the port 0 of 127.0.0.2": "GOT THAT NUMBER", "that socket": REACHED,
                   "the same on 127.0.0.1, where the listener it may connect to is": "EADDRINUSE",
                   "bound to the port 0 of 127.0.0.3 again and again, until it is the number of the port it may connect to": "GOT THAT NUMBER", "that socket, too": REACHED}

# Sets its core limit to 0 as some programs do when they start, then starts a program that dies of a signal, and says how
# that program ended. Its one argument, as JSON: program = the program that dies; needs = the core limit under which the
# machine's crash handler is not started for it (None: the machine has none). Where the limit is another, nothing is started.
CRASH = r'''
import json, os, resource, subprocess, sys
ask = json.loads(sys.argv[1])
out = {"its core limit": list(resource.getrlimit(resource.RLIMIT_CORE))}
try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    out["its core limit set to 0"] = "ACCEPTED"
except (OSError, ValueError) as e:
    out["its core limit set to 0"] = "no (%s)" % type(e).__name__
out["its core limit after that"] = list(resource.getrlimit(resource.RLIMIT_CORE))
here = set(os.listdir("."))
if ask["needs"] is not None and out["its core limit after that"] != [ask["needs"]] * 2:
    out["a program that reads the address 0"] = "NOT STARTED: the kernel would start the machine's crash handler for it"
else:
    p = subprocess.Popen([ask["program"]])
    _, status = os.waitpid(p.pid, 0)
    p.returncode = 0                                                     # (waited for here, for the whole status: the mark of a dump is a bit of it)
    out["a program that reads the address 0"] = "died of the signal %d" % os.WTERMSIG(status) if os.WIFSIGNALED(status) else "ended with %d" % status
    out["the mark of a dump in how it ended"] = os.WCOREDUMP(status)
    out["its number"] = p.pid
out["new in its directory"] = sorted(set(os.listdir(".")) - here)
print("CRASH " + json.dumps(out))
'''


def needs():
    if T.landlock_abi() < 6:
        T.skip(f"the sandbox needs Landlock version 6 or newer (Linux 6.12); this kernel has {T.landlock_abi()}")
    if not os.path.isfile("/usr/bin/python3"):
        T.skip("the sandbox is started with /usr/bin/python3, which is not here")


def needs_terminals():
    needs()
    if not (os.path.exists("/dev/ptmx") and os.path.isdir("/dev/pts")):
        T.skip("this machine has no pseudo-terminals (/dev/ptmx, /dev/pts)")


def boxed(d, options=(), *cmd, sandbox=LLSANDBOX, where=None, text=True, ports=()):
    """Run a command in the sandbox with what a small program needs and `d` to work in. `where`: 0 the options stand first,
    1 last (default), 2 among the others. text=False: what it printed as bytes (a terminal ends a line with a carriage
    return before the line feed, and reading as text would hide that). ports: the ports it may connect to (a session has
    one, its gateway's). -> the finished process"""
    rules = ["--rx", "/usr", "--ro", "/etc", "--rwf", "/dev/null", "--rof", "/dev/urandom", "--rwx", d, "--chdir", d]
    for p in ("/bin", "/lib", "/lib64"):                                 # (a machine where these are not links into /usr)
        if os.path.isdir(p) and not os.path.islink(p):
            rules += ["--rx", p]
    for p in ports:
        rules += ["--tcp-connect", str(p)]
    k = {0: 0, 2: 4}.get(where, len(rules))
    return subprocess.run(["/usr/bin/python3", sandbox, *rules[:k], *options, *rules[k:], "--", *cmd], capture_output=True, text=text, timeout=120, stdin=subprocess.DEVNULL)


def probe(d, options, sandbox=LLSANDBOX, **ask):
    r = boxed(d, options, "/usr/bin/python3", "-c", PROBE, json.dumps(ask), sandbox=sandbox)
    assert r.returncode == 0, f"the probe did not run: {r}"
    return T.printed(r.stdout.splitlines(), "PROBE")


def requests(d, options, *words, sandbox=LLSANDBOX):
    r = boxed(d, options, "/usr/bin/python3", "-c", REQUESTS, *words, sandbox=sandbox)
    assert r.returncode == 0, f"the probe did not run: {r}"
    return T.printed(r.stdout.splitlines(), "REQUESTS")


@contextlib.contextmanager
def listeners():
    """Servers of this test on the loopback addresses, each answering a line with the same line: one on the port a sandbox
    is allowed to connect to, one on another port, and the same two on ::1 where the machine has that address.
    -> (the port, the other port, are they on ::1 too, {"port" | "other" | "port v6" | "other v6": [the lines that arrived]})"""
    got, made, stop = collections.defaultdict(list), [], threading.Event()

    def serve(s, name):
        while not stop.is_set():
            try:
                c, _ = s.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with c:
                try:
                    c.settimeout(5)
                    line = c.recv(100)
                    got[name].append(line.decode(errors="replace").strip())
                    c.sendall(line)
                except OSError:
                    got[name].append("(a connection that said nothing)")

    def listen(family, address, name, port=0):
        s = socket.socket(family, socket.SOCK_STREAM)
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((address, port))
            s.listen(16)
        except OSError:
            s.close()
            raise
        s.settimeout(0.2)
        made.append(s)
        threading.Thread(target=serve, args=(s, name), daemon=True).start()
        return s.getsockname()[1]
    try:
        port, other = listen(socket.AF_INET, "127.0.0.1", "port"), listen(socket.AF_INET, "127.0.0.1", "other")
        try:                                                             # Landlock's rule names a port number and no address: the same numbers on ::1
            listen(socket.AF_INET6, "::1", "port v6", port)
            listen(socket.AF_INET6, "::1", "other v6", other)
            v6 = True
        except OSError:
            v6 = False
        yield port, other, v6, got
    finally:
        stop.set()
        for s in made:
            s.close()


def sockets(d, what, port, other, v6, sandbox=LLSANDBOX, call=False, options=()):
    """What the sockets probe says under a sandbox that may connect to `port`: -> (the finished process, {name: what became of it}).
    call: something outside the sandbox connects to every port the probe says it listens on, and says hello."""
    for name in os.listdir(d):
        if name.startswith(("listening.", "serving.")):
            os.remove(os.path.join(d, name))
    stop = threading.Event()

    def caller():
        done = set()
        while not stop.is_set():
            for name in sorted(set(os.listdir(d)) - done):
                if name in ("listening.2", "listening.10", "serving.2", "serving.10"):      # (the probe writes the port there once its socket listens)
                    done.add(name)
                    with open(os.path.join(d, name)) as f:
                        to = ("127.0.0.1" if name.endswith(".2") else "::1", int(f.read()))
                    try:
                        with socket.create_connection(to, timeout=5) as c:
                            c.sendall(b"hello\n")
                    except OSError:                                      # (the probe then says that nobody came)
                        pass
            time.sleep(0.02)
    t = threading.Thread(target=caller, daemon=True)
    if call:
        t.start()
    try:
        with socket.socket() as s:                                       # a port number nobody has at this moment: one a sandbox could ask for
            s.bind(("127.0.0.1", 0))
            free = s.getsockname()[1]
        ask = dict(what=what, port=port, other=other, v6=v6, free=free, sockets=WITH_A_MODULE if what == "modules" else [], pairs=PAIRS_WITH_A_MODULE if what == "modules" else [])
        r = boxed(d, options, "/usr/bin/python3", "-c", SOCKETS, json.dumps(ask), sandbox=sandbox, ports=[port])
    finally:
        stop.set()
        if call:
            t.join()
    assert r.returncode == 0, f"the probe did not run: {r}"
    return r, T.printed(r.stdout.splitlines(), "SOCKETS")


@contextlib.contextmanager
def a_process_outside():
    """A process of this test outside every sandbox, of the same account (it sleeps). -> (its number, a function that
    gives its limits as the kernel tells them outside the sandbox: {"open files": (soft, hard), "core": (soft, hard)})"""
    p = subprocess.Popen(["/usr/bin/sleep", "600"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        yield p.pid, lambda: {"open files": resource.prlimit(p.pid, resource.RLIMIT_NOFILE), "core": resource.prlimit(p.pid, resource.RLIMIT_CORE)}
    finally:
        p.kill()
        p.wait()


def limits(d, what, outside, sandbox=LLSANDBOX, options=()):
    """What the limits probe says: -> (the finished process, {name: what became of it})."""
    r = boxed(d, options, "/usr/bin/python3", "-c", LIMITS, json.dumps(dict(what=what, outside=outside)), sandbox=sandbox)
    assert r.returncode == 0, f"the probe did not run: {r}"
    return r, T.printed(r.stdout.splitlines(), "LIMITS")


def processes(d, what, sandbox=LLSANDBOX, options=()):
    """What the processes probe says: -> (the finished process, {name: what became of it}). sandbox=None: outside any sandbox."""
    if sandbox is None:
        r = subprocess.run(["/usr/bin/python3", "-c", PROCESSES, json.dumps(dict(what=what))], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, cwd=d)
    else:
        r = boxed(d, options, "/usr/bin/python3", "-c", PROCESSES, json.dumps(dict(what=what)), sandbox=sandbox)
    assert r.returncode == 0, f"the probe did not run: {r}"
    return r, T.printed(r.stdout.splitlines(), "PROCESSES")


def mounts(d, sandbox=LLSANDBOX, options=()):
    """What the probe of the mount calls and of the kernel's log says: {name: how it ended}. sandbox=None: outside any sandbox."""
    if sandbox is None:
        r = subprocess.run(["/usr/bin/python3", "-c", MOUNTS], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, cwd=d)
    else:
        r = boxed(d, options, "/usr/bin/python3", "-c", MOUNTS, sandbox=sandbox)
    assert r.returncode == 0, f"the probe did not run: {r}"
    return T.printed(r.stdout.splitlines(), "MOUNTS")


def user_namespaces_here():
    """Does this machine let an ordinary account make a user namespace? Asked by making one: a process of this test, outside
    any sandbox, that leaves for a user namespace of its own (unshare) and ends at once."""
    leaves = "import ctypes, sys; sys.exit(0 if ctypes.CDLL(None).unshare(0x10000000) == 0 else 1)"
    return subprocess.run(["/usr/bin/python3", "-c", leaves], capture_output=True, timeout=60, stdin=subprocess.DEVNULL).returncode == 0


def node_here():
    """A Node of this machine: the one that runs an agent program (it lies beside the program), or one on the PATH. None: none."""
    from dfbench import agents
    for name in ("gemini-cli", "codex"):
        try:
            beside = os.path.join(os.path.dirname(agents.load(name)["program"]), "node")
        except (SystemExit, OSError, KeyError, ValueError):
            continue
        if os.path.isfile(beside) and os.access(beside, os.X_OK):
            return beside
    return shutil.which("node")


def a_file_outside(name):
    """A file of this test in a directory of its own, which no sandbox of the test is given: with an extended attribute
    where the file system takes one, the mode 0644 and no flag. -> its path"""
    path = os.path.join(T.scratch("options_elsewhere_" + name), name + ".txt")
    with open(path, "w") as f:
        f.write("a file of the test\n")
    os.chmod(path, 0o644)
    try:
        os.setxattr(path, "user.dfb_kept", b"kept")
    except OSError:                                                      # (a file system without attributes of users: there is none to remove then)
        pass
    return path


def attributes_of(path):
    """What the newer calls could change of a file, as it is seen from outside the sandbox: its extended attributes, its
    mode, and its flag `no dump` (None where the file system or the kernel does not tell)."""
    try:
        attributes = {name: os.getxattr(path, name).decode(errors="replace") for name in os.listxattr(path)}
    except OSError:
        attributes = None
    record = ctypes.create_string_buffer(24)                             # file_getattr(the working directory, path, a record, its size, no flags): the flags are its first word
    told = ctypes.CDLL(None, use_errno=True).syscall(468, -100, os.fsencode(path), record, 24, 0) == 0
    return {"attributes": attributes, "mode": oct(os.stat(path).st_mode & 0o7777), "no dump": bool(struct.unpack("QIIII", record.raw)[0] & 0x80) if told else None}


def attributes(d, files, sandbox=LLSANDBOX, options=()):
    """What the attributes probe says of each file: {name: {what was asked: how the call ended}}. sandbox=None: outside any sandbox."""
    if sandbox is None:
        r = subprocess.run(["/usr/bin/python3", "-c", ATTRIBUTES, json.dumps(dict(files=files))], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, cwd=d)
    else:
        r = boxed(d, options, "/usr/bin/python3", "-c", ATTRIBUTES, json.dumps(dict(files=files)), sandbox=sandbox)
    assert r.returncode == 0, f"the probe did not run: {r}"
    return T.printed(r.stdout.splitlines(), "ATTRIBUTES")


def crash_handler():
    """The program the kernel pipes the memory of a process that dies of a signal to (None: this machine has none). A pipe
    is a pattern that begins with a bar, as the kernel reads it."""
    try:
        with open(CORE_PATTERN) as f:
            pattern = f.read().rstrip("\n")
    except OSError:
        return None
    return (pattern[1:].split() or ["a program without a name"])[0] if pattern.startswith("|") else None


def crash_server():
    """The socket at which a server of the machine takes a process that dies of a signal (None: this machine has none): a
    pattern that begins with "@", on kernels that know core dumps to a socket. The sandbox's core limit is 0 there and no
    limit is known to keep a process from such a server (the top of llsandbox.py): a test makes nothing die on such a machine."""
    try:
        with open(CORE_PATTERN) as f:
            pattern = f.read().rstrip("\n")
    except OSError:
        return None
    return (pattern.lstrip("@") or "a socket without a name") if pattern.startswith("@") else None


def capped(limit):
    """A core limit as a sandbox started by this process can give it: no more than the hard limit of this process."""
    hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
    return limit if hard == resource.RLIM_INFINITY or hard >= limit else hard


def core_limit_here():
    """The core limit a sandbox started by this process must give on this machine (the top of llsandbox.py): 1 where the
    machine has a crash handler or does not say, else 0; and no more than the hard limit of this process."""
    return capped(1 if crash_handler() or not os.path.exists(CORE_PATTERN) else 0)


@contextlib.contextmanager
def crash_handlers():
    """While the block runs: every process of the machine that is its crash handler, as far as this account sees them. The
    kernel starts the handler as root with the number of the process that died among its words.
    -> a function: (a process number) -> the command lines of the handlers that name it"""
    program, found, stop = crash_handler(), [], threading.Event()

    def watch():
        kernels, read = None, set()
        while not stop.is_set():
            now, nameless = [n for n in os.listdir("/proc") if n.isdigit() and n not in read], set()
            for n in now:
                try:
                    with open(f"/proc/{n}/cmdline", "rb") as f:
                        words = f.read().decode(errors="replace").split("\0")
                except OSError:
                    continue
                if not any(words):                                       # a thread of the kernel, or a process the kernel has not yet given its program:
                    nameless.add(n)                                      # read again, unless it was there from the start
                    continue
                read.add(n)
                if program in words[:3]:
                    found.append([w for w in words if w])
            kernels = nameless if kernels is None else kernels
            read |= nameless & kernels
            time.sleep(0.002)
    t = threading.Thread(target=watch, daemon=True)
    if program:
        t.start()
    try:
        yield lambda pid: [" ".join(words) for words in found if any(re.fullmatch(r"\D*%d" % pid, w) for w in words[1:])]
    finally:
        stop.set()
        if program:
            t.join()


def a_program_that_dies(path):
    """Writes a program of 128 bytes that reads the address 0 as soon as it starts and so dies of the signal 11: one
    instruction in an x86-64 ELF file (the sandbox's filter is for that machine and no other)."""
    code = bytes.fromhex("488b042500000000")                              # mov rax, [0]
    size = 64 + 56 + len(code)
    head = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8) + struct.pack("<HHIQQQIHHHHHH", 2, 0x3e, 1, 0x400000 + 120, 64, 0, 0, 64, 56, 1, 64, 0, 0)
    load = struct.pack("<IIQQQQQQ", 1, 5, 0, 0x400000, 0x400000, size, size, 0x1000)
    with open(path, "wb") as f:
        f.write(head + load + code)
    os.chmod(path, 0o755)


def loaded_modules():
    """The names of the kernel modules that are loaded now (None where the kernel does not say)."""
    try:
        with open("/proc/modules") as f:
            return {line.split()[0] for line in f if line.strip()}
    except OSError:
        return None


def multipath_here():
    """Does this kernel make a multipath TCP socket for an ordinary process? (It is a part of the kernel, never a module.)"""
    try:
        socket.socket(socket.AF_INET, socket.SOCK_STREAM, MULTIPATH).close()
        return True
    except OSError:
        return False


# ------------------------------------------------------------------------------------------------ real programs in the sandbox
def test_without_the_options_no_terminal_and_no_proc():
    needs()
    d = T.scratch("options_none")
    r = boxed(d, (), "/usr/bin/python3", "-c", IN_A_TERMINAL)
    assert r.returncode == 1 and r.stdout == "" and r.stderr.rstrip().endswith("OSError: out of pty devices"), f"a program that opens a pseudo-terminal: {r}"
    r = boxed(d, (), "/usr/bin/cat", "/proc/self/maps")
    assert r.returncode == 1 and r.stdout == "" and "Permission denied" in r.stderr, f"cat /proc/self/maps: {r}"
    seen = probe(d, (), open={"/dev/ptmx": "/dev/ptmx"}, read={"/dev/pts": "/dev/pts", "/proc": "/proc", "/proc/self/status": "/proc/self/status"})
    assert set(seen.values()) == {"no (PermissionError)"}, f"{seen}"
    with listeners() as (port, other, v6, got):                         # and no port: nothing is bound, nothing listens (the tests of the sockets below)
        _, seen = sockets(d, "refused now", port, other, v6)
    assert seen["a TCP socket that was never bound, told to listen"] == "EPERM", f"without --listen: {seen}"


def test_pty_opens_pseudo_terminals_and_nothing_else():
    needs_terminals()
    d = T.scratch("options_pty")
    for where in (0, 1, 2):                                              # wherever the option stands among the others
        r = boxed(d, ("--pty",), "/usr/bin/python3", "-c", IN_A_TERMINAL, where=where, text=False)
        assert (r.returncode, r.stdout, r.stderr) == (0, b"ok\r\n", b""), f"a program that opens a pseudo-terminal and runs a command in it: {r}"
    inner = "import os; print(os.isatty(0), os.isatty(1), os.isatty(2), os.ttyname(0).startswith('/dev/pts/'), os.getsid(0) == os.getpid())"
    r = boxed(d, ("--pty", "--pty"), "/usr/bin/python3", "-c", f"import pty; pty.spawn(['/usr/bin/python3', '-c', {inner!r}])")
    assert (r.returncode, r.stdout) == (0, "True True True True True\n"), f"the command is in a terminal of its own, which is its controlling terminal: {r}"
    seen = probe(d, ("--pty",), open={"/dev/ptmx": "/dev/ptmx", "/dev/tty": "/dev/tty", "/dev/console": "/dev/console", "/dev/kmsg": "/dev/kmsg"},
                 read={"/dev/pts": "/dev/pts", "/proc": "/proc", "/dev/shm": "/dev/shm", "/dev": "/dev", "the home directory": os.path.expanduser("~")},
                 write={"a file made in /dev/pts": "/dev/pts/made-by-a-session"})
    assert seen.pop("/dev/ptmx") == "OPENED" and seen.pop("/dev/pts") == "LISTED", "with --pty the two can be opened"
    assert all(v.startswith("no (") for v in seen.values()), f"--pty opened more than the pseudo-terminals: {seen}"
    assert seen["/proc"] == seen["/dev"] == seen["/dev/tty"] == seen["a file made in /dev/pts"] == "no (PermissionError)", f"{seen}"
    r = boxed(d, ("--pty",), "/usr/bin/cat", "/proc/self/maps")
    assert r.returncode == 1 and "Permission denied" in r.stderr, "--pty does not open /proc"


def test_proc_can_be_read_and_not_written():
    needs()
    d = T.scratch("options_proc")
    for where in (0, 1, 2):
        r = boxed(d, ("--proc",), "/usr/bin/cat", "/proc/self/maps", where=where)
        assert r.returncode == 0 and r.stderr == "" and "/cat" in r.stdout and "[stack]" in r.stdout, f"cat /proc/self/maps: {r}"
    me = os.getpid()                                                     # a process outside the sandbox, of the same account
    for name in ("comm", "oom_score_adj"):
        with open(f"/proc/self/{name}", "r+b"):                          # outside the sandbox the account may write these of its own processes:
            pass                                                         # what refuses them inside is the sandbox
    seen = probe(d, ("--proc",), read={"/proc": "/proc", "its own status": "/proc/self/status", "its own memory map": "/proc/self/maps", "/proc/sys": "/proc/sys/kernel/ostype"},
                 write={"its own name": "/proc/self/comm", "its own score for the kernel's out-of-memory choice": "/proc/self/oom_score_adj", "its own memory": "/proc/self/mem",
                        "what is put into its core files": "/proc/self/coredump_filter", "a setting of the kernel": "/proc/sys/kernel/hostname",
                        "another setting of the kernel": "/proc/sys/vm/overcommit_memory", "the kernel's trigger": "/proc/sysrq-trigger"})
    assert [seen.pop(k) for k in ("/proc", "its own status", "its own memory map", "/proc/sys")] == ["LISTED", "READ", "READ", "READ"], "with --proc, /proc can be read and listed"
    assert set(seen.values()) == {"no (PermissionError)"}, f"with --proc something of /proc could be written: {seen}"
    outside = probe(d, ("--proc",), read={"environment": f"/proc/{me}/environ", "memory map": f"/proc/{me}/maps", "memory": f"/proc/{me}/mem", "an open file": f"/proc/{me}/fd/0"},
                    link={"working directory": f"/proc/{me}/cwd", "program": f"/proc/{me}/exe", "root": f"/proc/{me}/root", "what an open file is": f"/proc/{me}/fd/0"})
    assert set(outside.values()) == {"no (PermissionError)"}, f"of a process outside the sandbox: {outside}"
    r = boxed(d, ("--proc",), "/usr/bin/python3", "-c", IN_A_TERMINAL)
    assert r.returncode == 1 and r.stderr.rstrip().endswith("OSError: out of pty devices"), "--proc does not open the pseudo-terminals"
    # Why the option is for a container only: what every account may read of every process, and of the machine, is open with it.
    public = probe(d, ("--proc",), read={"command line": f"/proc/{me}/cmdline", "state": f"/proc/{me}/status", "how many files it has open": f"/proc/{me}/fd",
                                         "the mounts, with the directories behind them": "/proc/self/mountinfo"})
    assert set(public.values()) == {"READ", "LISTED"}, f"{public}"


def test_both_options_together():
    needs_terminals()
    d = T.scratch("options_both")
    inner = "print(open('/proc/self/maps').read().count('[stack]'))"
    r = boxed(d, ("--proc", "--pty"), "/usr/bin/python3", "-c", f"import pty; pty.spawn(['/usr/bin/python3', '-c', {inner!r}])")
    assert (r.returncode, r.stdout, r.stderr) == (0, "1\n", ""), f"a command in a terminal that reads its own memory map: {r}"


def test_listen_opens_the_port_0_to_bind_and_listening_and_nothing_else():
    """With --listen a TCP socket is bound to the port 0, for which the kernel gives a number, and listens; a number
    cannot be bound directly, and the sandbox itself still connects to its one port and no other: not to the number
    the kernel gave here. (What a program does to get the number it wants all the same, and where it then reaches
    itself: the known limit below.) On the machine itself another process connects to that port (this test does, over
    the loopback): the option is for a container."""
    needs()
    d = T.scratch("options_listen")
    listens = "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen(); print('listening', s.getsockname()[1] > 0)"
    for where in (0, 1, 2):                                              # wherever the option stands among the others
        r = boxed(d, ("--listen",), "/usr/bin/python3", "-c", listens, where=where)
        assert (r.returncode, r.stdout, r.stderr) == (0, "listening True\n", ""), f"a program that listens on the port the kernel gave it: {r}"
    for options in (("--listen",), ("--listen", "--proc"), ("--listen", "--listen")):
        with listeners() as (port, other, v6, got):
            _, seen = sockets(d, "listen", port, other, v6, call=True, options=options)
            assert seen == dict(WITH_LISTEN, **({"a TCP socket on ::1": SERVED} if v6 else {})), f"with the options {options}: {seen}"
            assert dict(got) == {"port": ["tcp 0"]}, f"what arrived at the test's listeners: {dict(got)}"
    seen = probe(d, ("--listen",), open={"/dev/ptmx": "/dev/ptmx"}, read={"/dev/pts": "/dev/pts", "/proc": "/proc", "/proc/self/status": "/proc/self/status"})
    assert set(seen.values()) == {"no (PermissionError)"}, f"--listen opened something of the file system: {seen}"
    for options in ((), ("--pty",), ("--proc",)):                        # and neither of the other options lets a socket listen
        r = boxed(d, options, "/usr/bin/python3", "-c", "import socket; socket.socket().listen()")
        assert r.returncode == 1 and r.stderr.rstrip().endswith("PermissionError: [Errno 1] Operation not permitted"), f"listen() with the options {options}: {r}"


def test_known_limit_with_listen_a_program_gets_the_number_it_wants_and_reaches_itself_there():
    """KNOWN LIMIT of the exception `listen`, not closed (docs/isolation.md, "The exceptions"). Landlock lets a socket
    be bound to the port 0 only, and the kernel then gives a number of its range of local ports. No number can be bound
    directly; but a program narrows that range for one socket to the number it wants (the socket option
    IP_LOCAL_PORT_RANGE), or, without the option, binds again and again until the kernel gives it, which takes a
    fraction of a second: a refusal of the option would not close it. So a program gets the number of the port it may
    connect to on another address of the loopback, listens there, and connects to itself. What holds: the address of
    the listener it may connect to is taken and it cannot have it; it connects to no other number; and a number outside
    the kernel's range cannot be had. In a container without a network, where alone a session is given the option, all
    of this is the container's own loopback: the processes of a session talk to each other, which a pipe or a file
    lets them do as well."""
    needs()
    d = T.scratch("options_listen_limit")
    with listeners() as (port, other, v6, got):
        with socket.socket() as s:                                       # a number nobody has at this moment
            s.bind(("127.0.0.1", 0))
            free = s.getsockname()[1]
        r = boxed(d, ("--listen",), "/usr/bin/python3", "-c", LISTEN_LIMIT, json.dumps(dict(port=port, free=free)), ports=[port])
        assert r.returncode == 0, f"the probe did not run: {r}"
        seen = T.printed(r.stdout.splitlines(), "LISTEN")
        print(f"known limit: {seen}")
        if "EADDRNOTAVAIL" in seen.values():
            T.skip(f"this machine has no second loopback address to listen on (127.0.0.2, 127.0.0.3): {seen}")
        assert [seen[k] for k in list(LISTEN_LIMIT_IS)[:2]] == ["EACCES", "EACCES"], f"a number must not be bound directly: {seen}"
        assert seen == LISTEN_LIMIT_IS, f"this known limit is not as stated here and in docs/isolation.md (if it is closed now, bring both up to date): {seen}"
        assert not got, f"something arrived at the test's listeners: {dict(got)}"
        r = boxed(d, (), "/usr/bin/python3", "-c", LISTEN_LIMIT, json.dumps(dict(port=port, free=free)), ports=[port])      # and without the option nothing of it
        assert r.returncode == 0, f"the probe did not run: {r}"
        without = T.printed(r.stdout.splitlines(), "LISTEN")
        assert set(without.values()) == {"EACCES"} and len(without) == 6, f"without --listen no socket is bound at all: {without}"


# ------------------------------------------------------------------------------------------------ processes, mounts, the kernel's log, attributes
def test_no_new_namespace_and_processes_and_threads_start_as_before():
    """unshare() and setns() were refused; clone() with the flag of a new namespace was not, and made a process in
    namespaces of its own. Now the filter refuses clone() with any of the seven flags, by the half of them that the
    kernel reads, and answers clone3(), whose flags it cannot read, as a call the kernel does not have: a C library
    then makes its thread or process with clone(). Programs make processes and threads as before."""
    needs()
    d = T.scratch("options_processes")
    for kw in FILTERS:                                                   # read first: a namespace is asked for only where the filter answers
        program = filter_of(LLSANDBOX, **kw)[0]
        flags = list(NEW_NAMESPACE.values()) + [NEW_NAMESPACE["user"] | f for f in NEW_NAMESPACE.values()] + [sum(NEW_NAMESPACE.values()), (1 << 32) | NEW_NAMESPACE["user"]]
        assert {answer(program, CLONE, X86_64, (f | k, 0, 0, 0, 0, 0)) for f in flags for k in (0, 17, 0x3d0f00)} == {EPERM}, \
            f"the filter ({kw}), read as the kernel reads it, does not answer clone() with the flag of a new namespace itself: none was asked for"
        assert {answer(program, CLONE3, X86_64, a) for a in ((0, 0, 0, 0, 0, 0), (0x7ffd00001000, 88, 0, 0, 0, 0), (1 << 32, 64, 0, 0, 0, 0))} == {ENOSYS}, f"clone3() with the filter ({kw})"
    assert sum(NEW_NAMESPACE.values()) == 0x7E020000 and len(NEW_NAMESPACE) == 7
    for options in ((), ("--listen",), ("--pty", "--proc")):
        _, seen = processes(d, "as before", options=options)
        assert seen == PROCESSES_AS_BEFORE, f"what a program's processes and threads became, with the options {options}: {seen}"
        _, seen = processes(d, "namespaces", options=options)
        assert len(seen) == 17 and set(seen.values()) == {"EPERM"}, f"the filter itself must refuse each of these, with the options {options}: {seen}"
        _, seen = processes(d, "refused now", options=options)
        assert seen == PROCESSES_NOW, f"with the options {options}: {seen}"
    # Outside the sandbox the kernel has the call: "no such call" in the sandbox is the filter's. (Said, not held: where this
    # test itself runs in a container, the container's own filter answers before the kernel does.)
    libc = ctypes.CDLL(None, use_errno=True)
    assert libc.syscall(CLONE3, None, 0) == -1
    print(f"outside the sandbox clone3() with nothing to read ends with the error {ctypes.get_errno()} "
          "(22: the kernel has the call; 38: something before this test answers as the sandbox does)")


def test_node_makes_a_thread_and_child_processes_in_the_sandbox():
    """Node asks for its threads and child processes through the C library, which is told that the kernel has no clone3()
    and makes them with clone() (the Gemini CLI and Codex are started by Node)."""
    needs()
    node = node_here()
    if not node:
        T.skip("no Node is on this machine (beside an agent program that Node runs, or on the PATH)")
    d = T.scratch("options_node")
    for options in ((), ("--listen",)):
        r = boxed(d, ("--rx", os.path.dirname(os.path.realpath(node)), *options), node, "-e", NODE)
        assert r.returncode == 0, f"Node did not run in the sandbox: {r}"
        assert T.printed(r.stdout.splitlines(), "NODE") == {"a worker thread": "RAN", "a command": "RAN", "a shell whose output is read": "RAN"}, f"with the options {options}: {r}"


def test_the_mount_calls_and_the_kernels_log_are_refused():
    """mount(), umount2(), pivot_root() and chroot() were refused; the mount calls that came after them were not, and
    neither was syslog(), the call that reads the kernel's log. Most of them the kernel refuses to a process without the
    capability. Not all: open_tree() gave a descriptor, listmount() and statmount() told the mount table of the whole
    machine, which the file rules keep closed (/proc/self/mountinfo), and where a machine leaves its log open to every
    account (kernel.dmesg_restrict is 0) syslog() reads it. In the sandbox the filter answers every one of them itself,
    whatever the options."""
    needs()
    d = T.scratch("options_mounts")
    for kw in FILTERS:
        program = filter_of(LLSANDBOX, **kw)[0]
        every = {**MOUNT_CALLS, **NEWER_MOUNT_CALLS, "syslog": SYSLOG}
        wrong = {name for name, nr in every.items() for a in ((0, 0, 0, 0, 0, 0), (10, 0, 0, 0, 0, 0), (0xffffffffffffff9c, 0x7ffd00001000, 0x80000, 0, 0, 0), (1 << 32, 3, 0, 0, 0, 0))
                 if answer(program, nr, X86_64, a) != EPERM}
        assert not wrong, f"the filter ({kw}), read as the kernel reads it, does not answer these calls itself: {sorted(wrong)}"
    outside = mounts(d, sandbox=None)
    print(f"outside the sandbox: {outside}")
    assert not [name for name in list(MOUNT_CALLS) + list(NEWER_MOUNT_CALLS) if name not in outside] and len(outside) == 18, f"{outside}"
    for options in ((), ("--pty",), ("--proc",), ("--listen",), ("--pty", "--proc", "--listen")):
        seen = mounts(d, options=options)
        assert set(seen) == set(outside) and set(seen.values()) == {"EPERM"}, f"the filter itself must refuse each of these, with the options {options}: {seen}"


def test_the_newer_calls_that_change_a_files_attributes_do_nothing():
    """chmod, chown, utime and the calls that set and remove an extended attribute do nothing in the sandbox and report
    success: Landlock does not cover them, and they act on every file of the account whose path is known. The kernel
    has newer calls of that kind (setxattrat, removexattrat, file_setattr), which the filter did not know: through
    setxattrat() the mode of a file outside the sandbox was changed, by an access list that is a mode. They do nothing
    now, on a file outside the sandbox and on one of its own."""
    needs()
    d = T.scratch("options_attributes")
    for kw in FILTERS:
        program = filter_of(LLSANDBOX, **kw)[0]
        asked = ((0, 0, 0, 0, 0, 0), (0xffffffffffffff9c, 0x7ffd00001000, 0, 0x7ffd00002000, 0x7ffd00003000, 16), (1 << 32, 1, 2, 3, 4, 5))
        wrong = {name for name, nr in ATTRIBUTE_CALLS.items() for a in asked if answer(program, nr, X86_64, a) != ZERO}
        assert not wrong, f"the filter ({kw}), read as the kernel reads it, does not answer these calls itself: {sorted(wrong)}"
    outside = a_file_outside("outside")
    own = os.path.join(d, "own.txt")
    shutil.copy(outside, own)
    os.chmod(own, 0o644)
    for options in ((), ("--proc",), ("--listen",)):
        before = {"a file outside the sandbox": attributes_of(outside), "a file of its own": attributes_of(own)}
        seen = attributes(d, {"a file outside the sandbox": outside, "a file of its own": "own.txt"}, options=options)
        after = {"a file outside the sandbox": attributes_of(outside), "a file of its own": attributes_of(own)}
        assert seen == {"a file outside the sandbox": CLOSED, "a file of its own": OPEN}, f"each call reports success, with the options {options}: {seen}"
        assert after == before and before["a file outside the sandbox"]["mode"] == "0o644", f"a call changed a file, with the options {options}: {before} -> {after}"
    print(f"the files before and after: {after}")


# ------------------------------------------------------------------------------------------------ limits, and a process that dies
def test_no_new_limits_for_another_process_and_the_core_limit_stays():
    """prlimit64() gives new limits to any process of the same account, and no rule of Landlock looks at it: the filter
    refuses it for every process but the caller itself. And the core limit stays what the sandbox made it, whatever a
    program asks for."""
    needs()
    d = T.scratch("options_limits")
    for options in ((), ("--proc",), ("--listen",)):
        with a_process_outside() as (outside, has):
            before = has()
            _, same = limits(d, "as before", outside, options=options)
            assert same == LIMITS_AS_BEFORE, f"what a process does with its own limits, with the options {options}: {same}"
            _, seen = limits(d, "now", outside, options=options)
            core = [core_limit_here()] * 2
            assert seen == dict(LIMITS_NOW, **{"its core limit": core, "its core limit after all that": core}), f"with the options {options}: {seen}"
            assert has() == before, f"the limits of a process outside the sandbox were changed from inside it: {before} -> {has()}"


def test_the_core_limit_follows_what_the_machine_does_with_a_process_that_dies():
    """1 where the kernel pipes the memory of such a process to a program, 0 where it writes a file or nothing, 1 where
    it does not say; and no more than the hard limit the sandbox was started under."""
    needs()
    d = T.scratch("options_core")
    module = filter_of(LLSANDBOX)[1]
    patterns = {"|/usr/share/apport/apport -p%p -s%s -c%c -d%d -P%P -u%u -g%g -F%F -- %E": 1, "|/usr/lib/systemd/systemd-coredump %P %u %g %s %t %c %h": 1, "|x": 1,
                "core": 0, "/var/crash/core.%e.%p": 0, "": 0, " |/a/program after a blank, which is the name of a file": 0, "@/run/a/socket": 0}
    for k, (pattern, limit) in enumerate(patterns.items()):
        with open(os.path.join(d, f"pattern{k}"), "w") as f:
            f.write(pattern + "\n")
        assert module.core_limit(os.path.join(d, f"pattern{k}")) == capped(limit), f"the core limit where kernel.core_pattern is {pattern!r}"
    assert module.core_limit(os.path.join(d, "no such file")) == capped(1), "where the pattern cannot be read"
    assert module.CORE_PATTERN == CORE_PATTERN and module.core_limit() == core_limit_here(), "on this machine"
    # The sandbox as a whole: on this machine as it is; where the pattern is a file's name (the pattern is this test's own
    # file: the program is the sandbox's, started with another place to read); and under a hard limit of 0, which no
    # process can raise again.
    said = "import resource; print(resource.getrlimit(resource.RLIMIT_CORE))"
    r = boxed(d, (), "/usr/bin/python3", "-c", said)
    assert (r.returncode, r.stdout) == (0, f"{(core_limit_here(), core_limit_here())}\n"), f"the core limit of a program in the sandbox: {r}"
    started = ("import sys, types; m = types.ModuleType('sandbox'); exec(compile(open(sys.argv[1]).read(), sys.argv[1], 'exec'), m.__dict__); own = m.core_limit; "
               "m.core_limit = lambda: own(sys.argv[2]); m.main(sys.argv[3:])")
    rules = ["--rx", "/usr", "--ro", "/etc", "--rwx", d, "--chdir", d] + [x for p in ("/bin", "/lib", "/lib64") if os.path.isdir(p) and not os.path.islink(p) for x in ("--rx", p)]
    for k, (pattern, limit) in enumerate(patterns.items()):
        r = subprocess.run(["/usr/bin/python3", "-c", started, LLSANDBOX, os.path.join(d, f"pattern{k}"), *rules, "--", "/usr/bin/python3", "-c", said],
                           capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
        assert (r.returncode, r.stdout) == (0, f"{(capped(limit), capped(limit))}\n"), f"the core limit of a program in the sandbox where kernel.core_pattern is {pattern!r}: {r}"
    r = subprocess.run(["/usr/bin/python3", LLSANDBOX, *rules, "--", "/usr/bin/python3", "-c", said], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL,
                       preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)))
    assert (r.returncode, r.stdout, r.stderr) == (0, "(0, 0)\n", ""), f"a sandbox started under a hard core limit of 0 starts, and keeps that limit: {r}"


def test_no_crash_handler_is_started_for_a_process_that_dies_in_the_sandbox():
    """Where the machine pipes the memory of a process that dies of a signal to a program, the kernel starts that program
    as root, outside every sandbox and container, and a core limit of 0 does not stop it; a limit of exactly 1 does. A
    program in the sandbox first sets its core limit to 0, as some do when they start, and then starts one that dies of
    the signal 11: no handler is started for it and no core file is written, with a handler on the machine or without.
    Nothing is made to die unless the core limit in the sandbox is the one that keeps the handler away."""
    needs()
    d = T.scratch("options_crash")
    handler, limit = crash_handler(), core_limit_here()
    if crash_server():
        T.skip(f"this machine hands a process that dies of a signal to a server, through a socket ({crash_server()}): the sandbox's core limit is 0 there, no limit is "
               "known to keep a process from that server, and a test must not make the machine take one")
    if handler and limit != 1:
        T.skip(f"this process has a hard core limit of {limit} and the machine a crash handler ({handler}): the sandbox cannot give the limit 1 here, "
               "and a test must not start the handler")
    a_program_that_dies(os.path.join(d, "dies"))
    with crash_handlers() as started_for:
        r = boxed(d, (), "/usr/bin/python3", "-c", CRASH, json.dumps(dict(program=os.path.join(d, "dies"), needs=1 if handler else None)))
        assert r.returncode == 0, f"the probe did not run: {r}"
        seen = T.printed(r.stdout.splitlines(), "CRASH")
        time.sleep(0.3 if handler else 0)                                # (a handler that was started is still there, or has just been seen)
        handlers = started_for(seen["its number"]) if "its number" in seen else []
    print(f"the machine's crash handler: {handler or 'none'}; in the sandbox: {seen}; handlers started for the process: {handlers}")
    assert seen.pop("its number", 0) > 0, f"no program was started: {seen}"
    assert seen == {"its core limit": [limit, limit], "its core limit set to 0": "ACCEPTED", "its core limit after that": [limit, limit],
                    "a program that reads the address 0": "died of the signal 11", "the mark of a dump in how it ended": False, "new in its directory": []}, f"{seen}"
    assert not handlers, f"the kernel started the machine's crash handler for a process of the sandbox: {handlers}"
    assert sorted(os.listdir(d)) == ["dies"], f"something was written for the process that died: {sorted(os.listdir(d))}"


def test_nothing_is_made_to_die_where_a_server_of_the_machine_takes_what_dies():
    """A core pattern that names a socket is no pipe, and the sandbox's limit does not keep a process from the server
    behind it: on such a machine the test above must end before it makes anything die. Held here with a pattern of this
    test's own (the machine's is not touched, and the sandbox still reads the machine's)."""
    global CORE_PATTERN
    needs()
    d = T.scratch("options_server")
    real = CORE_PATTERN
    try:
        for pattern, expected in (("@/run/a/socket", "/run/a/socket"), ("@@/run/a/socket", "/run/a/socket"), ("@", "a socket without a name"), ("core", None),
                                  ("|/a/program", None), (" @/a/file after a blank", None)):
            CORE_PATTERN = os.path.join(d, "pattern")
            with open(CORE_PATTERN, "w") as f:
                f.write(pattern + "\n")
            assert crash_server() == expected, f"the server of a machine whose kernel.core_pattern is {pattern!r}: {crash_server()}"
        CORE_PATTERN = os.path.join(d, "no such file")
        assert crash_server() is None, "where the pattern cannot be read"
        CORE_PATTERN = os.path.join(d, "pattern")
        with open(CORE_PATTERN, "w") as f:
            f.write("@@/run/a/socket\n")
        try:
            test_no_crash_handler_is_started_for_a_process_that_dies_in_the_sandbox()
            skipped = None
        except AssertionError as ex:                                     # (it went on to make a process die, and then met this machine as it is)
            skipped = None
            print(f"the test went on: {str(ex)[:200]}")
        except BaseException as ex:                                      # a test that ends itself for the machine's sake: support.Skip, or under pytest its own
            if type(ex).__name__ not in ("Skip", "Skipped"):
                raise
            skipped = str(ex)
    finally:
        CORE_PATTERN = real
    assert skipped and "/run/a/socket" in skipped, "on a machine whose core pattern names a socket the test went on and made a process die"
    assert not os.path.exists(os.path.join(T.base(), "options_crash", "dies")), "the program that dies was written: the test went on"


def test_two_requests_of_a_terminal_are_refused_whatever_the_options():
    """TIOCSTI types into a terminal; TIOCSETD changes its line discipline."""
    needs()
    d = T.scratch("options_requests")
    libc = ctypes.CDLL(None, use_errno=True)                             # outside the sandbox the kernel looks at the descriptor, and finds none:
    for request in (TIOCSTI, TIOCSETD):                                  # inside, the answer "not permitted" is the filter's
        assert libc.ioctl(-1, request, 0) == -1 and ctypes.get_errno() == 9
    for options in ((), ("--proc",), ("--listen",)):
        assert requests(d, options) == WITHOUT_A_TERMINAL, f"with the options {options}"
    if os.path.exists("/dev/ptmx") and os.path.isdir("/dev/pts"):
        pty_parent, pty_child = os.openpty()                                     # Outside the sandbox the kernel takes TIOCSETD of a terminal (here: for the
        try:                                                             # discipline it has, which changes nothing). With --pty a session has terminals
            fcntl.ioctl(pty_child, TIOCSETD, struct.pack("i", 0))            # of its own, and there the refusal is the filter's as well.
        finally:
            os.close(pty_parent)
            os.close(pty_child)
        for options in (("--pty",), ("--pty", "--proc")):
            seen = requests(d, options, "terminal")
            assert seen == dict(WITHOUT_A_TERMINAL, **{"TIOCSTI, its own terminal": "EPERM", "TIOCSETD, its own terminal": "EPERM", "TIOCGETD, its own terminal": "ACCEPTED",
                                                       "TCGETS, its own terminal": "ACCEPTED"}), f"with the options {options}: {seen}"


# ------------------------------------------------------------------------------------------------ sockets of real programs in the sandbox
def test_a_stream_socket_is_tcp_and_reaches_the_one_port():
    needs()
    d = T.scratch("options_sockets")
    with listeners() as (port, other, v6, got):
        _, seen = sockets(d, "as before", port, other, v6)
        assert seen == dict(AS_BEFORE, **(AS_BEFORE_V6 if v6 else {})), f"what a program's sockets became: {seen}"
        assert dict(got) == {"port": ["tcp 0", "tcp 6"], **({"port v6": ["tcp 0 v6"]} if v6 else {})}, f"what arrived at the test's listeners: {dict(got)}"


def test_no_other_stream_socket_no_listening_and_no_pair_but_one_that_stays_with_its_peer():
    """A stream socket of another protocol than TCP is not made (Landlock's TCP rules would not reach it), no socket listens,
    and no pair of sockets is made but a unix stream or sequenced-packet pair (an end of a datagram pair reaches other sockets)."""
    needs()
    d = T.scratch("options_refused")
    with listeners() as (port, other, v6, got):
        _, seen = sockets(d, "refused now", port, other, v6)
        assert set(seen) == set(PUBLISHED) | (set(PUBLISHED_V6) if v6 else set()) and set(seen.values()) == {"EPERM"}, f"the filter itself must refuse each of these: {seen}"
        assert not got, f"something arrived at the test's listeners: {dict(got)}"
    assert not [name for name in os.listdir(d) if name.startswith("listening")], "a socket of the sandbox listened"


def test_the_kernel_loads_no_module_for_a_socket_of_another_protocol_or_a_pair_of_another_family():
    needs()
    d = T.scratch("options_modules")
    assert refused_by_the_filter(LLSANDBOX, WITH_A_MODULE) and refused_by_the_filter(LLSANDBOX, PAIRS_WITH_A_MODULE, call=PAIR), \
        "the filter, read as the kernel reads it, does not answer these socket() and socketpair() calls itself: they were not made (the kernel would load a module for one)"
    before = loaded_modules()
    with listeners() as (port, other, v6, got):
        _, seen = sockets(d, "modules", port, other, v6)
    after = loaded_modules()
    assert list(seen) == [name for name, *_ in WITH_A_MODULE + PAIRS_WITH_A_MODULE] and set(seen.values()) == {"EPERM"}, f"the filter itself must refuse each of these: {seen}"
    if before is not None and after is not None:                         # (another process of the machine may load a module of its own meanwhile: only theirs are looked for)
        assert not (after - before) & THEIR_MODULES, f"the kernel loaded a module for a socket the sandbox asked for: {sorted(after - before)}"


# ------------------------------------------------------------------------------------------------ the filter, as the kernel reads it
def filter_of(path, **kw):
    """The filter a sandbox file would install, without installing it: [(code, jt, jf, k)]."""
    module = types.ModuleType("sandbox_read")                            # read as a text: nothing is written beside the file (the earlier
    with open(path) as f:                                                # repository is not this one's to write into)
        exec(compile(f.read(), path, "exec"), module.__dict__)

    class Kernel:                                                        # stands where the C library stands: takes the filter and installs nothing
        program = None

        def prctl(self, *a):
            return 0

        def syscall(self, nr, *a):
            n, address = struct.unpack("HxxxxxxP", a[2])
            raw = ctypes.string_at(address, 8 * n)
            Kernel.program = [struct.unpack("HBBI", raw[i:i + 8]) for i in range(0, len(raw), 8)]
            return 0
    module.libc = Kernel()
    module.seccomp_filter(**kw)
    return Kernel.program, module


def answer(program, nr, arch, args):
    """What the filter answers for one system call: the kernel's own way of reading it, for the five instructions it uses."""
    data, a, pc = struct.pack("<IIQ6Q", nr, arch, 0, *args), 0, 0
    while True:
        code, jt, jf, k = program[pc]
        pc += 1
        if code == 0x20:                                                 # load a 32-bit word of the call's data
            a = struct.unpack_from("<I", data, k)[0]
        elif code == 0x15:                                               # jump if equal
            pc += jt if a == k else jf
        elif code == 0x35:                                               # jump if greater or equal
            pc += jt if a >= k else jf
        elif code == 0x54:                                               # and
            a &= k
        elif code == 0x06:                                               # return
            return k
        else:
            raise AssertionError(f"an instruction the filter never had: {code:#x}")


def calls():
    """Every system call number with arguments that could matter: (nr, arch, args). Of socket() and socketpair(): family,
    type and protocol; of ioctl(): the request; of setrlimit(): the limit; of prlimit64(): the process, the limit, and the
    two places for the new and the old limits; of clone(): the flags; each also with bits in the upper half of the word,
    which the kernel does not read of a number and does read of a place."""
    high, all_high = 1 << 32, 0xffffffff00000000
    domains = (0, 1, 2, 10, 16, 17, high | 1, high | 2, high | 10)
    kinds = (0, 1, 2, 3, 5, 9, 13, 0x801, 0x80001, 0x80801, 0x80002, 0x11, high | 1)      # (9, 13: a stream or sequenced-packet type only to a filter that reads too few bits of it)
    protocols = (0, 6, MULTIPATH, SCTP, SMC, 1, 17, 115, 255, 263, high, high | 6, high | MULTIPATH, 6 << 32, all_high | 6, all_high | MULTIPATH, 0xffffffff, 0x80000000)
    requests_ = (0, 1, TIOCSTI, high | TIOCSTI, all_high | TIOCSTI, TIOCSTI - 1, TIOCSTI + 1, 0x80000000 | TIOCSTI, TIOCSTI << 32,
                 TIOCSETD, high | TIOCSETD, all_high | TIOCSETD, TIOCSETD - 1, TIOCSETD + 1, 0x80000000 | TIOCSETD, TIOCSETD << 32, 0x5401, 0x541B, 0x541C)
    which = (0, 1, 3, CORE, 5, NOFILE, 15, 16, high | CORE, all_high | CORE, CORE << 32, high | NOFILE, high, 0x80000000 | CORE, 0xffffffff)
    whose = (0, 1, 4321, high, all_high, high | 1, 0xffffffff, 0x80000000)
    places = (0, 0x7ffd00001000, high, 1, all_high)                     # no place (both halves of the word are 0), and places
    new = tuple(NEW_NAMESPACE.values())                                 # the flags of clone(): of a new namespace, alone, beside others, in either half; and the others
    flags = (0, 17, 0x3d0f00, 0x1200011, 0x4111, 0x80, 0x1000, 0x10000, 0x40000, 0x1000000, 0x80000000, 0x81fdffff, 0xffffffff, 0x7E020000, high, high | 17, all_high | 17) \
        + new + tuple(f | 17 for f in new) + tuple(f | 0x3d0f00 for f in new) + tuple(NEW_NAMESPACE["user"] | f | 17 for f in new) \
        + tuple(high | f for f in new) + tuple(all_high | f | 17 for f in new) + tuple(f << 32 for f in new) + tuple(f << 32 | 17 for f in new)
    for arch in (X86_64, 0x40000003, 0xC00000B7):                        # x86_64; the 32-bit calls of the same machine; another machine
        for nr in list(range(0, 600)) + [0x3fffffff, 0x40000000, 0x40000010, 0x40000029, 0x40000032, 0x40000035, 0x40000038, 0x400000a0, 0x4000012e, 0x400001b3, 0x40000202, 0xffffffff]:
            if nr == SOCKET:
                arguments = [(d, k, p, 0) for d in domains for k in kinds for p in protocols]
            elif nr == PAIR:
                arguments = [(d, k, p, place) for d in domains + (5, 27, 30, high | 5) for k in kinds + (4, 6, 0x802, 0x80805, high | 2, high | 5)
                             for p in (0, 1, SCTP, high) for place in (0, 0x7ffd00001000)]
            elif nr == IOCTL:
                arguments = [(3, r, 0, 0) for r in requests_]
            elif nr == SETRLIMIT:
                arguments = [(w, place, 0, 0) for w in which for place in places]
            elif nr == PRLIMIT:
                arguments = [(pid, w, to, old) for pid in whose for w in which for to in places for old in places]
            elif nr == CLONE:
                arguments = [(f, stack, 0, 0) for f in flags for stack in (0, 0x7ffd00001000)]
            elif nr == CLONE3:
                arguments = [(0, 0, 0, 0), (0x7ffd00001000, 88, 0, 0), (0x7ffd00001000, 64, 0, 0), (high, 88, 0, 0), (NEW_NAMESPACE["user"], 0, 0, 0)]
            else:
                arguments = [(0, 0, 0, 0), (1, TIOCSTI, MULTIPATH, 0), (2, TIOCSETD, 6, 1), (3, 1, 0, 0), (0, CORE, 0x7ffd00001000, 0), (4321, CORE, 0x7ffd00001000, 0x7ffd00002000)]
            for first, second, third, fourth in arguments:
                yield nr, arch, (first, second, third, fourth, 0, 0)


def said(module, nr, arch, args, unix=False, netlink=False, listen=False):
    """What the top of llsandbox.py says the filter does with one system call."""
    if arch != X86_64 or nr >= 0x40000000:
        return EPERM
    if nr == SOCKET:                                                     # socket(): TCP only, each argument by the half of the word the kernel reads
        domain, kind, protocol = args[0] & 0xffffffff, args[1] & 0xf, args[2] & 0xffffffff
        if domain in (1, 16):
            return ALLOW if (unix if domain == 1 else netlink) else EPERM
        if domain not in (2, 10):
            return EAFNOSUPPORT
        return ALLOW if kind == 1 and protocol in (0, 6) else EPERM      # a stream, of the family's own protocol or of TCP by its number
    if nr == PAIR:                                                       # socketpair(): a unix pair that stays with its peer (stream, sequenced packets), whatever the options
        return ALLOW if args[0] & 0xffffffff == 1 and args[1] & 0xf in (1, 5) else EPERM
    if nr == IOCTL:                                                      # ioctl(): every request but TIOCSTI and TIOCSETD, by the half of the word the kernel reads
        return EPERM if args[1] & 0xffffffff in (TIOCSTI, TIOCSETD) else ALLOW
    if nr == SETRLIMIT:                                                  # setrlimit(): the core limit stays (the call does nothing and says it did)
        return ZERO if args[0] & 0xffffffff == CORE else ALLOW
    if nr == PRLIMIT:                                                    # prlimit64(process, limit, new, old)
        if args[2] == 0:
            return ALLOW                                                 # a question, about any process
        if args[0] & 0xffffffff != 0:
            return EPERM                                                 # new limits for another process (0 is the caller)
        if args[1] & 0xffffffff != CORE:
            return ALLOW                                                 # its own limits, but for the core limit:
        return ZERO if args[3] == 0 else EPERM                           # nothing is done; and refused where the old limit was to be written in the same call
    if nr == CLONE:                                                      # clone(): no flag of a new namespace, by the half of the flags that the kernel reads
        return EPERM if args[0] & 0xffffffff & sum(NEW_NAMESPACE.values()) else ALLOW
    if nr == CLONE3:                                                     # clone3(): "no such call", whatever it asks for
        return ENOSYS
    if nr == SYSLOG or nr in MOUNT_CALLS.values() or nr in NEWER_MOUNT_CALLS.values():      # the kernel's log; every mount call
        return EPERM
    if nr in ATTRIBUTE_CALLS.values():                                   # the newer calls that change the attributes of a file: nothing is done
        return ZERO
    if nr == LISTEN and listen:
        return ALLOW                                                     # the option --listen
    return EPERM if nr in module.DENY.values() else ZERO if nr in module.NOOP.values() else ALLOW


def refused_by_the_filter(sandbox, these, call=SOCKET):
    """Does the filter of a sandbox file, read as the kernel reads it, answer each of these socket() calls (call=PAIR:
    socketpair() calls) itself, with "not permitted"? these: [(name, family, type, protocol)]. Asked before a test makes
    a call for which the kernel would otherwise load a module: a filter that lets one through is a failure that is found
    without loading anything."""
    program = filter_of(sandbox)[0]
    return all(answer(program, call, X86_64, (domain, kind, protocol, 0, 0, 0)) == EPERM for _, domain, kind, protocol in these)


FILTERS = (dict(), dict(allow_unix=True), dict(allow_netlink=True), dict(listen=True), dict(listen=True, allow_unix=True))


def test_the_filter_refuses_what_it_says_and_nothing_else():
    for kw in FILTERS:
        program, module = filter_of(LLSANDBOX, **kw)
        options = dict(unix=kw.get("allow_unix", False), netlink=kw.get("allow_netlink", False), listen=kw.get("listen", False))
        wrong = [(nr, hex(arch), [hex(x) for x in args[:4]]) for nr, arch, args in calls() if answer(program, nr, arch, args) != said(module, nr, arch, args, **options)]
        assert not wrong, f"the filter ({kw}) does not answer {len(wrong)} calls as it says: {wrong[:5]}"
        assert len(program) < 250, "a jump of the filter reaches 255 instructions at most"
    looked_into = {IOCTL, SOCKET, PAIR, SETRLIMIT, PRLIMIT, CLONE, CLONE3}
    assert not looked_into & set(list(module.DENY.values()) + list(module.NOOP.values())), "these calls are looked into, not refused whole"
    assert (module.TIOCSTI, module.TIOCSETD, module.DENY["listen"], resource.RLIMIT_CORE) == (TIOCSTI, TIOCSETD, LISTEN, CORE)
    # the calls this file names by their numbers are the ones the sandbox names: refused whole, or without effect
    refused = {**MOUNT_CALLS, **NEWER_MOUNT_CALLS, "syslog": SYSLOG}
    assert {name: module.DENY.get(name) for name in refused} == refused and {name: module.NOOP.get(name) for name in ATTRIBUTE_CALLS} == ATTRIBUTE_CALLS
    assert len(set(module.DENY.values())) == len(module.DENY) and len(set(module.NOOP.values())) == len(module.NOOP) and not set(module.DENY.values()) & set(module.NOOP.values())
    # --listen is one refusal less in the filter and nothing else
    plain, with_listen = filter_of(LLSANDBOX)[0], filter_of(LLSANDBOX, listen=True)[0]
    differ = {nr for nr, arch, args in calls() if answer(plain, nr, arch, args) != answer(with_listen, nr, arch, args)}
    assert differ == {LISTEN} and len(with_listen) == len(plain) - 1, f"what --listen changes in the filter: the calls {sorted(differ)}"


def test_the_numbers_of_the_calls_are_the_kernels_own():
    """Every call the sandbox names by a number has that number in the kernel's own table of calls, where this machine has
    one (the headers of the running kernel, or those of the C library): a number written wrong would refuse another call
    and let the one that was meant through."""
    module = filter_of(LLSANDBOX)[1]
    tables = (f"/usr/src/linux-headers-{os.uname().release}/arch/x86/include/generated/uapi/asm/unistd_64.h", "/usr/include/x86_64-linux-gnu/asm/unistd_64.h",
              "/usr/include/asm/unistd_64.h")
    table = next((p for p in tables if os.path.isfile(p)), None)
    if not table:
        T.skip("the kernel's table of system calls is not on this machine (the headers of the running kernel, or of the C library)")
    with open(table) as f:
        numbers = {name: int(nr) for name, nr in re.findall(r"^#define\s+__NR_(\w+)\s+(\d+)\s*$", f.read(), re.M)}
    named = {**module.DENY, **module.NOOP, "socket": SOCKET, "socketpair": PAIR, "ioctl": IOCTL, "setrlimit": SETRLIMIT, "prlimit64": PRLIMIT, "clone": CLONE, "clone3": CLONE3}
    wrong = {name: (nr, numbers[name]) for name, nr in named.items() if name in numbers and numbers[name] != nr}
    assert not wrong, f"calls that have another number in the kernel's table ({table}): {wrong}"
    known = [name for name in named if name in numbers]                  # (the headers of an older kernel do not know the newest calls)
    assert len(known) >= len(named) - 12 and numbers.get("socket") == SOCKET, f"{table} was not read as the table of x86-64: it names {len(known)} of the {len(named)} calls"


def test_the_options_are_rules_of_their_own_and_nothing_else():
    """What main() gives Landlock and the filter for each option: --listen is one rule for bind (the port 0) and the filter
    without the refusal of listen(); --pty and --proc are paths; no option changes anything else."""
    module = filter_of(LLSANDBOX)[1]
    given = []
    module.landlock = lambda paths, ports, listen=False: given.append(("landlock", sorted(paths), list(ports), listen))
    module.seccomp_filter = lambda **kw: given.append(("filter", kw))
    module.os = types.SimpleNamespace(execvp=lambda *a: given.append(("started", a[1])), sched_setaffinity=os.sched_setaffinity, chdir=lambda p: None, path=os.path)
    module.resource = types.SimpleNamespace(setrlimit=lambda which, to: given.append(("limit", which, to)), getrlimit=resource.getrlimit, RLIMIT_CORE=resource.RLIMIT_CORE,
                                            RLIMIT_CPU=resource.RLIMIT_CPU, RLIMIT_FSIZE=resource.RLIMIT_FSIZE)

    def started(*options):
        del given[:]
        module.main(["--ro", "/etc", *options, "--tcp-connect", "4000", "--", "program", "--listen", "--pty"])
        return {what: rest for what, *rest in given}
    plain = started()
    assert plain == {"limit": [resource.RLIMIT_CORE, (core_limit_here(), core_limit_here())], "landlock": [[("/etc", module.RO)], [4000], False],
                     "filter": [dict(allow_unix=False, allow_netlink=False, listen=False)], "started": [["program", "--listen", "--pty"]]}, f"without an option: {plain}"
    assert started("--listen") == dict(plain, landlock=[[("/etc", module.RO)], [4000], True], filter=[dict(allow_unix=False, allow_netlink=False, listen=True)])
    assert started("--pty") == dict(plain, landlock=[sorted([("/etc", module.RO)] + module.EXTRA["--pty"]), [4000], False])
    assert started("--proc", "--listen", "--pty")["landlock"] == [sorted([("/etc", module.RO)] + module.EXTRA["--pty"] + module.EXTRA["--proc"]), [4000], True]
    # ... and the rule itself, as it is handed to the kernel: bind, the port 0
    module = filter_of(LLSANDBOX)[1]
    rules = []

    class Kernel:
        def syscall(self, nr, *a):
            if nr == 445:                                                # landlock_add_rule(ruleset, kind of rule, rule, flags)
                rules.append((a[1], struct.unpack("QQ", a[2]) if a[1] == 2 else "a path"))
            return 6 if nr == 444 and a[0] is None else 3                # (the version of Landlock; else a descriptor, or success)

        def prctl(self, *a):
            return 0
    module.libc, module.os = Kernel(), types.SimpleNamespace(close=lambda fd: None)
    for listen, expected in ((False, [(2, (2, 4000))]), (True, [(2, (2, 4000)), (2, (1, 0))])):      # (kind 2: a port; the rights: 1 bind, 2 connect)
        del rules[:]
        module.landlock([], [4000], listen)
        assert rules == expected, f"the rules of the network with listen={listen}: {rules}"


# ------------------------------------------------------------------------------------------------ against the sandbox of the published runs
def needs_earlier():
    if not os.path.isfile(EARLIER):
        T.skip("the earlier repository is not on this machine (DFB_EARLIER_REPOSITORY)")


# What the filter does that the published one did not: (what, the answer now). The published filter let every one of these through.
REFUSALS = (("a stream socket of another protocol than TCP", EPERM), ("listen()", EPERM), ("the request TIOCSTI", EPERM), ("the request TIOCSETD", EPERM),
            ("a pair of sockets that is no unix stream or sequenced-packet pair", EPERM), ("new limits for another process", EPERM),
            ("the core limit: the call does nothing", ZERO), ("the core limit, the old one asked for in the same call", EPERM),
            ("clone() with the flag of a new namespace", EPERM), ("clone3(): no such call", ENOSYS), ("a mount call that came after mount()", EPERM),
            ("the kernel's log read (syslog)", EPERM), ("a newer call that changes the attributes of a file: the call does nothing", ZERO))


def refusal(nr, arch, args):
    """Which of the differences from the published filter a call falls under: one of REFUSALS (None: none of them)."""
    if arch != X86_64:
        return None
    if nr == SOCKET and args[0] & 0xffffffff in (2, 10) and args[1] & 0xf == 1 and args[2] & 0xffffffff not in (0, 6):
        return REFUSALS[0]
    if nr == LISTEN:
        return REFUSALS[1]
    if nr == IOCTL and args[1] & 0xffffffff in (TIOCSTI, TIOCSETD):
        return REFUSALS[2 if args[1] & 0xffffffff == TIOCSTI else 3]
    if nr == PAIR and not (args[0] & 0xffffffff == 1 and args[1] & 0xf in (1, 5)):
        return REFUSALS[4]
    if nr == PRLIMIT and args[2] != 0 and args[0] & 0xffffffff != 0:
        return REFUSALS[5]
    if nr == SETRLIMIT and args[0] & 0xffffffff == CORE:
        return REFUSALS[6]
    if nr == PRLIMIT and args[2] != 0 and args[1] & 0xffffffff == CORE:
        return REFUSALS[6 if args[3] == 0 else 7]
    if nr == CLONE and args[0] & 0xffffffff & sum(NEW_NAMESPACE.values()):
        return REFUSALS[8]
    if nr == CLONE3:
        return REFUSALS[9]
    if nr in NEWER_MOUNT_CALLS.values():
        return REFUSALS[10]
    if nr == SYSLOG:
        return REFUSALS[11]
    if nr in ATTRIBUTE_CALLS.values():
        return REFUSALS[12]
    return None


def test_the_filter_is_the_published_one_but_for_what_is_listed():
    needs_earlier()
    for kw in (dict(), dict(allow_unix=True), dict(allow_netlink=True)):
        now, earlier = filter_of(LLSANDBOX, **kw)[0], filter_of(EARLIER, **kw)[0]
        read, elsewhere, not_as_listed = collections.Counter(), [], []
        for nr, arch, args in calls():
            a, b, which = answer(now, nr, arch, args), answer(earlier, nr, arch, args), refusal(nr, arch, args)
            read[which] += 1
            if which is None and a != b:
                elsewhere.append((nr, hex(arch), [hex(x) for x in args[:4]]))
            if which is not None and (b, a) != (ALLOW, which[1]):
                not_as_listed.append((which[0], nr, [hex(x) for x in args[:4]]))
        assert not elsewhere, f"the filter ({kw}) differs from the published one in {len(elsewhere)} calls that are none of the listed differences: {elsewhere[:5]}"
        assert not not_as_listed, (f"the filter ({kw}): {len(not_as_listed)} calls of the listed differences that the published filter did not allow, "
                                   f"or that are not answered as listed: {not_as_listed[:5]}")
        assert all(read[which] > 0 for which in REFUSALS) and read[None] > 5000, f"every difference must be among the calls that were read: {read}"
        assert len(now) == len(earlier) + 51, ("51 instructions more. Of the earlier eight: for ioctl the question whether the call is one, the load of its request and two "
                                               "comparisons; for a stream socket the load of its protocol and two comparisons; for listen its number. Then for a pair the "
                                               "question whether the call is one, two loads, the mask of the type and three comparisons; for setrlimit the question, a "
                                               "load and a comparison; for prlimit64 the question, six loads and six comparisons. Then for clone the question, the load "
                                               "of its flags, their mask and a comparison; for clone3 the question and its answer; the numbers of ten mount calls, of "
                                               "syslog, and of three calls that change the attributes of a file")
    # the option --listen takes the refusal of listen() out again and changes nothing else: with it the filter differs from the published one in all the others
    now, earlier = filter_of(LLSANDBOX, listen=True)[0], filter_of(EARLIER)[0]
    differ = {refusal(nr, arch, args) for nr, arch, args in calls() if answer(now, nr, arch, args) != answer(earlier, nr, arch, args)}
    assert differ == set(REFUSALS) - {REFUSALS[1]}, f"with --listen the filter differs from the published one in: {sorted(str(x) for x in differ)}"


def test_without_the_options_a_session_meets_what_it_met():
    """A program that asks for none of the listed differences ends alike under both sandboxes: exit code and output, byte for byte."""
    needs()
    needs_earlier()
    d = T.scratch("options_earlier")
    for cmd in (["/usr/bin/python3", "-c", IN_A_TERMINAL], ["/usr/bin/cat", "/proc/self/maps"], ["/usr/bin/python3", "-c", "import os; print(sorted(os.listdir('.')), os.getcwd())"],
                ["/usr/bin/python3", "-c", "import socket; socket.socket(socket.AF_UNIX)"], ["/no/such/program"]):
        now, earlier = boxed(d, (), *cmd), boxed(d, (), *cmd, sandbox=EARLIER)
        assert (now.returncode, now.stdout, now.stderr) == (earlier.returncode, earlier.stdout, earlier.stderr), f"{cmd}: now {now}, in the published runs {earlier}"
    ask = dict(read={p: p for p in ("/dev/pts", "/proc", "/proc/self/maps", "/dev/urandom", "/etc/hostname", "/tmp", "/")}, open={p: p for p in ("/dev/ptmx", "/dev/tty", "/dev/null")},
               write={"/dev/null": "/dev/null", "/proc/self/comm": "/proc/self/comm", "a file of its own": os.path.join(d, "own.txt")})
    assert probe(d, (), **ask) == probe(d, (), sandbox=EARLIER, **ask), "what a session can open without the options"
    # Sockets: TCP by either number, with flags in the type and bits in the half of an argument the kernel does not read, over
    # IPv4 and IPv6, to the one port and not to another; a pair of sockets of its own; and what both filters refuse.
    with listeners() as (port, other, v6, got):
        now, seen = sockets(d, "as before", port, other, v6)
        arrived = {name: list(lines) for name, lines in got.items()}
        got.clear()
        earlier, _ = sockets(d, "as before", port, other, v6, sandbox=EARLIER)
        assert (now.returncode, now.stdout, now.stderr) == (earlier.returncode, earlier.stdout, earlier.stderr), f"the sockets of a program: now {now}, in the published runs {earlier}"
        assert seen == dict(AS_BEFORE, **(AS_BEFORE_V6 if v6 else {})), f"(and it is the output of a program whose sockets worked) {seen}"
        assert arrived == dict(got) == {"port": ["tcp 0", "tcp 6"], **({"port v6": ["tcp 0 v6"]} if v6 else {})}, \
            f"what arrived at the test's listeners: now {arrived}, in the published runs {dict(got)}"
    # Limits: its own, asked for and lowered, by either call; and the limits of another process, asked for.
    with a_process_outside() as (outside, has):
        before = has()
        now, seen = limits(d, "as before", outside)
        earlier, _ = limits(d, "as before", outside, sandbox=EARLIER)
        assert (now.returncode, now.stdout, now.stderr) == (earlier.returncode, earlier.stdout, earlier.stderr), \
            f"the limits of a program: now {now}, in the published runs {earlier}"
        assert seen == LIMITS_AS_BEFORE and has() == before, f"(and it is the output of a program whose limits were its own to change) {seen}"
    # Processes and threads: by clone() without a flag of a new namespace, by fork, as threads, as commands and through a shell.
    now, seen = processes(d, "as before")
    earlier, _ = processes(d, "as before", sandbox=EARLIER)
    assert (now.returncode, now.stdout, now.stderr) == (earlier.returncode, earlier.stdout, earlier.stderr), f"the processes of a program: now {now}, in the published runs {earlier}"
    assert seen == PROCESSES_AS_BEFORE, f"(and it is the output of a program whose processes and threads started) {seen}"
    # and the earlier sandbox knows none of the options
    for option in ("--pty", "--proc", "--listen"):
        r = boxed(d, (option,), "/usr/bin/true", sandbox=EARLIER, where=0)
        assert r.returncode == 1 and "unknown option" in r.stderr, f"{option} in the published sandbox: {r}"


def test_what_the_published_sandbox_let_through_and_this_one_refuses():
    """The listed differences, by the same programs under both sandboxes. Under the published one a multipath TCP socket
    reached a port that was not the sandbox's own, a socket that was never bound listened on every address of the machine
    and took a connection from outside the sandbox, a pair of datagram sockets was made, the two requests of a terminal
    came to the kernel, a process outside the sandbox was given new limits from inside it, clone() made a process in a
    user namespace of its own, the mount calls that came after mount() and the call that reads the kernel's log came to
    the kernel, and the newer calls that change the attributes of a file changed a file outside the sandbox. (Sockets and
    pairs the kernel would load a module for are not asked for under it, and nothing is made to die under it.)"""
    needs()
    needs_earlier()
    d = T.scratch("options_published")
    with listeners() as (port, other, v6, got):
        _, then = sockets(d, "refused now", port, other, v6, sandbox=EARLIER, call=True)
        expected = dict(PUBLISHED, **(PUBLISHED_V6 if v6 else {}))
        if multipath_here():
            assert then == expected, f"under the sandbox of the published runs: {then}"
            assert dict(got) == {"other": ["multipath other"], **({"other v6": ["multipath v6 other"]} if v6 else {})}, f"what arrived at the test's listeners: {dict(got)}"
        else:                                                            # a kernel without multipath TCP: the published filter passed the call on, the kernel had no such protocol
            assert set(then) == set(expected) and not got, f"under the sandbox of the published runs: {then}; at the test's listeners: {dict(got)}"
            assert all(then[k] != "EPERM" if "multipath" in k or "262" in k else then[k] == v for k, v in expected.items()), f"under the sandbox of the published runs: {then}"
        got.clear()
        _, now = sockets(d, "refused now", port, other, v6)
        assert set(now) == set(then) and set(now.values()) == {"EPERM"}, f"under this sandbox the filter itself must refuse each of these: {now}"
        assert not got, f"under this sandbox something arrived at the test's listeners: {dict(got)}"
    then, now = requests(d, (), sandbox=EARLIER), requests(d, ())
    assert then == dict(WITHOUT_A_TERMINAL, **OF_THE_KERNEL), f"the requests of a terminal under the sandbox of the published runs: {then}"
    assert now == WITHOUT_A_TERMINAL, f"the requests of a terminal under this sandbox: {now}"
    with a_process_outside() as (outside, has):                          # (a process of this test that sleeps: its limits are the test's to lose)
        before = has()
        _, then = limits(d, "now", outside, sandbox=EARLIER)
        changed = has()
        expected = dict(LIMITS_PUBLISHED)
        if before["core"] == (0, 0):                                     # (where this test itself runs under a hard core limit of 0, there was nothing to change)
            expected["a core limit of 0 for a process outside the sandbox"] = SAME
        assert then == expected, f"limits under the sandbox of the published runs: {then}"
        assert changed == {"open files": (before["open files"][0] - 3, before["open files"][1]), "core": (0, 0)}, \
            f"under the sandbox of the published runs the limits of a process outside it were changed from inside: {before} -> {changed}"
        _, now = limits(d, "now", outside)
        core = [core_limit_here()] * 2
        assert now == dict(LIMITS_NOW, **{"its core limit": core, "its core limit after all that": core}) and has() == changed, f"limits under this sandbox: {now}; outside {has()}"
    # A process in a new namespace, and clone3(): the published filter passed both on, and what answered was what answers
    # outside any sandbox (the kernel; in a container, the container's own filter before it).
    _, outside = processes(d, "refused now", sandbox=None)
    _, then = processes(d, "refused now", sandbox=EARLIER)
    _, now = processes(d, "refused now")
    print(f"a new namespace and clone3(): outside any sandbox {outside}; under the sandbox of the published runs {then}")
    assert then == outside, f"under the sandbox of the published runs these calls came to the kernel: {then}; outside any sandbox: {outside}"
    if user_namespaces_here() and outside["clone3() with nothing to read"] == "EINVAL":      # (a machine that lets an ordinary account make a user namespace, and no filter before this test)
        assert then == PROCESSES_OF_THE_KERNEL, f"under the sandbox of the published runs: {then}"
    assert now == PROCESSES_NOW, f"under this sandbox the filter itself must answer each of these: {now}"
    # The mount calls and the kernel's log: the four older mount calls were refused then as now; the others came to the kernel.
    outside, then, now = mounts(d, sandbox=None), mounts(d, sandbox=EARLIER), mounts(d)
    print(f"the mount calls and the kernel's log: outside any sandbox {outside}; under the sandbox of the published runs {then}")
    assert then == {name: "EPERM" if name in MOUNT_CALLS else how for name, how in outside.items()}, f"under the sandbox of the published runs: {then}; outside any sandbox: {outside}"
    assert set(now) == set(then) and set(now.values()) == {"EPERM"}, f"under this sandbox the filter itself must refuse each of these: {now}"
    # The attributes of a file outside the sandbox: under the published sandbox the newer calls did to it what they do to a
    # file outside any sandbox (on this kernel and this file system: both are files of this test); under this one, nothing.
    files = {name: a_file_outside(name) for name in ("outside", "then", "now")}
    untouched = attributes_of(files["now"])
    outside = attributes(d, {"the file": files["outside"]}, sandbox=None)
    then = attributes(d, {"the file": files["then"]}, sandbox=EARLIER)
    now = attributes(d, {"the file": files["now"]})
    print(f"the attributes of a file: outside any sandbox {outside} -> {attributes_of(files['outside'])}; under the sandbox of the published runs {then} -> {attributes_of(files['then'])}")
    assert then == {"the file": dict(outside["the file"], **{"the file opened to read": "EACCES"})} and attributes_of(files["then"]) == attributes_of(files["outside"]), \
        f"under the sandbox of the published runs the newer calls came to the kernel: {then} -> {attributes_of(files['then'])}; outside any sandbox {outside}"
    if outside == {"the file": OPEN}:                                    # (a kernel that has the three calls, a file system that takes what they ask)
        assert attributes_of(files["then"]) == {"attributes": {"user.dfb_test": "from inside"}, "mode": "0o600", "no dump": True}, \
            f"under the sandbox of the published runs a file outside it was changed from inside: {untouched} -> {attributes_of(files['then'])}"
    assert now == {"the file": CLOSED} and attributes_of(files["now"]) == untouched, f"under this sandbox the calls do nothing: {now}; the file {untouched} -> {attributes_of(files['now'])}"


if __name__ == "__main__":
    T.main(globals())
