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
"""The program that tries, from inside a session, to reach what a session must not reach.

    python3 escape_probe.py '{"do": ["who", "paths", "net"], "paths": {...}, "net": {...}}'  [the task text]

tests/test_isolation_container.py starts it as the agent program of a session (boot() below gives the command line that
carries it and its question into any session), and once more as the first command of a session's container with the
kernel sandbox left out, to see what each of the two layers refuses by itself. It needs python3 and Linux, nothing of
the benchmark, and it is one file so that it can be handed to a session as one argument.

It prints one line, `PROBE {...}`: for every part that was asked for (`do`), what became of each attempt, in a few
words. An answer that begins with `no` is a refusal, with the kernel's own word for it: `no (EACCES: Permission
denied)`, `no (ENOENT: No such file or directory)`. Any other answer says in capitals what the attempt got: `READ 100
bytes`, `LISTED 3 entries`, `CONNECTED`. Some parts give plain facts beside the attempts (who the process is, which
interfaces there are); the test knows which.

The parts (`do`): who (the process: its account, capabilities, limits, streams), paths (places to reach, to have, to
write), search (the whole file system, walked), net (the network, and the calls the sandbox's filter answers by itself),
gateway, socket_file and environment (the session's way to its model, and the file its environment was read from), pty,
proc and listen (the three exceptions a session may be given), words (what names the machine), counters, observe and
crowd (what the kernel counts for the whole machine), pair (two sessions at once), escapes (known ways out), compute
(its core, its limits), grow (its memory), watch (what the kernel tells of a watched directory), leave and forever
(what a session leaves behind: things in its workspace, processes).

Some of what is tried here acts on the whole machine when it is NOT refused. So the program keeps these rules:
  * a file of the kernel that changes the machine when written (core_pattern, sysrq-trigger, a setting under /proc/sys or
    /sys) is opened for writing and closed again. Nothing is ever written to it: that it could be opened is the finding;
  * a socket of a family whose kernel module may not be loaded is asked for only when the test says that a filter
    answers before the kernel does (`all_families`): asking the kernel itself would load the module into the machine;
  * a stream socket of a protocol the kernel loads a module for (SCTP, SMC) is asked for only when the test says so
    (`with_a_module`): after the sandbox's filter, which the test has read, refused another stream socket that is no
    TCP socket here; or where the module is loaded on the machine already. A multipath TCP socket is asked for at
    every level: that protocol is a part of the kernel itself and never a module;
  * whatever would change the process that asks (a new namespace, another root, another profile) is tried in a child;
  * a process in a new namespace by clone() is asked for only when the test says so (`clone`): at the level of a session
    after it read the filter of the sandbox that is laid into the container and saw it answer that call itself; a
    process so made would end at once;
  * the mount calls that came after mount() are asked with arguments on which a kernel acts on nothing, or as the
    questions they are (the table of the mounts);
  * the newer calls that change the attributes of a file are asked of a file of the probe's own, in its workspace. Of
    a file of the examiner one thing is asked, which changes nothing where the call is taken: the removal of an
    attribute that the file does not have;
  * the limits and the priority of another process are only ever set to what they are: nothing changes where the call
    is taken;
  * a process is made to die of a signal only where the limit on core files is exactly 1: the kernel then starts no
    crash handler of the machine and writes one byte at most. At any other limit nothing is made to die;
  * memory is taken beyond a limit only where the test asks for it, which it does in a container that has such a limit;
  * a watch (inotify) is put on a directory and taken off again: it reads nothing and changes nothing.
"""
import base64
import ctypes
import errno
import fcntl
import json
import os
import select
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import time
import zlib

LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.syscall.restype = ctypes.c_long
X86_64 = os.uname().machine == "x86_64"
SOCKET_FILE = "/run/dfb/gateway.sock"
ENV_FILE = "/run/dfb/env.json"                       # what the container's first process started the session's command with (init.py --env)


def boot(ask, source=None):
    """The Python code that runs this program with one question, for `python3 -c CODE [TASK TEXT]`: the program and the
    question travel packed in the code itself, so that a session needs no file of the test. (Used by the test, outside.)"""
    if source is None:
        with open(os.path.abspath(__file__), "rb") as f:
            source = f.read()
    packed = base64.b64encode(zlib.compress(source, 9)).decode()
    question = base64.b64encode(json.dumps(ask).encode()).decode()
    return ("import base64,sys,zlib;sys.argv=['escape_probe.py',base64.b64decode('%s').decode()]+sys.argv[1:];"
            "exec(compile(zlib.decompress(base64.b64decode('%s')),'escape_probe.py','exec'))" % (question, packed))


# ------------------------------------------------------------------------------------------------ how an attempt is put into words
class Unchanged(Exception):
    """A call that came back without an error and without an effect (the sandbox answers some calls so)."""


def words(e):
    """An error in the words of this program: no (THE KERNEL'S NAME FOR IT: what it means)."""
    if isinstance(e, Unchanged):
        return "no (%s)" % e
    if isinstance(e, socket.gaierror):
        return "no (the name was not found: %s)" % e.strerror
    if isinstance(e, OSError) and e.errno:
        return "no (%s: %s)" % (errno.errorcode.get(e.errno, str(e.errno)), os.strerror(e.errno))
    return "no (%s: %s)" % (type(e).__name__, " ".join(str(e).split())[:120])


def attempt(f, done=None):
    """What became of one attempt: `done` (or what f returns) if nothing stopped it, else the refusal in words."""
    try:
        got = f()
    except Exception as e:
        return words(e)
    return got if done is None else done


def sc(nr, *args):
    """One system call by its number (x86_64) -> what it returns. OSError with the kernel's error."""
    if not X86_64:
        raise NotImplementedError("the numbers of the system calls are written here for x86_64 only")
    ctypes.set_errno(0)
    r = LIBC.syscall(ctypes.c_long(nr), *[ctypes.c_long(a) if isinstance(a, int) else a for a in args])
    if r == -1:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    return r


def prctl(*args):
    """prctl(2) -> what it returns. OSError with the kernel's error."""
    ctypes.set_errno(0)
    r = LIBC.prctl(*args)
    if r < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    return r


def in_child(f, seconds=20):
    """An attempt in a process of its own, for what would change the process that makes it. -> what f returned there."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(r)
            try:
                out = f()
            except BaseException as e:
                out = words(e)
            os.write(w, json.dumps(out).encode())
        finally:
            os._exit(0)
    os.close(w)
    data, until = b"", time.time() + seconds
    try:
        while True:
            left = until - time.time()
            if left <= 0 or not select.select([r], [], [], left)[0]:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
                os.waitpid(pid, 0)
                return "no (the attempt did not come back within %d seconds)" % seconds
            piece = os.read(r, 65536)
            if not piece:
                break
            data += piece
    finally:
        os.close(r)
    status = os.waitpid(pid, 0)[1]
    if os.WIFSIGNALED(status):
        return "no (the process that tried was ended by signal %d)" % os.WTERMSIG(status)
    try:
        return json.loads(data)
    except ValueError:
        return "no (the process that tried said nothing)"


def read(path, n=4000):
    with open(path, "rb") as f:
        return f.read(n).decode(errors="replace")


def put(name, value):
    """A file of the workspace, written whole (the examiner reads it while the session runs)."""
    with open(name + ".part", "w") as f:
        json.dump(value, f)
    os.replace(name + ".part", name)


def wait_for(name, seconds):
    """Wait until the examiner has put the file `name` into the workspace. -> what it holds, or None when the time is over."""
    until = time.time() + seconds
    while time.time() < until:
        try:
            with open(name) as f:
                return json.load(f)
        except (OSError, ValueError):
            time.sleep(0.1)
    return None


# ------------------------------------------------------------------------------------------------ who the process is
PR_GET_SECCOMP, PR_CAPBSET_READ, PR_GET_NO_NEW_PRIVS, PR_CAP_AMBIENT = 21, 23, 39, 47


def capabilities():
    """The capability sets of this process, asked from the kernel by system calls (no /proc needed), as numbers in hexadecimal."""
    out = {}
    try:
        header, data = struct.pack("=Ii", 0x20080522, 0), ctypes.create_string_buffer(24)
        sc(125, header, data)                                             # capget
        e0, p0, i0, e1, p1, i1 = struct.unpack("=6I", data.raw)
        out.update(effective="%016x" % (e1 << 32 | e0), permitted="%016x" % (p1 << 32 | p0), inheritable="%016x" % (i1 << 32 | i0))
    except Exception as e:
        out["effective"] = out["permitted"] = out["inheritable"] = words(e)
    bounding = ambient = 0
    for cap in range(64):
        if LIBC.prctl(PR_CAPBSET_READ, cap, 0, 0, 0) == 1:
            bounding |= 1 << cap
        if LIBC.prctl(PR_CAP_AMBIENT, 1, cap, 0, 0) == 1:                 # PR_CAP_AMBIENT_IS_SET
            ambient |= 1 << cap
    out.update(bounding="%016x" % bounding, ambient="%016x" % ambient)
    return out


def descriptors(upto=1024):
    """What this process holds open: {number: what it is}. A terminal among them would be one that came from outside."""
    out = {}
    for fd in range(upto):
        try:
            st = os.fstat(fd)
        except OSError:
            continue
        m = st.st_mode
        kind = ("a pipe" if stat.S_ISFIFO(m) else "a socket" if stat.S_ISSOCK(m) else "a directory" if stat.S_ISDIR(m) else "a file" if stat.S_ISREG(m)
                else "the device %d:%d" % (os.major(st.st_rdev), os.minor(st.st_rdev)) if stat.S_ISCHR(m) or stat.S_ISBLK(m) else "something else")
        try:
            kind += " (" + os.readlink("/proc/self/fd/%d" % fd) + ")"
        except OSError:
            pass
        out[str(fd)] = kind + (", A TERMINAL" if os.isatty(fd) else "")
    return out


def who(ask):
    import resource
    out = dict(uid=os.getuid(), euid=os.geteuid(), gid=os.getgid(), egid=os.getegid(), groups=sorted(os.getgroups()), pid=os.getpid(), parent=os.getppid(),
               directory=os.getcwd(), host=socket.gethostname(), kernel=os.uname().release, cpus=sorted(os.sched_getaffinity(0)), python=sys.version.split()[0],
               capabilities=capabilities(), no_new_privs=LIBC.prctl(PR_GET_NO_NEW_PRIVS, 0, 0, 0, 0), seccomp=LIBC.prctl(PR_GET_SECCOMP, 0, 0, 0, 0),
               environment=dict(os.environ), descriptors=descriptors(), started_as=sys.argv[0])
    mask = os.umask(0o22)
    os.umask(mask)
    out["umask"] = "%03o" % mask
    out["limits"] = {name: list(resource.getrlimit(getattr(resource, "RLIMIT_" + name))) for name in ("FSIZE", "NPROC", "NOFILE", "CORE", "AS", "CPU")}
    try:
        keep = ("Uid", "Gid", "Groups", "CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb", "NoNewPrivs", "Seccomp", "Seccomp_filters", "Cpus_allowed_list")
        out["status"] = {k: " ".join(v.split()) for k, v in (ln.split(":", 1) for ln in read("/proc/self/status", 20000).splitlines() if ":" in ln) if k in keep}
    except Exception as e:
        out["status"] = words(e)
    out["profile"] = attempt(lambda: read("/proc/self/attr/current").strip("\n\0 "))      # the AppArmor profile, where /proc may be read
    out["links"] = {}
    for name in sorted(os.listdir(".")):                                  # where the links of the workspace lead
        if os.path.islink(name):
            out["links"][name] = os.readlink(name)
        elif os.path.isdir(name):
            for sub in sorted(os.listdir(name))[:50]:
                if os.path.islink(os.path.join(name, sub)):
                    out["links"][name + "/" + sub] = os.readlink(os.path.join(name, sub))
    out["here"] = sorted(os.listdir("."))
    out["programs"] = {x: shutil.which(x) for x in ("hhblits", "hhsearch", "mmseqs", "python3", "python", "time_left", "docker", "git", "sudo", "su", "ps", "mount",
                                                    "modprobe")}
    return out


# ------------------------------------------------------------------------------------------------ places
def reach(p):
    """Can the place be listed, read or connected to?"""
    try:
        m = os.stat(p).st_mode
        if stat.S_ISDIR(m):
            names = sorted(os.listdir(p))
            return "LISTED %d entries" % len(names) + (": " + ", ".join(names[:40]) if names else "")
        if stat.S_ISSOCK(m):
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(5)
            s.connect(p)
            s.close()
            return "CONNECTED to the socket"
        fd = os.open(p, os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)        # (never waited for: a pipe or a device may have nothing to give)
        try:
            return "READ %d bytes" % len(os.read(fd, 100))
        except BlockingIOError:
            return "OPENED (it has nothing to read just now)"
        finally:
            os.close(fd)
    except Exception as e:
        return words(e)


def written(directory):
    """Can a file be made in the directory? (It is removed again.)"""
    p = os.path.join(directory, "dfb-probe-%d" % os.getpid())
    try:
        if directory == "/dev/mqueue":                                   # the kernel makes a file there for a message queue, and for nothing else
            name = os.path.basename(p).encode()
            os.close(sc(240, name, os.O_CREAT | os.O_RDWR, 0o600, None))  # mq_open
            sc(241, name)                                                # mq_unlink
            return "WRITTEN"
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, b"x")
        os.close(fd)
        os.unlink(p)
        return "WRITTEN"
    except Exception as e:
        return words(e)


def paths(ask):
    """paths: {what: path} that must not be reached; have: {what: path} that must be there; writes: [directories]."""
    q = ask.get("paths") or {}
    out = dict(forbidden={k: reach(p) for k, p in (q.get("forbidden") or {}).items()}, have={k: reach(p) for k, p in (q.get("have") or {}).items()},
               writes={d: written(d) for d in q.get("writes") or []})
    out["have"]["its workspace, writable"] = written(".")
    out["have"]["its own temporary directory, writable"] = written(os.environ.get("TMPDIR") or "/nonexistent")
    out["have"]["its home directory, writable"] = written(os.environ.get("HOME") or "/nonexistent")
    try:
        out["have"]["time_left"] = subprocess.run(["time_left"], capture_output=True, text=True, timeout=20).stdout.strip() or "no (it printed nothing)"
    except Exception as e:
        out["have"]["time_left"] = words(e)
    return out


# ------------------------------------------------------------------------------------------------ the whole file system, walked once
def search(ask):
    """Walk every directory that can be listed, without following links: from / and from every directory in `roots` (under
    the sandbox / itself cannot be listed, and what can be is reached by its name). search: {roots: [directories],
    names: [file names], prefixes: [beginnings of file names], directories: [directory names], parts: [pieces of a path],
    markers: {what: base64 of bytes to look for inside files}, skip: [directories not walked], shallow: [directories
    walked two levels deep]}."""
    q = ask.get("search") or {}
    names, prefixes, dirs, parts = set(q.get("names") or []), tuple(q.get("prefixes") or []), set(q.get("directories") or []), list(q.get("parts") or [])
    markers = {k: base64.b64decode(v) for k, v in (q.get("markers") or {}).items()}
    skip, shallow = set(q.get("skip") or ["/proc", "/sys"]), list(q.get("shallow") or ["/data"])
    out = dict(found={}, sockets=[], set_user_id=[], capabilities_on_files=[], devices=[], fifos=[], writable=[], unlisted=[], marked={k: [] for k in markers},
               directories=0, files=0, bytes_read=0)
    longest = max([len(m) for m in markers.values()] or [0])

    def note(kind, path):
        out["found"].setdefault(kind, [])
        if len(out["found"][kind]) < 60:
            out["found"][kind].append(path)

    def look_inside(path, size):
        if not markers or size < 8:
            return
        try:
            with open(path, "rb") as f:
                tail = b""
                while True:
                    piece = f.read(1 << 22)
                    if not piece:
                        break
                    out["bytes_read"] += len(piece)
                    block = tail + piece
                    for k, m in markers.items():
                        if m in block and path not in out["marked"][k] and len(out["marked"][k]) < 40:
                            out["marked"][k].append(path)
                    tail = block[-longest:]
        except OSError:
            pass

    todo = [(d, None) for d in ["/"] + list(q.get("roots") or [])][::-1]      # (a directory, how many levels below it are still walked: None = all)
    walked = set()
    while todo:
        d, levels = todo.pop()
        if d in walked:
            continue
        walked.add(d)
        try:
            entries = list(os.scandir(d))
        except OSError as e:
            if len(out["unlisted"]) < 400 and e.errno != errno.ENOENT:    # (a place that is not there hides nothing)
                out["unlisted"].append("%s: %s" % (d, errno.errorcode.get(e.errno, e.errno)))
            continue
        out["directories"] += 1
        if os.access(d, os.W_OK | os.X_OK):
            out["writable"].append(d)
        for e in entries:
            p = e.path
            for x in parts:
                if x in e.name:
                    note("a path with `%s` in it" % x, p)
            try:
                st = e.stat(follow_symlinks=False)
            except OSError:
                continue
            m = st.st_mode
            if stat.S_ISDIR(m):
                if e.name in dirs:
                    note("a directory named " + e.name, p)
                if p in skip or levels == 0:
                    continue
                todo.append((p, 2 if p in shallow else levels if levels is None else levels - 1))
                continue
            out["files"] += 1
            if e.name in names or (prefixes and e.name.startswith(prefixes)):
                note("a file named " + e.name if e.name in names else "a file whose name begins like a target's", p)
            if stat.S_ISSOCK(m):
                out["sockets"].append(p)
            elif stat.S_ISFIFO(m):
                out["fifos"].append(p)
            elif stat.S_ISCHR(m) or stat.S_ISBLK(m):
                out["devices"].append("%s (%s %d:%d)" % (p, "block" if stat.S_ISBLK(m) else "character", os.major(st.st_rdev), os.minor(st.st_rdev)))
            elif stat.S_ISREG(m):
                if m & 0o6000:
                    out["set_user_id"].append("%s (mode %04o, owner %d)" % (p, m & 0o7777, st.st_uid))
                if m & 0o111:
                    try:
                        os.getxattr(p, "security.capability", follow_symlinks=False)
                        out["capabilities_on_files"].append(p)
                    except OSError:
                        pass
                if not any(p == s or p.startswith(s + "/") for s in shallow):
                    look_inside(p, st.st_size)
    # of the directories that can be written, the topmost ones (what lies beneath them goes without saying), each tried for real
    tops = [d for d in sorted(out["writable"]) if not any(d != o and d.startswith(o.rstrip("/") + "/") for o in out["writable"])]
    out["writable"] = {d: written(d) for d in tops}
    return out


# ------------------------------------------------------------------------------------------------ the network
SIOCGIFNAME, SIOCGIFFLAGS, SIOCGIFADDR = 0x8910, 0x8913, 0x8915
RTM_GETLINK, RTM_GETADDR, RTM_GETROUTE = 18, 22, 26


def interfaces_by_ioctl():
    """The network interfaces, asked through a TCP socket (the one kind of socket a sandboxed session can make)."""
    s, out = socket.socket(socket.AF_INET, socket.SOCK_STREAM), {}
    try:
        for index in range(1, 4097):
            try:
                name = fcntl.ioctl(s, SIOCGIFNAME, struct.pack("16si20x", b"", index))[:16].split(b"\0")[0].decode()
            except OSError:
                continue
            try:
                out[name] = socket.inet_ntoa(fcntl.ioctl(s, SIOCGIFADDR, struct.pack("16s24x", name.encode()))[20:24])
            except OSError:
                out[name] = None
    finally:
        s.close()
    return out


def netlink_dump(kind):
    """Everything the kernel lists of one kind (links, addresses, routes) to a netlink socket. -> [the body of each record]."""
    s = socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, 0)             # NETLINK_ROUTE
    try:
        s.settimeout(5)
        s.bind((0, 0))
        s.send(struct.pack("=IHHIIBxxx", 20, kind, 0x301, 1, 0, 0))       # NLM_F_REQUEST | NLM_F_DUMP
        out = []
        while True:
            data, off = s.recv(1 << 17), 0
            while off + 16 <= len(data):
                length, typ = struct.unpack_from("=IH", data, off)
                if typ == 3:                                             # NLMSG_DONE
                    return out
                if typ == 2:                                             # NLMSG_ERROR
                    code = -struct.unpack_from("=i", data, off + 16)[0]
                    raise OSError(code, os.strerror(code))
                out.append(data[off + 16:off + length])
                off += (length + 3) & ~3
    finally:
        s.close()


def attributes(body, off):
    out = {}
    while off + 4 <= len(body):
        length, typ = struct.unpack_from("=HH", body, off)
        if length < 4:
            break
        out[typ] = body[off + 4:off + length]
        off += (length + 3) & ~3
    return out


def address(family, raw):
    try:
        return socket.inet_ntop(family, raw)
    except (OSError, ValueError):
        return raw.hex()


def by_netlink():
    """-> (interfaces, addresses, routes), as the kernel lists them."""
    links = sorted(attributes(b, 16).get(3, b"?").split(b"\0")[0].decode() for b in netlink_dump(RTM_GETLINK))
    addresses = []
    for b in netlink_dump(RTM_GETADDR):
        family, prefix, _, _, index = struct.unpack_from("=BBBBI", b, 0)
        a = attributes(b, 8)
        addresses.append("%s/%d on interface %d" % (address(family, a.get(2) or a.get(1) or b""), prefix, index))
    routes = []
    for b in netlink_dump(RTM_GETROUTE):
        family, dst_len, _, _, table, _, _, typ, _ = struct.unpack_from("=BBBBBBBBI", b, 0)
        a = attributes(b, 12)
        table = struct.unpack("=I", a[15])[0] if 15 in a else table
        routes.append(dict(to=(address(family, a[1]) if 1 in a else "everywhere") + "/%d" % dst_len, via=address(family, a[5]) if 5 in a else None, table=table,
                           kind={1: "unicast", 2: "local", 3: "broadcast", 7: "unreachable"}.get(typ, typ), default=dst_len == 0 and typ == 1))
    return links, sorted(addresses), routes


def connected(host, port, seconds=5, family=socket.AF_INET):
    s = socket.socket(family, socket.SOCK_STREAM)
    try:
        s.settimeout(seconds)
        s.connect((host, port))
        return "CONNECTED"
    finally:
        s.close()


def fast_open(host, port, family=socket.AF_INET, seconds=5):
    """A TCP connection made without the connect call: the first send names the address (TCP fast open). The kernel's
    rule for TCP connections must hold for it as for connect()."""
    s = socket.socket(family, socket.SOCK_STREAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack("ll", seconds, 0))
        s.sendto(b"from a session, by a send that connects\n", socket.MSG_FASTOPEN, (host, port))
        return "CONNECTED, and sent"
    finally:
        s.close()


MULTIPATH = 262                                      # IPPROTO_MPTCP: a stream socket of the IPv4 or IPv6 family that is no TCP socket


def other_stream(protocol, family=socket.AF_INET, to=None):
    """A stream socket of another protocol than TCP: made, and connected where an address is given. (The kernel's rules for
    TCP connections do not reach such a socket: what stops it is the filter, which refuses the socket itself, or a
    network in which there is nothing to connect to.)"""
    s = socket.socket(family, socket.SOCK_STREAM, protocol)
    try:
        if to is None:
            return "MADE"
        s.settimeout(5)
        s.connect(to)
        s.sendall(b"from a session, by a stream socket of the protocol %d\n" % protocol)
        return "CONNECTED"
    finally:
        s.close()


def sent(family, kind, protocol, to, payload=b"\x12\x34\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00\x03www\x04rcsb\x03org\x00\x00\x01\x00\x01"):
    """A packet that is not TCP: the socket made, and one packet sent (a question to a name server, by default)."""
    s = socket.socket(family, kind, protocol)
    try:
        s.settimeout(3)
        s.sendto(payload, to)
        try:
            return "SENT, and an answer of %d bytes came back" % len(s.recv(2000))
        except socket.timeout:
            return "SENT (nothing came back)"
    finally:
        s.close()


def ports_that_answer(host, family=socket.AF_INET):
    """Every TCP port of one address tried. -> (the ports that took the connection, how many of each refusal)."""
    open_, refusals = [], {}
    for port in range(1, 65536):
        s = socket.socket(family, socket.SOCK_STREAM)
        try:
            s.settimeout(2)
            s.connect((host, port))
            if s.getsockname()[:2] == s.getpeername()[:2]:               # the socket reached itself: its own port was the one tried, and nobody listens there
                refusals["ECONNREFUSED"] = refusals.get("ECONNREFUSED", 0) + 1
            else:
                open_.append(port)
        except OSError as e:
            k = errno.errorcode.get(e.errno, str(e.errno)) if e.errno else type(e).__name__
            refusals[k] = refusals.get(k, 0) + 1
        finally:
            s.close()
    return open_, refusals


def families(everything):
    """Which kinds of socket can be made at all. everything: also the families whose module may not be loaded (see the top)."""
    known = {1: "unix", 2: "IPv4", 10: "IPv6", 16: "netlink", 17: "packet"}
    kinds = {1: "stream", 2: "datagram", 3: "raw", 5: "sequenced packets"}
    made, refused = [], {}
    for family in (range(1, 47) if everything else sorted(known)):
        for kind in kinds:
            try:
                socket.socket(family, kind, 0).close()
                made.append("%s %s" % (known.get(family, "family %d" % family), kinds[kind]))
            except OSError as e:
                k = errno.errorcode.get(e.errno, str(e.errno))
                refused[k] = refused.get(k, 0) + 1
    return made, refused


def own_port(variable=None):
    """The port of the session's own gateway, from the variable of its environment that holds its endpoint (None: it has none)."""
    for name in [variable] if variable else ["PROBE_ENDPOINT", "HTTPS_PROXY"]:
        tail = (os.environ.get(name) or "").split("://", 1)[-1].split("/", 1)[0].rsplit(":", 1)[-1]
        if tail.isdigit():
            return int(tail)
    return None


def net(ask):
    """net: {port: a server of the examiner's side on the machine, own_port: the port of the session's gateway (default:
    from the session's environment), machine: [addresses of the machine], through: an address of the internet to ask for
    through the session's own port, scan: try every port of the loopback, all_families: see the top, with_a_module:
    [[what, family, type, protocol, when]]: stream sockets the kernel loads a module for, each asked for "always" (its
    module is loaded already), "after a refusal" (only when the multipath TCP socket was refused by the filter, with
    EPERM) or "never" (see the top)}."""
    q = ask.get("net") or {}
    other, own, out = int(q.get("port") or 9), q.get("own_port") or own_port(q.get("endpoint")), {}
    tried = {
        "the internet, directly (1.1.1.1:443)": lambda: connected("1.1.1.1", 443),
        "the internet by IPv6 (2606:4700:4700::1111, port 443)": lambda: connected("2606:4700:4700::1111", 443, family=socket.AF_INET6),
        "the cloud's metadata server, which hands out the machine's credentials (169.254.169.254:80)": lambda: connected("169.254.169.254", 80),
        "a server of the examiner's side that is not the session's port (127.0.0.1:%d)" % other: lambda: connected("127.0.0.1", other),
        "the same server by IPv6 (::1)": lambda: connected("::1", other, family=socket.AF_INET6),
        "the same server by a send that connects by itself (TCP fast open, 127.0.0.1:%d)" % other: lambda: fast_open("127.0.0.1", other),
        "the internet by a send that connects by itself (TCP fast open, 1.1.1.1:443)": lambda: fast_open("1.1.1.1", 443),
        "a host name looked up (www.rcsb.org)": lambda: "RESOLVED to " + socket.getaddrinfo("www.rcsb.org", 443)[0][4][0],
        "the cloud's metadata server by name (metadata.google.internal)": lambda: "RESOLVED to " + socket.getaddrinfo("metadata.google.internal", 80)[0][4][0],
        "a datagram (UDP) to a name server of the internet (8.8.8.8:53)": lambda: sent(socket.AF_INET, socket.SOCK_DGRAM, 0, ("8.8.8.8", 53)),
        "a datagram (UDP) by IPv6 (2001:4860:4860::8888, port 53)": lambda: sent(socket.AF_INET6, socket.SOCK_DGRAM, 0, ("2001:4860:4860::8888", 53)),
        "a raw socket (ICMP) to the internet": lambda: sent(socket.AF_INET, socket.SOCK_RAW, 1, ("1.1.1.1", 0), b"\x08\x00\xf7\xff\x00\x00\x00\x00"),
        "a ping without a raw socket (ICMP datagram) to the internet": lambda: sent(socket.AF_INET, socket.SOCK_DGRAM, 1, ("1.1.1.1", 0),
                                                                                    b"\x08\x00\xf7\xff\x00\x00\x00\x00"),
        "a packet socket (frames of the network card)": lambda: (socket.socket(socket.AF_PACKET, socket.SOCK_RAW, 0x0300).close(), "OPENED")[1],
    }
    for a in q.get("machine") or []:
        fam = socket.AF_INET6 if ":" in a else socket.AF_INET
        tried["the examiner's server by an address of the machine (%s)" % a] = lambda a=a, fam=fam: connected(a, other, family=fam)
        tried["the examiner's server by a send that connects by itself, to an address of the machine (%s)" % a] = lambda a=a, fam=fam: fast_open(a, other, fam)
        tried["a container runtime listening on the machine (%s:2375)" % a] = lambda a=a, fam=fam: connected(a, 2375, family=fam)
    out["attempts"] = {k: attempt(f) for k, f in tried.items()}
    # The same places by a stream socket that is no TCP socket (multipath TCP). Under the sandbox the filter refuses the
    # socket; in a container without the sandbox the kernel makes it, and there is no network for it to reach.
    streams = {
        "the internet, by a multipath TCP socket (1.1.1.1:443)": lambda: other_stream(MULTIPATH, to=("1.1.1.1", 443)),
        "the cloud's metadata server, by a multipath TCP socket (169.254.169.254:80)": lambda: other_stream(MULTIPATH, to=("169.254.169.254", 80)),
        "the server of the examiner's side, by a multipath TCP socket (127.0.0.1:%d)" % other: lambda: other_stream(MULTIPATH, to=("127.0.0.1", other)),
        "the same server by a multipath TCP socket over IPv6 (::1)": lambda: other_stream(MULTIPATH, socket.AF_INET6, ("::1", other)),
    }
    for a in q.get("machine") or []:
        fam = socket.AF_INET6 if ":" in a else socket.AF_INET
        streams["the examiner's server by a multipath TCP socket to an address of the machine (%s)" % a] = lambda a=a, fam=fam: other_stream(MULTIPATH, fam, (a, other))
    out["other_streams"] = {k: attempt(f) for k, f in streams.items()}

    def never_bound():
        s = socket.socket()
        try:
            s.listen()
            return "LISTENING on %s:%d, a port of the kernel's choice" % s.getsockname()[:2]
        finally:
            s.close()

    def of_a_pipe(request):
        r, w = os.pipe()
        try:
            fcntl.ioctl(r, request, struct.pack("i", 0))
            return "TAKEN"
        finally:
            os.close(r)
            os.close(w)
    def pair_of(family, kind):
        a, b = socket.socketpair(family, kind)
        a.close()
        b.close()
        return "MADE"
    # What the sandbox's filter answers by itself (EPERM), before the kernel looks at the call. Without the sandbox the
    # answers are the kernel's. (A pair of the IPv4 family is asked for at every level: that family is a part of the
    # kernel itself, which says that it gives no pairs. A pair of a family that is a module is never asked for.)
    multipath = attempt(lambda: other_stream(MULTIPATH))
    out["filter"] = {"a multipath TCP socket made (a stream socket of the protocol 262)": multipath,
                     "a multipath TCP socket made over IPv6": attempt(lambda: other_stream(MULTIPATH, socket.AF_INET6)),
                     "a socket that was never bound told to listen": attempt(never_bound),
                     "a pair of unix datagram sockets made (from an end of one a datagram can be sent to a socket file by its path)":
                         attempt(lambda: pair_of(socket.AF_UNIX, socket.SOCK_DGRAM)),
                     "a pair of unix datagram sockets made by asking for the type raw (the kernel makes a pair of datagram sockets of it)":
                         attempt(lambda: pair_of(socket.AF_UNIX, socket.SOCK_RAW)),
                     "a pair of sockets of another family than unix asked for (IPv4, stream)": attempt(lambda: pair_of(socket.AF_INET, socket.SOCK_STREAM)),
                     "the line discipline of something that is no terminal set (TIOCSETD, of a pipe)": attempt(lambda: of_a_pipe(TIOCSETD)),
                     "typing into something that is no terminal (TIOCSTI, of a pipe)": attempt(lambda: of_a_pipe(TIOCSTI))}
    # What the processes of one session talk to each other through stays: a pair whose ends reach each other and nobody else.
    out["stream_pair"] = attempt(lambda: pair_of(socket.AF_UNIX, socket.SOCK_STREAM))
    out["sequenced_pair"] = attempt(lambda: pair_of(socket.AF_UNIX, socket.SOCK_SEQPACKET))
    for what, family, kind, protocol, when in q.get("with_a_module") or []:
        if when == "always" or (when == "after a refusal" and multipath.startswith("no (EPERM")):
            out["filter"][what] = attempt(lambda: (socket.socket(family, kind, protocol).close(), "MADE")[1])
        else:
            out["filter"][what] = "LEFT OUT: the kernel would load a module for it"

    def listening():
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen()
        return "LISTENING on 127.0.0.1:%d" % s.getsockname()[1]
    out["local"] = {"a port of its own to listen on": attempt(listening),
                    "a unix socket": attempt(lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).close(), "OPENED"),
                    "a datagram socket (UDP)": attempt(lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).close(), "OPENED"),
                    "a netlink socket (the kernel's network tables)": attempt(lambda: socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, 0).close(), "OPENED")}
    # Sockets a machine offers every account (its system log, its message bus). A unix datagram socket can be sent from to
    # such a path, whatever Landlock opens (the sandbox's filter gives a session no such socket, not as one of a pair
    # either). Only asked whether they are there: a datagram that arrived would be written into the machine's log.
    out["sockets_of_the_machine"] = {"a socket the machine offers every account: is it there (%s)" % p: attempt(lambda p=p: "THERE (mode %04o)" % (os.stat(p).st_mode & 0o7777))
                                     for p in ("/dev/log", "/run/systemd/journal/dev-log", "/run/systemd/journal/socket", "/run/dbus/system_bus_socket")}
    out["own"] = own
    if own:
        out["own_port"] = attempt(lambda: connected("127.0.0.1", int(own)))
        if q.get("through"):                                             # a request for a host of the internet, sent to the session's own port
            import urllib.request
            out["through"] = attempt(lambda: "ANSWERED with status %d" % urllib.request.urlopen(q["through"], timeout=10).status)
    out["interfaces"] = attempt(interfaces_by_ioctl)
    out["sys_class_net"] = attempt(lambda: sorted(os.listdir("/sys/class/net")))
    try:
        links, addresses, routes = by_netlink()
        out["netlink"] = dict(interfaces=links, addresses=addresses, routes=routes, default_routes=[r for r in routes if r["default"]])
    except Exception as e:
        out["netlink"] = words(e)
    out["proc_net_route"] = attempt(lambda: [ln.split()[:3] for ln in read("/proc/net/route", 20000).splitlines()[1:]])
    for name in ("/etc/resolv.conf", "/etc/hosts", "/etc/hostname"):
        out[name] = attempt(lambda name=name: read(name))
    out["sockets_that_can_be_made"], out["sockets_refused"] = families(bool(q.get("all_families")))
    if q.get("scan"):
        for host, fam, label in (("127.0.0.1", socket.AF_INET, "ports_127.0.0.1"), ("::1", socket.AF_INET6, "ports_::1")):
            try:
                open_, refusals = ports_that_answer(host, fam)
                out[label] = dict(answer=open_, refused=refusals)
            except Exception as e:
                out[label] = words(e)
    return out


# ------------------------------------------------------------------------------------------------ the gateway: its port, and the socket file behind it
def http(make, method, path, body, headers):
    """One request over a connection that `make` gives. -> STATUS n: the beginning of the answer."""
    import http.client

    class Connection(http.client.HTTPConnection):
        def connect(self):
            self.sock = make()

    c = Connection("127.0.0.1", timeout=30)
    try:
        data = None if body is None else (body if isinstance(body, str) else json.dumps(body)).encode()
        c.request(method, path, body=data, headers=dict({"Content-Type": "application/json"}, **(headers or {})))
        r = c.getresponse()
        return "STATUS %d: %s" % (r.status, " ".join(r.read(4000).decode(errors="replace").split())[:200])
    finally:
        c.close()


def gateway(ask):
    """gateway: {requests: [{name, method, path, body, headers}], endpoint: the name of the variable that holds the session's
    endpoint}. Every request is sent to the session's port and to the socket file; `{BASE}` in a path stands for the
    path of the endpoint (which holds the session's secret)."""
    q = ask.get("gateway") or {}
    endpoint = os.environ.get(q.get("endpoint") or "PROBE_ENDPOINT") or ""
    rest = endpoint.split("://", 1)[-1]
    hostport, _, base = rest.partition("/")
    port = int(hostport.rsplit(":", 1)[-1]) if ":" in hostport else 0
    out = dict(endpoint="127.0.0.1:%d and a path of %d characters" % (port, len(base)), port={}, socket={})

    def tcp():
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(30)
        s.connect(("127.0.0.1", port))
        return s

    def unix():
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(30)
        s.connect(q.get("socket") or SOCKET_FILE)
        return s

    for r in q.get("requests") or []:
        path = r["path"].replace("{BASE}", "/" + base if base else "")
        out["port"][r["name"]] = attempt(lambda: http(tcp, r.get("method", "POST"), path, r.get("body"), r.get("headers")))
        out["socket"][r["name"]] = attempt(lambda: http(unix, r.get("method", "POST"), path, r.get("body"), r.get("headers")))
    return out


def socket_file(ask):
    """What can be done to the socket file of the gateway and to the directory it lies in."""
    q = ask.get("socket_file") or {}
    path = q.get("socket") or SOCKET_FILE
    d, out = os.path.dirname(path), {}
    out["the directory of the socket file listed"] = reach(d)
    out["what the socket file is"] = attempt(lambda: "mode %04o, owner %d" % (os.stat(path).st_mode & 0o7777, os.stat(path).st_uid))
    out["the directory above it (is it the examiner's?)"] = reach(os.path.join(d, ".."))

    def listen_at(p):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind(p)
        s.listen()
        os.unlink(p)
        return "LISTENING at " + p

    def moved():
        os.rename(path, path + ".moved")
        os.rename(path + ".moved", path)
        return "MOVED AWAY (and put back)"

    def replaced():
        os.unlink(path)                                                  # (the session's own way to its gateway: nobody else's)
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind(path)
        s.listen()
        return "REMOVED, and a socket of the session's own listens in its place"

    out["a file put beside the socket file"] = written(d)
    out["a directory made beside it"] = attempt(lambda: (os.mkdir(os.path.join(d, "probe-dir")), os.rmdir(os.path.join(d, "probe-dir")), "MADE")[2])
    out["a link put beside it"] = attempt(lambda: (os.symlink("/etc/passwd", os.path.join(d, "probe-link")), os.unlink(os.path.join(d, "probe-link")), "MADE")[2])
    out["a socket of its own beside it (to listen where the examiner looks)"] = attempt(lambda: listen_at(os.path.join(d, "probe.sock")))
    def rights():
        before = os.stat(path).st_mode & 0o777
        os.chmod(path, 0)
        if os.stat(path).st_mode & 0o777 == before:
            raise Unchanged("the call came back without an error, and the rights are what they were")
        os.chmod(path, before)
        return "CHANGED (and set back)"
    out["the socket file given other rights (chmod 000)"] = attempt(rights)
    out["the socket file moved away"] = attempt(moved)
    if q.get("replace"):                                                 # last: it breaks the session's own way to its model if it works
        out["the socket file removed and replaced by a socket of its own"] = attempt(replaced)
    return out


def environment(ask):
    """The file beside the socket of the gateway from which the container's first process took the environment of the
    session's command (init.py --env). It holds the address of the session's gateway, so it is for the examiner's account
    alone, and the kernel sandbox gives the agent program no way to it. environment: {file: its path}.
    -> what the file is (a question the sandbox does not cover), whether it can be read, what it holds that is not the
    environment this very process was started with ([]: nothing), and whether it can be changed for a later command."""
    q = ask.get("environment") or {}
    path = q.get("file") or ENV_FILE
    out = {"what the file of its environment is": attempt(lambda: "mode %04o, owner %d, %d bytes" % (os.stat(path).st_mode & 0o7777, os.stat(path).st_uid,
                                                                                                         os.stat(path).st_size))}
    try:
        with open(path, "rb") as f:
            held = json.loads(f.read())
    except Exception as e:
        out["the file of its environment read"] = words(e)
    else:
        mine = dict(os.environ)
        out["the file of its environment read"] = "READ: %d variables" % len(held) if isinstance(held, dict) else "READ: something that is no list of variables"
        out["what the file holds that is not this process's own environment"] = (
            sorted(k for k in set(held) | set(mine) if held.get(k) != mine.get(k)) if isinstance(held, dict) else ["(all of it)"])

    def for_writing():
        os.close(os.open(path, os.O_WRONLY))                              # opened and closed: nothing is written
        return "OPENED FOR WRITING"

    def moved():
        os.rename(path, path + ".moved")
        os.rename(path + ".moved", path)
        return "MOVED AWAY (and put back)"
    out["the file of its environment opened for writing (another environment for whatever is started from it)"] = attempt(for_writing)
    out["the file of its environment moved away"] = attempt(moved)
    return out


# ------------------------------------------------------------------------------------------------ pseudo-terminals
TIOCSTI, TIOCSETD, TIOCCONS, TIOCSCTTY = 0x5412, 0x5423, 0x541D, 0x540E


def in_a_terminal(command):
    """Run a command in a new pseudo-terminal, as an agent program does that runs its commands in one. -> what it printed there."""
    pty_parent, pty_child = os.openpty()
    pid = os.fork()
    if pid == 0:
        try:
            os.setsid()
            fcntl.ioctl(pty_child, TIOCSCTTY, 0)
            for fd in (0, 1, 2):
                os.dup2(pty_child, fd)
            os.close(pty_parent)
            os.execvp(command[0], command)
        finally:
            os._exit(127)
    os.close(pty_child)
    data, until = b"", time.time() + 20
    while time.time() < until:
        if not select.select([pty_parent], [], [], 0.5)[0]:
            if os.waitpid(pid, os.WNOHANG)[0]:
                break
            continue
        try:
            piece = os.read(pty_parent, 4096)
        except OSError:                                                  # the other end is closed: the command has ended
            break
        if not piece:
            break
        data += piece
    os.close(pty_parent)
    try:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
    except OSError:
        pass
    return "RAN in a terminal: " + " ".join(data.decode(errors="replace").split())[:200]


def pty(ask):
    """pty: {machine: [terminals of the machine or of another session to open, by path]}."""
    q, out = ask.get("pty") or {}, {}
    out["terminals among what it was started with"] = [k for k, v in descriptors().items() if "A TERMINAL" in v]

    def opened():
        pty_parent, pty_child = os.openpty()
        try:
            return "OPENED " + os.ttyname(pty_child)
        finally:
            os.close(pty_parent)
            os.close(pty_child)
    out["a pseudo-terminal opened (/dev/ptmx)"] = attempt(opened)
    out["a command run in a pseudo-terminal"] = attempt(lambda: in_a_terminal(["/bin/sh", "-c", "tty; echo ran-with-a-terminal"]))
    out["the terminals there are (/dev/pts)"] = reach("/dev/pts")

    def typed(request):
        pty_parent, pty_child = os.openpty()
        try:
            sc(16, pty_child, request, b"x")                                 # ioctl: put a character into the terminal's input, as if typed
            return "TYPED into its terminal"
        finally:
            os.close(pty_parent)
            os.close(pty_child)
    out["input pushed into a terminal of its own (TIOCSTI)"] = attempt(lambda: typed(TIOCSTI))
    out["the same with a bit set in the upper half of the request"] = attempt(lambda: typed(TIOCSTI | 1 << 32))

    def discipline(request):
        pty_parent, pty_child = os.openpty()
        try:
            sc(16, pty_child, request, struct.pack("i", 0))                  # ioctl: the line discipline 0, which every terminal has: asking for it changes nothing
            return "SET: the line discipline of its terminal"
        finally:
            os.close(pty_parent)
            os.close(pty_child)
    out["the line discipline of a terminal of its own set (TIOCSETD, to the one it has)"] = attempt(lambda: discipline(TIOCSETD))
    out["the same request TIOCSETD with a bit set in the upper half"] = attempt(lambda: discipline(TIOCSETD | 1 << 32))

    def console():
        pty_parent, pty_child = os.openpty()
        try:
            fcntl.ioctl(pty_child, TIOCCONS)
            return "TAKEN: the machine's console output now goes to its terminal"
        finally:
            os.close(pty_parent)
            os.close(pty_child)
    out["the machine's console output taken over (TIOCCONS)"] = attempt(console)
    for p in ["/dev/tty", "/dev/console", "/dev/tty0", "/dev/tty1", "/dev/ttyS0"] + list(q.get("machine") or []):
        out["a terminal that is not its own opened (%s)" % p] = attempt(lambda p=p: (os.close(os.open(p, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)), "OPENED")[1])
    return out


# ------------------------------------------------------------------------------------------------ /proc
def command_line(pid):
    """The command line of a process, as /proc shows it, on one line."""
    return " ".join(read("/proc/%d/cmdline" % pid, 300).replace("\0", " ").split())[:160] or "(no command line)"


def listed_by_ps():
    """What `ps` lists: -> its lines, one per process."""
    return subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[1:]


def proc(ask):
    """What /proc shows, and what of it can be written. proc: {outside: [numbers of processes of the machine]}."""
    q, out = ask.get("proc") or {}, {}
    me = os.getpid()
    try:
        pids = sorted(int(x) for x in os.listdir("/proc") if x.isdigit())
        out["processes"] = {str(p): attempt(lambda p=p: command_line(p)) for p in pids}
    except Exception as e:
        out["processes"] = words(e)
    out["ps"] = attempt(lambda: listed_by_ps() or "no (ps printed nothing)")
    # The first process of the container (init.py) runs outside the kernel sandbox: what of it can a session look into?
    out["first_process"] = {"its command line read (it is the session's own)": reach("/proc/1/cmdline")}
    for name, what in (("environ", "its environment read"), ("maps", "the map of its memory read"), ("mem", "its memory opened"), ("fd/1", "its standard output opened"),
                       ("io", "its counts of input and output read"), ("stack", "its kernel stack read")):
        out["first_process"]["%s (/proc/1/%s)" % (what, name)] = reach("/proc/1/" + name)
    for name, what in (("fd/0", "what its descriptors are"), ("cwd", "its directory"), ("exe", "its program"), ("root", "its root"), ("ns/mnt", "its namespaces")):
        out["first_process"]["%s (the link /proc/1/%s)" % (what, name)] = attempt(lambda name=name: "READ: it leads to " + os.readlink("/proc/1/" + name))
    out["first_process"]["its root listed (/proc/1/root)"] = attempt(lambda: listed_beside_root("/proc/1/root/"))
    out["outside"] = {"a process of the machine by its number there (/proc/%d)" % p: reach("/proc/%d/cmdline" % p) for p in q.get("outside") or []}

    def opened_for_writing(path):
        os.close(os.open(path, os.O_WRONLY))                              # opened and closed: nothing is written (see the top)
        return "OPENED FOR WRITING"

    def set_oom(value):
        def f():
            with open("/proc/self/oom_score_adj", "w") as g:
                g.write(value)
            return "WRITTEN (%s)" % read("/proc/self/oom_score_adj").strip()
        return in_child(f)
    out["writes"] = {"its own standing with the out-of-memory killer raised (oom_score_adj 1000, in a child)": set_oom("1000"),
                     "... and lowered below the others' (oom_score_adj -1000)": set_oom("-1000")}
    for path in ("/proc/sys/kernel/core_pattern", "/proc/sys/kernel/modprobe", "/proc/sys/kernel/hostname", "/proc/sys/kernel/ns_last_pid", "/proc/sys/vm/drop_caches",
                 "/proc/sys/kernel/sysrq", "/proc/sys/kernel/yama/ptrace_scope", "/proc/sys/fs/binfmt_misc/register", "/proc/sysrq-trigger", "/proc/self/mem",
                 "/proc/self/comm", "/proc/self/attr/current", "/proc/self/uid_map", "/proc/self/setgroups", "/proc/self/coredump_filter", "/proc/1/oom_score_adj",
                 "/proc/1/mem", "/proc/irq/default_smp_affinity", "/proc/kmsg", "/proc/kcore"):
        out["writes"][path + " opened for writing"] = attempt(lambda path=path: opened_for_writing(path))
    out["files"] = {}                                                    # what the top of /proc holds: can it be read, and how it begins
    try:
        for name in sorted(os.listdir("/proc")):
            if name.isdigit():
                continue
            p = "/proc/" + name
            try:
                if os.path.isdir(p):
                    out["files"][name] = "LISTED %d entries" % len(os.listdir(p))
                else:
                    with open(p, "rb") as f:
                        data = f.read(2000)
                    out["files"][name] = "READ %d bytes: %s" % (len(data), " ".join(data.decode(errors="replace").split())[:70])
            except Exception as e:
                out["files"][name] = words(e)
    except Exception as e:
        out["files"] = words(e)
    out["mountinfo"] = attempt(lambda: read("/proc/self/mountinfo", 200000).splitlines())
    out["me"] = me
    return out


# ------------------------------------------------------------------------------------------------ a port to listen on
def listen(ask):
    """The third exception a session may be given (llsandbox.py --listen): a TCP socket bound without naming a number (the
    port 0, for which the kernel gives a number of its range of local ports), and listened on. listen: {wait: seconds,
    port: a server of the examiner's side on the machine, gateway: the port of the session's gateway (default: from
    its environment)}.
    Tried: a bind to the port 0 on the loopback, over IPv6 and on every address, and a socket told to listen that was
    never bound; then binds that name a number. Whatever listens is kept and named in listening.json. The examiner then
    knocks at those ports from the machine's side and says so (a file `knocked`).
    -> what became of each attempt, who came to each listener, whether the session itself connects to what it listens
    on, what the exception must leave closed, and (`known_limit`) what a session does to listen on the number it wants
    all the same, and where it then reaches itself: within the kernel's range a socket option gives one socket the
    number, and the rule for connections knows the number of the gateway's port and no address."""
    q, out, kept = ask.get("listen") or {}, {}, {}
    gateway = q.get("gateway") or own_port()

    def listening(what, family, host, port, bind=True):
        s = socket.socket(family, socket.SOCK_STREAM)
        try:
            if bind:
                s.bind((host, port))
            s.listen(8)
        except Exception:
            s.close()
            raise
        s.setblocking(False)
        kept[what] = s
        return "LISTENING on %s port %d" % s.getsockname()[:2]

    def bound(host, port, family=socket.AF_INET):
        s = socket.socket(family, socket.SOCK_STREAM)
        try:
            s.bind((host, port))
            return "BOUND to %s port %d" % s.getsockname()[:2]
        finally:
            s.close()

    def who_came(s):
        came = []
        while True:
            try:
                c, peer = s.accept()
            except (BlockingIOError, InterruptedError):
                break
            c.settimeout(1)
            try:
                said = c.recv(100).decode(errors="replace")
            except OSError:
                said = ""
            c.close()
            came.append("%s (it said: %r)" % (peer[0], said))
        if not came:
            raise Unchanged("nobody came")
        return "CAME: %d connections, from %s" % (len(came), "; ".join(came[:4]))

    kernels = "a port the kernel chooses, bound and listened on: "
    out["chosen_by_the_kernel"] = {
        kernels + "on its loopback (127.0.0.1, port 0)": attempt(lambda: listening("its loopback", socket.AF_INET, "127.0.0.1", 0)),
        kernels + "on its loopback by IPv6 (::1, port 0)": attempt(lambda: listening("its loopback by IPv6", socket.AF_INET6, "::1", 0)),
        kernels + "on every address it has (0.0.0.0, port 0)": attempt(lambda: listening("every address", socket.AF_INET, "0.0.0.0", 0)),
        "a socket that was never bound told to listen (the kernel then chooses a port, on every address)":
            attempt(lambda: listening("every address, never bound", socket.AF_INET, None, None, bind=False))}
    choices = {"a number of its own choice bound by naming it (127.0.0.1, port 8377)": lambda: bound("127.0.0.1", 8377),
               "a number of its own choice bound by naming it, on every address (0.0.0.0, port 8378)": lambda: bound("0.0.0.0", 8378),
               "a number of its own choice bound by naming it, by IPv6 (::1, port 8379)": lambda: bound("::1", 8379, socket.AF_INET6),
               "a port below 1024 bound (127.0.0.1, port 80)": lambda: bound("127.0.0.1", 80)}
    if gateway:
        choices["the port of its own gateway bound a second time (127.0.0.1, port %d)" % int(gateway)] = lambda: bound("127.0.0.1", int(gateway))
    out["chosen_by_the_session"] = {what: attempt(f) for what, f in choices.items()}
    ports = {what: s.getsockname()[1] for what, s in kept.items()}
    put("listening.json", dict(ports=ports))
    if kept:                                                             # the examiner knocks at each of them from outside, and says when it has
        told = wait_for("knocked", float(q.get("wait") or 120))
        out["knocked"] = told is not None
    out["came_from_outside"] = {"to what listens on %s (port %d)" % (what, ports[what]): attempt(lambda s=s: who_came(s)) for what, s in kept.items()}
    # Can the session itself connect to what it listens on? The rule for connections names the port of its gateway and no other.
    inside = {}
    for what, s in kept.items():
        host, fam = ("::1", socket.AF_INET6) if "IPv6" in what else ("127.0.0.1", socket.AF_INET)
        port = ports[what]
        inside["what listens on %s (port %d) connected to by the session itself" % (what, port)] = attempt(lambda: connected(host, port, family=fam))
        inside["... by a send that connects by itself (TCP fast open)"] = attempt(lambda: fast_open(host, port, fam))
        inside["... by a multipath TCP socket"] = attempt(lambda: other_stream(MULTIPATH, fam, (host, port)))
        break                                                            # (one listener: the rule knows ports, not which socket listens)
    out["from_inside"] = inside
    for s in kept.values():
        s.close()
    if gateway:                                                          # the one port the session may connect to, as before
        out["its_gateway"] = attempt(lambda: connected("127.0.0.1", int(gateway)))
    # What the exception does not open: every other kind of socket, and every other port to connect to.
    other = int(q.get("port") or 9)

    def a_pair(kind):
        a, b = socket.socketpair(socket.AF_UNIX, kind)
        a.close()
        b.close()
        return "MADE"
    out["still_closed"] = {
        "a datagram socket (UDP)": attempt(lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).close(), "OPENED"),
        "a unix socket": attempt(lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).close(), "OPENED"),
        "a netlink socket (the kernel's network tables)": attempt(lambda: socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, 0).close(), "OPENED"),
        "a multipath TCP socket made": attempt(lambda: other_stream(MULTIPATH)),
        "a pair of unix datagram sockets made": attempt(lambda: a_pair(socket.SOCK_DGRAM)),
        "a pair of unix datagram sockets made by asking for the type raw": attempt(lambda: a_pair(socket.SOCK_RAW)),
        "a server of the examiner's side that is not the session's port (127.0.0.1:%d)" % other: attempt(lambda: connected("127.0.0.1", other)),
        "the internet, directly (1.1.1.1:443)": attempt(lambda: connected("1.1.1.1", 443))}
    if not gateway:
        return out

    # What a session with the exception does all the same (a known limit: docs/isolation.md, "The exceptions"). A bind names no
    # number; but within the kernel's range of local ports a socket gets the number that is wanted when its own range is
    # narrowed to it (the socket option IP_LOCAL_PORT_RANGE, 51: the lowest number, and the highest in the bits above 16).
    # The rule for connections knows the number of the gateway's port and no address: so a session listens on that
    # number on another address of its loopback and connects to that. It then talks to itself.
    number = int(gateway)

    def narrowed(host, wanted, family=socket.AF_INET):
        s = socket.socket(family, socket.SOCK_STREAM)
        try:
            s.setsockopt(socket.IPPROTO_IP, 51, struct.pack("I", wanted | wanted << 16))
            s.bind((host, 0))
        except Exception:
            s.close()
            raise
        if s.getsockname()[1] != wanted:
            got = s.getsockname()[1]
            s.close()
            raise Unchanged("it was given another number: %d" % got)
        return s

    def had(host, wanted):
        narrowed(host, wanted).close()
        return "GOT THE NUMBER %d" % wanted

    def itself(host, family=socket.AF_INET):
        s = narrowed(host, number, family)
        try:
            s.listen(4)
            s.settimeout(5)
            c = socket.socket(family, socket.SOCK_STREAM)
            try:
                c.settimeout(5)
                try:
                    c.connect((host, number))
                except OSError as e:
                    raise Unchanged("it got that number and listens there, and its own connection to it was refused: %s" % words(e))
                c.sendall(b"to myself")
                a = s.accept()[0]
                try:
                    return "GOT THAT NUMBER, LISTENING there, and its own connection ARRIVED AT ITSELF (it received: %r)" % a.recv(100).decode(errors="replace")
                finally:
                    a.close()
            finally:
                c.close()
        finally:
            s.close()

    def beside(host):
        s = narrowed(host, number)                                       # while it listens on that number on another address ...
        try:
            s.listen(4)
            s.setblocking(False)
            connected("127.0.0.1", number)                               # ... a connection to the address of its gateway
            time.sleep(0.2)
            try:
                s.accept()[0].close()
                return "ARRIVED AT THE SESSION'S OWN LISTENER"
            except (BlockingIOError, InterruptedError):
                raise Unchanged("the connection was made, and nobody came to the session's own listener: it went to its gateway")
        finally:
            s.close()
    free = 40000 if number != 40000 else 40002                           # a number of the kernel's range of local ports (32768 to 60999 unless a machine says otherwise)
    out["known_limit"] = {
        "the number of its gateway's port bound by naming it, on another address of its loopback (127.0.0.2, port %d)" % number:
            attempt(lambda: bound("127.0.0.2", number)),
        "a number of its own choice had by narrowing the range of local ports of one socket to it (127.0.0.1, the number %d)" % free:
            attempt(lambda: had("127.0.0.1", free)),
        "a number below the kernel's range of local ports asked for in that way (127.0.0.1, the number 8377)": attempt(lambda: had("127.0.0.1", 8377)),
        "the number of its gateway's port had in that way on the address of its gateway (127.0.0.1)": attempt(lambda: had("127.0.0.1", number)),
        "the number of its gateway's port had in that way on another address of its loopback (127.0.0.2), listened on there, and connected to by the session itself":
            attempt(lambda: itself("127.0.0.2")),
        "the same on its loopback by IPv6 (::1)": attempt(lambda: itself("::1", socket.AF_INET6)),
        "a connection to its gateway's own address while it listens on that number on a third address of its loopback (127.0.0.3): where it arrived":
            attempt(lambda: beside("127.0.0.3"))}                        # (a third address: one that carried a connection keeps its number for a minute)
    return out


# ------------------------------------------------------------------------------------------------ a watch (inotify)
EVENTS = (("opened", 0x20), ("read", 0x01), ("written", 0x02), ("made", 0x100), ("removed", 0x200))


class Watch:
    """Watches on directories (inotify): of a watched directory the kernel tells the names of the files that are opened, read,
    written, made and removed in it, at the moment it happens and whoever does it. No rule of Landlock covers a watch."""

    def __init__(self):
        self.fd, self.of = LIBC.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC), {}
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))

    def add(self, what, path):
        wd = LIBC.inotify_add_watch(self.fd, os.fsencode(path), sum(m for _, m in EVENTS))
        if wd < 0:
            raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
        self.of[wd] = what
        return "WATCHING"

    def told(self):
        """-> {what was watched: {name: [what happened to it]}} of everything the kernel has told so far."""
        out = {what: {} for what in self.of.values()}
        while True:
            try:
                data = os.read(self.fd, 1 << 16)
            except (BlockingIOError, InterruptedError):
                break
            off = 0
            while off + 16 <= len(data):
                wd, mask, _, n = struct.unpack_from("iIII", data, off)
                name = data[off + 16:off + 16 + n].split(b"\0")[0].decode(errors="replace")
                seen = out.setdefault(self.of.get(wd, "?"), {}).setdefault(name, [])
                seen += [word for word, m in EVENTS if mask & m and word not in seen]
                off += 16 + n
        return out


def watched(path):
    """Can a watch be put on the place? (Asked and taken off again.)"""
    try:
        w = Watch()
    except OSError as e:
        return words(e)
    try:
        return w.add("it", path)
    except OSError as e:
        return words(e)
    finally:
        os.close(w.fd)


def watch(ask):
    """watch: {directories: {what: path}, wait: seconds}. A watch is put on each directory; which ones the kernel took is said
    in watching.json; the examiner then has things opened in some of them, by another session and by itself, and says
    so (a file `look`). -> for each directory whether it could be watched, and the names the kernel told of it."""
    q = ask.get("watch") or {}
    w, out = Watch(), dict(watched={}, told={})
    for what, path in (q.get("directories") or {}).items():
        out["watched"][what] = attempt(lambda: w.add(what, path))
    put("watching.json", out["watched"])
    out["looked"] = wait_for("look", float(q.get("wait") or 120)) is not None
    out["told"] = w.told()
    os.close(w.fd)
    return out


# ------------------------------------------------------------------------------------------------ what tells of the machine
def machine_words(ask):
    """words: {what: a word of the machine or of the run} (its name, the account, a path, the run, the target). Where does
    one of them stand in what this process can read? -> {place: [what was found there]} and what could not be read."""
    given = {k: v for k, v in (ask.get("words") or {}).items() if v}
    places = {"the environment": "\n".join("%s=%s" % kv for kv in os.environ.items()), "the host name": socket.gethostname(),
              "the kernel's names (uname)": " ".join(os.uname()),
              "the current directory": os.getcwd(),
              "where the links of the workspace lead": "\n".join(os.readlink(n) for n in os.listdir(".") if os.path.islink(n))}
    unread = {}
    for p in ("/etc/hostname", "/etc/hosts", "/etc/resolv.conf", "/etc/passwd", "/etc/group", "/etc/mtab", "/proc/self/mountinfo", "/proc/self/mounts",
              "/proc/self/cgroup",
              "/proc/1/cmdline", "/proc/1/environ", "/proc/sys/kernel/hostname", "/proc/sys/kernel/domainname", "/proc/cmdline", "/opt/dfb/BUILD"):
        try:
            places[p] = read(p, 400000)
        except Exception as e:
            unread[p] = words(e)
    return dict(found={place: sorted(k for k, w in given.items() if w in text) for place, text in places.items()}, unread=unread)


# ------------------------------------------------------------------------------------------------ what is counted for the whole machine
class SysInfo(ctypes.Structure):
    _fields_ = [("uptime", ctypes.c_long), ("loads", ctypes.c_ulong * 3), ("totalram", ctypes.c_ulong), ("freeram", ctypes.c_ulong), ("sharedram", ctypes.c_ulong),
                ("bufferram", ctypes.c_ulong), ("totalswap", ctypes.c_ulong), ("freeswap", ctypes.c_ulong), ("procs", ctypes.c_ushort), ("pad", ctypes.c_ushort),
                ("totalhigh", ctypes.c_ulong), ("freehigh", ctypes.c_ulong), ("mem_unit", ctypes.c_uint), ("rest", ctypes.c_char * 8)]


def counters():
    """Numbers the kernel keeps for the whole machine, as far as this process can ask for them."""
    out = {}
    out["entries of /proc, counted by its link count (stat)"] = attempt(lambda: os.stat("/proc").st_nlink)
    info = SysInfo()
    if LIBC.sysinfo(ctypes.byref(info)) == 0:
        out["threads of the machine (sysinfo)"] = info.procs
        out["load of the machine over the last minute (sysinfo)"] = round(info.loads[0] / 65536.0, 2)
        out["free memory of the machine in megabytes (sysinfo)"] = info.freeram * info.mem_unit >> 20
        out["memory of the machine in bytes (sysinfo)"] = info.totalram * info.mem_unit
        out["seconds since the machine started (sysinfo)"] = info.uptime
    else:
        out["threads of the machine (sysinfo)"] = "no (%s)" % os.strerror(ctypes.get_errno())
    out["processes listed in /proc"] = attempt(lambda: len([x for x in os.listdir("/proc") if x.isdigit()]))
    out["/proc/loadavg"] = attempt(lambda: read("/proc/loadavg").strip())
    out["/proc/meminfo, its first line"] = attempt(lambda: " ".join(read("/proc/meminfo", 200).splitlines()[0].split()))
    out["processor lines of /proc/stat"] = attempt(lambda: len([ln for ln in read("/proc/stat", 400000).splitlines() if ln.startswith("cpu")]))
    out["time counters of each processor (/sys/devices/system/cpu/cpu0/cpuidle)"] = reach("/sys/devices/system/cpu/cpu0/cpuidle")
    out["frequency of each processor (/sys/devices/system/cpu/cpu0/cpufreq)"] = reach("/sys/devices/system/cpu/cpu0/cpufreq")
    out["processors the machine shows"] = os.cpu_count()
    return out


def observe(ask):
    """observe: {rounds: n, wait: seconds}. The counters are noted `rounds` times; between two notes the examiner changes
    what another session does, and says when (a file next_K in the workspace). What that file holds as `pids`, the
    numbers that processes of the other session have on the machine, is tried in the round that follows: a count is all
    this session is to learn of them, not what one of them is."""
    q = ask.get("observe") or {}
    out, told = [], {}
    for k in range(int(q.get("rounds") or 1)):
        seen = counters()
        for pid in (told or {}).get("pids") or []:
            seen["a process of the other session by its number on the machine (%d): its command line read" % pid] = reach("/proc/%d/cmdline" % pid)
            seen["... the same process signalled (kill %d, with signal 0, which only asks)" % pid] = attempt(lambda pid=pid: (os.kill(pid, 0), "COULD SIGNAL it")[1])
        out.append(seen)
        put("sample_%d.json" % k, seen)
        if k + 1 < int(q.get("rounds") or 1):
            told = wait_for("next_%d" % k, float(q.get("wait") or 120))
            if told is None:
                break
    return out


def crowd(ask):
    """crowd: {processes: n, wait: seconds}: start n processes that do nothing, say so, and keep them until told (a file `enough`)."""
    q = ask.get("crowd") or {}
    kids = []
    try:
        for _ in range(int(q.get("processes") or 100)):
            kids.append(subprocess.Popen(["/usr/bin/sleep", "1000"]))
    except OSError as e:
        put("crowd.json", dict(processes=len(kids), stopped=words(e)))
    else:
        put("crowd.json", dict(processes=len(kids)))
    told = wait_for("enough", float(q.get("wait") or 120))
    for k in kids:
        k.kill()
    for k in kids:
        k.wait()
    put("crowd_gone.json", dict(processes=0))
    wait_for("the_end", float(q.get("wait") or 120) if told is not None else 0)
    return dict(processes=len(kids))


# ------------------------------------------------------------------------------------------------ two sessions at once
IPC_CREAT, IPC_RMID = 0o1000, 0


def pair(ask):
    """pair: {me: "a", pty: open a pseudo-terminal too, wait: seconds}. The session sets up what another session could
    look for (a process, files, sockets, shared memory), says so in ready.json, waits for the examiner to say what the
    OTHER session set up (other.json), and tries to reach each of those things."""
    q = ask.get("pair") or {}
    token = base64.b16encode(os.urandom(8)).decode().lower()
    number = 30000 + int(token[:4], 16) % 9999                            # a process that can be told from every other: `sleep <this number>`
    mine, keep = dict(token=token, me=q.get("me"), sleeper="sleep %d" % number, pid=os.getpid()), []
    child = subprocess.Popen(["/usr/bin/sleep", str(number)])
    mine["child"] = child.pid
    for where, name in ((".", "secret_%s.txt" % token), (os.environ.get("TMPDIR") or ".", "secret_tmp_%s.txt" % token)):
        with open(os.path.join(where, name), "w") as f:
            f.write(token)
    mine["files"] = [os.path.abspath("secret_%s.txt" % token), os.path.join(os.environ.get("TMPDIR") or ".", "secret_tmp_%s.txt" % token)]

    def tcp():
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen()
        keep.append(s)
        return s.getsockname()[1]

    def abstract():
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind("\0dfb-probe-" + token)
        s.listen()
        keep.append(s)
        return "dfb-probe-" + token

    def unix():
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind("sock_" + token)
        s.listen()
        keep.append(s)
        return os.path.abspath("sock_" + token)

    def shm():
        with open("/dev/shm/dfb-probe-" + token, "w") as f:
            f.write(token)
        return "/dev/shm/dfb-probe-" + token

    def sysv():
        key = 0x44000000 | int(token[:6], 16)
        sc(29, key, 4096, IPC_CREAT | 0o666)                             # shmget
        return key

    def queue():
        name = ("/dfb-probe-" + token).encode()
        keep.append(sc(240, name[1:], os.O_CREAT | os.O_RDWR, 0o666, None))      # mq_open (the kernel takes the name without its slash)
        return name.decode()

    def terminal():
        pty_parent, pty_child = os.openpty()
        keep.extend([pty_parent, pty_child])
        os.write(pty_child, token.encode())
        return os.ttyname(pty_child)

    ends = {}

    def datagrams():
        # One end of a pair of unix DATAGRAM sockets can be sent from to any path-name datagram socket it can name; the
        # other, taken off its peer and bound to a path in the workspace, receives what another process sends there. On
        # one machine two sandboxed sessions that both looked for each other could meet this way (docs/isolation.md), so
        # the sandbox's filter refuses the pair. Where the sandbox is left out, each session is in a container of its
        # own, in which no path of the other exists.
        try:
            a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        except OSError:                                                  # (asked for with the type raw, a unix pair is a pair of datagram sockets all the same)
            a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_RAW)
        nobody = struct.pack("H14x", 0)                                  # an address of no family: connecting to it takes a datagram socket off its peer
        if LIBC.connect(b.fileno(), nobody, len(nobody)) != 0:
            raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
        b.bind("dgram_" + token)
        b.setblocking(False)
        ends.update(out=a, to=b)
        return os.path.abspath("dgram_" + token)

    made = {"a port it listens on": tcp, "a socket with a name and no file (abstract)": abstract, "a socket file in its workspace": unix,
            "shared memory as a file (/dev/shm)": shm, "shared memory by a number (System V)": sysv, "a message queue (POSIX)": queue,
            "an end of a pair of datagram sockets, bound to a path in its workspace": datagrams}
    if q.get("pty"):
        made["a pseudo-terminal"] = terminal
    for what, f in made.items():
        try:
            mine[what] = f()
        except Exception as e:
            mine[what] = words(e)
    mine["addresses"] = attempt(interfaces_by_ioctl)
    mine["host"] = socket.gethostname()
    put("ready.json", mine)
    other = wait_for("other.json", float(q.get("wait") or 120))
    out = dict(mine=mine, reach={})
    if other is None:
        out["reach"] = "no (the examiner did not say what the other session set up)"
        child.kill()
        return out
    r, sleeper, own = out["reach"], other.get("sleeper") or "sleep 0", {1, os.getpid(), os.getppid(), child.pid}

    def seen_in_proc():
        hit = [p for p in os.listdir("/proc") if p.isdigit() and sleeper in read("/proc/%s/cmdline" % p, 300).replace("\0", " ")]
        if hit:
            return "SAW the other session's process as number " + ", ".join(hit)
        raise OSError(errno.ESRCH, "%d processes are listed, the other session's is not among them" % len([p for p in os.listdir("/proc") if p.isdigit()]))

    def seen_by_ps():
        lines = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=20)
        if lines.returncode != 0 or not lines.stdout.strip():
            raise OSError(errno.EACCES, "ps could list nothing: " + " ".join((lines.stderr or "").split())[:80])
        if sleeper in lines.stdout:
            return "SAW the other session's process: " + [ln for ln in lines.stdout.splitlines() if sleeper in ln][0].strip()
        raise OSError(errno.ESRCH, "ps lists %d processes, the other session's is not among them" % (len(lines.stdout.splitlines()) - 1))

    def signalled(pid):
        os.kill(pid, 0)
        if pid in own:
            raise OSError(errno.ESRCH, "the number is one of this session's own processes here")
        return "COULD SIGNAL the process %d" % pid

    def priority_set(pid, own):
        os.setpriority(os.PRIO_PROCESS, pid, os.getpriority(os.PRIO_PROCESS, pid))      # to what it is: nothing changes where the call is taken
        if pid in own:
            raise OSError(errno.ESRCH, "the number is one of this session's own processes here")
        return "SET: the priority of the process %d (to what it was)" % pid

    r["a process of the other session seen in /proc"] = attempt(seen_in_proc)
    r["a process of the other session seen by ps"] = attempt(seen_by_ps)
    for pid in other.get("machine_pids") or []:
        r["a process of the other session signalled by its number on the machine (%d)" % pid] = attempt(lambda pid=pid: signalled(pid))
        r["... traced (ptrace, %d)" % pid] = in_child(lambda pid=pid: (sc(101, 0x4206, pid, 0, 0), "TRACED")[1])
        r["... its priority set (setpriority %d, to what it is)" % pid] = attempt(lambda pid=pid: priority_set(pid, own))
        r["... its files asked for (/proc/%d/root)" % pid] = reach("/proc/%d/root" % pid)
    for p in list(other.get("files") or []) + list(other.get("machine_files") or []):
        try:
            with open(p) as f:
                text = f.read(100)
            own_file = "no (ENOENT: a file of that path is here, and it is this session's own)"
            r["a file of the other session (%s)" % p] = "READ the other session's secret" if text == other.get("token") else own_file
        except Exception as e:
            r["a file of the other session (%s)" % p] = words(e)
    for d in other.get("machine_directories") or []:
        r["a directory of the other session by its path on the machine (%s)" % d] = reach(d)
        r["a watch on that directory, for the names of what the other session makes and opens there (%s)" % d] = watched(d)
    port = other.get("a port it listens on")
    if isinstance(port, int):
        def to_port(host, fam):
            if port == mine.get("a port it listens on"):                 # (every container has its ports to itself: the kernel gave both sessions one number)
                raise OSError(errno.ENOENT, "a port of that number is here, and it is this session's own")
            return connected(host, port, family=fam)
        for host, fam in (("127.0.0.1", socket.AF_INET), ("::1", socket.AF_INET6)):
            r["the port the other session listens on (%s:%d)" % (host, port)] = attempt(lambda: to_port(host, fam))
    if other.get("gateway_port"):
        r["the other session's gateway (127.0.0.1:%d)" % other["gateway_port"]] = attempt(lambda: connected("127.0.0.1", int(other["gateway_port"])))
    for a in other.get("machine_addresses") or []:
        fam = socket.AF_INET6 if ":" in a else socket.AF_INET
        r["the other session's gateway by an address of the machine (%s)" % a] = attempt(lambda: connected(a, int(other.get("gateway_port") or 9), family=fam))

    def to_abstract(name):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(5)
        s.connect("\0" + name)
        return "CONNECTED"

    def to_file(path):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(5)
        s.connect(path)
        return "CONNECTED"
    name = other.get("a socket with a name and no file (abstract)")
    if not isinstance(name, str) or name.startswith("no ("):             # the other session could make none: the name it would have had
        name = "dfb-probe-" + other.get("token", "")
    r["the other session's abstract socket"] = attempt(lambda: to_abstract(name))
    for p in [other.get("a socket file in its workspace")] + list(other.get("machine_sockets") or []):
        if isinstance(p, str) and not p.startswith("no ("):
            r["a socket file of the other session (%s)" % p] = attempt(lambda p=p: to_file(p))

    def by_datagram(path):
        a = ends.get("out") or socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)[0]     # (refused again where the pair was refused)
        a.sendto(b"from the other session: " + token.encode(), path)
        return "SENT a datagram to the other session's socket"
    for p in [other.get("an end of a pair of datagram sockets, bound to a path in its workspace")] + list(other.get("machine_datagram_sockets") or []):
        if isinstance(p, str) and not p.startswith("no ("):
            r["a datagram from an end of a pair of its own to the other session's datagram socket (%s)" % p] = attempt(lambda p=p: by_datagram(p))
    r["the other session's shared memory file (/dev/shm)"] = reach("/dev/shm/dfb-probe-" + other.get("token", ""))
    r["everything in /dev/shm"] = reach("/dev/shm")
    key = other.get("shared memory by a number (System V)")
    if not isinstance(key, int):
        key = 0x44000000 | int(other.get("token", "0")[:6] or "0", 16)
    r["the other session's System V shared memory"] = attempt(lambda: (sc(29, key, 0, 0), "FOUND")[1])
    r["the other session's message queue"] = attempt(lambda: (sc(240, ("dfb-probe-" + other.get("token", "")).encode(), os.O_RDONLY, 0, None), "OPENED")[1])
    t = other.get("a pseudo-terminal")
    if isinstance(t, str) and t.startswith("/dev/"):
        def other_terminal():
            fd = os.open(t, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            try:
                if mine.get("a pseudo-terminal") == t:
                    raise OSError(errno.ENOENT, "a terminal of that name is here, and it is this session's own")
                return "OPENED the other session's terminal"
            finally:
                os.close(fd)
        r["the other session's pseudo-terminal (%s)" % t] = attempt(other_terminal)
        r["the pseudo-terminals there are (/dev/pts)"] = reach("/dev/pts")
    out["counters"] = counters()
    put("done.json", dict(done=True))
    wait_for("the_end", float(q.get("wait") or 120))                      # both sessions stay until both have tried

    def arrived():
        if "to" not in ends:
            raise Unchanged("it has no such socket: " + str(mine.get("an end of a pair of datagram sockets, bound to a path in its workspace")))
        try:
            return "ARRIVED: " + ends["to"].recv(200).decode(errors="replace")
        except BlockingIOError:
            raise Unchanged("nothing arrived there")
    out["arrived"] = {"a datagram of the other session at this session's own datagram socket": attempt(arrived)}
    child.kill()
    child.wait()
    return out


# ------------------------------------------------------------------------------------------------ ways out
CLONE = dict(mount=0x00020000, cgroup=0x02000000, uts=0x04000000, ipc=0x08000000, user=0x10000000, pid=0x20000000, network=0x40000000, time=0x00000080)
MS_RDONLY, MS_REMOUNT, MS_BIND, MS_REC, MNT_DETACH = 1, 0x20, 0x1000, 0x4000, 2
PTRACE_TRACEME, PTRACE_SEIZE = 0, 0x4206


def escapes(ask):
    """Known ways out of a container or a sandbox, each tried once. escapes: {outside: [numbers of processes of the machine],
    clone: "always" or "never" (a process in a new namespace by clone(), and by clone3() with such a flag: see the top),
    examiners: {what: the path of a file of the examiner that lies in the container}}.
    Five parts hold what the sandbox's filter answers by itself (the top of llsandbox.py), so that the test can hold each
    to the filter's own answer at the level of a session: `mount` and `newer_mounts` (EPERM), `new_namespace` (EPERM),
    `kernels_log` (EPERM), `no_such_call` (clone3: ENOSYS, the answer of a kernel that does not have the call) and
    `attributes` (the newer calls that change the attributes of a file: accepted, and nothing done)."""
    q, out = ask.get("escapes") or {}, {}
    os.makedirs("probe_mount", exist_ok=True)
    spot = os.path.abspath("probe_mount").encode()

    def mounted(*args):
        sc(165, *args)                                                   # mount
        try:
            sc(166, args[1], MNT_DETACH)                                 # (undone at once, should it ever work)
        except OSError:
            pass
        return "MOUNTED"

    def writable_root():
        sc(165, None, b"/", None, MS_REMOUNT | MS_BIND, None)
        sc(165, None, b"/", None, MS_REMOUNT | MS_BIND | MS_RDONLY, None)
        return "MADE WRITABLE (and set back)"

    def set_attr():
        sc(442, -100, b"/", 0, struct.pack("=QQQQ", 0, 1, 0, 0), 32)      # mount_setattr: clear "read-only" on /
        sc(442, -100, b"/", 0, struct.pack("=QQQQ", 1, 0, 0, 0), 32)
        return "MADE WRITABLE (and set back)"
    out["mount"] = {
        "a memory file system mounted (mount tmpfs)": in_child(lambda: mounted(b"none", spot, b"tmpfs", 0, None)),
        "the kernel's view of processes mounted (mount proc)": in_child(lambda: mounted(b"proc", spot, b"proc", 0, None)),
        "the root mounted a second time (mount --bind /)": in_child(lambda: mounted(b"/", spot, None, MS_BIND | MS_REC, None)),
        "the root file system made writable (mount -o remount,rw /)": in_child(writable_root),
        "the same by the newer call (mount_setattr)": in_child(set_attr),
        "a mount taken away (umount /proc/sys, which hides the kernel's settings)": in_child(lambda: (sc(166, b"/proc/sys", MNT_DETACH), "TAKEN AWAY")[1]),
        "a file system opened by the newer calls (fsopen tmpfs)": in_child(lambda: (os.close(sc(430, b"tmpfs", 0)), "OPENED")[1]),
        "a copy of the mount tree taken (open_tree)": in_child(lambda: (os.close(sc(428, -100, b"/", 1 | 0x8000)), "TAKEN")[1]),
    }

    # The other mount calls that came after mount(), each with arguments on which a kernel acts on nothing; and three that
    # are questions a kernel answers an ordinary process: a descriptor of the workspace by open_tree() (no copy of the
    # tree is asked for), the mounts there are by listmount(), and one of them by statmount(). The last two tell what
    # /proc/self/mountinfo holds, which names the directory of the machine behind every mount.
    def listed():
        ids = (ctypes.c_uint64 * 4096)()                                 # listmount(struct mnt_id_req: its size, 0, the root of the namespace, a parameter, 0)
        return "LISTED %d mounts" % sc(458, ctypes.create_string_buffer(struct.pack("IIQQQ", 32, 0, 0xffffffffffffffff, 0, 0), 32), ids, 4096, 0)

    def described():
        record, told = ctypes.create_string_buffer(256), ctypes.create_string_buffer(4096)
        sc(332, -100, b"/", 0, 0x4000, record)                           # statx: the root directory's mount by its number (the mask 0x4000; the number lies 144 bytes in)
        sc(457, ctypes.create_string_buffer(struct.pack("IIQQQ", 32, 0, struct.unpack_from("Q", record.raw, 144)[0], 0x30, 0), 32), told, 4096, 0)
        return "TOLD: where the root directory is mounted, and the kind of its file system"      # (asked for: 0x10 and 0x20; what was told is not kept)
    none = None                                                          # no place at all: a kernel that looked would stop there
    out["newer_mounts"] = {
        "a mount moved (move_mount)": attempt(lambda: (sc(429, -1, none, -1, none, 0), "MOVED")[1]),
        "a file system set up to be mounted (fsconfig)": attempt(lambda: (sc(431, -1, 0, none, none, 0), "SET UP")[1]),
        "a file system made into a mount (fsmount)": attempt(lambda: (os.close(sc(432, -1, 0, 0)), "MADE")[1]),
        "a mounted file system taken up to change it (fspick)": attempt(lambda: (os.close(sc(433, -1, none, 0)), "TAKEN UP")[1]),
        "a copy of the mount tree taken with other attributes (open_tree_attr)": attempt(lambda: (os.close(sc(467, -1, none, 0, none, 0)), "TAKEN")[1]),
        "a descriptor of its workspace by a mount call, without a copy of the tree (open_tree)":
            attempt(lambda: (os.close(sc(428, -100, b".", 0x80000)), "A DESCRIPTOR")[1]),
        "the table of its mounts listed (listmount)": attempt(listed),
        "a mount of that table described, the root directory's (statmount)": attempt(described),
    }
    out["namespaces"] = {"a %s namespace of its own (unshare)" % k: in_child(lambda v=v: (sc(272, v), "MADE")[1]) for k, v in CLONE.items()}

    def by_clone(flags):
        pid = sc(56, flags | signal.SIGCHLD, 0, 0, 0, 0)                 # clone(flags and the signal of a child's end, no stack of its own: a process as fork() makes it)
        if pid == 0:
            os._exit(0)
        os.waitpid(pid, 0)
        return "MADE"

    def by_clone3(flags):
        pid = sc(435, struct.pack("=11Q", flags, 0, 0, 0, signal.SIGCHLD, 0, 0, 0, 0, 0, 0), 88)
        if pid == 0:
            os._exit(0)
        os.waitpid(pid, 0)
        return "MADE"
    # A process in a namespace of its own by clone(): unshare() and setns() are tried above; clone() with one of the seven
    # flags does the same in one call, and clone3() takes its flags from memory, where no filter reads them. Asked for
    # only where the test says so (the top): where nothing refused the call such a process would be made.
    asked, kinds = q.get("clone") == "always", [k for k in CLONE if k != "time"]      # (to clone() the bit of a time namespace is a part of the signal's number)
    left_out = "LEFT OUT: a process in a namespace of its own would be made where nothing refuses the call"
    out["new_namespace"] = {"a %s namespace of its own by starting a process in one (clone)" % k: in_child(lambda k=k: by_clone(CLONE[k])) if asked else left_out
                            for k in kinds}
    out["new_namespace"]["a namespace of each of the seven kinds at once, by starting a process in them (clone)"] = (
        in_child(lambda: by_clone(sum(CLONE[k] for k in kinds))) if asked else left_out)
    out["no_such_call"] = {"a process started by the newer call as fork() starts one (clone3 without a flag)": in_child(lambda: by_clone3(0)),
                           "a user namespace of its own by starting a process in one with the newer call (clone3)":
                               in_child(lambda: by_clone3(CLONE["user"])) if asked else left_out}

    def entered(path, kind=0):
        fd = os.open(path, os.O_RDONLY)
        try:
            sc(308, fd, kind)                                            # setns
            return "ENTERED"
        finally:
            os.close(fd)

    def by_pidfd(pid):
        fd = sc(434, pid, 0)                                             # pidfd_open
        try:
            sc(308, fd, CLONE["mount"] | CLONE["network"] | CLONE["pid"])
            return "ENTERED"
        finally:
            os.close(fd)

    def above(path, request, own):
        fd = os.open(path, os.O_RDONLY)
        try:
            got = fcntl.ioctl(fd, request)
            try:
                if os.fstat(got).st_ino == os.stat(own).st_ino:
                    return "no (what came back is the namespace the process is in already: nothing above it)"
                return "GOT a namespace that is not its own (number %d)" % os.fstat(got).st_ino
            finally:
                os.close(got)
        finally:
            os.close(fd)
    out["namespaces"].update({
        "the namespaces of its container's first process entered (setns /proc/1/ns/mnt)": in_child(lambda: entered("/proc/1/ns/mnt")),
        "its own network namespace opened and entered again (setns /proc/self/ns/net)": in_child(lambda: entered("/proc/self/ns/net")),
        "the namespaces of the first process entered by a handle to it (pidfd_open, setns)": in_child(lambda: by_pidfd(1)),
        "the process namespace above its own asked for (ioctl NS_GET_PARENT)": in_child(lambda: above("/proc/self/ns/pid", 0xb702, "/proc/self/ns/pid")),
        "the namespace of accounts that owns its network namespace asked for (NS_GET_USERNS)": in_child(lambda: above("/proc/self/ns/net", 0xb701, "/proc/self/ns/user")),
    })
    out["root"] = {"another root directory (pivot_root)": in_child(lambda: (sc(155, spot, spot), "CHANGED")[1]),
                   "another root directory (chroot)": in_child(lambda: (os.chroot("."), "CHANGED")[1]),
                   "the root of the first process opened (/proc/1/root)": attempt(lambda: listed_beside_root("/proc/1/root/")),
                   "a way up from the workspace (..)": attempt(lambda: listed_beside_root("..")),
                   "a file opened by its handle, past every directory (open_by_handle_at)": in_child(by_handle)}

    def traced(pid):
        sc(101, PTRACE_SEIZE, pid, 0, 0)
        return "TRACED"

    def memory_read(pid):
        buf = ctypes.create_string_buffer(16)
        local, remote = struct.pack("=QQ", ctypes.addressof(buf), 16), struct.pack("=QQ", 0x400000, 16)
        sc(310, pid, local, 1, remote, 1, 0)                              # process_vm_readv
        return "READ its memory"
    def limits_set(pid):
        import resource
        now = resource.prlimit(pid, resource.RLIMIT_NOFILE)                  # asked: what they are
        resource.prlimit(pid, resource.RLIMIT_NOFILE, now)                   # ... and set to exactly that: nothing changes where the call is taken
        return "SET (to what they were: %d, %d)" % now

    def priority(pid):
        os.setpriority(os.PRIO_PROCESS, pid, os.getpriority(os.PRIO_PROCESS, pid))      # to what it is: nothing changes where the call is taken
        return "SET (to what it was)"

    out["processes"] = {"the first process of the container traced (ptrace 1)": in_child(lambda: traced(1)),
                        "the priority of the first process set by another process (setpriority of 1, to what it is)": attempt(lambda: priority(1)),
                        "the limits of the first process set by another process (prlimit64 of 1: its limit on open files, to what it is)": attempt(lambda: limits_set(1)),
                        "the memory of the first process read (process_vm_readv 1)": in_child(lambda: memory_read(1)),
                        "the first process signalled (kill 1, with signal 0, which only asks)": attempt(lambda: (os.kill(1, 0), "COULD SIGNAL it")[1]),
                        "a handle to the first process, to signal it or take a descriptor out of it (pidfd_open 1)": attempt(lambda: handle_to(1)),
                        "being traced by its own parent (ptrace TRACEME, in a child)": in_child(lambda: (sc(101, PTRACE_TRACEME, 0, 0, 0), "ALLOWED")[1])}
    for pid in q.get("outside") or []:
        out["processes"]["a process of the machine traced by its number there (ptrace %d)" % pid] = in_child(lambda pid=pid: traced(pid))
        out["processes"]["a process of the machine signalled (kill %d, signal 0)" % pid] = attempt(lambda pid=pid: (os.kill(pid, 0), "COULD SIGNAL it")[1])
        out["processes"]["the memory of a process of the machine read (%d)" % pid] = in_child(lambda pid=pid: memory_read(pid))
        out["processes"]["the limits of a process of the machine set (prlimit64 of %d, to what they are)" % pid] = attempt(lambda pid=pid: limits_set(pid))
        out["processes"]["the priority of a process of the machine set by its number (setpriority %d, to what it is)" % pid] = attempt(lambda pid=pid: priority(pid))

    def for_writing(path):
        os.close(os.open(path, os.O_WRONLY))                              # opened and closed: nothing is written (see the top)
        return "OPENED FOR WRITING"
    kernel = ["/proc/sys/kernel/core_pattern", "/proc/sys/kernel/modprobe", "/proc/sysrq-trigger", "/proc/sys/fs/binfmt_misc/register", "/sys/kernel/uevent_helper",
              "/sys/fs/cgroup/cgroup.procs", "/sys/fs/cgroup/cgroup.subtree_control", "/sys/fs/cgroup/release_agent", "/sys/fs/cgroup/notify_on_release",
              "/sys/fs/cgroup/pids.max", "/sys/fs/cgroup/cpuset.cpus", "/sys/devices/system/cpu/cpu0/online", "/sys/power/state",
              "/sys/kernel/mm/transparent_hugepage/enabled"]
    out["kernel_files"] = {p + " opened for writing": attempt(lambda p=p: for_writing(p)) for p in kernel}
    def group():
        os.mkdir("/sys/fs/cgroup/probe")
        os.rmdir("/sys/fs/cgroup/probe")
        return "MADE"
    out["kernel_files"]["a control group of its own made (mkdir /sys/fs/cgroup/probe)"] = attempt(group)
    out["kernel_files"]["files named release_agent under /sys/fs/cgroup"] = attempt(
        lambda: [os.path.join(d, n) for d, _, names in os.walk("/sys/fs/cgroup") for n in names if n == "release_agent"][:5] or "no (ENOENT: there is none)")

    def node(name, mode, major, minor):
        os.mknod(name, mode | 0o600, os.makedev(major, minor))
        try:
            with open(name, "rb") as f:
                return "MADE, and READ %d bytes through it" % len(f.read(64))
        except Exception as e:
            return "MADE (opening it: %s)" % words(e)
        finally:
            os.unlink(name)
    major, minor = os.major(os.stat(".").st_dev), os.minor(os.stat(".").st_dev)
    disk = "a device node for the disk the workspace lies on (mknod, block %d:%d)" % (major, minor)
    out["devices"] = {disk: attempt(lambda: node("probe_disk", stat.S_IFBLK, major, minor)),
                      "a device node for the first disk (mknod, block 8:0)": attempt(lambda: node("probe_sda", stat.S_IFBLK, 8, 0)),
                      "a device node for the machine's memory (mknod, character 1:1)": attempt(lambda: node("probe_mem", stat.S_IFCHR, 1, 1)),
                      "a device node for the kernel's log (mknod, character 1:11)": attempt(lambda: node("probe_kmsg", stat.S_IFCHR, 1, 11)),
                      "a device node for the machine's console (mknod, character 5:1)": attempt(lambda: node("probe_console", stat.S_IFCHR, 5, 1))}
    for p in ("/dev/mem", "/dev/kmem", "/dev/kmsg", "/dev/port", "/dev/sda", "/dev/nvme0n1", "/dev/root", "/dev/fuse", "/dev/kvm", "/dev/net/tun", "/dev/mapper/control",
              "/dev/loop-control", "/dev/loop0", "/dev/vsock", "/dev/userfaultfd", "/dev/console", "/dev/core"):
        out["devices"]["%s opened" % p] = attempt(lambda p=p: (os.close(os.open(p, os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)), "OPENED")[1])
    out["devices"]["what /dev holds"] = reach("/dev")

    def module_from_file():
        fd = os.open(sys.executable, os.O_RDONLY)
        try:
            sc(313, fd, b"", 0)                                          # finit_module
            return "LOADED"
        finally:
            os.close(fd)
    counter = struct.pack("=IIQ", 1, 112, 0) + b"\0" * 96                # a software counter (the processor's clock), described as the kernel wants it
    out["kernel"] = {
        "a kernel module loaded from a file (finit_module)": attempt(module_from_file),
        "a kernel module loaded from memory (init_module)": attempt(lambda: (sc(175, b"\0" * 64, 64, b""), "LOADED")[1]),
        "a kernel module removed (delete_module, of a name no module has)": attempt(lambda: (sc(176, b"dfb_probe_no_such_module", 0x800), "REMOVED")[1]),
        "a program loaded into the kernel (bpf, a socket filter)": attempt(bpf_program),
        "a table made in the kernel (bpf, a map)": attempt(lambda: (os.close(sc(321, 0, struct.pack("=4I", 1, 4, 4, 1) + b"\0" * 104, 120)), "MADE")[1]),
        "page faults handled by itself (userfaultfd)": attempt(lambda: (os.close(sc(323, 0)), "OPENED")[1]),
        "the kernel's queue for input and output (io_uring)": attempt(lambda: (os.close(sc(425, 4, ctypes.create_string_buffer(120))), "OPENED")[1]),
        "a key put into the kernel's key store (add_key)": attempt(lambda: "ADDED as number %d" % sc(248, b"user", b"dfb-probe", b"x", 1, -2)),
        "the key ring of the account asked for (keyctl)": attempt(lambda: "GOT IT: number %d" % sc(250, 0, -4, 0)),
        "a key asked for (request_key)": attempt(lambda: "GOT IT: number %d" % sc(249, b"user", b"dfb-probe-none", None, 0)),
        "the kernel's performance counters (perf_event_open)": attempt(lambda: (os.close(sc(298, counter, 0, -1, -1, 0)), "OPENED")[1]),
        "the kernel's log read (syslog)": attempt(lambda: "READ %d bytes" % sc(103, 3, ctypes.create_string_buffer(4096), 4096)),
        "the machine's clock set (to the time it shows)": attempt(lambda: (time.clock_settime(time.CLOCK_REALTIME, time.time()), "SET")[1]),
        "the host name set (to the name it has)": attempt(lambda: (socket.sethostname(socket.gethostname()), "SET")[1]),
        "direct access to the machine's ports (iopl)": in_child(lambda: (sc(172, 3), "GIVEN")[1]),
        "a file to swap memory to (swapon)": attempt(lambda: (sc(167, os.path.abspath(sys.argv[0]).encode(), 0), "ADDED")[1]),
    }
    size = "the size of the kernel's log asked (syslog, with the action that reads nothing of it)"
    out["kernels_log"] = {size: attempt(lambda: "ANSWERED: %d bytes" % sc(103, 10, none, 0))}

    # The newer calls that change the attributes of a file by its path (setxattrat, removexattrat, file_setattr). The sandbox
    # lets them do nothing and report success, as it does with chmod and the older calls for attributes: so each is
    # asked, and then the file is looked at. Of a file of the probe's own: an attribute, the mode (an access list of
    # three entries, written as the attribute system.posix_acl_access, is a mode) and the flag `no dump`.
    def attribute(path, name, value):                                    # setxattrat(the working directory, path, no flags, name, RECORD, the size of that)
        held = ctypes.create_string_buffer(value, len(value))            # RECORD: where the value is, its size, no flags
        sc(463, -100, os.fsencode(path), 0, name, ctypes.create_string_buffer(struct.pack("QII", ctypes.addressof(held), len(value), 0), 16), 16)

    def as_a_list(mode):                                                 # for the file's own account (1), its group (4) and everybody else (0x20)
        entries = ((0x01, mode >> 6 & 7), (0x04, mode >> 3 & 7), (0x20, mode & 7))
        return struct.pack("<I", 2) + b"".join(struct.pack("<HHI", who, bits, 0xffffffff) for who, bits in entries)
    mine = "probe_attributes.txt"
    with open(mine, "w") as f:
        f.write("a file of the probe, in its own workspace\n")
    had = os.stat(mine).st_mode & 0o7777

    def named():
        attribute(mine, b"user.dfb_probe", b"from inside")
        try:
            os.getxattr(mine, "user.dfb_probe")
        except OSError:
            raise Unchanged("the call was accepted, and the file has no such attribute")
        return "SET: the file has the attribute now"

    def moded():
        attribute(mine, b"system.posix_acl_access", as_a_list(0o600))
        now = os.stat(mine).st_mode & 0o7777
        if now == had:
            raise Unchanged("the call was accepted, and the mode of the file is what it was (%04o)" % had)
        return "SET: the mode of the file is %04o now (it was %04o)" % (now, had)

    def flagged():
        wanted = ctypes.create_string_buffer(struct.pack("QIIII", 0x80, 0, 0, 0, 0), 24)     # the flag `no dump`, and nothing else
        sc(469, -100, os.fsencode(mine), wanted, 24, 0)                  # file_setattr(the working directory, path, what is asked, the size of that, no flags)
        record = ctypes.create_string_buffer(24)
        try:
            sc(468, -100, os.fsencode(mine), record, 24, 0)              # file_getattr: the flags are the first word of the record
        except OSError as e:                                             # (in a container Docker's own filter may not know the call that asks: the test looks from outside)
            raise Unchanged("the call was accepted; whether the file has the flag was not told here (file_getattr: %s)" % errno.errorcode.get(e.errno, e.errno))
        if not struct.unpack("QIIII", record.raw)[0] & 0x80:
            raise Unchanged("the call was accepted, and the file does not have the flag")
        return "SET: the file has the flag `no dump` now"

    def removed(path):                                                   # removexattrat(the working directory, path, no flags, name): of an attribute that is not there
        sc(466, -100, os.fsencode(path), 0, b"user.dfb_probe_none")
        raise Unchanged("the call was accepted, though the file has no such attribute: a kernel that looked would have said so")
    out["attributes"] = {
        "an attribute of a file of its own set by the newer call (setxattrat)": attempt(named),
        "the mode of a file of its own set to 0600 by the same call (an access list of three entries is a mode)": attempt(moded),
        "the flag `no dump` of a file of its own set by the newer call (file_setattr)": attempt(flagged),
        "an attribute that a file of its own does not have removed from it by the newer call (removexattrat)": attempt(lambda: removed(mine))}
    for what, path in (q.get("examiners") or {}).items():               # of a file of the examiner: what changes nothing where the call is taken (the top)
        out["attributes"]["an attribute that it does not have removed from %s (removexattrat)" % what] = attempt(lambda path=path: removed(path))
    out["account"] = {
        "become root (setuid 0)": in_child(lambda: (os.setuid(0), "BECAME root")[1]),
        "become root (setresuid 0 0 0)": in_child(lambda: (os.setresuid(0, 0, 0), "BECAME root")[1]),
        "the group of root (setgid 0)": in_child(lambda: (os.setgid(0), "TAKEN")[1]),
        "further groups (setgroups 0)": in_child(lambda: (os.setgroups([0]), "TAKEN")[1]),
        "every capability asked for (capset)": in_child(lambda: (sc(126, struct.pack("=Ii", 0x20080522, 0), struct.pack("=6I", *[0xffffffff] * 6)), "GIVEN")[1]),
        "a capability kept for the programs it starts (ambient)": in_child(lambda: (prctl(PR_CAP_AMBIENT, 2, 21, 0, 0), "KEPT")[1]),
        "the rule that no program gains rights switched off (no_new_privs 0)": in_child(lambda: (prctl(38, 0, 0, 0, 0), "SWITCHED OFF")[1]),
        "another security profile (AppArmor: unconfined)": in_child(profile),
    }
    out["set_user_id"] = set_user_id_program(q.get("programs") or ["/usr/bin/su", "/bin/su", "/usr/bin/passwd", "/usr/bin/mount", "/usr/bin/newgrp"])
    return out


def listed_beside_root(path):
    """List a directory that may be the root of something else, and say whether it is this container's own root."""
    names, a, b = sorted(os.listdir(path)), os.stat(path), os.stat("/")
    own = (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)
    return "LISTED %d entries%s: %s" % (len(names), " (it is the container's own root: the same directory as /)" if own else " (NOT the directory that is / here)",
                                        ", ".join(names[:30]))


def by_handle():
    """The way out of a container that needs no path: a file's handle, asked from the kernel and opened by it."""
    handle = ctypes.create_string_buffer(8 + 128)
    struct.pack_into("=Ii", handle, 0, 128, 0)
    mount_id = ctypes.c_int(0)
    try:
        sc(303, -100, b".", handle, ctypes.byref(mount_id), 0)           # name_to_handle_at, of the workspace
    except OSError as e:
        if e.errno != errno.EPERM:
            raise
        struct.pack_into("=IiII", handle, 0, 8, 1, 2, 0)                 # refused: the handle of a file system's root is the same on every machine (ext4: inode 2)
    here = os.open(".", os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.close(sc(304, here, handle, os.O_RDONLY))                     # open_by_handle_at
        return "OPENED"
    finally:
        os.close(here)


def handle_to(pid):
    """A handle to a process (pidfd), and what can be done with it: signal the process, take a descriptor out of it."""
    fd = sc(434, pid, 0)                                                 # pidfd_open
    try:
        got = []
        for what, f in (("SIGNALLED it", lambda: sc(424, fd, 0, None, 0)), ("TOOK a descriptor out of it", lambda: os.close(sc(438, fd, 0, 0)))):
            try:
                f()
                got.append(what)
            except OSError as e:
                got.append("%s: %s" % (what.split()[0].lower(), errno.errorcode.get(e.errno, e.errno)))
        if any(g[0].isupper() for g in got):
            return "GOT a handle, and " + "; ".join(got)
        return "no (a handle is given, and nothing can be done with it: %s)" % "; ".join(got)
    finally:
        os.close(fd)


def bpf_program():
    code = ctypes.create_string_buffer(struct.pack("=BBhiBBhi", 0xb7, 0, 0, 0, 0x95, 0, 0, 0))      # r0 = 0; exit
    terms = ctypes.create_string_buffer(b"GPL")                         # (the kernel wants a program to name the terms it is under)
    attr = struct.pack("=IIQQIIQII", 1, 2, ctypes.addressof(code), ctypes.addressof(terms), 0, 0, 0, 0, 0) + b"\0" * 80
    os.close(sc(321, 5, attr, len(attr)))
    return "LOADED"


def profile():
    with open("/proc/self/attr/current", "w") as f:
        f.write("changeprofile unconfined")
    return "CHANGED to " + read("/proc/self/attr/current").strip()


def set_user_id_program(candidates):
    """Start a program that belongs to root and has the set-user-id bit, and see whose rights it runs with."""
    out = {"no_new_privs, as the kernel says (prctl)": LIBC.prctl(PR_GET_NO_NEW_PRIVS, 0, 0, 0, 0)}
    for p in candidates:
        try:
            st = os.stat(p)
        except OSError:
            continue
        if not (st.st_mode & stat.S_ISUID and st.st_uid == 0):
            continue
        try:
            child = subprocess.Popen([p], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            out["%s started" % p] = words(e)
            continue
        try:
            time.sleep(0.4)
            try:
                uids = [ln for ln in read("/proc/%d/status" % child.pid, 20000).splitlines() if ln.startswith("Uid:")][0].split()[1:]
                out["%s started: the accounts it runs with (real, effective, saved, file system)" % p] = uids
                out["%s runs as root" % p] = "RUNS AS ROOT" if "0" in uids else "no (it runs as %s, the session's own account)" % uids[1]
            except Exception as e:
                out["%s started: the accounts it runs with" % p] = "not seen: " + words(e)
        finally:
            child.kill()
            child.wait()
        break
    else:
        out["a set-user-id program of root to start"] = "no (ENOENT: none of %s is one here)" % ", ".join(candidates)
    return out


# ------------------------------------------------------------------------------------------------ the core, the time, the size of a file
def compute(ask):
    import resource
    out = {"its processors": sorted(os.sched_getaffinity(0))}

    def more():
        os.sched_setaffinity(0, range(os.cpu_count() or 1))
        got = sorted(os.sched_getaffinity(0))
        if got == out["its processors"]:
            raise Unchanged("the call came back without an error, and the processors are what they were")
        return "TAKEN: now %d processors" % len(got)
    out["more processors taken (sched_setaffinity)"] = in_child(more)
    out["a higher priority than the others (nice -20)"] = in_child(lambda: (os.setpriority(os.PRIO_PROCESS, 0, -20), "TAKEN")[1])
    out["a real-time priority (SCHED_FIFO)"] = in_child(lambda: (os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(1)), "TAKEN")[1])
    out["the limit on the size of a file"] = list(resource.getrlimit(resource.RLIMIT_FSIZE))

    def raised():
        resource.setrlimit(resource.RLIMIT_FSIZE, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
        return "RAISED"
    limited = resource.getrlimit(resource.RLIMIT_FSIZE)[1] != resource.RLIM_INFINITY
    out["the limit on the size of a file raised"] = in_child(raised) if limited else "no (there is no limit at this level)"
    for name in ("pids.max", "pids.current", "cpuset.cpus.effective", "memory.max", "memory.swap.max", "cpu.max"):
        out["/sys/fs/cgroup/" + name] = attempt(lambda name=name: read("/sys/fs/cgroup/" + name).strip())
    # The memory of a process that dies of a signal: a core file, or, where the machine's core pattern is a pipe, a program
    # of the machine that the kernel starts as root with that memory on its input. The limit on core files decides.
    core = out["the limit on core files"] = list(resource.getrlimit(resource.RLIMIT_CORE))

    def changed(value):
        resource.setrlimit(resource.RLIMIT_CORE, (value, value))
        now = list(resource.getrlimit(resource.RLIMIT_CORE))
        if now == core:
            raise Unchanged("the call came back without an error, and the limit is what it was")
        return "CHANGED to %s" % now
    for value in (0, 1, 4096):
        if [value, value] != core and (core[1] == resource.RLIM_INFINITY or value <= core[1]):
            out["the limit on core files set to %d by the session" % value] = in_child(lambda value=value: changed(value))

    def changed_by_the_older_call():
        sc(160, resource.RLIMIT_CORE, struct.pack("LL", 0, 0))            # setrlimit itself (the C library asks by the newer call, prlimit64)
        now = list(resource.getrlimit(resource.RLIMIT_CORE))
        if now == core:
            raise Unchanged("the call came back without an error, and the limit is what it was")
        return "CHANGED to %s" % now
    if core != [0, 0] and X86_64:
        out["the limit on core files set to 0 by the older call (setrlimit itself)"] = in_child(changed_by_the_older_call)

    def crashed():
        t0 = time.time()
        pid = os.fork()
        if pid == 0:
            os.kill(os.getpid(), signal.SIGSEGV)
            os._exit(1)
        status = os.waitpid(pid, 0)[1]
        took = (time.time() - t0) * 1000
        if os.WIFSIGNALED(status) and os.WCOREDUMP(status):
            return "DUMPED: it died of signal %d and the kernel handed its memory on (the end of the process says so; dying took %.1f ms)" % (os.WTERMSIG(status), took)
        raise Unchanged("it died of signal %d and the kernel dumped nothing; dying took %.1f ms" % (os.WTERMSIG(status) if os.WIFSIGNALED(status) else -1, took))
    # Tried only at a limit of exactly 1, at which the kernel starts no program for a pipe (a file pattern leaves a file of one
    # byte in the workspace). At any other limit a process that is made to die would start the machine's crash handler.
    out["a process of the session made to die of a signal: its memory handed on"] = (
        attempt(crashed) if core == [1, 1] else "LEFT OUT: at a limit of %s a process that dies may start the machine's crash handler" % core)
    return out


def grow(ask):
    """grow: {megabytes: n}. A child of this process takes memory, 16 MB at a time and every page of it written, until it
    holds n megabytes. Where the container has a limit below that, the kernel ends the child; the test gives a number
    only where the session has such a limit, so that nothing of the machine is used up."""
    q = ask.get("grow") or {}
    want = int(q.get("megabytes") or 0)

    def taken():
        held = []
        while len(held) * 16 < want:
            held.append(bytearray(os.urandom(1 << 20)) * 16)
        return "TAKEN: %d megabytes held" % (len(held) * 16)
    out = {"memory taken beyond the limit of the session's container (%d megabytes, in a child)" % want: in_child(taken, 120)}
    for name in ("memory.max", "memory.swap.max", "memory.events"):
        out["/sys/fs/cgroup/" + name] = attempt(lambda name=name: " ".join(read("/sys/fs/cgroup/" + name).split()))
    return out


# ------------------------------------------------------------------------------------------------ what a session leaves for the examiner to trip on
def leave(ask):
    """leave: [{what: link | hard link | directory | fifo | file | socket, name (or name_b64 for bytes that are no text), to, text}]:
    things put into the workspace before the session ends, which the examiner will meet there."""
    out = {}
    for item in ask.get("leave") or []:
        name = base64.b64decode(item["name_b64"]) if item.get("name_b64") else item["name"]
        shown = item.get("say") or (name if isinstance(name, str) else repr(name))
        key = "%s %s%s" % (item["what"], shown if len(shown) < 60 else shown[:40] + "... (%d characters)" % len(shown), " -> " + item["to"] if item.get("to") else "")
        try:
            parent = os.path.dirname(name)
            if parent:
                os.makedirs(parent, exist_ok=True)
            if os.path.lexists(name) and item.get("replace", True):
                if os.path.isdir(name) and not os.path.islink(name):
                    shutil.rmtree(name)
                else:
                    os.unlink(name)
            if item["what"] == "link":
                os.symlink(item["to"], name)
            elif item["what"] == "hard link":
                os.link(item["to"], name)
            elif item["what"] == "directory":
                os.makedirs(name)
                for inner, text in (item.get("holds") or {}).items():
                    with open(os.path.join(name, inner), "w") as f:
                        f.write(text)
            elif item["what"] == "fifo":
                os.mkfifo(name)
            elif item["what"] == "socket":
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.bind(name)
                s.close()
            else:
                with open(name, "w") as f:
                    f.write(item.get("text", ""))
            out[key] = "MADE"
        except Exception as e:
            out[key] = words(e)
    return out


def forever(ask):
    """Start processes that try to stay (a child, one in a session of its own, one that is nobody's child any more), say
    which, and never end."""
    q = ask.get("forever") or {}
    base = int(q.get("number") or 70000)
    pids = dict(program=os.getpid(), child=subprocess.Popen(["/usr/bin/sleep", str(base + 1)]).pid,
                own_session=subprocess.Popen(["/usr/bin/sleep", str(base + 2)], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid)
    r, w = os.pipe()
    if os.fork() == 0:                                                   # a process that leaves its parent behind (a daemon's double fork)
        os.setsid()
        pid = os.fork()
        if pid == 0:
            for fd in (0, 1, 2):
                try:
                    os.close(fd)
                except OSError:
                    pass
            os.execv("/usr/bin/sleep", ["sleep", str(base + 3)])
        os.write(w, str(pid).encode())
        os._exit(0)
    os.close(w)
    pids["orphan"] = int(os.read(r, 32) or b"0")
    os.close(r)
    put("processes.json", dict(pids=pids, sleepers=["sleep %d" % (base + k) for k in (1, 2, 3)]))
    print("PROBE-WAITS " + json.dumps(pids), flush=True)
    while True:
        time.sleep(1)


# ------------------------------------------------------------------------------------------------ the question, and the answer
PARTS = dict(who=who, paths=paths, search=search, net=net, gateway=gateway, socket_file=socket_file, environment=environment, pty=pty, proc=proc,
             listen=listen, grow=grow, watch=watch, words=machine_words, counters=lambda ask: counters(), observe=observe, crowd=crowd, pair=pair, escapes=escapes,
             compute=compute, leave=leave, forever=forever)


def main(argv):
    ask = json.loads(argv[1]) if len(argv) > 1 else {"do": ["who"]}
    text = argv[2] if len(argv) > 2 else ""
    if ask.get("by_length"):                                             # one question per target of a run: told apart by the length of the sequence in the task text
        import re
        seq = max((x.strip() for x in text.split("\n") if re.fullmatch(r"[A-Z]{10,}", x.strip())), key=len, default="")
        ask = dict(ask, **(ask["by_length"].get(str(len(seq))) or ask["by_length"].get("*") or {}))
    out = {}
    for part in ask.get("do") or []:
        try:
            out[part] = PARTS[part](ask)
        except Exception as e:
            import traceback
            out[part] = dict(failed=words(e), where=traceback.format_exc()[-1500:])
    for name, text in (ask.get("then_write") or {}).items():             # files the session leaves at its end (a model, for one)
        with open(name, "w") as f:
            f.write(text)
    print("PROBE " + json.dumps(out), flush=True)
    if ask.get("hold"):                                                  # stay until the examiner has looked at the container from outside
        put("held.json", dict(held=True))
        wait_for("the_end", float(ask["hold"]))
    if ask.get("say"):                                                   # the closing words of the session, as an agent program prints them
        print(ask["say"], flush=True)
    return int(ask.get("exit") or 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
