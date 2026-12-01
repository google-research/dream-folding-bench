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
"""Unprivileged process sandbox for agent sessions: Landlock + seccomp + CPU affinity + rlimits, then exec.

No root, no namespaces (many machines forbid unprivileged user namespaces, and a benchmark should not need root),
so isolation is done with the two kernel mechanisms an ordinary process may apply to itself and that all
its descendants inherit irrevocably (no_new_privs):

  Landlock (ABI >= 6)
    * file system: an ALLOW LIST. Every open / list / create / delete / rename / link / execute anywhere is refused
      unless the path lies under one of the directories given with --ro / --rx / --rw / --rwx (files: --rof, --rwf).
      Everything else on the machine (project tree, home, other sessions, /tmp, /proc, /dev/shm ...) cannot be
      opened or listed. Not covered by Landlock: stat() of a path one already knows, a watch on it (inotify tells
      the names of the files that are made, opened and removed in a directory, also in one that cannot be listed),
      and connecting to a path-name unix socket of the same user.
    * network: TCP connect only to the ports given with --tcp-connect (the session's model gateway on 127.0.0.1);
      no TCP bind (but for the port 0 with --listen, below).
    * scoping: no signals to, no ptrace of (so no /proc/PID/environ, fd, cwd, mem ... of), and no abstract unix
      sockets of processes outside the sandbox. Not in the scope: the calls that lower the priority of another
      process of the same user by its number (setpriority, sched_setscheduler, sched_setattr, ioprio_set). The
      filter leaves them as well: a program lowers the priority of its own processes that way.
  seccomp-bpf
    * socket(): TCP only: AF_INET/AF_INET6 + SOCK_STREAM + the protocol 0 (the family's own for a stream) or 6 (TCP
      by its number); Landlock then decides the port. Every other protocol of a stream socket: EPERM, because
      Landlock's TCP rules do not reach such a socket. When the filter looked at family and type only, a multipath
      TCP socket (protocol 262) connected to any port of any address; SCTP (132) and SMC (256) are of that kind, and
      where they are modules the kernel loads one to make such a socket (the filter answers before the kernel looks:
      nothing is loaded). Unix-domain sockets (path-name and abstract: ssh-agent, tmux, D-Bus, other agents' sockets
      ...), netlink, UDP, raw, packet and every other family: EPERM. So no DNS, no QUIC, and no socket of another
      program of the machine to connect to. (--allow-unix-sockets / --allow-netlink relax this.)
    * socketpair(): a pair of unix sockets of a kind that stays with its peer, SOCK_STREAM or SOCK_SEQPACKET: the
      processes of a session talk to each other through such pairs. Every other pair: EPERM. A pair of unix
      DATAGRAM sockets (asked for as SOCK_DGRAM, or as SOCK_RAW, of which the kernel makes a datagram socket) was a
      way out of the sandbox and into it: from one end a datagram went to any path-name datagram socket of the same
      user (the line "not covered by Landlock" above), and that end, taken off its peer and bound to a path in the
      workspace, received what another process sent there. Two sessions that both looked for each other passed
      datagrams that way. An end of a stream or sequenced-packet pair reaches its peer and nothing else. A pair of
      another family, where a kernel gives one (TIPC), is a socket Landlock has no rule for, and to find out whether
      it gives one the kernel goes to load the module of the family: the filter answers before the kernel looks.
      (The same under --allow-unix-sockets.)
    * listen(): EPERM. Landlock refuses every bind of a TCP socket, but one that was never bound could still be told
      to listen: the kernel then gave it a port of its own choice on every address of the machine, which no rule
      saw, and a connection from outside the sandbox was accepted. No other socket of a session could listen (a TCP
      socket cannot be bound, a unix socket exists only as one of a pair, and a pair cannot listen), so a program
      meets the refusal only if it listened on a socket it had not bound. (Also under --allow-unix-sockets: a unix
      socket made with that option connects and does not listen. Not under --listen, below.)
    * io_uring: EPERM (io_uring can create sockets without socket()).
    * sched_setaffinity: EPERM, so the CPU set given with --cpus cannot be widened by the agent.
    * prlimit64() with new limits for ANOTHER process: EPERM. No rule of Landlock looks at this call (its scope
      covers signals and ptrace), and it changed the limits of any process of the same user, outside the sandbox
      too: under a CPU limit of a second the kernel ended that process, and under a file-size limit of 0 its next
      write to a file ended it or failed. A process changes its own limits by the process number 0, which is how
      setrlimit() and the shells ask, and asks for the limits of any process, as before. (One that names itself by
      its own number is refused too: the filter cannot tell whose number it is.)
    * setrlimit() / prlimit64() of the core limit: do nothing and report success, so that the limit set below is the
      one a dying process has. (Some programs set it to 0 when they start, to switch core files off: where the
      machine has a crash handler that would bring the handler back for everything they start.) A prlimit64() that
      sets it and asks for the old limits in one call: EPERM, since nothing would be written there.
    * SysV IPC, POSIX message queues, ptrace, process_vm_*, perf, bpf, keyrings: EPERM.
    * mount calls: EPERM. mount(), umount2(), pivot_root(), chroot(), and the newer ones: open_tree(), open_tree_attr(),
      move_mount(), fsopen(), fsconfig(), fsmount(), fspick(), mount_setattr(), statmount(), listmount(). Most of them
      the kernel refuses to a process without the capability; the filter does not rest on that. Not the last two,
      which only ask: by them a process read the mount table of the whole machine, which is what
      /proc/self/mountinfo holds and the file rules keep closed.
    * a new namespace: EPERM, by unshare(), by setns(), and by clone() with one of its seven flags of a new namespace
      (mount, cgroup, UTS, IPC, user, PID, network), read in the half of the flags that the kernel reads. clone3():
      ENOSYS, "no such call": its flags lie in memory, where a filter cannot read them, and a C library that is told
      so makes its thread or process with clone(). Both are what Docker's default profile answers. When the filter
      refused unshare() and setns() only, clone() with the flag of a new user namespace made a process in namespaces
      of its own wherever the machine lets an ordinary account make one.
    * syslog(), the call that reads the kernel's log: EPERM. That log is the whole machine's: what the kernel wrote
      about its devices and, by name, about the programs that died of a signal or were ended for want of memory.
      Where a machine leaves it open to every account (kernel.dmesg_restrict is 0, the kernel's own default) any
      process may read all of it by this call, which no rule of Landlock sees (the file /dev/kmsg is closed by the
      file rules). EPERM is what the kernel itself answers where that setting is 1.
    * ioctl(TIOCSTI), which puts characters into a terminal's input as if they had been typed there, and
      ioctl(TIOCSETD), which changes a terminal's line discipline (the kernel may load a module for the new one):
      EPERM, on any descriptor. (A sandbox whose program holds a terminal of whoever started it is left that way
      otherwise.)
    * chmod / chown / utime / xattr calls: do nothing and report success (Landlock does not cover them, and they
      would act on any file of the same user whose path is known). So do the newer calls of that kind, which kernels
      have since Linux 6.13 and 6.17: setxattrat(), removexattrat() and file_setattr(). While the filter did not know
      them, setxattrat() changed the mode of a file outside the sandbox where chmod() and setxattr() did nothing (an
      access list of three entries, written as the attribute system.posix_acl_access, is a mode), and
      file_setattr() set a flag of such a file.
  CPU affinity (--cpus) and rlimits (--cpu-seconds per process, --fsize) are set before the filters. So is the core
  limit: 1 where the machine pipes the memory of a process that dies of a signal to a program (kernel.core_pattern
  begins with "|": the crash reporter of a distribution), else 0. The kernel starts such a program as root, outside
  every sandbox and container, for any process that crashes, and for a pipe it does not look at the limit, with one
  exception, which is its own guard against a handler that crashes: at a limit of exactly 1 it starts nothing. (Seen
  on Linux 7.0 with apport as the handler: with the limit at 0 a process of root for every crash, with 1 none.)
  Where the pattern is no pipe the limit is 0, as it was in the published runs, and no core file is written; where
  the pattern cannot be read it is 1. A hard limit of 0 that the sandbox itself was started under cannot be raised:
  there the limit stays 0, which stops a core file and no program. Not covered: a pattern that names a socket (it
  begins with "@", on kernels that know core dumps to a socket: the kernel hands a process that dies to a server of
  the machine that listens there). That is no pipe: the limit is 0, and whether any limit keeps a process from such
  a server was not tried.

Three exceptions, for a session that runs in a container of its own. On the machine itself they would open every
terminal of the account, show every process of the machine and open a port to every program of the machine, so
session.py gives them under container isolation only, and only to an agent program whose description declares the need:
  --pty     /dev/ptmx and /dev/pts: read, write, device ioctl. The session can open pseudo-terminals and run commands
            in them (some agent programs run every command in one). TIOCSTI and TIOCSETD stay refused there too.
            /dev/tty and every other device stay closed.
  --proc    /proc: read and list, never write (some runtimes read /proc/self/maps when they start). What the scoping
            refuses stays refused: the environment, the memory, the working directory and the open files of a process
            outside the sandbox. What every account may read there is open with it: of every process of the container
            its command line and state, and of the container its mounts (/proc/self/mountinfo names the directories
            of the machine that lie behind them).
  --listen  a TCP socket may be bound to the port 0, for which the kernel gives a number of its range of local ports,
            and a socket may listen (some agent programs listen on a local port of their own when a session starts).
            No number can be bound directly. Within that range a program gets the number it wants all the same: the
            socket option IP_LOCAL_PORT_RANGE narrows the range of one socket to it, and without the option a program
            binds again until the kernel gives it (a fraction of a second). Connecting stays as it is, to the number
            of the gateway's port and no other. So a session reaches what it listens on in one case: where it
            listens on that very number on another address of its loopback, and there it talks to itself, as its
            processes can through a pipe or a file. The gateway's own address is taken, and the session cannot have
            it. In a container without a network such a port is on the container's own loopback and nothing outside
            reaches it. On the machine itself every program of the machine could connect to it, and on another
            address than the loopback the network could.

usage: llsandbox.py [--ro P]... [--rx P]... [--rw P]... [--rwx P]... [--rof FILE]... [--rxf FILE]... [--rwf FILE]...
                    [--tcp-connect PORT]... [--cpus 4,5,6,7] [--cpu-seconds N] [--fsize BYTES] [--chdir D]
                    [--pty] [--proc] [--listen] -- CMD ARGS...
"""
import ctypes
import os
import resource
import struct
import sys

libc = ctypes.CDLL(None, use_errno=True)
SYS_landlock_create_ruleset, SYS_landlock_add_rule, SYS_landlock_restrict_self = 444, 445, 446
SYS_seccomp = 317
PR_SET_NO_NEW_PRIVS = 38

EXECUTE, WRITE_FILE, READ_FILE, READ_DIR, REMOVE_DIR, REMOVE_FILE = 1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5
MAKE_CHAR, MAKE_DIR, MAKE_REG, MAKE_SOCK, MAKE_FIFO, MAKE_BLOCK, MAKE_SYM = 1 << 6, 1 << 7, 1 << 8, 1 << 9, 1 << 10, 1 << 11, 1 << 12
REFER, TRUNCATE, IOCTL_DEV = 1 << 13, 1 << 14, 1 << 15
ALL_FS = (1 << 16) - 1
FILE_RIGHTS = EXECUTE | WRITE_FILE | READ_FILE | TRUNCATE | IOCTL_DEV
RO = READ_FILE | READ_DIR
RX = RO | EXECUTE
RW = RO | WRITE_FILE | TRUNCATE | REMOVE_DIR | REMOVE_FILE | MAKE_DIR | MAKE_REG | MAKE_SYM | MAKE_FIFO | MAKE_SOCK | REFER
RWX = RW | EXECUTE
NET_BIND_TCP, NET_CONNECT_TCP = 1 << 0, 1 << 1
SCOPE_ABSTRACT_UNIX, SCOPE_SIGNAL = 1 << 0, 1 << 1
# The two exceptions (--pty, --proc) as Landlock rules. /dev/pts gets no right to make or remove anything: the kernel makes
# a terminal's node when /dev/ptmx is opened. /proc gets no right to write: not oom_score_adj, not /proc/sys, not mem.
EXTRA = {"--pty": [("/dev/ptmx", READ_FILE | WRITE_FILE | IOCTL_DEV), ("/dev/pts", RO | WRITE_FILE | IOCTL_DEV)],
         "--proc": [("/proc", RO)]}
TIOCSTI, TIOCSETD = 0x5412, 0x5423      # the two terminal requests the filter refuses: type into the input; change the line discipline


def _check(rc, what):
    if rc < 0:
        e = ctypes.get_errno()
        sys.exit(f"llsandbox: {what} failed: {os.strerror(e)}")
    return rc


def landlock(paths, tcp_ports, listen=False):
    """paths: [(path, access bits)] ; tcp_ports: ports that may be connected to ; listen: a TCP socket may be bound to the port 0."""
    abi = libc.syscall(SYS_landlock_create_ruleset, None, 0, 1)
    if abi < 6:
        sys.exit(f"llsandbox: Landlock ABI {abi} < 6: file system + TCP + scoping rules are not all available")
    attr = struct.pack("QQQ", ALL_FS, NET_BIND_TCP | NET_CONNECT_TCP, SCOPE_ABSTRACT_UNIX | SCOPE_SIGNAL)
    fd = _check(libc.syscall(SYS_landlock_create_ruleset, attr, len(attr), 0), "landlock_create_ruleset")
    for path, acc in paths:
        try:
            pfd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except OSError as ex:
            sys.exit(f"llsandbox: cannot open {path}: {ex}")
        if not os.path.isdir(path):
            acc &= FILE_RIGHTS
        rule = struct.pack("=Qi", acc, pfd)
        _check(libc.syscall(SYS_landlock_add_rule, fd, 1, rule, 0), f"landlock_add_rule({path})")
        os.close(pfd)
    for port in tcp_ports:
        rule = struct.pack("QQ", NET_CONNECT_TCP, int(port))
        _check(libc.syscall(SYS_landlock_add_rule, fd, 2, rule, 0), f"landlock_add_rule(tcp {port})")
    if listen:                                          # --listen. The port 0 of a bind: the kernel gives a number of its range of local ports; none can be bound directly
        _check(libc.syscall(SYS_landlock_add_rule, fd, 2, struct.pack("QQ", NET_BIND_TCP, 0), 0), "landlock_add_rule(tcp bind 0)")
    _check(libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "prctl(NO_NEW_PRIVS)")
    _check(libc.syscall(SYS_landlock_restrict_self, fd, 0), "landlock_restrict_self")
    os.close(fd)


# syscalls refused with EPERM inside the sandbox (x86_64 numbers). listen: Landlock's rule for bind sees no TCP socket that
# listens without bind (the kernel gives it a port on every address of the machine); it was the one socket of a session that could listen.
# syslog: the kernel's log is the whole machine's, and where a machine leaves it open every process may read it by this call.
# The last line: the mount calls that came after mount() (statmount and listmount told a process the mount table of the machine).
DENY = dict(listen=50, io_uring_setup=425, io_uring_enter=426, io_uring_register=427, sched_setaffinity=203,
            shmget=29, shmat=30, shmctl=31, semget=64, semop=65, semctl=66, semtimedop=220, msgget=68, msgsnd=69, msgrcv=70, msgctl=71,
            mq_open=240, mq_unlink=241, syslog=103, ptrace=101, process_vm_readv=310, process_vm_writev=311, kcmp=312, perf_event_open=298,
            bpf=321, userfaultfd=323, add_key=248, request_key=249, keyctl=250, mount=165, umount2=166, unshare=272, setns=308,
            pivot_root=155, chroot=161, open_by_handle_at=304, name_to_handle_at=303, fanotify_init=300, fanotify_mark=301,
            open_tree=428, move_mount=429, fsopen=430, fsconfig=431, fsmount=432, fspick=433, mount_setattr=442, statmount=457, listmount=458, open_tree_attr=467)
# syscalls that silently do nothing (return 0): Landlock cannot restrict them and they act on any path of the same user
# (the last line: the newer ones. By setxattrat the mode of a file was changed as by chmod: an access list of three entries is a mode)
NOOP = dict(chmod=90, fchmod=91, fchmodat=268, fchmodat2=452, chown=92, fchown=93, lchown=94, fchownat=260, utime=132, utimes=235,
            utimensat=280, futimesat=261, setxattr=188, lsetxattr=189, fsetxattr=190, removexattr=197, lremovexattr=198, fremovexattr=199,
            setxattrat=463, removexattrat=466, file_setattr=469)


def seccomp_filter(allow_unix=False, allow_netlink=False, listen=False):
    """socket(): TCP only (AF_INET/AF_INET6 + SOCK_STREAM + protocol 0 or 6; Landlock then decides the port); no unix, netlink,
    UDP, raw, packet or other sockets, no stream socket of another protocol. socketpair(): a unix stream or sequenced-packet
    pair, no other. ioctl(): every request but TIOCSTI and TIOCSETD. setrlimit() and prlimit64(): the core limit stays as it
    is (0 without effect), and no other process is given new limits. clone(): no flag of a new namespace; clone3(): "no such
    call" (ENOSYS). DENY syscalls -> EPERM (listen: not with listen=True, the option --listen), NOOP syscalls -> 0 without effect."""
    LD, JEQ, JGE, AND, RET = 0x20, 0x15, 0x35, 0x54, 0x06
    ALLOW, EPERM, EAFNOSUPPORT, ZERO, ENOSYS = 0x7fff0000, 0x00050000 | 1, 0x00050000 | 97, 0x00050000, 0x00050000 | 38
    prog = [                                            # (code, jt, jf, k) with symbolic targets resolved below
        (LD, 0, 0, 4),                                  # arch
        (JEQ, 0, "deny", 0xC000003E),                   # x86_64 only
        (LD, 0, 0, 0),                                  # syscall number
        (JGE, "deny", 0, 0x40000000),                   # x32 ABI
        (JEQ, "socket", 0, 41),
        (JEQ, "pair", 0, 53),
        (JEQ, "ioctl", 0, 16),
        (JEQ, "limit", 0, 160),
        (JEQ, "limits", 0, 302),
        (JEQ, "clone", 0, 56),
        (JEQ, "no_call", 0, 435),                       # clone3(): its flags lie in memory, where a filter cannot read them
    ]
    prog += [(JEQ, "deny", 0, nr) for nr in sorted(DENY.values()) if not (listen and nr == DENY["listen"])]
    prog += [(JEQ, "noop", 0, nr) for nr in sorted(NOOP.values())]
    prog += [
        (RET, 0, 0, ALLOW),
        ("ioctl", LD, 0, 0, 24),                        # args[1] = request: its low half, which is all the kernel reads of it
        (JEQ, "deny", 0, TIOCSTI),                      # (a filter that compares the whole word is passed with a bit set in the high half)
        (JEQ, "deny", "allow", TIOCSETD),
        ("limit", LD, 0, 0, 16),                        # setrlimit(): args[0] = which limit
        (JEQ, "noop", "allow", resource.RLIMIT_CORE),   # the core limit stays what main() made it: the call does nothing and reports success
        ("limits", LD, 0, 0, 32),                       # prlimit64(): args[2] = the new limits, a pointer: both halves of it
        (JEQ, 0, "new", 0),
        (LD, 0, 0, 36),
        (JEQ, "allow", 0, 0),                           # none: a question, about any process, as before
        ("new", LD, 0, 0, 16),                          # args[0] = whose limits: its low half, which is all the kernel reads of it
        (JEQ, 0, "deny", 0),                            # 0 is the caller itself. Another process: EPERM (no rule of Landlock sees this call)
        (LD, 0, 0, 24),                                 # args[1] = which limit
        (JEQ, 0, "allow", resource.RLIMIT_CORE),
        (LD, 0, 0, 40),                                 # the core limit: args[3] = where the old limits go, a pointer: both halves of it
        (JEQ, 0, "deny", 0),                            # asked for in the same call: EPERM (a call that does nothing writes nothing there)
        (LD, 0, 0, 44),
        (JEQ, "noop", "deny", 0),                       # not asked for: as setrlimit() above
        ("socket", LD, 0, 0, 16),                       # args[0] = domain
        (JEQ, "allow" if allow_unix else "deny", 0, 1),         # AF_UNIX
        (JEQ, "allow" if allow_netlink else "deny", 0, 16),     # AF_NETLINK
        (JEQ, "type", 0, 2),                            # AF_INET
        (JEQ, "type", "deny_af", 10),                   # AF_INET6
        ("type", LD, 0, 0, 24),                         # args[1] = type | flags
        (AND, 0, 0, 0xf),
        (JEQ, 0, "deny", 1),                            # SOCK_STREAM
        (LD, 0, 0, 32),                                 # args[2] = protocol: its low half, which is all the kernel reads of it
        (JEQ, "allow", 0, 0),                           # the family's own for a stream, which is TCP
        (JEQ, "allow", "deny", 6),                      # TCP by its number. No other: Landlock's TCP rules see TCP sockets only (not 262, 132, 256)
        ("pair", LD, 0, 0, 16),                         # socketpair(): args[0] = domain
        (JEQ, 0, "deny", 1),                            # AF_UNIX. No other family: its sockets are none of Landlock's, and the kernel would load a module to look
        (LD, 0, 0, 24),                                 # args[1] = type | flags
        (AND, 0, 0, 0xf),
        (JEQ, "allow", 0, 1),                           # SOCK_STREAM
        (JEQ, "allow", "deny", 5),                      # SOCK_SEQPACKET. No datagram pair (2, and 3: the kernel makes a raw unix socket a datagram socket)
        ("clone", LD, 0, 0, 16),                        # clone(): args[0] = flags: their low half, which is all the kernel reads of them
        (AND, 0, 0, 0x7E020000),                        # the seven flags of a new namespace: mount, cgroup, UTS, IPC, user, PID, network
        (JEQ, "allow", "deny", 0),                      # none of them: a thread or a process as ever. One of them: EPERM, as unshare() and setns()
        ("allow", RET, 0, 0, ALLOW),
        ("deny", RET, 0, 0, EPERM),
        ("deny_af", RET, 0, 0, EAFNOSUPPORT),
        ("noop", RET, 0, 0, ZERO),
        ("no_call", RET, 0, 0, ENOSYS),                 # "no such call": a C library then makes its thread or process with clone()
    ]
    labels, ins = {}, []
    for p in prog:
        if isinstance(p[0], str):
            labels[p[0]] = len(ins)
            p = p[1:]
        ins.append(p)
    raw = b""
    for i, (code, jt, jf, k) in enumerate(ins):
        jt = labels[jt] - i - 1 if isinstance(jt, str) else jt
        jf = labels[jf] - i - 1 if isinstance(jf, str) else jf
        assert 0 <= jt < 256 and 0 <= jf < 256, (i, jt, jf)
        raw += struct.pack("HBBI", code, jt, jf, k)
    buf = ctypes.create_string_buffer(raw, len(raw))
    fprog = struct.pack("HxxxxxxP", len(ins), ctypes.addressof(buf))
    _check(libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "prctl(NO_NEW_PRIVS)")
    _check(libc.syscall(SYS_seccomp, 1, 0, fprog), "seccomp(SET_MODE_FILTER)")


CORE_PATTERN = "/proc/sys/kernel/core_pattern"      # what the kernel does with the memory of a process that dies of a signal ("|program ...": pipes it to that program)


def core_limit(pattern=CORE_PATTERN):
    """The core limit the sandbox gives: 1 where the kernel pipes the memory of a process that dies of a signal to a program
    (it then starts no such program: the top of this file), 0 where it writes a file or nothing, 1 where that cannot be
    read; and never more than the hard limit this process has, which it cannot raise."""
    try:
        with open(pattern, "rb") as f:
            limit = 1 if f.read(1) == b"|" else 0       # (as the kernel reads it: by the first character)
    except OSError:
        limit = 1
    hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
    return hard if 0 <= hard < limit else limit


def main(argv):
    if "--" not in argv:
        sys.exit(__doc__)
    k = argv.index("--")
    opts, cmd = argv[:k], argv[k + 1:]
    paths, ports, cpus, cpu_s, fsize, chdir = [], [], None, None, None, None
    flags = dict(unix=False, netlink=False)
    for f in ("--allow-unix-sockets", "--allow-netlink"):
        while f in opts:
            opts.remove(f)
            flags["unix" if "unix" in f else "netlink"] = True
    for f in EXTRA:
        if f in opts:
            opts = [o for o in opts if o != f]
            paths += EXTRA[f]
    listen = "--listen" in opts                         # the third exception is no path: a rule for bind(), and listen() not refused
    opts = [o for o in opts if o != "--listen"]
    kinds = {"--ro": RO, "--rx": RX, "--rw": RW, "--rwx": RWX, "--rof": READ_FILE, "--rxf": READ_FILE | EXECUTE,
             "--rwf": READ_FILE | WRITE_FILE | IOCTL_DEV}
    it = iter(opts)
    for o in it:
        v = next(it, None)
        if v is None:
            sys.exit(f"llsandbox: {o} needs a value")
        if o in kinds:
            paths.append((v, kinds[o]))
        elif o == "--tcp-connect":
            ports.append(int(v))
        elif o == "--cpus":
            cpus = [int(x) for x in v.split(",") if x != ""]
        elif o == "--cpu-seconds":
            cpu_s = int(v)
        elif o == "--fsize":
            fsize = int(v)
        elif o == "--chdir":
            chdir = v
        else:
            sys.exit(f"llsandbox: unknown option {o}")
    if cpus:
        os.sched_setaffinity(0, cpus)
    if cpu_s:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
    if fsize:
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
    limit = core_limit()                                # (read here: once the sandbox is closed /proc is not)
    resource.setrlimit(resource.RLIMIT_CORE, (limit, limit))
    if chdir:
        os.chdir(chdir)
    landlock(paths, ports, listen)
    seccomp_filter(allow_unix=flags["unix"], allow_netlink=flags["netlink"], listen=listen)
    try:
        os.execvp(cmd[0], cmd)
    except OSError as ex:
        sys.exit(f"llsandbox: cannot exec {cmd[0]}: {ex}")


if __name__ == "__main__":
    main(sys.argv[1:])
