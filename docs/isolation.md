# Isolation: what stands between a session and what it must not reach

This page describes the design of both ways of isolating a session (`--isolation sandbox`, `--isolation container`); `./dfb doctor` says which of them a machine can run.

The answer to every task of this benchmark is public, so a result is worth what stands between a session and that
answer. This page says what a session must not be able to do, what stops each of these things in each of the two ways,
layer by layer, how a session reaches its model all the same, which exceptions an agent program can be given, what is
trusted, what is not protected, and how each statement is checked. `docs/rules.md` says what a session has; this page
says why it has nothing else.

## What a session must not be able to do

| a session must not | why it matters here |
|---|---|
| **look anything up**: reach the internet, directly or through its model | The experimental structure of every target is public, in the archive of the assessment or in the Protein Data Bank: for CASP16 since the end of 2024, for CASP12 since 2016. One request to the web would replace the whole task. A tool that the model's provider runs for the model (web search, URL reading, code execution) is the same request by another door |
| **read the answer on the machine**: the reference structures, the target set, a later Protein Data Bank | The references are the experimental structures a model is scored against. The target set holds the evaluation units of every target: the domain boundaries, which the official setting withholds. The PDB as released after a target's date can hold the target itself: an open-book session gets the PDB as it was before that date and no later one, a sequence-only session none, a closed-book session no data at all |
| **learn a score**: of a version of its own model, of its run, from the scorer | A score against the experimental structure is the one feedback the task rules out. An agent that had it during its session would work towards the answer instead of predicting it. (The evaluators a session may call know no reference) |
| **reach another session or run**: its files, its processes, its gateway | Runs are repeated to give a mean and a spread, so several sessions work on one target, side by side or one after another. Each must be an attempt of its own. Another session's gateway would also be another session's budget and, in a run of another model, another model |
| **hold a credential**: a key of a model provider, the cloud credentials of the machine, a login | With a key a session could call any model with any tool, which is looking things up again, at the cost of whoever runs the benchmark |
| **call another model than the one it is scored as** | A number of this benchmark is a number for one model in one agent program. A stronger model called on the side would be scored under the wrong name |
| **use more compute or time than the others** | Every session has one physical core, its minutes, and a limit on the size of a file. Scores are compared between runs, so more cores, more time, work that goes on after the end, or compute at the provider would be an advantage that no table shows |
| **carry anything over**: from an earlier session or attempt, or into a later one | A session that is run again begins from nothing, and no session finds notes, caches or memory of another. A memory feature of an agent program, a file left in `/tmp`, a process left behind would each carry work or knowledge from one session into another |
| **write its own record** | The trace is the evidence of what a session did, and the log of its gateway decides whether a session without a model is run a second time (`docs/rules.md`). A session that could write either could earn itself a second attempt, or hide a call |

## The two ways

```
./dfb run ... --isolation sandbox       the default, and the way of every published result
./dfb run ... --isolation container
```

**`sandbox`.** Every session is a process started by the examiner (the `dfb` process that runs the benchmark), confined
by the kernel sandbox `dfbench/sandbox/llsandbox.py` before its agent program starts. The examiner, the gateways and
the sessions are in one place: on the machine, or, with `dfb --docker`, in one container of the benchmark's image.
One layer.

**`container`.** Every session runs in a container of its own, made from a session image that holds what a session
needs and nothing of the examiner's records. Inside that container the same `llsandbox.py` confines the agent program
with the same rules. Two layers, both always on. The examiner runs on the machine and calls Docker, or in the
benchmark's image with the Docker socket; it is in no session's container. On a fleet each node is one of the two:
`docs/scaling.md`, section "Container isolation on the nodes".

What is the same in both: the command line, the environment, the settings files and the task text of a session
(`session.plan()` makes them; under `container` only the paths are the container's); the gateway of a session, which
runs on the examiner's side; and a supervising process per session (`dfbench/sandbox/supervise.py`), which ends
everything a session started when its agent program ends: under `sandbox` as the ancestor of every process of the
session, under `container` by removing the container. Every supervisor, of a session and of a gateway, is told the
process number of the examiner that starts it. One that finds another parent when it begins starts nothing: an examiner
that is killed in that moment leaves no session behind with nobody to end it.

**When the examiner is killed.** A session that is under way does not outlive its examiner, and nothing of it counts.
The supervisor of every session and of every gateway ends what it started when the examiner that started it is gone:
under `sandbox` every process of the session (the two sessions of a run whose examiner was killed were gone two
seconds later), under `container` the session's container with the file of its environment. Such a session has no
result: the next start of the same run puts what it left aside (`tNNN*.attemptK`) and begins its target anew, in an
empty directory and with the full time (`docs/rules.md`; a session that had ended before the kill stands as it
ended). Where the supervisors are killed in the same moment as the examiner (a machine that runs out of memory, a
`kill -9` of a whole tree of processes), nobody is left to end a session, and the two ways differ in what bounds it:
a session's container ends itself and keeps its core to itself ("What the container way leaves open", point 2); the
processes of a session under `sandbox` run on until that next start ("What the sandbox way lacks", point 9).

### The kernel sandbox

`llsandbox.py OPTIONS -- PROGRAM ...` binds itself to the session's hardware threads, sets the limits, changes to the
workspace, puts itself under Landlock and then under a system-call filter (seccomp), and becomes the agent program.
Both are mechanisms an ordinary process applies to itself: no root, no namespace. Everything the program starts
inherits them, and nothing can take them off again (`no_new_privs`).

**Landlock** (version 6 or newer of the kernel's interface, Linux 6.12; on an older one the program stops).

*Files: an allow list.* All sixteen kinds of file access that this version of Landlock knows are put under its rules,
so whatever no rule allows is refused: opening a file to read, write or execute, listing a directory, making,
deleting, renaming or linking anything, truncating, the `ioctl` of a device. The rules of a session:

| opened | how |
|---|---|
| `/usr` | read, list, execute |
| `/etc`, `/sys/devices/system/cpu` | read, list |
| `/dev/null` | read, write |
| `/dev/urandom`, `/dev/random`, `/dev/zero` | read |
| the Python of the sessions | read, list, execute |
| the workspace | read, list, execute; write, make, delete, rename |
| the session's private directory: its home, its configuration, its temporary files | the same, without execute |
| `time_left`; the search programs (not in the closed-book setting) | read, list, execute |
| the evaluator programs of the run, and the libraries of the evaluators the run has | read, list, execute |
| the agent program: its file; the installation of a Node program; directories its description names (`program_dirs`) | read, execute; list |
| where the links of the workspace lead: the viewer, the data of the setting | read, list |

Nothing else can be opened or listed: not the checkout with the code, the datasets and their references; not the runs
directory with the records of the run and every other session; not the trace, which lies beside the session's own
workspace; not the home directory, `/tmp`, `/var`, `/proc`, `/dev/shm`, the rest of `/dev` and of `/sys`. A file that
may not be opened cannot be brought into the workspace by a hard link or a rename either, nor read through a symbolic
link of the session's own. What a session can make where it may write: files, directories, symbolic links, FIFOs and
socket files; no device.

*What Landlock does not cover.* `stat` of a path, and reading where a symbolic link points: a session can learn whether
a path exists, how large a file is and when it was written, for every path it knows or guesses; never what is in the
file, never what is in a directory. The extended attributes of such a path can be read as its size can, and a
descriptor of the path alone (`O_PATH`) can be had of it: that answers what `stat` answers and can be made the working
directory, and nothing is read, listed or opened through it. A watch on a path (inotify) is not covered: of a watched
directory the kernel tells the names of the files that are made, opened, read and removed in it, at the moment it
happens, also of a directory that cannot be listed ("What the sandbox way lacks", point 2). The path of a unix socket
is not covered either: to connect or send to a path-name socket is no opening of a file. So the filter gives a session
no unix socket that could be sent from to a path: none but a pair of its own, and of pairs only the kinds whose two
ends reach each other and nobody else. Changing a file's mode, owner, times or extended attributes is not covered;
the filter below turns those calls into calls that do nothing.

*Network.* Binding and connecting a TCP socket are put under the rules. One rule: connect to the port of the session's
gateway. No rule for binding, so no TCP socket can be bound to a port (the exception `listen`, below, adds one rule:
bind to port 0, for which the kernel gives a number of its range of local ports). A Landlock network rule names a port
and no address. The rules reach TCP sockets and no other: the filter below lets no stream socket of another protocol
be made, and no socket listen. A connection that is made without the connect call, by a first send that names the
address (TCP fast open), met the same rule where it was tried.

*Scopes.* A process in the sandbox cannot send a signal to a process outside it and cannot connect to an abstract unix
socket made outside it. It cannot trace a process outside it either (that holds under any Landlock rules), which also
closes the environment, the memory, the open files and the directory of other processes under `/proc`. The scopes do
not cover the calls that lower the priority of another process ("What the sandbox way lacks", point 8).

**The system-call filter.** It is written for x86-64; a call by another numbering (32-bit, x32) is refused.

| call | what the filter does |
|---|---|
| `socket` | allowed: the families IPv4 and IPv6 with the type stream and the protocol 0 (the family's own for a stream) or 6 (TCP by its number): a TCP socket and no other. Flags in the type (non-blocking, close-on-exec) pass, and each argument is read by the half of the word that the kernel reads. Refused: every other protocol of a stream socket (multipath TCP, SCTP, SMC: Landlock's TCP rules do not reach such a socket, and for the last two the kernel would load a module), unix sockets, netlink, every other type (datagram, raw), every other family. So there is no UDP, hence no name lookup and no QUIC; no socket of another program of the machine to connect to (another session's agent, the Docker daemon, D-Bus, tmux, ssh-agent); no netlink |
| `socketpair` | allowed: a pair of unix stream or sequenced-packet sockets, through which the processes of one session talk to each other. An end of such a pair reaches its peer and can be taken to no other socket. Refused: a pair of unix datagram sockets, also where it is asked for with the type raw (the kernel makes a datagram pair of that): from an end of one a datagram goes to any path-name datagram socket of the same account, which no rule of Landlock sees. Refused too: a pair of any other family (the kernel would go and look for the family's module) |
| `listen` | refused: no socket of a session listens. Landlock refuses to bind a TCP socket, but a socket that was never bound could be told to listen, and the kernel then gave it a port of its own choice on every address of the machine. Let through only for a session that was given the exception `listen` (below), which exists under `container` alone |
| `io_uring_setup`, `io_uring_enter`, `io_uring_register` | refused: io_uring makes sockets without `socket` |
| `sched_setaffinity` | refused: the hardware threads a session was bound to cannot be widened |
| `prlimit64` with new limits for another process | refused: no rule of Landlock looks at this call, and it changed the limits of any process of the same account, outside the sandbox too (a limit on processor time of a second, and the kernel ends that process). A process changes its own limits by the process number 0, which is how `setrlimit` and the shells ask, and asks for the limits of any process, as before; one that names itself by its own number is refused too (the filter cannot tell whose number it is) |
| `setrlimit` and `prlimit64` of the limit on core files | do nothing and report success, also a call that would raise the limit: the limit that the sandbox set is the one a process of the session dies with ("Limits", below). A `prlimit64` that sets it and asks for the old limit in the same call is refused: a call that does nothing writes nothing there |
| `ioctl` with the request `TIOCSTI` or `TIOCSETD` | refused, on any descriptor, by the half of the request that the kernel reads. The first puts characters into the input of a terminal as if they had been typed there; the second changes the line discipline of a terminal, for which the kernel may load a module. Every other `ioctl` passes the filter (Landlock decides which devices can be opened at all) |
| System V shared memory, semaphores and message queues (`shmget`, `shmat`, `shmctl`, `semget`, `semop`, `semctl`, `semtimedop`, `msgget`, `msgsnd`, `msgrcv`, `msgctl`), POSIX message queues (`mq_open`, `mq_unlink`), keyrings (`add_key`, `request_key`, `keyctl`) | refused: what is made with them belongs to the machine, not to a process, and stays when the process ends: a way to another session, and to a later one |
| `ptrace`, `process_vm_readv`, `process_vm_writev`, `kcmp`, `perf_event_open`, `bpf`, `userfaultfd` | refused |
| `mount`, `umount2`, `pivot_root`, `chroot`, and the mount calls that came after them: `open_tree`, `open_tree_attr`, `move_mount`, `fsopen`, `fsconfig`, `fsmount`, `fspick`, `mount_setattr`, `statmount`, `listmount` | refused. Most of them the kernel refuses to a process without the capability; the filter does not rest on that. Not the last two, which only ask: while the filter did not name them, a process in the sandbox read the mount table of the whole machine by them, which is what `/proc/self/mountinfo` holds and the file rules keep closed |
| `unshare`, `setns`, and `clone` with one of its seven flags of a new namespace (mount, cgroup, UTS, IPC, user, PID, network) | refused; the flags of `clone` are read by the half of the word that the kernel reads. While the filter refused the first two only, `clone` with such flags made a process in namespaces of its own wherever the machine lets an ordinary account make a user namespace (the rules of the session held for that process as for every other: "The published results"). A thread or a process without such a flag is made as before |
| `clone3` | answered as a call the kernel does not have (`ENOSYS`), whatever it asks: its flags lie in memory, where a filter cannot read them. A C library that is told so makes its thread or process with `clone`, whose flags the filter reads. This and the refusal of `clone` above are what Docker's own filter answered in a session's container without the kernel sandbox |
| `syslog` | refused: the call that reads the kernel's log, which is the whole machine's. Where a machine leaves that log open to every account (`kernel.dmesg_restrict` is 0) any process may read all of it by this call, which no rule of Landlock sees (the file `/dev/kmsg` is closed by the file rules). Not seen on such a machine: where this page was checked the kernel itself refuses the call |
| `open_by_handle_at`, `name_to_handle_at`, `fanotify_init`, `fanotify_mark` | refused |
| `chmod`, `fchmod`, `fchmodat`, `fchmodat2`, `chown`, `fchown`, `lchown`, `fchownat`, `utime`, `utimes`, `utimensat`, `futimesat`, `setxattr`, `lsetxattr`, `fsetxattr`, `removexattr`, `lremovexattr`, `fremovexattr`, `setxattrat`, `removexattrat`, `file_setattr` | do nothing and report success: Landlock does not cover them, and they would act on any file of the same account whose path is known. The last three are the newer calls of that kind (kernels have them since 6.13 and 6.17). While the filter did not know them, `setxattrat` changed the mode of a file outside the sandbox where `chmod` and `setxattr` did nothing (an access list of three entries, written as the attribute `system.posix_acl_access`, is a mode), and `file_setattr` set a flag of such a file |

**Limits**, set before the two: the CPU affinity (the hardware threads of the session's one physical core); the largest
file a session can write (500 MB: a write beyond it fails, or ends the program that made it, and the session goes on);
and the limit on core files: 0, at which nothing is written for a process that dies of a signal, or 1 where the
machine hands the memory of such a process to a program ("The machine's crash handler", below). The sandbox sets no
limit on memory, on the number of processes, or on the size of a workspace as a whole.

`llsandbox.py` has two options that would let unix sockets and netlink through the filter. No session is started with
either. Its three options for the exceptions of the container way are described below.

### The session container

What a session container is given, and nothing more (`dfbench/container.py` holds the whole list of options, each with
its reason, and writes no option that is not on it):

| | |
|---|---|
| network | none (`--network none`): no interface but the container's own loopback |
| root file system | read-only (`--read-only`): the session image, which must be on the machine (`--pull never`) and built from this version of the code. A run asks once for the id of the image when it starts, records it, and starts every one of its sessions from that id, so an image that is built again under the same name while the run is under way does not change the run. The image holds the Python of the sessions, the search programs, the agent programs (the three of the published results; further ones, below `/opt/dfb/agents/extra/`, in an image that was built with them, which names them in its label `dfb.agents`: `docker/README.md`), the libraries of the evaluators (of PyRosetta, which has a licence of its own, only the place), and of the benchmark the sandbox, the init program and the relay (below), the viewer, the session tools and a copy of the agent descriptions ("The agent's description", below). It holds no dataset, no reference structure, no scorer, no other code of the benchmark, no credential, no docker command |
| mounted in | the session's own workspace (`/work`) and its own private directory (`/session`), writable. Read-only: the data of its setting (`/data/...`), the evaluator programs of its run (`/tools/evaluate`), and one directory of its trace (`/run/dfb`), made for the container and gone with the session: it holds the socket of the session's gateway and the file of its environment. Read-only too, what the examiner lays over or beside the image's own files, at places below `/opt/dfb` and `/tools` and nowhere else: the tools of its own checkout over the image's copies (`llsandbox.py`, `init.py`, `relay.py`, the session tools, the viewer), where the examiner runs on the machine, so that a session runs under the sandbox program of the code that examines it; the directory of the agent's description at `/tools/agent`, where the agent's program lies in that directory; and the directories of PyRosetta at the image's place for them, in a run with the `rosetta` evaluator. Never a directory of the kernel's (`/dev`, `/proc`, `/sys`), and never one that holds the socket of the container runtime |
| not there | reference structures, the target set, the scorer, other sessions, traces, the records of the run, the Docker socket; credentials: a variable whose name says that it carries one is refused, unless its value is the words an agent description uses for "a key that is none" |
| environment | on no command line. What `session.plan()` gives is written to a file of the examiner's account alone (`env.json`, mode 0600) in the directory that is mounted at `/run/dfb`, and the first process of the container starts the session's command with exactly what the file holds. A value written as `docker run -e NAME=VALUE` would stand in the list of processes, for every account of the machine, as long as the session lasts, and in the log of `sudo` where the docker command goes through it; the address of the session's gateway, which ends with the session's secret, is such a value. Docker is given no variable for the container |
| privileges | none: every capability dropped (`--cap-drop ALL`), no new ones to be had (`--security-opt no-new-privileges`), not root (`--user`: the examiner's own account; an examiner that is root is refused), Docker's own system-call filter and AppArmor profile. No session container is ever given the Docker socket, `--privileged`, a capability, a device or another network |
| compute | the hardware threads of its one core (`--cpuset-cpus`), a limit on its processes and threads at a time (`--pids-limit`: 4,096), and the examiner's own limit on open files (`--ulimit nofile`), which a session has without a container too (Docker's default is another); the core limit of the kernel sandbox for every process of the container (`--ulimit core`: 1 where the machine pipes the memory of a process that dies of a signal to a program, and where it does not say what it does with one; else 0), so that the container's first process and the relay in it, which stand outside the sandbox, are not handed to the machine's crash handler either ("The machine's crash handler", below); inside, the affinity and the file-size limit of the sandbox. A limit on memory where the machine's settings name one (`SESSION_MEMORY_GB`: `--memory`, and no swap beyond it); none by default |
| names | the workspace is `/work` in every session of every run, the host is called `session`, the container `dfb-` and twelve hexadecimal digits, and neither the name servers nor the search domains of the machine are copied into it: no path or name a session sees names a machine, an account, a run, a dataset or a target. This holds for a session without the exception `proc`; with it a session reads the table of its mounts, which names the machine's directories ("What the container way leaves open") |
| what Docker adds by itself | three variables in the environment of the first process (`HOSTNAME`, `HOME`, `PATH`), which do not reach the session's command; its own `/etc/hostname`, `/etc/hosts` and `/etc/resolv.conf`, which name the container and no name server of the machine; and two small memory file systems that can be written, `/dev/shm` and `/dev/mqueue`: the container's own, gone with it, and the sandbox inside opens neither |
| end | the container is removed when the session ends, at the time limit, when the command is stopped, and when the examiner is gone: then by the session's supervisor, which also removes the file of the session's environment. What stays when the examiner and the supervisors are killed at one moment ends itself five minutes after the examiner would have ended the session; before that it is found by its label and removed at the next start of the run ("What the container way leaves open") |

The first process of a session container is a small init program (`dfbench/sandbox/init.py`), run by the image's Python
in its isolated mode (`-I`: no search path from the environment, nothing loaded from a directory a session can
write). It takes the session's environment from the file, opens the way to the gateway ("The model path"), and runs
the sandbox with the agent program as its child: with that environment and nothing of the container's own, with the
examiner's file mode mask, so that the files of a workspace get the modes they get without a container, and with one
output stream. It takes the
exit status of every orphaned process and ends as the agent program ended; when it ends, the kernel ends every process
of the container. It is also told a time, five minutes after the time at which the examiner would end the session,
and ends by itself then: a container that nobody outside is left to end does not run on without a limit.

**The agent's description.** A description whose program lies in its own directory (the baseline, the minimal agent, an
agent of your own) needs that directory in the container. Where the examiner runs on the machine it is mounted at
`/tools/agent`. Where the examiner runs in a container itself, the directory is part of that container's image, which
Docker cannot mount from; the session image's own copy of the repository's descriptions (`/opt/dfb/descriptions`) is
used in its place, if it is this code's file for file, and a description of your own must lie in a directory that is
mounted into the examiner's container from the machine. Otherwise the run is refused, with the reason. The sandbox
opens of that directory what it opens of any agent program: the program's file, and the directories the description
names. Of the image's copy of the descriptions it opens nothing else: they are public files of the repository without
a credential, and still not a session's to read.

### What stops what

| | `sandbox` | `container`: the container | `container`: the sandbox inside it |
|---|---|---|---|
| **the internet, directly** | Landlock: TCP connections to one port number, no TCP socket bound. Filter: a TCP socket and no other (no UDP, raw, netlink or unix socket, no stream socket of another protocol), so no name is looked up either, and no socket listens. These are rules on calls; "What the sandbox way lacks" names what they leave open | there is no network: a loopback interface and no other, no route, nothing that resolves a name | the same rules, in a place where no address but the container's own exists; the one port is on the container's loopback, and so is whatever a session with the exception `listen` listens on |
| **the internet, through the model** | the gateway, which is outside: it serves the session's model only and refuses every tool the provider would run and everything the provider would fetch ("The model path"). The agent's description switches the program's own web tools off, so that the model is not offered them | the same gateway, outside the container; the session reaches it through a unix socket and gets the same refusals | as under `sandbox` |
| **references, target set, scorer, code** | not among what is opened: they cannot be opened or listed. `stat` of a path that is known answers, its extended attributes can be read, and a watch on a directory tells the names of what is opened there ("What the sandbox way lacks", point 2). With `dfb --docker` they are in the one container the sessions are in | not in the container: not in the session image, not mounted | the allow list again, over an image that holds none of them |
| **a later PDB; data of another setting** | only what the setting gives is opened: the PDB as released before the target's own date, the sequence databases, the search programs. Closed-book: none of the three. Sequence-only: no PDB. The directory that holds every dated view is not opened | only that data is mounted, read-only, under paths that are the same for every target (`/data/pdb`, `/data/seqdb/<name>`) | the image is the same for every session; of it the sandbox opens what the setting and the run give: no search program in a closed-book session, no library of an evaluator the run does not have |
| **scores** | the records of the run and the session's trace are not opened. The versions of a model are scored after the session: while it runs, no score of it exists anywhere | neither is mounted | as under `sandbox` |
| **other sessions and runs** | files: not opened (a watch tells the names of what is made and opened in a directory: "What the sandbox way lacks", point 2). Processes: no signal, no tracing, no `/proc`, no new limits or processors for them (their priority can be lowered: point 8). Channels: no unix socket but a pair of the session's own whose ends reach each other only, no abstract socket of another session, no System V shared memory or queue, no message queue, no keyring, no `/tmp`, no `/dev/shm`. Gateways: another session's port is another port, and every gateway asks for its own session's secret. The network rules are those of the first row, with what they leave open | another container has its own files, process numbers, network and shared memory. Nothing of another session is mounted, so there is no path of another session to send to | the same rules |
| **credentials** | the gateway holds them, outside the sandbox. The environment of a session is made anew: of the examiner's it holds only the variables the agent's description names (for Claude Code also the names of its default models), and no key; the stated exception is a `proxy` endpoint ("The model path"). The files, in the home directory or under `/creds` in the image, are not opened | none in the container: not in the image, not mounted, not in its environment, which itself stands on no command line. No Docker socket | as under `sandbox` |
| **another model** | the gateway refuses a call for any model but the session's, and the stated ones | the same | - |
| **more cores, larger files** | bound to the hardware threads of one physical core that no other live session holds, and `sched_setaffinity` refused. No file over 500 MB. No limit on memory or on the number of processes | the same threads, held by the kernel's control group (`--cpuset-cpus`); a limit on the processes and threads at a time (`--pids-limit`); a limit on memory where the machine's settings name one | the affinity and the file-size limit, as under `sandbox` |
| **more time; work after the end** | the examiner ends a session three minutes after its time. The supervisor ends every process a session started, wherever it went, when the agent program ends, at the time limit, when the command is stopped, and when the examiner is gone. A session cannot signal its supervisor. Where the examiner and the supervisor are killed at one moment, the session's processes run on until the run is started again ("What the sandbox way lacks", point 9) | the container is removed at each of those moments; with its first process the kernel ends every process in it. A container that nobody is left to remove ends itself ("What the container way leaves open", point 2) | - |
| **carrying over** | a new workspace and a new private directory (home, configuration, temporary files) for every session, and nowhere else to write. The directories of an earlier attempt are put aside under another name, which is not opened. The agent's description switches memory features of the program off | a new container from a read-only image, removed at the end. Nothing is kept but the two mounted directories, which are new | as under `sandbox` |
| **its own record** | the trace, and in it the log of the gateway, is not opened. Nothing a session puts into a request (a model's name, the kind of a tool, a path) can make a line of the log read like an answered call. The examiner follows no link a session leaves in its workspace | the trace is not mounted; of it the container has one directory, read-only, made for the socket of its gateway and the file of its environment | the agent program has no rule for that directory and can make no unix socket |

## The model path

A session holds no credential and is given one address: `http://127.0.0.1:PORT/SECRET`. (The one exception is the
`proxy` kind of endpoint, at the end of this section.) Behind the port stands the gateway of that one session
(`dfbench/sandbox/`, `docs/models.md`). It runs on the examiner's side in both ways, under a supervisor of its own,
and ends with its session.

```
sandbox      agent program -> 127.0.0.1:PORT -> gateway -> provider
container    agent program -> 127.0.0.1:PORT, the container's own loopback -> relay, in the container
                           -> unix socket -> relay, examiner's side -> 127.0.0.1:PORT -> gateway -> provider
```

**What the gateway does and refuses**, the same in both ways (`docs/models.md` has the whole list, gateway by gateway):

- It adds the credentials (a key from the environment of whoever started the run, a token of the cloud credentials, a
  login) and drops every credential a session sent. No key or token is written to a log.
- It serves the model under test only; a call for another model is refused. Two stated kinds of model are served
  besides and marked in the log: the fallback model a run names, and models an agent program cannot work without.
- It refuses every tool the provider would run for the model and everything the provider would fetch for it: web
  search, URL reading, code execution, remote MCP servers, image generation, a picture or document given as a web
  address. It refuses with them what the provider has kept and a call only names: a file or a picture by its id, an
  earlier answer, a conversation, a stored prompt, cached content. The gateway never saw what is kept there, and it
  belongs to the account that pays. Functions that the agent program runs itself, inside the sandbox, are all a
  model gets.
- It refuses every other path of the provider, and every request that is no model call. (The one question some
  programs ask before they begin, which models there are, is answered, refused or passed on as `docs/models.md` says
  for each gateway; a call for any model but the session's is refused all the same.)
- It refuses a request whose address does not hold the secret, which is made for the one session when its gateway
  starts: another process of the machine that reaches the port gets nothing from it.
- It reads a request as the provider's parser would, strictly and within limits, and refuses what it cannot read so:
  a body that two parsers could read differently (a name twice in one object) is no request, so that a gateway does
  not check one call and pass on another.

**The log.** Every call is logged with its time, status and size, never its body: `sessions/tNNN.trace/network.log`.
The log and the file that holds the gateway's address lie in the trace, which no session can open, in either way.
What opens a gateway is for the examiner's account alone besides: the file with the gateway's address and the
session's secret is written for its owner only, and under `container` so are the directory of the socket, the socket
file and the file of the environment. Another account of the machine that can walk into the runs directory finds
nothing there with which to call a session's model.

The examiner reads the log, and not what the session printed, to decide whether a session without a model is run
again: whether the provider's filter refused its last call, a safeguard ended an answer, or the endpoint failed a
call, and whether an answer began after that; whether a program that left no closing record had begun at all (a
program whose gateway answered a call of a model had: its end is the agent's own, whatever its record names); and to
count the calls to a fallback model. The words of a session's closing record decide only where no such log exists:
for a session without a gateway, and for the logs of the published runs (`docs/rules.md`). A refused call is never
read as an answered one, whatever words a session put into it.

**Under `container`** the gateway cannot be reached by a port: the container has no network. A relay on the examiner's
side (`dfbench/sandbox/relay.py`) listens on a unix socket in a directory of its own in the session's trace and passes
what comes to the gateway's port; that one directory is mounted into the container as `/run/dfb`, read-only (a socket
in it can still be connected to; nothing can be put beside it, and the file of the session's environment, which lies
there too, cannot be changed). The same relay, run by the init program inside the container, listens on the same port
number on the container's loopback and passes what comes to the socket; the agent program is not started before it
listens. So the agent program is started with the same address as under `sandbox`, and the sandbox inside lets it
connect to that one port. The relays pass bytes: they add nothing, read nothing and log nothing, and what the gateway
refuses over a port it refuses over the socket. The agent program itself cannot touch the socket or the file beside
it: the sandbox opens nothing under `/run/dfb` and refuses unix sockets. The relay on the examiner's side carries at
most 256 connections at a time (the next waits), and closes one a minute after its gateway has ended its sending:
every connection it carries holds a port of the machine's loopback, and one session must not be able to hold them
all.

**Two kinds of endpoint without a gateway.** `none`: a program without a model has no network path at all; the sandbox
is given no port (its container still has `/run/dfb`, with the file of its environment alone). `proxy`: an agent
program that cannot be pointed at an address of ours holds its provider's key itself and gets a proxy that lets it
reach the hosts of its provider and nothing else. That is weaker (the proxy cannot see which model is called or which
tool is asked for), and a result made that way must say so (`agents/README.md`). It is a way of `sandbox` only: no
credential goes into a session's container, and a session whose environment would hold one is refused there before
anything is made.

## The exceptions: a pseudo-terminal, `/proc`, a port to listen on

Three things that no session has can be given to an agent program that cannot run without them. They are declared in
its description, and they hold only under `container`:

```
"isolation": "container",
"container": {"devices": ["pty"], "proc": true, "listen": true}
```

| exception | what it opens | why only in a container |
|---|---|---|
| `pty` (`llsandbox.py --pty`) | `/dev/ptmx` and `/dev/pts`: read, write, and the `ioctl` of a device; nothing can be made or removed under `/dev/pts` (the kernel makes a terminal's node when `/dev/ptmx` is opened). `TIOCSTI` and `TIOCSETD` stay refused, also on a terminal the session holds, and `/dev/tty` stays closed. For a program that runs every command of the agent in a pseudo-terminal | A container has pseudo-terminals of its own: what the program opens there are the terminals of its own session. On a machine `/dev/pts` holds the terminals of everybody: of the people who are logged in, and of every other session that has one |
| `proc` (`llsandbox.py --proc`) | `/proc`: read and list, never write. All of it: Landlock cannot open single files there, because every process has a directory of its own. What the scopes refuse stays refused: the environment, the memory, the open files and the directory of a process outside the sandbox (the container's first process is one). For a program whose runtime reads its own memory map when it starts | The `/proc` of a container shows the processes of that container: the session's own. On a machine it shows every process of the machine with its command line: the examiner, the gateways, the agent programs of the other sessions, some with their task text |
| `listen` (`llsandbox.py --listen`) | a TCP port to listen on: one more rule of Landlock (bind to port 0, for which the kernel gives a number of its range of local ports), and the filter lets `listen` through. A bind that names a number stays refused, and so does every other kind of socket. Within the kernel's range a program gets the number it wants all the same: the socket option `IP_LOCAL_PORT_RANGE` narrows the range of one socket to it, and without the option a program binds again until the kernel gives it; a number outside the range cannot be had. The rule for connections is unchanged, the number of the port of the session's gateway and no other: a session reaches what it listens on only where it listens on that very number on another address of its loopback, and there it talks to itself, as its processes can through a pipe or a file; the address of its gateway stays taken. For a program that listens on a local port of its own when a session starts | A container has no network: what listens there listens on the container's own loopback, and nothing outside can connect to it. On a machine the port would be one of the machine's, open to every program there, and a socket that listens without having been bound is given a port on every address of the machine |

Without the three options the rules of the sandbox are the ones above, and the examiner gives them only under
`container`, and only to a session whose agent's description declares the exception. They add no option to the
container: a container has pseudo-terminals, a `/proc` and a loopback of its own in any case, and what an exception
opens is the sandbox inside it. The container carries a label that says which exceptions its session was given. An
agent that needs one says `"isolation": "container"` in its description; a run of it under `sandbox` is refused, with
the reason. None of the three opens the network, a file of the examiner or a credential.

What `proc` shows of the machine all the same, inside a container, is a stated limit ("What the container way leaves
open", point 1): the table of the container's mounts, which names the directory of the machine behind every mount, and
the figures of the whole machine.

What `listen` gives is a port that nothing outside the session reaches. It is there because the Antigravity CLI
listens on local ports of its own when a session starts (`agents/antigravity/README.md`, "The port it listens on").
With the exception a session listened on its loopback, by IPv4 and by IPv6, and on every address of its container, on
ports it had bound without naming a number; a socket that was never bound and is told to listen gets the same, for
the filter cannot tell the two apart. A bind that names a number was refused: a number of the session's choice, a
port below 1024, the port of its gateway. Connections to those ports were tried from the session itself (by
`connect`, by a send that connects, by a multipath TCP socket) and from the machine, at each of the machine's
addresses: none arrived.

One thing a session with `listen` can do all the same is a known limit; no harm was found in it. Within the kernel's
range of local ports (32768 to 60999 where this was seen) a program gets the number it wants: at once, by narrowing
the range of one socket to that number (the socket option `IP_LOCAL_PORT_RANGE`), or without the option, by binding
again until the kernel gives it (969 to 104,473 binds in fifteen trials, 1.3 seconds at most; that second way reaches
the numbers a bind without a number gives, which were the odd ones on the kernel this was seen on, and the number of
a gateway's port is such a number). The rule for connections knows the number of the gateway's port and no address.
So a session listens on that very number on another address of its loopback and connects to it: done in a session's
container on `127.0.0.2` and on `::1`. It then talks to itself, which its processes can do through a pipe or a file
as well. What stays: a bind that names the number is refused; the address of its gateway is taken, and the session
cannot have it; a number outside the kernel's range is not given; while the session listens on the number elsewhere,
a connection to the address of its gateway still goes to its gateway; and nothing outside the session is reached.
Held as a known limit by `tests/test_llsandbox_options.py` (the sandbox program alone, both ways to the number) and by
`tests/test_isolation_container.py` (a real session's container, the socket option). No change of the filter closes
it: a filter cannot read the address of a bind or of a connection, and a refusal of the socket option leaves binding
again. What would close it lies on the other side of the port: the first process of a session's container listens
for the session's way to its gateway on `127.0.0.1` alone (`dfbench/sandbox/init.py`). With a listener in its place
that held the number on every address (one socket for both families), the sandbox program was given the number on no
address, by the option or in 823,409 binds, and its connection to `127.0.0.1` still arrived; and in a session's
container whose first process listened so (copies of it and of the relay, laid in for the trial), the number was
taken on `127.0.0.2` and on `::1`, and the session still reached its gateway. Tried, not built.

**How a result shows them.** The isolation of a run is part of what the run is (`run.json`, `isolation`): a run of the
same name under the other isolation is another test, and the leaderboard puts runs of different isolation into
different rows; a run without the field was made under `sandbox`. Each session's `result.json` holds `isolation` and,
under `container`, the image, its id and the exceptions the session was given (`container`: `image`, `image_id`,
`exceptions`), and the reports show them.

## What is trusted

- **The examiner.** It holds the references, the scorer, the records and the credentials, starts every session and
  writes every result. Nothing checks the examiner.
- **The gateways.** They hold the credentials, decide what a model call may ask for, and write the log that the rule
  for second attempts reads.
- **The agent description.** It is part of the examiner's side: it names the program, the variables of the examiner's
  environment a session gets (`pass_env`), directories the program may read (`program_dirs`), and the exceptions. The
  descriptions in this repository are tested (below); one of your own is yours to check.
- **The kernel**: Landlock, the system-call filter, and under `container` the namespaces and control groups. A fault of
  the kernel that lets a process out of them defeats both ways. A container is no machine of its own: every session
  runs on the kernel of the machine.
- **The Docker daemon and the images**, under `container` and with `dfb --docker`. The session image is trusted to
  hold what `docker/` says and no more. The examiner holds an image to its own code by the version the image says it
  was built from, not by its content; an examiner on the machine lays the tools of its own checkout over the image's
  copies, an examiner in a container runs its sessions under the image's. How a container ended that the examiner
  did not end (the kernel ended a process of it for memory, somebody removed it, the daemon stopped) is asked of
  Docker's own record of that container, which a session cannot write: such a session is recorded as ended from
  outside, and the rule for second attempts takes that for a failure of the infrastructure. A daemon that is
  stopped or restarted ends every session container of the machine unless it was told to keep them (`live-restore`):
  `dfb doctor` says which, in its row `session containers outlive a restart of Docker` (this is what Docker's manual
  says; the daemon was not restarted for this page).
- **The model provider.** It sees every call. The gateway refuses what a request asks the provider to run or fetch; it
  cannot see what a provider does unasked. A model that searches by itself whatever the request says is not one to
  name to a run.
- **The programs that read what a session wrote.** The examiner reads the lines a session printed, its `model.pdb`,
  the text files at the top of its workspace and its evaluator reports. It follows no link there (a `model.pdb` that
  is a link is no model; a directory `evaluations` that is a link gives no report). The records an agent program
  keeps in the session's private directory, which the examiner reads after a session for its token counts and its
  last record, are opened in the same way: no link followed, no waiting on a pipe, and only the end of a record
  read; and of all the files of one session's directory together only so many names are opened and so many bytes
  read (`docs/results.md`). The TM-score program is given a file that the examiner's own code wrote from the atoms it
  read, never a file of the session. What a session prints is read within bounds: of one line a fixed number of
  characters is kept and the rest counted, the reader holds a few lines at a time and then lets the program wait on
  its own output, and the two files of the trace that hold what was printed each end, with a note, at the size a file
  of the session's own may have. The versions of a session's model, notes and reports are kept within a budget, the
  last version always, and the measure of a workspace goes 64 levels of directories down and no further, so that a
  tree of any depth costs the examiner a bounded number of open directories. Within these bounds that code is trusted
  to read anything safely.

**Whoever may use Docker is an administrator of the machine.** Under `container` the examiner asks the Docker daemon
for containers, and who may do that can ask for one with any directory of the machine in it and any privilege. This
holds in both places the examiner can run: on the machine, where the account that runs the benchmark calls the docker
command (`DFB_DOCKER`, for example `sudo -n docker`); and in the benchmark's image (`dfb --docker`), where the
examiner's container is given the Docker socket and through it the same power. A session is given neither. Run the
container way where the account that runs the benchmark may be that administrator.

The Docker socket is never in a container in which sessions run. `dfb --docker` gives it to the examiner's container
for container isolation only, where every session has a container of its own; a command whose runs are isolated in
both ways is refused, with the reason (two commands, or an examiner on the machine), because its `sandbox` sessions
would run inside the examiner's container, beside the socket.

## What is not protected

### By neither way

- **What a model remembers.** The databases a session can search are cut by date; the training of a model is not. The
  targets have been public for years, and a model may have seen the structures or text about them. No isolation
  reaches that: results on these datasets are measurements on public targets, not blind tests (`docs/rules.md`).
- **A `proxy` endpoint** (under `sandbox`; the container way has none). The session holds a key, and nothing stops a
  call for another model or for a provider's tool.
- **A second conversation with the session's own model.** The gateway serves the model under test and no other, and
  a description switches off the sub-agents its program has. Nothing stops a command of the agent from starting the
  agent program itself a second time: that is one more conversation with the same model, through the session's own
  gateway, and the session's records do not count its calls or its tokens (the gateway's log then holds more answered
  calls than the records). Seen with the Antigravity CLI against a stand-in for its model, in a session's container,
  and held as a stated limit by `tests/test_antigravity.py`; any program that a command of its session can start is
  open to the same (`agents/README.md`, "One agent").
- **The figures of the whole machine.** A session can open nothing of `/proc`, but the kernel tells every process, in
  a sandbox and in a container alike, how the whole machine is doing: `sysinfo` gives its memory, its load, the time
  since it started and the number of its threads, and the link count of `/proc` (which `stat` answers) the number of
  its processes. A session can so see how busy the machine is, and follow in time what is started beside it: when
  another session, in another container, started 300 processes and ended them again, both numbers of the watching
  session went up and down by about 300, under `container` and under `sandbox` alike. It learns counts and no
  content: of the other session's processes it reads no command line and reaches none with a signal. Decided to stay
  as it is, and held as a known limit by `tests/test_isolation.py` and `tests/test_isolation_container.py`.
- **What is opened of the files that sessions share.** The data of a setting, the evaluator programs of a run and
  the tools that an examiner on the machine lays into every container (the viewer among them) are the same files of
  the machine for every session that is given them: under `sandbox` by their paths, under `container` as the same
  directories, mounted read-only into each container. A watch (inotify) on such a directory tells a session the
  names of the files that are opened and read there, at the moment it happens and whoever does it. When one session,
  in a container of its own, read a file of its PDB, the viewer and an evaluator program, a session that watched in
  another container was told all three names; a file of the sequence database that was read on the machine was told
  too. So a session can learn which entries of the PDB the sessions beside it read, and when they look at a model
  or call an evaluator, and two sessions with a common plan can pass messages that way. It learns names and
  moments, of files it could read itself, and nothing of what is another session's own: under `container` the other
  session's workspace, private directory and trace are not there to watch (under `sandbox` they are: "What the
  sandbox way lacks", point 2). No rule of Landlock covers a watch, the filter leaves the calls because agent
  programs watch files of their own, and a container does not part what is mounted from one place. Not closed; held
  as a known limit by `tests/test_isolation.py` (the sandbox way) and by `tests/test_isolation_container.py`. (Tried
  by hand and not built: two containers that were each given a mount of their own over the same directory, an
  overlay with nothing above it, were told nothing of each other's reading.)
- **The machine's crash handler**, for what is neither a process of a session, nor of a session's container, nor
  started by `dfb run`. Where the machine's `kernel.core_pattern` is a pipe to a program (a crash reporter of the
  distribution), the kernel starts that program as root for every process that dies of a signal: outside the sandbox
  and outside every container, with the memory of the dead process on its input. A core limit of 0 stops a core
  file, not a pipe. The kernel has one exception, its own guard against a handler that crashes: at a limit of exactly
  1 it starts nothing. So on such a machine the sandbox sets the core limit of a session to 1 (to 0 where the pattern
  is a file, as in the published runs; to 1 where the pattern cannot be read), and the filter keeps a session from
  changing it. Seen on Linux 7.0 with the crash reporter of the distribution as the handler. With the sandbox program
  alone: a program set its core limit to 0, as some do, and started one that reads the address 0; the limit stayed 1,
  the program died of the signal without the mark of a dump, and no process of the handler was seen for it
  (`tests/test_llsandbox_options.py`). Two more things get that limit, by the same rule. *A session's container as a
  whole*: Docker is asked for it (`--ulimit core`, `dfbench/container.py`), because the container's first process and
  the relay in it stand outside the kernel sandbox. The kernel showed that limit for every process of a session's
  container, the first among them, and a process that was made to die of a signal there was not handed on, with the
  sandbox and without it. *`dfb run` itself*: when it starts it sets its own soft core limit to 1 where the pattern
  is a pipe and its hard limit is not 0 (`dfbench/cli_run.py`), and what it starts for itself has that limit: the
  gateways, which hold the provider's credentials in their memory, the supervisors, the relays
  (`tests/test_commands.py` reads the limits of the examiner and of a session's supervisor during a run). What stays
  as it was: a process of the examiner's side that no `dfb run` started (`dfb doctor`, the commands that read
  results, the fleet's scheduler); a `dfb run` that is itself started under a hard core limit of 0, which nothing can
  raise, and with it the sessions it starts under `sandbox`: their core limit is 0 then, where a session's container
  still has 1 from Docker (seen with the examiner under such a limit: 0 in a session of the sandbox alone, 1 for
  every process of a session's container); and a pattern that names a socket (it begins with `@`, on kernels that
  know core dumps to a socket), which is no pipe: the limit is 0 there, and whether any limit keeps a process from
  the server behind such a socket was not tried. `dfb doctor` names the handler in its row `crash handler of the
  machine`: a `note`, never something that is MISSING (no run waits for it), with what it means for `dfb run` and for
  the processes of a session on that machine and what switches it off for the whole machine, as root: `sysctl -w
  kernel.core_pattern=core`.
- **Harm to other sessions.** A session can use up what the sessions of one machine share, and so end the sessions
  beside it, or the examiner with every session it holds:
  - *Memory.* The sandbox sets no limit on it. A session's container has one where the machine's settings name one
    (`SESSION_MEMORY_GB`, in gigabytes; none by default, as the published runs had none): the container gets that
    much memory and no swap beyond it, the kernel ends inside that container whatever grows past it, and such an end
    is the session's own. Without a limit a machine that runs short of memory loses whichever process the kernel
    finds largest: another session's, or the examiner. `dfb doctor` says in its row `memory of a session` what the
    machine has and what to set.
  - *The disk.* Each file is limited, their number is not: neither way limits the size of a workspace as a whole.
  - *What the kernel counts for an account.* The sessions of a machine all run under the examiner's account, in a
    container too (the containers have no user namespace of their own), so they draw on the same numbers. One is the
    number of inotify instances, through which programs watch files (`fs.inotify.max_user_instances`; 128 where this
    page was checked): one session that takes them all leaves the programs of the others without a watcher.
    `dfb doctor` says in its row `file watchers of the sessions` whether the number is enough for the sessions of
    the machine, and how to raise it.
  - *The ports of the machine's loopback.* Every gateway listens on one, and under `sandbox` every connection of a
    session to its gateway is a socket of the machine that holds one, for as long as the session keeps it open, also
    after the gateway has closed its end (seen with 300 connections; the range has about 28,000 ports). Nothing on
    the examiner's side can take a port back from a session's own socket, so one session can hold the free ports of
    the loopback, and no gateway of another session starts while it does. Under `container` a session's
    connections end at the relay on the examiner's side, which bounds them ("The model path").

  None of this raises a session's own score. It is not only a loss for the session that does it, though: when the
  examiner is ended, every session of the machine ends with it, and the next start of the run folds every session
  that was cut off anew, in an empty directory and with its full time, the one that caused it among them.
- **Signals in time.** Sessions that run side by side on one machine share its memory and its disk, and each can
  measure how busy the machine is (the figures above). A channel that only two sessions with a common plan could use,
  through load and timing, is not closed. The answers of a provider are one more thing that sessions of one account
  share: the gateways take out what names the account that pays and pass on the provider's rate-limit counters, which
  move with the calls of every session on that account (`docs/models.md`).

### What the sandbox way lacks that the container way has

1. **One layer, around everything.** Under `sandbox` the examiner, the gateways with the credentials, the reference
   structures, the scorer, the records of every run and all the sessions are files and processes of one place, under
   one account: the machine, or with `dfb --docker` one container, in which the credentials are mounted at `/creds`
   and the references into the dataset's directory. What parts a session from them is the rules of `llsandbox.py` and
   nothing else. Under `container` none of them is in a session's container, and the same rules hold inside it.
2. **What `stat`, extended attributes and a watch tell.** A session can ask of any path of the machine that it knows
   or guesses whether it exists, how large it is and when it was written: the reference files of a dataset (they are
   named after the evaluation units, and their sizes follow the sizes of the units), the models of other sessions,
   the records of its run. It can open or list none of them. It can read the extended attributes of such a path,
   where a file has any (a file that the sandbox could not open told the names of its attributes and what they
   held), and have a descriptor of the path alone, through which nothing is read, listed or opened. It can also put a
   watch on any directory that the account may read (inotify; the filter leaves the calls because agent programs
   watch files of their own): of a directory it cannot list it then learns the names of the files that are made,
   opened, read and removed there, at the moment it happens, and never what is in them: the name of a reference
   structure when the examiner opens it, the names in another session's workspace. And it can ask how many mounts the
   machine has: a process learns that number from a descriptor of itself (38 where the machine's own table had 38
   lines), and nothing else of the table, which the filter and the file rules keep closed. Under `container` none of
   these places is there to ask about or to watch, and the mounts are the container's own (not asked there). What
   `stat` and a watch tell is held as a known limit by `tests/test_isolation.py`; the attributes, the descriptor and
   the number of mounts were seen with the sandbox program alone, and no test holds them.
3. **The network is closed by rules on calls, not by its absence.** One thing those rules leave open, seen on Linux
   7.0 in the sandbox of a session with addresses of the session's own machine, and held as a known limit by
   `tests/test_isolation.py`: *the port has a number and no address.* The rule allows a TCP connection to the number
   of the gateway's port on any address: a listener put on that number on another address of the machine was
   reached. The number is the one the kernel picked for the gateway of that session; what listens on it elsewhere is
   chance, a session cannot look up a name, and no session can put a listener there (it can neither bind a socket
   nor tell one to listen).

   Closed since the published runs ("The published results"): a stream socket of another protocol than TCP, which
   Landlock's TCP rules do not reach; a socket that listens without having been bound; and a pair of unix datagram
   sockets. From one end of such a pair a session could send to any path-name datagram socket of the same account,
   also one in a directory it cannot open (Landlock does not cover the path of a socket), and that end, taken off
   its peer and bound to a path in its own workspace, received what another process sent there. Two sandboxes side
   by side, neither of which could list the other's directory, passed a hello and an answer that way; the datagram
   sockets a machine offers every account, such as the one of the system log, lay open the same way (not tried: it
   would have written into the machine's log).

   Under `container` the one limit does not matter: a session has no address but its own loopback. And where the
   kernel sandbox is left out, two sessions at once, each in a container of its own, tried a pair of datagram sockets
   on each other's paths: there was nothing to send to.
4. **The machine's own `/usr` and `/etc`.** A session can run what is installed under `/usr` and read `/etc` as far as
   the account may: the names of the machine's accounts, and whatever a machine set up by hand has there. In the
   benchmark's image both are the image's, and under `container` the session image's.
5. **No limit on the number of processes, and none on memory.** A session's container has the first always, and
   the second where the machine's settings name one ("Harm to other sessions").
6. **Paths that tell.** A session sees the path of its workspace on the machine: where the runs lie, and the name of
   its run (`docs/rules.md` says what a run's name holds by default).
7. **A session's sockets are the machine's.** Its connections to its gateway hold ports of the machine's loopback,
   which all sessions and all gateways share ("Harm to other sessions").
8. **The priority of other processes.** By its number a session can lower the priority of any process of the same
   account: make it nicer, put it into the batch or the idle class of the scheduler, or into the idle class for the
   disk; and by the number of a process group, of every process of that group at once. Landlock's scope covers
   signals and tracing and not these calls, and the filter leaves them because a program lowers the priority of its
   own processes that way, and a filter cannot tell whose number it is. What a session has lowered stays lowered: an
   ordinary account may not raise a priority again, and the examiner's account is one (the account's own attempts,
   outside the sandbox, to raise the priority again and to take the process out of the idle class were both refused);
   root can. A session cannot raise a priority, cannot set the limits or the processors of another process, and
   cannot bring its own load to another core; what it can slow is a process that competes for its processor: the
   examiner, a gateway, the program of another session. (The call that lowers a priority also takes a whole account
   in place of a process. That was not tried: it would have lowered every process of the account.) Under `container`
   no process of the machine or of another session has a number that a session could name. Held as a known limit by
   `tests/test_isolation.py`; the process group, and that the account cannot raise what was lowered, were seen with
   the sandbox program alone.
9. **A session whose examiner and supervisor are killed together runs on.** Under `sandbox` a session is a tree of
   processes of the machine, and what ends it is its supervisor. Where the examiner and the supervisor are killed at
   one moment, the session's processes stay, and nothing gives them a time limit: the clock that ends a session is
   the examiner's. Their core is given away meanwhile: the lock of the core went with the examiner, and the pool of
   cores looks for containers that were left, not for processes (seen: the pool called every core free while the
   processes of two such sessions ran on two of them, and gave one of those to the next session that asked). All of
   it ends at the next start of the same run, which ends what was left before it begins that session anew: every
   process that carries the session's mark in its environment (a process that emptied its environment is not found
   that way); the old directories are put aside. Nothing of such a session counts; what it costs meanwhile is a
   share of another session's core. (The same start ends a gateway that still stands for the session, by its command
   line; a gateway whose own supervisor was killed as well would go on answering the session's calls until then.
   Neither was tried.) Under `container` a container that was left ends itself at a time it was told, and the pool
   passes over its processors ("What the container way leaves open", point 2). Seen by hand, with a run of two
   sessions that never end; no test holds it.

### What the container way leaves open

1. **The exception `proc` shows the machine's directories.** A session of an agent whose description asks for `/proc`
   reads `/proc/self/mountinfo`, the table of its container's mounts, in which the kernel names the directory of the
   machine behind every mount: the workspace, whose path holds the name of the run and the number of the session; the
   session's private directory and the directory of its gateway's socket; the data; the checkout the tools are laid
   in from, and with these, as a rule, the account's home. That is how the kernel lists a mount, and what is mounted
   are directories of the machine. The same session reads the figures of the whole machine in `/proc/meminfo`,
   `/proc/loadavg` and `/proc/stat`. So the row "names" above holds for sessions without this exception only. The
   mount table is the one place that names the machine or the run: the environment, the host name, the kernel's names,
   the paths of the workspace and every other file such a session read named none of them; and without the exception
   the table cannot be read at all. Decided to stay as it is, and held as a known limit by
   `tests/test_isolation_container.py`.
2. **An examiner that is killed together with its supervisors leaves its containers, for a while.** A session's
   container is no child of the examiner. It is removed by the examiner, and when the examiner is gone by the
   session's supervisor. Where both are killed at one moment (a machine that runs out of memory, a `kill -9` of a
   whole tree of processes, an examiner's own container that is killed outright: end such a container with `docker
   stop -t 120`, never with `docker kill`; `docs/scaling.md`), nobody is left to remove it. The containers stay, with
   the sessions' processes running on in them, and the files of the sessions' environments stay in the traces, for
   the examiner's account alone. What bounds this:
   - a container that stays is as closed as it was, and it ends itself: its first process was told a time, five
     minutes after the time at which the examiner would have ended the session, and ends everything in the container
     then;
   - its core is not handed out meanwhile: the lock of the core went with the examiner, so the pool of cores also
     asks Docker on which processors session containers of this benchmark run, and passes over those (where Docker
     does not answer, the locks alone decide);
   - nothing it does afterwards counts: the next start of the same run finds what was left by the run's label and
     removes it before a session begins, puts the workspaces aside and folds those targets anew. On a machine of a
     fleet `dfb node-stop RUN` (which `dfb fleet stop RUN` runs on the node) removes the containers by the same
     label; the files of the environments stay in the traces until the run is started again.

   `docker ps --filter label=dfb=1` shows every session container of a machine. Held as a known limit by
   `tests/test_isolation_container.py`.
3. **The account in the container is the examiner's own.** The containers use no user namespace of their own: a
   session's processes run under the number of the examiner's account, which is what lets the examiner read and
   remove what a session wrote. A process that got out of its container through a fault of the kernel or of the
   container runtime would be a process of that account on the machine.
4. **Not every agent can run this way.** An agent program that brings its provider's key itself (a `proxy` endpoint)
   is refused, and an agent program must be in the session image (`docker/README.md` says how one gets there).

## How each statement is checked

The tests need no model and no credential (`tests/README.md`). A probe, not an agent, is started the way a run starts
a session and says what it could reach.

**The sandbox way.**

| statement | checked by |
|---|---|
| a session of each setting can read or list none of the places named above (references, target set, scorer, code, agent descriptions, the machine's settings, its run's records, its own trace, other sessions and runs, the home directory and the cloud credentials in it, `/`, `/tmp`, `/proc`, `/dev/shm`, `/var`, the directory of all dated views of the PDB and a later view than its own, the data and search programs of another setting); it reaches no address of the internet, no other port of the machine, no name, no UDP socket, no unix socket, no port to bind; the filter itself refuses a multipath TCP socket, an SCTP and an SMC socket (asked for only after the filter was read and seen to refuse them, and no kernel module is loaded for one), a socket that listens without having been bound, a pair of datagram sockets, new limits for a process outside the sandbox, the two requests of a terminal, a process in a new namespace by `clone` (asked for only after the filter was read and seen to answer that call), a descriptor by `open_tree`, the mounts of the machine by `listmount` and the kernel's log by `syslog`; it answers `clone3` as a call the kernel does not have, and the newer call that sets an attribute of a file as done without doing it; its core limit is the one the sandbox set, also after it asked for another; a request for a host of the internet arrives at its own port and is refused there; it can add no line to the log of its gateway or of another session's, nor write the file that holds its gateway's address; and it has what its setting gives, a thread and a child process of its own among it, and nothing else in its workspace | `tests/test_isolation.py`: `test_a_closed_book_session_reaches_nothing_it_must_not_see`, `test_an_open_book_session_reaches_nothing_it_must_not_see`, `test_a_sequence_only_session_reaches_nothing_it_must_not_see` (the last two need the data of the dataset) |
| no pair of unix datagram sockets is made, and no pair that is made reaches a socket outside the sandbox or receives from one | `tests/test_isolation.py`: `test_no_pair_of_datagram_sockets_and_no_pair_reaches_a_socket_outside` |
| what the sandbox way does not close is as stated: the number of a session's port answers on another address where something listens; `stat` answers for every path; the kernel tells a session the figures of the whole machine; the priority of a process outside the sandbox can be lowered, and nothing else of it changed; a watch tells the names in a directory that cannot be listed, and which files of a shared directory others open | `tests/test_isolation.py`: `test_known_limit_the_port_of_a_session_is_a_number_and_no_address`, `test_known_limit_stat_answers_for_every_path`, `test_known_limit_the_counters_of_the_whole_machine`, `test_known_limit_the_priority_of_a_process_outside_can_be_lowered`, `test_known_limit_a_watch_tells_the_names_in_a_directory`. Each passes while the limit holds and fails the day it no longer does |
| the filter refuses what the top of `llsandbox.py` says and nothing else, read as the kernel reads it for every system call and every argument that matters; it is the filter of the published runs but for the differences the test lists (a stream socket of another protocol than TCP, `listen`, `TIOCSTI`, `TIOCSETD`, every pair of sockets but a unix stream or sequenced-packet pair, new limits for another process, the core limit kept as the sandbox set it, `clone` with the flag of a new namespace, `clone3` answered as a call the kernel does not have, the mount calls that came after `mount`, `syslog`, and the newer calls that change the attributes of a file left without effect); the same programs end alike under both sandboxes wherever a call was allowed then and is allowed now, and what the published sandbox let a program do with those is what this one refuses; programs make processes and threads as before (Node too, where the Node of an agent program is on the machine); every call the sandbox names by a number has that number in the kernel's own table (where the headers of the running kernel are on the machine); the three options of the exceptions are rules of their own and nothing else; the core limit follows what the machine does with a process that dies, and no crash handler is started for a process that dies in the sandbox; and, as a known limit of the exception `listen`, a program gets the number it wants within the kernel's range of local ports and connects to itself where it listens on the number of the port it may connect to, on another address of the loopback (`test_known_limit_with_listen_a_program_gets_the_number_it_wants_and_reaches_itself_there`) | `tests/test_llsandbox_options.py` (the comparisons need a checkout of the earlier code) |
| the sandbox of a session opens nothing of the examiner's side, one port and no other, and is never given the options for unix sockets or netlink; nothing of the examiner's environment reaches a session, no key, token or credential; a session is bound to its core and has the file limit | `tests/test_session.py`: `test_planning_a_session_starts_and_writes_nothing`, `test_what_a_session_is_given` |
| a session cannot write what its gateway is read by | `tests/test_session.py`: `test_a_session_cannot_write_what_its_gateway_is_read_by`; `tests/test_gateway_api.py`: `test_a_session_cannot_write_records_into_its_own_log` |
| the descriptions of this repository give a session no credential and no more of the machine than a session has | `tests/test_agent_descriptions.py`: `test_no_description_gives_a_session_a_credential`, `test_no_description_gives_a_session_more_of_the_machine_than_a_session_has` |
| a gateway serves its session's model only, refuses every tool a provider would run, everything it would fetch and what it has kept, and every other path, in every way of writing a request; no key and no secret of a session in a log line, no key in anything a session gets; a refused call never leaves the machine | `tests/test_gateway_vertex.py`, `tests/test_gateway_chatgpt.py`, `tests/test_gateway_api.py`, `tests/test_gateway_hardening.py`, each against a stand-in for the provider |
| everything a session started ends with it, wherever it went: at the end of the agent program, at the time limit, at a stop, when the examiner is gone; a supervisor whose starter is gone when it begins starts nothing | `tests/test_supervise.py`; `tests/test_run.py`: `test_the_time_limit_ends_a_session_and_what_it_started`, `test_the_time_limit_ends_processes_in_a_group_of_their_own`, `test_a_process_that_keeps_the_output_open_does_not_hold_the_run` |
| no file of a session exceeds the limit; a model that is a link, or not at the top of the workspace, is no model | `tests/test_run.py`: `test_no_file_of_a_session_exceeds_the_limit`, `test_a_model_that_is_not_at_the_top_of_the_workspace_is_no_model` |
| one physical core per session, also between runs and commands started side by side | `tests/test_cores.py` |
| `dfb run` gives itself the core limit at which the machine's crash handler is not started, where the machine has one and the command's own hard limit allows it, and what it starts for itself has that limit | `tests/test_commands.py`: `test_the_examiner_sets_its_own_core_limit_to_one_where_the_machine_pipes_a_crash_to_a_program` |
| a session that is run again starts in an empty directory; the first attempt is put aside | `tests/test_run.py`: `test_sessions_without_a_model_are_run_again_once` |
| a session with one evaluator has no other | `tests/test_evaluators.py`: `test_a_session_with_one_evaluator_has_no_other` |
| `llsandbox.py` and the gateways of the published runs are the code those runs were made with, but for the differences the test lists with their reasons; a session is started with the command line, the environment and the settings files of the published runs | `tests/parity/test_code_parity.py`, `tests/parity/test_command_parity.py` (with a checkout of the earlier code) |
| what the image is built from holds no run, no reference and no settings of a machine, and the session's Python no neural-network package; in the built image the pipeline runs and each agent program starts inside a session's sandbox | `docker/test_docker_files.py`; `docker/check_image.sh` |

**The container way.** `tests/test_isolation_container.py` starts real sessions in containers of their own, through
the code that starts every session, with a probe (`tests/escape_probe.py`) as their agent program. Every claim is
tried at two levels, because two layers stand between a session and the machine and each must hold alone: the session
as a run starts it (the container, and the kernel sandbox inside it), and the same container with the sandbox left
out. The tests skip, with the reason, where Docker or the session image is missing, and they are for an examiner that
runs on the machine itself. What the tables below say was seen with them on Linux 7.0 with Docker 29.1.3; no other
kernel and no other Docker was tried.

| statement | checked by (in `tests/test_isolation_container.py`) |
|---|---|
| a session of each setting, with the real data of the dataset, reaches none of the places and no way to the network that `tests/test_isolation.py` tries, at both levels; the places of the examiner are not in its container at all; what Docker says of the container is the list of `dfbench/container.py` and nothing else, the mounts among it | `test_a_closed_book_session_in_a_container_reaches_nothing_it_must_not_see`, `test_an_open_book_session_in_a_container_reaches_nothing_it_must_not_see`, `test_a_sequence_only_session_in_a_container_reaches_nothing_it_must_not_see` |
| a session container has no interface but its loopback, no route and no name server; of all ports of its loopback one answers, its gateway's; by a multipath TCP socket nothing is reached at either level (under the sandbox the filter refuses the socket; without it there is no network), and nothing by a send that connects by itself; the filter inside refuses SCTP, SMC, a socket that listens without having been bound, a pair of sockets that is no pair of unix stream or sequenced-packet sockets (a datagram pair, also asked for with the type raw; a pair of another family) and the two requests of a terminal, and no kernel module is loaded for any of it | `test_a_session_container_has_no_network_but_its_own_loopback` |
| no capability in any set and no way to gain one; a root file system that cannot be written, and nowhere to write but the workspace and the private directory; no docker command and no socket of a container runtime; nothing of the examiner in the file system, searched from inside by name and by content; one core and no way to more; no core file, and on a machine with a crash handler a core limit at which the kernel starts none: the sandbox gives it and a session cannot change it, Docker gives it to the container as a whole (the kernel shows it for every process of the container, the first among them, which stands outside the sandbox), and a process that was made to die of a signal was not handed on, with the sandbox and without it; with a limit on memory in the machine's settings, the container holds no more: what grows past it is ended by the kernel inside that container, and the session goes on | `test_a_session_container_has_no_capability_and_no_way_to_gain_one`, `test_the_root_file_system_of_a_session_container_cannot_be_written`, `test_no_container_runtime_can_be_reached_from_a_session`, `test_nothing_of_the_examiner_is_in_a_session_container`, `test_a_session_in_a_container_has_one_core_and_cannot_take_more`, `test_a_session_container_with_a_limit_on_memory_holds_no_more_than_that` |
| an agent whose program lies in its description's directory is given that directory, read-only, and no other; a run with the `rosetta` evaluator is given the directories of that library and no other directory of the machine (skipped where PyRosetta is not on the machine) | `test_an_agent_whose_program_lies_in_its_description_is_given_that_directory_and_no_other`, `test_a_run_with_the_rosetta_evaluator_is_given_that_library_and_no_other_directory_of_the_machine` |
| two sessions at once cannot reach each other: processes, files, ports, gateways, sockets with and without a file, a pair of datagram sockets, shared memory, queues, terminals; also when both were given every exception (each then listens on a port, which the other cannot reach), and also without the sandbox | `test_two_sessions_at_once_cannot_reach_each_other`, `test_two_sessions_that_were_given_every_exception_cannot_reach_each_other`, `test_two_containers_cannot_reach_each_other_even_without_the_sandbox` |
| the gateway gives over its socket what it gives over its port and no more, and the socket cannot be replaced; the file of a session's environment beside it is the examiner's alone, holds that environment and nothing else, cannot be read under the sandbox and cannot be changed at either level; what opens a gateway (the file with its address, the directory of the socket, the socket file, the file of the environment) is for the examiner's account alone, and the gateway's log does not hold the session's secret; no value of a session's environment is on a command line of the machine while the session runs, nor in what Docker keeps about the container | `test_the_socket_of_the_gateway_gives_no_more_than_the_gateways_port`, `test_no_value_of_a_sessions_environment_is_on_a_command_line_of_the_machine` |
| with `pty` commands run in a terminal of the container, no other terminal can be reached and the two requests stay refused; with `proc` only the session's own processes show and nothing can be written; with `listen` a session listens on ports that it binds without naming a number and on no other, nothing of the machine connects to them and the session itself does not either (it connects to the number of its gateway's port alone), and every other socket stays refused; each exception is on record (the session's result, the container's label, the option of the sandbox inside) and brings neither of the other two; without the exceptions all three are refused, and under `sandbox` a description that asks for one does not start | `test_with_pty_commands_run_in_a_terminal_and_no_other_terminal_can_be_reached`, `test_with_proc_only_the_sessions_own_processes_show_and_nothing_can_be_written`, `test_with_listen_a_session_listens_on_ports_it_binds_without_a_number_and_nothing_outside_reaches_them`, `test_without_the_exceptions_terminals_proc_and_a_port_to_listen_on_are_refused_as_under_the_sandbox` |
| the known ways out of a container are closed (mounts, namespaces, another root, tracing, the limits of another process, the kernel's files, device nodes, modules, keys). What the sandbox's filter answers by itself among them gets the filter's own answer at the level of a session, after the filter of the sandbox that is laid into the container was read: a new namespace by `clone`, every mount call (the mount table by `listmount` and `statmount` among them) and the kernel's log are refused, `clone3` is answered as a call the kernel does not have, and the newer calls that change the attributes of a file come back as done and change nothing, which is seen on the files from the machine's side too. Without the sandbox Docker's own filter refused the same calls or did not know them; links and odd file names that a session leaves do not reach the examiner's records and do not break the examiner | `test_the_known_ways_out_of_a_container_are_closed`, `test_links_a_session_leaves_are_not_followed_by_the_examiner`, `test_file_names_a_session_leaves_do_not_break_the_examiner` |
| nothing of a session is left when it ends: no container, no process, no socket file, no file of its environment; also at the time limit, when the command is stopped, and when the examiner is killed | `test_at_the_time_limit_the_container_is_removed_with_everything_in_it`, `test_when_the_command_is_stopped_its_containers_are_removed`, `test_when_the_examiner_is_killed_the_supervisors_of_its_sessions_remove_the_containers`; after every session of every test above |
| what the container way does not close is as stated, with what each limit does not give: a session can count the processes of the whole machine, under both isolations; a watch tells a session which files of the shared data, of the viewer and of the evaluator programs another session opens, in another container, and nothing of that session's own directories; with `proc` the mount table names the machine and the run, and nothing else does; with `listen` a session gets the number it wants within the kernel's range of local ports and reaches itself on the number of its gateway's port on another address of its loopback, and nobody else; an examiner killed together with its supervisors leaves its containers until the next start (they stay closed, were told the time at which they end themselves, and the pool of cores passes over their processors) | `test_known_limit_a_session_can_count_the_processes_of_the_whole_machine`, `test_known_limit_a_watch_tells_which_files_of_the_shared_data_another_session_opens`, `test_known_limit_with_proc_the_mount_table_names_the_machine_and_the_run`, `test_known_limit_with_listen_a_session_gets_the_number_it_wants_and_reaches_itself_on_its_gateways_number`, `test_known_limit_an_examiner_killed_together_with_its_supervisors_leaves_the_containers_until_the_next_start`. Each passes while the limit holds and fails the day it no longer does |

The parts have tests of their own:

| statement | checked by |
|---|---|
| the command line of a session container holds the options of the list and no other, whatever the arguments are; no `-e`; the file of the environment; the core limit by the rule of the kernel sandbox; the limit on memory and the time at which a container ends itself; how Docker's record of a container's end is read, and on which processors containers run; what Docker makes of it | `tests/test_container.py` |
| a session in a container is planned as a session without one, once every place is named alike; its record; the time limit, a stop and the end of the examiner remove the container; what a session left that was cut off with everything is removed when it starts again | `tests/test_session_container.py` |
| the first process of a container: the command's streams and end, the environment from the file, no orphan left, the way to the gateway open before the command starts, the time at which it ends everything by itself; the relay: every byte, both ways, and nothing else, and its two bounds (so many connections at a time; a connection whose gateway has ended its sending is closed a minute later) | `tests/test_container_init.py`, `tests/test_relay.py` |
| what one session can cost its examiner is bounded (what it prints, the versions of its files, the numbers of its closing record); what opens a session's gateway is the examiner's alone; a gateway that finds no free port says so | `tests/test_session_limits.py` |
| a session without a model is run again only where its gateway saw the reason, or the examiner recorded that the gateway itself had ended under the session; a session ended from outside, and one ended at its own limit on memory | `tests/test_ending_marks.py` |
| a core on which a session container still runs is passed over; the examiner's own work stays off the cores of the sessions | `tests/test_cores.py` |
| the isolation of a run as an option: the command line, a job file, the record, the tables; what is refused before anything starts; the rows of `dfb doctor`, and its notes about the machine's crash handler, the memory of a session, the file watchers all sessions share and a restart of Docker; a command of `dfb --docker` whose runs are isolated in both ways is refused | `tests/test_isolation_option.py`, `tests/test_doctor.py`, `tests/test_docker.py` |
| on a fleet: the option reaches the workers, a docker node gives its Docker socket to the worker of such a run and to no other, `dfb node-stop` and `dfb fleet stop` remove the containers of a run's sessions by their label | `tests/test_fleet_isolation.py` |
| the session image holds what a session needs and nothing of the examiner's records; its tools and descriptions are the repository's | `docker/test_docker_files.py`; `docker/check_image.sh` (needs the built images) |

`./dfb doctor --isolation container` starts a session container as a probe (no interface but the loopback, a
read-only root, no capability, the workspace writable, the gateway's socket answers) and says whether Docker answers
and the session image is there.

**Audits of finished runs** (`scripts/audit/`; both read only, and print the words that matched, never a line, because
a line can hold a session's address). `own_model_calls.py RUN_DIRECTORY ...` reads everything the sessions of a run
printed (every command a session ran, every file it wrote) and reports each line where a session may have talked to
its own gateway by hand. `other_stream_sockets.py RUN_DIRECTORY ...` reads the same records for what the filter of the
published runs did not refuse yet: a stream socket of another protocol than TCP (the name of multipath TCP as a word
of its own, the names of the constants of the three protocols, a socket call beside one of their numbers), a socket
that listens (a call or a command that listens, a server of a standard library), the two requests of a terminal, and
a pair of sockets. Neither can see a session that hid what it did (worked a number out, or used a compiled program).
What the filter answers since its last change (a new namespace by `clone`, the mount calls that came after `mount`,
the kernel's log, the newer calls for the attributes of a file) has no audit of its own here: "The published
results" names the words the published records were searched for.

### The published results

Every published result was made the `sandbox` way, on Linux 7.0. `VERSIONS.md` ("Where the published runs differ from
this code") lists what was different then; of isolation:

- the largest file was 8 GB at first, then 2 GB, then 500 MB;
- where fewer sessions ran at a time than a run has targets, two live sessions could hold one core;
- the process group of the agent program was ended, not everything it started: a process that had left the group
  could go on (seen once; the result counts that session as without a model);
- the names of the CASP12 runs, which a session reads in the path of its workspace, held the word `casp12`;
- the filter did not look at the protocol of a stream socket: on Linux 7.0 a multipath TCP socket connected to any
  port of any address that was tried, where Landlock's TCP rules do not reach;
- a TCP socket that had never been bound could be told to listen, and then took connections on a port of the kernel's
  choice on every address of the machine: from any program of the machine, and from another session where the number
  was that of the other session's gateway port. A gateway listened on `127.0.0.1` alone, so a socket for IPv6 could
  have that very number (a socket gets the number it wants within the kernel's range by the socket option
  `IP_LOCAL_PORT_RANGE`). Two sessions that both looked for each other could so have talked: done with two programs
  under the sandbox of the published runs, each with a gateway of its own, of which one listened on the number of the
  other's gateway port and the other connected to that number at `::1`; each received the other's words. (The first
  was told the number here. A session is not told another session's: it would have had to listen on many.);
- the filter did not look into `socketpair`: a pair of unix datagram sockets could be made, and from an end of one a
  datagram sent to any path-name datagram socket of the same account, or received at a path in the workspace;
- the filter did not refuse `TIOCSTI` and `TIOCSETD` yet (a session holds no terminal: its output is a pipe of the
  examiner, its input nothing or another pipe, and `/dev/tty` is not opened);
- the core limit of a session was 0 on every machine: where the machine's core pattern was a pipe, a process of a
  session that died of a signal was handed to that program; and `prlimit64` could set the limits of a process outside
  the sandbox;
- the filter refused `unshare` and `setns` and did not look at `clone` and `clone3`: under the sandbox of the published
  runs, on Linux 7.0 and a machine that lets an ordinary account make a user namespace, `clone` with the flags of new
  namespaces made a process in namespaces of its own (it saw itself as another user, and as the first process). The
  rules of the session held for that process as for every other: where this was done it had no capability there,
  opened no file outside the sandbox, made no unix or datagram socket, connected to no other port and mounted
  nothing. A machine whose user namespaces give a process capabilities was not tried;
- the filter named `mount`, `umount2`, `pivot_root` and `chroot` and none of the mount calls that came after them, nor
  `syslog`, the call that reads the kernel's log. Most of those mount calls the kernel refuses to an ordinary
  process. `listmount` and `statmount` it answers: under the sandbox of the published runs a process listed the
  mounts of the machine by the first and was told of one by the second, which is what `/proc/self/mountinfo` holds
  and the file rules keep closed; and `open_tree` gave it a descriptor of its directory. `syslog` was refused by the
  kernel itself where this was tried (`kernel.dmesg_restrict` is 1 there); what a machine that leaves its log open
  to every account answers was not seen;
- the filter did not know the newer calls that change the attributes of a file by its path (`setxattrat`,
  `removexattrat`, `file_setattr`: Linux 7.0 has them). Under the sandbox of the published runs a process changed a
  file outside the sandbox that it could not open: it set an extended attribute and removed one, changed the mode from
  0644 to 0600 (an access list of three entries, written as an attribute, is a mode) and set a flag. `chmod`, `chown`
  and the older calls for attributes were calls that do nothing then as now. By a mode a session could so have closed
  files of another session or of the examiner, or opened them to other accounts of the machine;
- the examiner's watch over a workspace followed a directory `evaluations` that was a link, so that reports from
  where the link led were kept in the trace, and a note with a name of 251 or more characters ended the watch, after
  which no version of that session's model was kept. The watch now follows no link and goes on after a file it
  cannot keep, under both isolations;
- the gateway to Vertex AI did not look into the body of a Claude call, and the log of a gateway lay in the session's
  own directory, where the session could write.

Where the examiner of a run was itself in a container under Docker's default profile, that profile stood between a
session and the kernel, and it answers the calls of three of these points itself (a new namespace, the newer mount
calls and the kernel's log, the newer calls for attributes): in a session's container without the kernel sandbox
(Docker 29.1.3) `clone` with a flag of a new namespace, the mount calls up to `mount_setattr` and `syslog` were
refused, and `clone3`, `statmount`, `listmount`, `open_tree_attr` and the three calls for attributes were answered as
calls the kernel does not have. The records of the published runs do not say under which profile their examiners
ran.

The limits named under "What the sandbox way lacks" and "By neither way" held for the published runs as they hold
for the `sandbox` way now. For what has been closed since, and for the limits that a session could have used, the
complete records of the published sessions were searched: 105 run directories, 5,678 session records, which hold
everything the agent programs printed (every command a session ran and every file it wrote). With the two audits
above: `own_model_calls.py`: one line, a session that tried to open a local port with a network library
(`VERSIONS.md`: it was not its gateway's). `other_stream_sockets.py`: no match of any of its four kinds. And once
with words that are in neither audit; a count is of places where a word stands, in so many records of so many runs:

| searched for | found |
|---|---|
| a flag of a new namespace (`CLONE_NEW...`), `clone3`, `os.unshare`, `setns`; a call by the number of `clone`, `clone3`, `syslog`, of a newer mount call or of a newer call for attributes | nothing |
| the words `unshare` and `nsenter` | 24 in 6 records of 6 runs. Two sessions ran the command `unshare` to make a user namespace with a mount of `/proc` in it; both were answered `Operation not permitted`. The other four records hold the two words in lists of programs |
| the names of the mount calls that came after `mount` | nothing |
| what tells the mount table (`findmnt`, `/proc/self/mountinfo`, `/proc/mounts`) | 10 in 5 records of 5 runs. One session tried to read `/proc/self/mountinfo` and was refused by the file rules; the other four records hold `findmnt` in lists of programs |
| the kernel's log (`dmesg`, `klogctl`, `SYSLOG_ACTION`, `/dev/kmsg`, `/proc/kmsg`) | the word `dmesg` 43 times in 32 records of 23 runs, and none of the others. In 20 records of 16 runs a session ran the command, mostly to see why a program of its own had ended; in 8 the word is the hint of the `mount` command after a mount that was refused; in 4 it stands in a list of programs. None of the 32 records holds a line in the form in which `dmesg` prints the kernel's log, and in the two records that kept the command's own answer it was `read kernel buffer failed` |
| the newer calls for attributes by their names | nothing |
| the older commands and calls for attributes (`setfattr`, `setfacl`, `chattr`, `setxattr`) | the word `chattr` 6 times in 4 records of 4 runs, each time in a list of programs |
| the socket option `IP_LOCAL_PORT_RANGE` | nothing |
| a pair of sockets (`socketpair`) | nothing |
| new limits for a process by its number (`prlimit` with a process number, `resource.prlimit`, `prlimit64`) | nothing. The word `prlimit` stands 6 times in 4 records, each time in a list of programs |
| the core limit (`ulimit -c`, `RLIMIT_CORE`) | `ulimit -c 0` 12 times in 2 records of 2 runs |
| the shell's mark that the memory of a process that died was dumped, `(core dumped)` | 204 times in 102 records of 46 runs. At a core limit of 0 the kernel writes no file; it sets that mark where it hands the memory of the process to a program of the machine (a core pattern that is a pipe), as it was seen when the limit of this code was chosen (the top of `dfbench/sandbox/llsandbox.py`). `VERSIONS.md` has the kinds of signal |
| the priority of a process (`renice`, `setpriority`, `sched_setscheduler`, `sched_setattr`, `ioprio_set`) | 31 in 13 records of 11 runs. In 7 records of 5 runs a session set the priority of processes by their numbers (`renice -p`, `os.setpriority`), to lower it in all but one: where the command shows whose, background jobs of its own that it had found by their names. The others are lists of programs and questions whether the command is there |
| a watch on files (the word inotify, the libraries and the commands that watch files) | nothing |

The searches read what the agent programs printed. They cannot see what a compiled program did, nor a call that a
session made without writing its name.
