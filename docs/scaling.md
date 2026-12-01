# Many runs, many machines

One run folds every target of a dataset once, one agent session per target. This page says how many sessions a machine
takes, how runs are spread over machines with `dfb fleet`, what a machine must hold for that, what the limits are, what
is written down, and how the same runs are given to a scheduler of your own.

```
./dfb fleet setup --nodes nodes.toml                               # this checkout on every native node, made ready there
./dfb fleet check --nodes nodes.toml                               # every machine: reachable, code, sandbox, containers, cores, disk, data
./dfb fleet run -c configs/paper_casp16.toml --nodes nodes.toml    # until every run is home and verified
./dfb fleet status                                                 # where every run stands
```

## One machine

**A session has one physical core** (both of its hardware threads) to itself, so that every run has the same compute
whatever else the machine does. How many sessions a machine runs at a time is therefore a count of cores:

| setting | meaning | default |
|---|---|---|
| `SESSION_CORES` | physical cores that sessions may take | all but two (they stay for scoring and for the machine) |
| `SESSION_CORES_FROM` | the first of them, counted from 0 | 0 |
| `dfb run -n N` | sessions of one run at a time | one per session core |
| `dfb run --start-gap S` | seconds between two session starts of a run | 6 |

A machine with 64 physical cores takes 62 sessions at a time; `./dfb doctor` prints the numbers of a machine. A core is
held through lock files (`dfbench/cores.py` says where they are), so several `dfb run` on one machine never give one
core to two sessions: runs side by side share the machine's session cores, and a run that finds none free waits.

A run of N targets with K sessions at a time takes about N / K times the session time (`--minutes`, and three minutes
after which a session is ended), plus the starts, the scoring, and once more a session's time when sessions are run a
second time (`docs/rules.md`). No file a session writes may exceed 500 MB.

No limit is set on a session's memory unless the machine's settings name one: `SESSION_MEMORY_GB`, in gigabytes, which
holds under container isolation (a session's container gets that much memory and no swap beyond it; the sandbox sets
none, whatever is set). On a machine that runs many sessions at a time, name one: without it a machine that runs short
of memory loses whichever process the kernel finds largest, which may be another session's, or the examiner with every
session it holds. `./dfb doctor` says in its row `memory of a session` what the machine has and what to set
(`docs/isolation.md`). On a node of a fleet it is a setting like `SESSION_CORES`: in the node's `machine.json`, or in
its `env` in the nodes file.

## Many machines: `dfb fleet`

A scheduler on one machine ("home") sends runs to other machines ("nodes"). The worker on a node is `dfb run` itself,
started there under the run's name; the scheduler only decides where a run goes, watches it, and brings it home.

1. **Place.** A run goes to a node that has as many session cores free as the run takes at a time. A run that asks for
   more than any node has is split into parts (`dfb run --shard I/N`) that go to several nodes.
2. **Start.** The worker is started detached, in the benchmark's image or from a checkout, and a second start of the
   same run on a node is refused.
3. **Watch.** In every round each node is asked once. A run's state is read from the run's own files:
   `summary.json` (finished), the lines of `units.jsonl` (targets scored), the sessions' `result.json` (sessions ended).
4. **Bring home.** A finished run is packed on its node, copied, checked against its checksum, unpacked beside what is at
   home, and verified: it must hold every evaluation unit of the targets it was to fold.
5. **Put together.** The parts of a split run are merged (`dfb merge` does the same by hand). A run is done when the whole
   has every unit of its selection.

The scheduler can be stopped at any moment and started again with the same command: it goes on from where the runs
are, starts nothing twice and loses nothing (see "Stopped and started again"). To keep it at work when the connection
that started it is closed, start it with `nohup` (`nohup ./dfb fleet run ... &`), in a terminal multiplexer, or as a
service; `./dfb fleet run --once` from a timer does one round at a time.

## The nodes file

A TOML file of your own; `configs/nodes.example.toml` shows every key. It is read again in every round, so nodes can
be added, changed or set aside while runs are under way.

```toml
[defaults]
run = "ssh {name}"                       # how a shell command is run on the node
fetch = "scp {name}:{src} {dst}"         # how one file of the node is copied home
mode = "docker"
image = "dream-folding-bench:1.0.0"
runs = "~/dfb/runs"
pdb_views = "/data/pdb_views"
seqdb = "/data/seqdb"
references = {casp16 = "~/dfb/references/casp16"}
adc = "~/dfb/creds/adc.json"
env = {GOOGLE_CLOUD_PROJECT = "my-cloud-project"}

[[nodes]]
name = "n01"

[[nodes]]
name = "n02"

[[limits]]
provider = "vertex"
model = "claude-fable-*"
max_sessions = 106
```

**How a node is reached** is written in the file, never in the code. `run` is a command line; the shell command for the
node is appended to it as one argument (`ssh n01 '...'`; `gcloud compute ssh n01 --zone Z --command '...'`; a wrapper of
your own). `fetch` copies one file home and has `{src}` and `{dst}`. `run = "local"` is this machine: no connection,
and files are copied as they are. `{name}` and the words of a node's `vars` table are filled into both lines. Every call
has a time limit (`timeout`), and a node that gives no answer has said nothing: it is not sent anything new, and its
runs are left as they are until it answers again.

Keys of a node (`[defaults]` holds what all nodes share; a node's tables and lists add to those of the defaults):

| key | meaning |
|---|---|
| `name` | the node's name in messages and records |
| `run`, `fetch` | the two command lines above |
| `mode` | `"docker"`: the worker runs in the image; `"native"`: it is `./dfb run` of a checkout on the node |
| `runs` | the directory on the node where runs are written (a full path, or `~/...` for the home of the account there) |
| `ready` | `false`: the node gets no further run; what is on it is still watched and brought home |
| `sessions` | at most this many sessions at a time on the node (default: the session cores the node reports) |
| `min_free_gb` | a node with less free space where runs go gets no further run (default 10) |
| `timeout` | seconds for a short command on this node (default: `[fleet] timeout`) |
| `remove_after_collect` | `true`: a run that is home and verified is removed from the node (default: it stays) |
| `sudo` | put before the commands that touch a run's files on the node (`tar`, `find`, `chmod`, `rm`, `test`, `cat`, `tee`; `mkdir` and `chown` for the runs directory and the directory of the archives) when those files belong to another account (`"sudo -n"`; "Two accounts" below) |
| `pack_threads` | threads of `pigz` when a run is packed (default 4) |
| `env` | environment of the worker (`SESSION_CORES`, `GOOGLE_CLOUD_PROJECT` ...). It is written on the worker's command line and into the records: no keys here |
| `env_file` | a file on the node with `NAME=value` lines, for keys of model providers: only its path leaves the node |
| `vars` | words of your own for `run` and `fetch` |
| native: `checkout` | the directory of the benchmark on the node (it holds `./dfb` and the node's `machine.json`); `dfb fleet setup` brings the code there |
| docker: `image`, `docker` | the image as the node knows it; the docker command there (`"sudo -n docker"`) |
| docker: `docker_socket` | the Docker socket of the node (default `"/var/run/docker.sock"`). The worker of a run with container isolation is given it, and no other worker; `false`: the node takes no such run |
| docker: `user` | the account the containers run as (default: the node account's own user and group) |
| docker: `pdb_views`, `seqdb`, `references` | where the data is on the node, as full paths (or `~/...`): the dated PDB views; the sequence databases (one directory, or a table `{name = directory}`); the reference structures by dataset |
| docker: `adc`, `codex_login` | the file with application-default credentials; the login file of the Codex CLI |
| docker: `pyrosetta` | the directory with `pyrosetta/` and `rosetta/` (only for `--evaluator rosetta`) |
| docker: `mounts` | further mounts, `"HOST:PLACE:ro"`. HOST is a full path on the node, or `~/...`: any other word is the name of a Docker volume, and is refused ("Container isolation on the nodes") |
| docker: `pass_env` | variables passed by name: the value is taken from the node's environment and never stands on a command line. Where the node's docker command goes through `sudo`, which clears the environment, these names are kept (`sudo --preserve-env=NAMES`) |
| docker: `docker_args` | further options of `docker run` |

`[fleet]` holds the scheduler's own settings: `round` (seconds between rounds, 60), `timeout` (60), `collect_timeout`
(3600, for packing and again for copying), `collect` (`"light"` or `"full"`), `collectors` (runs brought home at a time,
2), `parallel` (nodes asked at a time, 16), `grace` (seconds after a start before a worker that cannot be seen counts as
gone, 30), `restarts` (2), `recheck` (seconds after which a node is asked again whether it has what a kind of waiting
run needs, 1800), `split`.

## What a node must hold

`dfb fleet` installs no program and brings no data. `dfb fleet setup` brings the benchmark's own code to the native nodes
(below); `dfb fleet check` asks every node and prints what it has and what it lacks.

A node in **docker** mode:

- Linux 6.12 or newer on x86-64 with AVX2 (the sandbox and the image's search tools need them), and Docker;
- the benchmark's image, under the name the nodes file gives (`docker/README.md` says how it is built; an image is
  taken to a node with `docker save` and `docker load`, or from a registry);
- the reference structures of the datasets it is to run (`datasets/<name>/README.md`), named in `references`;
- for the open-book setting the dated PDB views and the sequence databases, for sequence-only the sequence databases
  (`docs/data.md`); the closed-book setting needs no data;
- the credentials of the model providers its runs use (`docs/models.md`): a credentials file (`adc`, `codex_login`), or
  keys in an `env_file`. A run is sent only to a node that holds the credentials of its provider;
- PyRosetta, only for runs with the rosetta evaluator;
- a runs directory with room. The worker writes the sessions' working directories there;
- in the node's own shell, outside the image: `bash`, `mkdir`, `chmod`, `rm`, `mv`, `cat`, `tee`, `grep`, `cut`, `wc`,
  `id`, `sha256sum`, the `find` and `tar` of GNU, and `gzip` (`pigz` is used when it is there). The fleet's lines run
  in that shell: with them a worker's container is started and watched, and a finished run is packed. A node without
  one of them would take a run, make it, and not be able to bring it home.

Everything a container reads must be readable by the account the container runs as (`user`), and the runs directory
must be writable by it. The check is made that way: the node is asked from inside a container of the same image, with
the same mounts and the same account, and `dfb fleet check` says when the runs directory cannot be written by that
account, or when the node's shell lacks one of the programs above: such a node is counted among those that take no
run. A container goes by its run's name, and Docker takes no name of a single character: give runs for such nodes names
of two characters or more (the names the benchmark makes by itself are long enough). A container also gets the node's
own directory of core locks (`/tmp/dfb_locks`), so that it and every run outside a container share the node's session
cores.

**Two accounts.** Where `user` names another account than the one that logs in, the runs on the node belong to the
containers' account, and the account that logs in reaches them through `sudo` (the node's key of that name, `"sudo -n"`):

| what the fleet does on the node | as which account |
|---|---|
| makes the runs directory, if it is not there | the one that logs in, which then hands it to `user` (a directory that exists is left as it is: it must be writable for `user`, and `dfb fleet check` says when it is not) |
| starts workers, asks about runs | `user`, in a container |
| keeps what an earlier container of a run printed (`.fleet.log`, `worker.log` in the run's directory) | `sudo`, for writing it and for reading it again |
| packs a run: reads its files; looks for its summary where it cannot see it itself | `sudo` |
| the directory of the archives (`<runs>/.outbox`) | the one that logs in: made with `sudo` where it may not write the runs directory, then its own |
| removes a run that is home | `sudo`; the run counts as removed only when its directory is gone |

A step that the account that logs in can do neither by itself nor through `sudo` ends with its reason: a run is not
taken for packed, or for removed, when it is not. Where the nodes file names no `sudo` for such a node, what the
worker printed cannot be written into the run's directory: the run comes home without `worker.log`, what an earlier
container printed is lost when the worker is started again, and a run that is home stays on the node. The scheduler's
record says each of these when it happens. And a run cannot be packed there at all where one of its sessions left a
file for its own account alone (agent programs keep such files in their home, and the examiner makes the files that
open a session's gateway so): `tar` names the file it could not read, and the run stays on its node. A node of two
accounts needs `sudo`: `dfb fleet check` asks the node whether `user` is another account than the one that logs in,
and counts such a node without `sudo` among those that take no run (root, which reads every account's files, needs
none).

A node in **native** mode holds a checkout of the benchmark with a `machine.json` that says where its data and programs
are; `./dfb doctor` there must find nothing missing (`./dfb doctor --isolation container` for runs with container
isolation, which need Docker and the session image there instead of the programs of a session). The node's shell needs
the programs named above for a docker node, and `flock`, `setsid`, `nohup` and `tail` for the worker; `dfb fleet check`
names what is missing.

**The code on a native node** is brought there by `dfb fleet setup --nodes FILE [NODE ...]`:

1. the files of this checkout are packed as git sees them: those it holds, as they are in the working directory, and
   new files it would add (the command says how many). What `.gitignore` names is never sent: runs, this machine's
   `machine.json`, reference structures, the scorer built here. `results/` is left out too (the copies of the published
   runs are read at home; `--all` sends them). A file `BUILD` goes with them that says which code this is (version and
   commit, `+changes` when the checkout differs from the commit); a run on the node records it;
2. the archive goes to the node through its `run` line (the `fetch` line copies towards home only), as text in pieces
   that each fit one command line, and its checksum is compared there before anything is unpacked;
3. it is unpacked into the node's `checkout` over what is there. A file that an earlier setup brought and the code no
   longer has is removed. Nothing else is removed or changed: the node's `machine.json`, its reference structures, the
   scorer built there, its data and its runs stay as they are;
4. `./dfb setup --yes` is run there, and what it says is printed for every node: whether the node is **ready**, and
   whether sessions can be isolated there in the sandbox and in containers of their own, or why not. A node is ready
   when the benchmark's own side has what it needs there (Python, numpy and scipy, the scorer, the kernel's sandbox)
   and sessions can be isolated at least one way. A node for runs in the sandbox needs no Docker, and is ready without
   it. The command ends with 1 unless every node is ready.

What a node needs besides the code is put there once, by hand, and stays: its `machine.json`, the data, and the
reference structures of its datasets (`datasets/<name>/references/` in the checkout; they are not in git). `dfb fleet
check` says what is missing.

Nothing is brought to a node where a run is under way in its runs directory (the sessions it has yet to start would be
started by other code than the run began with), or whose directory is a git checkout of its own; `--force` does it all
the same. A node of this machine whose `checkout` is this very directory is only made ready. The node needs `base64`,
`tar`, `gzip`, `sha256sum`, `flock`, `comm`, `sort` and `awk`. A docker node has the image instead of a checkout.

**Home** holds the repository (the job files and the datasets' target lists; it needs no reference structures, no data
and no agent program), Python 3.11 or newer, the programs its `run` and `fetch` lines name, and room for the runs.
Nodes and home should hold the same version of the benchmark; `check` prints the version of each. `dfb fleet setup`
needs `git` at home, and the repository as a git checkout.

## Container isolation on the nodes

A run with `--isolation container` (in a job file `isolation = "container"`; `docs/isolation.md`) gives every session
a container of its own. The fleet carries the choice to the worker, and sends such a run only to a node that can make
those containers.

**A native node** is the usual way for this isolation: the worker runs on the node itself and calls the node's docker
command (`DFB_DOCKER`, in the node's `machine.json` or in its `env`). The node needs Docker for its account and the
session image of the version of its code (`dream-folding-bench-session:<version>`; `docker/README.md`).

**A docker node**: the worker runs in a container, and the containers of its sessions are started by the node's Docker
beside it, not inside it. For that the worker's container is given the node's Docker socket (`docker_socket`) and the
group the socket belongs to; the docker command inside it is `docker`, the client that the benchmark's image holds for
this (`docker/README.md`; the session image holds none). `dfb fleet check` says when an image holds no docker command,
as one built before the client was added: build it again. This is done for a run with container isolation and for no
other run, because whoever holds the socket is an administrator of the node: the worker is the benchmark's own code,
and no session's container is ever given the socket. `docker_socket = false` keeps the socket from every worker of a
node, and the node then takes no such run.

A session's container on a docker node is a container of the node, so every directory it is given is named to Docker
by the node's own path. The worker finds that path through the mounts of its own container. A session's container thus
sees the node's data paths through the worker's mounts, and can be given only what the worker's container was given from
a full path of the node: the runs directory (`runs`: the session's workspace, its private directory, its run's
evaluator programs and the socket of its gateway lie there) and the data (`pdb_views`, `seqdb`). That is why these keys
are full paths, and why `mounts` takes full paths only: a Docker volume has no path of the node, no session could be
given what lies in it, and a nodes file that names one there is refused.
The node needs the session image beside the benchmark's image, under the name the worker's code expects
(`DFB_SESSION_IMAGE` in the node's `env` names another).

`dfb fleet check` says for every node whether container isolation is possible there: Docker answers for the account, and
the session image is there and of the version of the node's code. A docker node is asked as a worker would find it, in a
container that is given the node's socket. A run with container isolation waits until a node can take it, and
`dfb fleet status` shows what each node lacks.

**When a worker ends.** A session's container is no child of its worker. A worker that is stopped removes the
containers of its sessions itself. Where a worker was killed they stay, and are removed by their label (the run's name
and the place of its directory on the node): by `dfb fleet stop` (`dfb node-stop` on a native node; on a docker node
the same command in a container of the image that is given the node's socket), by the next start of the same run on
that node, and when a run has failed for good because its worker was gone too often. A run counts as stopped only when
its node has said that they are gone.

By hand, the container of a worker is ended with `docker stop -t 120 NAME`, never with `docker kill`. `docker stop` asks
the worker to end: it ends its sessions and removes their containers, each of which takes Docker a moment (`-t`: the
seconds Docker waits before it kills the container; the ten it waits by itself are few for a worker with many sessions).
`docker kill` ends the worker at once, and the containers of its sessions go on beside it, with no worker left to end
them or to score what they make: each ends itself only five minutes after its session would have been ended
(`docs/isolation.md`). `docker ps --filter label=dfb=1` on the node shows what a killed worker left; `dfb fleet stop RUN`
removes it, and so does the next start of the same run there, which the scheduler makes by itself when it finds the
worker gone. The same holds for every `dfb run` that is itself in a container (`./dfb --docker run ... --isolation
container`).

To try the fleet out, several nodes may be directories of one machine (`run = "local"`, a `runs` each). They share that
machine's session cores, unless each is given cores of its own in its `env` (`SESSION_CORES`, `SESSION_CORES_FROM`).

## The commands

| command | what it does |
|---|---|
| `dfb fleet setup --nodes FILE [NODE ...]` | brings this checkout to every native node of the file (or the named ones) and runs `./dfb setup --yes` there; prints for each node what was brought, whether it is ready, whether sessions can be isolated there in the sandbox and in containers (or why not), and what the node still lacks ("What a node must hold"). `--all`: with `results/`; `--force`: also where a run is under way or the directory is a git checkout; `--dry-run`: pack and print, ask no node. Ends with 1 unless every node is ready |
| `dfb fleet check --nodes FILE [-c JOBS.toml]` | asks every node: does it answer, which code or image it has, does the sandbox work there (it is started once), is container isolation possible there (Docker answers for the account, the session image is there and of the node's version, a docker node's image holds a docker client), session cores (all and free), free space where runs go, whether the runs directory can be written, what the node lacks for packing a run (programs of its own shell; `sudo` where its containers run as another account), and for every dataset and setting what a run would lack. With `-c`: what the runs of that job file need, their agent programs, evaluators and isolation included, and the credentials of their providers. Ends with 1 when a node cannot take runs |
| `dfb fleet run -c JOBS.toml --nodes FILE` | makes every run of the job file on the nodes and ends when all are home and verified, or have failed. Instead of `-c`: the options of `dfb run` (`-a`, `-m`, `-k` ...). Without either: goes on with the runs its state holds |
| `... --dry-run` | asks the nodes and prints where each run would go and with which command; starts and writes nothing |
| `... --once` | one round: look, bring home what is finished, start what fits; then end (for a timer of your own) |
| `... --full`, `--split`, `--state DIR`, `-o DIR` | bring the working directories home too (kept in the state, as the nodes file is: a scheduler that is started again on it without the option does the same, until `--no-full`); let these runs be split; the scheduler's directory (default `<runs>/.fleet`); where runs come home (default: this machine's runs directory) |
| `dfb fleet status [--json]` | where every run stands, what each node last said, the limits |
| `dfb fleet collect [--full] [RUN ...]` | brings finished runs home now; `--full` fetches the working directories of runs that are home without them, as long as the node still has them (asked for while the lighter copy of a run is on its way, the full one is fetched right after it). Where that fuller copy cannot be had (the run has no node, its node has left the nodes file, or gives no answer five times), the copy at home stays as it is |
| `dfb fleet stop` | the scheduler ends after its round; nothing is ended on the nodes |
| `dfb fleet stop RUN ...` / `--all` | ends these runs (all runs) on their nodes: the worker and its sessions, under container isolation the sessions' containers too. What they scored stays on the node. `--all` also ends the scheduler |
| `dfb fleet requeue RUN ...` / `--failed` | puts failed or stopped runs back: each waits for the node that holds what it scored, and continues there ("Where a run goes"). One that the scheduler had on no node (it was taken out of the queue before it was started) is looked for on every node first. A run that is named and is still on a node (under way, or finished and not yet fetched) that has left the nodes file, or is set aside there (`ready = false`) and gives no answer, is given up on that node first (one that had finished there and is whole at home is home, and is not made again) |
| `dfb fleet export -c JOBS.toml --format shell\|slurm [--shards N]` | the same runs as command lines for a scheduler of your own (below) |
| `dfb node-status [RUN ...] [--all] [--node]` | on a machine with runs: where each run stands, from its files. This is what the scheduler asks of a node |
| `dfb node-stop RUN` | on a machine with runs: ends the worker the fleet started for a run, and its sessions; removes the containers of its sessions (container isolation), found by their label |

`stop`, `requeue` and `collect` are done by the scheduler at work on the state, within its next round; when none is at
work, or when it ended before it read the request, the command does it itself. A name that is no run or part of the
state is refused, with the names of its runs. These three and `status` find the state as `run` does: `--state DIR`, or
`-o DIR` for the runs directory whose `.fleet` it is.

## Where a run goes

A run takes a number of **sessions at a time**: its `n_concurrent` (job file) or `-n`; without one, one session for each
of its targets, at most the session cores of the node. The worker is started with exactly that number, so what the
scheduler counts is what happens on the node. A node has room when that many of its session cores are free: free by
the scheduler's own count of what it has started there, and by the node's lock files, which also see runs started by
hand. Among the nodes with room a run goes where it gets the most sessions at a time; then a run that needs no
container goes to a node that can make none (a docker node with `docker_socket = false`, or one that said it lacks
Docker or the session image), so that the nodes that can make containers stay free for the runs that need them; then
to the one it fills best. A run that asks for more than the largest node has and cannot be split (there is one node,
or it is a part already) takes what the largest node has.

A run is placed only on a node that would start it. The node is asked with the worker's own checks (`dfb doctor`'s list
for that dataset, setting, agent program, evaluators and isolation, and the credentials of the run's provider: the one
it names, or the first one its agent can use that the node has credentials for); `dfb fleet status` shows for every
waiting run what each node lacks or has too little of. A run with container isolation is not sent to a docker node
whose `docker_socket` is `false`: such a node is passed over without being asked. A run that cannot be placed now does
not hold back the runs behind it.

**Back to its node.** A run that was started before (stopped and put back, failed and put back, or found broken off
by a scheduler that starts) goes to the node that holds what it made: its worker continues there with the targets not
yet scored. It **waits** for that node, also while other nodes are free: on another node it would begin from nothing
and fold again what it has scored. `dfb fleet status` shows the wait. It goes to another node only when its node is out
of the nodes file or set aside there (`ready = false`), when a start failed there, or when the node lacks what the run
needs; the scheduler's record then says that it starts from nothing, and that what it made before stays on the first
node. (Of the other nodes it goes first to one it was on before: there it continues what it left.) A run of which no
session was made on its node has nothing to lose there: it goes there first when there is room,
and does not wait. Back on its node a run takes the sessions at a time that node has, also where it asks for more and
a larger node has joined since.

**Splitting.** A run is split when it asks for more sessions at a time than any one node has cores: `n_concurrent`
larger than every node, or `split = true` in the job file (`--split` on the command line, `[fleet] split` for all runs
or by name pattern), which asks for all its targets at once. It is split into the fewest parts that fit; part I of N
folds every N-th target, so parts are alike in size and kind. The parts are runs named `RUN_partIofN`; each is placed,
watched and brought home by itself, and at home they are merged into `RUN`, whose session directories are links into
the parts. Whether a run is split is decided when every node has answered once (a node that has given no answer three
times is not waited for).

```toml
[[runs]]
agent = "claude-code"
model = "vertex/claude-fable-5-2"
split = true          # on nodes of 30 session cores: two parts, 27 and 26 targets, all 53 sessions at once
```

`split` in a job file is read by `dfb fleet` only; `dfb run -c` takes the file and does nothing with the key.

## Limits

Model endpoints limit the calls of an account, and a session sends most in its first minutes. A limit says how many
**sessions** may be under way at a time, over all nodes, for the runs that match it:

```toml
[[limits]]
provider = "vertex"            # each of provider, model, agent may be left out; patterns as a shell has them
model = "claude-fable-*"
max_sessions = 106
start_gap = 6

[[limits]]
agent = "gemini-cli"
max_sessions = 48              # at each endpoint
start_gap = 30
endpoints = [{GOOGLE_CLOUD_LOCATION = "global"}, {GOOGLE_CLOUD_LOCATION = "us"}, {GOOGLE_CLOUD_LOCATION = "eu"}]
```

- The sessions a run takes at a time count against **every** limit the run matches. A run starts only when each of them
  has room for all of its sessions; it is never started with fewer. A run under a limit takes at most `max_sessions` at
  a time.
- A run that names no provider counts under every provider (the node chooses its provider).
- `start_gap`: the worker starts its sessions that many seconds apart (unless the run has its own `start_gap`; under
  several limits, the largest of theirs), and the next run under the same limit starts when those starts are over:
  sessions at a time x gap seconds later, with the gap the worker was given, and with no less than the limit's own.
- `endpoints`: the same models at several places, each with `max_sessions` of its own. An endpoint is a table of
  settings for the run's gateway. A run whose job file names one (`env = {GOOGLE_CLOUD_LOCATION = "eu"}`) is counted
  there; any other run is given the endpoint with the fewest sessions under way, and the setting is recorded with it.
  A run keeps its endpoint through all its starts: stopped and put back, or found on a node by a scheduler that has
  lost its state, it is counted and started again at the endpoint its files were made at (its worker would refuse
  another: a run is made at one endpoint). That holds also where the job file has come to name another endpoint for a
  run that such a scheduler finds on a node: the run stays at the one it has, and the scheduler's record says that the
  two differ. And a run that was made at no endpoint (before its limit had endpoints, or before its job file named one)
  goes on at none when it continues, counted apart from the endpoints (`max_sessions` for all such runs together).
  On another node, where a run starts from nothing (its own node takes it no more), the endpoint its job file names
  holds again. A run that comes back to a node it was on before continues there what it left, at the endpoint those
  files were made at.
- Limits are fixed numbers. The scheduler does not raise or lower them by what it observes; change the file, it is read
  in every round and holds for what is already under way.
- A limit counts **this scheduler's own runs**: the sessions of the runs in its state. What else draws on the same
  quota is not seen: another experiment of the same account or project, runs started by hand, a second scheduler. If
  others share the quota, give the limit the part of it that is yours (a lower `max_sessions`), or send these runs
  to a place the others do not use (another endpoint, a location of their own).
- Two schedulers with different `--state` each count the limits over their own runs, so together they allow twice
  the number. Runs that share a limit belong in one state.

`dfb fleet status` shows for each limit the sessions under way now and the most there ever were.

## Bringing runs home

For every finished run, in the background, a few at a time (`collectors`):

1. the run is packed on its node with `tar` (and `pigz` when the node has it), and the archive's SHA-256 is taken there;
2. the archive is copied home with the node's `fetch` line;
3. the checksum of what arrived is compared; an archive that differs is dropped and nothing is unpacked;
4. it is unpacked beside what is at home, never over it;
5. the run is verified: it is the test that was asked for (agent, model, dataset, setting, evaluators, time, isolation), it has its
   `summary.json`, and `units.jsonl` has every evaluation unit of its targets, each once. An archive can be whole and
   the run in it not;
6. it is put in its place. A directory that was at home under that name is kept: moved to `<state>/aside/`;
7. the archive is removed on the node; the run itself only if the node says `remove_after_collect = true`.

A step that fails ends the attempt, and the next rounds try again, less and less often. After five refusals the run
counts as failed (`requeue` fetches it again; a node that gave no answer is not counted, nor is a copy that failed
when the node gives no answer to a short question right after it). A packer that fails, or is
ended at its time limit, leaves no part of an archive on the node, also where its `tar` runs behind `sudo`. What a
session closed to its own account (a file or a directory that nobody may read) is opened for reading before the run is
packed. A run that is whole at home when it is to be fetched is home: it came home under a scheduler that ended before
it could write that down. Where that scheduler ended between steps 6 and 7, the next one does step 7: the note the
first left in `<state>/arrivals/` says that the copy at home was brought from that node. Where a fuller copy is wanted
by then (`--full`), the run stays on its node at that step, and the fuller copy is sent for like that of any run that
is home without it (below). An archive that could not be
removed on the node (the node gave no answer just then) is named in the scheduler's record.

**Light and full.** By default a run comes home without the sessions' working directories and without the temporary
files of the agent programs. What comes: `run.json`, `units.jsonl`, `summary.json`, the traces (everything a session
printed, every version of its model and of its notes, the scores of the versions), the scored models, the final
`model.pdb` of each session, the gateways' logs, the agent programs' own session records, and what the worker printed
(`worker.log`; on a docker node of two accounts without `sudo` it cannot be written, and the scheduler says so). A run
can be scored again from such a copy (`dfb rescore`). `--full` (or `collect = "full"`) brings everything; `dfb fleet
collect --full RUN` fetches it later, if the run is still on its node. Asked for while the lighter copy of the run is
on its way, the full one is fetched right after it, and the run is not removed from its node in between. A fuller copy
that cannot be had is given up:
at once where the run has no node or its node has left the nodes file, after five tries where the node gives no answer.
The run stays home with the copy it has, and is never made again for it. When the parts of a split run come home again
with everything, the whole is given links to what they hold now; it is not put together a second time, so a session
that was run again by hand in the whole stays as it is.

A node whose `runs` is the home directory itself is not copied: its runs are verified where they are, and never
removed, whatever `remove_after_collect` says. That is a node of this machine (`run = "local"`), and a node behind a
transport that writes into the home directory on a file system both mount.

## Stopped and started again

Everything the scheduler knows is in its directory (default `<runs>/.fleet/`), written after every step; the truth is
in the runs' own files on the nodes and at home.

| what happens | what the scheduler does |
|---|---|
| the scheduler is stopped or killed, at any point | nothing on the nodes ends. Started again with the same `--state`, it asks every node for everything it holds: a run it finds there (alive, finished, or broken off) is taken from there, with the endpoint it was made at, and counted with the sessions at a time and the start gap that its limits and the node's `sessions` give a run there (what its worker was really given is on no record of the node); a run that it has on one node and finds on another too stays where it is, and the record says that the other node holds it (should the run go there later, it continues those files at the endpoint they were made at; a worker that is alive there makes the run a second time until it is ended by hand: `dfb node-stop RUN` on that machine); a run that is whole at home is done, also one that had come home just before the scheduler ended. What a merge that was cut left beside the runs (`RUN.merging.N`) is removed when the run is put together |
| the connection that started the scheduler drops | a scheduler started with `nohup` goes on: the hangup it was told to ignore stays ignored. Without `nohup` it stops, as at Ctrl-C, and its runs go on |
| the scheduler's directory is lost | the same: what is on the nodes and at home is found again by the runs' names (a worker in its first seconds, which has written no record yet, by the lock it holds or the name of its container). A node that is set aside is asked too, once by each scheduler, for what it holds, until it has answered; one that has given no answer three times is not asked again |
| a second scheduler on the same state | refused (a lock); another `--state` runs beside it, and counts the limits over its own runs only ("Limits") |
| a round ends with an error | the error is written to `errors.log`; the next round goes on from the saved state |
| a node gives no answer | nothing new is sent there; its runs stay as they are; it is asked again, less and less often, and used again when it answers |
| a node is gone for good (a machine that was deleted) | its runs are never judged, a stop is never confirmed, and a run that had finished there never comes home. Take the node out of the nodes file, or set `ready = false` there, and `dfb fleet requeue RUN`: the run is given up on that node and goes to another, where it starts from nothing. If the machine still runs after all, its worker goes on there: end it by hand |
| a worker is gone and its run is not finished (a container that ended, a reboot; or a worker that ended by itself and left targets without lines, because the agent program of a session could not be started or a model could not be scored: `docs/rules.md`) | the worker is started again under the same name and continues with the targets not yet scored: a session that had ended is scored as it stands, a session that was under way or was never started starts from nothing, its directories kept as `.attemptK`. After `restarts` (2) such starts the run has failed, with the worker's last words as the reason. Under container isolation the containers the earlier worker left are removed by the new one before it starts a session, and by the scheduler when the run has failed |
| a start gets no answer from its node | the next rounds look whether the run is under way there. Where nothing of it is there after `grace` (30 s), the start counts as one that never reached the node (`not_started` in the record of starts), and the run waits again: where a node has room it is started again in that same round, and under a limit with endpoints and a start gap at another endpoint (the start gap of the lost start closes its own). A start that continues files of the run is not marked so: its worker counts as gone, and it is started again as in the row above |
| a start arrives after it was taken for one that never reached its node (a slow connection) | it is found: that node is asked about the run until the run is home. A node that is set aside is not asked; and where the run has failed or was stopped on that very node, the node is asked when the run is put back. While the run waits, it is taken from there (its worker alive, or the run finished) or is sent there again first, where it continues what that start made, at the endpoint it was made at. Where another node holds more of the run by then, the run goes on there, and what the late start made is left alone: of the nodes that hold a waiting run, one where its worker is alive is taken first, then one where it is finished, then the one with the most targets scored, and of two with as many the run's own. A run does not leave the node it waits for, for a node where it merely broke off, while its own node has said nothing of it in that round: the two are weighed when both have answered. Where the run was started again by then: on the same node one worker holds the run, the other is turned away, and the run is counted, and started again, at the endpoint its record there names; on another node the scheduler's record says that the run is there too, and a worker that is alive there makes the run a second time, under no limit, until it is ended by hand (`dfb node-stop RUN` on that machine): the scheduler ends nothing there, and where the run's own worker is gone it is started again on the run's node all the same; should the run wait again while that worker is alive, it is taken from there. A start that continued files and arrives after its run has failed is found when the run is put back: the node a run waits for is asked about it in every round |
| a run of the same name, with fewer targets, is on a node (a first look with `--targets`) | it is not taken for the run finished: the worker is started there and folds the rest |
| a start fails on a node | the run goes to another node; the node gets no run for a while (5 minutes, then longer). When a start of it has failed on every node that could take it (the nodes that take runs, without those that are known to lack what the run needs and those that have given no answer the last three times they were asked), the run waits and is tried again, on each node after its pause; it has failed when that is so and more starts of it have failed than `restarts` (2): on a single node, after the third |
| a run has failed, or was stopped | `dfb fleet run` and `status` list it with the reason (for a worker: its last words). `dfb fleet requeue RUN` puts it back: it waits for the node that holds what it scored, and continues there at the endpoint it had |

Which sessions are run a second time is the worker's rule (`docs/rules.md`); the scheduler has none of its own. Sessions
that are run again by hand (`dfb run --again`) are run on the machine that holds the run, not through the fleet; for a
run that was put together from parts, in the whole and not in a part ("A scheduler of your own").

## What is recorded

In the scheduler's directory:

| file | content |
|---|---|
| `state.json` | every run and part: its description, node, sessions at a time, the environment and endpoint it was given (and, for every node it was on, what its files there were made with), every start that was asked for (when, why, on which node, the node's code version or image and image id, the full command; and `not_started`, with the reason, where it started no worker: it never reached the node, the node refused it, or a worker of the run was alive there already), restarts, when it finished, how it came home (when, light or full, SHA-256 and size of the archive, units); what each node last said; for each limit the sessions under way and the most there were; the nodes file, and whether runs come home with their working directories (`--full`) |
| `events.jsonl` | every step, one line each, only ever appended to |
| `errors.log` | the traceback of every round that ended with an error |
| `aside/` | what was at home under a run's name when the run came home |
| `arrivals/` | a note for a run that is in its place at home while its node has yet to be told (the last step of bringing it home); gone when that step is done |

In every run's directory at home, `fleet.json`: the node, the mode, the image or code version, the full start command,
every start that was asked for, with its time (one that started no worker says so: `not_started`), the sessions at a
time, the limits and endpoint, and how it was brought home; for a split
run, the same for every part. The worker's own record is `run.json` (`docs/results.md`): code version, agent program and
its version, the checksum of the task text, every start.

## A scheduler of your own

`dfb fleet export` prints the runs of a job file as one command line per run, or per part with `--shards N`:

```
./dfb fleet export -c configs/paper_casp16.toml --format shell > runs.sh
./dfb fleet export -c configs/paper_casp16.toml --format slurm --shards 2 > runs.sbatch
```

`--format shell` is a script of independent lines; `--format slurm` an `sbatch` array script with one task per line.
`--program "./dfb --docker"` puts the image in front of every line, `-o DIR` names the runs directory. Every line is a
whole `dfb run`: the machine it runs on must hold what a native node holds (or, with `--docker`, what a docker node
holds). A task needs a whole machine (`--exclusive` in the array script): the session cores are the machine's. A line
that is started again continues its run, so a task that was cut off is submitted again as it is.

Afterwards, with the runs' directories in one runs directory (a shared file system, or copied together):

```
./dfb merge RUN RUN_part1of2 RUN_part2of2      # the parts of one run -> RUN (its sessions are links into the parts)
./dfb leaderboard RUNS_DIR                     # runs are read like any others
```

`dfb merge` refuses parts that are not the same test (agent, model, effort, dataset, setting, evaluators, time, task
text). Check that the merged run has all its units: `summary.json` gives `units`, `./dfb datasets NAME` the units of
the dataset.

A session of a merged run is run again by hand (`docs/rules.md`) in the merged run:
`./dfb run --name RUN ... --again TARGET --why "..."`. Where its parts were made at different endpoints the merged run
names none of its own (`endpoint_env` is null in its `run.json`, and each start in `start_records` has its part's): it
is not continued by the plain command, and every second attempt in it has its endpoint on record. Run again in a part
instead, `dfb leaderboard` over the runs directory still reads the parts and is right, but `dfb show RUN` and
`dfb publish RUN` read the merged directory, which is then behind: remove `RUN` and merge the parts again.

## What the published runs used

Examples, not defaults: these numbers fitted the machines and the quotas of the published experiments.

| | |
|---|---|
| machines | 28, each with 64 physical cores (62 for sessions), the workers in the image |
| a run | 53 sessions (CASP16); 132 runs were planned, 92 made |
| Claude models | all 53 sessions of a run at once, one run on a machine; start gap 6 s |
| Gemini models | 24 sessions at a time, start gap 30 s |
| Codex on a ChatGPT login | on one machine: three runs with 8 sessions at a time 30 s apart, three with 14 at a time 20 s apart |
| sessions per endpoint | two runs of 53 sessions (106) at one location for the Claude Fable models; for the Gemini models one or two runs of 24 sessions at a location at first, later up to six |
| free disk asked of a machine | 60 GB for a run with databases, 12 GB for one without |
| a run's directory | with the working directories: about 1 GB closed-book (0.3 to 7), about 6 GB open-book (1.4 to 61); the per-file limit of a session was 500 MB at the end (8 GB, then 2 GB before: `VERSIONS.md`) |
| rounds | every 180 s; a worker that was gone was started again at most twice |
| packing | `pigz` with 24 threads: one thread of `gzip` over a large run took longer than any time limit |

What went wrong there, and what this scheduler does about it: a scheduler killed between a start and its record
started two runs a second time (every step is saved before the next; a starting scheduler asks the nodes); copying a
run home held up everything else (runs come home in the background); the completeness of a run that came home was not
counted (units are counted); the image and the start command of a run were not recorded (they are); a failed run had
no way back (`requeue`); database files readable by one account only made runs without their data (the check is made
as the account the worker runs as).
