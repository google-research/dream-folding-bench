# The benchmark in containers

Two images, built from one file (`docker/Dockerfile`) by one command:

| image | what it is | what it is for |
|---|---|---|
| `dream-folding-bench:<version>`, the benchmark's image | the examiner's side, the environment of the sessions and the agent programs | the whole benchmark in one container, the same on every machine and the same as for the published results (`VERSIONS.md`): `./dfb --docker ...`. Its sessions are isolated inside that container by the benchmark's own sandbox, exactly as outside one; or, with `--isolation container`, each in a container of the second image beside it |
| `dream-folding-bench-session:<version>`, the session image | what a session can use, and nothing of the examiner: no dataset, no reference structure, no scorer, and of the repository only the session's own tools and the agent descriptions | the container a session gets to itself under `--isolation container`: the examiner starts one container of this image for every session (`docs/isolation.md`) |

The session image is the benchmark's image without its upper layers, so everything a session finds is the same file in
both, and the two take the room of one on a disk.

Not in either image, mounted from the machine when a container starts: the data (`docs/data.md`), the reference
structures (`datasets/README.md`), the runs, the credentials of the model providers, PyRosetta (its own licence).

```
docker/build.sh                  # build and tag both images                         about 7 minutes, 3.2 GB
docker/check_image.sh            # are they whole? runs the benchmark inside them, without a model
./dfb --docker doctor            # is this machine ready: the same doctor, inside the image, with this machine's data mounted
./dfb --docker run -a claude-code -m vertex/claude-fable-5-2 --setting closed-book --subset v0
docker/build.sh --agents opencode,antigravity     # the images with further agent programs ("How an agent program gets into the image")
```

## Building

`docker/build.sh` needs Docker, `tar`, `python3` and the network. Everything comes from public sources, by version and
checksum; nothing is taken from the machine that builds:

| what | from | pinned by |
|---|---|---|
| Ubuntu 24.04 | Docker Hub | the image's digest |
| system packages (Python 3.12, git, the usual tools) | the Ubuntu archive | not pinned: the record below shows what an image got |
| the Python of the sessions: numpy, scipy, numba, matplotlib, pyhmmer ... | PyPI | `docker/requirements-session.txt`, every version |
| OpenMM 8.6.1 (physics evaluator) | PyPI | version |
| HH-suite 3.3.0, static AVX2 build | the GitHub release | SHA-256 of the archive |
| MMseqs2, static AVX2 build of one commit | the authors' archive of builds, mmseqs.com | SHA-256 of the archive |
| Claude Code 2.1.330 | the npm registry (`@anthropic-ai/claude-code-linux-x64`) | version, SHA-256 of the program |
| Node.js 26.13.1 | nodejs.org | SHA-256 of the archive |
| Gemini CLI 0.71.1, Codex CLI 0.172.0 | the npm registry (`@google/gemini-cli`, `@openai/codex`) | version (npm checks the registry's checksums) |
| further agent programs, only with `--agents` (below) | what the install step of each description names | the step: a version and a checksum |
| the tools of a session's container: the sandbox program, the container's first process and its relay, `time_left`, the viewer | copied from `dfbench/sandbox/`, `dfbench/session_tools/`, `dfbench/viewer/` | the files are in the repository |
| the agent descriptions | copied from `agents/` | the files are in the repository |
| the TMscore program (the benchmark's image only) | built from `dfbench/scoring/tmscore/TMscore.cpp` | the source is in the repository |
| the docker client 29.1.3 (the benchmark's image only) | download.docker.com, the static build | version, SHA-256 of the archive |

Each is a build argument with the published version as its default (`docker/Dockerfile` names them all). Any option of
`docker build` can be given to `build.sh`, but `-t`: the script names the two images itself.

```
docker/build.sh --build-arg CODEX_VERSION=0.173.0                                    # another version of an agent program
docker/build.sh --build-arg CLAUDE_CODE_VERSION=2.1.331 --build-arg CLAUDE_CODE_SHA256=    # Claude Code: give the new program's checksum, or none
docker/build.sh --agents opencode,antigravity                                        # with the programs of further agents (below)
docker/build.sh --no-cache                                                           # everything again
docker/build.sh --tag 1.0.0-try                                                      # dream-folding-bench:1.0.0-try and dream-folding-bench-session:1.0.0-try
DFB_DOCKER="sudo docker" docker/build.sh                                             # the docker command
DFB_IMAGE=registry.example.org/dfb:1.0.0 DFB_SESSION_IMAGE=registry.example.org/dfb-session:1.0.0 docker/build.sh    # other names
```

Images under another tag or name are what the benchmark looks for only when it is told: `DFB_IMAGE` (for
`./dfb --docker`) and `DFB_SESSION_IMAGE` (for `--isolation container`), in the environment; the second also in the
machine file. `docker/check_image.sh --tag TAG` checks the images of another tag. The tag is a name: the version an image
says it was built from (its label, which the examiner asks for) stays the version of the code.

Images with other versions are another environment: say so with results made in them. `build.sh` tells you: at its
end it prints the agent programs in the images and how the images differ from the record `docker/versions.txt`.

* **One build, two images.** `build.sh` builds the benchmark's image and then gives the stage `session` of that build
  its own name. The second step builds nothing: every layer comes from the builder's cache. `build.sh` then looks at
  the two and stops with an error unless the session image is, layer for layer, the lower part of the benchmark's
  image. Both steps are sent the same files, written once.
* **The session image takes three things from the repository**: the list of its Python's packages
  (`docker/requirements-session.txt`), the tools named in the table, and the agent descriptions (the directory
  `agents/`, without what Python caches there). Its stages copy nothing else that the builder is sent, and nothing from
  the stages that hold the repository, the scorer and the docker client, so no layer of it holds another file of the
  examiner (`docker/test_docker_files.py` reads the Dockerfile for this; `docker/check_image.sh` compares the files of
  a built image with the checkout).
* **The layers of the published results stay what they are.** The system, the session's Python, the search tools and
  the three agent programs of the published results are the lower seven layers of every image, with or without
  `--agents`: nothing an option of the build changes stands in their stage. Above them lie, in this order, the further
  agent programs (one layer, only with `--agents`), the tools with the descriptions (one layer, which changes with
  the code), and the record of the build.
* **One of the three agent programs that cannot be installed does not stop the build.** The other agents work; the
  build says at its end which one is `NOT INSTALLED` (so does `./dfb --docker doctor`), and `docker/build.sh --no-cache`
  tries again. A program asked for with `--agents` is another matter: its install step fails, the build stops.
* **A download that is gone.** Put the file into `docker/context/` as `hhsuite.tar.gz`, `mmseqs.tar.gz`, `node.tar.xz`
  or `docker.tgz` (and for an agent's install step under the name the step says: `opencode.tgz`, `ripgrep.tar.gz`,
  `antigravity-cli.tar.gz`): the build takes it instead of downloading (it must have the same checksum, or give the
  build argument for another). MMseqs2 can also be built from its source at the commit named in the Dockerfile.
* **The builder.** The images were built with Docker's classic builder (what `docker build` is where the buildx
  component is not installed); the Dockerfile uses nothing that BuildKit lacks, but has not been built with it.
  `build.sh` sends only the repository's own files as the build context: no runs, no pages, no reference structures,
  no `machine.json` and no `nodes.toml`, nothing that the build scripts of a dataset downloaded or proposed
  (`docker/build.sh --list-context` prints what is sent).
* **`docker/build.sh` is the way to build.** A plain `docker build -f docker/Dockerfile .` is not, and has not been
  tried. It would build one image without the version and the commit of the code, which `build.sh` tells the build
  (`DFB_VERSION`, `DFB_COMMIT`): the examiner asks a session's image which version it was built from, and refuses one
  that does not say this code's. It would name no session image, and nothing would hold the two images to each other.
  For whoever starts one all the same, `.dockerignore` names what `build.sh` leaves out, so that no run and no
  setting of the machine is sent to the builder, and the Dockerfile removes those things once more in a stage that is
  not part of an image.
* **The processor.** The search tools are AVX2 builds (as in the published results): the images need an x86-64
  processor with AVX2 (`grep -c avx2 /proc/cpuinfo`), and a kernel of 6.12 or newer for the sandbox.

Measured on eight threads with a fast connection: 7 minutes from nothing (no cached layer) for both images, of which
naming the session image takes four seconds; 2 to 4 minutes when only the repository has changed since the last build,
because the layers below it come from the builder's cache. On disk the benchmark's image is 3.24 GB and the session
image 3.09 GB (about 0.8 GB each, compressed): the session image is the first 9 of the 12 layers of the other, so the
two together take what the first takes. With the programs of opencode and Antigravity (`--agents opencode,antigravity`;
built in 3 minutes on cached lower layers) they are 3.93 GB and 3.78 GB, the first 10 of 13 layers.

Two builds from nothing give the same files but for those that record the time of a build: of the 32,911 files, links
and directories of the benchmark's image outside the repository, a second build changed the 5,842 compiled Python
files that pip writes when it installs a package (`*.pyc` of the session's Python and of OpenMM; the sources are the
same), four logs of the package installation, and the cache file of the dynamic linker. No file came or went, and
every program, library and source file was the same to the byte. A build that takes its lower layers from the
builder's cache changes none of them. The classic builder finds those layers through the images earlier builds left on
the machine: once they are removed (`docker rmi`, `docker image prune`), the next build takes the lower layers of an
older build that is still there, or makes them again, and the files just named differ. What is copied from one stage
into another is found in the cache by its content: a build that had to download the search tools and install the three
agent programs again (its first step had changed) took the two layers that hold them from the cache all the same,
because the files were the same to the byte; the seven lower layers of its images were those of the images before.

## What is where in the images

```
in both images
/opt/dfb/session-python          the Python of the sessions and of the examiner's side (a virtual environment)
/opt/dfb/search                  hhblits hhsearch hhalign hhmake hhfilter hhconsensus cstranslate ffindex_build
                                 ffindex_from_fasta, context_data.crf context_data.lib cs219.lib, mmseqs
/opt/dfb/agents/claude           Claude Code, one file
/opt/dfb/agents/node             Node.js with Gemini CLI and Codex CLI (bin/gemini, bin/codex)
/opt/dfb/agents/extra/<name>     the program of a further agent, only in images built with it (docker/build.sh --agents)
/opt/dfb/evaluators/openmm       OpenMM; only sessions of runs with the physics evaluator can read it
/opt/dfb/tools                   what a session's container needs of the benchmark, as copies of the repository's files:
                                 llsandbox.py (the sandbox), init.py (the container's first process), relay.py (its way to
                                 the model's gateway), session_tools/time_left, view/view.py. time_left is a program; the
                                 viewer is a file that Python is given (`python3 view/view.py ...`) and no program, in the
                                 images as in the repository: so the sessions of the published runs met it
/opt/dfb/descriptions            the agent descriptions, a copy of the repository's agents/: for an examiner that runs in
                                 a container itself and cannot hand a session's container its own files
/opt/dfb/BUILD                   the version and the commit the images were built from (a run records it)

in the benchmark's image only
/opt/dream-folding-bench         the repository (entry point: its launcher `dfb`; default command: doctor); its
                                 machine.json is docker/machine.docker.json; the scorer in dfbench/scoring/bin
/usr/local/bin/docker            the docker client, for `./dfb --docker ... --isolation container`
/opt/dfb/evaluators/pyrosetta    empty: PyRosetta is mounted here for --evaluator rosetta
/runs  /data/pdb_views  /data/seqdb/<name>  /creds        where `dfb --docker` mounts this machine's things
```

A session can read and run `/usr`, the session Python, the search tools (not in the closed-book setting), its own agent
program, and the evaluators of its run; nothing else of the image, and nothing of what is mounted but its own data.
Claude Code is outside the Node.js installation on purpose: a Claude Code session has no `node`, as in the published runs.

The images say which agents' programs they were built to hold, in the label `dfb.agents` (the three of the published
results, then those named with `--agents`):

```
docker image inspect --format '{{index .Config.Labels "dfb.agents"}}' dream-folding-bench-session:1.0.0
```

## How an agent program gets into the image

Under `--isolation container` the agent program of a session is the session image's: the examiner starts the program
that the image's record names for the agent (`docker/machine.docker.json`, `HARNESS_<NAME>`), and a run of an agent
whose program the image does not hold is refused before its first session. (The benchmark's image holds the same
programs, for the sessions that are isolated inside it.) There are three ways for a program to be there.

**1. The three of the published results** (`claude-code`, `gemini-cli`, `codex`) are in every image.
`docker/Dockerfile` installs them in its stage `agents`, by version and checksum (the table under "Building");
`--build-arg CODEX_VERSION=...` installs another version.

**2. A description that brings its install step.** `docker/build.sh --agents opencode,antigravity` builds both images
with the programs of the named agents besides. Each of these descriptions has a file `install.sh` beside it
(`agents/opencode/install.sh`, `agents/antigravity/install.sh`). The build runs it

* after the layers of the three published programs, which stay what they are; what a step installs lies in one layer
  above them;
* in a stage of which only the directory `/opt/dfb/agents/extra/<name>/` reaches an image, whatever else the step
  wrote: as root, with the network, on the base system with `curl`, `tar`, `xz`, the checksum programs, and the
  Node.js and `npm` of the image. What else a step needs it installs for itself (`apt-get`); none of that reaches an
  image either;
* and stops when the step fails or leaves no program where it said.

`docker/check_image.sh` then finds each such program by the image's label: it lies where the record says, and it starts
in a session's container with the version question (`PROGRAM --version`), as `./dfb doctor --isolation container -a
NAME` asks it: inside the sandbox, with what the description asks for beyond the rules and no more. The question shows
that the program is there and runs inside the sandbox. Whether a session of it works, only a session shows: the
Antigravity CLI answered the question at a time when no session of it could start, because it listens on a local port
when a session starts and not for the question (`agents/antigravity/README.md`).

**3. A harness of your own** gets in the same way.

1. The description, `agents/myagent/agent.json` (`agents/README.md`).
2. The install step, `agents/myagent/install.sh`, a shell script (`sh`):

   ```sh
   #!/bin/sh
   # myagent 1.2.3 for the benchmark's images.    docker/build.sh --agents myagent
   set -eu
   VERSION=1.2.3
   PROGRAM=/opt/dfb/agents/extra/myagent/bin/myagent
   URL="https://example.org/myagent/$VERSION/myagent-linux-x64.tar.gz"
   SHA256=0000000000000000000000000000000000000000000000000000000000000000
   work="$(mktemp -d)" && cd "$work"
   curl -fsSL --retry 3 --connect-timeout 30 --max-time 1800 -o myagent.tar.gz "$URL"
   echo "$SHA256  myagent.tar.gz" | sha256sum -c -
   tar xzf myagent.tar.gz --no-same-owner
   mkdir -p "$(dirname "$PROGRAM")" && install -m 755 myagent "$PROGRAM"
   "$PROGRAM" --version
   ```

   What must hold of it: one line `PROGRAM=/opt/dfb/agents/extra/<name>/...` names the program, with nothing else on
   the line but a comment (the build, the check and `docker/versions.sh` read that line); `VERSION=` is the `version`
   of the description; every download is held to a checksum that is written in the step, so that an image built next
   year holds the same program; everything is put below `/opt/dfb/agents/extra/<name>/`. The two steps in the
   repository are examples: one file out of an npm package and a second program beside it (`opencode`), one file out
   of an archive (`antigravity`).
3. One line in the image's record, `docker/machine.docker.json`: `"HARNESS_MYAGENT": "/opt/dfb/agents/extra/myagent/bin/myagent"`
   (the agent's name in capitals, `-` as `_`). `docker/build.sh` stops and prints the line when it is missing or names
   another place than the step.
4. If the program needs more than its own file when it runs (a second program beside it, the packages of a runtime),
   the description names the directory: `"program_dirs": ["/opt/dfb/agents/extra/myagent"]`. A session may read and run
   what lies there, and nothing else of the image's agent programs. (The installation of a Node program,
   `.../lib/node_modules/...`, is found without it.)
5. `docker/build.sh --agents myagent`, then `docker/check_image.sh` and `./dfb doctor --isolation container -a myagent`.

A program that lies beside its description (`"program": "{AGENT_DIR}/file"`, as the baseline's and the minimal agent's
do) needs none of this. Its directory is mounted into the session's container, read-only. Where the examiner itself
runs in a container (`./dfb --docker ... --isolation container`), a description that was given by its path lies on the
machine and is mounted as before. One of the repository's own is part of the examiner's image, from which Docker
cannot mount; the session image's own copy of the repository's descriptions (`/opt/dfb/descriptions`) is used in its
place, if it is the same file for file. So that way runs the repository's descriptions as the images were built with
them.

A program that is on the machine only (`HARNESS_<NAME>` in your machine file or environment) serves under
`--isolation sandbox`, and cannot run under `--isolation container`: no directory of the machine with programs in it
is handed to a session's container.

## The session image

`docs/isolation.md` says what a session's container is given and why; `dfbench/container.py` writes its command line.
What the image brings to that:

* **Nothing of the examiner.** The image has no file of the repository but the tools above and the agent
  descriptions, no dataset, no reference structure, no scorer, no credentials and no docker client. The evaluator
  programs a session calls (`evaluate.py` and the evaluators of its run) are not in it either: the examiner mounts the
  run's own copies at `/tools/evaluate`. Only their libraries are the image's (OpenMM; PyRosetta is mounted where it is
  used). The descriptions are public files of the repository, with no credential in them; a session can read none of
  them (the sandbox opens it the one program of its agent and nothing else of that directory).
* **Nothing of its own to start.** No entry point, no command, no working directory, no account, no volume, and of
  the environment only the search path of the base system: the examiner gives a session's container each of them.
  `docker run dream-folding-bench-session:1.0.0` without a command is an error.
* **Fixed places.** `/opt/dfb/session-python`, `/opt/dfb/search`, `/opt/dfb/agents`, `/opt/dfb/evaluators`,
  `/opt/dfb/tools` and `/opt/dfb/descriptions` are the same in every session of every machine. The places where
  things are mounted (`/work`, `/session`, `/data/...`, `/tools/evaluate`, `/run/dfb`) are not in the image: Docker
  makes them when a container starts, also over a root file system that cannot be written.
* **The tools and the descriptions are copies.** Outside a container a session is started with the repository's own
  `llsandbox.py`, viewer and `time_left`. In a session's container an examiner that runs on the machine lays the files
  of its own checkout over the image's copies under `/opt/dfb/tools`; an examiner that runs in a container cannot, and
  the session then has the image's copies, of the tools and of its agent's description. They are the same files when
  the image was built from the code that runs. An image built from another state of the code keeps its own copies:
  build again after a change to those files. `docker/check_image.sh --session` compares them, byte for byte.

To look at what the image holds: `docker run --rm -it --network none --read-only dream-folding-bench-session:1.0.0
/bin/bash` (as root and without the sandbox: a session sees far less of it).

## Checking the images

`docker/check_image.sh` checks both without any model; `--session` or `--benchmark` checks one.

In the benchmark's image it runs the benchmark: the doctor; the whole pipeline with the baseline agent (sandbox,
trace, scoring); inside a session's sandbox the Python packages, the evaluators geometry and physics, the viewer
(which must draw, and must be a file to read and no program, as in the published runs); each of the three agent
programs started inside a session's sandbox, printing its version; that `/opt/dfb/tools` and
`/opt/dfb/descriptions` hold the repository's files of the same image; and that the image's docker client answers.
With `--open-book casp16` also: a session reads this machine's PDB view and every file of the sequence databases and
searches them once with hhblits and mmseqs. It needs the reference structures of casp16.

For the session image it starts a container the way the examiner starts a session's (through
`dfbench/container.py`: no network, a root file system that cannot be written, no capability, not root, the image's
`init.py` as first process), with the evaluator programs of this checkout mounted as a run's are, and looks:

* at the image: no entry point, command or account of its own; built from this code's version; which agents'
  programs it says it holds; the lower layers of the benchmark's image;
* at the container: it is what a session's must be; the tools and the agent descriptions are there, and are this
  checkout's files to the byte;
* inside a session's sandbox, which is the image's own `llsandbox.py`: the session's Python and its packages, the
  viewer (and that it is a file to read and no program), `time_left`, the evaluators geometry and physics, hhblits and
  mmseqs; that the sandbox refuses there what no
  session may do (the descriptions and the directory of the agent programs among it); and each of the three agent
  programs, printing the version its description was tested with;
* at every further agent program the image was built with: it lies where the image's record says, and it starts in a
  session's container of its own, as the doctor asks it, with the version its description was written for; and
  `/opt/dfb/agents/extra` holds no program of another agent;
* for anything of the examiner. By content: no file of the checkout is in the image under any name (the tools, the
  descriptions and the list of the Python packages apart), and none of the reference structures of its datasets when
  they are on the machine. By name: no `set.json`, no reference structure, no scorer (`TMscore`, `score.py`), nothing
  of `dfbench`, no `agent.json` outside the descriptions, no credentials file, no docker client.

It needs no data and no reference structures, and takes some fifteen seconds.

With both images it last checks the two together: an examiner inside the benchmark's image makes a run whose session
is a container of the session image beside it (`./dfb --docker run --isolation container`, the baseline agent, both
evaluators), through this machine's Docker socket. That shows the image's docker client at work, and that a session's
container gets the baseline's program from the session image's copy of the descriptions.

`docker/versions.sh` prints what an image holds; `docker/versions.txt` is its output for the benchmark's image of this
version of the repository, built without `--agents`, and after it where the session image answers differently (it has
no scorer and no docker client). The record leaves out what is the repository's own: the commit, the checksums of the
session tools, and the files of the agent descriptions. The benchmark's image was
compared, file by file, with the image the published results were made with: the session's Python, OpenMM, the search
tools, the TMscore program and the three agent programs with Node.js are identical; five packages of the Ubuntu system
carry later security patches (`VERSIONS.md`, "This image and the image of the published results"). The session image
holds the same files: compared with the list of files of the benchmark's image, it lacks the repository, the docker
client and the places where `dfb --docker` mounts things, and nothing else. Since that comparison the images gained
the agent descriptions and the benchmark's image the docker client; the seven layers below them are the same layers.

**No neural-network library.** `./dfb doctor` asks the session's Python for torch, tensorflow, jax and others;
`versions.sh` asks the system's Python and the evaluators' directory too, and looks through the whole image for files
of a network's weights or runtime by name (`*.onnx`, `*.pt`, `*.safetensors`, `*.gguf`, `libtorch*`, ...): none, in
either image. The image was also searched once by hand, every file name and the inside of the agent programs: what
bears such a name is code that writes text for those libraries (sympy's code printers, scipy's array interface), not
the libraries; the agent programs contain no runtime for networks (the names occur in their lists of file types);
Codex CLI ships a helper for voice input with audio libraries, which a session never starts.

## Running

`./dfb --docker COMMAND ...` is `./dfb COMMAND ...` in a container. The image is `dream-folding-bench:<version>`
(`DFB_IMAGE` names another), the docker command `docker` (`DFB_DOCKER`, in the environment or the machine file, for
example `sudo -n docker`).
`./dfb docker-command -- COMMAND ...` prints the `docker run` line instead of starting it, to adapt for a scheduler.

| on this machine (found from its settings: `./dfb doctor`) | in the container | |
|---|---|---|
| the runs directory (`RUNS`, or `-o DIR`) | `/runs` | written to |
| the dated PDB views (`PDB_VIEWS`) | `/data/pdb_views` | read-only |
| each sequence database (`SEQDB_...`) | `/data/seqdb/<name>` | read-only |
| `datasets/<name>/references` of this checkout | the same place in the image | read-only; no session can read them |
| Google application-default credentials | `/creds/adc.json` | read-only; the gateway in the container uses them, sessions cannot read `/creds` |
| the Codex login (`~/.codex`) | `/creds/codex` | read-only, likewise |
| keys of providers (`ANTHROPIC_API_KEY` ...) and the settings of a run in the environment (`SESSION_CORES`, `START_GAP`, `GOOGLE_CLOUD_PROJECT` ...) | environment variables | passed by name: no value of the environment stands on a command line |
| the settings of this machine's `machine.json` that are no places: `SESSION_CORES`, `SESSION_CORES_FROM`, `START_GAP`, `FILE_LIMIT`, `TURNS`, `ISOLATION`, `SESSION_MEMORY_GB`, and its `providers` | environment variables | passed by value (the container cannot see the file); the environment goes before the file |
| PyRosetta (`PYROSETTA_SITE`) | `/opt/dfb/evaluators/pyrosetta` | read-only, only if it is there |
| a job file, an agent description of your own, run directories named on the command line | under their own paths | read-only; what the command writes (`--out`, `--state`): writable |
| a file of providers of your own (`DFB_PROVIDERS`), directories of agent descriptions and of agent programs of your own (`DFB_AGENTS_PATH`, `DFB_AGENT_PROGRAMS`; `agents/README.md`) | under their own full paths | read-only; the three settings reach the container with those full paths, also where they were given relative to the directory of the command |

* The container runs as you (`--user`): the files in the runs directory belong to you, and **the data must be readable
  by you** (`scripts/data/check_data.py`; four files of the BFD unpack readable by their owner only).
* `--network host`: a session reaches its model through a gateway on a local port, which runs in the container too;
  the session itself can connect to that port and to nothing else, so it has no internet access.
* No further privilege: Docker's default settings (seccomp profile, capabilities) are enough for the sandbox.
* The places of the container are the image's own (`docker/machine.docker.json`); of this machine's `machine.json`
  the places of the data, runs and credentials are used for what is mounted, and the settings of the table above are
  passed on. A setting in the environment goes before the file: `SESSION_CORES=24 ./dfb --docker run ...`.

The session image is not run by hand: under `--isolation container` the examiner starts and removes its containers
(`docs/isolation.md`). The image named `dream-folding-bench-session:<version>` must be on the machine that runs the
sessions (`DFB_SESSION_IMAGE` names another); `./dfb doctor` says whether it is.

**Both at once: `./dfb --docker run ... --isolation container`.** The examiner then runs in a container of the
benchmark's image and starts every session in a container of the session image beside it, not inside it. For that, and
only for a `run` or `doctor` with container isolation, the benchmark's container is given this machine's Docker socket
and the group the socket belongs to, and asks through the image's own docker client (`DFB_DOCKER=docker` inside,
whatever the command is called on the machine). Whoever holds that socket rules the machine: `dfbench/docker.py` says
what that means, and that no session's container is ever given it. The directories of a session lie in the runs
directory, which is the machine's; what the examiner cannot hand over from its own container, the tools of a session
and the description of its agent, the session image holds itself.

One way for one command: `./dfb --docker run -c FILE` with a job file whose runs are isolated in both ways is refused.
The sessions of its sandbox runs would run inside the benchmark's container, which for the other runs holds the
socket. Start two commands, each with a job file whose runs are isolated one way (`--only` does not change what is
refused: the file is read as it stands), or run the examiner on the machine itself, without `--docker`.

To take the images to machines without a registry: `docker save dream-folding-bench:1.0.0 dream-folding-bench-session:1.0.0
| gzip > dfb.tar.gz`, and there `gunzip -c dfb.tar.gz | docker load`.

## Without Docker

The same pieces on the machine itself, in the same layout under one directory (`DFB_HOME`, default `/opt/dfb`); then
nothing needs to be set. Each step is a step of the Dockerfile, which is the reference. From the top of the checkout:

```
export DFB_HOME=/opt/dfb                    # any directory you can write (not /opt/dfb: also name it in machine.json or the environment)
repo=$PWD; mkdir -p $DFB_HOME/search $DFB_HOME/agents/node $DFB_HOME/get && cd $DFB_HOME/get

# the Python of the sessions (the published results: Python 3.12.3) and the physics evaluator's library
python3 -m venv $DFB_HOME/session-python    # needs Python's venv module with pip: on Debian and Ubuntu the package python3-venv
$DFB_HOME/session-python/bin/pip install -r $repo/docker/requirements-session.txt
$DFB_HOME/session-python/bin/pip install --no-deps --target $DFB_HOME/evaluators/openmm openmm==8.6.1

# the search tools: nine programs and three data files of HH-suite 3.3.0, and mmseqs, side by side
curl -fsSLO https://github.com/soedinglab/hh-suite/releases/download/v3.3.0/hhsuite-3.3.0-AVX2-Linux.tar.gz
curl -fsSLO https://mmseqs.com/archive/ab57c0b9cd8893f1063e391c94cc845a3179bab1/mmseqs-linux-avx2.tar.gz
echo "dade5d207820e3c96ddd29b6cbd3b3d525326315a8733c7ae27154bde2dbb065  hhsuite-3.3.0-AVX2-Linux.tar.gz" | sha256sum -c -
echo "f085b64d1cf72e9c559c1cbd45741665d9af1262a2a5b05e2d9d51a034667054  mmseqs-linux-avx2.tar.gz" | sha256sum -c -
mkdir hh && tar xzf hhsuite-3.3.0-AVX2-Linux.tar.gz -C hh && tar xzf mmseqs-linux-avx2.tar.gz
(cd hh/bin && cp hhblits hhsearch hhalign hhmake hhfilter hhconsensus cstranslate ffindex_build ffindex_from_fasta $DFB_HOME/search/)
cp hh/data/context_data.crf hh/data/context_data.lib hh/data/cs219.lib mmseqs/bin/mmseqs $DFB_HOME/search/

# the agent programs you want: Claude Code (one file), Node.js with Gemini CLI and Codex CLI
curl -fsSL https://registry.npmjs.org/@anthropic-ai/claude-code-linux-x64/-/claude-code-linux-x64-2.1.330.tgz | tar xz package/claude
install -m 755 package/claude $DFB_HOME/agents/claude
curl -fsSL https://nodejs.org/dist/v26.13.1/node-v26.13.1-linux-x64.tar.xz | tar xJ -C $DFB_HOME/agents/node --strip-components=1
PATH=$DFB_HOME/agents/node/bin:$PATH npm install -g @google/gemini-cli@0.71.1 @openai/codex@0.172.0

cd $repo && rm -rf $DFB_HOME/get
dfbench/scoring/build.sh                    # the TMscore program (needs g++)
./dfb doctor --setting closed-book          # says what is still missing; `cp machine.example.json machine.json` for what differs here
```

The machine needs Linux 6.12 or newer with Landlock on x86-64, and `/usr/bin/python3` (the sandbox starts with it).
`$DFB_HOME/tools` is not made: outside a container a session is started with the repository's own files.
These steps were carried out on a clean directory and the result run without the image: the doctor, the baseline
pipeline with both evaluators, and each agent program started inside a session. A machine set up this way is not bit
for bit the image: its system libraries are its own. Results that are to stand beside the published ones are best
made in the image.
