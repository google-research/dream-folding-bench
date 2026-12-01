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
# Dream-Folding-Bench in two images, built from this one file:
#
#   dream-folding-bench-session:<version>   the stage `session`: what a session can use (its Python, the search tools, the agent
#                                           programs, the evaluators' libraries, the sandbox program, the viewer) and nothing of
#                                           the examiner: no dataset, no reference structure, no scorer, and of the repository
#                                           only those tools and the agent descriptions. The image of a session's container
#                                           under `--isolation container` (docs/isolation.md).
#   dream-folding-bench:<version>           the session image plus the repository and a docker client: the examiner's side as well.
#                                           The whole benchmark in one container (`./dfb --docker ...`); its sessions are isolated
#                                           inside it by the benchmark's own sandbox (Landlock + seccomp), as outside a container,
#                                           or each in a container of the first image beside it (`--isolation container`).
#
#   docker/build.sh                      builds and tags both                                 (docker/README.md)
#   docker/build.sh --agents NAME,...    ... with further agent programs in them (agents/<name>/install.sh)
#   docker/check_image.sh                checks both
#   ./dfb --docker doctor                the benchmark inside the second, with this machine's data, runs and credentials mounted
#
# Everything comes from public sources, named here by version and checksum; nothing is taken from the machine that
# builds. Not in either image: the data (docs/data.md), the reference structures (datasets/<name>/README.md), runs,
# credentials, PyRosetta (its own licence): they are mounted (dfbench/docker.py, dfbench/container.py).
# Every version below is a build argument:      docker/build.sh --build-arg CODEX_VERSION=...
# The defaults are what the published results were obtained with (VERSIONS.md); docker/versions.txt records what the
# images built from them hold.
#
# Written for Docker's classic builder and for BuildKit alike (built so far with the classic one). Build with
# docker/build.sh: it sends only the repository's own files to the builder, tells the build the version and the commit
# of the code, names the stage `session` as an image of its own and holds the two images to each other. A plain
# `docker build -f docker/Dockerfile .` is not a way to the benchmark's images, and has not been tried: it sends what
# .dockerignore does not name, and builds one image that does not say which version of the code it was built from
# (DFB_VERSION below), which the examiner asks a session's image before it starts a container of it.

ARG BASE=ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b
# Agent programs besides the three of the published results, by the names of their descriptions with commas between them
# (docker/build.sh --agents opencode,antigravity). Empty: the images of the published results, which hold those three.
ARG DFB_AGENTS=

# ---- the search tools: the static builds their authors publish; the files of the published results, by checksum
FROM ${BASE} AS fetch
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl xz-utils libatomic1 && rm -rf /var/lib/apt/lists/*
# A file put into docker/context/ under the name used below (hhsuite.tar.gz, mmseqs.tar.gz, node.tar.xz, docker.tgz, and what
# an agent's install step names) is taken instead of the download: for a server that is gone, or a builder without access
# to it. It must have the same checksum.
# (The directory need not exist: the pattern then matches nothing, and only the first file is copied, which is there in any
# case. That file is one that seldom changes: whenever what is copied here changes, the builder makes every download and
# every agent program below again. It was the image's machine file, which gets a line with every agent program.)
COPY docker/requirements-session.txt docker/contex[t] /dl/
# HH-suite 3.3.0, static AVX2 build (GitHub release v3.3.0). Of the archive only the nine programs and three data files
# the sessions of the published results had, side by side in one directory (a session's HHLIB names that directory).
ARG HHSUITE_URL=https://github.com/soedinglab/hh-suite/releases/download/v3.3.0/hhsuite-3.3.0-AVX2-Linux.tar.gz
ARG HHSUITE_SHA256=dade5d207820e3c96ddd29b6cbd3b3d525326315a8733c7ae27154bde2dbb065
RUN cd /dl && { [ -f hhsuite.tar.gz ] || curl -fsSL --retry 3 --connect-timeout 30 --max-time 1800 -o hhsuite.tar.gz "$HHSUITE_URL"; } \
    && echo "$HHSUITE_SHA256  hhsuite.tar.gz" | sha256sum -c - \
    && mkdir -p hhsuite /out/search && tar xzf hhsuite.tar.gz -C hhsuite --no-same-owner \
    && for p in hhblits hhsearch hhalign hhmake hhfilter hhconsensus cstranslate ffindex_build ffindex_from_fasta; do install -m 755 hhsuite/bin/$p /out/search/$p || exit 1; done \
    && for f in context_data.crf context_data.lib cs219.lib; do install -m 644 hhsuite/data/$f /out/search/$f || exit 1; done \
    && rm -rf hhsuite hhsuite.tar.gz
# MMseqs2 at one commit, static AVX2 build (the authors' archive of the build of every commit).
ARG MMSEQS_COMMIT=ab57c0b9cd8893f1063e391c94cc845a3179bab1
ARG MMSEQS_URL=
ARG MMSEQS_SHA256=f085b64d1cf72e9c559c1cbd45741665d9af1262a2a5b05e2d9d51a034667054
RUN cd /dl && { [ -f mmseqs.tar.gz ] || curl -fsSL --retry 3 --connect-timeout 30 --max-time 1800 -o mmseqs.tar.gz "${MMSEQS_URL:-https://mmseqs.com/archive/${MMSEQS_COMMIT}/mmseqs-linux-avx2.tar.gz}"; } \
    && echo "$MMSEQS_SHA256  mmseqs.tar.gz" | sha256sum -c - \
    && mkdir -p mmseqs && tar xzf mmseqs.tar.gz -C mmseqs --no-same-owner \
    && install -m 755 mmseqs/mmseqs/bin/mmseqs /out/search/mmseqs \
    && rm -rf mmseqs mmseqs.tar.gz \
    && /out/search/hhblits -h | head -1 && /out/search/mmseqs version

# ---- the agent programs of the published results, from their public packages. One that cannot be installed does not stop
#      the others: it is named in /opt/dfb/agents/NOT_INSTALLED, and the build says so at its end.
FROM fetch AS agents
RUN mkdir -p /opt/dfb/agents
# Claude Code: the program itself is one file, in the npm package of its platform. Put where the published image had it
# (alone, outside the Node.js installation: a Claude Code session can then run no `node`, as in the published runs).
ARG CLAUDE_CODE_VERSION=2.1.330
# The checksum of that file (sha256). Another version: give its checksum too, or an empty one (then only the transport is checked).
ARG CLAUDE_CODE_SHA256=f390eaa0814e6a1bff74cbb47acb74cb9c89d30ced809fe0af5af00c7bfe8ebb
RUN mkdir -p /tmp/claude && cd /tmp/claude \
    && curl -fsSL --retry 3 --connect-timeout 30 --max-time 1800 -o package.tgz "https://registry.npmjs.org/@anthropic-ai/claude-code-linux-x64/-/claude-code-linux-x64-${CLAUDE_CODE_VERSION}.tgz" \
    && tar xzf package.tgz --no-same-owner package/claude \
    && { [ -z "$CLAUDE_CODE_SHA256" ] || echo "$CLAUDE_CODE_SHA256  package/claude" | sha256sum -c -; } \
    && install -m 755 package/claude /opt/dfb/agents/claude && /opt/dfb/agents/claude --version \
    || { rm -f /opt/dfb/agents/claude; echo "claude-code: Claude Code ${CLAUDE_CODE_VERSION} (npm @anthropic-ai/claude-code-linux-x64) could not be installed" >> /opt/dfb/agents/NOT_INSTALLED; }; \
    rm -rf /tmp/claude
# Node.js for the two programs that need it: the official binaries, whole, as in the published image.
ARG NODE_VERSION=26.13.1
ARG NODE_SHA256=5c063e46bab0fbc1c17cc445d7ff129cbdcd0471be6ed83b6ab864f8143bc864
RUN mkdir -p /opt/dfb/agents/node && cd /dl \
    && { [ -f node.tar.xz ] || curl -fsSL --retry 3 --connect-timeout 30 --max-time 1800 -o node.tar.xz "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-x64.tar.xz"; } \
    && echo "$NODE_SHA256  node.tar.xz" | sha256sum -c - \
    && tar xJf node.tar.xz -C /opt/dfb/agents/node --strip-components=1 --no-same-owner && /opt/dfb/agents/node/bin/node --version \
    || { rm -rf /opt/dfb/agents/node; echo "Node.js ${NODE_VERSION} could not be installed: neither Gemini CLI nor Codex CLI is in this image" >> /opt/dfb/agents/NOT_INSTALLED; }; \
    rm -f /dl/node.tar.xz
ENV PATH=/opt/dfb/agents/node/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    npm_config_update_notifier=false npm_config_fund=false npm_config_audit=false npm_config_cache=/tmp/npm-cache
# No compiler in this stage, on purpose: the optional native parts of a package are then its prebuilt ones or none, as
# in the published image, and do not depend on what the builder happens to have.
ARG GEMINI_CLI_VERSION=0.71.1
RUN npm install -g "@google/gemini-cli@${GEMINI_CLI_VERSION}" && gemini --version \
    || { npm uninstall -g @google/gemini-cli >/dev/null 2>&1; echo "gemini-cli: Gemini CLI ${GEMINI_CLI_VERSION} (npm @google/gemini-cli) could not be installed" >> /opt/dfb/agents/NOT_INSTALLED; }; \
    rm -rf /tmp/npm-cache
ARG CODEX_VERSION=0.172.0
RUN npm install -g "@openai/codex@${CODEX_VERSION}" && codex --version \
    || { npm uninstall -g @openai/codex >/dev/null 2>&1; echo "codex: Codex CLI ${CODEX_VERSION} (npm @openai/codex) could not be installed" >> /opt/dfb/agents/NOT_INSTALLED; }; \
    rm -rf /tmp/npm-cache

# ---- further agent programs (DFB_AGENTS; docker/README.md, "How an agent program gets into the image"). A description
#      that brings its program into the image has an install step beside it, agents/<name>/install.sh. The steps alone are
#      taken out of the descriptions here, each under its agent's name, so that a change to anything else of a description
#      does not run the installs again.
FROM ${BASE} AS installers
COPY agents/ /agents/
RUN mkdir /install && for d in /agents/*/; do if [ -f "${d}install.sh" ]; then cp "${d}install.sh" "/install/$(basename "$d").sh" || exit 1; fi; done
# The install steps of the agents that DFB_AGENTS names, one after the other, in a stage that no image is made of: with
# the network, as root, on the base system with curl, tar, xz, and the Node.js and npm of the stage above. A step
# installs below /opt/dfb/agents/extra/<name>/ and names its program in the line `PROGRAM=/opt/dfb/agents/extra/<name>/...`
# (docker/build.sh holds the image's record, docker/machine.docker.json, to that line). Only that directory is taken into
# an image, whatever else a step wrote. A step that fails stops the build: the program was asked for by name.
FROM agents AS extra
COPY --from=installers /install /install
ARG DFB_AGENTS
RUN mkdir -p /opt/dfb/agents/extra && cd /tmp \
    && for name in $(echo "$DFB_AGENTS" | tr ',' ' '); do \
         step="/install/$name.sh"; home="/opt/dfb/agents/extra/$name"; \
         [ -f "$step" ] || { echo "docker/Dockerfile: the agent $name has no install step (agents/$name/install.sh)" >&2; exit 1; }; \
         program="$(sed -n 's/^PROGRAM=\([^ #]*\).*$/\1/p' "$step" | head -n 1)"; \
         case "$program" in "$home"/?*) ;; *) echo "docker/Dockerfile: agents/$name/install.sh must name its program in a line PROGRAM=$home/...," \
                                                   "not \"$program\"" >&2; exit 1;; esac; \
         echo "==== the agent program of $name (agents/$name/install.sh)"; \
         mkdir -p "$home" "/tmp/home-$name" && HOME="/tmp/home-$name" sh "$step" \
           || { echo "docker/Dockerfile: agents/$name/install.sh failed: the program of $name is not installed, and no image is built without it" >&2; exit 1; }; \
         [ -f "$program" ] && [ -x "$program" ] || { echo "docker/Dockerfile: agents/$name/install.sh left no program at $program" >&2; exit 1; }; \
       done \
    && [ "$(ls /opt/dfb/agents/extra | sort | tr '\n' ',')" = "$(echo "$DFB_AGENTS" | tr ',' '\n' | sed '/^$/d' | sort | tr '\n' ',')" ] \
    || { echo "docker/Dockerfile: /opt/dfb/agents/extra holds [$(ls /opt/dfb/agents/extra | tr '\n' ' ')] after the install steps of [$DFB_AGENTS]:" \
              "a step writes into its own directory only" >&2; exit 1; }; \
    chmod -R a+rX,go-w /opt/dfb/agents/extra

# ---- the docker client, for the examiner's side only (no stage of the session image takes anything from here): the
#      static build of download.docker.com, of which the one program `docker` is used. An examiner inside the benchmark's
#      image asks the machine's Docker with it for the containers of its sessions (`./dfb --docker run --isolation container`).
FROM fetch AS client
ARG DOCKER_CLIENT_VERSION=29.1.3
ARG DOCKER_CLIENT_SHA256=c019c608ba2bb009dd673f3230e4d743f36a78d36166c6c2444c05d0aa9ff0d9
RUN cd /dl && { [ -f docker.tgz ] || curl -fsSL --retry 3 --connect-timeout 30 --max-time 1800 -o docker.tgz \
                  "https://download.docker.com/linux/static/stable/x86_64/docker-${DOCKER_CLIENT_VERSION}.tgz"; } \
    && echo "$DOCKER_CLIENT_SHA256  docker.tgz" | sha256sum -c - \
    && tar xzf docker.tgz --no-same-owner docker/docker && install -D -m 755 docker/docker /out/docker \
    && rm -rf docker docker.tgz && /out/docker --version

# ---- what a session's container holds of the repository, and nothing else of it (docker/test_docker_files.py holds this
#      list), with the modes the repository has in the benchmark's image:
#      tools          the sandbox program, the first process of the container and its relay to the model's gateway, the
#                     session's own commands, the viewer. The viewer is a file to read and not a program to run, here
#                     as in the repository: so the sessions of the published runs met it (`python3 view/view.py ...`)
#      descriptions   the agent descriptions (the directory agents/): a description's own files (a program that lies beside
#                     it, as the baseline's does) reach a session's container from here where the examiner runs in a
#                     container itself and Docker cannot mount its files. No session can read the directory.
FROM ${BASE} AS tools
COPY dfbench/sandbox/llsandbox.py dfbench/sandbox/init.py dfbench/sandbox/relay.py /out/tools/
COPY dfbench/session_tools/ /out/tools/session_tools/
COPY dfbench/viewer/ /out/tools/view/
COPY agents/ /out/descriptions/
RUN find /out -name __pycache__ -prune -exec rm -rf {} + && find /out -name '*.pyc' -delete \
    && chmod -R a+rX,go-w /out && chmod 755 /out/tools/session_tools/* /out/descriptions/baseline-extended/extended.py

# ---- the system of both images, up to the agent programs of the published results. This stage takes one thing from the
#      repository, the list of its Python's packages; its layers are the same whatever else the images hold.
FROM ${BASE} AS system
ARG DEBIAN_FRONTEND=noninteractive
# what a session's shell has besides the base system: Python 3.12, git, the usual text and archive tools (libatomic1: Node.js needs it)
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip ca-certificates git gawk less file bc procps unzip bzip2 xz-utils time libatomic1 \
    && rm -rf /var/lib/apt/lists/*

# the Python of the sessions and of the examiner's side (pinned; no neural-network library)
COPY docker/requirements-session.txt /opt/dfb/requirements-session.txt
RUN python3 -m venv /opt/dfb/session-python \
    && /opt/dfb/session-python/bin/pip install --no-cache-dir -r /opt/dfb/requirements-session.txt

# the physics evaluator's library, apart from the sessions' Python: only sessions of runs with that evaluator can read it
ARG OPENMM_VERSION=8.6.1
RUN /opt/dfb/session-python/bin/pip install --no-cache-dir --no-deps --target /opt/dfb/evaluators/openmm "openmm==${OPENMM_VERSION}"

COPY --from=fetch /out/search /opt/dfb/search
COPY --from=agents /opt/dfb/agents /opt/dfb/agents

# ... and the same with the further agent programs in a layer of their own above it: used only when DFB_AGENTS names any
FROM system AS system-extra
COPY --from=extra /opt/dfb/agents/extra /opt/dfb/agents/extra

# ---- the session image: what a session's container holds. Built on `system` (no agent is named: nothing lies between
#      the programs of the published results and the tools) or on `system-extra`. Of the repository it takes the tools
#      and the descriptions above, in one layer, and nothing from the stages `repository`, `tmscore` and `client`: a
#      session's container has nothing else of the examiner in any layer (docker/test_docker_files.py reads this stage;
#      docker/check_image.sh compares the files of a built image with those of the checkout).
FROM system${DFB_AGENTS:+-extra} AS session
COPY --from=tools /out/ /opt/dfb/

# what was built: the version and the commit of the repository (docker/build.sh passes them), and the agents whose
# programs the images were built to hold (docker/check_image.sh starts each)
ARG DFB_VERSION=unknown
ARG DFB_COMMIT=unknown
ARG DFB_AGENTS
RUN printf 'version %s\ncommit %s\n' "$DFB_VERSION" "$DFB_COMMIT" > /opt/dfb/BUILD
LABEL org.opencontainers.image.title="dream-folding-bench-session" org.opencontainers.image.version="${DFB_VERSION}" org.opencontainers.image.revision="${DFB_COMMIT}" \
      dfb.agents="claude-code,gemini-cli,codex${DFB_AGENTS:+,}${DFB_AGENTS}"
# No entry point, no command, no working directory and no environment of its own: the examiner gives a session's
# container each of them (dfbench/container.py). Its mount points (/work, /session, /data, /tools/evaluate, /run/dfb) are
# made by Docker when the container starts.
ENTRYPOINT []
CMD []

# ---- the scorer, for the examiner's side only (no stage of the session image takes anything from here): the TMscore
#      program of Zhang and Skolnick, from the source in the repository (flags as dfbench/scoring/build.sh)
FROM ${BASE} AS tmscore
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
COPY dfbench/scoring/tmscore/TMscore.cpp /build/TMscore.cpp
RUN g++ -static -O3 -ffast-math -o /build/TMscore /build/TMscore.cpp -lm

# ---- the repository as the benchmark's image holds it: without runs, without the reference structures (examiner-side files:
#      mounted), without this machine's settings and its list of nodes, without what the build scripts of a dataset
#      download and propose. Removed here, in a stage that is not part of the image, so that none of it is in any layer
#      of the image however the build was started. (The viewer keeps the mode it has in the repository: see `tools`.)
FROM ${BASE} AS repository
COPY . /repo
RUN cd /repo && rm -rf .git runs replays machine.json nodes.toml data docker/context .pytest_cache dfbench/scoring/bin \
    && for d in datasets/*/; do rm -rf "${d}references" "${d}exclude_proposed.txt" && mkdir "${d}references"; done \
    && find . -name __pycache__ -prune -exec rm -rf {} + && find . -name '*.pyc' -delete \
    && mkdir -p dfbench/scoring/bin && cp docker/machine.docker.json machine.json \
    && chmod -R a+rX,go-w . && chmod 755 dfb docker/*.sh docker/probe/tools/probe.py dfbench/session_tools/* agents/baseline-extended/extended.py
COPY --from=tmscore /build/TMscore /repo/dfbench/scoring/bin/TMscore

# ---- the benchmark's image: the session image, a docker client and the repository
FROM session
COPY --from=client /out/docker /usr/local/bin/docker
COPY --from=repository /repo /opt/dream-folding-bench

# Where runs, data and credentials are mounted (dfbench/docker.py). The container runs under the account that starts
# it (`--user`), which has no entry in the image: a home that anyone may write.
RUN mkdir -p /runs /data/pdb_views /data/seqdb /creds /opt/dfb/evaluators/pyrosetta /home/examiner && chmod 1777 /runs /home/examiner

LABEL org.opencontainers.image.title="dream-folding-bench"
ENV PYTHONDONTWRITEBYTECODE=1 HOME=/home/examiner DFB_HOME=/opt/dfb DFB_PYTHON=/opt/dfb/session-python/bin/python \
    PATH=/opt/dfb/session-python/bin:/usr/local/bin:/usr/bin:/bin
WORKDIR /opt/dream-folding-bench
# The last thing the build prints: the agent programs that are in the image, and those that are not. With a home and a
# temporary directory that are removed again: the programs write files there when they start (Codex CLI its helper
# programs, Node.js its cache), and such files in the image make Codex complain at every later start.
RUN mkdir -p /tmp/build && HOME=/tmp/build TMPDIR=/tmp/build docker/versions.sh --agents; rm -rf /tmp/build
ENTRYPOINT ["/opt/dream-folding-bench/dfb"]
CMD ["doctor"]
