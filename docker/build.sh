#!/bin/bash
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
# Build the benchmark's two images and tag them (the version is the one in dfbench/__init__.py):
#
#   dream-folding-bench-session:<version>    what a session's container holds and nothing of the examiner (`--isolation container`)
#   dream-folding-bench:<version>            the session image plus the repository: the whole benchmark (`./dfb --docker ...`)
#
#   docker/build.sh                                          the images of the published results (the defaults of docker/Dockerfile)
#   docker/build.sh --agents opencode,antigravity            ... with the programs of further agents in them: each named description
#                                                            brings its install step, agents/<name>/install.sh (docker/README.md,
#                                                            "How an agent program gets into the image")
#   docker/build.sh --tag 1.0.0-try                          another tag for both images (default: the version of the code)
#   docker/build.sh --no-cache                               everything again (also an agent program that could not be installed)
#   docker/build.sh --build-arg CODEX_VERSION=0.173.0        another version of something; any other option of `docker build` is passed on
#   docker/build.sh --record                                 afterwards write what the images hold to docker/versions.txt (for a release)
#   docker/build.sh --list-context                           print the files that would be sent to the builder; build nothing
#
#   DFB_DOCKER           the docker command (default: docker), for example DFB_DOCKER="sudo -n docker"
#   DFB_IMAGE            another name for the benchmark's image (default: dream-folding-bench:<tag>)
#   DFB_SESSION_IMAGE    another name for the session image (default: dream-folding-bench-session:<tag>)
#
# Needs Docker, tar, python3 and the network: the Ubuntu archive, PyPI, the npm registry, github.com, mmseqs.com, nodejs.org,
# download.docker.com, and what the install steps of the agents named with --agents fetch.
# About seven minutes on a fast connection; the two images share their layers and take 3.2 GB together (0.8 GB compressed).
# docker/README.md says more.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

record=0 list=0 tag="" agents=""
args=() again=()                # the options of `docker build`: of the build, and of the second call that only names the stage `session`
skip=0 take=""
for a in "$@"; do
  if [ -n "$take" ]; then                                   # the value of an option of this script
    [ -n "$a" ] || { echo "docker/build.sh: --$take needs a value" >&2; exit 2; }
    printf -v "$take" '%s' "$a"; take=""; continue
  fi
  case "$a" in
    --record) record=1; continue;;
    --list-context) list=1; continue;;
    -t|--tag) take=tag; continue;;
    --tag=*) tag="${a#--tag=}"; continue;;
    --agents) take=agents; continue;;
    --agents=*) agents="${a#--agents=}"; continue;;
    --target|--target=*) echo "docker/build.sh builds both images itself, the session image from the stage \`session\` of the same build: it takes no --target" \
                              "(docker/README.md, \"Building\")" >&2; exit 2;;
  esac
  args+=("$a")
  # Not for the second call: it takes every layer from what the first has just built (--no-cache, --pull, --cache-from).
  if [ "$skip" = 1 ]; then skip=0; continue; fi
  case "$a" in
    --no-cache|--pull|--pull=*|--cache-from=*|-q|--quiet) ;;
    --iidfile|--cache-from) skip=1;;
    *) again+=("$a");;
  esac
done
[ -z "$take" ] || { echo "docker/build.sh: --$take needs a value" >&2; exit 2; }
version="$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' dfbench/__init__.py)"
[ -n "$version" ] || { echo "docker/build.sh: no __version__ in dfbench/__init__.py" >&2; exit 1; }
tag="${tag:-$version}"
case "$tag" in
  */*|*:*) echo "docker/build.sh: --tag takes the tag alone, for both images (dream-folding-bench:TAG and dream-folding-bench-session:TAG)," \
                "not \"$tag\"; whole names: DFB_IMAGE and DFB_SESSION_IMAGE" >&2; exit 2;;
esac
image="${DFB_IMAGE:-dream-folding-bench:$tag}"
session="${DFB_SESSION_IMAGE:-dream-folding-bench-session:$tag}"
read -r -a docker <<< "${DFB_DOCKER:-docker}"
commit="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
[ -z "$(git status --porcelain 2>/dev/null | head -1)" ] || commit="$commit+changes"

# The build context is made here and not left to `docker build .`: only the repository's own files go to the builder.
# Left out is what .gitignore leaves out of the repository: runs (they can be hundreds of gigabytes), the reference
# structures (examiner-side files; an image must not carry them), this machine's settings and its list of nodes, what
# the build scripts of a dataset download and propose, built and cached files. (.dockerignore names the same things,
# for whoever builds without this script.) docker/context/ stays in: files put there replace downloads of the build
# (docker/Dockerfile).
context() {
  tar -c --owner=0 --group=0 --numeric-owner --mode='a+rX,go-w' \
      --exclude=./.git --exclude=./runs --exclude=./replays --exclude=./machine.json --exclude=./nodes.toml --exclude=./data \
      --exclude='./datasets/*/references' --exclude='./datasets/*/exclude_proposed.txt' --exclude=./dfbench/scoring/bin \
      --exclude=__pycache__ --exclude='*.pyc' --exclude=.pytest_cache .
}

if [ "$list" = 1 ]; then context | tar -t | LC_ALL=C sort; exit 0; fi

# The further agent programs (--agents): each named description must bring its install step, and the step and the image's
# record must name one place for the program. The record (docker/machine.docker.json, HARNESS_<NAME>) is what the examiner
# reads when it starts the program in a session's container, so the two are held equal here, before anything is built.
# -> the names, with commas between them, as the Dockerfile's argument DFB_AGENTS takes them.
agents="$(python3 - "$agents" <<'EOF'
import json
import os
import re
import sys

names = [n for n in re.split(r"[,\s]+", sys.argv[1]) if n]
published = ("claude-code", "gemini-cli", "codex")
with open("docker/machine.docker.json") as f:
    record = json.load(f)
bad = []
for n in names:
    key = "HARNESS_" + n.upper().replace("-", "_")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", n):
        bad.append(f"{n!r} is not the name of a description (a directory of agents/)")
    elif names.count(n) > 1:
        bad.append(f"{n} is named twice")
    elif n in published:
        bad.append(f"{n} is one of the three agents whose programs are in every image: it is not named with --agents")
    elif not os.path.isfile(f"agents/{n}/agent.json"):
        bad.append(f"there is no description agents/{n}/agent.json")
    elif not os.path.isfile(f"agents/{n}/install.sh"):
        bad.append(f"agents/{n}/ has no install step: write agents/{n}/install.sh, which installs the program below /opt/dfb/agents/extra/{n}/ "
                   f"and names it in a line PROGRAM=/opt/dfb/agents/extra/{n}/... (docker/README.md says how; agents/opencode/install.sh is an example)")
    else:
        with open(f"agents/{n}/install.sh") as f:
            text = f.read()
        m = re.search(r"^PROGRAM=([^\s#]*)", text, re.M)
        program = m.group(1) if m else ""
        if not re.fullmatch(rf"/opt/dfb/agents/extra/{re.escape(n)}/[A-Za-z0-9_./+-]+", program) or ".." in program:
            bad.append(f"agents/{n}/install.sh must say where it puts the program, in a line of its own: PROGRAM=/opt/dfb/agents/extra/{n}/... (it says: {program or 'nothing'})")
        elif record.get(key) != program:
            bad.append(f"docker/machine.docker.json, the record of what the images hold, " + (f"names {record[key]} for {n}" if record.get(key) else f"names no program for {n}")
                       + f"; agents/{n}/install.sh puts it at {program}. Write this line into the record:    \"{key}\": \"{program}\",")
        else:
            try:
                with open(f"agents/{n}/agent.json") as f:
                    tested = json.load(f).get("version")
            except (OSError, ValueError):
                tested = None
            installs = re.search(r"^VERSION=([^\s#]+)", text, re.M)
            if tested and installs and tested != installs.group(1):
                print(f"NOTE: the image will hold {n} {installs.group(1)}; agents/{n}/agent.json was tested with {tested}", file=sys.stderr)
if bad:
    sys.exit("docker/build.sh --agents: " + "\n                         ".join(bad))
print(",".join(names))
EOF
)" || exit 2
if [ -n "$agents" ]; then
  [ "$record" = 0 ] || { echo "docker/build.sh: docker/versions.txt records the images of the published results, which hold no further agent program:" \
                              "--record without --agents" >&2; exit 2; }
  args+=(--build-arg "DFB_AGENTS=$agents"); again+=(--build-arg "DFB_AGENTS=$agents")
fi

# The version each agent's description was tested with (agents/<name>/agent.json) and the version the image installs
# (the default of its build argument, or the one given here) are kept equal by hand: said when they are not.
python3 -c '
import json, re, sys
text = open("docker/Dockerfile").read()
given = dict(a.split("=", 1) for a in sys.argv[1:] if re.fullmatch(r"[A-Z_]+_VERSION=.*", a))
for agent, arg in (("claude-code", "CLAUDE_CODE_VERSION"), ("gemini-cli", "GEMINI_CLI_VERSION"), ("codex", "CODEX_VERSION")):
    try:
        tested = json.load(open("agents/%s/agent.json" % agent)).get("version")
    except (OSError, ValueError):
        continue
    m = re.search(r"^ARG %s=(\S+)" % arg, text, re.M)
    installs = given.get(arg, m.group(1) if m else None)
    if tested and installs and tested != installs:
        print("NOTE: the image will hold %s %s; agents/%s/agent.json was tested with %s" % (agent, installs, agent, tested))
' ${args[@]+"${args[@]}"} || true

# Both calls of the builder get the same files: the context is written once. (Made twice, a file that changed in between
# would give the session image another tool than the benchmark's image has.)
tmp="$(mktemp -d "${TMPDIR:-/tmp}/dfb_build.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
context > "$tmp/context.tar" || {
  echo "docker/build.sh: the files of this checkout could not be gathered for the builder (tar says why, above; a file that is written while it is" \
       "read, for one). Nothing was built: start again when nothing writes into the checkout." >&2
  exit 1
}

echo "building $image and $session from $(pwd) (commit $commit)${agents:+, with the agent programs of $agents,} with: ${docker[*]} build ${args[*]:-}"
start=$(date +%s)
# (--force-rm: a step that fails leaves no stopped container behind. The classic builder keeps the container of a failed
# step otherwise, and the install step of an agent named with --agents stops the build when it fails.)
"${docker[@]}" build --force-rm -f docker/Dockerfile -t "$image" --build-arg DFB_VERSION="$version" --build-arg DFB_COMMIT="$commit" ${args[@]+"${args[@]}"} - < "$tmp/context.tar"
# The stage `session` of that build under its own name. Every step of it has just been built, so the builder takes it
# from its cache: nothing is built a second time, and the two images share their layers.
if ! "${docker[@]}" build -f docker/Dockerfile --target session -t "$session" --build-arg DFB_VERSION="$version" --build-arg DFB_COMMIT="$commit" \
     ${again[@]+"${again[@]}"} - < "$tmp/context.tar" > "$tmp/session.log" 2>&1; then
  tail -n 30 "$tmp/session.log" >&2
  echo "docker/build.sh: $image is built, but its stage \`session\` could not be named $session (above)" >&2
  exit 1
fi
seconds=$(( $(date +%s) - start ))
if ! shared="$("${docker[@]}" image inspect "$session" "$image" | python3 -c '
import json, sys
s, b = (x["RootFS"]["Layers"] for x in json.load(sys.stdin))
print("the first %d of the %d layers of the other" % (len(s), len(b)))
sys.exit(0 if len(b) > len(s) and b[:len(s)] == s else 1)')"; then
  echo "docker/build.sh: $session is NOT the lower part of $image: the builder made the stage \`session\` a second time instead of taking it" >&2
  echo "from its cache, so the two images may differ in what they share. Build again; if it stays so, build without options that turn the cache off." >&2
  exit 1
fi

# What was built, beside the record of the released images. A difference is not an error: the packages of the Ubuntu
# archive are not pinned and move on; build arguments change versions on purpose; --agents adds programs. It is shown so
# that nobody takes different images for the same ones. Both images are asked with the same text (docker/versions.sh of
# this checkout, given to the shell of each); the record is what the benchmark's image answers, and after it where the
# session image answers differently.
timeout 900 "${docker[@]}" run --rm -i --network none --entrypoint /bin/bash "$image" -s < docker/versions.sh > "$tmp/benchmark.txt"
timeout 900 "${docker[@]}" run --rm -i --network none "$session" /bin/bash -s < docker/versions.sh > "$tmp/session.txt"
now="$tmp/now.txt"
python3 - "$tmp/benchmark.txt" "$tmp/session.txt" > "$now" <<'EOF'
import re
import sys

texts = [open(p).read() for p in sys.argv[1:3]]


def parts(text):
    """{name of a part: its lines without the heading}, in the order of the text."""
    out, name = {}, None
    for line in text.rstrip("\n").split("\n"):
        m = re.match(r"\[([a-z -]+)\]", line)
        if m:
            name = m.group(1)
            out[name] = []
        elif name:
            out[name].append(line)
    return {k: "\n".join(v).strip("\n") for k, v in out.items()}


benchmark, session = (parts(t) for t in texts)
print(texts[0].rstrip("\n"))
print()
print("[session image]  the image of a session's container, asked in the same way")
print("the same as above: " + (", ".join(k for k in session if benchmark.get(k) == session[k]) or "nothing"))
for k in session:
    if benchmark.get(k) != session[k]:
        print(f"different from above, {k}:")
        print("\n".join("  " + line for line in session[k].split("\n")))
for k in benchmark:
    if k not in session:
        print(f"not answered: {k}")
EOF
size() { "${docker[@]}" images --format '{{.Size}}' "$1" 2>/dev/null | head -1; }
# What the record keeps of that text: not the commit; of the session tools their names without the checksums; of the agent
# descriptions the place alone. These are the repository's own business: the files are its files at that commit
# (docker/check_image.sh compares the ones in an image with the checkout), and a record that held their checksums, or the
# list of the descriptions, would be out of date with every change to them.
recorded() { grep -v '^commit ' "$1" | sed -e '/^\[session tools\]/,/^$/ s/^[0-9a-f]\{64\}  //' -e '/^\[agent descriptions\]/,/^$/ { /^[0-9a-f]\{64\}  /d; }'; }
echo
sed -n '/^\[agent programs\]/,/^$/p' "$now"
echo "built in $seconds s:"
echo "  $image   $(size "$image") on disk"
echo "  $session   $(size "$session") on disk: $shared, so the two together take what the first takes"
echo "  the agents whose programs they were built to hold: $("${docker[@]}" image inspect --format '{{index .Config.Labels "dfb.agents"}}' "$session" 2>/dev/null | sed 's/,/, /g')"
if [ "$record" = 1 ]; then
  recorded "$now" > docker/versions.txt
  echo "docker/versions.txt now records these images"
elif [ -f docker/versions.txt ]; then
  if diff <(recorded docker/versions.txt) <(recorded "$now") > "$tmp/diff.txt"; then
    echo "they hold exactly what docker/versions.txt records"
  else
    echo "they differ from the record docker/versions.txt in $(grep -c '^[<>]' "$tmp/diff.txt") lines ('<' the record, '>' these images):"
    cat "$tmp/diff.txt"
  fi
fi
if grep -q 'NOT INSTALLED' "$now"; then
  echo "NOTE: an agent program is NOT INSTALLED in these images (see above). The other agents work; docker/build.sh --no-cache tries again."
fi
checks="docker/check_image.sh"
[ "$tag" = "$version" ] || checks="$checks --tag $tag"
echo "next: $checks (are the images whole?), ./dfb --docker doctor (is this machine ready?)"
if [ "$image" != "dream-folding-bench:$version" ] || [ "$session" != "dream-folding-bench-session:$version" ]; then
  echo "      these are not the names the benchmark looks for (the tag $version): DFB_IMAGE=$image and DFB_SESSION_IMAGE=$session name them to it"
fi
