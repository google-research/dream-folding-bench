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
# What an image of the benchmark holds, as one text. Run INSIDE the image:
#
#   docker run --rm --network none --entrypoint /opt/dream-folding-bench/docker/versions.sh dream-folding-bench:1.0.0
#   docker run --rm -i --network none dream-folding-bench-session:1.0.0 /bin/bash -s < docker/versions.sh
#   ... versions.sh --agents      only the agent programs (the last step of the build prints this)
#
# The second line is for the session image, which holds this file nowhere: its text is given to the image's shell. Both
# images answer every part; the session image has no scorer and no docker client, and says so.
# docker/versions.txt in the repository is made of the two texts (docker/build.sh --record) for the images the defaults
# of docker/Dockerfile gave when they were last built for a release, without what is the repository's own (the commit,
# the checksums of the session tools and of the agent descriptions); docker/build.sh prints how new images differ from
# it. Parts that the Dockerfile cannot pin (the packages of the Ubuntu archive) are in the record for that reason.
export LC_ALL=C PATH=/usr/local/bin:/usr/bin:/bin
H=${DFB_HOME:-/opt/dfb}
R=/opt/dream-folding-bench
sum() { sha256sum "$1" 2>/dev/null | cut -c1-64; }
first() { local o; o=$("$@" 2>/dev/null | head -1); [ -n "$o" ] || o=$("$@" 2>&1 | head -1); echo "$o"; }     # what the program prints, not its warnings

agents() {   # with a word: the further agent programs are asked for their versions too
  echo "[agent programs]  $H/agents"
  if [ -x "$H/agents/claude" ]; then echo "claude-code   $(first "$H/agents/claude" --version)   sha256 $(sum "$H/agents/claude")"; else echo "claude-code   NOT INSTALLED"; fi
  if [ -x "$H/agents/node/bin/node" ]; then
    export PATH="$H/agents/node/bin:$PATH"
    echo "node          $(first node --version), npm $(first npm --version)   sha256 $(sum "$H/agents/node/bin/node")"
    if [ -e "$H/agents/node/bin/gemini" ]; then echo "gemini-cli    $(first gemini --version)"; else echo "gemini-cli    NOT INSTALLED"; fi
    if [ -e "$H/agents/node/bin/codex" ]; then echo "codex         $(first codex --version)"; else echo "codex         NOT INSTALLED"; fi
  else
    echo "node          NOT INSTALLED"; echo "gemini-cli    NOT INSTALLED"; echo "codex         NOT INSTALLED"
  fi
  if [ -s "$H/agents/NOT_INSTALLED" ]; then
    echo "NOT INSTALLED when the image was built (docker/build.sh --no-cache tries again):"; sed 's/^/  /' "$H/agents/NOT_INSTALLED"
  fi
  # The further agent programs (docker/build.sh --agents): each where its install step, which lies with the descriptions,
  # says. They are started only where this text is asked for whole, in a container without network: the last step of a
  # build has the network and may write everywhere, and a program that keeps itself up to date would do so there.
  local d n p
  for d in "$H"/agents/extra/*/; do
    [ -d "$d" ] || continue
    n=$(basename "$d"); p=$(sed -n 's/^PROGRAM=\([^ #]*\).*$/\1/p' "$H/descriptions/$n/install.sh" 2>/dev/null | head -n 1)
    if [ -z "$p" ] || [ ! -x "$p" ]; then printf '%-13s NOT INSTALLED (%s holds no program that agents/%s/install.sh names)\n' "$n" "${d%/}" "$n"
    elif [ -n "${1:-}" ]; then printf '%-13s %s   sha256 %s   %s\n' "$n" "$(first "$p" --version)" "$(sum "$p")" "$p"
    else printf '%-13s sha256 %s   %s\n' "$n" "$(sum "$p")" "$p"; fi
  done
}

if [ "${1:-}" = "--agents" ]; then agents; exit 0; fi

echo "[benchmark]"
cat "$H/BUILD" 2>/dev/null
echo
echo "[system]"
echo "os            $(. /etc/os-release; echo "$PRETTY_NAME")"
echo "python        $(first "$H/session-python/bin/python" --version) (sessions and examiner's side), $(first /usr/bin/python3 --version) (system), pip $("$H/session-python/bin/pip" --version 2>/dev/null | cut -d' ' -f2)"
echo
echo "[session packages]  $H/session-python (docker/requirements-session.txt)"
"$H/session-python/bin/pip" freeze --all 2>/dev/null | sort -f
echo
echo "[physics evaluator]  $H/evaluators/openmm"
PYTHONPATH="$H/evaluators/openmm" "$H/session-python/bin/python" -c 'import openmm; print("openmm       ", openmm.__version__, "(" + openmm.version.full_version + ")")' 2>&1 | tail -1
echo
echo "[neural-network libraries]"
# asked of every Python a session can start: its own, the system's, and its own with the evaluators' directories
names="torch tensorflow tflite_runtime jax flax keras transformers esm onnx onnxruntime mlx mxnet paddle theano caffe2 tinygrad sklearn"
ask='import importlib.util as u, sys; print(" ".join(m for m in sys.argv[1:] if u.find_spec(m)) or "none")'
echo "session Python         $("$H/session-python/bin/python" -c "$ask" $names 2>&1 | tail -1)"
echo "system Python          $(/usr/bin/python3 -c "$ask" $names 2>&1 | tail -1)"
echo "with the evaluators    $(PYTHONPATH="$H/evaluators/openmm:$H/evaluators/pyrosetta" "$H/session-python/bin/python" -c "$ask" $names 2>&1 | tail -1)"
echo "(asked for: $names)"
# files that would hold a network's weights or its runtime, by name, anywhere in the image (not in what is mounted)
found=$(find / -xdev \( -path /proc -o -path /sys -o -path /dev -o -path /runs -o -path /data -o -path /creds -o -path "$H/evaluators/pyrosetta" \) -prune -o -type f \
  \( -iname 'libtorch*' -o -iname 'libtensorflow*' -o -iname '*onnxruntime*' -o -iname '*.onnx' -o -iname '*.tflite' -o -iname '*.safetensors' -o -iname '*.gguf' \
     -o -iname '*.ggml' -o -iname '*.ckpt' -o -iname '*.pt' -o -iname '*.mlmodel' -o -iname '*.pth.tar' -o -iname 'pytorch_model*' -o -iname '*.keras' \) -print 2>/dev/null | sort)
echo "weight or runtime files (*.onnx, *.pt, *.safetensors, *.gguf, libtorch*, ...): ${found:-none}"
echo
echo "[search tools]  $H/search"
for f in "$H"/search/*; do
  n=$(basename "$f"); v=""
  case "$n" in
    hhblits|hhsearch|hhalign|hhmake|hhfilter|hhconsensus) v=$("$f" -h 2>&1 | head -1 | tr -d ':');;
    mmseqs) v="MMseqs2 $("$f" version 2>&1 | head -1)";;
  esac
  printf '%s  %-20s %s\n' "$(sum "$f")" "$n" "$v" | sed 's/ *$//'
done
echo
echo "[session tools]  $H/tools (copies of the repository's files: the sandbox program, a container's first process and its relay, time_left, the viewer)"
if [ -d "$H/tools" ]; then
  (cd "$H/tools" && find . -type f | sort | while IFS= read -r f; do printf '%s  %s\n' "$(sum "$f")" "${f#./}"; done)
else
  echo "none"
fi
echo
echo "[agent descriptions]  $H/descriptions (a copy of the repository's directory agents/; no session can read it)"
if [ -d "$H/descriptions" ]; then
  (cd "$H/descriptions" && find . -type f | sort | while IFS= read -r f; do printf '%s  %s\n' "$(sum "$f")" "${f#./}"; done)
else
  echo "none"
fi
echo
echo "[scorer]"
if [ -f "$R/dfbench/scoring/bin/TMscore" ]; then
  echo "$(sum "$R/dfbench/scoring/bin/TMscore")  TMscore   $(file -b "$R/dfbench/scoring/bin/TMscore" 2>/dev/null | cut -d, -f1-2,4 | sed 's/, BuildID.*//'); built with $(grep -a -o -m1 'GCC: ([^)]*) [0-9.]*' "$R/dfbench/scoring/bin/TMscore" | head -1)"
else
  echo "none: this image holds no scorer, and of the repository only the session tools and the agent descriptions"
fi
echo
echo "[docker client]  for an examiner in the benchmark's image that starts every session in a container of its own"
# looked for by name in the whole image, not on the search path alone: a session image must hold none anywhere
found=$(find / -xdev \( -path /proc -o -path /sys -o -path /dev -o -path /runs -o -path /data -o -path /creds \) -prune -o -type f \( -name docker -o -name dockerd \) -perm -u+x \
  -print 2>/dev/null | sort)
if [ -n "$found" ]; then
  for f in $found; do echo "$(sum "$f")  $f   $(first "$f" --version)"; done
else
  echo "none: this image holds no docker client"
fi
echo
agents ask
echo
echo "[node packages]  npm ls -g --all (without what npm itself is made of: that comes with Node.js)"
if [ -x "$H/agents/node/bin/npm" ]; then
  (cd / && npm ls -g --all 2>/dev/null | sed 's/ *$//' | grep -v '^$' | awk '/^[`+]-- npm@/ { print; skip = 1; next } /^[`+]-- / { skip = 0 } !skip')
else
  echo "none"
fi
echo
echo "[system packages]  dpkg-query"
dpkg-query -W -f '${Package} ${Version}\n' | sort
