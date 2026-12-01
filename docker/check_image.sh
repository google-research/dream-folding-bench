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
# Are the benchmark's two images whole? Runs the benchmark inside the one, and what a session's container needs inside
# the other, without any model or key.
#
#   docker/check_image.sh                        both: dream-folding-bench:<version> and dream-folding-bench-session:<version>
#   docker/check_image.sh --session              the session image alone (some fifteen seconds; needs no data and no reference structures)
#   docker/check_image.sh --benchmark            the benchmark's image alone
#   docker/check_image.sh --open-book casp16     also: a session of the open-book setting reads this machine's data and searches
#                                                them once with hhblits and mmseqs (some minutes; needs the data: docs/data.md)
#   docker/check_image.sh --tag TAG              the two images of another tag (docker/build.sh --tag TAG)
#   docker/check_image.sh --keep                 keep the run directories of the check (their place is printed)
#   DFB_IMAGE, DFB_SESSION_IMAGE, DFB_DOCKER     other images by their whole names; the docker command (as for ./dfb --docker)
#
# The benchmark's image needs the reference structures of casp16 (datasets/casp16/README.md): its checks are real runs, and
# a run scores. What is checked, each inside a container of the image as `./dfb --docker` starts it:
#   1. the doctor finds everything a closed-book run needs
#   2. the whole pipeline: a session of the baseline agent in its sandbox, its model scored (the sandbox must work under
#      Docker's default settings)
#   3. inside a session's sandbox: the session's Python and its packages, the evaluators geometry and physics (OpenMM) on
#      a small chain, the viewer (it draws, and is a file to read and no program, as in the published runs), time_left;
#      no search program in the closed-book setting
#   4. each agent program starts inside a session's sandbox and prints the version its description was tested with
#   5. with --open-book: inside a session, the PDB view holds nothing of its own date or later, every file of every
#      sequence database can be read, hhblits and mmseqs find a well-known protein
#   6. the tools a session's container is given (/opt/dfb/tools) and the agent descriptions (/opt/dfb/descriptions) are the
#      repository's own files in that image; the docker client of the image answers (an examiner in a container needs
#      one for `--isolation container`)
# The session image, in a container that dfbench/container.py starts as it starts a session's (no network, a root file
# system that cannot be written, no capability, not root, the image's init.py as first process; a workspace, a private
# directory and the evaluator programs of this checkout mounted as a run's are):
#   7. the image has no entry point, no command and no account of its own, was built from this code's version, says
#      which agents' programs it was built to hold, and is the lower layers of the benchmark's image (when that is on
#      this machine)
#   8. the container is what a session's must be; the tools and the agent descriptions are there, and are this
#      checkout's files to the byte
#   9. inside a session's sandbox (the image's own llsandbox.py): the session's Python and its packages, the viewer (a
#      file to read and no program there too), time_left, the evaluators geometry and physics, hhblits and mmseqs; the
#      sandbox refuses what no session may do
#  10. each agent program prints, inside that sandbox, the version its description was tested with. The three of the
#      published results; and every further one the image was built with (docker/build.sh --agents): it lies where the
#      image's record says (docker/machine.docker.json), and it is asked as the doctor asks, in a session's container
#      of its own with what its description asks for beyond the rules. (The question shows that the program is there
#      and runs in the sandbox; whether a session of it works, only a session shows.)
#  11. the image holds nothing of the examiner. By content: no file of this checkout but the tools and the descriptions,
#      and none of the reference structures of its datasets. By name: no dataset (set.json), no reference structure, no
#      scorer (TMscore, score.py), nothing of dfbench, no agent description but those, no credentials file, no docker
#      client
# The two together (only when both are checked; needs this machine's Docker socket, /var/run/docker.sock or DOCKER_HOST):
#  12. an examiner inside the benchmark's image starts every session in a container of the session image beside it
#      (`./dfb --docker run --isolation container`): with the image's own docker client, the baseline agent's program
#      from the session image's copy of the descriptions, both evaluators; its model is scored
# The exit code is 0 when every check passed.
set -u
cd "$(dirname "$(readlink -f "$0")")/.."

open="" keep=0 which=both tag=""
while [ $# -gt 0 ]; do
  case "$1" in
    --open-book) open="${2:-}"; [ -n "$open" ] || { echo "--open-book needs a dataset" >&2; exit 2; }; shift 2;;
    --tag) tag="${2:-}"; [ -n "$tag" ] || { echo "--tag needs a tag" >&2; exit 2; }; shift 2;;
    --keep) keep=1; shift;;
    --session) which=session; shift;;
    --benchmark) which=benchmark; shift;;
    *) echo "docker/check_image.sh [--session | --benchmark] [--tag TAG] [--open-book DATASET] [--keep]   (the top of the file says what is checked)" >&2; exit 2;;
  esac
done
version="$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' dfbench/__init__.py)"
image="${DFB_IMAGE:-dream-folding-bench:${tag:-$version}}"
simage="${DFB_SESSION_IMAGE:-dream-folding-bench-session:${tag:-$version}}"
# The benchmark's own code is told the same two names (./dfb --docker starts the first, a session's container is one of the second).
export DFB_IMAGE="$image" DFB_SESSION_IMAGE="$simage"
read -r -a docker <<< "${DFB_DOCKER:-docker}"
runs="$(mktemp -d "${TMPDIR:-/tmp}/dfb_check_image.XXXXXX")"
cname="dfb-check-$$"                                    # the check's own container of the session image: gone at the end, however the check ends
trap '"${docker[@]}" rm -f "$cname" > /dev/null 2>&1; [ "$keep" = 1 ] || rm -rf "$runs"' EXIT
failed=0
say() { printf '%-5s %s\n' "$1" "$2"; [ "$1" = ok ] || failed=$((failed + 1)); }

# one session of an agent on one target, in the benchmark's image; what the session printed -> $runs/NAME.txt
session() {   # NAME AGENT SETTING DATASET EVALUATORS TARGET MINUTES
  timeout $(( $7 * 60 + 900 )) ./dfb --docker run -a "$2" -m none -d "$4" --setting "$3" --evaluator "$5" --targets "$6" --minutes "$7" --start-gap 0 --name "$1" -o "$runs" > "$runs/$1.log" 2>&1
  python3 -c 'import json, sys
for line in open(sys.argv[1]): print(json.loads(line)["line"])' "$runs/$1/sessions/t000.trace/raw.jsonl" > "$runs/$1.txt" 2>/dev/null
}
why() { tail -n 3 "$runs/$1.log" 2>/dev/null | tr '\n' ' ' | cut -c1-300; }
first_target() { python3 -c 'import json, sys; print(json.load(open("datasets/%s/set.json" % sys.argv[1]))["targets"][0]["target"])' "$1"; }
probes="claude-code:version-claude gemini-cli:version-gemini codex:version-codex"      # the agent programs of the image, and the probe of each
tested() { python3 -c 'import json, sys; print(json.load(open("agents/%s/agent.json" % sys.argv[1])).get("version", ""))' "$1"; }

if [ "$which" != session ]; then
echo "checking the image $image (run directories of the check: $runs)"

# 1
if timeout 900 ./dfb --docker doctor -d casp16 --setting closed-book > "$runs/doctor.txt" 2>&1; then
  say ok "the doctor: everything a closed-book run needs is there"
else
  say FAIL "the doctor: $(grep -E '^MISSING' "$runs/doctor.txt" | sed 's/  */ /g' | tr '\n' ';' | cut -c1-400) $(grep -v '^ok\|^absent\|^MISSING\|^$' "$runs/doctor.txt" | tail -n 2 | tr '\n' ' ' | cut -c1-300)"
fi

# 2
t16="$(first_target casp16)"
session check_baseline baseline-extended closed-book casp16 geometry,physics "$t16" 1
score="$(python3 -c 'import json, sys
rows = [json.loads(x) for x in open(sys.argv[1])]
print("%s %.2f" % (all(r["model"] for r in rows), sum(r["gdt_ts"] for r in rows) / len(rows)))' "$runs/check_baseline/units.jsonl" 2>/dev/null)"
case "$score" in
  "True "*) say ok "the pipeline: a session in its sandbox, its model scored ($t16, a straight chain: GDT_TS ${score#True })";;
  *) say FAIL "the pipeline: no scored model ($(why check_baseline))";;
esac

# 3
session check_tools docker/probe/tools closed-book casp16 geometry,physics "$t16" 10
if grep -q '^PROBE' "$runs/check_tools.txt" 2>/dev/null && ! grep -q '^PROBE FAIL' "$runs/check_tools.txt" \
   && [ "$(grep -c '^PROBE ok   \(python\|evaluator geometry\|evaluator physics\|viewer\|time_left\|no search program\)' "$runs/check_tools.txt")" = 6 ]; then
  say ok "inside a session: $(sed -n 's/^PROBE ok   python: //p' "$runs/check_tools.txt"); evaluators geometry and physics, viewer, time_left"
else
  say FAIL "inside a session: $(grep '^PROBE FAIL' "$runs/check_tools.txt" 2>/dev/null | tr '\n' ';' | cut -c1-400) $(why check_tools)"
fi

# 4
for pair in $probes; do
  agent="${pair%%:*}" probe="${pair##*:}"
  want="$(tested "$agent")"
  session "check_$probe" "docker/probe/$probe" closed-book casp16 none "$t16" 2
  got="$(head -n 1 "$runs/check_$probe.txt" 2>/dev/null)"
  case "$got" in
    "") say FAIL "$agent does not start inside a session ($(why "check_$probe"))";;
    *"$want"*) say ok "$agent starts inside a session: $got";;
    *) say FAIL "$agent says \"$got\"; agents/$agent/agent.json was tested with $want";;
  esac
done

# 5
if [ -n "$open" ]; then
  session check_open docker/probe/tools open-book "$open" geometry "$(first_target "$open")" 60
  if grep -q '^PROBE ok   pdb view' "$runs/check_open.txt" 2>/dev/null && grep -q '^PROBE ok   hhblits' "$runs/check_open.txt" \
     && grep -q '^PROBE ok   mmseqs' "$runs/check_open.txt" && grep -q '^PROBE ok   seqdb/' "$runs/check_open.txt" && ! grep -q '^PROBE FAIL' "$runs/check_open.txt"; then
    say ok "open-book $open, inside a session: $(grep '^PROBE ok   \(pdb view\|seqdb/\|hhblits\|mmseqs\)' "$runs/check_open.txt" | sed 's/^PROBE ok   //' | tr '\n' ';' | cut -c1-600)"
  else
    say FAIL "open-book $open, inside a session: $(grep '^PROBE FAIL' "$runs/check_open.txt" 2>/dev/null | tr '\n' ';' | cut -c1-500) $(why check_open)"
  fi
fi

# 6
same="$(python3 docker/probe/session/contents.py --pairs | while read -r src dst; do printf 'diff -r /opt/dream-folding-bench/%s /opt/dfb/%s && ' "$src" "$dst"; done) echo the same"
if [ "$(timeout 300 "${docker[@]}" run --rm --network none --entrypoint /bin/sh "$image" -c "$same" 2> "$runs/tools.err" | tail -n 1)" = "the same" ]; then
  say ok "the tools of a session's container (/opt/dfb/tools) and the agent descriptions (/opt/dfb/descriptions) are the repository's files in this image"
else
  say FAIL "/opt/dfb/tools or /opt/dfb/descriptions and the repository in this image differ: $(tail -n 3 "$runs/tools.err" | tr '\n' ' ' | cut -c1-300)"
fi
# (asked as the examiner in the image would ask: by the name alone, under an account that has no entry in the image)
client="$(timeout 120 "${docker[@]}" run --rm --network none --user "$(id -u):$(id -g)" --entrypoint /bin/sh "$image" -c 'command -v docker && docker --version' \
          2> "$runs/client.err" | tr '\n' ' ' | sed 's/ *$//')"
case "$client" in
  /*"Docker version "*) say ok "the docker client of the image, for an examiner in it that starts session containers: ${client%% *}, ${client#* }";;
  *) say FAIL "the image holds no docker client that answers (\`dfb --docker ... --isolation container\` cannot start a session's container): $client $(
       tail -n 2 "$runs/client.err" | tr '\n' ' ' | cut -c1-300)";;
esac
fi

if [ "$which" != benchmark ]; then
echo "checking the session image $simage (files of the check: $runs/session_image)"
sdir="$runs/session_image"
mkdir -p "$sdir/work" "$sdir/private/home" "$sdir/private/cfg" "$sdir/private/tmp" "$sdir/evaluate"
# the evaluator programs as a run gives them to its sessions (dfbench/run.py): they are mounted, only their libraries are the image's
cp dfbench/evaluators/evaluate.py dfbench/evaluators/geometry.py dfbench/evaluators/physics.py "$sdir/evaluate/" && chmod 755 "$sdir/evaluate/evaluate.py"

# 7
if "${docker[@]}" image inspect "$simage" > "$sdir/image.json" 2> /dev/null; then there=1; else there=0; fi
"${docker[@]}" image inspect "$image" > "$sdir/benchmark.json" 2> /dev/null
line="$(python3 - "$sdir/image.json" "$sdir/benchmark.json" "$simage" "$image" "$version" 2> "$sdir/image.err" <<'EOF'
import json
import sys

from dfbench import container


def record(path):
    try:
        return json.load(open(path))[0]
    except (OSError, ValueError, IndexError):
        return None


session, benchmark, name, other, version = record(sys.argv[1]), record(sys.argv[2]), *sys.argv[3:6]
if session is None:
    print(f"FAIL\tthe session image {name} is not on this machine (docker/build.sh builds it)")
    sys.exit(0)
c = session.get("Config") or {}
agents = (c.get("Labels") or {}).get("dfb.agents") or ""
bad = [what for what, there in (("an entry point", c.get("Entrypoint")), ("a command of its own", c.get("Cmd")), ("an account of its own", c.get("User")),
                                ("a working directory", (c.get("WorkingDir") or "/") != "/"), ("volumes", c.get("Volumes"))) if there]
bad = ["it has " + ", ".join(bad)] if bad else []
ok, why = container.image_ready(name)                                    # what the examiner asks before it starts a session's container
if not ok:
    bad.append(why)
if agents.split(",")[:3] != ["claude-code", "gemini-cli", "codex"]:
    bad.append("it does not say which agents' programs it was built to hold (the label dfb.agents; an image built by an earlier docker/Dockerfile has none)")
layers = session["RootFS"]["Layers"]
if benchmark is None:
    lower = f"{other} is not on this machine to compare the layers with"
else:
    more = benchmark["RootFS"]["Layers"]
    lower = f"it is the lower {len(layers)} of the {len(more)} layers of {other}"
    if not (len(more) > len(layers) and more[:len(layers)] == layers):
        bad.append(f"it is NOT the lower layers of {other}: the two were not made by one build (docker/build.sh)")
if bad:
    print("FAIL\tthe session image: " + "; ".join(bad))
else:
    print(f"ok\tthe session image has no entry point, no command and no account of its own; built from version {version} to hold the programs of "
          f"{', '.join(agents.split(','))}; {lower}")
EOF
)"
[ -n "$line" ] || line="FAIL	the session image could not be looked at: $(tail -n 1 "$sdir/image.err" | cut -c1-300)"
say "${line%%$'\t'*}" "${line#*$'\t'}"

if [ "$there" = 1 ]; then
  # 8, 9, 10: one container, started by the examiner's own code as a session's is; inside it docker/probe/session/probe.py
  spec="$(python3 -c 'import json, sys
out = []
for pair in sys.argv[1:]:
    agent, probe = pair.split(":")
    a = json.load(open("docker/probe/%s/agent.json" % probe))
    out.append(dict(agent=agent, program=a["program"], argv=a["argv"], env=a.get("env", {})))
print(json.dumps(dict(agents=out)))' $probes)"
  # (the processors: those this machine keeps for everything that is not a session, as far as this check itself may run on
  # them, as the doctor's own probes. The probe gives each command it tries a session's environment itself.)
  start='import os, sys
from dfbench import config as C, container as K
d, spec, name, image = sys.argv[1:5]
mine = os.sched_getaffinity(0)
cmd = K.command([K.PYTHON, "-", spec], cpus=sorted(set(C.SHARED_CORES) & mine) or sorted(mine), name=name, image=image, labels={"dfb.run": "check-image"},
                mounts=dict(workspace=d + "/work", private=d + "/private", evaluate=d + "/evaluate"))
os.execvp(cmd[0], cmd)'
  timeout 1800 python3 -c "$start" "$sdir" "$spec" "$cname" "$simage" < docker/probe/session/probe.py > "$sdir/probe.txt" 2>&1
  # 8 and 11 need the files of the image: their names and checksums, listed by the image's own find (as root, to read every file; no network, nothing mounted)
  timeout 900 "${docker[@]}" run --rm --network none --read-only --cap-drop ALL --cap-add DAC_READ_SEARCH --pull never --log-driver none "$simage" \
      /bin/sh -c 'find / -xdev -print; echo "==== checksums"; find / -xdev -type f -exec sha256sum {} +' > "$sdir/files.txt" 2> "$sdir/files.err"
  python3 docker/probe/session/contents.py "$sdir/files.txt" > "$sdir/contents.txt" 2>&1
  good() { sed -n "s/^PROBE ok   $1: //p" "$2" 2> /dev/null | head -n 1; }      # what a check that passed said: good WHAT FILE
  wrong() {                                                                     # the checks about WHAT that failed; the probe's last words if it did not end
    grep -h "^PROBE FAIL \($1\)" "$sdir/probe.txt" "$sdir/contents.txt" 2> /dev/null | sed 's/^PROBE FAIL //' | tr '\n' ';' | cut -c1-600
    grep -q '^done$' "$sdir/probe.txt" 2> /dev/null || echo " the probe did not come to its end: $(tail -n 3 "$sdir/probe.txt" 2> /dev/null | tr '\n' ' ' | cut -c1-300)"
  }

  # 8
  if [ -n "$(good container "$sdir/probe.txt")" ] && [ -n "$(good tools "$sdir/probe.txt")" ] && [ -n "$(good tools "$sdir/contents.txt")" ] \
     && [ -n "$(good descriptions "$sdir/contents.txt")" ]; then
    say ok "a session's container of it: $(good container "$sdir/probe.txt"); $(good tools "$sdir/contents.txt"); $(good descriptions "$sdir/contents.txt")"
  else
    say FAIL "a session's container of it: $(wrong 'container\|tools\|descriptions')"
  fi

  # 9
  inside='python\|viewer\|time_left\|evaluator geometry\|evaluator physics\|hhblits\|mmseqs\|no search program\|sandbox'
  if [ "$(grep -c "^PROBE ok   \($inside\)" "$sdir/probe.txt" 2> /dev/null)" = 9 ]; then
    say ok "inside a session's sandbox there: $(good python "$sdir/probe.txt"); viewer, time_left, evaluators geometry and physics, hhblits, mmseqs; $(
      good sandbox "$sdir/probe.txt")"
  else
    say FAIL "inside a session's sandbox there: $(wrong "$inside")"
  fi

  # 10
  for pair in $probes; do
    agent="${pair%%:*}"
    want="$(tested "$agent")" got="$(good "agent $agent" "$sdir/probe.txt")"
    case "$got" in
      "") say FAIL "$agent does not start inside a session's sandbox there: $(wrong "agent $agent")";;
      *"$want"*) say ok "$agent starts inside a session's sandbox there: $got";;
      *) say FAIL "$agent says \"$got\" there; agents/$agent/agent.json was tested with $want";;
    esac
  done
  # ... and the further agent programs the image was built with (its label; docker/build.sh --agents), one line each
  timeout 1800 python3 docker/probe/session/extra.py "$simage" "$sdir/files.txt" > "$sdir/extra.txt" 2> "$sdir/extra.err"
  if grep -q '^PROBE' "$sdir/extra.txt" 2> /dev/null && grep -q '^done$' "$sdir/extra.txt"; then
    while IFS= read -r line; do
      case "$line" in
        "PROBE ok   "*) say ok "${line#PROBE ok   }";;
        "PROBE FAIL "*) say FAIL "${line#PROBE FAIL }";;
      esac
    done < "$sdir/extra.txt"
  else
    say FAIL "the further agent programs of the image could not be looked at: $(tail -n 3 "$sdir/extra.err" | tr '\n' ' ' | cut -c1-400)"
  fi

  # 11
  if [ -n "$(good examiner "$sdir/contents.txt")" ]; then
    say ok "nothing of the examiner in it: $(good examiner "$sdir/contents.txt")"
  else                                                                          # (what was found; or why the image's files could not be listed or read)
    say FAIL "the session image holds what is the examiner's: $(sed -n 's/^PROBE FAIL examiner: //p' "$sdir/contents.txt" | cut -c1-900) $(
      { grep -v '^PROBE' "$sdir/contents.txt"; cat "$sdir/files.err"; } 2> /dev/null | tail -n 2 | tr '\n' ' ' | cut -c1-300)"
  fi
fi
fi

if [ "$which" = both ] && [ "${there:-0}" = 1 ]; then
echo "checking the two together: an examiner in $image, its sessions in containers of $simage"
# 12
timeout 1500 ./dfb --docker run -a baseline-extended -m none -d casp16 --setting closed-book --evaluator geometry,physics --targets "$t16" --minutes 1 --start-gap 0 \
    --isolation container --name check_containers -o "$runs" > "$runs/check_containers.log" 2>&1
score="$(python3 -c 'import json, sys
rows = [json.loads(x) for x in open(sys.argv[1] + "/units.jsonl")]
box = json.load(open(sys.argv[1] + "/sessions/t000.trace/result.json"))
print("%s %s %.2f" % (all(r["model"] for r in rows), box.get("isolation"), sum(r["gdt_ts"] for r in rows) / len(rows)))' "$runs/check_containers" 2>/dev/null)"
case "$score" in
  "True container "*) say ok "an examiner in the benchmark's image starts its sessions in containers of the session image, through this machine's Docker: a session's model $(
                        echo "scored ($t16: GDT_TS ${score#True container })")";;
  *) say FAIL "an examiner in the benchmark's image could not run a session in a container of the session image ($(why check_containers))";;
esac
fi

echo
if [ "$failed" = 0 ]; then
  echo "RESULT: $([ "$which" = both ] && echo "the images are" || echo "the image is") whole"
else
  echo "RESULT: $failed checks FAILED$([ "$keep" = 1 ] && echo " (the logs: $runs)" || echo " (docker/check_image.sh --keep keeps the logs of the sessions)")"
fi
[ "$failed" = 0 ]
