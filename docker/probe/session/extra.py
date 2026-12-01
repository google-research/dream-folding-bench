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
"""The further agent programs of a session image: is each one the image was built with there, and does it start?
Runs on this machine, beside the checkout (docker/check_image.sh reads what this prints).

    python3 docker/probe/session/extra.py IMAGE LIST

IMAGE is the session image; LIST the list of its files that docker/check_image.sh makes (docker/probe/session/contents.py
says how). An image says in its label `dfb.agents` which agents' programs it was built to hold: the three of the
published results, which docker/probe/session/probe.py starts, and those that docker/build.sh --agents named. For each of
the latter, one line that begins with `PROBE`:

  * this checkout has its description and its install step (agents/<name>/install.sh), and the image's record
    (docker/machine.docker.json, HARNESS_<NAME>) names the place the step names, below /opt/dfb/agents/extra/<name>/;
  * the program is a file at that place in the image;
  * it answers the version question (`PROGRAM --version`) in a session's container of its own with the version its
    description was written for. It is asked as `dfb doctor --isolation container` asks (dfbench/doctor.py): through
    session.run(), so with the program the record names, inside the sandbox, with what the description asks for beyond
    the rules (pseudo-terminals, /proc, a port to listen on) and no more. That a program answers this question does not
    show that a session of it works: one program answered at a time when it could not start a session, which needs more
    of the sandbox than the question.
And one line about the directory itself: /opt/dfb/agents/extra holds the programs of those agents and of no other.
No model is called. The last line is `done`.
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
PUBLISHED = ("claude-code", "gemini-cli", "codex")                       # in every image: docker/Dockerfile installs them itself
EXTRA = "/opt/dfb/agents/extra"


def say(ok, text):
    print(f"PROBE {'ok  ' if ok else 'FAIL'} {text}", flush=True)


def names_of(image, docker):
    """The agents an image says it was built to hold (its label dfb.agents), in their order; None when it does not say."""
    r = subprocess.run(docker + ["image", "inspect", "--format", '{{index .Config.Labels "dfb.agents"}}', image], capture_output=True, text=True, timeout=60,
                       stdin=subprocess.DEVNULL)
    said = r.stdout.strip() if r.returncode == 0 else ""
    return [n for n in said.split(",") if n] if said and said != "<no value>" else None


def step_names(name):
    """The place an agent's install step names for its program (the line PROGRAM=...), or None."""
    try:
        with open(os.path.join(REPO, "agents", name, "install.sh")) as f:
            m = re.search(r"^PROGRAM=([^\s#]*)", f.read(), re.M)
    except OSError:
        return None
    return m.group(1) if m and m.group(1) else None


def judge(name, files, record, start):
    """One further agent -> (is it in order?, the line about it). start: a function, description -> (did the program start?, what it said)."""
    key, home = "HARNESS_" + name.upper().replace("-", "_"), f"{EXTRA}/{name}/"
    if not os.path.isfile(os.path.join(REPO, "agents", name, "agent.json")):
        return False, f"{name}: the image was built with its program, and this checkout has no description agents/{name}/agent.json"
    place, named = record.get(key), step_names(name)
    if not isinstance(place, str) or not place.startswith(home):
        return False, (f"{name}: the image's record (docker/machine.docker.json) names " + (f"{place}" if place else "no program") + f" for it ({key}); a further agent "
                       f"program lies below {home}")
    if named != place:
        return False, f"{name}: agents/{name}/install.sh puts the program at {named or 'no place it names'}, the image's record says {place} ({key})"
    if place not in files:
        return False, f"{name}: no file {place} in the image, where its record says the program is (docker/build.sh --agents {name} builds an image with it)"
    from dfbench import agents
    a = agents.load(os.path.join(REPO, "agents", name))
    ok, said = start(a)
    want = a.get("version") or ""
    if not ok:
        return False, f"{name} does not start in a session's container of the image: {said}"
    if want and want not in said:
        return False, f"{name} says \"{said}\" in a session's container of the image; agents/{name}/agent.json was written for {want}"
    return True, f"{name} lies where the image's record says ({place}) and says its version in a session's container of it: {said}"


def main(argv):
    if len(argv) != 2:
        sys.exit(__doc__)
    image, listing = argv
    os.environ["DFB_SESSION_IMAGE"] = image                              # before the benchmark's code is loaded: it reads the name once
    sys.path.insert(0, REPO)
    sys.path.insert(0, HERE)
    sys.dont_write_bytecode = True
    import contents
    from dfbench import config as C
    from dfbench import doctor
    names, files = contents.read(listing)
    with open(os.path.join(REPO, "docker", "machine.docker.json")) as f:
        record = json.load(f)
    built = names_of(image, list(C.DOCKER))
    if built is None:
        say(False, f"the image {image} does not say which agents' programs it holds (the label dfb.agents)")
        print("done", flush=True)
        return 1
    extra = [n for n in built if n not in PUBLISHED]
    bad = 0
    for name in extra:
        ok, line = judge(name, files, record, doctor.starts_in_a_container)
        bad += not ok
        say(ok, line)
    there = sorted({n[len(EXTRA) + 1:].split("/")[0] for n in names if n.startswith(EXTRA + "/")})
    if there != sorted(extra):
        bad += 1
        say(False, f"{EXTRA} in the image holds the directories of [{', '.join(there)}]; the image says it was built with the further agents [{', '.join(extra)}]")
    else:
        say(True, f"{EXTRA} holds the programs of " + (", ".join(extra) + " and of no other agent" if extra else "no further agent: the image was built with the three "
                                                         "of the published results alone"))
    print("done", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
