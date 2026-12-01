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
"""What the benchmark's own side needs on this machine, and which ways to isolate a session it can use here.

    dfb setup [--yes] [--isolation sandbox|container]

The examiner is the `dfb` process that starts the sessions, reads what they write and scores it. Where it runs on the
machine itself (not in the benchmark's image: `dfb --docker`), it needs four things there, whatever the sessions run in:

    python 3.11 or newer             for the benchmark's own code
    numpy and scipy                  for the scorer (the superposition, lDDT)
    dfbench/scoring/bin/TMscore      the scorer's program (GDT_TS, TM-score), built from the source in this checkout
    Landlock in the kernel           version 6 or newer (Linux 6.12): the sandbox of every session, in a container or not

and what one way to isolate a session or the other needs (docs/isolation.md):

    sandbox       the programs of a session on the machine itself: the Python of the sessions, and beside it the search
                  programs, the evaluators' libraries and the agent programs (docker/README.md, "Without Docker")
    container     docker: the command DFB_DOCKER names (default: docker) and a daemon that answers it; and the session
                  image dream-folding-bench-session:<version>, which holds all a session needs

`dfb setup` says which of these are there and how to get the rest. It ends with 0 when the four of the examiner are
there: a machine may be made for one of the two ways and never have what the other needs. Whether sessions can be
isolated each way here is said in the last two lines, one line each in a fixed form (`dfb fleet setup` reads them):

    sandbox isolation: possible (WHAT IS THERE)            or    sandbox isolation: not possible (WHY)
    container isolation: possible (WHAT IS THERE)          or    container isolation: not possible (WHY)

`--isolation sandbox` or `--isolation container` asks for that way too: the command then ends with 1 where sessions
cannot be isolated that way.

Nothing is changed. `dfb setup --yes` also does what needs neither a network nor a compiler: where the scorer's program
is missing and the benchmark's image (dream-folding-bench:<version>, which holds the built scorer) is on the machine,
the program is copied out of the image. For that a container of the image is made, never started, and removed again
(`docker create`, `docker cp`, `docker rm`); the program is tried once before it is put in its place. Everything else
stays a command that is printed: installing packages and building images is yours to decide.

Afterwards `dfb doctor` (with `--isolation container` for that way) says whether a run can start: it looks at the data,
the agent and the evaluators as well, and starts a session's sandbox, or its container, as a probe.
"""
import io
import json
import os
import subprocess
import sys
import tarfile

from . import __version__
from . import config as C
from . import docker as D

SCORER = os.path.join(C.PACKAGE, "scoring", "bin", "TMscore")            # where the scorer looks for its program (scoring/score.py)
IN_IMAGE = D.REPO + "/dfbench/scoring/bin/TMscore"                        # where the benchmark's image holds the one it built
PYTHON = (3, 11)
LANDLOCK = 6                                                             # the version of Landlock the sandbox of a session needs (sandbox/llsandbox.py; Linux 6.12)
VERSION_LABEL = "org.opencontainers.image.version"                       # how an image says which version of the benchmark it was built from (docker/Dockerfile)


def _docker():
    """The docker command of this machine (DFB_DOCKER; default: docker)."""
    return list(C.DOCKER) or ["docker"]


def _ask(words, seconds=30, text=True):
    """One question to Docker, with a time limit and without a terminal (a `sudo` that wants a password then fails at
    once). -> (exit code or None when the command could not be started or did not answer, what it printed, what it said)."""
    try:
        r = subprocess.run(_docker() + list(words), stdin=subprocess.DEVNULL, capture_output=True, text=text, timeout=seconds, start_new_session=True,
                           **(dict(errors="replace") if text else {}))
    except OSError as ex:
        return None, "" if text else b"", f"cannot be started ({ex.strerror or ex})"
    except subprocess.TimeoutExpired:
        return None, "" if text else b"", f"did not answer within {seconds:g} seconds"
    err = r.stderr if text else r.stderr.decode(errors="replace")
    return r.returncode, r.stdout, err.strip()


def image(name):
    """An image of this machine. -> (is it there?, a few words about it, the version of the benchmark it was built from or None)."""
    code, out, err = _ask(["image", "inspect", "--format", "{{.Id}} {{json .Config.Labels}}", name])
    if code is None:
        return False, f"`{' '.join(_docker())} image inspect` {err}", None
    if code != 0:
        return False, "not on this machine" if "no such image" in err.lower() else (err.splitlines() or ["docker said nothing"])[-1][:200], None
    ident, _, labels = out.strip().partition(" ")
    try:
        version = (json.loads(labels) or {}).get(VERSION_LABEL)
    except ValueError:
        version = None
    return True, f"{ident.split(':')[-1][:12]}, built from version {version or 'that it does not name'}", version


def scorer_runs(path, seconds=30):
    """Does the scorer's program start on this machine? Started without arguments it prints how it is used.
    -> (True, "") or (False, what happened)."""
    try:
        r = subprocess.run([path], stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=seconds)
    except OSError as ex:
        return False, f"it does not start here ({ex.strerror or ex}): it was built for another kind of machine"
    except subprocess.TimeoutExpired:
        return False, f"it did not answer within {seconds:g} seconds"
    if "TM-score" in r.stdout + r.stderr:
        return True, ""
    return False, "it starts, and does not print what the TMscore program prints"


def rows(scorer=SCORER, isolation=None):
    """What an examiner on this machine needs, and what each way to isolate a session needs.
    -> [(key, what, is it there?, detail, needed?, how to get it when it is not)]. needed: the four of the examiner
    always; what a way to isolate needs only where that way is asked for (isolation: "sandbox" or "container"; None:
    neither is asked for, and what is not there of them is absent, not missing).
    Nothing is changed: Python and the kernel are asked about themselves, Docker three short questions."""
    from . import doctor
    out = []
    py = sys.version_info[:2] >= PYTHON
    out.append(("python", f"python {PYTHON[0]}.{PYTHON[1]} or newer", py, f"{sys.version.split()[0]} ({sys.executable})", True,
                "start the benchmark with a newer Python: DFB_PYTHON=/path/to/python3 ./dfb setup"))
    try:
        import numpy
        import scipy
        ok, detail = True, f"numpy {numpy.__version__}, scipy {scipy.__version__}"
    except ImportError as ex:
        ok, detail = False, str(ex)
    out.append(("numpy", "numpy and scipy (the scorer)", ok, detail, True,
                f"{sys.executable} -m pip install numpy scipy      (or the packages of the system: python3-numpy, python3-scipy; "
                f"docker/requirements-session.txt names the versions the images have)"))
    there = os.path.isfile(scorer) and os.access(scorer, os.X_OK)
    runs, why = scorer_runs(scorer) if there else (False, "")
    out.append(("scorer", "the scorer's program (TMscore)", there and runs, scorer + ("" if there and runs else f": {why}" if there else ": not there"), True,
                "dfb setup --yes      copies it out of the benchmark's image; or, with a C++ compiler: dfbench/scoring/build.sh"))
    abi = doctor.landlock_abi()                                          # (the sandbox of every session, in a container too: needed whatever way is asked for)
    out.append(("sandbox", "Landlock in the kernel (the sandbox)", abi >= LANDLOCK,
                f"Landlock version {abi}" + ("" if abi >= LANDLOCK else f"; a session's sandbox needs version {LANDLOCK} or newer"), True,
                f"a kernel with Landlock version {LANDLOCK} or newer (Linux 6.12) that has Landlock switched on (`landlock` in /sys/kernel/security/lsm)"))
    theirs = os.path.isfile(os.path.join(C.RUNTIME, "bin", "python"))
    out.append(("session python", "the Python of the sessions (sandbox isolation)", theirs, C.RUNTIME + ("" if theirs else ": not there (the setting RUNTIME)"), isolation == "sandbox",
                "docker/README.md, \"Without Docker\"      how the programs of a session are put on a machine; or isolate sessions in containers, which bring them"))
    from . import container
    answers, detail = container.docker_answers()
    out.append(("docker", "docker (container isolation)", answers, f"`{' '.join(_docker())}`: {detail}" if answers else detail, isolation == "container",
                "install Docker (docs.docker.com/engine/install), and name its command if it is not plain `docker`: DFB_DOCKER=\"sudo -n docker\", "
                "in the environment or in machine.json"))
    build = "docker/build.sh      builds both images from public sources (needs a network; docker/README.md); or bring them from a machine that has them: docker save | docker load"
    for key, what, name, needed in (("session image", "the session image (container isolation)", C.SESSION_IMAGE, isolation == "container"),
                                    ("image", "the benchmark's image", D.image(), False)):
        if not answers:
            out.append((key, what, False, f"{name}: not looked for (Docker does not answer)", needed, build))
            continue
        ok, detail, version = image(name)
        if ok and version != __version__:                                # an image of another version of the benchmark: its sessions would not be this code's
            ok, detail = False, f"{detail}; this code is version {__version__}: build it again"
        out.append((key, what, ok, f"{name}: {detail}", needed, build))
    return out


def copy_scorer(scorer=SCORER, name=None, seconds=120, box=None):
    """Copy the built scorer out of the benchmark's image into its place in this checkout. A container of the image is
    made (`docker create`: nothing of it ever runs), the one file is read from it as an archive, and the container is
    removed. The file is written by this process, under this account, beside its place; tried once (does it start
    here?); and only then given its name. name: the image (default: the benchmark's); box: the name of the container
    that is made (default: drawn). -> (True, what was done) or (False, why not)."""
    name = name or D.image()
    box = box or "dfb-setup-" + os.urandom(4).hex()
    tmp = f"{scorer}.tmp.{os.getpid()}"
    code, _, err = _ask(["create", "--pull", "never", "--name", box, name], seconds)
    if code != 0:
        return False, f"no container of {name} could be made (`{' '.join(_docker())} create` {err if code is None else 'failed: ' + ((err.splitlines() or ['it said nothing'])[-1][:200])})"
    try:
        code, data, err = _ask(["cp", f"{box}:{IN_IMAGE}", "-"], seconds, text=False)
        if code != 0:
            return False, f"{name} holds no scorer at {IN_IMAGE} ({err if code is None else (err.splitlines() or ['docker said nothing'])[-1][:200]})"
        try:
            with tarfile.open(fileobj=io.BytesIO(data)) as tar:           # `docker cp ... -` gives an archive; of it only the one file's bytes are taken
                member = next((m for m in tar.getmembers() if m.isfile() and os.path.basename(m.name) == os.path.basename(IN_IMAGE)), None)
                program = tar.extractfile(member).read() if member else None
        except (tarfile.TarError, OSError) as ex:
            return False, f"what Docker gave for {IN_IMAGE} could not be read ({type(ex).__name__})"
        if not program:
            return False, f"what Docker gave for {IN_IMAGE} holds no such file"
        try:
            os.makedirs(os.path.dirname(scorer), exist_ok=True)
            with open(tmp, "wb") as f:
                f.write(program)
            os.chmod(tmp, 0o755)
            ok, why = scorer_runs(tmp)
            if not ok:
                return False, f"the scorer of {name} was copied, but {why}; with a C++ compiler: dfbench/scoring/build.sh"
            os.replace(tmp, scorer)
        except OSError as ex:
            return False, f"the scorer could not be written to {scorer} ({ex.strerror or ex})"
        return True, f"copied out of {name} ({len(program)} bytes)"
    finally:
        _ask(["rm", "-f", box], 60)
        try:
            os.remove(tmp)
        except OSError:
            pass


def ways(found):
    """Which ways to isolate a session this machine can use, from what rows() found: -> {"sandbox": (possible?, what is
    there or why not), "container": (...)}. The sandbox way: the kernel's sandbox, and the Python of the sessions on the
    machine. The container way: the kernel's sandbox as well (it confines the agent program inside the container), and
    what a run of that way asks before it begins (container.available: docker answers, the session image is here and of
    this code's version, the examiner is not root)."""
    from . import container
    by = {r[0]: r for r in found}
    kernel = None if by["sandbox"][2] else f"the kernel has {by['sandbox'][3]}"
    if kernel:
        box = (False, kernel)
    elif not os.path.isfile("/usr/bin/python3"):
        box = (False, "the sandbox is started with /usr/bin/python3, which is not here")
    elif not by["session python"][2]:
        box = (False, f"the Python of the sessions is not on this machine (RUNTIME = {C.RUNTIME}); docker/README.md, \"Without Docker\", says how the programs of a session are put on one")
    else:
        box = (True, f"{by['sandbox'][3]}; the Python of the sessions is {C.RUNTIME}")
    return {"sandbox": box, "container": (False, kernel + ": the sandbox inside a session's container needs it too") if kernel else container.available()}


def line(way, possible, what):
    """The one line that says whether sessions can be isolated one way on this machine, in the form `dfb fleet setup` reads."""
    return f"{way} isolation: {'possible' if possible else 'not possible'} ({' '.join(str(what).split())})"


def report(yes=False, scorer=SCORER, say=print, isolation=None):
    """Print what is there and what is missing; with `yes`, first do what needs neither a network nor a compiler.
    isolation: None, or the way to isolate a session ("sandbox", "container") that is asked for besides.
    -> is everything there that an examiner on this machine needs, and can sessions be isolated the way that is asked for?"""
    found = rows(scorer, isolation)
    by = {r[0]: r for r in found}
    if yes and not by["scorer"][2]:
        if by["docker"][2] and by["image"][2]:
            done, what = copy_scorer(scorer)
            say(f"the scorer's program: {what}" if done else f"the scorer's program was NOT copied: {what}")
            if done:
                found = rows(scorer, isolation)
                by = {r[0]: r for r in found}
        else:
            say("the scorer's program was NOT copied: " + ("Docker does not answer" if not by["docker"][2] else f"the benchmark's image is not in order ({by['image'][3]})"))
    width = max(len(r[1]) for r in found)
    for _, what, ok, detail, needed, _ in found:
        say(f"{'ok     ' if ok else ('MISSING' if needed else 'absent ')} {what.ljust(width)}  {detail}")
    lacking = [r for r in found if not r[2] and r[4]]
    todo = [r for r in found if not r[2] and (r[4] or (r[0] == "image" and not by["scorer"][2]))]
    can = ways(found)
    say("")
    if todo:
        say("How to get what is not there (nothing was changed" + (" beyond what is said above" if yes else "") + "):")
        seen = set()
        for _, what, _, _, _, how in todo:
            if how not in seen:
                seen.add(how)
                say(f"  {what}:  {how}")
        say("")
    asked = bool(isolation) and not can[isolation][0]                    # the way that is asked for cannot be used here, whatever the rows say (an examiner that is root)
    if lacking:
        say(f"{len(lacking)} things are MISSING on this machine: " + "; ".join(r[1] for r in lacking) + ".")
    elif asked:
        say(f"The examiner has what it needs on this machine, but sessions cannot be isolated the {isolation} way here: the line below says why.")
    elif not can["sandbox"][0] and not can["container"][0]:
        say("The examiner has what it needs on this machine, but sessions cannot be isolated here yet, in the sandbox or in containers: the two lines below say why.")
    else:
        say("The examiner has what it needs on this machine. `dfb doctor` says whether a run can start (the data, the agent, the evaluators; a session's sandbox, "
            "or with `--isolation container` its container, as a probe).")
    for way in ("sandbox", "container"):
        say(line(way, *can[way]))
    return not lacking and not asked


def register(sub):
    p = sub.add_parser("setup", help="what the benchmark's own side needs on this machine and what of it is missing; whether sessions can be isolated in the sandbox, "
                       "and in containers, here", description=__doc__, formatter_class=__import__("argparse").RawDescriptionHelpFormatter)
    p.add_argument("--yes", action="store_true", help="also do what needs neither a network nor a compiler: copy the scorer's program out of the benchmark's image "
                   "when it is missing here. Without this option nothing is changed")
    p.add_argument("--isolation", default=None, choices=("sandbox", "container"), help="also ask that sessions can be isolated this way here: the command ends with 1 "
                   "where they cannot (default: neither way is asked for; the last two lines say which can be used; docs/isolation.md)")
    p.set_defaults(function=lambda a: 0 if report(a.yes, isolation=a.isolation) else 1)
