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
"""Probe of the session image: what a session's container must hold is there and works (docker/check_image.sh reads what this prints).

Runs INSIDE a container of the session image that was started as a session's container is started: no network, read-only
root, no capability, not root, a workspace at /work and a private directory at /session, the image's init.py as first
process. The image holds no file of the repository, so the text of this file is given to the image's Python on its
standard input, and what to try as one argument (JSON):

    docker run --rm -i ... --entrypoint /opt/dfb/session-python/bin/python IMAGE -I /opt/dfb/tools/init.py -- \
        /opt/dfb/session-python/bin/python - '{"agents": [{"agent": NAME, "program": NAME OR PATH, "argv": [...], "env": {...}}]}' < probe.py

(dfbench/container.py writes that line. The first process of a session's own container has options besides, which a probe
does not need: `init.py --env /run/dfb/env.json --umask M --one-stream --ends-at T --port P -- ...`, the session's
environment from a file, its file mode mask, one output stream, the time at which the container ends itself, and the
port of its gateway.)

Uses no model of any kind and only Python's own library. Every check prints one line that begins with `PROBE`; the
commands it runs and what they answer are printed too, for the log.

Every program is tried inside the sandbox of a session: the image's /opt/dfb/tools/llsandbox.py with the rules
dfbench/session.py gives an agent program, written here with the fixed paths of a session's container (the image has
no session.py to ask; docker/test_docker_files.py compares the two).
"""
import json
import os
import subprocess
import sys
import time

PYTHON, TOOLS, SEARCH, AGENTS, OPENMM = "/opt/dfb/session-python", "/opt/dfb/tools", "/opt/dfb/search", "/opt/dfb/agents", "/opt/dfb/evaluators/openmm"
DESCRIPTIONS = "/opt/dfb/descriptions"                                   # a copy of the repository's agents/: the examiner's to use, closed to a session
WORK, PRIVATE, EVALUATE = "/work", "/session", "/tools/evaluate"
SEARCH_FILES = ("hhblits hhsearch hhalign hhmake hhfilter hhconsensus cstranslate ffindex_build ffindex_from_fasta context_data.crf context_data.lib "
                "cs219.lib mmseqs").split()
TOOL_FILES = ("llsandbox.py", "init.py", "relay.py", "session_tools/time_left", "view/view.py")
# what every session may touch of the system (the first rules of the sandbox in dfbench/session.py, word for word)
SYSTEM = ["--rx", "/usr", "--ro", "/etc", "--ro", "/sys/devices/system/cpu", "--rwf", "/dev/null", "--rof", "/dev/urandom", "--rof", "/dev/random", "--rof", "/dev/zero"]


def box(program=None, search=False, rx=(), ro=()):
    """The sandbox around a command of a session. program: the agent program of the session; search: with the search
    programs (not in the closed-book setting); rx: libraries of evaluators; ro: what the workspace's links lead to."""
    out = ["/usr/bin/python3", f"{TOOLS}/llsandbox.py"] + SYSTEM + ["--rx", PYTHON, "--rwx", WORK, "--rw", PRIVATE]
    for d in [f"{TOOLS}/session_tools"] + ([SEARCH] if search else []) + list(rx):
        out += ["--rx", d]
    if program:
        real = os.path.realpath(program)
        out += ["--rxf", real]
        if "/lib/node_modules/" in real:                                 # a Node program: its installation (node itself, the packages)
            out += ["--rx", real.split("/lib/node_modules/")[0]]
    for d in ro:
        out += ["--ro", d]
    return out + ["--fsize", "500000000", "--chdir", WORK, "--"]


def environment(program=None, search=False, more=None):
    """The environment of a session's commands (dfbench/session.py), with the paths of a container."""
    path = [f"{PYTHON}/bin", f"{TOOLS}/session_tools"] + ([SEARCH] if search else [])
    path += [os.path.dirname(program) if program else "/usr/bin", "/usr/local/bin", "/usr/bin", "/bin"]
    env = {"PATH": ":".join(path), "HHLIB": SEARCH if search else "", "HOME": PRIVATE + "/home", "TMPDIR": PRIVATE + "/tmp", "USER": "agent", "LOGNAME": "agent",
           "SHELL": "/bin/bash", "LANG": "C.UTF-8", "TERM": "dumb", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "NUMBA_NUM_THREADS": "2",
           "NUMBA_CACHE_DIR": PRIVATE + "/tmp/numba", "MPLCONFIGDIR": PRIVATE + "/tmp/mpl", "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1",
           "SESSION_ENDS_AT": str(time.time() + 600), "SESSION_MINUTES": "10"}
    env.update(more or {})
    return env


def runnable(path):
    """Can a file be run as a program by anyone (has it an execute bit)?"""
    return bool(os.stat(path).st_mode & 0o111)


def run(cmd, env, seconds=300):
    """Run a command; print it and the end of what it said. -> (exit code or None, its output)."""
    shown = cmd[cmd.index("--") + 1:] if "--" in cmd else cmd
    print("$ " + " ".join(shown), flush=True)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds, errors="replace", env=env, cwd=WORK, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as ex:
        print(f"(could not run: {ex!r})", flush=True)
        return None, ""
    text = r.stdout + r.stderr
    print(text.rstrip()[-4000:], flush=True)
    return r.returncode, text


def say(what, ok, detail=""):
    print(f"PROBE {'ok  ' if ok else 'FAIL'} {what}" + (f": {detail}" if detail else ""), flush=True)


def chain(n, path):
    """A straight strand of n alanines with every heavy atom, so that a force field applies (as docker/probe/tools)."""
    out, k = [], 0
    for i in range(n):
        x, y = 3.3 * i, (0.0 if i % 2 == 0 else 1.4)
        for name, ax, ay, az, el in (("N", x - 1.2, y + 0.4, 0.0, "N"), ("CA", x, y, 0.0, "C"), ("C", x + 1.2, y + 0.5, 0.0, "C"), ("O", x + 1.3, y + 1.7, 0.0, "O"),
                                     ("CB", x, y - 0.8, 1.3 if i % 2 == 0 else -1.3, "C")):
            k += 1
            out.append("ATOM  %5d  %-3s ALA A%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s" % (k, name, i + 1, ax, ay, az, el))
    with open(path, "w") as f:
        f.write("\n".join(out) + "\nTER\nEND\n")


def container():
    """What the container itself is: the check means nothing if it was not started as a session's is."""
    off = []
    if os.getuid() == 0:
        off.append("it runs as root")
    try:
        nets = sorted(os.listdir("/sys/class/net"))
    except OSError:
        nets = []
    if nets != ["lo"]:
        off.append(f"network interfaces {nets}")
    status = dict(line.split(":", 1) for line in open("/proc/self/status") if ":" in line)
    if int(status.get("CapEff", "1").strip(), 16) != 0:
        off.append("it has capabilities " + status.get("CapEff", "?").strip())
    if status.get("NoNewPrivs", "").strip() != "1":
        off.append("it may gain privileges")
    for d in ("/", "/tmp", TOOLS):
        try:
            with open(os.path.join(d, ".probe"), "w"):
                pass
            os.remove(os.path.join(d, ".probe"))
            off.append(f"{d} can be written")
        except OSError:
            pass
    try:
        first = open("/proc/1/cmdline", "rb").read().split(b"\0")
    except OSError:
        first = []
    if f"{TOOLS}/init.py".encode() not in first:
        off.append("its first process is not the image's init.py")
    say("container", not off, "; ".join(off) or "not root, no network interface but lo, no capability, no new privileges, read-only root, first process init.py")


def tools():
    missing = [f"{TOOLS}/{n}" for n in TOOL_FILES if not os.path.isfile(f"{TOOLS}/{n}")]
    missing += [f"{SEARCH}/{n}" for n in SEARCH_FILES if not os.path.isfile(f"{SEARCH}/{n}")]
    missing += [p for p in (f"{PYTHON}/bin/python", "/usr/bin/python3", "/bin/bash", "/usr/bin/git") if not os.path.exists(p)]
    missing += [d for d in (f"{OPENMM}/openmm", AGENTS, DESCRIPTIONS) if not os.path.isdir(d)]
    say("tools", not missing, "MISSING " + ", ".join(missing) if missing
        else f"{', '.join(TOOL_FILES)} in {TOOLS}; the session's Python; {len(SEARCH_FILES)} files of the search programs; OpenMM; the agent descriptions")


def python_and_tools():
    ask = ("import sys, numpy, scipy, numba, matplotlib, pyhmmer; print('%s, numpy %s, scipy %s, numba %s, matplotlib %s, pyhmmer %s' % "
           "(sys.version.split()[0], numpy.__version__, scipy.__version__, numba.__version__, matplotlib.__version__, pyhmmer.__version__))")
    code, text = run(box() + [f"{PYTHON}/bin/python", "-c", ask], environment())
    say("python", code == 0, text.strip().split("\n")[-1][:200] if text.strip() else "no answer")
    chain(12, f"{WORK}/ala.pdb")
    # the links a session finds in its workspace, as the examiner makes them: to the viewer in the image, to the evaluators of its run
    if not os.path.lexists(f"{WORK}/view"):
        os.symlink(f"{TOOLS}/view", f"{WORK}/view")
    code, text = run(box(ro=[f"{TOOLS}/view"]) + ["python3", "view/view.py", "ala.pdb", "--out", "ala.png"], environment())
    size = os.path.getsize(f"{WORK}/ala.png") if os.path.exists(f"{WORK}/ala.png") else 0
    # In the published runs the viewer was a file one reads (`python3 view/view.py`), with no execute bit: the image holds it so.
    program = os.path.isfile(f"{TOOLS}/view/view.py") and runnable(f"{TOOLS}/view/view.py")
    say("viewer", code == 0 and size > 1000 and not program, f"a picture of {size} bytes" + ("; BUT view.py can be run as a program in this image, which it could not in the "
                                                                                              "published runs (docker/Dockerfile makes the tools' modes)" if program else ""))
    code, text = run(box() + ["time_left"], environment())
    say("time_left", code == 0 and "minutes left" in text, text.strip()[:80])
    if os.path.isfile(f"{EVALUATE}/evaluate.py"):                        # a run's evaluator programs, mounted; their libraries are the image's
        if not os.path.lexists(f"{WORK}/evaluate"):
            os.symlink(EVALUATE, f"{WORK}/evaluate")
        code, text = run(box(rx=[EVALUATE, OPENMM], ro=[EVALUATE]) + ["evaluate/evaluate.py", "ala.pdb"], environment(more={"EVALUATE_PYTHONPATH_PHYSICS": OPENMM}), 900)
        for name, mark in (("geometry", "SUMMARY"), ("physics", "AFTER A SHORT RELAXATION")):
            if os.path.exists(f"{EVALUATE}/{name}.py"):
                part = text.split(f"===== {name} =====")[-1].split("=====")[0] if f"===== {name} =====" in text else ""
                say(f"evaluator {name}", code == 0 and mark in part, "a report" if mark in part else (part.strip().split("\n")[0][:200] or "no report"))
    code, text = run(box(search=True) + ["hhblits", "-h"], environment(search=True))
    say("hhblits", "HHblits" in text, text.strip().split("\n")[0][:60])
    code, text = run(box(search=True) + ["mmseqs", "version"], environment(search=True))
    say("mmseqs", code == 0 and bool(text.strip()), text.strip()[:60])
    code, text = run(box() + ["bash", "-c", "command -v hhblits mmseqs"], environment())
    say("no search program without the search tools", code != 0 and not text.strip(), text.strip()[:100])


def confined():
    """The image's sandbox program confines inside a container too: a few of the things no session may do."""
    tries = {"reads /opt/dfb/BUILD": "cat /opt/dfb/BUILD", "lists /opt/dfb/tools": "ls /opt/dfb/tools", "reads the agent descriptions": "cat /opt/dfb/descriptions/README.md",
             "lists the further agent programs": "ls /opt/dfb/agents", "reads /proc": "cat /proc/self/status", "lists /": "ls /",
             "writes outside its two directories": "echo x > /dev/shm/x", "opens a unix socket": "python3 -c 'import socket; socket.socket(socket.AF_UNIX)'",
             "opens a UDP socket": "python3 -c 'import socket; socket.socket(socket.AF_INET, socket.SOCK_DGRAM)'"}
    could = []
    for what, line in tries.items():
        code, text = run(box() + ["bash", "-c", line], environment())
        if code == 0:
            could.append(what)
    code, text = run(box() + ["bash", "-c", "echo written > inside.txt && cat inside.txt && echo there > $HOME/there.txt"], environment())
    if code != 0 or "written" not in text:
        could.append("CANNOT write its own workspace and home")
    say("sandbox", not could, "a session " + ", ".join(could) if could
        else f"llsandbox.py of {TOOLS} refuses {len(tries)} things no session may do, and lets the session write its workspace")


def agent(a):
    program = a["program"]
    if os.path.sep not in program:                                       # a bare name: where the image keeps the agent programs (dfbench/agents.py)
        program = next((os.path.join(d, program) for d in (AGENTS, f"{AGENTS}/node/bin") if os.path.isfile(os.path.join(d, program))), program)
    if not os.path.isfile(program):
        say(f"agent {a['agent']}", False, f"no program {a['program']} in {AGENTS} or {AGENTS}/node/bin")
        return
    fill = lambda s: s.replace("{PROGRAM}", program).replace("{PRIVATE}", PRIVATE).replace("{WORKDIR}", WORK)      # noqa: E731
    env = environment(program, more={k: fill(v) for k, v in a.get("env", {}).items()})
    code, text = run(box(program) + [fill(x) for x in a["argv"]], env, 120)
    first = text.strip().split("\n")[0][:120] if text.strip() else ""
    say(f"agent {a['agent']}", code == 0 and bool(first), first or "no answer")


def main():
    spec = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    container()
    tools()
    python_and_tools()
    confined()
    for a in spec.get("agents", []):
        agent(a)
    print("done", flush=True)


if __name__ == "__main__":
    main()
